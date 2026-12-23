// SPDX-License-Identifier: LicenseRef-MITNC-1.0
//! R7+R8: ограниченная коррекция формульных повторов Mistral5 TP4.
use super::{ActiveSequence, ContinuousScheduler, ScheduledWork};
use crate::request::TokenLogprobInfo;
use crate::tokenizer::TokenizerDecode;
use onecat_plan::ModelFamily;
use tracing::info;

const ПЕРИОД: usize = 8;
const НАЧАЛО: i32 = 34; // Tekken v15 [THINK]
const РЕЗЕРВ: i32 = 1000;
const ЛИМИТ_ЗАМЕН: usize = 2;
const ПОРОГ_АЛЬТЕРНАТИВЫ: f32 = -6.0;

/// Циклический сдвиг произволен. Срабатывание допускается только
/// на простой незавершённой записи, не на списке чисел или фрагменте кода.
fn формула(s: &str) -> bool {
    let v: String = s.chars().filter(|x| !x.is_whitespace()).collect();
    if s.contains(['\n', '\r']) || v.len() > 20 {
        return false;
    }
    let letters = v.chars().filter(|x| x.is_alphabetic()).count();
    let marks = v.matches('=').count();
    letters == 1
        && marks == 1
        && (v.contains('?') || v.contains("...") || v.contains('…'))
        && v.chars()
            .all(|x| x.is_alphabetic() || matches!(x, '=' | '?' | '.' | '…'))
}

fn цикл<T: TokenizerDecode>(t: &[i32], copies: usize, tok: &T) -> Option<usize> {
    for p in 1..=ПЕРИОД.min(t.len() / copies) {
        let n = t.len();
        if t[n - p * copies..n - p] != t[n - p * (copies - 1)..] {
            continue;
        }
        let mut ids = [0_u32; ПЕРИОД];
        for (u, &x) in ids.iter_mut().zip(&t[n - p..]) {
            *u = x as u32;
        }
        let Ok(text) = tok.decode_ids(&ids[..p], false) else {
            continue;
        };
        if формула(&text) {
            return Some(p);
        }
    }
    None
}

/// Непрерывная серия шагов, на которых сама модель предпочитает повтор.
/// Это индикатор риска, не калиброванная вероятность будущей остановки.
#[derive(Default)]
struct Давление {
    следующий: usize,
    период: usize,
    подряд: usize,
}
impl Давление {
    fn шаг(&mut self, pos: usize, p: usize, лидер: bool, lp: f32) -> usize {
        if self.следующий != pos || self.период != p {
            self.подряд = 0;
        }
        self.следующий = pos + 1;
        self.период = p;
        self.подряд = if лидер && lp.is_finite() && lp >= 0.95f32.ln() {
            self.подряд + 1
        } else {
            0
        };
        self.подряд
    }
}
#[derive(Default)]
struct Сеанс {
    id: Option<u64>,
    активен: bool,
    запрос: bool,
    checked: usize,
    давление: Давление,
    замены: usize,
}

pub(crate) struct Корректор {
    включён: bool,
    шаг: Сеанс,
}
impl Корректор {
    pub(crate) fn новый(family: ModelFamily, tp: usize, concurrency: usize) -> Self {
        let включён = family.supports_formula_loop_correction() && tp == 4 && concurrency == 1;
        if включён {
            info!(
                cap = ЛИМИТ_ЗАМЕН,
                alt = ПОРОГ_АЛЬТЕРНАТИВЫ,
                "Mistral R7+R8 enabled"
            );
        }
        Self {
            включён,
            шаг: Сеанс::default(),
        }
    }

    fn можно(seq: &ActiveSequence) -> bool {
        let r = &seq.req;
        r.sampling.пометить_повтор
            && r.sampling.top_p == 1.0
            && (r.sampling.top_k <= 0 || r.sampling.top_k >= 2)
            && r.sampling.n == 1
            && r.sampling.stop_strings.is_empty()
            && !r.sampling.is_greedy()
            && !r.sampling.has_penalties_or_bias()
            && r.token_mask.is_none()
            && r.vision_images.is_empty()
            && r.mrope_positions.is_none()
            && r.lora_adapter.is_none()
            && !r.cancel.is_cancelled()
            && !r.tx.is_closed()
    }

    pub(crate) fn подготовить(
        &mut self,
        sch: &ContinuousScheduler,
        w: &mut ScheduledWork,
    ) {
        self.шаг.запрос = false;
        if !self.включён || sch.max_concurrency != 1 || sch.running.len() != 1 {
            return;
        }
        let seq = &sch.running[0];
        let id = seq.req.id;
        if self.шаг.id != Some(id) {
            self.шаг = Сеанс {
                id: Some(id),
                активен: Self::можно(seq),
                ..Default::default()
            };
        }
        let g = &mut self.шаг;
        if !g.активен || !Self::можно(seq) {
            return;
        }
        let (s, k) = match w {
            ScheduledWork::Standard(x)
                if x.input.is_pure_decode
                    && x.seqs.len() == 1
                    && x.seqs[0].seq_id == id
                    && x.seqs[0].produces_output
                    && !x.needs_sync_detok() =>
            {
                (&mut x.seqs[0].sampling, 1)
            }
            ScheduledWork::MtpRound(x)
                if !x.all_pure_greedy
                    && !x.has_stop_strings
                    && x.seq_ids == [id]
                    && x.sampling.len() == 1 =>
            {
                (&mut x.sampling[0], x.round.mtp_steps as usize + 1)
            }
            _ => return,
        };
        let history = &seq.generated_tokens;
        if history.first() != Some(&НАЧАЛО)
            || g.checked > history.len()
            || history[g.checked.max(1)..].iter().any(|&x| x < РЕЗЕРВ)
        {
            g.активен = false;
            return;
        }
        g.checked = history.len();
        if g.замены >= ЛИМИТ_ЗАМЕН {
            return;
        }
        let len = history.len();
        let risk = (1..=ПЕРИОД).any(|p| {
            let matched = (p * 3usize).saturating_sub(k).max(p + 1);
            len >= matched && history[len - matched..len - p] == history[len - matched + p..]
        });
        if risk {
            g.запрос = true;
            s.logprobs = true;
            s.top_logprobs = s.top_logprobs.max(2);
        }
    }

    /// Пропускаем только префикс до заменённого кандидата включительно.
    /// На этой позиции GPU уже потребил предыдущий токен, но ещё не новый.
    pub(crate) fn выбор<T: TokenizerDecode>(
        &mut self,
        sch: &ContinuousScheduler,
        tokens: &mut [i32],
        counts: Option<&mut [i32]>,
        lp: &mut Option<Vec<Option<TokenLogprobInfo>>>,
        tok: &T,
    ) {
        let g = &mut self.шаг;
        if !g.запрос || sch.running.len() != 1 || !g.активен {
            return;
        }
        g.запрос = false;
        let seq = &sch.running[0];
        if g.id != Some(seq.req.id) {
            return;
        }
        let orig = &seq.req.sampling;
        let Some(lps) = lp.as_mut() else { return };
        let cnt = counts.and_then(|a| a.first_mut());
        let n = cnt.as_deref().copied().unwrap_or(1).max(0) as usize;
        let h = &seq.generated_tokens;
        let mut tail = h[h.len().saturating_sub(3 * ПЕРИОД)..].to_vec();
        for j in 0..n.min(tokens.len()).min(lps.len()) {
            let x = tokens[j];
            if x < РЕЗЕРВ || orig.stop_token_ids.contains(&x) {
                break;
            }
            tail.push(x);
            let Some(p) = цикл(&tail, 3, tok) else {
                continue;
            };
            let at = h.len() + j;
            if at + 1 >= orig.max_tokens || seq.all_tokens.len() + j + 1 >= sch.max_context {
                break;
            }
            let Some(l) = lps[j].as_mut() else { continue };
            let Some(&(leader, lead_lp)) = l.top_logprobs.first() else {
                continue;
            };
            let подряд = g.давление.шаг(at, p, leader == x, l.logprob);
            let опасно = подряд >= 2;
            let Some(&(top, best)) = l.top_logprobs.iter().find(|&&(id, _)| id != x) else {
                continue;
            };
            // Когда модель уже предпочитает повтор, допускается и второй вариант.
            // Меняем только на границе между двумя выражениями, а не внутри переменной.
            let начало = tok
                .decode_ids(&[x as u32], false)
                .is_ok_and(|s| s.chars().any(char::is_alphabetic));
            let can = top >= РЕЗЕРВ
                && !orig.stop_token_ids.contains(&top)
                && best.is_finite()
                && lead_lp.is_finite()
                && (best - lead_lp).exp() >= orig.min_p
                && (best > l.logprob
                    || (начало && опасно && best >= ПОРОГ_АЛЬТЕРНАТИВЫ));
            if can {
                tokens[j] = top;
                l.logprob = best;
                if let Some(c) = cnt {
                    *c = (j + 1) as i32;
                }
                g.замены += 1;
                g.давление = Давление::default();
                info!(
                    id = seq.req.id,
                    at = h.len() + j,
                    period = p,
                    cut = n - j - 1,
                    j,
                    "R switched"
                );
                break;
            }
        }
        // Внутренние кандидаты не меняют контракт logprobs с клиентом.
        if !orig.logprobs && orig.top_logprobs == 0 {
            *lp = None;
        } else {
            for l in lps.iter_mut().flatten() {
                l.top_logprobs.truncate(orig.top_logprobs);
            }
        }
    }
}

#[cfg(test)]
#[path = "петли_tests.rs"]
mod тесты;
