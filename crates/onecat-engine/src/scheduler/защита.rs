// Защита V8. Состояние принадлежит одной последовательности, не префиксу KV.
use std::collections::VecDeque;
use std::sync::Arc;
use tokenizers::Tokenizer;

#[derive(Clone)]
pub struct Профиль {
    токенизатор: Arc<Tokenizer>,
    начало: i32,
    конец: i32,
    вызов: i32,
    мысль: bool,
    инструменты: bool,
}
impl std::fmt::Debug for Профиль {
    fn fmt(&self, out: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        out.debug_struct("Профиль V8")
            .field("мысль", &self.мысль)
            .finish()
    }
}
impl Профиль {
    pub fn новый(
        токенизатор: Arc<Tokenizer>, мысль: bool, инструменты: bool
    ) -> Option<Self> {
        let id = |s| {
            токенизатор
                .token_to_id(s)
                .and_then(|v| i32::try_from(v).ok())
        };
        Some(Self {
            начало: id("<think>")?,
            конец: id("</think>")?,
            вызов: id("<tool_call>")?,
            токенизатор,
            мысль,
            инструменты,
        })
    }
}

// Отмечаем только законченные краткие анонсы без фактов. Варианты с командой
// разрешены в качестве разделителя, сами по себе не считаются зацикливанием.
fn действие(s: &str) -> Option<u8> {
    let s = s.trim();
    if matches!(
        s,
        "ok" | "okay" | "enough" | "ok — run" | "ok — running" | "enough — run"
    ) {
        return Some(0);
    }
    let rest = s
        .strip_prefix("let me ")
        .or_else(|| s.strip_prefix("let "))?;
    Some(match rest {
        "run" => 1,
        "check" => 2,
        "look" => 3,
        "go" => 4,
        "do it" => 5,
        "record" => 6,
        "wait" => 7,
        "rebuild" => 8,
        "stop" => 9,
        "try" => 10,
        "see" => 11,
        "execute" => 12,
        "stop deliberating"
        | "stop deliberating and run"
        | "run make"
        | "run make -j"
        | "run make -j$(nproc)"
        | "run the full build" => 0,
        _ => return None,
    })
}

#[derive(Default)]
struct Фразы {
    буфер: String,
    фразы: VecDeque<u8>,
    пропуск: bool,
    код: u8,
    засечки: u8,
    цитата: Option<char>,
    экранирован: bool,
    закрыто: bool,
    блок: bool,
}
impl Фразы {
    fn граница(&mut self) -> bool {
        let s = self.буфер.trim();
        let kind = if self.пропуск {
            None
        } else if s.is_empty() {
            return false;
        } else {
            действие(s)
        };
        self.буфер.clear();
        self.пропуск = false;
        let Some(k) = kind else {
            self.фразы.clear();
            return false;
        };
        if self.фразы.len() == 12 {
            self.фразы.pop_front();
        }
        self.фразы.push_back(k);
        let mut частоты = [0u8; 13];
        let mut число = 0;
        for (i, &item) in self.фразы.iter().rev().enumerate() {
            if item > 0 {
                частоты[item as usize] += 1;
                число += 1;
            }
            // Четыре тождественных действия подряд или шесть из последних
            // восьми с повтором в ограниченном наборе глаголов.
            if i == 3 && частоты.contains(&4) {
                return true;
            }
            if i == 7 || i + 1 == self.фразы.len() {
                let разные = частоты.iter().filter(|&&c| c > 0).count();
                if число >= 6 && (разные <= 3 || частоты.iter().any(|&v| v >= 3))
                {
                    return true;
                }
                if i >= 9 && число >= 9 && разные <= 6 {
                    return true;
                }
            }
        }
        false
    }
    fn внутри(&self) -> bool {
        self.код != 0 || self.засечки != 0 || self.блок || self.цитата.is_some()
    }
    fn разрыв(&mut self) {
        self.буфер.clear();
        self.пропуск = false;
        self.фразы.clear();
    }
    fn добавить(&mut self, s: &str) -> bool {
        self.закрыто = false;
        for ch in s.chars() {
            let строка = matches!(ch, '\n' | '\r');
            if self.блок {
                self.закрыто = true;
                if строка {
                    self.блок = false;
                }
                continue;
            }
            if let Some(end) = self.цитата {
                if строка || (ch == end && !self.экранирован) {
                    self.закрыто |= !строка;
                    self.цитата = None;
                }
                self.экранирован = !строка && ch == '\\' && !self.экранирован;
                continue;
            }
            // Считаем засечки через границы токенов. Одна или две ограничивают
            // литерал, три и больше открывают многострочный блок Markdown.
            if ch == '`' {
                self.засечки = self.засечки.saturating_add(1);
                self.разрыв();
                continue;
            }
            let n = std::mem::take(&mut self.засечки);
            if n > 0 {
                if self.код == 0 {
                    self.код = n;
                } else if self.код == n || (self.код >= 3 && n > self.код) {
                    self.закрыто = true;
                    self.код = 0;
                }
            }
            if строка && self.код < 3 {
                self.код = 0;
            }
            if self.код != 0 {
                continue;
            }
            if строка {
                if self.граница() {
                    return true;
                }
                continue;
            }
            let end = match ch {
                '"' => Some('"'),
                '«' => Some('»'),
                '“' => Some('”'),
                '‘' => Some('’'),
                '\'' if !self.буфер.ends_with(char::is_alphanumeric) => Some('\''),
                _ => None,
            };
            if end.is_some() {
                self.цитата = end;
                self.экранирован = false;
                self.разрыв();
                continue;
            }
            if self.буфер.trim().is_empty() && matches!(ch, '>' | '|') {
                self.блок = true;
                self.разрыв();
                continue;
            }
            // Заголовок или директива #include разрывает цепочку анонсов.
            // Это не цитата: периоды, содержащие её, остаются видны.
            if ch == '#' {
                self.фразы.clear();
                self.пропуск = true;
            }
            if matches!(ch, '.' | '!' | '?') {
                if self.граница() {
                    return true;
                }
            } else if self.буфер.len() < 128 {
                if ch.is_whitespace() {
                    if !self.буфер.is_empty() && !self.буфер.ends_with(' ') {
                        self.буфер.push(' ');
                    }
                } else {
                    self.буфер.push(ch.to_ascii_lowercase());
                }
            } else {
                self.пропуск = true;
            }
        }
        false
    }
}

// Сравнение ровно последних копий, без хешей и без прохода по всем предыдущим
// повторениям. Даже у входа 1М проверяется не более 12288 выходных токенов.
fn точный(t: &[i32]) -> Option<usize> {
    let n = t.len();
    if n < 96 || !n.is_multiple_of(8) {
        return None;
    }
    for p in 1..=4096.min(n / 3) {
        let copies = if p <= 64 {
            4.max(96usize.div_ceil(p))
        } else {
            3.max(256usize.div_ceil(p))
        };
        let m = p * copies;
        if m > n || t[n - 1] != t[n - 1 - p] || t[n - 2] != t[n - 2 - p] || t[n - 3] != t[n - 3 - p]
        {
            continue;
        }
        if t[n - m..n - p] == t[n - m + p..n] {
            return Some(p);
        }
    }
    None
}

#[derive(Default)]
pub(crate) struct Наблюдатель {
    счёт: usize,
    старт: usize,
    мысль: bool,
    завершён: bool,
    фразы: Фразы,
}
impl Наблюдатель {
    pub(crate) fn шаг(
        &mut self,
        профиль: &Профиль,
        tokens: &[i32],
        маска: bool,
    ) -> Option<(&'static str, usize)> {
        if self.завершён || tokens.is_empty() {
            return None;
        }
        if self.счёт == 0 {
            self.мысль = профиль.мысль;
        }
        // При повторном допуске после вытеснения восстанавливаем границы из
        // уже выданных токенов. Повторно не сигнализируем на старом префиксе.
        if self.счёт >= tokens.len() {
            return None;
        }
        for &t in &tokens[self.счёт..] {
            self.счёт += 1;
            if t == профиль.вызов {
                // От начала структурированного вызова до конца ответа. Попытка
                // восстановления частично выданного действия небезопасна.
                self.завершён = true;
                return None;
            }
            if t == профиль.конец || t == профиль.начало {
                self.мысль = t == профиль.начало;
                self.старт = self.счёт;
                self.фразы = Фразы::default();
                continue;
            }
            if маска && !self.мысль {
                continue;
            }
            if self.мысль || профиль.инструменты {
                if t < 0 {
                    self.фразы = Фразы::default();
                    continue;
                }
                let piece = профиль
                    .токенизатор
                    .decode(&[t as u32], false)
                    .unwrap_or_default();
                let hit = self.фразы.добавить(&piece);
                // Незакрытая кавычка, оборванная переводом строки, сама может
                // входить в цикл. Сбрасываем историю только при закрытии.
                if self.фразы.закрыто {
                    self.старт = self.счёт;
                }
                if hit && self.счёт == tokens.len() {
                    return Some(("announcements", 0));
                }
            }
        }
        if self.мысль && !self.фразы.внутри() {
            if let Some(period) = точный(&tokens[self.старт..]) {
                return Some(("reasoning", period));
            }
        } else if !маска && !self.мысль && !self.фразы.внутри() {
            // Для видимого текста сохраняется консервативный порог штатной V2.
            if let Some((p, _)) = super::loop_guard::check_verbatim_loop(&tokens[self.старт..])
            {
                return Some(("verbatim", p));
            }
        }
        None
    }
}

#[cfg(test)]
mod защита_v8_сравнения {
    use super::*;
    #[test]
    fn чистая_периодичность() {
        for p in [1, 3, 7, 48, 128, 379, 1024, 4011, 4096] {
            let ids: Vec<i32> = (0..12288).map(|i| 1000 + i % p).collect();
            let at = (96..=ids.len())
                .step_by(8)
                .find(|&n| точный(&ids[..n]).is_some())
                .unwrap();
            assert!(at <= (4 * p as usize).max(256) + 12);
            assert_eq!(точный(&ids[..at]), Some(p as usize));
            let mut fail = ids[..at].to_vec();
            fail[at - 1] = -1;
            assert_eq!(точный(&fail), None);
        }
    }
}
