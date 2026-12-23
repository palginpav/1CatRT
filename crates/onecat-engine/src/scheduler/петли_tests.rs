// SPDX-License-Identifier: LicenseRef-MITNC-1.0
use super::*;
use crate::request::{CancellationToken, GenerateRequest, SamplingParams};
use onecat_kv::PagedKvPool;
use onecat_plan::ModelFamily;
use tokenizers::Tokenizer;
use tokio::sync::mpsc;

fn слова() -> Tokenizer {
    let v: Vec<String> = (0..1030u32)
        .map(|i| match i {
            1001 => "\" a\":1001".into(),
            1002 => "\"=\":1002".into(),
            1003 => "\" ?\":1003".into(),
            1004 => "\"4\":1004".into(),
            _ => format!("\"t{i}\":{i}"),
        })
        .collect();
    Tokenizer::from_bytes(format!(r#"{{"version":"1.0","truncation":null,"padding":null,"added_tokens":[],"normalizer":null,"pre_tokenizer":null,"post_processor":null,"decoder":{{"type":"Fuse"}},"model":{{"type":"WordLevel","vocab":{{{}}},"unk_token":"t0"}}}}"#,v.join(",")).as_bytes()).unwrap()
}

#[test]
fn границы() {
    let tok = слова();
    assert_eq!(цикл(&[1001, 1002, 1003].repeat(3), 3, &tok), Some(3));
    assert_eq!(цикл(&[1001, 1002, 1003].repeat(2), 3, &tok), None);
    assert_eq!(цикл(&[1001, 1002, 1004].repeat(35), 2, &tok), None);
    assert_eq!(цикл(&[1001; 128], 3, &tok), None);
    for s in ["a=?", " x = …", "a=...", " ? a="] {
        assert!(формула(s));
    }
    for s in [
        "a=1",
        "a += 1",
        "b=1?",
        "a == ?",
        "\na=?",
        "for i in ...",
        "?",
        "A=B",
        "...",
        "x!=?",
    ] {
        assert!(!формула(s));
    }
}

fn очередь() -> (
    ContinuousScheduler,
    mpsc::UnboundedReceiver<crate::request::TokenOutput>,
) {
    let kv = PagedKvPool::new(64, 16, true);
    let mut sch = ContinuousScheduler::new(kv, 32, 1, 64, 256, true, 3, 1, vec![127])
        .with_model_family(ModelFamily::Mistral5)
        .with_spec_dynamic(false);
    let (tx, rx) = mpsc::unbounded_channel();
    sch.enqueue(GenerateRequest {
        lora_adapter: None,
        id: 17,
        prompt_tokens: vec![1, 2, 3, 4],
        vision_images: Vec::new(),
        mrope_positions: None,
        mrope_position_delta: 0,
        sampling: SamplingParams {
            temperature: 0.6,
            min_p: 0.005,
            max_tokens: 240,
            пометить_повтор: true,
            ..SamplingParams::default()
        },
        token_mask: None,
        prefix_leader_id: None,
        cancel: CancellationToken::new(),
        tx,
    });
    (sch, rx)
}

fn корректор() -> Корректор {
    Корректор::новый(ModelFamily::Mistral5, 4, 1)
}

#[test]
fn замена_и_синхронизация() {
    let tok = слова();
    let (mut sch, mut rx) = очередь();
    let mut g = корректор();
    let ScheduledWork::Standard(w) = sch.schedule_next().unwrap() else {
        panic!()
    };
    sch.commit_step(&w, &[34], &tok);
    for ids in [&[1001, 1002, 1003, 1001], &[1002, 1003, 1001, 1002]] {
        let ScheduledWork::MtpRound(w) = sch.schedule_next().unwrap() else {
            panic!()
        };
        let (_, _, out) =
            sch.commit_mtp_round_fast_with_counts(&w, &ids[..3], ids, Some(&[4]), None, Some(1));
        sch.flush_emissions(out, &tok);
    }
    let mut w = sch.schedule_next().unwrap();
    g.подготовить(&sch, &mut w);
    assert!(g.шаг.запрос);
    let ScheduledWork::MtpRound(w) = w else {
        panic!()
    };
    let mut tokens = [1003, 1001, 1002, 1003];
    let mut counts = [4];
    let mut lp = Some(vec![
        Some(TokenLogprobInfo {
            logprob: -2.,
            top_logprobs: vec![(1004, -0.2), (1003, -2.)]
        });
        4
    ]);
    let old = sch.running[0].kv_len;
    g.выбор(&sch, &mut tokens, Some(&mut counts), &mut lp, &tok);
    assert_eq!(counts, [1]);
    assert!(lp.is_none());
    let (stats, sync, out) = sch.commit_mtp_round_fast_with_counts(
        &w,
        &[1003, 1001, 1002],
        &tokens,
        Some(&counts),
        None,
        Some(1),
    );
    assert_eq!(stats.decode_tokens, 1);
    assert_eq!(out.len(), 1);
    assert_eq!(out[0].token_id, 1004);
    assert_eq!(sch.running[0].gdn_slot, w.round.out_state_slots[0]);
    assert_eq!(sch.running[0].kv_len, old + 1);
    let sync = sync.unwrap();
    assert_eq!(sync.sync_tokens, vec![1004, 0, 0, 0]);
    assert_eq!(sync.accept_indices, vec![0]);
    sch.flush_emissions(out, &tok);
    assert_eq!(rx.len(), 10);
    assert_eq!(
        std::iter::from_fn(|| rx.try_recv().ok())
            .last()
            .unwrap()
            .token_id,
        1004
    );
}

#[test]
fn ограничения() {
    let tok = слова();
    for first in [9, 35, 1001, 34] {
        let (mut sch, _rx) = очередь();
        let mut g = корректор();
        let ScheduledWork::Standard(w) = sch.schedule_next().unwrap() else {
            panic!()
        };
        sch.commit_step(&w, &[first], &tok);
        if first == 34 {
            sch.running[0].req.sampling.top_p = 0.85;
        }
        let mut w = sch.schedule_next().unwrap();
        g.подготовить(&sch, &mut w);
        assert!(!g.шаг.активен);
    }
}

#[test]
fn порог_риска_и_разрывы() {
    let mut d = Давление::default();
    assert_eq!(d.шаг(100, 3, true, -0.01), 1);
    assert_eq!(d.шаг(101, 3, true, -0.001), 2);
    assert_eq!(d.шаг(102, 3, true, -0.07), 0);
    assert_eq!(d.шаг(103, 3, true, -0.01), 1);
    assert_eq!(d.шаг(105, 3, true, -0.01), 1);
    assert_eq!(d.шаг(106, 4, true, -0.01), 1);
    assert_eq!(d.шаг(107, 4, false, -0.01), 0);
    assert_eq!(d.шаг(108, 4, true, f32::NAN), 0);
}
#[test]
fn область_включения() {
    assert!(корректор().включён);
    assert!(!Корректор::новый(ModelFamily::Qwen4Moe, 4, 1).включён);
    assert!(!Корректор::новый(ModelFamily::Mistral5, 2, 1).включён);
    assert!(!Корректор::новый(ModelFamily::Mistral5, 4, 2).включён);
}

#[test]
fn две_замены_и_риск_на_границе() {
    let tok = слова();
    for (confidence, switches, expected) in [(true, 1, true), (false, 1, false), (true, 2, false)] {
        let (mut sch, _rx) = очередь();
        let mut g = корректор();
        let ScheduledWork::Standard(w) = sch.schedule_next().unwrap() else {
            panic!()
        };
        sch.commit_step(&w, &[34], &tok);
        for ids in [&[1001, 1002, 1003, 1001], &[1002, 1003, 1001, 1002]] {
            let ScheduledWork::MtpRound(w) = sch.schedule_next().unwrap() else {
                panic!()
            };
            let (_, _, out) = sch.commit_mtp_round_fast_with_counts(
                &w,
                &ids[..3],
                ids,
                Some(&[4]),
                None,
                Some(1),
            );
            sch.flush_emissions(out, &tok);
        }
        let mut w = sch.schedule_next().unwrap();
        g.подготовить(&sch, &mut w);
        g.шаг.замены = switches;
        g.подготовить(&sch, &mut w);
        assert_eq!(g.шаг.запрос, switches < ЛИМИТ_ЗАМЕН);
        let mut tokens = [1003, 1001, 1002, 1003];
        let mut counts = [4];
        // Второй кандидат проходит min_p, но уступает лидеру.
        let mut lp = if g.шаг.запрос {
            Some(
                tokens
                    .iter()
                    .map(|&id| {
                        let logprob = if confidence { -0.01 } else { -0.07 };
                        Some(TokenLogprobInfo {
                            logprob,
                            top_logprobs: vec![(id, logprob), (1004, -4.7)],
                        })
                    })
                    .collect(),
            )
        } else {
            None
        };
        g.выбор(&sch, &mut tokens, Some(&mut counts), &mut lp, &tok);
        assert_eq!(tokens[1], if expected { 1004 } else { 1001 });
        assert_eq!(counts, [if expected { 2 } else { 4 }]);
        assert_eq!(g.шаг.замены, switches + usize::from(expected));
        assert!(lp.is_none());
    }
}
