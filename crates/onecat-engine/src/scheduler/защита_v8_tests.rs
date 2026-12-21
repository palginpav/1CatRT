// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// Изолированные тесты общего пути MTP и обычного декодирования V8.

use super::*;
use crate::{FinishReason, scheduler::защита};
use std::sync::{Arc, OnceLock};

fn токенизатор() -> Arc<Tokenizer> {
    static TOK: OnceLock<Arc<Tokenizer>> = OnceLock::new();
    Arc::clone(TOK.get_or_init(|| {
        Arc::new(match std::env::var_os("LLR_V8_TOKENIZER") {
            Some(path) => Tokenizer::from_file(path).expect("Загрузка LLR_V8_TOKENIZER"),
            None => встроенный_токенизатор(),
        })
    }))
}
// Сохраняем пробелы, пунктуацию, теги и границы слов при декодировании одного
// токена, как требуется наблюдателю V8. Словарь целиком строится в памяти.
fn встроенный_токенизатор() -> Tokenizer {
    const АЛФАВИТ: &[u8] = b"abcdefghijklmnopqrstuvwxyz";
    let mut vocab: std::collections::BTreeMap<String, u32> = (0..=5096u32)
        .map(|id| {
            let n = id as usize;
            let token = if id == 1000 {
                // Директива внутри цикла 1000..1048. Ещё 4096 токенов
                // в 1000..=5096 начинаются с пробела и содержат только буквы.
                "#include".to_owned()
            } else {
                format!(
                    " z{}{}{}",
                    char::from(АЛФАВИТ[n / 676]),
                    char::from(АЛФАВИТ[(n / 26) % 26]),
                    char::from(АЛФАВИТ[n % 26]),
                )
            };
            (token, id)
        })
        .collect();
    let mut добавить = |token: String| {
        let id = vocab.len() as u32;
        vocab.entry(token).or_insert(id);
    };
    for tag in ["[UNK]", "<think>", "</think>", "<tool_call>"] {
        добавить(tag.to_owned());
    }
    for ch in (' '..='~').chain("\n«»“”‘’".chars()) {
        добавить(ch.to_string());
    }
    for word in "Let me check the baseline ctest run do it go wait rebuild full build look make \
                 Enough record stop deliberating The exact quotation from task is ping Unclosed quote \
                 new result case text"
        .split_ascii_whitespace()
    {
        добавить(word.to_owned());
        добавить(format!(" {word}"));
    }
    let json = serde_json::json!({
        "version": "1.0",
        "truncation": null,
        "padding": null,
        "added_tokens": [],
        "normalizer": null,
        "pre_tokenizer": {
            "type": "Split",
            "pattern": {"Regex": r"</?think>|<tool_call>| ?[A-Za-z]+|[0-9]|[^A-Za-z0-9]"},
            "behavior": "Isolated",
            "invert": false
        },
        "post_processor": null,
        "decoder": {"type": "Fuse"},
        "model": {"type": "WordLevel", "vocab": vocab, "unk_token": "[UNK]"}
    });
    Tokenizer::from_bytes(json.to_string().as_bytes()).unwrap()
}

fn код(s: &str) -> Vec<i32> {
    let tok = токенизатор();
    let encoding = tok.encode(s, false).unwrap();
    let ids = encoding.get_ids();
    if std::env::var_os("LLR_V8_TOKENIZER").is_none() {
        // Любой пропущенный пробел или неизвестное слово меняет предмет теста.
        assert_eq!(tok.decode(ids, false).unwrap(), s);
    }
    ids.iter().map(|&x| x as i32).collect()
}
fn поток(
    включён: bool, думает: bool, инструменты: bool, лимит: usize
) -> ActiveSequence {
    let mut seq = make_seq(8, 10, 0, Instant::now());
    if включён {
        seq.req.sampling.защита =
            защита::Профиль::новый(токенизатор(), думает, инструменты);
    }
    seq.req.sampling.max_tokens = лимит;
    seq
}
fn прогнать(seq: &mut ActiveSequence, ids: &[i32]) -> Option<FinishReason> {
    for &id in ids {
        let d = ContinuousScheduler::stage_token_for_seq(seq, id, None, &[248046], 1048576);
        if d.finish_reason.is_some() {
            return d.finish_reason;
        }
    }
    None
}
const ЛЕНТА: &str = "Let me check the baseline ctest.\n\n Let me run.\n\n Let check.\n\n Let do it.\n\n Let me run.\n\n Let go.\n\n Let me wait.\n\n Let me check.\n\n Let me run.\n\n Let go.";
#[test]
fn реальные_анонсы() {
    for text in [
        ЛЕНТА,
        "Let me rebuild. Let me run the full build. Let me check. Let me run. Let me check. Let me look. Let me check. Let me run make. Let me check. Let me look.",
        "Enough. Let me run. Let me check. Let me do it. Let me record. Let me do it. Let me run. Let me check. Let me do it. Let me stop deliberating. Let me run.",
        "Let me run. Let me go. Let me check. Let me run. Let me go. Let me do it. Let me run. Let me go. Let me check.",
    ] {
        let ids = код(text);
        let mut stock = поток(false, true, true, 4096);
        assert_eq!(прогнать(&mut stock, &ids), None);
        let mut new = поток(true, true, true, 4096);
        assert_eq!(прогнать(&mut new, &ids), Some(FinishReason::Repetition));
        println!(
            "Анонсы V2 {} без остановки, V8 сигнал на {}/{}",
            stock.generated_tokens.len(),
            new.generated_tokens.len(),
            ids.len()
        );
        assert!(new.generated_tokens.len() < ids.len());
        let mut visible = поток(true, false, true, 4096);
        assert_eq!(прогнать(&mut visible, &ids), Some(FinishReason::Repetition));
    }
}
#[test]
fn периоды_и_вытеснение() {
    let словарь = токенизатор();
    let слова: Vec<i32> = (1000..80000)
        .filter(|&id| {
            let s = словарь.decode(&[id], false).unwrap();
            s.starts_with(' ') && s.len() > 1 && s.trim().bytes().all(|b| b.is_ascii_alphabetic())
        })
        .take(4096)
        .map(|n| n as i32)
        .collect();
    assert_eq!(слова.len(), 4096);
    for period in [1usize, 3, 7, 48, 128, 379, 1024, 4011] {
        let ids: Vec<i32> = (0..15000).map(|i| слова[i % period]).collect();
        let mut seq = поток(true, true, false, 30000);
        assert_eq!(прогнать(&mut seq, &ids), Some(FinishReason::Repetition));
        let hit = seq.generated_tokens.len();
        assert!(hit <= (4 * period).max(256) + 12);
        let mut resume = поток(true, true, false, 30000);
        resume.generated_tokens = ids[..hit - 1].to_vec();
        assert_eq!(
            прогнать(&mut resume, &ids[hit - 1..hit]),
            Some(FinishReason::Repetition)
        );
        println!("Период {period}, прервано на {hit}");
    }
}
#[test]
fn цикл_с_директивой() {
    let ids: Vec<i32> = (0..256).map(|i| 1000 + i % 48).collect();
    let mut s = поток(true, true, false, 2048);
    assert_eq!(прогнать(&mut s, &ids), Some(FinishReason::Repetition));
}
#[test]
fn границы_и_обычный_лимит() {
    let ids = код(ЛЕНТА);
    let mut test = поток(true, true, true, 4096);
    прогнать(&mut test, &ids);
    let limit = test.generated_tokens.len();
    let mut seq = поток(true, true, true, limit);
    assert_eq!(прогнать(&mut seq, &ids), Some(FinishReason::Length));
    let mut seq = поток(true, true, true, 4096);
    assert_eq!(прогнать(&mut seq, &[248046]), Some(FinishReason::Stop));
    let mut seq = поток(true, true, true, 4096);
    seq.req.cancel.cancel();
    assert_eq!(прогнать(&mut seq, &ids), Some(FinishReason::Cancelled));
    let mut seq = поток(true, false, false, 4096);
    assert_eq!(прогнать(&mut seq, &ids), None);
    let mut seq = поток(true, true, true, 4096);
    assert_eq!(
        прогнать(
            &mut seq,
            &код(&format!("</think><tool_call>{}", ЛЕНТА.repeat(18)))
        ),
        None
    );
    assert_eq!(FinishReason::Repetition.as_openai_str(), "repetition");
}
#[test]
fn маска_структурированного_ответа() {
    let cfg = защита::Профиль::новый(токенизатор(), true, true).unwrap();
    let mut scan = защита::Наблюдатель::default();
    let ids = код(ЛЕНТА);
    let mut hit = false;
    for i in 1..=ids.len() {
        if scan.шаг(&cfg, &ids[..i], true).is_some() {
            hit = true;
            break;
        }
    }
    assert!(hit);
    let mut scan = защита::Наблюдатель::default();
    let ids = код(&format!("</think>{}", ЛЕНТА.repeat(16)));
    for i in 1..=ids.len() {
        assert!(scan.шаг(&cfg, &ids[..i], true).is_none());
    }
}
#[test]
fn цитаты_внутри_строки() {
    let a = "Let me run. Let me check. ".repeat(8);
    let b = " ping".repeat(128);
    for (start, end) in [
        ("\"", "\""),
        ("«", "»"),
        ("“", "”"),
        ("'", "'"),
        ("`", "`"),
        ("``", "``"),
    ] {
        for текст in [&a, &b] {
            let фраза = format!("The exact quotation from the task is: {start}{текст}{end}.");
            let mut seq = поток(true, true, true, 4096);
            assert_eq!(прогнать(&mut seq, &код(&фраза)), None, "{start}");
            assert_eq!(
                прогнать(&mut seq, &код(&format!(" {текст}"))),
                Some(FinishReason::Repetition)
            );
        }
    }
    let mut seq = поток(true, true, true, 4096);
    assert_eq!(
        прогнать(&mut seq, &код(&format!("Unclosed \"quote.\n{a}"))),
        Some(FinishReason::Repetition)
    );
}
#[test]
fn чистые_примеры() {
    let cases = [
        String::from(
            "Let me run. Let me go. Let me check. The new result is 34. Let me run. Let me check. Let me do it.",
        ),
        (0..100)
            .map(|i| format!("Let me check case {i}. "))
            .collect(),
        (0..80).map(|i| format!("{i},{}\n", i * i)).collect(),
        format!("```text\n{}\n```\n", ЛЕНТА.repeat(15)),
        (1..=20)
            .map(|_| "> Let me run. Let me go. Let me check.\n")
            .collect(),
        " ping".repeat(20),
    ];
    for text in cases {
        let mut s = поток(true, true, true, 65536);
        assert_eq!(
            прогнать(&mut s, &код(&text)),
            None,
            "{}",
            text.chars().take(50).collect::<String>()
        );
    }
}
