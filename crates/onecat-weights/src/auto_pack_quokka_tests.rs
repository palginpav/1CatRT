// SPDX-License-Identifier: LicenseRef-MITNC-1.0
use super::*;

// Полноразмерный Relay, уменьшенные прочие тензоры для CPU-проверки упаковщика.
fn quokka_fixture(dir: &Path) -> Vec<u8> {
    fs::create_dir_all(dir).unwrap();
    let cfg = json!({
        "architectures": ["QuokkaForConditionalGeneration"], "model_type": "quokka",
        "num_hidden_layers": 96, "hidden_size": 5120, "relay_after_layer": 43,
        "num_attention_heads": 4, "num_key_value_heads": 4, "head_dim": 2,
        "tie_word_embeddings": false, "attn_output_gate": true
    });
    fs::write(dir.join("config.json"), serde_json::to_vec(&cfg).unwrap()).unwrap();
    let mut t = Vec::<(String, Vec<usize>)>::new();
    t.push(("model.embed_tokens.weight".into(), vec![4, 8]));
    t.push(("model.norm.weight".into(), vec![8]));
    t.push(("lm_head.weight".into(), vec![4, 8]));
    for i in 0..96 {
        for (suffix, shape) in [
            ("input_layernorm.weight", vec![8]),
            ("post_attention_layernorm.weight", vec![8]),
            ("self_attn.q_proj.weight", vec![16, 8]),
            ("self_attn.k_proj.weight", vec![8, 8]),
            ("self_attn.v_proj.weight", vec![8, 8]),
            ("self_attn.o_proj.weight", vec![8, 8]),
            ("mlp.gate_proj.weight", vec![8, 8]),
            ("mlp.up_proj.weight", vec![8, 8]),
            ("mlp.down_proj.weight", vec![8, 8]),
        ] {
            t.push((format!("model.layers.{i}.{suffix}"), shape));
        }
    }
    let main = t
        .iter()
        .map(|(name, shape)| {
            (
                name.as_str(),
                "BF16",
                shape.clone(),
                bf16_bytes(&vec![1.0; shape.iter().product()]),
            )
        })
        .collect::<Vec<_>>();
    write_safetensors(&dir.join("model-00001-of-00002.safetensors"), &main);
    let mut relay = vec![0u8; 5120 * 5120 * 4];
    // Три значения, которые потеряют биты при преобразовании FP32 → FP16.
    for (idx, bits) in [
        (0, 0x3f800001u32),
        (5120 * 17 + 3, 0x00800001),
        (5120 * 5120 - 1, 0x40000001),
    ] {
        relay[4 * idx..4 * idx + 4].copy_from_slice(&bits.to_le_bytes());
    }
    let bias = f32_bytes(&vec![1.0000001; 5120]);
    write_safetensors(
        &dir.join("model-00002-of-00002.safetensors"),
        &[
            ("model.relay.weight", "F32", vec![5120, 5120], relay.clone()),
            ("model.relay.bias", "F32", vec![5120], bias),
        ],
    );
    write_safetensors(
        &dir.join("image_tower.safetensors"),
        &[(
            "model.image_tower.patch_embed.proj.weight",
            "BF16",
            vec![2, 1, 2, 2, 2],
            bf16_bytes(&[1.0; 16]),
        )],
    );
    let mut index: serde_json::Map<String, Value> = main
        .iter()
        .map(|(name, _, _, _)| ((*name).into(), json!("model-00001-of-00002.safetensors")))
        .collect();
    for name in ["model.relay.weight", "model.relay.bias"] {
        index.insert(name.into(), json!("model-00002-of-00002.safetensors"));
    }
    index.insert(
        "model.image_tower.patch_embed.proj.weight".into(),
        json!("image_tower.safetensors"),
    );
    fs::write(
        dir.join("model.safetensors.index.json"),
        serde_json::to_vec(&json!({"weight_map": index})).unwrap(),
    )
    .unwrap();
    relay
}

#[test]
fn quokka_pack_relay_fp32_prefix_tp4() {
    let tmp = TempDirGuard::new("quokka_tp4");
    let model = tmp.0.join("model");
    let relay = quokka_fixture(&model);
    let out = tmp.0.join("pack");
    let summary = pack_hf_safetensors_to_onecw(&model, &out, 4, 1, false, true).unwrap();
    assert_eq!(summary.model_arch, "QuokkaForConditionalGeneration");
    assert!(!summary.has_mtp);
    let rank0 = OnecwFile::open(&out.join("rank0.1cw")).unwrap();
    for rank in 0..4 {
        let file = OnecwFile::open(&out.join(format!("rank{rank}.1cw"))).unwrap();
        for (name, shape) in [
            ("relay.weight", vec![5120, 5120]),
            ("relay.bias", vec![5120]),
        ] {
            let tm = file
                .tensor(name)
                .expect("Quokka Relay должен существовать на каждом rank");
            let tm0 = rank0.tensor(name).unwrap();
            assert_eq!(tm.shape, shape);
            assert_eq!(tm.dtype, "fp32");
            assert_eq!(tm.layout, "row_major");
            assert!(tm.replicated);
            assert_eq!(tm.offset, tm0.offset);
            assert!(tm.offset + tm.nbytes <= file.manifest().replicated_bytes);
            assert_eq!(tm.nbytes, shape.iter().product::<i64>() as u64 * 4);
            if rank > 0 {
                // GPU получит префикс rank0 без повторного чтения файла.
                assert!(file.read_tensor_bytes(name).unwrap().is_none());
            }
        }
        let patch = file.tensor("visual.patch_embed.proj.weight").unwrap();
        assert_eq!(patch.shape, vec![2, 8]);
        assert!(patch.replicated);
        assert_eq!(patch.dtype, "fp16");
        assert!(!file.has_tensor("model.image_tower.patch_embed.proj.weight"));
    }
    assert_eq!(
        rank0.read_tensor_bytes("relay.weight").unwrap().unwrap(),
        relay
    );
    assert_eq!(
        rank0.read_tensor_bytes("relay.bias").unwrap().unwrap(),
        f32_bytes(&vec![1.0000001; 5120])
    );
}

#[test]
fn quokka_pack_rejects_wrong_relay_layer() {
    let tmp = TempDirGuard::new("quokka_bad_layer");
    let model = tmp.0.join("model");
    quokka_fixture(&model);
    let cfg_path = model.join("config.json");
    let mut cfg: Value = serde_json::from_slice(&fs::read(&cfg_path).unwrap()).unwrap();
    cfg["relay_after_layer"] = json!(44);
    fs::write(&cfg_path, serde_json::to_vec(&cfg).unwrap()).unwrap();
    let err =
        pack_hf_safetensors_to_onecw(&model, &tmp.0.join("pack"), 4, 1, false, true).unwrap_err();
    assert!(err.to_string().contains("relay_after_layer"), "{err:#}");
}

#[test]
fn quokka_rejects_wrong_relay_dtype_shape_and_absence() {
    let tmp = TempDirGuard::new("quokka_bad_tensor");
    let model = tmp.0.join("model");
    let relay = quokka_fixture(&model);
    let shard = model.join("model-00002-of-00002.safetensors");
    let pack = || pack_hf_safetensors_to_onecw(&model, &tmp.0.join("pack"), 4, 1, false, true);

    // Форма bias верна, тип отличается: преобразовывать BF16 в F32 здесь запрещено.
    write_safetensors(
        &shard,
        &[
            ("model.relay.weight", "F32", vec![5120, 5120], relay.clone()),
            (
                "model.relay.bias",
                "BF16",
                vec![5120],
                bf16_bytes(&vec![1.0; 5120]),
            ),
        ],
    );
    let err = pack().unwrap_err().to_string();
    assert!(
        err.contains("model.relay.bias") && err.contains("F32"),
        "{err}"
    );

    // Тип weight верен, форма неверна.
    write_safetensors(
        &shard,
        &[
            (
                "model.relay.weight",
                "F32",
                vec![5120],
                f32_bytes(&vec![1.0; 5120]),
            ),
            (
                "model.relay.bias",
                "F32",
                vec![5120],
                f32_bytes(&vec![1.0; 5120]),
            ),
        ],
    );
    let err = pack().unwrap_err().to_string();
    assert!(
        err.contains("model.relay.weight") && err.contains("5120, 5120"),
        "{err}"
    );

    // Отсутствие bias и в самом shard, и в индексе не должно стать неявным нулевым смещением.
    write_safetensors(
        &shard,
        &[("model.relay.weight", "F32", vec![5120, 5120], relay)],
    );
    let index_path = model.join("model.safetensors.index.json");
    let mut index: Value = serde_json::from_slice(&fs::read(&index_path).unwrap()).unwrap();
    index["weight_map"]
        .as_object_mut()
        .unwrap()
        .remove("model.relay.bias");
    fs::write(&index_path, serde_json::to_vec(&index).unwrap()).unwrap();
    let err = pack().unwrap_err().to_string();
    assert!(
        err.contains("missing required Relay tensor") && err.contains("model.relay.bias"),
        "{err}"
    );
}

#[test]
fn quokka_causal_lm_skips_prediction_head_and_replicates_without_dedup() {
    let tmp = TempDirGuard::new("quokka_mtp");
    let model = tmp.0.join("model");
    let relay = quokka_fixture(&model);
    let cfg_path = model.join("config.json");
    let mut cfg: Value = serde_json::from_slice(&fs::read(&cfg_path).unwrap()).unwrap();
    cfg["architectures"] = json!(["qUOkkaForCausalLM"]);
    cfg["mtp_num_hidden_layers"] = json!(1);
    fs::write(&cfg_path, serde_json::to_vec(&cfg).unwrap()).unwrap();
    // Отдельный shard со встроенной prediction_head присутствует в общем индексе.
    write_safetensors(
        &model.join("prediction_head.safetensors"),
        &[(
            "mtp.fc.weight",
            "BF16",
            vec![8, 16],
            bf16_bytes(&[1.0; 128]),
        )],
    );
    let index_path = model.join("model.safetensors.index.json");
    let mut index: Value = serde_json::from_slice(&fs::read(&index_path).unwrap()).unwrap();
    index["weight_map"]["mtp.fc.weight"] = json!("prediction_head.safetensors");
    fs::write(&index_path, serde_json::to_vec(&index).unwrap()).unwrap();
    let out = tmp.0.join("pack");
    let summary = pack_hf_safetensors_to_onecw(&model, &out, 2, 1, false, false).unwrap();
    assert!(!summary.has_mtp);
    for rank in 0..2 {
        let file = OnecwFile::open(&out.join(format!("rank{rank}.1cw"))).unwrap();
        assert!(
            !file
                .tensor_names()
                .iter()
                .any(|key| key.starts_with("mtp."))
        );
        assert_eq!(
            file.read_tensor_bytes("relay.weight").unwrap().unwrap(),
            relay
        );
        assert_eq!(
            file.read_tensor_bytes("relay.bias").unwrap().unwrap(),
            f32_bytes(&vec![1.0000001; 5120])
        );
    }
}

#[test]
fn quokka_keys_are_ignored_by_normal_qwen_dense_packer() {
    let tmp = TempDirGuard::new("quokka_qwen_regression");
    let model = tmp.0.join("model");
    quokka_fixture(&model);
    let cfg_path = model.join("config.json");
    let mut cfg: Value = serde_json::from_slice(&fs::read(&cfg_path).unwrap()).unwrap();
    cfg["architectures"] = json!(["Qwen3_5ForConditionalGeneration"]);
    cfg["model_type"] = json!("qwen3_5");
    fs::write(&cfg_path, serde_json::to_vec(&cfg).unwrap()).unwrap();
    let out = tmp.0.join("pack");
    let summary = pack_hf_safetensors_to_onecw(&model, &out, 2, 1, false, true).unwrap();
    assert_eq!(summary.model_arch, "Qwen3_5ForConditionalGeneration");
    let file = OnecwFile::open(&out.join("rank0.1cw")).unwrap();
    assert!(!file.has_tensor("relay.weight"));
    assert!(!file.has_tensor("relay.bias"));
    assert!(!file.has_tensor("visual.patch_embed.proj.weight"));
    assert!(file.has_tensor("layers.43.self_attn.qkv_gate_proj.weight"));
}
