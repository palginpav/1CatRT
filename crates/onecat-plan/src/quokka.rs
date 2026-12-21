// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Matilda Quokka 1. В этом профиле граница и геометрия фиксированы опубликованными весами.
use crate::{LayerKind, ModelConfig, ModelFamily, QuantScheme};
use anyhow::{Result, ensure};
use serde_json::Value;
use std::path::Path;

const BASE_CONTEXT: usize = 262144;
const YARN_CONTEXT: usize = 1048576;

impl ModelConfig {
    /// Quokka использует блоки Qwen3.5 и обязательный переход FP32.
    pub fn is_quokka(&self) -> bool {
        self.architecture
            .eq_ignore_ascii_case("QuokkaForConditionalGeneration")
            || self.architecture.eq_ignore_ascii_case("QuokkaForCausalLM")
    }

    /// Только профили, которые разрешены для внешней упаковки в .1cw.
    pub fn is_quokka_pack(&self) -> bool {
        self.is_quokka() && matches!(self.quant_scheme, QuantScheme::W8A16 | QuantScheme::W4A16)
    }

    pub fn validate_quokka_pack(&self, pack_dir: &Path, mtp_steps: usize) -> Result<()> {
        if !self.is_quokka() {
            return Ok(());
        }
        ensure!(
            !self.has_dflash2 && !crate::pack_has_dflash2(pack_dir),
            "Quokka: DFlash2 не поддерживается"
        );
        if self.is_quokka_pack() {
            let probe =
                crate::accel::probe_onecw_pack(pack_dir).filter(|probe| probe.arena_bytes > 0);
            let Some(probe) = probe else {
                anyhow::bail!("Quokka: профиль требует готовую .1cw упаковку");
            };
            ensure!(
                !probe.drafters.has_dspark,
                "Quokka: DSpark не поддерживается"
            );
            if mtp_steps > 0 {
                ensure!(
                    self.mtp_num_hidden_layers == 1 && probe.has_quokka_mtp,
                    "Quokka: отсутствуют полные веса родной MTP в .1cw"
                );
            }
        } else {
            ensure!(mtp_steps == 0, "Quokka BF16 требует --mtp-steps 0");
        }
        Ok(())
    }
}

pub(crate) fn настроить(
    c: &mut ModelConfig,
    root: &Value,
    text: &Value,
    тип: &str,
) -> Result<()> {
    if c.is_quokka()
        || тип == "quokka"
        || root.get("llr_quokka_pack").is_some()
        || root.get("relay_after_layer").is_some()
        || text.get("relay_after_layer").is_some()
    {
        проверить(c, root, text)?;
        match root.get("llr_quokka_pack") {
            None => {
                ensure!(
                    c.max_position_embeddings <= BASE_CONTEXT,
                    "Quokka BF16: окно до {BASE_CONTEXT}"
                );
                // Исходный BF16 pack не содержит родной MTP.
                c.mtp_num_hidden_layers = 0;
            }
            Some(marker) => {
                ensure!(
                    root.get("quantization_config").is_none()
                        && text.get("quantization_config").is_none(),
                    "Quokka: требуется готовая .1cw упаковка без quantization_config"
                );
                (c.quant_scheme, c.quant_bits_per_weight) = match marker.as_str() {
                    Some("a8g16") => (QuantScheme::W8A16, 10.0),
                    Some("a4g32-i8g32") => (QuantScheme::W4A16, 6.037931),
                    _ => anyhow::bail!("Quokka: неподдерживаемый llr_quokka_pack"),
                };
                ensure!(
                    c.mtp_num_hidden_layers == 1,
                    "Quokka: готовый pack требует один слой родной MTP"
                );
                проверить_окно(c, text)?;
            }
        }
    }
    Ok(())
}

fn проверить(c: &ModelConfig, root: &Value, text: &Value) -> Result<()> {
    ensure!(
        c.is_quokka() && c.family == ModelFamily::Qwen35Dense && c.num_experts == 0,
        "Quokka: нераспознанная архитектура Relay"
    );
    let граница = text
        .get("relay_after_layer")
        .or_else(|| root.get("relay_after_layer"));
    ensure!(
        граница.and_then(Value::as_u64) == Some(43)
            && root
                .get("relay_after_layer")
                .is_none_or(|x| x.as_u64() == Some(43)),
        "Quokka: нужен Relay после блока 43"
    );
    ensure!(
        c.hidden_size == 5120
            && c.intermediate_size == 17408
            && c.num_hidden_layers == 96
            && c.num_attention_heads == 24
            && c.num_key_value_heads == 4
            && c.head_dim == 256
            && c.vocab_size == 248320
            && c.attn_output_gate
            && c.gemma_rms_norm
            && c.rotary_dim == 64
            && c.linear_num_key_heads == 16
            && c.linear_num_value_heads == 48
            && c.linear_key_head_dim == 128
            && c.linear_value_head_dim == 128
            && c.linear_conv_kernel_dim == 4
            && c.loop_extra_kv_layers == 0,
        "Quokka: несовместимая геометрия"
    );
    ensure!(
        c.layer_types.len() == 96
            && c.layer_types.iter().enumerate().all(|(i, &t)| t
                == if i % 4 == 3 {
                    LayerKind::FullAttention
                } else {
                    LayerKind::LinearAttention
                }),
        "Quokka: неверный порядок GDN и полного внимания"
    );
    ensure!(
        c.quant_scheme == QuantScheme::Fp16,
        "Quokka: поддерживается исходный BF16 с исполнением в FP16"
    );
    Ok(())
}

fn проверить_окно(c: &ModelConfig, text: &Value) -> Result<()> {
    let rope = text
        .get("rope_parameters")
        .or_else(|| text.get("rope_scaling"));
    let rope_type = rope
        .and_then(|r| r.get("rope_type"))
        .and_then(Value::as_str);
    ensure!(
        c.rope_theta == 10_000_000.0 && c.partial_rotary_factor == 0.25,
        "Quokka: исходные параметры RoPE обязательны"
    );
    if c.max_position_embeddings > BASE_CONTEXT || rope_type == Some("yarn") {
        ensure!(
            c.max_position_embeddings <= YARN_CONTEXT
                && rope_type == Some("yarn")
                && c.yarn_factor == 4.0
                && c.yarn_original_max_position_embeddings == BASE_CONTEXT,
            "Quokka: расширенное окно требует YaRN factor=4, original_max_position_embeddings={BASE_CONTEXT}"
        );
    } else {
        ensure!(
            matches!(rope_type, None | Some("default")) && c.yarn_factor == 1.0,
            "Quokka: неверные параметры RoPE исходного окна"
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    #[test]
    fn quokka_граница_и_формат() {
        let v = json!({"architectures":["QuokkaForConditionalGeneration"],"model_type":"quokka",
            "hidden_size":5120,"num_hidden_layers":96,"full_attention_interval":4,
            "head_dim":256,"relay_after_layer":43,"mtp_num_hidden_layers":1,"attn_output_gate":true});
        let c = ModelConfig::from_json_value(&v).unwrap();
        assert!(c.is_quokka());
        assert_eq!(c.mtp_num_hidden_layers, 0);
        assert_eq!(c.layer_types[43], LayerKind::FullAttention);
        for (k, x) in [
            ("relay_after_layer", json!(44)),
            ("relay_after_layer", Value::Null),
            ("architectures", json!(["Qwen3_5ForCausalLM"])),
            ("num_hidden_layers", json!(64)),
            ("linear_num_key_heads", json!(8)),
            ("hidden_size", json!(4096)),
        ] {
            let mut bad = v.clone();
            bad[k] = x;
            assert!(ModelConfig::from_json_value(&bad).is_err(), "{k}");
        }
    }

    fn упаковка(profile: &str, extended: bool) -> Value {
        let mut v = json!({"architectures":["QuokkaForConditionalGeneration"],"model_type":"quokka",
            "hidden_size":5120,"num_hidden_layers":96,"full_attention_interval":4,
            "head_dim":256,"relay_after_layer":43,"mtp_num_hidden_layers":1,"attn_output_gate":true,
            "llr_quokka_pack":profile,"max_position_embeddings":262144,
            "rope_parameters":{"rope_type":"default","rope_theta":10000000,"partial_rotary_factor":0.25}});
        if extended {
            v["max_position_embeddings"] = json!(1048576);
            v["rope_parameters"]["rope_type"] = json!("yarn");
            v["rope_parameters"]["factor"] = json!(4.0);
            v["rope_parameters"]["original_max_position_embeddings"] = json!(262144);
        }
        v
    }

    #[test]
    fn quokka_готовые_профили_и_yarn() {
        for (profile, scheme) in [
            ("a8g16", QuantScheme::W8A16),
            ("a4g32-i8g32", QuantScheme::W4A16),
        ] {
            for extended in [false, true] {
                let c = ModelConfig::from_json_value(&упаковка(profile, extended)).unwrap();
                assert_eq!(c.quant_scheme, scheme);
                assert_eq!(c.mtp_num_hidden_layers, 1);
                assert_eq!(c.rope_theta, 10_000_000.0);
                assert_eq!(
                    c.max_position_embeddings,
                    if extended { 1048576 } else { 262144 }
                );
                assert_eq!(c.yarn_factor, if extended { 4.0 } else { 1.0 });
                assert_eq!(
                    c.yarn_original_max_position_embeddings,
                    if extended { 262144 } else { 0 }
                );
            }
        }
    }

    #[test]
    fn quokka_отвергает_неверный_профиль_и_yarn() {
        let v = упаковка("a8g16", true);
        for (key, val) in [
            ("llr_quokka_pack", json!("unknown")),
            ("llr_quokka_pack", Value::Null),
            ("mtp_num_hidden_layers", json!(0)),
            ("max_position_embeddings", json!(1048577)),
            ("quantization_config", json!({"quant_method":"awq"})),
        ] {
            let mut bad = v.clone();
            bad[key] = val;
            assert!(ModelConfig::from_json_value(&bad).is_err(), "{key}");
        }
        for (key, val) in [
            ("rope_type", json!("default")),
            ("factor", json!(3.0)),
            ("original_max_position_embeddings", json!(65536)),
            ("rope_theta", json!(10000)),
        ] {
            let mut bad = v.clone();
            bad["rope_parameters"][key] = val;
            assert!(ModelConfig::from_json_value(&bad).is_err(), "{key}");
        }
        let mut bad = v;
        bad.as_object_mut().unwrap().remove("llr_quokka_pack");
        assert!(ModelConfig::from_json_value(&bad).is_err());
    }
}
