// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Matilda Quokka 1. В этом профиле граница и геометрия фиксированы опубликованными весами.
use crate::{LayerKind, ModelConfig, ModelFamily, QuantScheme};
use anyhow::{Result, ensure};
use serde_json::Value;

impl ModelConfig {
    /// Quokka использует блоки Qwen3.5 и обязательный переход FP32.
    pub fn is_quokka(&self) -> bool {
        self.architecture
            .eq_ignore_ascii_case("QuokkaForConditionalGeneration")
            || self.architecture.eq_ignore_ascii_case("QuokkaForCausalLM")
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
        || root.get("relay_after_layer").is_some()
        || text.get("relay_after_layer").is_some()
    {
        проверить(c, root, text)?;
        // Отдельная голова предсказания Quokka требует собственного декодера.
        c.mtp_num_hidden_layers = 0;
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
            && c.loop_extra_kv_layers == 0
            && c.max_position_embeddings <= 262144,
        "Quokka: несовместимая геометрия или окно"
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
}
