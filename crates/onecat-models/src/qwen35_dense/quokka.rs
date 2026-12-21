// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors

use std::ffi::c_void;

use anyhow::{Context, Result, ensure};
use onecat_ops::{DevicePtr, OnecatDtype, OnecatQuantLayout};
use onecat_weights::LoadedTensor;

const HIDDEN_SIZE: i64 = 5120;

#[derive(Clone, Copy, Debug)]
pub(super) struct QuokkaRelayWeights {
    pub(super) weight: DevicePtr,
    pub(super) bias: DevicePtr,
    pub(super) after_layer: usize,
}

pub(super) fn resolve_quokka_relay<'a>(
    is_quokka: bool,
    get: impl Fn(&str) -> Result<(&'a LoadedTensor, *const c_void)>,
) -> Result<Option<QuokkaRelayWeights>> {
    if !is_quokka {
        return Ok(None);
    }

    let bind = |name: &str, shape: &[i64]| -> Result<DevicePtr> {
        let (meta, ptr) = get(name).with_context(|| format!("Quokka Relay: missing {name}"))?;
        // Relay — полная реплицированная аффинная карта в FP32 на каждом TP rank.
        ensure!(
            meta.shape == shape
                && meta.dtype == OnecatDtype::ONECAT_DTYPE_FP32
                && meta.layout == OnecatQuantLayout::ONECAT_LAYOUT_ROW_MAJOR
                && meta.nbytes == shape.iter().product::<i64>() as u64 * 4
                && meta.replicated
                && !ptr.is_null(),
            "Quokka Relay: {name} must be replicated row-major FP32 {shape:?}; got {meta:?}"
        );
        Ok(DevicePtr::from_raw(ptr))
    };

    Ok(Some(QuokkaRelayWeights {
        weight: bind("relay.weight", &[HIDDEN_SIZE, HIDDEN_SIZE])?,
        bias: bind("relay.bias", &[HIDDEN_SIZE])?,
        after_layer: 43,
    }))
}

// Режим выбирается один раз при загрузке, до захвата CUDA Graph.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum PrefillMode {
    Base,
    Relay,
    Suffix,
    All,
}

impl PrefillMode {
    pub(super) fn resolve(enabled: bool, tp: usize) -> Result<Self> {
        if !enabled || tp != 4 {
            return Ok(Self::Base);
        }
        match std::env::var("LLR_QUOKKA_PREFILL").as_deref() {
            Err(_) | Ok("base") => Ok(Self::Base),
            Ok("relay") => Ok(Self::Relay),
            Ok("suffix") => Ok(Self::Suffix),
            Ok("all") => Ok(Self::All),
            _ => anyhow::bail!("unknown LLR_QUOKKA_PREFILL"),
        }
    }

    pub(super) fn partition(
        self,
        tokens: i32,
        width: i32,
        sequences: i32,
        tp: usize,
        q_len: i32,
        p2p: bool,
    ) -> Self {
        if tokens <= 256
            || tokens % 4 != 0
            || tp != 4
            || width != 5120
            || sequences != 1
            || tokens != q_len
            || !p2p
        {
            return Self::Base;
        }
        self
    }
}

#[cfg(test)]
#[test]
fn quokka_partition_controls() {
    let v = PrefillMode::All;
    for n in [2048, 3392, 5120] {
        assert_eq!(v.partition(n, 5120, 1, 4, n, true), v);
        assert_eq!(v.partition(n, 5120, 1, 4, n, false), PrefillMode::Base);
    }
    for n in [1, 3, 8, 256, 257, 3391] {
        assert_eq!(v.partition(n, 5120, 1, 4, n, true), PrefillMode::Base);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    fn tensor(name: &str, shape: &[i64], offset: u64) -> LoadedTensor {
        LoadedTensor {
            name: name.into(),
            offset,
            nbytes: shape.iter().product::<i64>() as u64 * 4,
            dtype: OnecatDtype::ONECAT_DTYPE_FP32,
            ggml_type: None,
            layout: OnecatQuantLayout::ONECAT_LAYOUT_ROW_MAJOR,
            shape: shape.to_vec(),
            replicated: true,
            global_scale: 1.0,
            quant_group_size: 0,
        }
    }

    fn tensors() -> HashMap<String, LoadedTensor> {
        let weight = tensor("relay.weight", &[5120, 5120], 256);
        let bias = tensor("relay.bias", &[5120], 256 + weight.nbytes);
        [(weight.name.clone(), weight), (bias.name.clone(), bias)].into()
    }

    fn resolve(
        quokka: bool,
        tensors: &HashMap<String, LoadedTensor>,
    ) -> Result<Option<QuokkaRelayWeights>> {
        resolve_quokka_relay(quokka, |name| {
            let meta = tensors.get(name).context("tensor not found")?;
            Ok((meta, meta.offset as usize as *const c_void))
        })
    }

    #[test]
    fn quokka_binds_both_full_fp32_weights_after_block_43() {
        let tensors = tensors();
        let relay = resolve(true, &tensors).unwrap().unwrap();
        assert_eq!(relay.weight.as_u64(), tensors["relay.weight"].offset);
        assert_eq!(relay.bias.as_u64(), tensors["relay.bias"].offset);
        assert_eq!(relay.after_layer, 43);
        // Те же ключи в упаковке обычной модели не активируют Relay.
        assert!(resolve(false, &tensors).unwrap().is_none());
    }

    #[test]
    fn quokka_rejects_missing_relay_tensors() {
        for key in ["relay.weight", "relay.bias"] {
            let mut tensors = tensors();
            tensors.remove(key);
            assert!(
                resolve(true, &tensors)
                    .unwrap_err()
                    .to_string()
                    .contains(key)
            );
        }
    }

    #[test]
    fn quokka_rejects_invalid_relay_metadata() {
        // По отдельности ломаем каждый обязательный атрибут матрицы и смещения.
        for key in ["relay.weight", "relay.bias"] {
            let original = tensors();
            let original_tensor = &original[key];
            let mut wrong_shape = original_tensor.clone();
            wrong_shape.shape[0] /= 2;
            let mut wrong_dtype = original_tensor.clone();
            wrong_dtype.dtype = OnecatDtype::ONECAT_DTYPE_FP16;
            let mut wrong_size = original_tensor.clone();
            wrong_size.nbytes -= 4;
            let mut sharded = original_tensor.clone();
            sharded.replicated = false;
            let mut wrong_layout = original_tensor.clone();
            wrong_layout.layout = OnecatQuantLayout::ONECAT_LAYOUT_NVFP4_RAW;
            let mut null_ptr = original_tensor.clone();
            null_ptr.offset = 0;
            for invalid in [
                wrong_shape,
                wrong_dtype,
                wrong_size,
                sharded,
                wrong_layout,
                null_ptr,
            ] {
                let mut tensors = original.clone();
                tensors.insert(key.into(), invalid);
                assert!(
                    resolve(true, &tensors)
                        .unwrap_err()
                        .to_string()
                        .contains(key)
                );
            }
        }
    }
}
