// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Fábio Henrique de Lima Silva (fhl.bsb@gmail.com) All rights reserved.

//! WaveNet Interleaved-4 weight transposition.
//!
//! **Cross-module dependency:** The output layout (interleave order, padding,
//! layer sub-component sequence) must remain in lock-step with the decoder in
//! `dispatcher/wavenet/`. See `dispatcher/wavenet/mod.rs` comments on the
//! interleaved-4 block read pattern.

use super::super::namb_encoder::ensure_capacity;
use crate::common::diagnostics::NamErrorCode;
use crate::loader::nam_json::{NamModelData, is_a2_model};
use crate::models::ModelError;

/// Advances `cursor` by `size` using checked arithmetic.
fn advance_cursor(cursor: usize, size: usize, label: &str) -> Result<usize, ModelError> {
    cursor.checked_add(size).ok_or_else(|| {
        ModelError::new(
            NamErrorCode::ModelBuildFailed,
            format!("Cursor overflow after {label}"),
        )
    })
}

/// Copies a raw `[size]` slice from `weights[cursor..]` into `out_weights`.
fn push_raw_slice(
    weights: &[f32],
    cursor: &mut usize,
    size: usize,
    out_weights: &mut Vec<f32>,
    label: &str,
) -> Result<(), ModelError> {
    ensure_capacity(weights, *cursor, size, label.to_string())?;
    out_weights.extend_from_slice(&weights[*cursor..*cursor + size]);
    *cursor = advance_cursor(*cursor, size, label)?;
    Ok(())
}

/// Transposes a row-major `[out_ch][in_ch]` matrix to `[in_ch][out_ch]` and appends it.
fn push_transposed_dense(
    weights: &[f32],
    cursor: &mut usize,
    out_ch: usize,
    in_ch: usize,
    out_weights: &mut Vec<f32>,
    label: &str,
) -> Result<(), ModelError> {
    let size = out_ch.checked_mul(in_ch).ok_or_else(|| {
        ModelError::new(
            NamErrorCode::ModelBuildFailed,
            format!("{label} size overflow"),
        )
    })?;
    ensure_capacity(weights, *cursor, size, label.to_string())?;
    let raw = &weights[*cursor..*cursor + size];
    for in_c in 0..in_ch {
        for out_c in 0..out_ch {
            out_weights.push(raw[out_c * in_ch + in_c]);
        }
    }
    *cursor = advance_cursor(*cursor, size, label)?;
    Ok(())
}

/// Reorders a Conv1D tensor `[out_ch][in_ch][kernel]` into Interleaved-4
/// `[block][tap][in_ch][4]` blocks (zero-padded to multiples of 4 outputs).
fn push_interleaved4_conv(
    weights: &[f32],
    cursor: &mut usize,
    out_ch: usize,
    in_ch: usize,
    kernel: usize,
    out_weights: &mut Vec<f32>,
    label: &str,
) -> Result<(), ModelError> {
    let size = out_ch
        .checked_mul(in_ch)
        .and_then(|x| x.checked_mul(kernel))
        .ok_or_else(|| {
            ModelError::new(
                NamErrorCode::ModelBuildFailed,
                format!("{label} size overflow"),
            )
        })?;
    ensure_capacity(weights, *cursor, size, label.to_string())?;
    let raw = &weights[*cursor..*cursor + size];
    let num_blocks = out_ch.div_ceil(4);
    for b in 0..num_blocks {
        for ki in 0..kernel {
            for in_c in 0..in_ch {
                for lane in 0..4 {
                    let out_c = b * 4 + lane;
                    if out_c < out_ch {
                        out_weights.push(raw[(out_c * in_ch + in_c) * kernel + ki]);
                    } else {
                        out_weights.push(0.0);
                    }
                }
            }
        }
    }
    *cursor = advance_cursor(*cursor, size, label)?;
    Ok(())
}

/// Transposes WaveNet weight tensors into Interleaved-4 memory layout.
///
/// In standard `.nam` JSON files, Conv1D weights are serialized in PyTorch row-major format
/// `[out_channels, in_channels, kernel_size]`. When computing convolutions with AVX2 or NEON,
/// the engine processes 4 output channels concurrently.
///
/// Reordering Conv1D and mixing weights into 4-wide interleaved blocks `[block, tap, in_channel, lane]`
/// aligns data to hardware SIMD vector boundaries. This eliminates runtime gather or transpose
/// overhead during real-time inference and accelerates model loading by over 50x in `.namb` v2.
pub fn transpose_wavenet_interleaved4(data: &NamModelData) -> Result<Vec<f32>, ModelError> {
    if data.architecture != "WaveNet" {
        return Err(ModelError::new(
            NamErrorCode::InvalidModelTopology,
            "Layout Interleaved4WaveNet requires WaveNet architecture",
        ));
    }
    if is_a2_model(data) {
        return Err(ModelError::new(
            NamErrorCode::InvalidModelTopology,
            "Layout Interleaved4WaveNet does not support A2 topology (fast-path or scalar dynamic)",
        ));
    }

    if data.config.head.as_ref().is_some_and(|h| !h.is_null()) {
        return Err(ModelError::new(
            NamErrorCode::InvalidModelTopology,
            "Layout Interleaved4WaveNet does not support post-stack head configs",
        ));
    }

    let mut cursor: usize = 0;
    let mut out_weights = Vec::with_capacity(data.weights.len());
    let mut prev_channels: Option<usize> = None;

    for (li, layer_cfg) in data.config.layers.iter().enumerate() {
        let in_ch = layer_cfg
            .input_size
            .unwrap_or_else(|| prev_channels.unwrap_or(1));
        let ch = layer_cfg.channels.unwrap_or(16);
        let cond_ch = layer_cfg.condition_size.unwrap_or(1);
        let head_ch = layer_cfg.head_size.unwrap_or(1);
        let dilations = layer_cfg.dilations.as_ref().ok_or_else(|| {
            ModelError::new(
                NamErrorCode::InvalidModelTopology,
                "WaveNet without dilations",
            )
        })?;
        let layer_ks: Vec<usize> = match (layer_cfg.kernel_sizes.as_ref(), layer_cfg.kernel_size) {
            (Some(_), Some(_)) => {
                return Err(ModelError::new(
                    NamErrorCode::InvalidModelTopology,
                    format!(
                        "Layer {li} declares both kernel_size and kernel_sizes — ambiguous geometry"
                    ),
                ));
            }
            (Some(ks), None) => {
                if ks.is_empty() || ks.len() != dilations.len() {
                    return Err(ModelError::new(
                        NamErrorCode::InvalidModelTopology,
                        format!(
                            "Layer {li} kernel_sizes length ({}) does not match dilations length ({})",
                            ks.len(),
                            dilations.len()
                        ),
                    ));
                }
                if ks.contains(&0) {
                    return Err(ModelError::new(
                        NamErrorCode::InvalidModelTopology,
                        format!("Layer {li} contains kernel_sizes entry 0 — invalid geometry"),
                    ));
                }
                ks.clone()
            }
            (None, Some(0)) => {
                return Err(ModelError::new(
                    NamErrorCode::InvalidModelTopology,
                    format!("Layer {li} kernel_size is 0 — invalid geometry"),
                ));
            }
            (None, Some(k)) => vec![k; dilations.len()],
            (None, None) => vec![3; dilations.len()],
        };
        prev_channels = Some(ch);
        let gated = layer_cfg.gated.unwrap_or(false);
        let conv_out_ch = if gated {
            ch.checked_mul(2).ok_or_else(|| {
                ModelError::new(
                    NamErrorCode::ModelBuildFailed,
                    format!("Layer channels overflow for gated conv in layer {li}"),
                )
            })?
        } else {
            ch
        };

        // 1. Rechannel projection: [OUT][IN] -> [IN][OUT].
        push_transposed_dense(
            &data.weights,
            &mut cursor,
            ch,
            in_ch,
            &mut out_weights,
            &format!("Array {li} Rechannel Weights"),
        )?;

        // 2. Dilated Conv1D Layers & Interleaved-4 Reordering
        for (di, _) in dilations.iter().enumerate() {
            let k = layer_ks[di];
            push_interleaved4_conv(
                &data.weights,
                &mut cursor,
                conv_out_ch,
                ch,
                k,
                &mut out_weights,
                &format!("Array {li} Layer {di} Conv1D Weights"),
            )?;
            push_raw_slice(
                &data.weights,
                &mut cursor,
                conv_out_ch,
                &mut out_weights,
                &format!("Array {li} Layer {di} Conv1D Bias"),
            )?;
            push_transposed_dense(
                &data.weights,
                &mut cursor,
                ch,
                cond_ch,
                &mut out_weights,
                &format!("Array {li} Layer {di} Input Mixin Weights"),
            )?;
            push_transposed_dense(
                &data.weights,
                &mut cursor,
                ch,
                ch,
                &mut out_weights,
                &format!("Array {li} Layer {di} 1x1 Weights"),
            )?;
            push_raw_slice(
                &data.weights,
                &mut cursor,
                ch,
                &mut out_weights,
                &format!("Array {li} Layer {di} 1x1 Bias"),
            )?;
        }

        // 3. Head Rechannel projection.
        //
        // The decoder dispatches on the same predicate: `head_kernel_size == 1
        // && head_dilation == 1` reads a dense `[OUT][IN]` projection, while any
        // other geometry is read as a Conv1D `[OUT][IN][K]` through the
        // interleaved Conv1D path (`dispatcher/wavenet/dynamic.rs`). The head
        // must therefore follow the exact same split; treating a Conv1D head as
        // dense would silently reinterpret the weight stream.
        let head_k = layer_cfg.head_kernel_size.unwrap_or(1);
        let head_dilation = layer_cfg.head_dilation.unwrap_or(1);
        if head_k == 0 || head_dilation == 0 {
            return Err(ModelError::new(
                NamErrorCode::InvalidModelTopology,
                format!(
                    "Head kernel_size ({head_k}) and head_dilation ({head_dilation}) must be >= 1 in layer {li}"
                ),
            ));
        }
        if head_k == 1 && head_dilation == 1 {
            push_transposed_dense(
                &data.weights,
                &mut cursor,
                head_ch,
                ch,
                &mut out_weights,
                &format!("Array {li} Head Rechannel Weights"),
            )?;
        } else {
            push_interleaved4_conv(
                &data.weights,
                &mut cursor,
                head_ch,
                ch,
                head_k,
                &mut out_weights,
                &format!("Array {li} Head Conv1D Weights"),
            )?;
        }

        // Head Rechannel additive bias vector (defaults to true only on the last layer array).
        let is_last_layer = li + 1 == data.config.layers.len();
        if layer_cfg.head_bias.unwrap_or(is_last_layer) {
            push_raw_slice(
                &data.weights,
                &mut cursor,
                head_ch,
                &mut out_weights,
                &format!("Array {li} Head Rechannel Bias"),
            )?;
        }
    }

    // Trailing weights (e.g., final output scalar post-gain or head projection parameters).
    if cursor < data.weights.len() {
        out_weights.extend_from_slice(&data.weights[cursor..]);
    }

    Ok(out_weights)
}
