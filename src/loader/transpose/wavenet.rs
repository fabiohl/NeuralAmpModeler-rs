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

        // 1. Rechannel projection: Transposes [Output Channels][Input Channels] -> [Input][Output].
        let size = ch.checked_mul(in_ch).ok_or_else(|| {
            ModelError::new(
                NamErrorCode::ModelBuildFailed,
                format!("Rechannel weights size overflow in layer {li}"),
            )
        })?;
        ensure_capacity(
            &data.weights,
            cursor,
            size,
            format!("Array {li} Rechannel Weights"),
        )?;
        let raw = &data.weights[cursor..cursor + size];
        for in_c in 0..in_ch {
            for out_c in 0..ch {
                out_weights.push(raw[out_c * in_ch + in_c]);
            }
        }
        cursor = cursor.checked_add(size).ok_or_else(|| {
            ModelError::new(
                NamErrorCode::ModelBuildFailed,
                format!("Cursor overflow after rechannel weights in layer {li}"),
            )
        })?;

        // 2. Dilated Conv1D Layers & Interleaved-4 Reordering
        for (di, _) in dilations.iter().enumerate() {
            let k = layer_ks[di];
            // Re-indexes Conv1D weights into Interleaved-4 channel blocks (4-wide SIMD vectors).
            let size = conv_out_ch
                .checked_mul(ch)
                .and_then(|x| x.checked_mul(k))
                .ok_or_else(|| {
                    ModelError::new(
                        NamErrorCode::ModelBuildFailed,
                        format!("Conv1D weights size overflow in layer {li} dilation {di}"),
                    )
                })?;
            ensure_capacity(
                &data.weights,
                cursor,
                size,
                format!("Array {li} Layer {di} Conv1D Weights"),
            )?;
            let raw = &data.weights[cursor..cursor + size];
            let num_blocks = conv_out_ch.div_ceil(4);
            for b in 0..num_blocks {
                for ki in 0..k {
                    for in_c in 0..ch {
                        for lane in 0..4 {
                            let out_c = b * 4 + lane;
                            if out_c < conv_out_ch {
                                out_weights.push(raw[(out_c * ch + in_c) * k + ki]);
                            } else {
                                out_weights.push(0.0);
                            }
                        }
                    }
                }
            }
            cursor = cursor.checked_add(size).ok_or_else(|| {
                ModelError::new(
                    NamErrorCode::ModelBuildFailed,
                    format!("Cursor overflow after Conv1D weights in layer {li} dilation {di}"),
                )
            })?;

            // Conv1D filter additive bias vector.
            ensure_capacity(
                &data.weights,
                cursor,
                conv_out_ch,
                format!("Array {li} Layer {di} Conv1D Bias"),
            )?;
            out_weights.extend_from_slice(&data.weights[cursor..cursor + conv_out_ch]);
            cursor = cursor.checked_add(conv_out_ch).ok_or_else(|| {
                ModelError::new(
                    NamErrorCode::ModelBuildFailed,
                    format!("Cursor overflow after Conv1D bias in layer {li} dilation {di}"),
                )
            })?;

            // Input Mixin projection: Linear mapping from conditioning state to channel dimension.
            let size = ch.checked_mul(cond_ch).ok_or_else(|| {
                ModelError::new(
                    NamErrorCode::ModelBuildFailed,
                    format!("Input Mixin weights size overflow in layer {li} dilation {di}"),
                )
            })?;
            ensure_capacity(
                &data.weights,
                cursor,
                size,
                format!("Array {li} Layer {di} Input Mixin Weights"),
            )?;
            let raw = &data.weights[cursor..cursor + size];
            for in_c in 0..cond_ch {
                for out_c in 0..ch {
                    out_weights.push(raw[out_c * cond_ch + in_c]);
                }
            }
            cursor = cursor.checked_add(size).ok_or_else(|| {
                ModelError::new(
                    NamErrorCode::ModelBuildFailed,
                    format!("Cursor overflow after Input Mixin in layer {li} dilation {di}"),
                )
            })?;

            // 1x1 Pointwise Convolution: Linear channel-mixing matrix across residual features.
            let size = ch.checked_mul(ch).ok_or_else(|| {
                ModelError::new(
                    NamErrorCode::ModelBuildFailed,
                    format!("1x1 weights size overflow in layer {li} dilation {di}"),
                )
            })?;
            ensure_capacity(
                &data.weights,
                cursor,
                size,
                format!("Array {li} Layer {di} 1x1 Weights"),
            )?;
            let raw = &data.weights[cursor..cursor + size];
            for in_c in 0..ch {
                for out_c in 0..ch {
                    out_weights.push(raw[out_c * ch + in_c]);
                }
            }
            cursor = cursor.checked_add(size).ok_or_else(|| {
                ModelError::new(
                    NamErrorCode::ModelBuildFailed,
                    format!("Cursor overflow after 1x1 weights in layer {li} dilation {di}"),
                )
            })?;

            // 1x1 Pointwise Convolution additive bias vector.
            ensure_capacity(
                &data.weights,
                cursor,
                ch,
                format!("Array {li} Layer {di} 1x1 Bias"),
            )?;
            out_weights.extend_from_slice(&data.weights[cursor..cursor + ch]);
            cursor = cursor.checked_add(ch).ok_or_else(|| {
                ModelError::new(
                    NamErrorCode::ModelBuildFailed,
                    format!("Cursor overflow after 1x1 bias in layer {li} dilation {di}"),
                )
            })?;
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
            // Dense head projection: [OUT][IN] -> [IN][OUT].
            let size = head_ch.checked_mul(ch).ok_or_else(|| {
                ModelError::new(
                    NamErrorCode::ModelBuildFailed,
                    format!("Head Rechannel weights size overflow in layer {li}"),
                )
            })?;
            ensure_capacity(
                &data.weights,
                cursor,
                size,
                format!("Array {li} Head Rechannel Weights"),
            )?;
            let raw = &data.weights[cursor..cursor + size];
            for in_c in 0..ch {
                for out_c in 0..head_ch {
                    out_weights.push(raw[out_c * ch + in_c]);
                }
            }
            cursor = cursor.checked_add(size).ok_or_else(|| {
                ModelError::new(
                    NamErrorCode::ModelBuildFailed,
                    format!("Cursor overflow after Head Rechannel weights in layer {li}"),
                )
            })?;
        } else {
            // Conv1D head: [OUT][IN][K] -> Interleaved-4 `[block, tap, in, lane]`.
            let size = head_ch
                .checked_mul(ch)
                .and_then(|x| x.checked_mul(head_k))
                .ok_or_else(|| {
                    ModelError::new(
                        NamErrorCode::ModelBuildFailed,
                        format!("Head Conv1D weights size overflow in layer {li}"),
                    )
                })?;
            ensure_capacity(
                &data.weights,
                cursor,
                size,
                format!("Array {li} Head Conv1D Weights"),
            )?;
            let raw = &data.weights[cursor..cursor + size];
            let num_blocks = head_ch.div_ceil(4);
            for b in 0..num_blocks {
                for ki in 0..head_k {
                    for in_c in 0..ch {
                        for lane in 0..4 {
                            let out_c = b * 4 + lane;
                            if out_c < head_ch {
                                out_weights.push(raw[(out_c * ch + in_c) * head_k + ki]);
                            } else {
                                out_weights.push(0.0);
                            }
                        }
                    }
                }
            }
            cursor = cursor.checked_add(size).ok_or_else(|| {
                ModelError::new(
                    NamErrorCode::ModelBuildFailed,
                    format!("Cursor overflow after Head Conv1D weights in layer {li}"),
                )
            })?;
        }

        // Head Rechannel additive bias vector (defaults to true only on the last layer array).
        let is_last_layer = li + 1 == data.config.layers.len();
        if layer_cfg.head_bias.unwrap_or(is_last_layer) {
            ensure_capacity(
                &data.weights,
                cursor,
                head_ch,
                format!("Array {li} Head Rechannel Bias"),
            )?;
            out_weights.extend_from_slice(&data.weights[cursor..cursor + head_ch]);
            cursor = cursor.checked_add(head_ch).ok_or_else(|| {
                ModelError::new(
                    NamErrorCode::ModelBuildFailed,
                    format!("Cursor overflow after Head Rechannel bias in layer {li}"),
                )
            })?;
        }
    }

    // Trailing weights (e.g., final output scalar post-gain or head projection parameters).
    if cursor < data.weights.len() {
        out_weights.extend_from_slice(&data.weights[cursor..]);
    }

    Ok(out_weights)
}
