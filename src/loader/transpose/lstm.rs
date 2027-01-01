// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Fábio Henrique de Lima Silva (fhl.bsb@gmail.com) All rights reserved.

//! LSTM Gate-Major weight transposition.
//!
//! **Cross-module dependency:** The output layout must remain in lock-step with
//! the decoder in `crate::loader::dispatcher::lstm` (weight reading order in `weights.rs`,
//! bias/state layout in `static_builder.rs` and `dynamic_builder.rs`).

use crate::common::diagnostics::NamErrorCode;
use crate::loader::nam_json::NamModelData;
use crate::models::ModelError;

/// Transposes LSTM weight tensors into Gate-Major memory layout.
///
/// Re-indexes raw weights from `[4, H, IH]` row-major format into `[4, IH, H]` column-major
/// layout to enable contiguous SIMD vectorization during real-time fused matrix-vector operations.
pub(crate) fn transpose_lstm_gate_major(data: &NamModelData) -> Result<Vec<f32>, ModelError> {
    if data.architecture != "LSTM" {
        return Err(ModelError::new(
            NamErrorCode::InvalidModelTopology,
            "Layout GateMajorLstm requires LSTM architecture".to_owned(),
        ));
    }

    let hidden_size = data.config.hidden_size.ok_or_else(|| {
        ModelError::new(
            NamErrorCode::InvalidModelTopology,
            "LSTM without hidden_size",
        )
    })?;
    let num_layers = data.config.num_layers.unwrap_or(1);
    let in_channels = data.config.in_channels.unwrap_or(1);
    let out_channels = data.config.out_channels.unwrap_or(1);
    let initial_input_size = data.config.input_size.unwrap_or(in_channels);

    let mut cursor = 0;
    let mut out_weights = Vec::with_capacity(data.weights.len());

    let mut current_input_size = initial_input_size;
    for l in 0..num_layers {
        let ih = current_input_size
            .checked_add(hidden_size)
            .ok_or_else(|| ModelError::new(NamErrorCode::ModelBuildFailed, "LSTM ih overflow"))?;
        let h = hidden_size;
        let layer_size = (4usize)
            .checked_mul(h)
            .and_then(|w| w.checked_mul(ih))
            .ok_or_else(|| {
                ModelError::new(NamErrorCode::ModelBuildFailed, "LSTM layer size overflow")
            })?;

        super::super::namb_encoder::ensure_capacity(
            &data.weights,
            cursor,
            layer_size,
            format!("Insufficient weights for LSTM at layer {l}"),
        )?;
        let next_cursor = cursor.checked_add(layer_size).ok_or_else(|| {
            ModelError::new(NamErrorCode::ModelBuildFailed, "LSTM cursor overflow")
        })?;

        let raw = &data.weights[cursor..next_cursor];
        let mut transposed = vec![0.0f32; layer_size];

        // 3D tensor transposition: re-indexes weights from [4, H, IH] row-major to [4, IH, H]
        // column-major layout to optimize SIMD fused matrix-vector products during inference.
        for k in 0..4 {
            for i in 0..h {
                for j in 0..ih {
                    let val = raw[k * h * ih + i * ih + j];
                    transposed[k * h * ih + j * h + i] = val;
                }
            }
        }
        out_weights.extend(transposed);
        cursor = next_cursor;

        let bias_size = (4usize)
            .checked_mul(h)
            .ok_or_else(|| ModelError::new(NamErrorCode::ModelBuildFailed, "LSTM bias overflow"))?;
        super::super::namb_encoder::ensure_capacity(
            &data.weights,
            cursor,
            bias_size,
            format!("Insufficient bias for LSTM at layer {l}"),
        )?;
        let next_cursor = cursor.checked_add(bias_size).ok_or_else(|| {
            ModelError::new(NamErrorCode::ModelBuildFailed, "LSTM cursor overflow")
        })?;
        out_weights.extend_from_slice(&data.weights[cursor..next_cursor]);
        cursor = next_cursor;

        // Layer initial state vectors (hidden_init and cell_init: 2 * H floats total).
        // Preserves exact sequential layout expected by `dispatcher/lstm.rs` state decoder.
        let state_size = (2usize).checked_mul(h).ok_or_else(|| {
            ModelError::new(NamErrorCode::ModelBuildFailed, "LSTM state size overflow")
        })?; // hidden_init (h) + cell_init (h)
        super::super::namb_encoder::ensure_capacity(
            &data.weights,
            cursor,
            state_size,
            format!("Insufficient initial states for LSTM at layer {l}"),
        )?;
        let next_cursor = cursor.checked_add(state_size).ok_or_else(|| {
            ModelError::new(NamErrorCode::ModelBuildFailed, "LSTM cursor overflow")
        })?;
        out_weights.extend_from_slice(&data.weights[cursor..next_cursor]);
        cursor = next_cursor;

        current_input_size = hidden_size;
    }

    // Trailing weights (head_weights and head_bias for final output projection).
    // Appended verbatim to maintain decoder parity.
    let head_w = out_channels.checked_mul(hidden_size).ok_or_else(|| {
        ModelError::new(NamErrorCode::ModelBuildFailed, "LSTM head_weights overflow")
    })?;
    let head_size = head_w.checked_add(out_channels).ok_or_else(|| {
        ModelError::new(NamErrorCode::ModelBuildFailed, "LSTM head size overflow")
    })?;
    super::super::namb_encoder::ensure_capacity(
        &data.weights,
        cursor,
        head_size,
        "Insufficient head weights for LSTM".to_string(),
    )?;
    let next_cursor = cursor
        .checked_add(head_size)
        .ok_or_else(|| ModelError::new(NamErrorCode::ModelBuildFailed, "LSTM cursor overflow"))?;
    out_weights.extend_from_slice(&data.weights[cursor..next_cursor]);
    cursor = next_cursor;

    if cursor != data.weights.len() {
        return Err(ModelError::new(
            NamErrorCode::WeightCountMismatch,
            format!(
                "Extra trailing weights in LSTM model: cursor={cursor}, total={}",
                data.weights.len()
            ),
        ));
    }

    Ok(out_weights)
}
