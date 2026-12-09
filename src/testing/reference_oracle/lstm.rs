// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Fábio Henrique de Lima Silva (fhl.bsb@gmail.com) All rights reserved.

//! f64 reference oracle for LSTM neural models.
//!
//! Provides a pure-f64, non-SIMD implementation of the LSTM forward pass
//! used as the ground-truth reference for regression testing. The oracle
//! supports both the original weight layout (`[gate][H][IH]`) and the
//! `GateMajorLstm` transposed layout (`[gate][IH][H]`).
//!
//! Multi-channel support: `in_channels`/`out_channels` are read from the
//! model config (defaulting to 1). Layer 0 consumes `in_channels` features per
//! frame (`input_size` must equal `in_channels`, mirroring production
//! validation); the head projects the final hidden state to `out_channels`
//! outputs via a row-major `[out_channels × hidden]` weight matrix and an
//! `out_channels` bias vector. Input and output buffers are interleaved
//! (`[in0_f0, in1_f0, ..., in0_f1, ...]`). Mono models (the default) produce
//! exactly one sample per frame and are bit-identical to the historical
//! mono-only oracle.
//!
//! The forward pass follows the standard LSTM recurrence:
//! 1. Build input-hidden state vector `[input; hidden]` per layer.
//! 2. Four GEMV operations compute the gate pre-activations.
//! 3. Fused gate application: forget, input, cell, and output gates.
//! 4. Hidden state is projected through a linear head to produce
//!    the final output sample(s).

// Reference oracles mirror production formulas without individual item documentation.
#![allow(missing_docs)]

use crate::loader::nam_json::WeightsLayout;
use crate::loader::nam_json::model::NamModelData;

use super::*;

/// LSTM geometry extracted from the model config.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct LstmGeometry {
    pub num_layers: usize,
    pub hidden_size: usize,
    pub input_size: usize,
    pub in_channels: usize,
    pub out_channels: usize,
}

impl LstmGeometry {
    fn from_config(model_data: &NamModelData) -> Result<Self, OracleError> {
        let cfg = &model_data.config;
        let num_layers = cfg.num_layers.unwrap_or(1);
        let hidden_size = cfg.hidden_size.unwrap_or(16);
        let in_channels = cfg.in_channels.unwrap_or(1);
        let out_channels = cfg.out_channels.unwrap_or(1);
        let input_size = cfg.input_size.unwrap_or(in_channels);

        if num_layers == 0 {
            return Err(OracleError::UnsupportedTopology {
                architecture: "LSTM",
                reason: "num_layers must be at least 1",
            });
        }
        if hidden_size == 0 {
            return Err(OracleError::UnsupportedTopology {
                architecture: "LSTM",
                reason: "hidden_size must be at least 1",
            });
        }
        if in_channels == 0 || out_channels == 0 {
            return Err(OracleError::UnsupportedTopology {
                architecture: "LSTM",
                reason: "in_channels and out_channels must be at least 1",
            });
        }
        if input_size != in_channels {
            return Err(OracleError::UnsupportedTopology {
                architecture: "LSTM",
                reason: "input_size must equal in_channels",
            });
        }
        Ok(Self {
            num_layers,
            hidden_size,
            input_size,
            in_channels,
            out_channels,
        })
    }

    /// Checked weight count for one LSTM layer: `4 * h * (in_size + h)` gate
    /// weights plus `4 * h` gate biases, `h` initial hidden and `h` initial cell.
    fn layer_weight_count(in_size: usize, hidden: usize) -> Result<usize, OracleError> {
        let ih = in_size
            .checked_add(hidden)
            .ok_or(OracleError::UnsupportedTopology {
                architecture: "LSTM",
                reason: "layer input width overflows usize",
            })?;
        let gate_weights = 4usize
            .checked_mul(hidden)
            .and_then(|four_h| four_h.checked_mul(ih))
            .ok_or(OracleError::UnsupportedTopology {
                architecture: "LSTM",
                reason: "gate weight count overflows usize",
            })?;
        let extras = 4usize
            .checked_mul(hidden)
            .and_then(|b| b.checked_add(hidden))
            .and_then(|b| b.checked_add(hidden))
            .ok_or(OracleError::UnsupportedTopology {
                architecture: "LSTM",
                reason: "bias/state count overflows usize",
            })?;
        gate_weights
            .checked_add(extras)
            .ok_or(OracleError::UnsupportedTopology {
                architecture: "LSTM",
                reason: "layer weight count overflows usize",
            })
    }

    /// Total number of f32 weights the LSTM weight stream must contain.
    ///
    /// Computed with checked arithmetic and without iterating over
    /// `num_layers`: the first layer consumes `input_size` features and every
    /// subsequent layer consumes `hidden_size`, so the per-layer cost after
    /// the first is constant. Any overflow rejects the topology instead of
    /// wrapping or allocating.
    fn expected_weight_count(&self) -> Result<usize, OracleError> {
        let h = self.hidden_size;
        let first = Self::layer_weight_count(self.input_size, h)?;
        let rest = Self::layer_weight_count(h, h)?;
        let head_weights =
            self.out_channels
                .checked_mul(h)
                .ok_or(OracleError::UnsupportedTopology {
                    architecture: "LSTM",
                    reason: "head weight count overflows usize",
                })?;
        let tail =
            rest.checked_mul(self.num_layers - 1)
                .ok_or(OracleError::UnsupportedTopology {
                    architecture: "LSTM",
                    reason: "recurrent layer count overflows usize",
                })?;
        first
            .checked_add(tail)
            .and_then(|partial| partial.checked_add(head_weights))
            .and_then(|partial| partial.checked_add(self.out_channels))
            .ok_or(OracleError::UnsupportedTopology {
                architecture: "LSTM",
                reason: "total weight count overflows usize",
            })
    }
}

/// Validates LSTM topology and weight-stream length without running inference.
pub(crate) fn validate_lstm_domain(model_data: &NamModelData) -> Result<(), OracleError> {
    let geo = LstmGeometry::from_config(model_data)?;
    let expected = geo.expected_weight_count()?;
    if model_data.weights.len() != expected {
        return Err(OracleError::UnsupportedTopology {
            architecture: "LSTM",
            reason: "weight stream length does not match LSTM topology",
        });
    }
    Ok(())
}

/// Runs the LSTM model forward pass in f64 precision, processing the
/// entire `input` buffer frame-by-frame.
///
/// `input` is interleaved (`in_channels` samples per frame); the returned
/// buffer is interleaved with `out_channels` samples per frame. Mono models
/// (`in_channels == out_channels == 1`) behave exactly as the historical
/// mono-only oracle. Fails closed on invalid topology or a malformed weight
/// stream.
pub(crate) fn oracle_lstm_channels(
    model_data: &NamModelData,
    input: &[f64],
    config: &PrecisionConfig,
) -> Result<Vec<f64>, OracleError> {
    let geo = LstmGeometry::from_config(model_data)?;
    validate_lstm_domain(model_data)?;
    let h = geo.hidden_size;
    let nlayers = geo.num_layers;
    let in_channels = geo.in_channels;
    let out_channels = geo.out_channels;
    if !input.len().is_multiple_of(in_channels) {
        return Err(OracleError::UnsupportedTopology {
            architecture: "LSTM",
            reason: "input length is not a multiple of in_channels",
        });
    }
    let num_frames = input.len() / in_channels;
    let output_len =
        num_frames
            .checked_mul(out_channels)
            .ok_or(OracleError::UnsupportedTopology {
                architecture: "LSTM",
                reason: "output buffer length overflows usize",
            })?;
    let mut cursor = Cursor::new(&model_data.weights, config.weight_precision);

    struct LstmLW {
        ih_w: Vec<Vec<Vec<f64>>>, // [gate=4][row=ih][col=h]
        bias: Vec<f64>,
        hidden: Vec<f64>,
        cell: Vec<f64>,
        in_size: usize,
    }

    // Flattened weights: depends on weights_layout
    // Original: [gate][H][IH] = row-major within each gate
    // GateMajor: [gate][IH][H] = row-major within each gate
    let is_gate_major = model_data.weights_layout == WeightsLayout::GateMajorLstm;
    let mut ll: Vec<LstmLW> = Vec::new();
    for l in 0..nlayers {
        let ins = if l == 0 { in_channels } else { h };
        let ih = ins.checked_add(h).ok_or(OracleError::UnsupportedTopology {
            architecture: "LSTM",
            reason: "layer input width overflows usize",
        })?;
        let raw_len = 4usize
            .checked_mul(ih)
            .and_then(|v| v.checked_mul(h))
            .ok_or(OracleError::UnsupportedTopology {
                architecture: "LSTM",
                reason: "gate weight block overflows usize",
            })?;
        let raw = cursor.read_f64(raw_len);
        let bias_len = 4usize
            .checked_mul(h)
            .ok_or(OracleError::UnsupportedTopology {
                architecture: "LSTM",
                reason: "bias block overflows usize",
            })?;
        let bias = cursor.read_f64(bias_len);
        let hidden = cursor.read_f64(h);
        let cell = cursor.read_f64(h);

        // Build weight matrix [gate][row][col]
        let mut wh = vec![vec![vec![0.0f64; h]; ih]; 4];
        for g in 0..4 {
            for r in 0..ih {
                for c in 0..h {
                    wh[g][r][c] = if is_gate_major {
                        // GateMajor: raw[gate][row=IH][col=H]
                        raw[g * ih * h + r * h + c]
                    } else {
                        // Original: raw[gate][col=H][row=IH]
                        raw[g * h * ih + c * ih + r]
                    };
                }
            }
        }

        ll.push(LstmLW {
            ih_w: wh,
            bias,
            hidden,
            cell,
            in_size: ins,
        });
    }

    // Head: row-major [out_channels x hidden] weight matrix + per-channel bias,
    // matching NAMCore (`_head_weight(out_ch, hidden)`) and the Rust dynamic loader.
    let head_len = out_channels
        .checked_mul(h)
        .ok_or(OracleError::UnsupportedTopology {
            architecture: "LSTM",
            reason: "head weight count overflows usize",
        })?;
    let head_w = cursor.read_f64(head_len);
    let head_b = cursor.read_f64(out_channels);

    let mut output = vec![0.0f64; output_len];
    let acc_mode = config.accumulation;

    for f in 0..num_frames {
        // Process layers sequentially: each layer's output hidden state
        // becomes the next layer's input. LSTM is recurrent — state
        // carries forward across frames, not reset.
        for l in 0..nlayers {
            let ins = ll[l].in_size;
            let ih = ins.checked_add(h).ok_or(OracleError::UnsupportedTopology {
                architecture: "LSTM",
                reason: "layer input width overflows usize",
            })?;

            // Build state: [input_part; hidden]
            let mut state = vec![0.0f64; ih];
            if l == 0 {
                state[..in_channels]
                    .copy_from_slice(&input[f * in_channels..(f + 1) * in_channels]);
            } else {
                state[..ins].copy_from_slice(&ll[l - 1].hidden[..ins]);
            }
            state[ins..ih].copy_from_slice(&ll[l].hidden[..h]);

            // GEMV: compute gate pre-activations for all 4 gates.
            // gates[g*h + i] = bias[g*h + i] + Σⱼ state[j] · wh[g][j][i]
            let gate_width = 4usize
                .checked_mul(h)
                .ok_or(OracleError::UnsupportedTopology {
                    architecture: "LSTM",
                    reason: "gate block overflows usize",
                })?;
            let mut gates = vec![0.0f64; gate_width];
            for g in 0..4 {
                for i in 0..h {
                    let mut sum = ll[l].bias[g * h + i];
                    for j in 0..ih {
                        sum = mul_add_f64(state[j], ll[l].ih_w[g][j][i], sum, acc_mode);
                    }
                    gates[g * h + i] = sum;
                }
            }

            // Fused gates
            for i in 0..h {
                let gi = gates[i];
                let gf = gates[h + i];
                let gg = gates[2 * h + i];
                let go = gates[3 * h + i];

                let fg = oracle_sigmoid(gf, config.activation);
                let ig = oracle_sigmoid(gi, config.activation);
                let gv = oracle_tanh(gg, config.activation);
                let og = oracle_sigmoid(go, config.activation);

                let nc = fg * ll[l].cell[i] + ig * gv;
                let hv = og * oracle_tanh(nc, config.activation);

                ll[l].cell[i] = nc;
                ll[l].hidden[i] = hv;
            }
        }

        // Linear head projection, one output per channel:
        // out[c] = head_bias[c] + Σᵢ last_hidden[i] · head_w[c * h + i]
        let last_h = &ll.last().unwrap().hidden;
        for c in 0..out_channels {
            let row = &head_w[c * h..(c + 1) * h];
            let mut y = head_b[c];
            for i in 0..h {
                y = mul_add_f64(last_h[i], row[i], y, acc_mode);
            }
            output[f * out_channels + c] = y;
        }
    }

    Ok(output)
}

// =============================================================================
// ConvNet Oracle
// =============================================================================
