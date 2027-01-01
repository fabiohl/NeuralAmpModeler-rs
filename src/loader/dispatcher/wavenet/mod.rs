// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Fábio Henrique de Lima Silva (fhl.bsb@gmail.com) All rights reserved.

//! WaveNet A1/A2 model dispatcher routing canonical profiles to const-generic or dynamic builders.

use crate::common::diagnostics::NamErrorCode;
use crate::loader::error::model_error_from_json;
use crate::loader::nam_json::{NamModelData, TopologyError, is_a2_shape, validate_model_data};
use crate::models::ModelError;
use crate::models::StaticModel;
use log::info;

pub(crate) mod dynamic;
pub(crate) mod feather;
pub(crate) mod layout;
pub(crate) mod lite;
pub(crate) mod nano;
pub(crate) mod standard;
pub(crate) mod static_factory;
pub(crate) mod traits;

pub use layout::select_interleave_width;
pub use layout::transpose_conv1d_interleaved_4wide;
pub use layout::transpose_conv1d_interleaved_8wide;
pub use layout::transpose_conv1d_interleaved_16wide;
pub use static_factory::MAX_CONDITION_SIZE;

/// Detects the WaveNet topology and branches to the correct const-generic builder.
pub(crate) fn build_wavenet(data: &NamModelData) -> Result<Box<StaticModel>, ModelError> {
    // ── A2: first-class branch (detected by shape) ──
    if let Some(topo) = is_a2_shape(data) {
        return static_factory::build_wavenet_a2(data, topo);
    }

    // ── A2: activation-based detection (secondary) — reject before A1 validation ──
    if data.is_wavenet_a2() {
        let layer_info: Vec<(usize, usize)> = data
            .config
            .layers
            .iter()
            .map(|l| {
                let ch = l.channels.unwrap_or(0);
                let k = l.kernel_size.unwrap_or(0);
                (ch, k)
            })
            .collect();
        return Err(ModelError::new(
            NamErrorCode::TopologyDetectionFailed,
            format!(
                "WaveNet A2 model detected but architecture shape not recognized — \
                 channels or dilations do not match any known A2 topology. \
                 Real A2 inference requires channels=3 (Lite) or 8 (Full) with the \
                 canonical 23-layer dilation pattern. \
                 Geometry: {layer_info:?}"
            ),
        ));
    }

    // ── A1: topology detection (3-way) ──
    static_factory::build_wavenet_a1(data)
}

/// Validates agreement between `config.in_channels` and `layers[0].input_size`,
/// returning the effective parent input channel count (defaulting to `1`).
pub(super) fn validate_parent_in_channels(data: &NamModelData) -> Result<usize, ModelError> {
    let declared_parent_in = data.config.in_channels;
    let l0_in = data.config.layers.first().and_then(|l| l.input_size);
    if let (Some(p_in), Some(l_in)) = (declared_parent_in, l0_in)
        && p_in != l_in
    {
        return Err(ModelError::from(TopologyError {
            code: NamErrorCode::InvalidModelTopology,
            reason: format!(
                "WaveNet config.in_channels ({p_in}) disagrees with layers[0].input_size ({l_in})"
            ),
        }));
    }
    Ok(declared_parent_in.or(l0_in).unwrap_or(1))
}

/// Deserializes, validates, and builds a WaveNet `condition_dsp` sub-model,
/// checking sample-rate equality and input/output channel compatibility.
pub(super) fn build_and_validate_condition_dsp<F>(
    cond_dsp_json: &serde_json::Value,
    parent_data: &NamModelData,
    parent_in_channels: usize,
    layer_cond_sizes: &[usize],
    array_label: &str,
    log_prefix: &str,
    build_sub: F,
) -> Result<Box<StaticModel>, ModelError>
where
    F: FnOnce(&NamModelData) -> Result<Box<StaticModel>, ModelError>,
{
    let cond_dsp_data: NamModelData = serde::Deserialize::deserialize(cond_dsp_json)
        .map_err(|e| model_error_from_json(crate::loader::nam_json::JsonError::from(e)))?;
    // Nested sub-models bypass `parse_nam_json`, so root validation runs here.
    validate_model_data(&cond_dsp_data).map_err(model_error_from_json)?;
    static_factory::validate_condition_dsp_lstm(&cond_dsp_data, layer_cond_sizes)?;
    // C++ strict equality on declared effective rates (`model.cpp:923-932`).
    let cond_rate = crate::loader::sample_rate::effective_known_rate(&cond_dsp_data)?;
    if cond_rate != parent_data.sample_rate {
        return Err(NamErrorCode::NamJsonSampleRateMismatch.into());
    }
    let cond_model = build_sub(&cond_dsp_data)?;
    let cond_in = cond_model.in_channels();
    if cond_in != parent_in_channels {
        return Err(ModelError::from(TopologyError {
            code: NamErrorCode::InvalidModelTopology,
            reason: format!(
                "condition_dsp input channels ({cond_in}) do not match parent WaveNet input channels ({parent_in_channels})"
            ),
        }));
    }
    let cond_out = cond_model.num_output_channels();
    if cond_out == 0 {
        return Err(ModelError::from(TopologyError {
            code: NamErrorCode::InvalidModelTopology,
            reason: "condition_dsp output channels must be >= 1".to_string(),
        }));
    }
    for (ai, &layer_cond) in layer_cond_sizes.iter().enumerate() {
        if cond_out > layer_cond {
            return Err(ModelError::from(TopologyError {
                code: NamErrorCode::InvalidModelTopology,
                reason: format!(
                    "condition_dsp output channels ({cond_out}) exceed {array_label}[{ai}] condition_size ({layer_cond})"
                ),
            }));
        }
    }
    info!(
        "{log_prefix} built — architecture={}, in_channels={}, output_channels={}",
        cond_dsp_data.architecture, cond_in, cond_out
    );
    Ok(cond_model)
}
