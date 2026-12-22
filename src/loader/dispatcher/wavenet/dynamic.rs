// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Fábio Henrique de Lima Silva (fhl.bsb@gmail.com) All rights reserved.

//! Dynamic WaveNet model builder with runtime dimensions.
//!
//! # Structural Parallelism vs. Static Builders
//!
//! This module (`dynamic.rs`) defines runtime-dimensioned array construction
//! ([`build_wavenet_array_dyn`]), while `standard.rs` defines const-generic static
//! construction (`build_wavenet_array`).
//! The structural parallelism between the two is an intentional design choice:
//! - Static builders optimize for known topologies with zero dynamic dispatch and static array buffers.
//! - Dynamic builders accommodate arbitrary layer counts, dilations, and channel configurations on the heap.
//!
//! Unifying these two paths via higher-order traits would introduce indirection that hurts static-path performance.
//!
//! # Recursion Limits
//! Nested condition models and container models share the global [`MAX_UNIFIED_DEPTH`] (8) limit,
//! which strictly bounds [`super::super::container::MAX_CONTAINER_DEPTH`] (4) to guarantee stack safety.

use super::super::WeightCursor;
use super::layout;
use super::static_factory::validate_condition_dsp_lstm;
use crate::common::diagnostics::NamErrorCode;
use crate::loader::dispatcher::checked_arith;
use crate::loader::error::model_error_from_json;
use crate::loader::nam_json::{
    FreeWavenetGeometry, NamModelData, TopologyError, WavenetTopologyResult, get_wavenet_topology,
    validate_model_data,
};
use crate::math::common::AlignedVec;
use crate::models::ModelError;
use crate::models::a2::activations::ActivationType;
use crate::models::wavenet::{
    DenseLayerDyn, HeadRechannelDyn, PostStackHead, WAVENET_MAX_NUM_FRAMES, WaveNetLayerArrayDyn,
    WaveNetLayerDyn, WaveNetLayerState, WaveNetModelDyn,
};
use log::info;

// =============================================================================
// Dynamic WaveNet array constructor
// =============================================================================

/// Builds a `WaveNetLayerArrayDyn` with runtime dimensions.
///
/// Array weight layout (C++ `WaveNetLayerArrayT::SetWeights`):
/// ```text
/// rechannel.weights[IN*CH]
/// for layer in layers:
///     conv1d.weights[CH*K*CH] + conv1d.bias[CH]         (DoBias=true)
///     input_mixin.weights[COND*CH]                       (DoBias=false)
///     one_by_one.weights[CH*CH] + one_by_one.bias[CH]    (DoBias=true)
/// head_rechannel.weights[CH*HEAD] + head_rechannel.bias[HEAD]? (HasHeadBias)
/// ```
#[expect(
    clippy::too_many_arguments,
    reason = "WaveNet dynamic model builder requiring many topology parameters for runtime layer construction"
)]
fn build_wavenet_array_dyn(
    cursor: &mut WeightCursor<'_>,
    in_ch: usize,
    cond: usize,
    ch: usize,
    kernel_sizes: &[usize],
    head: usize,
    head_k: usize,
    head_dilation: usize,
    dilations: &[usize],
    has_head_bias: bool,
    alloc_num: &mut usize,
    activation: &ActivationType,
) -> Result<WaveNetLayerArrayDyn, ModelError> {
    let rechannel = layout::read_dense_weights_typed::<DenseLayerDyn>(cursor, in_ch, ch, false)?;

    let mut layers = Vec::with_capacity(dilations.len());
    let mut states = Vec::with_capacity(dilations.len());

    if kernel_sizes.len() != dilations.len() {
        return Err(ModelError::new(
            NamErrorCode::InvalidModelTopology,
            format!(
                "WaveNet layer array kernel_sizes length ({}) does not match dilations ({})",
                kernel_sizes.len(),
                dilations.len()
            ),
        ));
    }
    for (&dilation, &k) in dilations.iter().zip(kernel_sizes.iter()) {
        if k == 0 {
            return Err(ModelError::new(
                NamErrorCode::InvalidModelTopology,
                "WaveNet layer array has kernel_size 0 — invalid geometry",
            ));
        }
        let conv1d = layout::read_conv1d_weights_typed::<crate::models::wavenet::Conv1dDyn>(
            cursor, ch, ch, k, dilation, true,
        )?;

        let input_mixin =
            layout::read_dense_weights_typed::<DenseLayerDyn>(cursor, cond, ch, false)?;

        let one_by_one = layout::read_dense_weights_typed::<DenseLayerDyn>(cursor, ch, ch, true)?;

        let mut layer = WaveNetLayerDyn::new(ch, conv1d, input_mixin, one_by_one)?;
        layer.activation = activation.clone();
        layers.push(layer);

        let rf = (k - 1) * dilation;
        states.push(WaveNetLayerState::new(ch, rf, *alloc_num).map_err(|e| {
            ModelError::new(
                NamErrorCode::ModelBuildFailed,
                format!("WaveNet layer state alloc failed: {e}"),
            )
        })?);
        *alloc_num += 1;
    }

    let (head_rechannel, head_rf) = if head_k == 1 && head_dilation == 1 {
        let dense = layout::read_dense_head_weights_typed::<DenseLayerDyn>(
            cursor,
            ch,
            head,
            has_head_bias,
        )?;
        (HeadRechannelDyn::Dense(dense), 0)
    } else {
        let conv = layout::read_conv1d_weights_typed::<crate::models::wavenet::Conv1dDyn>(
            cursor,
            ch,
            head,
            head_k,
            head_dilation,
            has_head_bias,
        )?;
        let rf = (head_k - 1) * head_dilation;
        let state = WaveNetLayerState::new(ch, rf, *alloc_num).map_err(|e| {
            ModelError::new(
                NamErrorCode::ModelBuildFailed,
                format!("WaveNet head state alloc failed: {e}"),
            )
        })?;
        *alloc_num += 1;
        (HeadRechannelDyn::Conv1d { conv, state }, rf)
    };

    let receptive_field_size: usize = dilations
        .iter()
        .zip(kernel_sizes.iter())
        .map(|(&d, &k)| (k - 1) * d)
        .sum::<usize>()
        + head_rf;

    let block_size = ch;
    let block_buffer = AlignedVec::new(block_size * WAVENET_MAX_NUM_FRAMES, 0.0)?;
    // One shared mixin/conv scratch pair per array (F-PERF-02): layers overwrite
    // it in full, so per-layer copies only inflated the footprint past L1D.
    let scratch_mixin = AlignedVec::new(ch * WAVENET_MAX_NUM_FRAMES, 0.0)?;
    let scratch_conv = AlignedVec::new(ch * WAVENET_MAX_NUM_FRAMES, 0.0)?;
    let num_layers = layers.len();
    let array_k = kernel_sizes.first().copied().unwrap_or(1);

    Ok(WaveNetLayerArrayDyn {
        in_ch,
        cond,
        ch,
        k: array_k,
        head,
        layers,
        states,
        rechannel,
        head_rechannel,
        array_outputs: AlignedVec::new(ch * WAVENET_MAX_NUM_FRAMES, 0.0)?,
        head_accum: AlignedVec::new(ch * WAVENET_MAX_NUM_FRAMES, 0.0)?,
        head_outputs: AlignedVec::new(head * WAVENET_MAX_NUM_FRAMES, 0.0)?,
        receptive_field_size,
        block_size,
        block_buffer,
        scratch_mixin,
        scratch_conv,
        effective_layers: num_layers,
    })
}

/// Maximum combined nesting depth across Container and condition_dsp recursion.
/// Prevents stack overflow from alternating Container/WaveNet(condition_dsp) chains.
const MAX_UNIFIED_DEPTH: usize = 8;

// =============================================================================
// Sub-model builder for condition_dsp recursion control
// =============================================================================

/// Builds a nested DSP sub-model with combined depth tracking.
///
/// Only WaveNet Free-geometry sub-models contribute to the condition_dsp depth
/// counter (const-generic SKUs and non-WaveNet architectures cannot nest further).
/// Container sub-models forward the combined depth to their own builder.
fn build_sub_model(
    data: &NamModelData,
    depth: usize,
    container_depth: usize,
) -> Result<Box<crate::models::StaticModel>, ModelError> {
    if data.architecture == "SlimmableContainer" {
        let combined = depth + container_depth;
        if combined > MAX_UNIFIED_DEPTH {
            return Err(model_error_from_json(
                crate::loader::nam_json::JsonError::SubmodelsTooDeep {
                    depth: combined,
                    max_depth: MAX_UNIFIED_DEPTH,
                },
            ));
        }
        return super::super::container::build_container_inner(data, combined, true);
    }
    if data.architecture == "WaveNet"
        && let WavenetTopologyResult::Free(ref geom) = get_wavenet_topology(data)
    {
        let model = build_wavenet_dynamic_inner(data, geom, depth, container_depth)?;
        return Ok(Box::new(crate::models::StaticModel::WavenetDyn(Box::new(
            model,
        ))));
    }
    crate::loader::dispatcher::build_model(data)
}

// =============================================================================
// Dynamic WaveNet model entry point
// =============================================================================

/// Builds a `WaveNetModelDyn` from parsed model data using runtime dimensions.
///
/// Consumes the geometry description from [`FreeWavenetGeometry`] and reads
/// weights sequentially in the same layout as the const-generic path.
///
/// Weight layout (C++ WaveNet.h `SetWeights`):
/// ```text
/// [array1.rechannel] [array1.layers...] [array1.head_rechannel]
/// [array2.rechannel] [array2.layers...] [array2.head_rechannel]
/// [head_scale]
/// ```
pub(crate) fn build_wavenet_dynamic(
    data: &NamModelData,
    geom: &FreeWavenetGeometry,
) -> Result<WaveNetModelDyn, ModelError> {
    build_wavenet_dynamic_inner(data, geom, 0, 0)
}

/// Internal recursive builder for dynamic WaveNet layer arrays and condition DSP sub-models.
fn build_wavenet_dynamic_inner(
    data: &NamModelData,
    geom: &FreeWavenetGeometry,
    depth: usize,
    container_depth: usize,
) -> Result<WaveNetModelDyn, ModelError> {
    super::static_factory::validate_layer_activations(data)?;

    if geom.num_arrays == 0 {
        return Err(ModelError::new(
            NamErrorCode::InvalidModelTopology,
            "WaveNet dynamic engine requires at least 1 layer array",
        ));
    }

    let declared_parent_in = data.config.in_channels;
    let l0_in = data.config.layers.first().and_then(|l| l.input_size);
    if let (Some(p_in), Some(l_in)) = (declared_parent_in, l0_in)
        && p_in != l_in
    {
        return Err(ModelError::from(TopologyError {
            code: crate::common::diagnostics::NamErrorCode::InvalidModelTopology,
            reason: format!(
                "WaveNet config.in_channels ({p_in}) disagrees with layers[0].input_size ({l_in})"
            ),
        }));
    }
    let parent_in_channels = declared_parent_in.or(l0_in).unwrap_or(1);
    if parent_in_channels != 1 {
        return Err(ModelError::from(TopologyError {
            code: crate::common::diagnostics::NamErrorCode::InvalidModelTopology,
            reason: format!(
                "WaveNet A1 dynamic engine supports mono input only (got in_channels={parent_in_channels})"
            ),
        }));
    }

    let ch = geom.channels[0];
    let head = geom.head_sizes[0];
    let cond = geom.condition_size;

    let mut cursor = WeightCursor::new(&data.weights, data.weights_layout);

    debug_assert_eq!(geom.channels.len(), geom.num_arrays);
    debug_assert_eq!(geom.head_sizes.len(), geom.num_arrays);
    debug_assert_eq!(geom.head_biases.len(), geom.num_arrays);
    debug_assert_eq!(geom.head_kernel_sizes.len(), geom.num_arrays);
    debug_assert_eq!(geom.head_dilations.len(), geom.num_arrays);
    debug_assert_eq!(geom.dilations.len(), geom.num_arrays);
    debug_assert_eq!(geom.kernel_sizes.len(), geom.num_arrays);
    debug_assert_eq!(geom.layer_kernel_sizes.len(), geom.num_arrays);

    let mut alloc_num = 0usize;

    let mut arrays = Vec::with_capacity(geom.num_arrays);
    for i in 0..geom.num_arrays {
        let in_ch = if i == 0 { 1 } else { geom.channels[i - 1] };
        let array_ch = geom.channels[i];
        let array_head = geom.head_sizes[i];
        let array_head_k = geom.head_kernel_sizes.get(i).copied().unwrap_or(1);
        let array_head_dilation = geom.head_dilations.get(i).copied().unwrap_or(1);
        let dilations = &geom.dilations[i];
        let has_head_bias = *geom.head_biases.get(i).unwrap_or(&false);
        let array_ks: Vec<usize> = geom
            .layer_kernel_sizes
            .get(i)
            .filter(|ks| ks.len() == dilations.len())
            .cloned()
            .unwrap_or_else(|| {
                let array_k = if geom.kernel_sizes.get(i).copied().unwrap_or(0) > 0 {
                    geom.kernel_sizes[i]
                } else {
                    geom.kernel_size
                };
                vec![array_k; dilations.len()]
            });

        let activation =
            super::static_factory::parse_a1_layer_activation(data.config.layers.get(i))?;

        let array = build_wavenet_array_dyn(
            &mut cursor,
            in_ch,
            cond,
            array_ch,
            &array_ks,
            array_head,
            array_head_k,
            array_head_dilation,
            dilations,
            has_head_bias,
            &mut alloc_num,
            &activation,
        )?;
        arrays.push(array);
    }

    // Canonical NAMCore post-stack heads consume their stage weights before
    // the final `head_scale` scalar (`NAM/wavenet/model.cpp:664-673`). The
    // legacy Rust-only single-stage head has the historical reversed order
    // (`head_scale` then head weights) and is preserved verbatim.
    let mut deferred_head_scale: Option<f32> = None;

    let post_stack_head = if let Some(ref head_config) = geom.post_stack_head {
        let in_ch = *geom.head_sizes.last().unwrap_or(&1);
        let mut head = PostStackHead::from_config(head_config, in_ch)?;

        if !head.is_canonical() {
            deferred_head_scale = Some(cursor.read_f32_finite()?);
        }

        for i in 0..head.stages.len() {
            let (stage_in, stage_out, kernel, do_bias) = {
                let conv = &head.stages[i].conv;
                (conv.in_ch, conv.out_ch, conv.kernel, conv.do_bias)
            };
            let num_blocks = stage_out.div_ceil(4);
            let padded_total =
                checked_arith::checked_conv_padded_total(num_blocks, 4, stage_in, kernel)?;

            if cursor.is_interleaved4() {
                let raw = cursor.read_slice(padded_total)?;
                head.set_stage_weights(i, raw);
            } else {
                let total = checked_arith::checked_conv_total(stage_out, stage_in, kernel)?;
                let raw = cursor.read_slice(total)?;
                let mut interleaved = AlignedVec::new(padded_total, 0.0f32)?;
                layout::transpose_conv1d_interleaved_4wide(
                    raw,
                    &mut interleaved,
                    stage_in,
                    stage_out,
                    kernel,
                );
                head.set_stage_weights(i, &interleaved);
            }

            if do_bias {
                let bias_raw = cursor.read_slice(stage_out)?;
                head.set_stage_bias(i, bias_raw);
            }
        }

        if head.is_canonical() {
            deferred_head_scale = Some(cursor.read_f32_finite()?);
        }

        Some(head)
    } else {
        None
    };

    let head_scale = match deferred_head_scale {
        Some(scale) => scale,
        None => cursor.read_f32_finite()?,
    };

    cursor.verify_exhausted()?;

    // Build condition_dsp sub-model if present in JSON config.
    // The sub-model is a self-contained `.nam` model that pre-processes the
    // audio input before it reaches the main layer arrays. Its weights are
    // consumed independently during sub-model construction (C++ get_dsp
    // inside parse_config_json, model.cpp:834-838).
    let condition_dsp = if let Some(ref cond_dsp_json) = data.config.condition_dsp {
        let combined = depth + container_depth;
        if combined >= MAX_UNIFIED_DEPTH {
            return Err(model_error_from_json(
                crate::loader::nam_json::JsonError::SubmodelsTooDeep {
                    depth: combined,
                    max_depth: MAX_UNIFIED_DEPTH,
                },
            ));
        }

        let cond_dsp_data: NamModelData = serde::Deserialize::deserialize(cond_dsp_json)
            .map_err(|e| model_error_from_json(crate::loader::nam_json::JsonError::from(e)))?;

        // The nested sub-model never went through `parse_nam_json`, so the
        // root version-range/topology validation must be re-applied here
        // before the sub-model is built.
        validate_model_data(&cond_dsp_data).map_err(model_error_from_json)?;

        // WaveNet (A1 dynamic) layer arrays all share the model-wide `cond`.
        let layer_conds: Vec<usize> = data
            .config
            .layers
            .iter()
            .map(|l| l.condition_size.unwrap_or(cond))
            .collect();
        validate_condition_dsp_lstm(&cond_dsp_data, &layer_conds)?;

        // C++ strict equality on the *declared effective* rates
        // (`model.cpp:923-932`): a condition_dsp with an unknown rate never
        // matches a known WaveNet rate, and two differing known rates are
        // rejected. No tolerance band.
        let cond_rate = crate::loader::sample_rate::effective_known_rate(&cond_dsp_data)?;
        if cond_rate != data.sample_rate {
            return Err(crate::common::diagnostics::NamErrorCode::NamJsonSampleRateMismatch.into());
        }

        let cond_model = build_sub_model(&cond_dsp_data, depth + 1, container_depth)?;

        let cond_in = cond_model.in_channels();
        if cond_in != parent_in_channels {
            return Err(ModelError::from(TopologyError {
                code: crate::common::diagnostics::NamErrorCode::InvalidModelTopology,
                reason: format!(
                    "condition_dsp input channels ({cond_in}) do not match parent WaveNet input channels ({parent_in_channels})"
                ),
            }));
        }

        let cond_out = cond_model.num_output_channels();
        if cond_out == 0 {
            return Err(ModelError::from(TopologyError {
                code: crate::common::diagnostics::NamErrorCode::InvalidModelTopology,
                reason: "condition_dsp output channels must be >= 1".to_string(),
            }));
        }
        for (ai, layer_cfg) in data.config.layers.iter().enumerate() {
            let layer_cond = layer_cfg.condition_size.unwrap_or(cond);
            if cond_out > layer_cond {
                return Err(ModelError::from(TopologyError {
                    code: crate::common::diagnostics::NamErrorCode::InvalidModelTopology,
                    reason: format!(
                        "condition_dsp output channels ({cond_out}) exceed WaveNet array[{ai}] condition_size ({layer_cond})"
                    ),
                }));
            }
        }

        info!(
            "[Dispatcher] condition_dsp built — architecture={}, in_channels={}, output_channels={}",
            cond_dsp_data.architecture, cond_in, cond_out
        );

        Some(cond_model)
    } else {
        None
    };

    let cond_dsp_output_size = cond * WAVENET_MAX_NUM_FRAMES;

    let head_out_ch = post_stack_head
        .as_ref()
        .map(|h| h.out_channels())
        .unwrap_or(1);
    let head_output_scratch = AlignedVec::new(head_out_ch * WAVENET_MAX_NUM_FRAMES, 0.0)?;

    let mut rf = arrays
        .iter()
        .map(|a| a.receptive_field_size)
        .max()
        .unwrap_or(0);
    if let Some(ref head_proc) = post_stack_head {
        rf += head_proc.receptive_field() - 1;
    }

    let model = WaveNetModelDyn {
        ch,
        k: geom.kernel_size,
        head,
        arrays,
        head_scale,
        receptive_field_size: rf,
        condition_dsp,
        condition_dsp_output: AlignedVec::new(cond_dsp_output_size, 0.0)?,
        post_stack_head,
        head_output_scratch,
        prewarm_on_reset: true,
        prewarm_pending: false,
        slimmable_capable: data.is_slimmable_capable() || geom.allowed_channels.is_some(),
        allowed_channels: geom.allowed_channels.clone(),
        pending_slim_channel: None,
    };
    if !model.validate_state() {
        return Err(ModelError::from(
            crate::common::diagnostics::NamErrorCode::InvalidModelTopology,
        ));
    }

    info!(
        "[Dispatcher] WaveNet Dynamic built — CH={}, K={}, HEAD={}, arrays={}, \
         head_scale={:.6}, weights={}",
        ch,
        geom.kernel_size,
        head,
        geom.num_arrays,
        head_scale,
        data.weights.len()
    );

    Ok(model)
}
