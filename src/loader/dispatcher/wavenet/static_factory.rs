// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Fábio Henrique de Lima Silva (fhl.bsb@gmail.com) All rights reserved.

//! Static factory helpers for WaveNet model construction (A1 and A2).
//!
//! Extracted from `mod.rs` to keep the dispatcher entry-point lean (~dispatch
//! only). Contains validation fns, A2 static/dynamic builders, and the A1
//! topology match.

use crate::common::diagnostics::NamErrorCode;
use crate::loader::error::model_error_from_json;
use crate::loader::nam_json::{
    A2TopologyResult, NamLayerConfig, NamModelData, TopologyError, WavenetTopologyResult,
    get_wavenet_topology, validate_model_data,
};
use crate::math::common::AlignedVec;
use crate::models::ModelError;
use crate::models::StaticModel;
use crate::models::a2::activations::ActivationType;
use crate::models::a2::gating::GatingMode;
use crate::models::a2::{WaveNetA2, WaveNetA2Cascade, WaveNetA2Dyn};
use crate::models::wavenet::common::WAVENET_MAX_NUM_FRAMES;
use log::info;

/// Semantic cap on `condition_size` accepted from `.nam` JSON files.
///
/// Real conditioning sizes are ≤ 64 channels. This cap bounds the
/// `cond_scratch` allocation (proportional to `condition_size`) so a hostile
/// or corrupted file cannot trigger OOM-class allocations on the loader path.
///
/// Re-exported at [`crate::loader::dispatcher::wavenet::MAX_CONDITION_SIZE`]
/// for integration-test adversarial fuzzing. Canonical definition lives in
/// [`crate::loader::nam_json::validation::MAX_CONDITION_SIZE`].
pub use crate::loader::nam_json::validation::MAX_CONDITION_SIZE;

// =============================================================================
// Validation
// =============================================================================

/// Parses and validates the activation declared by a WaveNet A1 layer.
/// Resolves the single activation for a WaveNet A1 layer.
///
/// Accepts an optional reference to the layer configuration. Inspects
/// `layer_raw.get("activation")` first (preserving objects, strings, arrays, null)
/// and falls back to `layer.activation`. When omitted entirely, defaults to `Tanh`.
///
/// Delegates name/object resolution to the shared NAMcore-faithful parser
/// ([`crate::loader::nam_json::try_parse_activation`]): an unknown name or invalid
/// structure is rejected with [`NamErrorCode::NamJsonUnknownActivation`] (`E1221`).
///
/// The A1 fused accumulate-and-activate kernels implement only `Tanh` and
/// `ReLU`; any other *valid* NAMcore activation is rejected with
/// [`NamErrorCode::NamJsonUnsupportedTopology`] (`E1215`) — never silently
/// approximated to `Tanh`.
pub(crate) fn parse_a1_layer_activation(
    layer: Option<&NamLayerConfig>,
) -> Result<ActivationType, ModelError> {
    let act = match layer
        .and_then(|l| l.layer_raw.as_ref())
        .and_then(|raw| raw.get("activation"))
    {
        Some(val) => crate::loader::nam_json::try_parse_activation(val)?,
        None => match layer.and_then(|l| l.activation.as_deref()) {
            Some(name) => crate::loader::nam_json::try_parse_activation(
                &serde_json::Value::String(name.to_string()),
            )?,
            None => ActivationType::Tanh,
        },
    };
    match act {
        ActivationType::Tanh | ActivationType::ReLU => Ok(act),
        other => {
            log::error!(
                "[Dispatcher] WaveNet A1 engine does not implement activation {other:?} \
                 — rejected (E1215 NamJsonUnsupportedTopology)"
            );
            Err(ModelError::from(
                crate::common::diagnostics::NamErrorCode::NamJsonUnsupportedTopology,
            ))
        }
    }
}

/// Validates the `activation` field in all layers of a WaveNet A1 model.
///
/// **Scope: A1 topologies only** (Standard, Lite, Feather, Nano). A2 models use
/// `LeakyReLU` (not `Tanh`) and are dispatched by `is_a2_shape` before this branch
/// is ever reached — so this function is never called for A2.
///
/// Called from `build_wavenet_typed` (which backs all A1 builders).
/// Returns an error if any layer declares an unknown or unsupported activation.
pub(crate) fn validate_layer_activations(data: &NamModelData) -> Result<(), ModelError> {
    for (idx, layer) in data.config.layers.iter().enumerate() {
        if let Err(e) = parse_a1_layer_activation(Some(layer)) {
            log::warn!("[Dispatcher] A1 layer {idx} activation rejected: {e}");
            return Err(e);
        }
    }
    Ok(())
}

/// Validates an LSTM `condition_dsp` sub-model against the WaveNet geometry.
///
/// Unlike other `condition_dsp` architectures — where the Rust engine
/// deliberately broadcasts a narrower condition output across `condition_size`
/// (see `models::a2::model::dynamic::process`) — an LSTM conditioner must emit
/// exactly the number of channels every layer array expects. This mirrors the
/// C++ NAMCore construction-time check (`NAM/wavenet/model.cpp`:
/// `layer_array_params[i].condition_size != _condition_dsp->NumOutputChannels()`
/// is a hard error), keeping the Rust loader fail-closed on the same class of
/// incompatible geometries and preserving the concordant rejection of
/// `wavenet_condition_lstm.nam`.
///
/// **Scope:** applies to any LSTM architecture embedded as `condition_dsp`
/// inside a WaveNet model (exact, per-array, case-insensitive architecture
/// match). Standalone LSTM models are unaffected. Non-LSTM `condition_dsp`
/// keeps the broadcast semantics unchanged. Validation of the LSTM
/// sub-model's own topology (channel bounds, `input_size == in_channels`,
/// zero layers) happens in `get_lstm_topology` when the sub-model is built.
pub(crate) fn validate_condition_dsp_lstm(
    cond_dsp_data: &NamModelData,
    array_condition_sizes: &[usize],
) -> Result<(), ModelError> {
    if !cond_dsp_data.architecture.eq_ignore_ascii_case("LSTM") {
        return Ok(());
    }
    let out = cond_dsp_data.config.out_channels.unwrap_or(1);
    for (i, &need) in array_condition_sizes.iter().enumerate() {
        if out != need {
            return Err(ModelError::from(TopologyError {
                code: NamErrorCode::InvalidModelTopology,
                reason: format!(
                    "LSTM condition_dsp output channels ({out}) do not match the condition_size \
                     of layer array {i} ({need}); NAMCore requires an exact match between an \
                     LSTM condition DSP and every layer array of the parent WaveNet"
                ),
            }));
        }
    }
    Ok(())
}

// =============================================================================
// A2 static fast-path builders
// =============================================================================

/// Prefixes a weight-loading error with the layer context, preserving its code.
fn with_weight_context(prefix: &str, err: ModelError) -> ModelError {
    ModelError::new(err.code(), format!("{prefix}: {}", err.reason()))
}

/// Generic helper to build a static WaveNet A2 model with const-generic channels.
fn build_wavenet_a2_static<const CH: usize>(
    data: &NamModelData,
    layer_raw: Option<serde_json::Value>,
    name: &'static str,
) -> Result<WaveNetA2<CH>, ModelError> {
    if data
        .config
        .condition_dsp
        .as_ref()
        .is_some_and(|c| !c.is_null())
    {
        return Err(ModelError::new(
            NamErrorCode::InvalidModelTopology,
            format!(
                "{name} does not support condition_dsp — model must be routed to dynamic engine"
            ),
        ));
    }
    let mut model = WaveNetA2::<CH>::new()
        .map_err(|e| ModelError::new(NamErrorCode::ModelBuildFailed, e.to_string()))?;
    model.set_layer_raw(layer_raw);
    model
        .set_weights(&data.weights)
        .map_err(|e| with_weight_context(&format!("{name} weight load failed"), e))?;
    info!(
        "[Dispatcher] WaveNet {name} built — CH={CH}, layers=23, weights={}",
        data.weights.len()
    );
    Ok(model)
}

/// Builds a WaveNet A2-Lite model (channels=3, 23-layer canonical dilation).
fn build_wavenet_a2_lite(
    data: &NamModelData,
    layer_raw: Option<serde_json::Value>,
) -> Result<Box<StaticModel>, ModelError> {
    let model = build_wavenet_a2_static::<3>(data, layer_raw, "A2-Lite")?;
    Ok(Box::new(StaticModel::WavenetA2Lite(Box::new(model))))
}

/// Builds a WaveNet A2-Full model (channels=8, 23-layer canonical dilation).
fn build_wavenet_a2_full(
    data: &NamModelData,
    layer_raw: Option<serde_json::Value>,
) -> Result<Box<StaticModel>, ModelError> {
    let model = build_wavenet_a2_static::<8>(data, layer_raw, "A2-Full")?;
    Ok(Box::new(StaticModel::WavenetA2Full(Box::new(model))))
}

// =============================================================================
// A2 entry-point: static + dynamic
// =============================================================================

/// Builds any WaveNet A2 model (static fast-path or dynamic/cascade).
///
/// Called from [`super::build_wavenet`] after `is_a2_shape` confirms an A2
/// topology.
pub(crate) fn build_wavenet_a2(
    data: &NamModelData,
    topo: A2TopologyResult,
) -> Result<Box<StaticModel>, ModelError> {
    let layer_raw = data.config.layers.first().and_then(|l| l.layer_raw.clone());
    match topo {
        A2TopologyResult::KnownFastPath(3) => build_wavenet_a2_lite(data, layer_raw),
        A2TopologyResult::KnownFastPath(8) => build_wavenet_a2_full(data, layer_raw),
        A2TopologyResult::KnownFastPath(unexpected) => Err(ModelError::new(
            NamErrorCode::ModelBuildFailed,
            format!(
                "Unexpected A2 channels in KnownFastPath: {unexpected}. Only 3 (Lite) and 8 (Full) are supported."
            ),
        )),
        A2TopologyResult::Dynamic => build_wavenet_a2_dynamic(data),
    }
}

// =============================================================================
// A2 Max flagship dispatch verification (guard retired)
// =============================================================================

/// WaveNet A2 Max (`wavenet_a2_max.nam`) — parity verified (Fase 3, 2026-10-08).
///
/// Historical fail-closed guard (`reject_wavenet_a2_max_class`, KB-A2-MAX) was
/// retired after production f32 × NAMCore C++ golden reached **SNR 135.90 dB
/// (V1, ESR 2.57e-14)** and **SNR 135.97 dB (V2 48 kHz, ESR 2.53e-14)** —
/// parity gates 1–3 satisfied (see `docs/cpp_parity_map.md` §4.3 retired and §7.1).
//
/// **Scope:** A2 Dynamic models only.
#[cold]
#[inline(never)]
fn reject_wavenet_a2_max_class(_data: &NamModelData) -> Result<(), ModelError> {
    Ok(())
}

// =============================================================================
// A2 dynamic / cascade builder
// =============================================================================

/// Parses a `groups`-style unsigned field from a layer's raw JSON value.
///
/// Enforces the `u32` range (no silent truncation of hostile `> u32::MAX`
/// values) and rejects zero (a zero group count would produce
/// division-by-zero panics on the processing path).
fn parse_groups_field(
    value: Option<&serde_json::Value>,
    key: &str,
    ai: usize,
) -> Result<u32, ModelError> {
    let raw = value.and_then(|v| v.as_u64()).unwrap_or(1);
    let groups = u32::try_from(raw).map_err(|_| {
        ModelError::new(
            NamErrorCode::InvalidModelTopology,
            format!(
                "A2-Dynamic array[{ai}] {key} ({raw}) exceeds u32::MAX (hostile JSON rejection)"
            ),
        )
    })?;
    if groups == 0 {
        return Err(ModelError::new(
            NamErrorCode::InvalidModelTopology,
            format!("A2-Dynamic array[{ai}] {key} must be >= 1, got 0 (hostile JSON rejection)"),
        ));
    }
    Ok(groups)
}

/// Fail-closed divisibility validation for an A2-Dynamic `groups` field
/// (F-RES2-01/F-RES2-06).
///
/// `parse_groups_field` only bounds the value in range; a group count that
/// does not exactly divide its reshape operands (`lhs`/`rhs` — the real
/// channel counts consumed downstream by the grouped convolutions) silently
/// truncates the reshape arithmetic and desynchronizes the weight stream.
/// Such a model is rejected here, at the parsing point, with the same
/// hostile-JSON-rejection pattern used for the range checks — the builder
/// must never observe a non-divisor group count.
fn validate_groups_divides(
    groups: u32,
    lhs: usize,
    rhs: usize,
    key: &str,
    ai: usize,
) -> Result<(), ModelError> {
    let g = groups as usize;
    if !lhs.is_multiple_of(g) || !rhs.is_multiple_of(g) {
        log::warn!(
            "A2-Dynamic array[{ai}] {key}={groups} does not exactly divide its operands ({lhs}, {rhs}) — rejecting model"
        );
        return Err(ModelError::new(
            NamErrorCode::InvalidModelTopology,
            format!(
                "A2-Dynamic array[{ai}] {key} ({groups}) must exactly divide its operands ({lhs}, {rhs}) (hostile JSON rejection)"
            ),
        ));
    }
    Ok(())
}

/// Dilated-conv output channels for an A2-Dynamic layer: `2 × bottleneck`
/// when the layer's gating mode is Gated/Blended (the gate branch doubles the
/// conv output), `bottleneck` otherwise.
///
/// This mirrors the `conv_out` operand that `WaveNetA2Dyn` weight loading
/// derives from the layer's gating mode, so grouped-conv group counts are
/// validated against exactly the value the reshape will see.
fn a2_dynamic_conv_out(bottleneck: usize, gating: GatingMode) -> usize {
    if matches!(gating, GatingMode::Gated | GatingMode::Blended) {
        bottleneck * 2
    } else {
        bottleneck
    }
}

fn build_wavenet_a2_dynamic(data: &NamModelData) -> Result<Box<StaticModel>, ModelError> {
    reject_wavenet_a2_max_class(data)?;
    use crate::loader::nam_json::validation::{
        MAX_A2_DYN_BOTTLENECK, MAX_A2_DYN_CHANNELS, MAX_A2_HEAD_CHANNELS, MAX_HEAD_SIZE,
    };

    let num_arrays = data.config.layers.len();
    let total_weights = data.weights.len();
    let mut weight_pos: usize = 0;

    let declared_parent_in = data.config.in_channels;
    let l0_in = data.config.layers[0].input_size;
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
    let parent_in_channels = declared_parent_in.or(l0_in).unwrap_or(1);
    if num_arrays > 1 && parent_in_channels != 1 {
        return Err(ModelError::from(TopologyError {
            code: NamErrorCode::InvalidModelTopology,
            reason: format!(
                "WaveNet A2 multi-array cascade supports mono root input only (got in_channels={parent_in_channels})"
            ),
        }));
    }

    // Validate all array bounds and topologies upfront (before any allocation)
    // so hostile or malformed layer counts never reach the model builder.
    let mut resolved_topos: Vec<crate::loader::nam_json::A2TopologyVectors> =
        Vec::with_capacity(num_arrays);
    for (ai, layer_cfg) in data.config.layers.iter().enumerate() {
        let ch = layer_cfg.channels.unwrap_or(0);
        if ch == 0 || ch > MAX_A2_DYN_CHANNELS {
            return Err(ModelError::new(
                NamErrorCode::InvalidModelTopology,
                format!(
                    "A2-Dynamic array[{}] channels ({}) must be between 1 and {} (OOM/DoS protection)",
                    ai, ch, MAX_A2_DYN_CHANNELS
                ),
            ));
        }
        // Array 0 consumes the model's root input channels; subsequent cascade arrays consume the previous array's output channels.
        let in_ch = if ai == 0 {
            parent_in_channels
        } else {
            data.config.layers[ai - 1].channels.unwrap_or(1)
        };
        if in_ch == 0 || in_ch > MAX_A2_DYN_CHANNELS {
            return Err(ModelError::new(
                NamErrorCode::InvalidModelTopology,
                format!(
                    "A2-Dynamic array[{}] input_channels ({}) must be between 1 and {} (OOM/DoS protection)",
                    ai, in_ch, MAX_A2_DYN_CHANNELS
                ),
            ));
        }
        // Guard head, bottleneck, and condition dimensions against OOM/DoS ceilings.
        let head_sz = layer_cfg.head_size.unwrap_or(1);
        if head_sz == 0 || head_sz > MAX_HEAD_SIZE {
            return Err(ModelError::new(
                NamErrorCode::InvalidModelTopology,
                format!(
                    "A2-Dynamic array[{}] head_size ({}) must be between 1 and {} (OOM/DoS protection)",
                    ai, head_sz, MAX_HEAD_SIZE
                ),
            ));
        }
        let bn = layer_cfg.bottleneck.unwrap_or(ch);
        if bn == 0 || bn > MAX_A2_DYN_BOTTLENECK {
            return Err(ModelError::new(
                NamErrorCode::InvalidModelTopology,
                format!(
                    "A2-Dynamic array[{}] bottleneck ({}) must be between 1 and {} (OOM/DoS protection)",
                    ai, bn, MAX_A2_DYN_BOTTLENECK
                ),
            ));
        }
        let cond = layer_cfg.condition_size.unwrap_or(1);
        if cond > MAX_CONDITION_SIZE {
            return Err(ModelError::new(
                NamErrorCode::InvalidModelTopology,
                format!(
                    "A2-Dynamic array[{}] condition_size ({}) exceeds maximum {} (OOM/DoS protection)",
                    ai, cond, MAX_CONDITION_SIZE
                ),
            ));
        }
        let head1x1_out_channels = layer_cfg
            .layer_raw
            .as_ref()
            .and_then(|raw| raw.get("head1x1"))
            .and_then(|h| h.get("out_channels"))
            .and_then(|a| a.as_u64())
            .unwrap_or(bn as u64) as usize;
        if head1x1_out_channels == 0 || head1x1_out_channels > MAX_A2_HEAD_CHANNELS {
            return Err(ModelError::new(
                NamErrorCode::InvalidModelTopology,
                format!(
                    "A2-Dynamic array[{}] head1x1_out_channels ({}) must be between 1 and {} (OOM/DoS protection)",
                    ai, head1x1_out_channels, MAX_A2_HEAD_CHANNELS
                ),
            ));
        }
        // Validate per-layer kernel/dilation arrays before allocating any array state.
        resolved_topos.push(
            crate::loader::nam_json::validate_a2_layer_topology(layer_cfg)
                .map_err(ModelError::from)?,
        );
    }

    let l0 = &data.config.layers[0];
    let mut arrays: Vec<WaveNetA2Dyn> = Vec::with_capacity(num_arrays);

    for (ai, layer_cfg) in data.config.layers.iter().enumerate() {
        let channels = layer_cfg.channels.unwrap_or(0);
        let bottleneck = layer_cfg.bottleneck.unwrap_or(channels);
        let head_size = layer_cfg.head_size.unwrap_or(1);
        let input_channels = if ai == 0 {
            parent_in_channels
        } else {
            data.config.layers[ai - 1].channels.unwrap_or(1)
        };

        let topo = &resolved_topos[ai];
        let kernel_sizes = topo.kernel_sizes.clone();
        let dilations = topo.dilations.clone();
        let num_layers = topo.num_layers;

        let act_cfg = layer_cfg
            .parse_activation_config(num_layers)
            .map_err(|code| {
                ModelError::new(
                    code,
                    format!("WaveNet A2 array[{ai}] activation config invalid"),
                )
            })?;
        let (activations, gating_modes, secondary_activations) = (
            act_cfg.activations,
            act_cfg.gating_modes,
            act_cfg.secondary_activations,
        );

        let head1x1_active = layer_cfg
            .layer_raw
            .as_ref()
            .and_then(|raw| raw.get("head1x1"))
            .and_then(|h| h.get("active"))
            .and_then(|a| a.as_bool())
            .unwrap_or(false);

        let condition_size = layer_cfg.condition_size.unwrap_or(1);

        let head1x1_out_channels = layer_cfg
            .layer_raw
            .as_ref()
            .and_then(|raw| raw.get("head1x1"))
            .and_then(|h| h.get("out_channels"))
            .and_then(|a| a.as_u64())
            .unwrap_or(bottleneck as u64) as usize;
        let head_accum_size = if head1x1_active {
            head1x1_out_channels
        } else {
            bottleneck
        };
        let h1_groups = parse_groups_field(
            layer_cfg
                .layer_raw
                .as_ref()
                .and_then(|raw| raw.get("head1x1"))
                .and_then(|h| h.get("groups")),
            "head1x1.groups",
            ai,
        )?;
        let h1_in_size = if head1x1_active {
            // The grouped head1x1 reshape consumes `bottleneck / groups` input
            // channels and `head1x1_out_channels / groups` output channels —
            // both divisions must be exact (F-RES2-06).
            validate_groups_divides(
                h1_groups,
                bottleneck,
                head1x1_out_channels,
                "head1x1.groups",
                ai,
            )?;
            bottleneck / h1_groups as usize
        } else {
            bottleneck
        };

        // Head kernel size — legacy models use `head_size`/`head_bias` format
        // with implicit kernel=1; new models use `head.kernel_size` (already
        // validated against MAX_KERNEL_SIZE by `validate_a2_layer_topology`).
        let head_kernel_size = topo.head_kernel_size;

        let mut model = WaveNetA2Dyn::new(
            input_channels,
            channels,
            bottleneck,
            head_size,
            head_accum_size,
            h1_in_size,
            head_kernel_size,
            &kernel_sizes,
            &dilations,
            activations,
            gating_modes,
            secondary_activations,
        )
        .map_err(|e| e.with_context(format!("WaveNet A2 array[{ai}] construction failed")))?;
        model.head1x1_active = head1x1_active;
        model.head1x1_h1_in = h1_in_size;

        let head_bias = layer_cfg
            .head_bias
            .or_else(|| {
                layer_cfg
                    .layer_raw
                    .as_ref()
                    .and_then(|raw| raw.get("head"))
                    .and_then(|h| h.get("bias"))
                    .and_then(|b| b.as_bool())
            })
            .unwrap_or(ai == num_arrays - 1);
        model.head_bias = head_bias;

        // Group configs (per-array, uniform across layers inside the array).
        // Each group count must exactly divide the reshape operands it will
        // feed (F-RES2-01/F-RES2-06): the mixin maps `condition_size` →
        // per-layer `conv_out`; layer1x1 maps `bottleneck` → `channels`; the
        // dilated grouped conv maps `channels` → per-layer `conv_out`.
        let mixin_groups = parse_groups_field(
            layer_cfg
                .layer_raw
                .as_ref()
                .and_then(|raw| raw.get("groups_input_mixin")),
            "groups_input_mixin",
            ai,
        )?;
        for &gating in &model.gating_modes {
            validate_groups_divides(
                mixin_groups,
                condition_size,
                a2_dynamic_conv_out(bottleneck, gating),
                "groups_input_mixin",
                ai,
            )?;
        }
        model.mixin_groups = mixin_groups;
        let l1x1_groups = parse_groups_field(
            layer_cfg
                .layer_raw
                .as_ref()
                .and_then(|raw| raw.get("layer1x1"))
                .and_then(|l| l.get("groups")),
            "layer1x1.groups",
            ai,
        )?;
        validate_groups_divides(l1x1_groups, bottleneck, channels, "layer1x1.groups", ai)?;
        model.l1x1_groups = l1x1_groups;
        let groups_input = parse_groups_field(
            layer_cfg
                .layer_raw
                .as_ref()
                .and_then(|raw| raw.get("groups_input")),
            "groups_input",
            ai,
        )?;
        for &gating in &model.gating_modes {
            validate_groups_divides(
                groups_input,
                channels,
                a2_dynamic_conv_out(bottleneck, gating),
                "groups_input",
                ai,
            )?;
        }
        model.groups_input = groups_input;

        model.set_layer_raw(layer_cfg.layer_raw.clone());
        model.condition_size = condition_size;
        model.cond_scratch = AlignedVec::new(condition_size, 0.0f32).map_err(|e| {
            ModelError::new(
                e,
                format!(
                    "A2-Dynamic array[{ai}] cond_scratch allocation failed \
                     (condition_size={condition_size}): {e}"
                ),
            )
        })?;
        model.allocate_block_scratch()?;

        model
            .load_weights_inner(&data.weights, &mut weight_pos, total_weights)
            .map_err(|e| {
                with_weight_context(&format!("A2-Dynamic array[{ai}] weight load failed"), e)
            })?;

        arrays.push(model);
    }

    let mut cascade_head_scale = 1.0f32;
    if weight_pos < total_weights && total_weights - weight_pos == 1 {
        cascade_head_scale = data.weights[weight_pos];
        weight_pos += 1;
        info!(
            "[Dispatcher] A2-Dynamic: consumed trailing model-level head_scale={cascade_head_scale} (pos {weight_pos}/{total_weights})"
        );
    }

    if weight_pos != total_weights {
        return Err(ModelError::new(
            NamErrorCode::WeightCountMismatch,
            format!(
                "A2-Dynamic weight count mismatch: consumed {weight_pos}, but {total_weights} provided (remaining: {})",
                total_weights - weight_pos
            ),
        ));
    }

    let condition_size = l0.condition_size.unwrap_or(1);

    // Build condition_dsp sub-model if present.
    let condition_dsp = if let Some(ref cond_dsp_json) = data.config.condition_dsp
        && !cond_dsp_json.is_null()
    {
        let cond_dsp_data: NamModelData = serde::Deserialize::deserialize(cond_dsp_json)
            .map_err(|e| model_error_from_json(crate::loader::nam_json::JsonError::from(e)))?;
        // The nested sub-model never went through `parse_nam_json`, so the
        // root version-range/topology validation must be re-applied here
        // before the sub-model is built.
        validate_model_data(&cond_dsp_data).map_err(model_error_from_json)?;
        validate_condition_dsp_lstm(
            &cond_dsp_data,
            &arrays.iter().map(|a| a.condition_size).collect::<Vec<_>>(),
        )?;
        // C++ strict equality on declared effective rates (`model.cpp:923-932`).
        let cond_rate = crate::loader::sample_rate::effective_known_rate(&cond_dsp_data)?;
        if cond_rate != data.sample_rate {
            return Err(crate::common::diagnostics::NamErrorCode::NamJsonSampleRateMismatch.into());
        }
        let cond_model = crate::loader::dispatcher::build_model(&cond_dsp_data)?;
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
        for (ai, arr) in arrays.iter().enumerate() {
            if cond_out > arr.condition_size {
                return Err(ModelError::from(TopologyError {
                    code: NamErrorCode::InvalidModelTopology,
                    reason: format!(
                        "condition_dsp output channels ({cond_out}) exceed A2 array[{ai}] condition_size ({})",
                        arr.condition_size
                    ),
                }));
            }
        }
        info!(
            "[Dispatcher] A2-Dynamic condition_dsp built — architecture={}, in_channels={}, output_channels={}",
            cond_dsp_data.architecture, cond_in, cond_out
        );
        Some(cond_model)
    } else {
        if num_arrays == 1 && parent_in_channels != condition_size {
            return Err(ModelError::from(TopologyError {
                code: NamErrorCode::InvalidModelTopology,
                reason: format!(
                    "WaveNet A2 without condition_dsp requires condition_size ({condition_size}) == input_channels ({parent_in_channels})"
                ),
            }));
        }
        None
    };

    if num_arrays == 1 {
        let mut model = arrays.remove(0);
        model
            .set_condition_dsp(condition_dsp, WAVENET_MAX_NUM_FRAMES)
            .map_err(|e| e.with_context("WaveNet A2 condition_dsp setup failed"))?;
        // Single-array A2-Dynamic with a multi-channel head carries its
        // model-level `head_scale` as the trailing scalar (the head block for
        // `head_size > 1` does not consume a per-array scale). Fold it into the
        // per-channel head scale so the final output is scaled exactly like the
        // cascade path (`WaveNetA2Cascade::head_scale`).
        if model.head_size > 1 && cascade_head_scale != 1.0 {
            model.head_rechannel_scale.fill(cascade_head_scale);
        }
        info!(
            "[Dispatcher] WaveNet A2-Dynamic built — CH={}, BN={}, layers={}, weights={}",
            model.channels,
            model.bottleneck,
            model.num_layers,
            data.weights.len()
        );
        return Ok(Box::new(StaticModel::WavenetA2Dyn(Box::new(model))));
    }

    let mut cascade = WaveNetA2Cascade::try_new(arrays, condition_dsp, condition_size)
        .map_err(|e| ModelError::new(NamErrorCode::ModelBuildFailed, e.to_string()))?;
    cascade.head_scale = cascade_head_scale;
    info!(
        "[Dispatcher] WaveNet A2-Cascade built — {} arrays, CH=[{}], head_scale={}, weights={}",
        num_arrays,
        cascade
            .arrays
            .iter()
            .map(|a| a.channels.to_string())
            .collect::<Vec<_>>()
            .join(", "),
        cascade.head_scale,
        data.weights.len()
    );
    Ok(Box::new(StaticModel::WavenetA2Cascade(Box::new(cascade))))
}

// =============================================================================
// A1 topology builders
// =============================================================================

/// Detects the WaveNet A1 topology and branches to the correct submodule
/// builder.
///
/// Handles Standard, Lite, Feather, Nano, and Free/Dynamic topologies.
/// Called from [`super::build_wavenet`] when the model is not A2.
pub(crate) fn build_wavenet_a1(data: &NamModelData) -> Result<Box<StaticModel>, ModelError> {
    let topo = get_wavenet_topology(data);

    match topo {
        WavenetTopologyResult::Known(crate::loader::nam_json::NamWavenetTopology::Standard) => {
            let model = super::standard::build_wavenet_standard(data)?;
            Ok(Box::new(StaticModel::WavenetStandard(Box::new(model))))
        }
        WavenetTopologyResult::Known(crate::loader::nam_json::NamWavenetTopology::Lite) => {
            let model = super::lite::build_wavenet_lite(data)?;
            Ok(Box::new(StaticModel::WavenetLite(Box::new(model))))
        }
        WavenetTopologyResult::Known(crate::loader::nam_json::NamWavenetTopology::Feather) => {
            let model = super::feather::build_wavenet_feather(data)?;
            Ok(Box::new(StaticModel::WavenetFeather(Box::new(model))))
        }
        WavenetTopologyResult::Known(crate::loader::nam_json::NamWavenetTopology::Nano) => {
            let model = super::nano::build_wavenet_nano(data)?;
            Ok(Box::new(StaticModel::WavenetNano(Box::new(model))))
        }
        WavenetTopologyResult::Free(ref geom) => {
            let model = super::dynamic::build_wavenet_dynamic(data, geom)?;
            Ok(Box::new(StaticModel::WavenetDyn(Box::new(model))))
        }
        WavenetTopologyResult::Rejected { code, reason } => {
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
            let msg = format!(
                "WaveNet model rejected: {reason}. \
                 Detected: {} layer(s) with geometry {layer_info:?}",
                data.config.layers.len(),
            );
            Err(ModelError::from(TopologyError { code, reason: msg }))
        }
    }
}

#[cfg(test)]
#[path = "static_factory_test.rs"]
mod tests;
