// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Fábio Henrique de Lima Silva (fhl.bsb@gmail.com) All rights reserved.

//! A2 layer topology resolution and validation before dynamic allocation.

use super::TopologyError;
use crate::common::diagnostics::NamErrorCode;
use crate::loader::nam_json::model::NamLayerConfig;
use crate::loader::nam_json::validation::{MAX_DILATION, MAX_DILATIONS_PER_ARRAY, MAX_KERNEL_SIZE};
use crate::models::a2::params::{A2_DILATIONS, A2_KERNEL_SIZES};

fn topo_err(reason: String) -> TopologyError {
    TopologyError {
        code: NamErrorCode::InvalidModelTopology,
        reason,
    }
}

/// Resolved A2 layer-array topology vectors, mirroring the resolution performed
/// by `build_wavenet_a2_dynamic` (scalar `kernel_size`, plural `kernel_sizes`,
/// or the canonical A2 constant table).
#[derive(Debug, Clone, PartialEq)]
pub struct A2TopologyVectors {
    /// Effective per-layer kernel sizes.
    pub kernel_sizes: Vec<usize>,
    /// Effective per-layer dilations.
    pub dilations: Vec<usize>,
    /// Number of layers (`kernel_sizes.len()`).
    pub num_layers: usize,
    /// Head convolution kernel size (`layer_raw.head.kernel_size`, default 1).
    pub head_kernel_size: usize,
}

/// Validates the A2 layer-array topology *before any allocation*.
///
/// Fail-closed hardening:
/// - Diverging `kernel_sizes`/`dilations`/activation-array lengths are
///   rejected here instead of panicking on `assert_eq!` in `WaveNetA2Dyn::new`
///   or silently falling back to default activations.
/// - Zero kernel sizes are rejected (would underflow `kernel - 1`).
/// - Unbounded layer counts are rejected (each layer allocates a
///   page-mapped `MirroredBuffer`; a hostile 100k-element array would exhaust
///   VMAs/mmap).
pub fn validate_a2_layer_topology(
    layer: &NamLayerConfig,
) -> Result<A2TopologyVectors, TopologyError> {
    let kernel_sizes = if let Some(ks) = layer.kernel_sizes.clone() {
        ks
    } else if let Some(ks_scalar) = layer.kernel_size {
        let dils = layer
            .dilations
            .clone()
            .unwrap_or_else(|| A2_DILATIONS.to_vec());
        vec![ks_scalar; dils.len()]
    } else {
        A2_KERNEL_SIZES.to_vec()
    };
    let dilations = layer
        .dilations
        .clone()
        .unwrap_or_else(|| A2_DILATIONS.to_vec());
    let num_layers = kernel_sizes.len();

    if dilations.len() != num_layers {
        return Err(topo_err(format!(
            "A2 layer-array kernel_sizes length ({num_layers}) != dilations length ({}) — \
             topology divergence rejected before allocation (F-02)",
            dilations.len()
        )));
    }
    if num_layers == 0 {
        return Err(topo_err("A2 layer-array has zero layers".to_string()));
    }
    if num_layers > MAX_DILATIONS_PER_ARRAY {
        return Err(topo_err(format!(
            "A2 layer-array has {num_layers} layers, exceeding maximum {} — \
             DoS/OOM protection (F-04)",
            MAX_DILATIONS_PER_ARRAY
        )));
    }
    for (i, &k) in kernel_sizes.iter().enumerate() {
        if k == 0 {
            return Err(topo_err(format!(
                "A2 layer-array kernel_sizes[{i}] is 0 — must be >= 1 (F-03)"
            )));
        }
        if k > MAX_KERNEL_SIZE {
            return Err(topo_err(format!(
                "A2 layer-array kernel_sizes[{i}] ({k}) exceeds maximum {MAX_KERNEL_SIZE}"
            )));
        }
    }
    for (i, &d) in dilations.iter().enumerate() {
        if d == 0 {
            return Err(topo_err(format!(
                "A2 layer-array dilations[{i}] is 0 — must be >= 1"
            )));
        }
        if d > MAX_DILATION {
            return Err(topo_err(format!(
                "A2 layer-array dilations[{i}] ({d}) exceeds maximum {MAX_DILATION}"
            )));
        }
    }

    let head_kernel_size = layer
        .head_kernel_size
        .or_else(|| {
            layer
                .layer_raw
                .as_ref()
                .and_then(|raw| raw.get("head"))
                .and_then(|h| h.get("kernel_size"))
                .and_then(|k| k.as_u64())
                .and_then(|k| usize::try_from(k).ok())
        })
        .unwrap_or(1);
    if head_kernel_size == 0 {
        return Err(topo_err(
            "A2 layer-array head kernel_size must be >= 1".to_string(),
        ));
    }
    if head_kernel_size > MAX_KERNEL_SIZE {
        return Err(topo_err(format!(
            "A2 layer-array head kernel_size ({head_kernel_size}) exceeds maximum {MAX_KERNEL_SIZE}"
        )));
    }

    // C++ model.cpp:1228-1232: layer1x1_post_film cannot be active when layer1x1.active is false.
    // C++ model.cpp:1205-1215: a FiLM object defaults active=true; boolean false disables it;
    // any non-object, non-false value is malformed.
    let layer1x1_active = layer
        .layer_raw
        .as_ref()
        .and_then(|raw| raw.get("layer1x1"))
        .and_then(|l| l.get("active"))
        .and_then(|a| a.as_bool())
        .unwrap_or(false);

    let layer1x1_post_film_active = match layer
        .layer_raw
        .as_ref()
        .and_then(|raw| raw.get("layer1x1_post_film"))
    {
        None | Some(serde_json::Value::Bool(false)) => false,
        Some(serde_json::Value::Object(obj)) => match obj.get("active") {
            None => true,
            Some(v) => v.as_bool().ok_or_else(|| {
                topo_err("FiLM config 'layer1x1_post_film': 'active' must be a boolean".to_string())
            })?,
        },
        Some(other) => {
            return Err(topo_err(format!(
                "FiLM config 'layer1x1_post_film': expected an object or boolean false, got {other}"
            )));
        }
    };

    if layer1x1_post_film_active && !layer1x1_active {
        return Err(topo_err(
            "layer1x1_post_film cannot be active when layer1x1.active is false".to_string(),
        ));
    }

    // F-02: when activation/gating/secondary vectors are present as arrays,
    // their length must match num_layers — no silent fallback on divergence.
    if let Some(ref raw) = layer.layer_raw {
        for key in ["activation", "gating_mode", "secondary_activation"] {
            if let Some(arr) = raw.get(key).and_then(|v| v.as_array())
                && arr.len() != num_layers
            {
                return Err(topo_err(format!(
                    "A2 layer-array `{key}` array length ({}) != num_layers ({num_layers}) — \
                     topology divergence rejected before allocation (F-02)",
                    arr.len()
                )));
            }
        }
    }

    if let Some(ch) = layer.channels {
        let head_dilation = layer.head_dilation.unwrap_or(1);
        super::budget::compute_state_budget_per_layer(
            std::slice::from_ref(&dilations),
            std::slice::from_ref(&kernel_sizes),
            std::slice::from_ref(&ch),
            std::slice::from_ref(&head_kernel_size),
            std::slice::from_ref(&head_dilation),
        )?;
    }

    Ok(A2TopologyVectors {
        kernel_sizes,
        dilations,
        num_layers,
        head_kernel_size,
    })
}
