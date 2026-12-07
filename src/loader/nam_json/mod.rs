// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Fábio Henrique de Lima Silva (fhl.bsb@gmail.com) All rights reserved.

//! Parser for the .nam format (JSON)
//!
//! Loads tensors and metadata outside the RT path.

/// Layer activation and gating-mode parsing helpers.
pub mod activation_parser;
/// Serde data structures for `.nam` JSON payloads.
pub mod data;
/// Typed JSON parsing and schema-validation errors.
pub mod error;
/// Model configuration, layer config, and head structs.
pub mod model;
/// `.nam` JSON deserialization and finite-weight validation.
pub mod parse;
/// Architecture-specific topology detection and dimension bounds.
pub mod topology;
pub(crate) mod validation;

// Re-export validation constants for integration tests (F2 — adversarial dimension fuzzing)
pub use validation::{
    MAX_A2_DYN_BOTTLENECK, MAX_A2_DYN_CHANNELS, MAX_A2_HEAD_CHANNELS, MAX_CONDITION_SIZE,
    MAX_CONVNET_CHANNELS, MAX_CONVNET_KERNEL_SIZE, MAX_DILATION, MAX_DILATIONS_PER_ARRAY,
    MAX_HEAD_CHANNELS, MAX_HEAD_KERNEL_SIZE, MAX_HEAD_OUT_CHANNELS, MAX_HEAD_SIZE, MAX_HIDDEN_SIZE,
    MAX_KERNEL_SIZE, MAX_LAYERS, MAX_LINEAR_CHANNELS, MAX_LSTM_HIDDEN_SIZE, MAX_LSTM_IO_CHANNELS,
    MAX_LSTM_LAYERS, MAX_RECEPTIVE_FIELD, MAX_SEQUENTIAL_DEPTH, MAX_SEQUENTIAL_TOTAL_CHILDREN,
    MAX_SEQUENTIAL_TOTAL_WEIGHTS, MAX_TOTAL_STATE_FRAMES, MAX_WAVENET_ARRAYS,
    MAX_WAVENET_FREE_CHANNELS,
};

pub(crate) use activation_parser::try_parse_activation;
pub use activation_parser::{
    LayerActivationConfig, parse_activations_from_json, parse_gating_modes_from_json,
    parse_layer_activations, parse_secondary_activations_from_json,
};
pub use data::{
    JsonError, LinearImplementation, NamConfig, NamDate, NamLayerConfig, NamMetadata, NamModelData,
    SlimmableConfig, SlimmableKwargs, WeightsLayout,
};
pub use parse::parse_nam_json;
pub(crate) use parse::validate_model_data;

/// Returns `true` when the model is routed to the A2 engine.
///
/// Covers both the canonical A2 fast path and scalar-form A2-Dynamic models
/// (`kernel_size` + `dilations` without `kernel_sizes`). The A2 builders
/// consume the raw weight stream in A2 order and do not interpret
/// `WeightsLayout`, so optimized layouts that assume a generic WaveNet graph
/// must be rejected for every A2 shape.
pub(crate) fn is_a2_model(data: &NamModelData) -> bool {
    is_a2_shape(data).is_some() || data.is_wavenet_a2()
}
#[cfg(test)]
pub(crate) use topology::parse_semver;
pub use topology::{
    A2TopologyResult, A2TopologyVectors, ConvNetFormat, ConvNetTopology, FreeWavenetGeometry,
    LinearTopology, LstmTopology, NamWavenetTopology, SequentialChildTopology, SequentialTopology,
    TopologyError, WavenetTopologyResult, get_convnet_topology, get_linear_topology,
    get_lstm_topology, get_sequential_topology, get_wavenet_topology, is_a2_shape,
    validate_a2_layer_topology,
};
pub use validation::validate_envelope;

#[cfg(test)]
#[path = "../nam_json_test.rs"]
mod nam_json_test;

#[cfg(test)]
#[path = "validation_test.rs"]
mod validation_test;
