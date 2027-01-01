// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Fábio Henrique de Lima Silva (fhl.bsb@gmail.com) All rights reserved.

//! Typed errors of the `.nam` JSON parser.

/// Typed errors of the `.nam` JSON parser.
#[derive(Debug)]
#[non_exhaustive]
pub enum JsonError {
    /// The `weights` array exceeds the float limit.
    WeightsExceedLimit {
        /// Number of floats received.
        got: usize,
        /// Maximum configured limit.
        max: usize,
    },
    /// The `metadata.training` field exceeds the JSON tree depth limit.
    TrainingTooDeep {
        /// Depth found.
        depth: usize,
        /// Maximum allowed depth.
        max_depth: usize,
    },
    /// The `metadata.training` field exceeds the size limit.
    TrainingTooLarge {
        /// Approximate size in bytes.
        size: usize,
        /// Maximum allowed size.
        max_size: usize,
    },
    /// The `submodels` array exceeds the count limit.
    SubmodelsExceedLimit {
        /// Number of submodels received.
        got: usize,
        /// Maximum allowed submodels.
        max: usize,
    },
    /// Container recursion depth exceeded (max depth enforced by dispatcher).
    SubmodelsTooDeep {
        /// Current recursion depth.
        depth: usize,
        /// Maximum allowed depth.
        max_depth: usize,
    },
    /// The document-wide `serde_json::Value` materialization budget was
    /// exceeded before the over-budget payload was fully materialized (A1).
    JsonValueExceedsLimit {
        /// Estimated cost at the point of rejection.
        cost: usize,
        /// Maximum allowed cost.
        max: usize,
    },
    /// A `serde_json::Value` field exceeded the structural depth ceiling.
    JsonValueTooDeep {
        /// Depth found.
        depth: usize,
        /// Maximum allowed depth.
        max_depth: usize,
    },
    /// A weight value is non-finite (NaN, +Inf, or -Inf).
    WeightNotFinite {
        /// Index (0-based) of the non-finite float in the weights array.
        index: usize,
        /// The non-finite value.
        value: f32,
    },
    /// The sample rate is invalid (non-finite, or a positive value that is not
    /// an integer exactly representable as `u32`).
    InvalidSampleRate {
        /// The invalid sample rate value.
        value: f32,
        /// Reason why it is invalid.
        reason: &'static str,
    },
    /// The topology specified in config exceeds OOM safety limits (MAX_LAYERS or MAX_HIDDEN_SIZE).
    UnsupportedTopology {
        /// The declared architecture.
        architecture: String,
        /// Description of the exceeded limit.
        issue: String,
        /// The specific limit that was exceeded.
        limit: usize,
    },
    /// The version string cannot be parsed as SemVer.
    InvalidVersionFormat {
        /// The raw version string that failed to parse.
        raw: String,
    },
    /// The version is outside the supported range (min 0.5.0, max 0.7.x).
    UnsupportedVersion {
        /// The raw version string.
        raw: String,
        /// Human-readable explanation.
        reason: String,
    },
    /// LSTM model has multi-channel I/O, which NeuralAmpModeler-rs does not support
    /// (C++ NAMcore supports arbitrary channels but no known .nam model uses them).
    UnsupportedMultiChannel {
        /// The architecture for context.
        architecture: String,
        /// Which channel field contains the non-mono value ("in_channels" or "out_channels").
        field: &'static str,
        /// The non-mono channel value found.
        value: usize,
    },
    /// The model JSON envelope is missing required fields or has invalid types.
    InvalidEnvelope {
        /// Description of why the envelope is invalid.
        reason: String,
    },
    /// The `Sequential` child budget is breached (per-level `config.models`
    /// count, total tree child count, or aggregate child weights).
    SequentialChildrenExceedLimit {
        /// Number of children (or weights) counted when the check fired.
        got: usize,
        /// Maximum allowed by the breached budget.
        max: usize,
    },
    /// Generic serde_json parse error, preserving the original cause.
    Serde(serde_json::Error),
}

impl PartialEq for JsonError {
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (
                Self::WeightsExceedLimit { got: a, max: b },
                Self::WeightsExceedLimit { got: c, max: d },
            ) => a == c && b == d,
            (
                Self::TrainingTooDeep {
                    depth: a,
                    max_depth: b,
                },
                Self::TrainingTooDeep {
                    depth: c,
                    max_depth: d,
                },
            ) => a == c && b == d,
            (
                Self::TrainingTooLarge {
                    size: a,
                    max_size: b,
                },
                Self::TrainingTooLarge {
                    size: c,
                    max_size: d,
                },
            ) => a == c && b == d,
            (
                Self::SubmodelsExceedLimit { got: a, max: b },
                Self::SubmodelsExceedLimit { got: c, max: d },
            ) => a == c && b == d,
            (
                Self::SubmodelsTooDeep {
                    depth: a,
                    max_depth: b,
                },
                Self::SubmodelsTooDeep {
                    depth: c,
                    max_depth: d,
                },
            ) => a == c && b == d,
            (
                Self::JsonValueExceedsLimit { cost: a, max: b },
                Self::JsonValueExceedsLimit { cost: c, max: d },
            ) => a == c && b == d,
            (
                Self::JsonValueTooDeep {
                    depth: a,
                    max_depth: b,
                },
                Self::JsonValueTooDeep {
                    depth: c,
                    max_depth: d,
                },
            ) => a == c && b == d,
            (
                Self::WeightNotFinite { index: a, value: b },
                Self::WeightNotFinite { index: c, value: d },
            ) => a == c && b == d,
            (
                Self::InvalidSampleRate {
                    value: a,
                    reason: b,
                },
                Self::InvalidSampleRate {
                    value: c,
                    reason: d,
                },
            ) => a == c && b == d,
            (
                Self::UnsupportedTopology {
                    architecture: a,
                    issue: b,
                    limit: c,
                },
                Self::UnsupportedTopology {
                    architecture: d,
                    issue: e,
                    limit: f,
                },
            ) => a == d && b == e && c == f,
            (Self::InvalidVersionFormat { raw: a }, Self::InvalidVersionFormat { raw: b }) => {
                a == b
            }
            (
                Self::UnsupportedVersion { raw: a, reason: b },
                Self::UnsupportedVersion { raw: c, reason: d },
            ) => a == c && b == d,
            (
                Self::UnsupportedMultiChannel {
                    architecture: a,
                    field: b,
                    value: c,
                },
                Self::UnsupportedMultiChannel {
                    architecture: d,
                    field: e,
                    value: f,
                },
            ) => a == d && b == e && c == f,
            (Self::InvalidEnvelope { reason: a }, Self::InvalidEnvelope { reason: b }) => a == b,
            (
                Self::SequentialChildrenExceedLimit { got: a, max: b },
                Self::SequentialChildrenExceedLimit { got: c, max: d },
            ) => a == c && b == d,
            // serde_json::Error is not PartialEq; compare the rendered messages.
            (Self::Serde(a), Self::Serde(b)) => a.to_string() == b.to_string(),
            _ => false,
        }
    }
}

impl std::fmt::Display for JsonError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::WeightsExceedLimit { got, max } => {
                write!(
                    f,
                    "weights array exceeds limit ({} floats, max is {})",
                    got, max
                )
            }
            Self::TrainingTooDeep { depth, max_depth } => {
                write!(
                    f,
                    "metadata.training JSON tree too deep (depth {}, max is {})",
                    depth, max_depth
                )
            }
            Self::TrainingTooLarge { size, max_size } => {
                write!(
                    f,
                    "metadata.training JSON too large ({} bytes, max is {} bytes)",
                    size, max_size
                )
            }
            Self::SubmodelsExceedLimit { got, max } => {
                write!(
                    f,
                    "submodels array exceeds limit ({} submodels, max is {})",
                    got, max
                )
            }
            Self::SubmodelsTooDeep { depth, max_depth } => {
                write!(
                    f,
                    "container nesting too deep (depth {}, max is {})",
                    depth, max_depth
                )
            }
            Self::JsonValueExceedsLimit { cost, max } => {
                write!(
                    f,
                    "JSON value budget exceeded while deserializing ({} units, max is {})",
                    cost, max
                )
            }
            Self::JsonValueTooDeep { depth, max_depth } => {
                write!(
                    f,
                    "JSON value too deeply nested (depth {}, max is {})",
                    depth, max_depth
                )
            }
            Self::WeightNotFinite { index, value } => {
                write!(
                    f,
                    "weight at index {} is not finite (value: {:e})",
                    index, value
                )
            }
            Self::InvalidSampleRate { value, reason } => {
                write!(
                    f,
                    "sample rate is invalid (value: {}, reason: {})",
                    value, reason
                )
            }
            Self::UnsupportedTopology {
                architecture,
                issue,
                limit,
            } => {
                write!(
                    f,
                    "unsupported topology: architecture={} — {} (limit={})",
                    architecture, issue, limit
                )
            }
            Self::InvalidVersionFormat { raw } => {
                write!(f, "invalid version format: '{raw}' is not valid SemVer")
            }
            Self::UnsupportedVersion { raw, reason } => {
                write!(f, "unsupported version '{raw}': {reason}")
            }
            Self::UnsupportedMultiChannel {
                architecture,
                field,
                value,
            } => {
                write!(
                    f,
                    "{architecture} {field}={value} is not supported — NeuralAmpModeler-rs only supports mono models. \
                     C++ NAMcore accepts multi-channel LSTM but no known production .nam model uses this feature."
                )
            }
            Self::InvalidEnvelope { reason } => {
                write!(f, "invalid model envelope: {reason}")
            }
            Self::SequentialChildrenExceedLimit { got, max } => {
                write!(
                    f,
                    "sequential child budget exceeded ({} children/weights, max is {})",
                    got, max
                )
            }
            Self::Serde(e) => write!(f, "JSON parse error: {}", e),
        }
    }
}

impl std::error::Error for JsonError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Serde(e) => Some(e),
            _ => None,
        }
    }
}

impl From<serde_json::Error> for JsonError {
    fn from(e: serde_json::Error) -> Self {
        JsonError::Serde(e)
    }
}

#[cfg(test)]
#[path = "error_test.rs"]
mod error_test;
