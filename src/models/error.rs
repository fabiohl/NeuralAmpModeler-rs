// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Fábio Henrique de Lima Silva (fhl.bsb@gmail.com) All rights reserved.

//! Typed errors for model construction, weight ingestion, and state (re)allocation.

use crate::common::diagnostics::NamErrorCode;
use crate::loader::nam_json::TopologyError;
use std::fmt;

/// Typed failure reported by model constructors, weight setters, and
/// scratch-buffer (re)allocation.
///
/// Every failure carries its diagnostic [`NamErrorCode`] and a human-readable
/// reason. Match on [`ModelError::code`] to triage without parsing text.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct ModelError {
    code: NamErrorCode,
    reason: String,
}

impl ModelError {
    /// Creates a model error with an explicit diagnostic code and reason.
    pub fn new(code: NamErrorCode, reason: impl Into<String>) -> Self {
        Self {
            code,
            reason: reason.into(),
        }
    }

    /// Returns the diagnostic error code.
    pub fn code(&self) -> NamErrorCode {
        self.code
    }

    /// Returns the human-readable reason without the code prefix.
    pub fn reason(&self) -> &str {
        &self.reason
    }

    pub(crate) fn with_context(self, context: impl fmt::Display) -> Self {
        Self {
            code: self.code,
            reason: format!("{context}: {}", self.reason),
        }
    }
}

impl fmt::Display for ModelError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "[{}] {}", self.code.code(), self.reason)
    }
}

impl std::error::Error for ModelError {}

impl From<NamErrorCode> for ModelError {
    fn from(code: NamErrorCode) -> Self {
        Self::new(code, code.message())
    }
}

impl From<TopologyError> for ModelError {
    fn from(err: TopologyError) -> Self {
        Self::new(err.code, err.reason)
    }
}

/// Geometry violation for a model whose channel layout is not the single-channel
/// `1 -> 1` mapping required by a host.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum ModelGeometryError {
    /// The model declares a channel count other than one input and one output.
    #[error("model geometry must be 1 input x 1 output (got {in_channels} in, {out_channels} out)")]
    NotSingleChannel {
        /// Declared input channel count.
        in_channels: usize,
        /// Declared output channel count.
        out_channels: usize,
    },
    /// The model (or a container submodel) is not a mono or coupled-stereo host layout:
    /// one input and one or two outputs, consistent across the whole container.
    #[error(
        "model geometry must be 1 input x (1 or 2) outputs, consistent across submodels          (got {in_channels} in, {out_channels} out)"
    )]
    UnsupportedHostLayout {
        /// Declared input channel count.
        in_channels: usize,
        /// Declared output channel count.
        out_channels: usize,
    },
}

impl ModelGeometryError {
    /// Returns the `(in_channels, out_channels)` pair declared by the offending model.
    pub fn channels(&self) -> (usize, usize) {
        match *self {
            Self::NotSingleChannel {
                in_channels,
                out_channels,
            }
            | Self::UnsupportedHostLayout {
                in_channels,
                out_channels,
            } => (in_channels, out_channels),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::loader::nam_json::TopologyError;

    fn assert_error_bounds<E: std::error::Error + Send + Sync + 'static>() {}

    #[test]
    fn model_error_is_send_sync_static_error() {
        assert_error_bounds::<ModelError>();
        assert_error_bounds::<ModelGeometryError>();
    }

    #[test]
    fn model_error_preserves_code_and_reason() {
        let err = ModelError::new(NamErrorCode::WeightCountMismatch, "stream exhausted");
        assert_eq!(err.code(), NamErrorCode::WeightCountMismatch);
        assert_eq!(err.reason(), "stream exhausted");
        assert_eq!(err.to_string(), "[E1302] stream exhausted");
    }

    #[test]
    fn model_error_from_code_uses_code_message() {
        let err = ModelError::from(NamErrorCode::OutOfMemory);
        assert_eq!(err.code(), NamErrorCode::OutOfMemory);
        assert_eq!(err.reason(), NamErrorCode::OutOfMemory.message());
    }

    #[test]
    fn model_error_from_topology_error_keeps_code() {
        let topo = TopologyError {
            code: NamErrorCode::InvalidModelTopology,
            reason: "bad layout".to_owned(),
        };
        let err = ModelError::from(topo);
        assert_eq!(err.code(), NamErrorCode::InvalidModelTopology);
        assert_eq!(err.reason(), "bad layout");
    }

    #[test]
    fn model_geometry_error_reports_channels() {
        let err = ModelGeometryError::NotSingleChannel {
            in_channels: 2,
            out_channels: 1,
        };
        assert_eq!(
            err.to_string(),
            "model geometry must be 1 input x 1 output (got 2 in, 1 out)"
        );
    }
}
