// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Fábio Henrique de Lima Silva (fhl.bsb@gmail.com) All rights reserved.

//! Strongly-typed public error for model loading and construction.

use super::loaded_model_pair::MetadataError;
use super::nam_json::JsonError;
use super::namb::NambError;
use super::wav::WavError;
use crate::common::diagnostics::NamErrorCode;
use crate::models::ModelError;
use std::fmt;
use thiserror::Error;

/// Public error returned by [`load_and_build_model`](crate::loader::load_and_build_model)
/// and related loader facilities.
///
/// Each variant represents a distinct failure domain, enabling library consumers
/// (DAWs, audio hosts, plugins) to implement specialized recovery, user diagnostics,
/// and fallback logic without inspecting formatted strings or downcasting opaque
/// boxed errors.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum LoadError {
    /// The model file could not be opened or read (e.g. missing file, permission denied).
    #[error("I/O error reading model file: {0}")]
    Io(#[from] std::io::Error),

    /// The model file contains invalid UTF-8 data (`.nam` files must be valid UTF-8).
    #[error("Invalid UTF-8 encoding in model file: {0}")]
    InvalidUtf8(#[from] std::string::FromUtf8Error),

    /// Structured `.namb` binary format error.
    #[error("NAMB binary format error: {0}")]
    Namb(#[from] NambError),

    /// Structured `.nam` JSON format error.
    #[error("NAM JSON format error: {0}")]
    Json(#[from] JsonError),

    /// Structured `.wav` impulse response format error.
    #[error("WAV impulse response format error: {0}")]
    Wav(#[from] WavError),

    /// The file extension is not supported (only `.nam` and `.namb` are valid).
    #[error("Unsupported model file extension: {0}")]
    UnsupportedExtension(String),

    /// The model architecture or topology version is not supported by this engine build.
    #[error("Unsupported model architecture or topology: {0}")]
    UnsupportedArchitecture(String),

    /// The tensor dimensions declared in the file are inconsistent with weight counts.
    #[error("Inconsistent model dimensions: {0}")]
    DimensionMismatch(String),

    /// The model contains non-finite weights (`NaN` or `Inf`).
    #[error("Non-finite weights detected in model (NaN or Inf)")]
    NonFiniteWeights,

    /// The model file exceeds the maximum allowed size limit.
    #[error("Model file exceeds maximum allowed size")]
    ModelTooLarge,

    /// The model metadata contains invalid or hostile float values.
    #[error("Invalid model metadata: {0}")]
    InvalidMetadata(#[from] MetadataError),

    /// The file carries no usable `metadata` object (e.g. absent, JSON `null`,
    /// or outside the readable section for `.namb`).
    #[error("Model file contains no '{format}' metadata section")]
    MetadataNotFound {
        /// Source format the peek targeted (`"nam"` or `"namb"`).
        format: &'static str,
    },

    /// Model topology validation failed or requested unsupported feature topology.
    #[error("Invalid model topology ({code}): {reason}")]
    InvalidTopology {
        /// Diagnostic error code.
        code: crate::common::diagnostics::NamErrorCode,
        /// Detailed reason.
        reason: String,
    },

    /// Failed to instantiate or initialize the neural network model graph.
    #[error("Failed to build model instance: {0}")]
    ModelBuildFailed(String),

    /// An unclassified internal loader error occurred.
    #[error("Internal loader error: {0}")]
    Internal(String),
}

impl LoadError {
    /// Builds an actionable [`NamDiagnostic`](crate::common::diagnostics::NamDiagnostic)
    /// for this failure, pairing its message with the code's
    /// [`user_hint`](crate::common::diagnostics::NamErrorCode::user_hint) and the captured `sys` snapshot.
    ///
    /// Pure value construction: nothing is printed. Hosts render the result
    /// through [`NamDiagnostic::support_block`](crate::common::diagnostics::NamDiagnostic::support_block)
    /// or their own UI.
    #[cold]
    pub fn to_diagnostic(
        &self,
        sys: &crate::common::diagnostics::SystemSnapshot,
    ) -> crate::common::diagnostics::NamDiagnostic {
        let code = self.code();
        crate::common::diagnostics::NamDiagnostic::new(code, sys)
            .message(self.to_string())
            .hint(code.user_hint())
    }

    /// Returns the typed diagnostic [`NamErrorCode`](crate::common::diagnostics::NamErrorCode) associated with this load failure.
    pub fn code(&self) -> crate::common::diagnostics::NamErrorCode {
        use crate::common::diagnostics::NamErrorCode;

        match self {
            Self::Io(_) => NamErrorCode::FileReadError,
            Self::InvalidUtf8(_) => NamErrorCode::NamJsonParseError,
            Self::Namb(e) => match e {
                NambError::Truncated { .. } => NamErrorCode::NambTruncated,
                NambError::InvalidMagic(_) => NamErrorCode::NambInvalidMagic,
                NambError::InvalidVersion(_) => NamErrorCode::NambUnsupportedVersion,
                NambError::WeightsOffsetOutOfBounds { .. }
                | NambError::InvalidWeightsOffset { .. }
                | NambError::UnsupportedLayout { .. }
                | NambError::LayoutArchitectureMismatch { .. }
                | NambError::LayoutGeometryMismatch { .. }
                | NambError::InvalidHeaderField { .. } => NamErrorCode::NambInvalidHeaderField,
                NambError::CrcMismatch { .. } => NamErrorCode::NambCrc32Mismatch,
                NambError::CrcMissing { .. } | NambError::CrcMissingV1 => {
                    NamErrorCode::NambCrc32Missing
                }
                NambError::WeightsTooLarge { .. } => NamErrorCode::ModelTooLarge,
                NambError::NonFiniteWeight { .. } => NamErrorCode::NambNonFiniteWeight,
                NambError::MetadataNotUtf8 { .. } | NambError::MetadataJson(_) => {
                    NamErrorCode::NamJsonParseError
                }
            },
            Self::Json(e) => match e {
                JsonError::WeightsExceedLimit { .. } => NamErrorCode::NamJsonWeightsExceedLimit,
                JsonError::TrainingTooDeep { .. } => NamErrorCode::NamJsonTrainingTooDeep,
                JsonError::TrainingTooLarge { .. } => NamErrorCode::NamJsonTrainingTooLarge,
                JsonError::SubmodelsExceedLimit { .. } => NamErrorCode::NamJsonSubmodelsExceedLimit,
                JsonError::SubmodelsTooDeep { .. } => NamErrorCode::NamJsonSubmodelsTooDeep,
                JsonError::JsonValueExceedsLimit { .. } => NamErrorCode::NamJsonValueExceedsLimit,
                JsonError::JsonValueTooDeep { .. } => NamErrorCode::NamJsonValueTooDeep,
                JsonError::WeightNotFinite { .. } => NamErrorCode::NamJsonWeightNotFinite,
                JsonError::InvalidSampleRate { .. } => NamErrorCode::NamJsonInvalidSampleRate,
                JsonError::UnsupportedTopology { .. } => NamErrorCode::NamJsonUnsupportedTopology,
                JsonError::InvalidVersionFormat { .. } => NamErrorCode::NamJsonInvalidVersionFormat,
                JsonError::UnsupportedVersion { .. } => NamErrorCode::NamJsonUnsupportedVersion,
                JsonError::UnsupportedMultiChannel { .. } => {
                    NamErrorCode::NamJsonUnsupportedMultiChannel
                }
                JsonError::InvalidEnvelope { .. } => NamErrorCode::NamJsonInvalidEnvelope,
                JsonError::SequentialChildrenExceedLimit { .. } => {
                    NamErrorCode::SequentialChildrenExceedLimit
                }
                JsonError::Serde(_) => NamErrorCode::NamJsonParseError,
            },
            Self::Wav(e) => e.error_code(),
            Self::UnsupportedExtension(_) => NamErrorCode::UnknownExtension,
            Self::UnsupportedArchitecture(_) => NamErrorCode::UnsupportedArchitecture,
            Self::DimensionMismatch(_) => NamErrorCode::WeightCountMismatch,
            Self::NonFiniteWeights => NamErrorCode::NamJsonWeightNotFinite,
            Self::ModelTooLarge => NamErrorCode::ModelTooLarge,
            Self::InvalidMetadata(_) => NamErrorCode::InvalidMetadata,
            Self::MetadataNotFound { .. } => NamErrorCode::InvalidMetadata,
            Self::InvalidTopology { code, .. } => *code,
            Self::ModelBuildFailed(_) => NamErrorCode::ModelBuildFailed,
            Self::Internal(_) => NamErrorCode::ModelBuildFailed,
        }
    }
}

/// Failure returned by [`ModelLoader::load_detailed`](crate::loader::ModelLoader::load_detailed).
///
/// Wraps the legacy [`LoadError`] classification with the typed cause that the
/// classification may have consumed. [`LoadFailure::error`] and
/// [`LoadFailure::code`] are identical to what [`ModelLoader::load`](crate::loader::ModelLoader::load)
/// reports for the same input, and the legacy variants keep their shape. The
/// cause is additional information only.
///
/// [`LoadFailure::cause`] is `None` when the classification was derived from data
/// already reduced to text or a code before the capture point; no typed source is
/// invented in that case.
#[derive(Debug)]
#[non_exhaustive]
pub struct LoadFailure {
    error: LoadError,
    cause: Option<Box<dyn std::error::Error + Send + Sync + 'static>>,
}

impl LoadFailure {
    /// Pairs a legacy classification with the typed cause it would otherwise discard.
    pub(crate) fn with_cause(
        error: LoadError,
        cause: impl std::error::Error + Send + Sync + 'static,
    ) -> Self {
        Self {
            error,
            cause: Some(Box::new(cause)),
        }
    }

    /// Returns the legacy classification, identical to the error of [`ModelLoader::load`](crate::loader::ModelLoader::load).
    pub fn error(&self) -> &LoadError {
        &self.error
    }

    /// Consumes the failure and returns the legacy classification.
    pub fn into_error(self) -> LoadError {
        self.error
    }

    /// Returns the diagnostic code of the failure, as [`LoadError::code`] does.
    pub fn code(&self) -> NamErrorCode {
        self.error.code()
    }

    /// Returns the typed cause when one is available.
    ///
    /// Downcast the result with `downcast_ref::<T>()` to inspect the concrete type,
    /// for example [`JsonError`] or [`ModelError`]. Returns `None` when the failure
    /// carries no typed source.
    pub fn cause(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match &self.cause {
            Some(cause) => Some(cause.as_ref()),
            None => std::error::Error::source(&self.error),
        }
    }
}

impl fmt::Display for LoadFailure {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Display::fmt(&self.error, f)
    }
}

impl std::error::Error for LoadFailure {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        self.cause()
    }
}

impl From<LoadError> for LoadFailure {
    fn from(error: LoadError) -> Self {
        Self { error, cause: None }
    }
}

impl From<LoadFailure> for LoadError {
    fn from(failure: LoadFailure) -> Self {
        failure.error
    }
}

/// Builds a [`ModelError`](crate::models::ModelError) from a [`JsonError`],
/// reusing the same [`NamErrorCode`](crate::common::diagnostics::NamErrorCode)
/// classification as [`LoadError::code`] so dispatcher paths carry the same
/// diagnostic code the load path would have produced.
pub(crate) fn model_error_from_json(err: JsonError) -> ModelError {
    let detail = err.to_string();
    let code = LoadError::from(err).code();
    ModelError::new(code, detail)
}

impl From<ModelError> for LoadError {
    fn from(err: ModelError) -> Self {
        let code = err.code();
        if matches!(
            code,
            NamErrorCode::InvalidModelTopology
                | NamErrorCode::InvalidFeatureTopology
                | NamErrorCode::UnsupportedArchitecture
                | NamErrorCode::NamJsonUnknownActivation
                | NamErrorCode::NamJsonSampleRateMismatch
                | NamErrorCode::SequentialSampleRateMismatch
        ) {
            Self::InvalidTopology {
                code,
                reason: err.reason().to_owned(),
            }
        } else if code == NamErrorCode::WeightCountMismatch {
            Self::DimensionMismatch(err.to_string())
        } else {
            Self::ModelBuildFailed(err.to_string())
        }
    }
}
