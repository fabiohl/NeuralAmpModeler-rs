// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Fábio Henrique de Lima Silva (fhl.bsb@gmail.com) All rights reserved.

//! Loaded dual-mono model pair, sample-rate metadata, and plausibility bounds.

use crate::common::diagnostics::ModelInfo;
use crate::dsp::calibration::ModelCalibrationMeta;
use crate::models::{ModelGeometryError, StaticModel};
use log::warn;
use std::path::Path;

/// Default input level in dBu for models that do not specify metadata.
pub(crate) const DEFAULT_INPUT_LEVEL_DBU: f32 = 12.0;
/// Default reference loudness in dB for normalization.
pub(crate) const DEFAULT_LOUDNESS_DB: f32 = -18.0;
/// Default reference sample rate (NAM standard).
pub(crate) const DEFAULT_SAMPLE_RATE: f32 = 48000.0;
/// Maximum allowed model file size (256 MiB).
pub(crate) const MAX_MODEL_BYTES: u64 = 256 * 1024 * 1024;

/// Maximum absolute plausible value (dBu) for level/loudness metadata.
///
/// Anything beyond ±60 dBu is outside the physically meaningful range for
/// audio equipment and is treated as hostile/saturated metadata.
pub(crate) const MAX_PLAUSIBLE_DBU: f32 = 60.0;
/// Maximum plausible `head_scale` linear multiplier.
///
/// `head_scale` scales the model head output; production models use values
/// around 0.02–6.0. Anything above 100.0 (≈40 dB) is treated as hostile.
pub(crate) const MAX_PLAUSIBLE_HEAD_SCALE: f32 = 100.0;

/// Typed error for hostile metadata floats rejected by post-parse validation.
///
/// [`load_and_build_model`](crate::loader::load_and_build_model) validates
/// `input_level_dbu`, `output_level_dbu`, `loudness`, and `head_scale` after
/// parsing — for both `.nam` (JSON) and `.namb` (binary) paths. Non-finite or
/// implausible values are rejected so they can never contaminate gain staging
/// (`db_to_linear`) with NaN/Inf or zero gain (F-14).
#[derive(Debug, Clone, Copy, PartialEq, thiserror::Error)]
#[non_exhaustive]
pub enum MetadataError {
    /// A metadata float is non-finite (NaN, +Inf, or -Inf).
    #[error("metadata field '{field}' is not finite (value: {value:e})")]
    NonFinite {
        /// Metadata field name.
        field: &'static str,
        /// The non-finite value.
        value: f32,
    },
    /// A dBu metadata float is outside the plausible range (±60 dBu).
    #[error(
        "metadata field '{field}' is outside the plausible range: \
         {value:e} dBu (allowed: ±{max} dBu)"
    )]
    DbOutOfRange {
        /// Metadata field name.
        field: &'static str,
        /// The implausible value.
        value: f32,
        /// Maximum absolute plausible value in dBu.
        max: f32,
    },
    /// `head_scale` (linear multiplier) is outside the plausible range.
    #[error(
        "metadata field 'head_scale' is outside the plausible range: \
         {value:e} (allowed: 0.0 < x <= {max})"
    )]
    HeadScaleOutOfRange {
        /// The implausible value.
        value: f32,
        /// Maximum plausible linear multiplier.
        max: f32,
    },
}

/// Validates float metadata fields (`input_level_dbu`, `output_level_dbu`, `loudness`,
/// `head_scale`) for finiteness and plausible range (F-14).
///
/// Weights already reject NaN/Inf element-by-element; metadata does not go
/// through that path. A JSON value like `1e39` silently saturates to
/// `+Inf` when deserialized into `f32`, which would poison gain staging
/// (`db_to_linear`) with NaN/Inf/zero multipliers. This post-parse gate
/// applies uniformly to `.nam` and `.namb` loads.
pub(crate) fn validate_metadata_floats(
    meta: &crate::loader::nam_json::NamMetadata,
    head_scale: Option<f32>,
) -> Result<(), MetadataError> {
    let db_fields: [(&'static str, Option<f32>); 3] = [
        ("input_level_dbu", meta.input_level_dbu),
        ("output_level_dbu", meta.output_level_dbu),
        ("loudness", meta.loudness),
    ];
    for (field, value) in db_fields {
        if let Some(v) = value {
            if !v.is_finite() {
                // Structured rejection diagnostic for off-RT triage.
                // Metadata floats are validated post-parse (no file byte
                // offset is tracked for these top-level scalar fields).
                warn!(
                    "[Loader] Invalid field rejected: field='{}', value={:?}, offset_bytes={}",
                    field, v, 0
                );
                return Err(MetadataError::NonFinite { field, value: v });
            }
            if v.abs() > MAX_PLAUSIBLE_DBU {
                return Err(MetadataError::DbOutOfRange {
                    field,
                    value: v,
                    max: MAX_PLAUSIBLE_DBU,
                });
            }
        }
    }
    if let Some(v) = head_scale {
        if !v.is_finite() {
            warn!(
                "[Loader] Invalid field rejected: field='head_scale', value={:?}, offset_bytes={}",
                v, 0
            );
            return Err(MetadataError::NonFinite {
                field: "head_scale",
                value: v,
            });
        }
        if v <= 0.0 || v > MAX_PLAUSIBLE_HEAD_SCALE {
            return Err(MetadataError::HeadScaleOutOfRange {
                value: v,
                max: MAX_PLAUSIBLE_HEAD_SCALE,
            });
        }
    }
    Ok(())
}

/// Pair of loaded models with calibration metadata.
///
/// # Examples
///
/// A pair is produced by the loader; the accessors below read the model's
/// calibration metadata. This builds a minimal in-memory `Linear` model
/// without touching the filesystem:
///
/// ```
/// use neural_amp_modeler_rs::prelude::*;
///
/// let sys = SystemSnapshot::capture();
/// let json = br#"{"version":"0.7.0","architecture":"Linear",
///     "config":{"receptive_field":1,"bias":false},"weights":[1.0]}"#;
/// let pair = load_and_build_model_from_bytes(json, &sys, false, LoadOptions::default())?;
///
/// assert!(pair.mono().is_some());
/// // The synthetic model carries no metadata, so calibration reads are absent.
/// assert!(!pair.has_loudness());
/// assert!(pair.model_memory_bytes().is_some_and(|bytes| bytes > 0));
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[non_exhaustive]
pub struct LoadedModelPair {
    /// Model for the left channel.
    pub model_l: Option<Box<StaticModel>>,
    /// Model for the right channel.
    pub model_r: Option<Box<StaticModel>>,
    /// Input gain adjustment multiplier.
    pub input_mult_adj: f32,
    /// Output gain adjustment multiplier.
    pub output_mult_adj: f32,
    /// Native sample rate of the model.
    pub sample_rate: u32,
    /// Model architecture (e.g. "LSTM", "WaveNet").
    pub architecture: String,
    /// Model topology (e.g. "Standard", "1x64").
    pub topology: String,
    /// Optional model metadata.
    pub metadata: Option<crate::loader::nam_json::NamMetadata>,
    /// Weights layout format.
    pub weights_layout: String,
    /// The parsed root model data, retained so hosts can rebuild derived
    /// artifacts (e.g. the SRI polyphase bank) without re-reading the file.
    ///
    /// The weights are the same buffer the channel models were built from, so
    /// retaining it costs one extra reference to already-allocated memory.
    /// Hosts that do not need it may drop it immediately.
    pub model_data: Option<std::sync::Arc<crate::loader::nam_json::NamModelData>>,
}

impl LoadedModelPair {
    /// Borrows the left (mono) channel model, if one was loaded.
    ///
    /// For mono models the left channel carries the single model; this is the
    /// preferred accessor over reading the `model_l` field directly.
    pub fn mono(&self) -> Option<&StaticModel> {
        self.model_l.as_deref()
    }

    /// Mutably borrows the left (mono) channel model, if one was loaded.
    pub fn left_mut(&mut self) -> Option<&mut StaticModel> {
        self.model_l.as_deref_mut()
    }

    /// Mutably borrows both channel models as `(left, right)`.
    ///
    /// Each entry is `None` when that channel was not loaded. The two borrows
    /// are disjoint, so callers may hold them simultaneously.
    pub fn channels_mut(&mut self) -> (Option<&mut StaticModel>, Option<&mut StaticModel>) {
        (self.model_l.as_deref_mut(), self.model_r.as_deref_mut())
    }

    /// Overall recorded loudness from model metadata, if available.
    pub fn loudness(&self) -> Option<f32> {
        self.metadata.as_ref().and_then(|m| m.loudness)
    }

    /// Expected input level (dBu) for proper gain staging, if available.
    pub fn input_level_dbu(&self) -> Option<f32> {
        self.metadata.as_ref().and_then(|m| m.input_level_dbu)
    }

    /// Expected output level (dBu) for the model, if available.
    pub fn output_level_dbu(&self) -> Option<f32> {
        self.metadata.as_ref().and_then(|m| m.output_level_dbu)
    }

    /// Whether the model metadata contains a loudness value.
    pub fn has_loudness(&self) -> bool {
        self.loudness().is_some()
    }

    /// Whether the model metadata contains an input level (dBu) value.
    pub fn has_input_level_dbu(&self) -> bool {
        self.input_level_dbu().is_some()
    }

    /// Whether the model metadata contains an output level (dBu) value.
    pub fn has_output_level_dbu(&self) -> bool {
        self.output_level_dbu().is_some()
    }

    /// Builds a [`ModelInfo`] snapshot from this loaded pair and the source file path.
    pub fn model_info(&self, path: &Path) -> ModelInfo {
        ModelInfo {
            arch_label: self.architecture.clone(),
            topology: self.topology.clone(),
            channels: self.model_l.as_ref().map(|m| m.channels()).unwrap_or(0),
            receptive_field: self
                .model_l
                .as_ref()
                .map(|m| m.receptive_field())
                .unwrap_or(0),
            model_sample_rate: self.sample_rate,
            weights_layout: self.weights_layout.clone(),
            path_basename: crate::common::diagnostics::format::sanitize_model_basename(
                &path.to_string_lossy(),
            ),
        }
    }

    /// Returns the memory footprint (in bytes) of the active model, if loaded.
    pub fn model_memory_bytes(&self) -> Option<usize> {
        self.model_l.as_ref().map(|m| m.memory_footprint())
    }

    /// Consumes the pair and returns the owned channel models as
    /// `(left, right)`.
    ///
    /// Returns `None` when no left-channel model is present. Pairs produced by
    /// the loader always carry one, so `None` only occurs after the public
    /// `model_l` field was cleared by the caller.
    pub fn into_models(self) -> Option<(Box<StaticModel>, Option<Box<StaticModel>>)> {
        self.model_l.map(|left| (left, self.model_r))
    }

    /// Borrows the retained parsed root model data, if any.
    ///
    /// Hosts use this to rebuild derived artifacts (e.g. the SRI polyphase
    /// bank) without re-reading the model file from disk.
    pub fn model_data(&self) -> Option<&std::sync::Arc<crate::loader::nam_json::NamModelData>> {
        self.model_data.as_ref()
    }

    /// Takes ownership of the retained parsed root model data, if any.
    ///
    /// Used by hosts that need to keep the data alive across a model swap
    /// (e.g. to rebuild an oversampling bank when the factor changes).
    pub fn take_model_data(
        &mut self,
    ) -> Option<std::sync::Arc<crate::loader::nam_json::NamModelData>> {
        self.model_data.take()
    }

    /// Validates that the loaded channels fit a single-input host layout.
    ///
    /// Accepts `1 -> 1` and coupled `1 -> 2` models. Container submodels must
    /// share the parent's geometry, and an optional right replica must match the
    /// left channel. A pair without a left model has no geometry to violate and
    /// is accepted.
    pub fn validate_host_geometry(&self) -> Result<(), ModelGeometryError> {
        let Some(left) = self.model_l.as_deref() else {
            return Ok(());
        };
        validate_host_model_geometry(left)?;
        if let Some(right) = self.model_r.as_deref() {
            let expected = (left.in_channels(), left.num_output_channels());
            let actual = (right.in_channels(), right.num_output_channels());
            if actual != expected {
                return Err(ModelGeometryError::UnsupportedHostLayout {
                    in_channels: actual.0,
                    out_channels: actual.1,
                });
            }
        }
        Ok(())
    }

    /// Derives the calibration metadata (input/output levels and loudness) from this pair.
    pub fn calibration_meta(&self) -> ModelCalibrationMeta {
        ModelCalibrationMeta::from_loaded_model(self)
    }
}

/// Validates a single model against the host layout: `1 -> 1` or `1 -> 2`, with every
/// nested `Container` submodel matching the parent geometry.
pub fn validate_host_model_geometry(model: &StaticModel) -> Result<(), ModelGeometryError> {
    let in_ch = model.in_channels();
    let out_ch = model.num_output_channels();
    if in_ch != 1 || !matches!(out_ch, 1 | 2) {
        return Err(ModelGeometryError::UnsupportedHostLayout {
            in_channels: in_ch,
            out_channels: out_ch,
        });
    }
    if let StaticModel::Container(container) = model {
        for (_threshold, sub) in container.submodels() {
            if (sub.in_channels(), sub.num_output_channels()) != (in_ch, out_ch) {
                return Err(ModelGeometryError::UnsupportedHostLayout {
                    in_channels: sub.in_channels(),
                    out_channels: sub.num_output_channels(),
                });
            }
            validate_host_model_geometry(sub)?;
        }
    }
    Ok(())
}

impl std::fmt::Debug for LoadedModelPair {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LoadedModelPair")
            .field("model_l", &self.model_l.as_ref().map(|_| "StaticModel"))
            .field("model_r", &self.model_r.as_ref().map(|_| "StaticModel"))
            .field("input_mult_adj", &self.input_mult_adj)
            .field("output_mult_adj", &self.output_mult_adj)
            .field("sample_rate", &self.sample_rate)
            .field("architecture", &self.architecture)
            .field("topology", &self.topology)
            .field("metadata", &self.metadata)
            .field("weights_layout", &self.weights_layout)
            .field(
                "model_data",
                &self.model_data.as_ref().map(|_| "NamModelData"),
            )
            .finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn model_info_retains_only_sanitized_basename() {
        let pair = LoadedModelPair {
            model_l: None,
            model_r: None,
            input_mult_adj: 1.0,
            output_mult_adj: 1.0,
            sample_rate: 48000,
            architecture: "WaveNet".to_string(),
            topology: "Standard".to_string(),
            metadata: None,
            weights_layout: "Interleaved4WaveNet".to_string(),
            model_data: None,
        };

        assert_eq!(
            pair.model_info(Path::new("/home/alice/secret/amps/lead.nam"))
                .path_basename,
            "lead.nam"
        );
        assert_eq!(
            pair.model_info(Path::new(r"C:\Users\Alice\Documents\Amps\crunch.nam"))
                .path_basename,
            "crunch.nam"
        );
        assert_eq!(
            pair.model_info(Path::new(r"\\fileserver\profiles\Alice\clean.namb"))
                .path_basename,
            "clean.namb"
        );
    }
}
