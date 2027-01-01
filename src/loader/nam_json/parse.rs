// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Fábio Henrique de Lima Silva (fhl.bsb@gmail.com) All rights reserved.

//! High-level parsing function for the `.nam` format (JSON).

use super::data::{JsonError, NamModelData};
use super::validation::{
    MAX_HIDDEN_SIZE, MAX_JSON_VALUE_COST, MAX_LAYERS, clear_last_typed_parse_error,
    install_json_budget, take_last_typed_parse_error,
};

/// Parses a `.nam` JSON document with the default document-wide budget.
///
/// The document is deserialized **in one streaming pass** into
/// [`NamModelData`]: the root `weights` array goes straight into `Vec<f32>`
/// under `MAX_WEIGHTS`, so the generic JSON
/// tree is never materialized for it (A1). Remaining `serde_json::Value`
/// payloads (layer raw objects, `condition_dsp`, `head`, submodel/sequential
/// envelopes) share one aggregate budget
/// (`MAX_JSON_VALUE_COST`) and are rejected with typed errors before the
/// over-budget portion is fully materialized.
///
/// Envelope validation is performed by the root visitor while streaming, so
/// missing/typed-null/wrong-type required fields still yield
/// [`JsonError::InvalidEnvelope`]. Because validation is single-pass, error
/// precedence follows document order: the first offending token/field wins,
/// and missing required fields are reported after the map is exhausted. This
/// differs from the previous two-phase parser, where envelope errors always
/// preceded field-level errors.
///
/// Typed-error preservation: serde visitors reject hostile fields with
/// typed `JsonError` variants (e.g. `WeightNotFinite`, `InvalidSampleRate`,
/// `JsonValueExceedsLimit`), but `serde_json::Error` only preserves their
/// `Display` string. On failure the typed variant recorded by the visitor is
/// recovered so callers can map the exact `NamErrorCode`.
pub fn parse_nam_json(json_str: &str) -> Result<NamModelData, JsonError> {
    parse_nam_json_with_budget(json_str, MAX_JSON_VALUE_COST)
}

/// Internal entry point with an explicit `Value`-materialization budget.
///
/// Used by product tests to exercise the guard on small inputs without
/// building large documents or relying on OOM.
pub(crate) fn parse_nam_json_with_budget(
    json_str: &str,
    max_value_cost: usize,
) -> Result<NamModelData, JsonError> {
    let max_bytes = crate::loader::loaded_model_pair::MAX_MODEL_BYTES;
    if (json_str.len() as u64) > max_bytes {
        return Err(JsonError::JsonValueExceedsLimit {
            cost: json_str.len(),
            max: usize::try_from(max_bytes).unwrap_or(usize::MAX),
        });
    }
    clear_last_typed_parse_error();
    let _budget = install_json_budget(max_value_cost);
    let data: NamModelData = match serde_json::from_str(json_str) {
        Ok(data) => data,
        Err(e) => {
            return Err(take_last_typed_parse_error().unwrap_or(JsonError::Serde(e)));
        }
    };
    validate_model_data(&data)?;
    Ok(data)
}

/// Consolidated post-deserialization validation of a [`NamModelData`]:
/// version-range enforcement ([`validate_version`]) plus OOM-safety topology
/// limits ([`validate_topology_limits`]).
///
/// [`parse_nam_json`] applies this to the root of every `.nam` file.
/// Sub-models deserialized from raw `serde_json::Value` (e.g. the nested
/// `condition_dsp` of a WaveNet model) bypass `parse_nam_json` and must call
/// this function explicitly before construction, so a nested sub-model can
/// never bypass the version range enforced for the root model.
pub(crate) fn validate_model_data(data: &NamModelData) -> Result<(), JsonError> {
    validate_version(data)?;
    validate_topology_limits(data)
}

/// Validates the `.nam` version field against NAMcore-compatible SemVer
/// ranges.
///
/// - Missing version → error (required for forward-compat enforcement).
/// - Unparseable version → `InvalidVersionFormat`.
/// - Version < 0.5.0 → `UnsupportedVersion` (below minimum).
/// - Version > 0.7.x (major > 0 or minor > 7) → `UnsupportedVersion`
///   (exceeds maximum supported).
/// - Version 0.7.x with patch > 0 → accepted with a `warn!` log
///   (partial compatibility, mirrors NAMcore PARTIAL).
fn validate_version(data: &NamModelData) -> Result<(), JsonError> {
    use super::topology::parse_semver;
    use log::warn;

    let version_str = data
        .version
        .as_deref()
        .ok_or_else(|| JsonError::UnsupportedVersion {
            raw: "(missing)".to_string(),
            reason: "version field is required; .nam files without a version are not supported"
                .to_string(),
        })?;

    let (major, minor, patch) =
        parse_semver(version_str).ok_or_else(|| JsonError::InvalidVersionFormat {
            raw: version_str.to_string(),
        })?;

    if major > 0 || minor > 7 {
        return Err(JsonError::UnsupportedVersion {
            raw: version_str.to_string(),
            reason: format!("version {version_str} exceeds maximum supported 0.7.x"),
        });
    }

    if major == 0 && minor < 5 {
        return Err(JsonError::UnsupportedVersion {
            raw: version_str.to_string(),
            reason: format!("version {version_str} is below minimum supported 0.5.0"),
        });
    }

    if major == 0 && minor == 7 && patch > 0 {
        warn!(
            "NAM file version {version_str} exceeds 0.7.0 — \
             loading with partial compatibility. Some features may not be \
             available or may behave differently from the reference NAMcore."
        );
    }

    Ok(())
}

fn validate_topology_limits(data: &NamModelData) -> Result<(), JsonError> {
    let layers = data.config.layers.len();
    if layers > MAX_LAYERS {
        return Err(JsonError::UnsupportedTopology {
            architecture: data.architecture.clone(),
            issue: format!(
                "config.layers has {} entries (max is {})",
                layers, MAX_LAYERS
            ),
            limit: MAX_LAYERS,
        });
    }

    if let Some(hidden_size) = data.config.hidden_size
        && hidden_size > MAX_HIDDEN_SIZE
    {
        return Err(JsonError::UnsupportedTopology {
            architecture: data.architecture.clone(),
            issue: format!(
                "config.hidden_size={} exceeds maximum {}",
                hidden_size, MAX_HIDDEN_SIZE
            ),
            limit: MAX_HIDDEN_SIZE,
        });
    }

    Ok(())
}
