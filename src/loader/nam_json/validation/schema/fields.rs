// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Fábio Henrique de Lima Silva (fhl.bsb@gmail.com) All rights reserved.

//! Field-specific serde deserializers and `.nam` envelope validation.

use serde::{Deserialize, Deserializer};

use super::super::super::error::JsonError;
use super::super::record_last_typed_parse_error;
use super::super::semantic::MAX_SEQUENTIAL_TOTAL_CHILDREN;
use super::budget::MAX_SUBMODELS;

/// Custom deserializer for `config.submodels: Option<Vec<serde_json::Value>>`
/// that enforces a maximum of 8 submodels. Nested containers are allowed —
/// recursion depth is enforced by the dispatcher.
pub(crate) fn deserialize_submodels<'de, D>(
    deserializer: D,
) -> Result<Option<Vec<serde_json::Value>>, D::Error>
where
    D: Deserializer<'de>,
{
    deserializer.deserialize_option(SubmodelsOptionVisitor)
}

struct SubmodelsOptionVisitor;

struct BoundedSeqVisitor {
    max: usize,
    make_err: fn(usize, usize) -> JsonError,
}

impl<'de> serde::de::Visitor<'de> for BoundedSeqVisitor {
    type Value = Vec<serde_json::Value>;

    fn expecting(&self, formatter: &mut std::fmt::Formatter) -> std::fmt::Result {
        formatter.write_str("a bounded array of JSON entries")
    }

    fn visit_seq<A>(self, mut seq: A) -> Result<Self::Value, A::Error>
    where
        A: serde::de::SeqAccess<'de>,
    {
        let mut arr = Vec::new();
        while let Some(elem) = seq.next_element::<serde_json::Value>()? {
            if arr.len() >= self.max {
                let err = (self.make_err)(arr.len() + 1, self.max);
                let msg = err.to_string();
                record_last_typed_parse_error(err);
                return Err(serde::de::Error::custom(msg));
            }
            arr.push(elem);
        }
        Ok(arr)
    }
}

impl<'de> serde::de::Visitor<'de> for SubmodelsOptionVisitor {
    type Value = Option<Vec<serde_json::Value>>;

    fn expecting(&self, formatter: &mut std::fmt::Formatter) -> std::fmt::Result {
        formatter.write_str("an optional array of submodel entries")
    }

    fn visit_none<E>(self) -> Result<Self::Value, E>
    where
        E: serde::de::Error,
    {
        Ok(None)
    }

    fn visit_unit<E>(self) -> Result<Self::Value, E>
    where
        E: serde::de::Error,
    {
        Ok(None)
    }

    fn visit_some<D>(self, deserializer: D) -> Result<Self::Value, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        let arr = deserializer.deserialize_seq(BoundedSeqVisitor {
            max: MAX_SUBMODELS,
            make_err: |got, max| JsonError::SubmodelsExceedLimit { got, max },
        })?;
        Ok(Some(arr))
    }
}

/// Custom deserializer for `config.models: Option<Vec<serde_json::Value>>`
/// (Sequential architecture) that enforces the per-level child-count cap.
/// The aggregate tree budget (total children and total weights across nested
/// `Sequential` descendants) is enforced by the topology scan
/// (`topology/sequential.rs`) with checked arithmetic.
pub(crate) fn deserialize_models<'de, D>(
    deserializer: D,
) -> Result<Option<Vec<serde_json::Value>>, D::Error>
where
    D: Deserializer<'de>,
{
    deserializer.deserialize_option(ModelsOptionVisitor)
}

struct ModelsOptionVisitor;

impl<'de> serde::de::Visitor<'de> for ModelsOptionVisitor {
    type Value = Option<Vec<serde_json::Value>>;

    fn expecting(&self, formatter: &mut std::fmt::Formatter) -> std::fmt::Result {
        formatter.write_str("an optional array of sequential child models")
    }

    fn visit_none<E>(self) -> Result<Self::Value, E>
    where
        E: serde::de::Error,
    {
        Ok(None)
    }

    fn visit_unit<E>(self) -> Result<Self::Value, E>
    where
        E: serde::de::Error,
    {
        Ok(None)
    }

    fn visit_some<D>(self, deserializer: D) -> Result<Self::Value, D::Error>
    where
        D: Deserializer<'de>,
    {
        let arr = deserializer.deserialize_seq(BoundedSeqVisitor {
            max: MAX_SEQUENTIAL_TOTAL_CHILDREN,
            make_err: |got, max| JsonError::SequentialChildrenExceedLimit { got, max },
        })?;
        Ok(Some(arr))
    }
}

/// Custom deserializer for `sample_rate: Option<f32>`.
///
/// RFC 7.1: `sample_rate = -1.0` is the NAMcore C++ sentinel for "unknown"
/// (see `get_dsp.cpp`). All finite ≤ 0.0 values are treated as "unknown" (`None`)
/// — matching C++ lenience. NaN and ±Inf are rejected with `InvalidSampleRate`,
/// as are positive values that are not integers exactly representable as `u32`
/// (DEC-01d); the original literal is validated as `f64` before reducing to `f32`.
pub(crate) fn deserialize_sample_rate<'de, D>(deserializer: D) -> Result<Option<f32>, D::Error>
where
    D: Deserializer<'de>,
{
    struct SampleRateOptionVisitor;

    impl<'de> serde::de::Visitor<'de> for SampleRateOptionVisitor {
        type Value = Option<f32>;

        fn expecting(&self, formatter: &mut std::fmt::Formatter) -> std::fmt::Result {
            formatter.write_str("an optional f32 sample rate")
        }

        fn visit_none<E>(self) -> Result<Self::Value, E>
        where
            E: serde::de::Error,
        {
            Ok(None)
        }

        fn visit_unit<E>(self) -> Result<Self::Value, E>
        where
            E: serde::de::Error,
        {
            Ok(None)
        }

        fn visit_some<D>(self, deserializer: D) -> Result<Self::Value, D::Error>
        where
            D: serde::Deserializer<'de>,
        {
            // Read the original number as f64 so the value can be validated
            // before the lossy reduction to f32 (A3).
            let num = f64::deserialize(deserializer)?;
            match crate::loader::sample_rate::declared_rate_from_f64(num) {
                Ok(rate) => Ok(rate),
                Err(_) => {
                    let val = num as f32;
                    let reason = if num.is_finite() {
                        "must be a positive integer exactly representable as u32"
                    } else {
                        "must be finite"
                    };
                    // Structured rejection diagnostic for off-RT triage.
                    // `sample_rate` is a top-level scalar field, so it has no
                    // per-element offset within a section — `offset_bytes=0`
                    // signals "document-level field" (no array slot index).
                    log::warn!(
                        "[Loader] Invalid field rejected: field='sample_rate', value={:?}, offset_bytes={}",
                        val,
                        0
                    );
                    record_last_typed_parse_error(JsonError::InvalidSampleRate {
                        value: val,
                        reason,
                    });
                    Err(serde::de::Error::custom(JsonError::InvalidSampleRate {
                        value: val,
                        reason,
                    }))
                }
            }
        }
    }

    deserializer.deserialize_option(SampleRateOptionVisitor)
}

/// Verifies that a required envelope field is present, non-null, and matches `predicate`.
fn require_envelope_field(
    obj: &serde_json::Map<String, serde_json::Value>,
    field: &str,
    predicate: fn(&serde_json::Value) -> bool,
    expected_desc: &str,
) -> Result<(), JsonError> {
    match obj.get(field) {
        None => Err(JsonError::InvalidEnvelope {
            reason: format!("missing required field '{field}'"),
        }),
        Some(serde_json::Value::Null) => Err(JsonError::InvalidEnvelope {
            reason: format!("field '{field}' cannot be null"),
        }),
        Some(v) if !predicate(v) => Err(JsonError::InvalidEnvelope {
            reason: format!("field '{field}' must be {expected_desc}"),
        }),
        Some(_) => Ok(()),
    }
}

/// Validates the top-level or child envelope of a `.nam` model JSON representation.
///
/// Ensures that:
/// - The value is a JSON object.
/// - Required fields `version`, `architecture`, `config`, and `weights` are present and non-null.
/// - `version` is a JSON string.
/// - `architecture` is a JSON string.
/// - `config` is a JSON object.
/// - `weights` is a JSON array.
///
/// This validation is reusable for both top-level model files and child model
/// definitions in `Sequential` containers (NC-3). Error messages never leak
/// local file system paths.
pub fn validate_envelope(value: &serde_json::Value) -> Result<(), JsonError> {
    let Some(obj) = value.as_object() else {
        return Err(JsonError::InvalidEnvelope {
            reason: "model envelope must be a JSON object".to_string(),
        });
    };

    require_envelope_field(
        obj,
        "version",
        serde_json::Value::is_string,
        "a JSON string",
    )?;
    require_envelope_field(
        obj,
        "architecture",
        serde_json::Value::is_string,
        "a JSON string",
    )?;
    require_envelope_field(obj, "config", serde_json::Value::is_object, "a JSON object")?;
    require_envelope_field(obj, "weights", serde_json::Value::is_array, "a JSON array")?;

    Ok(())
}
