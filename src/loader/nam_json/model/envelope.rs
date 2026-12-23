// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Fábio Henrique de Lima Silva (fhl.bsb@gmail.com) All rights reserved.

use serde::Deserialize;

use super::super::validation::deserialize_sample_rate;
use super::{NamConfig, NamMetadata, NamModelData, WeightsLayout};

impl<'de> Deserialize<'de> for NamModelData {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        deserializer.deserialize_any(NamModelDataVisitor)
    }
}

/// Builds an `InvalidEnvelope` error and records it in the typed side channel
/// so `parse_nam_json` can recover the precise variant instead of `Serde`.
fn envelope_error<E: serde::de::Error>(reason: &str) -> E {
    use super::super::validation::record_last_typed_parse_error;

    record_last_typed_parse_error(super::super::error::JsonError::InvalidEnvelope {
        reason: reason.to_string(),
    });
    E::custom(super::super::error::JsonError::InvalidEnvelope {
        reason: reason.to_string(),
    })
}

/// Converts an already-budgeted `Value` into a typed struct without charging
/// the same nodes against the document budget again (A1).
fn from_budgeted_value<T, E>(value: serde_json::Value) -> Result<T, E>
where
    T: serde::de::DeserializeOwned,
    E: serde::de::Error,
{
    let _suspended = super::super::validation::schema::suspend_json_budget();
    serde_json::from_value(value).map_err(E::custom)
}

/// Streams the root `weights` array directly into `Vec<f32>`; a non-array is
/// reported as an envelope violation (matching the previous two-phase parser),
/// while element-level errors keep their typed `JsonError` variants.
struct WeightsFieldVisitor;

impl<'de> serde::de::Visitor<'de> for WeightsFieldVisitor {
    type Value = Vec<f32>;

    fn expecting(&self, formatter: &mut std::fmt::Formatter) -> std::fmt::Result {
        formatter.write_str("a JSON array of weights")
    }

    fn visit_seq<A>(self, seq: A) -> Result<Self::Value, A::Error>
    where
        A: serde::de::SeqAccess<'de>,
    {
        super::super::validation::schema::collect_weights(seq)
    }

    fn visit_bool<E: serde::de::Error>(self, _: bool) -> Result<Self::Value, E> {
        Err(envelope_error("field 'weights' must be a JSON array"))
    }
    fn visit_i64<E: serde::de::Error>(self, _: i64) -> Result<Self::Value, E> {
        Err(envelope_error("field 'weights' must be a JSON array"))
    }
    fn visit_u64<E: serde::de::Error>(self, _: u64) -> Result<Self::Value, E> {
        Err(envelope_error("field 'weights' must be a JSON array"))
    }
    fn visit_f64<E: serde::de::Error>(self, _: f64) -> Result<Self::Value, E> {
        Err(envelope_error("field 'weights' must be a JSON array"))
    }
    fn visit_str<E: serde::de::Error>(self, _: &str) -> Result<Self::Value, E> {
        Err(envelope_error("field 'weights' must be a JSON array"))
    }
    fn visit_string<E: serde::de::Error>(self, _: String) -> Result<Self::Value, E> {
        Err(envelope_error("field 'weights' must be a JSON array"))
    }
    fn visit_unit<E: serde::de::Error>(self) -> Result<Self::Value, E> {
        Err(envelope_error("field 'weights' cannot be null"))
    }
    fn visit_map<A: serde::de::MapAccess<'de>>(self, _: A) -> Result<Self::Value, A::Error> {
        Err(envelope_error("field 'weights' must be a JSON array"))
    }
}

struct WeightsSeed;

impl<'de> serde::de::DeserializeSeed<'de> for WeightsSeed {
    type Value = Vec<f32>;

    fn deserialize<D>(self, deserializer: D) -> Result<Self::Value, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        deserializer.deserialize_any(WeightsFieldVisitor)
    }
}

struct SampleRateSeed;

impl<'de> serde::de::DeserializeSeed<'de> for SampleRateSeed {
    type Value = Option<f32>;

    fn deserialize<D>(self, deserializer: D) -> Result<Self::Value, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        deserialize_sample_rate(deserializer)
    }
}

struct NamModelDataVisitor;

impl<'de> serde::de::Visitor<'de> for NamModelDataVisitor {
    type Value = NamModelData;

    fn expecting(&self, formatter: &mut std::fmt::Formatter) -> std::fmt::Result {
        formatter.write_str("a .nam model envelope object")
    }

    fn visit_map<A>(self, mut map: A) -> Result<Self::Value, A::Error>
    where
        A: serde::de::MapAccess<'de>,
    {
        let mut version: Option<String> = None;
        let mut architecture: Option<String> = None;
        let mut config: Option<NamConfig> = None;
        let mut weights: Option<Vec<f32>> = None;
        let mut sample_rate: Option<f32> = None;
        let mut metadata: Option<NamMetadata> = None;

        while let Some(key) = map.next_key::<String>()? {
            match key.as_str() {
                "version" => {
                    let value = map.next_value_seed(
                        super::super::validation::schema::BudgetedValueSeed::root(),
                    )?;
                    match value {
                        serde_json::Value::String(s) => version = Some(s),
                        serde_json::Value::Null => {
                            return Err(envelope_error("field 'version' cannot be null"));
                        }
                        _ => {
                            return Err(envelope_error("field 'version' must be a JSON string"));
                        }
                    }
                }
                "architecture" => {
                    let value = map.next_value_seed(
                        super::super::validation::schema::BudgetedValueSeed::root(),
                    )?;
                    match value {
                        serde_json::Value::String(s) => architecture = Some(s),
                        serde_json::Value::Null => {
                            return Err(envelope_error("field 'architecture' cannot be null"));
                        }
                        _ => {
                            return Err(envelope_error(
                                "field 'architecture' must be a JSON string",
                            ));
                        }
                    }
                }
                "config" => {
                    let value = map.next_value_seed(
                        super::super::validation::schema::BudgetedValueSeed::root(),
                    )?;
                    if !value.is_object() {
                        return Err(envelope_error("field 'config' must be a JSON object"));
                    }
                    config = Some(from_budgeted_value(value)?);
                }
                "weights" => {
                    weights = Some(map.next_value_seed(WeightsSeed)?);
                }
                "sample_rate" => {
                    sample_rate = map.next_value_seed(SampleRateSeed)?;
                }
                "metadata" => {
                    metadata = map.next_value::<Option<NamMetadata>>()?;
                }
                // Forward-compatible: unknown fields (including the serialized
                // `weights_layout` skip slot) are discarded without allocating.
                _ => {
                    map.next_value::<serde::de::IgnoredAny>()?;
                }
            }
        }

        let version = version.ok_or_else(|| envelope_error("missing required field 'version'"))?;
        let architecture =
            architecture.ok_or_else(|| envelope_error("missing required field 'architecture'"))?;
        let config = config.ok_or_else(|| envelope_error("missing required field 'config'"))?;
        let weights = weights.ok_or_else(|| envelope_error("missing required field 'weights'"))?;

        Ok(NamModelData {
            version: Some(version),
            architecture,
            config,
            weights,
            sample_rate,
            metadata,
            weights_layout: WeightsLayout::default(),
        })
    }

    fn visit_bool<E: serde::de::Error>(self, _: bool) -> Result<Self::Value, E> {
        Err(envelope_error("model envelope must be a JSON object"))
    }
    fn visit_i64<E: serde::de::Error>(self, _: i64) -> Result<Self::Value, E> {
        Err(envelope_error("model envelope must be a JSON object"))
    }
    fn visit_u64<E: serde::de::Error>(self, _: u64) -> Result<Self::Value, E> {
        Err(envelope_error("model envelope must be a JSON object"))
    }
    fn visit_f64<E: serde::de::Error>(self, _: f64) -> Result<Self::Value, E> {
        Err(envelope_error("model envelope must be a JSON object"))
    }
    fn visit_str<E: serde::de::Error>(self, _: &str) -> Result<Self::Value, E> {
        Err(envelope_error("model envelope must be a JSON object"))
    }
    fn visit_string<E: serde::de::Error>(self, _: String) -> Result<Self::Value, E> {
        Err(envelope_error("model envelope must be a JSON object"))
    }
    fn visit_unit<E: serde::de::Error>(self) -> Result<Self::Value, E> {
        Err(envelope_error("model envelope must be a JSON object"))
    }
    fn visit_seq<A: serde::de::SeqAccess<'de>>(self, _: A) -> Result<Self::Value, A::Error> {
        Err(envelope_error("model envelope must be a JSON object"))
    }
}
