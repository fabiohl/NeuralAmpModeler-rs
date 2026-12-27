// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Fábio Henrique de Lima Silva (fhl.bsb@gmail.com) All rights reserved.

//! Streaming deserializer for `.nam` `weights` arrays.

#[cfg(test)]
use serde::Deserializer;

use super::super::super::error::JsonError;
use super::super::record_last_typed_parse_error;
use super::budget::MAX_WEIGHTS;

/// Custom visitor for `Vec<f32>` that aborts upon exceeding MAX_WEIGHTS floats.
///
/// Kept for the visitor-level product tests; production parsing streams the
/// root array through [`collect_weights`] directly.
#[cfg(test)]
pub(crate) struct WeightsVisitor;

#[cfg(test)]
impl<'de> serde::de::Visitor<'de> for WeightsVisitor {
    type Value = Vec<f32>;

    fn expecting(&self, formatter: &mut std::fmt::Formatter) -> std::fmt::Result {
        formatter.write_str("a sequence of f32 floats within the size limit")
    }

    fn visit_seq<A>(self, seq: A) -> Result<Vec<f32>, A::Error>
    where
        A: serde::de::SeqAccess<'de>,
    {
        collect_weights(seq)
    }
}

/// Streams a JSON float sequence into `Vec<f32>` while enforcing
/// [`MAX_WEIGHTS`] and finiteness **during** deserialization.
///
/// Shared by [`WeightsVisitor`] and the root-model envelope visitor so the
/// root `weights` array is never materialized as a generic JSON tree (A1).
pub(crate) fn collect_weights<'de, A>(mut seq: A) -> Result<Vec<f32>, A::Error>
where
    A: serde::de::SeqAccess<'de>,
{
    let mut weights = Vec::new();
    let mut index: usize = 0;
    loop {
        match seq.next_element::<f32>() {
            Ok(Some(val)) => {
                if !val.is_finite() {
                    // Structured rejection diagnostic for off-RT triage.
                    // `offset_bytes` is the byte offset of the offending slot
                    // within the weights section (index × 4), matching the
                    // coordinate system used by the `.namb` binary weights.
                    log::warn!(
                        "[Loader] Invalid field rejected: field='weights[{}]', value={:?}, offset_bytes={}",
                        index,
                        val,
                        index * 4
                    );
                    record_last_typed_parse_error(JsonError::WeightNotFinite { index, value: val });
                    return Err(serde::de::Error::custom(JsonError::WeightNotFinite {
                        index,
                        value: val,
                    }));
                }
                if weights.len() >= MAX_WEIGHTS {
                    record_last_typed_parse_error(JsonError::WeightsExceedLimit {
                        got: weights.len() + 1,
                        max: MAX_WEIGHTS,
                    });
                    return Err(serde::de::Error::custom(JsonError::WeightsExceedLimit {
                        got: weights.len() + 1,
                        max: MAX_WEIGHTS,
                    }));
                }
                weights.push(val);
                index += 1;
            }
            Ok(None) => break,
            Err(e) => return Err(e),
        }
    }
    Ok(weights)
}

/// Custom deserializer for `weights: Vec<f32>` with cap at MAX_WEIGHTS.
#[cfg(test)]
pub(crate) fn deserialize_weights<'de, D>(deserializer: D) -> Result<Vec<f32>, D::Error>
where
    D: Deserializer<'de>,
{
    deserializer.deserialize_seq(WeightsVisitor)
}
