// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Fábio Henrique de Lima Silva (fhl.bsb@gmail.com) All rights reserved.

//! Depth- and size-bounded visitor for `metadata.training`.

use std::cell::Cell;
use std::rc::Rc;

use serde::Deserializer;

use super::super::super::error::JsonError;
use super::super::record_last_typed_parse_error;

/// Maximum aggregate cost of the `metadata.training` tree, in the historical
/// cost units documented on [`LimitedValueVisitor`] (D-02). These units
/// approximate the source JSON text and are not an exact byte or memory
/// measurement; the name is kept for compatibility with existing references.
const MAX_TRAINING_BYTES: usize = 1024 * 1024; // 1_048_576 cost units

/// Maximum number of nested containers in `metadata.training` (D-02).
const MAX_TRAINING_DEPTH: usize = 16;

/// JSON tree visitor for `metadata.training` with depth and size limits.
///
/// Limits are enforced during **deserialization** (not afterwards) to prevent
/// memory exhaustion before validation completes. The 1 MiB aggregate limit
/// protects against DoS via deeply nested or overly verbose training metadata.
///
/// Uses `Rc<Cell<usize>>` so that every child visitor shares the *same* size
/// counter with the parent and with its siblings. This makes the ceiling a
/// per-tree aggregate: independent sub-trees can no longer each spend the full
/// budget.
///
/// # Cost metric (D-02: historical units, preserved)
///
/// The counter approximates the size of the JSON *text* that produced each
/// value, not the in-memory representation, so it stays invariant across
/// parsers:
///
/// - strings are charged `decoded_len + 2` (decoded bytes, so a `\n` escape
///   counts as one byte, plus the surrounding quotes);
/// - object keys are charged `key_len + 4` (decoded key bytes, quotes, colon
///   and separator);
/// - numbers and booleans are charged `16` and `4`/`5` respectively;
/// - containers are charged `2` (brackets/braces) plus `1` per entry or pair;
/// - `null` is charged `0`, as in the historical metric.
///
/// Consequently an object with two string/string pairs costs exactly
/// `N + M + 20` for string lengths `N` and `M`.
pub(super) struct LimitedValueVisitor {
    depth: usize,
    max_depth: usize,
    max_size: usize,
    current_size: Rc<Cell<usize>>,
}

impl LimitedValueVisitor {
    fn root(max_depth: usize, max_size: usize) -> Self {
        Self {
            depth: 0,
            max_depth,
            max_size,
            current_size: Rc::new(Cell::new(0)),
        }
    }

    fn child(&self) -> Self {
        Self {
            depth: self.depth + 1,
            max_depth: self.max_depth,
            max_size: self.max_size,
            current_size: Rc::clone(&self.current_size),
        }
    }

    fn add_size(&self, bytes: usize) -> Result<(), serde_json::Error> {
        let new = self.current_size.get().saturating_add(bytes);
        if new > self.max_size {
            record_last_typed_parse_error(JsonError::TrainingTooLarge {
                size: new,
                max_size: self.max_size,
            });
            return Err(serde::de::Error::custom(JsonError::TrainingTooLarge {
                size: new,
                max_size: self.max_size,
            }));
        }
        self.current_size.set(new);
        Ok(())
    }

    fn check_depth(&self) -> Result<(), serde_json::Error> {
        // `depth` is zero-based: the root container is depth 0, so a tree with
        // exactly `max_depth` nested containers reaches depth `max_depth - 1`.
        // Reject the container that would make it `max_depth + 1` levels deep.
        if self.depth >= self.max_depth {
            record_last_typed_parse_error(JsonError::TrainingTooDeep {
                depth: self.depth,
                max_depth: self.max_depth,
            });
            return Err(serde::de::Error::custom(JsonError::TrainingTooDeep {
                depth: self.depth,
                max_depth: self.max_depth,
            }));
        }
        Ok(())
    }
}

impl<'de> serde::de::Visitor<'de> for LimitedValueVisitor {
    type Value = serde_json::Value;

    fn expecting(&self, formatter: &mut std::fmt::Formatter) -> std::fmt::Result {
        formatter.write_str("a JSON value within depth and size limits")
    }

    // Each visit_* method charges a conservative upper-bound byte count
    // against the 1 MiB aggregate limit.  The estimates approximate the size
    // of the JSON *text* that produced the value, not the in-memory
    // representation, to remain invariant across different JSON parsers.

    fn visit_bool<E>(self, v: bool) -> Result<serde_json::Value, E>
    where
        E: serde::de::Error,
    {
        // "true" = 4 bytes, "false" = 5 bytes
        self.add_size(if v { 4 } else { 5 }).map_err(E::custom)?;
        Ok(serde_json::Value::Bool(v))
    }

    fn visit_i64<E>(self, v: i64) -> Result<serde_json::Value, E>
    where
        E: serde::de::Error,
    {
        // 16 bytes: conservative max for any i64 JSON representation
        // (e.g. "-9223372036854775808")
        self.add_size(16).map_err(E::custom)?;
        Ok(serde_json::Value::Number(serde_json::Number::from(v)))
    }

    fn visit_u64<E>(self, v: u64) -> Result<serde_json::Value, E>
    where
        E: serde::de::Error,
    {
        // 16 bytes: same upper-bound as i64
        self.add_size(16).map_err(E::custom)?;
        Ok(serde_json::Value::Number(serde_json::Number::from(v)))
    }

    fn visit_f64<E>(self, v: f64) -> Result<serde_json::Value, E>
    where
        E: serde::de::Error,
    {
        // 16 bytes: covers the vast majority of f64 text forms
        // (e.g. "-1.7976931348623157e308" would be longer, but
        // training metadata never reaches that precision)
        self.add_size(16).map_err(E::custom)?;
        Ok(serde_json::Value::Number(
            serde_json::Number::from_f64(v).unwrap_or(serde_json::Number::from(0)),
        ))
    }

    fn visit_str<E>(self, v: &str) -> Result<serde_json::Value, E>
    where
        E: serde::de::Error,
    {
        // +2 for the surrounding double-quotes "…"
        self.add_size(v.len() + 2).map_err(E::custom)?;
        Ok(serde_json::Value::String(v.to_string()))
    }

    fn visit_string<E>(self, v: String) -> Result<serde_json::Value, E>
    where
        E: serde::de::Error,
    {
        // +2 for the surrounding double-quotes "…"
        self.add_size(v.len() + 2).map_err(E::custom)?;
        Ok(serde_json::Value::String(v))
    }

    fn visit_unit<E>(self) -> Result<serde_json::Value, E> {
        // null costs 4 bytes but the discriminator (type tag) covers it
        Ok(serde_json::Value::Null)
    }

    fn visit_seq<A>(self, mut seq: A) -> Result<serde_json::Value, A::Error>
    where
        A: serde::de::SeqAccess<'de>,
    {
        self.check_depth().map_err(serde::de::Error::custom)?;
        // +2 for the opening and closing brackets "[…]"
        self.add_size(2).map_err(serde::de::Error::custom)?;
        let mut arr = Vec::new();
        loop {
            match seq.next_element_seed(self.child()) {
                Ok(Some(val)) => {
                    // +1 for the comma between elements
                    self.add_size(1).map_err(serde::de::Error::custom)?;
                    arr.push(val);
                }
                Ok(None) => break,
                Err(e) => return Err(e),
            }
        }
        Ok(serde_json::Value::Array(arr))
    }

    fn visit_map<A>(self, mut map: A) -> Result<serde_json::Value, A::Error>
    where
        A: serde::de::MapAccess<'de>,
    {
        self.check_depth().map_err(serde::de::Error::custom)?;
        // +2 for the opening and closing braces "{…}"
        self.add_size(2).map_err(serde::de::Error::custom)?;
        let mut obj = serde_json::Map::new();
        loop {
            match map.next_key::<String>() {
                Ok(Some(key)) => {
                    // len + 4: key string chars + 2 quotes + 1 colon + 1 space
                    let key_len = key.len() + 4;
                    self.add_size(key_len).map_err(serde::de::Error::custom)?;
                    let val: serde_json::Value = map.next_value_seed(self.child())?;
                    // +1 for the comma between key-value pairs
                    self.add_size(1).map_err(serde::de::Error::custom)?;
                    obj.insert(key, val);
                }
                Ok(None) => break,
                Err(e) => return Err(e),
            }
        }
        Ok(serde_json::Value::Object(obj))
    }
}

impl<'de> serde::de::DeserializeSeed<'de> for LimitedValueVisitor {
    type Value = serde_json::Value;

    fn deserialize<D>(self, deserializer: D) -> Result<Self::Value, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        deserializer.deserialize_any(self)
    }
}

/// External visitor for `Option<serde_json::Value>`: returns `None` for null/absent,
/// and `Some(value)` with depth/size limits for present values.
struct TrainingOptionVisitor;

impl<'de> serde::de::Visitor<'de> for TrainingOptionVisitor {
    type Value = Option<serde_json::Value>;

    fn expecting(&self, formatter: &mut std::fmt::Formatter) -> std::fmt::Result {
        formatter.write_str("an optional JSON value")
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
        let visitor = LimitedValueVisitor::root(MAX_TRAINING_DEPTH, MAX_TRAINING_BYTES);
        let value: serde_json::Value = deserializer.deserialize_any(visitor)?;
        Ok(Some(value))
    }
}

/// Custom deserializer for `metadata.training` with depth and size limits.
pub(crate) fn deserialize_training<'de, D>(
    deserializer: D,
) -> Result<Option<serde_json::Value>, D::Error>
where
    D: Deserializer<'de>,
{
    deserializer.deserialize_option(TrainingOptionVisitor)
}
