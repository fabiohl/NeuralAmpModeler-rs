// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Fábio Henrique de Lima Silva (fhl.bsb@gmail.com) All rights reserved.

//! Document-budgeted `serde_json::Value` deserializers and visitors.

use std::rc::Rc;

use serde::Deserializer;

use super::super::super::error::JsonError;
use super::super::record_last_typed_parse_error;
use super::budget::{JsonBudget, MAX_JSON_VALUE_DEPTH, active_budget};
#[cfg(doc)]
use super::limited_value::LimitedValueVisitor;

/// Budgeted generic JSON tree visitor.
///
/// Unlike [`LimitedValueVisitor`] (which guards only `metadata.training` with
/// its own 1 MiB ceiling), this visitor draws from the document-wide
/// [`JsonBudget`] so every `serde_json::Value` field shares one aggregate
/// ceiling. Cost estimates approximate the in-memory `Value` footprint
/// (`Number`/tag/map-entry overhead), not the source text.
pub(crate) struct BudgetedValueVisitor {
    budget: Rc<JsonBudget>,
    depth: usize,
}

impl BudgetedValueVisitor {
    fn root() -> Self {
        Self {
            budget: active_budget(),
            depth: 0,
        }
    }

    fn check_depth<E>(&self) -> Result<(), E>
    where
        E: serde::de::Error,
    {
        if self.depth >= MAX_JSON_VALUE_DEPTH {
            record_last_typed_parse_error(JsonError::JsonValueTooDeep {
                depth: self.depth,
                max_depth: MAX_JSON_VALUE_DEPTH,
            });
            return Err(serde::de::Error::custom(JsonError::JsonValueTooDeep {
                depth: self.depth,
                max_depth: MAX_JSON_VALUE_DEPTH,
            }));
        }
        Ok(())
    }
}

impl<'de> serde::de::Visitor<'de> for BudgetedValueVisitor {
    type Value = serde_json::Value;

    fn expecting(&self, formatter: &mut std::fmt::Formatter) -> std::fmt::Result {
        formatter.write_str("a JSON value within the document budget")
    }

    fn visit_bool<E>(self, v: bool) -> Result<serde_json::Value, E>
    where
        E: serde::de::Error,
    {
        self.budget.charge(8).map_err(E::custom)?;
        Ok(serde_json::Value::Bool(v))
    }

    fn visit_i64<E>(self, v: i64) -> Result<serde_json::Value, E>
    where
        E: serde::de::Error,
    {
        self.budget.charge(16).map_err(E::custom)?;
        Ok(serde_json::Value::Number(serde_json::Number::from(v)))
    }

    fn visit_u64<E>(self, v: u64) -> Result<serde_json::Value, E>
    where
        E: serde::de::Error,
    {
        self.budget.charge(16).map_err(E::custom)?;
        Ok(serde_json::Value::Number(serde_json::Number::from(v)))
    }

    fn visit_f64<E>(self, v: f64) -> Result<serde_json::Value, E>
    where
        E: serde::de::Error,
    {
        self.budget.charge(16).map_err(E::custom)?;
        Ok(serde_json::Value::Number(
            serde_json::Number::from_f64(v).unwrap_or(serde_json::Number::from(0)),
        ))
    }

    fn visit_str<E>(self, v: &str) -> Result<serde_json::Value, E>
    where
        E: serde::de::Error,
    {
        self.budget
            .charge(v.len().saturating_add(16))
            .map_err(E::custom)?;
        Ok(serde_json::Value::String(v.to_string()))
    }

    fn visit_string<E>(self, v: String) -> Result<serde_json::Value, E>
    where
        E: serde::de::Error,
    {
        self.budget
            .charge(v.len().saturating_add(16))
            .map_err(E::custom)?;
        Ok(serde_json::Value::String(v))
    }

    fn visit_unit<E>(self) -> Result<serde_json::Value, E>
    where
        E: serde::de::Error,
    {
        self.budget.charge(8).map_err(E::custom)?;
        Ok(serde_json::Value::Null)
    }

    fn visit_seq<A>(self, mut seq: A) -> Result<serde_json::Value, A::Error>
    where
        A: serde::de::SeqAccess<'de>,
    {
        self.check_depth::<A::Error>()?;
        self.budget.charge(16).map_err(serde::de::Error::custom)?;
        let mut arr = Vec::new();
        loop {
            match seq.next_element_seed(BudgetedValueSeed::child(&self)) {
                Ok(Some(val)) => {
                    self.budget.charge(8).map_err(serde::de::Error::custom)?;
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
        self.check_depth::<A::Error>()?;
        self.budget.charge(16).map_err(serde::de::Error::custom)?;
        let mut obj = serde_json::Map::new();
        loop {
            match map.next_key::<String>() {
                Ok(Some(key)) => {
                    self.budget
                        .charge(key.len().saturating_add(24))
                        .map_err(serde::de::Error::custom)?;
                    let val: serde_json::Value =
                        map.next_value_seed(BudgetedValueSeed::child(&self))?;
                    obj.insert(key, val);
                }
                Ok(None) => break,
                Err(e) => return Err(e),
            }
        }
        Ok(serde_json::Value::Object(obj))
    }
}

/// `DeserializeSeed` wrapper so children share the parent's budget/depth.
pub(crate) struct BudgetedValueSeed {
    budget: Rc<JsonBudget>,
    depth: usize,
}

impl BudgetedValueSeed {
    pub(crate) fn root() -> Self {
        Self {
            budget: active_budget(),
            depth: 0,
        }
    }

    fn child(parent: &BudgetedValueVisitor) -> Self {
        Self {
            budget: Rc::clone(&parent.budget),
            depth: parent.depth + 1,
        }
    }
}

impl<'de> serde::de::DeserializeSeed<'de> for BudgetedValueSeed {
    type Value = serde_json::Value;

    fn deserialize<D>(self, deserializer: D) -> Result<Self::Value, D::Error>
    where
        D: Deserializer<'de>,
    {
        deserializer.deserialize_any(BudgetedValueVisitor {
            budget: self.budget,
            depth: self.depth,
        })
    }
}

/// Custom deserializer for bounded `Option<serde_json::Value>` fields.
/// `null`/absent becomes `None` (matching derived `Option<Value>` semantics).
pub(crate) fn deserialize_bounded_value_opt<'de, D>(
    deserializer: D,
) -> Result<Option<serde_json::Value>, D::Error>
where
    D: Deserializer<'de>,
{
    struct BoundedOptionVisitor;

    impl<'de> serde::de::Visitor<'de> for BoundedOptionVisitor {
        type Value = Option<serde_json::Value>;

        fn expecting(&self, formatter: &mut std::fmt::Formatter) -> std::fmt::Result {
            formatter.write_str("an optional JSON value within the document budget")
        }

        fn visit_none<E>(self) -> Result<Self::Value, E> {
            Ok(None)
        }

        fn visit_unit<E>(self) -> Result<Self::Value, E> {
            Ok(None)
        }

        fn visit_some<D>(self, deserializer: D) -> Result<Self::Value, D::Error>
        where
            D: Deserializer<'de>,
        {
            let value = deserializer.deserialize_any(BudgetedValueVisitor::root())?;
            Ok(Some(value))
        }
    }

    deserializer.deserialize_option(BoundedOptionVisitor)
}

/// Custom deserializer for bounded `Value` fields that preserve explicit
/// `null` as `Some(Value::Null)` (used by `config.head`).
pub(crate) fn deserialize_bounded_value_present<'de, D>(
    deserializer: D,
) -> Result<Option<serde_json::Value>, D::Error>
where
    D: Deserializer<'de>,
{
    let value = deserializer.deserialize_any(BudgetedValueVisitor::root())?;
    Ok(Some(value))
}
