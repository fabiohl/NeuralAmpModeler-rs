// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Fábio Henrique de Lima Silva (fhl.bsb@gmail.com) All rights reserved.

//! Structural (per-field) JSON deserialization guards for `.nam` format.
//!
//! Enforces field presence, type, and range bounds at parse time via
//! custom serde visitors — preventing DoS/memory exhaustion before any
//! semantic or topology-level validation runs.

mod budget;
mod budgeted_value;
mod fields;
mod limited_value;
mod weights;

#[cfg(test)]
pub(crate) use budget::MAX_JSON_VALUE_DEPTH;
pub use budget::{MAX_HIDDEN_SIZE, MAX_LAYERS};
pub(crate) use budget::{
    MAX_JSON_VALUE_COST, MAX_SUBMODELS, MAX_WEIGHTS, install_json_budget, suspend_json_budget,
};
pub(crate) use budgeted_value::{
    BudgetedValueSeed, deserialize_bounded_value_opt, deserialize_bounded_value_present,
};
pub use fields::validate_envelope;
pub(crate) use fields::{deserialize_models, deserialize_sample_rate, deserialize_submodels};
pub(crate) use limited_value::deserialize_training;
pub(crate) use weights::collect_weights;
#[cfg(test)]
pub(crate) use weights::{WeightsVisitor, deserialize_weights};
