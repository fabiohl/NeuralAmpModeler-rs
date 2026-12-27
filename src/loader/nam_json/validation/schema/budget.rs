// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Fábio Henrique de Lima Silva (fhl.bsb@gmail.com) All rights reserved.

//! Parse-time ceiling constants and shared per-document JSON budget.

use std::cell::{Cell, RefCell};
use std::rc::Rc;

use super::super::super::error::JsonError;
use super::super::record_last_typed_parse_error;
#[cfg(doc)]
use super::budgeted_value::BudgetedValueVisitor;

/// Maximum number of floats in the `weights` array (MAX_MODEL_BYTES / 4).
pub(crate) const MAX_WEIGHTS: usize = (256 * 1024 * 1024 / 4) as usize; // 64 Mi floats

/// Maximum number of layers across any architecture at parse time.
/// Universal OOM guard applied immediately after JSON deserialization.
pub const MAX_LAYERS: usize = 8;

/// Maximum hidden size across any architecture at parse time.
/// Universal OOM guard applied immediately after JSON deserialization.
pub const MAX_HIDDEN_SIZE: usize = 512;

/// Maximum number of submodels in a SlimmableContainer.
pub(crate) const MAX_SUBMODELS: usize = 8;

/// Aggregate cost ceiling for JSON materialized as `serde_json::Value`
/// (metadata, raw layers, `head`, `condition_dsp`, submodel/sequential
/// envelopes).
///
/// A1: the root `weights` array is no longer materialized as a generic JSON
/// tree — it is streamed straight into `Vec<f32>` under [`MAX_WEIGHTS`]. The
/// remaining `Value` fields share one per-document budget so nested models
/// cannot amplify memory before the typed error is raised. Cost is a
/// conservative estimate of in-memory footprint (see [`BudgetedValueVisitor`]),
/// so the ceiling is compared against estimated bytes, not text bytes.
pub(crate) const MAX_JSON_VALUE_COST: usize = 256 * 1024 * 1024;

/// Maximum structural depth accepted while materializing a `serde_json::Value`.
pub(crate) const MAX_JSON_VALUE_DEPTH: usize = 64;

/// Shared, per-document budget for `serde_json::Value` materialization.
///
/// Parsing is off-RT and single-threaded per call, so the active budget lives
/// in a thread-local slot installed by `parse_nam_json` (mirroring the typed
/// error side channel). Deserializers invoked outside an active parse (for
/// example `serde_json::from_value` in the dispatcher, operating on a Value
/// that was already budgeted) create a fresh local budget.
pub(crate) struct JsonBudget {
    max: usize,
    used: Cell<usize>,
}

impl JsonBudget {
    fn new(max: usize) -> Rc<Self> {
        Rc::new(Self {
            max,
            used: Cell::new(0),
        })
    }

    pub(super) fn charge(&self, units: usize) -> Result<(), serde_json::Error> {
        let new = self.used.get().saturating_add(units);
        if new > self.max {
            log::warn!(
                "[Loader] Invalid field rejected: field='json_value_budget', cost={}, max={}",
                new,
                self.max
            );
            record_last_typed_parse_error(JsonError::JsonValueExceedsLimit {
                cost: new,
                max: self.max,
            });
            return Err(serde::de::Error::custom(JsonError::JsonValueExceedsLimit {
                cost: new,
                max: self.max,
            }));
        }
        self.used.set(new);
        Ok(())
    }
}

thread_local! {
    static ACTIVE_JSON_BUDGET: RefCell<Option<Rc<JsonBudget>>> = const { RefCell::new(None) };
}

/// Restores the previous thread-local budget when dropped.
pub(crate) struct JsonBudgetGuard {
    previous: Option<Rc<JsonBudget>>,
}

impl Drop for JsonBudgetGuard {
    fn drop(&mut self) {
        ACTIVE_JSON_BUDGET.with(|slot| *slot.borrow_mut() = self.previous.take());
    }
}

/// Installs a fresh per-document budget. The returned guard restores the
/// previous slot on drop (supports the nested `.namb` metadata-JSON path).
pub(crate) fn install_json_budget(max: usize) -> JsonBudgetGuard {
    let budget = JsonBudget::new(max);
    let previous = ACTIVE_JSON_BUDGET.with(|slot| slot.borrow_mut().replace(budget));
    JsonBudgetGuard { previous }
}

pub(super) fn active_budget() -> Rc<JsonBudget> {
    ACTIVE_JSON_BUDGET
        .with(|slot| slot.borrow().clone())
        .unwrap_or_else(|| JsonBudget::new(MAX_JSON_VALUE_COST))
}

/// Temporarily removes the active budget so a value that was already
/// materialized under it can be converted to a typed struct without charging
/// the same nodes twice. The returned guard restores the previous budget.
pub(crate) fn suspend_json_budget() -> JsonBudgetGuard {
    let previous = ACTIVE_JSON_BUDGET.with(|slot| slot.borrow_mut().take());
    JsonBudgetGuard { previous }
}
