// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Fábio Henrique de Lima Silva (fhl.bsb@gmail.com) All rights reserved.

//! Pure preflight and fixture-availability classification for RT jitter tests.
//!
//! Kept free of hardware probes, environment lookups, and filesystem I/O so
//! `tests/rt_constraints.rs` can test every branch deterministically without
//! requiring an isolated CPU core.

/// Outcome of the RT jitter preflight and model availability gate.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum JitterOutcome {
    /// Environment preconditions and model fixture are ready; run the measurement.
    Measured,
    /// Non-strict skip with a typed `SKIP_CAPABILITY` reason for `report_skip`.
    Skip {
        /// Machine-readable skip reason emitted to `skips[-<NAM_RUN_ID>].jsonl`.
        reason: &'static str,
    },
    /// Strict-mode failure (`NAM_RT_STRICT=1`); the test must abort with panic.
    Fail {
        /// Machine-readable reason explaining why strict execution failed.
        reason: &'static str,
    },
}

/// Typed skip/failure reason when `rt_preflight_jitter` is inconclusive.
pub const JITTER_REASON_INCONCLUSIVE: &str = "rt_jitter_inconclusive";

/// Typed skip/failure reason when the benchmark model fixture is unavailable.
pub const JITTER_REASON_MODEL_MISSING: &str = "rt_jitter_model_missing";

/// Parses `NAM_RT_STRICT` using the repository's strict boolean rule:
/// only `"1"` or `"true"` (ASCII case-insensitive, trimmed) activates strict mode.
#[must_use]
pub fn parse_rt_strict(raw: Option<&str>) -> bool {
    raw.is_some_and(|v| {
        let trimmed = v.trim();
        trimmed == "1" || trimmed.eq_ignore_ascii_case("true")
    })
}

/// Classifies whether an RT jitter test should proceed to measurement, emit a
/// typed capability skip, or fail closed under `NAM_RT_STRICT=1`.
#[must_use]
pub fn classify_jitter_preflight(
    preflight_passed: bool,
    model_available: bool,
    strict: bool,
) -> JitterOutcome {
    if !preflight_passed {
        return if strict {
            JitterOutcome::Fail {
                reason: JITTER_REASON_INCONCLUSIVE,
            }
        } else {
            JitterOutcome::Skip {
                reason: JITTER_REASON_INCONCLUSIVE,
            }
        };
    }

    if !model_available {
        return if strict {
            JitterOutcome::Fail {
                reason: JITTER_REASON_MODEL_MISSING,
            }
        } else {
            JitterOutcome::Skip {
                reason: JITTER_REASON_MODEL_MISSING,
            }
        };
    }

    JitterOutcome::Measured
}
