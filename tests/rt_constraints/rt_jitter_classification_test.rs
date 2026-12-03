// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Fábio Henrique de Lima Silva (fhl.bsb@gmail.com) All rights reserved.

//! Unit tests for pure RT jitter preflight classification (`rt_jitter_gate`).

use super::rt_jitter_gate::{
    JITTER_REASON_INCONCLUSIVE, JITTER_REASON_MODEL_MISSING, JitterOutcome,
    classify_jitter_preflight, parse_rt_strict,
};

#[test]
fn jitter_inconclusive_skips_when_non_strict_and_fails_when_strict() {
    assert_eq!(
        classify_jitter_preflight(false, true, false),
        JitterOutcome::Skip {
            reason: JITTER_REASON_INCONCLUSIVE,
        }
    );
    assert_eq!(
        classify_jitter_preflight(false, false, false),
        JitterOutcome::Skip {
            reason: JITTER_REASON_INCONCLUSIVE,
        }
    );
    assert_eq!(
        classify_jitter_preflight(false, true, true),
        JitterOutcome::Fail {
            reason: JITTER_REASON_INCONCLUSIVE,
        }
    );
    assert_eq!(
        classify_jitter_preflight(false, false, true),
        JitterOutcome::Fail {
            reason: JITTER_REASON_INCONCLUSIVE,
        }
    );
}

#[test]
fn jitter_missing_model_skips_when_non_strict_and_fails_when_strict() {
    assert_eq!(
        classify_jitter_preflight(true, false, false),
        JitterOutcome::Skip {
            reason: JITTER_REASON_MODEL_MISSING,
        }
    );
    assert_eq!(
        classify_jitter_preflight(true, false, true),
        JitterOutcome::Fail {
            reason: JITTER_REASON_MODEL_MISSING,
        }
    );
}

#[test]
fn jitter_measured_only_when_preflight_and_model_are_ready() {
    assert_eq!(
        classify_jitter_preflight(true, true, false),
        JitterOutcome::Measured
    );
    assert_eq!(
        classify_jitter_preflight(true, true, true),
        JitterOutcome::Measured
    );
}

#[test]
fn rt_strict_parser_follows_explicit_boolean_contract() {
    assert!(parse_rt_strict(Some("1")));
    assert!(parse_rt_strict(Some(" 1 ")));
    assert!(parse_rt_strict(Some("true")));
    assert!(parse_rt_strict(Some("TRUE")));
    assert!(!parse_rt_strict(None));
    assert!(!parse_rt_strict(Some("")));
    assert!(!parse_rt_strict(Some("0")));
    assert!(!parse_rt_strict(Some("false")));
    assert!(!parse_rt_strict(Some("yes")));
}
