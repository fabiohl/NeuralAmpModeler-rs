// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Fábio Henrique de Lima Silva (fhl.bsb@gmail.com) All rights reserved.

use std::fs;
use std::path::{Path, PathBuf};

use super::freshness::{FreshnessMode, ParseFreshnessModeError};
use super::qa::coverage::{ExpectedBenchIdsError, expected_bench_ids_for_suite};
use super::qa::simd_parity::{SimdParityError, reconcile_simd_parity_file};
use super::receipt::jitter_state::{JitterStateReadError, read_jitter_state};
use super::receipt::long_audit::LongAuditVerdictError;
use super::receipt::long_phase::{
    LongPhaseStatus, LongReason, ParseLongPhaseStatusError, ParseLongReasonError,
};

fn temp_file(name: &str) -> PathBuf {
    std::env::temp_dir().join(format!("nam-typed-errors-{}-{name}", std::process::id()))
}

#[test]
fn parse_errors_keep_input_and_message() {
    let Err(freshness) = "bogus".parse::<FreshnessMode>() else {
        panic!("unknown freshness mode must fail");
    };
    assert_eq!(freshness, ParseFreshnessModeError("bogus".to_string()));
    assert_eq!(freshness.to_string(), "unknown freshness mode: bogus");

    let Err(status) = "BOGUS".parse::<LongPhaseStatus>() else {
        panic!("unknown status must fail");
    };
    assert_eq!(status, ParseLongPhaseStatusError("BOGUS".to_string()));
    assert_eq!(
        status.to_string(),
        "invalid long-suite status 'BOGUS' (expected one of: PASSED, FAILED, SKIPPED, INCONCLUSIVE, SKIP_CAPABILITY, NOT_RUN, SIMULATED, COMPLETED_WITH_GAPS)"
    );

    assert_eq!(
        "INCOMPARABLE_ENVIRONMENT".parse::<LongReason>(),
        Ok(LongReason::IncomparableEnvironment)
    );
    let Err(reason) = "BOGUS".parse::<LongReason>() else {
        panic!("unknown reason must fail");
    };
    assert_eq!(reason, ParseLongReasonError("BOGUS".to_string()));
    assert_eq!(
        reason.to_string(),
        "invalid long-suite reason 'BOGUS' (expected one of: GENERATOR_DRIFT, MISSING_BASELINE, INCOMPARABLE_ENVIRONMENT, TEST_FAILURE, TIMEOUT, PREFLIGHT_FAILURE)"
    );
}

#[test]
fn verdict_messages_match_qa_contract() {
    assert_eq!(
        LongAuditVerdictError::OverallNotPassed {
            status: LongPhaseStatus::Failed,
        }
        .to_string(),
        "audit FAILED: terminal 'overall' status is FAILED"
    );
    assert_eq!(
        LongAuditVerdictError::DeclaredGaps { count: 2 }.to_string(),
        "audit COMPLETED_WITH_GAPS: 2 declared gap(s) — strict-pre-release rejects gaps"
    );
    assert_eq!(
        LongAuditVerdictError::NotSkippedOutsideOnly {
            phase: "phase3".to_string(),
            status: LongPhaseStatus::Passed,
        }
        .to_string(),
        "audit strictly invalid: phase 'phase3' outside --only was expected to have status SKIPPED, found PASSED"
    );
    assert_eq!(
        LongAuditVerdictError::OverallMismatch {
            declared: LongPhaseStatus::Passed,
            derived: LongPhaseStatus::Failed,
        }
        .to_string(),
        "audit strictly invalid: declared OVERALL=PASSED disagrees with derived verdict FAILED"
    );
}

#[test]
fn expected_bench_ids_errors_are_typed() {
    let Err(required) = expected_bench_ids_for_suite("custom", None) else {
        panic!("non-canonical suite without manifest must fail");
    };
    assert!(matches!(
        &required,
        ExpectedBenchIdsError::ManifestRequired { suite } if suite == "custom"
    ));
    assert_eq!(
        required.to_string(),
        "alternative suite 'custom' requires a declared benchmark manifest (--manifest <path>)"
    );

    let missing = Path::new("/nonexistent/nam-typed-errors/manifest.txt");
    let Err(unreadable) = expected_bench_ids_for_suite("custom", Some(missing)) else {
        panic!("missing manifest must fail");
    };
    assert!(matches!(
        unreadable,
        ExpectedBenchIdsError::ManifestUnreadable { .. }
    ));
    assert!(unreadable.to_string().starts_with(
        "failed to read benchmark manifest at /nonexistent/nam-typed-errors/manifest.txt: "
    ));
}

#[test]
fn jitter_state_errors_are_typed() {
    let missing = temp_file("missing.json");
    let Err(unreadable) = read_jitter_state(&missing, "run-a") else {
        panic!("missing state must fail");
    };
    assert!(matches!(
        unreadable,
        JitterStateReadError::Unreadable { .. }
    ));

    let path = temp_file("jitter.json");
    fs::write(&path, r#"{"run_id":"run-a","state":"measured","blocks":0}"#).expect("write state");
    let zero = read_jitter_state(&path, "run-a");
    let mismatch = read_jitter_state(&path, "run-b");
    let _ = fs::remove_file(&path);
    assert!(matches!(zero, Err(JitterStateReadError::ZeroBlocks)));
    assert_eq!(
        mismatch.err().map(|e| e.to_string()),
        Some("run id mismatch: file=run-a expected=run-b".to_string())
    );

    let bad = temp_file("bad.json");
    fs::write(&bad, "not json").expect("write state");
    let invalid = read_jitter_state(&bad, "run-a");
    let _ = fs::remove_file(&bad);
    assert!(matches!(
        invalid,
        Err(JitterStateReadError::InvalidDocument { .. })
    ));
}

#[test]
fn simd_parity_reconciliation_errors_are_typed() {
    let missing = temp_file("missing-simd.jsonl");
    let Err(not_found) = reconcile_simd_parity_file(&missing, "run-a") else {
        panic!("missing JSONL must fail");
    };
    assert!(matches!(not_found, SimdParityError::NotFound { .. }));
    assert!(
        not_found
            .to_string()
            .starts_with("SIMD parity JSONL not found: ")
    );

    let Err(empty_run) = reconcile_simd_parity_file(&missing, "   ") else {
        panic!("blank expected run id must fail");
    };
    assert!(matches!(empty_run, SimdParityError::EmptyExpectedRunId));
    assert_eq!(empty_run.to_string(), "expected_run_id must not be empty");
}
