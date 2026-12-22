// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Fábio Henrique de Lima Silva (fhl.bsb@gmail.com) All rights reserved.

//! Unit tests for cross-ISA receipt reconciliation (`run_id` coincident vs absent).

use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};

use super::{CROSS_ISA_RECEIPT_GAP, reconcile_cross_isa_receipt, reconcile_report_lines};
use crate::testing::qa::phases::ISA_PARITY_CROSS_ISA_PHASE;
use crate::testing::qa::simd_parity::{
    MANDATORY_AVX512_PARITY_CASES, SimdParityRecord, SimdParityStatus,
};

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        let path = std::env::temp_dir().join(format!(
            "nam-cross-isa-{tag}-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ));
        fs::create_dir_all(&path).expect("create temp dir");
        Self(path)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn write_receipt(dir: &Path, run_id: &str, cases: usize) -> PathBuf {
    let path = dir.join("remote-simd-receipt.jsonl");
    let mut file = fs::File::create(&path).expect("create receipt");
    for spec in MANDATORY_AVX512_PARITY_CASES.iter().take(cases) {
        let record = SimdParityRecord {
            run_id: run_id.to_string(),
            case_id: spec.case_id.to_string(),
            model: spec.model.to_string(),
            fixture: spec.fixture.to_string(),
            precision: spec.precision,
            sample_rate: spec.sample_rate,
            ref_isa: spec.ref_isa.to_string(),
            test_isa: spec.test_isa.to_string(),
            status: SimdParityStatus::Passed,
            esr: Some(0.0),
            mse: Some(0.0),
            max_abs_err: Some(0.0),
            budget: Some(spec.max_esr),
            bitwise_mismatches: Some(0),
            total_samples: Some(48000),
            detail: None,
        };
        writeln!(
            file,
            "{}",
            serde_json::to_string(&record).expect("serialize")
        )
        .expect("write receipt");
    }
    path
}

fn skip_cross_line() -> String {
    serde_json::json!({
        "phase_id": ISA_PARITY_CROSS_ISA_PHASE,
        "status": "SKIP_CAPABILITY",
        "exit_code": 0,
        "observed_records": 0,
        "expected_records": 0,
        "reason": "cross_isa_matrix_requires_avx512_remote",
    })
    .to_string()
}

fn golden_line() -> String {
    serde_json::json!({
        "phase_id": "golden_vectors",
        "status": "PASS",
        "exit_code": 0,
        "observed_records": 1,
        "expected_records": 1,
        "reason": "",
    })
    .to_string()
}

fn cross_phase_json(out: &[String]) -> serde_json::Value {
    serde_json::from_str(
        out.iter()
            .find(|line| line.contains(ISA_PARITY_CROSS_ISA_PHASE))
            .expect("reconciled phase line"),
    )
    .expect("valid json")
}

#[test]
fn matching_run_id_promotes_phase_to_pass() {
    let dir = TempDir::new("matching");
    let total = MANDATORY_AVX512_PARITY_CASES.len();
    let receipt = write_receipt(dir.path(), "run-1", total);
    let recon = reconcile_cross_isa_receipt(&receipt, "run-1");
    assert!(recon.reconciled, "full receipt must reconcile");
    assert_eq!(recon.observed_cases, total);
    assert!(recon.reason.is_none());

    let out = reconcile_report_lines(&[golden_line(), skip_cross_line()], &receipt, "run-1")
        .expect("reconcile");
    let phase = cross_phase_json(&out);
    assert_eq!(phase["status"], "PASS");
    assert_eq!(phase["observed_records"].as_u64(), Some(total as u64));
    assert_eq!(phase["expected_records"].as_u64(), Some(total as u64));
}

#[test]
fn absent_receipt_propagates_typed_gap() {
    let dir = TempDir::new("absent");
    let missing = dir.path().join("does-not-exist.jsonl");
    let recon = reconcile_cross_isa_receipt(&missing, "run-1");
    assert!(!recon.reconciled, "missing receipt must never reconcile");
    assert_eq!(recon.reason.as_deref(), Some(CROSS_ISA_RECEIPT_GAP));

    let out = reconcile_report_lines(&[golden_line(), skip_cross_line()], &missing, "run-1")
        .expect("reconcile");
    let phase = cross_phase_json(&out);
    assert_eq!(phase["status"], "SKIP_CAPABILITY");
    assert_eq!(phase["reason"], CROSS_ISA_RECEIPT_GAP);
}

#[test]
fn mismatched_run_id_keeps_gap() {
    let dir = TempDir::new("mismatch");
    let total = MANDATORY_AVX512_PARITY_CASES.len();
    let receipt = write_receipt(dir.path(), "other-run", total);
    let recon = reconcile_cross_isa_receipt(&receipt, "run-1");
    assert!(!recon.reconciled, "stale run_id must never reconcile");

    let out = reconcile_report_lines(&[golden_line(), skip_cross_line()], &receipt, "run-1")
        .expect("reconcile");
    assert_eq!(cross_phase_json(&out)["status"], "SKIP_CAPABILITY");
}

#[test]
fn partial_receipt_keeps_gap() {
    let dir = TempDir::new("partial");
    let receipt = write_receipt(dir.path(), "run-1", 1);
    let out = reconcile_report_lines(&[skip_cross_line()], &receipt, "run-1").expect("reconcile");
    assert_eq!(cross_phase_json(&out)["status"], "SKIP_CAPABILITY");
}
