// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Fábio Henrique de Lima Silva (fhl.bsb@gmail.com) All rights reserved.

//! Cross-ISA parity receipt reconciliation for the quality dashboard.
//!
//! The dashboard records `isa_parity_cross_isa` as `SKIP_CAPABILITY` (reason
//! [`crate::testing::qa::phases::CROSS_ISA_GAP_REASON`]) because the AVX2 vs
//! AVX-512 matrix only runs on the remote SIMD gate. The gate runs *before*
//! the dashboard in the same run, so its per-case receipt
//! (`remote-simd-parity-<run_id>.jsonl`) may already be on disk (same
//! `run_id`). This module reconciles the two so the human verdict cannot
//! report `gaps=none` while the JSONL still carries the `SKIP_CAPABILITY`
//! phase:
//!
//! - receipt present, all records matching `run_id`, and
//!   [`crate::testing::qa::simd_parity::reconcile_simd_parity_file`]
//!   violation-free → the phase is promoted to `PASS` with `observed_records`
//!   set to the executed cases;
//! - receipt missing, carrying another `run_id`, or failing the reconciler →
//!   the typed gap is kept (never a silent pass).

use std::path::{Path, PathBuf};

use serde_json::Value;

use super::phases::{CROSS_ISA_GAP_REASON, ISA_PARITY_CROSS_ISA_PHASE};
use super::simd_parity::{SimdParityError, reconcile_simd_parity_file};

/// Typed gap reason emitted when the remote gate receipt does not reconcile.
pub const CROSS_ISA_RECEIPT_GAP: &str = "cross_isa_receipt_absent_or_mismatched";

/// Result of reconciling the `isa_parity_cross_isa` phase against the receipt.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CrossIsaReconciliation {
    /// True when the receipt reconciled and the phase now certifies parity.
    pub reconciled: bool,
    /// Number of cases the reconciled receipt covers (`0` when not reconciled).
    pub observed_cases: usize,
    /// Reason attached to the phase (`None` when not applicable).
    pub reason: Option<String>,
}

/// Returns the canonical per-run parity receipt path under `log_dir`.
#[must_use]
pub fn parity_receipt_path(log_dir: &Path, run_id: &str) -> PathBuf {
    log_dir.join(format!("remote-simd-parity-{run_id}.jsonl"))
}

/// Reconciles `remote-simd-parity-<run_id>.jsonl` against `run_id`.
///
/// Returns `reconciled = true` only when the receipt exists, every record
/// matches `run_id`, and the fail-closed reconciler reports no violations.
/// Operational failures are folded into the typed gap; use
/// [`try_reconcile_cross_isa_receipt`] to observe them.
#[must_use]
pub fn reconcile_cross_isa_receipt(receipt_path: &Path, run_id: &str) -> CrossIsaReconciliation {
    try_reconcile_cross_isa_receipt(receipt_path, run_id).unwrap_or_else(|_| gap_reconciliation())
}

/// Reconciles the receipt, separating typed gaps from operational failures.
///
/// An absent or empty receipt and a receipt that fails the reconciler are
/// legitimate typed gaps (`Ok` with `reconciled = false`). Stat, read, directory,
/// malformed-record and blank-line errors, as well as an empty `run_id`, are
/// operational failures and are returned as `Err` so they never become a gap.
///
/// # Errors
/// Returns the reconciler error for operational failures.
pub fn try_reconcile_cross_isa_receipt(
    receipt_path: &Path,
    run_id: &str,
) -> Result<CrossIsaReconciliation, SimdParityError> {
    match reconcile_simd_parity_file(receipt_path, run_id) {
        Ok(recon) if recon.is_pass() => Ok(CrossIsaReconciliation {
            reconciled: true,
            observed_cases: recon.expected_cases,
            reason: None,
        }),
        Ok(_) | Err(SimdParityError::NotFound { .. } | SimdParityError::Empty { .. }) => {
            Ok(gap_reconciliation())
        }
        Err(err) => Err(err),
    }
}

fn gap_reconciliation() -> CrossIsaReconciliation {
    CrossIsaReconciliation {
        reconciled: false,
        observed_cases: 0,
        reason: Some(CROSS_ISA_RECEIPT_GAP.to_string()),
    }
}

/// Rewrites the JSONL report so `isa_parity_cross_isa` agrees with the receipt.
///
/// When the receipt reconciles, every `isa_parity_cross_isa` line is replaced
/// by a single `PASS` record with `observed_records == expected_records ==`
/// the executed case count. Otherwise the phase keeps its declared
/// `SKIP_CAPABILITY` status and, if it had no reason, receives
/// [`CROSS_ISA_RECEIPT_GAP`]. Other lines and phases are preserved verbatim in
/// original order; a report without the phase is returned unchanged. A
/// contradictory report (phase `PASS` while the receipt does not reconcile)
/// fails closed by demoting the phase to `SKIP_CAPABILITY`.
///
/// # Errors
/// Returns [`super::verify::VerifyError::MalformedLine`] when a supplied line is
/// not a JSON object, and [`super::verify::VerifyError::Receipt`] when the
/// receipt cannot be reconciled operationally.
pub fn reconcile_report_lines(
    raw_lines: &[String],
    receipt_path: &Path,
    run_id: &str,
) -> Result<Vec<String>, super::verify::VerifyError> {
    for (idx, line) in raw_lines.iter().enumerate() {
        serde_json::from_str::<Value>(line).map_err(|source| {
            super::verify::VerifyError::MalformedLine {
                line: idx + 1,
                source,
            }
        })?;
    }
    let recon = try_reconcile_cross_isa_receipt(receipt_path, run_id)?;

    let mut out: Vec<String> = Vec::with_capacity(raw_lines.len());
    let mut seen_cross = false;
    for line in raw_lines {
        let is_cross = serde_json::from_str::<Value>(line)
            .ok()
            .and_then(|v| {
                v.get("phase_id")
                    .and_then(Value::as_str)
                    .map(str::to_string)
            })
            .as_deref()
            == Some(ISA_PARITY_CROSS_ISA_PHASE);
        if is_cross {
            if seen_cross {
                continue;
            }
            seen_cross = true;
            out.push(cross_isa_line(&recon));
        } else {
            out.push(line.clone());
        }
    }
    Ok(out)
}

/// Convenience wrapper over [`reconcile_report_lines`] for a report file.
///
/// # Errors
/// Propagates read errors and the strict verify parser error.
pub fn reconcile_report_file(
    report_path: &Path,
    receipt_path: &Path,
    run_id: &str,
) -> Result<Vec<String>, super::verify::VerifyError> {
    let content = std::fs::read_to_string(report_path)?;
    let lines: Vec<String> = content
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(str::to_string)
        .collect();
    reconcile_report_lines(&lines, receipt_path, run_id)
}

fn cross_isa_line(recon: &CrossIsaReconciliation) -> String {
    if recon.reconciled {
        serde_json::json!({
            "phase_id": ISA_PARITY_CROSS_ISA_PHASE,
            "status": "PASS",
            "exit_code": 0,
            "observed_records": recon.observed_cases,
            "expected_records": recon.observed_cases,
            "reason": "",
        })
        .to_string()
    } else {
        serde_json::json!({
            "phase_id": ISA_PARITY_CROSS_ISA_PHASE,
            "status": "SKIP_CAPABILITY",
            "exit_code": 0,
            "observed_records": 0,
            "expected_records": 0,
            "reason": recon.reason.as_deref().unwrap_or(CROSS_ISA_GAP_REASON),
        })
        .to_string()
    }
}

#[cfg(test)]
#[path = "cross_isa_reconcile_test.rs"]
mod cross_isa_reconcile_test;
