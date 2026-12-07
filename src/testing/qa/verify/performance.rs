// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Fábio Henrique de Lima Silva (fhl.bsb@gmail.com) All rights reserved.

//! Performance domain contract verification (latency envelopes and hardware provenance).

use super::super::ids;
use super::super::{PerformanceEntry, QualityContract};
use super::report::{LatencyRecord, VerifyReport};
use super::types::{PerfCheck, PerfResult, PerformanceVerdict};
use super::{REGRESSION_GATE_PHASE, phase_status};

pub(super) fn verify_performance_domain(
    contract: &QualityContract,
    report: &VerifyReport,
) -> (Vec<PerfCheck>, PerformanceVerdict) {
    let mut perf_checks = Vec::new();
    let mut perf_violations = 0u32;

    if contract.performance.is_empty() {
        return (perf_checks, PerformanceVerdict::Fail { violations: 1 });
    }
    if phase_status(report, REGRESSION_GATE_PHASE) != "PASS" {
        return (perf_checks, PerformanceVerdict::NotVerified);
    }

    // Hardware compatibility validation (R-12): verify that report architecture
    // matches the baseline contract provenance class.
    let hw_compatible = match &report.build_metadata {
        Some(meta) => {
            let contract_isa = &contract.provenance.effective_isa;
            let is_isa_incompatible = !contract_isa.is_empty()
                && meta.effective_isa != "unknown"
                && ((contract_isa.contains("x86") && meta.effective_isa.contains("aarch64"))
                    || (contract_isa.contains("aarch64") && meta.effective_isa.contains("x86")));
            let is_triple_incompatible = meta.target_triple != "unknown"
                && ((contract_isa.contains("x86") && meta.target_triple.contains("aarch64"))
                    || (contract_isa.contains("aarch64") && meta.target_triple.contains("x86_64")));
            let is_hw_class_incompatible =
                match (&contract.provenance.hardware_class, &meta.hardware_class) {
                    (Some(contract_hw), Some(report_hw)) => contract_hw != report_hw,
                    _ => false,
                };
            !is_isa_incompatible && !is_triple_incompatible && !is_hw_class_incompatible
        }
        None => false, // missing build_metadata
    };

    if !hw_compatible {
        return (perf_checks, PerformanceVerdict::NotVerified);
    }

    let envelopes = &contract.envelopes;
    for entry in &contract.performance {
        if entry.id.trim().is_empty() || entry.label.trim().is_empty() {
            perf_violations += 1;
            continue;
        }
        let id = entry.id.clone();
        let label = entry.label.clone();
        let Some(record) = match_latency(entry, &report.latency) else {
            perf_violations += 1;
            perf_checks.push(PerfCheck {
                id,
                label,
                result: PerfResult::MissingLabel,
            });
            continue;
        };
        let baseline_us = entry.median_latency_us;
        let limit_us =
            (baseline_us * envelopes.latency_mult).max(baseline_us + envelopes.latency_floor_us);
        if record.median_latency_us > limit_us {
            perf_violations += 1;
            perf_checks.push(PerfCheck {
                id,
                label,
                result: PerfResult::Regressed {
                    median_us: record.median_latency_us,
                    limit_us,
                    baseline_us,
                },
            });
        } else {
            perf_checks.push(PerfCheck {
                id,
                label,
                result: PerfResult::Ok {
                    median_us: record.median_latency_us,
                },
            });
        }
    }

    let verdict = if perf_violations > 0 {
        PerformanceVerdict::Fail {
            violations: perf_violations,
        }
    } else {
        PerformanceVerdict::Ok
    };
    (perf_checks, verdict)
}

/// Matches a contract performance entry against the report latency records:
/// exact label, exact id, the `RT_*` bench-label registry
/// (`ids::resolve_rt_contract_id` — identity projection since the contract
/// ids were aligned with the Criterion bench names), or bash-style
/// normalized equality (`×`→`x`, `→`→`->`, collapsed double spaces,
/// case-insensitive).
fn match_latency<'a>(
    entry: &PerformanceEntry,
    report: &'a [LatencyRecord],
) -> Option<&'a LatencyRecord> {
    report.iter().find(|record| {
        record.label == entry.label
            || record.label == entry.id
            || ids::resolve_rt_contract_id(&record.label) == Some(entry.id.as_str())
            || normalize_bench_label(&record.label) == normalize_bench_label(&entry.label)
    })
}

fn normalize_bench_label(label: &str) -> String {
    label
        .replace('×', "x")
        .replace('→', "->")
        .replace("  ", " ")
        .to_lowercase()
}
