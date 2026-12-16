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
    let reg_status = phase_status(report, REGRESSION_GATE_PHASE);
    let reg_failed = reg_status == "FAIL";
    if reg_status != "PASS" && !reg_failed {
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
            let is_avx512_incompatible = match (
                contract.provenance.avx512_feature_active,
                meta.avx512_feature_active,
            ) {
                (Some(contract_avx512), Some(report_avx512)) => contract_avx512 != report_avx512,
                _ => false,
            };
            let is_cpu_model_incompatible = {
                let contract_cpu = contract.provenance.cpu_model.trim();
                match meta.cpu_model.as_deref().map(str::trim) {
                    Some(report_cpu)
                        if !contract_cpu.is_empty()
                            && !contract_cpu.eq_ignore_ascii_case("unknown")
                            && !report_cpu.is_empty()
                            && !report_cpu.eq_ignore_ascii_case("unknown") =>
                    {
                        !contract_cpu.eq_ignore_ascii_case(report_cpu)
                    }
                    _ => false,
                }
            };
            !is_isa_incompatible
                && !is_triple_incompatible
                && !is_hw_class_incompatible
                && !is_avx512_incompatible
                && !is_cpu_model_incompatible
        }
        None => false, // missing build_metadata
    };

    if !hw_compatible {
        let verdict = if reg_failed {
            PerformanceVerdict::Fail { violations: 1 }
        } else {
            PerformanceVerdict::NotVerified
        };
        return (perf_checks, verdict);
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

    let total_violations = if reg_failed {
        perf_violations.max(1)
    } else {
        perf_violations
    };
    let verdict = if total_violations > 0 {
        PerformanceVerdict::Fail {
            violations: total_violations,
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::qa::verify::report::{BuildMetadataRecord, PhaseRecord};

    fn sample_contract() -> QualityContract {
        let mut contract = QualityContract::new_template();
        contract.provenance.hardware_class = Some("zen3".into());
        contract.provenance.effective_isa = "AVX2".into();
        contract
            .performance
            .retain(|p| p.id == "RT_A2_Dyn_Blended_CH3");
        contract.performance[0].median_latency_us = 22.8;
        contract
    }

    fn base_report(reg_status: &str) -> VerifyReport {
        VerifyReport {
            phases: vec![PhaseRecord {
                phase_id: REGRESSION_GATE_PHASE.into(),
                status: reg_status.into(),
                reason: (reg_status == "FAIL").then(|| "REGRESSION_DETECTED".into()),
                observed_records: 1,
                expected_records: 10,
            }],
            fidelity: Vec::new(),
            latency: vec![LatencyRecord {
                label: "RT_A2_Dyn_Blended_CH3".into(),
                median_latency_us: 24.1,
            }],
            build_metadata: Some(BuildMetadataRecord {
                target_triple: "x86_64-unknown-linux-gnu".into(),
                effective_isa: "AVX2".into(),
                git_commit: "0000000".into(),
                run_id: "test-run".into(),
                cargo_profile: "release".into(),
                hardware_class: Some("zen3".into()),
                cpu_model: None,
                avx512_feature_active: Some(false),
            }),
        }
    }

    #[test]
    fn failed_regression_gate_returns_fail_and_records_latencies() {
        let contract = sample_contract();
        let report = base_report("FAIL");
        let (checks, verdict) = verify_performance_domain(&contract, &report);
        assert!(matches!(verdict, PerformanceVerdict::Fail { violations } if violations >= 1));
        assert_eq!(checks.len(), 1);
        assert_eq!(checks[0].id, "RT_A2_Dyn_Blended_CH3");
    }

    #[test]
    fn skipped_or_incomparable_regression_gate_remains_not_verified() {
        let contract = sample_contract();
        for status in ["NOT_VERIFIED", "NOT_RUN"] {
            let report = base_report(status);
            let (checks, verdict) = verify_performance_domain(&contract, &report);
            assert_eq!(verdict, PerformanceVerdict::NotVerified);
            assert!(checks.is_empty());
        }
    }

    #[test]
    fn cpu_model_or_avx512_mismatch_marks_performance_not_verified() {
        let mut contract = sample_contract();
        contract.provenance.hardware_class = Some("x86_avx512_server".into());
        contract.provenance.cpu_model = "Intel(R) Xeon(R) 6975P-C".into();
        contract.provenance.avx512_feature_active = Some(false);

        let mut mismatch_cpu = base_report("PASS");
        if let Some(meta) = mismatch_cpu.build_metadata.as_mut() {
            meta.hardware_class = Some("x86_avx512_server".into());
            meta.cpu_model = Some("AMD EPYC 9654".into());
            meta.avx512_feature_active = Some(false);
        }
        let (checks, verdict) = verify_performance_domain(&contract, &mismatch_cpu);
        assert_eq!(verdict, PerformanceVerdict::NotVerified);
        assert!(checks.is_empty());

        let mut mismatch_avx512 = base_report("PASS");
        if let Some(meta) = mismatch_avx512.build_metadata.as_mut() {
            meta.hardware_class = Some("x86_avx512_server".into());
            meta.cpu_model = Some("Intel(R) Xeon(R) 6975P-C".into());
            meta.avx512_feature_active = Some(true);
        }
        let (checks, verdict) = verify_performance_domain(&contract, &mismatch_avx512);
        assert_eq!(verdict, PerformanceVerdict::NotVerified);
        assert!(checks.is_empty());

        let mut matching = base_report("PASS");
        if let Some(meta) = matching.build_metadata.as_mut() {
            meta.hardware_class = Some("x86_avx512_server".into());
            meta.cpu_model = Some("Intel(R) Xeon(R) 6975P-C".into());
            meta.avx512_feature_active = Some(false);
        }
        let (checks, verdict) = verify_performance_domain(&contract, &matching);
        assert_eq!(verdict, PerformanceVerdict::Ok);
        assert_eq!(checks.len(), 1);
    }
}
