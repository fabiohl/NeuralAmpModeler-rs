// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Fábio Henrique de Lima Silva (fhl.bsb@gmail.com) All rights reserved.

//! Performance domain contract verification (latency envelopes and hardware provenance).

use super::super::ids;
use super::super::{PerformanceEntry, QualityContract};
use super::report::{LatencyRecord, VerifyReport};
use super::types::{PerfCheck, PerfResult, PerformanceVerdict, RustcCompatibility};
use super::{REGRESSION_GATE_PHASE, phase_status};

/// Compares contract vs observed ISA labels, distinguishing x86 feature tiers
/// (`scalar` / `x86-64-v2` / `x86-64-v3` / `avx512`) and `aarch64` vs `x86`.
pub fn isa_family_incompatible(contract_isa: &str, report_isa: &str) -> bool {
    let c = contract_isa.to_ascii_lowercase();
    let r = report_isa.to_ascii_lowercase();
    if c.is_empty() || c == "unknown" {
        return false;
    }
    if r.is_empty() || r == "unknown" {
        return true;
    }
    let arch_mismatch = (c.contains("x86") && r.contains("aarch64"))
        || (c.contains("aarch64") && r.contains("x86"));
    if arch_mismatch {
        return true;
    }
    // Distinguish x86 feature tiers so an AVX2 contract cannot certify a scalar/v2 run
    // or an AVX-512 run (and vice versa).
    let x86_tier = |s: &str| -> Option<&'static str> {
        if s.contains("avx-512") || s.contains("avx512") {
            Some("avx512")
        } else if s.contains("x86-64-v3") || s.contains("avx2") {
            Some("x86-64-v3")
        } else if s.contains("x86-64-v2") {
            Some("x86-64-v2")
        } else if s.contains("x86-64-v1") || s.contains("scalar") {
            Some("scalar")
        } else {
            None
        }
    };
    matches!((x86_tier(&c), x86_tier(&r)), (Some(ct), Some(rt)) if ct != rt)
}

/// Checks whether the observed `rustc` version is compatible with the contract baseline.
///
/// Missing/`unknown` reports fail closed (`MissingReport`); version changes emit
/// non-blocking `Drift` so minor/patch toolchain bumps do not mark hardware
/// performance incomparable while preserving strict ISA/CPU/backend checks.
pub fn check_rustc_compatibility(
    contract_rustc: &str,
    report_rustc: Option<&str>,
) -> RustcCompatibility {
    let contract_trimmed = contract_rustc.trim();
    if contract_trimmed.is_empty() || contract_trimmed.eq_ignore_ascii_case("unknown") {
        return RustcCompatibility::Match;
    }
    match report_rustc.map(str::trim) {
        Some(r) if !r.is_empty() && !r.eq_ignore_ascii_case("unknown") => {
            if r == contract_trimmed {
                RustcCompatibility::Match
            } else {
                RustcCompatibility::Drift {
                    contract: contract_trimmed.to_string(),
                    report: r.to_string(),
                }
            }
        }
        _ => RustcCompatibility::MissingReport,
    }
}

pub(super) fn verify_performance_domain(
    contract: &QualityContract,
    report: &VerifyReport,
) -> (Vec<PerfCheck>, PerformanceVerdict, Option<(String, String)>) {
    let mut perf_checks = Vec::new();
    let mut perf_violations = 0u32;

    if contract.performance.is_empty() {
        return (
            perf_checks,
            PerformanceVerdict::Fail { violations: 1 },
            None,
        );
    }
    let reg_status = phase_status(report, REGRESSION_GATE_PHASE);
    let reg_failed = reg_status == "FAIL";
    if reg_status != "PASS" && !reg_failed {
        return (perf_checks, PerformanceVerdict::NotVerified, None);
    }

    // Hardware compatibility validation (R-12): verify that report architecture,
    // ISA tier, hardware class, backend, CPU model, AVX-512 state, and rustc
    // presence match the baseline contract provenance (rustc version bumps emit
    // non-blocking drift).
    let mut rustc_drift: Option<(String, String)> = None;
    let hw_compatible = match &report.build_metadata {
        Some(meta) => {
            let contract_isa = &contract.provenance.effective_isa;
            let is_isa_incompatible = isa_family_incompatible(contract_isa, &meta.effective_isa);
            let is_triple_incompatible = meta.target_triple != "unknown"
                && ((contract_isa.contains("x86") && meta.target_triple.contains("aarch64"))
                    || (contract_isa.contains("aarch64") && meta.target_triple.contains("x86_64")));
            let is_hw_class_incompatible =
                match (&contract.provenance.hardware_class, &meta.hardware_class) {
                    (Some(contract_hw), Some(report_hw)) => contract_hw != report_hw,
                    (Some(_), None) => true,
                    (None, _) => false,
                };
            let is_avx512_incompatible = match (
                contract.provenance.avx512_feature_active,
                meta.avx512_feature_active,
            ) {
                (Some(contract_avx512), Some(report_avx512)) => contract_avx512 != report_avx512,
                (Some(_), None) => true,
                (None, _) => false,
            };
            let is_engine_backend_incompatible =
                match (&contract.provenance.engine_backend, &meta.engine_backend) {
                    (Some(cb), Some(rb)) => {
                        let rb_trim = rb.trim();
                        rb_trim.is_empty()
                            || rb_trim.eq_ignore_ascii_case("unknown")
                            || !cb.trim().eq_ignore_ascii_case(rb_trim)
                    }
                    (Some(_), None) => true,
                    (None, _) => false,
                };
            let is_rustc_missing = match check_rustc_compatibility(
                &contract.provenance.rustc,
                meta.rustc_version.as_deref(),
            ) {
                RustcCompatibility::Match => false,
                RustcCompatibility::Drift { contract, report } => {
                    rustc_drift = Some((contract, report));
                    false
                }
                RustcCompatibility::MissingReport => true,
            };
            let is_cargo_profile_incompatible = {
                let contract_profile = contract.provenance.cargo_profile.trim();
                let contract_has_profile = !contract_profile.is_empty()
                    && !contract_profile.eq_ignore_ascii_case("unknown");
                if contract_has_profile {
                    let report_profile = meta.cargo_profile.trim();
                    report_profile.is_empty()
                        || report_profile.eq_ignore_ascii_case("unknown")
                        || !contract_profile.eq_ignore_ascii_case(report_profile)
                } else {
                    false
                }
            };
            let is_cpu_model_incompatible = {
                let contract_cpu = contract.provenance.cpu_model.trim();
                let contract_has_cpu =
                    !contract_cpu.is_empty() && !contract_cpu.eq_ignore_ascii_case("unknown");
                match meta.cpu_model.as_deref().map(str::trim) {
                    Some(report_cpu)
                        if contract_has_cpu
                            && !report_cpu.is_empty()
                            && !report_cpu.eq_ignore_ascii_case("unknown") =>
                    {
                        !contract_cpu.eq_ignore_ascii_case(report_cpu)
                    }
                    None if contract_has_cpu => true,
                    _ => false,
                }
            };
            !is_isa_incompatible
                && !is_triple_incompatible
                && !is_hw_class_incompatible
                && !is_avx512_incompatible
                && !is_engine_backend_incompatible
                && !is_rustc_missing
                && !is_cargo_profile_incompatible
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
        return (perf_checks, verdict, None);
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
        let batch_div = entry.batch_factor.unwrap_or(1).max(1) as f64;
        let effective_floor_us = envelopes.latency_floor_us / batch_div;
        let limit_us = (baseline_us * envelopes.latency_mult).max(baseline_us + effective_floor_us);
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
    (perf_checks, verdict, rustc_drift)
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
                engine_backend: None,
                rustc_version: None,
            }),
        }
    }

    #[test]
    fn failed_regression_gate_returns_fail_and_records_latencies() {
        let contract = sample_contract();
        let report = base_report("FAIL");
        let (checks, verdict, _) = verify_performance_domain(&contract, &report);
        assert!(matches!(verdict, PerformanceVerdict::Fail { violations } if violations >= 1));
        assert_eq!(checks.len(), 1);
        assert_eq!(checks[0].id, "RT_A2_Dyn_Blended_CH3");
    }

    #[test]
    fn skipped_or_incomparable_regression_gate_remains_not_verified() {
        let contract = sample_contract();
        for status in ["NOT_VERIFIED", "NOT_RUN"] {
            let report = base_report(status);
            let (checks, verdict, _) = verify_performance_domain(&contract, &report);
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
        let (checks, verdict, _) = verify_performance_domain(&contract, &mismatch_cpu);
        assert_eq!(verdict, PerformanceVerdict::NotVerified);
        assert!(checks.is_empty());

        let mut mismatch_avx512 = base_report("PASS");
        if let Some(meta) = mismatch_avx512.build_metadata.as_mut() {
            meta.hardware_class = Some("x86_avx512_server".into());
            meta.cpu_model = Some("Intel(R) Xeon(R) 6975P-C".into());
            meta.avx512_feature_active = Some(true);
        }
        let (checks, verdict, _) = verify_performance_domain(&contract, &mismatch_avx512);
        assert_eq!(verdict, PerformanceVerdict::NotVerified);
        assert!(checks.is_empty());

        let mut matching = base_report("PASS");
        if let Some(meta) = matching.build_metadata.as_mut() {
            meta.hardware_class = Some("x86_avx512_server".into());
            meta.cpu_model = Some("Intel(R) Xeon(R) 6975P-C".into());
            meta.avx512_feature_active = Some(false);
        }
        let (checks, verdict, _) = verify_performance_domain(&contract, &matching);
        assert_eq!(verdict, PerformanceVerdict::Ok);
        assert_eq!(checks.len(), 1);
    }

    #[test]
    fn isa_tier_backend_rustc_and_missing_required_cpu_mark_not_verified() {
        let mut contract = sample_contract();
        contract.provenance.effective_isa = "x86-64-v3 (AVX2/FMA/F16C/BMI)".into();
        contract.provenance.cpu_model = "AMD Ryzen 7 5700U".into();
        contract.provenance.engine_backend = Some("AVX2".into());
        contract.provenance.rustc = "rustc 1.100.1 (20ddd0171 2026-11-25)".into();

        // Missing cpu_model when contract requires one -> fail-closed NotVerified.
        let mut missing_cpu = base_report("PASS");
        missing_cpu.build_metadata.as_mut().unwrap().effective_isa =
            "x86-64-v3 (AVX2/FMA/F16C/BMI)".into();
        assert_eq!(
            verify_performance_domain(&contract, &missing_cpu).1,
            PerformanceVerdict::NotVerified
        );

        // Scalar/v2 ISA tier mismatch on x86.
        let mut wrong_tier = base_report("PASS");
        let meta = wrong_tier.build_metadata.as_mut().unwrap();
        meta.cpu_model = Some("AMD Ryzen 7 5700U".into());
        meta.effective_isa = "x86-64-v2".into();
        assert_eq!(
            verify_performance_domain(&contract, &wrong_tier).1,
            PerformanceVerdict::NotVerified
        );

        // Different engine_backend.
        let mut wrong_backend = base_report("PASS");
        let meta = wrong_backend.build_metadata.as_mut().unwrap();
        meta.cpu_model = Some("AMD Ryzen 7 5700U".into());
        meta.effective_isa = "x86-64-v3 (AVX2/FMA/F16C/BMI)".into();
        meta.engine_backend = Some("Scalar".into());
        assert_eq!(
            verify_performance_domain(&contract, &wrong_backend).1,
            PerformanceVerdict::NotVerified
        );

        // Different rustc version -> advisory drift, still verifies performance.
        let mut drift_rustc = base_report("PASS");
        let meta = drift_rustc.build_metadata.as_mut().unwrap();
        meta.cpu_model = Some("AMD Ryzen 7 5700U".into());
        meta.effective_isa = "x86-64-v3 (AVX2/FMA/F16C/BMI)".into();
        meta.engine_backend = Some("AVX2".into());
        meta.rustc_version = Some("rustc 1.101.0 (4fe83d837 2026-12-22)".into());
        let (_, verdict, drift) = verify_performance_domain(&contract, &drift_rustc);
        assert_eq!(verdict, PerformanceVerdict::Ok);
        assert_eq!(
            drift,
            Some((
                "rustc 1.100.1 (20ddd0171 2026-11-25)".to_string(),
                "rustc 1.101.0 (4fe83d837 2026-12-22)".to_string()
            ))
        );

        // Missing engine_backend when contract specifies one -> fail-closed NotVerified.
        let mut missing_backend = base_report("PASS");
        let meta = missing_backend.build_metadata.as_mut().unwrap();
        meta.cpu_model = Some("AMD Ryzen 7 5700U".into());
        meta.effective_isa = "x86-64-v3 (AVX2/FMA/F16C/BMI)".into();
        meta.engine_backend = None;
        meta.rustc_version = Some("rustc 1.100.1 (20ddd0171 2026-11-25)".into());
        assert_eq!(
            verify_performance_domain(&contract, &missing_backend).1,
            PerformanceVerdict::NotVerified
        );

        // Missing/unknown rustc_version when contract specifies one -> fail-closed NotVerified.
        let mut missing_rustc = base_report("PASS");
        let meta = missing_rustc.build_metadata.as_mut().unwrap();
        meta.cpu_model = Some("AMD Ryzen 7 5700U".into());
        meta.effective_isa = "x86-64-v3 (AVX2/FMA/F16C/BMI)".into();
        meta.engine_backend = Some("AVX2".into());
        meta.rustc_version = Some("unknown".into());
        assert_eq!(
            verify_performance_domain(&contract, &missing_rustc).1,
            PerformanceVerdict::NotVerified
        );

        // Unknown effective_isa when contract specifies one -> fail-closed NotVerified.
        let mut unknown_isa = base_report("PASS");
        let meta = unknown_isa.build_metadata.as_mut().unwrap();
        meta.cpu_model = Some("AMD Ryzen 7 5700U".into());
        meta.effective_isa = "unknown".into();
        meta.engine_backend = Some("AVX2".into());
        meta.rustc_version = Some("rustc 1.100.1 (20ddd0171 2026-11-25)".into());
        assert_eq!(
            verify_performance_domain(&contract, &unknown_isa).1,
            PerformanceVerdict::NotVerified
        );

        // Mismatched cargo_profile when contract specifies one -> fail-closed NotVerified.
        let mut wrong_profile = base_report("PASS");
        let meta = wrong_profile.build_metadata.as_mut().unwrap();
        meta.cpu_model = Some("AMD Ryzen 7 5700U".into());
        meta.effective_isa = "x86-64-v3 (AVX2/FMA/F16C/BMI)".into();
        meta.engine_backend = Some("AVX2".into());
        meta.rustc_version = Some("rustc 1.100.1 (20ddd0171 2026-11-25)".into());
        meta.cargo_profile = "debug".into();
        assert_eq!(
            verify_performance_domain(&contract, &wrong_profile).1,
            PerformanceVerdict::NotVerified
        );

        // Matching provenance passes.
        let mut ok_report = base_report("PASS");
        let meta = ok_report.build_metadata.as_mut().unwrap();
        meta.cpu_model = Some("AMD Ryzen 7 5700U".into());
        meta.effective_isa = "x86-64-v3 (AVX2/FMA/F16C/BMI)".into();
        meta.engine_backend = Some("AVX2".into());
        meta.rustc_version = Some("rustc 1.100.1 (20ddd0171 2026-11-25)".into());
        assert_eq!(
            verify_performance_domain(&contract, &ok_report).1,
            PerformanceVerdict::Ok
        );
    }

    #[test]
    fn batched_microbench_scales_latency_floor_by_batch_factor() {
        let mut contract = sample_contract();
        contract.performance[0].median_latency_us = 0.03;
        contract.performance[0].batch_factor = Some(64);
        let mut report = base_report("PASS");
        report.latency[0].median_latency_us = 0.06; // 2x regression, previously masked by +0.05 floor
        let (checks, verdict, _) = verify_performance_domain(&contract, &report);
        assert!(matches!(
            verdict,
            PerformanceVerdict::Fail { violations: 1 }
        ));
        assert!(matches!(checks[0].result, PerfResult::Regressed { .. }));
    }
}
