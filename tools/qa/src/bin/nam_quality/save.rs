// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Fábio Henrique de Lima Silva (fhl.bsb@gmail.com) All rights reserved.

//! Transactional contract promotion and atomic persistence.

use std::collections::HashMap;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::process::exit;

use serde_json::Value;

use neural_amp_modeler_rs::math::common::SIMD_MATH;
use neural_amp_modeler_rs::testing::qa::env::EnvProbe;
use neural_amp_modeler_rs::testing::qa::ids;
use neural_amp_modeler_rs::testing::qa::metrics::{FidelityRecord, MetricValue};
use neural_amp_modeler_rs::testing::qa::verify::{
    MANDATORY_FIDELITY_PHASES, PROVENANCE_PHASE, parse_verify_report_file,
};
use neural_amp_modeler_rs::testing::qa::{FidelityEntry, PerformanceEntry, QualityContract};

use crate::cli::{HELP_REQUEST, parse_flags, required, run_error, usage_error};
use crate::ingest::read_jsonl_lines;
use crate::third_party::{detect_active_isa, effective_hardware_class};

pub(crate) fn cmd_save(args: &[String]) {
    let flags = match parse_flags(args, &["contract", "receipt"], &[]) {
        Ok(f) => f,
        Err(e) if e == HELP_REQUEST => {
            print_save_help();
            exit(0);
        }
        Err(e) => usage_error("save", &e),
    };
    let contract_path = match required(&flags, "contract") {
        Ok(v) => v,
        Err(e) => usage_error("save", &e),
    };
    let receipt_path = match required(&flags, "receipt") {
        Ok(v) => v,
        Err(e) => usage_error("save", &e),
    };

    execute_save(contract_path, receipt_path);
    exit(0);
}

/// Reads and validates the phase receipt before saving a contract.
///
/// Refuses (`run_error`) if the provenance phase (`freshness`) or any mandatory
/// fidelity phase is absent, did not complete with `PASS`, or suffered a record
/// shortfall, or if any non-performance phase failed; when `require_perf` is
/// true, also refuses if `regression_gate` failed or did not complete with
/// `PASS`.
fn validate_receipt_for_save(receipt_path: &str, require_perf: bool) {
    let receipt_lines = match read_jsonl_lines(receipt_path) {
        Ok(lines) => lines,
        Err(e) => run_error(format!("cannot read phase receipt {receipt_path}: {e}")),
    };
    let mut latest_phases: HashMap<String, (String, u64, u64)> = HashMap::new();
    for (i, line) in receipt_lines.iter().enumerate() {
        let value: Value = match serde_json::from_str(line) {
            Ok(v) => v,
            Err(source) => run_error(format!(
                "malformed phase receipt line {} in {receipt_path}: {source}",
                i + 1
            )),
        };
        // Provenance records (`kind: build_metadata`) carry no
        // `phase_id` and are irrelevant to the fidelity gate.
        let Some(phase_id) = value.get("phase_id").and_then(Value::as_str) else {
            continue;
        };
        let status = value.get("status").and_then(Value::as_str).unwrap_or("");
        let observed = value
            .get("observed_records")
            .and_then(Value::as_u64)
            .unwrap_or(0);
        let expected = value
            .get("expected_records")
            .and_then(Value::as_u64)
            .unwrap_or(0);
        if status == "FAIL" && phase_id == PROVENANCE_PHASE {
            run_error(format!(
                "contract NOT saved: provenance phase '{phase_id}' FAILed (--save requires fresh fixtures)"
            ));
        }
        if status == "FAIL" && phase_id != "regression_gate" {
            run_error(format!(
                "contract NOT saved: fidelity phase '{phase_id}' FAILed (--save requires all fidelity phases to pass)"
            ));
        }
        latest_phases.insert(
            phase_id.to_string(),
            (status.to_string(), observed, expected),
        );
    }

    match latest_phases.get(PROVENANCE_PHASE) {
        Some((status, observed, expected))
            if status == "PASS" && !(*expected > 0 && *observed < *expected) => {}
        Some((status, observed, expected)) => run_error(format!(
            "contract NOT saved: provenance phase '{PROVENANCE_PHASE}' status is '{status}' (observed={observed}/{expected}; --save requires PASS)"
        )),
        None => run_error(format!(
            "contract NOT saved: provenance phase '{PROVENANCE_PHASE}' is missing (--save requires PASS)"
        )),
    }

    for phase_id in MANDATORY_FIDELITY_PHASES {
        match latest_phases.get(phase_id) {
            Some((status, observed, expected))
                if status == "PASS" && !(*expected > 0 && *observed < *expected) => {}
            Some((status, observed, expected)) => run_error(format!(
                "contract NOT saved: mandatory fidelity phase '{phase_id}' status is '{status}' (observed={observed}/{expected}; --save requires PASS)"
            )),
            None => run_error(format!(
                "contract NOT saved: mandatory fidelity phase '{phase_id}' is missing (--save requires PASS)"
            )),
        }
    }

    for (phase_id, (status, observed, expected)) in &latest_phases {
        if phase_id != "regression_gate"
            && phase_id != PROVENANCE_PHASE
            && *expected > 0
            && *observed < *expected
            && (status == "PASS" || status == "NOT_RUN")
        {
            run_error(format!(
                "contract NOT saved: phase '{phase_id}' has record shortfall (observed={observed}/{expected})"
            ));
        }
    }

    if require_perf {
        match latest_phases.get("regression_gate") {
            Some((status, observed, expected))
                if status == "PASS" && !(*expected > 0 && *observed < *expected) => {}
            Some((status, observed, expected)) => run_error(format!(
                "contract NOT saved: regression_gate status is '{status}' (observed={observed}/{expected}; --save without --fidelity-only requires PASS)"
            )),
            None => run_error(
                "contract NOT saved: regression_gate status is 'NOT_RUN' (--save without --fidelity-only requires PASS)"
                    .to_string(),
            ),
        }
    }
}

fn parse_finite_metric(v: &MetricValue, label: &str, field: &str) -> f64 {
    let Some(raw) = v.as_raw() else {
        run_error(format!(
            "contract NOT saved: missing {field} metric for '{label}'"
        ));
    };
    let Ok(val) = raw.parse::<f64>() else {
        run_error(format!(
            "contract NOT saved: unparseable {field}='{raw}' for '{label}'"
        ));
    };
    if !val.is_finite() {
        run_error(format!(
            "contract NOT saved: non-finite {field}='{raw}' for '{label}'"
        ));
    }
    val
}

fn parse_non_negative_metric(v: &MetricValue, label: &str, field: &str) -> f64 {
    let val = parse_finite_metric(v, label, field);
    if val < 0.0 {
        run_error(format!(
            "contract NOT saved: negative {field}={val} for '{label}'"
        ));
    }
    val
}

pub(crate) fn save_dashboard_contract(
    contract_path: &str,
    receipt_path: &str,
    report_path: &str,
    run_id: &str,
    fidelity_only: bool,
    perf_passed: bool,
) {
    validate_receipt_for_save(receipt_path, !fidelity_only);
    if !fidelity_only && !perf_passed {
        run_error("contract NOT saved: performance regression_gate did not pass".to_string());
    }

    let mut contract = if Path::new(contract_path).is_file() {
        match fs::read_to_string(contract_path)
            .map_err(|e| format!("cannot read contract {contract_path}: {e}"))
            .and_then(|s| QualityContract::from_json_str(&s).map_err(|e| e.to_string()))
        {
            Ok(c) => c,
            Err(e) => run_error(e),
        }
    } else {
        if fidelity_only {
            run_error(format!(
                "contract NOT saved: cannot initialize new contract {contract_path} with --fidelity-only (run full fidelity + performance)"
            ));
        }
        QualityContract::new_template()
    };
    let report = match parse_verify_report_file(report_path) {
        Ok(r) => r,
        Err(e) => run_error(format!("cannot parse verify report {report_path}: {e}")),
    };

    let probe = EnvProbe::probe();
    let active_isa = detect_active_isa(&probe);
    let hw_class = effective_hardware_class(&probe);
    contract.generated_at = neural_amp_modeler_rs::common::diagnostics::format::timestamp();
    contract.provenance.git_commit = probe.git_commit;
    contract.provenance.git_dirty = probe.git_dirty;
    contract.provenance.run_id = run_id.to_string();
    contract.provenance.effective_isa = active_isa.to_string();
    contract.provenance.cpu_model = probe.cpu_model;
    contract.provenance.rustc = probe.rustc_version;
    contract.provenance.cargo_profile = "release".to_string();
    contract.provenance.hardware_class = Some(hw_class.to_string());
    contract.provenance.engine_backend = Some(SIMD_MATH.name.to_string());
    contract.provenance.avx512_feature_active = Some(SIMD_MATH.is_avx512);

    let mut report_by_label: HashMap<&str, &FidelityRecord> = HashMap::new();
    for record in &report.fidelity {
        report_by_label
            .entry(record.label.as_str())
            .or_insert(record);
    }
    for record in &report.fidelity {
        if let Some(canonical) = ids::resolve_fidelity_alias(&record.label) {
            report_by_label.entry(canonical).or_insert(record);
        }
    }

    if contract.fidelity.is_empty() {
        run_error("contract NOT saved: fidelity contract has no entries".to_string());
    }

    let worst_esr = update_contract_fidelity(&mut contract, &report_by_label);

    if !fidelity_only {
        let mut updated_perf = Vec::with_capacity(ids::RT_BENCH_TABLE.len());
        for bench in ids::RT_BENCH_TABLE {
            let Some(lat) = report
                .latency
                .iter()
                .find(|r| r.label == bench.contract_id || r.label == bench.display_label())
            else {
                run_error(format!(
                    "contract NOT saved: missing latency measurement for '{}'",
                    bench.contract_id
                ));
            };
            if !lat.median_latency_us.is_finite() || lat.median_latency_us < 0.0 {
                run_error(format!(
                    "contract NOT saved: invalid latency {} for '{}'",
                    lat.median_latency_us, bench.contract_id
                ));
            }
            let rounded = round_latency_us(lat.median_latency_us);
            updated_perf.push(PerformanceEntry::from_bench_entry(bench, rounded));
        }
        contract.performance = updated_perf;
    }

    if let Some(ref mut alerts) = contract.monitoring_alerts {
        alerts.worst_esr_parity.measured = worst_esr;
    }

    let rendered = match contract.to_json_pretty() {
        Ok(s) => s + "\n",
        Err(e) => run_error(format!("cannot serialize contract: {e}")),
    };
    if let Err(e) = atomic_write(Path::new(contract_path), &rendered) {
        run_error(format!("contract save failed: {e}"));
    }
    eprintln!(
        "contract saved: {contract_path} (atomic, provenance={}, fidelity={}, performance={})",
        contract.provenance.git_commit,
        contract.fidelity.len(),
        if fidelity_only {
            "preserved".to_string()
        } else {
            contract.performance.len().to_string()
        }
    );
}

fn execute_save(contract_path: &str, receipt_path: &str) {
    // Validate the contract payload before touching anything (fail-closed:
    // a corrupt contract must never be promoted).
    let contract = match fs::read_to_string(contract_path)
        .map_err(|e| format!("cannot read contract {contract_path}: {e}"))
        .and_then(|s| QualityContract::from_json_str(&s).map_err(|e| e.to_string()))
    {
        Ok(c) => c,
        Err(e) => run_error(e),
    };

    // Fidelity gate: fidelity-domain phases must PASS; the performance domain
    // never blocks (PERF-006). Provenance is its own domain: a stale fixture
    // generator blocks the snapshot, but is reported as a provenance failure,
    // never as a fidelity failure.
    validate_receipt_for_save(receipt_path, false);

    let rendered = match contract.to_json_pretty() {
        Ok(s) => s + "\n",
        Err(e) => run_error(format!("cannot serialize contract: {e}")),
    };
    if let Err(e) = atomic_write(Path::new(contract_path), &rendered) {
        run_error(format!("contract save failed: {e}"));
    }
    eprintln!("contract saved: {contract_path} (atomic, fidelity phases verified)");
}

fn print_save_help() {
    println!("Usage: nam_quality save --contract <path> --receipt <path>");
    println!();
    println!("Transactionally promotes the validated contract JSON at <path>");
    println!("(temp file in the same directory + atomic rename). Refuses with exit 1");
    println!("when provenance (freshness) or any mandatory fidelity phase");
    println!("(golden_vectors, reference_oracle_f64, quick_parity) is absent or not");
    println!("PASS, when any phase other than regression_gate FAILed, or when any");
    println!("required metric is missing, non-finite, or negative.");
    println!("Performance NOT_VERIFIED never blocks (PERF-006).");
}

/// Preserves 4 decimals for sub-microsecond benchmarks so rounding does not
/// erase double-digit percentage shifts, and 2 decimals at/above 1 µs.
fn round_latency_us(us: f64) -> f64 {
    if us < 1.0 {
        (us * 10_000.0).round() / 10_000.0
    } else {
        (us * 100.0).round() / 100.0
    }
}

/// Writes `content` to a temp sibling of `path` and renames it over `path`,
/// so readers never observe a partially written contract.
fn atomic_write(path: &Path, content: &str) -> io::Result<()> {
    let parent = path.parent().filter(|p| !p.as_os_str().is_empty());
    let file_name = path
        .file_name()
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "invalid contract path"))?;
    let mut tmp = parent
        .map(Path::to_path_buf)
        .unwrap_or_else(|| PathBuf::from("."));
    tmp.push(format!(
        ".{}.tmp.{}",
        file_name.to_string_lossy(),
        std::process::id()
    ));
    fs::write(&tmp, content)?;
    match fs::rename(&tmp, path) {
        Ok(()) => Ok(()),
        Err(e) => {
            let _ = fs::remove_file(&tmp);
            Err(e)
        }
    }
}

/// Updates `contract.fidelity` from measured `report_by_label` records.
///
/// - Re-introduces any optional spec from `CANONICAL_FIDELITY_SPECS` that was
///   previously omitted once the optional fixture becomes available in the report.
/// - Drops absent optional entries that only carry unmeasured template zeros
///   (`esr_namcore == 0.0 && mrstft == 0.0 && snr_db.is_none()`), preventing
///   a `0.0` baseline from poisoning future `--check` runs.
/// - Never persists substitute (`proxy:*`) `esr_f64` values as the entry's own
///   f64 baseline.
fn update_contract_fidelity(
    contract: &mut QualityContract,
    report_by_label: &HashMap<&str, &FidelityRecord>,
) -> f64 {
    for (idx, spec) in ids::CANONICAL_FIDELITY_SPECS.iter().enumerate() {
        if spec.optional
            && report_by_label.contains_key(spec.label)
            && !contract.fidelity.iter().any(|e| e.id == spec.id)
        {
            let pos = idx.min(contract.fidelity.len());
            contract
                .fidelity
                .insert(pos, FidelityEntry::from_canonical_spec(spec));
        }
    }

    let mut worst_esr: f64 = 0.0;
    let mut updated = Vec::with_capacity(contract.fidelity.len());
    for mut entry in std::mem::take(&mut contract.fidelity) {
        if let Some(record) = report_by_label.get(entry.label.as_str()).copied() {
            let esr = parse_non_negative_metric(&record.esr, &entry.label, "esr");
            entry.esr_namcore = esr;

            match &record.esr_f64 {
                MetricValue::Na | MetricValue::Null => {
                    if entry.esr_f64.is_some() {
                        run_error(format!(
                            "contract NOT saved: missing required esr_f64 metric for '{}'",
                            entry.label
                        ));
                    }
                }
                _ => {
                    let is_proxy = record
                        .f64_oracle_provenance
                        .as_deref()
                        .is_some_and(|p| p.starts_with("proxy:"));
                    if is_proxy {
                        // Substitute f64 oracle metrics describe a different fixture and must
                        // never be persisted as this entry's baseline.
                        entry.esr_f64 = None;
                    } else {
                        let esr_f64 =
                            parse_non_negative_metric(&record.esr_f64, &entry.label, "esr_f64");
                        entry.esr_f64 = Some(esr_f64);
                    }
                }
            }

            match &record.snr_db {
                MetricValue::Null => {
                    if esr > 0.0 {
                        run_error(format!(
                            "contract NOT saved: inconsistent snr_db=null with esr={esr} > 0 for '{}'",
                            entry.label
                        ));
                    }
                    entry.snr_db = None;
                }
                raw => {
                    let snr = parse_finite_metric(raw, &entry.label, "snr_db");
                    entry.snr_db = Some(snr);
                }
            }

            let mrstft = parse_non_negative_metric(&record.mrstft, &entry.label, "mrstft");
            entry.mrstft = mrstft;
        } else if !entry.optional {
            run_error(format!(
                "contract NOT saved: missing mandatory fidelity record '{}'",
                entry.label
            ));
        } else if entry.esr_namcore == 0.0 && entry.mrstft == 0.0 && entry.snr_db.is_none() {
            continue;
        }

        if !entry.optional {
            worst_esr = worst_esr.max(entry.esr_namcore);
        }
        updated.push(entry);
    }
    contract.fidelity = updated;
    worst_esr
}

/// Creates `path` (with parent directories) and writes `content`; used by
/// `ingest --out` so the wrapper does not need to pre-create directories.
pub(crate) fn write_new_file(path: &str, content: &str) -> io::Result<()> {
    if let Some(parent) = Path::new(path).parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)?;
    }
    fs::write(path, content)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_record(label: &str, provenance: Option<&str>) -> FidelityRecord {
        use neural_amp_modeler_rs::testing::qa::verify::parse_verify_report;
        let mut obj = serde_json::json!({
            "kind": "fidelity",
            "label": label,
            "esr": 1.0e-13,
            "esr_f64": 2.0e-14,
            "snr_db": 130.0,
            "mrstft": 5.0e-6
        });
        if let Some(prov) = provenance {
            obj["f64_oracle_provenance"] = serde_json::Value::String(prov.to_string());
        }
        parse_verify_report(&obj.to_string())
            .expect("sample record must parse")
            .fidelity
            .into_iter()
            .next()
            .expect("sample record must yield one fidelity entry")
    }

    #[test]
    fn absent_optional_template_entry_is_omitted_and_restored_when_measured() {
        let mut contract = QualityContract::new_template();
        let slim_label = "SlimmableContainer A2 Example (CH=3→6) C++ cross-reference @48000 Live";
        let records: Vec<FidelityRecord> = contract
            .fidelity
            .iter()
            .filter(|e| !e.optional)
            .map(|e| {
                let prov = (e.label == slim_label).then_some("proxy:wavenet_a2_lite.nam");
                sample_record(&e.label, prov)
            })
            .collect();
        let by_label: HashMap<&str, &FidelityRecord> =
            records.iter().map(|r| (r.label.as_str(), r)).collect();

        update_contract_fidelity(&mut contract, &by_label);

        assert!(
            !contract
                .fidelity
                .iter()
                .any(|e| e.id == "evh-5150-lite@48000:live"),
            "unmeasured optional entry must not be persisted with template zeros"
        );
        let slim = contract
            .fidelity
            .iter()
            .find(|e| e.id == "slim-a2-example@48000:live")
            .unwrap();
        assert_eq!(
            slim.esr_f64, None,
            "proxy f64 oracle metric must not be persisted as slim-a2-example baseline"
        );

        let evh = sample_record("EVH-5150-Lite @48000 Live", Some("EVH-5150-Lite.nam"));
        let mut with_evh = by_label.clone();
        with_evh.insert(evh.label.as_str(), &evh);
        update_contract_fidelity(&mut contract, &with_evh);

        let restored = contract
            .fidelity
            .iter()
            .find(|e| e.id == "evh-5150-lite@48000:live")
            .expect("optional entry must be restored once measured");
        assert_eq!(restored.esr_namcore, 1.0e-13);
        assert_eq!(restored.esr_f64, Some(2.0e-14));
    }

    #[test]
    fn round_latency_us_preserves_sub_microsecond_precision() {
        assert_eq!(round_latency_us(0.03124), 0.0312);
        assert_eq!(round_latency_us(0.00096), 0.001);
        assert_eq!(round_latency_us(1.3249), 1.32);
        assert_eq!(round_latency_us(41.054), 41.05);
    }
}
