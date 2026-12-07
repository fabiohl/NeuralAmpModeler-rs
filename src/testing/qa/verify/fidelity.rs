// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Fábio Henrique de Lima Silva (fhl.bsb@gmail.com) All rights reserved.

//! Fidelity domain contract verification (ESR, f64 oracle, SNR, MR-STFT).

use std::collections::HashMap;

use super::super::ids;
use super::super::metrics::{FidelityRecord, MetricValue, is_finite_num};
use super::super::{Envelopes, EsrNamcoreEnvelope, FidelityEntry, QualityContract};
use super::report::VerifyReport;
use super::types::{
    FidelityCheck, FidelityOutcome, MalformedReason, Metric, MetricCheck, MetricOutcome,
};

pub(super) fn verify_fidelity_domain(
    contract: &QualityContract,
    report: &VerifyReport,
) -> (Vec<FidelityCheck>, u32, u32) {
    let mut violations = 0u32;
    let mut review_required = 0u32;
    let mut checks = Vec::new();

    if contract.fidelity.is_empty() {
        violations += 1;
    }
    for entry in &contract.fidelity {
        if entry.id.trim().is_empty() || entry.label.trim().is_empty() {
            violations += 1;
        }
    }
    if contract.fidelity.is_empty() {
        return (checks, violations, review_required);
    }

    // Report lookup by label; exact labels win over old-report aliases.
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

    for entry in &contract.fidelity {
        let Some(record) = report_by_label.get(entry.label.as_str()).copied() else {
            if entry.optional {
                checks.push(FidelityCheck {
                    id: entry.id.clone(),
                    label: entry.label.clone(),
                    outcome: FidelityOutcome::OptionalSkipped,
                });
            } else {
                violations += 1;
                checks.push(FidelityCheck {
                    id: entry.id.clone(),
                    label: entry.label.clone(),
                    outcome: FidelityOutcome::MissingLabel,
                });
            }
            continue;
        };

        let (metrics, entry_violations, entry_reviews) =
            verify_fidelity_entry(entry, record, &contract.envelopes);
        violations += entry_violations;
        review_required += entry_reviews;
        checks.push(FidelityCheck {
            id: entry.id.clone(),
            label: entry.label.clone(),
            outcome: FidelityOutcome::Measured(metrics),
        });
    }

    (checks, violations, review_required)
}

fn verify_fidelity_entry(
    entry: &FidelityEntry,
    record: &FidelityRecord,
    envelopes: &Envelopes,
) -> (Vec<MetricCheck>, u32, u32) {
    let mut violations = 0u32;
    let mut review_required = 0u32;
    let mut metrics = Vec::new();
    let mut namcore_ok = true;

    // ESR against the NAMCore reference.
    let esr_baseline = entry.esr_namcore;
    if esr_baseline.is_finite() {
        match parse_metric_non_negative(&record.esr, "ESR") {
            Err(reason) => {
                violations += 1;
                namcore_ok = false;
                metrics.push(MetricCheck {
                    metric: Metric::EsrNamcore,
                    outcome: MetricOutcome::Malformed(reason),
                });
            }
            Ok(current) => {
                let outcome = evaluate_esr(current, esr_baseline, &envelopes.esr_namcore);
                if !matches!(outcome, MetricOutcome::Ok) {
                    violations += 1;
                    namcore_ok = false;
                }
                metrics.push(MetricCheck {
                    metric: Metric::EsrNamcore,
                    outcome,
                });
            }
        }
    }

    // ESR against the f64 oracle + oracle-divergence review.
    if let Some(f64_baseline) = entry.esr_f64.filter(|v| v.is_finite()) {
        match record.esr_f64.as_raw() {
            None => {
                violations += 1;
                metrics.push(MetricCheck {
                    metric: Metric::EsrF64,
                    outcome: MetricOutcome::Missing,
                });
            }
            Some(raw) => match parse_non_negative_metric(raw, "ESR") {
                Err(reason) => {
                    // Fail-closed: non-finite, unparseable, or negative ESR must never pass.
                    violations += 1;
                    metrics.push(MetricCheck {
                        metric: Metric::EsrF64,
                        outcome: MetricOutcome::Malformed(reason),
                    });
                }
                Ok(current) => {
                    let outcome = evaluate_esr(current, f64_baseline, &envelopes.esr_namcore);
                    if matches!(outcome, MetricOutcome::Ok) {
                        if !namcore_ok {
                            review_required += 1;
                        }
                    } else {
                        violations += 1;
                        if namcore_ok {
                            review_required += 1;
                        }
                    }
                    metrics.push(MetricCheck {
                        metric: Metric::EsrF64,
                        outcome,
                    });
                    // Directional divergence (bash :2363-2379): both
                    // baselines strictly positive and both currents
                    // finite; opposite 0.85/1.15 moves need review.
                    if esr_baseline > 0.0
                        && let Some(cur_n_raw) = record.esr.as_finite()
                        && let Ok(cur_n) = parse_non_negative_metric(cur_n_raw, "ESR")
                    {
                        let rn = cur_n / esr_baseline;
                        let rf = current / f64_baseline;
                        if (rn < 0.85 && rf > 1.15) || (rn > 1.15 && rf < 0.85) {
                            review_required += 1;
                        }
                    }
                }
            },
        }
    }

    // SNR (exact floor: baseline − 6.0 dB).
    //
    // A JSON `null` SNR is **not** a violation: the canonical sink
    // (`tests/common/validation.rs::json_snr_db`) emits `null` for
    // the positive non-finite SNR — bit-identical perfect parity
    // (`+∞` dB), which is above any floor (P0.T3). An *absent* or
    // empty `snr_db` (the `N/A` state) still fails closed, and the
    // non-finite string sentinels (`"-inf"`, `"nan"`) stay
    // malformed — the sink never writes them for a positive SNR, so
    // their presence signals a foreign or corrupt writer.
    if let Some(snr_baseline) = entry.snr_db.filter(|v| v.is_finite()) {
        let outcome = check_snr(snr_baseline, record, envelopes.snr_db_drop);
        if !matches!(outcome, MetricOutcome::Ok) {
            violations += 1;
        }
        metrics.push(MetricCheck {
            metric: Metric::SnrDb,
            outcome,
        });
    }

    // MR-STFT (exact ceiling: baseline × 10.0).
    if entry.mrstft.is_finite() {
        let outcome = match parse_metric_non_negative(&record.mrstft, "MR-STFT") {
            Err(reason) => {
                violations += 1;
                MetricOutcome::Malformed(reason)
            }
            Ok(current) => {
                let limit = entry.mrstft * envelopes.mrstft_mult;
                if current > limit {
                    violations += 1;
                    MetricOutcome::Envelope {
                        current,
                        limit,
                        baseline: entry.mrstft,
                    }
                } else {
                    MetricOutcome::Ok
                }
            }
        };
        metrics.push(MetricCheck {
            metric: Metric::Mrstft,
            outcome,
        });
    }

    (metrics, violations, review_required)
}

fn check_snr(snr_baseline: f64, record: &FidelityRecord, snr_db_drop: f64) -> MetricOutcome {
    match &record.snr_db {
        MetricValue::Null => {
            // A null SNR represents positive non-finite SNR — bit-identical
            // perfect parity (`+∞` dB), which is above any floor (P0.T3).
            // However, SNR = +∞ is mathematically consistent only if ESR == 0.
            // If ESR is present and strictly positive, `null` SNR is inconsistent (Malformed).
            let esr_is_positive = match &record.esr {
                MetricValue::Raw(raw) if is_finite_num(raw) => parse_finite(raw) > 0.0,
                _ => false,
            };
            if esr_is_positive {
                MetricOutcome::Malformed(MalformedReason::Inconsistent(
                    "esr > 0 with snr == null".to_string(),
                ))
            } else {
                MetricOutcome::Ok
            }
        }
        MetricValue::Na => MetricOutcome::Malformed(MalformedReason::Missing),
        MetricValue::Raw(raw) if !is_finite_num(raw) => {
            MetricOutcome::Malformed(MalformedReason::NonFinite(raw.clone()))
        }
        MetricValue::Raw(raw) => {
            let current = parse_finite(raw);
            if !current.is_finite() {
                MetricOutcome::Malformed(MalformedReason::NonFinite(raw.clone()))
            } else {
                let limit = snr_baseline - snr_db_drop;
                if current < limit {
                    MetricOutcome::Envelope {
                        current,
                        limit,
                        baseline: snr_baseline,
                    }
                } else {
                    MetricOutcome::Ok
                }
            }
        }
    }
}

fn parse_metric_non_negative(mv: &MetricValue, metric_label: &str) -> Result<f64, MalformedReason> {
    match mv {
        MetricValue::Na | MetricValue::Null => Err(MalformedReason::Missing),
        MetricValue::Raw(raw) if !is_finite_num(raw) => {
            Err(MalformedReason::NonFinite(raw.clone()))
        }
        MetricValue::Raw(raw) => parse_non_negative_metric(raw, metric_label),
    }
}

fn evaluate_esr(current: f64, baseline: f64, env: &EsrNamcoreEnvelope) -> MetricOutcome {
    let (noise_limit, safety_limit) = esr_limits(baseline, env);
    if current > safety_limit {
        MetricOutcome::SafetyCeiling {
            current,
            limit: safety_limit,
            baseline,
        }
    } else if current > noise_limit {
        MetricOutcome::NoiseEnvelope {
            current,
            limit: noise_limit,
            baseline,
        }
    } else {
        MetricOutcome::Ok
    }
}

/// ESR envelope limits of one oracle — bash `:2241-2250` semantics: the
/// limits are rounded with `printf "%.2e"` BEFORE the comparison, so the
/// rounded values are the effective gates.
fn esr_limits(baseline: f64, env: &EsrNamcoreEnvelope) -> (f64, f64) {
    let noise = (baseline * env.noise_mult).max(baseline + env.noise_floor_abs);
    let safety = (baseline * env.safety_mult).max(env.safety_floor_abs);
    (round_printf_2e(noise), round_printf_2e(safety))
}

/// Replicates `printf "%.2e"` rounding: mantissa rounded to 2 digits after
/// the decimal point, then re-parsed — the same string round trip the bash
/// performs (`awk 'BEGIN { printf "%.2e", lim }'` fed back into the
/// comparison).
fn round_printf_2e(v: f64) -> f64 {
    if v == 0.0 || !v.is_finite() {
        return v;
    }
    format!("{v:.2e}").parse::<f64>().unwrap_or(v)
}

/// Parses a raw metric that passed the `is_finite_num` syntactic gate.
///
/// Values like `"1e400"` yield `inf` — callers must still validate finitude.
fn parse_finite(raw: &str) -> f64 {
    raw.parse::<f64>()
        .expect("is_finite_num accepted a non-parseable literal")
}

/// Parses and validates a non-negative finite metric (`ESR`, `MR-STFT`).
fn parse_non_negative_metric(raw: &str, metric_label: &str) -> Result<f64, MalformedReason> {
    let Ok(v) = raw.parse::<f64>() else {
        return Err(MalformedReason::NonFinite(raw.to_string()));
    };
    if !v.is_finite() {
        return Err(MalformedReason::NonFinite(raw.to_string()));
    }
    if v < 0.0 {
        return Err(MalformedReason::Inconsistent(format!(
            "negative {metric_label}: {raw}"
        )));
    }
    Ok(v)
}
