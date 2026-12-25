// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Fábio Henrique de Lima Silva (fhl.bsb@gmail.com) All rights reserved.

//! Verify report types and fail-closed JSONL ingest parser.

use serde_json::Value;

use super::super::metrics::{FidelityRecord, fidelity_from_json};

/// One phase outcome of the report (bash receipt record shape, no `kind`).
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PhaseRecord {
    /// Phase id, e.g. `golden_vectors`.
    pub phase_id: String,
    /// Receipt status, e.g. `PASS`, `FAIL`, `NOT_VERIFIED`, `NOT_RUN`.
    pub status: String,
    /// Number of records actually observed by the phase (`0` when the receipt
    /// predates the F-07 records field — a phase with `expected_records > 0`
    /// observing zero records is a harness-integrity violation).
    pub observed_records: u64,
    /// Number of records the phase promised to observe (`0` = no promise).
    pub expected_records: u64,
    /// Optional reason string emitted by the phase receipt (e.g. skip reason).
    pub reason: Option<String>,
}

/// One latency measurement of the report.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub struct LatencyRecord {
    /// Bench/model label (matched against the contract label or id).
    pub label: String,
    /// Median block latency in microseconds (finite).
    pub median_latency_us: f64,
}

/// One build metadata provenance record from the verify report.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BuildMetadataRecord {
    /// Host compilation target triple.
    pub target_triple: String,
    /// Host effective instruction set architecture.
    pub effective_isa: String,
    /// Git revision commit hash.
    pub git_commit: String,
    /// Unique execution run identifier.
    pub run_id: String,
    /// Cargo profile used during execution.
    pub cargo_profile: String,
    /// Hardware class for baseline comparability (R-12, R-23, S6-T03).
    pub hardware_class: Option<String>,
    /// CPU model name reported by the host, when present.
    pub cpu_model: Option<String>,
    /// Whether the opt-in `avx512` Cargo feature was active at build time.
    pub avx512_feature_active: Option<bool>,
    /// Active SIMD engine backend reported by `SIMD_MATH.name`, when present.
    pub engine_backend: Option<String>,
    /// `rustc --version` output recorded by the report, when present.
    pub rustc_version: Option<String>,
}

/// Parsed verify report: phases + fidelity + latency streams.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub struct VerifyReport {
    /// Phase outcome records.
    pub phases: Vec<PhaseRecord>,
    /// Fidelity metric records.
    pub fidelity: Vec<FidelityRecord>,
    /// Latency measurement records.
    pub latency: Vec<LatencyRecord>,
    /// Build metadata record, if present in report.
    pub build_metadata: Option<BuildMetadataRecord>,
}

/// Typed error of the verify report ingest.
#[derive(Debug, thiserror::Error)]
pub enum VerifyError {
    /// A report line is not valid JSON.
    #[error("malformed report line {line}: {source}")]
    MalformedLine {
        /// 1-based line number in the report.
        line: usize,
        /// The underlying JSON parse error.
        source: serde_json::Error,
    },
    /// A phase record lacks string `phase_id`/`status`.
    #[error("phase record on line {line} must have string `phase_id` and `status`")]
    InvalidPhaseRecord {
        /// 1-based line number in the report.
        line: usize,
    },
    /// A latency record lacks string `label` or finite `median_latency_us`.
    #[error(
        "latency record on line {line} must have string `label` and finite numeric `median_latency_us`"
    )]
    InvalidLatencyRecord {
        /// 1-based line number in the report.
        line: usize,
    },
    /// The report file could not be read.
    #[error("cannot read verify report: {0}")]
    Io(#[from] std::io::Error),
    /// The cross-ISA receipt could not be reconciled due to an operational failure.
    #[error("cannot reconcile cross-ISA receipt: {0}")]
    Receipt(#[from] crate::testing::qa::simd_parity::SimdParityError),
}

/// Parses a verify report stream, fail-closed on malformed lines.
///
/// Routing: records with `phase_id` are phase records, records with
/// `median_latency_us` are latency records, records with kind `build_metadata`
/// are provenance records, everything else goes through the
/// fidelity canonicalization (kind filter + label drop).
pub fn parse_verify_report(input: &str) -> Result<VerifyReport, VerifyError> {
    let mut report = VerifyReport {
        phases: Vec::new(),
        fidelity: Vec::new(),
        latency: Vec::new(),
        build_metadata: None,
    };
    for (line_no, raw_line) in input.lines().enumerate() {
        let line = raw_line.trim();
        if line.is_empty() {
            continue;
        }
        let value: Value =
            serde_json::from_str(line).map_err(|source| VerifyError::MalformedLine {
                line: line_no + 1,
                source,
            })?;
        if value.get("phase_id").is_some() {
            report.phases.push(phase_from_json(&value, line_no + 1)?);
        } else if value.get("median_latency_us").is_some() {
            report.latency.push(latency_from_json(&value, line_no + 1)?);
        } else if value.get("kind").and_then(Value::as_str) == Some("build_metadata") {
            report.build_metadata = Some(build_metadata_from_json(&value));
        } else if let Some(record) = fidelity_from_json(&value) {
            report.fidelity.push(record);
        }
    }
    Ok(report)
}

/// Parses a verify report file, fail-closed on unreadable input.
pub fn parse_verify_report_file(
    path: impl AsRef<std::path::Path>,
) -> Result<VerifyReport, VerifyError> {
    let input = std::fs::read_to_string(path)?;
    parse_verify_report(&input)
}

/// Extracts the F-07 record counts from a phase record, defaulting to `0/0`
/// for reports that predate the records gate (no promise ⇒ no check).
///
/// Shared by the strict verify parser and the lenient render parser so the
/// gate and the report can never drift on these fields.
pub(crate) fn parse_record_counts(value: &Value) -> (u64, u64) {
    let observed_records = value
        .get("observed_records")
        .and_then(Value::as_u64)
        .unwrap_or(0);
    let expected_records = value
        .get("expected_records")
        .and_then(Value::as_u64)
        .unwrap_or(0);
    (observed_records, expected_records)
}

fn build_metadata_from_json(value: &Value) -> BuildMetadataRecord {
    let str_or_unknown = |field: &str| -> String {
        value
            .get(field)
            .and_then(Value::as_str)
            .unwrap_or("unknown")
            .to_string()
    };
    BuildMetadataRecord {
        target_triple: str_or_unknown("target_triple"),
        effective_isa: str_or_unknown("effective_isa"),
        git_commit: str_or_unknown("git_commit"),
        run_id: str_or_unknown("run_id"),
        cargo_profile: str_or_unknown("cargo_profile"),
        hardware_class: value
            .get("hardware_class")
            .and_then(Value::as_str)
            .map(|s| s.to_string()),
        cpu_model: value
            .get("cpu_model")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string),
        avx512_feature_active: value.get("avx512_feature_active").and_then(Value::as_bool),
        engine_backend: value
            .get("engine_backend")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string),
        rustc_version: value
            .get("rustc_version")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string),
    }
}

fn phase_from_json(value: &Value, line: usize) -> Result<PhaseRecord, VerifyError> {
    let phase_id = value
        .get("phase_id")
        .and_then(Value::as_str)
        .ok_or(VerifyError::InvalidPhaseRecord { line })?;
    let status = value
        .get("status")
        .and_then(Value::as_str)
        .ok_or(VerifyError::InvalidPhaseRecord { line })?;
    let (observed_records, expected_records) = parse_record_counts(value);
    let reason = value
        .get("reason")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string);
    Ok(PhaseRecord {
        phase_id: phase_id.to_string(),
        status: status.to_string(),
        observed_records,
        expected_records,
        reason,
    })
}

fn latency_from_json(value: &Value, line: usize) -> Result<LatencyRecord, VerifyError> {
    let label = value
        .get("label")
        .and_then(Value::as_str)
        .ok_or(VerifyError::InvalidLatencyRecord { line })?;
    let median_latency_us = value
        .get("median_latency_us")
        .and_then(Value::as_f64)
        .filter(|v| v.is_finite())
        .ok_or(VerifyError::InvalidLatencyRecord { line })?;
    Ok(LatencyRecord {
        label: label.to_string(),
        median_latency_us,
    })
}
