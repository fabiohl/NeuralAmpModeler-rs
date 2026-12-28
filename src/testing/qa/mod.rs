// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Fábio Henrique de Lima Silva (fhl.bsb@gmail.com) All rights reserved.

//! Typed quality-contract schema — the JSON-only authority of the QA gate.
//!
//! Defines the canonical machine-readable contract types that replace the
//! ASCII snapshot at `docs/quality-contract.txt` as the single source of
//! truth. Shell scripts never hand-serialize this schema: serde does.
//!
//! The types are consumed by contract transcription and by the `nam_quality`
//! engine. They are intentionally **not** re-exported from the crate root:
//! the public crate API stays free of QA-contract types.
//!
//! Available only with the `testing` feature (the whole `testing` module is
//! feature-gated at `lib.rs`).

use serde::{Deserialize, Serialize};

/// Schema version of the persisted quality contract.
///
/// Bump (and gate reads) whenever the persisted shape changes. The verify
/// engine is fail-closed on any other version.
pub const SCHEMA_VERSION: u32 = 1;

/// Root of the persisted quality contract (`docs/quality-contract_<hardware_class>.json`).
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct QualityContract {
    /// Schema version (see [`SCHEMA_VERSION`]).
    pub schema_version: u32,
    /// Free-form interpretation notes for the schema's unit conventions
    /// (e.g. the micro-batch `batch_factor` semantics). Documentation only —
    /// the verify engine never reads it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub schema_notes: Option<String>,
    /// ISO-8601 timestamp of the measured snapshot.
    pub generated_at: String,
    /// Machine/toolchain provenance of the measured snapshot.
    pub provenance: Provenance,
    /// Numeric acceptance envelopes applied by the verify engine.
    pub envelopes: Envelopes,
    /// Canonical fidelity entries (golden vectors + additional coverage).
    pub fidelity: Vec<FidelityEntry>,
    /// Real-time latency entries (Model Inference Core + DSP Infrastructure).
    pub performance: Vec<PerformanceEntry>,
    /// Trend-monitoring alerts for the long-suite health metrics (see
    /// [`MonitoringAlerts`]). Documentation only — the verify engine never
    /// reads it and it never blocks `--check`/`--save`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub monitoring_alerts: Option<MonitoringAlerts>,
}

impl QualityContract {
    /// Serializes the contract to pretty-printed JSON (UTF-8).
    ///
    /// The persisted artifact is always pretty-printed so diffs stay
    /// reviewable; compact form is only used in-memory.
    pub fn to_json_pretty(&self) -> Result<String, serde_json::Error> {
        serde_json::to_string_pretty(self)
    }

    /// Parses a persisted contract, fail-closed on unsupported schema versions.
    pub fn from_json_str(input: &str) -> Result<Self, QualityContractError> {
        let contract: QualityContract = serde_json::from_str(input)?;
        if contract.schema_version != SCHEMA_VERSION {
            return Err(QualityContractError::UnsupportedSchemaVersion {
                actual: contract.schema_version,
                expected: SCHEMA_VERSION,
            });
        }
        Ok(contract)
    }

    /// Initializes a blank contract skeleton from [`ids::CANONICAL_FIDELITY_SPECS`]
    /// and [`ids::RT_BENCH_TABLE`] for bootstrapping a new platform contract.
    pub fn new_template() -> Self {
        let fidelity = ids::CANONICAL_FIDELITY_SPECS
            .iter()
            .map(FidelityEntry::from_canonical_spec)
            .collect();

        let performance = ids::RT_BENCH_TABLE
            .iter()
            .map(|entry| PerformanceEntry::from_bench_entry(entry, 0.0))
            .collect();

        Self {
            schema_version: SCHEMA_VERSION,
            schema_notes: Some(
                "Benchmarks with `batch_factor > 1` are stored as per-block median latencies in microseconds (`unit = per_block_us`); raw Criterion medians are divided once by `batch_factor` during ingest."
                    .to_string(),
            ),
            generated_at: String::new(),
            provenance: Provenance {
                git_commit: String::new(),
                git_dirty: false,
                run_id: String::new(),
                effective_isa: String::new(),
                cpu_model: String::new(),
                rustc: String::new(),
                cargo_profile: "release".to_string(),
                hardware_class: None,
                engine_backend: None,
                avx512_feature_active: None,
            },
            envelopes: Envelopes::policy_v1(),
            fidelity,
            performance,
            monitoring_alerts: Some(MonitoringAlerts {
                notes: "Trend-monitoring only — never a blocking gate. Alert when the next long-suite run exceeds alert_above.".to_string(),
                worst_esr_parity: MonitoringAlertF64 {
                    measured: 0.0,
                    threshold: 1e-10,
                    alert_above: 3e-11,
                },
                rt_p99_9_under_contention_us: MonitoringAlertUs {
                    measured_us: None,
                    threshold_us: 1330,
                    alert_above_us: 200,
                },
            }),
        }
    }
}

/// Machine/toolchain provenance of the measured snapshot.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Provenance {
    /// Git commit the snapshot was measured on (full or abbreviated).
    pub git_commit: String,
    /// Whether the tree was dirty at measurement time.
    pub git_dirty: bool,
    /// Dashboard run id of the measurement.
    pub run_id: String,
    /// Canonical ISA string, e.g. `x86-64-v3 (AVX2/FMA/F16C/BMI)`.
    pub effective_isa: String,
    /// CPU model name as reported by the host.
    pub cpu_model: String,
    /// `rustc --version` output of the toolchain used.
    pub rustc: String,
    /// Cargo profile used for the measurement (e.g. `release`).
    pub cargo_profile: String,
    /// Hardware class for baseline comparability (`HardwareClass`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hardware_class: Option<String>,
    /// Active SIMD math backend reported by `SIMD_MATH.name` (e.g. `AVX2`, `NEON (AVX2-compatible layer)`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub engine_backend: Option<String>,
    /// Whether the opt-in `avx512` Cargo feature was active at build time.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub avx512_feature_active: Option<bool>,
}

/// Numeric acceptance envelopes applied by the verify engine.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Envelopes {
    /// ESR envelope against the NAMCore (f32 SIMD) reference.
    pub esr_namcore: EsrNamcoreEnvelope,
    /// Maximum allowed SNR drop in dB (new < contract − 6.0 fails).
    pub snr_db_drop: f64,
    /// MR-STFT multiplier (new > contract × 10.0 fails).
    pub mrstft_mult: f64,
    /// Latency multiplier (new > max(contract × 1.10, contract + 0.05 µs) fails).
    pub latency_mult: f64,
    /// Absolute latency floor in microseconds.
    pub latency_floor_us: f64,
}

impl Envelopes {
    /// Canonical v1 policy — the measured envelope numbers of `verify_contract`
    /// (`utils/quality-dashboard.sh:2241-2250`), **not** the stale 10×/100×
    /// header comments (`:2036-2041`) that never were the gate.
    ///
    /// Measured policy: PERF-009
    ///
    /// Applied formulas (identical for the NAMCore and the f64 oracle):
    /// - ESR noise: `max(baseline × noise_mult, baseline + noise_floor_abs)`
    /// - ESR safety: `max(baseline × safety_mult, safety_floor_abs)`
    /// - SNR: fails when `new < baseline − snr_db_drop` dB
    /// - MR-STFT: fails when `new > baseline × mrstft_mult`
    /// - Latency: fails when `new > max(baseline × latency_mult, baseline + latency_floor_us)` µs
    pub fn policy_v1() -> Self {
        Self {
            esr_namcore: EsrNamcoreEnvelope {
                noise_mult: 3.0,
                noise_floor_abs: 5e-14,
                safety_mult: 10.0,
                safety_floor_abs: 1e-12,
            },
            snr_db_drop: 6.0,
            mrstft_mult: 10.0,
            latency_mult: 1.10,
            latency_floor_us: 0.05,
        }
    }
}

/// ESR envelope against the NAMCore reference (measured policy, PERF-009).
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EsrNamcoreEnvelope {
    /// Baseline multiplier over the contract value.
    pub noise_mult: f64,
    /// Absolute floor added to the baseline envelope.
    pub noise_floor_abs: f64,
    /// Safety multiplier over the baseline envelope.
    pub safety_mult: f64,
    /// Absolute floor of the safety envelope.
    pub safety_floor_abs: f64,
}

/// One fidelity entry (golden vector or additional coverage).
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FidelityEntry {
    /// Stable machine-readable id, e.g. `bosswn-standard@48000:live`.
    ///
    /// The verify engine matches by `id`, never by label prefix.
    pub id: String,
    /// Human-readable label (international English).
    pub label: String,
    /// ESR against the NAMCore reference.
    pub esr_namcore: f64,
    /// ESR against the ideal f64 oracle (`null` when not measured).
    pub esr_f64: Option<f64>,
    /// SNR in dB (`null` when not measured).
    pub snr_db: Option<f64>,
    /// MR-STFT metric value.
    pub mrstft: f64,
    /// Advisory entry: absence does not fail the gate.
    #[serde(default)]
    pub optional: bool,
}

impl FidelityEntry {
    /// Initializes an unmeasured [`FidelityEntry`] from a canonical spec.
    pub fn from_canonical_spec(spec: &ids::CanonicalFidelitySpec) -> Self {
        Self {
            id: spec.id.to_string(),
            label: spec.label.to_string(),
            esr_namcore: 0.0,
            esr_f64: if spec.expects_f64_oracle {
                Some(0.0)
            } else {
                None
            },
            snr_db: None,
            mrstft: 0.0,
            optional: spec.optional,
        }
    }
}

/// Trend-monitoring alerts for the long-suite (`tests-long.sh`) health metrics.
///
/// These values record the **worst observed** numbers of the most recent
/// long-suite run next to their hard contract budget and the softer alert
/// point where the next run deserves human attention. They are purely for
/// trend monitoring between contract regenerations — the verify engine never
/// reads this section and it never blocks CI (`--check`/`--save`); the
/// binding gates remain the fidelity/performance envelopes above.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MonitoringAlerts {
    /// What this section is (and is not): trend-monitoring aids, not
    /// blocking gates (JSON cannot carry comments, so the caveat lives here).
    pub notes: String,
    /// Worst ESR parity of the last long-suite run vs. the NAMCore threshold
    /// and the human-alert point.
    pub worst_esr_parity: MonitoringAlertF64,
    /// Worst RT P99.9 under CPU contention (µs) vs. the RT deadline budget
    /// and the human-alert point.
    pub rt_p99_9_under_contention_us: MonitoringAlertUs,
}

/// Floating-point trend alert (ESR family).
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct MonitoringAlertF64 {
    /// Worst measured value of the reference run.
    pub measured: f64,
    /// Hard threshold of the underlying quality gate.
    pub threshold: f64,
    /// Alert when the next measurement exceeds this value.
    pub alert_above: f64,
}

/// Integer trend alert in microseconds (RT latency family).
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct MonitoringAlertUs {
    /// Worst measured value of the reference run, in µs (`None` when not measured).
    #[serde(default)]
    pub measured_us: Option<u64>,
    /// Hard deadline budget, in µs.
    pub threshold_us: u64,
    /// Alert when the next measurement exceeds this value, in µs.
    pub alert_above_us: u64,
}

/// One real-time latency entry (Model Inference Core or DSP Infrastructure).
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PerformanceEntry {
    /// Stable machine-readable id, e.g. `RT_WaveNet_Std_CH16`.
    pub id: String,
    /// Human-readable label (international English).
    pub label: String,
    /// Median block latency in microseconds.
    pub median_latency_us: f64,
    /// Blocks processed per Criterion sample when the bench batches sub-µs
    /// work (`None` for per-block benches). The canonical value lives in
    /// `benches/constants.rs::DSP_MICRO_BATCH` (exported to
    /// `target/bench_constants.env` for `utils/quality-dashboard.sh`); the
    /// dashboard divides the measured median by this factor before comparing
    /// to `median_latency_us`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub batch_factor: Option<u64>,
    /// Reporting unit of `median_latency_us` (e.g. `per_block_us`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub unit: Option<String>,
}

impl PerformanceEntry {
    /// Builds a [`PerformanceEntry`] from an [`ids::RtBenchEntry`] and measured latency (µs).
    pub fn from_bench_entry(entry: &ids::RtBenchEntry, median_latency_us: f64) -> Self {
        Self {
            id: entry.contract_id.to_string(),
            label: entry.display_label().to_string(),
            median_latency_us,
            batch_factor: entry
                .is_micro_batch()
                .then_some(criterion::DEFAULT_DSP_MICRO_BATCH),
            unit: entry.is_micro_batch().then(|| "per_block_us".to_string()),
        }
    }
}

/// Typed error for parsing/persisting a quality contract.
#[derive(Debug, thiserror::Error)]
pub enum QualityContractError {
    /// The payload is not valid JSON or violates the schema.
    #[error("invalid quality contract JSON: {0}")]
    Json(#[from] serde_json::Error),
    /// The payload declares a schema version this crate cannot interpret.
    #[error("unsupported quality contract schema version {actual}, expected {expected}")]
    UnsupportedSchemaVersion {
        /// Version found in the payload.
        actual: u32,
        /// Version this crate understands.
        expected: u32,
    },
}

/// JSONL fidelity metrics ingest (F-27) — `FidelityRecord` + canonical parser.
pub mod metrics;

/// Performance-baseline persistence — replace-copy of top-level
/// Criterion series with nested sanitize (scenario 4 semantics).
pub mod baseline_store;

/// Single performance-status classifier (F-08) — `PASS` / `NOT_VERIFIED` /
/// `FAIL` semantics shared by the dashboard and the perf-gate.
pub mod classify;

/// Baseline coverage cross-check (F-24) — `executed_bench_ids` /
/// `missing_baseline_coverage` ported from the perf-gate bash.
pub mod coverage;

/// Machine regression verdict over Criterion's persisted comparison JSON
/// (R-3 / B2) — the replacement for the perf-gate bash text-marker grep.
pub mod verdict;

/// Single environment probe (R-09) — canonical ISA string + cpuinfo /
/// toolchain / governor / git state for receipts and fingerprints.
pub mod env;

/// Performance-baseline environment fingerprint — serde JSON
/// persisted under `.performance-baselines/` plus the field-by-field
/// `MISSING_BASELINE` / `INCOMPARABLE_ENVIRONMENT` comparison.
pub mod fingerprint;

/// Label↔canonical-entity alias tables (old-report labels, catalog
/// label↔fixture projection, explicit `RT_*` bench table).
pub mod ids;

/// Canonical QA phase-identifier constants shared by renderer, verify docs
/// and the dashboard receipt emitter (maintains distinct self-consistency vs. cross-ISA phase records).
pub mod phases;

/// Contract verify engine — literal port of the bash `verify_contract`.
pub mod verify;

/// Bounded subprocess execution for dashboard phases (time-out kills the tree).
pub mod command;

/// Human-facing dashboard renderer — pure `QualityReport → String`
/// (ANSI/plain), consumed by `nam_quality render` and the dashboard wrapper.
pub mod render;

/// Criterion `estimates.json` parser (extracts median point estimate).
pub mod criterion;

/// Deterministic benchmark CPU core resolution (§2.4).
pub mod pick_core;

/// Mandatory cross-ISA parity matrix contract and fail-closed JSONL reconciler.
pub mod simd_parity;

/// Cross-ISA parity receipt reconciliation: reconcile the dashboard's
/// `isa_parity_cross_isa` `SKIP_CAPABILITY` phase against the remote gate
/// receipt so the human verdict never contradicts the JSONL.
pub mod cross_isa_reconcile;
