// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Fábio Henrique de Lima Silva (fhl.bsb@gmail.com) All rights reserved.

//! Outcome and verdict types emitted by [`super::verify_contract`].

/// Fidelity domain verdict.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FidelityVerdict {
    /// All mandatory phases and metric envelopes passed.
    Ok,
    /// At least one fidelity violation (phases or metrics).
    Fail {
        /// Total fidelity violation count.
        violations: u32,
    },
    /// Provenance failed or was not run, so the fixtures behind the fidelity
    /// phases cannot be certified as green (or, on `Fail`, neither green nor red).
    NotVerified,
}

impl FidelityVerdict {
    /// Whether the fidelity domain passed.
    pub fn is_ok(&self) -> bool {
        matches!(self, Self::Ok)
    }
}

/// Provenance domain verdict.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ProvenanceVerdict {
    /// The freshness gate passed.
    Ok,
    /// The freshness gate failed: fixtures are stale or derived.
    Fail,
    /// No freshness evidence was recorded.
    NotRun,
}

impl ProvenanceVerdict {
    /// Whether provenance was certified.
    pub fn is_ok(&self) -> bool {
        matches!(self, Self::Ok)
    }
}

/// Performance domain verdict (PERF-006).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PerformanceVerdict {
    /// Latency contract certified (regression_gate `PASS` + envelopes ok).
    Ok,
    /// `regression_gate` not run or environment incomparable (`NOT_VERIFIED` /
    /// `NOT_RUN`): the latency contract cannot be certified. Never a fidelity concern.
    NotVerified,
    /// `regression_gate` failed or latency envelopes violated.
    Fail {
        /// Total performance violation count.
        violations: u32,
    },
}

impl PerformanceVerdict {
    /// Whether the performance domain passed.
    pub fn is_ok(&self) -> bool {
        matches!(self, Self::Ok)
    }

    /// Whether the performance domain is `NOT_VERIFIED`.
    pub fn is_not_verified(&self) -> bool {
        matches!(self, Self::NotVerified)
    }
}

/// Outcome of checking the current toolchain `rustc` version against a contract baseline.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RustcCompatibility {
    /// Contract omitted `rustc` or the current report matches verbatim.
    Match,
    /// Both report and contract name concrete `rustc` versions that differ (advisory drift).
    Drift {
        /// Version recorded in the contract baseline.
        contract: String,
        /// Version observed in the current run.
        report: String,
    },
    /// Contract specified a concrete `rustc` version, but the report missed or reported `unknown`.
    MissingReport,
}

/// Full verify result of one contract+report pair.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub struct VerifyOutcome {
    /// Fidelity domain verdict.
    pub fidelity: FidelityVerdict,
    /// Provenance domain verdict (freshness of the fixtures).
    pub provenance: ProvenanceVerdict,
    /// Performance domain verdict.
    pub performance: PerformanceVerdict,
    /// Non-blocking `rustc` version drift `(contract, report)` detected in performance provenance.
    pub rustc_drift: Option<(String, String)>,
    /// NAMCore vs f64 oracle divergences requiring human review.
    pub review_required: u32,
    /// Per-contract-entry fidelity checks (render material).
    pub fidelity_checks: Vec<FidelityCheck>,
    /// Per-contract-entry latency checks (render material).
    pub perf_checks: Vec<PerfCheck>,
}

impl VerifyOutcome {
    /// `0` only when provenance, fidelity, and performance all pass and no
    /// oracle review is pending — mirror of the bash `return 0/1` of
    /// `verify_contract`.
    pub fn exit_code(&self) -> i32 {
        if self.fidelity.is_ok()
            && self.provenance.is_ok()
            && self.performance.is_ok()
            && self.review_required == 0
        {
            0
        } else {
            1
        }
    }

    /// `0` when provenance and the fidelity domain pass and no oracle review
    /// is pending, ignoring whether performance was certified.
    pub fn fidelity_exit_code(&self) -> i32 {
        if self.fidelity.is_ok() && self.provenance.is_ok() && self.review_required == 0 {
            0
        } else {
            1
        }
    }
}

/// Fidelity check of one contract entry.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub struct FidelityCheck {
    /// Contract id of the entry (canonical match key).
    pub id: String,
    /// Contract label of the entry.
    pub label: String,
    /// Resolution outcome of the entry.
    pub outcome: FidelityOutcome,
}

/// Resolution outcome of one contract fidelity entry.
#[derive(Debug, Clone, PartialEq)]
pub enum FidelityOutcome {
    /// `optional: true` entry absent from the report — no violation.
    OptionalSkipped,
    /// Mandatory entry absent from the report — fail-closed violation.
    MissingLabel,
    /// Entry matched to a report record; per-metric results follow.
    Measured(Vec<MetricCheck>),
}

/// One metric check of a measured fidelity entry.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub struct MetricCheck {
    /// Which metric was checked.
    pub metric: Metric,
    /// Outcome of the check.
    pub outcome: MetricOutcome,
}

/// Fidelity metric identifiers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Metric {
    /// Linear ESR against the NAMCore reference.
    EsrNamcore,
    /// ESR against the ideal f64 oracle.
    EsrF64,
    /// SNR in dB.
    SnrDb,
    /// MR-STFT metric.
    Mrstft,
}

/// Outcome of one metric check.
#[derive(Debug, Clone, PartialEq)]
pub enum MetricOutcome {
    /// Within the envelope.
    Ok,
    /// ESR above the safety ceiling (fatal ceiling, PERF-009).
    SafetyCeiling {
        /// Measured value.
        current: f64,
        /// Effective (rounded) ceiling.
        limit: f64,
        /// Contract baseline.
        baseline: f64,
    },
    /// ESR above the noise envelope but below the safety ceiling.
    NoiseEnvelope {
        /// Measured value.
        current: f64,
        /// Effective (rounded) ceiling.
        limit: f64,
        /// Contract baseline.
        baseline: f64,
    },
    /// SNR below the floor / MR-STFT above the ceiling.
    Envelope {
        /// Measured value.
        current: f64,
        /// Exact envelope limit.
        limit: f64,
        /// Contract baseline.
        baseline: f64,
    },
    /// Metric malformed in the report (missing/empty or non-finite).
    Malformed(MalformedReason),
    /// f64 baseline present in the contract but not measured in the report.
    Missing,
}

/// Why a metric was malformed in the report.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MalformedReason {
    /// `null`/empty/missing field — the `N/A` state.
    Missing,
    /// Non-finite or unparseable literal, verbatim.
    NonFinite(String),
    /// Inconsistent metric values in the report (e.g. `null` / +∞ SNR when ESR > 0).
    Inconsistent(String),
}

/// Latency check of one contract performance entry.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub struct PerfCheck {
    /// Contract id of the entry.
    pub id: String,
    /// Contract label of the entry.
    pub label: String,
    /// Outcome of the check.
    pub result: PerfResult,
}

/// Outcome of one latency check.
#[derive(Debug, Clone, PartialEq)]
pub enum PerfResult {
    /// Within the latency envelope.
    Ok {
        /// Measured median latency in µs.
        median_us: f64,
    },
    /// Median latency above the exact envelope limit.
    Regressed {
        /// Measured median latency in µs.
        median_us: f64,
        /// Envelope limit in µs (`max(baseline × 1.10, baseline + 0.05)`).
        limit_us: f64,
        /// Contract baseline in µs.
        baseline_us: f64,
    },
    /// Contract entry matched to no report record.
    MissingLabel,
    /// Benchmark matched but carried no data (future sink).
    MissingLatency,
}
