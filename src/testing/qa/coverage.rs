// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Fábio Henrique de Lima Silva (fhl.bsb@gmail.com) All rights reserved.

//! Baseline coverage cross-check — literal port of
//! `executed_bench_ids` / `missing_baseline_coverage`
//! (o script de performance legado (removido)).
//!
//! The Rust only classifies the Criterion log: every `Benchmarking <id>:`
//! line yields the id up to the first `:` (the same mental
//! `sed -n 's/^Benchmarking \([^:]*\):.*/\1/p'`), and coverage means that
//! each executed id has a persisted `…/<id>/<baseline>/` series directory
//! under the criterion root. Coverage is a **presence** check only — the
//! regression signal itself lives in [`crate::testing::qa::verdict`], which
//! reads Criterion's persisted `change/estimates.json` (B2 / R-3).
//!
//! Fail-closed: a log with no parseable id makes the cross-check
//! blind, so `missing_baseline_coverage` returns
//! [`crate::testing::qa::coverage::BaselineCoverageGap`] — nothing passes
//! unverified. Word splitting mirrors the bash `for id in $ids`
//! (empty/whitespace-only captures are dropped), and an absent/unreadable
//! log maps to empty text, i.e. the same blind gate.
//!
//! Documented divergence: `sort -u` collates with the active locale (leading
//! whitespace is ignorable), while the port sorts by raw bytes — the orders
//! coincide for every realistic Criterion id (no leading whitespace), and
//! the Rust order is deterministic regardless of the host locale.

use std::path::{Path, PathBuf};

/// Fail-closed marker (F-24): the log carried no parseable
/// `Benchmarking <id>:` line, so the coverage cross-check is blind.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BaselineCoverageGap;

/// Failure to resolve the expected benchmark ids for a suite.
#[non_exhaustive]
#[derive(Debug, thiserror::Error)]
pub enum ExpectedBenchIdsError {
    /// The benchmark manifest could not be read.
    #[error("failed to read benchmark manifest at {}: {source}", .path.display())]
    ManifestUnreadable {
        /// Manifest path that failed to read.
        path: PathBuf,
        /// Underlying filesystem error.
        #[source]
        source: std::io::Error,
    },
    /// A non-canonical suite was requested without a manifest.
    #[error(
        "alternative suite '{suite}' requires a declared benchmark manifest (--manifest <path>)"
    )]
    ManifestRequired {
        /// The suite that requires a manifest.
        suite: String,
    },
}

/// Extracts the benchmark ids executed by a Criterion log — the same mental
/// `sed -n 's/^Benchmarking \([^:]*\):.*/\1/p'` of `executed_bench_ids`:
/// every line starting with `Benchmarking ` contributes the id up to the
/// **first** `:` (a line without a colon does not match), ids are
/// deduplicated and lexicographically sorted (`sort -u`).
///
/// The captures are returned raw, exactly like the sed output: the caller
/// applies the bash word-splitting semantics when iterating
/// ([`missing_baseline_coverage`] does).
pub fn executed_bench_ids(log_text: &str) -> Vec<String> {
    let mut ids: Vec<String> = log_text
        .lines()
        .filter_map(|line| line.strip_prefix("Benchmarking "))
        .filter_map(|rest| rest.split_once(':').map(|(id, _)| id.to_string()))
        .collect();
    ids.sort();
    ids.dedup();
    ids
}

/// `true` when `id` survives bash word splitting (`for id in $ids`):
/// empty and whitespace-only captures are dropped.
fn is_word(id: &str) -> bool {
    !id.trim().is_empty()
}

/// Cross-checks baseline coverage of an executed Criterion log (F-24).
///
/// Literal port of `missing_baseline_coverage`
/// (o script de performance legado (removido)):
/// - no parseable id ⇒ [`Err(BaselineCoverageGap)`](BaselineCoverageGap)
///   (the bash `[ -z "$ids" ]` blind gate — an absent/unparseable log fails
///   closed);
/// - otherwise ⇒ `Ok(missing)` with the ids that have **no**
///   `<criterion_root>/<id>/<baseline_name>/` directory, in
///   [`executed_bench_ids`] order (`Ok(empty)` = full coverage).
pub fn missing_baseline_coverage(
    log_text: &str,
    criterion_root: &Path,
    baseline_name: &str,
) -> Result<Vec<String>, BaselineCoverageGap> {
    let ids = executed_bench_ids(log_text);
    let words: Vec<&str> = ids
        .iter()
        .map(String::as_str)
        .filter(|id| is_word(id))
        .collect();
    if words.is_empty() {
        return Err(BaselineCoverageGap);
    }
    Ok(words
        .into_iter()
        .filter(|id| !criterion_root.join(id).join(baseline_name).is_dir())
        .map(str::to_string)
        .collect())
}

/// Canonical benchmark ids defined in `RT_BENCH_TABLE` for `regression_gate`.
pub fn canonical_regression_bench_ids() -> Vec<String> {
    let mut ids: Vec<String> = crate::testing::qa::ids::RT_BENCH_TABLE
        .iter()
        .map(|e| e.bench_label.to_string())
        .collect();
    ids.sort();
    ids.dedup();
    ids
}

/// Reads expected benchmark ids from a manifest file.
/// Non-empty, non-comment lines (ignoring `#`) are trimmed and collected.
///
/// An entry may be an exact Criterion id (`RT_A2_Max_CH4`) or a trailing-`*`
/// **prefix pattern** (`SUITE_WorstCase/*`): the wildcard form lets a downstream
/// suite declare whole Criterion groups without enumerating every parametric id
/// ([`expected_id_matches`] implements the match). Both forms sort/dedup
/// unchanged.
pub fn read_manifest_bench_ids(manifest_path: &Path) -> Result<Vec<String>, std::io::Error> {
    let content = std::fs::read_to_string(manifest_path)?;
    let mut ids: Vec<String> = content
        .lines()
        .map(|l| l.trim())
        .filter(|l| !l.is_empty() && !l.starts_with('#'))
        .map(String::from)
        .collect();
    ids.sort();
    ids.dedup();
    Ok(ids)
}

/// `true` when an expected manifest entry is satisfied by the executed id set.
///
/// An entry whose form is `<prefix>*` (trailing asterisk) matches when **any**
/// executed id starts with `<prefix>`; every other entry is an exact id match.
/// This is the single matcher shared by coverage
/// ([`missing_expected_benchmarks`]) and the machine verdict
/// ([`crate::testing::qa::verdict::regression_verdict_with_expected`]), so a
/// downstream group pattern can never mean two different things.
pub fn expected_id_matches(expected: &str, executed: &[String]) -> bool {
    if let Some(prefix) = expected.strip_suffix('*') {
        executed.iter().any(|id| id.starts_with(prefix))
    } else {
        executed.iter().any(|id| id == expected)
    }
}

/// Resolves expected benchmark ids for a given suite:
/// - If `suite == "regression_gate"`: uses canonical `RT_BENCH_TABLE` ids.
/// - If `suite != "regression_gate"`: requires a manifest file path.
pub fn expected_bench_ids_for_suite(
    suite: &str,
    manifest_path: Option<&Path>,
) -> Result<Vec<String>, ExpectedBenchIdsError> {
    if suite == "regression_gate" {
        Ok(canonical_regression_bench_ids())
    } else if let Some(path) = manifest_path {
        read_manifest_bench_ids(path).map_err(|source| ExpectedBenchIdsError::ManifestUnreadable {
            path: path.to_path_buf(),
            source,
        })
    } else {
        Err(ExpectedBenchIdsError::ManifestRequired {
            suite: suite.to_string(),
        })
    }
}

/// Checks that all expected benchmark ids were executed in `log_text`.
///
/// Returns `Ok(missing)` where `missing` contains any expected benchmark entry
/// not satisfied by the parsed `executed_bench_ids(log_text)` — exact entries
/// must appear verbatim, trailing-`*` entries must match some executed id's
/// prefix (see [`expected_id_matches`]).
/// Returns `Err(BaselineCoverageGap)` if the log is empty or carries no parseable benchmarks.
pub fn missing_expected_benchmarks(
    log_text: &str,
    expected_ids: &[String],
) -> Result<Vec<String>, BaselineCoverageGap> {
    let executed = executed_bench_ids(log_text);
    let words: Vec<&str> = executed
        .iter()
        .map(String::as_str)
        .filter(|id| is_word(id))
        .collect();
    if words.is_empty() {
        return Err(BaselineCoverageGap);
    }
    let missing: Vec<String> = expected_ids
        .iter()
        .filter(|expected| !expected_id_matches(expected, &executed))
        .cloned()
        .collect();
    Ok(missing)
}
