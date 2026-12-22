// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Fábio Henrique de Lima Silva (fhl.bsb@gmail.com) All rights reserved.

//! Test skip reporting utility.
//!
//! Centralizes logging of skipped test capabilities or missing fixtures into
//! `target/logs/skips-<NAM_RUN_ID>.jsonl` when the harness exports a run id
//! (falling back to `target/logs/skips.jsonl` for isolated runs), for aggregation
//! into GAP status in CI and quick test runner, and stderr
//! (`[STATUS] SKIP_CAPABILITY ...`).
//!
//! Panics when `NAM_REQUIRE_CPP_ORACLE=1` and the skip is related to the C++ oracle / render tool.

use std::fs::OpenOptions;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Mutex;

static SKIP_LOG_LOCK: Mutex<()> = Mutex::new(());

/// Structured record persisted to `skips-<NAM_RUN_ID>.jsonl` (or `skips.jsonl`).
#[non_exhaustive]
#[derive(serde::Serialize, serde::Deserialize, Debug, Clone, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct SkipRecord {
    /// Run identifier exported by the test harness (`NAM_RUN_ID`), when present.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub run_id: Option<String>,
    /// Process ID that emitted the skip record.
    pub pid: u32,
    /// Name or identifier of the skipped test.
    pub test: String,
    /// Machine-readable skip reason.
    pub reason: String,
    /// Whether the skip belongs to a documented optional fixture family.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub optional: bool,
}

/// Resolves the canonical skip log path inside `log_dir` for `run_id`.
#[must_use]
pub fn skip_log_path(log_dir: &Path, run_id: Option<&str>) -> PathBuf {
    match run_id.map(str::trim).filter(|id| !id.is_empty()) {
        Some(id) => log_dir.join(format!("skips-{id}.jsonl")),
        None => log_dir.join("skips.jsonl"),
    }
}

/// Classifies a skip reason as an optional, non-distributable fixture.
///
/// Only the documented optional families are non-blocking under `--strict`;
/// a missing distributable fixture keeps reporting a blocking capability gap.
fn is_optional_reason(reason: &str) -> bool {
    matches!(reason, "models_nondist_absent" | "models_nondist_empty")
        || reason.starts_with("community_model_absent:")
        || reason.starts_with("optional_external_golden_absent:")
}

/// Appends a skip record to the per-run skip log and emits standard diagnostic output.
///
/// If `NAM_REQUIRE_CPP_ORACLE=1` and the test/reason involves the C++ oracle or render tool,
/// this immediately panics to fail closed.
pub fn report_skip(test: &str, reason: &str) {
    let is_oracle = reason.contains("render")
        || reason.contains("oracle")
        || reason.contains("namcore")
        || test.contains("cpp_parity")
        || test.contains("sequential_cpp");

    let require_cpp_oracle = std::env::var("NAM_REQUIRE_CPP_ORACLE").is_ok_and(|v| {
        let v = v.trim();
        v == "1" || v.eq_ignore_ascii_case("true")
    });
    if is_oracle && require_cpp_oracle {
        panic!("NAM_REQUIRE_CPP_ORACLE=1 — aborting test: {test} ({reason})");
    }

    let optional = is_optional_reason(reason);
    let marker = if optional {
        "SKIP_OPTIONAL"
    } else {
        "SKIP_CAPABILITY"
    };
    eprintln!("[STATUS] {marker} reason=\"{reason}\" ({test})");

    let _guard = SKIP_LOG_LOCK.lock().unwrap_or_else(|e| e.into_inner());

    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let log_dir = manifest_dir.join("target/logs");
    let _ = std::fs::create_dir_all(&log_dir);

    let run_id = std::env::var("NAM_RUN_ID").ok();
    let run_id_trimmed = run_id.as_deref().map(str::trim).filter(|id| !id.is_empty());
    let log_path = skip_log_path(&log_dir, run_id_trimmed);
    let pid = std::process::id();
    let record = SkipRecord {
        run_id: run_id_trimmed.map(str::to_owned),
        pid,
        test: test.to_owned(),
        reason: reason.to_owned(),
        optional,
    };

    match OpenOptions::new().create(true).append(true).open(&log_path) {
        Ok(mut f) => {
            let line =
                serde_json::to_string(&record).expect("SkipRecord serialization must succeed");
            if let Err(e) = writeln!(f, "{line}") {
                panic!("Failed to write skip record to {}: {e}", log_path.display());
            }
        }
        Err(e) => {
            panic!("Failed to open skip log {}: {e}", log_path.display());
        }
    }
}

/// Resolves an explicit `NAM_CORE_RENDER_BIN` override string.
///
/// Returns `Some(Ok(path))` when set to an existing file, `Some(Err(msg))`
/// when set to a non-empty value that does not point at a file, and `None`
/// when unset or blank.
fn resolve_explicit_cpp_oracle(
    test_name: &str,
    explicit: Option<&str>,
) -> Option<Result<PathBuf, String>> {
    let trimmed = explicit?.trim();
    if trimmed.is_empty() {
        return None;
    }
    let p = PathBuf::from(trimmed);
    if p.is_file() {
        Some(Ok(p))
    } else {
        Some(Err(format!(
            "[{test_name}] NAM_CORE_RENDER_BIN override is not a file: {}",
            p.display()
        )))
    }
}

/// Resolves the `namcore_render` C++ oracle binary, or records a skip.
///
/// Checks `NAM_CORE_RENDER_BIN` first; when set to a non-empty path it is
/// authoritative and a missing file panics in every mode (no silent fallback).
/// When unset or blank, probes the standard build paths under
/// `CARGO_MANIFEST_DIR/build/namcore_render/`. When absent, calls
/// [`report_skip`], which panics if `NAM_REQUIRE_CPP_ORACLE=1`.
#[must_use]
pub fn require_or_skip_cpp_oracle(test_name: &str) -> Option<PathBuf> {
    let explicit = std::env::var("NAM_CORE_RENDER_BIN").ok();
    match resolve_explicit_cpp_oracle(test_name, explicit.as_deref()) {
        Some(Ok(p)) => return Some(p),
        Some(Err(msg)) => {
            eprintln!(
                "[STATUS] RENDER_OVERRIDE_INVALID reason=\"NAM_CORE_RENDER_BIN={} is not a file\"",
                explicit.as_deref().unwrap_or_default().trim()
            );
            panic!("{msg}");
        }
        None => {}
    }
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let candidates = [
        manifest_dir.join("build/namcore_render/tools/render"),
        manifest_dir.join("build/namcore_render/Release/render"),
        manifest_dir.join("build/namcore_render/Debug/render"),
        manifest_dir.join("build/namcore_render/render"),
    ];
    for c in candidates {
        if c.is_file() {
            return Some(c);
        }
    }
    report_skip(test_name, "namcore_render_not_found");
    None
}

#[cfg(test)]
mod tests {
    use super::resolve_explicit_cpp_oracle;

    #[test]
    fn explicit_cpp_oracle_override_is_authoritative() {
        assert!(resolve_explicit_cpp_oracle("t", None).is_none());
        assert!(resolve_explicit_cpp_oracle("t", Some("   ")).is_none());

        let missing = "/nonexistent/namcore_render_override_sentinel";
        let err = resolve_explicit_cpp_oracle("t", Some(missing))
            .expect("missing override must return Some(Err)")
            .expect_err("missing override must fail closed");
        assert!(err.contains("NAM_CORE_RENDER_BIN override is not a file"));
        assert!(err.contains(missing));

        let existing = std::env::current_exe().expect("current_exe exists");
        let existing_str = existing.to_str().expect("utf-8 test exe path");
        let ok = resolve_explicit_cpp_oracle("t", Some(existing_str))
            .expect("existing file must return Some(Ok)")
            .expect("existing file must succeed");
        assert_eq!(ok, existing);
    }
}
