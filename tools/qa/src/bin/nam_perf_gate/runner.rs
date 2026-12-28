// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Fábio Henrique de Lima Silva (fhl.bsb@gmail.com) All rights reserved.

//! Benchmark prebuild, execution, and end-to-end regression gate runner (`run`).

use std::env;
use std::fs::{self, OpenOptions};
use std::io::{self, BufRead, BufReader, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio, exit};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use neural_amp_modeler_rs::testing::qa::baseline_store::{
    DEFAULT_BASELINE_NAME, persist_baseline, restore_baseline,
};
use neural_amp_modeler_rs::testing::qa::coverage::{
    BaselineCoverageGap, executed_bench_ids, expected_bench_ids_for_suite,
    missing_baseline_coverage, missing_expected_benchmarks,
};
use neural_amp_modeler_rs::testing::qa::fingerprint::{Fingerprint, FingerprintError};
use neural_amp_modeler_rs::testing::qa::pick_core::resolve_bench_core;
use neural_amp_modeler_rs::testing::qa::verdict::{
    DEFAULT_NOISE_THRESHOLD, VerdictBlind, VerdictOptions, regression_verdict_with_options,
};

use crate::cli::{
    DEFAULT_BASELINE_DIR, DEFAULT_RECEIPT, Flags, HELP_REQUEST, default_criterion_root, parse_f64,
    parse_flags_full, run_error, usage_error,
};
use crate::receipt::{PhaseReceiptRecord, append_phase_receipt, append_phase_receipts};

struct RunCtx {
    baseline_dir: String,
    baseline: String,
    fingerprint_path: String,
    criterion_root: String,
    suite: String,
    manifest: Option<String>,
    receipt_path: String,
    log_path: String,
    run_id: String,
    cooldown_secs: u64,
    resolved_core: Option<u32>,
    is_strict: bool,
    noise: f64,
    abs_noise_floor_ns: Option<f64>,
    check_stability: bool,
    strict_stability: bool,
    confirm_regressions: bool,
}

impl RunCtx {
    fn from_flags(flags: &Flags) -> Self {
        let baseline_dir = flags
            .get("baseline-dir")
            .unwrap_or(DEFAULT_BASELINE_DIR)
            .to_string();
        let baseline = flags
            .get("baseline")
            .map(str::to_string)
            .unwrap_or_else(|| {
                env::var("NAM_BASELINE_NAME").unwrap_or_else(|_| DEFAULT_BASELINE_NAME.to_string())
            });
        let criterion_root = flags
            .get("criterion-root")
            .map(str::to_string)
            .unwrap_or_else(default_criterion_root);
        let suite = flags.get("suite").unwrap_or("regression_gate").to_string();
        let manifest = flags.get("manifest").map(str::to_string);
        let receipt_path = flags.get("receipt").unwrap_or(DEFAULT_RECEIPT).to_string();
        let log_path = flags
            .get("log")
            .unwrap_or("target/logs/regression-check.log")
            .to_string();
        let run_id = flags.get("run-id").map(str::to_string).unwrap_or_else(|| {
            env::var("NAM_RUN_ID").unwrap_or_else(|_| {
                let now = SystemTime::now()
                    .duration_since(UNIX_EPOCH)
                    .unwrap_or_default()
                    .as_secs();
                format!("{}-{}", now, std::process::id())
            })
        });
        let cooldown_secs = parse_cooldown(flags.get("cooldown")).unwrap_or_else(|msg| {
            eprintln!("ERROR: {msg}");
            exit(2);
        });
        let is_strict = flags.get_bool("strict");
        let explicit_flag = flags.get("bench-core");
        let env_core = env::var("NAM_BENCH_CORE").ok();
        let explicit_str = explicit_flag.or(env_core.as_deref());
        let sysfs = flags.get("sysfs").map(Path::new);
        let resolved_core = resolve_bench_core(explicit_str, sysfs);

        if is_strict && resolved_core.is_none() {
            eprintln!("run: strict mode enabled and no bench core available (GAP)");
            exit(1);
        }

        let fingerprint_path = flags
            .get("fingerprint")
            .map(String::from)
            .unwrap_or_else(|| format!("{baseline_dir}/baseline-fingerprint.json"));
        let noise = parse_f64(flags, "noise", "run").unwrap_or(DEFAULT_NOISE_THRESHOLD);
        let abs_noise_floor_ns = parse_f64(flags, "abs-noise-floor-ns", "run");
        let strict_stability = flags.get_bool("strict-stability");
        let check_stability = flags.get_bool("check-stability") || strict_stability;
        let confirm_regressions = flags.get_bool("confirm-regressions");

        Self {
            baseline_dir,
            baseline,
            fingerprint_path,
            criterion_root,
            suite,
            manifest,
            receipt_path,
            log_path,
            run_id,
            cooldown_secs,
            resolved_core,
            is_strict,
            noise,
            abs_noise_floor_ns,
            check_stability,
            strict_stability,
            confirm_regressions,
        }
    }

    fn fail_check(&self, exit_code: i32, reason: &str) -> ! {
        fail_check_with_receipt(
            &self.receipt_path,
            "regression_check",
            exit_code,
            0,
            1,
            reason,
            &self.run_id,
        );
    }

    fn fail_missing_baseline(&self, print_gap_marker: bool) -> ! {
        println!(
            "MISSING_BASELINE no baseline fingerprint at {}",
            self.fingerprint_path
        );
        println!("Re-bootstrap the baseline with `--bootstrap-baseline` (human operation).");
        if self.is_strict {
            self.fail_check(4, "MISSING_BASELINE");
        }
        if print_gap_marker {
            println!("GAP perf-baseline-missing (non-strict mode)");
        }
        self.fail_check(3, "MISSING_BASELINE");
    }

    fn fail_incomparable_environment(&self, err: &dyn std::fmt::Display) -> ! {
        println!("{err}");
        println!("Performance comparison aborted: environment incompatible with baseline.");
        if self.is_strict {
            self.fail_check(5, "INCOMPARABLE_ENVIRONMENT");
        }
        println!("GAP perf-incomparable-environment (non-strict mode)");
        self.fail_check(6, "INCOMPARABLE_ENVIRONMENT");
    }
}

fn parse_cooldown_str(source: &str, raw: &str) -> Result<u64, String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Ok(0);
    }
    trimmed
        .parse::<u64>()
        .map_err(|_| format!("Invalid {source}='{raw}': expected non-negative integer"))
}

fn parse_cooldown(flag_val: Option<&str>) -> Result<u64, String> {
    match flag_val {
        Some(v) => parse_cooldown_str("--cooldown", v),
        None => match env::var("NAM_THERMAL_COOLDOWN_S") {
            Ok(v) => parse_cooldown_str("NAM_THERMAL_COOLDOWN_S", &v),
            Err(_) => Ok(0),
        },
    }
}

fn format_duration_ms(ms: u64) -> String {
    if ms < 1000 {
        format!("{ms}ms")
    } else {
        let s = ms / 1000;
        let rem = (ms % 1000) / 100;
        format!("{s}.{rem}s")
    }
}

fn current_utc_iso() -> String {
    neural_amp_modeler_rs::common::diagnostics::format::timestamp()
}

fn locked_cargo_bench(suite: &str, extra_args: &[&str]) -> Command {
    let mut c = Command::new("cargo");
    c.args([
        "bench",
        "--locked",
        "--bench",
        suite,
        "--features",
        "testing",
    ])
    .args(extra_args);
    c
}

/// Pre-compiles the Criterion benchmark binary on all cores before thermal cooldown
/// and returns its executable path so the pinned run can bypass Cargo invocation.
fn prebuild_benchmark(suite_name: &str) -> io::Result<Option<PathBuf>> {
    eprintln!("  Pre-compiling benchmark '{suite_name}' prior to cooldown (all cores)...");
    let output = locked_cargo_bench(suite_name, &["--no-run", "--message-format=json"]).output()?;
    if !output.status.success() {
        return Err(io::Error::other(format!(
            "cargo bench pre-compilation failed with exit status {}",
            output.status
        )));
    }

    let mut candidate_exe = parse_cargo_bench_artifact(&output.stdout, suite_name)
        .or_else(|| scan_release_deps_bench(suite_name));

    // Sanity-check that the resolved binary responds to Criterion's `--bench --list`.
    if let Some(ref exe) = candidate_exe {
        let test_out = Command::new(exe).args(["--bench", "--list"]).output();
        match test_out {
            Ok(out) if out.status.success() && !out.stdout.is_empty() => {
                eprintln!("  ✓ Benchmark executable ready: {}", exe.display());
                Ok(candidate_exe.take())
            }
            _ => {
                eprintln!(
                    "  WARN: candidate executable {} failed criterion list validation",
                    exe.display()
                );
                Ok(None)
            }
        }
    } else {
        eprintln!(
            "  WARN: Could not isolate standalone benchmark binary — fallback to cargo bench"
        );
        Ok(None)
    }
}

/// Parses Cargo's JSON stream to locate the compiled benchmark artifact path.
fn parse_cargo_bench_artifact(stdout: &[u8], suite_name: &str) -> Option<PathBuf> {
    let mut candidate_exe: Option<PathBuf> = None;
    for line in String::from_utf8_lossy(stdout).lines() {
        let Ok(val) = serde_json::from_str::<serde_json::Value>(line) else {
            continue;
        };
        let reason = val.get("reason").and_then(|v| v.as_str());
        let target_name = val
            .get("target")
            .and_then(|t| t.get("name"))
            .and_then(|v| v.as_str());
        let is_bench = val
            .get("target")
            .and_then(|t| t.get("kind"))
            .and_then(|v| v.as_array())
            .is_some_and(|kinds| kinds.iter().any(|k| k.as_str() == Some("bench")));

        if reason == Some("compiler-artifact")
            && target_name == Some(suite_name)
            && is_bench
            && let Some(exe) = val.get("executable").and_then(|v| v.as_str())
        {
            candidate_exe = Some(PathBuf::from(exe));
        }
    }
    candidate_exe
}

/// Fallback scan of `target/release/deps` when Cargo omits the JSON executable field.
fn scan_release_deps_bench(suite_name: &str) -> Option<PathBuf> {
    let deps_dir = Path::new("target/release/deps");
    if !deps_dir.is_dir() {
        return None;
    }
    let prefix = format!("{suite_name}-");
    let entries = fs::read_dir(deps_dir).ok()?;
    let mut matches: Vec<(SystemTime, PathBuf)> = Vec::new();
    for entry in entries.flatten() {
        let path = entry.path();
        let is_match = path
            .file_name()
            .and_then(|s| s.to_str())
            .is_some_and(|name| {
                let stem = if cfg!(windows) {
                    match name.strip_suffix(".exe") {
                        Some(s) => s,
                        None => return false,
                    }
                } else {
                    name
                };
                stem.starts_with(&prefix) && !stem.contains('.')
            });

        if is_match && let Ok(meta) = entry.metadata() {
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                if meta.permissions().mode() & 0o111 != 0 {
                    let mtime = meta.modified().unwrap_or(UNIX_EPOCH);
                    matches.push((mtime, path));
                }
            }
            #[cfg(not(unix))]
            {
                let mtime = meta.modified().unwrap_or(UNIX_EPOCH);
                matches.push((mtime, path));
            }
        }
    }
    matches.sort_by_key(|(mtime, _)| *mtime);
    matches.pop().map(|(_, newest)| newest)
}

fn apply_thermal_cooldown(cooldown: u64) {
    if cooldown > 0 {
        eprintln!("\n[INFO] Thermal cooldown: sleeping {cooldown}s before microbenchmarks...");
        std::thread::sleep(Duration::from_secs(cooldown));
    } else {
        eprintln!("\n[INFO] Thermal cooldown: bypassed (NAM_THERMAL_COOLDOWN_S=0)");
    }
}

fn probe_rt_scheduler_supported() -> bool {
    #[cfg(unix)]
    {
        Command::new("chrt")
            .args(["-f", "80", "true"])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .map(|s| s.success())
            .unwrap_or(false)
    }
    #[cfg(not(unix))]
    {
        false
    }
}

fn build_bench_command(
    bench_exe: Option<&Path>,
    suite: &str,
    bench_core: Option<u32>,
    use_rt_priority: bool,
    extra_args: &[&str],
) -> Command {
    if let Some(core) = bench_core {
        let mut c = Command::new("taskset");
        c.arg("-c").arg(core.to_string());
        if use_rt_priority {
            c.args(["chrt", "-f", "80"]);
        }
        if let Some(exe) = bench_exe {
            c.arg(exe).arg("--bench").args(extra_args);
        } else {
            c.args([
                "cargo",
                "bench",
                "--locked",
                "--bench",
                suite,
                "--features",
                "testing",
                "--",
            ])
            .args(extra_args);
        }
        return c;
    }
    if let Some(exe) = bench_exe {
        let mut c = Command::new(exe);
        c.arg("--bench").args(extra_args);
        c
    } else {
        let mut c = locked_cargo_bench(suite, &["--"]);
        c.args(extra_args);
        c
    }
}

fn fail_check_with_receipt(
    receipt_path: &str,
    phase_id: &str,
    exit_code: i32,
    observed: u32,
    expected: u32,
    reason: &str,
    run_id: &str,
) -> ! {
    if let Err(e) = append_phase_receipt(
        receipt_path,
        phase_id,
        "FAIL",
        exit_code as u32,
        observed,
        expected,
        reason,
        run_id,
    ) {
        eprintln!("nam_perf_gate: failed to append FAIL receipt for phase {phase_id}: {e}");
    }
    exit(exit_code);
}

fn spawn_log_tee<R: Read + Send + 'static>(
    reader: R,
    log: Arc<Mutex<fs::File>>,
    to_stderr: bool,
) -> JoinHandle<()> {
    std::thread::spawn(move || {
        let reader = BufReader::new(reader);
        for line in reader.lines().map_while(Result::ok) {
            if to_stderr {
                eprintln!("{line}");
            } else {
                println!("{line}");
            }
            if let Ok(mut f) = log.lock() {
                let _ = writeln!(f, "{line}");
            }
        }
    })
}

/// Spawns the benchmark binary (optionally pinned with `taskset` and best-effort `chrt -f 80`)
/// and tees stdout/stderr to `ctx.log_path`.
fn run_benchmark_process(
    ctx: &RunCtx,
    bench_exe: Option<&Path>,
    extra_args: &[&str],
    append_log: bool,
) -> io::Result<i32> {
    if let Some(parent) = Path::new(&ctx.log_path).parent() {
        fs::create_dir_all(parent)?;
    }
    let date_str = current_utc_iso();
    let exe_display = bench_exe
        .map(|p| p.display().to_string())
        .unwrap_or_else(|| format!("cargo bench --bench {}", ctx.suite));
    let tag = if append_log {
        "NAM_REGRESSION_GATE_CONFIRM"
    } else {
        "NAM_REGRESSION_GATE"
    };
    let header = format!(
        "# [{tag}] bench_exe={exe_display} baseline={} run_id={} date={date_str}\n",
        ctx.baseline, ctx.run_id
    );
    if append_log {
        let mut f = OpenOptions::new()
            .create(true)
            .append(true)
            .open(&ctx.log_path)?;
        f.write_all(header.as_bytes())?;
    } else {
        fs::write(&ctx.log_path, header)?;
    }

    let use_rt_priority = if ctx.resolved_core.is_some() {
        let ok = probe_rt_scheduler_supported();
        if !ok {
            eprintln!(
                "WARN: chrt -f 80 unavailable or unpermitted, running pinned without SCHED_FIFO"
            );
        }
        ok
    } else {
        false
    };

    let mut cmd = build_bench_command(
        bench_exe,
        &ctx.suite,
        ctx.resolved_core,
        use_rt_priority,
        extra_args,
    );

    // Fall back to unpinned execution if `taskset` is unavailable on the host.
    let mut child = match cmd.stdout(Stdio::piped()).stderr(Stdio::piped()).spawn() {
        Ok(child) => child,
        Err(e) if ctx.resolved_core.is_some() && e.kind() == io::ErrorKind::NotFound => {
            eprintln!("WARN: taskset not found in PATH, running without CPU pinning");
            build_bench_command(bench_exe, &ctx.suite, None, false, extra_args)
                .stdout(Stdio::piped())
                .stderr(Stdio::piped())
                .spawn()?
        }
        Err(e) => return Err(e),
    };

    // Stream stdout and stderr concurrently to avoid pipe deadlocks and mirror to the log file.
    let stdout = child
        .stdout
        .take()
        .ok_or_else(|| io::Error::other("no child stdout"))?;
    let stderr = child
        .stderr
        .take()
        .ok_or_else(|| io::Error::other("no child stderr"))?;

    let log_file = Arc::new(Mutex::new(
        OpenOptions::new()
            .create(true)
            .append(true)
            .open(&ctx.log_path)?,
    ));

    let t_out = spawn_log_tee(stdout, Arc::clone(&log_file), false);
    let t_err = spawn_log_tee(stderr, log_file, true);

    let _ = t_out.join();
    let _ = t_err.join();
    let status = child.wait()?;
    Ok(status.code().unwrap_or(1))
}

// ── run ──────────────────────────────────────────────────────────────────────

pub(crate) fn cmd_run(args: &[String]) {
    let flags = match parse_flags_full(
        args,
        &[
            "baseline",
            "baseline-dir",
            "fingerprint",
            "criterion-root",
            "bench-core",
            "sysfs",
            "suite",
            "manifest",
            "cooldown",
            "receipt",
            "log",
            "run-id",
            "noise",
            "abs-noise-floor-ns",
            "bench-exe",
        ],
        &[
            "check",
            "bootstrap-baseline",
            "check-stability",
            "strict-stability",
            "confirm-regressions",
            "strict",
        ],
    ) {
        Ok(f) => f,
        Err(e) if e == HELP_REQUEST => {
            print_run_help();
            exit(0);
        }
        Err(e) => usage_error("run", &e),
    };

    let is_bootstrap = flags.get_bool("bootstrap-baseline");
    let is_check = flags.get_bool("check");
    if is_bootstrap && is_check {
        usage_error(
            "run",
            "cannot specify both --check and --bootstrap-baseline",
        );
    }

    let ctx = RunCtx::from_flags(&flags);

    // Baseline presence is a state decision (A2): decide it here, before the
    // benchmark pre-compilation (L-06). A missing baseline is a GAP in
    // non-strict mode (exit 3) and a typed FAIL in strict mode (exit 4),
    // never a performance regression.
    if !is_bootstrap && !Path::new(&ctx.fingerprint_path).is_file() {
        ctx.fail_missing_baseline(true);
    }

    let bench_exe: Option<PathBuf> = if let Some(exe) = flags.get("bench-exe") {
        let p = PathBuf::from(exe);
        if !p.exists() {
            run_error(format!(
                "specified --bench-exe does not exist: {}",
                p.display()
            ));
        }
        Some(p)
    } else {
        match prebuild_benchmark(&ctx.suite) {
            Ok(exe) => exe,
            Err(e) => {
                eprintln!("Pre-compilation of benchmark '{}' failed: {e}", ctx.suite);
                if !is_bootstrap {
                    ctx.fail_check(1, "BENCHMARK_PREBUILD_FAILED");
                }
                exit(1);
            }
        }
    };

    if is_bootstrap {
        run_bootstrap(&ctx, bench_exe.as_deref());
    } else {
        run_check(&ctx, bench_exe.as_deref());
    }
}

/// Bootstrap mode: human-only baseline creation.
fn run_bootstrap(ctx: &RunCtx, bench_exe: Option<&Path>) -> ! {
    println!("\n[BOOTSTRAP] Creating new performance baseline...");
    println!("  ⚠ This operation must be performed by a human operator.");
    println!("  ⚠ Automated/CI/agent-driven execution is prohibited.\n");

    apply_thermal_cooldown(ctx.cooldown_secs);

    let t0 = Instant::now();
    let extra = ["--save-baseline", &ctx.baseline];
    let bench_rc = match run_benchmark_process(ctx, bench_exe, &extra, false) {
        Ok(rc) => rc,
        Err(e) => run_error(format!("Failed to execute benchmark: {e}")),
    };
    if bench_rc != 0 {
        run_error(format!(
            "Benchmark execution failed during baseline bootstrap (rc={bench_rc})"
        ));
    }
    let dur_str = format_duration_ms(t0.elapsed().as_millis() as u64);

    // Fail closed if Criterion produced zero series under the target baseline name.
    match persist_baseline(
        Path::new(&ctx.baseline_dir),
        Path::new(&ctx.criterion_root),
        &ctx.baseline,
    ) {
        Ok(0) => run_error(format!(
            "no '{}' baseline series found under {} — nothing persisted (fail-closed)",
            ctx.baseline, ctx.criterion_root
        )),
        Ok(count) => {
            let manifest_p = ctx.manifest.as_deref().map(Path::new);
            let expected_count = expected_bench_ids_for_suite(&ctx.suite, manifest_p)
                .unwrap_or_else(|e| run_error(e.to_string()))
                .len();
            if count != expected_count {
                run_error(format!(
                    "baseline series count mismatch for suite '{}': persisted {count} != expected {expected_count} (fail-closed)",
                    ctx.suite
                ));
            }
            eprintln!(
                "  ✓ Persisted {count} baseline series to {}",
                ctx.baseline_dir
            );
        }
        Err(e) => run_error(format!("cannot persist baseline: {e}")),
    }

    let core_str = ctx.resolved_core.map(|c| c.to_string()).unwrap_or_default();
    let fingerprint = Fingerprint::probe(&core_str);
    if let Err(e) = fingerprint.write_to_path(Path::new(&ctx.fingerprint_path)) {
        run_error(format!(
            "cannot write fingerprint to {}: {e}",
            ctx.fingerprint_path
        ));
    }

    if let Err(e) = append_phase_receipt(
        &ctx.receipt_path,
        "regression_baseline_created",
        "PASS",
        0,
        1,
        1,
        "",
        &ctx.run_id,
    ) {
        run_error(format!(
            "cannot append receipt to {}: {e}",
            ctx.receipt_path
        ));
    }

    eprintln!(
        "  ✓ Baseline '{}' created and persisted in {dur_str}.",
        ctx.baseline
    );
    println!("\n================================================================================");
    println!("  Performance Bootstrap Artifacts saved:");
    println!("    - Fingerprint:   {}", ctx.fingerprint_path);
    println!("    - Baseline Data: {}", ctx.baseline_dir);
    println!("    - Receipt:       {}", ctx.receipt_path);
    println!("================================================================================\n");
    exit(0);
}

/// Check mode: compares current run against persisted CI baseline.
fn run_check(ctx: &RunCtx, bench_exe: Option<&Path>) -> ! {
    println!("\n[CHECK] Comparing against CI baseline...");

    let core_str = ctx.resolved_core.map(|c| c.to_string()).unwrap_or_default();
    let current_fingerprint = Fingerprint::probe(&core_str);

    let baseline_fingerprint = match Fingerprint::read_from_path(Path::new(&ctx.fingerprint_path)) {
        Ok(b) => b,
        Err(FingerprintError::MissingBaseline) => ctx.fail_missing_baseline(false),
        Err(e) => {
            eprintln!(
                "cannot read baseline fingerprint {}: {e}",
                ctx.fingerprint_path
            );
            ctx.fail_check(1, "FINGERPRINT_ERROR");
        }
    };

    // Verify host/ISA/toolchain fingerprint compatibility before restoring Criterion baselines.
    if let Err(e) = current_fingerprint.compare(&baseline_fingerprint) {
        ctx.fail_incomparable_environment(&e);
    }

    // Copy persisted baseline series into `target/criterion/` so Criterion compares against them.
    if let Err(e) = restore_baseline(
        Path::new(&ctx.baseline_dir),
        Path::new(&ctx.criterion_root),
        &ctx.baseline,
    ) {
        eprintln!("cannot restore baseline: {e}");
        ctx.fail_check(1, "BASELINE_RESTORE_FAILED");
    }

    apply_thermal_cooldown(ctx.cooldown_secs);

    let t0 = Instant::now();
    let extra = ["--baseline", &ctx.baseline];
    let bench_rc = match run_benchmark_process(ctx, bench_exe, &extra, false) {
        Ok(rc) => rc,
        Err(e) => run_error(format!("Failed to execute benchmark: {e}")),
    };
    let dur_str = format_duration_ms(t0.elapsed().as_millis() as u64);

    if bench_rc != 0 {
        eprintln!("\n❌ Benchmark run failed (status={bench_rc})");
        ctx.fail_check(1, "Benchmark run failed");
    }

    verify_coverage_and_verdict(ctx, bench_exe, &dur_str);
}

fn verify_coverage_and_verdict(ctx: &RunCtx, bench_exe: Option<&Path>, dur_str: &str) -> ! {
    // Reconcile executed benchmarks against the expected manifest and saved baseline series.
    let log_text = fs::read_to_string(&ctx.log_path).unwrap_or_default();

    let manifest_p = ctx.manifest.as_deref().map(Path::new);
    let expected_ids = match expected_bench_ids_for_suite(&ctx.suite, manifest_p) {
        Ok(ids) => ids,
        Err(e) => {
            eprintln!("\n❌ {e}");
            ctx.fail_check(1, "EXPECTED_IDS_ERROR");
        }
    };

    check_coverage_result(
        missing_expected_benchmarks(&log_text, &expected_ids),
        ctx,
        "expected benchmark(s) were not executed in",
    );
    check_coverage_result(
        missing_baseline_coverage(&log_text, Path::new(&ctx.criterion_root), &ctx.baseline),
        ctx,
        &format!(
            "executed benchmark(s) without a saved baseline series under {}/<id>/{}/:",
            ctx.criterion_root, ctx.baseline
        ),
    );

    let opts = VerdictOptions {
        noise: ctx.noise,
        expected_ids: Some(expected_ids.clone()),
        check_stability: ctx.check_stability,
        abs_noise_floor_ns: ctx.abs_noise_floor_ns,
    };

    // Evaluate statistical CI bounds from Criterion's `change/estimates.json` artifacts.
    let mut outcome = match regression_verdict_with_options(
        &log_text,
        Path::new(&ctx.criterion_root),
        &opts,
    ) {
        Err(VerdictBlind) => {
            eprintln!(
                "\n❌ REGRESSION VERDICT BLIND — Criterion comparison artifacts missing/unreadable"
            );
            ctx.fail_check(1, "REGRESSION_BLIND");
        }
        Ok(out) => out,
    };

    let initial_regressions: Vec<String> =
        outcome.regressions().map(|f| f.id().to_string()).collect();
    let mut cleared_flakes: Vec<String> = Vec::new();
    if !initial_regressions.is_empty() && ctx.confirm_regressions {
        eprintln!(
            "\n[CONFIRM] Re-running {} flagged benchmark(s) individually to rule out transient jitter: {}",
            initial_regressions.len(),
            initial_regressions.join(", ")
        );
        for reg_id in &initial_regressions {
            let confirm_args = [reg_id.as_str(), "--exact", "--baseline", &ctx.baseline];
            let confirm_rc = match run_benchmark_process(ctx, bench_exe, &confirm_args, true) {
                Ok(rc) => rc,
                Err(e) => run_error(format!(
                    "Failed to execute confirmation benchmark '{reg_id}': {e}"
                )),
            };
            if confirm_rc != 0 {
                eprintln!(
                    "\n❌ Confirmation benchmark run failed for '{reg_id}' (status={confirm_rc})"
                );
                ctx.fail_check(1, "Benchmark run failed during regression confirmation");
            }
        }
        outcome = match regression_verdict_with_options(
            &log_text,
            Path::new(&ctx.criterion_root),
            &opts,
        ) {
            Err(VerdictBlind) => {
                eprintln!(
                    "\n❌ REGRESSION VERDICT BLIND — Criterion comparison artifacts missing/unreadable after confirmation"
                );
                ctx.fail_check(1, "REGRESSION_BLIND");
            }
            Ok(out) => out,
        };
        let remaining_ids: std::collections::HashSet<&str> =
            outcome.regressions().map(|f| f.id()).collect();
        for reg_id in &initial_regressions {
            if !remaining_ids.contains(reg_id.as_str()) {
                eprintln!("  ✓ Transient regression cleared on re-run: {reg_id}");
                cleared_flakes.push(reg_id.clone());
            }
        }
    }

    let regressions: Vec<_> = outcome.regressions().collect();
    if !regressions.is_empty() {
        for f in &regressions {
            eprintln!("  ❌ Regression: {:?}", f);
        }
        eprintln!("\n❌ PERFORMANCE REGRESSION DETECTED");
        ctx.fail_check(1, "REGRESSION_DETECTED");
    }

    let unstable: Vec<_> = outcome.unstable_baselines().collect();
    if ctx.strict_stability && !unstable.is_empty() {
        for f in &unstable {
            eprintln!("  ⚠️ Unstable baseline: {:?}", f);
        }
        eprintln!("\n❌ BILATERAL BASELINE INSTABILITY DETECTED (--strict-stability)");
        ctx.fail_check(1, "UNSTABLE_BASELINE");
    }

    let executed_count = executed_bench_ids(&log_text).len();
    if executed_count < 1 {
        eprintln!("\n❌ NO BENCHMARK EXECUTED — refusing to certify observed==expected");
        ctx.fail_check(1, "NO_BENCHMARK_EXECUTED");
    }

    let expected_count = expected_ids.len();
    if executed_count != expected_count {
        eprintln!(
            "\n❌ BENCHMARK COVERAGE MISMATCH — observed {executed_count} != expected {expected_count}"
        );
        let reason = if executed_count > expected_count {
            "UNEXPECTED_BENCHMARK_SURPLUS"
        } else {
            "EXPECTED_BENCHMARK_MISSING"
        };
        fail_check_with_receipt(
            &ctx.receipt_path,
            "regression_baseline_coverage",
            1,
            executed_count as u32,
            expected_count as u32,
            reason,
            &ctx.run_id,
        );
    }

    let check_reason = if cleared_flakes.is_empty() {
        String::new()
    } else {
        format!("transient_regressions_cleared:{}", cleared_flakes.join(","))
    };
    let pair = [
        PhaseReceiptRecord {
            phase_id: "regression_baseline_coverage",
            status: "PASS",
            exit_code: 0,
            observed_records: executed_count as u32,
            expected_records: expected_count as u32,
            reason: "",
            run_id: &ctx.run_id,
        },
        PhaseReceiptRecord {
            phase_id: "regression_check",
            status: "PASS",
            exit_code: 0,
            observed_records: 1,
            expected_records: 1,
            reason: &check_reason,
            run_id: &ctx.run_id,
        },
    ];
    if let Err(source) = append_phase_receipts(&ctx.receipt_path, &pair) {
        run_error(format!(
            "cannot publish regression receipt pair to {}: {source}",
            ctx.receipt_path
        ));
    }

    eprintln!(
        "  ✓ Coverage cross-check: all {executed_count} executed benchmark(s) have baseline series."
    );
    eprintln!("  ✓ No performance regression detected in {dur_str} (machine verdict).");

    println!("\n================================================================================");
    println!("  Performance Gate Artifacts saved:");
    println!("    - Benchmark Log: {}", ctx.log_path);
    println!("    - Receipt:       {}", ctx.receipt_path);
    println!("================================================================================\n");

    exit(0);
}

fn check_coverage_result(
    res: Result<Vec<String>, BaselineCoverageGap>,
    ctx: &RunCtx,
    detail_prefix: &str,
) {
    match res {
        Err(BaselineCoverageGap) => {
            eprintln!(
                "\n❌ BASELINE_COVERAGE_GAP: no executed benchmark could be parsed from {}",
                ctx.log_path
            );
            ctx.fail_check(1, "BASELINE_COVERAGE_GAP");
        }
        Ok(missing) if !missing.is_empty() => {
            if detail_prefix.ends_with("in") {
                eprintln!(
                    "\n❌ BASELINE_COVERAGE_GAP: {detail_prefix} {}:",
                    ctx.log_path
                );
            } else {
                eprintln!("\n❌ BASELINE_COVERAGE_GAP: {detail_prefix}");
            }
            for id in &missing {
                eprintln!("  {id}");
            }
            ctx.fail_check(1, "BASELINE_COVERAGE_GAP");
        }
        Ok(_) => {}
    }
}

fn print_run_help() {
    println!("Usage:");
    println!("  nam_perf_gate run [--check | --bootstrap-baseline] [--baseline <name>]");
    println!("                    [--baseline-dir <dir>] [--criterion-root <dir>]");
    println!("                    [--bench-core <core>] [--sysfs <dir>] [--suite <name>]");
    println!("                    [--manifest <path>] [--cooldown <seconds>]");
    println!("                    [--receipt <path>] [--log <path>] [--run-id <id>]");
    println!("                    [--noise <fraction>] [--abs-noise-floor-ns <nanoseconds>]");
    println!("                    [--check-stability] [--strict-stability]");
    println!("                    [--confirm-regressions] [--bench-exe <path>]");
    println!("                    [--strict]");
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ffi::OsStr;

    #[test]
    fn build_bench_command_wraps_chrt_only_when_pinned_and_enabled() {
        let exe = Path::new("/tmp/regression_gate");
        let extra = ["--baseline", "ci-baseline"];

        let pinned_rt = build_bench_command(Some(exe), "regression_gate", Some(8), true, &extra);
        assert_eq!(pinned_rt.get_program(), OsStr::new("taskset"));
        let args: Vec<&str> = pinned_rt
            .get_args()
            .map(|a| a.to_str().expect("utf8"))
            .collect();
        assert_eq!(
            args,
            [
                "-c",
                "8",
                "chrt",
                "-f",
                "80",
                "/tmp/regression_gate",
                "--bench",
                "--baseline",
                "ci-baseline"
            ]
        );

        let pinned_no_rt =
            build_bench_command(Some(exe), "regression_gate", Some(8), false, &extra);
        let args_no_rt: Vec<&str> = pinned_no_rt
            .get_args()
            .map(|a| a.to_str().expect("utf8"))
            .collect();
        assert_eq!(
            args_no_rt,
            [
                "-c",
                "8",
                "/tmp/regression_gate",
                "--bench",
                "--baseline",
                "ci-baseline"
            ]
        );

        let unpinned = build_bench_command(Some(exe), "regression_gate", None, true, &extra);
        assert_eq!(unpinned.get_program(), OsStr::new("/tmp/regression_gate"));
    }

    #[test]
    fn run_ctx_parses_confirm_regressions_flag() {
        let args = vec![
            "--check".to_string(),
            "--confirm-regressions".to_string(),
            "--bench-core".to_string(),
            "0".to_string(),
        ];
        let flags = parse_flags_full(
            &args,
            &["bench-core"],
            &[
                "check",
                "bootstrap-baseline",
                "check-stability",
                "strict-stability",
                "confirm-regressions",
                "strict",
            ],
        )
        .expect("parse flags");
        let ctx = RunCtx::from_flags(&flags);
        assert!(ctx.confirm_regressions);
    }

    #[test]
    fn parse_cooldown_validates_strictly() {
        assert_eq!(parse_cooldown(Some("")), Ok(0));
        assert_eq!(parse_cooldown(Some("0")), Ok(0));
        assert_eq!(parse_cooldown(Some("15")), Ok(15));
        assert!(parse_cooldown(Some("-1")).is_err());
        assert!(parse_cooldown(Some("abc")).is_err());
    }
}
