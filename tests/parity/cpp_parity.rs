// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Fábio Henrique de Lima Silva (fhl.bsb@gmail.com) All rights reserved.

//  Live cross-validation tests NeuralAmpModeler-rs ↔ NeuralAmpModelerCore (Layer 2).
//
//  ## When it runs
//  - All live C++ oracle parity cases (`render` / `render_multichannel`) are
//    marked `#[ignore]` so `utils/tests-quick.sh` stays dependency-free and does
//    not build or spawn C++ tools during the quick discipline.
//  - `utils/tests-long.sh` (full slow suite, `--include-ignored`; fails closed
//    under `--strict` / `NAM_REQUIRE_CPP_ORACLE=1`)
//  - `cargo test --test parity --features testing -- --ignored --nocapture`
//
//  ## Pipeline
//  1. Compiles the `render` tool from NeuralAmpModelerCore on-demand (idempotent, cached)
//     — or, when `NAM_CORE_RENDER_BIN` is set, uses that exact binary and never
//     builds/replaces it. An override pointing at a missing/non-file path is a
//     hard failure in every mode, never a silent fallback.
//  2. Generates WAV stress signal via `generate_stress_signal_v1()` or `generate_stress_signal_v2()`
//  3. Writes WAV, executes render via `std::process::Command`
//  4. Reads WAV output, compares C++ vs Rust with `report_dsp_fidelity()`
//
//  ## Outcome classification (fail-closed)
//  - `SkippedToolNotAvailable`  — genuine absence (no override, no buildable/cached
//    tool): non-strict runs record `render_tool_unavailable` (GAP); strict mode panics.
//  - `RenderSpawnFailed`        — renderer could not be executed (incl. invalid
//    `NAM_CORE_RENDER_BIN`): hard failure in every mode.
//  - `RenderExitNonZero`        — non-zero exit without a verified geometric-rejection
//    signature (or with Rust loader acceptance): hard failure in every mode.
//  - `RenderOutputInvalid`      — exit zero but missing/unreadable/empty WAV: hard
//    failure in every mode.
//  - `SkippedRateRejected`      — verified concordant rejection only: renderer exits
//    non-zero with the NAMCore geometric diagnostic
//    ("condition_size of layer ... doesn't match output channels of condition DSP")
//    AND the Rust loader rejects the same fixture. Anything else non-zero is not a
//    rejection.
//  - `SkippedGarbageOutput`     — non-finite samples: hard failure in every mode.
//
//  The full cross-validation matrix is `#[ignore]` because it requires the C++
//  toolchain and is exercised by the long discipline.
//
//  ## Parity Thresholds (Aggressive Live Floors)
//
//  Post-migration thresholds use `live_parity_thresholds()` — aggressive floors
//  calibrated from live C++ cross-validation measurements (f32-exact):
//
//  | Family  | Variant  | Measured SNR | Floor SNR | Margin  |
//  |---------|----------|-------------|-----------|---------|
//  | WaveNet | Standard | 134.6 dB    | 105 dB    | 29.6 dB |
//  | WaveNet | Feather  | 133.1 dB    | 100 dB    | 33.1 dB |
//  | WaveNet | Nano     | 132.0 dB    | 95 dB     | 37.0 dB |
//  | WaveNet | Lite     | 117.4 dB    | 100 dB    | 17.4 dB |
//  | WaveNet | A2-Full  | 79.2 dB     | 70.0 dB   | 9.2 dB  |
//  | WaveNet | A2-Lite  | 90.7 dB     | 80.0 dB   | 10.7 dB |
//  | LSTM    | —        | 50–97 dB    | 45–75 dB  | formula |
//  | Linear  | —        | bit-exact   | 140 dB    | —       |
//
//  Lite (CH=12) P1 resolved (ringbuffer alignment fix) — now matches C++.
//
//  ## Multi-Sample-Rate Support
//
//  v2 stress signal supports 44.1k, 48k, 96k, and 192k sample rates.
//  The `#[test]` functions parametrize model × SR combinations via runtime arrays
//  instead of statically exploding test functions.

use super::common;
use common::*;

use neural_amp_modeler_rs::loader::dispatcher::build_model;
use neural_amp_modeler_rs::loader::nam_json::parse_nam_json;
use neural_amp_modeler_rs::math::activations::ActivationPrecision;
use neural_amp_modeler_rs::models::NamModel;
use std::collections::BTreeSet;
use std::fs;
use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

// Render-tool plumbing shared with the sibling Sequential parity module
// (`sequential_cpp_parity.rs`); the unified build dir and idempotent helper
// stay single-sourced.
pub(crate) fn cpp_render_bin() -> PathBuf {
    render_bin()
}

pub(crate) fn cpp_render_available() -> bool {
    ensure_render_compiled()
}

static TEST_WAV_SEQ: AtomicU64 = AtomicU64::new(0);

/// Outcome of one render comparison.
///
/// Operational failures are never reported as skips: an explicitly configured
/// renderer that is missing or broken fails closed in both strict and
/// non-strict modes. Only the renderer's genuine absence (no override, no
/// cached build) yields `SkippedToolNotAvailable`, which strict mode
/// (`NAM_REQUIRE_CPP_ORACLE=1`) escalates to a failure.
///
/// `SkippedRateRejected` is reserved for a *verified concordant rejection*:
/// the renderer exited non-zero with the NAMCore geometric-mismatch diagnostic
/// on stderr **and** the Rust loader rejects the same fixture. Anything else
/// non-zero is `RenderExitNonZero` and fails the gates.
#[derive(Debug, Clone, PartialEq, Eq)]
enum ParityOutcome {
    Completed,
    SkippedModelNotFound,
    SkippedToolNotAvailable,
    /// Renderer could not be executed at all (spawn error, or an explicit
    /// `NAM_CORE_RENDER_BIN` override that does not point at a file).
    RenderSpawnFailed,
    /// Renderer ran and exited non-zero without a verified geometric-rejection
    /// signature (or the Rust loader accepts the fixture).
    RenderExitNonZero,
    /// Renderer exited zero but the output WAV is missing/unreadable/empty.
    RenderOutputInvalid,
    SkippedGarbageOutput,
    /// Verified concordant geometric rejection (see enum docs above).
    SkippedRateRejected,
}

/// True when the caller requires the optional C++ oracle to be available.
/// `utils/tests-long.sh --strict` exports `NAM_REQUIRE_CPP_ORACLE=1`.
fn cpp_oracle_required() -> bool {
    common::env_flag_is_true("NAM_REQUIRE_CPP_ORACLE")
}

/// Completion gate for the optional live C++ matrix.
///
/// When the render tool is absent in a non-strict run, `run_render_comparison`
/// records the typed `report_skip` and returns `SkippedToolNotAvailable`; that
/// capability outcome is accepted here and becomes a `skip-capability` GAP.
/// Under `NAM_REQUIRE_CPP_ORACLE=1` the same outcome always fails. No other
/// non-completed outcome is accepted.
#[track_caller]
fn require_live_completed(outcome: ParityOutcome, label: &str) {
    match outcome {
        ParityOutcome::Completed => {}
        ParityOutcome::SkippedToolNotAvailable if !cpp_oracle_required() => {}
        outcome @ (ParityOutcome::RenderSpawnFailed
        | ParityOutcome::RenderExitNonZero
        | ParityOutcome::RenderOutputInvalid) => {
            panic!(
                "[{label}] FAIL: parity outcome is an operational render failure \
                 ({outcome:?}); the renderer executed but did not produce a valid output. \
                 This is never a skip."
            );
        }
        other => panic!("[{label}] FAIL: parity required Completed, got {other:?}"),
    }
}

/// Require that a `ParityOutcome` is `Completed`, otherwise panic with a
/// descriptive message naming the test and the actual outcome.
///
/// Used by `quick_parity_*` tests: in environments where NAMCore and fixtures
/// were validated by preflight, every non-Completed outcome is a hard failure.
///
/// When the render tool is absent in a non-strict run, `run_render_comparison`
/// records the typed `report_skip` and returns `SkippedToolNotAvailable`; that
/// capability outcome is accepted here and becomes a `skip-capability` GAP.
/// Under `NAM_REQUIRE_CPP_ORACLE=1` the same outcome always fails.
///
/// `SkippedGarbageOutput` is always a failure regardless of environment.
#[track_caller]
fn require_completed(outcome: ParityOutcome, test_name: &str) {
    match outcome {
        ParityOutcome::Completed => {}
        ParityOutcome::SkippedToolNotAvailable if !cpp_oracle_required() => {}
        ParityOutcome::SkippedGarbageOutput => {
            panic!(
                "[{test_name}] FAIL: parity outcome=SkippedGarbageOutput. \
                 C++ render produced non-finite output — possible render tool regression or broken NAMCore build."
            );
        }
        outcome @ (ParityOutcome::RenderSpawnFailed
        | ParityOutcome::RenderExitNonZero
        | ParityOutcome::RenderOutputInvalid) => {
            panic!(
                "[{test_name}] FAIL: parity outcome={outcome:?}. \
                 The C++ renderer executed but failed operationally (spawn error, non-zero exit \
                 without a verified geometric rejection, or unreadable/empty output WAV). \
                 This is never a skip."
            );
        }
        other => {
            panic!(
                "[{test_name}] FAIL: parity required Completed but got {other:?}. \
                 In a full environment (NAMCore + fixtures validated by preflight), \
                 every non-Completed outcome is a failure. \
                 If running in a minimal environment, skip the cpp_parity phase entirely \
                 (SKIP_OPTIONAL_FIXTURE) instead of running individual tests that cannot complete."
            );
        }
    }
}

/// Resolves the NeuralAmpModelerCore vendor mirror directory.
///
/// See [`neural_amp_modeler_rs::testing::fixtures::nam_core_dir`].
fn nam_core_dir() -> PathBuf {
    neural_amp_modeler_rs::testing::fixtures::nam_core_dir()
}

const BUILD_DIR: &str = "build/namcore_render";

/// Explicit renderer override from `NAM_CORE_RENDER_BIN`, when set to a
/// non-empty value. The override is authoritative: it is never rebuilt,
/// never falls back to the shared build cache, and an override that does
/// not name an existing file fails closed in [`run_render_comparison`].
fn render_bin_override() -> Option<PathBuf> {
    std::env::var("NAM_CORE_RENDER_BIN")
        .ok()
        .map(|v| v.trim().to_string())
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
}

fn render_bin() -> PathBuf {
    if let Some(p) = render_bin_override() {
        return p;
    }
    neural_amp_modeler_rs::testing::fixtures::render_bin_path()
}

fn ensure_render_compiled() -> bool {
    // An explicit NAM_CORE_RENDER_BIN override never triggers a build or
    // touches the shared build cache. Validity (is_file) is enforced per
    // invocation by `run_render_comparison`, which escalates an invalid
    // override to a hard failure instead of this skip path.
    if let Some(p) = render_bin_override() {
        return p.is_file();
    }
    // Serialize and cache the C++ render build across parallel test threads. All
    // `live_cross_validation_*` tests share the same CMake build directory
    // (`build/namcore_render`); caching the verified outcome in `OnceLock`
    // avoids re-spawning `utils/ensure_namcore_render.sh` on every test case.
    use std::sync::OnceLock;
    static RENDER_READY: OnceLock<bool> = OnceLock::new();
    *RENDER_READY.get_or_init(|| {
        fn skip_or_abort(msg: &str) -> bool {
            eprintln!("{msg}");
            false
        }

        let bin = render_bin();
        let project_root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let nam_core = nam_core_dir();
        // A cached binary with no source mirror to re-validate against stays usable.
        if bin.exists() && !nam_core.exists() {
            return true;
        }

        if !nam_core.exists() {
            return skip_or_abort(&format!(
                "NeuralAmpModelerCore not found at {nam_core:?}.\n\
                 Run './tests/fixtures/golden_gen_build.sh' to set up mirrors and generate golden vectors."
            ));
        }

        for sub in &["Dependencies/eigen", "Dependencies/AudioDSPTools"] {
            let sub_path = nam_core.join(sub);
            if sub_path.exists()
                && fs::read_dir(&sub_path).map_or(true, |mut d| d.next().is_none())
            {
                let status = Command::new("git")
                    .args(["submodule", "update", "--init", sub])
                    .current_dir(&nam_core)
                    .status();
                if status.is_ok_and(|s| !s.success()) {
                    eprintln!("WARN: failed to initialize submodule {sub}");
                }
            }
        }

        // Single unified build entry point: all C++ render builds in the
        // repo (quick/long runners, golden generation, this fallback) delegate to
        // utils/ensure_namcore_render.sh, which is idempotent and logs to
        // target/logs/cmake-{configure,build}.log. Pass `lib_quiet=1` so child
        // invocations never emit spurious `RESULT:` lines to `target/logs/summary.txt`.
        let helper = project_root.join("utils/ensure_namcore_render.sh");
        if !helper.exists() {
            return skip_or_abort(&format!(
                "unified render build helper not found: {helper:?}"
            ));
        }

        if !bin.exists() {
            eprintln!("Compiling render tool (utils/ensure_namcore_render.sh)...");
        }

        // Avoid resolving Windows `System32\bash.exe` (WSL stub) when Git Bash
        // or `QA_BASH` is available.
        let bash = std::env::var_os("QA_BASH").unwrap_or_else(|| {
            #[cfg(windows)]
            {
                let git_bash = PathBuf::from(r"C:\Program Files\Git\bin\bash.exe");
                if git_bash.is_file() {
                    return git_bash.into_os_string();
                }
            }
            std::ffi::OsString::from("bash")
        });
        let output = Command::new(bash)
            .arg(&helper)
            .env("lib_quiet", "1")
            .current_dir(&project_root)
            .output();

        match output {
            Ok(o) if o.status.success() => {}
            Ok(o) => {
                let stderr = String::from_utf8_lossy(&o.stderr);
                return skip_or_abort(&format!(
                    "utils/ensure_namcore_render.sh failed (exit {:?}): {}",
                    o.status.code(),
                    stderr.trim()
                ));
            }
            Err(e) => {
                return skip_or_abort(&format!("failed to run {}: {e}", helper.display()));
            }
        }

        if !render_bin().exists() {
            return skip_or_abort(&format!(
                "Render binary not found after build — expected at {bin:?}"
            ));
        }

        true
    })
}

/// Verified rejection signature of the pinned NAMCore build (third-party,
/// read-only): `NAM/wavenet/model.cpp` throws
/// `condition_size of layer i (<n>) doesn't match output channels of condition DSP (<m>!`
/// from the WaveNet constructor when a condition DSP's output width is
/// incompatible. Both fixed substrings must be present; no other non-zero exit
/// (including signal deaths and arbitrary tool failures) is treated as a
/// geometric rejection.
const GEOMETRIC_REJECTION_MARKERS: [&str; 2] = [
    "condition_size of layer",
    "doesn't match output channels of condition DSP",
];

fn stderr_indicates_geometric_rejection(stderr: &str) -> bool {
    GEOMETRIC_REJECTION_MARKERS
        .iter()
        .all(|marker| stderr.contains(marker))
}

fn run_render_comparison(
    model_filename: &str,
    golden_name: &str,
    label: &str,
    sample_rate: u32,
    use_v2: bool,
    check_lufs_gate: bool,
    use_hf: bool,
) -> ParityOutcome {
    let model_status = FIXTURE_CATALOG.check(model_filename);
    if !model_status.is_available() {
        if model_status == FixtureStatus::MissingOptional {
            neural_amp_modeler_rs::testing::report_skip(
                label,
                &format!("community_model_absent:{model_filename}"),
            );
            return ParityOutcome::SkippedModelNotFound;
        }
        neural_amp_modeler_rs::testing::report_skip(
            label,
            &format!("required_fixture_absent:{model_filename}"),
        );
        return ParityOutcome::SkippedModelNotFound;
    }

    let project_root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let temp_dir = project_root.join("tests/fixtures/.temp_live");
    fs::create_dir_all(&temp_dir).ok();

    // Read model expected sample rate
    let model_path = model_path(model_filename);
    let json_data = fs::read_to_string(&model_path).expect("Failed to read model");
    let model_data = parse_nam_json(&json_data).expect("JSON parser failed");

    if let Some(p) = render_bin_override()
        && !p.is_file()
    {
        eprintln!(
            "[STATUS] RENDER_OVERRIDE_INVALID reason=\"NAM_CORE_RENDER_BIN={} is not a file\"",
            p.display()
        );
        eprintln!(
            "[{label}] NAM_CORE_RENDER_BIN override is not a file: {}",
            p.display()
        );
        return ParityOutcome::RenderSpawnFailed;
    }
    if !ensure_render_compiled() {
        neural_amp_modeler_rs::testing::report_skip(
            &format!("cpp_parity::run_render_comparison::{golden_name}"),
            "render_tool_unavailable",
        );
        return ParityOutcome::SkippedToolNotAvailable;
    }

    let actual_sr = if use_v2 {
        sample_rate
    } else {
        STRESS_SAMPLE_RATE
    };
    let model_sr = model_data.sample_rate.unwrap_or(actual_sr as f32) as u32;

    let stress_signal = if use_v2 {
        generate_stress_signal_v2(sample_rate)
    } else {
        generate_stress_signal_v1()
    };

    let suffix = if use_hf { "_hf" } else { "" };
    let seq = TEST_WAV_SEQ.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    let stress_wav = temp_dir.join(format!(
        "stress_live_{golden_name}_{sample_rate}_{pid}_{seq}{suffix}.wav"
    ));

    use neural_amp_modeler_rs::dsp::resampler::NamResampler;
    let mut resampler_cpp = if actual_sr != model_sr {
        Some(NamResampler::new(actual_sr, model_sr).expect("Failed to create NamResampler"))
    } else {
        None
    };
    let mut resampler_rust = if actual_sr != model_sr {
        Some(NamResampler::new(actual_sr, model_sr).expect("Failed to create NamResampler"))
    } else {
        None
    };

    let (input_for_render, input_sr) = if let Some(ref mut rs) = resampler_cpp {
        let est_len =
            (stress_signal.len() as f64 * model_sr as f64 / actual_sr as f64).ceil() as usize + 512;
        let mut resampled_in_l = vec![0.0f32; est_len];
        let mut resampled_in_r = vec![0.0f32; est_len];
        let n_resampled = rs
            .process_input_mono(&stress_signal, &mut resampled_in_l, &mut resampled_in_r)
            .samples_written;
        resampled_in_l.truncate(n_resampled);
        (resampled_in_l, model_sr)
    } else {
        (stress_signal.clone(), actual_sr)
    };

    let (input_for_rust, _) = if let Some(ref mut rs) = resampler_rust {
        let est_len =
            (stress_signal.len() as f64 * model_sr as f64 / actual_sr as f64).ceil() as usize + 512;
        let mut resampled_in_l = vec![0.0f32; est_len];
        let mut resampled_in_r = vec![0.0f32; est_len];
        let n_resampled = rs
            .process_input_mono(&stress_signal, &mut resampled_in_l, &mut resampled_in_r)
            .samples_written;
        resampled_in_l.truncate(n_resampled);
        (resampled_in_l, model_sr)
    } else {
        (stress_signal.clone(), actual_sr)
    };

    common::wav::write_wav_f32(&stress_wav, &input_for_render, input_sr)
        .expect("Failed to write stress WAV");

    let output_wav = temp_dir.join(format!(
        "{golden_name}_live_{sample_rate}_{pid}_{seq}{suffix}.wav"
    ));

    // Execute render tool — capture stdout/stderr to prevent interleaving
    // with the Rust test harness output.
    let bin = render_bin();
    let output = Command::new(&bin)
        .arg(model_path.to_str().unwrap())
        .arg(stress_wav.to_str().unwrap())
        .arg(output_wav.to_str().unwrap())
        .output();

    match output {
        Ok(o) if o.status.success() => { /* silence on success */ }
        Ok(o) => {
            let stderr_msg = String::from_utf8_lossy(&o.stderr).into_owned();
            let stdout_msg = if o.stdout.is_empty() {
                String::new()
            } else {
                format!(
                    "--- render stdout ---\n{}\n",
                    String::from_utf8_lossy(&o.stdout)
                )
            };
            eprintln!(
                "[{label}] render returned exit code {}\n\
                 --- render stderr ---\n{stderr_msg}{stdout_msg}",
                o.status.code().unwrap_or(-1)
            );
            // A non-zero exit is a concordant geometric rejection only when
            // (a) the pinned NAMCore emits its verified condition-mismatch
            // diagnostic and (b) the Rust loader rejects the same model.
            // Anything else is an operational failure and fails both modes.
            if stderr_indicates_geometric_rejection(&stderr_msg) {
                if build_model(&model_data).is_err() {
                    eprintln!(
                        "[STATUS] REJECTION_CONCORDANT reason=\"condition_size_mismatch\" \
                         fixture=\"{model_filename}\""
                    );
                    return ParityOutcome::SkippedRateRejected;
                }
                eprintln!(
                    "[{label}] C++ rejected with the geometric-mismatch diagnostic but the \
                     Rust loader accepts this model — recording a hard failure, not a gap"
                );
            }
            return ParityOutcome::RenderExitNonZero;
        }
        Err(e) => {
            eprintln!("[STATUS] RENDER_SPAWN_FAILED reason=\"{e}\"");
            eprintln!("[{label}] failed to execute render: {e}");
            return ParityOutcome::RenderSpawnFailed;
        }
    }

    // Read render WAV output. A renderer that exits zero without a readable,
    // non-empty WAV is an operational failure, never a silent pass.
    let (cpp_output_raw, _sr) = match common::wav::read_wav_f32(&output_wav) {
        Ok(v) => v,
        Err(e) => {
            eprintln!(
                "[STATUS] RENDER_OUTPUT_INVALID reason=\"wav_unreadable:{e}\" label=\"{label}\""
            );
            eprintln!("[{label}] renderer exited 0 but output WAV is unreadable: {e}");
            fs::remove_file(&output_wav).ok();
            return ParityOutcome::RenderOutputInvalid;
        }
    };
    if cpp_output_raw.is_empty() {
        eprintln!("[STATUS] RENDER_OUTPUT_INVALID reason=\"wav_empty\" label=\"{label}\"");
        eprintln!("[{label}] renderer exited 0 but produced an empty WAV");
        fs::remove_file(&output_wav).ok();
        return ParityOutcome::RenderOutputInvalid;
    }

    let cpp_output = if let Some(ref mut rs) = resampler_cpp {
        let est_out_len = (cpp_output_raw.len() as f64 * actual_sr as f64 / model_sr as f64).ceil()
            as usize
            + 512;
        let mut resampled_out_l = vec![0.0f32; est_out_len];
        let mut resampled_out_r = vec![0.0f32; est_out_len];
        let n_out_resampled = rs
            .process_output_mono(&cpp_output_raw, &mut resampled_out_l, &mut resampled_out_r)
            .samples_written;
        resampled_out_l.truncate(n_out_resampled);
        resampled_out_l
    } else {
        cpp_output_raw.clone()
    };

    // Sanity-check C++ render output: skip comparison if render produced garbage.
    //
    // Only check for non-finite samples (NaN/Inf).
    {
        let has_nonfinite = cpp_output.iter().any(|x| !x.is_finite());
        if has_nonfinite {
            eprintln!("[STATUS] RENDER_OUTPUT_INVALID reason=\"non_finite_samples:{label}\"");
            eprintln!(
                "[{label}] C++ render produced garbage output (non-finite=true); skipping comparison."
            );
            fs::remove_file(&output_wav).ok();
            return ParityOutcome::SkippedGarbageOutput;
        }
    }

    let (mut mse_limit, mut min_snr_db, mut max_esr, mut mrstft_max) =
        live_parity_thresholds(&model_data, golden_name);
    let calibrated_mse = mse_limit;
    if use_v2 {
        if model_data.architecture == "LSTM" {
            // LSTM recurrent state accumulates quantization/approximation errors
            // over the 100x longer v2 stress signal. The accumulation is proportional
            // to the sequence length. We adjust the thresholds accordingly.
            let sr_ratio = sample_rate as f64 / 48000.0;
            let snr_relaxation = (3.5 * sr_ratio).min(10.0);
            min_snr_db = (min_snr_db - snr_relaxation).max(7.0);
            if let Some(ref mut m) = mse_limit {
                *m *= 10.0_f64.powf(snr_relaxation / 10.0);
            }
            if let Some(ref mut esr) = max_esr {
                *esr *= 10.0_f64.powf(snr_relaxation / 10.0);
            }
            if let Some(ref mut mr) = mrstft_max {
                // MR-STFT grows faster than power metrics for recurrent models
                // (spectral drift in LSTM hidden states over long sequences)
                *mr *= 10.0_f64.powf(snr_relaxation / 10.0);
            }
        } else {
            // WaveNet and other models accumulate minor differences over the longer v2 stress signal
            let sr_ratio = sample_rate as f64 / 48000.0;
            let snr_relaxation = (1.5 * sr_ratio).min(4.0);
            min_snr_db -= snr_relaxation;
            if let Some(ref mut m) = mse_limit {
                *m *= 10.0_f64.powf(snr_relaxation / 10.0);
            }
            if let Some(ref mut esr) = max_esr {
                *esr *= 10.0_f64.powf(snr_relaxation / 10.0);
            }
            if let Some(ref mut mr) = mrstft_max {
                *mr *= 10.0_f64.powf(snr_relaxation / 10.0);
            }
        }
    }
    if use_v2 && actual_sr != model_sr {
        // Resampling introduces minor interpolation/approximation errors, relax thresholds slightly
        min_snr_db -= 1.5;
        if let Some(ref mut m) = mse_limit {
            *m *= 1.5;
        }
        if let Some(ref mut esr) = max_esr {
            *esr *= 1.5;
        }
        // MR-STFT is particularly sensitive to resampling phase/timing mismatches
        // between the C++ render's SRC and NeuralAmpModeler-rs's polyphase resampler
        if let Some(ref mut mr) = mrstft_max {
            *mr *= 3.0;
        }
    }

    let is_film = golden_name.to_lowercase().contains("film")
        || model_filename.to_lowercase().contains("film");

    // Absolute ESR/SNR/MR-STFT caps for Standard-mode parity.
    //
    // C++ NAMCore uses native math (std::tanh) — exact-grade.
    // Rust Standard mode uses polynomial exp-based kernels (~2.4e-7 error).
    // The caps below prevent false positives in both v1 (quick) and v2 tests.
    //
    // non-HF Fast-mode caps removed — run_v1 / run_v2_multi_sr
    // always use Standard activation since the universal default switch.
    const ABSOLUTE_ESR_CAP_WAVENET_HF: f64 = 1.0e-10;
    // aarch64 tolerance: the NEON kernels round differently from the AVX2 kernels this cap was
    // calibrated on. Measured by the hosted long suite on 2026-12-15 (WaveNet A1 Standard v2
    // @192 kHz against the C++ oracle): ESR 1.0476e-10 on ubuntu-26.04-arm and 1.0453e-10 on
    // macos-arm64, with x86_64 below the cap. The factor is aarch64-only; x86_64 is unchanged.
    const AARCH64_WAVENET_HF_ESR_FACTOR: f64 = 2.0;
    const ABSOLUTE_ESR_CAP_LSTM_NATIVE_HF: f64 = 1.0e-5;
    const ABSOLUTE_ESR_CAP_LSTM_HIRATE_HF: f64 = 1.0e-4;
    const ABSOLUTE_ESR_CAP_CONVNET_HF: f64 = 1.0e-10;
    const ABSOLUTE_ESR_CAP_FILM_HF: f64 = 0.15;
    const ABSOLUTE_SNR_FLOOR: f64 = 5.0;
    const ABSOLUTE_MRSTFT_CAP: f64 = 0.95;
    const ABSOLUTE_MRSTFT_CAP_FILM: f64 = 1.20;

    let esr_cap = if model_data.architecture == "LSTM" {
        if sample_rate > 96_000 {
            ABSOLUTE_ESR_CAP_LSTM_HIRATE_HF
        } else {
            ABSOLUTE_ESR_CAP_LSTM_NATIVE_HF
        }
    } else if is_film {
        ABSOLUTE_ESR_CAP_FILM_HF
    } else if model_data.architecture == "ConvNet" {
        ABSOLUTE_ESR_CAP_CONVNET_HF
    } else if cfg!(target_arch = "aarch64") {
        ABSOLUTE_ESR_CAP_WAVENET_HF * AARCH64_WAVENET_HF_ESR_FACTOR
    } else {
        ABSOLUTE_ESR_CAP_WAVENET_HF
    };

    min_snr_db = min_snr_db.max(ABSOLUTE_SNR_FLOOR);
    if let Some(ref mut esr) = max_esr
        && *esr > esr_cap
    {
        let scale_back = esr_cap / *esr;
        *esr = esr_cap;
        if let Some(ref mut m) = mse_limit {
            let scaled = *m * scale_back;
            *m = if let Some(ref cm) = calibrated_mse {
                scaled.max(*cm)
            } else {
                scaled
            };
        }
    }
    {
        let mrstft_cap = if is_film {
            ABSOLUTE_MRSTFT_CAP_FILM
        } else {
            ABSOLUTE_MRSTFT_CAP
        };
        if let Some(ref mut mr) = mrstft_max
            && *mr > mrstft_cap
        {
            *mr = mrstft_cap;
        }
    }

    if use_v2 {
        // FiLM v2 MR-STFT floor (calibration, 2026-07-10):
        // FiLM models (A2-FiLM-Lite/Full) accumulate spectral drift far faster
        // than generic WaveNet over the 5-second v2 stress signal, because the
        // per-frame FiLM gamma/beta modulation diverges from C++'s generic
        // WaveNet fallback (Eigen; a2_fast.cpp rejects FiLM). The base
        // `mrstft_max=1.0e-4` is calibrated for v1 (2k samples, MR-STFT=3.92e-5);
        // the generic v2 relaxation (~2× @ 48 kHz) is insufficient. v2 measured
        // worst-case at the hard-gate sample rates:
        //   Lite @ 44.1 kHz: 8.12e-3,  Lite @ 48 kHz: 8.81e-3
        //   Full @ 44.1 kHz: 3.56e-3,  Full @ 48 kHz: 3.46e-3
        // Floor at 3.0e-2 (~3.4× margin over the Lite worst) — still far below
        // the ABSOLUTE_MRSTFT_CAP_FILM (1.20) ceiling. SNR/ESR/MSE remain at
        // float-precision limits (SNR≥124 dB, ESR≤3.4e-13), confirming this is
        // inherent long-sequence FiLM spectral drift, not an engine regression.
        const FILM_V2_MRSTFT_FLOOR: f64 = 3.0e-2;
        if is_film && let Some(ref mut mr) = mrstft_max {
            *mr = (*mr).max(FILM_V2_MRSTFT_FLOOR);
        }
    }

    // Activation precision mode selection via RAII PrecisionGuard.
    //
    // C++ NAMCore uses native math activations (`std::tanh`/`std::exp`) — exact-grade.
    //
    // Non-HF (use_hf=false) → `ActivationPrecision::Fast`:
    //   Rust uses Padé/minimax approximations, trading ~2.3e-3 tanh error for throughput.
    //   This deliberate asymmetry characterizes the C++↔Rust FastMath parity envelope.
    //
    // HF (use_hf=true) → `ActivationPrecision::Standard`:
    //   Both engines use native math, aligning to near-bit-exact agreement (~1e-10 ESR).
    //
    // PrecisionGuard holds the global PRECISION_MUTEX and restores original mode on Drop.
    let _precision = if use_hf {
        Some(PrecisionGuard::new(ActivationPrecision::Standard))
    } else {
        Some(PrecisionGuard::new(ActivationPrecision::Fast))
    };

    let mut model = build_model(&model_data).expect("Dispatcher failed");

    let prewarm_len = model.prewarm_samples();
    model.prewarm(prewarm_len);
    let mut rust_output_model_sr = vec![0.0f32; input_for_rust.len()];
    process_in_blocks(
        &mut model,
        &input_for_rust,
        &mut rust_output_model_sr,
        GOLDEN_BLOCK_SIZE,
    );

    let rust_output = if let Some(ref mut rs) = resampler_rust {
        let est_out_len = (rust_output_model_sr.len() as f64 * actual_sr as f64 / model_sr as f64)
            .ceil() as usize
            + 512;
        let mut resampled_out_l = vec![0.0f32; est_out_len];
        let mut resampled_out_r = vec![0.0f32; est_out_len];
        let n_out_resampled = rs
            .process_output_mono(
                &rust_output_model_sr,
                &mut resampled_out_l,
                &mut resampled_out_r,
            )
            .samples_written;
        resampled_out_l.truncate(n_out_resampled);
        resampled_out_l
    } else {
        rust_output_model_sr
    };

    let min_len = cpp_output.len().min(rust_output.len());
    let cpp_slice = &cpp_output[..min_len];
    let rust_slice = &rust_output[..min_len];
    set_metric_model(format!("{label} @{actual_sr} Live"));
    set_metric_mode("Live".to_string());
    if check_lufs_gate {
        report_dsp_fidelity(
            cpp_slice, rust_slice, mse_limit, min_snr_db, max_esr, mrstft_max, label, actual_sr,
        );
    } else {
        report_dsp_fidelity_no_lufs(
            cpp_slice, rust_slice, mse_limit, min_snr_db, max_esr, mrstft_max, label, actual_sr,
        );
    }

    // Cleanup
    fs::remove_file(&stress_wav).ok();
    fs::remove_file(&output_wav).ok();
    ParityOutcome::Completed
}

/// Helper: run v1 comparison at 48 kHz in Standard (exact-grade) mode
/// (universal default).
fn run_v1(
    model_filename: &str,
    golden_name: &str,
    label: &str,
    check_lufs_gate: bool,
) -> ParityOutcome {
    run_render_comparison(
        model_filename,
        golden_name,
        label,
        48000,
        false,
        check_lufs_gate,
        true,
    )
}

/// Unified implementation for v2 multi-SR parity tests.
///
/// Monitors every rate declared in the model's v2 multi-SR scope and asserts that:
/// - At least one rate completed parity validation (no silent total skip).
/// - The set of completed rates exactly matches the expected rates for the model
///   (no silent partial skip violating Gate Calibration Policy Rule 7).
///
/// Expected rates are resolved from the V2 multi-SR scope declaration in
/// `io_helpers::v2_multi_sr_expected_rates()`, which mirrors the
/// `tests/fixtures/golden_gen_build.sh` catalog contract.
///
fn run_v2_multi_sr_impl(
    model_filename: &str,
    golden_name: &str,
    label_base: &str,
    check_lufs_gate: bool,
    use_hf: bool,
) {
    let model_status = FIXTURE_CATALOG.check(model_filename);
    if !model_status.is_available() {
        if model_status == FixtureStatus::MissingOptional {
            neural_amp_modeler_rs::testing::report_skip(
                label_base,
                &format!("community_model_absent:{model_filename}"),
            );
            return;
        }
        panic!(
            "REQUIRED FIXTURE ABSENT: {label_base} (v2) — {model_filename} is a DistributedCore model that must exist."
        );
    }

    if !ensure_render_compiled() {
        if cpp_oracle_required() {
            panic!(
                "[STRICT] {label_base}: namcore_render binary unavailable — missing C++ parity \
                 evidence is a failure under NAM_REQUIRE_CPP_ORACLE=1"
            );
        }
        neural_amp_modeler_rs::testing::report_skip(
            &format!("cpp_parity::{label_base}"),
            "render_tool_unavailable",
        );
        return;
    }

    let model_path = model_path(model_filename);
    let _json_data = fs::read_to_string(&model_path).expect("Failed to read model");
    let _model_data = parse_nam_json(&_json_data).expect("JSON parser failed");

    let expected_rates = v2_multi_sr_expected_rates(model_filename);

    let mut outcomes: Vec<(u32, ParityOutcome)> = Vec::new();
    let mut failures: Vec<(u32, String)> = Vec::new();
    let hf_tag = if use_hf { ", HF" } else { "" };

    for &sr in &expected_rates {
        let label = format!("{label_base} @ {sr} Hz (v2{hf_tag})");
        let gname = format!("{golden_name}_v2_{sr}");
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            run_render_comparison(
                model_filename,
                &gname,
                &label,
                sr,
                true,
                check_lufs_gate,
                use_hf,
            )
        }));
        match result {
            Ok(outcome) => outcomes.push((sr, outcome)),
            Err(e) => {
                let msg = e
                    .downcast_ref::<String>()
                    .cloned()
                    .or_else(|| e.downcast_ref::<&str>().map(|s| s.to_string()))
                    .unwrap_or_else(|| "unknown panic (non-string payload)".to_string());
                failures.push((sr, msg));
            }
        }
    }

    println!("=== Multi-SR Summary: {label_base}{hf_tag} ===");
    println!("{:<10} {:<30}", "SR (Hz)", "Outcome");
    println!("{}", "-".repeat(42));
    for &(sr, ref outcome) in &outcomes {
        println!("{:<10} {:?}", sr, outcome);
    }
    for &(sr, ref msg) in &failures {
        println!("{:<10} FAILED: {}", sr, &msg[..msg.len().min(30)]);
    }
    println!("{}", "-".repeat(42));

    let completed: Vec<u32> = outcomes
        .iter()
        .filter(|(_, o)| *o == ParityOutcome::Completed)
        .map(|(sr, _)| *sr)
        .collect();

    assert!(
        !completed.is_empty(),
        "Parity validation for '{label_base}': no sample rate completed. \
         Expected at least one of {expected_rates:?}. \
         Outcomes: {outcomes:?}, Failures: {failures:?}"
    );

    let completed_set: BTreeSet<u32> = completed.iter().copied().collect();
    let expected_set: BTreeSet<u32> = expected_rates.iter().copied().collect();

    assert_eq!(
        completed_set, expected_set,
        "Parity validation for '{label_base}': completed SRs ({completed_set:?}) != expected SRs ({expected_set:?})"
    );

    if !failures.is_empty() {
        let summary: Vec<String> = failures
            .iter()
            .map(|(sr, msg)| format!("@ {sr} Hz: {msg}"))
            .collect();
        panic!(
            "Parity validation panic failures for sample rates:\n  {}",
            summary.join("\n  ")
        );
    }
}

fn run_v2_multi_sr(
    model_filename: &str,
    golden_name: &str,
    label_base: &str,
    check_lufs_gate: bool,
) {
    run_v2_multi_sr_impl(
        model_filename,
        golden_name,
        label_base,
        check_lufs_gate,
        true,
    );
}

// =============================================================================
// Tests — Quick Parity Subset (non-ignored, 48 kHz, v1 short signal)
// =============================================================================
//
// Representative subset of cross-validations
// running in the ~3 min quick loop. BUILD_LOCK caches the C++ render tool.
//
// v1 tests (2048 samples, 48 kHz) — covering the three main architectures.
// v2 tests (5-second stress signal, 48 kHz) — comprehensive.

#[test]
#[ignore = "long: C++ parity (spawn NAMCore)"]
fn quick_parity_lstm_1x16() {
    let outcome = run_v1("BossLSTM-1x16.nam", "lstm_1x16", "Quick LSTM 1×16", true);
    require_completed(outcome, "quick_parity_lstm_1x16");
}

#[test]
#[ignore = "long: C++ parity (spawn NAMCore)"]
fn quick_parity_wavenet_ch16() {
    let outcome = run_v1(
        "BossWN-standard.nam",
        "wavenet_standard",
        "Quick WaveNet CH16",
        true,
    );
    require_completed(outcome, "quick_parity_wavenet_ch16");
}

#[test]
#[ignore = "long: C++ parity (spawn NAMCore)"]
fn quick_parity_a2_full() {
    let outcome = run_v1(
        "wavenet_a2_full.nam",
        "wavenet_a2_full",
        "Quick A2-Full",
        true,
    );
    require_completed(outcome, "quick_parity_a2_full");
}

#[test]
#[ignore = "long: C++ parity (spawn NAMCore)"]
fn quick_parity_convnet() {
    let outcome = run_v1("convnet_test.nam", "convnet_test", "Quick ConvNet", true);
    require_completed(outcome, "quick_parity_convnet");
}

/// Quick v2 parity: WaveNet Standard with 5-second stress signal at 48 kHz
/// (gated behind `#[ignore]` to avoid spawning C++ render during `tests-quick.sh`).
#[test]
#[ignore = "long: C++ parity (spawn NAMCore)"]
fn quick_parity_wavenet_standard_v2_48k() {
    let outcome = run_render_comparison(
        "BossWN-standard.nam",
        "wavenet_standard",
        "Quick WaveNet Standard v2",
        48000,
        true,
        true,
        true,
    );
    require_completed(outcome, "quick_parity_wavenet_standard_v2_48k");
}

/// Quick v2 parity: A2 Full with 5-second stress signal at 48 kHz.
#[test]
#[ignore = "long: C++ parity (spawn NAMCore)"]
fn quick_parity_a2_full_v2_48k() {
    let outcome = run_render_comparison(
        "wavenet_a2_full.nam",
        "wavenet_a2_full",
        "Quick A2-Full v2",
        48000,
        true,
        true,
        true,
    );
    require_completed(outcome, "quick_parity_a2_full_v2_48k");
}

/// Quick v2 parity: SlimmableContainer A2 Example with 5-second stress signal at 48 kHz.
/// Promoted to v2 alongside the 48k_only scope change.
#[test]
#[ignore = "long: C++ parity (spawn NAMCore)"]
fn quick_parity_a2_example_slimmable_v2_48k() {
    let outcome = run_render_comparison(
        "a2_example.nam",
        "a2_example",
        "Quick SlimmableContainer A2 Example v2",
        48000,
        true,
        true,
        true,
    );
    require_completed(outcome, "quick_parity_a2_example_slimmable_v2_48k");
}

/// Quick parity: LSTM 1×10 (uncatalogued synthetic topology).
#[test]
#[ignore = "long: C++ parity (spawn NAMCore)"]
fn quick_parity_lstm_1x10() {
    let outcome = run_v1("lstm_1x10.nam", "lstm_1x10", "Quick LSTM 1×10", true);
    require_completed(outcome, "quick_parity_lstm_1x10");
}

/// Quick parity: LSTM 2×24 (uncatalogued synthetic topology).
#[test]
#[ignore = "long: C++ parity (spawn NAMCore)"]
fn quick_parity_lstm_2x24() {
    let outcome = run_v1("lstm_2x24.nam", "lstm_2x24", "Quick LSTM 2×24", true);
    require_completed(outcome, "quick_parity_lstm_2x24");
}

/// Quick parity: LSTM 3×8 (3-layer synthetic topology).
#[test]
#[ignore = "long: C++ parity (spawn NAMCore)"]
fn quick_parity_lstm_3x8() {
    let outcome = run_v1("lstm_3x8.nam", "lstm_3x8", "Quick LSTM 3×8", true);
    require_completed(outcome, "quick_parity_lstm_3x8");
}

/// Quick parity: ConvNet No BatchNorm.
#[test]
#[ignore = "long: C++ parity (spawn NAMCore)"]
fn quick_parity_convnet_nobn() {
    let outcome = run_v1(
        "convnet_nobn.nam",
        "convnet_nobn",
        "Quick ConvNet No BatchNorm",
        true,
    );
    require_completed(outcome, "quick_parity_convnet_nobn");
}

/// Quick parity: ConvNet ReLU.
#[test]
#[ignore = "long: C++ parity (spawn NAMCore)"]
fn quick_parity_convnet_relu() {
    let outcome = run_v1(
        "convnet_relu.nam",
        "convnet_relu",
        "Quick ConvNet ReLU",
        true,
    );
    require_completed(outcome, "quick_parity_convnet_relu");
}

/// Quick parity: ConvNet SiLU.
#[test]
#[ignore = "long: C++ parity (spawn NAMCore)"]
fn quick_parity_convnet_silu() {
    let outcome = run_v1(
        "convnet_silu.nam",
        "convnet_silu",
        "Quick ConvNet SiLU",
        true,
    );
    require_completed(outcome, "quick_parity_convnet_silu");
}

/// Quick parity: Linear No Bias.
#[test]
#[ignore = "long: C++ parity (spawn NAMCore)"]
fn quick_parity_linear_nobias() {
    let outcome = run_v1(
        "linear_nobias.nam",
        "linear_nobias",
        "Quick Linear No Bias",
        true,
    );
    require_completed(outcome, "quick_parity_linear_nobias");
}

// =============================================================================
// Tests — #[ignore = "long: C++ parity (spawn NAMCore)"] (require C++ toolchain)
// =============================================================================

// --- v1 (legacy, fast CI) ---

#[test]
#[ignore = "long: C++ parity (spawn NAMCore)"]
fn live_cross_validation_wavenet_standard() {
    let outcome = run_v1(
        "BossWN-standard.nam",
        "wavenet_standard",
        "Live WaveNet Standard",
        true,
    );
    require_live_completed(outcome, "BossWN-standard.nam");
}

#[test]
#[ignore = "long: C++ parity (spawn NAMCore)"]
fn live_cross_validation_wavenet_feather() {
    let outcome = run_v1(
        "BossWN-feather.nam",
        "wavenet_feather",
        "Live WaveNet Feather",
        true,
    );
    require_live_completed(outcome, "BossWN-feather.nam");
}

#[test]
#[ignore = "long: C++ parity (spawn NAMCore)"]
fn live_cross_validation_wavenet_nano() {
    let outcome = run_v1("BossWN-nano.nam", "wavenet_nano", "Live WaveNet Nano", true);
    require_live_completed(outcome, "BossWN-nano.nam");
}

#[test]
#[ignore = "long: C++ parity (spawn NAMCore)"]
fn live_cross_validation_wavenet_lite() {
    let outcome = run_v1(
        "EVH-5150-Lite.nam",
        "wavenet_lite",
        "Live WaveNet Lite",
        true,
    );
    match outcome {
        ParityOutcome::Completed => {}
        ParityOutcome::SkippedModelNotFound => {}
        ParityOutcome::SkippedToolNotAvailable if !cpp_oracle_required() => {}
        other => panic!(
            "[Live WaveNet Lite] FAIL: parity required Completed or SkippedModelNotFound, got {other:?}"
        ),
    }
}

#[test]
#[ignore = "long: C++ parity (spawn NAMCore)"]
fn live_cross_validation_wavenet_a1_standard() {
    let outcome = run_v1(
        "wavenet_a1_standard.nam",
        "wavenet_a1_standard",
        "Live WaveNet A1 Standard (Official)",
        true,
    );
    require_live_completed(outcome, "wavenet_a1_standard.nam");
}

#[test]
#[ignore = "long: C++ parity (spawn NAMCore)"]
fn live_cross_validation_lstm_official() {
    let outcome = run_v1("lstm.nam", "lstm_official", "Live LSTM Official", true);
    require_live_completed(outcome, "lstm.nam");
}

#[test]
#[ignore = "long: C++ parity (spawn NAMCore)"]
fn live_cross_validation_wavenet_a2_full() {
    let outcome = run_v1(
        "wavenet_a2_full.nam",
        "wavenet_a2_full",
        "Live WaveNet A2-Full",
        true,
    );
    require_live_completed(outcome, "wavenet_a2_full.nam");
}

#[test]
#[ignore = "long: C++ parity (spawn NAMCore)"]
fn live_cross_validation_wavenet_a2_lite() {
    let outcome = run_v1(
        "wavenet_a2_lite.nam",
        "wavenet_a2_lite",
        "Live WaveNet A2-Lite",
        true,
    );
    require_live_completed(outcome, "wavenet_a2_lite.nam");
}

#[test]
#[ignore = "long: C++ parity (spawn NAMCore)"]
fn live_cross_validation_convnet() {
    let outcome = run_v1(
        "convnet_test.nam",
        "convnet_test",
        "Live ConvNet Test",
        true,
    );
    require_live_completed(outcome, "convnet_test.nam");
}

// ── Synthetic and exotic topologies (v1) ──────────────────────────────

#[test]
#[ignore = "long: C++ parity (spawn NAMCore)"]
fn live_cross_validation_lstm_1x10() {
    let outcome = run_v1("lstm_1x10.nam", "lstm_1x10", "Live LSTM 1×10", true);
    require_live_completed(outcome, "lstm_1x10.nam");
}

#[test]
#[ignore = "long: C++ parity (spawn NAMCore)"]
fn live_cross_validation_lstm_2x24() {
    let outcome = run_v1("lstm_2x24.nam", "lstm_2x24", "Live LSTM 2×24", true);
    require_live_completed(outcome, "lstm_2x24.nam");
}

#[test]
#[ignore = "long: C++ parity (spawn NAMCore)"]
fn live_cross_validation_lstm_3x8() {
    let outcome = run_v1("lstm_3x8.nam", "lstm_3x8", "Live LSTM 3×8", true);
    require_live_completed(outcome, "lstm_3x8.nam");
}

#[test]
#[ignore = "long: C++ parity (spawn NAMCore)"]
fn live_cross_validation_convnet_nobn() {
    let outcome = run_v1(
        "convnet_nobn.nam",
        "convnet_nobn",
        "Live ConvNet No BatchNorm",
        true,
    );
    require_live_completed(outcome, "convnet_nobn.nam");
}

#[test]
#[ignore = "long: C++ parity (spawn NAMCore)"]
fn live_cross_validation_convnet_relu() {
    let outcome = run_v1(
        "convnet_relu.nam",
        "convnet_relu",
        "Live ConvNet ReLU",
        true,
    );
    require_live_completed(outcome, "convnet_relu.nam");
}

#[test]
#[ignore = "long: C++ parity (spawn NAMCore)"]
fn live_cross_validation_convnet_silu() {
    let outcome = run_v1(
        "convnet_silu.nam",
        "convnet_silu",
        "Live ConvNet SiLU",
        true,
    );
    require_live_completed(outcome, "convnet_silu.nam");
}

#[test]
#[ignore = "long: C++ parity (spawn NAMCore)"]
fn live_cross_validation_linear_nobias() {
    let outcome = run_v1(
        "linear_nobias.nam",
        "linear_nobias",
        "Live Linear No Bias",
        true,
    );
    require_live_completed(outcome, "linear_nobias.nam");
}

#[test]
#[ignore = "long: C++ parity (spawn NAMCore)"]
fn live_cross_validation_wavenet_condition_dsp() {
    let outcome = run_v1(
        "wavenet_condition_dsp.nam",
        "wavenet_condition_dsp",
        "Live WaveNet Condition DSP",
        true,
    );
    require_live_completed(outcome, "wavenet_condition_dsp.nam");
}

#[test]
#[ignore = "long: C++ parity (spawn NAMCore)"]
fn live_cross_validation_wavenet_condition_lstm() {
    let outcome = run_v1(
        "wavenet_condition_lstm.nam",
        "wavenet_condition_lstm",
        "Live WaveNet Condition DSP LSTM",
        true,
    );
    match outcome {
        ParityOutcome::Completed => {}
        ParityOutcome::SkippedRateRejected => {
            // Verified concordant rejection: the C++ renderer exited non-zero with the
            // geometric-mismatch diagnostic and the Rust loader rejects the same fixture.
            eprintln!(
                "[STATUS] KNOWN_GAP id=\"condition_lstm_rejected_by_both\" \
                 reason=\"Concordant geometric rejection: Rust loader rejects the fixture and C++ NAMCore reports condition_size != condition DSP output channels\""
            )
        }
        ParityOutcome::SkippedToolNotAvailable if !cpp_oracle_required() => {}
        other => panic!("Unexpected outcome: {other:?}"),
    }
}

#[test]
#[ignore = "long: C++ parity (spawn NAMCore)"]
fn live_cross_validation_a2_example_slimmable() {
    let outcome = run_v1(
        "a2_example.nam",
        "a2_example",
        "Live SlimmableContainer A2 Example (CH=3→6)",
        true,
    );
    require_live_completed(outcome, "a2_example.nam");
}

/// D-02 capability probe: when the optional C++ oracle is absent in the
/// non-strict long run, the live parity tests record their own typed
/// `render_tool_unavailable` skip through `report_skip`; this probe reports the
/// same capability so `skips.jsonl` stays the single source of the
/// `skip-capability:<n>` gap. Under `NAM_REQUIRE_CPP_ORACLE=1`, the probe fails
/// and every live parity test returns a hard failure (fail-closed).
#[test]
#[ignore = "long: probe for the optional C++ oracle"]
fn d02_live_cross_validation_oracle_probe() {
    if !ensure_render_compiled() {
        assert!(
            !cpp_oracle_required(),
            "[STRICT] cpp_parity::d02_live_cross_validation_oracle_probe: \
             namcore_render binary unavailable under NAM_REQUIRE_CPP_ORACLE=1"
        );
        neural_amp_modeler_rs::testing::report_skip(
            "cpp_parity::d02_live_cross_validation_oracle_probe",
            "render_tool_unavailable",
        );
    }
}

// --- v2 (multi-SR, comprehensive) ---

#[test]
#[ignore = "long: C++ parity (spawn NAMCore)"]
fn live_cross_validation_v2_wavenet_standard() {
    run_v2_multi_sr(
        "BossWN-standard.nam",
        "wavenet_standard",
        "Live WaveNet Standard (v2)",
        true,
    );
}

#[test]
#[ignore = "long: C++ parity (spawn NAMCore)"]
fn live_cross_validation_v2_wavenet_feather() {
    run_v2_multi_sr(
        "BossWN-feather.nam",
        "wavenet_feather",
        "Live WaveNet Feather (v2)",
        true,
    );
}

#[test]
#[ignore = "long: C++ parity (spawn NAMCore)"]
fn live_cross_validation_v2_wavenet_nano() {
    run_v2_multi_sr(
        "BossWN-nano.nam",
        "wavenet_nano",
        "Live WaveNet Nano (v2)",
        true,
    );
}

#[test]
#[ignore = "long: C++ parity (spawn NAMCore)"]
fn live_cross_validation_v2_wavenet_lite() {
    run_v2_multi_sr(
        "EVH-5150-Lite.nam",
        "wavenet_lite",
        "Live WaveNet Lite (v2)",
        true,
    );
}

#[test]
#[ignore = "long: C++ parity (spawn NAMCore)"]
fn live_cross_validation_v2_wavenet_a1_standard() {
    run_v2_multi_sr(
        "wavenet_a1_standard.nam",
        "wavenet_a1_standard",
        "Live WaveNet A1 Standard (Official) (v2)",
        true,
    );
}

#[test]
#[ignore = "long: C++ parity (spawn NAMCore)"]
fn live_cross_validation_v2_lstm_official() {
    run_v2_multi_sr("lstm.nam", "lstm_official", "Live LSTM Official (v2)", true);
}

#[test]
#[ignore = "long: C++ parity (spawn NAMCore)"]
fn live_cross_validation_v2_wavenet_a2_full() {
    run_v2_multi_sr(
        "wavenet_a2_full.nam",
        "wavenet_a2_full",
        "Live WaveNet A2-Full (v2)",
        true,
    );
}

#[test]
#[ignore = "long: C++ parity (spawn NAMCore)"]
fn live_cross_validation_v2_app_evh() {
    run_v2_multi_sr(
        "APP-EVH-Stealth100-Dialled-xSTD.nam",
        "wavenet_app_evh",
        "Live APP EVH Stealth 100 (v2)",
        true,
    );
}

#[test]
#[ignore = "long: C++ parity (spawn NAMCore)"]
fn live_cross_validation_v2_boss_bd2() {
    run_v2_multi_sr(
        "Boss BD-2 H2O Mod T-12_00 G-12_00.nam",
        "wavenet_boss_bd2",
        "Live Boss BD-2 H2O Mod (v2)",
        true,
    );
}

#[test]
#[ignore = "long: C++ parity (spawn NAMCore)"]
fn live_cross_validation_v2_slammin_marshall() {
    run_v2_multi_sr(
        "SLAMMIN_MARSHALL_J45_VN9_TREBLEBOOSTER_P4_C.nam",
        "wavenet_slammin_marshall",
        "Live SLAMMIN MARSHALL JTM 45 (v2)",
        true,
    );
}

#[test]
#[ignore = "long: C++ parity (spawn NAMCore)"]
fn live_cross_validation_v2_wavenet_a2_lite() {
    run_v2_multi_sr(
        "wavenet_a2_lite.nam",
        "wavenet_a2_lite",
        "Live WaveNet A2-Lite (v2)",
        true,
    );
}

#[test]
#[ignore = "long: C++ parity (spawn NAMCore)"]
fn live_cross_validation_v2_a2_example_slimmable() {
    run_v2_multi_sr(
        "a2_example.nam",
        "a2_example",
        "Live SlimmableContainer A2 Example (CH=3→6) (v2)",
        true,
    );
}

#[test]
#[ignore = "long: C++ parity (spawn NAMCore)"]
fn live_cross_validation_v2_wavenet_condition_dsp() {
    run_v2_multi_sr(
        "wavenet_condition_dsp.nam",
        "wavenet_condition_dsp",
        "Live WaveNet Condition DSP (v2)",
        true,
    );
}

/// KnownGap: LSTM-as-condition_dsp is rejected by both oracles — Rust
/// fail-closed by policy, C++ NAMCore by a `condition_size` mismatch — so no
/// golden can be generated. Mirrors v1
/// `live_cross_validation_wavenet_condition_lstm` — allow
/// `SkippedRateRejected` without requiring Completed SRs and without
/// `catch_unwind` (which polluted logs while still reporting ok).
#[test]
#[ignore = "long: C++ parity (spawn NAMCore)"]
fn live_cross_validation_v2_wavenet_condition_lstm() {
    let model_filename = "wavenet_condition_lstm.nam";
    let label_base = "Live WaveNet Condition DSP LSTM (v2)";
    let model_status = FIXTURE_CATALOG.check(model_filename);
    if !model_status.is_available() {
        if model_status == FixtureStatus::MissingOptional {
            neural_amp_modeler_rs::testing::report_skip(
                label_base,
                &format!("community_model_absent:{model_filename}"),
            );
            return;
        }
        panic!(
            "REQUIRED FIXTURE ABSENT: {label_base} — {model_filename} must exist for KnownGap policy test."
        );
    }

    let expected_rates = v2_multi_sr_expected_rates(model_filename);
    let mut outcomes: Vec<(u32, ParityOutcome)> = Vec::new();
    for &sr in &expected_rates {
        let label = format!("{label_base} @ {sr} Hz (v2, HF)");
        let gname = format!("wavenet_condition_lstm_v2_{sr}");
        let outcome = run_render_comparison(model_filename, &gname, &label, sr, true, true, true);
        outcomes.push((sr, outcome));
    }

    println!("=== Multi-SR Summary: {label_base}, HF (KnownGap upstream) ===");
    for &(sr, ref outcome) in &outcomes {
        println!("{sr:<10} {outcome:?}");
    }

    for &(sr, ref outcome) in &outcomes {
        match outcome {
            ParityOutcome::Completed => {
                // Unexpected success is fine if upstream ever gains support.
            }
            ParityOutcome::SkippedRateRejected => {
                eprintln!(
                    "[STATUS] KNOWN_GAP id=\"condition_lstm_rejected_by_both\" \
                     reason=\"Concordant rejection: Rust loader rejects the fixture; C++ NAMCore rejects the same geometry (condition_size != condition DSP output channels)\""
                );
                eprintln!(
                    "[{label_base} @ {sr} Hz] Concordant geometric rejection \
                     (Rust loader rejects; C++ reports condition_size mismatch) (KnownGap)"
                );
            }
            ParityOutcome::SkippedToolNotAvailable if !cpp_oracle_required() => {}
            ParityOutcome::SkippedToolNotAvailable => {
                panic!("[{label_base} @ {sr} Hz] FAIL: C++ oracle required but unavailable")
            }
            ParityOutcome::SkippedModelNotFound => {
                neural_amp_modeler_rs::testing::report_skip(
                    label_base,
                    &format!("model_not_found:{model_filename}"),
                );
            }
            ParityOutcome::SkippedGarbageOutput => {
                panic!("[{label_base} @ {sr}] FAIL: SkippedGarbageOutput is never acceptable");
            }
            outcome @ (ParityOutcome::RenderSpawnFailed
            | ParityOutcome::RenderExitNonZero
            | ParityOutcome::RenderOutputInvalid) => {
                panic!(
                    "[{label_base} @ {sr}] FAIL: operational render failure ({outcome:?}); \
                     never acceptable as a concordant rejection"
                );
            }
        }
    }

    let unexpected: Vec<_> = outcomes
        .iter()
        .filter(|(_, o)| {
            !matches!(
                o,
                ParityOutcome::Completed
                    | ParityOutcome::SkippedRateRejected
                    | ParityOutcome::SkippedToolNotAvailable
                    | ParityOutcome::SkippedModelNotFound
            )
        })
        .collect();
    // RenderSpawnFailed / RenderExitNonZero / RenderOutputInvalid are absent from
    // the allow-list on purpose: operational render failures are hard errors.
    assert!(
        unexpected.is_empty(),
        "{label_base}: unexpected parity outcomes: {unexpected:?}"
    );
}

// SKIP_CAPABILITY: Synthetic LSTM 1×10 produces
// borderline-recurrent LUFS (−50.2) at 96 kHz on the v2 stress signal.
// The longer sequence accumulates minor LSTM state deviations in the C++
// render, marginally reducing output energy at the tail. All other fidelity
// metrics (SNR ≈ 92 dB, ESR ≈ 7e-13) are well within gates — the output is
// valid, not defective. Gate remains off with this typed justification.
#[test]
#[ignore = "long: C++ parity (spawn NAMCore)"]
fn live_cross_validation_v2_lstm_1x10() {
    run_v2_multi_sr("lstm_1x10.nam", "lstm_1x10", "Live LSTM 1×10 (v2)", false);
}

// SKIP_CAPABILITY: Synthetic LSTM 2×24 produces LUFS
// between −51 and −54 across all SRs on the v2 stress signal. The very large
// hidden size (24) causes recurrent state to dampen output energy over the
// long stress sequence — a known architecture characteristic, not a defect.
// SNR (≈80 dB) and ESR (≈1e-11) remain within gates across all SRs.
#[test]
#[ignore = "long: C++ parity (spawn NAMCore)"]
fn live_cross_validation_v2_lstm_2x24() {
    run_v2_multi_sr("lstm_2x24.nam", "lstm_2x24", "Live LSTM 2×24 (v2)", false);
}

#[test]
#[ignore = "long: C++ parity (spawn NAMCore)"]
fn live_cross_validation_v2_lstm_3x8() {
    run_v2_multi_sr("lstm_3x8.nam", "lstm_3x8", "Live LSTM 3×8 (v2)", true);
}

#[test]
#[ignore = "long: C++ parity (spawn NAMCore)"]
fn live_cross_validation_v2_convnet_nobn() {
    run_v2_multi_sr(
        "convnet_nobn.nam",
        "convnet_nobn",
        "Live ConvNet No BatchNorm (v2)",
        true,
    );
}

// SKIP_CAPABILITY (2026-08-03): ReLU without BatchNorm produces inherently
// low-loudness output for the v2 stress signal (LUFS ≈ −65). The C++ render
// output is validated against all other fidelity metrics (SNR ≈ 140 dB,
// ESR ≈ 1e-14) — the low LUFS is a legitimate architecture characteristic,
// not a defect. Gate remains off with this typed justification.
#[test]
#[ignore = "long: C++ parity (spawn NAMCore)"]
fn live_cross_validation_v2_convnet_relu() {
    run_v2_multi_sr(
        "convnet_relu.nam",
        "convnet_relu",
        "Live ConvNet ReLU (v2)",
        false,
    );
}

#[test]
#[ignore = "long: C++ parity (spawn NAMCore)"]
fn live_cross_validation_v2_convnet_silu() {
    run_v2_multi_sr(
        "convnet_silu.nam",
        "convnet_silu",
        "Live ConvNet SiLU (v2)",
        true,
    );
}

#[test]
#[ignore = "long: C++ parity (spawn NAMCore)"]
fn live_cross_validation_v2_linear_nobias() {
    run_v2_multi_sr(
        "linear_nobias.nam",
        "linear_nobias",
        "Live Linear No Bias (v2)",
        true,
    );
}

// ── Dynamic Models (WaveNetDyn & LstmModelDyn) ────────────────────────

#[test]
#[ignore = "long: C++ parity (spawn NAMCore)"]
fn live_cross_validation_wavenet_dyn() {
    let outcome = run_v1(
        "wavenet_dyn_free.nam",
        "wavenet_dyn_free",
        "Live WaveNetDyn Free-Shape",
        false,
    );
    require_live_completed(outcome, "wavenet_dyn_free.nam");
}

#[test]
#[ignore = "long: C++ parity (spawn NAMCore)"]
fn live_cross_validation_lstm_dyn() {
    let outcome = run_v1(
        "lstm_dyn_test.nam",
        "lstm_dyn_test",
        "Live LSTM-Dyn 1×7",
        false,
    );
    require_live_completed(outcome, "lstm_dyn_test.nam");
}

#[test]
#[ignore = "long: C++ parity (spawn NAMCore)"]
fn live_cross_validation_v2_wavenet_dyn() {
    run_v2_multi_sr(
        "wavenet_dyn_free.nam",
        "wavenet_dyn_free",
        "Live WaveNetDyn Free-Shape (v2)",
        false,
    );
}

#[test]
#[ignore = "long: C++ parity (spawn NAMCore)"]
fn live_cross_validation_v2_lstm_dyn() {
    run_v2_multi_sr(
        "lstm_dyn_test.nam",
        "lstm_dyn_test",
        "Live LSTM-Dyn 1×7 (v2)",
        false,
    );
}

// --- A2 Dynamic Models ---
//
// Live C++ cross-validation for A2 dynamic geometries (FiLM, Gated, Blended)
// that exercise the native WaveNetA2Dyn engine paths against the C++ generic
// Eigen-based WaveNet (C++ a2_fast.cpp rejects these topologies and falls
// back to the generic path — see Finding 7.6.2).

#[test]
#[ignore = "long: C++ parity (spawn NAMCore)"]
fn live_cross_validation_a2_dynamic_gated() {
    let outcome = run_v1(
        "a2_dynamic_gated_ch8.nam",
        "a2_dynamic_gated_ch8",
        "Live A2 Dynamic Gated (CH=8)",
        true,
    );
    require_live_completed(outcome, "a2_dynamic_gated_ch8.nam");
}

#[test]
#[ignore = "long: C++ parity (spawn NAMCore)"]
fn live_cross_validation_a2_dynamic_blended() {
    let outcome = run_v1(
        "a2_dynamic_blended_ch3.nam",
        "a2_dynamic_blended_ch3",
        "Live A2 Dynamic Blended (CH=3)",
        true,
    );
    require_live_completed(outcome, "a2_dynamic_blended_ch3.nam");
}

#[test]
#[ignore = "long: C++ parity (spawn NAMCore)"]
fn live_cross_validation_wavenet_a2_film_lite() {
    let outcome = run_v1(
        "wavenet_a2_film_lite.nam",
        "wavenet_a2_film_lite",
        "Live WaveNet A2-FiLM-Lite (CH=3)",
        true,
    );
    require_live_completed(outcome, "wavenet_a2_film_lite.nam");
}

#[test]
#[ignore = "long: C++ parity (spawn NAMCore)"]
fn live_cross_validation_wavenet_a2_film_full() {
    let outcome = run_v1(
        "wavenet_a2_film_full.nam",
        "wavenet_a2_film_full",
        "Live WaveNet A2-FiLM-Full (CH=8)",
        true,
    );
    require_live_completed(outcome, "wavenet_a2_film_full.nam");
}

#[test]
#[ignore = "long: C++ parity (spawn NAMCore)"]
fn live_cross_validation_wavenet_a2_film_input_mixin_pre() {
    let outcome = run_v1(
        "wavenet_a2_film_input_mixin_pre.nam",
        "wavenet_a2_film_input_mixin_pre",
        "Live WaveNet A2-FiLM-InputMixinPre (CH=3)",
        true,
    );
    require_live_completed(outcome, "wavenet_a2_film_input_mixin_pre.nam");
}

#[test]
#[ignore = "long: C++ parity (spawn NAMCore)"]
fn live_cross_validation_wavenet_a2_film_chaos_stress() {
    let outcome = run_v1(
        "wavenet_a2_film_chaos_stress.nam",
        "wavenet_a2_film_chaos_stress",
        "Live WaveNet A2-FiLM Chaos Stress (CH=3)",
        true,
    );
    require_live_completed(outcome, "wavenet_a2_film_chaos_stress.nam");
}

// wavenet_a2_max — parity verified: prod×C++ SNR 135.90 dB (V1).
#[test]
#[ignore = "long: C++ parity (spawn NAMCore)"]
fn live_cross_validation_wavenet_a2_max() {
    run_v1(
        "wavenet_a2_max.nam",
        "wavenet_a2_max",
        "Live WaveNet A2 Max (CH=4, cond=8, FiLM, head1x1)",
        true,
    );
}

// --- v2 A2 Dynamic Models ---

#[test]
#[ignore = "long: C++ parity (spawn NAMCore)"]
fn live_cross_validation_v2_a2_dynamic_gated() {
    run_v2_multi_sr(
        "a2_dynamic_gated_ch8.nam",
        "a2_dynamic_gated_ch8",
        "Live A2 Dynamic Gated (CH=8) (v2)",
        false,
    );
}

#[test]
#[ignore = "long: C++ parity (spawn NAMCore)"]
fn live_cross_validation_v2_a2_dynamic_blended() {
    run_v2_multi_sr(
        "a2_dynamic_blended_ch3.nam",
        "a2_dynamic_blended_ch3",
        "Live A2 Dynamic Blended (CH=3) (v2)",
        false,
    );
}

#[test]
#[ignore = "long: C++ parity (spawn NAMCore)"]
fn live_cross_validation_v2_wavenet_a2_film_lite() {
    run_v2_multi_sr(
        "wavenet_a2_film_lite.nam",
        "wavenet_a2_film_lite",
        "Live WaveNet A2-FiLM-Lite (CH=3) (v2)",
        true,
    );
}

#[test]
#[ignore = "long: C++ parity (spawn NAMCore)"]
fn live_cross_validation_v2_wavenet_a2_film_full() {
    run_v2_multi_sr(
        "wavenet_a2_film_full.nam",
        "wavenet_a2_film_full",
        "Live WaveNet A2-FiLM-Full (CH=8) (v2)",
        true,
    );
}

#[test]
#[ignore = "long: C++ parity (spawn NAMCore)"]
fn live_cross_validation_v2_wavenet_a2_film_input_mixin_pre() {
    run_v2_multi_sr(
        "wavenet_a2_film_input_mixin_pre.nam",
        "wavenet_a2_film_input_mixin_pre",
        "Live WaveNet A2-FiLM-InputMixinPre (CH=3) (v2)",
        true,
    );
}

#[test]
#[ignore = "long: C++ parity (spawn NAMCore)"]
fn live_cross_validation_v2_wavenet_a2_film_chaos_stress() {
    run_v2_multi_sr(
        "wavenet_a2_film_chaos_stress.nam",
        "wavenet_a2_film_chaos_stress",
        "Live WaveNet A2-FiLM Chaos Stress (CH=3) (v2)",
        true,
    );
}

// wavenet_a2_max v2 — parity verified: prod×C++ SNR 135.97 dB (V2)
#[test]
#[ignore = "long: C++ parity (spawn NAMCore)"]
fn live_cross_validation_v2_wavenet_a2_max() {
    run_v2_multi_sr(
        "wavenet_a2_max.nam",
        "wavenet_a2_max",
        "Live WaveNet A2 Max (CH=4, cond=8, FiLM, head1x1) (v2)",
        true,
    );
}

// --- Linear ---

#[test]
#[ignore = "long: C++ parity (spawn NAMCore)"]
fn live_cross_validation_linear() {
    let outcome = run_v1("linear_test.nam", "linear_test", "Live Linear RF=4", true);
    require_live_completed(outcome, "linear_test.nam");
}

#[test]
#[ignore = "long: C++ parity (spawn NAMCore)"]
fn live_cross_validation_v2_linear() {
    run_v2_multi_sr(
        "linear_test.nam",
        "linear_test",
        "Live Linear RF=4 (v2)",
        true,
    );
}

// =============================================================================
// Standard (exact-grade) mode cpp_parity tests
//
// C++ NAMCore uses native math (std::tanh) — exact-grade.
// Rust in Standard mode uses high-fidelity polynomial exp-based kernels
// (~2.4e-7 error vs ~2.32e-3 for Padé tanh in Fast mode). This deliberate
// asymmetry means the interop divergence is smaller in HF mode than in
// standard (Fast) mode.
//
// These tests characterize that divergence and gate it with HF-specific
// caps (ABSOLUTE_ESR_CAP_*_HF in run_render_comparison).
//
// Quick (non-ignored): representative subset for fast CI loop
// Comprehensive (ignored): full model × SR matrix, requires C++ toolchain
//
// quick_parity_hf_* tests removed — run_v1 now always uses
// Standard activation, so they were 1:1 duplicates of quick_parity_*.

// --- v1 (standard-rate) HF tests, ignored ---

#[test]
#[ignore = "long: C++ parity (spawn NAMCore)"]
fn live_cross_validation_hf_lstm_1x16() {
    let outcome = run_v1(
        "BossLSTM-1x16.nam",
        "lstm_1x16",
        "Live LSTM 1×16 (HF)",
        true,
    );
    require_live_completed(outcome, "BossLSTM-1x16.nam");
}

#[test]
#[ignore = "long: C++ parity (spawn NAMCore)"]
fn live_cross_validation_hf_lstm_2x8() {
    let outcome = run_v1("BossLSTM-2x8.nam", "lstm_2x8", "Live LSTM 2×8 (HF)", true);
    require_live_completed(outcome, "BossLSTM-2x8.nam");
}

#[test]
#[ignore = "long: C++ parity (spawn NAMCore)"]
fn live_cross_validation_hf_wavenet_standard() {
    let outcome = run_v1(
        "BossWN-standard.nam",
        "wavenet_standard",
        "Live WaveNet Standard (HF)",
        true,
    );
    require_live_completed(outcome, "BossWN-standard.nam");
}

// --- v2 (multi-SR) HF tests, ignored ---

#[test]
#[ignore = "long: C++ parity (spawn NAMCore)"]
fn live_cross_validation_v2_hf_lstm_1x16() {
    run_v2_multi_sr(
        "BossLSTM-1x16.nam",
        "lstm_1x16",
        "Live LSTM 1×16 (v2, HF)",
        true,
    );
}

#[test]
#[ignore = "long: C++ parity (spawn NAMCore)"]
fn live_cross_validation_v2_hf_lstm_2x8() {
    run_v2_multi_sr(
        "BossLSTM-2x8.nam",
        "lstm_2x8",
        "Live LSTM 2×8 (v2, HF)",
        true,
    );
}

#[test]
#[ignore = "long: C++ parity (spawn NAMCore)"]
fn live_cross_validation_v2_hf_wavenet_standard() {
    run_v2_multi_sr(
        "BossWN-standard.nam",
        "wavenet_standard",
        "Live WaveNet Standard (v2, HF)",
        true,
    );
}

#[test]
#[ignore = "long: C++ parity (spawn NAMCore)"]
fn live_cross_validation_nondist_models() {
    let nondist_path = match neural_amp_modeler_rs::testing::fixtures::nondist_models_dir() {
        Some(p) => p,
        None => {
            neural_amp_modeler_rs::testing::report_skip(
                "live_cross_validation_nondist_models",
                "models_nondist_absent",
            );
            println!("Non-distributable models directory not found.");
            return;
        }
    };

    let models: Vec<_> = discovery::find_models_in_dir(&nondist_path)
        .into_iter()
        .filter(|p| p.file_name().is_some_and(|n| n != "manifest.json"))
        .collect();

    if models.is_empty() {
        neural_amp_modeler_rs::testing::report_skip(
            "live_cross_validation_nondist_models",
            "models_nondist_empty",
        );
        println!("No models found in {:?}", nondist_path);
        return;
    }

    let project_root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let temp_dir = project_root.join("tests/fixtures/.temp_live");
    fs::create_dir_all(&temp_dir).ok();
    if !ensure_render_compiled() {
        if cpp_oracle_required() {
            panic!(
                "[STRICT] cpp_parity::live_cross_validation_nondist_models: \
                 namcore_render binary unavailable"
            );
        }
        neural_amp_modeler_rs::testing::report_skip(
            "cpp_parity::live_cross_validation_nondist_models",
            "render_tool_unavailable",
        );
        println!("C++ render tool not available, skipping nondist cross-validation.");
        return;
    }

    for model_path in models {
        let filename = model_path
            .file_name()
            .unwrap()
            .to_string_lossy()
            .into_owned();
        println!("Live C++ cross-validating nondist model: {}", filename);

        let mut dest_path = project_root.join("tests/fixtures/models");
        dest_path.push(&filename);

        let copied = if !dest_path.exists() {
            fs::copy(&model_path, &dest_path).is_ok()
        } else {
            false
        };

        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            run_v1(
                &filename,
                &format!("nondist_{}", filename.replace('.', "_")),
                &format!("Live Nondist {}", filename),
                true,
            )
        }));

        if copied {
            fs::remove_file(&dest_path).ok();
        }

        match result {
            Ok(outcome) => require_live_completed(outcome, "{filename}"),
            Err(e) => std::panic::resume_unwind(e),
        }
    }
}

// =============================================================================
// Multichannel C++ & f64 Oracle Parity Tests
// =============================================================================

fn render_multichannel_bin() -> PathBuf {
    let project_root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let mut bin = project_root.join(BUILD_DIR).join("render_multichannel");
    if cfg!(windows) {
        bin.set_extension("exe");
    }
    bin
}

/// Cache key for the `render_multichannel` wrapper: the wrapper source, the
/// ordered NAMCore object files (path + size), the compiler identity and the
/// fixed flags. Any change forces a rebuild instead of reusing a stale binary.
fn render_multichannel_fingerprint(
    wrapper: &std::path::Path,
    objs: &[PathBuf],
    cxx: &str,
) -> String {
    use sha2::{Digest, Sha256};

    let mut hasher = Sha256::new();
    hasher.update(fs::read(wrapper).unwrap_or_default());
    for obj in objs {
        let len = fs::metadata(obj).map_or(0, |m| m.len());
        hasher.update(obj.to_string_lossy().as_bytes());
        hasher.update(len.to_le_bytes());
    }
    let version = Command::new(cxx)
        .arg("--version")
        .output()
        .ok()
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
        .unwrap_or_default();
    hasher.update(version.as_bytes());
    hasher.update(b"-std=c++20 -O3");
    hasher
        .finalize()
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect()
}

fn ensure_render_multichannel_compiled() -> bool {
    use std::sync::OnceLock;
    static MC_RENDER_READY: OnceLock<bool> = OnceLock::new();
    *MC_RENDER_READY.get_or_init(|| {
        if !ensure_render_compiled() {
            return false;
        }
        let mc_bin = render_multichannel_bin();

        let project_root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let nam_core = nam_core_dir();
        let mc_cpp = project_root.join("tests/fixtures/render_multichannel.cpp");

        fn collect_objs(dir: &std::path::Path) -> Vec<PathBuf> {
            let mut res = Vec::new();
            if let Ok(entries) = fs::read_dir(dir) {
                for entry in entries.flatten() {
                    let p = entry.path();
                    if p.is_dir() {
                        res.extend(collect_objs(&p));
                    } else {
                        let ext = p.extension().and_then(|e| e.to_str());
                        let fname = p.file_name().and_then(|n| n.to_str());
                        if matches!(ext, Some("o" | "obj"))
                            && !matches!(
                                fname,
                                Some(
                                    "render.cpp.o"
                                        | "render.cpp.obj"
                                        | "render.obj"
                                        | "render_msvc_wrapper.obj"
                                )
                            )
                        {
                            res.push(p);
                        }
                    }
                }
            }
            res
        }

        let mut obj_files = collect_objs(
            &project_root
                .join(BUILD_DIR)
                .join("tools/CMakeFiles/render.dir"),
        );
        if obj_files.is_empty() {
            obj_files = collect_objs(&project_root.join(BUILD_DIR).join("tools/render.dir"));
        }
        obj_files.sort();
        if obj_files.is_empty() {
            neural_amp_modeler_rs::testing::report_skip(
                "cpp_parity::ensure_render_multichannel_compiled",
                "namcore_objs_not_found",
            );
            return false;
        }

        let is_msvc_objs = obj_files
            .first()
            .and_then(|p| p.extension())
            .and_then(|e| e.to_str())
            == Some("obj");

        if is_msvc_objs {
            let mc_config = project_root
                .join(BUILD_DIR)
                .join(".render_multichannel_config");
            let fingerprint = render_multichannel_fingerprint(&mc_cpp, &obj_files, "cmake");
            if mc_bin.exists()
                && fs::read_to_string(&mc_config).is_ok_and(|s| s.trim() == fingerprint)
            {
                return true;
            }
            let mc_dir = project_root.join(BUILD_DIR).join("mc_cmake");
            let _ = fs::remove_dir_all(&mc_dir);
            if fs::create_dir_all(mc_dir.join("build")).is_err() {
                return false;
            }
            let cmake_path = |p: &std::path::Path| p.to_string_lossy().replace('\\', "/");
            let mut cm = String::from(
                "cmake_minimum_required(VERSION 3.16)\nproject(render_multichannel CXX)\n",
            );
            let mut obj_vars = String::new();
            for obj in &obj_files {
                obj_vars.push_str(&format!("  \"{}\"\n", cmake_path(obj)));
            }
            cm.push_str(&format!("set(NAM_OBJS\n{obj_vars})\n"));
            cm.push_str(
                "set_source_files_properties(${NAM_OBJS} PROPERTIES EXTERNAL_OBJECT TRUE GENERATED TRUE)\n",
            );
            cm.push_str(&format!(
                "add_executable(render_multichannel \"{}\" ${{NAM_OBJS}})\n",
                cmake_path(&mc_cpp)
            ));
            cm.push_str("target_compile_features(render_multichannel PRIVATE cxx_std_20)\n");
            cm.push_str(
                "if (MSVC)\n  target_compile_definitions(render_multichannel PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN)\n  target_compile_options(render_multichannel PRIVATE /EHsc /fp:precise /utf-8 /w)\nendif()\n",
            );
            for inc in [
                nam_core.clone(),
                nam_core.join("Dependencies/eigen"),
                nam_core.join("Dependencies/AudioDSPTools"),
                nam_core.join("Dependencies/nlohmann"),
            ] {
                cm.push_str(&format!(
                    "target_include_directories(render_multichannel PRIVATE \"{}\")\n",
                    cmake_path(&inc)
                ));
            }
            if fs::write(mc_dir.join("CMakeLists.txt"), cm).is_err() {
                return false;
            }
            let cfg_out = Command::new("cmake")
                .args([
                    "-S",
                    &mc_dir.to_string_lossy(),
                    "-B",
                    &mc_dir.join("build").to_string_lossy(),
                    "-DCMAKE_BUILD_TYPE=Release",
                ])
                .output();
            let cfg_ok = match &cfg_out {
                Ok(o) if o.status.success() => true,
                Ok(o) => {
                    eprintln!(
                        "CMake configure failed for render_multichannel (exit {:?}):\n{}\n{}",
                        o.status.code(),
                        String::from_utf8_lossy(&o.stdout),
                        String::from_utf8_lossy(&o.stderr)
                    );
                    false
                }
                Err(e) => {
                    eprintln!("Failed to run cmake configure for render_multichannel: {e}");
                    false
                }
            };
            let bld_out = cfg_ok.then(|| {
                Command::new("cmake")
                    .args([
                        "--build",
                        &mc_dir.join("build").to_string_lossy(),
                        "--config",
                        "Release",
                        "--target",
                        "render_multichannel",
                    ])
                    .output()
            });
            let bld_ok = match bld_out {
                Some(Ok(o)) if o.status.success() => true,
                Some(Ok(o)) => {
                    eprintln!(
                        "CMake build failed for render_multichannel (exit {:?}):\n{}\n{}",
                        o.status.code(),
                        String::from_utf8_lossy(&o.stdout),
                        String::from_utf8_lossy(&o.stderr)
                    );
                    false
                }
                Some(Err(e)) => {
                    eprintln!("Failed to run cmake build for render_multichannel: {e}");
                    false
                }
                None => false,
            };
            let built_cands = [
                mc_dir.join("build/Release/render_multichannel.exe"),
                mc_dir.join("build/render_multichannel.exe"),
                mc_dir.join("build/render_multichannel"),
            ];
            if bld_ok
                && let Some(src) = built_cands.into_iter().find(|p| p.is_file())
                && fs::copy(src, &mc_bin).is_ok()
                && mc_bin.exists()
            {
                let _ = fs::write(&mc_config, format!("{fingerprint}\n"));
                return true;
            }
            eprintln!("Failed to compile render_multichannel via CMake/MSVC");
            return false;
        }

        let cxx = std::env::var("CXX").unwrap_or_else(|_| {
            let available = |name: &str| {
                Command::new(name)
                    .arg("--version")
                    .output()
                    .is_ok_and(|o| o.status.success())
            };
            if available("g++") {
                "g++".to_string()
            } else {
                "clang++".to_string()
            }
        });
        let mc_config = project_root
            .join(BUILD_DIR)
            .join(".render_multichannel_config");
        let fingerprint = render_multichannel_fingerprint(&mc_cpp, &obj_files, &cxx);
        if mc_bin.exists() && fs::read_to_string(&mc_config).is_ok_and(|s| s.trim() == fingerprint)
        {
            return true;
        }

        let mut cmd = Command::new(&cxx);
        cmd.arg("-std=c++20")
            .arg("-O3")
            .arg("-I")
            .arg(&nam_core)
            .arg("-I")
            .arg(nam_core.join("Dependencies/eigen"))
            .arg("-I")
            .arg(nam_core.join("Dependencies/AudioDSPTools"))
            .arg("-I")
            .arg(nam_core.join("Dependencies/nlohmann"))
            .arg(&mc_cpp);
        for obj in &obj_files {
            cmd.arg(obj);
        }
        cmd.arg("-o").arg(&mc_bin);

        match cmd.output() {
            Ok(out) if out.status.success() && mc_bin.exists() => {
                let _ = fs::write(&mc_config, format!("{fingerprint}\n"));
                true
            }
            Ok(out) => {
                eprintln!(
                    "Failed to compile render_multichannel: {}",
                    String::from_utf8_lossy(&out.stderr)
                );
                false
            }
            Err(e) => {
                eprintln!("Failed to run C++ compiler for render_multichannel: {e}");
                false
            }
        }
    })
}

fn write_multichannel_bin(path: &std::path::Path, channels: &[Vec<f32>]) -> std::io::Result<()> {
    use std::io::Write;
    let mut file = fs::File::create(path)?;
    let num_channels = channels.len() as u32;
    let num_frames = channels.first().map_or(0, |c| c.len()) as u32;

    file.write_all(&num_channels.to_le_bytes())?;
    file.write_all(&num_frames.to_le_bytes())?;

    for ch in channels {
        assert_eq!(
            ch.len(),
            num_frames as usize,
            "All channels must have the same length"
        );
        for &s in ch {
            file.write_all(&s.to_le_bytes())?;
        }
    }
    file.flush()?;
    Ok(())
}

fn read_multichannel_bin(path: &std::path::Path) -> std::io::Result<(usize, usize, Vec<Vec<f32>>)> {
    use std::io::Read;
    let mut file = fs::File::open(path)?;
    let mut u32_buf = [0u8; 4];

    file.read_exact(&mut u32_buf)?;
    let num_channels = u32::from_le_bytes(u32_buf) as usize;

    file.read_exact(&mut u32_buf)?;
    let num_frames = u32::from_le_bytes(u32_buf) as usize;

    let mut channels = Vec::with_capacity(num_channels);
    for _ in 0..num_channels {
        let mut ch_data = Vec::with_capacity(num_frames);
        let mut f_buf = [0u8; 4];
        for _ in 0..num_frames {
            file.read_exact(&mut f_buf)?;
            ch_data.push(f32::from_le_bytes(f_buf));
        }
        channels.push(ch_data);
    }
    Ok((num_channels, num_frames, channels))
}

fn run_linear_multichannel_parity(fixture_filename: &str, label: &str) {
    if !ensure_render_multichannel_compiled() {
        neural_amp_modeler_rs::testing::report_skip(
            &format!("cpp_parity::run_linear_multichannel_parity::{label}"),
            "render_multichannel_tool_unavailable",
        );
        return;
    }

    let project_root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let fixture_path = project_root
        .join("tests/fixtures/models")
        .join(fixture_filename);
    assert!(fixture_path.exists(), "Fixture missing: {fixture_path:?}");

    let json_str = fs::read_to_string(&fixture_path).expect("Failed to read fixture JSON");
    let model_data = parse_nam_json(&json_str).expect("Failed to parse fixture JSON");
    let mut rust_model = build_model(&model_data).expect("Failed to build Rust static model");

    let in_channels = rust_model.in_channels();
    let out_channels = rust_model.num_output_channels();

    let temp_dir = project_root.join("tests/fixtures/.temp_live");
    fs::create_dir_all(&temp_dir).ok();

    let frames = 4096;
    let base_stress = generate_stress_signal_v1();
    let actual_frames = frames.min(base_stress.len());
    let base = &base_stress[..actual_frames];

    // Generate independent channels to avoid symmetrical cancellation
    let mut in_channels_f32: Vec<Vec<f32>> = Vec::with_capacity(in_channels);
    for ch in 0..in_channels {
        if ch == 0 {
            in_channels_f32.push(base.to_vec());
        } else {
            let ch_sig: Vec<f32> = base
                .iter()
                .enumerate()
                .map(|(i, &x)| (-x * 0.75) + 0.15 * ((i as f32 * 0.03).sin()))
                .collect();
            in_channels_f32.push(ch_sig);
        }
    }

    let seq = TEST_WAV_SEQ.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    let temp_tag = fixture_filename.replace('.', "_");
    let temp_in = temp_dir.join(format!("mc_in_{temp_tag}_{pid}_{seq}.bin"));
    let temp_out_cpp = temp_dir.join(format!("mc_out_cpp_{temp_tag}_{pid}_{seq}.bin"));
    let temp_out_cpp_ip = temp_dir.join(format!("mc_out_cpp_ip_{temp_tag}_{pid}_{seq}.bin"));

    write_multichannel_bin(&temp_in, &in_channels_f32).expect("Write input multichannel bin");

    // 1. C++ Out-of-place execution
    let render_mc = render_multichannel_bin();
    let cpp_res = Command::new(&render_mc)
        .arg(&fixture_path)
        .arg(&temp_in)
        .arg(&temp_out_cpp)
        .arg("--chunk")
        .arg("64")
        .output()
        .expect("Execute render_multichannel");

    if !cpp_res.status.success() {
        let stderr = String::from_utf8_lossy(&cpp_res.stderr);
        panic!("render_multichannel failed for {fixture_filename}: {stderr}");
    }

    let (cpp_ch, cpp_fr, cpp_out) =
        read_multichannel_bin(&temp_out_cpp).expect("Read C++ multichannel output");
    assert_eq!(cpp_ch, out_channels, "C++ channel count mismatch");
    assert_eq!(cpp_fr, actual_frames, "C++ frame count mismatch");

    // 2. C++ In-place execution (if in_channels == out_channels)
    let cpp_inplace_out = if in_channels == out_channels {
        let cpp_ip_res = Command::new(&render_mc)
            .arg(&fixture_path)
            .arg(&temp_in)
            .arg(&temp_out_cpp_ip)
            .arg("--in-place")
            .arg("--chunk")
            .arg("64")
            .output()
            .expect("Execute render_multichannel --in-place");

        if !cpp_ip_res.status.success() {
            let stderr = String::from_utf8_lossy(&cpp_ip_res.stderr);
            panic!("render_multichannel --in-place failed for {fixture_filename}: {stderr}");
        }

        let (cpp_ip_ch, cpp_ip_fr, ip_out) =
            read_multichannel_bin(&temp_out_cpp_ip).expect("Read C++ in-place output");
        assert_eq!(cpp_ip_ch, out_channels);
        assert_eq!(cpp_ip_fr, actual_frames);
        Some(ip_out)
    } else {
        None
    };

    if let Some(ref ip_out) = cpp_inplace_out {
        for ch in 0..out_channels {
            for i in 0..actual_frames {
                let diff = (cpp_out[ch][i] - ip_out[ch][i]).abs();
                assert!(
                    diff < 1e-6,
                    "C++ out-of-place vs in-place mismatch in channel {ch} at sample {i}: diff={diff}"
                );
            }
        }
    }

    // 3. Rust Engine: process_multichannel chunked (64 frames)
    let expected_sr = model_data.sample_rate.unwrap_or(48000.0) as u32;
    rust_model
        .reset(expected_sr, 127)
        .expect("Model reset failed");
    let mut rust_out_chunked: Vec<Vec<f32>> = vec![vec![0.0f32; actual_frames]; out_channels];
    let chunk_size = 64;
    let mut offset = 0;
    while offset < actual_frames {
        let count = chunk_size.min(actual_frames - offset);
        let in_slices: Vec<&[f32]> = in_channels_f32
            .iter()
            .map(|ch| &ch[offset..offset + count])
            .collect();
        let mut out_slices: Vec<&mut [f32]> = rust_out_chunked
            .iter_mut()
            .map(|ch| &mut ch[offset..offset + count])
            .collect();
        rust_model
            .process_multichannel(&in_slices, &mut out_slices)
            .expect("geometry matches");
        offset += count;
    }

    // 4. Rust Engine: process_multichannel irregular chunk scheduling
    rust_model
        .reset(expected_sr, 127)
        .expect("Model reset failed");
    let mut rust_out_irregular: Vec<Vec<f32>> = vec![vec![0.0f32; actual_frames]; out_channels];
    let mut offset_ir = 0;
    while offset_ir < actual_frames {
        let count = ((offset_ir % 127) + 1).min(actual_frames - offset_ir);
        let in_slices: Vec<&[f32]> = in_channels_f32
            .iter()
            .map(|ch| &ch[offset_ir..offset_ir + count])
            .collect();
        let mut out_slices: Vec<&mut [f32]> = rust_out_irregular
            .iter_mut()
            .map(|ch| &mut ch[offset_ir..offset_ir + count])
            .collect();
        rust_model
            .process_multichannel(&in_slices, &mut out_slices)
            .expect("geometry matches");
        offset_ir += count;
    }
    for ch in 0..out_channels {
        for i in 0..actual_frames {
            let diff = (rust_out_chunked[ch][i] - rust_out_irregular[ch][i]).abs();
            assert!(
                diff < 1e-6,
                "Rust irregular chunk mismatch in channel {ch} at sample {i}: diff={diff}"
            );
        }
    }

    // 5. Rust Engine: process_raw pointer API equivalence
    rust_model
        .reset(expected_sr, 127)
        .expect("Model reset failed");
    let mut rust_out_raw: Vec<Vec<f32>> = vec![vec![0.0f32; actual_frames]; out_channels];
    let mut offset_raw = 0;
    while offset_raw < actual_frames {
        let count = chunk_size.min(actual_frames - offset_raw);
        let in_ptrs: Vec<*const f32> = in_channels_f32
            .iter()
            .map(|ch| ch[offset_raw..].as_ptr())
            .collect();
        let mut out_ptrs: Vec<*mut f32> = rust_out_raw
            .iter_mut()
            .map(|ch| ch[offset_raw..].as_mut_ptr())
            .collect();
        unsafe {
            rust_model.process_raw(in_ptrs.as_ptr(), out_ptrs.as_mut_ptr(), count);
        }
        offset_raw += count;
    }
    for ch in 0..out_channels {
        for i in 0..actual_frames {
            let diff = (rust_out_chunked[ch][i] - rust_out_raw[ch][i]).abs();
            assert_eq!(
                diff, 0.0,
                "Rust process_raw != process_multichannel in channel {ch} at sample {i}"
            );
        }
    }

    // 6. Rust Engine: process_multichannel_in_place (when in_channels == out_channels)
    if in_channels == out_channels {
        rust_model
            .reset(expected_sr, 127)
            .expect("Model reset failed");
        let mut rust_in_place = in_channels_f32.clone();
        let mut offset_ip = 0;
        while offset_ip < actual_frames {
            let count = chunk_size.min(actual_frames - offset_ip);
            let mut io_slices: Vec<&mut [f32]> = rust_in_place
                .iter_mut()
                .map(|ch| &mut ch[offset_ip..offset_ip + count])
                .collect();
            rust_model
                .process_multichannel_in_place(&mut io_slices)
                .expect("geometry matches");
            offset_ip += count;
        }
        for ch in 0..out_channels {
            for i in 0..actual_frames {
                let diff = (rust_out_chunked[ch][i] - rust_in_place[ch][i]).abs();
                assert!(
                    diff < 1e-6,
                    "Rust in-place != out-of-place in channel {ch} at sample {i}: diff={diff}"
                );
            }
        }
    }

    // 7. Rust f64 Reference Oracle
    use neural_amp_modeler_rs::testing::reference_oracle::oracle_linear_multichannel;
    let oracle_in_f64: Vec<Vec<f64>> = in_channels_f32
        .iter()
        .map(|ch| ch.iter().map(|&s| s as f64).collect())
        .collect();
    let oracle_out_f64 = oracle_linear_multichannel(&model_data, &oracle_in_f64);
    assert_eq!(oracle_out_f64.len(), out_channels);

    // 8. Cross-validation metrics and gate assertions
    use common::metrics::compute_esr;
    use neural_amp_modeler_rs::testing::perceptual::compute_snr_db;
    for ch in 0..out_channels {
        let oracle_ch_f32: Vec<f32> = oracle_out_f64[ch].iter().map(|&x| x as f32).collect();
        let rust_ch = &rust_out_chunked[ch];
        let cpp_ch = &cpp_out[ch];

        let esr_rust_vs_cpp = compute_esr(cpp_ch, rust_ch);
        let snr_rust_vs_cpp = compute_snr_db(cpp_ch, rust_ch);

        let esr_rust_vs_oracle = compute_esr(&oracle_ch_f32, rust_ch);
        let snr_rust_vs_oracle = compute_snr_db(&oracle_ch_f32, rust_ch);

        let esr_cpp_vs_oracle = compute_esr(&oracle_ch_f32, cpp_ch);
        let snr_cpp_vs_oracle = compute_snr_db(&oracle_ch_f32, cpp_ch);

        println!(
            "[{label}] ch {ch}: Rust vs C++: ESR={esr_rust_vs_cpp:.3e}, SNR={snr_rust_vs_cpp:.1} dB | \
             Rust vs f64: ESR={esr_rust_vs_oracle:.3e}, SNR={snr_rust_vs_oracle:.1} dB | \
             C++ vs f64: ESR={esr_cpp_vs_oracle:.3e}, SNR={snr_cpp_vs_oracle:.1} dB"
        );

        // Agreement between C++ and f64 oracle
        assert!(
            esr_cpp_vs_oracle < 1e-12,
            "[{label}] ch {ch}: C++ disagrees with f64 oracle: ESR={esr_cpp_vs_oracle:.3e}"
        );

        // Strict parity: ESR < 1e-13 / SNR > 130 dB (or measured limits)
        assert!(
            esr_rust_vs_cpp < 1e-12,
            "[{label}] ch {ch}: Rust vs C++ ESR exceedance: {esr_rust_vs_cpp:.3e}"
        );
        assert!(
            snr_rust_vs_cpp > 120.0,
            "[{label}] ch {ch}: Rust vs C++ SNR below floor: {snr_rust_vs_cpp:.1} dB"
        );
        assert!(
            esr_rust_vs_oracle < 1e-12,
            "[{label}] ch {ch}: Rust vs f64 ESR exceedance: {esr_rust_vs_oracle:.3e}"
        );
        assert!(
            snr_rust_vs_oracle > 120.0,
            "[{label}] ch {ch}: Rust vs f64 SNR below floor: {snr_rust_vs_oracle:.1} dB"
        );
    }

    // Cleanup temporary files
    fs::remove_file(&temp_in).ok();
    fs::remove_file(&temp_out_cpp).ok();
    fs::remove_file(&temp_out_cpp_ip).ok();
}

#[test]
#[ignore = "long: C++ parity (spawn NAMCore)"]
fn test_linear_multichannel_1x2_direct() {
    // Measured: ESR=2.95e-15, SNR=145.3 dB
    run_linear_multichannel_parity("linear_1x2.nam", "Linear 1x2 Direct (with bias)");
}

#[test]
#[ignore = "long: C++ parity (spawn NAMCore)"]
fn test_linear_multichannel_1x2_direct_nobias() {
    // Measured: ESR=7.54e-14, SNR=131.2 dB
    run_linear_multichannel_parity("linear_1x2_nobias.nam", "Linear 1x2 Direct (no bias)");
}

#[test]
#[ignore = "long: C++ parity (spawn NAMCore)"]
fn test_linear_multichannel_2x1_direct() {
    // Measured: ESR=2.57e-15, SNR=145.9 dB
    run_linear_multichannel_parity("linear_2x1.nam", "Linear 2x1 Direct (with bias)");
}

#[test]
#[ignore = "long: C++ parity (spawn NAMCore)"]
fn test_linear_multichannel_2x1_direct_nobias() {
    // Measured: ESR=2.94e-15, SNR=145.3 dB
    run_linear_multichannel_parity("linear_2x1_nobias.nam", "Linear 2x1 Direct (no bias)");
}

#[test]
#[ignore = "long: C++ parity (spawn NAMCore)"]
fn test_linear_multichannel_2x2_shared_direct() {
    // Measured: ESR=2.56e-15, SNR=145.9 dB
    run_linear_multichannel_parity(
        "linear_2x2_shared.nam",
        "Linear 2x2 Shared Direct (with bias)",
    );
}

#[test]
#[ignore = "long: C++ parity (spawn NAMCore)"]
fn test_linear_multichannel_2x2_shared_direct_nobias() {
    // Measured: ESR=3.93e-15, SNR=144.1 dB
    run_linear_multichannel_parity(
        "linear_2x2_shared_nobias.nam",
        "Linear 2x2 Shared Direct (no bias)",
    );
}

#[test]
#[ignore = "long: C++ parity (spawn NAMCore)"]
fn test_linear_multichannel_1x2_fft() {
    // Measured: ESR=1.19e-13, SNR=129.2 dB
    run_linear_multichannel_parity(
        "linear_1x2_fft.nam",
        "Linear 1x2 Partitioned FFT (with bias)",
    );
}

#[test]
#[ignore = "long: C++ parity (spawn NAMCore)"]
fn test_linear_multichannel_1x2_fft_nobias() {
    // Measured: ESR=1.52e-13, SNR=128.2 dB
    run_linear_multichannel_parity(
        "linear_1x2_fft_nobias.nam",
        "Linear 1x2 Partitioned FFT (no bias)",
    );
}

#[test]
#[ignore = "long: C++ parity (spawn NAMCore)"]
fn test_linear_multichannel_2x1_fft() {
    // Measured: ESR=1.49e-13, SNR=128.3 dB
    run_linear_multichannel_parity(
        "linear_2x1_fft.nam",
        "Linear 2x1 Partitioned FFT (with bias)",
    );
}

#[test]
#[ignore = "long: C++ parity (spawn NAMCore)"]
fn test_linear_multichannel_2x1_fft_nobias() {
    // Measured: ESR=6.19e-14, SNR=132.1 dB
    run_linear_multichannel_parity(
        "linear_2x1_fft_nobias.nam",
        "Linear 2x1 Partitioned FFT (no bias)",
    );
}

#[test]
#[ignore = "long: C++ parity (spawn NAMCore)"]
fn test_linear_multichannel_2x2_shared_fft() {
    // Measured: ESR=1.54e-13, SNR=128.1 dB
    run_linear_multichannel_parity(
        "linear_2x2_shared_fft.nam",
        "Linear 2x2 Shared Partitioned FFT (with bias)",
    );
}

#[test]
#[ignore = "long: C++ parity (spawn NAMCore)"]
fn test_linear_multichannel_2x2_shared_fft_nobias() {
    // Measured: ESR=8.09e-14, SNR=130.9 dB
    run_linear_multichannel_parity(
        "linear_2x2_shared_fft_nobias.nam",
        "Linear 2x2 Shared Partitioned FFT (no bias)",
    );
}

// ── WAV Impulse Response C++ Parity Tests ───────────────────────────────────

fn make_test_wav_bytes(
    channels: u16,
    sample_rate: u32,
    ch0: &[f32],
    ch1: Option<&[f32]>,
) -> Vec<u8> {
    let tap_count = ch0.len();
    let total_samples = tap_count * (channels as usize);
    let data_size = (total_samples * 4) as u32;
    let file_size = 36 + data_size;
    let byte_rate = sample_rate * (channels as u32) * 4;
    let block_align = channels * 4;
    let bits_per_sample = 32u16;

    let mut buf = Vec::with_capacity((file_size + 8) as usize);
    buf.extend_from_slice(b"RIFF");
    buf.extend_from_slice(&file_size.to_le_bytes());
    buf.extend_from_slice(b"WAVE");
    buf.extend_from_slice(b"fmt ");
    buf.extend_from_slice(&16u32.to_le_bytes());
    buf.extend_from_slice(&3u16.to_le_bytes()); // IEEE float
    buf.extend_from_slice(&channels.to_le_bytes());
    buf.extend_from_slice(&sample_rate.to_le_bytes());
    buf.extend_from_slice(&byte_rate.to_le_bytes());
    buf.extend_from_slice(&block_align.to_le_bytes());
    buf.extend_from_slice(&bits_per_sample.to_le_bytes());
    buf.extend_from_slice(b"data");
    buf.extend_from_slice(&data_size.to_le_bytes());

    if let Some(ch1_data) = ch1 {
        for i in 0..tap_count {
            buf.extend_from_slice(&ch0[i].to_le_bytes());
            buf.extend_from_slice(&ch1_data[i].to_le_bytes());
        }
    } else {
        for &s in ch0 {
            buf.extend_from_slice(&s.to_le_bytes());
        }
    }
    buf
}

fn run_wav_ir_mono_parity(taps: &[f32], sample_rate: u32, label: &str) {
    if !ensure_render_compiled() {
        neural_amp_modeler_rs::testing::report_skip(
            &format!("cpp_parity::run_wav_ir_mono_parity::{label}"),
            "render_tool_unavailable",
        );
        return;
    }

    let project_root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let temp_dir = project_root.join("tests/fixtures/.temp_live");
    fs::create_dir_all(&temp_dir).ok();

    let seq = TEST_WAV_SEQ.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    let ir_path = temp_dir.join(format!("ir_mono_{pid}_{seq}.wav"));
    let in_path = temp_dir.join(format!("in_mono_{pid}_{seq}.wav"));
    let out_cpp_path = temp_dir.join(format!("out_cpp_mono_{pid}_{seq}.wav"));

    let wav_bytes = make_test_wav_bytes(1, sample_rate, taps, None);
    fs::write(&ir_path, &wav_bytes).expect("Write IR WAV");

    let stress_signal = generate_stress_signal_v2(sample_rate);
    let frames = 4096.min(stress_signal.len());
    let input = &stress_signal[..frames];
    common::wav::write_wav_f32(&in_path, input, sample_rate).expect("Write stress WAV");

    let bin = render_bin();
    let output = Command::new(&bin)
        .arg(&ir_path)
        .arg(&in_path)
        .arg(&out_cpp_path)
        .output()
        .expect("Execute render tool");
    assert!(
        output.status.success(),
        "render tool failed for mono WAV IR: {}",
        String::from_utf8_lossy(&output.stderr)
    );

    let (cpp_out, cpp_sr) = common::wav::read_wav_f32(&out_cpp_path).expect("Read C++ output WAV");
    assert_eq!(cpp_sr, sample_rate);
    assert_eq!(cpp_out.len(), frames);

    // Load and build Rust model
    let sys = neural_amp_modeler_rs::SystemSnapshot::capture();
    let pair = neural_amp_modeler_rs::loader::load_and_build_wav_ir(
        &ir_path,
        &sys,
        false,
        neural_amp_modeler_rs::loader::LoadOptions::default(),
    )
    .expect("Failed to load WAV IR in Rust");
    let mut rust_model = pair.model_l.expect("Rust model_l must exist");
    assert_eq!(rust_model.in_channels(), 1);
    assert_eq!(rust_model.num_output_channels(), 1);

    rust_model
        .reset(sample_rate, 64)
        .expect("Model reset failed");
    let mut rust_out = vec![0.0f32; frames];
    let mut offset = 0;
    while offset < frames {
        let count = 64.min(frames - offset);
        rust_model.process(
            &input[offset..offset + count],
            &mut rust_out[offset..offset + count],
        );
        offset += count;
    }

    // f64 reference oracle
    let wav_data = neural_amp_modeler_rs::loader::parse_wav_ir(&wav_bytes).expect("parse wav");
    let model_data = neural_amp_modeler_rs::loader::wav_ir_to_model_data(wav_data);
    let input_f64: Vec<f64> = input.iter().map(|&x| x as f64).collect();
    let oracle_out_f64 =
        neural_amp_modeler_rs::testing::reference_oracle::oracle_linear_multichannel(
            &model_data,
            &[input_f64],
        );
    let oracle_out_f32: Vec<f32> = oracle_out_f64[0].iter().map(|&x| x as f32).collect();

    let esr_rust_vs_cpp = common::metrics::compute_esr(&cpp_out, &rust_out);
    let snr_rust_vs_cpp =
        neural_amp_modeler_rs::testing::perceptual::compute_snr_db(&cpp_out, &rust_out);
    let esr_rust_vs_oracle = common::metrics::compute_esr(&oracle_out_f32, &rust_out);
    let snr_rust_vs_oracle =
        neural_amp_modeler_rs::testing::perceptual::compute_snr_db(&oracle_out_f32, &rust_out);
    let esr_cpp_vs_oracle = common::metrics::compute_esr(&oracle_out_f32, &cpp_out);

    println!(
        "[{label}] Rust vs C++: ESR={esr_rust_vs_cpp:.3e}, SNR={snr_rust_vs_cpp:.1} dB | \
         Rust vs f64: ESR={esr_rust_vs_oracle:.3e}, SNR={snr_rust_vs_oracle:.1} dB | \
         C++ vs f64: ESR={esr_cpp_vs_oracle:.3e}"
    );

    assert!(
        esr_cpp_vs_oracle < 1e-12,
        "[{label}] C++ disagrees with f64 oracle: ESR={esr_cpp_vs_oracle:.3e}"
    );
    assert!(
        esr_rust_vs_cpp < 1e-12,
        "[{label}] Rust vs C++ ESR exceedance: {esr_rust_vs_cpp:.3e}"
    );
    assert!(
        snr_rust_vs_cpp > 120.0,
        "[{label}] Rust vs C++ SNR below floor: {snr_rust_vs_cpp:.1} dB"
    );
    assert!(
        esr_rust_vs_oracle < 1e-12,
        "[{label}] Rust vs f64 ESR exceedance: {esr_rust_vs_oracle:.3e}"
    );
    assert!(
        snr_rust_vs_oracle > 120.0,
        "[{label}] Rust vs f64 SNR below floor: {snr_rust_vs_oracle:.1} dB"
    );

    fs::remove_file(&ir_path).ok();
    fs::remove_file(&in_path).ok();
    fs::remove_file(&out_cpp_path).ok();
}

fn run_wav_ir_stereo_parity(ch0_taps: &[f32], ch1_taps: &[f32], sample_rate: u32, label: &str) {
    if !ensure_render_multichannel_compiled() {
        neural_amp_modeler_rs::testing::report_skip(
            &format!("cpp_parity::run_wav_ir_stereo_parity::{label}"),
            "render_multichannel_tool_unavailable",
        );
        return;
    }

    let project_root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let temp_dir = project_root.join("tests/fixtures/.temp_live");
    fs::create_dir_all(&temp_dir).ok();

    let seq = TEST_WAV_SEQ.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    let ir_path = temp_dir.join(format!("ir_stereo_{pid}_{seq}.wav"));
    let in_bin_path = temp_dir.join(format!("in_mc_{pid}_{seq}.bin"));
    let out_bin_path = temp_dir.join(format!("out_mc_cpp_{pid}_{seq}.bin"));

    let wav_bytes = make_test_wav_bytes(2, sample_rate, ch0_taps, Some(ch1_taps));
    fs::write(&ir_path, &wav_bytes).expect("Write stereo IR WAV");

    let stress_signal = generate_stress_signal_v2(sample_rate);
    let frames = 4096.min(stress_signal.len());
    let input = &stress_signal[..frames];

    // Multichannel input: 1 channel, `frames` samples
    write_multichannel_bin(&in_bin_path, &[input.to_vec()]).expect("Write input bin");

    let render_mc = render_multichannel_bin();
    let cpp_res = Command::new(&render_mc)
        .arg(&ir_path)
        .arg(&in_bin_path)
        .arg(&out_bin_path)
        .arg("--chunk")
        .arg("64")
        .output()
        .expect("Execute render_multichannel");
    assert!(
        cpp_res.status.success(),
        "render_multichannel failed for stereo WAV IR: {}",
        String::from_utf8_lossy(&cpp_res.stderr)
    );

    let (cpp_ch, cpp_fr, cpp_out) =
        read_multichannel_bin(&out_bin_path).expect("Read C++ multichannel output");
    assert_eq!(cpp_ch, 2, "C++ channel count must be 2");
    assert_eq!(cpp_fr, frames, "C++ frame count mismatch");

    // Load and build Rust model
    let sys = neural_amp_modeler_rs::SystemSnapshot::capture();
    let pair = neural_amp_modeler_rs::loader::load_and_build_wav_ir(
        &ir_path,
        &sys,
        false,
        neural_amp_modeler_rs::loader::LoadOptions::default(),
    )
    .expect("Failed to load stereo WAV IR in Rust");
    let mut rust_model = pair.model_l.expect("Rust model_l must exist");
    assert_eq!(rust_model.in_channels(), 1);
    assert_eq!(rust_model.num_output_channels(), 2);

    rust_model
        .reset(sample_rate, 64)
        .expect("Model reset failed");
    let mut rust_ch0 = vec![0.0f32; frames];
    let mut rust_ch1 = vec![0.0f32; frames];
    let mut offset = 0;
    while offset < frames {
        let count = 64.min(frames - offset);
        let in_slice = &input[offset..offset + count];
        let mut out0_slice = &mut rust_ch0[offset..offset + count];
        let mut out1_slice = &mut rust_ch1[offset..offset + count];
        rust_model
            .process_multichannel(&[in_slice], &mut [&mut out0_slice, &mut out1_slice])
            .expect("geometry matches");
        offset += count;
    }

    // f64 reference oracle
    let wav_data = neural_amp_modeler_rs::loader::parse_wav_ir(&wav_bytes).expect("parse wav");
    let model_data = neural_amp_modeler_rs::loader::wav_ir_to_model_data(wav_data);
    let input_f64: Vec<f64> = input.iter().map(|&x| x as f64).collect();
    let oracle_out_f64 =
        neural_amp_modeler_rs::testing::reference_oracle::oracle_linear_multichannel(
            &model_data,
            &[input_f64],
        );
    assert_eq!(oracle_out_f64.len(), 2);

    let rust_outputs = [&rust_ch0, &rust_ch1];
    for ch in 0..2 {
        let oracle_ch_f32: Vec<f32> = oracle_out_f64[ch].iter().map(|&x| x as f32).collect();
        let esr_rust_vs_cpp = common::metrics::compute_esr(&cpp_out[ch], rust_outputs[ch]);
        let snr_rust_vs_cpp = neural_amp_modeler_rs::testing::perceptual::compute_snr_db(
            &cpp_out[ch],
            rust_outputs[ch],
        );
        let esr_rust_vs_oracle = common::metrics::compute_esr(&oracle_ch_f32, rust_outputs[ch]);
        let snr_rust_vs_oracle = neural_amp_modeler_rs::testing::perceptual::compute_snr_db(
            &oracle_ch_f32,
            rust_outputs[ch],
        );
        let esr_cpp_vs_oracle = common::metrics::compute_esr(&oracle_ch_f32, &cpp_out[ch]);

        println!(
            "[{label}] ch {ch}: Rust vs C++: ESR={esr_rust_vs_cpp:.3e}, SNR={snr_rust_vs_cpp:.1} dB | \
             Rust vs f64: ESR={esr_rust_vs_oracle:.3e}, SNR={snr_rust_vs_oracle:.1} dB | \
             C++ vs f64: ESR={esr_cpp_vs_oracle:.3e}"
        );

        assert!(
            esr_cpp_vs_oracle < 1e-12,
            "[{label}] ch {ch}: C++ disagrees with f64 oracle: ESR={esr_cpp_vs_oracle:.3e}"
        );
        assert!(
            esr_rust_vs_cpp < 1e-12,
            "[{label}] ch {ch}: Rust vs C++ ESR exceedance: {esr_rust_vs_cpp:.3e}"
        );
        assert!(
            snr_rust_vs_cpp > 120.0,
            "[{label}] ch {ch}: Rust vs C++ SNR below floor: {snr_rust_vs_cpp:.1} dB"
        );
        assert!(
            esr_rust_vs_oracle < 1e-12,
            "[{label}] ch {ch}: Rust vs f64 ESR exceedance: {esr_rust_vs_oracle:.3e}"
        );
        assert!(
            snr_rust_vs_oracle > 120.0,
            "[{label}] ch {ch}: Rust vs f64 SNR below floor: {snr_rust_vs_oracle:.1} dB"
        );
    }

    fs::remove_file(&ir_path).ok();
    fs::remove_file(&in_bin_path).ok();
    fs::remove_file(&out_bin_path).ok();
}

#[test]
#[ignore = "long: C++ parity (spawn NAMCore)"]
fn test_wav_ir_mono_cpp_parity() {
    // Measured: ESR=6.704e-15, SNR=141.7 dB
    let taps: Vec<f32> = (0..32)
        .map(|i| 0.5 * (-0.15 * i as f32).exp() * ((i as f32 * 0.5).cos()))
        .collect();
    run_wav_ir_mono_parity(&taps, 48000, "WAV IR Mono 48kHz Parity");
}

#[test]
#[ignore = "long: C++ parity (spawn NAMCore)"]
fn test_wav_ir_stereo_cpp_parity() {
    // Measured: ch 0: ESR=7.879e-15, SNR=141.0 dB | ch 1: ESR=3.415e-15, SNR=144.7 dB
    let ch0_taps: Vec<f32> = (0..32)
        .map(|i| 0.5 * (-0.12 * i as f32).exp() * ((i as f32 * 0.4).cos()))
        .collect();
    let ch1_taps: Vec<f32> = (0..32)
        .map(|i| -0.4 * (-0.18 * i as f32).exp() * ((i as f32 * 0.6).sin()))
        .collect();
    run_wav_ir_stereo_parity(&ch0_taps, &ch1_taps, 48000, "WAV IR Stereo 48kHz Parity");
}

#[test]
#[ignore = "long: C++ parity (spawn NAMCore)"]
fn test_wav_ir_cross_rate_mismatch_parity() {
    // Measured: Rust loads 48kHz IR and executes cleanly at 44.1kHz operational SR; C++ rejects mismatched SR with exit code 1.
    let ir_sr = 48000;
    let input_sr = 44100;

    let taps: Vec<f32> = (0..32).map(|i| 0.5 * (-0.1 * i as f32).exp()).collect();
    let wav_bytes = make_test_wav_bytes(1, ir_sr, &taps, None);

    let project_root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let temp_dir = project_root.join("tests/fixtures/.temp_live");
    fs::create_dir_all(&temp_dir).ok();

    let seq = TEST_WAV_SEQ.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    let ir_path = temp_dir.join(format!("ir_rate_{pid}_{seq}.wav"));
    let in_path = temp_dir.join(format!("in_rate_{pid}_{seq}.wav"));
    let out_cpp_path = temp_dir.join(format!("out_cpp_rate_{pid}_{seq}.wav"));

    fs::write(&ir_path, &wav_bytes).expect("Write IR WAV");

    let stress_signal = generate_stress_signal_v2(input_sr);
    let frames = 2048.min(stress_signal.len());
    let input = &stress_signal[..frames];
    common::wav::write_wav_f32(&in_path, input, input_sr).expect("Write stress WAV");

    // 1. C++ upstream behavior verification:
    // C++ render checks `if (expectedRate > 0 && std::abs(inputSampleRate - expectedRate) > 0.5) return 1;`
    // and terminates with exit code 1.
    if ensure_render_compiled() {
        let bin = render_bin();
        let output = Command::new(&bin)
            .arg(&ir_path)
            .arg(&in_path)
            .arg(&out_cpp_path)
            .output()
            .expect("Execute render tool");
        assert!(
            !output.status.success(),
            "C++ render tool must reject mismatched sample rates (DEC-02)"
        );
    } else {
        neural_amp_modeler_rs::testing::report_skip(
            "cpp_parity::test_wav_ir_cross_rate_mismatch_parity",
            "render_tool_unavailable",
        );
    }

    // 2. Rust behavior verification (DEC-01 / DEC-02):
    // Rust loader sets `expected_sample_rate = 48000.0`.
    let sys = neural_amp_modeler_rs::SystemSnapshot::capture();
    let pair = neural_amp_modeler_rs::loader::load_and_build_wav_ir(
        &ir_path,
        &sys,
        false,
        neural_amp_modeler_rs::loader::LoadOptions::default(),
    )
    .expect("Rust loader accepts WAV IR");
    assert_eq!(pair.sample_rate, ir_sr);

    let mut rust_model = pair.model_l.expect("Rust model exists");
    // Engine can be reset and run at 44100 Hz safely without crash
    rust_model
        .reset(input_sr, 64)
        .expect("Rust engine reset at operational rate succeeds");
    let mut rust_out = vec![0.0f32; frames];
    rust_model.process(input, &mut rust_out);
    assert!(rust_out.iter().all(|s| s.is_finite()));

    fs::remove_file(&ir_path).ok();
    fs::remove_file(&in_path).ok();
    fs::remove_file(&out_cpp_path).ok();
}

// ── Valid LSTM condition_dsp & 192 kHz LSTM drift diagnostics (F4) ───────────

#[test]
#[ignore = "long: C++ parity (spawn NAMCore)"]
fn test_wavenet_condition_lstm_valid_vs_mismatch_cpp_probe() {
    use neural_amp_modeler_rs::loader::dispatcher::build_model;
    use neural_amp_modeler_rs::loader::nam_json::parse_nam_json;
    use std::path::Path;

    if !ensure_render_compiled() {
        neural_amp_modeler_rs::testing::report_skip(
            "cpp_parity::test_wavenet_condition_lstm_valid_vs_mismatch_cpp_probe",
            "render_tool_unavailable",
        );
        return;
    }

    let bin = render_bin();
    let models_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/models");
    let mismatch_path = models_dir.join("wavenet_condition_lstm.nam");
    let valid_path = models_dir.join("wavenet_condition_lstm_valid.nam");

    let temp_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("target/tmp_parity");
    fs::create_dir_all(&temp_dir).ok();
    let seq = TEST_WAV_SEQ.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    let in_path = temp_dir.join(format!("cond_lstm_in_{pid}_{seq}.wav"));
    let out_mismatch = temp_dir.join(format!("cond_lstm_mismatch_out_{pid}_{seq}.wav"));
    let out_valid = temp_dir.join(format!("cond_lstm_valid_out_{pid}_{seq}.wav"));

    let exc: Vec<f32> = (0..512).map(|i| 0.5 * ((i as f32) * 0.07).sin()).collect();
    common::wav::write_wav_f32(&in_path, &exc, 48_000).expect("write wav");

    // 1. Incompatible fixture (condition_size=3, LSTM out_channels=1): both C++ and Rust reject.
    let res_mismatch = Command::new(&bin)
        .arg(&mismatch_path)
        .arg(&in_path)
        .arg(&out_mismatch)
        .output()
        .expect("run render on mismatch");
    assert!(
        !res_mismatch.status.success(),
        "C++ must reject wavenet_condition_lstm.nam (3 vs 1)"
    );
    let mismatch_stderr = String::from_utf8_lossy(&res_mismatch.stderr);
    assert!(
        stderr_indicates_geometric_rejection(&mismatch_stderr),
        "C++ rejection must carry the condition_size geometric-mismatch diagnostic, got: {mismatch_stderr}"
    );
    let mismatch_json = fs::read_to_string(&mismatch_path).expect("read mismatch");
    let mismatch_data = parse_nam_json(&mismatch_json).expect("parse mismatch");
    assert!(build_model(&mismatch_data).is_err());

    // 2. Compatible fixture (condition_size=3 == LSTM out_channels=3): C++ accepts and renders
    // finite non-zero audio, and so does the Rust loader (exact-match
    // geometry validation, mirroring the C++ construction-time check). Loader
    // acceptance and render equivalence are covered by
    // `static_factory_test::test_wavenet_condition_lstm_policy_and_compatible_composition`;
    // this probe remains ignored and operator-run.
    let res_valid = Command::new(&bin)
        .arg(&valid_path)
        .arg(&in_path)
        .arg(&out_valid)
        .output()
        .expect("run render on valid");
    assert!(
        res_valid.status.success(),
        "C++ must accept wavenet_condition_lstm_valid.nam: {}",
        String::from_utf8_lossy(&res_valid.stderr)
    );
    let (cpp_out, _) = common::wav::read_wav_f32(&out_valid).expect("read valid cpp wav");
    assert_eq!(cpp_out.len(), 512);
    assert!(cpp_out.iter().all(|s| s.is_finite()));
    assert!(cpp_out.iter().any(|&s| s != 0.0));

    let valid_json = fs::read_to_string(&valid_path).expect("read valid");
    let valid_data = parse_nam_json(&valid_json).expect("parse valid");
    use neural_amp_modeler_rs::models::NamModel;
    let mut rust_model = build_model(&valid_data)
        .expect("Rust loader must accept the channel-compatible LSTM condition_dsp model");
    let mut rust_out = vec![0.0f32; exc.len()];
    rust_model.reset(48_000, exc.len()).expect("reset");
    rust_model.process(&exc, &mut rust_out);
    assert!(rust_out.iter().all(|s| s.is_finite()));
    assert!(rust_out.iter().any(|&s| s != 0.0));

    let esr = common::metrics::compute_esr(&cpp_out, &rust_out);
    let snr_db = neural_amp_modeler_rs::testing::perceptual::compute_snr_db(&cpp_out, &rust_out);
    eprintln!("[cpp_parity] wavenet_condition_lstm_valid: ESR={esr:.4e}, SNR={snr_db:.2} dB");
    // Measured: ESR=4.1760e-12, SNR=113.79 dB (512 samples @ 48 kHz, Linux x86-64-v3 vs NAMCore).
    assert!(
        esr < 1e-10,
        "wavenet_condition_lstm_valid C++ vs Rust ESR too high: {esr:.4e} (SNR={snr_db:.2} dB)"
    );
    assert!(
        snr_db > 100.0,
        "wavenet_condition_lstm_valid C++ vs Rust SNR too low: {snr_db:.2} dB (ESR={esr:.4e})"
    );

    fs::remove_file(&in_path).ok();
    fs::remove_file(&out_mismatch).ok();
    fs::remove_file(&out_valid).ok();
}

#[test]
#[ignore = "long: C++ parity 192 kHz LSTM drift (spawn NAMCore + f64)"]
fn test_lstm_192k_long_drift_and_fragmentation_parity() {
    use neural_amp_modeler_rs::loader::dispatcher::build_model;
    use neural_amp_modeler_rs::loader::nam_json::parse_nam_json;
    use neural_amp_modeler_rs::testing::perceptual::compute_snr_db;
    use neural_amp_modeler_rs::testing::reference_oracle::{PrecisionConfig, oracle_forward};
    use sha2::{Digest, Sha256};
    use std::path::Path;

    if !ensure_render_compiled() {
        neural_amp_modeler_rs::testing::report_skip(
            "cpp_parity::test_lstm_192k_long_drift_and_fragmentation_parity",
            "render_tool_unavailable",
        );
        return;
    }

    let bin = render_bin();
    let sha256_of = |path: &Path| -> String {
        let bytes = fs::read(path).expect("read file for sha256");
        let digest = Sha256::digest(&bytes);
        let mut out = String::with_capacity(digest.len() * 2);
        for byte in digest {
            use std::fmt::Write as _;
            write!(&mut out, "{byte:02x}").expect("format sha256");
        }
        out
    };
    let models_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/models");
    let temp_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("target/tmp_parity");
    fs::create_dir_all(&temp_dir).ok();
    let seq = TEST_WAV_SEQ.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();

    let sr = 192_000u32;
    let stress = generate_stress_signal_v2(sr);
    let total = stress.len();
    assert_eq!(total, 960_000);
    let sine: Vec<f32> = (0..total)
        .map(|i| 0.35 * ((i as f32) * 0.015).sin())
        .collect();

    eprintln!(
        "[lstm192] provenance engine_pkg={} render_bin={} render_sha256={} sr={} frames={} blocks=64,irregular=[13,37,128,256] resets=reset_before_each_run prewarm_on_reset=true windows=segments+cumulative_1s_5s",
        env!("CARGO_PKG_VERSION"),
        bin.display(),
        sha256_of(&bin),
        sr,
        total,
    );

    let run_pattern = |m: &mut dyn NamModel, sig: &[f32], pat: &[usize]| -> Vec<f32> {
        let mut out = vec![0.0f32; sig.len()];
        let mut off = 0usize;
        let mut pi = 0usize;
        while off < sig.len() {
            let take = pat[pi % pat.len()].min(sig.len() - off);
            m.process(&sig[off..off + take], &mut out[off..off + take]);
            off += take;
            pi += 1;
        }
        out
    };

    for model_name in ["BossLSTM-1x16.nam", "BossLSTM-2x8.nam"] {
        let mpath = models_dir.join(model_name);
        let json = fs::read_to_string(&mpath).expect("read lstm fixture");
        let md = parse_nam_json(&json).expect("parse lstm fixture");
        eprintln!(
            "[lstm192] model={model_name} sha256={} architecture={}",
            sha256_of(&mpath),
            md.architecture,
        );

        for (stim_name, sig) in [("v2_stress", &stress), ("sine", &sine)] {
            let in_wav = temp_dir.join(format!("lstm192_{model_name}_{stim_name}_{pid}_{seq}.wav"));
            let out_wav = temp_dir.join(format!(
                "lstm192_{model_name}_{stim_name}_out_{pid}_{seq}.wav"
            ));
            common::wav::write_wav_f32(&in_wav, sig, sr).expect("write 192k wav");

            let res = Command::new(&bin)
                .arg(&mpath)
                .arg(&in_wav)
                .arg(&out_wav)
                .output()
                .expect("spawn render 192k");
            assert!(
                res.status.success(),
                "C++ render failed at 192 kHz for {model_name}"
            );
            let (cpp_out, _) = common::wav::read_wav_f32(&out_wav).expect("read 192k cpp wav");

            let mut m = build_model(&md).expect("build rust lstm");
            m.set_prewarm_on_reset(true);
            m.reset(sr, 64).expect("reset 64");
            let rust_64 = run_pattern(&mut *m, sig, &[64]);

            m.reset(sr, 256).expect("reset irreg");
            let rust_irreg = run_pattern(&mut *m, sig, &[13, 37, 128, 256]);
            assert_eq!(
                rust_64, rust_irreg,
                "{model_name} ({stim_name}) @ 192 kHz must be invariant across block sizes and reset"
            );

            let warm = m.prewarm_samples();
            let mut oracle_in = vec![0.0f64; warm];
            oracle_in.extend(sig.iter().map(|&v| f64::from(v)));
            let f64_full = oracle_forward(&md, &oracle_in, &PrecisionConfig::default());
            let f64_sig: Vec<f32> = f64_full[warm..].iter().map(|&v| v as f32).collect();

            let full_snr_cpp = compute_snr_db(&cpp_out, &rust_64);
            let full_snr_f64 = compute_snr_db(&f64_sig, &rust_64);
            let full_snr_cpp_f64 = compute_snr_db(&f64_sig, &cpp_out);
            eprintln!(
                "[lstm192] measured model={model_name} stimulus={stim_name} window=full[0..{total}] warmup={warm} rust_vs_cpp={full_snr_cpp:.2}dB rust_vs_f64={full_snr_f64:.2}dB cpp_vs_f64={full_snr_cpp_f64:.2}dB reset_invariance=bit_exact"
            );
            // Measured (release @ 192 kHz, 960k samples):
            // - BossLSTM-1x16 v2_stress: Rust×C++ SNR=93.11 dB (win[240k..480k] 88.92 dB), Rust×f64=95.90 dB; sine: 109.75 dB / 108.18 dB
            // - BossLSTM-2x8  v2_stress: Rust×C++ SNR=106.43 dB, Rust×f64=105.81 dB; sine: 119.05 dB / 117.35 dB
            assert!(
                full_snr_cpp > 85.0 && full_snr_f64 > 85.0,
                "{model_name} ({stim_name}) @ 192 kHz full SNR regressed: vs_cpp={full_snr_cpp:.2}, vs_f64={full_snr_f64:.2}"
            );
            for &(s, e) in &[
                (0usize, 60_000usize),
                (60_000, 240_000),
                (240_000, 480_000),
                (480_000, 720_000),
                (720_000, 960_000),
            ] {
                let w_cpp = compute_snr_db(&cpp_out[s..e], &rust_64[s..e]);
                let w_f64 = compute_snr_db(&f64_sig[s..e], &rust_64[s..e]);
                let w_cpp_f64 = compute_snr_db(&f64_sig[s..e], &cpp_out[s..e]);
                eprintln!(
                    "[lstm192] measured model={model_name} stimulus={stim_name} window=[{s}..{e}] rust_vs_cpp={w_cpp:.2}dB rust_vs_f64={w_f64:.2}dB cpp_vs_f64={w_cpp_f64:.2}dB"
                );
                assert!(
                    w_cpp > 80.0 && w_f64 > 80.0,
                    "{model_name} ({stim_name}) win[{s}..{e}] SNR regressed: vs_cpp={w_cpp:.2}, vs_f64={w_f64:.2}"
                );
            }
            for secs in 1..=5usize {
                let end = secs * sr as usize;
                let c_rust = compute_snr_db(&rust_64[..end], &cpp_out[..end]);
                let f_rust = compute_snr_db(&rust_64[..end], &f64_sig[..end]);
                let f_cpp = compute_snr_db(&cpp_out[..end], &f64_sig[..end]);
                eprintln!(
                    "[lstm192] measured model={model_name} stimulus={stim_name} window=[0..{end}] ({secs}s) rust_vs_cpp={c_rust:.2}dB rust_vs_f64={f_rust:.2}dB cpp_vs_f64={f_cpp:.2}dB"
                );
            }

            fs::remove_file(&in_wav).ok();
            fs::remove_file(&out_wav).ok();
        }
    }
}

#[test]
#[ignore = "long: C++ parity (spawn NAMCore)"]
fn test_planar_route_and_pipeline_multichannel_cpp_parity() {
    use neural_amp_modeler_rs::common::params::AdaptiveComputeMode;
    use neural_amp_modeler_rs::common::spsc::RtStatusFlags;
    use neural_amp_modeler_rs::dsp::adaptive::AdaptiveCompute;
    use neural_amp_modeler_rs::dsp::gate::{DynamicHysteresis, GateParams};
    use neural_amp_modeler_rs::dsp::oversample::{OversampleEngine, OversampleFactor};
    use neural_amp_modeler_rs::dsp::pipeline::{
        DspPipelineContext, PlanarGeometry, PlanarRoute, StreamingDspBuffers,
        capture_dsp_pipeline_streaming,
    };
    use neural_amp_modeler_rs::dsp::resampler::NamResampler;
    use neural_amp_modeler_rs::dsp::resampling::StreamingResampleBuffer;
    use neural_amp_modeler_rs::testing::perceptual::compute_snr_db;
    use neural_amp_modeler_rs::testing::reference_oracle::oracle_linear_multichannel;

    if !ensure_render_multichannel_compiled() {
        neural_amp_modeler_rs::testing::report_skip(
            "cpp_parity::test_planar_route_and_pipeline_multichannel_cpp_parity",
            "render_multichannel_tool_unavailable",
        );
        return;
    }

    let project_root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let temp_dir = project_root.join("tests/fixtures/.temp_live");
    fs::create_dir_all(&temp_dir).ok();
    let render_mc = render_multichannel_bin();
    let base_stress = generate_stress_signal_v1();
    let frames = 2048usize.min(base_stress.len());
    let base = &base_stress[..frames];

    for fixture_filename in [
        "linear_1x2.nam",
        "linear_2x1.nam",
        "linear_2x2_shared.nam",
        "linear_1x2_fft.nam",
    ] {
        let fixture_path = project_root
            .join("tests/fixtures/models")
            .join(fixture_filename);
        let json_str = fs::read_to_string(&fixture_path).expect("read fixture");
        let model_data = parse_nam_json(&json_str).expect("parse fixture");
        let mut model_planar = build_model(&model_data).expect("build model_planar");
        let in_ch = model_planar.in_channels();
        let out_ch = model_planar.num_output_channels();
        let sr = model_data.sample_rate.unwrap_or(48_000.0) as u32;

        let sig_scale = if fixture_filename.contains("fft") {
            0.01
        } else {
            0.25
        };
        let mut in_channels_f32: Vec<Vec<f32>> = Vec::with_capacity(in_ch);
        for ch in 0..in_ch {
            if ch == 0 {
                in_channels_f32.push(base.iter().map(|&x| x * sig_scale).collect());
            } else {
                in_channels_f32.push(
                    base.iter()
                        .enumerate()
                        .map(|(i, &x)| ((-x * 0.75) + 0.15 * ((i as f32 * 0.03).sin())) * sig_scale)
                        .collect(),
                );
            }
        }

        let seq_id = TEST_WAV_SEQ.fetch_add(1, Ordering::Relaxed);
        let pid = std::process::id();
        let tag = fixture_filename.replace('.', "_");
        let in_bin = temp_dir.join(format!("planar_in_{tag}_{pid}_{seq_id}.bin"));
        let out_bin = temp_dir.join(format!("planar_cpp_{tag}_{pid}_{seq_id}.bin"));
        write_multichannel_bin(&in_bin, &in_channels_f32).expect("write in bin");

        let cpp_res = Command::new(&render_mc)
            .arg(&fixture_path)
            .arg(&in_bin)
            .arg(&out_bin)
            .arg("--chunk")
            .arg("64")
            .output()
            .expect("spawn render_multichannel");
        assert!(
            cpp_res.status.success(),
            "render_multichannel failed for {fixture_filename}: {}",
            String::from_utf8_lossy(&cpp_res.stderr)
        );
        let (cpp_ch, cpp_fr, cpp_out) = read_multichannel_bin(&out_bin).expect("read cpp bin");
        assert_eq!(cpp_ch, out_ch);
        assert_eq!(cpp_fr, frames);

        // 1. PlanarRoute irregular blocks `[13, 37, 64, 127]`
        let max_blk = 127usize;
        let geom = PlanarGeometry::new(in_ch, out_ch).expect("PlanarGeometry");
        let mut route =
            PlanarRoute::new(geom, max_blk, OversampleFactor::Off).expect("PlanarRoute");
        route.prepare_model(&mut model_planar).expect("prepare");
        let mut planar_out = vec![vec![0.0f32; frames]; out_ch];
        let pat = [13usize, 37, 64, 127];
        let status = RtStatusFlags::default();
        let mut off = 0usize;
        let mut pi = 0usize;
        while off < frames {
            let take = pat[pi % pat.len()].min(frames - off);
            let ins: Vec<&[f32]> = in_channels_f32
                .iter()
                .map(|c| &c[off..off + take])
                .collect();
            let mut outs: Vec<&mut [f32]> = planar_out
                .iter_mut()
                .map(|c| &mut c[off..off + take])
                .collect();
            let written = route
                .process_planar(&mut model_planar, &ins, &mut outs, Some(&status))
                .expect("process_planar");
            assert_eq!(written, take);
            off += take;
            pi += 1;
        }
        assert_eq!(status.status_bits.load(Ordering::Relaxed), 0);

        // 2. Pipeline `capture_dsp_pipeline_streaming` @ sr == model_sr (bypass resampler, unity thresholds)
        let mut model_pipe = build_model(&model_data).expect("build model_pipe");
        model_pipe.reset(sr, max_blk).expect("reset pipe");
        let mut resampler = NamResampler::new(sr, sr).expect("resampler");
        let mut stream = StreamingResampleBuffer::new(sr, sr, max_blk).expect("stream");
        let mut os_l = OversampleEngine::new(OversampleFactor::Off, 8192).unwrap();
        let mut os_r = OversampleEngine::new(OversampleFactor::Off, 8192).unwrap();
        let mut active_l = Some(model_pipe);
        let mut active_r = None;
        let mut gate = GateParams::default();
        gate.fade_frames = 0;
        gate.inv_fade_frames = 0.0;
        let mut sil = DynamicHysteresis::new();
        let mut mono_h = DynamicHysteresis::new();
        let mut adaptive = AdaptiveCompute::new(AdaptiveComputeMode::Off);
        let rt_status = RtStatusFlags::default();
        let mut resamp_out_l = vec![0.0f32; 8192];
        let mut resamp_out_r = vec![0.0f32; 8192];
        let mut os_in_l = vec![0.0f32; 8192];
        let mut os_in_r = vec![0.0f32; 8192];
        let mut os_model_l = vec![0.0f32; 8192];
        let mut os_model_r = vec![0.0f32; 8192];
        let mut pipe_out = vec![vec![0.0f32; frames]; out_ch];

        off = 0;
        pi = 0;
        while off < frames {
            let take = pat[pi % pat.len()].min(frames - off);
            let mut blk_l = in_channels_f32[0][off..off + take].to_vec();
            let mut blk_r = if in_ch >= 2 {
                in_channels_f32[1][off..off + take].to_vec()
            } else {
                vec![0.0f32; take]
            };
            let mut process_mono = in_ch == 1;
            let ctx = DspPipelineContext::from_parts(
                &mut resampler,
                &mut os_l,
                &mut os_r,
                &mut active_l,
                &mut active_r,
                1.0,
                1.0,
                &gate,
                &mut sil,
                &mut mono_h,
                -1.0,
                -1.0,
                &mut process_mono,
                &rt_status,
                &mut adaptive,
            );
            let bufs = StreamingDspBuffers::new(
                &mut resamp_out_l,
                &mut resamp_out_r,
                &mut os_in_l,
                &mut os_in_r,
                &mut os_model_l,
                &mut os_model_r,
            );
            let w = capture_dsp_pipeline_streaming(
                &mut blk_l,
                &mut blk_r,
                take,
                ctx,
                &mut stream,
                bufs,
                sr,
            );
            assert_eq!(w, take);
            pipe_out[0][off..off + take].copy_from_slice(&resamp_out_l[..take]);
            if out_ch == 2 {
                pipe_out[1][off..off + take].copy_from_slice(&resamp_out_r[..take]);
            }
            off += take;
            pi += 1;
        }
        assert_eq!(rt_status.status_bits.load(Ordering::Relaxed), 0);

        // 3. f64 oracle + C++ comparison across every output channel
        let oracle_in_f64: Vec<Vec<f64>> = in_channels_f32
            .iter()
            .map(|c| c.iter().map(|&s| s as f64).collect())
            .collect();
        let oracle_out_f64 = oracle_linear_multichannel(&model_data, &oracle_in_f64);

        for ch in 0..out_ch {
            let oracle_f32: Vec<f32> = oracle_out_f64[ch].iter().map(|&v| v as f32).collect();
            let esr_planar_cpp = common::metrics::compute_esr(&cpp_out[ch], &planar_out[ch]);
            let snr_planar_cpp = compute_snr_db(&cpp_out[ch], &planar_out[ch]);
            let esr_pipe_cpp = common::metrics::compute_esr(&cpp_out[ch], &pipe_out[ch]);
            let snr_pipe_cpp = compute_snr_db(&cpp_out[ch], &pipe_out[ch]);
            let esr_pipe_f64 = common::metrics::compute_esr(&oracle_f32, &pipe_out[ch]);
            println!(
                "[Planar/Pipeline {fixture_filename}] ch {ch}: Planar↔C++ ESR={esr_planar_cpp:.3e} SNR={snr_planar_cpp:.1}dB | Pipe↔C++ ESR={esr_pipe_cpp:.3e} SNR={snr_pipe_cpp:.1}dB | Pipe↔f64 ESR={esr_pipe_f64:.3e}"
            );
            assert!(esr_planar_cpp < 1e-12 && snr_planar_cpp > 120.0);
            assert!(esr_pipe_cpp < 1e-12 && snr_pipe_cpp > 120.0);
            assert!(esr_pipe_f64 < 1e-12);
        }

        fs::remove_file(&in_bin).ok();
        fs::remove_file(&out_bin).ok();
    }
}
