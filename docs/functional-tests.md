<!--
SPDX-License-Identifier: Apache-2.0
Copyright (c) 2026 Fábio Henrique de Lima Silva (fhl.bsb@gmail.com) All rights reserved.
-->

# Functional Testing & Human Certification Guide

**Audience:** Developers, QA Engineers, and Human Release Operators working with the `NeuralAmpModeler-rs` DSP engine crate.

---

## 1. Executive Summary & Scope

This guide defines the manual functional verification procedures and the formal human certification protocol for `NeuralAmpModeler-rs`. It establishes the operational protocols for:

1. **Manual Functional Tests (Tiers 1–3):** Targeted verification during development, subsystem integration, and endurance sweeps.
2. **Automated Runner Execution & Receipt Auditing:** Operating [utils/tests-quick.sh](https://github.com/fabiohl/NeuralAmpModeler-rs/blob/main/utils/tests-quick.sh) and [utils/tests-long.sh](https://github.com/fabiohl/NeuralAmpModeler-rs/blob/main/utils/tests-long.sh).
3. **Formal Release Certification:** Producing and verifying the 5 mandatory receipts required to sign off on a release commit.

> [!NOTE]
> For test suite architecture, placement rules, and mathematical oracles, see [testing.md](testing.md). For Criterion performance regression gating and baseline governance, see [benchmarks.md](benchmarks.md). For fixture management and golden vectors, see [fixtures.md](fixtures.md).

### Verification Hierarchy & Cadence

| **Tier / Runner**       | **Scope & Purpose**                                                                                                                                                                                     | **Target Duration**                                | **Execution Cadence**                              |
|:----------------------- |:------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |:-------------------------------------------------- |:-------------------------------------------------- |
| **Static Quality Gate** | 🔍 **Static Analysis & Lints:** Formatting, four-configuration check and Clippy, cross-target Clippy (Linux ARM64/x86_64, macOS ARM64, Windows x64/ARM64), documentation, SPDX, policies, script budget | ~45–124s                                           | Routine developer loop, pre-commit & Receipt #1    |
| **Tier 1 (Manual)**     | ⚡ **Smoke Test:** Sanity checks on model loading, dispatch, and basic inference                                                                                                                        | ~2 min                                             | After modifications to core DSP or loader modules  |
| **Tier 2 (Manual)**     | 🎯 **Feature Verification:** Block-invariance, reset idempotency, DSP stage transitions                                                                                                                 | ~10–15 min                                         | Milestone completion or major feature integration  |
| **Tier 3 (Manual)**     | 🛡️ **Robustness & Stress:** Continuous soak, SPSC burst contention, rate modulation                                                                                                                     | ~20–30 min                                         | Pre-release audits or major engine refactorings    |
| **Agile Quick Runner**  | 🚀 **Agile First-Line QA:** Freshness and non-ignored structural, numerical and parser tests; ignored live C++ comparisons require a separate parity run                                                | ~16–137s (16–22s warm; 91–137s CI; budget ≤ 5 min) | Pre-commit check or local iterative validation     |
| **Long Audit Runner**   | 🔬 **Exhaustive Pre-Release Audit:** Soak, full parity matrix, heap audit, RT deadline (3,102 hosted CI)                                                                                                | ~7–15 min (498s hosted CI)                         | Nightly builds and pre-release human certification |

---

## 2. Host & Environmental Prerequisites

Before executing manual stress scenarios, micro-benchmarks, or pre-release runner certifications, configure the host environment:

1. **CPU Frequency Scaling Governor:**
   Set the scaling governor to `performance` across physical cores to eliminate dynamic throttling, core migration, and timer jitter during real-time deadline tests.

   ```bash
   # Verify governor status across all cores
   cat /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor | sort -u
   # Expected output: performance
   ```

   The test harness probes the governor of the effective benchmark core resolved via `nam_perf_gate pick-core`: (1) explicit `NAM_BENCH_CORE` (if non-empty and not `auto`), (2) the first online isolated core from `/sys/devices/system/cpu/isolated`, (3) the first permitted online CPU from the process affinity mask or `/sys/devices/system/cpu/online`, or (4) `GAP` (unpinned). Invoking `nam_perf_gate pick-core --require-isolated` restricts resolution strictly to online isolated CPUs, returning exit code `3` (`GAP`) when none is configured.

2. **System Load & Thermal Stability:**
   Close resource-intensive background processes, IDE indexers, browsers, and background compilers to prevent scheduling interference.

3. **CPU Affinity (`NAM_BENCH_CORE`):**

   - For timing-sensitive phases, [`tests-long.sh`](https://github.com/fabiohl/NeuralAmpModeler-rs/blob/main/utils/tests-long.sh) and `nam_perf_gate run` pin execution to the core resolved by the `NAM_BENCH_CORE` precedence (see `benchmarks.md` §4).

4. **Upstream Vendor Mirrors:**
   Ensure `third-party/NeuralAmpModelerCore/` is populated and matches the commit pinned in [`variables.env`](https://github.com/fabiohl/NeuralAmpModeler-rs/blob/main/variables.env):

   ```bash
   ./utils/setup-third-party.sh
   ```

5. **Toolchain & Dependency Supply Chain Maintenance:**
   Keep the active Rust toolchain and dependencies synchronized using [`utils/mod-update.sh`](https://github.com/fabiohl/NeuralAmpModeler-rs/blob/main/utils/mod-update.sh):

   ```bash
   ./utils/mod-update.sh
   ```

---

## 3. Manual Functional Verification Matrix (Tiers 1–3)

### 3.1 Tier 1: ⚡ Smoke Tests (High-Yield Verification)

- [ ] **1.1 Model Loading & Inference:** Load a `.nam` (JSON) and a `.namb` (binary) model using `load_and_build_model()`. Call `process()` with a 64-sample buffer of silence. *Expected:* Execution completes without panics; output contains finite floats.
- [ ] **1.2 Static Dispatch Coverage:** Load one model from each supported architecture family (WaveNet A1, WaveNet A2, LSTM, ConvNet, Linear). Process a single block per model. *Expected:* All five architectures instantiate and process successfully.
- [ ] **1.3 Dynamic Model Fallback:** Load a model with non-standard geometry (e.g., custom LSTM dimensions or WaveNet channel counts). *Expected:* Engine dispatches to the appropriate `Dyn` variant and processes valid output.
- [ ] **1.4 Malformed Model Rejection:** Attempt to load a truncated, malformed, or 0-byte file. *Expected:* Returns a strongly typed `Err(LoadError)` with a descriptive `NamErrorCode` without panicking.
- [ ] **1.5 Sample Rate Adaptation:** Load a 48 kHz model. Call `model.reset(44100, 64)`, process a block, then call `model.reset(96000, 64)` and process again. *Expected:* Clean state transition without memory leaks or audio discontinuities.

---

### 3.2 Tier 2: 🎯 Feature & Subsystem Verification

#### Domain 2A: Model & Pipeline Architecture

- [ ] **2A.1 Block-Size Invariance:** Processing identical audio split into `[32 + 32]` samples vs. a single `[64]` sample block yields equivalent output ($< 10^{-7}$ maximum difference). *Verifies:* Accurate receptive-field buffer tracking across block boundaries.
- [ ] **2A.2 Prewarm Determinism:** After `prewarm(n)`, the initial output block is deterministic and free of initialization transients exceeding noise gate thresholds.
- [ ] **2A.3 Reset Idempotency:** Executing `reset()` → `process()` → Output A, followed by `reset()` → `process()` → Output B on the same input produces $A = B$.
- [ ] **2A.4 Container Crossfade:** In a `SlimmableContainer`, trigger a `Full → Lite` profile swap during active audio processing. *Expected:* The target's split prewarm converges with a per-block budget (output stays on the previous member), then a smooth 32 ms linear crossfade without audible clicks; return to the previous member on a following swap.
- [ ] **2A.5 Lock-Free SPSC Model Hot-Swap:** Push a new model via the lock-free SPSC channel while the audio thread runs. *Expected:* Model swap occurs without priority inversion or audio dropouts; the old model is dropped off-RT by the GC thread.
- [ ] **2A.6 A2 Runtime Weight Update and FiLM Override:** On a loaded dense A2 model, apply `update_weights` at a block boundary, then install a precomputed FiLM override on a model with activation-pre FiLM. *Expected:* rejected streams leave coefficients and history untouched; an accepted update keeps history/cursors and is audible immediately (no smoothing); the FiLM override is block-constant and resumes the projection on request; `update_weights` refreshes active FiLM projection weights/biases in place and rejects inactive or mismatched FiLM descriptors with `UnsupportedTopology`.

#### Domain 2B: DSP Pipeline Stages (Gate, Resampler, CabSim)

- [ ] **2B.1 Noise Gate FSM:** Input digital silence → gate triggers fade-out and clamps output to zero. Input signal above threshold → gate smoothly ramps open without overshoot.
- [ ] **2B.2 Oversampling Anti-Aliasing:** Pass a full-scale high-frequency sine sweep through a non-linear WaveNet model at $2\times$ and $4\times$ oversampling. *Expected:* Aliasing suppression meets thresholds in [audio_fidelity_map.md](audio_fidelity_map.md).
- [ ] **2B.3 Native Rate Passthrough:** When host sample rate matches model native rate (e.g., 48 kHz $\to$ 48 kHz), `NamResampler` enters zero-overhead passthrough.
- [ ] **2B.4 Multi-Rate Resampling:** Verify operation across 44.1, 48, 88.2, 96, and 192 kHz. *Expected:* High SNR preservation and clean phase response.
- [ ] **2B.5 CabSim Impulse Response Engine:** Load a standard `.wav` IR into `ConvEngine`. Process audio and verify convolution. Clear the IR and verify clean bypass.
- [ ] **2B.6 Mono Output Mirroring:** Process an identical L/R signal on the normal and streaming entries, with and without cab-sim, non-unity output gain, a closed gate and a stereo→mono transition. *Expected:* the final returned frames satisfy `resamp_out_r == resamp_out_l`, and the monitoring bridge L/R match the same delivered samples; `R` never contains pre-gain, pre-gate or cab-only audio.

#### Domain 2C: RT-Safety & Allocation Watchdog

- [ ] **2C.1 Zero-Allocation Hot-Path:** Build with `--features heap-audit`. Process 10,000 blocks on the audio thread. *Expected:* `CountingAllocator` reports exactly zero heap allocations in `process()`.
- [ ] **2C.2 Denormal Protection (FTZ/DAZ):** Process low-level decaying signals (below $-120\text{ dBFS}$). *Expected:* FTZ/DAZ flags prevent denormal performance penalties.
- [ ] **2C.3 Robustness Against Extreme Floats:** Feed out-of-range ($\pm 100.0$), NaN, or $\pm\infty$ float buffers to `process()`. *Expected:* Soft-clipping/sanitization occurs; zero panics or undefined behavior.
- [ ] **2C.4 Memory Leak Audit:** Repeatedly load and unload 100 models in a loop off-RT. *Expected:* Process RSS stabilizes; zero leaked file descriptors or memory handles.
- [ ] **2C.5 RT Stack Footprint During Crossfade:** Trigger a `Full ↔ Reduced` WaveNet crossfade at 4× oversampling while sampling the callback stack high-water on the target host. *Expected:* the two `buffer_start` snapshots stay in `AdaptiveCompute`, the callback frame stays below the host RT stack contract, and no allocation occurs. If no stack sampler is available, record a GAP; do not infer a value from a different host.
- [ ] **2C.6 Cycle-Clock Calibration and Fallback:** Start the host with TSC calibration enabled and, if possible, with a forced uncalibrated build. *Expected:* the calibrated path performs no syscall in the callback; the uncalibrated path uses a monotonic `Instant` fallback and stays continuous across a late calibration flip.

---

### 3.3 Tier 3: 🛡️ Robustness & Stress Scenarios

- [ ] **3.1 Soak Endurance (10M+ Frames):** Execute continuous inference over $>10$ million frames with randomized block sizes ($16$ to $256$ samples). *Expected:* Zero panics, zero memory drift, strictly finite float output.
- [ ] **3.2 SPSC Command Contention:** Submit 1,000 rapid model-load commands via SPSC while the audio thread processes minimal blocks. *Expected:* Zero dropped commands, GC drains cleanly, audio deadline is maintained.
- [ ] **3.3 Dynamic Sample Rate Modulation:** Dynamically change sample rate every 100 blocks (44.1 $\leftrightarrow$ 48 $\leftrightarrow$ 96 kHz). *Expected:* Resampler ring buffers reinitialize cleanly without memory corruption or output artifacts.
- [ ] **3.4 Extended CabSim Partitioning:** Load extreme-length impulse responses ($2^{20}$ samples). *Expected:* Frequency-domain delay-line (FDL) partitioning allocates only during off-RT setup, retaining zero allocations during processing.

---

### 3.4 Interactive Test Harness Reference

The following pattern illustrates standard manual functional verification:

```rust
use neural_amp_modeler_rs::common::diagnostics::SystemSnapshot;
use neural_amp_modeler_rs::loader::ModelLoader;
use neural_amp_modeler_rs::models::NamModel;
use std::path::Path;

fn verify_model_invariance(model_path: &Path) -> anyhow::Result<()> {
    let sys = SystemSnapshot::capture();
    let mut mp = ModelLoader::from_path(model_path).load(&sys)?;
    let model = mp.model_l.as_mut().expect("Model instance expected");

    let input = vec![0.1f32; 128];
    let sr = 48000;

    // 1. Process as two 64-sample blocks
    let mut out_split = vec![0.0f32; 128];
    model.reset(sr, 128)?;
    model.process(&input[..64], &mut out_split[..64]);
    model.process(&input[64..], &mut out_split[64..]);

    // 2. Process as one contiguous 128-sample block
    let mut out_full = vec![0.0f32; 128];
    model.reset(sr, 128)?;
    model.process(&input, &mut out_full);

    // 3. Verify block-size invariance; non-finite samples must fail before
    // `f32::max` (which ignores NaN) can reduce the difference to zero.
    assert!(
        out_full.iter().chain(&out_split).all(|s| s.is_finite()),
        "non-finite output sample"
    );
    let max_diff = out_full.iter().zip(&out_split)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);

    assert!(max_diff < 1e-7, "Block-size invariance violation: max diff = {max_diff}");
    Ok(())
}
```

---

## 4. Automated Runner Protocols & Artifacts Inventory

> [!IMPORTANT]
> **Operator Delegation Policy:**
> Automated execution of `utils/tests-long.sh`, `nam_perf_gate run --bootstrap-baseline`, and `utils/quality-dashboard.sh --save` is restricted to human operators. These scripts must run on calibrated, isolated machines.

### 4.1 Agile Quick Suite (`utils/tests-quick.sh`)

The quick suite is the primary automated gate for local development (~16–137s measured: 16–22s warm incremental, 64–102s cold/nightly, 91–137s CI across Linux/macOS/Windows; budget ≤ 5 min).

```bash
# Standard local verification (skips missing optional vendor fixtures gracefully)
./utils/tests-quick.sh

# Missing required capabilities and fixtures are recorded in target/logs/skips-<NAM_RUN_ID>.jsonl
# as a GAP (skip-capability:<n>); optional skips (models_nondist* / community_model_absent*)
# are flagged with "optional":true and do not fail --strict. Strict mode belongs to the long suite:
# ./utils/tests-long.sh --strict
```

- **Freshness (`nam_freshness artifacts-hard`):** Verifies golden-artifact freshness and integrity; exit code 3 becomes a `generator-drift` gap (without emitting `PASS` on the same phase), exit code 0 passes, and other nonzero exits fail the run.
- **Tests (`cargo test --locked --features testing,pinned,rt-hardening --no-fail-fast`, Debug):** Runs every non-ignored test target (current `x86_64` Linux baseline: 2,753 passed, 334 ignored; last recorded CI platform runs: 2,508 passed on `aarch64` Linux, 2,494 passed on `aarch64` macOS Apple Silicon, 2,479 passed on `x86_64-pc-windows-msvc`, and 2,490 passed on `aarch64-pc-windows-msvc`; enforced floor `assert_ran_tests` ≥ 2,000), including structural/logic/parser/FSM checks, non-ignored numerical and parity checks, and the `libm_export_guard` symbol gate. Ignored tests are not invoked. For Windows 11 execution via Git Bash and explicit platform gaps, see [testing.md](testing.md#310-windows-11-experimental-validation-explicit-gaps--community-audit-protocol).

**Expected Outcome:**

- Local runs: `RESULT: PASS` or `RESULT: PASS_WITH_GAPS` with exit status 0 (`nam_skips` reads the current run's `target/logs/skips-<NAM_RUN_ID>.jsonl`, or `target/logs/skips.jsonl` when no run id is exported, fail-closed: legitimate absence = 0 skips, `"optional":true` entries do not block, non-optional valid records become `skip-capability:<n>`, and unreadable/directory/malformed/`run_id`-mismatched logs fail the `skips` phase with `target/logs/quick-skips.log`); a failed phase yields `RESULT: FAIL` and exit status 1. Freshness, test/compilation, zero-test, invalid skip evidence, and unexpected-error paths all terminate through `finish`, producing exactly one `RESULT`, the phase `FAIL` with its log path, and the current `target/logs/tests-quick-status.tsv` carrier (a stale carrier is removed at start, and a carrier write failure fails the run).
- The quick suite emits no receipt. Release certification requires `utils/tests-long.sh --strict` with zero gaps and exit status 0 (the quick suite has no strict flag).

---

### 4.2 Long Audit Suite (`utils/tests-long.sh`)

The long audit suite provides exhaustive pre-release validation (~10–13 minutes, 625–749 s measured).

```bash
# Standard nightly audit (tolerates gaps for missing optional fixtures; exit status 0)
./utils/tests-long.sh

# Strict pre-release mode (FAIL-CLOSED: converts any gap or skipped test into exit status 1)
./utils/tests-long.sh --strict
```

- **Preflight Gates:** `preflight-render` (build fingerprint by oracle commit/compiler, wrapper `render_multichannel` cache key, binary smoke, receipt provenance), `preflight-catalog`, `preflight-package`, `preflight-freshness`, and diagnostic `preflight-simd-probe`.

- **8-Phase Battery:** (1) `catch-all` (`phase1`), (2) `soak` (`phase2`), (3) `isa-codegen` (`phase3`), (4) `heap-audit` (`phase4`), (5) `rt-deadline` (`phase5`), (6) `rt-jitter` (`phase6`), (7) `loom` (`phase7`), (8) `perf` (`phase8`). Each phase writes `target/logs/long-<phase>.log` with shell xtrace routed to `target/logs/long-xtrace.log` by `xtrace_side_channel` (`utils/_lib.sh`), so the phase log contains command output only. `heap-audit` passes `--no-fail-fast` before `--` so its three targets (`rt_constraints`, `cabsim_stereo`, `models`) always execute and the aggregated status still fails the phase on any failure.

- **Phase classification precedence:** a timeout (`124`/`137`) or non-zero exit becomes `FAIL` before `PHASE_GAP` is consulted; then an authorized explicit gap is accepted (`no-bench-core` only when the phase ran no tests, `skip-capability:<n>` only after the `catch-all` tests ran, optional-dependency gaps in phases that run no libtest); any other phase required to run tests that executed zero tests is `FAIL`. A `GAP no-bench-core` declared by a phase that still ran its tests is classified by those tests, never by the declared gap.

- **Numeric telemetry:** `target/logs/fidelity-metrics-<NAM_RUN_ID>.jsonl` (exported as `NAM_METRICS_JSONL`) carries ESR/SNR/MR-STFT/MSE rows from the fidelity helpers and `heap_alloc` totals (`scenario`, `allocations`) from `phase4`; it is truncated before `phase1`, isolated per run, and never gates a phase. `target/logs/fidelity-metrics.jsonl` remains only as the fixed fallback for isolated consumers.

- **Quality verdict:** `utils/quality-dashboard.sh --check docs/quality-contract_x86_zen3_laptop.json --fidelity-only` checks fidelity without the performance baseline. The full `--check` remains receipt 5 for release certification.

- **Typed discipline verdicts:** each discipline that uses `_lib.sh` writes `target/logs/<script>-status.tsv` containing five tab-separated columns (`<discipline>\t<verdict>\t<gaps>\t<fails>\t<scope=full|scope=partial>`), where internal gap and failure lists are comma-separated. A partial selection (`--only`) records `scope=partial` without counting as a GAP. `--help` and invalid usage (exit `2`) close through `finish` with exactly one `RESULT:` and do not create `target/logs`, append to `summary.txt`, or overwrite an existing carrier.

- **Receipt Validation:**

  ```bash
  cargo run --locked -p nam-qa --bin nam_long_receipt -- validate --strict --out target/logs/long-audit-receipt.jsonl
  ```

---

### 4.3 Disk Logs & Diagnostic Artifacts Inventory

All test runners persist execution logs under `target/logs/` (and `target/debug-logs/` for debug harnesses):

| File Path                                                       | Generating Component / Phase                      | Diagnostic Contents                                                                                                                                                                                                                                                                                                                                                                    |
|:--------------------------------------------------------------- |:------------------------------------------------- |:-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **`target/logs/summary.txt`**                                   | `emit` in `utils/_lib.sh`                         | Canonical `PHASE:` and `RESULT:` stream accumulated across top-level discipline invocations.                                                                                                                                                                                                                                                                                           |
| **`target/logs/<script>-status.tsv`**                           | `finish` in `utils/_lib.sh`                       | Typed five-column tab-separated discipline carrier `<discipline>\t<verdict>\t<gaps>\t<fails>\t<scope=full`                                                                                                                                                                                                                                                                             |
| **`target/logs/lints-<phase>.log`**                             | `utils/lints.sh`                                  | Per-phase static quality gate logs (`fmt`, `spdx`, `check`, `clippy`, `doc`, `policies`).                                                                                                                                                                                                                                                                                              |
| **`target/logs/quick-freshness.log`**                           | `tests-quick.sh` (`freshness`)                    | `nam_freshness artifacts-hard` output and generator-drift diagnostics.                                                                                                                                                                                                                                                                                                                 |
| **`target/logs/quick-tests.log`**                               | `tests-quick.sh` (`tests`)                        | Full non-ignored `cargo test --features testing,pinned,rt-hardening` output (Debug profile).                                                                                                                                                                                                                                                                                           |
| **`target/logs/skips-<NAM_RUN_ID>.jsonl`**                      | `tests-quick.sh` / `tests-long.sh` / test harness | Per-run typed `report_skip` records (missing C++ oracle, distributable fixtures, non-distributable/community models); verified fail-closed by `nam_skips` (blocking records aggregate into `skip-capability:<n>`, optional ones are flagged `optional:true`, corrupt/unreadable/mismatched logs fail the phase). `target/logs/skips.jsonl` is the fallback when no run id is exported. |
| **`target/logs/long-audit-receipt.<NAM_RUN_ID>.partial.jsonl`** | `tests-long.sh` (staging)                         | Run-scoped staging receipt; published to the canonical name only after `summary`+`validate` succeed on a full run.                                                                                                                                                                                                                                                                     |
| **`target/logs/long-audit-receipt.jsonl`**                      | `tests-long.sh` (Final)                           | Machine-readable structured audit receipt (per-phase JSON entries), published atomically only by a successful full run.                                                                                                                                                                                                                                                                |
| **`target/logs/long-preflight-render.log`**                     | `tests-long.sh` (`preflight-render`)              | C++ reference render build/validation diagnostics.                                                                                                                                                                                                                                                                                                                                     |
| **`target/logs/long-preflight-catalog.log`**                    | `tests-long.sh` (`preflight-catalog`)             | Fixture catalog discovery, SHA-256 manifest checks, and missing fixture diagnostics.                                                                                                                                                                                                                                                                                                   |
| **`target/logs/long-preflight-package.log`**                    | `tests-long.sh` (`preflight-package`)             | Output of `cargo package --locked` (packaging and verify build).                                                                                                                                                                                                                                                                                                                       |
| **`target/logs/long-preflight-freshness.log`**                  | `tests-long.sh` (`preflight-freshness`)           | `nam_freshness` hard-fail freshness verification output.                                                                                                                                                                                                                                                                                                                               |
| **`target/logs/long-preflight-simd-probe.log`**                 | `tests-long.sh` (`preflight-simd-probe`)          | CPU feature bits, OS AVX-512 state, Cargo feature status, and dispatched backend.                                                                                                                                                                                                                                                                                                      |
| **`target/logs/cmake-configure.log`**                           | `utils/ensure_namcore_render.sh`                  | CMake configuration output when compiling C++ `render` CLI.                                                                                                                                                                                                                                                                                                                            |
| **`target/logs/cmake-build.log`**                               | `utils/ensure_namcore_render.sh`                  | Compilation logs for the C++ reference render binary.                                                                                                                                                                                                                                                                                                                                  |
| **`target/logs/long-catch-all.log`**                            | `tests-long.sh` (`catch-all`)                     | Full release suite including ignored tests: parity, multi-SR goldens, proptests, defense/invariants, and the libm export guard.                                                                                                                                                                                                                                                        |
| **`target/logs/long-<phase>-failures.txt`**                     | `tests-long.sh` (failed phase)                    | Diagnostic extract with libtest failure headers, `panicked at` and its message, `failures:`, and `test result: FAILED`; the full log is preserved.                                                                                                                                                                                                                                     |
| **`target/logs/long-soak.log`**                                 | `tests-long.sh` (`soak`)                          | Numerical soak logs, SPSC queue sweeps, and endurance metrics.                                                                                                                                                                                                                                                                                                                         |
| **`target/logs/long-isa-codegen.log`**                          | `tests-long.sh` (`isa-codegen`)                   | `simd_probe` output and `isa_contract` checks.                                                                                                                                                                                                                                                                                                                                         |
| **`target/logs/long-heap-audit.log`**                           | `tests-long.sh` (`heap-audit`)                    | `CountingAllocator` memory interceptor reports verifying zero allocations on RT thread.                                                                                                                                                                                                                                                                                                |
| **`target/logs/fidelity-metrics-<NAM_RUN_ID>.jsonl`**           | `tests-long.sh` (`catch-all`/`heap-audit`)        | Per-run numeric telemetry: fidelity rows (ESR/SNR/MR-STFT/MSE) and `heap_alloc` totals per scenario; truncated before `phase1`, never a gate. `fidelity-metrics.jsonl` remains the fixed fallback.                                                                                                                                                                                     |
| **`target/logs/quality_report.jsonl`**                          | `nam_quality dashboard` (quality phase)           | Typed per-phase quality report (`freshness`, `third_party`, fidelity phases, performance). `observed_records` counts executed test cases for test-backed phases and measured metrics for measurement phases.                                                                                                                                                                           |
| **`target/logs/fidelity_metrics.jsonl`**                        | `nam_quality dashboard` (quality phase)           | Quality fidelity metrics (ESR/SNR/MR-STFT/MSE) consumed by `nam_quality ingest`; the underscore distinguishes it from the long-suite `fidelity-metrics.jsonl` (hyphen).                                                                                                                                                                                                                |
| **`target/logs/long-xtrace.log`**                               | `tests-long.sh` (manual runs)                     | Shell xtrace side-channel for long phases.                                                                                                                                                                                                                                                                                                                                             |
| **`target/logs/long-rt-deadline.log`**                          | `tests-long.sh` (`rt-deadline`)                   | Latency histograms and deadline statistics ($p99 < 1.33\text{ ms}$). High-resolution linear bins (0.5 µs resolution via `LatencyHistogram`).                                                                                                                                                                                                                                           |
| **`target/logs/long-rt-jitter.log`**                            | `tests-long.sh` (`rt-jitter`)                     | Real-time jitter telemetry and thread contention profiles.                                                                                                                                                                                                                                                                                                                             |
| **`target/logs/long-loom.log`**                                 | `tests-long.sh` (`loom`)                          | Loom model-checking state-space exploration logs.                                                                                                                                                                                                                                                                                                                                      |
| **`target/logs/long-perf.log`**                                 | `tests-long.sh` (`perf`)                          | `nam_perf_gate run --check` output.                                                                                                                                                                                                                                                                                                                                                    |
| **`target/logs/regression_phase_receipt.jsonl`**                | `nam_perf_gate` / `nam_quality`                   | Machine-readable performance regression phase receipt integrated fail-closed into the audit summary (enforces `hardware_class` comparability).                                                                                                                                                                                                                                         |
| **`target/logs/regression-check.log`**                          | `nam_perf_gate run --check`                       | Detailed Criterion output and statistical confidence interval results during regression checks (truncated on invocation start).                                                                                                                                                                                                                                                        |
| **`target/logs/remote-simd-receipt.json`**                      | `utils/remote-simd-gate.sh` (`bench`)             | Criterion benchmark audit receipt emitted from native AVX-512 runs when `--skip-bench` is not used.                                                                                                                                                                                                                                                                                    |
| **`target/logs/remote-simd-probe.log`**                         | `utils/remote-simd-gate.sh` (`preflight`)         | `simd_probe` capability output during remote or emulated AVX-512 preflight.                                                                                                                                                                                                                                                                                                            |
| **`target/logs/remote-simd-parity.log`**                        | `utils/remote-simd-gate.sh` (`parity`)            | Detailed parity output comparing AVX2 and AVX-512 execution streams plus `nam_simd_parity` reconciliation summary.                                                                                                                                                                                                                                                                     |
| **`target/logs/remote-simd-unit.log`**                          | `utils/remote-simd-gate.sh` (`avx512-unit`)       | Output of `isa_contract`, `--lib`, and `prop_dot_product_avx512_vs_scalar` executed under `--features avx512`.                                                                                                                                                                                                                                                                         |
| **`target/logs/remote-simd-parity-<NAM_RUN_ID>.jsonl`**         | `utils/remote-simd-gate.sh` (`parity`)            | Per-run structured JSONL records (`NAM_SIMD_PARITY_JSONL`) for the 10 mandatory AVX2 → AVX-512 cases (7 Fast + 3 Standard/HF at 48 kHz) reconciled fail-closed by `nam_simd_parity`.                                                                                                                                                                                                   |
| **`target/logs/remote-simd-bench.log`**                         | `utils/remote-simd-gate.sh` (`bench`)             | Criterion `isa_compare` output and statistical ROI measurements on native AVX-512 hosts.                                                                                                                                                                                                                                                                                               |
| **`target/logs/`**                                              | `utils/quality-dashboard.sh`                      | Structured JSON outputs (receipt, metrics, report) for individual model fidelity and latency benchmarks.                                                                                                                                                                                                                                                                               |
| **`target/parity-vectors/<target>/*.bin`**                      | `nam_parity_vector generate` / CI                 | `NAMPARV1` binary parity vectors containing exact IEEE-754 output samples and provenance headers.                                                                                                                                                                                                                                                                                      |
| **`target/logs/parity/report-*.json`**                          | `nam_parity_vector compare` / CI                  | Detailed forensic JSON reports from pairwise cross-platform bitwise parity comparisons.                                                                                                                                                                                                                                                                                                |
| **`target/debug-logs/<label>-<UTC>-<token>/<label>.log`**       | `utils/debug/repro_oversample_hang.sh`            | Per-invocation isolated execution log and command output under systemd cgroup v2 resource limits (same directory also holds `summary.txt` and `repro_oversample_hang-status.tsv`).                                                                                                                                                                                                     |
| **`target/debug-logs/<label>-<UTC>-<token>/<label>.exit`**      | `utils/debug/repro_oversample_hang.sh`            | Raw exit status code emitted by the wrapped command or systemd scope timeout (`143` on SIGTERM, `137` on SIGKILL).                                                                                                                                                                                                                                                                     |
| **`~/.cache/neural-amp-modeler-rs/crash-*.txt`**                | Runtime Panic Hook                                | Diagnostic crash reports rendered without heap allocations.                                                                                                                                                                                                                                                                                                                            |

---

### 4.4 Developer Diagnostic Harness & Hang Reproduction (`utils/debug/repro_oversample_hang.sh`)

When investigating suspected thread/process hangs or regressions under high contention, developers can isolate execution inside a systemd user scope:

```bash
# General syntax:
./utils/debug/repro_oversample_hang.sh <timeout_seconds> <label> -- <command...>

# Example:
./utils/debug/repro_oversample_hang.sh 15 oversample-test -- \
  cargo test --lib -- "dsp::oversample::oversample_test::test_x2_aliasing_rejection" \
    --ignored --nocapture --test-threads=1
```

- Enforces strict cgroup v2 limits (`KillMode=control-group`, `TimeoutStopSec=5`, `MemoryMax=1G`, `MemorySwapMax=0`, `CPUQuota=100%`, `TasksMax=64`) under a unique explicit `--unit` without `--collect`, with `--expand-environment=no` and `--quiet` (no human banner parsing).
- Kills all descendant processes via `RuntimeMaxSec` on the scope itself (`SIGTERM` then `SIGKILL` after `TimeoutStopSec=5`).
- Proves invocation ownership by recording systemd's own `INVOCATION_ID` (verified 32-hex and distinct from parent) and cgroup path atomically (`set -C`) in the in-scope bash shim before running the command, then verifies `cgroup.procs` right after return and checks structured `systemctl --user show` properties post-run. Never runs global `pgrep`, never inspects mismatched/foreign units as residuals, and never executes non-atomic automatic `systemctl stop` or `reset-failed` (since systemd's CLI/D-Bus mutators address units by name without an atomic invocation-ID compare-and-swap). Proven residual = `FAIL` (`residual-scope-procs`) plus `GAP` (`scope-stop-non-atomic` when owned and active) with safe manual inspection guidance; missing systemd, unsupported flags, identity mismatches, unowned units, or unobservable states emit explicit `GAP`s (`systemd-unavailable`, `scope-expand-env-unsupported`, `scope-quiet-unsupported`, `scope-unowned`, `scope-identity-mismatch`, or `scope-unobservable`).
- Isolates artifacts per invocation under `target/debug-logs/<label>-<UTC>-<token>/` (`<label>.log`, `<label>.exit`, `summary.txt`, and `repro_oversample_hang-status.tsv`, created atomically with `mktemp -d`), preserving concurrent runs with the same label and avoiding races on shared `target/logs/` files.
- Validates clean exit 0 directly with the canonical `ran_tests` helper; a log without a completed Cargo test run becomes the phased GAP `no-tests-ran` (inconclusive, never a false pass).

---

### 4.5 Known Benign Signals (False-Alarm Catalog)

> [!NOTE]
> **Compilation Profile Segregation:**
> To eliminate build cache thrashing across phases with incompatible Cargo feature sets, `utils/tests-long.sh` automatically segregates `CARGO_TARGET_DIR` per profile (`target/long/release`, `target/long/heap-audit`, and `target/long/loom`). Independent logs in `target/logs/` are preserved across runs.

Signals that routinely appear in runner logs but are **expected**; they must not be escalated as defects or regressions. Each row cites the artifact that emits it (paths under `target/logs/` are runtime artifacts, not versioned files).

| Signal (log excerpt)                                                                                 | Emitting artifact                                                                                            | Why it is benign                                                                                                                                                                                                                                                                                                                                                                                                                                                                       | Correct action                                                                                                                                                 |
|:---------------------------------------------------------------------------------------------------- |:------------------------------------------------------------------------------------------------------------ |:-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |:-------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `isa_parity_cross_isa: SKIP_CAPABILITY`; `remote-simd-parity-<NAM_RUN_ID>.jsonl` absent              | `target/logs/long-catch-all.log`, `target/logs/quality_report.jsonl`, `target/logs/long-audit-receipt.jsonl` | The local CPU lacks AVX-512; cross-ISA parity is a **separate** remote/emulated gate, not a local-coverage gap.                                                                                                                                                                                                                                                                                                                                                                        | Confirm `utils/remote-simd-gate.sh` ran separately; do not read the local skip as a failure.                                                                   |
| `avx512_opt_in_not_run` (receipt gap)                                                                | `target/logs/long-preflight-simd-probe.log`, `target/logs/long-audit-receipt.jsonl`                          | AVX-512 is an opt-in Cargo feature (`--features avx512`); the default runner never compiles it.                                                                                                                                                                                                                                                                                                                                                                                        | Expected on a default run; only a scheduled `--features avx512` run covers it.                                                                                 |
| `[RECEIPT] status=CHARACTERIZED label=…-saturate-N … violations=… cs_invol=…`                        | `target/logs/long-rt-jitter.log`                                                                             | Saturation stress is a **CHARACTERIZATION** ("environmental characterization, NOT a deadline gate"); `status=CHARACTERIZED` means the harness completed, not that jitter passed. Under unpinned saturation (`pinned=false`), thread preemption by the Linux scheduler causes high `cs_invol` and tail latency spikes (~2.8–3.2 ms); under pinned saturation (`pinned=true`, `NAM_BENCH_CORE=N`), `exact_max` stays ~195–258.5 µs ($p99 \approx 169.5\ \mu\text{s}$) with 0 violations. | Read `violations=` and `cs_invol`; never treat the receipt token as a deadline assertion under unpinned execution.                                             |
| `… has been running for over 60 seconds`                                                             | `target/logs/quick-tests.log`, `target/logs/long-catch-all.log`, `target/logs/long-soak.log`                 | Long-running tests (soak, block-invariance, deterministic-energy); the default test runner prints this after 60 s.                                                                                                                                                                                                                                                                                                                                                                     | Informational only; not a hang — wait for completion.                                                                                                          |
| `Found N outliers among 100 measurements (x%)`                                                       | `target/logs/regression-check.log`                                                                           | Criterion reports high-severity sampling outliers; the regression verdict uses the median delta and p-value, not the outlier banner.                                                                                                                                                                                                                                                                                                                                                   | Read Δ median and p; ignore the outlier count.                                                                                                                 |
| `[BOOTSTRAP] ⚠ This operation must be performed by a human operator.`                                | `nam_perf_gate run --bootstrap-baseline` output (`target/logs/regression-check.log`)                         | Baseline bootstrap is operator-only by governance (§5.2); AI runs are forbidden from it.                                                                                                                                                                                                                                                                                                                                                                                               | Do not run `--bootstrap-baseline`; report and wait for the operator.                                                                                           |
| `RT_WaveNet_Lite_CH12` `+8.56%` (`p=0.04`) — `Change within noise threshold.`                        | `target/logs/regression-check.log`                                                                           | Sub-threshold variance band under ambient/thermal noise; the effective `noise_threshold` classifies it as non-significant.                                                                                                                                                                                                                                                                                                                                                             | Re-measure on an isolated pinned core before treating as a regression; never bootstrap a baseline to silence it.                                               |
| `[JIT_PINS] pinned=false` / `pinned=false` in rt-jitter receipts; P50 ≈ 98 µs vs rt-deadline ≈ 45 µs | `target/logs/long-rt-jitter.log`                                                                             | Jitter runs in the generic multi-core environment unless `NAM_BENCH_CORE` is exported to an isolated CPU; under unpinned saturation, Linux CFS preemption generates high involuntary context switches (`cs_invol > 0`), which is purely environmental and never an engine regression.                                                                                                                                                                                                  | Ensure `NAM_BENCH_CORE` is set or run via `tests-long.sh` for pinned isolation where the DSP thread runs on the bench core and workers on the remaining cores. |
| `WARN: baseline git dirty state differs` / `WARN: baseline Cargo.lock SHA-256 differs`               | `nam_perf_gate run --check` / `verdict` (`target/logs/regression-check.log`)                                 | Audit-only fingerprint notices when comparing a working tree or lockfile revision against a previously recorded baseline commit; hardware and environment comparability invariants still pass.                                                                                                                                                                                                                                                                                         | Informational across distinct commits; ensure working tree is clean (`dirty=false`) when certifying a release (§5).                                            |
| `known_gap:condition_lstm_rejected_by_both`                                                          | `target/logs/long-catch-all.log`                                                                             | The `wavenet_condition_lstm.nam` fixture (LSTM `condition_dsp` with 1 output channel vs `condition_size` 3) is refused by **both** engines by design (Rust exact-match geometry validation; C++ construction-time check) — see [`cpp_parity_map.md`](cpp_parity_map.md) §7.5. Channel-compatible LSTM conditioners (`out_channels == condition_size`) load through the production loader.                                                                                              | A declared gap, not a pass and not a defect; keep it declared in receipts.                                                                                     |

---

### 4.6 Remote SIMD Gate & ISA Parity Protocol (`utils/remote-simd-gate.sh`)

The AVX-512 backend (`src/math/common/avx512/`, plus AVX-512 kernels under `src/math/`) provides opt-in mathematical acceleration (`--features avx512`). Because production execution defaults to single-precision `f32` on the AVX2 (`x86-64-v3`) architecture, AVX-512 is maintained as an opt-in research path. Cross-ISA parity ensures mathematical equivalence between AVX-512 kernels and the AVX2 golden reference.

#### 1. Execution Modes and Topology Invariants

- **Native AVX-512 Hardware:**
  On machines equipped with native AVX-512 hardware (AMD Zen 4/5, Intel Xeon / Sapphire Rapids), invoking `utils/remote-simd-gate.sh` executes the full suite:

  ```bash
  utils/remote-simd-gate.sh [--out target/logs/remote-simd-receipt.json]
  ```

  1. `preflight`: Verifies CPU capability via `simd_probe` (`avx512f` and `avx512vl`).
  2. `parity`: Compiles with `--features avx512` and executes `isa_parity` across all neural topologies with forced ISA overrides, asserting mathematical output parity against AVX2.
  3. `avx512-unit`: Compiles with `--features testing,avx512` and executes `isa_contract`, `--lib` (default and `avx512 --include-ignored` math sweeps), and `prop_dot_product_avx512_vs_scalar`.
  4. `bench`: Executes Criterion comparison benchmarks (`isa_compare`) and evaluates whether SKUs achieve the contractual $\ge 12\%$ ROI threshold ($p < 0.05$) via `nam_remote_simd_receipt`.

- **Intel SDE Emulation Mode:**
  On development machines lacking AVX-512 hardware, the full cross-ISA mathematical parity matrix can be validated under the Intel Software Development Emulator:

  ```bash
  utils/remote-simd-gate.sh --sde
  ```

  This automatically configures the runner (`sde64 -spr --`), executes the complete mathematical parity verification, and skips Criterion benchmarks to eliminate emulation timing artifacts.

- **Probe & Telemetry Mode (`--check-only`):**
  Used during automated preflight or developer sanity checks:

  ```bash
  utils/remote-simd-gate.sh --check-only
  ```

  If AVX-512 is absent and SDE is not configured, the script deterministically emits `PHASE: preflight GAP avx512-not-detected` and exits with code 0 (`RESULT: PASS_WITH_GAPS`), ensuring zero false negatives on standard `x86-64-v3` workstations.

#### 2. Fixture Catalog Classification & Hygiene

To maintain strict hygiene across public checkouts, the fixture catalog (`src/testing/catalog/mod.rs`) partitions models and goldens:

- **`RequiredLocal`:** Standard models committed to repository git history (`tests/fixtures/models/*.nam`). Their absence hard-fails the preflight gate.
- **`OptionalExternal`:** Proprietary community models (`EVH-5150-Lite.nam`, `APP-EVH-Stealth100-Dialled-xSTD.nam`, `Boss BD-2 H2O Mod T-12_00 G-12_00.nam`, `SLAMMIN_MARSHALL_J45_VN9_TREBLEBOOSTER_P4_C.nam`). When absent in clean developer clones, `catalog_preflight` gracefully classifies them as `MISSING-OPTIONAL` / `SKIP-CAPABILITY`, allowing `catalog_preflight` to pass cleanly with exit code 0 (`PASS`).
- **Typed skip evidence:** tests that need an absent optional model (`nondist_validation`, `nam_infer_test::test_community_models_inference`) call `neural_amp_modeler_rs::testing::report_skip` with reasons `models_nondist_absent`, `models_nondist_empty`, or `community_model_absent:<file>`. The record lands in the current run's `target/logs/skips-<NAM_RUN_ID>.jsonl` (or `target/logs/skips.jsonl` without a run id); blocking records become a `skip-capability:<n>` gap, while the three documented optional reasons are non-blocking under the long `--strict` and remain counted in the receipt. A missing model is never a silent `PASS`.

---

## 5. Release Certification Protocol (5 Mandatory Receipts)

A build is certified for release only when **all five mandatory receipts** are produced and verified against the **same clean git commit hash**.

### 5.1 The Five Mandatory Receipts

| #   | Receipt / Carrier Artifact                                                                | Generating Command                                                              | Execution Flags / Env                                    | Blocking Criteria                                                                                                                                                              |
|:---:|:----------------------------------------------------------------------------------------- |:------------------------------------------------------------------------------- |:-------------------------------------------------------- |:------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| 1   | `target/logs/lints-status.tsv`                                                            | `utils/lints.sh`                                                                | Canonical execution                                      | Exit 0; `RESULT: PASS (<N>s) fails=none gaps=none`; zero compiler/clippy/rustdoc warnings; SPDX and anti-pattern policies green.                                               |
| 2   | `target/logs/tests-quick-status.tsv`                                                      | `utils/tests-quick.sh`                                                          | Canonical execution                                      | Exit 0; `RESULT: PASS (<N>s) fails=none gaps=none`; zero blocking gaps in the current run's `target/logs/skips-<NAM_RUN_ID>.jsonl`.                                            |
| 3   | `target/logs/long-audit-receipt.jsonl`                                                    | `utils/tests-long.sh --strict`                                                  | `--strict`                                               | Exit 0; `RESULT: PASS (<N>s) fails=none gaps=none`; `gaps: []`; receipt validated via `nam_long_receipt validate --strict`.                                                    |
| 4   | `target/logs/regression_phase_receipt.jsonl`                                              | `nam_perf_gate run --check`                                                     | Pre-approved baseline (see §5.2)                         | Exit 0; machine regression verdict `PASSED` (`nam_perf_gate verdict` over Criterion `change/estimates.json`) against a pre-approved baseline.                                  |
| 5   | `docs/quality-contract_x86_zen3_laptop.json` + `target/logs/quality-dashboard-status.tsv` | `utils/quality-dashboard.sh --check docs/quality-contract_x86_zen3_laptop.json` | `docs/quality-contract_x86_zen3_laptop.json` (committed) | Exit 0; `RESULT: PASS (<N>s) fails=none gaps=none`; all audio fidelity envelopes (ESR/SNR/MR-STFT) and `f64`-oracle checks satisfied; `regression_gate` is not `NOT_VERIFIED`. |

> [!IMPORTANT]
> **Same-Commit Binding:** All five receipts must be produced on the **exact same clean git commit**. The release record (§6) binds them together with their SHA-256 digests. Receipts produced on dirty working trees or across different revisions are invalid.

### 5.2 Baseline Bootstrap Governance

`nam_perf_gate run --bootstrap-baseline` and `utils/quality-dashboard.sh --save` are **independent ceremonies** executed exclusively by a human operator:

- **Distinct Producer Commit:** The performance baseline must be generated and approved on an earlier reference commit. Running `--check` immediately after `--bootstrap-baseline` on the same commit being certified only demonstrates self-consistency, not the absence of regressions.
- **Controlled Hardware:** Baselines must be generated on isolated machines with the CPU governor set to `performance` and background contention eliminated.
- **Intentional Updates Only:** Baselines and contracts are updated only when performance shifts or algorithmic changes are intentional, verified, and documented.

#### Step-by-Step Operator Baseline Procedure

1. **Host & Isolation Pre-Check:**
   Ensure isolated cores are online and the CPU governor is set to `performance`:

   ```bash
   cat /sys/devices/system/cpu/isolated          # must return isolated cores, e.g., 8-9
   cat /sys/devices/system/cpu/cpu8/cpufreq/scaling_governor  # must be 'performance'
   ```

2. **Checkout Approved Reference Commit:**
   Switch to the clean, approved reference commit (distinct from the release candidate):

   ```bash
   git checkout <approved-reference-sha>
   git status --porcelain                        # must be empty
   ```

3. **Bootstrap Baseline:**
   Run the performance gate to establish the baseline fingerprint:

   ```bash
   cargo run --locked --release -p nam-qa --bin nam_perf_gate -- run --bootstrap-baseline
   ```

   Verify that `.performance-baselines/baseline-fingerprint.json` is generated.

4. **Self-Consistency Check:**
   Validate that the baseline passes self-consistency on the reference commit:

   ```bash
   cargo run --locked --release -p nam-qa --bin nam_perf_gate -- run --check
   ```

5. **Record Reference SHA:**
   Record the reference commit SHA, machine topology, and baseline date in the release certification record (§6).

### 5.3 Human Certification Checklist

- [ ] Working tree is clean on the target commit (`git status --porcelain` is empty).
- [ ] **Receipt 1 (`target/logs/lints-status.tsv`):** `utils/lints.sh` passes with `RESULT: PASS` and zero warnings across `target/logs/lints-*.log`.
- [ ] **Receipt 2 (`target/logs/tests-quick-status.tsv`):** `utils/tests-quick.sh` passes with `RESULT: PASS` and zero blocking gaps.
- [ ] **Receipt 3 (`target/logs/long-audit-receipt.jsonl`):** `utils/tests-long.sh --strict` passes with `RESULT: PASS` and `gaps: []`.
- [ ] **Receipt 4 (`target/logs/regression_phase_receipt.jsonl`):** `nam_perf_gate run --check` passes (`PASSED`) against an approved baseline from a distinct reference commit.
- [ ] **Receipt 5 (`docs/quality-contract_x86_zen3_laptop.json` + `target/logs/quality-dashboard-status.tsv`):** `utils/quality-dashboard.sh --check docs/quality-contract_x86_zen3_laptop.json` validates all fidelity and latency envelopes (`RESULT: PASS`).
- [ ] SHA-256 digests and run identifiers are archived in the release record.

---

## 6. Human Pre-Release Certification Record Template

When certifying a release candidate, complete and archive the following record:

```markdown
### Release / Audit Certification Record

- **Date (UTC):** YYYY-MM-DD HH:MM:SS
- **Operator Name:** Fábio Henrique de Lima Silva
- **Git Commit:** <commit-sha> (clean working tree required)
- **Rustc Version:** rustc X.Y.Z (Edition 2024)
- **CPU Model:** <lscpu summary>
- **CPU Governor:** performance
- **Baseline Producer Commit:** <commit-sha of approved performance baseline>

#### The Five Mandatory Receipts (same clean commit):
- [ ] **Receipt 1 — lints:** `target/logs/lints-status.tsv` (`RESULT: PASS`, `fails=none`, `gaps=none`). Digest: <sha256>
- [ ] **Receipt 2 — tests-quick:** `target/logs/tests-quick-status.tsv` (`RESULT: PASS`, `fails=none`, `gaps=none`). Digest: <sha256>
- [ ] **Receipt 3 — tests-long:** `target/logs/long-audit-receipt.jsonl` validated via `nam_long_receipt validate --strict` (`RESULT: PASS`, `gaps: []`). Digest: <sha256>
- [ ] **Receipt 4 — perf-check:** `target/logs/regression_phase_receipt.jsonl` (`PASSED`, exit 0 against pre-approved baseline). Digest: <sha256>
- [ ] **Receipt 5 — quality-dashboard:** `docs/quality-contract_x86_zen3_laptop.json` + `target/logs/quality-dashboard-status.tsv` verified via `utils/quality-dashboard.sh --check docs/quality-contract_x86_zen3_laptop.json` (`RESULT: PASS`, all fidelity and latency envelopes passed). Digest: <sha256>

#### Final Release Verdict:
[ APPROVED FOR RELEASE / REJECTED ]
```
