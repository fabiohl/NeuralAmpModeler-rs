<!--
SPDX-License-Identifier: Apache-2.0
Copyright (c) 2026 Fábio Henrique de Lima Silva (fhl.bsb@gmail.com) All rights reserved.
-->

# Test Architecture

This document defines the organization, execution tiers, and validation principles of the test and static defense suite for `NeuralAmpModeler-rs`. The executable code (`tests/`, `src/**/*_test.rs`) and typed receipts are the primary source of truth.

> [!NOTE]
> **Document Scope & Hierarchy:**
>
> - **Static Analysis & Quality Defense:** Static validation across all feature axes, Clippy, doc-tests, and policy checks via [utils/lints.sh](https://github.com/fabiohl/NeuralAmpModeler-rs/blob/main/utils/lints.sh) (§2).
> - **Functional & Correctness Architecture:** Automated test architecture, feature gating, execution phases, and oracle validation via [utils/tests-quick.sh](https://github.com/fabiohl/NeuralAmpModeler-rs/blob/main/utils/tests-quick.sh) and [utils/tests-long.sh](https://github.com/fabiohl/NeuralAmpModeler-rs/blob/main/utils/tests-long.sh) (§3–§6).
> - **Manual Testing & Human Release Certification:** Step-by-step developer functional verification (Tiers 1–3) and the 5-receipt human release certification protocol reside in [functional-tests.md](functional-tests.md).
> - **Performance Regression Gates:** The statistical Criterion benchmarking wall and baseline governance reside in [benchmarks.md](benchmarks.md).
> - **Fixtures & Golden Vectors:** Ground-truth vector generation, model resolution order, and hash manifests reside in [fixtures.md](fixtures.md).
> - **Acoustic & Perceptual Validation:** Metric formulations (ESR, SNR, MR-STFT, THD+N) and perceptual calibration thresholds reside in [perceptual_validation.md](perceptual_validation.md).

---

## 1. Crate Features Taxonomy

The `NeuralAmpModeler-rs` crate defines several features in [Cargo.toml](../Cargo.toml) to configure runtime targets, test capabilities, and diagnostic facilities:

| Feature Name             | Default | Description                             | Active Scope & Modules                                                                                                                                                                                                                                                     |
|:------------------------ |:-------:|:--------------------------------------- |:-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **`testing`**            | No      | Test utilities, signals & generators    | [src/testing/](../src/testing/), CLI binaries (`nam_golden_catalog`, `nam_freshness`, `nam_long_receipt`, etc.)                                                                                                                                                            |
| **`heap-audit`**         | No      | Memory allocation interceptor           | [src/common/alloc_audit.rs](../src/common/alloc_audit.rs), [tests/rt_constraints/](https://github.com/fabiohl/NeuralAmpModeler-rs/blob/main/tests/rt_constraints) heap checks                                                                                              |
| **`pinned`**             | No      | Harness for pinned long-test targets    | [tests/rt_pinned.rs](https://github.com/fabiohl/NeuralAmpModeler-rs/blob/main/tests/rt_pinned.rs), [tests/soak_pinned.rs](https://github.com/fabiohl/NeuralAmpModeler-rs/blob/main/tests/soak_pinned.rs); enabled only by `utils/tests-long.sh` and `utils/tests-quick.sh` |
| **`fft-radix4-planner`** | No      | Radix-4 FFT benchmark planner           | [benches/fft_radix4_bench.rs](../benches/fft_radix4_bench.rs) (Radix-4 DIT FFT planning routines)                                                                                                                                                                          |
| **`avx512`**             | No      | Research/measurement AVX-512 kernels    | [src/math/activations/](../src/math/activations/), SIMD dispatch tables                                                                                                                                                                                                    |
| **`rt-hardening`**       | No      | Real-time OS host tuning (Linux, macOS) | [src/rt_hardening/](../src/rt_hardening/) (Linux: THP, mlockall, SCHED_FIFO, DAZ/FTZ, IRQ affinity; macOS: QoS, time constraint, mlock_region, workgroups)                                                                                                                 |
| **`on-demand`**          | No      | Internal developer diagnostics          | Internal-only fixture generation and profiling harnesses (never enabled by CI or published test instructions)                                                                                                                                                              |

**Feature isolation.** `testing` exposes APIs; it does not arm them. Enabling
`testing` in a consumer or integration-test build keeps the production crash
directory (only a `cfg(test)` engine build uses `target/test_crashes`), leaves
`DISABLE_GATE` off until a caller stores `true`, and leaves A2 diagnostics
inert until `enable_diagnostics` is called. Tests that need an isolated crash
directory set `NAM_CRASH_DIR` explicitly. `tests/feature_surface.rs` pins these
properties, and `tests/public_api_compat.rs` pins the public enum wire names
and diagnostic codes that downstream hosts may persist.

Gate-by-gate inventory of every `cfg` and feature that shapes the public surface, the two-level AVX-512 gate (`avx512` + `nam_avx512`), docs.rs badges, and the verification status per target lives in [feature-cfg-matrix.md](feature-cfg-matrix.md).

Internal workspace support members (`publish = false` in [Cargo.toml](../Cargo.toml)): `tools/qa` (`nam-qa`, housing off-RT QA binaries) and `tools/preflight` (`nam-preflight`, compiling on the safe baseline without `x86-64-v3` requirements).

---

## 2. Static Analysis & Quality Defense (`utils/lints.sh`)

[`utils/lints.sh`](https://github.com/fabiohl/NeuralAmpModeler-rs/blob/main/utils/lints.sh) is the **static first line of defense** of the project. It runs quickly (~45 seconds) and acts as an uncompromising quality gate that developers should execute regularly during active coding, before staging any commit, and as Receipt #1 in formal release certification.

Unlike test runners, `lints.sh` does not evaluate numerical audio outputs. Instead, it statically proves compilation cleanliness, zero-warning compliance, documentation hygiene, and policy conformance across the entire feature matrix.

### 2.1 Verification Phases (8 Categories, 11 Emitted Phases)

1. **Formatting (`fmt`):** Runs `cargo fmt --all`, or `cargo fmt --all -- --check` when `CI=true`.
2. **Compilation (`check`):** Runs `cargo check --locked --workspace --all-targets` with four configurations: defaults; `--no-default-features`; `--all-features`; and `--no-default-features --features testing,heap-audit,fft-radix4-planner,rt-hardening`.
3. **Clippy (`clippy`):** Runs the same four configurations with `-D warnings`.
4. **Cross-target Clippy (`clippy-aarch64` / `clippy-x86_64`, `clippy-win-x64`, `clippy-win-arm64`, `clippy-macos-arm64`):** Requires the opposite Linux architecture target (`aarch64-unknown-linux-gnu` on `x86_64` hosts; `x86_64-unknown-linux-gnu` on `aarch64` hosts), the Windows targets (`x86_64-pc-windows-msvc` and `aarch64-pc-windows-msvc`), and the macOS target (`aarch64-apple-darwin`), running `cargo clippy --locked --lib --target <cross_target> -- -D warnings`, `cargo clippy --locked --workspace --lib --bins --target <cross_target> -- -D warnings`, and `cargo clippy --locked -p nam-preflight --all-targets --target <cross_target> -- -D warnings` (the Darwin target runs the library lint). When a cross target is not installed, that phase records a typed `GAP` (`<phase>:target-not-installed`) instead of `PASS`.
5. **Documentation (`doc`):** Runs `cargo doc --locked --no-deps --all-features` with rustdoc warnings denied. Doc-tests belong to the test runner, not this phase.
6. **SPDX (`spdx`):** Checks all tracked and non-ignored untracked `.rs`, `.sh`, `.py`, `build.rs`, and `Cargo.toml` files (`git ls-files --cached --others --exclude-standard`, skipping unstaged deletions) for an accepted SPDX identifier. Enumeration failures, an empty enumeration, and `grep` errors fail the phase; only files that were inspected and lack the identifier are reported as missing.
7. **Policies (`policies`):** Checks `tests/common/` (including the no-`#[test]` rule and comment placement), `#[ignore]` reason discipline (`[STATUS] SKIP_` / `// on-demand:`), lint-suppression comments (across tracked and non-ignored untracked `.rs` files, skipping unstaged deletions), `doc(cfg)` features, the README MSRV, version consistency, host neutrality of `src/`, `docs/` and `README.md`, absence of private governance references, and no `Sprint` labels: every `NeuralAmpModeler-rs = …` install snippet in `README.md` and `src/lib.rs` must match the major.minor of `Cargo.toml`, and the first `CHANGELOG.md` header must match the full version, or be `## [Unreleased]` while an approved SemVer-major bump is pending (the cargo version stays unchanged until the release bump).
8. **Script budget (`script-budget`):** Checks declared line budgets for shell scripts in `utils/` and `tests/fixtures/`.

`utils/_lib.sh` is pure when sourced: it defines variables and helpers only and never changes the caller's working directory. Creating `target/logs`, resetting `summary.txt` for a new pre-exported `NAM_RUN_ID` (a locally generated id only accumulates and prints a `RUN: <id>` marker line), and removing the discipline's stale `*-status.tsv` carrier happen exclusively in `lib_init`, which every discipline script calls after parsing `-h/--help` and validating arguments via `usage_fail` — including `tests-long.sh`, which is Class B. `--help` and an invalid flag close through `finish` in a non-persistent mode: exactly one `RESULT:` is printed, but no directory is created, `summary.txt` is not appended, and the previous carrier is left intact. Consequently `./utils/<script>.sh --help` or an invalid flag never creates directories or destroys previous evidence. `tests-long.sh` also defers its optional `kernel.perf_event_paranoid` elevation (and the restore trap) until after argument and phase validation, so help and invalid invocations have zero privileged side effects.

### 2.2 Developer Usage & Flags

```bash
# Standard interactive execution
./utils/lints.sh
```

### 2.3 docs.rs Parity Check (Opt-in, Nightly)

The crate page published by docs.rs is rendered by **nightly** rustdoc with `--cfg docsrs`. Documentation diagnostics that only nightly reports — broken intra-doc links, redundant explicit link targets, and missing `doc(cfg(feature = "..."))` seals — are invisible to the stable `lints.sh` gate (§2.1, phase 5). [utils/docsrs-check.sh](https://github.com/fabiohl/NeuralAmpModeler-rs/blob/main/utils/docsrs-check.sh) mirrors the docs.rs configuration to catch those regressions before publishing.

```bash
# Opt-in: requires an isolated nightly toolchain (never part of the stable gates)
./utils/docsrs-check.sh
```

The script exports `DOCS_RS=1` and `RUSTDOCFLAGS="--cfg docsrs -D warnings"`, derives the feature scope and all target triples from `package.metadata.docs.rs` in [Cargo.toml](../Cargo.toml) (`x86_64-unknown-linux-gnu`, `x86_64-pc-windows-msvc`, `aarch64-apple-darwin`, `aarch64-unknown-linux-gnu`, `aarch64-pc-windows-msvc`), and runs `cargo +nightly doc --locked --lib --no-deps --target <target>` (`--lib` mirrors the docs.rs build) for every installed nightly target. Missing nightly targets record a typed `GAP` (`docsrs-<target>:target-not-installed`) and yield `RESULT: PASS_WITH_GAPS` (exit `0`) rather than failing silently or overclaiming coverage. Note that `cargo clippy` (`lints.sh`) does **not** invoke `rustdoc`. In CI, `ubuntu-26.04` and `ubuntu-26.04-arm` run stable host `cargo doc` through `utils/lints.sh`, `macos-latest` runs native `cargo doc --locked --lib --no-deps --all-features`, and the `windows` matrix runs the same native `cargo doc` step only when `nam_preflight` sets `WIN_HOST_READY=1` (exit 0); a conditioned job does not prove it executed, so targets absent from the local nightly toolchain remain unverified until tested on native rustdoc or checked post-publish on `docs.rs`. The `nam_avx512` cfg is emitted by `build.rs` only for x86_64 targets, so the AVX-512 modules are absent from the aarch64 pass. Exit `0` means zero rustdoc warnings on all executed targets (`PASS` when all 5 targets are installed, `PASS_WITH_GAPS` when any target is missing); exit `2` is returned when `rustup` or the nightly toolchain is unavailable; any rustdoc warning fails with exit `1`. The build script declares `cargo:rerun-if-env-changed=DOCS_RS` before its docs.rs early return, so toggling the variable invalidates a cached build-script run instead of reusing the non-docs configuration. A plain local `cargo doc` is still an executable-target build and therefore keeps the `x86-64-v3` compile-time gate; to render docs on a host without that baseline, export `DOCS_RS=1` (the same switch docs.rs uses) rather than weakening the production check. Cargo does not expose a reliable doc-only signal to build scripts.

### 2.4 SemVer Baseline Check (Opt-in, Pre-release)

The SemVer baseline for the `5.0.0` release is tag **`v4.0.0`** (verified via `git tag --list v4.0.0`; no `v4.1.0` tag exists because that development line was never published, and its changes ship inside `5.0.0`. On crates.io, `4.0.0` is `default_version`, published 2026-11-23 and not yanked; `3.0.0` was yanked and `2.0.0` remains available; re-verify via `https://crates.io/api/v1/crates/NeuralAmpModeler-rs` before any release, since the registry can change). Compare the current API surface against `v4.0.0` with [`cargo-semver-checks`](https://github.com/obi1kenobi/cargo-semver-checks):

```bash
# Release gate: compare the release against the v4.0.0 tag baseline.
cargo +nightly semver-checks check-release --baseline-rev v4.0.0

# Enumeration aid (evidence only): enumerate breaks relative to v4.0.0.
cargo +nightly semver-checks check-release --baseline-rev v4.0.0 --release-type minor
```

`--baseline-rev` resolves the baseline from the local `vX.Y.Z` git tag, avoiding a crates.io round-trip. The tool requires an isolated nightly rustdoc toolchain and is an **opt-in, out-of-band** check: it is never part of the stable `utils/lints.sh` gate.

> **Status (`5.0.0` candidate):** the major-bump run reported `0 checks: 0 pass, 260 skip` (no SemVer update required); the minor enumeration run reported `202 checks: 178 pass, 24 fail, 58 skip`, and all 24 failing lints are the intentional breaking changes inventoried in [`semver-evolution.md`](semver-evolution.md) §2. `utils/docsrs-check.sh` five-target nightly sweep passed on the three installed targets (`x86_64-unknown-linux-gnu`, `aarch64-apple-darwin`, `aarch64-unknown-linux-gnu`) and recorded a typed `GAP target-not-installed` on the two Windows MSVC targets that still need a native nightly toolchain. Both checks remain out of the stable `lints.sh` gate by design.

Exit `0` from the release-gate form means the declared version bump covers every detected change. The `--release-type` form only selects which checks run; its exit code still reflects the declared version delta, so read the printed `Summary` line (not the exit code) when enumerating breaks. Reports are archived as PR/packaging evidence and are not committed as tool artifacts.

---

## 3. Test Execution Phase Architecture — Two-Axis Model

Test selection and execution are governed by **two orthogonal axes**:

- **Axis A — Rigor (`#[ignore]`):**
  - *Non-ignored:* First line of defense for daily local iteration. Fast, deterministic.
  - *`#[ignore]`*: Exhaustive audits, numerical soak, full proptest sweeps, and long parity matrices executed in nightly or pre-release runs.
- **Axis B — Codegen Path (Debug vs. `--release`):**
  - *Debug (`cargo test`):* Structural tests (logic, parsers, FSM transitions, bitwise determinism) execute with `debug-assertions` active. Float codegen optimizations are irrelevant here.
  - *Release (`cargo test --release`):* Measurement oracles (evaluating floating-point outputs against reference models) must execute under release optimization (`-O3`, FMA contraction, vectorization). Measuring floats in debug checks an unoptimized codegen path that does not reflect production runtime behavior.

```mermaid
graph TD
    L0["Static Defense: utils/lints.sh (11 phases)"] --> Q1["Quick: freshness (nam_freshness artifacts-hard)"]
    Q1 --> Q2["Quick: cargo test --features testing,pinned,rt-hardening (debug, non-ignored)"]
    Q2 --> L1["Long: 5 preflights + 8 phases (release, --include-ignored)"]
```

### 3.1 Quick QA Suite (`utils/tests-quick.sh`)

The quick suite executes in ~16–137 seconds (measured: 16–22 s with a warm incremental cache, 64–102 s cold/nightly, 91–137 s CI; budget ≤ 5 minutes) and runs three sequential phases:

1. **Freshness (`nam_freshness artifacts-hard`):**
   - **Scope:** Verifies golden artifact freshness and integrity via [tools/qa/src/bin/nam_freshness.rs](https://github.com/fabiohl/NeuralAmpModeler-rs/blob/main/tools/qa/src/bin/nam_freshness.rs). Exit code 3 is recorded solely as the `generator-drift` gap (never paired with `PASS` on the same phase); exit code 0 passes; other nonzero exit codes fail the phase. Generator drift is informational in this mode: the quick suite reports the gap and does not block (`artifacts-hard`), whereas the long `preflight-freshness` gate runs `hard-fail` (below).
2. **Tests (`cargo test --locked --features testing,pinned,rt-hardening --no-fail-fast`):**
   - **Scope:** Runs every non-ignored test target in the **debug** profile with the `testing`, `pinned`, and `rt-hardening` features (including the `rt_hardening` affinity/thread/PM-QoS/timebase unit suites on Linux and macOS; `rt-hardening` is a compile-time no-op on Windows; enforced minimum floor `assert_ran_tests` ≥ 2,000). This includes structural/logic/parser/FSM tests, non-ignored numerical and parity checks, the five non-ignored RT/soak tests from the pinned targets (four in `rt_pinned`, one in `soak_pinned`), and the `libm_export_guard` ELF symbol gate. Float oracles here are smoke checks only; release-profile measurements belong to the long suite.
   - **Exclusions:** `#[ignore]` tests (soak, RT deadline/jitter, exhaustive audits, and the ignored proptest sweeps) are not invoked by the quick suite.
3. **Skips (`nam_skips`):**
   - **Scope:** Parses the current run's skip log fail-closed and emits `skip-capability:<n>` or `FAIL` as described below.

**Logs and gaps:** the phases write `target/logs/quick-freshness.log`, `target/logs/quick-tests.log`, and `target/logs/quick-skips.log`; tests that skip an unavailable capability (C++ oracle, fixtures, non-distributable or community models) append a typed record to `target/logs/skips-<NAM_RUN_ID>.jsonl` (falling back to `target/logs/skips.jsonl` only when no run id is exported). After the test phase, `nam_skips` parses that skip log fail-closed: legitimate absence counts as `0` skips, `"optional":true` entries are non-blocking, non-optional valid records emit `skip-capability:<n>` (`PASS_WITH_GAPS`), and an unreadable file, directory, dangling symlink, malformed JSONL line, invalid required field, or `run_id` mismatch fails the `skips` phase (`FAIL`, log in `target/logs/quick-skips.log`). Skip evidence is never deleted by the quick suite, so two runs with distinct run ids cannot mix their blocking counts. The quick suite never emits a receipt; it ends with the canonical `RESULT:` line. Every failure path (freshness, tests/compilation, zero tests executed, invalid skip evidence, or an unexpected error) emits the phase `FAIL`, exactly one `RESULT: FAIL`, and the current `target/logs/tests-quick-status.tsv` carrier. The stale carrier is removed at the start of the run, and a carrier write failure is itself reported as a failure instead of preserving an earlier verdict. `utils/tests-long.sh --strict` (which exports `NAM_REQUIRE_CPP_ORACLE=1`) is the fail-closed counterpart for a missing C++ oracle.

### 3.2 Golden Vector Supply Chain & Freshness

Golden vectors validate inference determinism against pre-rendered reference outputs:

- **Freshness Manifest:** [tests/fixtures/golden_gen_build.sh](https://github.com/fabiohl/NeuralAmpModeler-rs/blob/main/tests/fixtures/golden_gen_build.sh) maintains the versioned `.golden_manifest.sha256` digest manifest. The quick `freshness` phase and the long `preflight-freshness` gate verify this integrity using `src/testing/freshness.rs` (`nam_freshness`). Any model modification without golden regeneration triggers a hard failure. Test-only fixtures without their own golden entry are registered through `EXTRA_MODELS` in the generator so the orphan check remains fail-closed, and audited generator edits that cannot change fixture output are certified in `.golden_attest`.
- **Model Resolution Order:** Models are resolved hierarchically: (1) `$NAM_MODELS_DIR`, (2) `third-party/community_models/`, (3) optional local `models-nondist/` directory under `tests/fixtures/`, (4) `tests/fixtures/models/`. Details are documented in [fixtures.md](fixtures.md).

### 3.3 Binary Defense & Compile-Time Segregation

- **Libm Export Guard:** [tests/libm_export_guard.rs](https://github.com/fabiohl/NeuralAmpModeler-rs/blob/main/tests/libm_export_guard.rs) is a fail-closed ELF symbol gate executed on the linked binary artifact in the `tests-quick.sh` tests phase and the `tests-long.sh` `catch-all` phase. It ensures internal `libm` mathematical symbols are hidden and cannot interpose over system C library symbols. `nm`/`llvm-nm` always run with `LC_ALL=C`/`LANG=C` in the child process, so localized messages never change the verdict. The dynamic table (`nm -D`) is the canonical surface for interposition and must contain a `__libc_start_main` import as proof that `.dynsym` was read; the static table is scanned only when present (a stripped release binary legitimately has none). Missing tools, a failing `nm`, or an absent dynamic witness fail closed.
- **AVX-512 Segregation Contract:** AVX-512 code is strictly segregated at compile time: the experimental, opt-in `avx512` Cargo feature is honored only on `x86_64` targets, where `build.rs` emits the `nam_avx512` cfg consumed by `#[cfg(nam_avx512)]` gates (on aarch64 the feature is a no-op and the modules are absent). Default builds monomorphize only `Avx2Math`, and the compile-time omission of AVX-512 modules is the primary guarantee for default artifacts. Runtime hardware capabilities and effective dispatch status are inspected using [`src/bin/simd_probe.rs`](../src/bin/simd_probe.rs) (`cargo run --quiet --bin simd_probe`); contractual compliance is enforced at compile time and runtime by `tests/isa_contract.rs` (`contract_default_build_never_dispatches_avx512`). In the operator-only `tests-long.sh` `isa-codegen` phase (§5.3), `zero_zmm_check` disassembles linked host `x86_64` release executables (`simd_probe` and the `isa_contract` test binary) with `llvm-objdump -d`/`objdump -d`, records the typed `GAP objdump-missing` when no disassembler is available, and fails on a failed or short disassembly or a `%zmmN`/`{%k0-7}`/Intel `zmmN`/`{k0-7}` pattern match (disassembly and pattern listing are in §5.3). The scanner covers those ZMM/opmask patterns only; it does not promise coverage of every EVEX encoding (for example EVEX-encoded xmm/ymm forms) and does not inspect the default release artifact in `lints.sh`, `tests-quick.sh`, or the quick CI jobs. **GAP `binary_inspection_evex_zmm_absent`:** the stable quick/CI gates still lack a full EVEX/default-release-artifact `.text` audit; the historical scanner (`verify_no_avx512_release.sh`) was retired in commit `75b0f50ff0`. The `isa-codegen` scan is complementary evidence for its stated scope, not closure of that gap.

### 3.4 Continuous Integration Workflow (`.github/workflows/ci.yml`)

Every pull request and each manual dispatch of the `CI` workflow triggers the multi-platform CI matrix; plain pushes do not:

1. **`x86_64-linux` (`ubuntu-26.04`):** Installs `aarch64-unknown-linux-gnu`, `aarch64-apple-darwin`, `x86_64-pc-windows-msvc`, and `aarch64-pc-windows-msvc` for the cross-target Clippy gates, records `target/logs/ci-provenance.log`, and executes `./utils/lints.sh` (with `CI=true`). This job is intentionally lint-only so a documentation/policy failure cannot suppress functional evidence.
2. **`x86_64-linux-quick` (`ubuntu-26.04`):** Records `target/logs/ci-provenance.log`, runs `./utils/tests-quick.sh` (2,773 passed, 334 ignored), compiles `nam_parity_vector` in release mode, and generates release parity vectors for canonical reference models (AVX2, plus AVX-512 when `simd_probe --check-avx512` detects hardware support). It is independent of the lints job; `cross-platform-parity` waits for this job.
3. **`linux-arm64-lints` (`ubuntu-26.04-arm`):** Installs `x86_64-unknown-linux-gnu`, `aarch64-apple-darwin`, `x86_64-pc-windows-msvc`, and `aarch64-pc-windows-msvc`, records `target/logs/ci-provenance.log`, and runs the full canonical `./utils/lints.sh` discipline (including the cross-target Clippy gate) in a dedicated job, isolated from functional evidence.
4. **`aarch64` matrix (`macos-latest` Apple Silicon and `ubuntu-26.04-arm`):** Both legs record `target/logs/ci-provenance.log`, run `./utils/tests-quick.sh` (last recorded CI legs: 2,780 passed on `ubuntu-26.04-arm`, 2,734 passed on `macos-latest`; current `x86_64` Linux baseline is 2,773 passed and 334 ignored), compile `nam_parity_vector` in release mode, and generate release parity vectors on native ARM hardware; `macos-latest` additionally runs `cargo clippy` and native `cargo doc --locked --lib --no-deps --all-features` because the full lint matrix exceeds its job budget; logs under `target/logs/**` are published as artifacts.
5. **`msrv` (`ubuntu-26.04`):** Resolves `rust-version` from `Cargo.toml` (1.99.0), records `target/logs/ci-provenance.log`, and verifies `cargo check --locked --workspace --all-targets --features testing` on the exact MSRV toolchain (exporting `RUSTUP_TOOLCHAIN: 1.99.0` to override the repository's `rust-toolchain.toml`). The step enables `pipefail`, preserves the real `cargo`/`tee` exit status, and publishes `target/logs/msrv.log`, `summary.txt`, `msrv-status.tsv`, and `ci-provenance.log` as a diagnostic artifact even on failure; a `cargo check` or log-write failure fails the job.
6. **`cpp-parity` (`ubuntu-26.04`):** Provisions the upstream C++ reference mirror (`lib_quiet=1 ./utils/setup-third-party.sh`), compiles the C++ `namcore_render` binary (`lib_quiet=1 ./utils/ensure_namcore_render.sh`), and invokes the canonical local helper `./utils/cpp-parity-quick.sh` with `NAM_REQUIRE_CPP_ORACLE=1` (15 passed, 0 gaps, validated via `assert_ran_tests` and the `cpp-parity-status.tsv` carrier). Provisioning helpers run under `lib_quiet=1` so `summary.txt` records only the targeted `cpp-parity` phase. All C++ oracle cases remain `#[ignore]` outside `tests-quick.sh` so the quick discipline stays free of CMake/C++ dependencies; the extensive `quick_parity_*`, `live_cross_validation_*`, sequential and cabsim matrices run in `tests-long.sh`. The job fails closed if the oracle is unavailable; it is not a certificate of full C++ parity coverage.
7. **`consumer-smoke` (`ubuntu-26.04` and `ubuntu-26.04-arm`):** Installs Linux, macOS, and Windows cross targets (`x86_64-unknown-linux-gnu`, `aarch64-unknown-linux-gnu`, `aarch64-apple-darwin`, `x86_64-pc-windows-msvc`, `aarch64-pc-windows-msvc`), records `target/logs/ci-provenance.log`, and executes `./utils/consumer-smoke.sh` to validate the external-consumer contract; the x86 rejection is decided by the structured `nam-contract.txt` artifact, not by build-log text.
8. **`windows` matrix (`windows-x64` on `windows-2025` and `windows-arm64` on `windows-11-arm`):** Runs under Git for Windows `bash` with `CARGO_INCREMENTAL=0`, `RUSTDOCFLAGS="-D warnings"`, and `Swatinem/rust-cache` (`cache-all-crates: false`, `save-if` restricted to `main` and `dev`). Records provenance (`ImageOS`, `ImageVersion`, `cmd //c ver`), executes `nam_preflight` in safe baseline (`env -u RUSTFLAGS`; emits a typed `cpu-missing-x86-64-v3` `GAP` and skips `v3` binaries if exit code `3`), runs native MSVC `cargo clippy --locked --workspace --all-targets --features testing -- -D warnings`, runs native `cargo doc --locked --lib --no-deps --all-features` and `./utils/tests-quick.sh` only when `WIN_HOST_READY=1` (last recorded CI: 2,479 passed on `windows-2025`, 2,490 passed on `windows-11-arm`), and exports release parity vectors (`retention-days: 14`) plus logs (`retention-days: 14`).
9. **`cross-platform-parity` (`ubuntu-26.04`, `needs: [x86_64-linux-quick, aarch64, windows]`):** Downloads parity vector artifacts generated in the release profile across the native runners (`x86_64-linux`, `x86_64-avx512` when generated, `linux-arm64`, `macos-arm64`, `windows-x64`, and `windows-arm64`) for the exact same commit and run attempt (`NAM_RUN_ID`). Executes pairwise comparisons via `nam_parity_vector compare`: strict bitwise identity (`0 ULP`) for intra-ISA runs (`linux-arm64` vs `macos-arm64`, `linux-arm64` vs `windows-arm64`, `macos-arm64` vs `windows-arm64`, and `x86_64-linux` vs `windows-x64` when `WIN_HOST_READY=1`), and calibrated numerical contract validation (`--max-esr 1e-6 --min-snr-db 100.0`, zero NaNs, zero subnormals) for cross-ISA runs (`x86_64` vs `aarch64` and `x86_64-avx512` vs other targets). Missing runner data triggers a fail-closed `GAP` or failure; when the `x86_64-linux-quick` runner lacks AVX-512, `cross-platform-parity` records `avx512-parity-vector-not-generated` as a typed `GAP`.

### 3.5 Cross-Platform Parity Vector Protocol (`NAMPARV1` & `nam_parity_vector`)

To ensure bit-level determinism and numerical parity across differing CPU architectures (x86-64-v3, aarch64 NEON, and Apple Silicon), NeuralAmpModeler-rs establishes a binary parity vector protocol:

- **Binary Specification:** Vectors begin with the 8-byte magic `NAMPARV1` followed by a 32-bit LE version, length-prefixed JSON provenance header, 32-byte SHA-256 payload checksum, and contiguous IEEE-754 `f32` samples in Little-Endian format.

- **Bitwise Precision:** Parity evaluation compares raw IEEE-754 bit representations (`f32::to_bits()`). Signed zeros (`+0.0` vs `-0.0`) have different bit encodings (`0x00000000` vs `0x80000000`) and are strictly flagged as mismatches.

- **FP Anomaly Policy:** NaNs and subnormals are never normalized or flushed silently during vector export or comparison; raw bit patterns are preserved and reported.

- **Compatibility Invariants:** Mismatches in sample rate, block quantum, model SHA-256, signal SHA-256, channels, or initial state are treated as incompatible vectors and rejected with exit code 2.

- **CLI Utility (`tools/qa/src/bin/nam_parity_vector.rs`):**

  ```bash
  # Generate release inference parity vector:
  cargo run --release -p nam-qa --bin nam_parity_vector -- generate \
    --model tests/fixtures/models/BossWN-standard.nam \
    --signal v1 --out target/parity-vectors/host.bin

  # Compare two vectors bit-by-bit:
  cargo run --release -p nam-qa --bin nam_parity_vector -- compare \
    target/parity-vectors/ref.bin target/parity-vectors/test.bin

  # Inspect metadata and signal statistics:
  cargo run --release -p nam-qa --bin nam_parity_vector -- inspect target/parity-vectors/host.bin
  ```

### 3.6 Hardware Classification Taxonomy & Baseline Comparability

To ensure that latency regression benchmarks and performance baselines are anchored in real, comparable physical hardware environments (preventing the Ryzen 7 5700U baseline from being erroneously applied across differing architectures), the engine establishes a typed `HardwareClass` taxonomy ([`src/testing/qa/env.rs`](../src/testing/qa/env.rs)):

| Hardware Class Identifier | Target Platform & Architecture    | Description                                                                                                                                                              |
|:------------------------- |:--------------------------------- |:------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `x86_zen3_laptop`         | Linux x86-64-v3 (Ryzen 7 5700U)   | Reference development host baseline recorded in `docs/quality-contract_x86_zen3_laptop.json`.                                                                            |
| `x86_amd_zen`             | Linux x86-64-v3 (Zen 2/3/4/5)     | AMD desktop/server workstation host class.                                                                                                                               |
| `x86_intel_client`        | Linux x86-64-v3 (Core i-series)   | Intel client architecture with AVX2/FMA/F16C/BMI2.                                                                                                                       |
| `x86_avx512_server`       | Linux x86-64 (Xeon/EPYC Genoa)    | Server-grade host with AVX-512 silicon; policy-gated AVX2 baseline recorded in [`docs/quality-contract_x86_avx2_c8i.json`](quality-contract_x86_avx2_c8i.json).          |
| `x86_generic_v3`          | Linux x86-64-v3                   | Generic compliant x86-64 microarchitecture.                                                                                                                              |
| `aarch64_apple_silicon`   | macOS ARM64 (M-series)            | Apple Silicon M1/M2/M3/M4 with ARM64 NEON SIMD.                                                                                                                          |
| `aarch64_linux_server`    | Linux AArch64 (Graviton/Neoverse) | Cloud server ARM64 architecture (e.g. AWS Graviton4 NEON baseline in [`docs/quality-contract_aarch64_graviton4_c8g.json`](quality-contract_aarch64_graviton4_c8g.json)). |
| `aarch64_generic`         | Linux AArch64                     | Standard AArch64 Linux host with NEON.                                                                                                                                   |
| `unknown`                 | Unclassified / VM / Windows       | Unverified or non-reference host (fails closed; all `windows` host triples deterministically map here).                                                                  |

**Comparability Invariant:** Both the performance gate ([nam_perf_gate.rs](../tools/qa/src/bin/nam_perf_gate.rs)) and the contract verification engine ([`src/testing/qa/verify/mod.rs`](../src/testing/qa/verify/mod.rs)) enforce strict hardware class matching. When a benchmark run or verify report belongs to a different hardware class than the baseline provenance, the performance domain evaluates to `NOT_VERIFIED` (`PerformanceVerdict::NotVerified` / `RegressionOutcome::NotVerified`), preventing false performance rejections or unverified passes.

### 3.7 Continuous Perceptual Metrics vs. Strict Bitwise Parity

The engine clearly delineates between continuous numerical metrics and raw bitwise determinism:

- **Perceptual Error Metrics (ESR, SNR, MSE, MR-STFT):** Continuous metrics used to quantify fidelity against analog reference signals or floating-point models. Cross-ISA budgets (e.g. `WN_ESR_BUDGET: 1e-3`, `LSTM_ESR_BUDGET: 1e-2`, `A2_ESR_BUDGET: 1e-3` in `tests/parity/isa_parity.rs`) are conservative regression safety nets designed to prevent numerical drift in recurrent loops or transcendental approximations.
- **Strict Bitwise Parity (`f32::to_bits()`):** Ground-truth cross-runner evaluation performed by `nam_parity_vector compare` and `compare_samples_bitwise`. Requires exact IEEE-754 bit-pattern equality (`mismatch_count == 0` over all $N$ processed samples). Signed zeros (`+0.0` vs `-0.0`) and non-canonical subnormals are flagged as distinct bit mismatches.

### 3.8 Container Oracle Provenance & Explicit Historical Gaps

- **Container f64 Provenance:** The `f64` oracle natively evaluates `SlimmableContainer` (`try_oracle_forward` / `oracle_slimmable_container_forward` in `src/testing/reference_oracle/mod.rs`), delegating to the selected submodel's `f64` evaluator (defaulting to the highest `max_value` slot, matching `ContainerModel::new`). In the existing quality contract ledger, `src/testing/qa/ids.rs` still classifies `Container A2-Full`, `Container A2-Lite`, `Container File …`, and `SlimmableContainer A2 Example (CH=3→6)` as substitutes because the frozen baselines were joined against the wrapped A2 fixtures (`wavenet_a2_full.nam` / `wavenet_a2_lite.nam`), and `nam_quality ingest` records `f64_oracle_provenance: "proxy:<fixture>"` (marked with `*` on the dashboard) until an operator-owned `--save` records dedicated baselines. A proxy value is never presented as an independent container contract measurement.
- **Matriz v2 §3.3 Explicit GAP:** The historical "matriz v2 §3.3" referenced in legacy notes is formally documented as an explicit gap (`GAP`). The original matrix document is absent from the repository; in accordance with fail-closed governance, no maturity claims are inferred from missing artifacts.

### 3.9 Operational Roles & Separation of Concerns

To guarantee measurement integrity and host stability:

- **Automated AI Assistant Role:** Limited to static analysis (`utils/lints.sh`), fast unit and regression verification (`utils/tests-quick.sh`, maximum one run per task), and non-mutating quality checks (`utils/quality-dashboard.sh --check docs/quality-contract_x86_zen3_laptop.json`). All resource-intensive compilation tasks must run under cgroup memory protection.
- **Human Operator Role:** Exclusive responsibility for long-running audit suites (`utils/tests-long.sh`), nightly ceremonies, baseline recording (`--save`), and physical latency benchmarks on calibrated, unconstrained bare-metal hardware without cgroups, CPU throttling, or concurrent builds.

### 3.10 Windows 11 Experimental Validation, Explicit Gaps & Community Audit Protocol

Windows 11 (`x86_64-pc-windows-msvc` with `x86-64-v3` and `aarch64-pc-windows-msvc` with `NEON` + ARMv8.1 LSE) is validated under a three-layer **Experimental Verifiable** pipeline:

- **Layer 0 (Cross-target Static & Consumer Gates):** `utils/lints.sh` runs `clippy-win-x64` and `clippy-win-arm64`, and `utils/consumer-smoke.sh` verifies external-consumer builds for both Windows MSVC triples.
- **Layer 1 (Native Preflight, Quick Suite & Heap Audit):** `nam_preflight` verifies OS version, SIMD baseline, `VirtualAlloc2` + `MapViewOfFile3` mirroring, and ARMv8.1 LSE / `QPC` fallback; `utils/tests-quick.sh` executes under Git for Windows `bash` (passes on physical Windows 11 26H2; last recorded CI: `2,716 passed` on `windows-2025`, `2,723 passed` on `windows-11-arm`); `rt_constraints` (`--features testing,heap-audit`) verifies zero-allocation hot-path invariants.
- **Layer 2 (Cross-Platform Parity):** `nam_parity_vector compare` enforces `0 ULP` bitwise identity intra-ISA (`x86_64` Linux ↔ Windows x64 when `WIN_HOST_READY=1`; `aarch64` Linux ↔ macOS ↔ Windows ARM64) and calibrated numerical tolerances cross-ISA (`--max-esr 1e-6 --min-snr-db 100.0`, zero NaNs/subnormals) across the 7 canonical models.
- **Live C++ parity ESR tolerance on aarch64:** `tests/parity/cpp_parity.rs` applies a documented 2× factor to the WaveNet HF ESR cap on `aarch64` only. The hosted long suite measured ESR 1.0476e-10 (`ubuntu-26.04-arm`) and 1.0453e-10 (`macos-arm64`) for WaveNet A1 Standard v2 @192 kHz against the 1.0e-10 cap calibrated on the x86_64 AVX2 kernels; x86_64 thresholds are unchanged.

**Explicit Gaps (5):**

1. **Windows C++ Oracle (`namcore_render`):** `utils/_lib.sh` (`ensure_namcore_render`) configures MSVC via `cmake_compat.cmake` (stripping GCC-only `-Wno-error`, dropping empty `COMPILE_FLAGS`/`COMPILE_OPTIONS` properties via `_props`, and resolving `tools/Release/render.exe`), while `utils/tests-long.sh` (`run_preflight_render`) preserves `ensure_namcore_render-stderr.log` and tails `cmake-configure.log`/`cmake-build.log` on failure. `long.yml` includes `preflight-render` on `windows-2025` / `windows-11-arm`; live MSVC oracle parity execution on hosted Windows runners remains pending confirmation on CI dispatch after fixing an earlier hosted `rc=4` CMake configure failure (all 101 `cpp_parity.rs` tests — including the 15 targeted by `utils/cpp-parity-quick.sh` — are `#[ignore]` outside `tests-quick.sh`, and still escalate to failure under `NAM_REQUIRE_CPP_ORACLE=1`).
2. **No `rt-hardening` on Windows:** `rt-hardening` is compiled only for Linux and macOS (`cfg(any(target_os = "linux", target_os = "macos"))`); `mlock`, `SCHED_FIFO`, and MMCSS are absent.
3. **Windows long QA is reduced and non-calibrated:** `long.yml` runs `windows-2025` and `windows-11-arm` with `preflight-render` enabled, without `preflight-package` (`consumer-smoke` needs POSIX cross-target tooling) and without `--strict`. The calibrated time phases (`rt-deadline`, `rt-jitter`, `perf`) stay operator-only because Windows hosts return `HardwareClass::Unknown` (§3.6), preventing Linux bare-metal latency thresholds from being misapplied.
4. **Hosted VM ARM64 Validation:** `aarch64-pc-windows-msvc` is validated on `windows-11-arm` CI runners (`Cobalt 100`) without local physical ARM64 hardware. On Linux aarch64 `char` is unsigned, so `utils/ensure_lanczos_probe.sh` compiles the WDL-based Lanczos probe with `-fsigned-char` (the vendor headers static-assert a signed `char`).
5. **No Audio Host / Driver Integration:** WASAPI/ASIO integration is outside the scope of the core DSP crate. Additionally, `utils/docsrs-check.sh` checks all five `package.metadata.docs.rs` targets whenever their nightly targets are installed and emits a typed `GAP` for absent targets (such as Windows MSVC nightly targets on Linux); `cargo clippy` does not invoke `rustdoc`; native Windows CI runs `cargo doc` only when the preflight sets `WIN_HOST_READY=1`, and that conditioned job does not prove execution, so Windows nightly/docs.rs rendering remains an explicit `GAP` until validated on native Windows rustdoc or post-publish on `docs.rs`.

**Community Reproduction Protocol (Windows 11, from a repository checkout, Git Bash):**

```bash
# 1. Preflight hardware & OS capability check (safe baseline)
env -u RUSTFLAGS cargo run --locked -p nam-preflight --bin nam_preflight

# 2. Quick QA suite (requires Git for Windows bash >= 4 and LF checkout)
./utils/tests-quick.sh

# 3. Zero-allocation RT heap audit & Windows diagnostic bundle verification
cargo test --locked --test rt_constraints --test cabsim_stereo --test models --features testing,heap-audit -- --include-ignored heap_audit
cargo test --locked --test models diagnostic_bundle --features testing

# 4. Generate release parity vector for cross-platform comparison
cargo run --locked --release -p nam-qa --bin nam_parity_vector -- generate --model tests/fixtures/models/BossWN-standard.nam --out target/parity.bin
```

All `DiagnosticBundle` exports and crash logs automatically redact `USERPROFILE`, `LOCALAPPDATA`, `C:\...` drive paths, and UNC paths before persisting or reporting diagnostics. The crash directory is `NAM_CRASH_DIR` when set (non-empty), otherwise the production cache path; the `target/test_crashes` fallback exists only for the engine's own `cfg(test)` unit tests, never for builds that merely enable the `testing` feature.

---

### 3.11 RT Stack, A2 Transition and Clock Boundaries

The quick suite covers the non-ignored regressions for the real-time boundaries:

- `dsp::adaptive::adaptive_test::crossfade_scratch_is_owned_by_the_controller`
  and `crossfade_stack_footprint_is_bounded_by_controller_state` pin the 16 KiB
  crossfade snapshots in `AdaptiveCompute` and the remaining 2 KiB local chunk.
- A2 runtime-update tests cover supported static CH=3/8, dense dynamic and
  cascade topologies, atomic rejection of length/non-finite/FiLM/grouped/head1x1
  errors, history and cursor preservation, and the block-constant FiLM override
  non-equivalence.
- `common::tsc` covers calibrated and uncalibrated clocks, overflow/wrap,
  monotonicity and the calibration flip.
- LSTM and FFT/RFFT entry points have release-stable length checks with
  `#[should_panic]` tests for short inputs and exact-boundary success tests.

The release-cost probe `runtime_update_cost_probe` is `#[ignore]` (long-only) and
prints the measured validation/repack cost; it has no deadline assertion and is
not a substitute for the operator's RT deadline/jitter phases. Hardware stack
high-water sampling is likewise operator-only; the enforced contract is the
static scratch inventory plus the host stack budget (see
[`architecture.md`](architecture.md) §4.7).

## 4. Test Placement Rules

Test location is strictly governed by scope and size:

| Axis                                                          | Rule                                 | Execution Target                                                                       |
|:------------------------------------------------------------- |:------------------------------------ |:-------------------------------------------------------------------------------------- |
| Structural / logic / parsers / FSM / bitwise                  | Non-ignored, **Debug**               | `tests-quick.sh` tests phase (all non-ignored targets)                                 |
| Non-ignored numerical / parity checks                         | Non-ignored, **Debug** (quick smoke) | `tests-quick.sh` tests phase; release-grade measurement in `tests-long.sh` `catch-all` |
| Exhaustive matrix / soak / heap-audit / RT / Loom model check | `#[ignore]` or feature-gated         | `tests-long.sh` `catch-all`, `soak`, `heap-audit`, `rt-deadline`, `rt-jitter`, `loom`  |
| Performance regression gate                                   | Contract-driven benchmark check      | `tests-long.sh` `perf` (and the standalone `nam_perf_gate`)                            |

Any test marked `#[ignore]` without an invocation in `tests-long.sh` or an explicit on-demand reason comment (`// on-demand:`) is considered an orphan.

### 4.1 Unit Test Placement & The 300-Line Rule

Unit tests adhere to strict source organization rules:

- **Files < 300 source lines:** Tests are declared inline within an embedded module:

  ```rust
  #[cfg(test)]
  mod tests {
      use super::*;
      // ...
  }
  ```

- **Files ≥ 300 source lines:** Tests are extracted to a dedicated sibling file `<module>_test.rs` and included via:

  ```rust
  #[cfg(test)]
  #[path = "<module>_test.rs"]
  mod tests;
  ```

- **Off-RT Boundary:** Test utilities, golden generators, and off-RT validation helpers reside in `src/testing/` — never in `src/dsp/` or hot-path audio processing modules.

### 4.2 Modular Integration Entry Points

Integration tests are partitioned into cohesive entry points under `tests/`:

- [tests/models.rs](https://github.com/fabiohl/NeuralAmpModeler-rs/blob/main/tests/models.rs): Model instantiation, architecture validation, and golden vector comparisons.
- [tests/parity.rs](https://github.com/fabiohl/NeuralAmpModeler-rs/blob/main/tests/parity.rs): Reference oracle comparisons (f64, C++ NAMCore live parity, cross-ISA parity).
- [tests/perf_soak.rs](https://github.com/fabiohl/NeuralAmpModeler-rs/blob/main/tests/perf_soak.rs): Concurrency stress and high-load SPSC ring pipelines.
- [tests/soak_pinned.rs](https://github.com/fabiohl/NeuralAmpModeler-rs/blob/main/tests/soak_pinned.rs): Pinned continuous-processing soak battery (`required-features = ["testing", "pinned"]`).
- [tests/rt_constraints.rs](https://github.com/fabiohl/NeuralAmpModeler-rs/blob/main/tests/rt_constraints.rs): Real-time constraints and zero heap allocation audits.
- [tests/rt_pinned.rs](https://github.com/fabiohl/NeuralAmpModeler-rs/blob/main/tests/rt_pinned.rs): Pinned deadline and jitter telemetry (`required-features = ["testing", "pinned"]`).
- [tests/dsp_core.rs](https://github.com/fabiohl/NeuralAmpModeler-rs/blob/main/tests/dsp_core.rs): Resamplers, noise gate FSM, circular buffers, and DSP pipeline stages.
- Standalone harnesses: `cabsim_stereo.rs`, `libm_export_guard.rs`, `loom_tests.rs`, `resampler_cross_engine.rs` (cross-engine resampler characterization: quick Rust-only structural anchors + `#[ignore]` long comparison tables against the vendor Lanczos probe — see `docs/benchmarks.md` § 13).

---

## 5. Decoupled Long QA Audits (`utils/tests-long.sh`)

The long-duration stress and audit suite executes comprehensive numerical validation, full-count proptests, live C++ parity, memory audits, and real-time deadline tests (~8–15 minutes, 482–859 s hosted CI across architectures depending on runner and hardware).

### 5.1 Blocking Preflight Gates

Before entering timed test execution, five preflight steps run:

1. **`preflight-render`:** Validates or builds the upstream C++ reference `render` CLI via `utils/ensure_namcore_render.sh`. The build cache key includes the NAMCore and plugin git commits, compiler identity/version, CMake version, C++ standard, `NAM_ENABLE_A2_FAST` and the compile flags, so a pin bump forces a rebuild. The phase then runs the binary as a smoke test (non-empty output, usage exit code `1`) and records `oracle_core_commit`/`oracle_compiler` in the receipt. Exit code `3` (mirror absent) becomes a `SKIP_CAPABILITY` phase with an `optional-dependency-missing` gap unless `--strict` is set.
2. **`preflight-catalog`:** Runs `cargo test --locked --release --features testing,rt-hardening --test models catalog_preflight -- --nocapture` (timeout 300 s, covering cold `target/long/release` compilation) against the fixtures and V1/V2 goldens registered in [src/testing/catalog/mod.rs](../src/testing/catalog/mod.rs). The test enforces the strict counting invariant: `present + missing_required.len() + missing_optional.len() + known_gap_files == fixtures_checked`.
3. **`preflight-package`:** Verifies the published tarball by running `cargo package --locked --allow-dirty` (verify: the packaged crate must compile), then `utils/consumer-smoke.sh` (timeout 600 s): packages and extracts the `.crate` tarball into an isolated temporary directory (never pointing at the repository checkout or using `[patch]`), verifies that an external crate fails on `x86_64` without `-Ctarget-cpu=x86-64-v3` with a structured rejection artifact (`OUT_DIR/nam-contract.txt`, no log parsing), compiles across `default`, `--no-default-features`, and public feature combinations (`testing`, `fft-radix4-planner`, `rt-hardening`, `heap-audit`), compiles with `-Ctarget-cpu=x86-64-v3` on `x86_64-unknown-linux-gnu` (and `x86_64-pc-windows-msvc` when installed) and without extra flags on `aarch64-unknown-linux-gnu`, `aarch64-apple-darwin` (and `aarch64-pc-windows-msvc` when installed), links natively on the host, checks packaged benchmarks (`cargo check --locked --benches`), compiles and executes the fixture-free packaged examples (`synthetic_model`, `cabsim`, `math_activations`), and compiles the exact `no_run` snippets from the packaged `README.md` and `src/lib.rs` against the extracted crate (default and `--no-default-features`). Only `simd_probe` ships from `src/bin/`; `nam_perf_gate` lives in the unpublished `tools/qa` member. After `consumer-smoke.sh` completes, `tests-long.sh` reads `target/logs/consumer-smoke-status.tsv` fail-closed: any missing carrier fails the phase, and `PASS_WITH_GAPS` propagates its gaps as `SKIP_CAPABILITY` (or fails closed under `--strict`).
4. **`preflight-freshness`:** Runs `nam_freshness` in hard-fail mode against `tests/fixtures/.golden_manifest.sha256`. In this mode generator provenance drift is blocking: `nam_freshness` exits `5` (typed cause, not text), the phase is recorded `FAILED` with `reason: GENERATOR_DRIFT`, and the long suite fails closed. Other failures keep exit `1`. This intentionally differs from the quick `artifacts-hard` gate, where the same drift is an informational `generator-drift` gap.
5. **`preflight-simd-probe` (Diagnostic):** Runs `cargo run --locked --release --quiet --bin simd_probe` to record host SIMD feature bits, OS AVX-512 state, and dispatched engine. It does not require tests, but a nonzero exit still marks the phase `FAILED`.

Each preflight writes `target/logs/long-<phase>.log` (for example, `target/logs/long-preflight-catalog.log`). Phase execution redirects stdout/stderr to the phase log while `xtrace_side_channel` (`utils/_lib.sh`) sends shell xtrace to `target/logs/long-xtrace.log`, so phase logs contain command output only.

### 5.2 Timeouts and Missing Oracle or Baseline

Every external command in a phase runs under `timeout --kill-after=30 <seconds>` (`run_cmd` helper); exit codes `124`/`137` become `FAIL rc=124 (timeout)`. `NAM_PHASE_TIMEOUT_S` overrides the timeout across all commands.

| Missing Resource                                                          | Without `--strict` (default)                                                                                                                                                                             | With `--strict`                                                                                                                                    |
|:------------------------------------------------------------------------- |:-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |:-------------------------------------------------------------------------------------------------------------------------------------------------- |
| C++ Oracle (`preflight-render`, exit 3)                                   | `GAP optional-dependency-missing`; each `cpp_parity::live_cross_validation_*` test records its own typed `render_tool_unavailable` skip and treats the capability outcome as a `skip-capability:<n>` GAP | `FAIL`; full coverage required                                                                                                                     |
| Performance baseline (`.performance-baselines/baseline-fingerprint.json`) | `GAP perf-baseline-missing`; phase `perf` does not execute (`nam_perf_gate run --check` exits `3` before pre-compiling the benchmark)                                                                    | `FAIL` (`MISSING_BASELINE`; `nam_perf_gate run --check --strict` exits `4` before pre-compiling; renewal is human-only via `--bootstrap-baseline`) |
| Performance environment (`fingerprint` drift vs. baseline)                | `GAP perf-incomparable-environment`; phase `perf` does not execute (`nam_perf_gate run --check` exits `6`)                                                                                               | `FAIL` (`INCOMPARABLE_ENVIRONMENT`; `nam_perf_gate run --check --strict` exits `5`; restore calibrated governor/core/toolchain or re-bootstrap)    |

`tests-long.sh` consumes only the skip records of the current run (`target/logs/skips-<NAM_RUN_ID>.jsonl`, with `target/logs/skips.jsonl` as the isolated-run fallback) via the fail-closed `nam_skips` reader and never deletes the log: after `catch-all`, blocking records (capability, oracle, or missing distributable fixtures reported through `report_skip`) produce `GAP skip-capability:<n>`, optional non-distributable model skips (`models_nondist_absent`, `models_nondist_empty`, `community_model_absent:<file>`) are recorded with `"optional":true` and do **not** create a blocking gap, and any unreadable, malformed, or `run_id`-mismatched skip log fails the `catch-all` phase. The count comes only from the typed file of the current run — there is no `grep` over `cargo test --list` and no enumerated count of skipped test names. The optional-oracle path is handled by the tests themselves, not by a runner skip list: in a non-strict run a live C++ parity test whose render tool is absent records the typed `render_tool_unavailable` skip and accepts that capability outcome (`SkippedToolNotAvailable`), so the omission reaches `RESULT:` and `gaps` as `skip-capability:<n>`; under `NAM_REQUIRE_CPP_ORACLE=1` the same tests fail. There is no manual `--skip` in `catch-all`.

A `GAP` is never recorded as `PASS`: it is written to the receipt as `SKIP_CAPABILITY` and surfaced in `RESULT: PASS_WITH_GAPS`. Phase classification uses a fixed precedence: a timeout (`124`/`137`) or any non-zero exit is `FAIL` before `PHASE_GAP` is consulted; then an authorized explicit gap is accepted (`no-bench-core` only when the phase ran no tests, `skip-capability:<n>` only when the `catch-all` tests actually ran, and optional-dependency gaps in phases that run no libtest); any other phase required to run tests that executed zero tests is `FAIL`. A phase that declared `no-bench-core` and still ran its tests is classified by those tests, never by the declared gap. When `--only` is specified, the script validates the requested phase names before `lib_init`, emits `PHASE: phase-selection PASS only-subset:<phases>`, and records unselected phases as `SKIPPED` in the staging receipt without emitting non-canonical `SKIPPED` lines to `summary.txt`. The operator selects `--strict` explicitly; an explicit `NAM_BENCH_CORE` does not by itself prove isolation.

The performance gate decides baseline and fingerprint compatibility in Rust, before benchmark pre-compilation: non-strict missing baseline exits `3` (`GAP perf-baseline-missing`), strict missing baseline exits `4` (`FAILED` with `reason: MISSING_BASELINE`), non-strict incompatible environment exits `6` (`GAP perf-incomparable-environment`), and strict incompatible environment exits `5` (`FAILED` with `reason: INCOMPARABLE_ENVIRONMENT`). `tests-long.sh` maps all four codes and no longer inspects `.performance-baselines/` itself. The summary therefore reports `PERF: NOT_VERIFIED` and `PERF_REGRESSION: NOT_RUN` when no baseline exists or the environment is incomparable, instead of a false regression.

> [!NOTE]
> **Performance Baselines and `git clean`:** The `.performance-baselines/` directory is gitignored and stores local machine-specific calibration fingerprints. Running `git clean -fdx` (with `-x`) wipes all untracked and ignored directories, removing the baseline fingerprint and triggering `GAP perf-baseline-missing` on subsequent long test runs. To clear build artifacts without destroying local baselines, prefer `cargo clean` or `git clean -fd` (without `-x`), or re-bootstrap via `nam_perf_gate run --bootstrap-baseline`.

### 5.3 Sequential Execution Phases

1. **`catch-all` (`phase1`):** `cargo test --locked --release --features testing,rt-hardening --no-fail-fast -- --include-ignored` (measured: 3,061 passed in phase1 on `x86_64-linux` hosted CI). Pinned targets are not compiled because `pinned` is not enabled, so no manual `SKIP` list exists. When the optional C++ oracle is absent in non-strict mode, each live parity test records its own typed capability skip (`render_tool_unavailable`) and the run records `GAP skip-capability:<n>`; strict mode makes the same tests fail. This is the broad numerical matrix: live C++ parity, multi-sample-rate V2 goldens, cross-ISA checks, `rt_hardening` unit tests, defense/invariant tests, the `libm_export_guard`, and the proptest sweeps.
2. **`soak` (`phase2`):** `cargo test --locked --release --features testing,pinned --test soak_pinned -- --include-ignored --test-threads=1` (measured: 22 passed in ~185 s): 10M+ frames continuous endurance testing ([tests/soak_pinned.rs](https://github.com/fabiohl/NeuralAmpModeler-rs/blob/main/tests/soak_pinned.rs)).
3. **`isa-codegen` (`phase3`):** Resolves the host triple from `rustc -vV` (never `uname -m`, which reports `x86_64` for Git Bash running under WOW64 on Windows ARM64) and only proceeds on `x86_64-*`. Runs `cargo run --locked --release --quiet --bin simd_probe`, then `cargo test --locked --release --features testing,rt-hardening --test isa_contract -- --nocapture` (measured: 2 passed in ~2.1 s). The zero-`zmm`/opmask gate then extracts both linked executables via `jq` from `compiler-artifact` JSON — `cargo build --locked --release --bin simd_probe --message-format=json` and `cargo test --locked --release --features testing,rt-hardening --test isa_contract --no-run --message-format=json` — failing closed if either executable is missing (or recording `GAP jq-missing` when `jq` is absent; a `FAIL` under `--strict`), because ThinLTO leaves LLVM bitcode inside the `.rlib`'s `.rcgu.o` members that GNU `objdump` cannot decode. It prefers `llvm-objdump` and falls back to `objdump`; a missing tool records the typed `GAP objdump-missing` (a `FAIL` under `--strict`), while a failed disassembly, a short listing (fewer than 100 lines), any `%zmm`/`{%k}`/Intel-syntax `zmm`/`{k}` match, or a `grep` error (`rc > 1`) fails the phase. The scan is fail-closed: an empty or failed disassembly is never a `PASS`.
4. **`heap-audit` (`phase4`, filtered, `--no-fail-fast --include-ignored heap_audit`, profile `target/long/heap-audit`, Cargo profile `release-nolto`):** Strict verification of zero heap allocations on the audio processing hot path (`CountingAllocator` via `--features heap-audit`, including resampler, cabsim, A2 standard, A2-Max dynamic `test_a2_dyn_max_heap_audit`, and sequential chains; measured: 29 passed across all CI legs). The binary is built with `--profile release-nolto` (`inherits = "release"`, `opt-level = 3`, `lto = false`) because these tests exercise runtime behaviour rather than optimized codegen; skipping ThinLTO removes most of the phase duration (dominated by `codegen-units = 1` recompilation on Windows). `--no-fail-fast` sits before the `--` separator so a failure in one of the three targets (`rt_constraints`, `cabsim_stereo`, `models`) does not stop the others from running; the aggregated exit status still fails the phase.
5. **`rt-deadline` (`phase5`):** Resolves a core with `nam_perf_gate pick-core` (exporting `NAM_BENCH_CORE`, with per-test-thread pinning performed in Rust via `sched_setaffinity`, or declaring `GAP no-bench-core` if unresolved in non-strict mode) and runs `cargo test --locked --release --features testing,pinned --test rt_pinned rt_deadline:: -- --include-ignored --test-threads=1 --nocapture` (measured: 16 passed in ~22 s). On the non-strict `GAP no-bench-core` path the phase returns before running any test, so the gap is recorded; a timeout or non-zero exit from `pick-core` is `FAIL` before the gap is considered. Processing budget enforcement ($p99 < 1.33\text{ ms}$ for 64-sample blocks at 48 kHz across all SKUs, including A2-Max `test_rt_deadline_a2_max` at $p50 \approx 135.5\ \mu\text{s}$, $p99 \approx 200.5\ \mu\text{s}$), measured with `LatencyHistogram` (256 log-linear sub-bins, relative error bound $\le 12.5\%$) paired with `ExactLatencyReservoir` for exact $p99$ arbitration. Under `--strict` (`NAM_RT_STRICT=1`), any environmental preflight failure or missing core fails fail-closed.
6. **`rt-jitter` (`phase6`):** Inherits or resolves `NAM_BENCH_CORE` via `pick-core` (returning `GAP no-bench-core` before running tests when unresolved in non-strict mode, or failing under `--strict`) and runs `cargo test --locked --release --features testing,pinned --test rt_pinned rt_jitter:: -- --include-ignored --nocapture` (measured: 1 passed in ~4.4 s): measures processing latency distribution and context switch telemetry (`cs_vol`, `cs_invol` via `getrusage(RUSAGE_THREAD)`) under CPU contention (`stress-1`, `stress-2`, `saturate-N`) across $\ge 16384$ blocks with initial 512-block cache/branch warmup. When preflight is inconclusive or the model fixture is unavailable, the test calls `report_skip` (`rt_jitter_inconclusive` / `rt_jitter_model_missing`) in non-strict mode or fails closed when `NAM_RT_STRICT=1`. Only an executed measurement emits `[STATUS] RT_JITTER measured blocks=<n>`; `tests-long.sh` requires that marker in `long-rt-jitter.log` (stripping ANSI codes first), recording `GAP rt-jitter-not-measured` in non-strict mode or `FAIL` under `--strict` whenever the marker is absent. Linux is the only platform that reports `cs_vol`/`cs_invol`; on non-Linux hosts the pinned target still compiles and the receipt prints `cs_vol=N/A cs_invol=N/A` rather than inventing zeros. When `NAM_BENCH_CORE` is set, the DSP thread runs pinned to the isolated core while stress workers saturate the remaining cores, proving zero deadline violations under full memory/L3 load (measured on 16-thread Ryzen 7 5700U with `saturate-15`: $p50 \approx 114.5\ \mu\text{s}$, $p99 \approx 169.5\ \mu\text{s}$, $\text{max} \approx 258.5\ \mu\text{s}$, 0 violations).
7. **`loom` (`phase7`):** `cargo test --locked --release --test loom_tests --config "target.'cfg(all())'.rustflags=['--cfg','loom']" -- --nocapture` (profile `target/long/loom`, measured: 7 passed in ~49 s; `--config` appends `--cfg loom` to the flags in `.cargo/config.toml` instead of replacing them, so the loom alias applies to every target and any inherited `RUSTFLAGS` is ignored): Loom model verification for lock-free queues and atomic bitmasks.
8. **`perf` (`phase8`):** `nam_perf_gate run --check` (with `--bench-core` when `pick-core` succeeds and `--strict` when requested): automated benchmark regression check against the baseline contracts.

#### 5.3.1 Numeric Telemetry (`fidelity-metrics-<NAM_RUN_ID>.jsonl`)

The long suite writes one telemetry stream per run, `target/logs/fidelity-metrics-<NAM_RUN_ID>.jsonl`, exported to the test processes as `NAM_METRICS_JSONL`. The stream is truncated before `phase1` and is append-only afterwards, so concurrent or consecutive runs never mix rows:

- **Fidelity rows** (`kind: fidelity`): ESR, ESR dB, SNR, MR-STFT and MSE for every model exercised by the fidelity helpers, emitted by `tests/common/validation.rs` through the existing metric sink. The fixed fallback `target/logs/fidelity-metrics.jsonl` remains only for isolated consumers that do not export `NAM_METRICS_JSONL`.
- **Heap rows** (`kind: heap_alloc`): `scenario` and `allocations` totals measured under `TrackingGuard` with `get_alloc_count()` in `phase4`. These rows are telemetry only; the zero-allocation assertions remain the gate.

The file is a diagnostic enrichment, never a gate: a missing sink is ignored, and no phase is promoted or demoted from its presence.

### 5.4 Structured Audit Receipt (`long-audit-receipt.jsonl`)

Each phase appends a structured record to the run-scoped staging file `target/logs/long-audit-receipt.<NAM_RUN_ID>.partial.jsonl` using the Rust binary `nam_long_receipt`. After `summary` and `validate` succeed, a full run (no `--only`) publishes the staged receipt atomically with `mv -f` to the canonical `target/logs/long-audit-receipt.jsonl`; a failed run keeps only its `.partial` for diagnosis and never replaces the previous canonical receipt. An `--only` run keeps its run-scoped `.partial` and never publishes, so a partial scope can never back certification.

```json
{
  "phase_id": "phase1",
  "name": "catch-all",
  "status": "PASSED",
  "duration_ms": 42000,
  "tests_executed": 26,
  "gaps": [],
  "timestamp": "2026-08-14T03:00:00Z",
  "run_id": "20260814T030000Z-1",
  "git_sha": "e2d090c…",
  "git_dirty": false
}
```

- **Receipt Statuses:** `PASSED`, `FAILED`, `SKIPPED`, `INCONCLUSIVE`, `SKIP_CAPABILITY`, `NOT_RUN`, `SIMULATED`. The suite line uses `PASSED`, `FAILED`, `COMPLETED_WITH_GAPS`, or `SIMULATED`.

- **Optional Gaps:** a phase line may carry `optional_gaps` (additive, omitted when empty). These are typed skips of optional non-distributable fixtures reported for traceability and counted in the receipt, but they never enter `gaps`, never downgrade `OVERALL` to `COMPLETED_WITH_GAPS`, and never fail `validate --strict`. Missing mandatory fixtures remain blocking gaps or failures.

- **Additive Test Units:** a phase line may carry optional `cargo_tests` (Cargo `test result:` count) and `matrix_cells` (distinct `TEST_RESULT[...]=PASS` cells). Both are additive (`serde(default)`, omitted when unknown) and are never mixed with the legacy `tests_executed` field or with `gaps`: gaps are always a separate blocking list. The derived `overall` line sums a single unit (`cargo_tests` when every phase declares it; otherwise `matrix_cells` when every phase declares it) and only falls back to summing the legacy `tests_executed` field for old/mixed receipts. `cargo_tests_total()` and `matrix_cells_total()` expose sums of declared fields; no sum of distinct units is presented as a test count.

- **Provenance and Typed Reason:** every line carries `run_id` (from `NAM_RUN_ID`), `git_sha` and `git_dirty` (captured by `nam_long_receipt` itself, never by the shell). A `FAILED` line also carries a typed `reason` — `GENERATOR_DRIFT`, `MISSING_BASELINE`, `INCOMPARABLE_ENVIRONMENT`, `TEST_FAILURE`, `TIMEOUT`, or `PREFLIGHT_FAILURE` — so root causes are machine-readable. All four fields are additive on read (`serde(default)` / `skip_serializing_if`), so historical receipts keep parsing. Under `validate --strict`, every phase line must carry all three provenance fields, must not be from a dirty tree, and all lines must share the same `run_id`/`git_sha`.

- **Verdict Lines:** the human summary separates `PROVENANCE` (from `preflight-freshness`), `FIDELITY` (only `preflight-catalog` and `phase1`; structural/memory/concurrency phases `phase3`, `phase4`, and `phase7` are excluded), `PERF`, `PERF_REGRESSION`, `RT_DEADLINE`, and `RT_JITTER`. When `PROVENANCE` is `FAIL`, `FIDELITY` reports `NOT_VERIFIED`: stale fixtures cannot back either a green or a red fidelity assertion.

- **RT Verdict Mapping:** `RT_DEADLINE` and `RT_JITTER` share one exhaustive mapping over `LongPhaseStatus` (no wildcard arm): `FAILED → FAIL`, `SKIPPED`/`INCONCLUSIVE → INCONCLUSIVE`, `SKIP_CAPABILITY → SKIP_CAPABILITY`, `NOT_RUN`/`SIMULATED → NOT_RUN`, `COMPLETED_WITH_GAPS → INCONCLUSIVE`, and `PASSED → PASS` only when the phase has no declared gap. A phase selected but not measured can never report `PASS`.

- **Aggregated Overall Gaps:** The terminal `overall` record aggregates the deduplicated union of gaps from all phases prefixed by `phase_id` (`<phase_id>:<gap_id>`), guaranteeing full traceability and exact match with `overall.gaps.len()`.

- **Performance Regression Integration:** `PERF` derives from the `phase8` line: `PASS` only when the phase passed without a `perf-baseline-missing` or `perf-incomparable-environment` gap; `NOT_VERIFIED` for a missing baseline (`reason: MISSING_BASELINE`), an incomparable environment (`reason: INCOMPARABLE_ENVIRONMENT`), or a gap/skipped phase; `FAIL` for any other failure. `PERF_REGRESSION` is the comparison verdict and only has meaning when `PERF` is `PASS`: it is evaluated dynamically from `target/logs/regression_phase_receipt.jsonl` (within 24 hours / matching run ID), emits `NOT_RUN` when `PERF` is `NOT_VERIFIED`/`NOT_RUN`, and emits `FAIL` when `PERF` is `FAIL`. A `PERF_REGRESSION: FAIL` promotes `OVERALL` to `FAILED`, emits `ERROR: perf_regression — FAILED`, and causes `utils/tests-long.sh` to fail closed. A missing baseline or incomparable environment never produces `PERF_REGRESSION: FAIL`.

- **Simulated Receipts:** Pre-registered receipts with status `SIMULATED` carry `tests_executed: 0` without executing any test. The derived suite line is `SIMULATED` and every verdict line reads `NOT_RUN` (`PROVENANCE`, `FIDELITY`, `PERF`, `RT_DEADLINE`, `RT_JITTER`, `PERF_REGRESSION`); a simulated receipt never prints `OK`/`PASS`, and strict verification (`--strict`) always rejects it.

- **Typed Markers:** Discrepancies or skips must emit recognized markers parsed into typed gaps:

  - `[STATUS] SKIP_CAPABILITY reason="<detail>"`: Hardware or ISA absence.
  - `[STATUS] SKIP_OPTIONAL reason="<detail>"`: Missing non-distributable optional model.
  - Optional model skips must use `neural_amp_modeler_rs::testing::report_skip(test, reason)` (reasons `models_nondist_absent`, `models_nondist_empty`, `community_model_absent:<file>`), never a bare `println!`/`eprintln!`: only `report_skip` writes the current run's skip log (`target/logs/skips-<NAM_RUN_ID>.jsonl`, or `target/logs/skips.jsonl` without a run id). The three optional reasons are emitted as `[STATUS] SKIP_OPTIONAL`, recorded in `optional_gaps`, and are non-blocking under `--strict`; every other `report_skip` reason remains a blocking `[STATUS] SKIP_CAPABILITY` gap.
  - `[STATUS] KNOWN_GAP id="<id>" reason="<detail>"`: Upstream gap under active tracking.
  - `[STATUS] INCONCLUSIVE reason="<detail>"`: Measurement bypass in non-calibrated environments.

- **Fail-Closed Invariant:** `overall: PASSED` is emitted only when all phases complete with `gaps: []` and no timed phase executed zero tests. `nam_long_receipt validate` is a **semantic** verifier — never a substring search: it enforces the canonical roster (`CANONICAL_ROSTER`: 5 preflights + `phase1`..`phase8` + terminal `overall`), rejecting empty/partial receipts, missing/duplicate/unknown IDs, a timed phase that claims `PASSED` with zero executed tests, and a declared `OVERALL:` verdict that disagrees with the verdict derived from the phase/gap evidence (a forged/injected `OVERALL: PASSED` line — including one pasted into a comment — is rejected at parse time). In strict mode (`--strict`) it additionally rejects any declared blocking gap or failure, any `FAILED` line without a typed `reason`, and any phase line with missing/dirty/mixed provenance; `optional_gaps` are admitted and counted, never rejected. A structurally valid receipt whose `overall` verdict is `FAILED` is reported by `validate` with exit code `4` (the audit is rejected but the receipt is not corrupt; exit `1` remains reserved for a corrupt or invalid receipt), and `utils/tests-long.sh` does not duplicate that failure as a derived `receipt-validation` entry. Verification is enforced via:

  ```bash
  cargo run --locked -p nam-qa --bin nam_long_receipt -- validate --strict --out target/logs/long-audit-receipt.jsonl
  ```

  The roster is a parameter (`LongAuditReceipt::semantic_verdict_with_roster` /
  `campaign_strict_verdict_with_roster`) so downstream producers (hosts,
  standalone applications, plugins) reuse the exact schema and semantics with
  their own phase matrix.

  When running with `--only <name>[,<name>]`, the runner selects phases by their display name (`preflight-*`, `catch-all`, `soak`, `isa-codegen`, `heap-audit`, `rt-deadline`, `rt-jitter`, `loom`, `perf`; `tests-long.sh --help` prints the table); unselected phases are recorded as `SKIPPED` under their canonical `phase_id` (`phase1`..`phase8`, `preflight-*`). The receipt tools also accept the `phase_id` in `--only`. Both `nam_long_receipt summary --only <phases>` and `nam_long_receipt validate --only <phases>` natively recognize `--only`, ensuring unselected phases do not cause strict validation failures or spurious regression flags.

- **Referenced-Artifact Provenance:** each JSONL line may carry the optional
  SHA-256 of the artifacts that backed its verdict — `oracle_sha256`,
  `fixture_sha256`, `artifact_sha256` (producer-neutral names; no host-specific
  field is ever encoded). The fields are omitted when absent
  (`skip_serializing_if`) and default when absent on read (`#[serde(default)]`),
  so historical goldens remain byte-compatible. `nam_long_receipt append`
  accepts `--oracle-sha256` / `--fixture-sha256` / `--artifact-sha256`.

### 5.5 Build Target Segregation (`CARGO_TARGET_DIR`)

`utils/tests-long.sh` segregates build outputs by profile under `target/long/`, so that switching `--features heap-audit` or `RUSTFLAGS="--cfg loom"` does not invalidate the cache of the other phases:

- `target/long/release`: preflights and phases 1, 2, 3, 5, 6 and 8.
- `target/long/heap-audit`: phase 4 only.
- `target/long/loom`: phase 7 only.

`target/long` is removed at the start only when `--only` is not used; `--only` keeps the caches for iterative reruns. The phase 4 filter is `--no-fail-fast --test rt_constraints --test cabsim_stereo --test models -- --include-ignored heap_audit`: the heap-audit tests are compiled only with `--features heap-audit`, so phase 1 never runs them, the filter also covers the non-ignored ones, and `--no-fail-fast` (before `--`) guarantees that all three targets execute even if one fails. Phase 4 compiles with `--profile release-nolto` to skip ThinLTO.

### 5.6 Long Suite Workflow on GitHub Actions (`.github/workflows/long.yml`)

The long QA audit can be dispatched manually by maintainers at the end of an epic or before a release via GitHub Actions:

- **Trigger:** Manual (`workflow_dispatch`), **zero inputs**, through the GitHub Actions web UI (`Actions → Long QA Suite → Run workflow`) or the GitHub CLI:

  ```bash
  gh workflow run long.yml --ref dev
  ```

- **Operator Runbook (Branch & Provenance Check):** When dispatching `Long QA Suite` from the GitHub Actions web UI ("Use workflow from"), **explicitly select the target branch** (e.g. `dev`) rather than leaving the dropdown on `main` when certifying an unmerged integration branch. The workflow has no `ref` input; the selected branch is the checkout. For a candidate release, dispatch from the exact commit/tag branch. Always verify the summary header (`Long QA Suite (refs/heads/<branch> @ <sha>)`), `target/logs/ci-provenance.log`, and the dashboard commit line in `$GITHUB_STEP_SUMMARY` to confirm that the workflow executed against the expected commit SHA and package version.

- **Platform matrix (`long-qa` job):** Five legs run in parallel with `fail-fast` disabled, mirroring the platforms of `ci.yml`: `x86_64-linux` (`ubuntu-26.04`, x86-64-v3, reference leg), `linux-arm64` (`ubuntu-26.04-arm`), `macos-arm64` (`macos-latest`, Apple Silicon), `windows-x64` (`windows-2025`, x86-64-v3 MSVC) and `windows-arm64` (`windows-11-arm`). The Linux and macOS legs run the identical strict phase list (`--strict`); the Windows legs run the reduced scope of §3.10 (including `preflight-render`, omitting `preflight-package` and `--strict`). The macOS leg puts Homebrew `bash` and GNU `coreutils` (`timeout`) first on `PATH`; every Windows leg runs under Git for Windows `bash` with `NAM_PHASE_TIMEOUT_S=1800` to absorb cold release builds on hosted runners. Only the `x86_64-linux` leg runs the AVX-512 cross-ISA gate (`utils/remote-simd-gate.sh --skip-bench`) and the fidelity dashboard, because their references are AVX-512 hardware and the calibrated x86 Zen3 host class. Logs and receipts are uploaded per leg as `long-logs-receipts-<leg>`.

- **Configuration (fixed, recommended):** The workflow exports `CARGO_TARGET_DIR: target/long/release` at the workflow level (shared by `Swatinem/rust-cache`, the release build gate, `tests-long.sh`, and `quality-dashboard.sh`), records `target/logs/ci-provenance.log` and `target/logs/evidence-manifest.json`, provisions C++ mirrors under `lib_quiet=1`, and runs `--strict` on the Linux and macOS legs (Windows legs omit `--strict` and `preflight-package`; see §3.10) with `preflight-render,preflight-catalog,preflight-package,preflight-freshness,preflight-simd-probe,phase1,phase2,phase3,phase4,phase7` (3,122 executed tests on `x86_64-linux`: `preflight-catalog`=1, `catch-all`=3,061, `soak`=22, `isa-codegen`=2, `heap-audit`=29, `loom`=7; lazy-skipping the `nam_perf_gate` build when `phase5`, `phase6`, and `phase8` are unselected), followed by `./utils/remote-simd-gate.sh --skip-bench` (10 mandatory AVX2 → AVX-512 cross-ISA parity cases plus `avx512-unit` executing `isa_contract`, `--lib`, and `prop_dot_product_avx512_vs_scalar` under `--features avx512`). There are no `phases`, `strict`, or `ref` questions on dispatch; changing any of these requires editing the workflow and going through PR review.

- **Release compilation gate:** Before the long phases, the workflow runs `cargo build --locked --release --workspace --features testing,rt-hardening` and `cargo test --locked --release --features testing,rt-hardening --no-run` inside `target/long/release`. This proves the publishable release profile and every workspace member compile while pre-warming all release test binaries outside the timed execution phases (`preflight-catalog`, `catch-all`, and the subsequent `quality-dashboard.sh` run). PGO/BOLT are not applicable to this crate; `cargo package --locked` plus `consumer-smoke` remain the packaging gate in `preflight-package`.

- **Quality Dashboard (mandatory, always):** Every run executes `./utils/quality-dashboard.sh --check docs/quality-contract_x86_zen3_laptop.json --fidelity-only` after the long audit phases, including when the suite fails (`if: always()`). CI checks audio fidelity and parity only; latency/performance envelopes are not evaluated because cloud runners are not comparable to the calibrated reference machine. Provenance is self-contained: the dashboard deletes its own `fidelity_metrics.jsonl` and `dashboard_phase_receipt.jsonl` at start and only reuses phases whose `run_id` matches `NAM_RUN_ID`, so it cannot certify fidelity from another run's file. Absence or refusal of evidence remains a gap, never a pass.

- **Default Exclusion Policy:** The default phase list excludes `phase5` (RT deadline), `phase6` (RT jitter), and `phase8` (perf gate). Shared cloud virtual machines exhibit significant scheduling jitter and noisy-neighbor virtualization overhead, making them unsuitable as calibrated real-time performance arbiters.

- **Artifacts:** On completion, the workflow publishes the execution logs and receipts (`target/logs/**`) as workflow artifacts with 14-day retention, alongside step summary metrics in `$GITHUB_STEP_SUMMARY`. The upload uses `if-no-files-found: error`, so an empty evidence set fails the job instead of passing silently.

- **Dynamic Audit Matrix (`dynamic-audit` job):** In the same `workflow_dispatch`-only workflow, four parallel legs run on `ubuntu-26.04` with `fail-fast: false`, floating `nightly` (`--component miri,rust-src`), segregated `Swatinem/rust-cache` (`shared-key: dynamic-<phase>`), and `env -u CARGO_TARGET_DIR`: `miri` (`--only miri`, `timeout-minutes: 45`), `asan` (`--only asan`, `timeout-minutes: 45`), `tsan` (`--only tsan`, `timeout-minutes: 45`), and `fuzz` (`--only fuzz --fuzz-seconds 60`, `timeout-minutes: 30`, installing `cargo-fuzz` `0.13.2` via `cargo install --locked`). Each leg publishes `qa-summary` and uploads `target/logs/**` as `dynamic-audit-logs-<phase>`; on failure, `fuzz` also uploads `fuzz/artifacts/**` (`if-no-files-found: ignore`). See [§13](#13-out-of-band-dynamic-audit-utilsdynamic-auditsh).

---

## 6. Ignored-Test Policy

Tests annotated with `#[ignore]` represent rigorous or long-duration validations, not deprecated code. Every ignored test must belong to one of two categories:

1. Invoked by `utils/tests-long.sh` during nightly or pre-release auditing.
2. Accompanied by an explicit on-demand reason in the source comments (`// on-demand: <reason>`), explaining when and how it should be run manually.

---

## 7. Execution Policies & Operator Delegation

The test framework applies two distinct execution paradigms depending on the operational goal:

### 7.1 Fail-Fast Policy (`utils/tests-quick.sh`)

- **Goal:** Minimize feedback latency during local development and pre-commit checks.
- **Behavior:** Halts immediately on the first failure (`set -e`, standard bash error traps).

### 7.2 Complete View Policy (`utils/tests-long.sh`)

- **Goal:** Provide a comprehensive status report across all functional domains for pre-release and nightly certification.
- **Behavior:** Continues through all phases despite individual target failures, aggregating logs and compiling the final audit receipt.

### 7.3 Operator Delegation

The long audit suite (`utils/tests-long.sh`), baseline renewal (`nam_perf_gate run --bootstrap-baseline`), and contract snapshots (`utils/quality-dashboard.sh --save`) are executed **exclusively by human operators** on calibrated, isolated machines. The complete manual testing protocol and release certification checklist reside in [functional-tests.md](functional-tests.md).

The performance gate is **fail-closed**: a missing baseline is `MISSING_BASELINE`, and a fingerprint drift (CPU model, ISA, toolchain, governor, pinned core) is `INCOMPARABLE_ENVIRONMENT` — neither silently re-creates or ignores a baseline; renewal is an explicit operator operation under a calibrated environment. The baseline fingerprint schema also records audit and provenance metadata (`git_commit`, optional `git_dirty`, and optional `cargo_lock_sha256`). Divergence in these audit fields emits informational diagnostic warnings to `stderr` without failing the gate, preserving strict backward compatibility with legacy baseline files. The gate binary `nam_perf_gate` is reusable by downstream suites (built from the repository via `cargo build -p nam-qa --bin nam_perf_gate`); `coverage`/`expected-count`/`verdict` accept an external `--manifest` of expected ids (trailing-`*` group patterns) so any Criterion suite is verified without engine-internal names. See [benchmarks.md §4](benchmarks.md) for the full contract.

---

## 8. Measurement & Perceptual Validation Framework

Audio fidelity assessment combines physical error metrics with perceptual domain envelopes, documented in [perceptual_validation.md](perceptual_validation.md).

### 8.1 Integration with Test Targets

| Test Target                 | Metrics Evaluated                                 | Purpose                                                    |
|:--------------------------- |:------------------------------------------------- |:---------------------------------------------------------- |
| **`cpp_parity`**            | ESR, SNR, PSNR, MSE, MAE, Anchor SNR              | Interoperability with upstream C++ reference               |
| **`golden_vectors`**        | Per-model ESR thresholds, MSE, SNR                | Long-term regression gate against frozen binary outputs    |
| **`isa_parity`**            | ESR cross-ISA budgets, self-consistency (MSE = 0) | Architectural determinism across AVX2, AVX-512, and scalar |
| **`spectral_fidelity`**     | ASR, Farina FR+THD, THD+N (AES17), IMD (SMPTE)    | Aliasing and non-linear distortion characterization        |
| **`reference_oracle_f64`**  | ESR (f64 vs. f32), decomposed error sources       | Numerical ideality and activation precision budgeting      |
| **`threshold_calibration`** | Per-model ESR/SNR baselines, Fidelity Margins     | Calibration and noise-envelope definition                  |

### 8.2 Core Principles

- **Dual Reference Systems:** Parity (C++ NAMCore f32) measures implementation alignment; absolute fidelity (f64 Oracle) measures intrinsic precision loss from single-precision approximations. Discrepancies between both references mandate review; neither oracle overrides the other unconditionally.
- **Fail-Closed Oracle Domain:** `oracle_domain`/`try_oracle_forward` define the topologies the f64 oracle can represent. Unknown architectures, containers, slimmable WaveNet, A1 per-array head convolutions, unsupported post-stack head activations, A1 models without exactly two arrays, and multichannel Linear geometries return `OracleError`; `oracle_forward` panics with that error instead of returning a zero vector that could be mistaken for silence. Use `oracle_linear_multichannel` for multichannel Linear models. WaveNet post-stack heads are supported: canonical NAMCore `kernel_sizes` (multi-stage, activation before each conv, weights before `head_scale`) and the legacy Rust-only singular `kernel_size` are parsed independently in `src/testing/reference_oracle/wavenet.rs`. `tests/models/post_stack_head_parity_test.rs` pins the oracle against NumPy anchors and the live C++ render. New oracle callers should prefer `try_oracle_forward`.
- **Fail-Closed ESR:** Use `try_compute_esr_f64` for any metric that feeds an acceptance threshold. It rejects unequal lengths, empty inputs, and non-finite samples with `EsrError`; a zero reference returns `0.0` for zero noise and `+inf` for nonzero noise, which threshold gates must reject. `compute_esr_f64` remains unchanged for compatibility and informational reporting only; it compares the common prefix and returns `0.0` for empty inputs.
- **Energy-to-Signal Ratio (ESR) & Signal-to-Noise Ratio (SNR):** Exact zero comparisons (`noise_power == 0.0`, `signal_power == 0.0`) govern edge conditions. Bit-identical parity yields `SNR = +∞` (and `ESR = 0.0` / `ESR_dB = -∞`). Any non-zero error energy, even at the sub-epsilon numerical noise floor ($\sim 10^{-16}$, e.g. 5–6 ULPs across samples), yields finite logarithmic values, preventing false infinities during high-fidelity model validation.
- **Off-RT Execution:** All perceptual and spectral metrics allocate memory and run strictly off-RT. Hot-path audio threads use sample-peak detection only.

### 8.3 Cross-ISA Verification & Declared Skips (`SKIP_CAPABILITY`)

The test suite enforces a strict boundary between **single-architecture determinism** and **cross-ISA numerical parity**:

1. **Declared Skips (`SKIP_CAPABILITY`):**

   - The engine targets `x86-64-v3` (AVX2, FMA, BMI2) on x86_64 and NEON on aarch64 as its strict compile-time baselines. On host machines without AVX-512 hardware or when compiling without `--features avx512`, AVX-512 execution paths cannot physically run.

   - Tests in [tests/parity/isa_parity.rs](https://github.com/fabiohl/NeuralAmpModeler-rs/blob/main/tests/parity/isa_parity.rs) detect missing hardware capabilities or disabled Cargo features via `skip_if_unsupported!` and emit machine-parseable markers:

     ```text
     [STATUS] SKIP_CAPABILITY reason="<reason>:<test_name>"
     ```

   - In local runs and the QA dashboard ([utils/quality-dashboard.sh](https://github.com/fabiohl/NeuralAmpModeler-rs/blob/main/utils/quality-dashboard.sh)), the AVX2-vs-AVX2 self-consistency phase (`isa_self_consistency`) executes the 10 empirical model checks (7 standard and 3 exact-grade HF models) under `NAM_METRICS_JSONL`, recording empirical per-model MSE. The inter-ISA matrix (`isa_parity_cross_isa`) is declared as an explicit gap (`cross_isa_matrix_requires_avx512_remote`), avoiding false failures while preventing unvetted assumptions. This gap is `GAP` in the matrix: no AVX2 vs AVX-512 comparison is counted as executed until the operator runs the x86-64-v4 recipe on a host with AVX-512 (e.g. AWS EC2 `c8id.16xlarge`, operator-only); a `SKIP_CAPABILITY` is never counted as a comparison.

2. **`FIDELITY: OK` Scope Boundary:**

   - A local test run reporting `FIDELITY: OK` validates that all active single-architecture mathematical reference oracles (`reference_oracle_f64`), committed golden vectors (`golden_vectors`), and C++ reference parity (`cpp_parity`) passed within contractual error budgets on the local host architecture.
   - **`FIDELITY: OK` does NOT cover cross-ISA parity.** Local self-consistency (AVX2 vs. AVX2) guarantees local model determinism across execution runs, not numerical identity across differing SIMD instruction sets. Bitwise identity requires explicit per-sample representation verification (`f32::to_bits()`).

3. **Remote SIMD Verification (`utils/remote-simd-gate.sh`):**

   - Cross-ISA parity (AVX2 vs. AVX-512) runs on AVX-512 hardware or under emulation with [utils/remote-simd-gate.sh](https://github.com/fabiohl/NeuralAmpModeler-rs/blob/main/utils/remote-simd-gate.sh). Comparative SIMD micro-benchmarks run only on native hardware:

     ```bash
     # Execute under Intel SDE emulator:
     ./utils/remote-simd-gate.sh --sde

     # Execute on native AVX-512 hardware:
     ./utils/remote-simd-gate.sh

     # Specify custom destination for the receipt JSONL:
     ./utils/remote-simd-gate.sh --out target/logs/remote-simd-receipt.json
     ```

   - The script first runs `simd_probe --check-avx512` (unless `--sde` or an SDE runner is active); hosts without AVX-512 emit `PHASE: preflight GAP avx512-not-detected` (`RESULT: PASS_WITH_GAPS`) without claiming parity. When AVX-512 or SDE is active, `parity` compiles with `--features avx512 --include-ignored`, exports `NAM_SIMD_PARITY_JSONL=target/logs/remote-simd-parity-<NAM_RUN_ID>.jsonl`, executes the 7 mandatory `avx2_vs_avx512` Fast cases and 3 Standard/HF cases at 48 kHz (`MANDATORY_AVX512_PARITY_CASES`; the VNNI/BF16 path no longer exists and is not part of the contract), and reconciles the JSONL fail-closed via `nam_simd_parity` (rejecting missing/unreadable files, write errors, stale `run_id`, missing/duplicate/unexpected cases, missing fixtures, or failed/out-of-budget comparisons). The subsequent `avx512-unit` phase builds every target once under `--features testing,avx512`, then executes `isa_contract` in the canonical `release` (ThinLTO) profile because it inspects generated code, while the `--lib` runs (default and `avx512 --include-ignored` math sweeps) and `prop_dot_product_avx512_vs_scalar` use `--profile release-nolto` to avoid a second ThinLTO graph; output goes to `target/logs/remote-simd-unit.log`. Native runs also generate a Criterion receipt at `target/logs/remote-simd-receipt.json`; SDE and `--skip-bench` runs do not. The Criterion receipt is generated with `--check`, so a non-PASS benchmark ROI verdict fails the `bench` phase.

---

## 9. Test Value Hierarchy

Tests are categorized into three hierarchical tiers based on the guarantees they provide:

| Tier    | Category                                                     | Primary Guarantee                                | Execution Target                                                                  |
|:-------:|:------------------------------------------------------------ |:------------------------------------------------ |:--------------------------------------------------------------------------------- |
| **1🔴** | Upstream parity (`golden_vectors`, `cpp_parity`)             | Compatibility with the NAM ecosystem             | Quick tests + Long `catch-all`                                                    |
| **1🔴** | Real-time safety (`heap-audit`, zero-alloc hot-path)         | Zero dynamic allocation on audio thread          | Long `heap-audit`                                                                 |
| **1🔴** | Parser security & robustness (`.nam` / `.namb` fuzzing, CRC) | Memory safety and format integrity under attacks | Quick tests + Long `catch-all`                                                    |
| **2🟠** | Spectral fidelity (ASR, Farina FR+THD, THD+N AES17)          | Clean frequency response and low aliasing        | Quick tests + Long `catch-all`                                                    |
| **2🟠** | Mathematical correctness (vs. `f32::tanh` / `f64::tanh`)     | Activation approximations within tolerance       | Quick tests + Long `catch-all`                                                    |
| **2🟠** | f64 Oracle, Cross-ISA determinism, RT deadline budget        | Absolute precision, portability, and latency     | Quick tests (f64/self-consistency) + Long `catch-all`/`isa-codegen`/`rt-deadline` |
| **3🟡** | Kernel regression locators (`avx2_vs_scalar`, GEMV, conv)    | Pinpoint localized SIMD regression sites         | Quick tests + Long `catch-all`                                                    |
| **3🟡** | Approximation consistency checks (`nr2_vs_nr1`, Padé)        | Relative numerical stability across variants     | Long `catch-all`                                                                  |
| **3🟡** | Proptest mathematical invariant sweeps                       | Stochastic exploration of numerical edge cases   | Quick tests (non-ignored) + Long `catch-all` (including ignored)                  |

### 9.1 Stochastic Proptest Tolerance Scaling

When executing property-based tests across randomized input vectors ($N \le 1024$ in $[-1.0, 1.0]$), accumulated single-precision rounding error scales with vector length and magnitude. Tolerances must be scaled by the $L_1$ norm of the product terms to prevent cancellation false positives:

$$\text{threshold} = 10^{-6} \times \max\left(1.0, \sum_{i=1}^N |x_i \cdot y_i|\right)$$

### 9.2 Virtualized & Cloud Execution Caveats

When running audits inside virtualized environments (e.g., cloud VMs):

- **Timing & Jitter (Phases 5 & 6):** Hypervisors cannot guarantee hard-real-time clock stability or dedicated CPU governors. The suite detects virtualized environments and classifies jitter deviations as `INCONCLUSIVE`, preventing false failures on hard functional gates.
- **SIMD Micro-benchmarking:** Gating scripts (`utils/remote-simd-gate.sh`) use Criterion statistical confidence intervals ($p < 0.05$) to ensure decisive comparative evaluations across ISAs.

---

## 10. Quality Contract

The Quality Contract establishes an immutable baseline that freezes audio fidelity and inference latency to prevent silent regressions.

### 10.1 Architecture & Governance

The contract is governed by [utils/quality-dashboard.sh](https://github.com/fabiohl/NeuralAmpModeler-rs/blob/main/utils/quality-dashboard.sh) against the canonical schema file [docs/quality-contract_x86_zen3_laptop.json](quality-contract_x86_zen3_laptop.json):

```bash
# Check current build against baseline contract
./utils/quality-dashboard.sh --check docs/quality-contract_x86_zen3_laptop.json

# Freeze current results as the baseline contract (Human operator only)
./utils/quality-dashboard.sh --save docs/quality-contract_x86_zen3_laptop.json
```

The dashboard also accepts `--fidelity-only` to check fidelity and parity without the performance baseline. Full `--check` (including the `regression_gate` performance domain across all 30 Criterion benchmarks) remains receipt 5 for release certification and was measured at **387 s** (~6.5 min) end-to-end on the calibrated `x86_zen3_laptop` host (`dfe3cd6`). The `--fidelity-only` check re-executes its suites without benchmarks and was measured at ~134–185 s cold (~24 s warm shared `CARGO_TARGET_DIR`). `.github/workflows/long.yml` runs it mandatorily in `--fidelity-only` mode on the `x86_64-linux` reference leg only, since cloud runners are not comparable to the calibrated reference machine and the contract is keyed to the x86 Zen3 host class.

The exit status is the `nam_quality` status (`0` success, `1` run-time failure or failing contract, `2` usage error). If the dashboard itself succeeds but the status carrier (`target/logs/quality-dashboard-status.tsv`) or the `RESULT:` line cannot be recorded, the script exits `1`.

The dashboard counts executed tests from the canonical libtest `test result: ok. N passed` summary (after stripping ANSI escapes), summing every command of a phase. A phase with no `test result` line fails closed with the typed reason `no_test_result`; per-test `test … ... ok` lines are never counted, so `--nocapture` output cannot undercount a green phase. `lstm_activation_precision` runs `structural` plus the ignored `gain` and `gain_stress_v2` SNR characterizations (`--include-ignored`), populating the `ACTIVATION PRECISION` dashboard tables. By default, `isa_parity_cross_isa` records `SKIP_CAPABILITY` even on AVX-512 silicon (`avx512_feature_disabled_by_policy`), preserving the production `x86-64-v3` (AVX2) build policy; it executes `avx2_vs_avx512` (`--features testing,avx512 --include-ignored`) only when explicitly opted in via `NAM_DASHBOARD_AVX512=1` (or when `nam_quality` itself was built with `--features avx512`). After the dashboard phases run, `utils/quality-dashboard.sh` reconciles that phase against the remote SIMD parity receipt (`target/logs/remote-simd-parity-<NAM_RUN_ID>.jsonl`) via `nam_quality reconcile`: when the receipt reconciles for the same `run_id` the phase is promoted to `PASS` with the real case count, otherwise the typed gap `cross-isa-receipt-absent-or-mismatched` is propagated into the `RESULT:` line, so the human verdict can never report `gaps=none` while the JSONL still carries a `SKIP_CAPABILITY` phase.

`freshness` is a provenance phase, not a fidelity phase. The dashboard reports it separately as `PROVENANCE: OK|FAIL|NOT_RUN`; when provenance is `FAIL`, `FIDELITY` becomes `NOT_VERIFIED` rather than `FAIL`, because stale fixtures cannot back either a green or a red fidelity assertion. The `--save` gate refuses a failed fidelity phase and a failed provenance phase, while performance `NOT_VERIFIED` never blocks. When `--save <new-contract.json>` targets a path that does not yet exist, `nam_quality` initializes the contract directly from `CANONICAL_FIDELITY_SPECS` and `RT_BENCH_TABLE` in `src/testing/qa/ids.rs` using the freshly verified run (refusing `--fidelity-only` initialization so a contract can never be born without performance baselines).

The `third_party` phase verifies provenance, not mere presence: `NeuralAmpModelerCore` and `NeuralAmpModelerPlugin` must be git checkouts at the commits pinned in `variables.env` (`NAM_CORE_COMMIT`, `NAM_PLUGIN_COMMIT`), with a clean `git status --porcelain`, and the core submodules (`Dependencies/eigen`, `Dependencies/AudioDSPTools`) initialized at their recorded commits. A dirty tree, wrong commit, or uninitialized core submodule is recorded as `FAIL` with a typed reason (`third_party_core_commit_mismatch:<head>`, `third_party_core_dirty`, `third_party_core_submodule:<line>`, …), which makes the fidelity domain fail closed. A missing core mirror stays `SKIP_CAPABILITY` (`third_party_absent`); a missing plugin mirror is `SKIP_CAPABILITY` (`third_party_plugin_absent`) so environments that only need the core render keep working.

The contract schema is enforced via typed serde structures in `src/testing/qa/`. Across its 10 phases (`freshness`, `third_party`, `golden_vectors`, `reference_oracle_f64`, `isa_self_consistency`, `isa_parity_cross_isa`, `spectral_fidelity`, `lstm_activation_precision`, `quick_parity`, and `regression_gate`), a full `--check` run covers all 5 governance axes (`96` NAMCore parity records, `22` `f64_table` rows + `1` `f64_decomp` row, `10` ISA self-consistency checks, `12` spectral baselines, and `30` RT latency benchmarks, plus `1` `build_metadata` record reporting `mixed (audio=release, tools=dev)` since `nam_quality` executes in `dev` while audio tests and benchmarks execute in `release`). In the `NAMCore Parity` coverage axis, 35 non-redundant contracted baseline entries are enforced (excluding duplicate `quick-*` v1, `container-*`, `*-poly-simd`, and intermediate `linear-fft-rf4096` aliases while retaining the 3 `quick-*-v2` stress checks; uncontracted multi-rate `(v2)` and alias rows emitted by `golden_vectors` and `quick_parity` remain verified by their phase gates). During the `reference_oracle_f64` measurement phase, `nam_quality` executes both the non-ignored `reference_oracle_f64::` suite and the ignored `reference_oracle_f64::test_summary_table` target (`--include-ignored --exact`), ensuring `ESR_F64` metrics are emitted for the summary models (`Linear`, `ConvNet`, `A2Full`, `A2Lite`) as well as the canonical WaveNet/LSTM tiers. During verification, `ids::resolve_fidelity_alias` maps legacy or quick-report labels (such as `Quick ConvNet @48000 Live` $\rightarrow$ `ConvNet Test @48000 Live`) to ensure complete contract parity.

### 10.2 Tolerance Envelopes

The `--check` mode distinguishes measurement noise from true regressions:

| Metric Domain                  | Failure Criterion                                                                            | Rationale                                                |
|:------------------------------ |:-------------------------------------------------------------------------------------------- |:-------------------------------------------------------- |
| **Fidelity — ESR**             | Dynamic noise envelope: $\max(\text{baseline} \times 3, \text{baseline} + 5\times 10^{-14})$ | Detects subtle 2×–5× regressions on ultra-precise models |
| **Fidelity — SNR**             | $\text{SNR}_{\text{new}} < \text{SNR}_{\text{contract}} - 6.0\text{ dB}$                     | Absorbs minor quantization and scheduling variance       |
| **Fidelity — MR-STFT**         | Envelope ceiling vs. contract                                                                | Limits multi-resolution spectral drift                   |
| **Oracle Divergence**          | `REVIEW_REQUIRED` if NAMCore and f64 diverge in opposing directions                          | Enforces human review when oracles disagree              |
| **Performance — Latency (µs)** | $\text{Latency}_{\text{new}} > \text{Latency}_{\text{contract}} \times 1.10$                 | 10% tolerance absorbs background OS scheduling noise     |

> [!IMPORTANT]
> **Decoupling Fidelity from Performance:**
> Latency deviations do **not** constitute audio degradation. The verification pipeline reports these domains independently:
>
> - `FIDELITY: OK` / `PERFORMANCE: NOT_VERIFIED`: All mathematical and audio fidelity checks passed; only benchmark timings varied. Sonic output is intact. Note: as detailed in §8.3, `FIDELITY: OK` reflects local single-architecture validation and does not cover cross-ISA parity between AVX2 and AVX-512.
> - `PROVENANCE: FAIL` / `FIDELITY: NOT_VERIFIED`: The golden generator is stale or the fixtures are derived/absent. No fidelity claim — green or red — can be certified until provenance is restored; this is not an engine regression.
> - `FIDELITY: FAIL`: Numerical or spectral degradation detected. Requires immediate DSP investigation.
>
> Primary statistical authority for performance regressions belongs to `nam_perf_gate run --check` (the `nam-qa` workspace member under `tools/qa/`) via Criterion confidence intervals; the quality contract serves as an integrated secondary check.

### 10.3 Platform & Cloud VM Contracts (`c8g.4xlarge` & `c8i.4xlarge`)

In addition to the bare-metal reference contract ([`docs/quality-contract_x86_zen3_laptop.json`](quality-contract_x86_zen3_laptop.json)), the repository supports dedicated contracts for dedicated cloud VM tracking. Because cloud hypervisors (AWS Nitro) do not expose `cpufreq/scaling_governor`, `EnvProbe` reports `frequency_governor: "unknown"`, and `Fingerprint::compare` allows `"unknown" == "unknown"` (with a warning) while continuing to reject non-`performance` governors on bare-metal hosts. Cloud VM contracts track relative performance stability across commits on identical instance types and are **not** substitutes for bare-metal real-time deadline certification.

| Contract File                                                                                     | Environment Type | Target Instance / Host                       | Active Backend / Cargo Features                     | `hardware_class`       |
|:------------------------------------------------------------------------------------------------- |:---------------- |:-------------------------------------------- |:--------------------------------------------------- |:---------------------- |
| [`docs/quality-contract_x86_zen3_laptop.json`](quality-contract_x86_zen3_laptop.json)             | Bare-metal       | AMD Ryzen 7 5700U laptop (Linux `x86-64-v3`) | `AVX2` (`avx512` **disabled**)                      | `x86_zen3_laptop`      |
| [`docs/quality-contract_aarch64_graviton4_c8g.json`](quality-contract_aarch64_graviton4_c8g.json) | **Cloud VM**     | AWS EC2 `c8g.4xlarge` (`ARM Neoverse-V2`)    | `NEON (AVX2-compatible layer)` (`avx512` N/A)       | `aarch64_linux_server` |
| [`docs/quality-contract_x86_avx2_c8i.json`](quality-contract_x86_avx2_c8i.json)                   | **Cloud VM**     | AWS EC2 `c8i.4xlarge` (`Intel Xeon 6975P-C`) | `AVX2` (`x86-64-v3`; `avx512` feature **disabled**) | `x86_avx2_c8i`         |

All three contracts — bare-metal `zen3_laptop` (`2026-12-28T01:49:35Z`), cloud `c8i.4xlarge` (`2026-12-28T02:57:20Z`), and cloud `c8g.4xlarge` (`2026-12-28T03:07:27Z`) — are refreshed at commit **`d4373c7`** (`rustc 1.101.0`, `30` performance targets, `35` fidelity targets including `evh-5150-lite@48000:live` and `23/35` `f64`-oracle anchored with `slim-a2-example`):

- **`zen3_laptop`:** `RT_A2_FiLM_Full_CH8` `30.81 µs`, `RT_A2_Max_CH4` `72.45 µs`, `slim-a2-example` `esr_f64 = 7.180e-14`, `worst_esr_parity.measured = 9.995e-12`, `rt_p99_9_under_contention_us = 147 µs`.
- **`c8i.4xlarge`:** `RT_A2_FiLM_Full_CH8` `24.19 µs`, `RT_A2_Max_CH4` `57.51 µs`, `slim-a2-example` `esr_f64 = 7.180e-14`, `worst_esr_parity.measured = 9.995e-12` (`hardware_class: "x86_avx2_c8i"`).
- **`c8g.4xlarge`:** `RT_A2_FiLM_Full_CH8` `41.82 µs`, `RT_A2_Max_CH4` `71.32 µs`, `slim-a2-example` `esr_f64 = 8.490e-14`, `worst_esr_parity.measured = 8.412e-12`.

All cloud VM contracts pass `utils/quality-dashboard.sh --check` (`isa_parity_cross_isa: SKIP_CAPABILITY` on `c8i` because `avx512` is disabled by policy). The `monitoring_alerts.rt_p99_9_under_contention_us.measured_us` field is trend-only and remains `null` (not measured) on Nitro VMs where `rt-jitter` cannot establish a `cpufreq` governor; it is never read by `--check` and is not a real-time certification. On 16-vCPU `*.4xlarge` instances (`0..15`), leave `NAM_BENCH_CORE` unset or `auto` so `pick_core` never attempts `taskset -c 16` (`EINVAL`). See [benchmarks.md §3.1](benchmarks.md#31-cross-architecture-cloud-vm-baselines-c8i4xlarge--c8g4xlarge) for per-target measurements.

> [!NOTE]
> **`c8i.4xlarge` AVX2-only policy:** Even though the `c8i.4xlarge` silicon exposes AVX-512 hardware flags (matching the `HardwareClass::X86Avx512Server` / `x86_avx512_server` taxonomy), `docs/quality-contract_x86_avx2_c8i.json` records `hardware_class: "x86_avx2_c8i"` and tracks the **default production AVX2 (`x86-64-v3`) code path** with the `avx512` Cargo feature disabled (`engine_backend: "AVX2"`, `avx512_feature_active: false`). The `isa_parity_cross_isa` phase remains `SKIP_CAPABILITY` (`avx512_feature_disabled_by_policy`) unless `NAM_DASHBOARD_AVX512=1` is explicitly exported. On `c8i.4xlarge` (`Intel Xeon 6975P-C`), `utils/remote-simd-gate.sh` passes `parity` and `avx512-unit`, but `ISA_Compare` benchmarks currently show a known 11%–33% throughput regression vs AVX2 in 14/15 cases (not targeted in the short term, further reinforcing the AVX2-only default policy).

---

## 11. Utility Scripts Inventory

The `utils/` directory provides deterministic defense tools, inspection utilities, and test runners:

| Script                                                                                                                                      | Responsibility                    | Guarantees & Operation                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                     |
|:------------------------------------------------------------------------------------------------------------------------------------------- |:--------------------------------- |:------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| **[`utils/lints.sh`](https://github.com/fabiohl/NeuralAmpModeler-rs/blob/main/utils/lints.sh)**                                             | Static analysis & quality defense | Eleven phases: `fmt`, compilation and Clippy across four feature configurations, cross-target `clippy-aarch64` / `clippy-x86_64`, `clippy-win-x64`, `clippy-win-arm64`, `clippy-macos-arm64`, `cargo doc`, SPDX, policy checks, and `script-budget` (§2).                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                  |
| **`utils/tests-quick.sh`**                                                                                                                  | Agile first-line test suite       | Three-phase gate: `nam_freshness artifacts-hard`, `cargo test --locked --features testing,pinned,rt-hardening --no-fail-fast` (debug, non-ignored targets), and `nam_skips`. Runs in ~16–137s (16–22s warm incremental; 64–102s cold/nightly; 91–137s CI; budget ≤ 5 min) (§3).                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                            |
| **`utils/tests-long.sh`**                                                                                                                   | Nightly & pre-release audit suite | 5 preflights + 8 phases (`catch-all`, `soak`, `isa-codegen`, `heap-audit`, `rt-deadline`, `rt-jitter`, `loom`, `perf`; ~8–15 min measured: 825 s `x86_64-linux` / 482 s `linux-arm64` / 859 s `macos-arm64` across 3,122 / 3,129 / 3,083 tests). Emits structured JSONL receipts (§5). Nightly & human operator execution.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                 |
| **`utils/_lib.sh`**                                                                                                                         | Shared shell library              | Dynamic project path resolution, log formatting, QA-binary resolution and helper primitives.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                               |
| **`utils/quality-dashboard.sh`**                                                                                                            | Quality contract manager          | Executes fidelity and latency matrices; verifies or updates `docs/quality-contract_x86_zen3_laptop.json` (§10). Finalizes with a canonical `RESULT:` and defaults to plain rendering when stdout is not a TTY. Periodic / on-demand evaluation.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                            |
| **`nam_perf_gate`** ([source](../tools/qa/src/bin/nam_perf_gate.rs))                                                                        | Performance regression wall       | Baseline-gated Criterion evaluation (`nam_perf_gate run --check`); statistical confidence interval verification against ±5% noise bands. `pick-core --require-isolated` accepts only an online CPU listed in `/sys/devices/system/cpu/isolated` (an explicit `NAM_BENCH_CORE` must itself be isolated) and exits `3` with `GAP` when no such CPU exists, distinct from the `1` of `--strict`. On-demand execution.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                         |
| **`utils/setup-third-party.sh`**                                                                                                            | Upstream vendor mirror manager    | Clones or updates pinned commits of `NeuralAmpModelerCore` and `NeuralAmpModelerPlugin`.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                   |
| **`utils/ensure_namcore_render.sh`**                                                                                                        | C++ Reference Render Builder      | Class D helper: idempotently builds the C++ NAMCore render binary for parity oracles. Its stdout is the binary path consumed by `tests-long.sh`; the canonical `RESULT:` line goes to stderr, so stdout stays machine-clean (§11.1).                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                       |
| **`utils/ensure_namcore_bench.sh`**                                                                                                         | C++ Reference Bench Builder       | Class D helper: compiles upstream C++ `NAMCore` `benchmodel_bufsize` (`Release`, `-march=x86-64-v3`, `-ffp-contract=fast`, LTO, `NAM_ENABLE_A2_FAST=ON`) for head-to-head latency benchmarking.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                            |
| **`utils/compare_namcore_bench.py`**                                                                                                        | NAMCore Benchmark Comparator      | Runs head-to-head comparisons between the Rust quality-contract medians and pinned C++ `NAMCore` `benchmodel_bufsize` across matched targets with thermal cooldown, CoV %, and geometric-mean speedup reporting.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                           |
| **`utils/ensure_lanczos_probe.sh`**                                                                                                         | C++ Lanczos Probe Builder         | Class D helper: idempotently compiles `tests/resampler_cxx/lanczos_probe.cpp` against the vendor `ResamplingContainer`/`LanczosResampler` headers of the plugin mirror into `build/resampler_probe/` (fingerprint cache with vendor md5 + commit; receipt in `.build_provenance`). Stdout is the probe path consumed by `tests/resampler_cross_engine.rs`; `RESULT:` goes to stderr (§11.1).                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                               |
| **[`utils/consumer-smoke.sh`](https://github.com/fabiohl/NeuralAmpModeler-rs/blob/main/utils/consumer-smoke.sh)**                           | External consumer contract smoke  | Packages and extracts the `.crate` tarball into an isolated temporary directory (never pointing at the repository checkout) and validates that an external crate fails on `x86_64` without `-Ctarget-cpu=x86-64-v3`, compiles across `default`, `--no-default-features`, and public feature combinations (`testing`, `fft-radix4-planner`, `rt-hardening`, `heap-audit`), compiles with `-Ctarget-cpu=x86-64-v3` (`x86_64-unknown-linux-gnu` and `x86_64-pc-windows-msvc` when installed), compiles without extra flags (`aarch64-unknown-linux-gnu`, `aarch64-apple-darwin`, and `aarch64-pc-windows-msvc` when installed), links natively on the host, and builds/runs packaged examples (`synthetic_model`, `cabsim`, `math_activations`). It also extracts the exact `no_run` snippets from the packaged `README.md` and `src/lib.rs` and compiles them against the extracted crate (default and `--no-default-features`). The expected rejection is proven by the structured `OUT_DIR/nam-contract.txt` artifact written by `build.rs`, never by parsing the human build log (§11.1). |
| **`utils/check-model.sh`**                                                                                                                  | Model inspection CLI wrapper      | Class D diagnostic / spot-check CLI: inspects `.nam` (JSON) and `.namb` (binary) models, reporting topology, metadata, and tensors. Its stdout is machine data, so it deliberately has no `RESULT:` line (§11.1).                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                          |
| **`utils/remote-simd-gate.sh`**                                                                                                             | AVX-512 SIMD gate                 | Targeted SIMD gate: executes the mandatory 10-case AVX2 vs. AVX-512 cross-ISA parity matrix (reconciled fail-closed via `nam_simd_parity`) and comparative benchmarking on AVX-512 hardware or under Intel SDE emulation; reports `GAP avx512-not-detected` when AVX-512 is absent.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                        |
| **`utils/cpp-parity-quick.sh`**                                                                                                             | Targeted C++ oracle parity gate   | Class D helper invoked by local operators and `.github/workflows/ci.yml` (`cpp-parity` job): executes the 15 ignored multichannel-linear and WAV-IR C++ parity cases under `NAM_REQUIRE_CPP_ORACLE=1` with `assert_ran_tests` ($\ge 15$) and emits `target/logs/cpp-parity-status.tsv` (§11.1).                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                            |
| **`utils/dynamic-audit.sh`**                                                                                                                | Dynamic audit (opt-in, nightly)   | Out-of-band audit: Miri (Stacked/Tree Borrows, strict provenance), ASan/LSan, TSan, and `cargo-fuzz` libFuzzer targets. Requires floating `nightly` (`rust-src`, `miri`, `cargo-fuzz`); **never** run in stable gates (§13).                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                               |
| **[`utils/docsrs-check.sh`](https://github.com/fabiohl/NeuralAmpModeler-rs/blob/main/utils/docsrs-check.sh)**                               | Docs.rs parity check (opt-in)     | Out-of-band check: simulates the docs.rs build environment under nightly rustdoc (`--cfg docsrs -D warnings`) to validate intra-doc links and `doc(cfg)` attributes (§2.3).                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                |
| **[`utils/mod-update.sh`](https://github.com/fabiohl/NeuralAmpModeler-rs/blob/main/utils/mod-update.sh)**                                   | Supply chain update pipeline      | Updates Rust toolchain (`rustup update`), `Cargo.toml` specifications (`cargo upgrade`), and `Cargo.lock` (`cargo update`); missing `rustup` or `cargo upgrade` is reported as a typed gap.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                |
| **[`utils/render-a2-dumps.sh`](https://github.com/fabiohl/NeuralAmpModeler-rs/blob/main/utils/render-a2-dumps.sh)**                         | Forensic A2-Max tensor dumps      | Offline / forensic utility: regenerates intermediate activation dumps for A2-Max (`tests/fixtures/dumps_a2_max/`) using the C++ instrumentation in `utils/namcore-a2-dumps.patch`, applied to a disposable clone under `target/vendor-a2-dumps/<sha>/` — never to `third-party/`.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                          |
| **[`utils/namcore-a2-dumps.patch`](https://github.com/fabiohl/NeuralAmpModeler-rs/blob/main/utils/namcore-a2-dumps.patch)**                 | C++ A2 activation patch           | Tracked Git patch for `NeuralAmpModelerCore` v0.6.0 instrumenting per-layer intermediate activations in the A2-Max model.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                  |
| **[`utils/debug/repro_oversample_hang.sh`](https://github.com/fabiohl/NeuralAmpModeler-rs/blob/main/utils/debug/repro_oversample_hang.sh)** | Debug safety wrapper for hangs    | Diagnostic safety harness for manual thread-hang reproduction under systemd scopes (`RuntimeMaxSec`, cgroup v2, resource isolation) with guaranteed teardown of descendant processes (§15).                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                |

### 11.1 Manual tools: output channel and status inventory

Manual operator tools are classified by where their **machine data** goes. Tools whose stdout is human-readable end with the `RESULT:` line emitted by `finish`/`emit` on stdout (and `summary.txt`); a tool whose stdout is machine data may still emit the same canonical `RESULT:` on stderr.

| Tool                             | Consumer of stdout                                           | Stdout kind                 | Status contract                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                            |
|:-------------------------------- |:------------------------------------------------------------ |:--------------------------- |:---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `utils/check-model.sh`           | operator; `--json`/`--manifest` consumers                    | machine data (JSON)         | Class D. `exec cargo run`; process exit code only. No `RESULT:` line, because it would corrupt the JSON on stdout. Formal exception to the common protocol.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                |
| `utils/ensure_namcore_render.sh` | `tests-long.sh` (`tail -n 1` = render binary path)           | machine data (path)         | Class D. `finish` writes exactly one `RESULT:` to **stderr** and the typed carrier; stdout carries only the binary path. Exit codes `3`/`4`/`5`/`6` remain its contract, and a real failure keeps stdout free of a path.                                                                                                                                                                                                                                                                                                                                                                                                                                   |
| `utils/ensure_lanczos_probe.sh`  | `tests/resampler_cross_engine.rs` (probe binary path)        | machine data (path)         | Class D. Same contract as `ensure_namcore_render.sh`: exactly one `RESULT:` on stderr + typed carrier; stdout carries only the probe path. Exit codes `1` (no compiler), `2` (probe source missing), `3` (vendor header missing), `4` (compile failure).                                                                                                                                                                                                                                                                                                                                                                                                   |
| `utils/setup-third-party.sh`     | operator; `ensure_third_party` in `_lib.sh`; `cpp-parity` CI | human                       | `finish` on success and on any failure (`ERR`/`EXIT` trap → `FAIL` carrier). Missing optional `community_models` is a typed `GAP`.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                         |
| `utils/render-a2-dumps.sh`       | operator                                                     | human                       | `finish` on success and on failure; carrier `render-a2-dumps-status.tsv`, and the `carrier=` path is repeated in every `ERROR:` line. `third-party/` is read-only: the script checks HEAD equals `NAM_CORE_COMMIT` and `git status --porcelain` is empty before and after the run, clones the mirror into the disposable tree `target/vendor-a2-dumps/<sha>/` (override with `NAM_A2_DUMPS_ROOT`), updates its submodules and applies `utils/namcore-a2-dumps.patch` **only there**, then builds/renders from that copy. The tree stays for forensic inspection; deleting it is safe. A dirty or mismatched vendor is a `FAIL` before anything is written. |
| `utils/dynamic-audit.sh`         | operator; CI `dynamic-audit` (nightly, opt-in)               | human                       | `finish` on success and on failure (`target/logs/dynamic-audit-status.tsv`). Exit `2` (missing nightly/`miri`/`rust-src`/`cargo-fuzz`, invalid flag, or missing `fuzz/Cargo.toml`) closes through `finish` as `FAIL` with the typed carrier, so preconditions are recorded instead of leaving no verdict. `--only` records `scope=partial`.                                                                                                                                                                                                                                                                                                                |
| `utils/consumer-smoke.sh`        | CI and `preflight-package`                                   | human + structured artifact | Class D. The expected x86 rejection is proven by the typed artifact `OUT_DIR/nam-contract.txt` written by `build.rs` (`schema=1`, `code=x86-64-v3-missing`, `role=dependency`) together with Cargo's JSON `build-finished` line (`success=false`); no build-log `grep` decides the flow. Cargo does not emit `build-script-executed`/`out_dir` when a build script fails, so the smoke locates the artifact under the freshly created isolated consumer target directory. The smoke also compiles the exact `no_run` snippets from the packaged `README.md` and `src/lib.rs` against the extracted crate (default and `--no-default-features`).            |
| `utils/mod-update.sh`            | operator                                                     | human                       | Presence of `cargo upgrade` is detected with `command -v cargo-upgrade` (Cargo external subcommand discovery), not by parsing `cargo --list`. Absence is a `GAP`; operational failure of `cargo upgrade` exits the script.                                                                                                                                                                                                                                                                                                                                                                                                                                 |
| `utils/cpp-parity-quick.sh`      | operator; `cpp-parity` CI                                    | human                       | Class D. `finish` writes exactly one `RESULT:` and `target/logs/cpp-parity-status.tsv`; enforces `NAM_REQUIRE_CPP_ORACLE=1` (default) and `assert_ran_tests >= 15`.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                        |

Every converted script removes its own previous `<script>-status.tsv` at start, so an interrupted run cannot leave a stale verdict that looks current.

---

## 12. Code Coverage (Optional Development Aid)

Code coverage is not an official quality gate. Developers wishing to analyze coverage locally may install `cargo-llvm-cov` and execute:

```bash
cargo llvm-cov --features testing
```

Coverage reports serve as an informative diagnostic tool and are excluded from official verification scripts.

---

## 13. Out-of-Band Dynamic Audit (`utils/dynamic-audit.sh`)

Standard release, CI, and long audit gates remain strictly **stable-only** ([§2](#2-static-analysis--quality-defense-utilslintssh), [§5](#5-decoupled-long-qa-audits-utilstests-longsh)). The `nightly` toolchain is never used by automated stable gates; it is used strictly on demand for isolated, out-of-band audits (`utils/dynamic-audit.sh` and `utils/docsrs-check.sh`) and the manual `dynamic-audit` matrix in `.github/workflows/long.yml`.

To verify pointer provenance, aliasing models (Stacked Borrows / Tree Borrows), memory safety, data-race freedom, and parser/DSP robustness against malformed inputs, `utils/dynamic-audit.sh` unifies four phases under a single Class D contract:

```bash
# Prerequisites: floating nightly with rust-src, miri, and cargo-fuzz (for the fuzz phase)
rustup toolchain install nightly --no-self-update --profile minimal --component miri,rust-src
cargo install --locked cargo-fuzz --version 0.13.2

# Full audit (miri, asan, tsan, fuzz; 30 s per fuzz target by default):
./utils/dynamic-audit.sh

# Selective phases (sets scope=partial) and custom libFuzzer budget:
./utils/dynamic-audit.sh --only miri
./utils/dynamic-audit.sh --only asan,tsan
./utils/dynamic-audit.sh --only fuzz --fuzz-seconds 60
```

- **Flags:** `--only <csv>` (subset of `miri,asan,tsan,fuzz`; marks `scope=partial`), `--fuzz-seconds <n>` (integer $\ge 1$, default `30`), `-h`/`--help`.
- **Architecture & symbolizer:** On `x86_64`, `RUSTFLAGS` always carries `-Ctarget-cpu=x86-64-v3`. The script auto-detects `llvm-symbolizer` (including versioned `llvm-symbolizer-22..18`) for `ASAN_SYMBOLIZER_PATH` and `TSAN_SYMBOLIZER_PATH`.
- **Non-Linux hosts:** `asan` and `tsan` emit typed `GAP` lines (`asan:unsupported-os`, `tsan:unsupported-os`) outside Linux.
- **Target directories:** `miri`, `asan`, and `tsan` isolate builds under `target/dynamic-audit/{miri,asan,tsan}`; `fuzz` builds in the standalone crate `fuzz/` (`fuzz/target`). Each phase writes `target/logs/dynamic-audit-<phase>.log`.

**Relationship to Loom.** Miri *complements* `loom` (`utils/tests-long.sh` phase 7) and does not replace it: `loom` exhaustively explores atomic interleavings to prove the **absence of data races**, whereas Miri interprets concrete executions to prove **pointer provenance / aliasing validity** (UB detection) that `loom` cannot see.

**Miri target matrix** (all targets run with `-Zmiri-disable-isolation -Zmiri-strict-provenance`; `-Zmiri-ignore-leaks` is scoped strictly to GC overflow targets, and multi-seed runs are validated by `assert_miri_many_seeds`):

| Phase label               | Target filter                                                | Min tests | Extra `MIRIFLAGS`                            |
|:------------------------- |:------------------------------------------------------------ |:---------:|:-------------------------------------------- |
| `miri-gc-overflow`        | `--test perf_soak test_overflow_concurrent_push_drain_small` | 1         | `-Zmiri-ignore-leaks -Zmiri-many-seeds=0..4` |
| `miri-spsc`               | `--lib common::spsc`                                         | 42        | `-Zmiri-ignore-leaks -Zmiri-many-seeds=0..4` |
| `miri-spsc-tb`            | `--lib common::spsc`                                         | 42        | `-Zmiri-ignore-leaks -Zmiri-tree-borrows`    |
| `miri-bridge`             | `--lib dsp::pipeline::bridge`                                | 10        | `-Zmiri-many-seeds=0..4`                     |
| `miri-bridge-tb`          | `--lib dsp::pipeline::bridge`                                | 10        | `-Zmiri-tree-borrows`                        |
| `miri-mirror-buf`         | `--lib dsp::mirror_buf`                                      | 5         | —                                            |
| `miri-smoother`           | `--lib dsp::smoother`                                        | 9         | —                                            |
| `miri-delay-line`         | `--lib dsp::utils::delay_line`                               | 16        | —                                            |
| `miri-fifo`               | `--lib dsp::resampling::fifo`                                | 7         | —                                            |
| `miri-math-common`        | `--lib math::common::common_test`                            | 25        | —                                            |
| `miri-dot-4x`             | `--lib math::gemm::dot_4x`                                   | 9         | —                                            |
| `miri-dot-8x`             | `--lib math::gemm::dot_8x`                                   | 10        | —                                            |
| `miri-dot-16x`            | `--lib math::gemm::dot_16x`                                  | 10        | —                                            |
| `miri-cabsim-conv-block1` | `--lib dsp::cabsim::conv::conv_test::block_size_one`         | 1         | —                                            |
| `miri-gate`               | `--lib dsp::gate`                                            | 19        | —                                            |
| `miri-noise-gate`         | `--lib dsp::noise_gate`                                      | 9         | —                                            |
| `miri-musical-gate`       | `--lib dsp::musical_gate`                                    | 5         | —                                            |

**Justified Miri exclusions.**

- `dsp::limiter` has zero `unsafe` blocks and takes ~46 min (`2765s`) under the Miri interpreter; it is covered by ASan instead.
- `math::common::common_test` marks the 3 `MAP_HUGETLB|MAP_HUGE_2MB` tests and 4 inline `asm!` tests with `#[cfg_attr(miri, ignore = ...)]` (and guards the 2 MiB block in `test_huge_page_vec_with_capacity_zero_len_no_leak_r15` with `#[cfg(not(miri))]`); `dsp::mirror_buf` similarly ignores `memfd_create`/`mmap` FFI tests under Miri.
- `common::spsc::swap_test` caps `proptest!` cases to `16` under `cfg!(miri)` (`256` natively).

**ASan/LSan (`asan`), TSan (`tsan`), and Fuzz (`fuzz`).**

- **ASan/LSan:** Compiles `--lib --tests --features testing,rt-hardening --no-fail-fast` with `-Zbuild-std -Zsanitizer=address` (floor $\ge 2600$ tests) and `detect_leaks=1:detect_stack_use_after_return=1:strict_string_checks=1:check_initialization_order=1:strict_init_order=1:halt_on_error=1:abort_on_error=1`. Surgical suppressions live in `utils/lsan-suppressions.txt` for 7 intentional test-only leaks (`test_gc_concurrent_push_drain`, `test_gc_overflow_overwrite`, `test_gc_overflow_push_saturation_signals_without_rt_drop`, `test_gc_tier3_overflow_sets_status_flag`, `test_t7_1_saturation_accounting_and_no_double_free`, `test_overflow_concurrent_push_drain`, and `unique_component`).
- **TSan:** Runs 8 concurrency targets under `-Zbuild-std -Zsanitizer=thread --features testing,rt-hardening` and `setarch <arch> -R` with **zero suppressions**: `tsan-spsc` ($\ge 49$), `tsan-bridge` ($\ge 11$), `tsan-perf-soak` ($\ge 7$), `tsan-concurrency-soak` ($\ge 6$), `tsan-bridge-overflow` ($\ge 1$), `tsan-pipeline-capture` ($\ge 2$), `tsan-pipeline-sri` ($\ge 9$), and `tsan-dev-primitives` ($\ge 7$).
- **Fuzz (`fuzz/`):** Runs 4 `cargo-fuzz` targets with curated seeds (`fuzz/seeds/`) and dictionaries (`fuzz/dict/`), bounded by `-max_len=65536 -rss_limit_mb=2048 -timeout=10`: `fuzz_nam_json` (`nam_json.dict`), `fuzz_namb` (`namb.dict`), `fuzz_wav_ir` (`wav.dict`), and `fuzz_dsp_process_structured`.

**Sysroot preparation.** `cargo +nightly miri setup` output is kept on the console and in `target/logs/dynamic-audit-miri-setup.log`. A failed setup exits `1` before any target runs; missing nightly, `miri`, `rust-src`, or `cargo-fuzz` exits `2` after closing through `finish` (`RESULT: FAIL` plus the typed carrier). Neither outcome is reported as a pass.

**Overflow storage (strict provenance).** The `GcOverflowBuffer` stores each `GcItem` directly in a typed slot (`OverflowSlot { state: AtomicU64, payload: UnsafeCell<MaybeUninit<GcItem>> }`), synchronized by `EMPTY -> WRITING -> READY -> DRAINING -> EMPTY` AcqRel transitions. Because the boxed item is moved — never packed into an address — there is no integer-to-pointer reconstruction to audit, so the `common::spsc` target validates strict provenance across the whole SPSC/GC cascade, including the Tier 3 overflow path, with **0 warnings**. This also keeps provenance intact on platforms whose heap addresses may exceed 56 bits (ARM64 with top-byte-ignore, 57-bit x86-64 layouts). `push`/`try_push`/`gc_cascade`/`GcSink::overflow` take a shared `&GcOverflowBuffer` (`&self`), so the RT push and off-RT `drain` share the buffer through plain shared references (`Arc` or `std::thread::scope`). The concurrent push/drain tests (`common::spsc::gc_test`, `perf_soak::concurrency_stress`) rely only on the per-slot `AcqRel` state machine — no `&mut` alias, no raw pointer — so they run clean under `-Zmiri-strict-provenance`.

**Fail-closed gap.** When a required toolchain component is unavailable on Linux, the script emits a `FAIL` and exits non-zero (code `2`) — never a silent success. A target that executes zero (or too few) tests or fuzz iterations fails with code `1`.

---

## 14. Script Contract & Automation Disciplines

All automation scripts in `utils/` adhere to a lean, predictable execution contract designed for deterministic automation and transparent developer workflows.

### 14.1 Script Classes & Error Policies

Each script belongs to one of four strict architectural classes:

| Class                         | Typical Scripts                                                                                                                                                                                                       | Error Handling Policy                                                                                                                                                           | Architectural Rationale                                                                                                    |
|:----------------------------- |:--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |:------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |:-------------------------------------------------------------------------------------------------------------------------- |
| **Class A — Primary QA**      | `lints.sh`, `tests-quick.sh`, `quality-dashboard.sh`                                                                                                                                                                  | `set -euo pipefail`; executes phases via `run_step` (continuing across phases to surface all failures); `ERR` trap (`trap_fail`) guarantees `RESULT: FAIL` on unexpected errors | Interactive developer and CI quality gates. Collects all phase failures in a single run while failing closed on any error. |
| **Class B — Decoupled Audit** | `tests-long.sh`                                                                                                                                                                                                       | `set -o pipefail` (no `-e`, no `-u`); each phase records status independently; collects all failures; exit `1` at end if any phase failed                                       | Nightly and pre-release audits. Must not abort prematurely so all failures are diagnosed in a single run.                  |
| **Class C — Build**           | `build-release.sh` (binary and plugin packaging pipelines; not present in this library crate, which validates packaging through the `preflight-package` phase and `utils/consumer-smoke.sh`)                          | `set -euo pipefail`; aborts on first failure                                                                                                                                    | Build pipelines where intermediate failure invalidates downstream artifacts.                                               |
| **Class D — Manual Tool**     | `setup-third-party.sh`, `ensure_namcore_render.sh`, `consumer-smoke.sh`, `dynamic-audit.sh`, `docsrs-check.sh`, `check-model.sh`, `mod-update.sh`, `remote-simd-gate.sh`, `render-a2-dumps.sh`, `cpp-parity-quick.sh` | `set -euo pipefail`                                                                                                                                                             | Targeted utilities executed under direct operator supervision or dedicated CI steps.                                       |

### 14.2 Output Protocol & Exit Codes

Script output follows a structured stream suitable for automated monitoring:

1. **Phase Announcement:**

   ```text
   PHASE: <phase_name>
   ```

2. **Phase Completion:**

   ```text
   PHASE: <phase_name> PASS log=<path>
   PHASE: <phase_name> FAIL rc=<exit_code> log=<path>
   PHASE: <phase_name> GAP <technical_reason>
   ```

3. **Unified Final Result Line:**
   Every script terminates by printing exactly one final summary line:

   ```text
   RESULT: PASS|PASS_WITH_GAPS|FAIL (<seconds>s) fails=<list|none> gaps=<list|none>
   ```

4. **Exit Codes:**

   - `0`: Complete success (`PASS`), or success with documented gaps (`PASS_WITH_GAPS`) when not in strict mode.
   - `1`: Execution failure (`FAIL`), or unfulfilled `GAP` when invoked with `--strict`.
   - `2`: Syntax error, unknown option, or missing precondition.

Detailed execution logs are written to `target/logs/<script>-<phase>.log` via `tee`. The canonical `PHASE:`/`RESULT:` lines are also appended to `target/logs/summary.txt`; CI publishes that file through the local `.github/actions/qa-summary` composite action instead of re-grepping logs per job. On a failed long phase, `utils/tests-long.sh` additionally writes `target/logs/long-<phase>-failures.txt` with the libtest diagnostic headers and the line following each `panicked at`; the summary prints that file and falls back to the last 120 log lines only when it is absent. The integral log is never truncated and remains in the artifact.

Each `finish` from `utils/_lib.sh` also writes the typed carrier `target/logs/<script>-status.tsv` (discipline, verdict, comma-separated gaps, comma-separated fails, scope). A partial selection (`--only`) records `scope=partial` without counting as a GAP. The summary stays a human-readable record, not a decision source.

`emit` always prints to stdout, but a child process invoked with `lib_quiet=1` (for example `consumer-smoke.sh`, `ensure_namcore_render.sh`, or `setup-third-party.sh` under a long phase) never appends to the parent's `summary.txt`, so exactly one `RESULT:` line belongs to the discipline invocation. A failed append sets `EMIT_RC`; `finish` then forces `FAIL` and reports `fails=emit`, so an unwritable summary can never produce `PASS`.

### 14.3 Core Automation Principles

- **No Tests of Test Tooling:** Test suites validate DSP kernels, neural inference, parsers, and public APIs. Meta-tests that verify auxiliary scripts, receipt JSON schemas, or internal QA tools are forbidden. Tooling integrity is guaranteed by strict typing, minimal surface area, and routine execution.
- **Quick Never Provisions Infrastructure:** `utils/tests-quick.sh` operates entirely on already-available fixtures and pre-built tooling. It never clones vendor repositories, invokes CMake, or triggers out-of-band builds. Missing optional tooling or fixtures gracefully emits a typed `GAP`.
- **Long Collects All Failures:** `utils/tests-long.sh` executes all configured preflights and stress phases to completion, aggregating passes, gaps, and failures into a final diagnostic summary without early termination.
- **Convention Over Parameterization:** All scripts default to host capabilities (all online cores, zero artificial thermal cooldown, unpinned execution). Environment variables only exist to override defaults when explicitly required.

### 14.4 Canonical Command-Line Flags

Only the following canonical flags are supported across scripts (no legacy aliases):

| Script                 | Supported Flags                                                            | Notes                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                       |
|:---------------------- |:-------------------------------------------------------------------------- |:----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **All scripts**        | `-h`, `--help`                                                             | Displays concise usage and exits 0.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                         |
| `lints.sh`             | None                                                                       | Strict zero-flag policy; formatting is applied in-place during local development and verified via `CI=true` on CI.                                                                                                                                                                                                                                                                                                                                                                                                                                          |
| `tests-quick.sh`       | None                                                                       | Fast first-line discipline; no allow-gaps switch and no simulation mode.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                    |
| `tests-long.sh`        | `--strict`, `--only <name>[,<name>]`                                       | `--strict` promotes any `GAP` to `FAIL` (exit 1); `--only` runs specific phases for triage by display name (`preflight-*`, `catch-all`, `soak`, `isa-codegen`, `heap-audit`, `rt-deadline`, `rt-jitter`, `loom`, `perf`; see §5.3).                                                                                                                                                                                                                                                                                                                         |
| `quality-dashboard.sh` | `--check [<contract.json>]`, `--fidelity-only`, `--save [<contract.json>]` | `--check` validates against baseline (the contract defaults to `docs/quality-contract_x86_zen3_laptop.json` inside `nam_quality`); `--fidelity-only` skips the performance domain for a fidelity-only check; `--save [<contract.json>]` is reserved for human operators (creates a new contract from `CANONICAL_FIDELITY_SPECS` + `RT_BENCH_TABLE` when the path does not yet exist). `nam_quality` reads `DSP_MICRO_BATCH` directly from `src/testing/qa/criterion.rs` (shared with `benches/constants.rs`; `build.rs` writes nothing outside `$OUT_DIR`). |
| `consumer-smoke.sh`    | None                                                                       | Packages and extracts `.crate` into `${TMPDIR:-/tmp}/nam-consumer-XXXXXX` and validates external-consumer `x86-64-v3`/`aarch64` builds, public features, host link, packaged benchmark compilation (`cargo check --locked --benches`), packaged examples, and the exact `no_run` snippets from the packaged `README.md`/`src/lib.rs` (default and `--no-default-features`).                                                                                                                                                                                 |
| `remote-simd-gate.sh`  | `--sde`, `--check-only`, `--skip-bench`, `--out <file>`                    | Runs AVX-512 parity and benchmarks under SDE emulation or native hardware.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                  |
| `cpp-parity-quick.sh`  | None                                                                       | Runs the 15 targeted C++ oracle parity cases (`test_linear_multichannel_`, `test_wav_ir_`) under `NAM_REQUIRE_CPP_ORACLE=1` with `assert_ran_tests >= 15` (used by local operators and CI `cpp-parity`).                                                                                                                                                                                                                                                                                                                                                    |
| `dynamic-audit.sh`     | `--only <phase[,...]>`, `--fuzz-seconds <n>`                               | Out-of-band Class D nightly audit (`miri`, `asan`, `tsan`, `fuzz`). `--only` marks `scope=partial`; `--fuzz-seconds` sets libFuzzer seconds per target (integer $\ge 1$, default `30`).                                                                                                                                                                                                                                                                                                                                                                     |

### 14.5 Canonical Environment Variables

#### Interface Variables (User & CI Control)

| Variable                   | Default           | Scope           | Purpose & Semantics                                                                                                                               |
|:-------------------------- |:----------------- |:--------------- |:------------------------------------------------------------------------------------------------------------------------------------------------- |
| `CARGO_BUILD_JOBS`         | Unset (all cores) | Host / Cargo    | Set in the host shell profile (`~/.bashrc`) to limit compiler parallelism on memory-constrained systems. Scripts never override or hardcode this. |
| `CI`                       | Unset             | CI Runner       | When `true`, instructs `lints.sh` to execute `cargo fmt --check` instead of modifying files in-place.                                             |
| `NAM_THERMAL_COOLDOWN_S`   | `0`               | RT / Benchmark  | Non-negative integer seconds for thermal settling between benchmark runs.                                                                         |
| `NAM_BENCH_CORE`           | `auto`            | Benchmark       | Core pinning: explicit CPU ID, isolated core if online, first allowed CPU, or unpinned fallback (`GAP`).                                          |
| `NAM_PHASE_TIMEOUT_S`      | Per-phase default | `tests-long.sh` | Overrides timeout duration across all audit phases for emergency debugging.                                                                       |
| `NAM_RENDER_JOBS`          | `nproc`           | C++ Reference   | Thread count for parallel WaveNet/A2 test rendering in `render-a2-dumps.sh` (integer $\ge 1$).                                                    |
| `NAM_COMMUNITY_MODELS_SRC` | Unset             | Setup           | Optional source directory for external community models.                                                                                          |
| `NAM_DASHBOARD_AVX512`     | Unset             | `nam_quality`   | Set to `1` on AVX-512 hosts to opt in to `isa_parity_cross_isa` (`--features avx512`) inside `quality-dashboard.sh`; default keeps `avx512` off.  |

#### Harness Variables (Internal Script → Rust Communication)

| Variable                 | Configured By            | Read By                                 | Purpose                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                      |
|:------------------------ |:------------------------ |:--------------------------------------- |:------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `NAM_RUN_ID`             | `utils/_lib.sh`          | Test harnesses                          | Unique timestamped run identifier for logging and receipt isolation.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                         |
| `NAM_SIMD_PARITY_JSONL`  | `remote-simd-gate.sh`    | `tests/parity/isa_parity.rs`            | Structured per-run JSONL sink for the 10 mandatory AVX2 → AVX-512 parity cases.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                              |
| `NAM_REQUIRE_CPP_ORACLE` | `tests-long.sh --strict` | Parity suites                           | Enforces hard failure if the C++ reference render binary is unavailable.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                     |
| `NAM_RT_STRICT`          | `tests-long.sh --strict` | RT deadline tests                       | Enforces hard failure on uncontrolled environment (preflight failure) or latency violations fail-closed.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                     |
| `NAM_CORE_RENDER_BIN`    | `_lib.sh` / preflights   | C++ Parity tests                        | Absolute path to the compiled upstream C++ `render` CLI binary. When set it is authoritative: a value that is not a file fails the parity tests in every mode (never a silent fallback); when unset, the shared `build/namcore_render` build is used as before. Parity outcomes distinguish genuine absence (`SkippedToolNotAvailable`, a typed GAP, hard failure under `NAM_REQUIRE_CPP_ORACLE=1`), spawn failure, non-zero exit without a verified geometric-rejection signature, exit-zero with missing/empty/unreadable output WAV, non-finite output, and verified concordant rejection (`SkippedRateRejected`: C++ stderr carries the NAMCore condition_size mismatch diagnostic **and** the Rust loader rejects the same fixture). Only the last is a declared GAP; all other failures fail the gate. |
| `NAM_FIXTURES_DIR`       | `_lib.sh` / preflights   | Model loaders                           | Explicit path to test model fixtures directory.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                              |
| `NAM_MODELS_DIR`         | User / harness           | Model loaders                           | Root directory for resolving model files hierarchically.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                     |
| `NAM_THIRD_PARTY_DIR`    | User / fixture generator | Model loaders                           | Root of the read-only vendor mirrors; default `{CARGO_MANIFEST_DIR}/third-party`.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                            |
| `NAM_CORE_DIR`           | User / fixture generator | Fixture resolver, `golden_gen_build.sh` | Override for the `NeuralAmpModelerCore` mirror; default `{NAM_THIRD_PARTY_DIR}/NeuralAmpModelerCore`.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                        |
| `NAM_PLUGIN_DIR`         | User / fixture generator | Fixture resolver, `golden_gen_build.sh` | Override for the `NeuralAmpModelerPlugin` mirror; default `{NAM_THIRD_PARTY_DIR}/NeuralAmpModelerPlugin`.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                    |

### 14.6 Measured Durations & Budgets

Execution times measured on standard development hardware (16-core, SSD):

| Discipline / Script          | Measured Duration                                                                                                                              | Budget Ceiling                                               | Notes                                                                                                                                                                                                                                                                                                                       |
|:---------------------------- |:---------------------------------------------------------------------------------------------------------------------------------------------- |:------------------------------------------------------------ |:--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `utils/lints.sh`             | ~3s (warm cache) to ~124–145s (cold clean / nightly build)                                                                                     | $\le 2.5$ min (clean) / $\le 30$ s (warm)                    | Covers fmt, check and clippy (four configurations), bidirectional Linux cross-target clippy plus Windows and macOS targets, doc, SPDX, policies, and script budget.                                                                                                                                                         |
| `utils/tests-quick.sh`       | ~16–137s (16–22s warm; 91–137s CI across Linux/macOS/Windows; 110s full warm-cache on `x86_zen3_laptop`)                                       | $\le 5$ min                                                  | Covers golden-artifact freshness plus 2,773 (`x86_64` Linux baseline) non-ignored tests (334 ignored; floor $\ge 2,000$) in debug mode.                                                                                                                                                                                     |
| `utils/tests-long.sh`        | ~8–15 min (825 s hosted `x86_64-linux` CI across 3,122 tests)                                                                                  | $\le 15$ min                                                 | Exhaustive catch-all (3,061 tests on `x86_64`), preflight catalog (1), soak (22), ISA/codegen (2), heap audit (29), RT deadline (16), RT jitter (1), Loom (7), and the perf gate (3,122 on `x86_64-linux`).                                                                                                                 |
| `utils/quality-dashboard.sh` | ~24 s (warm shared `CARGO_TARGET_DIR`) to ~134–185 s (cold, `--fidelity-only`); ~387 s (~6.5 min, full `--check` with 30 Criterion benchmarks) | $\le 3$ min (`--fidelity-only`) / ~8–10 min (full `--check`) | Evaluates 10 phases (9 `PASS` + `isa_parity_cross_isa` `SKIP_CAPABILITY` on non-AVX-512), 5 governance axes (96 NAMCore parity records covering 35 contracted models + uncontracted `(v2)`/alias rows; 22 `f64` oracle records + 1 decomposition; 10 ISA self-consistency; 12 spectral baselines; 30 RT latency contracts). |
| `utils/dynamic-audit.sh`     | `asan`: `428s` (cold); `tsan`: `387s` (cold); `fuzz` (4 targets × 60s): `512s` (cold); full `scope=full` (warm cache): `1737s`                 | 45 min/leg (`miri`/`asan`/`tsan`), 30 min (`fuzz`) in CI     | Measured on development host (Ubuntu 26.04, `x86-64-v3`, floating `nightly`, `cargo-fuzz 0.13.2`).                                                                                                                                                                                                                          |

#### QA Footprint

Measured line counts (`wc -l`) across the shell scripts in `utils/` and the QA
Rust surface (`tools/qa/src/*` (`nam-qa`, `publish = false`) + `src/bin/*` +
`src/testing/qa/**/*` + `src/testing/receipt/*`):

| Scope                                | Shell | Rust QA                              | Total  |
|:------------------------------------ | -----:| ------------------------------------:| ------:|
| `NeuralAmpModeler-rs` (workspace QA) | 2,139 | 19,383 (bins 8,959 + testing 10,424) | 21,522 |

Including `utils/debug/repro_oversample_hang.sh` (442 lines) brings shell QA
to **2,581 lines** (**21,964** workspace total). Only `simd_probe`
(`src/bin/*`) remains packaged alongside
`src/testing/qa` and `src/testing/receipt` in the published crate (**10,666
lines**); maintainer tools live in `tools/qa/` (`publish = false`).

---

## 15. Debugging Safety Harness & Hang Reproduction (`utils/debug/repro_oversample_hang.sh`)

[`utils/debug/repro_oversample_hang.sh`](https://github.com/fabiohl/NeuralAmpModeler-rs/blob/main/utils/debug/repro_oversample_hang.sh) is a developer safety wrapper designed for manual debugging and reproduction of suspected thread/process hangs under bounded host resources:

### 15.1 Operational Guarantees

1. **Cgroup v2 Resource Isolation:** Executes commands under `systemd-run --user --scope --unit=<unique>.scope --expand-environment=no --quiet` (omitting `--collect` so systemd preserves `Result` and `InvocationID` after failure/timeout) with strict resource controls (`KillMode=control-group`, `TimeoutStopSec=5`, `MemoryMax=1G`, `MemorySwapMax=0`, `CPUQuota=100%`, `TasksMax=64`).
2. **Whole-Cgroup Timeout Teardown:** Unlike shell `timeout` (which only signals the direct `cargo` parent while leaking spawned test binaries at 100% CPU), the harness sets `-p RuntimeMaxSec=<timeout_seconds>` on the systemd scope (`SIGTERM` followed by `SIGKILL` after `TimeoutStopSec=5`).
3. **Positive Scope Ownership & No Non-Atomic Actions:** Never runs global `pgrep`, never parses `systemd-run` human banners, and never signals third-party processes. The in-scope bash shim records systemd's own `INVOCATION_ID` (verified 32-hex and distinct from parent) and cgroup path atomically (`set -C`) before executing the command, then reads `cgroup.procs` right after return (before systemd unloads the empty scope on `rc < 128`). Post-run, `systemctl --user show` inspects the unit's `Id`, `LoadState`, `ActiveState`, `SubState`, `Result`, `ControlGroup`, `TasksCurrent`, and `InvocationID`. Foreign/mismatched or unlaunched units are never inspected as residuals or modified. Because systemd's CLI/D-Bus mutators (`StopUnit`, `Unit.Stop`, `ResetFailedUnit`, `Unit.ResetFailed`) address units by name without an atomic invocation-ID compare-and-swap, the harness never runs automatic `systemctl stop` or `reset-failed`: proven residual processes record `FAIL` (`residual-scope-procs`) plus `GAP` (`scope-stop-non-atomic` when owned and active) with safe manual inspection guidance, leaving `RuntimeMaxSec` + `KillMode=control-group` to bound the owned scope inside systemd. Missing systemd, missing `--expand-environment`/`--quiet`, identity mismatches, unowned units, or unobservable states record explicit `GAP`s (`systemd-unavailable`, `scope-expand-env-unsupported`, `scope-quiet-unsupported`, `scope-unowned`, `scope-identity-mismatch`, or `scope-unobservable`) and never infer emptiness from unit removal.
4. **Isolated Durable Artifacts:** Creates an invocation-unique directory via `mktemp -d` under `target/debug-logs/<label>-<UTC>-<token>/` containing `<label>.log`, `<label>.exit`, `summary.txt`, and `repro_oversample_hang-status.tsv` (preventing truncation, interleaving, or `rm -f` races on shared `target/logs/` files across concurrent calls with the same label), followed by an automatic `dmesg` tail to capture kernel-level events.
5. **False-Negative Detection:** With `--quiet`, `systemd-run` does not emit its human launch banner, so clean exit code 0 logs are passed directly to the canonical `ran_tests` helper. Logs without a completed Cargo test run are emitted as a phased `GAP` (`PHASE: wrapped-cmd GAP no-tests-ran`) and treated as inconclusive rather than false passes.

### 15.2 Usage Pattern

The positional wrapper CLI (`<timeout_seconds> <label> -- <command...>`) is intentionally preserved for manual hang debugging.

```bash
# General syntax:
./utils/debug/repro_oversample_hang.sh <timeout_seconds> <label> -- <cargo full command...>

# Example reproducing a single test under a 15-second cgroup deadline:
./utils/debug/repro_oversample_hang.sh 15 oversample-test -- \
  cargo test --lib -- "dsp::oversample::oversample_test::test_x2_aliasing_rejection" \
    --ignored --nocapture --test-threads=1
```

For the historical post-mortem and architectural root cause analysis that motivated this harness, see [docs/postmortem-libm-symbol-interposition.md](postmortem-libm-symbol-interposition.md).

---

## 16. Host Memory Guards (OOM Containment)

The reference host has 16 GiB RAM (plus optional session zram). Release test compilation
(`utils/tests-quick.sh`, `utils/tests-long.sh`) and Miri can exhaust RAM
alongside `rust-analyzer` and the IDE, triggering a **global OOM**; because
Electron's main process carries `oom_score_adj=300`, the kernel kills the IDE
instead of the compiler. Guards:

- **Parallelism:** Cargo defaults to utilizing all host cores; configure
  `CARGO_BUILD_JOBS` in the host shell profile (`~/.bashrc`) on resource-constrained systems.
- **Host Containment:** Heavy out-of-band builds can be wrapped with host-level
  cgroup containment if needed. Repository scripts do not embed automatic re-execs,
  preserving clean separation and zero timing interference.
- **IDE protection:** Lower the running IDE's (Antigravity / VS Code family)
  `oom_score_adj` (default `-500`; negative values need `sudo`) so a runaway build is targeted first.
- **Benchmarks:** RT measurements and benchmarks are strictly not memory-capped
  as cgroup reclaim could add jitter. `[profile.bench]` uses thin LTO; `codegen-units = 1` is
  retained for benchmark fidelity.

### 16.1 Test Profile Optimization Evaluation (`opt-level = 0` vs `opt-level = 2`)

Empirical benchmarking was conducted to assess whether setting `[profile.test] opt-level = 2` or `[profile.test.package.NeuralAmpModeler-rs] opt-level = 2` provided a net speedup in development and CI cycles:

- **Compilation Overhead:** Cold build time jumped from 15.8s (`opt-level = 0`) to 43.2s (`opt-level = 2`, +173%), while user CPU time increased 13.6× (from 30.8s to 419.3s). Peak memory usage (RSS) grew from 769 MB to 1.02 GB.
- **Incremental Cycle:** In iterative edit-compile-test cycles touching engine sources, compiler optimization passes added ~3.8s to compilation overhead. While runtime for `rt_constraints` dropped from 3.33s to 0.22s, the net iteration loop duration is negative or negligible.
- **Safety & Allocator Auditing:** Retaining baseline `opt-level = 0` guarantees that compiler dead-allocation or inlining passes do not subtly elide allocations monitored by `TrackingGuard` and heap audit tests.
- **Decision:** Retain baseline (`[profile.dev] opt-level = 0`, inherited by `[profile.test]`). Test suites are already engineered to execute under ~25s in debug mode.

---

## 17. Test Suite Coverage Matrix

Following the principle of testing product behavior rather than internal test
infrastructure, the `NeuralAmpModeler-rs` suite retains only product, DSP,
oracle, metrology, fixture, and public-CLI tests (quick suite: `2,773 passed,
0 failed, 334 ignored` on `x86_64` Linux):

- **Excluded internal QA self-tests:** Unit test modules targeting internal QA
  helpers (`testing::qa::{command, env, fingerprint, ids, pick_core, render,
  verify}` and `testing::receipt::log_parser`) and their orphaned QA fixture
  files (`report.jsonl`, `report_gate_not_verified.jsonl`, `render_plain.golden`,
  and `cpuinfo_*.txt`) are not kept in the test suite.
- **Protected product & metrology coverage:** DSP and inference kernels,
  loaders/containers, C++ NAMCore and `f64` oracles, metrology
  (`metrics_test.rs`, `perceptual_test.rs`, `spectral_test.rs`,
  `aliasing_test.rs`, `mushra.rs`, `esr_test.rs`), fixture/protocol tests
  (`fixtures_test.rs`, `catalog_test.rs`, `vector_protocol_test.rs`), ABI/ISA
  gates (`libm_export_guard.rs`, `isa_guard_test.rs`,
  `target_features_compliance_test.rs`, `simd_probe.rs`), host probes
  (`src/testing/host/host_test.rs`), and stress tests (`stress_test.rs`).

### 17.1 Internal QA Verification Scope

Core invariants of the internal QA pipeline (`src/testing/qa/verify/mod.rs` and
`nam_quality` `{verify, save, dashboard}`) are enforced directly by Rust type
boundaries and fail-closed checks:

- Non-finite and negative ESR values (`"nan"`, `"-inf"`, `"inf"`, `"1e400"`,
  `"-1e-9"`) map to `MetricOutcome::Malformed`.
- `snr_db: null` is preserved only when `esr == 0.0`.
- `VerifyOutcome::{exit_code, fidelity_exit_code}` and `validate_receipt_for_save`
  require `freshness == PASS`, and `dashboard --save` runs `--check` before
  persisting any contract update.
