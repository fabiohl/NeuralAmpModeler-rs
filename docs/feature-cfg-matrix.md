<!--
SPDX-License-Identifier: Apache-2.0
Copyright (c) 2026 Fábio Henrique de Lima Silva (fhl.bsb@gmail.com) All rights reserved.
-->

# Feature & `cfg` Matrix — Public Surface and Build-Time Gates

This document inventories every Cargo feature and custom `cfg` that gates public API
or code generation in `NeuralAmpModeler-rs`, records the exact compile-time
conditions, and states what is verified vs. what remains a GAP. It exists so that
consumers can tell _available_ from _default_ from _experimental_ without reading
the build scripts.

**Source of truth:** [`Cargo.toml`](../Cargo.toml) (`[features]`,
`[package.metadata.docs.rs]`), [`build.rs`](../build.rs) (`nam_avx512`,
`x86-64-v3` enforcement), and the `cfg`/`cfg_attr` attributes in `src/`. If this
document and the source disagree, the source wins — file an issue.

**Inventory:** counts verified against the current `src/` tree (`rustc 1.101.0`).

## 1. Build-time gates at a glance

| Gate                                   | Kind                                    | Arch scope               | Default | What it gates                                                                                                                                                                                                                     |
|:-------------------------------------- |:--------------------------------------- |:------------------------ |:------- |:--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `testing`                              | Cargo feature                           | any                      | no      | Off-RT test utilities: `crate::testing` module, `arch` module exposure, `DISABLE_GATE`, ISA-override hooks, RT-introspection and stub helpers. Inert until explicitly armed.                                                      |
| `heap-audit`                           | Cargo feature                           | any                      | no      | `common::alloc_audit` (counting allocator infrastructure and `TrackingGuard`), `common::panic_hook::format_panic_report_for_audit_test` audit hook, `testing::pipeline_test_util::infra::TrackingGuard` (with `testing` feature). |
| `fft-radix4-planner`                   | Cargo feature                           | any                      | no      | `math::dsp::fft_radix4::FftPlannerRadix4` execution-planning routines.                                                                                                                                                            |
| `pinned`                               | Cargo feature                           | any                      | no      | Nothing in `src/`. Only lifts `required-features` on the `rt_pinned` / `soak_pinned` test targets (used by `utils/tests-long.sh`).                                                                                                |
| `avx512`                               | Cargo feature                           | **x86_64 only** (see §2) | no      | Opt-in, experimental AVX-512 kernels and dispatch for research and cross-ISA validation. Never a default; not a production recommendation.                                                                                        |
| `rt-hardening`                         | Cargo feature                           | Linux, macOS             | no      | `rt_hardening` module: THP/`mlockall`/`SCHED_FIFO`/affinity/`/dev/cpu_dma_latency` (Linux); QoS/time-constraint/`mlock_region`/Audio Workgroups (macOS). Compile-time no-op elsewhere.                                            |
| `on-demand`                            | Cargo feature                           | any                      | no      | Internal diagnostic probes (`wavenet_ch12_diagnostic_test`, `tsc_test`). Never enabled by CI or release scripts.                                                                                                                  |
| `nam_avx512`                           | custom `cfg` (build.rs)                 | x86_64 only              | no      | The **actual compilation gate** for every AVX-512 kernel. Emitted only when `CARGO_FEATURE_AVX512` is set **and** `CARGO_CFG_TARGET_ARCH == "x86_64"`. Never emitted otherwise.                                                   |
| `docsrs`                               | custom `cfg` (docs.rs / `RUSTDOCFLAGS`) | docs builds              | n/a     | Enables `#![feature(doc_cfg)]` and the `doc(cfg(...))` badges on gated items. No runtime effect.                                                                                                                                  |
| `target_arch = "x86_64"` / `"aarch64"` | built-in                                | —                        | —       | Compile-time baseline selection (AVX2+FMA vs NEON), intrinsic implementations, `SystemSnapshot` feature detection.                                                                                                                |
| `target_os = …`                        | built-in                                | —                        | —       | `rt-hardening` submodules (Linux vs macOS), `/proc` parsing, `tsc` sources.                                                                                                                                                       |
| `compile_error!`                       | built-in                                | others                   | —       | Non-{x86_64,aarch64} targets, x86_64 without full `x86-64-v3` features, and aarch64 without `neon` are **rejected at compile time**.                                                                                              |

Default features: none. `cargo add NeuralAmpModeler-rs` therefore never
compiles AVX-512 code, never enables `rt-hardening`, and never exposes test hooks.

## 2. The two-level AVX-512 gate (`avx512` feature + `nam_avx512` cfg)

`avx512` is deliberately **not** usable as a direct `#[cfg]` condition for code:

1. The Cargo feature declares the opt-in knob and appears in `Cargo.toml` and
   dependency resolvers.
2. `build.rs` (`emit_avx512_cfg`) emits `cargo:rustc-cfg=nam_avx512` **only when
   the feature is enabled and the target is `x86_64`**. On aarch64 the cfg is never
   emitted, so `--features avx512` compiles **zero** AVX-512 code there.
3. All AVX-512 kernels, dispatch tables and test hooks are gated on
   `#[cfg(nam_avx512)]` (242 `nam_avx512` occurrences in `src/`, including test sources), never on
   `#[cfg(feature = "avx512")]` alone. On `aarch64` the AVX-512 surface does not exist.
4. Rustdoc badges use `#[cfg_attr(docsrs, doc(cfg(all(feature = "avx512", target_arch = "x86_64"))))]` so docs.rs
   renders the badge with both the `avx512` feature and `x86_64` architecture on gated items.
   Badges never gate compilation.
5. The capability is **experimental**: it is not in `default`, not recommended for
   production, receives no performance certification, and its absence in a default
   build is enforced at compile time (the code is not compiled), not merely by
   benchmarking defaults.

All internal SIMD kernel macros (including `activation_simd_avx512` in
`src/math/activations/kernel_macro.rs`) are `pub(crate)`, and `activation_simd_avx512`
itself is gated on `#[cfg(nam_avx512)]`.

## 3. Inventory of gated public items

All counts are for the current tree and cover non-test sources. Private kernels
share the same gates.

### 3.1 `feature = "testing"` (21 `doc(cfg(feature = "testing"))` attributes + `arch` + `ExactLatencyReservoir`)

| Item                                                                                                                                                                                                                         | Path                                                                | Gate                                                     |
|:---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |:------------------------------------------------------------------- |:-------------------------------------------------------- |
| `testing` module (public utilities; QA/automation submodules `fixtures`, `freshness`, `host`, `pipeline_test_util`, `qa`, `receipt`, `skip` and re-exports `report_skip`, `require_or_skip_cpp_oracle` are `#[doc(hidden)]`) | `src/lib.rs`, `src/testing/mod.rs`                                  | `any(test, feature = "testing")`                         |
| `testing::qa` module (`#[doc(hidden)]`)                                                                                                                                                                                      | `src/testing/mod.rs`, `src/testing/qa/`                             | `testing`                                                |
| `arch` module (SIMD surface re-export, `doc(hidden)`)                                                                                                                                                                        | `src/lib.rs`                                                        | `testing` (else private)                                 |
| `dsp::mirror_buf::set_simulate_fail`                                                                                                                                                                                         | `src/dsp/mirror_buf.rs`                                             | `testing`                                                |
| `dsp::oversample::SriModelBank::{process_oversampled, process_oversampled_1to2}`                                                                                                                                             | `src/dsp/oversample/sri.rs`                                         | `testing`                                                |
| `dsp::telemetry::ExactLatencyReservoir` (shared with `heap-audit`)                                                                                                                                                           | `src/dsp/telemetry.rs`                                              | `any(test, feature = "testing", feature = "heap-audit")` |
| `testing::pipeline_test_util` (`#[doc(hidden)]`)                                                                                                                                                                             | `src/testing/pipeline_test_util.rs`                                 | `testing`                                                |
| `dsp::pipeline::DISABLE_GATE`                                                                                                                                                                                                | `src/dsp/pipeline/mod.rs`, `src/dsp/pipeline/stages/{mod,input}.rs` | `testing`                                                |
| `math::common::{set_test_isa_override, clear_test_isa_override}` & `math::common::dispatch` re-exports                                                                                                                       | `src/math/common/{mod.rs,dispatch/{mod,detect}.rs}`                 | `testing`                                                |
| `models::a2::model::dynamic::{DiagnosticState::{config,dump}, WaveNetA2Dyn::{enable_diagnostics, take_diagnostics}}`                                                                                                         | `src/models/a2/model/dynamic/mod.rs`                                | `testing`                                                |
| `models::a2::model::static_mod::WaveNetA2::{rt_status_ptr_eq, poison_state_for_reset_test}`                                                                                                                                  | `src/models/a2/model/static/mod.rs`                                 | `testing`                                                |
| `models::StaticModel::{rt_status_ptr_eq, process_scalar}`                                                                                                                                                                    | `src/models/static_model.rs`                                        | `testing`                                                |
| `models::wavenet::model_dyn::WaveNetModelDyn::dummy_slimmable_stub`                                                                                                                                                          | `src/models/wavenet/model_dyn.rs`                                   | `testing`                                                |

The hooks are inert until explicitly armed; `tests/feature_surface.rs` pins that a
`testing` build keeps the production crash directory and never pre-arms `DISABLE_GATE`.

### 3.2 `nam_avx512` (x86_64 + `avx512`): 66 `doc(cfg(all(feature = "avx512", target_arch = "x86_64")))` attributes

Concentrated in SIMD kernels (`math::activations::*`, `math::gemm::*`,
`math::lstm::gates`, `math::dsp::stereo::*`, `math::common::{ops,utility,detect}`,
`math::wavenet`), `models::wavenet::prewarm_avx512`, and
`testing::isa_guard::ForceAvx512Guard` (testing builds). Every public
`#[cfg(nam_avx512)]` item carries the `doc(cfg(all(feature = "avx512", target_arch = "x86_64")))` badge
(verified mechanically; test files excluded). AVX-512 modules/items are **absent**
from aarch64 builds entirely — not present-but-inert.

Notable: `math::common::dispatch::detect::{has_full_avx512, missing_avx512_features}` are the
runtime probes; callers must still respect the compile-time gate.

### 3.3 `feature = "heap-audit"`

| Item                                                                                                                                                                                      | Path                                |
|:----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |:----------------------------------- |
| `common::alloc_audit` module                                                                                                                                                              | `src/common/mod.rs`                 |
| `testing::pipeline_test_util::infra::{TrackingGuard, get_alloc_count}` (`heap-audit` delegates to `common::alloc_audit` when paired with `testing`; no-op fallback under `testing` alone) | `src/testing/pipeline_test_util.rs` |
| `common::panic_hook::format_panic_report_for_audit_test`                                                                                                                                  | `src/common/panic_hook.rs`          |
| `dsp::telemetry::ExactLatencyReservoir` (also enabled under `testing`)                                                                                                                    | `src/dsp/telemetry.rs`              |

### 3.4 `feature = "fft-radix4-planner"`

| Item                                      | Path                         |
|:----------------------------------------- |:---------------------------- |
| `math::dsp::fft_radix4::FftPlannerRadix4` | `src/math/dsp/fft_radix4.rs` |

### 3.5 `feature = "rt-hardening"` (+ `linux` or `macos`)

Module `rt_hardening` (`src/rt_hardening/`), cfg: `all(feature = "rt-hardening", any(target_os = "linux", target_os = "macos"))`.

- Linux: `affinity` (`CpuCoreTopology`, `CpuListError`, `CpuSelection*`, `SysfsTopologySource`, `SystemSysfsSource`, `get_allowed_cpus`, `parse_cpu_list`, `parse_interrupts_per_cpu`, `parse_proc_interrupts`, `select_cpu_with_source`, `select_optimal_cpu`, `select_optimal_cpu_with_receipt`, `try_parse_cpu_list`), `pm_qos`, `thread`.
- macOS: `macos` module (QoS, time constraint, `mlock_region`, Audio Workgroups).
- `timebase` (Mach timebase) is private and macOS/test only.
- No effect on other platforms: `cargo build --features rt-hardening` on Windows compiles the crate without the module (documented no-op).

### 3.6 `dual-mono` (removed in 5.0.0)

The former `dual-mono` Cargo feature no longer exists. Channel topology is a runtime
choice: `ChannelMode::DualMono` (default in `DspPipelineContext::from_parts`) runs the
stereo-detection input stage and independent L/R replicas; `ChannelMode::Mono` runs the
lean single-inference path (L copied to R). Use `DspPipelineContext::with_channel_mode`
and `ModelLoader::channel_mode`.

### 3.7 `feature = "pinned"` / `feature = "on-demand"`

- `pinned`: no `src/` gates; enables `rt_pinned` and `soak_pinned` test targets only.
- `on-demand`: `#[cfg(feature = "on-demand")]` on two `#[ignore]`d diagnostic probes
  (`tsc_test.rs`, `wavenet_ch12_diagnostic_test.rs`).

### 3.8 Target-gated public surface

- `arch` module is `pub` only under `testing`; otherwise private (`src/lib.rs`).
- `common::diagnostics::SystemSnapshot::capture()` reports runtime-detected features
  above the compile-time baseline (x86_64: AVX-512 subsets; aarch64: fp16/dotprod/i8mm/bf16/sve/sve2).
  It never claims the baseline (compile-time constant) as "detected".
- SIMD intrinsic kernels are `pub(crate)` or module-private on both architectures;
  only `testing` re-exports the surface.
- `compile_error!` gates: non-x86_64/aarch64 targets; x86_64 without full `x86-64-v3`
  (`avx,avx2,bmi1,bmi2,f16c,fma,lzcnt,movbe`); aarch64 without `neon`.

## 4. docs.rs / rustdoc badges

- `[package.metadata.docs.rs]`: `features = ["testing", "heap-audit", "fft-radix4-planner", "rt-hardening", "avx512"]` (internal `pinned` and `on-demand` features excluded), `rustdoc-args = ["--cfg", "docsrs"]`,
  targets = the five production targets.
- Badges are emitted only under `docsrs`; the stable `cargo doc` gate in `utils/lints.sh`
  (`phase_doc`; see [testing.md §2.1](testing.md)) builds with `--all-features` on stable and therefore shows **no** badges
  — expected, not a defect.
- On aarch64 targets the AVX-512 items do not exist (§2), so their absence from
  aarch64 docs is correct; the badge vocabulary never over-claims there.
- `cargo clippy` does **not** run rustdoc. In CI, both Linux lints jobs (`x86_64-linux` and `linux-arm64`) run stable host `cargo doc` through `utils/lints.sh`, `macos-latest` runs native `cargo doc --locked --lib --no-deps --all-features` for `aarch64-apple-darwin`, and the Windows MSVC matrix runs the same native `cargo doc` for `x86_64-pc-windows-msvc` / `aarch64-pc-windows-msvc` only when `nam_preflight` sets `WIN_HOST_READY=1`; a conditioned job does not prove it executed.

## 5. Verification status

Local stable `cargo doc --locked --lib --no-deps --all-features` succeeded for all
five docs.rs targets: `x86_64-unknown-linux-gnu`, `aarch64-unknown-linux-gnu`,
`aarch64-apple-darwin`, `x86_64-pc-windows-msvc`, `aarch64-pc-windows-msvc`.
The AVX-512 symbols are absent from the three aarch64 doc trees (verified by grep);
the only AVX-512 mention visible there is the `avx512` feature row in the crate-level
feature table, which accurately documents that the feature is experimental and x86_64-only.

CI (GitHub Actions, `.github/workflows/ci.yml`) runs stable host `cargo doc` on both
Linux lints jobs (`x86_64-unknown-linux-gnu` and `aarch64-unknown-linux-gnu`), a native
`cargo doc` step on `macos-latest` (`aarch64-apple-darwin`), and a native `cargo doc`
step on the Windows MSVC matrix (`x86_64-pc-windows-msvc` and `aarch64-pc-windows-msvc`)
only when `nam_preflight` sets `WIN_HOST_READY=1`; a conditioned job does not prove it executed.
CI does not run the nightly `--cfg docsrs` five-target sweep (`utils/docsrs-check.sh`).
docs.rs publication evidence is unavailable until the next crates.io release.

### Open GAPs (not evidence of conformance)

- **GAP-docs-1:** docs.rs rendering of the published crate is unverified (release pending).
- **GAP-docs-2 (partially closed):** `utils/docsrs-check.sh` (nightly, five targets,
  explicit `[package.metadata.docs.rs]` features) was recorded against the current feature matrix:
  PASS on `x86_64-unknown-linux-gnu`, `aarch64-apple-darwin` and
  `aarch64-unknown-linux-gnu` (1445 HTML files total, 225 in `testing/`); GAP
  `target-not-installed` on `x86_64-pc-windows-msvc` and `aarch64-pc-windows-msvc`.
  Those two Windows targets still need a native nightly run; the script covers
  intra-doc-link/doc(cfg) diagnostics that stable rustdoc does not report.
- **GAP-docs-3:** CI stable rustdoc coverage is per-target through the two Linux
  lints jobs, the native macOS ARM64 step, and the Windows MSVC step (the last runs
  only when `WIN_HOST_READY=1`, so job presence does not prove execution). CI does
  not run the nightly `--cfg docsrs` sweep for the five targets (see GAP-docs-2).
- **GAP-cfg-1 (closed for its stated scope):** the `isa-codegen` phase of
  `utils/tests-long.sh` disassembles linked `x86_64` release executables
  (`simd_probe`, `isa_contract`) with `objdump -d`/`llvm-objdump -d` and fails
  closed on `zmm`/opmask patterns when `avx512` is not enabled. This pattern scan
  does not cover every EVEX encoding and is not part of the quick/CI gates; the
  compile-time `nam_avx512` omission remains the primary guarantee. On `aarch64`,
  `nam_avx512` is never emitted by construction.

## 6. Rules for new gated public items

1. Gate AVX-512 compilation on `nam_avx512` (never bare `feature = "avx512"`).
2. Add `#[cfg_attr(docsrs, doc(cfg(all(feature = "avx512", target_arch = "x86_64"))))]` to every public gated item.
3. Badge target/OS gates with `doc(cfg(target_os = "…"))` / `doc(cfg(target_os = "linux"))`
   etc., matching the module gate.
4. Experimental features (`avx512`) never become default and never merge into
   `default` without an explicit, documented decision.
5. Update this document in the same PR as the gated item.

## 7. Verification commands

```bash
# host (x86_64 Linux), what utils/lints.sh (phase_doc) runs:
cargo doc --locked --no-deps --all-features

# per target (toolchains must be installed):
cargo doc --locked --lib --no-deps --all-features --target aarch64-unknown-linux-gnu
cargo doc --locked --lib --no-deps --all-features --target aarch64-apple-darwin
cargo doc --locked --lib --no-deps --all-features --target x86_64-pc-windows-msvc
cargo doc --locked --lib --no-deps --all-features --target aarch64-pc-windows-msvc
```
