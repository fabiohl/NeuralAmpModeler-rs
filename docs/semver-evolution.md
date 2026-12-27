<!--
SPDX-License-Identifier: Apache-2.0
Copyright (c) 2026 Fábio Henrique de Lima Silva (fhl.bsb@gmail.com) All rights reserved.
-->

# SemVer Evolution — Public API Stability Plan

Living document for the `NeuralAmpModeler-rs` public API contract. It records the
mechanical baseline checks, the manual inventory of evolutive types, the breaking
changes shipped in `5.0.0` with their migration path, and the open items for the
next release.

Baseline for the `5.0.0` release: git tag `v4.0.0` (the last published line).
Consumer-neutral by construction: no downstream repository is named.

## 1. Baseline and Method

- Baseline for comparison: git tag `v4.0.0` (verified with `git tag`). No `v4.1.0` tag exists:
  the `4.1.0` development line was never published, and its changes ship inside `5.0.0`.
- crates.io baseline state (re-verified from `https://crates.io/api/v1/crates/NeuralAmpModeler-rs`
  on 2026-12-23): `default_version = 4.0.0` (published 2026-11-23, not yanked),
  `3.0.0` yanked, `2.0.0` available. The registry is mutable: **re-verify immediately before
  any release**.
- Tool: `cargo-semver-checks 0.51.0` on the nightly rustdoc toolchain. Out-of-band by design
  (see [testing.md](testing.md) §2.4); it is not part of `utils/lints.sh` or CI.

Commands used for the `5.0.0` candidate:

```text
cargo +nightly semver-checks check-release --baseline-rev v4.0.0                         # release gate for a major bump
cargo +nightly semver-checks check-release --baseline-rev v4.0.0 --release-type minor    # enumeration of breaking changes
```

Results recorded against the current `5.0.0` candidate tree (`check-release` major on 2026-12-23; `--release-type minor` re-run on 2026-12-26 against commit `a57a17e`):

| Run                                  | Result                                                                                                                  |
| ------------------------------------ | ----------------------------------------------------------------------------------------------------------------------- |
| `check-release` (major bump)         | `0 checks: 0 pass, 260 skip` — `no semver update required`: lints are not evaluated for a major bump.                   |
| `check-release --release-type minor` | `202 checks: 178 pass, 24 fail, 0 warn, 58 skip`. Every failing lint is an intentional `5.0.0` break, enumerated in §2. |

The `minor` run is an enumeration aid: a passing `minor` run would mean the change set is
compatible, so the 24 failing lints are the exact list of items that require the major version.

## 2. Breaking Changes Enumerated for `5.0.0`

Each row is a lint that fails in the `--release-type minor` run against `v4.0.0`. All of them are
intentional and documented in the [CHANGELOG](../CHANGELOG.md) `5.0.0` migration guide (§4).

| Lint                                    | Items (representative)                                                                                                                                                                                                                                                 | Classification                                     |
| --------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------- |
| `constructible_struct_adds_field`       | `DspPipelineContext.channel_mode` (`src/dsp/pipeline/context.rs`)                                                                                                                                                                                                      | Breaking (literal construction adds a field)       |
| `auto_trait_impl_removed`               | `GcOverflowBuffer` no longer `RefUnwindSafe`; `SpscChannels` no longer `UnwindSafe`                                                                                                                                                                                    | Breaking (auto-trait bounds lost)                  |
| `struct_marked_non_exhaustive`          | `CabSimPair`, `CabSimSwapPayload`, `OsEnginePair`, `RtBenchEntry`, `ResamplerSwapPayload`, `SlimModelPair`                                                                                                                                                             | Breaking (literal construction; use constructors)  |
| `enum_marked_non_exhaustive`            | `OutputMode`, `ParamPayload`, `GcItem`, `PhaseType`, `ActivationType`, `GatingMode` (`BridgeRead` and `VectorChannelMode` are also `#[non_exhaustive]`) | Breaking (exhaustive matches need a wildcard arm)  |
| `enum_missing`                          | `testing::ChannelMode`, `testing::vector_protocol::ChannelMode` (renamed to `VectorChannelMode`), `models::wavenet::layer_array_dyn::HeadRechannelDyn` | Renamed or made `pub(crate)` (internal module)     |
| `enum_variant_missing`                  | `InstructionSet::Avx512VnniBf16`, `GcItem::CabSimIr`                                                                                                                                                                                                                   | Removed (dead backends and legacy CabSim path)     |
| `feature_missing`                       | `dual-mono`                                                                                                                                                                                                                                                            | Removed (replaced by runtime `ChannelMode`)        |
| `function_missing`                      | `NamResampler::{new_simple, new_linear_simple, new_typed}`, `math::dsp::gain_lut::get_gain_lut`, `models::a2::conv1d_*`, `math::gemm::dot_*`                                                                                                                           | Removed or made `pub(crate)` (internal kernels)    |
| `method_parameter_count_changed`        | `NamResampler::{new, new_linear, latency_samples}`                                                                                                                                                                                                                     | Breaking (signatures simplified; see §4)           |
| `inherent_method_missing`               | `NamResampler::{new_simple, new_linear_simple, new_typed, new_simple_typed, new_linear_typed, new_linear_simple_typed}`                                                                                                                                                | Removed (deprecated constructors of `4.x`)         |
| `macro_no_longer_exported`              | 22 SIMD kernel macros and `dispatch_simd!`                                                                                                                                                                                                                             | Made `pub(crate)` (internal implementation detail) |
| `declarative_macro_missing`             | `dot4x_simd8_avx2`, `dot4x_simd8_avx2_tail2`, `dot4x_simd16_avx2`                                                                                                                                                                                                      | Made `pub(crate)` (internal kernel macros)         |
| `module_missing`                        | `math::gemm::kernel_macro`, `math::gemm::gemv::kernel_macro`, `models::a2::{grouped_conv1d, conv1d_fallback, conv1d_ch3, conv1d_ch8}`, `math::common::traits::{simd, gemm, reduce}`, `math::common::{lstm, scalar_ref::lstm, avx512::lstm, scalar_ref}`, `math::gemm::dot_16x::scalar`, `math::gemm::gemv::f16_avx2*`, `math::activations::{tanh::{high_fidelity, high_fidelity_avx512, production, reference}, sigmoid::{high_fidelity, high_fidelity_avx512, production}}`, `models::a2::model::{dynamic::{build, prewarm, process, process_cascade, process_frame}, static::{prewarm, process}}`, `models::lstm::{head_projection, layer, layer_dyn, layer_dyn_kernels, layer_kernels, prewarm}`, `models::wavenet::{conv1d, conv1d_dual, conv1d_dyn, conv1d_dyn_dual, conv_input, dense, dense_dyn, layer, layer_array, layer_array_dyn, layer_dyn}`, `loader::dispatcher::{container, convnet, linear, lstm, sequential, weight_cursor}` | Made `pub(crate)` (internal kernel/impl modules)   |
| `struct_missing`                        | `dsp::cabsim::loader::CabSimIr`, `prelude::CabSimIr`, `models::a2::conv1d_ch::A2Conv1dCh`, `FilmBlock`, `Avx2Math`, `Avx512VnniBf16Math`, `A2GroupedConv1d`, `AtomicHistogram`, `GainLUT`, `TrackingGuard`                                                             | Removed or made `pub(crate)` (internal helpers)    |
| `trait_missing`                         | `common::atomics::AtomicExt`, `models::a2::conv1d_ch8::SimdMath`, `SimdFloat`, `SimdOps`, `SimdRegister`, `SimdVector`                                                                                                                                                 | Made `pub(crate)` / removed (internal helpers)     |
| `trait_method_missing`                  | `SimdMath` BF16/`u16` interleaved methods (`dot_product_bf16`, `dot_product_4x_interleaved`, `dot_product_4x_interleaved_dual_frame`, `dot_product_bf16_4x`, `gemv_overwrite_bf16`, `gemv_overwrite_bf16_4gate`, `f32_to_bf16`, `store_bf16`)                          | Removed (unused BF16 public surface)               |
| `trait_removed_associated_constant`     | `SimdMath::IS_BF16`                                                                                                                                                                                                                                                    | Removed (unused BF16 public surface)               |
| `pub_module_level_const_missing`        | `DENORMAL_DITHER_OFFSET`, `GAIN_MIN_DB`                                                                                                                                                                                                                                | Removed (dead constants)                           |
| `pub_static_missing`                    | `GAIN_LUT`                                                                                                                                                                                                                                                             | Removed with `GainLUT`                             |
| `pub_static_now_doc_hidden`             | `testing::qa::ids::{F64_ORACLE_FIXTURE_TABLE, FIXTURE_LABEL_TABLE, RT_BENCH_TABLE}`                                                                                                                                                                                    | `#[doc(hidden)]`: internal QA tables               |
| `function_now_doc_hidden`               | `math::common::scalar_ref::*` oracles and `math::gemm::*` kernels used by `tests/` and `benches/`                                                                                                                                                                      | `#[doc(hidden)]`: not documented, not supported    |
| `struct_now_doc_hidden`                 | `math::common::kahan::{KahanF32, Kahan4F32}`, `math::common::huge_alloc::HugePageVec`, `testing::receipt::*`                                                                                                                                                           | `#[doc(hidden)]`: not documented, not supported    |
| `enum_now_doc_hidden`                   | `math::common::huge_alloc::HugePageStatus`, `testing::{freshness, host, qa, receipt}::*`                                                                                                                                                                               | `#[doc(hidden)]`: not documented, not supported    |
| `pub_module_level_const_now_doc_hidden` | `math::common::huge_alloc::{HUGE_PAGE_THRESHOLD, HUGE_PAGE_2M}`                                                                                                                                                                                                        | `#[doc(hidden)]`: not documented, not supported    |

Items that stay public and compatible in `5.0.0` (verified by the 178 passing lints):

- `models::a2::*` whitelist: `WaveNetA2`, `WaveNetA2Dyn`, `WaveNetA2Cascade`, `FiLMLayer`,
  `A2WeightUpdateError`, `FiLMModulationError`, `A2LayerError`, `ActivationType`, `GatingMode`,
  `LayerParamsA2`, `update_weights`, `runtime_weight_count`, `set_activation_modulation`,
  `resume_activation_conditioning`, `process_raw` and `process_multichannel`.
- Additive `5.0.0` surface: `LoadFailure`, `ModelLoader::load_detailed`,
  `WaveNetA2::{try_set_weights_finite, memory_bytes, buffer_state_count}`, `SriModelBank`, and
  the `memory_bytes()` estimators.
- `loader::nam_json::NamModelData` and `loader::namb` (`parse_namb`).
- `load_and_build_model*` (thin wrappers over `ModelLoader`).

## 3. Manual Inventory of Evolutive Public Surface

Legend — *Extensible in minor releases?* means "can gain variants/fields without a major bump".

| Item                                                                         | Kind                   | `#[non_exhaustive]` (5.0.0) | Downstream impact                                                                                      | Policy                                                                                   |
| ---------------------------------------------------------------------------- | ---------------------- | --------------------------- | ------------------------------------------------------------------------------------------------------ | ---------------------------------------------------------------------------------------- |
| `OutputMode` (`dsp::calibration`)                                            | enum, `#[repr(u32)]`   | **yes** (from `5.0.0`)      | Hosts must add a wildcard arm; `from_u32` maps unknown indices to `Normalized`                         | Extensible in minor releases from `5.0.0` on                                             |
| `ParamPayload` (`common::spsc`)                                              | enum                   | **yes** (from `5.0.0`)      | Hosts route unknown variants to `discard_off_rt` (RT-safe); never drop on the audio thread             | Extensible in minor releases from `5.0.0` on                                             |
| `ResamplerSwapPayload`, `SlimModelPair`, `OsEnginePair`, `CabSimSwapPayload` | struct                 | **yes** (from `5.0.0`)      | Construct through `::new`; literal construction is closed                                              | Extensible in minor releases from `5.0.0` on                                             |
| `CabSimPair` (`dsp::cabsim::adapter`)                                        | pub-field struct       | **yes** (from `5.0.0`)      | Literal construction removed; `CabSimPair::{from_loaded_ir, from_samples, from_path, from_bytes, new}` | Fields stay `pub` for reading. Adding fields is non-breaking from `5.0.0` on             |
| `GateParams` (`dsp::gate`)                                                   | pub-field struct       | **yes** (since `4.0.0`)     | Literal construction is not possible outside the crate; use `GateParamsBuilder`                        | Already sealed in `4.0.0` (the previous inventory was wrong). Extend through the builder |
| `RtBenchEntry` (`testing::qa::ids`)                                          | pub-field struct       | **yes** (from `5.0.0`)      | Build through `RtBenchEntry::new`; `display_label()` and `is_micro_batch()` read the metadata          | Testing-only API (`testing` feature)                                                     |
| `CabSimLoadedIr::load_from_*` (`dsp::cabsim::loader`)                        | method                 | n/a                         | Returns `Result<Self, CabSimPairError>` (no `Box`); `load_from_path` takes `impl AsRef<Path>`          | Typed error contract (no raw `io::Error`)                                                |
| `GcItem` (`common::spsc`)                                                    | enum                   | **yes** (from `5.0.0`)      | Add a wildcard arm; dropping any variant must happen off-RT (e.g. `drain_gc_channels`)                 | Extensible in minor releases from `5.0.0` on                                             |
| `BridgeRead<R>` (`dsp::pipeline`)                                            | enum                   | **yes** (from `5.0.0`)      | Add a wildcard arm in match sites                                                                      | Extensible in minor releases from `5.0.0` on                                             |
| `PhaseType` (`dsp::sinc_kernel`)                                             | enum                   | **yes** (from `5.0.0`)      | Add a wildcard arm in match sites                                                                      | Extensible in minor releases from `5.0.0` on                                             |
| `VectorChannelMode` (`testing::vector_protocol`)                             | enum                   | **yes** (from `5.0.0`)      | Renamed from `testing::ChannelMode` to avoid collision with `loader::ChannelMode`                      | Testing-only API (`testing` feature)                                                     |
| `DspPipelineContext<'a>` (`dsp::pipeline::context`)                          | pub-field struct       | no (`GAP`: literal callers) | Literal construction must include `channel_mode`; `from_parts` defaults to `ChannelMode::DualMono`     | New fields remain breaking for literals; prefer `from_parts` / `with_*` builders         |
| `OversampleFactor`, `SlimOverride`, `LoadError`, `NamErrorCode`              | enums                  | **yes** (since `4.0.0`)     | Safe for wildcard matches                                                                              | Extensible                                                                               |
| `A2WeightUpdateError`, `A2LayerError`, `FiLMModulationError`, `ModelError`   | enums / structs        | **yes**                     | Safe for matches; `ModelError` is a `#[non_exhaustive]` struct with `code()` and `reason()`            | Extensible                                                                               |
| `ChannelMode`, `PrewarmPolicy`                                               | enums                  | **yes** (from `5.0.0`)      | Replace `dual_mono: bool` and `prewarm: Option<bool>`                                                  | Extensible                                                                               |
| `LoadFailure` (`loader::error`)                                              | struct, private fields | **yes** (from `5.0.0`)      | Returned by `ModelLoader::load_detailed`; access `error()`, `code()`, `cause()`, `into_error()`        | Additive in `5.0.0`; private fields and `#[non_exhaustive]` allow non-breaking evolution |

### Downstream impact notes

- RT-side consumers (audio-callback code in hosts) match `ParamPayload` with a wildcard arm that
  routes unknown variants to `ParamPayload::discard_off_rt`. An unknown variant is never dropped
  on the audio thread: heap-owned content is parked in the off-RT GC cascade.
- `ParamPayload::LoadModel` carries heap ownership (`model_l`, `model_r`, sample rate, gain
  factors). Any variant carrying owned heap data that reaches an RT thread must have an
  `unsafe`-free reclamation path; `discard_off_rt` is the reference pattern for "park or forget,
  never drop on RT".

## 4. Breaking Changes `4.x → 5.0` (Migration Table)

This table is the authoritative `4.x → 5.0` mapping. The [CHANGELOG](../CHANGELOG.md) carries the
same mapping in its `5.0.0` section.

| Area                      | `4.x` (before)                                                                                                                                                | `5.0` (after)                                                                                                                 |
| ------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------- |
| Cargo feature             | `dual-mono` (enabled by default)                                                                                                                              | Removed. Default is `ChannelMode::DualMono`; `DspPipelineContext::with_channel_mode(ChannelMode::Mono)` selects the lean path |
| Model loading             | `load_and_build_model(path, sys, dual_mono: bool, options)`                                                                                                   | `ModelLoader::from_path(..).channel_mode(..).prewarm(..).load(&sys)`; `load_and_build_model*` remain as thin wrappers         |
| Prewarm option            | `LoadOptions::with_prewarm(Some(false))` / `with_prewarm(None)`                                                                                               | `with_prewarm(PrewarmPolicy::SkipInitial)` / `with_prewarm(PrewarmPolicy::Default)`                                           |
| Resampler                 | `NamResampler::new_simple*`, `new_typed`, `new_linear_typed`, `latency_samples(host_rate)`                                                                    | `NamResampler::new(host_rate, nam_rate)` / `new_linear(..)` (`Result<Self, NamErrorCode>`); `latency_samples()`               |
| Cabinet IR                | `CabSimIr::load`, `normalize`; `CabSimLoadedIr::load_from_*` → `io::Result<Box<Self>>`                                                                        | `CabSimLoadedIr::load_from_path(impl AsRef<Path>, ..)` / `load_from_memory` → `Result<Self, CabSimPairError>` with `IrLevelPolicy::PeakNormalized` |
| Cabinet pair              | `CabSimPair { .. }` literal                                                                                                                                   | `CabSimPair::from_loaded_ir`, `from_samples`, `from_path`, `from_bytes` or `new`                                              |
| Telemetry                 | `dsp::telemetry::AtomicHistogram`                                                                                                                             | `LatencyHistogram` (`RtStatusFlags::latency_hist`)                                                                            |
| Gain lookup               | `GainLUT`, `GAIN_*` constants                                                                                                                                 | `math::dsp::gain_lut::db_to_linear_fast`                                                                                      |
| Denormal dither           | `DENORMAL_DITHER_OFFSET`                                                                                                                                      | Removed; FTZ/DAZ is reasserted in hardware                                                                                    |
| AVX-512 VNNI/BF16         | `InstructionSet::Avx512VnniBf16`                                                                                                                              | Removed                                                                                                                       |
| BF16 / `u16` SIMD surface | `SimdMath::IS_BF16`, `dot_product_*bf16*`, `dot_product_4x_interleaved*`, `gemv_overwrite_bf16*`, `f32_to_bf16`, `store_bf16`, `math::common::traits::simd`   | Removed; use the `f32` kernels; the `WeightPrecision::BF16` reference oracle is unchanged                                     |
| GC item enum              | Exhaustive match on `GcItem`                                                                                                                                  | `#[non_exhaustive]` + new variants `SriBankPair` and `SriModelBank`; add a wildcard arm (always drop off-RT)                  |
| GC auto traits            | `GcOverflowBuffer: RefUnwindSafe`, `SpscChannels: UnwindSafe`                                                                                                 | No longer implemented (interior-mutable overflow storage and slot synchronization)                                            |
| Model lifecycle           | `NamModel::reset`, `NamModel::set_max_buffer_size` → `anyhow::Result<()>`                                                                                     | `Result<(), ModelError>`                                                                                                      |
| A2 weights                | `WaveNetA2::set_weights`, `WaveNetA2Dyn::set_weights` → `Result<(), String>`                                                                                  | `Result<(), ModelError>`; `update_weights`, `runtime_weight_count` and FiLM APIs unchanged                                    |
| Errors                    | `anyhow::Result`, `String` errors, `(usize, usize)` tuples in the public API                                                                                  | `ModelError`, `TopologyError`, `ModelGeometryError::NotSingleChannel { .. }`, typed `testing` errors; `anyhow` is dev-only    |
| `.namb` parsing           | `parse_namb_typed` and the `anyhow` wrapper                                                                                                                   | `loader::namb::parse_namb(&[u8]) -> Result<NamModelData, NambError>`                                                          |
| Real-time payloads        | Exhaustive matches and literals on `ParamPayload`, `ResamplerSwapPayload`, `CabSimSwapPayload`, `SlimModelPair`, `OsEnginePair`, `RtBenchEntry`, `OutputMode` | Wildcard arm calling `payload.discard_off_rt(gc)`; construct payloads with `::new`                                            |
| Pipeline context          | `DspPipelineContext { .. }` literal                                                                                                                           | Add `channel_mode`, or use `DspPipelineContext::from_parts`                                                                   |
| `dispatch_simd!`          | Mode 3 callable without an `unsafe` context                                                                                                                   | Wrap each call site in `unsafe { .. }` with a `// SAFETY:` justification                                                      |
| SIMD kernel macros        | 22 `#[macro_export]` kernel macros and `dispatch_simd!`                                                                                                       | Not exported (`pub(crate)`)                                                                                                   |
| Pipeline test helpers     | `dsp::pipeline::test_util`                                                                                                                                    | `testing::pipeline_test_util` (feature `testing`)                                                                             |
| QA binary                 | `cargo install NeuralAmpModeler-rs --bin nam_perf_gate`                                                                                                       | Not published; the binary lives in the `tools/qa` workspace member (`publish = false`)                                        |
| `testing` surface         | `testing::ChannelMode`; QA automation submodules visible in rustdoc                                                                                           | Renamed to `#[non_exhaustive] VectorChannelMode`; QA submodules `fixtures`, `freshness`, `host`, `pipeline_test_util`, `qa`, `receipt`, `skip` and skip re-exports are `#[doc(hidden)]` |
| Internal submodules       | `models::{a2::model::*, lstm::*, wavenet::*}`, `loader::dispatcher::*`, `math::{gemm::gemv::f16_avx2*, common::traits::*, activations::{tanh,sigmoid}::*}`   | `pub(crate)` (`loader::dispatcher::wavenet` is `#[doc(hidden)]`); re-exported types and functions remain public on their parent modules |
| Evolutive DSP enums       | Exhaustive match on `BridgeRead<R>` and `PhaseType`                                                                                                           | Marked `#[non_exhaustive]`; add a wildcard arm                                                                                |

### Migration example (before/after)

```rust
// 4.x: exhaustive match, no wildcard — breaks on any new variant
match payload {
    ParamPayload::LoadModel { .. } => handle_load(payload),
    ParamPayload::SetGain { .. } => handle_gain(payload),
}

// 5.0: wildcard routes unknown variants to the off-RT discard path
match payload {
    ParamPayload::LoadModel { .. } => handle_load(payload),
    ParamPayload::SetGain { .. } => handle_gain(payload),
    other => other.discard_off_rt(gc), // parks into the GC cascade; never drops on RT
}
```

## 5. Release Gates and Open Items

- [ ] `cargo +nightly semver-checks check-release --baseline-rev v4.0.0 --release-type minor`: 178 pass,
  24 fail (all intentional, §2), 58 skip (re-run on 2026-12-26 against `a57a17e`). Re-run on the final tagged commit and record the result here.
- [ ] docs.rs simulation (`RUSTDOCFLAGS="--cfg docsrs -D warnings"`, nightly `cargo doc --lib --no-deps` with the five `[package.metadata.docs.rs]` features):
  0 warnings, no macro pages at the crate root, 1445 HTML files total (225 in `testing/`, down from 1770 / 553).
- [ ] `cargo package --allow-dirty --locked`: 658 files, no `nam_perf_gate` binary and no `docs/quality-contract_*.json`.
- [ ] `utils/docsrs-check.sh` across the five `[package.metadata.docs.rs]` targets: run on 2026-12-26 against
  commit `a57a17e` — PASS on `x86_64-unknown-linux-gnu`, `aarch64-apple-darwin` and `aarch64-unknown-linux-gnu`;
  GAP `target-not-installed` on `x86_64-pc-windows-msvc` and `aarch64-pc-windows-msvc`, which still need a run with
  those nightly targets installed (see [testing.md](testing.md) §2.3).
- [ ] `cargo-semver-checks` is not wired into any automated gate; runs remain manual per release.
- [ ] Re-verify the crates.io baseline (`default_version`, yanked releases) immediately before tagging `5.0.0`.
- [ ] `A2_LEAKY_SLOPE`: reported by the lint as missing, but both `models::a2::A2_LEAKY_SLOPE` and
  `models::a2::params::A2_LEAKY_SLOPE` compile from an external crate (`RUSTFLAGS="-Ctarget-cpu=x86-64-v3"`).
  Classified as a tool false positive; no public path was lost.

## 6. Public API Design Guardrails (5.0+)

These rules are permanent for the public surface of `5.0.0` and later. They apply to
every change that adds or modifies a `pub` item, a `Result` returned from a `pub fn`,
or the crate README.

1. **No macros at the crate root.** Internal helpers and kernels must not use
   `#[macro_export]`. Use `pub(crate)` visibility (or an internal `#[macro_use]`) so
   the `docs.rs` root stays free of macro pages.
2. **Typed library errors only.** Public `Result` types must not expose `anyhow::Error`,
   `String`, or raw tuples. Use `thiserror` enums marked `#[non_exhaustive]` that
   implement `Error + Send + Sync`. `anyhow` belongs only to `[dev-dependencies]` and
   binary targets.
3. **Evolution-safe types.** Mark evolutive public structs and enums `#[non_exhaustive]`.
   For enums consumed on the real-time thread (for example `ParamPayload`), the
   `#[non_exhaustive]` marker must be paired with an off-RT discard helper
   (`discard_off_rt`), so that no drop glue runs inside the audio callback.
4. **Explicit options, not positional booleans.** Prefer named enums (`ChannelMode`,
   `PrewarmPolicy`) and fluent builders (`ModelLoader`, `CabSimPair::from_loaded_ir`)
   over positional `bool` or `Option<bool>` parameters.
5. **Clean package contents.** Internal QA binaries live exclusively under `tools/qa`
   (`publish = false`). They must not appear in `[[bin]]` or in the published `include`
   set of the `crates.io` package.
6. **Portable documentation.** `README.md` must not contain LaTeX (`$...$`); the
   `crates.io` renderer displays it as raw text, so use plain Unicode. README snippets
   stay compiled through `#[cfg(doctest)] #[doc = include_str!("../README.md")]`, and
   platform-specific blocks (Linux `>= 6.3`, Windows 11, ARM64) are preserved.
