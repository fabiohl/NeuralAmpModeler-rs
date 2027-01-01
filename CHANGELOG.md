<!--
SPDX-License-Identifier: Apache-2.0
Copyright (c) 2026 Fábio Henrique de Lima Silva (fhl.bsb@gmail.com) All rights reserved.
-->

# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

---

## [Unreleased]

### Fixed

- Hardened pipeline model-rate bounds, adaptive restore, FFT witness checks, `HugePageVec` ZST handling, SPSC reader reentrancy containment, and Linear aliasing invariants.
- Hardened kernel pointer/ISA bounds, fixed A2 dense `head1x1` layout, and tightened model prewarm/state invariants.
- Hardened loader/topology budgets, CabSim WAV/SRC/stereo handling, and non-vacuous validation tests.
- Fixed `DspBridge` reentrancy test provenance to use raw pointers under Tree Borrows.
- Added missing `NamModel` trait imports in `fuzz_nam_json`, `fuzz_namb`, and `fuzz_wav_ir`.

## [5.0.0] - 2026-12-28

This is a major release with incompatible changes to the public API. The migration table maps every `4.x → 5.0` change to its replacement; the detailed entries follow by category. The `4.1.0` development line was never published, so its additions are part of `5.0.0`. The release adds allocation-free runtime A2 weight updates, host-precomputed FiLM modulation, real-time incremental `ContainerModel` transitions, stricter `.namb` layout/CRC validation, typed errors across the public API, and pipeline/API hygiene fixes.

### Migration Guide `4.x → 5.0`

| Area                      | `4.x` (before)                                                                                                                                                                  | `5.0` (after)                                                                                                                                                                                                                         |
|:------------------------- |:------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |:------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Cargo feature             | `dual-mono` (enabled by default)                                                                                                                                                | Removed. Default is `ChannelMode::DualMono`; use `DspPipelineContext::with_channel_mode(ChannelMode::Mono)` for the lean mono path                                                                                                    |
| Model loading             | `load_and_build_model(path, sys, dual_mono: bool, options)`                                                                                                                     | `ModelLoader::from_path(..).channel_mode(ChannelMode::…).prewarm(PrewarmPolicy::…).load(&sys)`; `load_and_build_model*` remain as thin wrappers                                                                                       |
| Prewarm option            | `LoadOptions::with_prewarm(Some(false))` / `with_prewarm(None)`                                                                                                                 | `with_prewarm(PrewarmPolicy::SkipInitial)` / `with_prewarm(PrewarmPolicy::Default)`                                                                                                                                                   |
| Resampler                 | `NamResampler::new_simple*`, `new_typed`, `new_linear_typed`, `latency_samples(host_rate)`                                                                                      | `NamResampler::new(host_rate, nam_rate)` / `new_linear(..)`, both `Result<Self, NamErrorCode>`; `latency_samples()`                                                                                                                   |
| Cabinet IR                | `CabSimIr::load`, `normalize`; `CabSimLoadedIr::load_from_*` returning `io::Result<Box<Self>>`                                                                                  | `CabSimLoadedIr::load_from_path(impl AsRef<Path>, ..)` / `load_from_memory` returning `Result<Self, CabSimPairError>` with `IrLevelPolicy::PeakNormalized`                                                                            |
| Cabinet pair              | `CabSimPair { .. }` struct literal                                                                                                                                              | `CabSimPair::from_loaded_ir`, `from_samples`, `from_path`, `from_bytes` or `new` (`#[non_exhaustive]`)                                                                                                                                |
| Telemetry                 | `dsp::telemetry::AtomicHistogram`                                                                                                                                               | `LatencyHistogram` (`RtStatusFlags::latency_hist`)                                                                                                                                                                                    |
| Gain lookup               | `GainLUT`, `GAIN_*` constants                                                                                                                                                   | `math::dsp::gain_lut::db_to_linear_fast`                                                                                                                                                                                              |
| Denormal dither           | `DENORMAL_DITHER_OFFSET`                                                                                                                                                        | Removed; the pipeline relies on hardware FTZ/DAZ and never used the offset                                                                                                                                                            |
| AVX-512 VNNI/BF16         | `InstructionSet::Avx512VnniBf16`                                                                                                                                                | Removed; `TEST_ISA_OVERRIDE` value `2` is unassigned                                                                                                                                                                                  |
| BF16 / `u16` SIMD surface | `SimdMath::IS_BF16`, `dot_product_bf16*`, `dot_product_4x_interleaved*`, `gemv_overwrite_bf16*`, `f32_to_bf16`, `store_bf16`, `math::common::traits::simd`                      | Removed; use the `f32` kernels; the `WeightPrecision::BF16` reference oracle is unchanged                                                                                                                                             |
| GC item enum              | Exhaustive match on `GcItem` (4.x variants)                                                                                                                                     | Add variants `SriBankPair`, `SriModelBank`; include a wildcard arm or handle them                                                                                                                                                     |
| GC auto traits            | `GcOverflowBuffer: RefUnwindSafe`, `SpscChannels: UnwindSafe`                                                                                                                   | No longer implemented; wrap with synchronization if unwind safety is required                                                                                                                                                         |
| Model lifecycle           | `NamModel::reset`, `NamModel::set_max_buffer_size` returning `anyhow::Result<()>`                                                                                               | `Result<(), ModelError>`                                                                                                                                                                                                              |
| A2 weights                | `WaveNetA2::set_weights`, `WaveNetA2Dyn::set_weights` returning `Result<(), String>`                                                                                            | `Result<(), ModelError>`; `update_weights`, `runtime_weight_count` and FiLM APIs are unchanged                                                                                                                                        |
| Errors                    | `anyhow::Result`, `String` errors and `(usize, usize)` tuples in the public API                                                                                                 | `ModelError`, `TopologyError`, `ModelGeometryError::NotSingleChannel { .. }`, typed `testing` errors; `anyhow` is a dev-dependency only                                                                                               |
| `.namb` parsing           | `parse_namb_typed` and the `anyhow` wrapper                                                                                                                                     | `loader::namb::parse_namb(&[u8]) -> Result<NamModelData, NambError>`                                                                                                                                                                  |
| Real-time payloads        | Exhaustive `match` and literals on `ParamPayload`, `ResamplerSwapPayload`, `CabSimSwapPayload`, `SlimModelPair`, `OsEnginePair`, `RtBenchEntry`, `OutputMode`                   | Add a wildcard arm that calls `payload.discard_off_rt(gc)`; build payloads with their `::new` constructors                                                                                                                            |
| Pipeline context          | `DspPipelineContext { .. }` struct literal                                                                                                                                      | Add the `channel_mode` field, or use `DspPipelineContext::from_parts`                                                                                                                                                                 |
| `testing` module          | `testing::ChannelMode`; QA automation submodules visible in rustdoc                                                                                                             | Renamed to `#[non_exhaustive] VectorChannelMode` (resolving collision with `loader::ChannelMode`); QA submodules `fixtures`, `freshness`, `host`, `pipeline_test_util`, `qa`, `receipt`, `skip` and skip helpers are `#[doc(hidden)]` |
| Internal submodules       | `models::{a2::model::*, lstm::*, wavenet::*}`, `loader::dispatcher::*`, `math::{gemm::gemv::f16_avx2*, common::traits::*, activations::{tanh,sigmoid}::*}` exposed as `pub mod` | Implementation submodules are `pub(crate)` (`loader::dispatcher::wavenet` is `#[doc(hidden)]`); re-exported types and functions remain public on their parent modules                                                                 |
| Evolutive enums           | Exhaustive `match` on `GcItem`, `BridgeRead<R>`, `PhaseType`                                                                                                                    | Marked `#[non_exhaustive]`; add a wildcard arm (`GcItem` variants must always be dropped off-RT)                                                                                                                                      |
| `dispatch_simd!` Mode 3   | Callable without an `unsafe` context                                                                                                                                            | Wrap each call site in `unsafe { .. }` with a `// SAFETY:` justification                                                                                                                                                              |
| SIMD kernel macros        | 22 `#[macro_export]` kernel macros and `dispatch_simd!`                                                                                                                         | Not exported (`pub(crate)`); use the public APIs                                                                                                                                                                                      |
| Pipeline test helpers     | `dsp::pipeline::test_util`                                                                                                                                                      | `testing::pipeline_test_util` (feature `testing`)                                                                                                                                                                                     |
| QA binary                 | `cargo install NeuralAmpModeler-rs --bin nam_perf_gate`                                                                                                                         | Not published; the binary lives in `tools/qa`                                                                                                                                                                                         |

### Removed

- **Unused BF16 / `u16` interleaved dot-product public surface (breaking):** Removed `SimdMath::IS_BF16`, `SimdMath::dot_product_4x_interleaved`, `SimdMath::dot_product_4x_interleaved_dual_frame`, the orphaned `math::common::traits::simd` module, and their unused `u16` interleaved kernels and benchmarks. The `WeightPrecision::BF16` reference oracle and all `f32` AVX2/NEON/AVX-512 kernels are unchanged.
- **`#[macro_export]` on SIMD kernel macros and `dispatch_simd!` (breaking):** The 22 internal kernel macros and `dispatch_simd!` are no longer exported; they are `pub(crate)`. Downstream code must use the public model, DSP and loader APIs instead.
- **Internal items removed from the public surface (breaking):** `common::atomics`, `models::a2::{conv1d_ch, conv1d_ch3, conv1d_ch8, conv1d_fallback, grouped_conv1d, weights_layout}`, `math::common::avx2_impl` and `math::gemm::{dot_8x, dot_16x}` are `pub(crate)`. `loader::transpose`, `math::common::scalar_ref`, `math::common::huge_alloc` and the `math::gemm` kernels used only by `tests/` and `benches/` are `#[doc(hidden)]` and are not part of the supported API. `dsp::pipeline::test_util` moved to `testing::pipeline_test_util` (feature `testing`).
- **`nam_perf_gate` removed from the published package (breaking for `cargo install`):** The QA binary moved to the `tools/qa` workspace member (`publish = false`). `cargo install NeuralAmpModeler-rs --bin nam_perf_gate` no longer exists. The package `include` list now ships `docs/*.md` only; `docs/quality-contract_*.json` is not packaged.
- **Deprecated `NamResampler` constructors (breaking):** Removed `new`, `new_linear`, `new_typed`, `new_linear_typed`, `new_simple`, and `new_linear_simple`. Migrate to `NamResampler::new(host_rate, nam_rate)` and `NamResampler::new_linear(host_rate, nam_rate)`, both returning `Result<Self, NamErrorCode>`. The unused chunk-size argument was removed; `latency_samples()` no longer takes a host-rate argument.
- **`GainLUT` lookup table (breaking):** Removed `GainLUT`, `GAIN_LUT_SIZE`, `GAIN_MIN_DB`, `GAIN_MAX_DB`, `GAIN_DB_RANGE`, `GAIN_DB_STEP`, `INV_GAIN_DB_STEP`, and their tests. Use `math::dsp::gain_lut::db_to_linear_fast`, which is unchanged.
- **`Avx512VnniBf16` ISA (breaking):** Removed `InstructionSet::Avx512VnniBf16`, `Avx512VnniBf16Math`, and the VNNI/BF16 kernels. Production inference is `f32`; `TEST_ISA_OVERRIDE` value `2` is now unassigned.
- **`DENORMAL_DITHER_OFFSET` (breaking):** Removed the constant and its re-exports from `dsp::pipeline`. The pipeline never injected or subtracted it.
- **`CabSimIr` loader (breaking):** Removed `CabSimIr`, its prelude export, and its `load`/`load_from_memory`/`resample`/`normalize` methods. Use `CabSimLoadedIr::load_from_path` / `load_from_memory` with `IrLevelPolicy::PeakNormalized` for the former peak normalization.
- **`AtomicHistogram` (breaking):** Removed `dsp::telemetry::AtomicHistogram`. `RtStatusFlags::latency_hist` is now a `LatencyHistogram` (2176 bytes, `align(128)`), giving a single bounded-error (≤ 12.5 %) histogram for telemetry and verification.
- **`dual-mono` Cargo feature (breaking):** Removed the `dual-mono` feature; the default feature set is now empty. Channel topology is selected at runtime: `ChannelMode::DualMono` (default in `DspPipelineContext::from_parts`) keeps the stereo-detection input stage and independent L/R replicas, and `DspPipelineContext::with_channel_mode(ChannelMode::Mono)` selects the lean single-inference path (L copied to R). Hosts that disabled the feature with `default-features = false` should set `ChannelMode::Mono` on the pipeline context; hosts that kept the default need no change. `DspPipelineContext` gained the public `channel_mode` field, so struct-literal construction must add it (or use `from_parts`).

### Added

- **Typed loader causes (`LoadFailure`):** Added `ModelLoader::load_detailed`, which takes bytes or a path and returns `LoadFailure`. Its `error()`, `code()` and `Display` match `ModelLoader::load` exactly, so the legacy `LoadError` contract (variants, `Display`, `code()`) is unchanged. `LoadFailure::cause()` exposes the `JsonError` (for example `WeightNotFinite`, `UnsupportedTopology`, `InvalidVersionFormat`, or a `serde_json::Error` source) or the dispatcher `ModelError` that the legacy variants discarded, and returns `None` when no typed source was available. `LoadFailure` converts to and from `LoadError` and is re-exported from the prelude.
- **Finite-weight preflight for direct A2 loading:** Added `WaveNetA2::<CH>::try_set_weights_finite` (CH=3/8 and other generic instantiations) and `WaveNetA2Dyn::try_set_weights_finite`. The additive entry points scan for `NaN`/`±Inf` before any mutation, return `ModelError` with `NamErrorCode::NamJsonWeightNotFinite` naming the offending index, and leave coefficients and streaming state untouched on rejection. Legacy `set_weights` behavior is unchanged; `WaveNetA2Cascade` has no `set_weights` and its `update_weights` path already validates atomically.
- **Long QA matrix:** `long.yml` runs the long suite in parallel on five legs: `x86_64-linux`, `linux-arm64` and `macos-arm64` with the identical strict phase list, and `windows-x64` / `windows-arm64` with the reduced scope (including `preflight-render` via MSVC `cmake_compat.cmake`, without `preflight-package` or `--strict`; live hosted MSVC oracle validation pending). The AVX-512 cross-ISA gate and the fidelity dashboard remain on the x86_64 Linux reference leg.
- **Isolated polyphase (`SriModelBank`) `4x` benchmark suite:** `benches/sri_bench.rs` measures the full `4x` bank path (`RT_SRI_4x_Bank_Process`) and the `x4` phase-plane transposition kernels in isolation (`RT_SRI_4x_Kernels_Deinterleave` / `RT_SRI_4x_Kernels_Reinterleave`). The suite lives in its own binary and its own `RT_SRI_*` id namespace, deliberately outside the frozen `regression_gate` id set (`RT_BENCH_TABLE`), so the shipped contract baselines stay valid.
- **A2 runtime weight crossfade and extended updates:** Added `A2WeightCrossfadeScratch`, `WaveNetA2Dyn::prepare_weight_crossfade_scratch`, `WaveNetA2Dyn::update_weights_crossfaded`, and `A2WeightUpdateError::ScratchMismatch` for allocation-free single-block crossfaded weight updates on mono `(1→1)` dynamic models without `condition_dsp`, alongside runtime weight update support for FiLM, grouped convolution, `mixin`, `l1x1`, and `head1x1` topologies.
- **Coupled `1→2` SRI polyphase bank API:** Added `SriModelBank::is_coupled_1x2`, `SriModelBank::is_sri_supported`, `SriModelBank::out_channels`, and `SriModelBank::process_1to2` with dual half-band decimators and fail-closed channel guards.
- **Sample-rate-independent (SRI) polyphase oversampling bank:** Added `SriModelBank` (`src/dsp/oversample/sri.rs`) running `M` native model instances on deinterleaved phase planes for bit-identical `M`-dilated equivalence without the legacy rate-shift tonal change (adds `GcItem::SriBankPair` and `GcItem::SriModelBank`; exhaustive `GcItem` matches need a new arm), together with `DspPipelineContext::{with_sri_banks, sri_l, sri_r}`, `convert_os_latency_to_host`, `OversampleEngine::memory_bytes`, and intrinsic `x4` phase-plane transposition kernels.
- **Model memory and state introspection:** Added allocation-free `memory_bytes()` estimators across the public model and DSP surfaces (including `StaticModel`, `ContainerModel`, WaveNet/A2/ConvNet/Linear models and their layers, `PostStackHead`, `FiLMLayer`, `OversampleEngine`, `SriModelBank`, `MirroredBuffer`, and `AlignedVec`), plus `buffer_state_count()` on the model surfaces to size adaptive-crossfade scratch buffers. Values are lower-bound heap byte counts; allocator padding and third-party planner internals are excluded.
- **HyperWaveNet specification:** Added `docs/hyperwavenet-spec.md`.
- **Long audit receipt `fail_reason`:** Added optional `fail_reason: Option<String>` to `LongPhaseReceipt` (`serde(default, skip_serializing_if = "Option::is_none")`).
- **`ModelLoader` fluent builder:** `ModelLoader::from_path`, `from_bytes`, `from_bytes_named` with `channel_mode`, `prewarm`, `max_buffer_size`, `max_buffer_size_for(OversampleFactor, host_block)`, `load` and `load_with_system_capture`. Prefer it over the positional `load_and_build_model*` family.
- **`ChannelMode` (`Mono` / `DualMono`) and `PrewarmPolicy` (`Default` / `SkipInitial` / `Force`):** typed replacements for the `dual_mono: bool` and `prewarm: Option<bool>` arguments. Both are `#[non_exhaustive]`.
- **`LoadedModelPair` helpers:** `into_models()` (consumes the pair into `(left, Option<right>)`), `validate_host_geometry()` (1→1 or coupled 1→2, consistent across containers), `loader::validate_host_model_geometry(&StaticModel)` (single-model geometry check), and `calibration_meta()`.
- **`ModelGeometryError::UnsupportedHostLayout` & `channels()`:** new variant returned by host geometry checks and accessor returning `(in_channels, out_channels)`.
- **`CabSimPair` constructors:** `from_loaded_ir`, `from_samples`, `from_path`, `from_bytes`, and `new` for pre-built adapters. The stereo-vs-mono decision (`ir_is_mono`) is derived from the IR bits.
- **`CabSimPairError`:** typed error for `CabSimPair::from_path` / `from_bytes`.
- **Swap payload constructors:** `ResamplerSwapPayload::new`, `CabSimSwapPayload::new`, `SlimModelPair::new`, `OsEnginePair::new`.
- **`ParamPayload::discard_off_rt`:** routes heap-owned content of a payload to the off-RT GC cascade. Required for hosts that match unknown variants.
- **`NamErrorCode::user_hint`** and **`LoadError::to_diagnostic`:** actionable hints and a ready `NamDiagnostic` for load failures.
- **`impl Display for NamDate`:** formats `YYYY-MM-DD`, `YYYY-MM` or `YYYY`.
- **`RtBenchEntry::new`:** constructor that carries the report label and micro-batch flag.
- **Prelude curation:** `prelude` and the crate root now expose `ModelLoader`, `ChannelMode`, `PrewarmPolicy`, `NamErrorCode`, `CabSimPair`, `CabSimPairError`, `ModelError`, `ModelGeometryError`, `UnifiedNoiseGate`, `NoiseGateMode`, `ParamSmoother`, `StreamingResampleBuffer`, `DiagnosticBundle` and `install_panic_hook`.
- **RT panic report deferral API (`common::panic_hook`):** Added `set_current_thread_realtime`, `flush_deferred_panic_reports`, and `deferred_panic_reports_dropped`. A panic raised on a thread marked as real-time renders its report into four pre-allocated slots instead of writing files; hosts persist the slots from a non-RT thread with `flush_deferred_panic_reports`. Additive; no existing signature changes.
- **Fail-closed f64 ESR API:** Added `testing::reference_oracle::{try_compute_esr_f64, EsrError}` to reject length mismatches, empty inputs, and non-finite samples before threshold comparisons.
- **Allocation-free runtime A2 weight updates ([`docs/a2-runtime-weight-updates.md`](docs/a2-runtime-weight-updates.md)):** Added in-place `update_weights` across `WaveNetA2::<3>`, `WaveNetA2::<8>`, `WaveNetA2Dyn`, and `WaveNetA2Cascade` (plus `runtime_weight_count` and typed `#[non_exhaustive]` `A2WeightUpdateError`), validating count and finiteness atomically while preserving causal streaming state and ring cursors.
- **Host-precomputed FiLM modulation ([`docs/precomputed-film.md`](docs/precomputed-film.md)):** Added allocation-free block-rate FiLM override APIs on `FiLMLayer` (`set_precomputed_modulation`, `has_precomputed_modulation`, `use_conditioned_modulation`) and atomic model-level helpers on `WaveNetA2<CH>`, `WaveNetA2Dyn`, and `WaveNetA2Cascade` (`activation_modulation_size`, `set_activation_modulation`, `resume_activation_conditioning`, and `#[non_exhaustive]` `FiLMModulationError`).
- **Bounded SPSC parking-lot flush:** Added `common::spsc::flush_gc_parking_lot` for latch-gated, bounded flushing of parked GC items back into the SPSC channel without real-time drops.
- **GC overflow telemetry & control-thread backpressure (`common::spsc`):** Added `GcOverflowBuffer::{try_push, capacity, occupied, free_slots, is_full, overwritten_total, discarded_total}`, `check_gc_backpressure`, and `try_push_with_gc_backpressure` (reusing `NamErrorCode::GcOverflow` / `NamErrorCode::ParamChannelFull`) so off-RT callers reject swaps before saturation without dropping or allocating on the audio thread.
- **`ContainerModel` RT preparation accessors & immediate switching:** Added `preparing_index`, `requested_index`, `is_preparing`, and `set_slimmable_size_immediate` on `ContainerModel` (plus `StaticModel::set_slimmable_size_immediate`) to inspect in-flight split-prewarm/queued transitions and perform off-RT immediate submodel activation without crossfade.
- **WaveNet fast Padé `tanh` dispatch:** Added fast Padé `[5,4]` `tanh` accumulation kernels (`avx2`, `avx512`, `avx512vl`, `scalar`) with block-hoisted `ActivationPrecision` selection in WaveNet A1 layers (`Standard` exact-grade remains default).
- **`.namb` layout validation helpers & typed errors:** Added `NambHeader::try_get_layout`, `layout_name`, `v1_crc_is_missing`, and `NambError` variants `UnsupportedLayout`, `LayoutArchitectureMismatch`, and `LayoutGeometryMismatch`.
- **Signal conditioning and output protection primitives:** Documented and hardened `ParamSmoother` gain ramps, the 5 Hz `f64` `DcBlocker`, stereo-aware `IrLevelPolicy` (`LoudnessNormalized`, `RmsNormalized`, `PeakNormalized`, `Preserved`, `LegacyNamPlugin`) and the `OutputLimiter` (`Off`, `Clamp`, `SoftClip`, `TruePeak`) as the shared contract for every host (see [`docs/gain-staging.md`](docs/gain-staging.md) and [`docs/output-protection.md`](docs/output-protection.md)).

### Changed

- **Verification & auditing hardening and refreshed quality contract / NAMCore benchmark (`d4373c7`):** Added `rustc` drift diagnostics in outcome rendering, MSVC compiler-flag handling in `utils/ensure_namcore_render.sh`, sequential multi-seed Miri verification in `utils/dynamic-audit.sh`, expanded structured DSP fuzzer seeds (`fuzz/corpus/fuzz_dsp_process_structured/`), and refreshed `docs/quality-contract_x86_zen3_laptop.json` (`rustc 1.101.0`, `30` performance targets, `35` fidelity targets including `slim-a2-example` `esr_f64 = 7.18e-14`, `rt_p99_9_under_contention_us = 147 µs`). Head-to-head benchmarking against pinned C++ `NAMCore v0.6.2` (`c52bc01c510f`, `-march=x86-64-v3 -ffp-contract=fast`, LTO, `NAM_ENABLE_A2_FAST=ON`) recorded Rust faster on **23/23 matched targets** (**2.45× geometric-mean speedup**, up to **4.62×** on `RT_A2_FiLM_Full_CH8`; C++ faster: none).

- **A2 stage-major FiLM block driver on x86-64 (`RT_A2_Max_CH4`):** FiLM-bearing non-`conv_ch` A2 layers now run through `layer_forward_dyn_staged` (`src/models/a2/model/dynamic/process.rs`): each stage (conv, conv_post, pre/post mixin, activation pre/post, head1x1, layer1x1) runs over the whole block and each FiLM slot is applied once per block through `film_block_apply`. The per-frame stage math is shared with `process_frame_dyn` via the helpers in `process_frame.rs` (`mixin_accumulate_row`, `mixin_store_row`, `activation_row`, `head1x1_row`, `l1x1_row`, `head_accumulate_row`, `add_row`). Block scratch is allocated off-RT in the loader (`allocate_block_scratch`) and re-checked per block, with per-frame fallback when it does not fit. `FiLMLayer` AVX2 kernels gain masked tails for `ch % 8 != 0`, a single-tap row path (`cond_per_group == 1`), and masked short-tap dots. `RT_A2_Max_CH4` 157.2 µs → 72.7 µs on a Ryzen 7 5700U host; the refreshed quality contract records 72.45 µs with an isolated core.

- **WaveNet A1 per-layer scratch hoisting + CH=6 interleave-8:** `scratch_mixin`/`scratch_conv` moved from each `WaveNetLayer` to the owning `WaveNetLayerArray` (`src/models/wavenet/{layer,layer_array,common}.rs` and the `*_dyn` twins), passed through `WavenetProcessContext` as `&mut [f32]`. This shrinks per-layer state from ~120 KiB to ~12 KiB in the standard WaveNet so the hot scratch stays resident in the 32 KiB L1D. `select_interleave_width` (`src/loader/dispatcher/wavenet/layout.rs`) now maps `out_ch == 6` to the 8-wide interleaved conv (mirroring the existing `out_ch == 12` case), with zero padding in the two extra lanes and no OOB in `Conv1d`/`store_8_accums`. Numerics are unchanged (bit-exact against the golden vectors and the `f64` oracle).

- **A2 CH=8 FiLM block batching (`RT_A2_FiLM_Full_CH8`):** the active-FiLM arm of `layer_forward_ch8_block` (`src/models/a2/conv1d_ch8/simd.rs`) no longer applies `conv_post_film`, `input_mixin_post_film`, `activation_post_film` and `layer1x1_post_film` frame by frame. Each slot now runs one batched pass over the block via `FiLMLayer::process_block_avx2` / `process_block_neon` (per-frame fallback on other ISAs): `conv_post`/`activation_post` modulate `z_buf` in place, while `mixin_post`/`l1x1_post` build a contiguous `[nf][ch]` scratch, batch-modulate, then fold into the accumulator. The math and accumulation order per frame are unchanged, so every golden vector stays bit-exact. Measured on an isolated core (8) with the `performance` governor: `RT_A2_FiLM_Full_CH8` 188.5 µs → 31.4 µs (−83%); the refreshed quality contract records 30.81 µs. The no-FiLM twin (`layer_forward_ch8_block_no_film`) and every other SKU are untouched.

- **A2 block-conv `conv_post_film` batching (`RT_A2_Max_CH4` and other `cond_size > 1` gated non-`conv_ch` layers):** `layer_forward_dyn_block_conv` (`src/models/a2/model/dynamic/process.rs`) now applies the first FiLM stage (`conv_post_film`) over the whole block via `process_block_avx2` / `process_block_neon` before the per-frame tail, which skips that slot through a new runtime `skip_conv_post` flag on `process_frame_dyn`. Bit-exact against the per-frame loop; `RT_A2_Max_CH4` 162 µs → 158 µs (the remaining cost is spread across the other seven per-frame FiLM slots and the tiny `ch == 4` mixin, still pending a dedicated kernel).

- **Live C++ parity ESR tolerance on aarch64:** the WaveNet HF ESR cap in `tests/parity/cpp_parity.rs` gets a documented 2× factor on `aarch64` only (measured 1.0476e-10 on `ubuntu-26.04-arm` and 1.0453e-10 on `macos-arm64` against the 1.0e-10 cap calibrated on x86_64); x86_64 thresholds are unchanged.

- **`x4` phase-plane kernels use a full 4x4 SIMD transpose:** `deinterleave_x4` (`src/dsp/oversample/kernels.rs`) replaces the broadcast-plus-scalar-store scheme (four `_mm256_shuffle_ps` and eight scalar writes per 8 samples) with a 4×4 transpose that consumes 16 interleaved samples per iteration and writes each phase plane with contiguous 128-bit stores. `reinterleave_x4` is no longer a scalar loop relying on auto-vectorization: it is the explicit inverse transpose. The transposition is a pure permutation, so the output stays **bit-identical** to the scalar reference for every length, including the scalar tails. Measured on an isolated core of the reference host: deinterleave 151.9 ns → 100.3 ns (−34.0%), reinterleave 119.9 ns → 95.3 ns (−20.6%), full `4x` bank block (64 samples) 196.5 µs → 191.3 µs (−2.7%). The `Off` path and the legacy rate-shifting path are untouched: the legacy `OversampleEngine` does not use the phase-plane kernels, so the frozen regression-gate contract baselines are unaffected.

- **NEON shim completeness:** the aarch64 shim (`src/arch/aarch64/float.rs`) exposes `_mm_unpacklo_ps`, `_mm_unpackhi_ps` and `_mm_movelh_ps` so the `x4` transpose compiles unchanged on `aarch64` (NEON), with per-lane operation order identical to the AVX2 path.

- **`GcOverflowBuffer` strict-provenance storage:** the GC overflow tier no longer packs a heap pointer plus a `type_id` into a 56-bit `AtomicU64`. Each slot is now a typed `OverflowSlot { state: AtomicU64, payload: UnsafeCell<MaybeUninit<GcItem>> }` synchronized by `EMPTY -> WRITING -> READY -> DRAINING -> EMPTY` `AcqRel` transitions, so the boxed `GcItem` is moved, never reconstructed from an integer address. This restores full pointer provenance (zero warnings under `-Zmiri-strict-provenance`) and stays correct on platforms whose heap addresses may exceed 56 bits (ARM64 top-byte-ignore, 57-bit x86-64 layouts). `push`/`try_push` keep the shared `&self` signature, but the interior-mutable slots drop the auto-trait impls `GcOverflowBuffer: RefUnwindSafe` and `SpscChannels: UnwindSafe` (breaking; see migration table), and rely on the per-slot `AcqRel` state machine for cross-thread safety; `gc_cascade` and `GcSink::overflow` likewise take `&GcOverflowBuffer`, so a drainer can share the buffer with the RT push through `Arc` or `std::thread::scope`. A new `Drop` releases any still-parked items off-RT, and the old in-crate `into_packed`/`from_packed`/`raw_addr`/56-bit setup probe are removed (internal-only, no public API change).

- **`set_daz_ftz` read-only fast path:** both the `x86_64` (`ldmxcsr`) and `aarch64` (`msr fpcr`) paths now skip the control-register *write* when DAZ/FTZ (FZ) is already set, keeping the call idempotent while avoiding a redundant serializing state change on per-callback call sites. The `aarch64` `msr fpcr` is no longer marked `nomem`, so the optimizer cannot reorder floating-point work across the flush-enable.

- **`LatencyHistogram::record` pre-check:** the exact min/max updates guard each `fetch_max`/`fetch_min` RMW with a `Relaxed` load, so a sample inside the running range costs two loads instead of two cache-line-serializing RMWs; correctness under out-of-order records and concurrent `reset()` is preserved.

- **`LoadOptions::prewarm` (breaking):** type changed from `Option<bool>` to `PrewarmPolicy`. `with_prewarm(Some(false))` becomes `with_prewarm(PrewarmPolicy::SkipInitial)`; `None` becomes `PrewarmPolicy::Default`.

- **`LoadedModelPair` no longer builds a redundant right replica for coupled stereo models:** `model_r` is `None` when `model_l` already emits two outputs, even with `dual_mono` requested.

- **`#[non_exhaustive]` (breaking):** applied to `ParamPayload`, `ResamplerSwapPayload`, `CabSimSwapPayload`, `SlimModelPair`, `OsEnginePair`, `CabSimPair`, `RtBenchEntry`, `OutputMode`, `GatingMode`, `ActivationType`, `GcItem`, `BridgeRead`, `PhaseType`, and `VectorChannelMode`. Downstream struct literals and exhaustive matches must migrate to the constructors and to wildcard arms (`ParamPayload` arms route to `discard_off_rt`; `GcItem` variants must always be dropped off-RT).

- **`testing` and internal submodule curation (breaking):** `testing::vector_protocol::ChannelMode` was renamed to `VectorChannelMode` to avoid colliding with `loader::ChannelMode` under glob imports. Internal QA submodules (`fixtures`, `freshness`, `host`, `pipeline_test_util`, `qa`, `receipt`, `skip`) and skip re-exports (`report_skip`, `require_or_skip_cpp_oracle`) are now `#[doc(hidden)]` while `testing` itself stays visible for integrator utilities. Implementation submodules under `models::a2::model::{dynamic, static}`, `models::lstm`, `models::wavenet`, `loader::dispatcher`, `math::gemm::gemv::f16_avx2*`, `math::common::traits::{gemm, reduce}`, and `math::activations::{tanh, sigmoid}` are now `pub(crate)` (`loader::dispatcher::wavenet` is `#[doc(hidden)]` for internal test builders); all re-exported public types and functions remain accessible from their parent modules.

- **`CabSimLoadedIr::load_from_path` / `load_from_memory` (breaking):** now return `Result<Self, CabSimPairError>` without a redundant outer `Box`, and `load_from_path` accepts `impl AsRef<Path>`.

- **`RtBenchEntry`:** report metadata moved from an internal lookup table into the entry; `display_label()` and `is_micro_batch()` are now plain field reads.

- **`CabSimPair` construction:** struct literals are no longer possible outside the crate; use `CabSimPair::new` or one of the `from_*` constructors.

- **`OutputMode::from_u32`:** documents the fallback of unknown indices to `Normalized`.

- **`anyhow` removed from the public API (breaking):** `anyhow` is no longer a runtime dependency; it remains a dev-dependency for examples and tests only. Every fallible public constructor and trait method now returns `Result<_, ModelError>` instead of `anyhow::Result`: `NamModel::reset`, `NamModel::set_max_buffer_size`, `StaticModel::set_slimmable_size_immediate`, `ContainerModel::new`, `WaveNetA2::{new, set_max_buffer_size, reset, set_weights}`, `WaveNetA2Dyn::{new, set_weights, set_condition_dsp, set_max_buffer_size, reset}`, `WaveNetA2Cascade::{try_new, set_max_buffer_size, reset}`, `SriModelBank::{from_config, reset}`, and the `loader::dispatcher::build_*` family. `ModelError` (`#[non_exhaustive]`) carries a `NamErrorCode` (`code()`) and a `reason()`; `From<ModelError> for LoadError` maps it to the existing loader variants.

- **`String` errors replaced (breaking):** `WaveNetA2::set_weights`, `WaveNetA2Dyn::set_weights`, `A2Conv1d::try_new` and the A2 weight-loading helpers return `ModelError`. `validate_a1_guardrail`, `validate_a2_layer_topology` and the loader topology budget helpers return `TopologyError`.

- **Tuple error replaced (breaking):** `dsp::cabsim::validate_single_channel_model` returns `Result<(), ModelGeometryError>` (`NotSingleChannel { in_channels, out_channels }`) instead of `(usize, usize)`.

- **`testing` feature errors typed (breaking):** Fallible `testing` APIs return typed errors instead of `String`: `receipt::long_audit::LongAuditVerdictError` (returned by `semantic_verdict*`, `campaign_strict_verdict*` and `strict_verdict`), `receipt::jitter_state::JitterStateReadError` (`read_jitter_state`), `qa::simd_parity::SimdParityError` (`append_simd_parity_record`, `reconcile_simd_parity_file`), `qa::coverage::ExpectedBenchIdsError` (`expected_bench_ids_for_suite`). `FromStr` for `FreshnessMode`, `LongPhaseStatus` and `LongReason` now use `ParseFreshnessModeError`, `ParseLongPhaseStatusError` and `ParseLongReasonError`. `Display` text is unchanged, so CLI and log output stay the same; code that matched on `String` errors must use `to_string()` or the typed variants.

- **`parse_namb_typed` removed (breaking):** `loader::namb::parse_namb` is the single `.namb` entry point and returns `Result<NamModelData, NambError>`; the legacy `anyhow` wrapper is gone. Downcasts such as `err.downcast_ref::<NambError>()` become direct matches on the returned error.

- **Panic in an RT-marked thread no longer chains the previous hook:** on a thread marked with `set_current_thread_realtime(true)`, the process-wide panic hook no longer calls the previously installed hook; the report is deferred (or counted as dropped) and the host retrieves it via `flush_deferred_panic_reports()`. Off-RT behavior is unchanged.

- **`nam_perf_gate receipt summary` exits `1` when overall is `FAIL`:** previously it exited `0` regardless of the overall verdict; `0` is now returned only for `PASS`.

- **`nam_perf_gate run --check` takes no path (migration):** the `--check` flag of the Criterion gate is boolean. Previously `--check <contract>` silently ignored the path; now a path is rejected with exit `2`. Validate the quality contract with `utils/quality-dashboard.sh --check <contract>`, unchanged.

- **`rt-jitter` outcome is typed:** `tests-long.sh` reads the per-run state written by the jitter test (`nam_long_receipt jitter-state`) instead of grepping human output; a missing or foreign-run state is never a measurement.

- **`dispatch_simd!` Mode 3 requires an explicit `unsafe` context (breaking for direct macro callers):** static `SimdMath` kernels are `unsafe fn`, and the macro no longer hides that call behind an internal `unsafe` block. Invocations such as `dispatch_simd!(kernel(args))` must sit inside an `unsafe` block that covers the arguments, with a `// SAFETY:` justification. Migration: wrap each call site in `unsafe { ... }`. Modes 1 and 2 are unchanged. Under `feature = "avx512"` the backend selection in all three modes is a conditional instead of an exhaustive `match` over the `#[non_exhaustive]` `InstructionSet`, so the macro compiles from downstream crates.

- **Generic f64 Linear oracle is mono-only:** `oracle_domain` and `try_oracle_forward` now reject multichannel Linear geometry with `OracleError::UnsupportedTopology`; use `oracle_linear_multichannel` for 1→N, N→1, and N→N models.

- **`LoadError::InvalidTopology` `Display` renders the documented code:** the message now embeds `NamErrorCode`'s documented `Display` (e.g. `[E1309 SEQUENTIAL_SAMPLE_RATE_MISMATCH] …`) instead of the `Debug` variant name.

- **Release-state-neutral pre-release wording:** the README and `src/lib.rs` notes no longer assert that a specific version is unpublished (they now direct readers to crates.io for the installed release); `docs/testing.md` points at `docs/semver-evolution.md` for the SemVer baseline audit. `utils/consumer-smoke.sh` now additionally compiles the exact `no_run` snippets from the packaged `README.md` and `src/lib.rs` against the extracted `.crate` (default with and without default features).

- **Zero-allocation RT `ContainerModel::set_slimmable_size`:** Real-time calls (`rt_status = Some(...)`) now perform incremental split-prewarm (`Preparing -> Crossfading`) with per-sample linear crossfade ramps and replacement queuing instead of synchronous child `reset()`, leaving `RT_STATUS_SLIMMABLE_RESET_FAILED` reserved; off-RT calls (`rt_status = None`) retain synchronous reset semantics.

- **Fail-closed `.namb` parsing & encoding:** `parse_namb` validates CRC32 before parsing JSON metadata and rejects unknown or architecture/geometry-incompatible `WeightsLayout` headers; `encode_namb` rejects unsupported versions, non-`Original` v1 layouts, v1 `crc32 == 0` sentinel collisions, and non-`Original` re-transpositions, and enforces little-endian targets at compile time.

- **A2 dynamic prewarm geometry bound:** `WaveNetA2Dyn::new` explicitly rejects geometries with `input_channels > 512` or `head_size > 512` (the fixed real-time prewarm scratch bound) instead of skipping stabilization.

- **`testing` feature isolation:** `panic_hook::crash_directory()` no longer redirects production crash directories when `feature = "testing"` is enabled (redirection is scoped to `#[cfg(test)]`).

- **Bounded split-prewarm defaults:** `NamModel::prewarm_step` default fallback now behaves all-or-nothing when the caller's budget is smaller than `prewarm_samples()`, and `ContainerModel::prewarm_step` enforces an aggregate per-callback budget across incomplete submodels.

- Updated dev-dependency `anyhow` minimum version to `1.0.105` and refreshed patch dependency resolutions in `Cargo.lock`.

- **Resampler `min_output_samples` drain capacity for zero-input upsampling (`src/dsp/resampler/mod.rs`):** `NamResampler::min_output_samples` and `min_output_samples_checked` now reserve worst-case pending tail drain capacity when `input_samples == 0` under upsampling (`out_rate > in_rate`) plus `+1` rounding headroom for non-unit ratios (`input_samples > 0 || out_rate > in_rate`), ensuring callers that size drain buffers with `min_output_samples(0, ...)` exhaust fractional phase tails instead of leaving samples behind; the legacy `zero input -> 0 output` upsampling assertion in `src/dsp/resampler_test.rs` was removed accordingly.

- **Host-qualified quality contract path (`docs/quality-contract_x86_zen3_laptop.json`):** Renamed `docs/quality-contract.json` to `docs/quality-contract_x86_zen3_laptop.json` and updated the default contract path in `nam_quality`, `tests-long.sh`, and CI workflows to identify the calibrated Ryzen 7 5700U baseline explicitly.

### Fixed

- **Loom phase abort (`test_rt_status_production_relaxed_fails`):** the Relaxed negative control aborted with a non-unwinding panic under loom (`generator` 0.8.17): the `RtStatusFlags` 128-byte padding isolates the Relaxed flag word from the modeled `UnsafeCell`, so loom raised its causality panic while the scheduler state was still live and unwinding through it aborted the process. The test is now `test_rt_status_production_release_requirement_certified`, a positive check that the real `set_flag_release`/`check_flag_acquire` pair publishes a loom `UnsafeCell` payload; the relaxed-ordering hazard stays covered by the pure-loom `test_handshake_relaxed_fails`. Loom suite is 7/7 green on `generator` 0.8.17.
- **Miri alias UB in the overflow concurrent test:** `test_gc_concurrent_push_drain` (`common::spsc`) and `test_overflow_concurrent_push_drain` (`perf_soak`) aliased `&mut`/`&` to a `Box::into_raw`-pinned buffer via `spawn_unchecked`. Both now borrow the buffer through `&GcOverflowBuffer` inside `std::thread::scope` (0 UB under `-Zmiri-strict-provenance`); a new `test_overflow_concurrent_push_drain_small` runs under Miri via `utils/miri-audit.sh` (later consolidated into `utils/dynamic-audit.sh --only miri`).
- **`tests-long.sh` loom phase:** `--cfg loom` applies to every target, so `loom_tests` no longer compiles zero tests outside x86_64.
- **Windows QA binaries:** `utils/_lib.sh` normalizes cargo's JSON executable paths (escaped backslashes and `cygpath`), so `ensure_qa_bin` resolves `.exe` artifacts under Git Bash.
- **Freshness preflight on Windows:** `nam_freshness` receives a native `--root` path.
- **Third-party mirrors on Windows:** `utils/setup-third-party.sh` clones with `core.autocrlf=false`, so the pinned C++ mirrors keep byte-exact `.nam` fixtures and the catalog SHA-256 verification passes.
- **Lanczos probe on aarch64:** `utils/ensure_lanczos_probe.sh` compiles with `-fsigned-char`, because `char` is unsigned on Linux aarch64 and the vendored WDL headers static-assert a signed `char`.
- **C++ parity gates without oracle (non-strict):** `require_completed` and the live v1 tests accept the typed `render_tool_unavailable` skip in non-strict runs (Windows reduced scope) and keep failing closed under `--strict`.
- **Loom phase compile for `--cfg loom`:** `tests/loom_tests.rs` and the loom arm of `src/dsp/pipeline/bridge_test.rs` now route `AtomicU32` through `common::atomics`, so phase 7 compiles (and passes) instead of failing to build under the loom alias.
- **Panic hook performs no file I/O on marked RT threads:** the process-wide hook used to create, write, sync, and rename the crash report on the panicking thread, including the audio thread. On a thread marked by `set_current_thread_realtime` the report is now deferred to a pre-allocated slot (no allocation, no filesystem access); when all slots are occupied the report is counted by `deferred_panic_reports_dropped`. Non-RT threads keep the synchronous path. Crash files that share a second and component get a numeric suffix instead of overwriting each other. On non-RT threads the previous hook in the chain is still called as before; on threads marked as real-time it is not invoked.
- **CabSim IR path opens are non-blocking and file-type checked:** `CabSimIr` / `CabSimLoadedIr` loaders reject FIFOs, sockets, and directories (including symlinks that resolve to them) before blocking on `open`, recheck the opened descriptor, and accept regular files and symlinks to regular files. A FIFO without a writer now returns an error instead of stalling the caller. Device nodes are not covered by a verified cross-platform guarantee.
- **CabSim IR resampling bounds its allocations:** output lengths are computed with checked integer arithmetic, zero sample rates are rejected without arithmetic on them, output growth uses fallible reservation (`io::ErrorKind::OutOfMemory`), stereo output lengths are validated before the first channel is resampled, and leading null samples are dropped in place instead of by reallocation. No new IR length or aggregate-size limit is introduced; the existing 192 000-frame input bound is unchanged.
- **Mono output-stage mirroring:** `apply_output_stage_inner` and `apply_output_stage_sanitized` now mirror the final processed/sanitized left channel into the right channel at the end of the output stage rather than mid-pipeline.
- **Preserved A2 JSON metadata on `.namb` round-trip:** Implemented custom `Serialize` on `NamLayerConfig` preserving raw JSON keys (`layer_raw`) overlaid by typed fields so A2 topology keys survive `.namb` re-encoding.
- **Interleaved-4 WaveNet head transposition:** Aligned `transpose_wavenet_interleaved4` with the decoder (`head_size` default `1`, Conv1D transposition for `head_kernel_size > 1` or `head_dilation > 1`, and explicit rejection of A2 topologies).
- **Prewarm & container reset accounting:** `SequentialModel::prewarm_step` debits only actually processed frames bounded by `stage_frames` and avoids fictitious convergence at zero capacity; `ContainerModel::reset` cancels in-flight transitions before clearing inactive submodels.
- **Unified loader error code diagnostics:** Aligned the logged `NamErrorCode` with `LoadError::code()` in `parse_model_bytes` while preserving v4.0.0 `LoadError` variants and `Display` output.
- **Sample-rate resolution failures keep their typed code:** Rate-resolution failures in `.nam` loading (e.g. a `SlimmableContainer` or `Sequential` without a root rate whose subtrees declare conflicting rates) now surface as `LoadError::InvalidTopology { code: SequentialSampleRateMismatch, .. }` (`E1309`) instead of collapsing into `ModelBuildFailed` (`E1303`). The logged and returned codes match; consumers matching on `LoadError` variants for this path should match on `InvalidTopology`/`code()` rather than `ModelBuildFailed`.
- **Adaptive crossfade callback stack usage:** Moved WaveNet double-pass crossfade snapshot scratch arrays from the audio callback stack into `AdaptiveCompute`.
- **IR alignment & `group_delay` unit contract (`src/dsp/cabsim/ir_resample.rs`):** `resample_ir_aligned` (used by `CabSimLoadedIr`) now trims only effectively null leading samples (`|x| <= 1e-9 * max_abs`, capped at the unit-impulse probe peak) instead of trimming by `max(probe_peak, input_group_delay.round())`, preserving the causal onset and peak of minimum-phase resampled IRs (e.g., `96 → 48 kHz` and `48 → 96 kHz`) while keeping `input_rate / output_rate` physical gain scaling. Clarified `PolyphaseBank::group_delay`, `ResamplerCore::group_delay`, and `NamResampler::input_group_delay` docs as input-rate (`from_rate`) samples.
- **Non-overwriting `GcOverflowBuffer` slot allocation (`src/common/spsc/gc.rs`):** `GcOverflowBuffer` now probes for free slots with `compare_exchange` (`AcqRel`/`Acquire`) instead of unconditionally overwriting occupied slots, keeping parked pointers intact under saturation.

---

---

## [4.0.0] - 2026-11-23

This major release directly supersedes `2.0.0` (`3.0.0` was previously published and yanked on crates.io and was never tagged from this series). It resolves `MirroredBuffer<T>` physical-aliasing soundness, eliminates audio-thread `drop_glue`, enforces fail-closed contracts across `A2Layer`, `.nam` JSON loading, WAV/CabSim RIFF validation, and `StreamingResampleBuffer`, adds Experimental Verifiable Windows 11 (`x86_64` and `aarch64`) support, introduces reference-compatible input calibration (`OutputMode`) and `MusicalNoiseGate`, expands WaveNet A1/A2 parity, and refreshes verified latency baselines. Read **Breaking Changes and Migration** before upgrading from `2.0.0`.

### Highlights [4.0.0]

- **`MirroredBuffer<T>` soundness and fail-closed `A2Layer`:** Removed `DerefMut` from `MirroredBuffer<T>` in favor of safe bounded mutable windows (`window_mut`, `try_window_mut`, `write_slice_at`, `IndexMut<usize>`), and hardened `A2Layer::process_single_frame` alongside the new fallible `A2Layer::try_process_single_frame` (`A2LayerError`).
- **Experimental Verifiable Windows 11 support (`x86_64` and `aarch64`):** Added native Win32 placeholder virtual-memory mirroring, VEH-protected ARM64 timer probing with `std::time::Instant` fallback, portable path redaction, `tools/preflight`, and native CI parity achieving `0 ULP` bitwise identity across Linux, macOS, and Windows.
- **Input calibration & musical noise gate:** Added reference-compatible `OutputMode` dBu calibration (`src/dsp/calibration.rs`) and the branchless, zero-`libm` quadratic downward expander `MusicalNoiseGate` (`src/dsp/musical_gate.rs`), re-exported through `prelude`.
- **Zero-`drop_glue` real-time hardening:** Eliminated RT-thread `drop_glue` via `park_without_drop` in the SPSC GC cascade and swap drain, `Arc::ptr_eq` no-op `inject_rt_status_rt`, allocation-free scalar WaveNet adaptive targeting, and bounded SPSC swap coalescing.
- **Expanded WaveNet A1/A2 parity & faster baselines:** Added canonical multi-stage `PostStackHead`, per-layer `kernel_sizes` in WaveNet A1, `LinearModel` prewarm parity with NAMCore PR #352, stricter `.nam`/WAV validation, and refreshed SLA baselines (`WaveNet Standard` `41.26 µs`, `WaveNet Feather` `14.63 µs`, `LSTM 1×16` `6.44 µs`).

### Breaking Changes and Migration [4.0.0]

- **`MirroredBuffer<T>` `DerefMut` removed (`src/dsp/mirror_buf.rs`):** Removed `impl DerefMut for MirroredBuffer<T>`, which previously exposed a `2N` mutable slice and allowed safe code (e.g. `split_at_mut(size())`) to create aliasing `&mut [T]` references backed by the same physical memory. `Deref<Target = [T]>` (`2N` shared reads) is preserved; migrate mutable callers to `IndexMut<usize>`, `window_mut(offset, len)`, `try_window_mut(offset, len)` (enforcing `len <= size()`), `write_slice_at`, `fill`, or allocation-free `copy_within`.
- **`A2Layer::process_single_frame` preconditions (`src/models/a2/layer.rs`):** Invalid inputs — including active `head1x1` projections (`HeadProjectionActive`), grouped input mixins (`mixin_groups != 1`), grouped `layer1x1` residuals (`l1x1_groups != 1`), mixin or residual widths differing from output channels, buffer/weight/bias/grouped-layout bounds violations, integer overflows, and dilations exceeding `isize::MAX` (for every kernel size) — now trigger `debug_assert!` in debug builds and avoid buffer mutation in release builds. Valid inputs produce bit-for-bit identical outputs. Migrate to `A2Layer::try_process_single_frame` (`A2LayerError`, `#[non_exhaustive]`) for typed precondition errors.
- **WaveNet post-stack head and A1 geometry structs:**
  - `PostStackHead` (`src/models/wavenet/post_stack_head.rs`) replaced public `conv`, `activation`, and `state` fields and `process_block_internal` with canonical multi-stage `stages` (`Vec<HeadStage>`) and `canonical` (`bool`) fields.
  - `HeadConfig` (`src/loader/nam_json/model.rs`) added `kernel_sizes`, and `FreeWavenetGeometry` (`src/loader/nam_json/topology/wavenet/mod.rs`) added `layer_kernel_sizes` to represent per-layer kernel sizes in WaveNet A1 geometry.
- **Stricter `.nam` JSON loader and WAV/CabSim RIFF validation:**
  - `metadata.training` shares a single `1,048,576`-unit cost budget across the tree with a container nesting limit of 16 (depth 17 is rejected); `num_layers` and layer activation arrays are validated before replication (`num_layers > 64`, PReLU vectors `> 512` slopes, and aggregate PReLU cost `> 64 × 512` are rejected; `0` remains accepted); WaveNet gating, PReLU, FiLM, and `condition_dsp` channel parsing fail closed on mismatched geometries.
  - Converged WAV and CabSim RIFF parsing (`src/loader/wav.rs`, `src/dsp/cabsim/ir_parse.rs`) rejects `riff_size < 4` or exceeding the buffer as well as chunks crossing the container end, while ignoring trailing bytes after the container end and tolerating odd-sized terminal `data` chunks only when their payload ends exactly at the container end. `WAVE_FORMAT_EXTENSIBLE` (`0xFFFE`) enforces `fmt_size >= 40`, `cbSize >= 22`, exact `EXTENSIBLE_GUID_TAIL`, `valid_bits == bits_per_sample`, `block_align`, and `byte_rate`.
- **Internal allocator metadata (`src/math/common/huge_alloc.rs`):** Marked `AllocInfo` and `deallocate_huge` as `#[doc(hidden)]` (paired exclusively with `pub(crate) allocate_huge_pages`).

### Added [4.0.0]

- **Experimental Verifiable Windows 11 support (`x86_64-pc-windows-msvc` and `aarch64-pc-windows-msvc`):**
  - Win32 `MirroredBuffer<T>` backend (`src/dsp/mirror_buf/windows.rs`) using `VirtualAlloc2` + `MapViewOfFile3` placeholders, 6-stage `S0`–`S5` transactional rollback, immediate `CloseHandle`, and dual `UnmapViewOfFile` on `Drop`, preserving `size_of::<MirroredBuffer<T>>() == 16`.
  - ARM64 timer probe (`src/common/tsc.rs`) protected by a Vectored Exception Handler (`AddVectoredExceptionHandler`) with automatic fallback to `std::time::Instant`.
  - Portable PII, Windows drive-path, and UNC path redaction (`src/common/diagnostics/format.rs`, `src/common/panic_hook.rs`, `src/loader/loaded_model_pair.rs`).
  - Workspace `tools/preflight` (`nam-preflight`) diagnostic binary, `.gitattributes` (`eol=lf`), and native CI jobs (`windows-2025`, `windows-11-arm`) integrated into `cross-platform-parity` (`0 ULP` bitwise identity across all 7 canonical models).
- **Input calibration, musical noise gate, and CabSim helpers:**
  - `src/dsp/calibration.rs`: `OutputMode` (`Raw`, `Normalized`, `Calibrated`), `CalibrationGains`, `ModelCalibrationMeta`, `compute_calibration_gains`, and `sanitize_calibration_level_dbu`, re-exported in `prelude`.
  - `src/dsp/musical_gate.rs`: reference-compatible quadratic downward expander `MusicalNoiseGate` with off-RT `prepare` and branchless zero-`libm` hot-path `log10`/`10^x` approximations, re-exported in `prelude`.
  - `src/dsp/cabsim/mod.rs`: `validate_single_channel_model` and `compute_nam_tail_budget`.
- **Fallible A2 single-frame path (`src/models/a2/layer.rs`):** Added `A2Layer::try_process_single_frame` and `#[non_exhaustive]` `A2LayerError`, verifying the requested instruction set against the host before kernel dispatch.
- **Real-time zero-drop & pipeline telemetry APIs:**
  - `StaticModel::inject_rt_status_rt` and `WaveNetA2::inject_rt_status_rt` with `Arc::ptr_eq` no-op semantics to prevent `Arc::drop_slow` on the audio thread (`src/models/static_model.rs`, `src/models/a2/model/static/mod.rs`).
  - Allocation-free scalar WaveNet adaptive channel targeting (`wavenet_mono_rt`, `wavenet_rt_target_ch`, `clear_wavenet_registration_rt` in `src/dsp/adaptive.rs`).
  - `DspBridge` raw-pointer atomic readers (`written_gen_raw`, `consumed_gen_raw`, `drain_dropped_frames_raw` in `src/dsp/pipeline/bridge.rs`) and `write_bridge_stamped` (`src/dsp/pipeline/stages/bridge.rs`) for capture-timestamped output.
- **WaveNet A1 & Linear parity:** Canonical multi-stage `PostStackHead` (`src/models/wavenet/post_stack_head.rs`), per-layer `kernel_sizes` (`src/loader/nam_json/topology/wavenet/mod.rs`), and `LinearModel` prewarm sample parity matching NAMCore PR #352.
- **Expanded `NamErrorCode` catalog (`src/common/diagnostics/error_codes.rs`):** Added `E2004` (`OsScratchCapacity`), `E2111`–`E2115` (PM-QoS and sink probes), `E2120` (`PageSizeQueryFailed`), `E2130`–`E2131` (quiescence barriers), `E2303` (`RtGetSchedFailed`), `E2305`–`E2308` (`NonFiniteInputContained`, `CpuOutOfBounds`, `RateMismatch`, `RtSchedFailed`), and `E3104`–`E3105` (`SlimmableSliceFailed`, `SlimmableResetFailed`).
- **Examples, docs, and QA tooling:** Added `examples/streaming_partial.rs`, a seam doc-test on `MirroredBuffer<T>::try_window_mut`, `rust-toolchain.toml` pinning the stable channel, and fail-closed `tools/qa` tools (`nam_simd_parity` for AVX2 ↔ AVX-512 JSONL reconciliation, `nam_skips` for JSONL skip enforcement, and third-party mirror & contract verification commands).

### Changed [4.0.0]

- **Real-time SPSC hardening (`src/common/spsc/`):** Added `park_without_drop` (`gc.rs`, `swap.rs`) so parking payloads in empty slots emits no `drop_glue` for overwritten `None` values on the audio thread, and bounded swap coalescing (`swap.rs`) so a stale head no longer suppresses a valid deferred candidate.
- **`StreamingResampleBuffer` backpressure, FIFO ordering, and typed errors (`src/dsp/resampling/streaming_adapter.rs`):** Bounded `drain_model_to_out` to `out_fifo.free() + discard_remaining` with `unpop` preservation and zero-progress termination; resumed draining during `pull_output`; restricted `process` bypass fast-path to empty FIFOs; signaled `StreamingResult::underflow` immediately when `produced < drained` without fabricating output samples; documented underflow and consumption contracts; and switched construction to `NamResampler::new_simple_typed` / `new_linear_simple_typed` so invalid rates return `NamErrorCode::ResamplerBuildFailed` (`E2200`) instead of `OutOfMemory`.
- **Cross-platform `tsc`, `huge_alloc`, `mirror_buf`, and diagnostics cleanup:**
  - Removed unreachable `QueryPerformanceCounter` dead code and `"Win32_System_Performance"` from `Cargo.toml` in Windows ARM64 `read_counter()` (`src/common/tsc.rs`).
  - Moved POSIX `memfd_create`/`shm_open` backing helpers from `huge_alloc.rs` to `src/dsp/mirror_buf/posix.rs`, restricted Linux `mmap` huge-page paths to `target_os = "linux"`, routed macOS allocations through the global allocator, and documented the Linux ≥ 6.3 (`MFD_NOEXEC_SEAL`) requirement (#6).
  - Parameterized `baseline_isa_label()` for `x86_64` vs `aarch64`, added `uname`/`RtlGetVersion` kernel version detection in `src/common/diagnostics/system_info.rs`, scoped `emit_irq_advisory` to Linux, and implemented `sysctlbyname` CPU/OS reporting on macOS in `tools/preflight`.
- **Refreshed Quality Contract baselines (`docs/quality-contract.json`):** Updated verified latency envelopes (`WaveNet Standard` `41.26 µs`, `WaveNet Lite` `51.86 µs`, `WaveNet Feather` `14.63 µs`, `WaveNet Nano` `11.97 µs`, `WaveNet A2 Full` `18.68 µs`, `WaveNet A2 Lite` `13.76 µs`, `LSTM 1×16` `6.44 µs`, `LSTM 2×8` `6.91 µs`, `ConvNet` `9.30 µs`, `Full Pipeline Base` `41.81 µs`, `Full Pipeline HQ 4× OS` `170.23 µs`).
- **Examples, modularization, and `docs.rs` checks:** Propagated errors with `?` preserving `NamErrorCode` in `examples/cabsim.rs` and `examples/offline_render.rs`; modularized `src/bin/nam_perf_gate/` and `src/testing/catalog/`; refined `doc(cfg)` on `rt_hardening`; extended `package.metadata.docs.rs` and `utils/docsrs-check.sh` across all 5 targets; and updated `utils/consumer-smoke.sh` to validate extracted `.crate` tarballs.

### Fixed [4.0.0]

- **AVX-512 `CH=8` `film.active_mask() == 0` fast-path (`src/models/a2/conv1d_ch8/simd.rs`):** Removed the premature early return that skipped the dilated convolution loop, restoring `x86_64-linux` vs `x86_64-avx512` parity on `wavenet_a2_full` (`SNR = 129.14 dB`, `ESR = 1.22e-13`).
- **`testing::wav::write_wav_f32` (`src/testing/wav.rs`):** Fixed the emitted RIFF container size (`36 + data`) to match canonical WAV headers.
- **`--all-targets --all-features` on `aarch64`:** Gated AVX-512 tests and benches on `cfg(nam_avx512)` emitted by `build.rs` instead of the raw `avx512` feature, and removed the obsolete `compile_error!` on non-`x86_64` targets.
- **Cross-platform test isolation and temp paths:** Replaced hardcoded `/tmp/*.wav` paths in loader/CabSim tests with `std::env::temp_dir()` and RAII cleanup guards, isolated global `panic_hook` suppression tests from parallel library panics, and fixed `LogBuffer` snapshot timing in `streaming_adapter_test`.
- **QA tooling, scripts, and CI provenance:** Fixed `nam_quality dashboard --save` to refresh contract provenance, fidelity, performance, and `worst_esr_parity` atomically and fail closed if `regression_gate` did not pass (unless `--fidelity-only`); captured real compiler provenance in parity vectors; stubbed IDE-only `source_group` when configuring NAMCore with CMake 4.5+; and hardened `utils/` QA scripts (`-h`/invalid usage emit one `RESULT:` without overwriting previous carriers, heap audit runs with `--no-fail-fast`, capability `GAP` requires explicit authorization, `lib_quiet=1` isolates child logs from `summary.txt`, and `tests-quick.sh` enforces `assert_ran_tests 2000`).

---

## [2.0.0] - 2026-11-03

The engine now runs natively on **`aarch64`**, both Apple Silicon macOS and Linux. Its NEON backend matches the x86_64 path numerically. This release also makes several public entry points fail closed and trims the published package down to production binaries. Read **Breaking Changes** before you upgrade from 1.x.

### Highlights [2.0.0]

- **Native aarch64 and Apple Silicon:** A NEON implementation of the AVX2/FMA/F16C intrinsic surface (`src/arch/aarch64/`) keeps the same per-lane operation order and single-rounding FMA as x86_64. The result is identical SNR against C++ NAMCore across the golden catalog.
- **Compile-time SIMD baselines:** The crate requires `x86-64-v3` on x86_64 and NEON on aarch64, and checks both with `compile_error!`. There is no runtime dispatch and no scalar fallback.
- **Fail-closed public contracts:** Invalid topologies, out-of-range channel counts, corrupt snapshots and invalidated public state are rejected up front or rendered as silence. They no longer reach the unchecked kernels.
- **macOS real-time hardening:** The opt-in `rt-hardening` feature now covers macOS: interactive QoS, Mach time-constraint policy, per-buffer memory locking and Audio Workgroups.
- **Faster small-block kernels:** Maskless GEMV tails, tap-major depthwise convolutions and frame-pair tiling reduce overhead at low buffer sizes.

### Breaking Changes and Migration [2.0.0]

- **x86_64 build flags:** As in 1.x, the crate does not compile without the `x86-64-v3` baseline. When the flag is missing, `build.rs` now prints the exact `.cargo/config.toml` snippet you need. Scope it to `cfg(target_arch = "x86_64")` so aarch64 builds of the same project are unaffected.
- **`E5001` retired:** The loader no longer checks the CPU at runtime, so `NamErrorCode::UnsupportedCpuArchitecture` (`E5001`) is never emitted. The variant and number stay reserved. Remove any handling that depends on it.
- **`LinearModel::new_with_topology`:** Weight and bias counts that cannot satisfy the declared receptive field or bias geometry now return `Err`. Previously, missing biases were broadcast from the first value or defaulted to `0.0`.
- **`NamModel::process_multichannel` / `process_multichannel_in_place`:** When a declared channel count exceeds the planar adapter's 1024-channel staging capacity, these calls return `NamErrorCode::HostFormatContractViolation` (`E2304`) before any audio plane is touched. Check the channel count first, or call `process_raw` for wider layouts.
- **`restore_buffer_starts`:** Restores are now all-or-nothing. A snapshot containing any invalid start leaves the model unchanged instead of partially rewinding it.
- **Invalidated public state:** If public fields are mutated into an inconsistent state, `process` and `prewarm` produce silence (or do nothing) instead of computing from corrupt data. After any manual reconfiguration, call `validate_state()` on the WaveNet and Linear models, or `is_sound()` on layer arrays and multichannel linear models.
- **`testing::reference_oracle::oracle_forward`:** Topologies outside `oracle_domain` now panic with a descriptive `OracleError` instead of returning a zero vector. Use `try_oracle_forward` when the topology is discovered at runtime.
- **Installed binaries:** The package now installs only `simd_probe` and `nam_perf_gate`. Note that `nam_perf_gate` requires `--features testing`. Maintainer tools such as `gen_stress`, `wav_to_golden`, `nam_quality` and the receipt generators moved to the unpublished `tools/qa` workspace member, along with the maintainer-only QA helpers that used to live under the `testing` feature.

### Added [2.0.0]

- `aarch64` platform layer: `FPCR.FZ` denormal control, a generic-timer cycle clock (`CNTVCT_EL0`, calibrated from `CNTFRQ_EL0`), page-size-aware delay rings, and mirrored buffers backed by unlinked POSIX shared memory on macOS.
- `rt_hardening` on macOS: `set_user_interactive_qos`, `promote_time_constraint`, `compute_thread_timing`, `mlock_region`, `join_audio_workgroup` (RAII `AudioWorkgroupJoin`) and `set_ftz_daz`.
- `NamResampler::min_output_samples_checked` and `max_input_samples_checked` return `None` for a zero sample rate instead of panicking.
- `NeonMath` type alias on aarch64.
- `testing::vector_protocol`: a versioned, endian-explicit, bit-exact parity-vector format for comparing outputs across platforms.
- docs.rs builds for `x86_64-unknown-linux-gnu`, `aarch64-apple-darwin` and `aarch64-unknown-linux-gnu`.

### Changed [2.0.0]

- **SIMD kernels:** GEMV partial output-channel tails accumulate four 128-bit lanes without masked operations. Single-output paths use two 4-frame tiles per 8-frame block to avoid transpose spills. WaveNet A2 grouped and depthwise convolutions repack weights tap-major (SoA) to remove gathers. The 4×4, 8×8 and 12×12 residual kernels use frame-pair tiling.
- **Noise gate:** `DynamicHysteresis::update` derives ramp slopes from `GateParams::fade_frames` on every block and clamps its counters, so changing parameters mid-fade can no longer push gain above unity.
- **Denormals:** FTZ/DAZ requirements for audio threads are now specified and covered by doctests. Scalar tails flush subnormals explicitly.
- **`avx512`:** The feature is restricted to x86_64 at compile time.

### Fixed [2.0.0]

- **WAV IR decoding:** Sample buffers are reserved fallibly and bounds-checked. Oversized inputs return `WavError::TooLong` instead of aborting.
- **`CabSimAdapter`:** The output queue is primed, so latency stays constant across host block sizes.
- **IR resampling:** Resample chunks are capped to the input buffer while downsampling, which prevents overruns.
- **FFT:** Bit-reversal reordering no longer creates aliased mutable references.

## [1.0.1] - 2026-10-19

Patch release, fully backward-compatible: public types, functions and `NamErrorCode` values are unchanged.

### Changed [1.0.1]

- Internal modularization of the multichannel linear models, the WaveNet topology loader and the testing receipt module, with identical re-exports.
- `libc` raised to `0.2.191`.
- New technical write-ups: [libm symbol-interposition postmortem](docs/postmortem-libm-symbol-interposition.md) and [RT structural scheduler](docs/rt-structural-scheduler.md).

### Fixed [1.0.1]

- Quality-dashboard verdicts: test counts are taken from libtest summaries, provenance failures are reported apart from fidelity failures, and hung phases are killed with their whole process group.
- The real-time heap audit now covers every A2 dynamic topology.

---

## [1.0.0] - 2026-10-15

- Initial stable release of **NeuralAmpModeler-rs**:
  - High-performance, real-time safe neural inference engine written in pure Rust.
  - Support for WaveNet (A1/A2, Standard, Lite, Feather, Nano, FiLM, Slimmable), LSTM (1x16, 2x8, multi-layer), ConvNet, Linear FIR/FFT, Container, and Sequential models.
  - Mandatory `x86-64-v3` vectorization baseline (AVX2, FMA, BMI2) with experimental opt-in AVX-512 backend.
  - Real-time safety guarantees: zero heap allocations, zero mutexes, and zero blocking syscalls on the audio path.
  - Dual-oracle numerical parity validated against C++ NAMCore and double-precision f64 reference.
  - UPOLS partitioned cabinet impulse response convolution driver (`CabSimAdapter`).
  - Polyphase anti-aliasing oversampling engine (`OversampleEngine`) and multi-rate sinc resampler (`NamResampler`).
  - 3-tier lock-free SPSC parameter and model hot-swap mechanism with off-RT garbage collection cascade.
  - Diagnostic error reporting catalogue (`NamErrorCode` E1xxx–E5xxx).

[5.0.0]: https://github.com/fabiohl/NeuralAmpModeler-rs/compare/v4.0.0...v5.0.0

[4.0.0]: https://github.com/fabiohl/NeuralAmpModeler-rs/compare/v2.0.0...v4.0.0

[2.0.0]: https://github.com/fabiohl/NeuralAmpModeler-rs/compare/v1.0.1...v2.0.0

[1.0.1]: https://github.com/fabiohl/NeuralAmpModeler-rs/compare/v1.0.0...v1.0.1

[1.0.0]: https://github.com/fabiohl/NeuralAmpModeler-rs/releases/tag/v1.0.0
