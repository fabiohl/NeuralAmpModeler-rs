<!--
SPDX-License-Identifier: Apache-2.0
Copyright (c) 2026 Fábio Henrique de Lima Silva (fhl.bsb@gmail.com) All rights reserved.
-->

# NeuralAmpModeler-rs

![License](https://img.shields.io/badge/License-Apache--2.0-blue.svg) ![Rust](https://img.shields.io/badge/Rust-orange.svg) ![Platform](https://img.shields.io/badge/x86__64%20%7C%20aarch64-lightgrey.svg) [![Crates.io](https://img.shields.io/crates/v/NeuralAmpModeler-rs.svg)](https://crates.io/crates/NeuralAmpModeler-rs) [![docs.rs](https://docs.rs/NeuralAmpModeler-rs/badge.svg)](https://docs.rs/NeuralAmpModeler-rs) ![RT-Safe](https://img.shields.io/badge/RT--Safe-Zero--Alloc-brightgreen.svg) ![SIMD](https://img.shields.io/badge/SIMD-AVX2%20x86--64--v3%20%7C%20NEON-blueviolet.svg) ![Models](https://img.shields.io/badge/Models-WaveNet%20A1%20A2%20%7C%20LSTM%20%7C%20ConvNet-success.svg) ![MSRV](https://img.shields.io/badge/MSRV-1.99.0-informational?logo=rust)

**NeuralAmpModeler-rs** is a very high-performance, low-latency neural inference DSP engine for real-time audio, written in pure Rust. It is a production-grade library for loading, building, and executing [Neural Amp Modeler (NAM)](https://www.neuralampmodeler.com/) models — WaveNet (A1/A2), LSTM, ConvNet, and Linear FIR/FFT — alongside speaker cabinet impulse response (.wav) convolution, multi-rate sinc resampling, and polyphase anti-aliasing oversampling.

Built to embed in audio plugins, standalone real-time hosts, offline renderers and embedded audio pipelines, its **real-time audio processing paths** guarantee **zero heap allocations**, **zero mutex locks**, and **zero blocking system calls**; model loading, building, hot-swap preparation, and resource disposal run **off the real-time thread**.

Built from the ground up, it leverages modern Rust to deliver clean, idiomatic, and relentlessly optimized code. It achieves verified parity with the reference C++ NAMCore across the topologies listed in [`docs/cpp_parity_map.md`](https://github.com/fabiohl/NeuralAmpModeler-rs/blob/main/docs/cpp_parity_map.md) (with its verified parity and policy ledger in §7), unlocking capabilities well beyond standard `.nam` A1 and A2 models.

The crate is host-agnostic, standalone, and general-purpose: its public API does not depend on any plugin wrapper or audio server, so downstream applications can drop the engine into any audio processing graph.

> **What's new in recent releases**
>
> * **5.0 — "Clean Sweep" (2.45× vs. C++ NAMCore, Live A2 Control & Clean SemVer API):**
>   * *Performance:* Stage-major FiLM block batching cut `A2-FiLM Full CH=8` from `186.82 → 30.81 µs` (−83.5%) and `A2-Max CH=4` from `149.48 → 72.45 µs` (−51.5%) on Ryzen 7 5700U (and `141.78 → 24.19 µs` on Xeon `c8i`), delivering a **2.45× geometric-mean speedup across 23/23 matched C++ `NAMCore v0.6.2` targets**.
>   * *New DSP & RT capabilities:* Allocation-free runtime A2 weight updates (`update_weights`, `update_weights_crossfaded`, `runtime_weight_count`), host-precomputed block-rate FiLM modulation (`FiLMLayer::set_precomputed_modulation`, `WaveNetA2*::set_activation_modulation`), Sample-Rate-Independent (SRI) polyphase oversampling (`SriModelBank`), incremental RT `ContainerModel` split-prewarm transitions, `memory_bytes()`/`buffer_state_count()` introspection, strict-provenance `GcOverflowBuffer`, RT-deferred panic reports, and fail-closed `.namb` CRC/layout validation.
>   * *Breaking API cleanup:* Fluent `ModelLoader` with typed `ChannelMode` and `PrewarmPolicy` (replacing the `dual-mono` feature), `CabSimPair` constructors, typed `ModelError`/`LoadFailure` across the public API (no `anyhow` or `String` errors), `#[non_exhaustive]` payloads with `ParamPayload::discard_off_rt`, and internal kernel macros/QA binaries moved out of the public surface. See the [CHANGELOG](https://github.com/fabiohl/NeuralAmpModeler-rs/blob/main/CHANGELOG.md) for the complete `4.x → 5.0` migration table.
> * **4.0 — Windows 11, Zero-`drop_glue` RT & Soundness:** Experimental Verifiable **Windows 11** (`x86_64` & `aarch64`) support with **`0 ULP` bitwise parity** across Linux, macOS, and Windows; `MirroredBuffer<T>` aliasing soundness (removed `DerefMut`); zero RT-thread `drop_glue`; fallible `A2Layer::try_process_single_frame`; `OutputMode` dBu calibration; branchless zero-`libm` `MusicalNoiseGate`; and canonical WaveNet A1 multi-stage `PostStackHead` & per-layer `kernel_sizes`.
> * **2.0 — Native Apple Silicon & aarch64 Linux:** NEON backend matching `x86_64` SNR across the golden catalog, compile-time mandatory SIMD baselines, macOS `rt-hardening`, and fail-closed public APIs.

---

## ⚡ Key Architectural Highlights

* **Pure Rust & Strict Zero-Allocation Real-Time Safety:** Engineered for deterministic audio callbacks under sub-millisecond deadlines (**147 µs p99.9** latency under contention vs. `1,330 µs` RT deadline — ~9× headroom). Guarantees zero heap allocations or frees, zero RT-thread `drop_glue` via allocation-free SPSC parking, zero locks, zero blocking syscalls, and RT-deferred panic reports — audited with `CountingAllocator`, Loom model checking, and strict-provenance Miri checks on the lock-free `GcOverflowBuffer`. Parameter changes and model hot-swaps communicate via lock-free SPSC channels backed by a 3-tier garbage-collection cascade (*SPSC queue → 16-slot parking lot → strict-provenance overflow ring*) that frees resources off the RT thread without glitches or xruns.
* **2.45× Faster Than C++ NAMCore — Zero-Vtable SIMD & Virtual-Memory Mirroring:** Wins **23/23 matched topologies** against pinned C++ `NAMCore v0.6.2` (**2.45× geomean**, up to **4.62×** on `A2-FiLM Full CH=8` and **4.25×** on `A2 Dynamic Blended CH=3`). Enforces mandatory SIMD baselines per architecture: `x86-64-v3` (AVX2/FMA/BMI2) on `x86_64` and native NEON on `aarch64` (macOS Apple Silicon and Linux). Static `dispatch_simd!` monomorphization eliminates vtables and indirect calls; pre-transposed tap-major/gate-major layouts, stage-major FiLM block batching, hoisted L1D-resident scratch buffers, and virtual-memory `MirroredBuffer<T>` (Linux `memfd` + 2 MB HugeTLB, macOS `shm`, Windows 11 `VirtualAlloc2`) eliminate ring-wrap branches and cache misses. An opt-in experimental AVX-512 backend is retained on `x86_64` for research via `--features avx512`.
* **Dual-Oracle Numerical Parity (Speed With Zero Compromise):** Formally validated against two co-equal reference oracles: canonical C++ NAMCore (behavioral interoperability) and double-precision `f64` reference (mathematical ideality). `docs/quality-contract_x86_zen3_laptop.json` pins 35 fidelity baselines (**23/35** also `f64`-oracle anchored, including `slim-a2-example`), with SNR ranging from **110.0 dB** (`BossLSTM-2×8`) to **150.3 dB** (`ConvNet ReLU`, ESR `9.33 × 10⁻¹⁶`) and worst parity ESR `9.995 × 10⁻¹²`. WaveNet Standard reaches ESR `2.31 × 10⁻¹⁴` (`136.4 dB` SNR, `MR-STFT 6.5 × 10⁻⁶`). Unquantized `f32` and exact-grade `Standard` activations deliver **+89.5 dB** average SNR gain over Padé in LSTM models — plus **0 ULP bitwise identity** intra-ISA (`x86_64`↔`x86_64`, `aarch64`↔`aarch64`) and calibrated cross-ISA tolerances (`ESR ≤ 1e-6`, `SNR ≥ 100 dB`).
* **Const-Generic Optimization & Capabilities Beyond Standard `.nam`:** Provides 24 distinct model variants (16 static const-generic profiles + 8 dynamic, composite, and linear profiles) so LLVM aggressively unrolls canonical channel counts (CH = 16, 12, 8, 4, 3), while non-standard topologies fall back cleanly to zero-alloc dynamic engines (`WaveNetModelDyn`, `LstmModelDyn`, `WaveNetA2Dyn`). Goes beyond static model playback with **allocation-free runtime A2 weight updates** (`update_weights`, `update_weights_crossfaded`), **host-precomputed block-rate FiLM modulation**, **Sample-Rate-Independent (SRI) polyphase oversampling** (`SriModelBank`), and coupled multichannel **`PlanarRoute`** (up to 16×16).
* **Complete Native DSP Stack (Zero External Audio Crates):** Includes a native Minimum-Phase Polyphase FIR Sinc Resampler (256 phases × 64 taps, Kaiser β = 12, design target > 105 dB stopband above the transition band, zero pre-ringing, **0.65–1.29 µs** — **2–4× faster** than the upstream C++ plugin's Lanczos container), uncapped Uniform-Partitioned Overlap-Save (UPOLS) FFT cabinet IR convolution (**1.27 µs** for 2048-tap IRs), multi-stage Half-Band & SRI anti-aliasing oversampling (`2×`/`4×`, > 100 dB stopband), reference-compatible Input Calibration (`OutputMode`), a branchless zero-`libm` `MusicalNoiseGate`, a 5 Hz `f64` DC blocker, and a `TruePeak` output limiter. A **complete stereo Dual-Mono WaveNet Standard + Stereo 2048-tap CabSim pipeline runs in 89.31 µs** — faster than C++ NAMCore runs a single mono WaveNet Standard (`102.06 µs`).
* **Adaptive Compute FSM & Pre-Transposed `.namb` v2 Container:** Dynamic CPU load-monitoring state machine with hysteresis that degrades model complexity under load (Full → Reduced → Minimal) using 32 ms click-free linear crossfades and RT incremental split-prewarm container transitions. The binary `.namb` v2 container (Gate-Major LSTM, Interleaved-4 WaveNet) cuts model load/hot-swap time from `~50 ms` to **`< 1 ms`** with fail-closed IEEE 802.3 CRC32 and layout validation.
* **Denormal & Subnormal Armor:** Read-only fast-path hardware FTZ/DAZ (`MXCSR` on `x86_64`, `FPCR.FZ` on `aarch64`) is reasserted on every processing block without unnecessary serializing register writes, preventing 10–100× CPU microcode penalties during digital silence while injecting zero DC dither offset.

---

## 🥊 Feature Showcase

| Feature / Attribute              | Technical Implementation                                                                                                                                          | Benefit & Impact                                                                                                                                                                                                                                                                                           |
|:-------------------------------- |:----------------------------------------------------------------------------------------------------------------------------------------------------------------- |:---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Inference Topologies**         | WaveNet (A1/A2), LSTM (1- & 2-layer, multi-I/O), ConvNet, Linear FIR/FFT, Sequential                                                                              | Broad NAM ecosystem coverage with native Rust execution speed (unsupported topologies rejected fail-closed; see `docs/cpp_parity_map.md` §7)                                                                                                                                                               |
| **RT Safety Determinism**        | Zero heap allocation, zero RT `drop_glue`, zero mutex locks, 3-tier lock-free GC cascade, RT-deferred panic reports                                               | Guaranteed stability without xruns (**147 µs p99.9** under contention vs. `1,330 µs` deadline — ~9× headroom)                                                                                                                                                                                              |
| **Speed vs. C++ NAMCore**        | Head-to-head vs. pinned `NAMCore v0.6.2` (`-march=x86-64-v3 -ffp-contract=fast`, LTO, `NAM_ENABLE_A2_FAST=ON`)                                                    | **Faster on 23/23 matched targets** (**2.45× geomean**, up to **4.62×**; C++ faster on none)                                                                                                                                                                                                               |
| **SIMD Acceleration**            | Mandatory baseline (`x86-64-v3` on `x86_64`, NEON on `aarch64`); static `dispatch_simd!` dispatch; stage-major FiLM batching                                      | WaveNet Standard ≈ **41.57 µs** / A2-FiLM Full ≈ **30.81 µs** / LSTM 1×16 ≈ **6.52 µs** (Ryzen 7 5700U); 33.67 / 24.19 / 6.08 µs (Xeon `c8i` AVX2); 66.58 / 41.82 / 10.07 µs (Graviton4 `c8g` NEON)                                                                                                        |
| **Virtual-Memory Delay Lines**   | `MirroredBuffer<T>` double-mapping (Linux `memfd` + 2 MB HugeTLB, macOS `shm`, Windows 11 `VirtualAlloc2`)                                                        | Eliminates circular index wrapping and branch penalties on dilated convolution lookbacks                                                                                                                                                                                                                   |
| **Const-Generic Profiles**       | 24 model variants (16 static const-generic profiles + 8 dynamic/composite/linear profiles)                                                                        | Compile-time LLVM loop unrolling and register allocation for canonical channel counts (CH = 16, 12, 8, 4, 3)                                                                                                                                                                                               |
| **Dynamic A2 & FiLM Control**    | Allocation-free `update_weights` / `update_weights_crossfaded` + host-precomputed block-rate FiLM modulation                                                      | Live parameter-network updates and block-rate conditioning without resetting causal streaming state                                                                                                                                                                                                        |
| **Numerical Parity**             | Dual-oracle validation: canonical C++ NAMCore f32 + double-precision f64                                                                                          | Near bit-exact accuracy (**110.0–150.3 dB SNR**, 23/35 `f64`-anchored) + **0 ULP** intra-ISA bitwise identity (cross-ISA gated by ESR/SNR tolerances)                                                                                                                                                                                         |
| **Native Polyphase Resampler**   | 256 phases × 64 taps Kaiser sinc resampler (minimum-phase cepstrum, 0 pre-ringing)                                                                                | **2–4× faster** than upstream C++ Lanczos container; **0.65–1.29 µs/block**, measured roundtrip ripple 0.042–0.048 dB (see [`docs/audio_fidelity_map.md`](https://github.com/fabiohl/NeuralAmpModeler-rs/blob/main/docs/audio_fidelity_map.md))                                                            |
| **Cabinet IR Convolution**       | Uniform-Partitioned Overlap-Save (UPOLS) FFT convolution engine (`.wav` IRs, no 8192-tap cap)                                                                     | Ultra-low-overhead speaker cabinet simulation (**1.27 µs** for 2048-sample IRs; complete Dual-Mono + Stereo CabSim in **89.31 µs**)                                                                                                                                                                        |
| **Oversampling & Anti-Aliasing** | Half-band polyphase FIR (`Off`, `2×`, `4×`, > 100 dB stopband) + Sample-Rate-Independent (`SriModelBank`) polyphase bank                                          | Suppresses high-frequency foldover/aliasing in high-gain models; SRI avoids rate-shift tonal drift                                                                                                                                                                                                         |
| **Calibration & Musical Gate**   | dBu input calibration (`OutputMode`: `Raw`, `Normalized`, `Calibrated`) + branchless quadratic downward expander (`MusicalNoiseGate`)                             | Reference-compatible gain staging and zero-`libm` real-time noise gating                                                                                                                                                                                                                                   |
| **Signal Conditioning & Safety** | Per-sample `ParamSmoother` gain ramps, 5 Hz `f64` DC blocker, stereo-aware IR level policies (loudness/RMS/peak), and `Off`/`Clamp`/`SoftClip`/`TruePeak` limiter | Click-free automation/model swaps and consistent protection in every host (see [`docs/gain-staging.md`](https://github.com/fabiohl/NeuralAmpModeler-rs/blob/main/docs/gain-staging.md), [`docs/output-protection.md`](https://github.com/fabiohl/NeuralAmpModeler-rs/blob/main/docs/output-protection.md)) |
| **Activation Math Modes**        | `Standard` (exact precision Taylor minimax) vs `Fast` (Padé polynomial minimax)                                                                                   | User-selectable trade-off between floating-point precision (+89.5 dB SNR) and CPU cycles                                                                                                                                                                                                                   |
| **Adaptive Compute Container**   | Multi-profile `.namb` bundle support with runtime fallback switching                                                                                              | Prevents audio dropouts by dynamically adjusting compute complexity under CPU spikes                                                                                                                                                                                                                       |
| **Binary `.namb` v2 Format**     | Pre-transposed memory layout (Gate-Major LSTM, Interleaved-4 WaveNet) with CRC32                                                                                  | Reduces model loading / hot-swap time from ~50 ms to < 1 ms                                                                                                                                                                                                                                                |
| **Denormal Armor**               | Hardware FTZ/DAZ reasserted at each audio callback (MXCSR / FPCR.FZ)                                                                                              | Prevents subnormal slow paths during silence without adding DC bias to the nonlinear model                                                                                                                                                                                                                 |
| **Comprehensive QA Suite**       | 2,773 quick / 3,122 full-audit executed unit & integration tests (soak, heap audit, Loom, proptest) + Criterion benchmarks                                        | Enterprise-grade software stability and strict regression protection                                                                                                                                                                                                                                       |

---

## 🧠 Supported Architectures

| Architecture            | Static Profiles                                           | Dynamic Fallback  | Notes                                                                                                        |
|:----------------------- |:--------------------------------------------------------- |:----------------- |:------------------------------------------------------------------------------------------------------------ |
| **WaveNet A1**          | Standard (CH=16), Lite (12), Feather (8), Nano (4)        | `WaveNetModelDyn` | Dilated causal 1D convs, gated tanh/sigmoid, canonical multi-stage `PostStackHead`, per-layer `kernel_sizes` |
| **WaveNet A2**          | Full (CH=8), Lite (CH=3), Cascade                         | `WaveNetA2Dyn`    | Headroom-optimized modern NAM architecture                                                                   |
| **LSTM**                | 10 profiles: 1-layer (hidden 3–40), 2-layer (hidden 8–24) | `LstmModelDyn`    | Pre-transposed gate-major SIMD GEMV kernels; multi-I/O support                                               |
| **ConvNet**             | Causal Conv1D + BatchNorm1D + activation                  | —                 | Fast feed-forward models; grouped conv & multi-I/O support                                                   |
| **Linear**              | Direct FIR or Partitioned FFT convolution                 | —                 | Clean tone equalization & linear filters                                                                     |
| **Sequential**          | Composite multi-stage pipeline                            | —                 | Serial composition of arbitrary supported child models                                                       |
| **Slimmable Container** | Multi-submodel bundles with runtime quality transitions   | —                 | Adaptive compute bundles with crossfading                                                                    |

---

## 🛠️ System Prerequisites & Build Requirements

| Dependency                     | Minimum Requirement                                                                                                   | Purpose                                                             |
|:------------------------------ |:--------------------------------------------------------------------------------------------------------------------- |:------------------------------------------------------------------- |
| **CPU Architecture**           | `x86_64` with AVX2/FMA (`x86-64-v3` baseline), or `aarch64` (NEON)                                                    | SIMD vectorized DSP kernels                                         |
| **Linux kernel**               | 6.3 or newer (`MFD_NOEXEC_SEAL`)                                                                                      | `memfd_create` for delay-line buffers. Kernel 6.1 returns `EINVAL`. |
| **Rust Toolchain**             | ≥ 1.99.0 (Edition 2024)                                                                                               | Public MSRV promise                                                 |
| **Linker (consumers)**         | A C/MSVC toolchain for the target (`gcc`/`clang`, or MSVC `link.exe` + Windows 11 SDK/CRT)                            | Linking the crate; no CMake needed                                  |
| **Build Tools (contributors)** | `build-essential`, `pkg-config`, `cmake`, `bash` ≥ 4 (Windows: Git for Windows `bash` ≥ 4, `LF` via `.gitattributes`) | C++ parity oracles, fixtures and the `./utils/` QA scripts          |

> **MSRV Policy:** `rust-version = "1.99.0"` in `Cargo.toml` is the guaranteed public MSRV promise. The project builds and validates on stable Rust.
>
> **Consumers and libm:** the libm symbol-interposition guard (`.cargo/hide-libm-shadow.map`) applies only to this crate's own link targets. A downstream binary is not covered and must add an equivalent linker version script if it links a same-named libm shadow. See [the postmortem](https://github.com/fabiohl/NeuralAmpModeler-rs/blob/main/docs/postmortem-libm-symbol-interposition.md).

### Supported Platforms

Ubuntu Linux `x86_64` with `x86-64-v3` is the primary reference platform. Other platforms must not weaken its correctness, real-time, numerical, compatibility, or performance contracts. Platform-specific evidence gaps require an explicit experimental designation; see the [platform priority and evidence policy](https://github.com/fabiohl/NeuralAmpModeler-rs/blob/main/docs/architecture.md#platform-priority-and-evidence-policy).

NeuralAmpModeler-rs officially supports (production):

1. **`x86_64` (Linux)** with the **`x86-64-v3`** instruction set baseline (`avx`, `avx2`, `bmi1`, `bmi2`, `f16c`, `fma`, `lzcnt`, `movbe`).
2. **`aarch64` (macOS Apple Silicon, Linux)** with native **NEON** vectorization.

NeuralAmpModeler-rs also provides **Experimental Verifiable** support for **Windows 11 on versions officially supported by Microsoft**:

1. **`x86_64-pc-windows-msvc`** with the mandatory **`x86-64-v3`** baseline (`avx`, `avx2`, `bmi1`, `bmi2`, `f16c`, `fma`, `lzcnt`, `movbe`).
2. **`aarch64-pc-windows-msvc`** (native) with mandatory **`NEON`** and Windows 11 ARM64 **ARMv8.1 LSE atomics** (`PF_ARM_V81_ATOMIC_INSTRUCTIONS_AVAILABLE`).

**Out of scope:** Windows 10 and earlier, Windows 11 versions/editions outside Microsoft's official support lifecycle (e.g. 24H2 Home/Pro ended 2026-10-14), 32-bit targets, `x86_64` CPUs without `x86-64-v3`, `arm64ec-pc-windows-msvc`, and `x86_64-apple-darwin` (Intel Macs).

On Linux, delay-line buffers are created with `memfd_create` and `MFD_NOEXEC_SEAL` in `src/dsp/mirror_buf/posix.rs`. That flag exists from kernel 6.3. Kernel 6.1 rejects it with `EINVAL`, and model load fails with `Invalid argument (os error 22)`. Debian 12 ships kernel 6.1.

`x86_64-apple-darwin` (Intel Macs) is **not supported and not validated**: macOS
support is Apple Silicon (`aarch64-apple-darwin`) only.

The crate enforces these architectural baselines at compile time:

* Unsupported architectures (targets other than `x86_64` or `aarch64`) are rejected by design via `compile_error!` — there is no scalar fallback.
* `x86_64` targets lacking any `x86-64-v3` feature fail the build with a clear, actionable message.
* `aarch64` targets lacking NEON fail the build with a compile-time assertion.
* When building documentation locally (with `.cargo/config.toml` configured for `x86-64-v3`), run `cargo doc --lib --no-deps --features testing,heap-audit,fft-radix4-planner,rt-hardening,avx512` (prefix with `DOCS_RS=1` if building on `x86_64` without `-Ctarget-cpu=x86-64-v3`).

### Installation of Build Dependencies (Contributors)

Crate consumers need only a working linker for the target; the packages below
build the C++ parity oracles and the `./utils/` QA tooling used in this
repository.

**Debian / Ubuntu / Pop!_OS (Linux):**

```bash
sudo apt update && sudo apt install -y build-essential pkg-config cmake
# Required by utils/lints.sh for the cross-target check (aarch64 on x86_64 hosts; x86_64 on aarch64 hosts):
rustup target add aarch64-unknown-linux-gnu x86_64-unknown-linux-gnu
```

**macOS (Homebrew):**

```bash
brew install cmake
```

*(Note: To execute the `./utils/` QA scripts on macOS, install bash 4+: `brew install bash`)*

**Windows 11 (MSVC / Git Bash):**

Crate consumers need only stable Rust (≥ 1.99.0) and the MSVC toolchain (`link.exe` + Windows 11 SDK/CRT; `raw-dylib` resolves `api-ms-win-core-memory-l1-1-6.dll` without manual `onecore.lib` configuration, though the MSVC linker and CRT remain required). Contributors running `./utils/*.sh` also need Git for Windows (`bash` ≥ 4) and `LF` line endings (enforced by `.gitattributes`).

### SIMD Baseline per Architecture

| Architecture | Baseline                                            | Platforms validated                                                           |
|:------------ |:--------------------------------------------------- |:----------------------------------------------------------------------------- |
| `x86_64`     | `x86-64-v3` (AVX2, FMA, F16C, BMI1/2, LZCNT, MOVBE) | Linux (Production); Windows 11 (Experimental Verifiable)                      |
| `aarch64`    | NEON (part of every aarch64 target)                 | macOS Apple Silicon, Linux (Production); Windows 11 (Experimental Verifiable) |

Build-time assertions enforce the baseline for the target architecture. The optional `avx512` feature is x86_64-only.

#### x86_64: `x86-64-v3`

Because Cargo does not automatically propagate `.cargo/config.toml` target flags (`-Ctarget-cpu=x86-64-v3`, `/OPT:REF,ICF` on MSVC, and `.cargo/hide-libm-shadow.map` on Linux ELF) to downstream `crates.io` dependencies, applications depending on `NeuralAmpModeler-rs` must instruct `rustc` to target `x86-64-v3` when building for x86_64:

**Option A — In `.cargo/config.toml` (Recommended for downstream crates):**

```toml
# Scoped to x86_64 so aarch64 builds of the same project are unaffected.
[target.'cfg(target_arch = "x86_64")']
rustflags = ["-Ctarget-cpu=x86-64-v3"]
```

**Option B — Via environment variable:**

```bash
RUSTFLAGS="-Ctarget-cpu=x86-64-v3" cargo build --release
```

#### aarch64: NEON

No flags are needed: NEON is part of every aarch64 target (`aarch64-apple-darwin` already defaults to `-Ctarget-cpu=apple-m1`). The AVX2-shaped kernels run unchanged through a NEON implementation of the AVX2/FMA/F16C intrinsic surface (`src/arch/aarch64/`): each 256-bit operation is two 128-bit NEON operations with the same per-lane order and single-rounding FMA, so results match the x86_64 path (identical SNR against the C++ reference across the golden catalog). Platform notes:

* **Denormals:** `FPCR.FZ` (with `FEAT_AFP` and `AH=1`, `FIZ` controls input flushing while `FZ` controls output flushing) replaces MXCSR DAZ/FTZ.
* **Cycle clock:** `common::tsc` reads the generic timer (`CNTVCT_EL0`), calibrated exactly from `CNTFRQ_EL0`.
* **Page size:** delay rings are rounded to the kernel page size (16 KiB on macOS; 4/16/64 KiB on aarch64 Linux depending on the kernel).
* **macOS:** the mirrored delay buffer is backed by unlinked POSIX shared memory (Linux uses `memfd`); huge pages are Linux-only, while `rt-hardening` on macOS provides interactive QoS, `THREAD_TIME_CONSTRAINT_POLICY`, per-buffer `mlock_region` and optional Audio Workgroups (see [`docs/rt-macos-adr.md`](https://github.com/fabiohl/NeuralAmpModeler-rs/blob/main/docs/rt-macos-adr.md)). The QA scripts need bash ≥ 4 (`brew install bash`), e.g. `/opt/homebrew/bin/bash utils/tests-quick.sh`.
* **Windows 11:** `MirroredBuffer` uses Win32 placeholders (`VirtualAlloc2` + `MapViewOfFile3`) rounded to the 64 KiB allocation granularity (`dwAllocationGranularity`); `common::tsc` probes `CNTFRQ_EL0`/`CNTVCT_EL0` under a Vectored Exception Handler (`VEH`) with automatic fallback to `std::time::Instant`; and `HugePageVec` routes to a 64-byte aligned heap fallback without requiring `SeLockMemoryPrivilege`.

#### Windows 11 Experimental Status, Evidence & Known Gaps

Windows 11 support is classified as **Experimental Verifiable**:

* **Proven with evidence:**
  * Cross-target and native compilation (`clippy -D warnings`) on `x86_64-pc-windows-msvc` and `aarch64-pc-windows-msvc`.
  * Win32 virtual memory mirroring (`VirtualAlloc2` + `MapViewOfFile3` + 6-stage `S0`–`S5` transactional rollback + dual `UnmapViewOfFile`).
  * Native `tests-quick.sh` suite: passes on physical Windows 11 Pro 26H2 (`Ryzen 9 3900X`) and last recorded CI runs (`2,716 passed, 0 failed` on `windows-2025`; `2,723 passed` on `windows-11-arm`, `Cobalt 100`).
  * Real-time heap audit (`rt_constraints`, `cabsim_stereo`, and `models` with `--features testing,heap-audit -- --include-ignored heap_audit`): passed with zero hot-path allocations.
  * Embedded numerical oracles (`42/42` `golden_vectors`, `25/25` `reference_oracle_f64`), **0 ULP** intra-ISA bitwise identity (`x86_64` Linux ↔ Windows x64; `aarch64` Linux ↔ macOS ↔ Windows ARM64), and calibrated cross-ISA tolerances (`ESR ≤ 1e-6`, `SNR ≥ 100 dB`, zero NaNs/subnormals) via `nam_parity_vector compare`.
* **Explicit gaps (5):**
  1. MSVC C++ `namcore_render` build support (`cmake_compat.cmake`) is wired into `long.yml` (`preflight-render`), while live MSVC C++ oracle execution on hosted Windows runners remains pending confirmation on CI dispatch (all 101 `cpp_parity.rs` tests — including the 15 in `utils/cpp-parity-quick.sh` — are `#[ignore]` outside `tests-quick.sh`, so Windows `tests-quick.sh` passes cleanly with `gaps=none`).
  2. `rt-hardening` feature excluded on Windows (no `mlock`, `SCHED_FIFO`, or MMCSS).
  3. Windows long QA is reduced and non-calibrated: `long.yml` runs `windows-2025` and `windows-11-arm` without `--strict` or `preflight-package` (`preflight-render` is enabled), and calibrated RT phases (`rt-deadline`, `rt-jitter`, `perf`) remain operator-only (`HardwareClass::Unknown`).
  4. `aarch64-pc-windows-msvc` validated on a hosted CI VM (`windows-11-arm`), without local physical ARM64 hardware.
  5. No Windows audio host/plugin integration (WASAPI/ASIO), which is out of scope for the core engine.

**Community reproduction on Windows 11 (from a repository checkout, Git Bash):**

```bash
env -u RUSTFLAGS cargo run --locked -p nam-preflight --bin nam_preflight
./utils/tests-quick.sh
cargo test --locked --test rt_constraints --test cabsim_stereo --test models --features testing,heap-audit -- --include-ignored heap_audit
cargo run --locked --release -p nam-qa --bin nam_parity_vector -- generate --model tests/fixtures/models/BossWN-standard.nam --out target/parity.bin
```

`DiagnosticBundle` and diagnostic logs automatically redact `USERPROFILE`, `LOCALAPPDATA`, `C:\...` drive paths, and UNC paths before writing or exporting reports. See [`docs/testing.md`](https://github.com/fabiohl/NeuralAmpModeler-rs/blob/main/docs/testing.md#310-windows-11-experimental-validation-explicit-gaps--community-audit-protocol) for the full audit protocol.

#### Post-Install Verification (`simd_probe`)

**The SIMD baseline is mandatory.** It is enforced at compile time (`src/lib.rs`), not by a probe you have to pass before use. On x86_64 there is no runtime rejection path: a binary built for `x86-64-v3` raises SIGILL on a host without AVX2/FMA. NEON is always present on aarch64.

`simd_probe` is a post-install diagnostic. It reports CPU feature flags, OS vector context support (`OSXSAVE`), the active SIMD backend, and runs a synthetic inference smoke test with a deterministic checksum. Run it from a repository checkout (or install the binary when consuming from `crates.io`):

```bash
# From a repository checkout:
cargo run --bin simd_probe

# Or install the published binary directly on x86_64 (omit RUSTFLAGS on aarch64):
RUSTFLAGS="-Ctarget-cpu=x86-64-v3" cargo install NeuralAmpModeler-rs --bin simd_probe
```

The output is informational only; `simd_probe` does not issue a compliance verdict.

---

## 🚀 Quick Start — Installation & Usage

### Add Dependency

> **Which version?** Check the [crates.io page](https://crates.io/crates/NeuralAmpModeler-rs) for the latest published release; the in-development version in this repository may be newer than anything on crates.io. If the version in `Cargo.toml` is not published yet, depend on this repository by path or git revision, and review the breaking changes and migration notes in [CHANGELOG.md](https://github.com/fabiohl/NeuralAmpModeler-rs/blob/main/CHANGELOG.md) before upgrading. The `4.0.0` release is the current published baseline on crates.io (`2.0.0` remains available; `3.0.0` was yanked).

Add `NeuralAmpModeler-rs` to your `Cargo.toml`:

```toml
[dependencies]
NeuralAmpModeler-rs = "5.1"
```

For test harnesses, audio generators, and perceptual fidelity measurement tools:

```toml
[dependencies]
NeuralAmpModeler-rs = { version = "5.1", features = ["testing"] }
```

> **Crate name vs. library name:** the published package is `NeuralAmpModeler-rs`, but the importable Rust library is `neural_amp_modeler_rs`. So `cargo add NeuralAmpModeler-rs`, then `use neural_amp_modeler_rs::…;` (the package name is immutable and deliberately different).

### Recommended Consumer Profile

The crate ships optimized release profiles, but Cargo does not propagate them to
dependents. To get the same code generation in a host application, use at least:

```toml
[profile.release]
lto = "thin"
codegen-units = 1
# Keep `panic = "unwind"` when the host catches panics, or `"abort"` for a
# smaller binary. Small tail/mask helpers are annotated `#[inline]` for
# cross-crate inlining; `lto = "thin"` lets the compiler act on them.
panic = "unwind"
```

`lto = "fat"` is optional for a final distribution build; it increases link
time and is not required for correctness.

### Model Files

The engine consumes `.nam` (JSON) and `.namb` (binary) model files. Community models are distributed by the official [Neural Amp Modeler](https://www.neuralampmodeler.com/) project and on TONE3000. Downstream projects adding `NeuralAmpModeler-rs = "5.1"` as a dependency call the library API directly (see the snippet below). To try the bundled in-memory example with **no external file**, run from a repository checkout (or extracted crate source):

```bash
cargo run --example synthetic_model
```

### Minimal Code Example: Load & Process Audio

```rust,no_run
use neural_amp_modeler_rs::prelude::*;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // 1. Load a .nam (JSON) or .namb (binary) model in mono
    let mut model_pair = ModelLoader::from_path("path/to/model.nam")
        .channel_mode(ChannelMode::Mono)
        .load_with_system_capture()?;

    // 2. Process an audio block on the real-time thread (zero allocations, zero locks)
    let input_buffer = [0.0_f32; 64];
    let mut output_buffer = [0.0_f32; 64];

    if let Some(model) = model_pair.left_mut() {
        model.process(&input_buffer, &mut output_buffer);
    }

    Ok(())
}
```

### HQ Offline Rendering (4× Oversampling)

For an offline rendering loop — feeding a synthetic 48 kHz test signal through 4× half-band anti-aliasing oversampling (`OversampleEngine` / `OversampleFactor::X4`), neural amp model inference, and downsampling back to 48 kHz — see [`examples/offline_render.rs`](https://github.com/fabiohl/NeuralAmpModeler-rs/blob/main/examples/offline_render.rs) (this example assumes a 48 kHz model and omits cabinet IR convolution; use [`examples/cabsim.rs`](https://github.com/fabiohl/NeuralAmpModeler-rs/blob/main/examples/cabsim.rs) for CabSim IR convolution and `StreamingResampleBuffer` / `NamResampler` when converting sample rates):

```bash
# Run from a repository checkout (or pass your own .nam/.namb file path):
cargo run --example offline_render -- tests/fixtures/models/BossWN-standard.nam
```

### Executable Examples

The crate ships runnable examples in `examples/`. If you added `NeuralAmpModeler-rs` as a dependency via `crates.io`, `cargo run --example` applies to your own crate, not dependencies — clone the repository (or run inside the unpacked crate source) to execute these examples directly:

| Example                                                                                                               | Description                                                                                           | Command (from repository checkout)                                                |
|:--------------------------------------------------------------------------------------------------------------------- |:----------------------------------------------------------------------------------------------------- |:--------------------------------------------------------------------------------- |
| [`load_model`](https://github.com/fabiohl/NeuralAmpModeler-rs/blob/main/examples/load_model.rs)                       | Off-RT model file loading (`.nam`/`.namb`) and SIMD state prewarming                                  | `cargo run --example load_model -- tests/fixtures/models/BossWN-standard.nam`     |
| [`inspect_model`](https://github.com/fabiohl/NeuralAmpModeler-rs/blob/main/examples/inspect_model.rs)                 | Inspects metadata, architecture, weights, and sample rates (Text/JSON)                                | `cargo run --example inspect_model -- tests/fixtures/models/BossWN-standard.nam`  |
| [`offline_render`](https://github.com/fabiohl/NeuralAmpModeler-rs/blob/main/examples/offline_render.rs)               | Offline 4× half-band oversampled rendering of a synthetic 48 kHz signal (no CabSim/resampling)        | `cargo run --example offline_render -- tests/fixtures/models/BossWN-standard.nam` |
| [`streaming_partial`](https://github.com/fabiohl/NeuralAmpModeler-rs/blob/main/examples/streaming_partial.rs)         | Partial-progress and zero-progress underflow handling in `StreamingResampleBuffer`                    | `cargo run --example streaming_partial`                                           |
| [`cabsim`](https://github.com/fabiohl/NeuralAmpModeler-rs/blob/main/examples/cabsim.rs)                               | Standalone cabinet impulse response (IR) convolution and IR-rate resampling                           | `cargo run --example cabsim`                                                      |
| [`diagnostics`](https://github.com/fabiohl/NeuralAmpModeler-rs/blob/main/examples/diagnostics.rs)                     | Diagnostic bundle (`DiagnosticBundle`) and log buffer (`LogBuffer`) export                            | `cargo run --example diagnostics`                                                 |
| [`math_activations`](https://github.com/fabiohl/NeuralAmpModeler-rs/blob/main/examples/math_activations.rs)           | Precision vs speed benchmarks for SIMD activations (`Standard` vs `Fast`)                             | `cargo run --example math_activations`                                            |
| [`synthetic_model`](https://github.com/fabiohl/NeuralAmpModeler-rs/blob/main/examples/synthetic_model.rs)             | In-memory `StaticModel` construction without external files                                           | `cargo run --example synthetic_model`                                             |
| [`full_chain`](https://github.com/fabiohl/NeuralAmpModeler-rs/blob/main/examples/full_chain.rs)                       | End-to-end synthetic chain: resampler, gate, amp model, cab sim, DC blocker, and limiter              | `cargo run --example full_chain`                                                  |
| [`dsp_algorithm_metrics`](https://github.com/fabiohl/NeuralAmpModeler-rs/blob/main/examples/dsp_algorithm_metrics.rs) | Computes spectral, aliasing, and perceptual metrics over synthetic DSP signals (`--features testing`) | `cargo run --example dsp_algorithm_metrics --features testing`                    |

**Running the examples from the packaged crate.** The `.crate` ships the `examples/` directory but not `tests/fixtures/` — no model files are distributed (they are community-owned assets; see the official Neural Amp Modeler site and TONE3000). After downloading or unpacking the published package, run the examples from the unpacked directory and pass your own `.nam`/`.namb`/IR paths, for example:

```bash
cd NeuralAmpModeler-rs-<version>
cargo run --example load_model -- /path/to/your/model.nam
cargo run --example cabsim -- /path/to/your/ir.wav   # omit the path to use a synthetic IR
```

`streaming_partial`, `diagnostics`, `math_activations`, `synthetic_model`, and `full_chain` need no external files. The commands in the table above reference `tests/fixtures/models/BossWN-standard.nam`, which exists only in a repository checkout — replace the path with your own model file when working from the packaged crate. Compiling an example (or this crate as a dependency) does not imply that any particular model file is present or loadable on your machine; loading always requires a model file you supply.

**Packaged benchmarks.** The `.crate` also ships `benches/` so compilation can be checked against the published manifest (`cargo check --locked --benches`). Benchmarks that read `tests/fixtures/` run only from a repository checkout because community fixtures are excluded from the package.

---

### Rustdoc Module Map

| Module                                                                                           | Purpose                                                                                             |
|:------------------------------------------------------------------------------------------------ |:--------------------------------------------------------------------------------------------------- |
| [`loader`](https://docs.rs/NeuralAmpModeler-rs/latest/neural_amp_modeler_rs/loader/)             | Model deserialization and construction (`.nam`, `.namb`)                                            |
| [`math`](https://docs.rs/NeuralAmpModeler-rs/latest/neural_amp_modeler_rs/math/)                 | SIMD math primitives, activation approximations, GEMV/FFT kernels                                   |
| [`models`](https://docs.rs/NeuralAmpModeler-rs/latest/neural_amp_modeler_rs/models/)             | Neural network architectures and `StaticModel` dispatch                                             |
| [`dsp`](https://docs.rs/NeuralAmpModeler-rs/latest/neural_amp_modeler_rs/dsp/)                   | Complete DSP engine: polyphase resampler, noise gates, calibration, oversampling, cabsim, pipelines |
| [`common`](https://docs.rs/NeuralAmpModeler-rs/latest/neural_amp_modeler_rs/common/)             | System telemetry, diagnostics, lock-free SPSC channels                                              |
| [`prelude`](https://docs.rs/NeuralAmpModeler-rs/latest/neural_amp_modeler_rs/prelude/index.html) | Convenience re-exports for the common inference and DSP pipeline                                    |
| `rt_hardening`                                                                                   | Real-time host hardening (Linux and macOS, opt-in `rt-hardening` feature)                           |
| `testing`                                                                                        | Off-RT testing utilities, perceptual metrics, and test fixtures (feature-gated)                     |

API Documentation:

* **Online:** [docs.rs/NeuralAmpModeler-rs](https://docs.rs/NeuralAmpModeler-rs)
* **Local:** `cargo doc --lib --no-deps --features testing,heap-audit,fft-radix4-planner,rt-hardening,avx512 --open` (prefix with `DOCS_RS=1` on `x86_64` without `-Ctarget-cpu=x86-64-v3`)

---

## 🚩 Feature Flags

NeuralAmpModeler-rs provides modular Cargo feature flags to tailor capabilities, diagnostic tooling, and benchmarking:

| Feature              | Default  | Description                                                                                                                                                                                                                                               | Category                    |
|:-------------------- |:-------- |:--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |:--------------------------- |
| `heap-audit`         | Disabled | Enables real-time allocation tracking via `CountingAllocator` to enforce zero-heap invariants.                                                                                                                                                            | Diagnostics                 |
| `testing`            | Disabled | Exposes off-RT test utilities, audio signal generators, synthetic fixtures, and perceptual fidelity measurement oracles.                                                                                                                                  | Tooling / QA                |
| `fft-radix4-planner` | Disabled | Exposes Radix-4 DIT FFT execution planning routines (`FftPlannerRadix4`) and benchmarks.                                                                                                                                                                  | Tooling / Benchmarks        |
| `rt-hardening`       | Disabled | Opt-in real-time host hardening (Linux: THP, `mlockall`, `SCHED_FIFO`, affinity, PM-QoS; macOS: QoS, time constraint, `mlock_region`, Audio Workgroups; DAZ/FTZ; compile-time no-op on Windows via `cfg(any(target_os = "linux", target_os = "macos"))`). | Production (Linux/macOS RT) |
| `avx512`             | Disabled | Experimental AVX-512 kernels and instruction dispatch for research and cross-ISA validation.                                                                                                                                                              | Research / Experimental     |

> **Internal features:** `pinned` and `on-demand` exist only for this repository's long-test harness and developer diagnostics. They are not public API.
>
> **Note on `avx512`:** Production builds target the `x86-64-v3` (AVX2 + FMA) baseline. Benchmarks demonstrate that AVX2 delivers lower latency and higher throughput across canonical NAM channel geometries (C ≤ 16). The opt-in `avx512` feature is maintained for research, hardware benchmarking, and architectural exploration. See [`docs/architecture.md`](https://github.com/fabiohl/NeuralAmpModeler-rs/blob/main/docs/architecture.md) and [`docs/benchmarks.md`](https://github.com/fabiohl/NeuralAmpModeler-rs/blob/main/docs/benchmarks.md).

---

## 🏆 Quality & Performance

### Numerical Parity & Quality Contract

The engine's numerical accuracy is strictly enforced through continuous baseline regression testing ([`docs/quality-contract_x86_zen3_laptop.json`](https://github.com/fabiohl/NeuralAmpModeler-rs/blob/main/docs/quality-contract_x86_zen3_laptop.json)), tracking **35 model baseline envelopes** (**23/35** also anchored against the independent double-precision `f64` mathematical oracle, including `slim-a2-example`):

* **Dual-Oracle Parity:** SNR vs. C++ `NAMCore` spans **110.0 dB to 150.3 dB** (worst ESR `9.995 × 10⁻¹²` on `bosslstm-2x8`, best `9.33 × 10⁻¹⁶` on `convnet-relu`). WaveNet Standard maintains ESR `2.31 × 10⁻¹⁴` against NAMCore and `9.05 × 10⁻¹⁵` against the `f64` oracle (`136.4 dB` SNR).
* **Cross-Platform Parity:** **`0 ULP` intra-ISA bitwise identity** (`x86_64` Linux ↔ Windows x64; `aarch64` Linux ↔ macOS ↔ Windows ARM64) and calibrated cross-ISA tolerances (`ESR ≤ 1e-6`, `SNR ≥ 100 dB`) across the 7 canonical parity vectors.
* **Perceptual Validation:** Every baseline also tracks multi-resolution STFT distance (WaveNet Standard: `MR-STFT 6.5 × 10⁻⁶`), spectral convergence, and LUFS loudness constancy. See [`docs/perceptual_validation.md`](https://github.com/fabiohl/NeuralAmpModeler-rs/blob/main/docs/perceptual_validation.md).

### Head-to-Head vs. Reference C++ NAMCore (23/23 Targets Won)

Measured via [`utils/compare_namcore_bench.py`](https://github.com/fabiohl/NeuralAmpModeler-rs/blob/main/utils/compare_namcore_bench.py) on an isolated AMD Ryzen 7 5700U (`NAM_BENCH_CORE=8`, `performance` governor) comparing Rust contract `ed9753376d76` against pinned C++ `NAMCore v0.6.2` (`c52bc01c510f`, `benchmodel_bufsize`, Release, `-march=x86-64-v3 -ffp-contract=fast`, LTO, `NAM_ENABLE_A2_FAST=ON`, `5` trials, `5 s` cooldown, C++ `CoV` `0.2%–0.9%` on all non-sub-microsecond targets):

| Contract ID                   | Block | Rust Median (µs) | C++ NAMCore (µs) | Rust Speedup |
|:----------------------------- | -----:| ----------------:| ----------------:| ------------:|
| `RT_A2_FiLM_Full_CH8`         | 64    | **30.91**        | 142.66           | **4.62×**    |
| `RT_A2_Dyn_Blended_CH3`       | 64    | **21.30**        | 90.50            | **4.25×**    |
| `RT_WaveNet_Nano_CH4`         | 64    | **12.02**        | 46.37            | **3.86×**    |
| `RT_Block32_A2_Full`          | 32    | **10.38**        | 36.79            | **3.54×**    |
| `RT_A2_Full_CH8`              | 64    | **18.94**        | 65.88            | **3.48×**    |
| `RT_Container_Slimmable_A2`   | 64    | **19.11**        | 64.88            | **3.40×**    |
| `RT_LSTM_1x16`                | 64    | **6.49**         | 21.01            | **3.24×**    |
| `RT_Block32_LSTM_1x16`        | 32    | **3.24**         | 10.51            | **3.24×**    |
| `RT_LSTM_2x24`                | 64    | **24.07**        | 67.17            | **2.79×**    |
| `RT_Block32_A2_Dyn_Gated_CH8` | 32    | **17.44**        | 47.34            | **2.71×**    |
| `RT_Block32_WaveNet_Standard` | 32    | **21.65**        | 54.04            | **2.50×**    |
| `RT_WaveNet_Std_CH16`         | 64    | **41.05**        | 102.06           | **2.49×**    |
| `RT_A2_Dyn_Gated_CH8`         | 64    | **33.07**        | 79.92            | **2.42×**    |
| `RT_A2_Lite_CH3`              | 64    | **13.66**        | 30.84            | **2.26×**    |
| `RT_Linear_Fft_RF2048`        | 64    | **4.99**         | 10.41            | **2.09×**    |
| `RT_WaveNet_Lite_CH12`        | 64    | **50.61**        | 98.96            | **1.96×**    |
| `RT_ConvNet`                  | 64    | **9.51**         | 17.09            | **1.80×**    |
| `RT_WaveNet_Std_CH16_FastAct` | 64    | **36.84**        | 52.05            | **1.41×**    |
| `RT_A2_Max_CH4`               | 64    | **72.64**        | 89.73            | **1.24×**    |

> **Summary:** **Rust faster on 23/23 matched targets (2.45× geometric-mean speedup); C++ faster on none.** Full 23-row table (including `RT_Linear_Direct_RF4`, `RT_WaveNet_ConditionDsp`, `RT_WaveNet_Dyn_Free`, and `RT_LSTM_Dyn_1x7`), `Min–Max`, `CoV %`, omitted targets, and methodology notes are in [`docs/benchmarks.md#33-rust-vs-c-namcore-comparison`](https://github.com/fabiohl/NeuralAmpModeler-rs/blob/main/docs/benchmarks.md#33-rust-vs-c-namcore-comparison). Note that C++ `benchmodel_bufsize` feeds all-zero `f64` buffers without explicit FTZ/DAZ, while Rust feeds active `440 Hz` sine `f32` audio; the standalone bare-metal contract was subsequently re-verified on `d4373c7` / `rustc 1.101.0` below with consistent timings.

#### Beyond C++ NAMCore: Engineering Comparison

| Dimension                | `NeuralAmpModeler-rs`                                                                                               | Reference C++ `NAMCore`                               |
|:------------------------ |:------------------------------------------------------------------------------------------------------------------- |:----------------------------------------------------- |
| **Inference Speed**      | **2.45× geomean faster (23/23 matched targets won, up to 4.62×)**                                                   | Baseline (`1.00×`)                                    |
| **Memory & RT Safety**   | Pure Rust, zero alloc, zero RT `drop_glue`, zero locks, Loom + Miri strict provenance + `CountingAllocator` audited | Manual C++ memory management, no built-in audit suite |
| **Model Load / Swap**    | `< 1 ms` pre-transposed `.namb` v2 (CRC32) + lock-free 3-tier GC cascade                                            | `~50 ms` JSON `.nam` parsing                          |
| **Dynamic Rig Control**  | Allocation-free runtime A2 weight updates & crossfade + host-precomputed block-rate FiLM                            | Static loaded weights                                 |
| **Integrated DSP Stack** | 2–4× faster polyphase resampler, uncapped UPOLS CabSim, SRI & half-band OS, gate, DC blocker, `TruePeak` limiter    | Inference core only (external plugin adds Lanczos/IR) |
| **Overload Protection**  | Adaptive Compute FSM (click-free 32 ms crossfades) + incremental split-prewarm container transitions                | Manual host-level fallback                            |
| **Verification Rigor**   | Dual-oracle (`NAMCore` + `f64`), `0 ULP` intra-ISA / tolerance-gated cross-ISA parity, machine-enforced quality contracts | Unit/render checks without dual-oracle SLA contract   |

### Measured CPU Headroom (Quality Contract SLA Baselines)

Execution times measured per 64-sample block at 48 kHz (`1.33 ms` real-time deadline budget; `RT_Block32_*` rows process 32-sample blocks / `666.7 µs` quantum) on an AMD Ryzen 7 5700U (`x86-64-v3` AVX2 baseline, isolated `core 8`, `performance` governor, `rustc 1.101.0`, `rt_p99_9_under_contention_us = 147 µs`):

| Component / Profile                                  | Execution Time | RT Deadline Budget Used |
|:---------------------------------------------------- |:-------------- |:----------------------- |
| **WaveNet Standard (CH=16)**                         | **41.57 µs**   | 3.12%                   |
| **WaveNet Standard (CH=16, Fast Activation)**        | **36.98 µs**   | 2.77%                   |
| **WaveNet Lite (CH=12)**                             | **51.40 µs**   | 3.86%                   |
| **WaveNet Nano (CH=4)**                              | **12.26 µs**   | 0.92%                   |
| **WaveNet A2 Full (CH=8)**                           | **19.51 µs**   | 1.46%                   |
| **WaveNet A2 Lite (CH=3)**                           | **13.76 µs**   | 1.03%                   |
| **WaveNet A2-FiLM Full (CH=8)**                      | **30.81 µs**   | 2.31%                   |
| **WaveNet A2 Max (CH=4, 8 FiLM slots)**              | **72.45 µs**   | 5.43%                   |
| **LSTM 1-Layer (Hidden=16)**                         | **6.52 µs**    | 0.49%                   |
| **LSTM 2-Layer (Hidden=24)**                         | **24.39 µs**   | 1.83%                   |
| **ConvNet**                                          | **9.25 µs**    | 0.69%                   |
| **Linear FIR (RF=4 Direct)**                         | **0.0256 µs**  | < 0.01%                 |
| **Linear Partitioned FFT (RF=2048)**                 | **5.02 µs**    | 0.38%                   |
| **Sequential Chain (Linear + WaveNet)**              | **8.16 µs**    | 0.61%                   |
| **DSP Resampler (44.1 kHz → 48 kHz)**                | **1.29 µs**    | 0.10%                   |
| **Cabinet IR Simulation (UPOLS 2048 taps)**          | **1.27 µs**    | 0.10%                   |
| **Full Pipeline Dual-Mono (L+R Model + Stereo Cab)** | **89.31 µs**   | 6.70%                   |
| **Full Pipeline HQ (Model + 4× OS)**                 | **172.30 µs**  | 12.92%                  |
| **Block-32 WaveNet Standard (CH=16)**                | **21.69 µs**   | 3.25% of 666.7 µs       |
| **Block-32 A2 Full (CH=8)**                          | **10.53 µs**   | 1.58% of 666.7 µs       |
| **Block-32 LSTM 1×16**                               | **3.31 µs**    | 0.50% of 666.7 µs       |

> Detailed benchmarking methodologies, throughput curves, and regression envelopes are documented in [`docs/benchmarks.md`](https://github.com/fabiohl/NeuralAmpModeler-rs/blob/main/docs/benchmarks.md).
>
> **Toolchain calibration note:** the SLA baseline timings above are verified against [`docs/quality-contract_x86_zen3_laptop.json`](https://github.com/fabiohl/NeuralAmpModeler-rs/blob/main/docs/quality-contract_x86_zen3_laptop.json) (provenance `d4373c7`) and were measured on `rustc 1.101.0` on an AMD Ryzen 7 5700U with an isolated CPU core (`core 8`, `performance` governor), while the crate preserves its guaranteed public MSRV of `1.99.0`.

#### Cross-Architecture Cloud VM Baselines (`c8i.4xlarge` & `c8g.4xlarge`)

Beyond the bare-metal development reference, the repository tracks dedicated AWS EC2 Nitro contracts captured at the **same commit (`d4373c7`) and toolchain (`rustc 1.101.0`)** across all 35 fidelity models (**23/35** `f64`-oracle anchored, including `slim-a2-example`) and 30 RT benchmarks (64 samples @ 48 kHz; `1333.3 µs` quantum):

| Workload (`RT_*`)               | EC2 `c8i.4xlarge` Xeon `6975P-C` (`AVX2`, no `avx512`) | EC2 `c8g.4xlarge` Graviton4 (`NEON`) |
|:------------------------------- |:------------------------------------------------------ |:------------------------------------ |
| **WaveNet Standard (CH=16)**    | **33.67 µs** (2.53%)                                   | **66.58 µs** (4.99%)                 |
| **WaveNet A2-FiLM Full (CH=8)** | **24.19 µs** (1.81%)                                   | **41.82 µs** (3.14%)                 |
| **WaveNet A2 Max (CH=4)**       | **57.51 µs** (4.31%)                                   | **71.32 µs** (5.35%)                 |
| **LSTM 1×16 / 2×24**            | **6.08 / 20.26 µs**                                    | **10.07 / 40.79 µs**                 |
| **WaveNet Condition DSP**       | **10.59 µs** (0.79%)                                   | **10.30 µs** (0.77%)                 |
| **Full Pipeline HQ (4× OS)**    | **139.30 µs** (10.45%)                                 | **270.78 µs** (20.31%)               |

* **Numerical parity across ISAs:** All 35 baselines (**23/35** `f64`-anchored, incl. `slim-a2-example`) hold across `x86-64-v3` and `aarch64` NEON (`110.0–150.3 dB` SNR, `worst_esr_parity = 9.995e-12` on `x86` and `8.412e-12` on `c8g` NEON).
* **Observed headroom & tuning targets:** Stage-major FiLM block batching dropped `A2-FiLM Full CH=8` from `141.78 → 24.19 µs` (−82.9%) on `c8i` and `85.38 → 41.82 µs` (−51.0%) on `c8g`, and `A2-Max CH=4` from `96.15 → 57.51 µs` (−40.2%) on `c8i`. Peak RT deadline usage on the heaviest 4× oversampled pipeline is **`10.45%`** on `c8i` (~9.6× headroom) and **`20.31%`** on 128-bit NEON `c8g` (~4.9× headroom). Graviton4 outperforms `c8i` AVX2 on `A2 Dyn Blended` (`-33.4%`), `A2 Lite` (`-19.7%`), `LSTM Dyn 1×7` (`-3.8%`), and `WaveNet Condition DSP` (`-2.7%`); WaveNet Standard `CH=16` (`+97.7%` vs `c8i`), static LSTM (`+65.6%–101.3%`), and `A2-FiLM Full` (`+72.9%`) remain the primary targets for native `aarch64` tuning. See [`docs/benchmarks.md#31-cross-architecture-cloud-vm-baselines-c8i4xlarge--c8g4xlarge`](https://github.com/fabiohl/NeuralAmpModeler-rs/blob/main/docs/benchmarks.md#31-cross-architecture-cloud-vm-baselines-c8i4xlarge--c8g4xlarge) for all 30 targets.

---

## 🧰 Developer & Maintainer Tooling

Crate consumers only require Cargo and a standard Rust toolchain. Developers contributing to `NeuralAmpModeler-rs` or validating parity against C++ reference implementations should set up the local mirror environment:

```bash
# Clone and configure pinned C++ NAMCore and Plugin mirrors (gitignored):
./utils/setup-third-party.sh

# Optional: Link a local directory of private community test models
NAM_COMMUNITY_MODELS_SRC=/path/to/models ./utils/setup-third-party.sh
```

### Automation Scripts & Verification Tooling

The automation suite provides deterministic formatting, static analysis, parity verification, and quality gates:

| Script / Tool                                                                                                               | Purpose & Scope                                                                                                                                                                                                                |
|:--------------------------------------------------------------------------------------------------------------------------- |:------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| [`utils/lints.sh`](https://github.com/fabiohl/NeuralAmpModeler-rs/blob/main/utils/lints.sh)                                 | **Static Analysis Gate:** Runs `cargo fmt`, `cargo check`, and strict `clippy` (four feature configs plus cross-target clippy), `cargo doc` (`-D warnings`), SPDX header verification, policy checks, and script line budgets. |
| [`utils/tests-quick.sh`](https://github.com/fabiohl/NeuralAmpModeler-rs/blob/main/utils/tests-quick.sh)                     | **Agile QA Suite:** Runs freshness checks and non-ignored tests with the `testing,pinned,rt-hardening` features; ignored live C++ parity tests require a separate parity discipline.                                           |
| [`utils/quality-dashboard.sh`](https://github.com/fabiohl/NeuralAmpModeler-rs/blob/main/utils/quality-dashboard.sh)         | **Quality & Regression Gate:** Verifies benchmark timings and audio fidelity against `docs/quality-contract_x86_zen3_laptop.json`.                                                                                             |
| [`nam_perf_gate`](https://github.com/fabiohl/NeuralAmpModeler-rs/blob/main/tools/qa/src/bin/nam_perf_gate.rs)               | **Performance Regression Gate:** Validates runtime execution headroom and detects latency regressions against calibrated baselines (`cargo run -p nam-qa --bin nam_perf_gate`).                                                |
| [`utils/compare_namcore_bench.py`](https://github.com/fabiohl/NeuralAmpModeler-rs/blob/main/utils/compare_namcore_bench.py) | **NAMCore Benchmark Comparator:** Runs head-to-head comparisons against pinned C++ `NAMCore` `benchmodel_bufsize` with thermal cooldown and CoV reporting.                                                                     |
| [`utils/check-model.sh`](https://github.com/fabiohl/NeuralAmpModeler-rs/blob/main/utils/check-model.sh)                     | **Model Inspector CLI:** Inspects `.nam` and `.namb` files, outputting detailed reports, JSON, or manifest arrays.                                                                                                             |
| [`utils/tests-long.sh`](https://github.com/fabiohl/NeuralAmpModeler-rs/blob/main/utils/tests-long.sh)                       | **Pre-Release Audit:** Exhaustive suite including soak tests, full proptest/fuzzing, cross-ISA, and heap audits (run by maintainers).                                                                                          |
| [`utils/dynamic-audit.sh`](https://github.com/fabiohl/NeuralAmpModeler-rs/blob/main/utils/dynamic-audit.sh)                 | **Dynamic Safety Audit (opt-in, nightly):** Runs Miri (UB/aliasing/provenance), ASan/LSan, TSan, and `cargo-fuzz` libFuzzer targets (`--only`, `--fuzz-seconds`).                                                              |
| [`utils/setup-third-party.sh`](https://github.com/fabiohl/NeuralAmpModeler-rs/blob/main/utils/setup-third-party.sh)         | **Local Environment Bootstrap:** Clones and syncs pinned vendor mirrors into `third-party/`.                                                                                                                                   |
| [`utils/mod-update.sh`](https://github.com/fabiohl/NeuralAmpModeler-rs/blob/main/utils/mod-update.sh)                       | **Dependency Maintenance:** Updates the Rust toolchain and dependencies via `cargo upgrade`.                                                                                                                                   |

Standard verification workflow:

```bash
# 1. Static analysis & format checks
./utils/lints.sh

# 2. Agile QA validation
./utils/tests-quick.sh
```

---

## 📚 Architecture & Technical Documentation

Comprehensive architectural specifications and engineering guides are available in the [`docs/`](https://github.com/fabiohl/NeuralAmpModeler-rs/tree/main/docs/) directory:

| Document                                                                                                                                                        | Topic                                                                                         |
|:--------------------------------------------------------------------------------------------------------------------------------------------------------------- |:--------------------------------------------------------------------------------------------- |
| [`docs/architecture.md`](https://github.com/fabiohl/NeuralAmpModeler-rs/blob/main/docs/architecture.md)                                                         | Engine architecture, SIMD kernels, memory layout, and DSP pipelines                           |
| [`docs/a2-runtime-weight-updates.md`](https://github.com/fabiohl/NeuralAmpModeler-rs/blob/main/docs/a2-runtime-weight-updates.md)                               | Runtime A2 weight updates, validated direct loading, and crossfaded updates                   |
| [`docs/precomputed-film.md`](https://github.com/fabiohl/NeuralAmpModeler-rs/blob/main/docs/precomputed-film.md)                                                 | Host-precomputed block-rate FiLM modulation contract                                          |
| [`docs/hyperwavenet-spec.md`](https://github.com/fabiohl/NeuralAmpModeler-rs/blob/main/docs/hyperwavenet-spec.md)                                               | Parametric model support scope (HyperWaveNet is out of scope)                                 |
| [`docs/semver-evolution.md`](https://github.com/fabiohl/NeuralAmpModeler-rs/blob/main/docs/semver-evolution.md)                                                 | Public API stability plan, SemVer baseline, and breaking-change inventory                     |
| [`docs/lstm-192khz-namb-golden-diagnostics.md`](https://github.com/fabiohl/NeuralAmpModeler-rs/blob/main/docs/lstm-192khz-namb-golden-diagnostics.md)           | LSTM 192 kHz, `.namb` v1/v2, and multi-rate golden diagnostics                                |
| [`docs/audio_fidelity_map.md`](https://github.com/fabiohl/NeuralAmpModeler-rs/blob/main/docs/audio_fidelity_map.md)                                             | Audio fidelity decisions, frequency response, and quality modes (Live vs HQ)                  |
| [`docs/fastmath-approximations.md`](https://github.com/fabiohl/NeuralAmpModeler-rs/blob/main/docs/fastmath-approximations.md)                                   | Activation approximations (Padé/minimax), polynomial error bounds, and SNR                    |
| [`docs/namb-spec.md`](https://github.com/fabiohl/NeuralAmpModeler-rs/blob/main/docs/namb-spec.md)                                                               | Binary `.namb` v2 container specification, metadata schema, and memory layout                 |
| [`docs/cpp_parity_map.md`](https://github.com/fabiohl/NeuralAmpModeler-rs/blob/main/docs/cpp_parity_map.md)                                                     | Bit/float-exact parity verification against canonical C++ NeuralAmpModelerCore                |
| [`docs/perceptual_validation.md`](https://github.com/fabiohl/NeuralAmpModeler-rs/blob/main/docs/perceptual_validation.md)                                       | Perceptual audio metrics: ESR, MR-STFT, Spectral Convergence, and LUFS                        |
| [`docs/benchmarks.md`](https://github.com/fabiohl/NeuralAmpModeler-rs/blob/main/docs/benchmarks.md)                                                             | Criterion benchmarks, throughput profiles, and performance regression gates                   |
| [`docs/testing.md`](https://github.com/fabiohl/NeuralAmpModeler-rs/blob/main/docs/testing.md)                                                                   | Test suite organization, oracle hierarchy, and verification policies                          |
| [`docs/feature-cfg-matrix.md`](https://github.com/fabiohl/NeuralAmpModeler-rs/blob/main/docs/feature-cfg-matrix.md)                                             | Feature & `cfg` gates (incl. AVX-512 two-level gate), docs.rs badges, per-target doc evidence |
| [`docs/fixtures.md`](https://github.com/fabiohl/NeuralAmpModeler-rs/blob/main/docs/fixtures.md)                                                                 | Golden vector formats, stress signal generation, and fixture discovery                        |
| [`docs/functional-tests.md`](https://github.com/fabiohl/NeuralAmpModeler-rs/blob/main/docs/functional-tests.md)                                                 | Functional test matrix, execution protocols, and certification checklists                     |
| [`docs/research-references.md`](https://github.com/fabiohl/NeuralAmpModeler-rs/blob/main/docs/research-references.md)                                           | Scientific literature, DSP bibliography, and neural audio modeling research                   |
| [`docs/postmortem-libm-symbol-interposition.md`](https://github.com/fabiohl/NeuralAmpModeler-rs/blob/main/docs/postmortem-libm-symbol-interposition.md)         | Symbol collision postmortem: compiler-rt `__expf` vs dynamic `libm.so`                        |
| [`docs/rt-structural-scheduler.md`](https://github.com/fabiohl/NeuralAmpModeler-rs/blob/main/docs/rt-structural-scheduler.md)                                   | Lock-free scheduler topology and real-time execution bounds                                   |
| [`docs/rt-macos-adr.md`](https://github.com/fabiohl/NeuralAmpModeler-rs/blob/main/docs/rt-macos-adr.md)                                                         | Architecture Decision Record: Real-time host hardening on macOS (Apple Silicon)               |
| [`docs/gain-staging.md`](https://github.com/fabiohl/NeuralAmpModeler-rs/blob/main/docs/gain-staging.md)                                                         | Gain order, smoothing, calibration resolution and per-host range contracts                    |
| [`docs/output-protection.md`](https://github.com/fabiohl/NeuralAmpModeler-rs/blob/main/docs/output-protection.md)                                               | DC blocker and output limiter policies, latency/PDC and recording invariants                  |
| [`docs/quality-contract_x86_zen3_laptop.json`](https://github.com/fabiohl/NeuralAmpModeler-rs/blob/main/docs/quality-contract_x86_zen3_laptop.json)             | Bare-metal regression baseline: audio fidelity and benchmark SLA envelopes (Zen 3 AVX2)       |
| [`docs/quality-contract_x86_avx2_c8i.json`](https://github.com/fabiohl/NeuralAmpModeler-rs/blob/main/docs/quality-contract_x86_avx2_c8i.json)                   | Cloud VM baseline: AWS EC2 `c8i.4xlarge` (Intel Xeon `6975P-C`, AVX2 without `avx512`)        |
| [`docs/quality-contract_aarch64_graviton4_c8g.json`](https://github.com/fabiohl/NeuralAmpModeler-rs/blob/main/docs/quality-contract_aarch64_graviton4_c8g.json) | Cloud VM baseline: AWS EC2 `c8g.4xlarge` (ARM Graviton4 Neoverse-V2, `aarch64` NEON)          |

---

## 🤝 Contributing

* **Testing & Integration:** Integrate NeuralAmpModeler-rs (`cargo add NeuralAmpModeler-rs`) into your audio pipelines, test your real-world models, and share your findings!
* **Feedback & Issues:** Submit detailed bug reports, questions, or feature requests via GitHub Issues.
* **Model Compatibility:** Test your favorite `.nam` models and impulse responses, and share your benchmarks or findings.
* **Code Contributions:** Pull requests and architectural discussions are welcome. Help make NeuralAmpModeler-rs faster and more robust for the audio community!

---

## 🙏 Credits & Acknowledgments

* **Steven Atkinson** — Creator of [Neural Amp Modeler (NAM)](https://github.com/sdatkinson/neural-amp-modeler) for pioneering deep learning amplifier modeling and generously open-sourcing the ecosystem.
* **Mike Oliphant** — Author of [NeuralAudio](https://github.com/mikeoliphant/NeuralAudio), whose work provided early insights into WaveNet inference optimization.

---

## ⚖️ License & AI Transparency

### AI Transparency Note

The system architecture, DSP design decisions, mathematical verification frameworks, and project orchestration represent the creative and technical direction of the author (**Fábio Henrique de Lima Silva**). Implementation and iterative development were accelerated through human-directed AI pair programming.

### License

This project is licensed under the **Apache License, Version 2.0**. See [LICENSE.txt](https://github.com/fabiohl/NeuralAmpModeler-rs/blob/main/LICENSE.txt) for details.
