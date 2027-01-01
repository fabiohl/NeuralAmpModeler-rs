<!--
SPDX-License-Identifier: Apache-2.0
Copyright (c) 2026 Fábio Henrique de Lima Silva (fhl.bsb@gmail.com) All rights reserved.
-->

# NeuralAmpModeler-rs Architecture

This document provides the foundational architectural specification for the NeuralAmpModeler-rs DSP engine: model dispatch, SIMD microarchitecture, pipeline execution, real-time safety, memory management, and cross-cutting system design. For detailed numerical error budgets, testing methodologies, format specifications, and benchmark maps, refer to the specialized references in [docs/](https://github.com/fabiohl/NeuralAmpModeler-rs/blob/main/docs) ([`audio_fidelity_map.md`](audio_fidelity_map.md), [`testing.md`](testing.md), [`namb-spec.md`](namb-spec.md), [`cpp_parity_map.md`](cpp_parity_map.md), [`fastmath-approximations.md`](fastmath-approximations.md)).

NeuralAmpModeler-rs is a host-agnostic, low-latency DSP core engineered in idiomatic Rust for neural inference of audio equipment simulations (Neural Amp Modeler) with strict Real-Time (RT) safety guarantees. It is designed to be embedded as an `rlib` dependency in interactive audio plugins, standalone hosts, offline renderers, analysis tools, and embedded audio pipelines.

## Key Engineering Differentiators

Every architectural choice in this document serves measurable latency, determinism, and fidelity outcomes verified against reference engines:

- **2.45× Faster Than C++ `NAMCore` (23/23 Matched Targets Won):** Combining `StaticModel` zero-vtable const-generic monomorphization, pre-transposed tap-major / gate-major SIMD layouts, stage-major FiLM block batching, hoisted L1D-resident scratch buffers, and virtual-memory `MirroredBuffer` delay lines beats pinned C++ `NAMCore v0.6.2` (`-march=x86-64-v3 -ffp-contract=fast`, LTO, `NAM_ENABLE_A2_FAST=ON`) across every matched topology (up to **4.62×** on `A2-FiLM Full CH=8`; see [`benchmarks.md §3.3`](benchmarks.md#33-rust-vs-c-namcore-comparison)).
- **Hard Real-Time Determinism:** Zero heap allocation, zero RT `drop_glue`, zero locks, zero blocking syscalls, and RT-deferred panic reports — backed by a 3-tier lock-free GC cascade with a strict-provenance `GcOverflowBuffer`, audited via `CountingAllocator`, Loom, and Miri, and measuring **`147 µs` p99.9** latency under contention vs. the `1,330 µs` deadline alert.
- **No-Compromise Fidelity & Portability:** Unquantized `f32` math with exact-grade `Standard` activations achieves **110.0–150.3 dB SNR** across 35 quality-contract baselines (**23/35** also `f64`-oracle anchored), **0 ULP bitwise identity** intra-ISA (`x86_64`↔`x86_64`, `aarch64`↔`aarch64`), and calibrated cross-ISA tolerances (`ESR ≤ 1e-6`, `SNR ≥ 100 dB`).
- **Complete Native DSP & Beyond-Standard Control:** Ships a zero-external-audio-crate stack — 64-tap minimum-phase polyphase resampler (**2–4× faster** than upstream C++ Lanczos), uncapped UPOLS CabSim (**1.27 µs**), half-band and Sample-Rate-Independent (SRI) polyphase oversampling, `< 1 ms` `.namb` v2 loading, allocation-free runtime A2 weight updates, host-precomputed FiLM modulation, and Adaptive Compute overload protection. A full stereo Dual-Mono WaveNet Standard + Stereo 2048-tap CabSim pipeline runs in **89.31 µs** (6.70% of the 1.33 ms RT budget).

## Platform Priority and Evidence Policy

Ubuntu Linux on `x86_64` with the `x86-64-v3` baseline is the primary development and reference platform. Portability changes must not compromise its correctness, real-time safety, numerical fidelity, compatibility, or performance contracts. A new platform must not weaken those contracts or their reference-platform gates; if a proposed change cannot preserve them, isolate or reject it rather than degrading the reference platform.

Prefer current, officially supported platform versions and modern stable capabilities. Platform maturity is established separately for each operating system, architecture, feature and validation scope. When evidence is insufficient, a platform or capability may be identified as experimental with its specific gaps and limitations disclosed; experimental status is not a waiver for known failures or for the reference-platform gates. Community reports and contributions can help close gaps, but do not substitute for recorded evidence. Cross-compilation alone does not establish native execution, audio integration, real-time behavior, or performance.

Under this policy, officially supported Windows 11 targets (`x86_64-pc-windows-msvc` with `x86-64-v3` and `aarch64-pc-windows-msvc` with `NEON` and ARMv8.1 LSE atomics) are classified as **Experimental Verifiable**, while Ubuntu Linux `x86-64-v3` remains the primary reference platform. See the supported-platform list in the [README](https://github.com/fabiohl/NeuralAmpModeler-rs/blob/main/README.md#supported-platforms) and the evidence and quality procedures in [testing.md](testing.md).

## Public-Library Boundary

The engine operates as an independent, standalone library. Downstream applications may integrate and exercise it, but they do not dictate its internal architecture. Public APIs, diagnostics, RT policies, and error codes express reusable engine concepts rather than the lifecycle, naming conventions, or transport protocols of any specific host, audio backend, or plugin format. Consumer-specific lifecycle adaptations belong downstream.

DSP tables (minimum-phase sinc resampler, half-band oversampler and Farina sweep) are Rust constants generated by `src/dsp/` at compile time; [`build.rs`](../build.rs) does **not** generate them. The build script is limited to compile-time policy: it emits the `nam_avx512` cfg when the `avx512` feature is enabled on `x86_64`, rejects an `x86_64` build without the full `x86-64-v3` feature set (writing the typed `OUT_DIR/nam-contract.txt` rejection artifact consumed by `utils/consumer-smoke.sh`), and applies the glibc libm symbol-version linker script on Linux ELF targets. It never writes outside Cargo's isolated `$OUT_DIR`; `DSP_MICRO_BATCH` is defined once in `src/testing/qa/criterion.rs` and shared with benchmarks (`benches/constants.rs`) and QA ingest.

---

## 1. Inference Engine Architecture

### 1.1 Structural Dispatch: `StaticModel` Enum (Zero Vtable Routing)

To eliminate virtual table (vtable) dispatch and dynamic allocation on the real-time audio thread, NeuralAmpModeler-rs routes all neural inference through the **`StaticModel` enum** ([`src/models/mod.rs`](../src/models/mod.rs)). The enum encapsulates 24 concrete variants covering all supported architectures (16 static const-generic profiles + 8 dynamic/composite/linear profiles):

| Family                   | Variants                                                                                                            | Dispatch Strategy                        |
|:------------------------ |:------------------------------------------------------------------------------------------------------------------- |:---------------------------------------- |
| **WaveNet A1**           | `WavenetStandard` (ch=16), `WavenetLite` (ch=12), `WavenetFeather` (ch=8), `WavenetNano` (ch=4)                     | Const-generic monomorphization           |
| **WaveNet A2 Fast-Path** | `WavenetA2Full` (ch=8), `WavenetA2Lite` (ch=3)                                                                      | Const-generic monomorphization           |
| **WaveNet A2 Dynamic**   | `WavenetA2Dyn`                                                                                                      | Runtime-dimensioned GEMV / Conv1D        |
| **WaveNet A2 Cascade**   | `WavenetA2Cascade`                                                                                                  | Multi-array dynamic pipeline             |
| **WaveNet Dynamic**      | `WavenetDyn` (backed by `WaveNetModelDyn`)                                                                          | Free geometry fallback                   |
| **LSTM Static**          | `Lstm1x3`, `Lstm1x8`, `Lstm1x12`, `Lstm1x16`, `Lstm1x24`, `Lstm2x8`, `Lstm2x12`, `Lstm2x16`, `Lstm1x40`, `Lstm2x24` | Const-generic monomorphization           |
| **LSTM Dynamic**         | `LstmDyn` (backed by `LstmModelDyn`)                                                                                | Runtime dimensions fallback              |
| **Container**            | `Container` (backed by `ContainerModel`)                                                                            | Nested `StaticModel` multi-size dispatch |
| **ConvNet**              | `ConvNet` (backed by `ConvNetModel`)                                                                                | Feed-forward causal convolution chain    |
| **Linear**               | `Linear` (backed by `LinearModel`)                                                                                  | Direct SIMD FIR / Partitioned FFT        |
| **Sequential**           | `Sequential` (backed by `SequentialModel`)                                                                          | Composite multi-stage pipeline           |

The audio processing entry point [`NamModel::process()`](../src/models/nam_model.rs) matches directly on `StaticModel` variants. Monomorphization and inlining allow the compiler to generate direct branches or jump tables at call sites. Within a few blocks, branch prediction stabilizes, achieving **zero dispatch overhead** in steady-state audio processing.

#### Dynamic Fallback Models

When a model's topology diverges from fixed const-generic profiles, the model loader dynamically selects one of four flexible variants:

- **`WaveNetModelDyn`** ([`src/models/wavenet/model_dyn.rs`](../src/models/wavenet/model_dyn.rs)): Handles arbitrary channel dimensions, receptive fields, condition sizes, post-stack heads, and optional `condition_dsp` sub-models.
- **`LstmModelDyn`** ([`src/models/lstm/model_dyn.rs`](../src/models/lstm/model_dyn.rs)): Supports arbitrary layer counts and hidden state sizes via runtime-dimensioned matrix-vector products.
- **`WaveNetA2Dyn`** ([`src/models/a2/model/dynamic/mod.rs`](../src/models/a2/model/dynamic/mod.rs)): Supports the full WaveNet A2 feature set (arbitrary channels, bottleneck ≠ channels, FiLM modulation, grouped convolutions, gating/blending, and head1x1).
- **`WaveNetA2Cascade`** ([`src/models/a2/model/cascade/mod.rs`](../src/models/a2/model/cascade/mod.rs)): Sequences multiple dynamic A2 arrays into an end-to-end pipeline.

Dynamic models allocate contiguous memory blocks ([`AlignedVec`](../src/math/common/aligned.rs)) during instantiation off-RT. Once loaded, their forward execution is **completely zero-allocation** and deterministic.

---

### 1.2 SIMD Architecture & Instruction Set Policy

NeuralAmpModeler-rs adheres to a deterministic, performance-first SIMD microarchitecture:

1. **Mandatory Baseline (per architecture):**

   - On `x86_64` the engine decrees `x86-64-v3` (AVX2, FMA, BMI1, BMI2, F16C, LZCNT, MOVBE) as its mandatory compile-time baseline (enforced via `.cargo/config.toml` and compile-time assertions in `src/lib.rs`).
   - On `aarch64` the baseline is NEON, part of every aarch64 target (also asserted in `src/lib.rs`). See **aarch64 (NEON) Backend** below.
   - Performance-critical DSP loops use explicit, hand-written SIMD intrinsics and const-generic layout monomorphization rather than relying on compiler auto-vectorization heuristics.

2. **SIMD Dispatch & AVX-512 Policy:**

   - Vector operations are abstracted behind the [`SimdMath`](../src/math/common/traits/mod.rs) trait and instantiated via the static `dispatch_simd!` macro.
   - **Production Backend:** `Avx2Math` is the sole production math backend (on aarch64 it runs through the NEON layer, reported as `NEON (AVX2-compatible layer)`). The `x86-64-v3` baseline is a compile-time contract enforced by `compile_error!` in `src/lib.rs`; there is no runtime AVX2/FMA check. A host lacking AVX2/FMA running a v3 binary terminates with SIGILL. `E5001` is reserved and discontinued (see the error catalog). No scalar fallback branches exist on the audio hot path.
   - **AVX-512 Gating & L1i Cache Defense:** AVX-512 kernels are **experimental, opt-in and x86_64-only**. They are isolated behind the `avx512` Cargo feature and the `nam_avx512` cfg, which `build.rs` emits only when the feature is enabled for an `x86_64` target (aarch64 builds never see the AVX-512 modules, even with the feature requested). Default builds completely omit AVX-512 code at compile time, so no AVX-512 kernels are compiled into default artifacts; this protects the critical 32 KB core L1 instruction cache (L1i) budget. The operator-only `tests-long.sh` `isa-codegen` phase additionally runs a fail-closed ZMM/opmask pattern scan (`zero_zmm_check`) over linked host `x86_64` release executables; it does not cover every EVEX encoding and does not inspect the default release artifact in the stable quick/CI gates (GAP, see [testing.md §3.3](testing.md)).
   - **Architectural Rationale:** Real-time audio inference operates on small sample blocks (e.g., $N=64$). At these block sizes, AVX-512 yields negative or negligible throughput improvements over AVX2 due to CPU frequency transitions and vector setup overheads, while significantly expanding code footprint. AVX-512 sources are retained strictly for offline research, comparative benchmarking, and experimental verification. When enabled, dispatch mandates the complete `F+VL+BW+DQ` host capability matrix to prevent `SIGILL` on hypervisors.

3. **Numeric Precision (f32 vs. Reduced Precision):**

   - Inference strictly executes in single-precision `f32` (24-bit significand) to maintain bit-level fidelity and float parity with the reference C++ implementation (NAMCore).
   - Reduced precision formats (BF16, int8 VNNI) were evaluated and retired from production: compound truncation error across recurrent states and deep layer cascades introduces unacceptable SNR degradation (up to ~45 dB noise floor).

4. **AMX (Advanced Matrix Extensions) Exclusion:**

   - Intel AMX is explicitly excluded: tile configuration overhead (`ldtilecfg`/`sttilecfg`) and large minimum tile dimensions ($16 \times 64$ bytes) are fundamentally incompatible with frame-by-frame, low-latency audio processing.

5. **SIMD Outside the Audio Path:**

   - Non-DSP off-RT routines (JSON parsing, `.namb` CRC32 validation, IR file decoding) are bounded by file I/O and memory bandwidth. They remain in standard, idiomatic safe Rust.

6. **aarch64 (NEON) Backend:**

   - Kernels import intrinsics from `crate::arch::simd` ([`src/arch/`](../src/arch/mod.rs)): a re-export of `core::arch::x86_64` on x86_64, and on aarch64 a NEON implementation of the same AVX2/FMA/F16C surface ([`src/arch/aarch64/`](../src/arch/aarch64/mod.rs)). The AVX2-shaped kernels therefore compile unchanged on both architectures.
   - `__m256` is a pair of `float32x4_t`; every 256-bit operation becomes two 128-bit NEON operations with the same per-lane order. FMA maps to `vfma`/`vfms` (single rounding), and `max`/`min` reproduce the x86 operand-selection rule for NaN and signed zero, so arithmetic results match the AVX2 path: golden-catalog SNR against the C++ reference is identical on x86_64 and aarch64.
   - Documented differences: `rcp_ps` is more precise on NEON (~2⁻¹⁶ vs ~2⁻¹² relative error) and `cvtps_epi32` saturates out-of-range/NaN inputs instead of returning `i32::MIN`.
   - The `avx512` feature is x86_64-only (it is a no-op on `aarch64` via `build.rs`, leaving NEON unchanged). SVE/SVE2 are not used.

#### Core Fused & Tiled SIMD Kernels

- **WaveNet Conv1D + Mixin + Gated Activation:** Fuses tap fetching, residual mixin, activation (`tanh`/`sigmoid`), and skip-head accumulation into continuous register operations.
- **WaveNet A2 Tap-Major Frame Tiling (CH=8):** Permutes weights into `col-major-per-tap` layout at load time, allowing contiguous 256-bit SIMD loads of 8 outputs across 4 frames ($T=4$).
- **WaveNet A2 Unrolled GEMV (CH=3):** Fully unrolls 3-channel matrix operations without loop overhead.
- **LSTM Gate-Major GEMV:** Transposes weights to `[Gate][Input][Hidden]`, computing all 4 gates (input, forget, cell, output) in a single unified pass over the state vector.
- **ConvNet Block:** Sequences causal 1D convolution, fused-affine BatchNorm1D, and nonlinear activation via ping-pong scratch buffers.
- **Linear FIR:** Direct vectorized dot product convolving input history with weights and bias.

---

### 1.3 Precision, Stability, and Denormal Protection

- **Single-Precision Consistency:** All weights, intermediate activations, and delay rings operate in `f32` to guarantee parity with NAMCore.
- **Kahan Summation:** Employed in scalar reference dot products (`src/math/common/scalar_ref/dot.rs`) to bound accumulation drift to $\mathcal{O}(\epsilon)$ instead of $\mathcal{O}(N \cdot \epsilon)$.
- **Hardware Flush-to-Zero:** Each pipeline callback reasserts FTZ+DAZ on the audio thread via [`set_daz_ftz`](../src/math/common/ops.rs): MXCSR bits 15/6 on x86_64, and `FPCR.FZ` (bit 24) on aarch64. Per the Arm architecture specification, without `FEAT_AFP` / `AH=1` `FZ` flushes subnormal inputs and outputs on instructions that honor it; with `FEAT_AFP` and `AH=1`, `FZ` governs outputs while `FIZ` governs inputs. On Win64 (`x86_64-pc-windows-msvc`), `XMM6`–`XMM15` are callee-saved in the Microsoft x64 ABI; keeping internal kernels `#[inline(always)]` ensures those registers are preserved at most once at the `process()` boundary rather than per layer. Scalar remainder tails also invoke `flush_subnormal()`. The pipeline does not inject or subtract a DC dither offset; see [docs/audio_fidelity_map.md](audio_fidelity_map.md) §7.)

---

### 1.4 Native Audio Model Binary Format (NAMB)

In addition to standard `.nam` JSON files, the engine supports `.namb`: a high-efficiency binary container designed for real-time audio systems:

- **v1:** Metadata JSON header + contiguous binary `f32` weights + CRC32 checksum.
- **v2:** Weights pre-transposed into kernel-optimal SIMD layouts (Gate-Major for LSTM, Interleaved-4 for WaveNet), reducing model instantiation and swap times from ~50 ms to <1 ms.

Complete specification: [docs/namb-spec.md](namb-spec.md).

---

### 1.5 WaveNet Data Flow

The following diagram illustrates data flow and fused kernel boundaries in the WaveNet inference pipeline:

```mermaid
graph TD
    In[/"Input Block (f32)"/] --> RC["Rechannel (Dense 1x1)"]
    RC --> MB["Mirrored Buffer (Delay Line)"]

    subgraph LayerCascade ["Layer Cascade (WaveNet Layers)"]
        direction TB
        L1["Layer 1"] --> L2["Layer 2"]
        L2 -.-> LN["Layer N"]
    end

    MB --> LayerCascade

    subgraph Internal ["Layer Micro-Architecture (Hot-Path)"]
        direction TB
        S1["Conv1D Tap Fetch (SIMD Prefetch)"] --> S2["Fused: Conv1D + Input Mixin"]
        S2 --> S3["Fused: Gated Activation (Tanh/Sigmoid)"]
        S3 --> S4["Fused: Head Accumulate (Skip Connection)"]
        S3 --> S5["Fused: 1x1 GEMV + Residual Addition"]
    end

    LayerCascade -.-> Internal

    LN --> HR["Head Rechannel (Final Dense)"]
    S4 -.-> HA["Head Accumulator (Skip Sum)"]
    HA --> HR
    HR --> SC["Output Scale + Clipping"]
    SC --> Out[/"Output Block (f32)"/]

    classDef fused fill:#e1f5fe,stroke:#01579b,stroke-width:2px;
    class S2,S3,S4,S5 fused;
```

#### Multi-Array Head Cascade Rule

For multi-array WaveNet architectures, the head accumulator of the second layer array (`array2`) is seeded directly with the projected skip-connection output of `array1` rather than starting from zero. This preserves exact parity with the reference C++ implementation (`out = head_scale * array2.head_outputs`). See [`src/models/wavenet/model.rs`](../src/models/wavenet/model.rs) and [docs/cpp_parity_map.md](cpp_parity_map.md) (§3.2, §4.3).

---

### 1.6 Virtual Memory Mirroring: `MirroredBuffer`

To eliminate circular index wrapping and modulo branching in dilated convolution delay lines, the engine implements virtual memory mirroring across [`src/dsp/mirror_buf/alloc.rs`](../src/dsp/mirror_buf/alloc.rs), [`src/dsp/mirror_buf/posix.rs`](../src/dsp/mirror_buf/posix.rs), and [`src/dsp/mirror_buf/windows.rs`](../src/dsp/mirror_buf/windows.rs):

- **POSIX Mechanism (`posix.rs`):** Allocates a physical memory region via `memfd_create` (Linux) or an unlinked POSIX shared-memory object (`shm_open` + `shm_unlink`, macOS) and maps it twice consecutively into contiguous virtual memory using `mmap(MAP_SHARED)`. This allows read lookbacks across the buffer boundary to be executed via simple pointer arithmetic without branch penalties.
- **Windows 11 Mechanism (`windows.rs`):** Reserves a contiguous virtual placeholder region of size `2 * ring_bytes` via `VirtualAlloc2(MEM_RESERVE | MEM_RESERVE_PLACEHOLDER)`, splits it into two adjacent placeholders via `VirtualFree(MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER)`, allocates a pagefile-backed section via `CreateFileMappingW`, and maps both halves consecutively via `MapViewOfFile3(MEM_REPLACE_PLACEHOLDER)`. `CloseHandle` is called immediately after both views are mapped (keeping `size_of::<MirroredBuffer<T>>() == 16`), a 6-stage transactional rollback machine (`S0`–`S5`) guarantees leak-free error recovery, and `Drop` releases both views via dual `UnmapViewOfFile`.
- **Linux Allocation Hierarchy:**
  1. 2 MB HugeTLB pages (`MAP_HUGETLB` / `MFD_HUGETLB`) to minimize TLB misses.
  2. Transparent Huge Pages (THP via `MADV_HUGEPAGE` / `MADV_COLLAPSE`).
  3. Standard pages (the kernel page size from `sysconf(_SC_PAGESIZE)`).
- **Page Size & Allocation Granularity:** Ring sizes are rounded up to whole OS mapping units (`sysconf(_SC_PAGESIZE)` on POSIX; `dwAllocationGranularity = 64 KiB` on Windows, $\operatorname{lcm}(65536, \text{elem\_stride})$, e.g., 192 KiB per ring for `CH=12`), and the ring length equals the mapping size (the mirror wraps at the mapping boundary), so the whole rounded ring is touched as the write position cycles. Intra-ISA parity tests verify `0 ULP` numerical invariance between 4 KiB and 64 KiB/192 KiB rings (cross-ISA comparisons are gated by ESR/SNR tolerances).
- **Descriptor Lifecycle:** `libc::close(fd)` (POSIX) or `CloseHandle` (Windows) is called immediately after mappings succeed; mappings are freed cleanly during `Drop` via `munmap` or dual `UnmapViewOfFile`.
- **Soundness & `MirrorSafe`:** Storage is zero-filled by the kernel and elements physically alias across virtual halves. To ensure absolute soundness, [`MirroredBuffer<T>`](../src/dsp/mirror_buf.rs) requires `T: MirrorSafe` via a sealed trait implemented only for types where all-bits-zero is sound, `Copy` is implemented (preventing drop leaks, interior mutability via `UnsafeCell`, or double-drops), and addresses do not dictate identity (e.g. `f32`, `f64`, integer primitives). Non-zero-valid types (like `NonZeroU32`) are statically rejected at compile time. `Deref` exposes `&[T]` over `2N` elements for shared reads, while `DerefMut` is omitted so safe code cannot split the `2N` mapping into two simultaneously aliasing `&mut [T]` slices; mutation is exposed via `IndexMut<usize>`, bounded mutable windows (`window_mut` / `try_window_mut` / `write_slice_at` enforcing `len <= N`), physical `fill`, and ring-aware `copy_within`.
- **Portability:** Linux (`x86_64`, `aarch64`), macOS Apple Silicon (`aarch64-apple-darwin`), and Windows 11 (`x86_64-pc-windows-msvc`, `aarch64-pc-windows-msvc`, Experimental Verifiable) are supported; Intel macOS (`x86_64-apple-darwin`) is not validated. Other platforms compile a fallback stub returning `Unsupported`. Huge pages are Linux-only; on Windows, `HugePageVec` routes to Strategy 3 (64-byte aligned heap allocation without requiring `SeLockMemoryPrivilege`).

---

### 1.7 LSTM Reset Semantics and State Clearing (DEC-03)

The C++ NAMcore `LSTMCell` constructor loads the initial hidden state `_xh` and
cell state `_c` directly from the model weights (`NAM/lstm.cpp:24-28`), and
`LSTM` does not override `DSP::Reset`; `DSP::Reset` (`NAM/dsp.cpp:133-140`)
calls `SetMaxBufferSize` (a no-op for the fixed-size LSTM) and, only when the
prewarm policy is enabled, `prewarm`. A C++ `Reset` **without prewarm** therefore
preserves the file-loaded `_xh`/`_c` and the input delay slots.

Rust intentionally diverges: `LstmLayer::reset_states`
([`src/models/lstm/layer.rs`](../src/models/lstm/layer.rs)) always zeroes the
hidden state, cell state, cell error, and gate scratch, so a Rust
`NamModel::reset` returns the LSTM to a fully cleared condition even when
`prewarm_on_reset == false` (via the family's `reset_states` zeroing, invoked
by the default `reset` clearing phase in [`src/models/mod.rs`](../src/models/mod.rs);
LSTM keeps its state through `reset_states` rather than a dedicated
`clear_state` override).

**Decision (DEC-03):** keep the Rust clean-reset behaviour — a reset must clear
all temporal state — and do not replicate the C++ no-prewarm `_xh`/`_c`
retention unless explicitly required for strict legacy parity. While DEC-03
stands, LSTM is excluded from the reset-freshness matrix, because a Rust
reset-without-prewarm on an LSTM is deliberately **not** bit-equivalent to a
C++ reset-without-prewarm. If strict parity is later required, gate
`reset_states` behind the active prewarm flag and re-enable the 1×1×1
oracle test.

### 1.8 Pre-Warm State Cache (DEC-05)

The C++ reference caches the last written input sample of every WaveNet
convolution after the first stabilization and restores the delay lines from that
cache on later prewarms (`NAM/conv1d.cpp:151-161`,
`NAM/wavenet/model.cpp:740-777`). This avoids replaying the zero-feed, which is
the dominant cost there.

**Decision (DEC-05): do not port the cache.** Rust's WaveNet A1 already replaces
the zero-feed with a one-shot stationary backfill (`PREWARM` path in
[`src/models/wavenet/layer_array.rs`](../src/models/wavenet/layer_array.rs) and
[`src/models/wavenet/layer_array_dyn.rs`](../src/models/wavenet/layer_array_dyn.rs)),
so there is no expensive replay to skip; the clear phase dominates a warm reset.
The families with meaningful stabilization cost (A2: ≈ 1.4–1.9 ms; LSTM: ≈
9.0 ms at 48 kHz) would require a full-state snapshot and provenance-aware
invalidation, and the split `prewarm_reset`/`prewarm_step` contract already
amortizes that work without changing audio bits. Measurements, memory bounds and
the revisit criteria are recorded in [benchmarks.md](benchmarks.md#pre-warm-state-cache-characterization-dec-05).

---

## 2. Real-Time Safety & Concurrency Architecture

### Real-Time Invariants (Audio Thread Hot Path)

The audio thread operates under strict real-time guarantees:

- **Zero Allocations & Zero Deallocations:** No heap allocation (`Vec`, `Box`, `String`) or object drops inside `process()`.
- **Zero Blocking I/O & Locks:** Mutexes, condition variables, file access, and logging (`log::*`) are prohibited on the hot path. State anomalies are communicated via atomic bitmasks ([`RtStatusFlags`](../src/common/spsc/status.rs)).
- **Panic-Free Operation:** Bounds checks are statically structured or asserted off-RT.
- **Low-Overhead Telemetry:** Direct read of the CPU cycle counter ([`common::tsc`](../src/common/tsc.rs): RDTSC on x86_64, the generic timer `CNTVCT_EL0` calibrated from `CNTFRQ_EL0` on aarch64) replaces `Instant::now()` (vDSO syscall) for low-cost profiling without kernel jitter. On `aarch64-pc-windows-msvc`, `CNTFRQ_EL0`/`CNTVCT_EL0` access is validated via a Vectored Exception Handler (`AddVectoredExceptionHandler`) probe during `calibrate_tsc()`; if user-mode EL0 timer reads trap, `TSC_MULT` remains `0` and `rdtsc_nanos()` uses `std::time::Instant` (`QPC`) directly without touching `read_counter()` in the hot-path.
- **Cache-Line Isolation:** SPSC communication structures are aligned to 128 bytes (`#[repr(align(128))]`) to prevent multi-core false sharing between audio and control threads.

### Host Hardening (Linux and macOS RT)

When real-time host hardening is enabled (via the `rt-hardening` feature), the
engine exposes a host-agnostic bring-up API under
[`src/rt_hardening/`](../src/rt_hardening/) — never enabled by default and never
naming a specific host or sibling project. The module is split by OS and compiled
only on Linux and macOS (`#[cfg(all(feature = "rt-hardening", any(target_os = "linux", target_os = "macos")))]`);
on Windows, `rt-hardening` is a compile-time no-op (`GAP`: no `mlock`, `SCHED_FIFO`, or MMCSS).
No affinity or `SCHED_FIFO` symbol is exposed on macOS.

#### Linux

- **Scheduling:** `SCHED_FIFO` promotion plus IRQ-aware CPU affinity. The
  optimal core is chosen by `select_cpu_with_source` /
  `select_optimal_cpu_with_receipt` (sysfs topology, `isolcpus`, `nohz_full`,
  process cpuset and `/proc/interrupts` load) and returned as a typed
  `CpuSelectionReceipt` carrying the selected core and the derived housekeeping
  set.
- **Housekeeping confinement:** `apply_housekeeping_affinity` pins non-RT
  threads (control loops, I/O workers, host event loops) to the receipt's
  `housekeeping_cpus`, keeping scheduler/IRQ noise off the dedicated core;
  `pin_current_thread` offers the same pinning with a typed `PinThreadError`.
- **Bounded CPU-list parsing (DEC-04):** every parser of external CPU lists
  (`rt_hardening::affinity::parse_cpu_list`,
  `testing::qa::pick_core::parse_cpu_list` and
  `testing::host::rt_env::parse_cpu_ranges`) expands at most `CPU_SETSIZE`
  entries from at most 64 KiB of input, and rejects ids outside
  `[0, CPU_SETSIZE)`. The bound follows the `cpu_set_t` contract already
  enforced by `pin_current_thread`; an oversized or out-of-contract list is
  rejected as a whole (never partially applied) and exposed through the
  additive `try_parse_*` / `CpuListError` API. Malformed tokens remain
  skipped, but never fabricate CPU 0.
- **PMU telemetry:** `testing::host::pmu` obtains `perf_event_open` from the
  libc syscall constant for the compiled architecture and reports a typed
  unavailability reason when opening, `ioctl` or a counter read fails. A failed
  counter is never rendered as a valid `(0, 0)` sample.
- **Memory Locking:** `mlockall(MCL_CURRENT | MCL_FUTURE)` to eliminate page faults.
- **Power Management:** PM-QoS lock (`/dev/cpu_dma_latency`) prevents CPU deep C-state sleep transitions.
- **Kernel Spikes:** THP compaction spikes are disabled via `prctl(PR_SET_THP_DISABLE)`.

#### macOS

The macOS surface follows the XNU real-time contract and the design recorded in
[`docs/rt-macos-adr.md`](rt-macos-adr.md):

- **QoS:** `pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0)`.
- **Time Constraint:** `thread_policy_set(THREAD_TIME_CONSTRAINT_POLICY)` with
  period, computation and constraint derived from `buffer_frames`/`sample_rate`
  through `mach_timebase_info`; `compute_thread_timing` is the pure, tested
  conversion.
- **Memory Locking:** `mlock_region` (`libc::mlock`) for bounded host-owned
  model/scratch regions (`mlockall_current` is omitted on macOS until
  `_mlockall` is verified on an Apple host).
- **Audio Workgroups:** `join_audio_workgroup` joins the calling thread to a
  host-supplied `os_workgroup_t` and returns an RAII guard; CoreAudio is never
  linked or referenced by the crate.
- **Denormals:** `FPCR.FZ` via `set_ftz_daz` (x86_64 macOS uses MXCSR).
- **Absent by design:** CPU affinity, `SCHED_FIFO`, PM-QoS and THP do not exist
  in the XNU contract.

##### macOS Link Flags

`.cargo/config.toml` scopes macOS flags under `cfg(target_os = "macos")` so
Linux and aarch64 builds do not inherit them. The active flag is
`-Wl,-dead_strip`. `-Wl,-bind_at_load` was removed because `rust-lld -flavor darwin`
reports it as not yet implemented and it is deprecated in modern Apple `ld-prime`
without verified benefit on a real macOS host. The crate cross-build
(`cargo build --lib --target aarch64-apple-darwin --features rt-hardening`) is
green; a full executable link is exercised on the `macos-arm64` CI runner.

#### CPU Isolation (generic Linux RT guidance)

Any host embedding the engine benefits from excluding one core from the
scheduler, IRQ delivery and the periodic tick so the audio thread owns it
exclusively. The kernel's own documentation is the reference:
`Documentation/admin-guide/kernel-parameters.txt` (`isolcpus=`,
`nohz_full=`, `rcu_nocbs=`, `irqaffinity=`), `Documentation/timers/no_hz.rst`
and `Documentation/admin-guide/pm/`.

##### Recommended Kernel Boot Command Line (`/etc/default/grub`)

A representative production boot line for a core pair (dedicated audio core 8, SMT sibling 9 kept offline) on a 16-thread CPU (e.g. 8 cores / 16 threads) is:

```text
isolcpus=managed_irq,domain,8,9 nohz_full=8,9 rcu_nocbs=8,9 irqaffinity=0-7,10-15 nmi_watchdog=0 skew_tick=1
```

Parameter breakdown:

- `isolcpus=managed_irq,domain,8,9`: Removes cores 8 and 9 from general Linux scheduler load-balancing domains (`domain`) and prevents managed interrupt request distribution (`managed_irq`) from assigning device IRQs to these cores.
- `nohz_full=8,9`: Enables full tickless kernel execution on cores 8 and 9. When only one runnable task executes on an isolated core, the periodic timer tick interrupt is suspended, eliminating scheduling jitter.
- `rcu_nocbs=8,9`: Offloads Read-Copy-Update (RCU) callback invocations from cores 8 and 9 to housekeeping cores, eliminating kernel RCU softirq preemption on the audio core.
- `irqaffinity=0-7,10-15`: Specifies the default hardware interrupt mask, directing all hardware device IRQs (timers, disk controllers, network, GPUs) to housekeeping cores (0-7, 10-15).
- `nmi_watchdog=0`: Disables Non-Maskable Interrupt (NMI) watchdog periodic ticks across all cores, avoiding periodic ~1 Hz hardware interruptions.
- `skew_tick=1`: Skews the timer tick alignment across cores to prevent simultaneous tick handling bursts across shared cache levels.

##### Runtime Host Calibration & Isolation Commands

Beyond the boot line, execute the following runtime configuration before running real-time workloads or microbenchmarks:

```bash
# 1. Take the SMT sibling thread offline to eliminate hyperthreading contention:
echo 0 | sudo tee /sys/devices/system/cpu/cpu9/online

# 2. Lock CPU frequency governor to 'performance' (prevents DVFS transition latency):
echo performance | sudo tee /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor

# 3. Disable CPU frequency boost/turbo (ensures repeatable clocks without thermal throttling):
echo 0 | sudo tee /sys/devices/system/cpu/cpufreq/boost

# 4. Set default IRQ affinity mask (fcff masks cores 8 and 9 on a 16-core topology):
echo fcff | sudo tee /proc/irq/default_smp_affinity
for irq in /proc/irq/[0-9]*/smp_affinity_list; do
    [ -f "$irq" ] && echo 0-7,10-15 | sudo tee "$irq" >/dev/null 2>&1 || true
done

# 5. Allow PMU counter access for IPC and microbenchmark telemetry without root:
echo 1 | sudo tee /proc/sys/kernel/perf_event_paranoid

# 6. Ensure real-time priority and locked memory limits are configured:
ulimit -r 95
ulimit -l unlimited
```

##### Process Invocation Wrapper

To execute workloads or microbenchmarks on the dedicated isolated core with real-time priority:

```bash
# SCHED_FIFO priority 80 pinned strictly to isolated core 8:
chrt -f 80 taskset -c <isolated-cpu> <command>
```

Note that `nohz_full` only removes the tick while a single runnable task occupies the
core; syscalls issued *from* the isolated core reintroduce noise, and
firmware SMIs (System Management Interrupts) are an independent, kernel-invisible source. Attribute any
residual tail latency with the kernel's own tracers (`rtla osnoise`,
`rtla timerlat`, and the `hwlat` tracer for SMIs) before attempting to
optimize application code.

---

### 2.1 Garbage Collection Cascade (GC Pipeline)

Deallocating retired models, impulse responses, or resamplers (~MBs) directly on the audio thread introduces catastrophic latency spikes. The Garbage Collection pipeline ([`src/common/spsc/gc.rs`](../src/common/spsc/gc.rs)) routes retired resources off the audio thread through a 3-tier cascade:

```mermaid
graph LR
    RT[RT Audio Thread] -->|1. Try Push| T1["Tier 1: SPSC Queue (rtrb)"]
    T1 -->|Success| OFF[Control Thread Drain]
    T1 -->|Full| T2["Tier 2: Contingency Parking Lot (16 slots)"]
    T2 -->|Next Callback Flush| T1
    T2 -->|Full| T3["Tier 3: Atomic Overflow Buffer"]
    T3 -->|Signal Latch| OFF
```

1. **Tier 1 — SPSC Channel:** Fast-path lock-free ring (`rtrb`).
2. **Tier 2 — Parking Lot:** Fixed 16-slot array (`[Option<GcItem>; 16]`) owned by the RT producer. Automatically flushed to Tier 1 whenever capacity frees up.
3. **Tier 3 — Overflow Buffer:** Fixed slot pool of inline `UnsafeCell<MaybeUninit<GcItem>>` entries synchronized by atomic state (`SLOT_EMPTY`..`SLOT_DRAINING`) without overwriting occupied slots, setting `RT_STATUS_GC_TIER3` (and `RT_STATUS_GC_OVERFLOW` + `discarded_total` when full).

The shared [`flush_gc_parking_lot()`](../src/common/spsc/gc.rs) helper bounds each callback sweep to the 16 slots, retries parked items while the SPSC has capacity, and clears the conservative dirty latch once the lot is empty. It never drops an item on the real-time thread.

The control thread may drain the SPSC channel and overflow buffer periodically through [`drain_gc_channels()`](../src/common/spsc/gc.rs), using a separate empty parking lot. The live, non-atomic RT parking lot is transferred and drained through the same function only after all RT producers have stopped, such as during shutdown.

---

### 2.2 Structural Swap Scheduler (`common::spsc::swap`)

Dynamic changes to off-RT resources (model switching, IR loading, resampler reconfiguration) are governed by the generic structural swap protocol ([`src/common/spsc/swap.rs`](../src/common/spsc/swap.rs)):

- **Phase 0 — Deferred Resolution:** Resolves commands parked by the previous callback. Stale or superseded requests are discarded directly into the GC sink.
- **Phase 1 — Bounded Drain & Coalescing:** Drains new commands up to `SwapTunables::pops_per_callback`. Commands sharing the same coalesce key collapse to the latest one (latest-wins); scalar parameters apply inline.
- **Phase 2 — Budgeted Apply or Park:** Applies up to `SwapTunables::swaps_per_callback` structural swaps. Excess swaps park in a single deferred slot for Phase 0 resolution in the next callback.
- **Core Components:**
  - `RtSwapDrain`: Per-channel swap receiver and deferred slot manager.
  - `SwapBudget`: Shared per-callback swap allowance.
  - `GcSink`: Encapsulates the 3-tier GC cascade dependencies.

### 2.3 ADR: Latency Telemetry Resolution vs. Runtime Cache Footprint

**Context:**
NeuralAmpModeler-rs tracks callback latency distributions via atomic, lock-free telemetry structures defined in [`src/dsp/telemetry.rs`](../src/dsp/telemetry.rs):

- **`LatencyHistogram`**: 256-bin log-linear histogram (32 octaves × 8 sub-bins, HdrHistogram style). Size: 2176 bytes (`align(128)`, 34 cache lines). Bounded relative error $\le 12.5\%$, so `p50 \ne p99` is observable. It is the only histogram in the crate; the former 32-bin power-of-two `AtomicHistogram` (384 bytes, up to 100 % quantization error) was removed in 5.0.0.

**Options Evaluated:**

- **Option A (Selected):** Store `LatencyHistogram` directly in `RtStatusFlags.latency_hist`. Adds 2 KiB of atomic counters (+1792 B over the former 384 B histogram) to the shared status block.
- **Option B (Rejected):** Retain the coarse power-of-two histogram in `RtStatusFlags` for production telemetry and reserve `LatencyHistogram` for verification suites. This kept two resolutions and two histogram APIs for the same measurement.
- **Option C:** Option A combined with explicit `size_of` reporting and telemetry overhead gates.

**Decision & Rationale (Option A):**

1. **Single Measurement Resolution:** Production health checks and qualification gates now read the same percentile semantics. Mixing a 100 %-error histogram with a 12.5 %-error one produced reports that could not be compared directly.
2. **Bounded Footprint Cost:** The increase is 28 additional cache lines on the shared status block, touched only by the `record()` call of the RT callback (one `lzcnt` + `shr` + `fetch_add`); the status block's capture-, playback-, and main-owned fields remain on distinct cache lines.
3. **Layout Invariants Preserved:** The histogram stays `align(128)` and the field offsets and cache-line isolation are still verified in [`status_test.rs`](../src/common/spsc/status_test.rs).

---

## 3. Module Structure & Feature Flags

### Layered Architecture

NeuralAmpModeler-rs separates the host-agnostic DSP core into distinct architectural layers:

| Layer            | Path                | Responsibility                                                                                                                                                                                                                                         |
|:---------------- |:------------------- |:------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| **Common**       | `src/common/`       | Diagnostics, error codes, lock-free SPSC primitives, panic hooks, and parameter models.                                                                                                                                                                |
| **Arch**         | `src/arch/`         | Intrinsic surface: native x86_64 re-export, NEON implementation of AVX2/FMA/F16C on aarch64.                                                                                                                                                           |
| **Math**         | `src/math/`         | SIMD kernels (AVX2/AVX-512), `SimdMath` dispatch, activations, matrix math, and aligned vectors.                                                                                                                                                       |
| **Models**       | `src/models/`       | Neural network architectures: WaveNet (A1/A2), LSTM, ConvNet, Linear, and Containers.                                                                                                                                                                  |
| **DSP Core**     | `src/dsp/`          | Pipeline stages, native polyphase resampler, bounded streaming resample adapter (`StreamingResampleBuffer`), Schmitt and musical noise gates (`MusicalNoiseGate`), dBu/LUFS model calibration, oversampling, cabsim convolution, and adaptive compute. |
| **Loader**       | `src/loader/`       | `.nam` (JSON) and `.namb` (binary) parsers, topology detection, weight unpackers, and builders.                                                                                                                                                        |
| **RT Hardening** | `src/rt_hardening/` | Optional real-time host tuning (Linux `mlockall`/`SCHED_FIFO`/affinity/PM-QoS; macOS QoS/time constraint/`mlock_region`/workgroups).                                                                                                                   |
| **Testing**      | `src/testing/`      | Off-RT perceptual metrics, spectral analysis, and reference oracles (gated behind `testing`).                                                                                                                                                          |

```mermaid
graph TD
    subgraph Engine ["NeuralAmpModeler-rs (Core DSP)"]
        Common["src/common/"]
        Math["src/math/"]
        Models["src/models/"]
        Loader["src/loader/"]
        DSP["src/dsp/"]
    end

    Host["Downstream Application / Host"] --> Common
    Host --> DSP
    DSP --> Models
    DSP --> Math
    Loader --> Models
```

### Feature Flags

| Feature                  | Default | Description                                                                                                                                                                                                       |
|:------------------------ |:------- |:----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **`testing`**            | No      | Exposes off-RT test utilities, signal generators, perceptual metrics, reference oracles and explicitly armed diagnostics. It does **not** change the production crash path, gate state or audio output by itself. |
| **`heap-audit`**         | No      | Activates allocation-tracking hooks for automated zero-allocation hot-path validation.                                                                                                                            |
| **`pinned`**             | No      | Compiles the operator-only pinned long-test targets (`tests/rt_pinned.rs`, `tests/soak_pinned.rs`). Enabled only by `utils/tests-long.sh`/`utils/tests-quick.sh`, never a public production feature.              |
| **`fft-radix4-planner`** | No      | Exposes Radix-4 DIT FFT execution planning benchmark routines.                                                                                                                                                    |
| **`avx512`**             | No      | Compiles research/benchmarking AVX-512 upward dispatch kernels (omitted from default binaries).                                                                                                                   |
| **`rt-hardening`**       | No      | Enables real-time process hardening (Linux `mlockall`/`SCHED_FIFO`/core pinning/PM-QoS; macOS QoS/time constraint/`mlock_region`/Audio Workgroups).                                                               |
| **`on-demand`**          | No      | Developer-only fixture generation and profiling harnesses (never enabled by CI or QA runners).                                                                                                                    |

#### Feature isolation contract

Enabling `testing` in a consumer build unifies the feature into the engine and
exposes additional off-RT APIs, but it must not silently alter production
behaviour:

- **Crash path.** Only a `cfg(test)` build of the engine itself redirects
  `crash_directory()` to `CARGO_TARGET_TMPDIR`/`target/test_crashes`. A
  consumer (including an integration test) that enables `testing` keeps the
  real `$HOME/.cache/neural-amp-modeler-rs` (POSIX) or `%LOCALAPPDATA%` path.
  Tests that need an isolated directory set the explicit `NAM_CRASH_DIR`
  override. Covered by `tests/feature_surface.rs`.
- **Gate override.** `dsp::pipeline::DISABLE_GATE` exists under `testing` but is
  `false` until a caller stores `true`; the input stage only consults it when
  the feature is compiled in. A downstream host may gate its own
  `NAM_DISABLE_GATE` environment switch behind a testing feature, so release
  builds do not arm it.
- **A2 capture.** `WaveNetA2Dyn::enable_diagnostics` allocates and arms the
  dump explicitly; `DiagnosticState::default()` has no active dump, so enabling
  the feature alone keeps the processing loop inert.
- **Heap audit** is a separate feature and does not imply `testing`; the
  `testing` feature never enables allocation tracking by itself.

---

## 4. DSP Signal Chain & Processing Pipeline

### Audio Processing Flow

```text
Host Input Audio (Sample Rate: Nk Hz)
    │
    ▼ Gate FSM: Noise Gate Hysteresis + SIMD Linear Ramp
    ▼ Input Gain Stage (SIMD) + Silence Bypass Fast-Path
    │
    ▼ Input Resampler: NamResampler (Nk Hz → 48 kHz)
    │
    ▼ Neural Inference: NamModel::process / PlanarRoute (48 kHz)
    │   [Optional 2×/4× Half-Band Oversampling]
    │   [Adaptive Compute Complexity Scaling]
    ▼ Output Resampler: NamResampler (48 kHz → Nk Hz)
    │
    ▼ Output Gain Stage (SIMD) + Non-Finite Sanitization & Mono Mirroring
    │
    ▼ CabSim IR Convolution (UPOLS Frequency-Domain FIR, Optional Bypass)
    │
Host Output Audio (Sample Rate: Nk Hz)
```

### 4.0 Host-Agnostic Planar Multichannel Route (`PlanarRoute`)

For callers driving arbitrary coupled topologies `(in_channels, out_channels)` within `1..=MAX_PLANAR_CHANNELS` (`16`), [`PlanarRoute`](../src/dsp/pipeline/planar.rs) separates off-RT allocation from zero-allocation real-time execution:

- **Off-RT Sizing:** `PlanarRoute::new` pre-allocates channel pointer tables (`usize` addresses), per-channel oversampling engines (`OversampleFactor::Off|X2|X4`), and oversampled planar scratch buffers for `max_frames * os_factor`. `PlanarRoute::prepare_model` validates geometry and sizes variable-block engines (such as `SequentialModel::max_process_frames`) for the full oversampled block ceiling (`max_frames * os_factor`), plus validates uniform submodel channel widths across `ContainerModel` and `SequentialModel` stages.
- **Zero-Alloc RT Execution:** `process_planar` (disjoint input/output planes) and `process_planar_in_place` (exact per-index aliasing) invoke [`NamModel::process_raw`](../src/models/model_trait.rs) directly with zero heap allocations, locks, or I/O. Missing planes, oversized frame counts (`> max_frames` or `> max_process_frames()`), or mismatched model topologies fail closed before advancing temporal state, zeroing writable output planes and latching `RT_STATUS_HOST_CONTRACT_VIOLATION`. Surplus output planes beyond `out_channels` are unconditionally zero-filled so stale samples are never exposed.
- **Explicit Dual-Mono Separation:** `PlanarRoute::process_dual_mono` remains an explicit route for independent `1→1` left/right instances (never conflated with coupled `1→2` / `2→1` / `2→2` / `N→M` models), while the stereo pipeline (`routing.rs`, `inference.rs`, `capture.rs`) natively handles coupled `(1, 2)`, `(2, 1)`, and `(2, 2)` topologies cleanly even when `*ctx.process_mono` is true on `(1, 2)` inputs.

### 4.1 Native Polyphase Sinc Resampler (`NamResampler`)

Neural networks are trained at a fixed 48 kHz sample rate. When the host runs at a different rate, the engine converts sample rates using a native polyphase sinc resampler ([`src/dsp/resampler/mod.rs`](../src/dsp/resampler/mod.rs)):

- **Filter Topology:** 256 phases × 64 taps Kaiser-windowed sinc ($\beta=12$).
- **Minimum-Phase Transformation:** Employs real cepstrum f64 FFT transformation to concentrate filter energy into the shortest possible delay, completely eliminating pre-ringing in real-time monitoring.
- **Linear-Phase Mode:** `NamResampler::new_linear()` is provided for offline rendering workflows where linear phase is required.
- **Native Rate Bypass:** When host sample rate equals 48 kHz, samples pass through with zero convolution overhead.
- **Bounded Streaming Adapter (`StreamingResampleBuffer`):** [`src/dsp/resampling/streaming_adapter.rs`](../src/dsp/resampling/streaming_adapter.rs) wraps fractional host-to-model rate conversion (`SampleFifo`-backed input, model, and output queues) behind strict output cardinality (`real + padded == written`), pre-allocating bounded buffers at construction so both `process()` and granular `push_input`/`drain_model_samples`/`push_model_output`/`pull_output` calls run allocation-free on the real-time thread.

### 4.2 Noise Gate FSM & Musical Expander

- **Schmitt Trigger Gate (`dsp::gate`):** The pipeline noise gate ([`src/dsp/gate.rs`](../src/dsp/gate.rs)) employs a Schmitt trigger with independent opening and closing thresholds to prevent chattering at noise floor boundaries, applying vectorized linear ramping for smooth gain transitions.
- **Musical Noise Gate (`dsp::musical_gate`):** [`MusicalNoiseGate`](../src/dsp/musical_gate.rs) provides a reference-compatible quadratic downward expander matching `AudioDSPTools/dsp/NoiseGate` (`10 ms` RMS envelope, `0.1` quadratic gain-reduction ratio, `5 ms` attack, `10 ms` hold, `50 ms` release, `-120.0 dB` floor). Units and calibration (offline measurement, `cargo run --example dsp_algorithm_metrics --features testing`): the `0.1` coefficient is applied to the tracked level in power dB, `gr = -0.1 · (L - T)²`, and the gain is `10^(gr/10)` as in `AudioDSPTools/dsp/NoiseGate.cpp` (`_DBToLevel`), so the steady-state slope in amplitude dB is `-0.2 · (L - T)²`. With `T = -60 dB` at calibration +0 dB the steady gain is `-80.0 dB` at `-80 dB` input and `-39.1 dB` at `-80 dB` input with calibration +6 dB, which shifts the effective threshold to `-66 dB`; the absolute error against the law stays below `3.3 · 10⁻⁴ dB`. The maximum gain reduction is `-0.1 · (-120 - T)²` (`-360 dB` power at `T = -60 dB`), reached through the `-120 dB` loudness clamp, not a finite gain floor. The `attack_to_90pct_depth_ms` (`0.5 ms`) and `release_to_90pct_depth_ms` (`152 ms`) metrics at calibration +0 dB measure the complete chain; they do not equal the nominal `5 ms` open and `50 ms` close slews, which apply across the full `[max_gr, 0]` range. Sample-rate constants are precomputed off the per-sample loop in `prepare()`, and hot-path `log10`/`10^x` evaluations use exact-range IEEE-754 bit reduction and Horner polynomials with zero `libm` calls, locks, or allocations.
- **Unified Noise Gate (`dsp::noise_gate`):** [`UnifiedNoiseGate`](../src/dsp/noise_gate.rs) consolidates three host-facing personalities: `ModernMusical` (90 Hz second-order Butterworth sidechain HPF in `f64` TDF-II, true linked stereo `max(l², r²)`, 5 dB hysteresis, 6 dB soft-knee, configurable ratio (convention below), millisecond attack/hold/release and a pre-allocated gain-envelope delay line for `latency_align_samples`), `EcoSilence` (sample-rate invariant hold/fade times, cosine fade-in, `should_skip_inference()` and `just_reopened()` cleanup hint) and `LegacyNamPlugin` (bit-exact delegation to `MusicalNoiseGate`). dB conversion uses pure IEEE-754 `fast_log2_f32` / `fast_exp2_f32` polynomials, keeping the hot path free of `libm`, locks and allocations.

**`ModernMusical` ratio convention:** below the knee, `expander_gr_db` applies the gain-computer form `gr = (1 - 1/R) · (L - T)` (`src/dsp/noise_gate.rs`), so the output level slope below the knee is `2 - 1/R`, not `R`. At the default `R = 2.0` the slope is `1.5`, not `2.0`. Offline measurement: steady gain `-10.0 dB` at `-80 dB` input and `-0.375 dB` at `-60 dB` input (calibration +0 dB), with `|error|` against the convention at most `1.6 · 10⁻⁴ dB` for inputs below `-63 dB`. `set_ratio` values must be read with this convention; a ratio of `R` does not produce an `R:1` expansion.

**Zero-input model offset:** some trained models carry a large constant offset in their zero-input response (the reference C++ renderer reproduces it sample-constantly from sample 0, so it is model content, not a parity deviation). The gate is born Open (unity gain, steady), so the first blocks deliver that offset unattenuated and `RT_STATUS_HAS_CLIPPED` fires truthfully at unity gain; once sustained silent input closes the gate, the output mutes to zero without flagging. Clipping-flag observation point: with a steady gate the detection runs on the post-gate (fused) signal, i.e. the delivered sample; while the gate is fading it runs on the pre-gate signal before the fade ramp is applied. See [`apply_output_stage`](../src/dsp/pipeline/stages/output.rs), [`RT_STATUS_HAS_CLIPPED`](../src/common/spsc/status.rs), and the locked behavioral proof [`tests/models/dc_offset_clipping_proof.rs`](https://github.com/fabiohl/NeuralAmpModeler-rs/blob/main/tests/models/dc_offset_clipping_proof.rs).

### 4.2.1 Input Calibration & Output Level Modes (`dsp::calibration`)

Amp model gain staging is modeled in [`src/dsp/calibration.rs`](../src/dsp/calibration.rs) without synthesizing missing model metadata:

- **`ModelCalibrationMeta`:** RT-safe (`Copy`, zero-allocation) snapshot of `input_level_dbu`, `output_level_dbu`, and `loudness` extracted from [`LoadedModelPair`](../src/loader/loaded_model_pair.rs) and bounded to physically plausible limits (`[-60.0, 60.0]` dBu and `[-120.0, 60.0]` dB).
- **`OutputMode`:** Selects `Raw` (`0.0 dB` compensation), `Normalized` (default, targets `TARGET_LOUDNESS_DB = -18.0` dB using model `loudness`), or `Calibrated` (scales output relative to `input_calibration_level_dbu`, default `DEFAULT_CALIBRATION_DBU = 12.0` dBu, using model `output_level_dbu`).
- **`compute_calibration_gains`:** Evaluates linear `(input_mult, output_mult)` multipliers in `f64` precision; absent metadata fields contribute `0.0 dB` (`1.0x`) rather than fabricating defaults.

### 4.2.2 Signal Conditioning: Gain Staging, DC Blocking and Output Protection

The engine exposes host-agnostic primitives that every consumer composes in the same order:

```text
input → trim → calibration → gate → model → cabinet/IR → DC blocker
      → output calibration → output trim → output limiter
```

- **`ParamSmoother` (`dsp::smoother`):** one-pole, `f64` accumulator, configured explicitly per caller (`ParamSmoother::new`, ~20 Hz recommended for gains), with snap-below-threshold. Hosts use four instances (`input_gain`, `output_gain`, `cal_in`, `cal_out`) so runtime automation and model swaps are click-free. The gate detector is always placed after the user trim and before calibration.
- **`DcBlocker` (`dsp::dc_blocker`):** 5 Hz TDF-II high-pass in `f64`. It is allocation-free and state-resettable; hosts insert it after the cabinet/IR and before output calibration so the limiter never spends headroom on DC.
- **`OutputLimiter` (`dsp::limiter`):** zero-latency `Clamp` and residual-ADAA `SoftClip`, plus a 4× look-ahead `TruePeak` policy. `TruePeak` is the only policy with latency (`latency_samples()`), and hosts that enable it must add that value to their published PDC. `Off` is a true no-op for bit-exact reference playback.
- **`db_to_linear_fast` (`math::dsp::gain_lut`):** polynomial dB→linear conversion used on the hot path. No lookup table is used.

Recording taps must remain upstream of the output limiter: the limiter protects monitoring/DAC delivery, never the captured float stream.

### 4.3 Oversampling Engine (Anti-Aliasing)

Optional 2× or 4× oversampling ([`src/dsp/oversample.rs`](../src/dsp/oversample.rs)) suppresses aliasing from nonlinear neural activations:

- **Filter Design:** Half-band FIR filters (25 taps, Kaiser $\beta=12$, >100 dB stopband attenuation). The half-band property $h[2n] = 0$ ($n \neq D/2$) cuts MAC operations per sample in half.
- **RT Safety:** Filter buffers and delay lines are allocated during construction off-RT. Switching oversampling factors initiates an off-RT rebuild transferred via SPSC.
- **LSTM Recurrent Characteristic:** In recurrent architectures (LSTM), oversampling increases the discrete clock rate ($\Delta t = 1/f_s$), modulating the physical decay time window of recurrent states. Running oversampling with LSTMs is an intentional acoustic choice rather than a transparent anti-aliasing filter (see [docs/audio_fidelity_map.md](audio_fidelity_map.md) §3.2).

#### 4.3.1 Polyphase (SRI) Bank

The legacy rate-shifting path above runs the *dilated* graph at `M × fs`, which
introduces a tonal shift in every nonlinear model. The polyphase bank
([`src/dsp/oversample/sri.rs`](../src/dsp/oversample/sri.rs)) replaces it with
`M` **native** model instances running on the deinterleaved phase planes, which
is bit-identical to the dilated graph but free of the shift:

```text
upsample → deinterleave M phases → M × native model.process → reinterleave → downsample
```

- **Lockstep Invariant:** All `M` phases share the effective layer count, the
  adaptive crossfade ramp `(t_start, t_end)` and the recurrent history. A
  diverging phase would inject a carrier at `fs/M`, so every state fan-out
  (`reset`, `prewarm_step`, `set_effective_layers`, `inject_rt_status_rt`) is
  applied to every phase in lockstep.
- **Adaptive Crossfade:** `process_crossfade` upsamples **once** (preserving the
  half-band FIR delay-line state), runs the double-pass backup/rewind blend on
  every phase with the same ramp, and downsamples **once**. With
  `old_eff == new_eff` it degrades to a plain `process`.
- **Phase-Plane Transposition:** The `x4` kernels ([`src/dsp/oversample/kernels.rs`](../src/dsp/oversample/kernels.rs))
  transpose 16 interleaved samples at a time with a full 4×4 SIMD transpose
  (two 256-bit loads, four 128-bit unpack pairs, four lane-crossing 128-bit
  moves) and write each phase plane with contiguous 128-bit stores. The
  transposition is a pure permutation: the output is bit-identical to the
  scalar reference for every length, including the scalar tails.
- **Intelligent Bypass:** A `StaticModel::Linear` model is strictly linear and
  therefore aliasing-free: it keeps a single instance, bypasses oversampling
  and reports zero added latency even when `X2`/`X4` is requested.
- **Off-Path Parity:** The `Off` factor and the legacy rate-shifting path do
  not allocate, copy or dereference a bank, so the default configuration pays
  no cost for the feature.

### 4.4 Adaptive Compute (CPU Overload Protection)

To prevent audio dropouts (xruns) under severe CPU load, the Adaptive Compute FSM ([`src/dsp/adaptive.rs`](../src/dsp/adaptive.rs)) dynamically scales neural network complexity:

- **Hysteresis States:** `Full` $\leftrightarrow$ `Reduced` $\leftrightarrow$ `Minimal`. State changes require consecutive blocks exceeding execution budget thresholds (e.g. 70% and 85%).
- **Smooth Transition:** A 32 ms linear parameter crossfade blends outputs during structural adjustments.
- **Offline Rendering Bypass:** When offline rendering is active, Adaptive Compute is forced to `Off`, disabling all degradation and guaranteeing deterministic, maximum-quality output regardless of CPU load.
- **Slimmable Integration:** Drives runtime `A2-Full` $\to$ `A2-Lite` model degradation for slimmable containers.
- **Container Transition Protocol:** When the FSM selects a different `SlimmableContainer` member from the audio callback, the container does not run a child `reset()` (that allocates and may log for nested `Sequential` children). The off-RT `reset`/construction pre-sizes every member, and the RT path runs an explicit state machine on the family split-stabilization primitives: `prewarm_reset()` (zero-phase, zero-allocation) then one bounded `prewarm_step()` per host block, and only after convergence the 32 ms crossfade. Per-callback added work is bounded by the host block, so the crossfade is never used to hide prewarm. Requests during a blend are queued (no mid-blend index jump) and honored afterwards; a request back to the active member cancels preparation. No container member is replaced or dropped during a tier change, so the GC cascade is not involved.

### 4.5 IR CabSim: UPOLS Convolution Engine

The cabsim stage convolves model output with speaker cabinet impulse responses ([`src/dsp/cabsim/conv.rs`](../src/dsp/cabsim/conv.rs)):

- **Algorithm:** Uniform-Partitioned Overlap-Save (UPOLS) in the frequency domain. Partition size matches the audio block size.
- **Frequency Delay Line (FDL):** Pre-allocated circular buffer of input spectra, convolving all partitions in the frequency domain before an inverse FFT.
- **Release-Safe Block Contract:** `ConvEngine::process()` verifies in both debug and release builds that input and output slices meet or exceed `partition_size`. If a sub-partition block is received, the engine safely clears the output buffer and signals `RT_STATUS_CABSIM_CONTRACT_VIOLATION` without panicking. Variable-block hosts buffer samples through `CabSimAdapter`.

### 4.5.1 IR Level Policies and Stereo IRs

`dsp::cabsim::IrLevelPolicy` is evaluated per channel over the full IR kernel:

| Policy                         | Gain law                                                                                                          |
| ------------------------------ | ----------------------------------------------------------------------------------------------------------------- |
| `LoudnessNormalized` (default) | continuous K-weighted energy normalized to the reference bandwidth (`IR_LEVEL_REFERENCE_BANDWIDTH_HZ = 48_000.0`) |
| `RmsNormalized`                | flat RMS over the kernel                                                                                          |
| `PeakNormalized`               | absolute peak → 1.0                                                                                               |
| `Preserved`                    | 1:1 WAV amplitude                                                                                                 |
| `LegacyNamPlugin`              | `10^(-18/20) * 48000 / fs`                                                                                        |

`CabSimLoadedIr::load_from_path` preserves stereo WAV channels (`samples_l` / `samples_r`) and applies the selected policy independently to each channel. Hosts that rebuild IRs on rate change must resample each channel before applying the policy.

### 4.6 Multichannel Processing Contract

Every model declares the channel geometry it accepts and produces. This mirrors
the C++ NAMcore `DSP::NumInputChannels()` / `DSP::NumOutputChannels()` contract
and is the single source of truth for all boundary code.

- **Declared geometry.** [`NamModel::num_input_channels`](../src/models/mod.rs)
  and [`NamModel::num_output_channels`](../src/models/mod.rs) return the counts
  fixed at load time. Defaults are `1` (mono); Linear, Sequential, Container,
  WaveNet A2 with `head_size > 1` and multi-array cascades override them. The
  declared geometry always equals the geometry the loader/C++ build for the same
  JSON.
- **`process()` interleaving.** The concrete `process(input, output)` entry
  point is mono-in and writes **frame-major interleaved** output
  (`output[f * C + c]`) when a model has `C > 1` output channels, matching the
  C++ reference. The frame count is `min(input.len(), output.len() / C)`.
- **Planar helpers.** `NamModel::process_multichannel(&[&[f32]], &mut [&mut [f32]])`
  and `process_multichannel_in_place(&mut [&mut [f32]])` take one plane per
  channel and return `Result<usize, NamErrorCode>` (the number of frames
  processed). They **fail closed**: fewer planes than the declared geometry
  returns `E2304` (`HostFormatContractViolation`) *before any pointer is
  dereferenced*. Surplus planes are ignored and the frame count is the minimum
  length across the **required** planes only. The in-place form requires at
  least `max(in, out)` planes.
- **Aliasing rules.** Exact in-place aliasing (`input == output`, or
  `input == planes[0]`) is supported: the boundary stages the input through a
  stack buffer (`src/models/plane_adapter.rs`) before writing, so no
  `&[f32]`/`&mut [f32]` pair is ever created over the same memory. **Partial
  overlap** (an input plane shifted into a destination plane) is a contract
  violation — it cannot be staged away — and is detected by a `debug_assert!`.
- **RT and allocation.** The planar helpers allocate nothing while the required
  channel counts are `<= 16`; larger geometries use a temporary heap pointer
  table (there is no artificial model channel cap). A2 heads emit their
  `head_size` interleaved channels from both `process()` and the planar helpers.
- **`head_scale`.** The model-level head scale multiplies the final output. The
  cascade applies it once to its final block; a single-array A2-Dynamic with
  `head_size > 1` carries it as the trailing weight and folds it into the
  per-channel head scale, so both paths scale identically.
- **Mono delivery contract.** When `process_mono` is active, the engine
  processes only the left channel but delivers a two-channel result: the output
  stage mirrors the *final* left samples into the right channel **after** output
  gain, gate fading, clipping detection and non-finite
  sanitization. Consequently `resamp_out_l == resamp_out_r` for the returned
  frames, and every direct consumer of the working buffers (recording, visual
  meters) observes the same signal the monitoring bridge delivers; `R` is never
  a stale pre-gain, pre-gate, cab-only or previous-block copy. In stereo the
  channels stay independent. Covered by
  [`pipeline_mono_contract_test.rs`](../src/dsp/pipeline/pipeline_mono_contract_test.rs)
  for normal and streaming entries, with and without cab-sim, gain,
  closed gate, sanitization and a stereo→mono transition. The monitoring bridge
  keeps its own L→R copy as part of its back-buffer publication protocol.

#### Multichannel & Topology API Evolution (NAMCore v0.6 Parity)

- **Multichannel Contract:** `NamModel::process_multichannel` / `process_multichannel_in_place` now return
  `Result<usize, NamErrorCode>` instead of `()`; under-sized plane sets return
  `E2304` instead of dereferencing null pointers.
- **Linear Model Trait Helpers:** The duplicate inherent `process_multichannel` /
  `process_multichannel_in_place` helpers on `LinearModel` were removed; callers
  use the `NamModel` trait methods (bring `NamModel` into scope).
- **A2 Dynamic Multi-Channel Head:** A single-array WaveNet A2-Dynamic with `head_size > 1` now emits
  `head_size` interleaved channels (previously silence) and reports
  `num_output_channels() == head_size` (previously `1`).
- **Raw Buffer In-Place Aliasing:** `NamModel::process_raw` and the Linear mono raw path now support exact
  in-place aliasing without undefined behaviour; partial overlap remains a
  documented contract violation.
- **Heterogeneous Slimmable Per-Array Slicing:** `allowed_channels` and `pending_slim_channel` are structured
  per-array (`Vec<Vec<usize>>` and `Option<Vec<usize>>`). Slicing functions operate per-array (`slice_wavenet_array` accepts
  `new_in_ch`, `new_ch`, `new_head`, and `slice_wavenet_model_per_array` accepts `targets: &[usize]`). Slicing strictly reduces
  channels; re-expanding above loaded full capacity requires cloning from retained full-model storage.
- **Union of Slimmable Breakpoints:** `SlimmableModel::slimmable_breakpoints` returns the sorted deduplicated union of
  fractional breakpoints ($i / n$) across all layer arrays.
- **Typed Loader Error Inspection:** `LoadError::code(&self) -> NamErrorCode` provides direct programmatic inspection of
  typed diagnostics without string pattern matching.
- **LSTM Multi-I/O Dynamic Support:** Added `input_size`, `in_channels`, and `out_channels` to `NamConfig` and `LstmTopology`;
  dynamic path routes multi-channel I/O with interleaved layout, strictly enforcing `input_size == in_channels` (failing with `E1316`).
- **ConvNet Multi-I/O & Grouped Convolutions:** Added `in_channels`, `out_channels`, and `groups` to ConvNet topology.
  Validates `in_channels % groups == 0` and `channels % groups == 0` (failing with `E1316`).
- **Typed Error Code E1316:** Introduced `NamErrorCode::InvalidFeatureTopology` (`E1316`) for structural feature violations
  (slimmable constraints, LSTM dimension mismatches, ConvNet groups mismatch).

### 4.7 Real-Time Stack, A2 Transition and Clock Contracts

This section records the evidence behind the remaining real-time boundaries.
It does not claim hardware stack sampling where none was performed.

- **WaveNet crossfade stack budget.** The two `buffer_start` snapshots used by
  the double-pass crossfade no longer live in the audio-callback frame. They
  are stored in caller-owned [`AdaptiveCompute`](../src/dsp/adaptive.rs) state
  and borrowed through `crossfade_scratch()`, removing 16 KiB of transient stack
  from every crossfade block. The only remaining crossfade-local scratch is the
  512-frame oversampled chunk (`new_chunk`, 2 KiB). The engine therefore leaves
  the callback frame small and does not prescribe a host stack size; the host
  remains responsible for the stack its audio thread provides (for example, one
  host prefaults 64 KiB in its benchmark gate while another's audio server owns
  the data-loop stack). The separate 16 KiB limit in
  the quality policy applies to the zero-allocation panic-report buffer, not to
  the whole callback.
  `adaptive_test::crossfade_stack_footprint_is_bounded_by_controller_state`
  pins the static footprint and rejects accidental reintroduction of the
  snapshots on the stack. A hardware stack high-water sampler is operator-only
  and remains a GAP; no value from another host is inferred.
- **A2 runtime weight updates and optional crossfade.** `update_weights`
  validates the complete stream and repacks every coefficient before the next
  sample; a successful call preserves history, cursors, addresses and block
  size, so the first sample after the change already uses the new weights. When
  a click-free transition is desired on mono `(1→1)` dynamic models without an
  embedded `condition_dsp`, `prepare_weight_crossfade_scratch` and
  `update_weights_crossfaded` perform a double-pass linear crossfade across a
  single block using pre-allocated scratch storage without heap allocation on
  the audio thread. On the reference host the measured full validation + repack
  cost is 0.4–2.0 µs per call for 161–1562 weights (release,
  `runtime_update_cost_probe`), far below the 1.33 ms block budget at 48 kHz/64
  frames.
- **Precomputed FiLM is block-constant.** `set_precomputed_modulation` applies
  one final scale/shift pair per feature and skips the condition projection; it
  is deliberately not equivalent to per-sample conditioning. The override
  survives processing and reset until `use_conditioned_modulation`. Runtime
  weight updates support FiLM, grouped convolutions, `mixin`, `l1x1`, and
  `head1x1` topologies atomically when the layout matches (rejecting mismatched
  layouts with `UnsupportedTopology`). Hosts must smooth precomputed modulation
  between blocks using their real frame count.
- **Memory and state introspection.** Allocation-free `memory_bytes()` methods
  report lower-bound heap usage across models, layers, DSP stages
  (`OversampleEngine`, `SriModelBank`, `MirroredBuffer`) and `AlignedVec`;
  allocator padding and third-party planner internals are excluded.
  `buffer_state_count()` on the model surfaces reports the retained streaming
  state slots used to size adaptive-crossfade scratch buffers off the audio
  thread.
- **Cycle clock fallback.** On x86-64 Linux the reference hosts call
  `calibrate_tsc()` once during startup, before the audio stream starts. The
  calibrated path performs no syscall; `TSC_MULT == 0` selects the `Instant`
  fallback, which is monotonic and stays continuous across a late calibration
  flip. Calibration anchors are published with Release/Acquire ordering.
  Tests cover calibrated, uncalibrated, overflow/wrap, monotonicity and the
  flip.
- **LSTM and FFT length checks stay in release.** Public `LstmLayerDyn::process`
  and the RFFT/FFT entry points use `assert!`/`assert_eq!` (not
  `debug_assert!`). Internal `process_unchecked` kernels are crate-private and
  only reached after the public boundary or the owning engine validated the
  exact lengths at construction. Short public inputs therefore panic before any
  unchecked offset is formed; valid calls stay panic-free. LSTM model kernels
  reach the layer through `LstmLayerDyn::process`; the cabsim and linear-FFT
  plan owners fix `n` at construction and call `process`/`process_inverse`
  (RFFT) or the crate-private `process_unchecked` only after their own length
  validation. No check was downgraded without an equivalent validated
  boundary.

---

## 5. WaveNet A2 Architecture

The WaveNet A2 format represents the next-generation architecture of Neural Amp Modeler (NeuralAmpModelerCore v0.5.2+). Its architectural provenance and design principles derive from the author's public presentation: <https://youtu.be/24FCS8tFHcE> (see cross-reference in [docs/cpp_parity_map.md](cpp_parity_map.md#40-provenance)).

### Fast-Path Engines

When an A2 model conforms to standard 23-layer fixed shapes, the loader routes execution to specialized fast-path kernels matching `NAM/wavenet/a2_fast.cpp`:

- **A2-Full (`WaveNetA2<8>`):** 8 channels, tap-major frame-tiled convolution ($T=4$ broadcast FMA), bit-exact with C++ reference.
- **A2-Lite (`WaveNetA2<3>`):** 3 channels, fully unrolled matrix-vector kernel.

### Dynamic & Cascade Engines

For models containing advanced features, execution routes to flexible runtime engines:

- **`WaveNetA2Dyn`:** Runtime-dimensioned convolution supporting arbitrary channel dimensions, bottleneck layers, FiLM modulation, grouped convolutions, and gating/blending activations.
- **`WaveNetA2Cascade`:** Chains multiple dynamic A2 arrays in series.
- **Slimmable Containers:** Pre-allocates both A2-Full and A2-Lite submodels in memory, enabling instantaneous zero-allocation swaps via the Adaptive Compute FSM with 32 ms crossfading.

### Slimmable Model Validation & Topology Invariants

Slimmable WaveNet models allow dynamic channel degradation. The loader enforces strict behavioral and topological parity with C++ NAMCore (`slimmable.cpp`):

- **Method Invariant:** The `slimmable.method` field is mandatory for any layer with slimmable metadata; currently only `"slice_channels_uniform"` is supported. Missing or invalid methods fail-closed with `NamErrorCode::InvalidFeatureTopology` (`E1316`).
- **Allowed Channels & Fixed Arrays:** If `kwargs` or `allowed_channels` is absent, channel breakpoints default to `[1..=channels]`. An explicit `allowed_channels: []` designates a fixed (non-slimmable) array. At least one layer array must have non-empty `allowed_channels`; models where all layers are fixed fail-closed with `E1316`.
- **Groups & Head Kernel Size:** All layer arrays in a slimmable model must satisfy `head_kernel_size == 1` and all convolution group parameters (`groups`, `groups_input`, `groups_input_mixin`, `layer1x1.groups`, `head1x1.groups`) must equal 1 (`slimmable.cpp:136-146`), failing with `E1316` otherwise.
- **Typed Loader Errors:** Topology and feature rejections carry structured `NamErrorCode` values via `LoadError::InvalidTopology { code, reason }`, exposed programmatically through `LoadError::code(&self) -> NamErrorCode` rather than string parsing.
- **Typed Loader Cause (additive):** `ModelLoader::load_detailed` (bytes and paths) returns a `LoadFailure` whose `error()`, `code()` and `Display` equal those of `ModelLoader::load`, and whose `cause()` exposes the `JsonError` or `ModelError` that the legacy variant does not carry. Nothing is read, prewarmed or logged twice.

*(Note: The flagship model `wavenet_a2_max.nam` achieves production×C++ parity (V1 SNR 135.90 dB, V2 SNR 135.97 dB); the former fail-closed guard `reject_wavenet_a2_max_class` was retired. See [docs/cpp_parity_map.md](cpp_parity_map.md) §4.3).*

---

## 6. Error Catalog & Diagnostics (`NamErrorCode`)

Typed error codes are defined in [`src/common/diagnostics/error_codes.rs`](../src/common/diagnostics/error_codes.rs).

| Range       | Domain                  | Status & Responsibility                                                                                                                                                                                                                                                                                                                                   |
|:----------- |:----------------------- |:--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **`E1xxx`** | Model Loading & Parsing | **Core Crate.** I/O errors, JSON/NAMB parsing, CRC32 checks, shape validation, and OOM limits.                                                                                                                                                                                                                                                            |
| **`E2xxx`** | Audio / DSP / Real-Time | **Reserved for Downstream Hosts**, with three pure DSP exceptions constructed by the core: `E2200` (`ResamplerBuildFailed` for invalid sample rates), `E2202` (`InvalidCabsimPartitionSize` for zero partition size), and `E2304` (`HostFormatContractViolation` when planar processing helpers receive fewer channel planes than declared by the model). |
| **`E3xxx`** | SPSC Communication      | **Core & Downstream.** Param queue overflow, GC ring status, and setup channel capacity validation (`E3103`, constructed by `setup_spsc` on zero capacity or `capacity * 4` overflow).                                                                                                                                                                    |
| **`E4xxx`** | Runtime / Host Control  | **Reserved for Downstream Hosts.** Gain parsing, CLI commands, IR file loading.                                                                                                                                                                                                                                                                           |
| **`E5xxx`** | System & Hardware       | **Core Crate.** `E5000` (Out of Memory), `E5001` (reserved, discontinued: no runtime `x86-64-v3` check).                                                                                                                                                                                                                                                  |

### Complete Error Code Reference

- **E1xxx (Model Loading):** `E1100` FILE_NOT_FOUND, `E1101` FILE_READ_ERROR, `E1102` UNKNOWN_EXTENSION, `E1200` NAM_JSON_PARSE_ERROR, `E1201` NAMB_CRC32_MISMATCH, `E1202` NAMB_INVALID_MAGIC, `E1203` NAMB_UNSUPPORTED_VERSION, `E1204` NAMB_TRUNCATED, `E1205` NAMB_CRC32_MISSING, `E1206` NAM_JSON_WEIGHTS_EXCEED_LIMIT, `E1207` NAM_JSON_TRAINING_TOO_LARGE, `E1208` NAM_JSON_TRAINING_TOO_DEEP, `E1209` NAM_JSON_SUBMODELS_EXCEED_LIMIT, `E1210` NAM_JSON_SUBMODELS_TOO_DEEP, `E1211` NAM_JSON_WEIGHT_NOT_FINITE, `E1212` NAMB_NON_FINITE_WEIGHT, `E1213` NAMB_INVALID_HEADER_FIELD, `E1214` NAM_JSON_INVALID_SAMPLE_RATE, `E1215` NAM_JSON_UNSUPPORTED_TOPOLOGY, `E1216` NAM_JSON_INVALID_VERSION_FORMAT, `E1217` NAM_JSON_UNSUPPORTED_VERSION, `E1218` NAM_JSON_UNSUPPORTED_MULTI_CHANNEL, `E1219` INVALID_METADATA, `E1220` NAM_JSON_INVALID_ENVELOPE, `E1221` NAM_JSON_UNKNOWN_ACTIVATION, `E1222` NAM_JSON_VALUE_EXCEEDS_LIMIT, `E1223` NAM_JSON_VALUE_TOO_DEEP, `E1300` UNSUPPORTED_ARCHITECTURE, `E1301` TOPOLOGY_DETECTION_FAILED, `E1302` WEIGHT_COUNT_MISMATCH, `E1303` MODEL_BUILD_FAILED, `E1304` MODEL_TOO_LARGE, `E1305` INVALID_MODEL_TOPOLOGY, `E1306` SEQUENTIAL_EMPTY_MODELS, `E1307` SEQUENTIAL_INCOMPLETE_CHILD, `E1308` SEQUENTIAL_CHANNEL_MISMATCH, `E1309` SEQUENTIAL_SAMPLE_RATE_MISMATCH, `E1310` SEQUENTIAL_TOP_LEVEL_WEIGHTS_NOT_EMPTY, `E1311` SEQUENTIAL_RECURSION_DEPTH_EXCEEDED, `E1312` LINEAR_INVALID_CHANNELS, `E1313` LINEAR_WEIGHT_COUNT_MISMATCH, `E1314` SEQUENTIAL_CHILDREN_EXCEED_LIMIT, `E1315` NAM_JSON_SAMPLE_RATE_MISMATCH, `E1316` INVALID_FEATURE_TOPOLOGY, `E1400` WAV_INVALID_FORMAT, `E1401` WAV_INVALID_FILE.
- **E2xxx (Audio / DSP):** `E2001` PROCESSING_OVERLOAD, `E2004` OS_SCRATCH_CAPACITY, `E2100` AUDIO_INIT_FAILED, `E2101` STREAM_ERROR, `E2111` PM_QOS_WRITE_FAILED, `E2112` PM_QOS_ACCESS_DENIED, `E2113` HW_SINK_PROBE_FAILED, `E2114` HW_SINK_PROBE_TIMEOUT, `E2115` HW_SINK_PROBE_TRUNCATED, `E2120` PAGE_SIZE_QUERY_FAILED, `E2130` HOST_LOG_QUIESCENCE_STALLED, `E2131` HOST_CALL_QUIESCENCE_STALLED, `E2200` RESAMPLER_BUILD_FAILED, `E2201` RESAMPLER_CHANNEL_FULL, `E2202` INVALID_CABSIM_PARTITION_SIZE, `E2300` RT_PRIORITY_DENIED, `E2301` CPU_AFFINITY_FAILED, `E2302` BACKEND_FAILURE, `E2303` RT_GET_SCHED_FAILED, `E2304` HOST_FORMAT_CONTRACT_VIOLATION, `E2305` NON_FINITE_INPUT_CONTAINED, `E2306` CPU_OUT_OF_BOUNDS, `E2307` RATE_MISMATCH, `E2308` RT_SCHED_FAILED.
- **E3xxx (SPSC):** `E3100` PARAM_CHANNEL_FULL, `E3101` GC_OVERFLOW, `E3102` GC_CORRUPTED, `E3103` INVALID_SPSC_CAPACITY, `E3104` SLIMMABLE_SLICE_FAILED, `E3105` SLIMMABLE_RESET_FAILED.
- **E4xxx (Runtime):** `E4100` INVALID_GAIN_VALUE, `E4101` UNKNOWN_COMMAND, `E4102` CTRL_C_HANDLER_FAILED, `E4103` IR_LOAD_FAILED.
- **E5xxx (System):** `E5000` OUT_OF_MEMORY; `E5001` UNSUPPORTED_CPU_ARCHITECTURE reserved and discontinued (x86-64-v3 is a compile-time guarantee, `src/lib.rs`).

### Public API & SemVer Decisions

The engine follows additive-first evolution. `LoadError` and `NamErrorCode`
are `#[non_exhaustive]`, so adding variants is a minor change; changing an
existing field, visibility, discriminant or wire name is breaking and requires
an explicit major-version decision. The compatibility audit established:

| Surface                                                                                               | Current contract                                                                                                                                                                                                                                                                                                   | Decision                                                                                                                                                                                                           |
|:----------------------------------------------------------------------------------------------------- |:------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |:------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `LoadError` legacy variants                                                                           | `UnsupportedArchitecture(String)`, `ModelTooLarge`, `NonFiniteWeights`, `ModelBuildFailed(String)`, `Internal(String)` keep their meaning and `NamErrorCode` mapping.                                                                                                                                              | **Kept.** Not removed or reshaped.                                                                                                                                                                                 |
| `LoadError` JSON classification                                                                       | Size/limit failures return `ModelTooLarge`; non-finite weights return `NonFiniteWeights`; topology/version failures return `UnsupportedArchitecture(String)`. These are the v4.0.0 variants and `Display` messages.                                                                                                | **Preserved.** Routing them through a new variant would change both match arms and `Display` for existing wildcard consumers. Structured `JsonError` causes remain reachable through the raw `parse_nam_json` API. |
| `LoadError::Namb(NambError)` / `Json(JsonError)` / `Wav(WavError)` / `InvalidMetadata(MetadataError)` | Typed causes already wrapped and preserved.                                                                                                                                                                                                                                                                        | **Kept.**                                                                                                                                                                                                          |
| `ModelLoader::load_detailed` / `LoadFailure`                                                          | Additive. Same classification as `load`; `cause()` exposes the discarded `JsonError` or `ModelError`, and `None` when the source was already reduced to text or a code. `ModelBuildFailed` keeps `E1303` while its `ModelError` cause retains the precise dispatcher code (for example `UnsupportedArchitecture`). | **Added.** Legacy `load`/`LoadError` unchanged.                                                                                                                                                                    |
| `parse_namb` / `anyhow`                                                                               | `parse_namb` returns `Result<NamModelData, NambError>` (the typed error is the public contract); `parse_namb_typed` was removed. `anyhow` is no longer a runtime dependency (dev-dependency only).                                                                                                                 | **Changed (5.0.0).** Model-level fallible APIs return `ModelError`.                                                                                                                                                |
| A2 enums `GatingMode` and `ActivationType`                                                            | Extensible public enums with serde wire names marked `#[non_exhaustive]`; `WeightsLayout` is `repr(u8)` with discriminants `0..=2` and non-renamed variant names.                                                                                                                                                  | **Changed (5.0.0).** Marked `#[non_exhaustive]` to protect SemVer compatibility across `5.x` minor releases; `WeightsLayout` discriminants remain pinned by tests.                                                 |
| `LogBuffer::new(0)`                                                                                   | Panics by contract (`capacity must be > 0`); zero capacity has no sensible FIFO meaning and a `Result` constructor would change the signature.                                                                                                                                                                     | **Kept as a documented panic**; not changed for convenience.                                                                                                                                                       |
| Downstream error ranges                                                                               | `E2xxx`–`E4xxx` are reserved for hosts; the core constructs only the documented DSP/SPSC constructor exceptions.                                                                                                                                                                                                   | **Kept.** Codes are not remapped.                                                                                                                                                                                  |
| Layout pins                                                                                           | `.namb` header is exactly 80 bytes (now a build-time assertion); `AlignedVec` is a 24-byte pointer/len/cap layout but that is an implementation detail, not a file or API contract.                                                                                                                                | **Pinned** the 80-byte file header; **not asserted** for `AlignedVec`.                                                                                                                                             |
| Effective sample-rate resolution failures                                                             | Collapsed into `ModelBuildFailed` (`E1303`), losing the typed cause.                                                                                                                                                                                                                                               | **Reclassified (5.0.0).** They surface as `InvalidTopology { code, reason }` carrying the original `NamErrorCode` (e.g. `E1309 SequentialSampleRateMismatch`); `code()` and the logged code match.                 |

Compatibility is exercised by `tests/public_api_compat.rs` (enum discriminants,
wire names, diagnostic codes, and the legacy `LoadError` match/`Display`
contract) and the loader tests that pin the returned variants.

### Crash Diagnostics & Cache Retention

In the event of an unhandled panic, the engine's panic hook ([`src/common/panic_hook.rs`](../src/common/panic_hook.rs)) generates a zero-allocation diagnostic dump using a stack-allocated buffer (`[u8; 4096]`) and writes it to `~/.cache/neural-amp-modeler-rs/crash-<timestamp>-<component>.txt` on POSIX, or `%LOCALAPPDATA%\neural-amp-modeler-rs\crashes\crash-<timestamp>-<component>.txt` (falling back to `%USERPROFILE%\.cache\neural-amp-modeler-rs`) on Windows. On a thread marked with `set_current_thread_realtime(true)` the hook performs no file I/O: it stores the rendered report in one of four pre-allocated slots (a full table is counted by `deferred_panic_reports_dropped`), and the host persists it with `flush_deferred_panic_reports()` from a non-RT thread. On a thread marked as real-time (`set_current_thread_realtime(true)`), the hook never invokes the previous hook in the chain; the host obtains the report via `flush_deferred_panic_reports()` from a non-RT thread. Off the RT thread, the previous hook runs unchanged.

- **PII & Path Redaction:** `ModelInfo::path_basename` uses `sanitize_model_basename` ([`src/common/diagnostics/format.rs`](../src/common/diagnostics/format.rs)) to strip directory prefixes across both `/` and `\` separators, and diagnostic formatting automatically redacts `USERPROFILE`, `LOCALAPPDATA`, drive-letter paths (`C:\...`), extended-length prefixes (`\\?\...`), and UNC shares (`\\server\share\...`).

- **FIFO Retention (`MAX_CRASH_FILES = 10`):** The hook prunes the oldest files when total crash logs exceed 10.

- **Programmatic Pruning:** Hosts can invoke `DiagnosticBundle::purge_old_reports(max_age_secs)` during startup to remove stale crash files.

---

## 7. Testing, Verification, and References

- **Testing Architecture:** Multi-tier testing methodology, the three-oracle model (NAMCore f32 parity, f64 ideal oracle, cross-ISA parity), and CI verification scripts are specified in [docs/testing.md](testing.md) and [docs/perceptual_validation.md](perceptual_validation.md).
- **Audio Fidelity:** Detailed numerical analysis of fast math approximations, oversampling stopbands, and denormal protection: [docs/audio_fidelity_map.md](audio_fidelity_map.md).
- **Reference Implementations:**
  - [NeuralAmpModelerCore](https://github.com/sdatkinson/NeuralAmpModelerCore): Reference C++ implementation of NAM.
  - [NeuralAudio](https://github.com/mikeoliphant/NeuralAudio): Historical reference for initial vector verification.
