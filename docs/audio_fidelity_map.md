<!--
SPDX-License-Identifier: Apache-2.0
Copyright (c) 2026 Fábio Henrique de Lima Silva (fhl.bsb@gmail.com) All rights reserved.
-->

# Audio Fidelity Map - Off-Spec DSP Design Decisions

This document catalogues all architectural and DSP engineering decisions in `NeuralAmpModeler-rs` that operate **outside the minimal NAM model specification** and influence audio fidelity, real-time (RT) safety, computational overhead, or latency.

The upstream `.nam` and `.namb` specifications define only: network topology (WaveNet, LSTM, ConvNet, Linear), stored floating-point weights, and the mathematical forward pass. All buffering, activation kernel approximations, rate conversions, oversampling schemes, denormal prevention, and convolution partitioning choices described below are implementation choices of NeuralAmpModeler-rs — engineered to outperform naive or external alternatives on **both** fidelity and latency (e.g., **+89.5 dB** LSTM SNR gain from exact-grade `Standard` activations over Padé, **2–4× faster** minimum-phase polyphase resampling than the upstream C++ plugin's Lanczos container with zero symmetric pre-echo, uncapped UPOLS CabSim at **1.27 µs**, and SRI polyphase oversampling without rate-shift tonal drift).

---

## Quick Reference Summary

| #     | Design Factor               | Spec? | Mandatory?                       | User Control  | Audio Fidelity & Latency Impact                                                                                                                                                                                                  | Operational Status |
|:-----:|:--------------------------- |:-----:|:--------------------------------:|:-------------:|:-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |:------------------:|
| **1** | **Native f32 Weights**      | ❌    | ✅ Yes                           | ❌ No         | Unquantized FP32 matching NAMCore; eliminates quantization drift and L1 cache decompression penalty.                                                                                                                             | ✅ Active          |
| **2** | **Activation Precision**    | ❌    | ✅ Default (Standard)            | ✅ Host / API | Standard (exact polynomial): **110.0–150.3 dB SNR** (+89.5 dB avg LSTM gain vs. Padé); Fast (Padé): −53 dB error (WaveNet) / recurrent drift (LSTM).                                                                             | ✅ Active          |
| **3** | **LSTM State Precision**    | ❌    | ✅ Yes                           | ❌ No         | Interop ESR $\sim 10^{-11} \text{ to } 10^{-13}$ vs NAMCore; tracks f64 oracle to $\sim 10^{-12} \text{ to } 10^{-13}$.                                                                                                          | ✅ Active          |
| **4** | **Polyphase Resampler**     | ❌    | ✅ When $f_s \neq 48\text{ kHz}$ | ❌ No         | 64-tap minimum-phase sinc FIR (**0.65–1.29 µs**, **2–4× faster** than vendor C++ Lanczos); ripple $0.042$–$0.048\text{ dB}$ (20 Hz–16 kHz); stopband target $\ge 105\text{ dB}$ above transition band (line 119). 48 kHz bypass. | ✅ Active          |
| **5** | **Neural Oversampling**     | ❌    | ❌ Off by default                | ✅ Host / API | Half-band FIR (`2×`/`4×`, >100 dB stopband) and Sample-Rate-Independent (SRI) polyphase bank suppressing aliasing without rate-shift tonal change.                                                                               | ✅ Active          |
| **6** | **Denormal Prevention**     | ❌    | ✅ Yes                           | ❌ No         | Read-only fast-path hardware MXCSR/FPCR FTZ/DAZ reasserted per callback; zero DC dither injected into the nonlinear model.                                                                                                       | ✅ Active          |
| **7** | **Adaptive Compute**        | ❌    | ⚠️ Opt-in (default: Off)         | ✅ Host / API | Graceful fallback FSM (Full → Reduced → Minimal) with click-free 32 ms crossfades and RT split-prewarm container transitions.                                                                                                    | ✅ Active          |
| **8** | **CabSim UPOLS Partitions** | ❌    | ✅ Host policy                   | ✅ Host / API | Uncapped uniform-partitioned overlap-save FIR (**1.27 µs** for 2048-tap IRs); zero frequency distortion; trades latency ($P$ samples) vs FFT event rate ($f_s/P$).                                                               | ✅ Active          |

---

## 1. Native f32 Weight Representation & Precision Architecture

**Architecture:** All neural model weights in NeuralAmpModeler-rs are stored and evaluated in native single-precision floating-point (`f32`) vectors with 64-byte alignment (`AlignedVec<f32>`), matching upstream `NeuralAmpModelerCore` (`Eigen::MatrixXf`/`VectorXf`).

### Rejected Alternative: Half-Precision Weight Quantization (f16c / bfloat16)

Half-precision weight storage was evaluated and explicitly rejected for production inference:

1. **Significand Bit Width & Machine Epsilon:** Standard `f32` provides a 24-bit significand (23 stored + 1 hidden bit) with machine epsilon $\epsilon_{\text{mach}} \approx 1.19 \times 10^{-7}$ ($\text{SNR} > 140\text{ dB}$). Conversely, `bfloat16` allocates only 8 bits to its significand (7 stored + 1 hidden bit), yielding $\epsilon_{\text{mach}} \approx 3.91 \times 10^{-3}$ and $1\text{ ULP} \approx 0.781\%$ relative precision ($\text{SNR} \approx 45\text{ dB}$).
2. **Multiplicative Error Compounding:** In recurrent topologies (LSTM) and deep convolutional cascades (WaveNet 23-layer), truncation errors compound multiplicatively across layers, degrading audio clarity and causing acoustic drift.
3. **Cache & SIMD Throughput Penalties:** Profiling on x86-64-v3 architectures demonstrates that on-the-fly decompression overhead in L1 cache and instruction prefix decoding out-tax any memory bandwidth savings.
4. **Upstream Interoperability:** NAMCore operates natively in `f32`. Quantizing weights introduces an irreducible interop error floor of $\sim -45\text{ to } -65\text{ dB}$.

**Implementation:** Weight loading in [`src/loader/`](../src/loader/) and model storage in [`src/models/`](../src/models/). Utility routines in [`src/math/common/half.rs`](../src/math/common/half.rs) are retained strictly for offline error decomposition benchmarks.

---

## 2. Activation Precision: Standard (Exact-Grade) vs. Fast (Padé)

**Architecture:** Non-linear neural activations (`tanh`, `sigmoid`, `silu`) run in two runtime-selectable modes managed via Thread-Local Storage (`ACTIVE_MODEL_PRECISION` TLS) in [`src/math/activations/mod.rs`](../src/math/activations/mod.rs):

| Precision Mode           | Tanh Kernel                                | Sigmoid Kernel               | Max Absolute Error            | Compute Overhead   | Primary Scope                       |
|:------------------------ |:------------------------------------------ |:---------------------------- |:-----------------------------:|:------------------:|:----------------------------------- |
| **`Standard`** (Default) | Degree-6 Taylor minimax exp                | Degree-6 Taylor minimax exp  | $\le 2.4 \times 10^{-7}$      | $+10\text{--}15\%$ | Universal default across all models |
| **`Fast`** (Opt-in)      | Padé [5,4] rational, clamped $\|x\| \le 4$ | Degree-17 minimax polynomial | $\approx 2.32 \times 10^{-3}$ | Baseline           | Low-power CPU fallback              |

The Padé approximation clamp at $|x| > 4$ introduces a derivative discontinuity that generates weak spectral artifacts at extreme gain. Standard kernels eliminate clamp discontinuities entirely.

### 2.1 Impact on Recurrent Architectures (LSTM)

In recurrent networks, hidden state vectors ($h_t$) accumulate activation approximation errors recursively step by step. Under Fast (Padé) mode, gate approximation errors compound, resulting in substantial audio degradation:

| Model Topology          | Fast Mode SNR (Padé) | Standard Mode SNR (Exact) | Δ SNR Gain with Standard |
|:----------------------- |:--------------------:|:-------------------------:|:------------------------:|
| **LSTM 1×16**           | $15.9\text{ dB}$     | $103.2\text{ dB}$         | **$+87.3\text{ dB}$**    |
| **LSTM 2×8**            | $24.1\text{ dB}$     | $114.0\text{ dB}$         | **$+89.9\text{ dB}$**    |
| **Official lstm (H=3)** | $29.3\text{ dB}$     | $120.5\text{ dB}$         | **$+91.2\text{ dB}$**    |

Because LSTM execution time is dominated by GEMV matrix multiplications rather than activation math, the $10\text{--}15\%$ activation compute saving under `ActivationPrecision::Fast` is negligible compared to the fidelity loss ($+89.5\text{ dB}$ average SNR gain under `Standard`). Recurrent models should therefore keep `ActivationPrecision::Standard` unless a low-power host explicitly opts into `Fast`.

### 2.2 Interaction with Oversampling

Standard exact activations and neural stage oversampling operate synergistically: oversampling strips folded non-linear harmonics via half-band decimation filtering, while Standard mode eliminates high-order polynomial approximation errors.

**Implementation:** [`src/math/activations/mod.rs`](../src/math/activations/mod.rs), [`src/math/activations/tanh/`](../src/math/activations/tanh/), and [`src/math/activations/sigmoid/`](../src/math/activations/sigmoid/). Mathematical formulations reside in [`docs/fastmath-approximations.md`](fastmath-approximations.md).

---

## 3. LSTM Recurrent State Precision & Interop Parity

**Measured Interop Parity:** Under `ActivationPrecision::Standard`, recurrent state drift between NeuralAmpModeler-rs and reference NAMCore is eliminated across all catalogued LSTM models:

| Model                   | ESR vs NAMCore (Standard)  | SNR vs NAMCore    | ESR vs Ideal (f64 Oracle)  | Status                           |
|:----------------------- |:--------------------------:|:-----------------:|:--------------------------:|:-------------------------------- |
| **BossLSTM-1×16**       | **$8.51 \times 10^{-12}$** | $110.7\text{ dB}$ | **$9.08 \times 10^{-13}$** | ✅ Noise-floor interop (< 1e-11) |
| **BossLSTM-2×8**        | **$1.00 \times 10^{-11}$** | $110.0\text{ dB}$ | **$5.78 \times 10^{-13}$** | ✅ Noise-floor interop (< 1e-11) |
| **Official lstm (H=3)** | **$7.86 \times 10^{-13}$** | $121.0\text{ dB}$ | **$2.71 \times 10^{-12}$** | ✅ Noise-floor interop (< 1e-11) |

*Measurements taken after 24,000-sample warmup prewarm in canonical live mode ([`docs/quality-contract_x86_zen3_laptop.json`](quality-contract_x86_zen3_laptop.json)).*

### 3.1 Steady-State Prewarm vs. Cold-Start Decomposition

- **Steady-State (Prewarmed):** Measured after a 24,000-sample warmup period. In this regime, NeuralAmpModeler-rs matches NAMCore to float32 numerical limits (ESR $\sim 10^{-11} \text{ to } 10^{-13}$) and tracks the double-precision f64 oracle to ESR $\sim 10^{-12} \text{ to } 10^{-13}$.
- **Cold-Start Transients (256 samples without prewarm):** Short-window unit tests (`test_decomposition_*`) measure initial state buffer filling for models whose receptive field or memory exceeds 256 samples. These transient figures reflect initial condition convergence rather than steady-state precision.

### 3.2 Key Recurrent Invariants & Mitigations

- **Exact-Grade Gate Activations:** Exp-based polynomial kernels ($\le 2.4 \times 10^{-7}$ error) across SIMD dispatch paths prevent error propagation in hidden state $h_t$.
- **Kahan-Compensated Head Projection:** Head projection accumulation ($H \to 1$) uses Kahan compensated summation, yielding $\sim 2\text{ dB}$ higher SNR in deep projection heads.
- **Oversampling Interaction & Temporal Memory:** Oversampling is an advanced pipeline extension for anti-aliasing non-linear harmonics, not a bit-exact NAMCore representation. Convolutional kernels (WaveNet, ConvNet) possess temporal memory defined in discrete sample delays (receptive field in samples); driving them at $2\times$ or $4\times$ rates compresses effective physical filter lengths and time constants relative to real time. In recurrent architectures (LSTM), discrete updates step at $\Delta t = 1/f_s$; running at $2\times$ or $4\times$ causes recurrence updates at $\Delta t / 2$ or $\Delta t / 4$, substantially modifying decay curves and frequency response (typical $\text{ESR} \approx -15 \text{ to } -25\text{ dB}$ vs native rate). For canonical bit-exact clone fidelity matching NAMCore and analog captures, models should be evaluated at their native sample rate (`Oversample::Off`). HQ oversampling is explicitly an anti-aliasing extension.

### 3.3 Dynamic Path & Container Regression Fixtures

The following dynamic models and container architectures serve as permanent regression fixtures:

| Model                     | Topology                                  | ESR vs NAMCore             | SNR vs NAMCore    | Protection Suite                                                                                                                                |
|:------------------------- |:----------------------------------------- |:--------------------------:|:-----------------:|:----------------------------------------------------------------------------------------------------------------------------------------------- |
| **wavenet_official**      | WaveNetDyn (CH=3, free geom, 2 arrays)    | **$9.03 \times 10^{-14}$** | $130.4\text{ dB}$ | [`tests/models/wavenet_clone_exact_test.rs`](https://github.com/fabiohl/NeuralAmpModeler-rs/blob/main/tests/models/wavenet_clone_exact_test.rs) |
| **wavenet_condition_dsp** | WaveNetDyn (CH=3, cond=3, FiLM)           | **$1.11 \times 10^{-14}$** | $139.5\text{ dB}$ | [`tests/models/golden_vectors.rs`](https://github.com/fabiohl/NeuralAmpModeler-rs/blob/main/tests/models/golden_vectors.rs)                     |
| **slimmable_container**   | SlimmableContainer (LSTM+WaveNetDyn+Nano) | **$7.28 \times 10^{-14}$** | $131.4\text{ dB}$ | [`tests/models/container_slimmable.rs`](https://github.com/fabiohl/NeuralAmpModeler-rs/blob/main/tests/models/container_slimmable.rs)           |

---

## 4. Host Sample Rate Adaptation (Polyphase Sinc Resampler)

**Architecture:** NAM models are trained at 48 kHz. When host audio environments operate at a different sample rate (44.1, 88.2, 96, or 192 kHz), NeuralAmpModeler-rs converts sample rates using a native minimum-phase polyphase FIR sinc resampler ([`src/dsp/resampler/mod.rs`](../src/dsp/resampler/mod.rs)).

- **Configuration:** 256 phases × 64 taps, Kaiser window ($\beta = 12$), minimum-phase filter by default (linear-phase variant available for offline renderers).
- **Bypass:** When host rate equals 48 kHz, a zero-cost bypass path forwards audio buffers directly with zero latency and zero copying.
- **Passband Ripple:** $< 0.05\text{ dB}$ (from 0 to $0.45 \times \text{Nyquist}$). Offline roundtrip measurement (48 kHz → host → 48 kHz, minimum-phase, `cargo run --example dsp_algorithm_metrics --features testing`): peak-to-peak ripple `0.042 dB` over 20 Hz–16 kHz at a 96 kHz host and `0.048 dB` at a 44.1 kHz host, the latter with a thin margin to the `0.05 dB` declaration. Over 20 Hz–20 kHz the roundtrip ripple is `0.44 dB` (96 kHz host) and `2.18 dB` (44.1 kHz host), outside the declared band.
- **Stopband Attenuation:** The `$\ge 105\text{ dB}$` design figure applies only above about 30 kHz at a 96 kHz host. Measured minimum-phase attenuation of `-32.9 dB` at 26 kHz, `-78.9 dB` at 28 kHz and `-122.5 dB` at 30 kHz (linear-phase: `-32.9`, `-78.8`, `-122.3 dB`). Frequencies between the 24 kHz output Nyquist and about 29 kHz lie in the transition band and are not rejected to `105 dB`. Passband multitone SNR $51.5\text{--}79.2\text{ dB}$ vs. `libsoxr` (minimum-phase default; $58.0\text{--}124.0\text{ dB}$ linear-phase; gate $\ge 25\text{ dB}$ — see [`benchmarks.md §13.2`](benchmarks.md#132-passband-multitone-snr-vs-soxr-db-higher--better)).
- **High-Frequency Rolloff:** Not supported by the offline roundtrip measurement. Under a 44.1 kHz host the gain at 20 kHz is `-2.17 dB` (minimum-phase) and `-2.11 dB` (linear-phase), not $< 0.05\text{ dB}$. The one-way 44.1 → 48 kHz leg was not measured separately. The declared passband edge of $0.45 \times \text{Nyquist}$ (about 9.9 kHz at 44.1 kHz) is the claim that applies.

### Rejected Alternative: 32-Tap Resampling Mode

A 32-tap resampler variant was evaluated and rejected: while saving $\sim 40\text{ ns}$ per 64-sample block ($< 0.1\%$ total pipeline execution time), 32 taps caused passband SNR to collapse from $\ge 100\text{ dB}$ down to $\sim 24\text{ dB}$. The 64-tap configuration is a permanent invariant.

### 4.1 Linear & FIR CabSim Rate Adaptation Policy

Upstream NAMCore v0.6.0 introduced impulse response tap resampling via cubic Hermite interpolation (`_resample_impulse_response`, `linear.cpp:46–72`) during `Linear::Reset()`. NeuralAmpModeler-rs intentionally diverges by retaining stored impulse response taps untouched and delegating sample-rate conversion to the streaming audio pipeline via `NamResampler`:

- **Measured Fidelity Gap:**
  - Resampling an IR from 44.1 kHz to 48.0 kHz using cubic Hermite interpolation limits time-domain convolution SNR to **$33.34\text{ dB}$** (256 taps, $\text{ESR} = 4.63 \times 10^{-4}$) and **$31.34\text{ dB}$** (2048 taps, $\text{ESR} = 7.34 \times 10^{-4}$).
  - Frequency response analysis reveals up to **$32.1\text{ dB}$** peak deviation near Nyquist due to cubic interpolation roll-off and imaging artifacts.
- **Engine Invariant:** Audio-domain polyphase sinc filtering targets $>105\text{ dB}$ stopband rejection above the transition band; measured passband ripple in 48 kHz roundtrips is $0.042$–$0.048\text{ dB}$ over 20 Hz–16 kHz, with the exclusions listed above. See [`cpp_parity_map.md §6.2.2`](cpp_parity_map.md#622-decision-dec-02--sample-rate-adaptation-of-linear-models).

**Implementation:** [`src/dsp/resampler/mod.rs`](../src/dsp/resampler/mod.rs), [`src/dsp/sinc_kernel.rs`](../src/dsp/sinc_kernel.rs).

---

## 5. Architectural Fidelity Invariants Matrix

Every layer in the DSP pipeline is covered by structural invariance tests validating mathematical boundary conditions:

| Domain               | Invariant                                         | Verified By                                                                                                                               | Failure Mode Prevented                |
|:-------------------- |:------------------------------------------------- |:----------------------------------------------------------------------------------------------------------------------------------------- |:------------------------------------- |
| **Buffer Tracking**  | Block-size invariance (32+32 vs 64 bit-identical) | [`tests/models/block_invariance_test.rs`](https://github.com/fabiohl/NeuralAmpModeler-rs/blob/main/tests/models/block_invariance_test.rs) | Receptive-field phase drift           |
| **State Reset**      | Reset idempotency ($A = B$ on identical input)    | [`tests/models/reset_matrix_test.rs`](https://github.com/fabiohl/NeuralAmpModeler-rs/blob/main/tests/models/reset_matrix_test.rs)         | Historical state contamination        |
| **SPSC Hot-Swap**    | Seamless model swap during active audio           | [`tests/perf_soak.rs`](https://github.com/fabiohl/NeuralAmpModeler-rs/blob/main/tests/perf_soak.rs)                                       | RT audio clicks / priority inversions |
| **Denormal Armor**   | Zero subnormal execution penalty                  | [`src/math/common/ops.rs`](../src/math/common/ops.rs)                                                                                     | Microcode exception CPU stalls        |
| **Allocation Guard** | Zero heap allocations on audio callback           | [`tests/rt_constraints.rs`](https://github.com/fabiohl/NeuralAmpModeler-rs/blob/main/tests/rt_constraints.rs)                             | OS allocator lock RT deadline breach  |

---

## 6. Neural Stage Oversampling (HQ Mode)

**Architecture:** Optional $2\times$ or $4\times$ oversampling surrounding neural inference suppresses spectral aliasing produced by non-linear activations (`tanh`, `sigmoid`, `ReLU`). Based on Kahles, Esqueda & Välimäki (JAES 2019).

- **Filter Design:** Multi-stage half-band Kaiser FIR filters (25 taps, $\beta = 12$, $>100\text{ dB}$ stopband attenuation). The half-band property zeros alternate coefficients, halving multiplication requirements.
- **Pipeline:** `Upsample FIR stage(s) → Model Inference (at 2×/4× rate) → Downsample FIR stage(s)`.

| Mode              | Stages | Added Latency                                 | Relative CPU Cost           | Architectural Behavior                                                                                                          |
|:----------------- |:------:|:---------------------------------------------:|:---------------------------:|:------------------------------------------------------------------------------------------------------------------------------- |
| **Off** (Default) | 0      | 0 samples                                     | $1.0\times$                 | Native reference (all topologies)                                                                                               |
| **2×**            | 1      | 12 samples @ native rate (~0.25 ms @ 48 kHz)  | $\sim 2.0\times$ model cost | Anti-aliasing extension; sample-domain memory scaling; tonal shift in every nonlinear model under the legacy rate-shifting path |
| **4×**            | 2      | 18 samples @ native rate (~0.375 ms @ 48 kHz) | $\sim 4.0\times$ model cost | Anti-aliasing extension; sample-domain memory scaling; tonal shift in every nonlinear model under the legacy rate-shifting path |

Latency is reported dynamically to the host via `OversampleEngine::latency_samples()`.

### 6.1 Sample-Rate-Independent (SRI) Polyphase Bank

The **Deinterleaved Polyphase Equivalence Theorem** removes the tonal shift without
touching the SIMD kernels: an `M`-dilated feed-forward graph (and an `M`-sample
recurrent delay) couples samples only within each congruence class
`n ≡ p (mod M)`. Running `M` *native* model instances on the deinterleaved phase
planes is therefore bit-identical to the `M`-dilated graph at `M × fs`:

```text
upsample → deinterleave M phases → M × native model.process → reinterleave → downsample
```

`SriModelBank` pre-allocates the `M` instances and all scratch planes off-RT and
fans `reset`, `prewarm_step`, `set_effective_layers` and `inject_rt_status_rt`
out to every phase in lockstep (a diverging phase would inject a carrier at
`fs/M`). A `StaticModel::Linear` model is strictly linear and therefore
aliasing-free, so it keeps a single instance, bypasses oversampling and reports
zero added latency even when `X2`/`X4` is requested.

**Adaptive crossfade in lockstep.** When the adaptive-compute FSM changes the
effective layer count, the bank crossfades all `M` phases together:
`process_crossfade` upsamples **once** (preserving the half-band FIR delay-line
state), deinterleaves into the phase planes, runs the double-pass
backup/rewind blend on every phase with the **same** ramp
`(t_start, t_end)`, and downsamples **once**. Because every phase sees the same
ramp, the phases stay phase-aligned and the bank introduces no spurious carrier
at `fs/M`. When `old_eff == new_eff` (or the model does not support the layer
skip), the call degrades to a plain `process` with the effective-layer count
applied in lockstep.

**Phase-plane transposition.** The `x4` kernels transpose 16 interleaved
samples at a time with a full 4×4 SIMD transpose (two 256-bit loads, four
128-bit unpack pairs, four lane-crossing 128-bit moves) and write each phase
plane with contiguous 128-bit stores. The `x2` kernels keep the same structure.
The transposition is a pure permutation, so the output is **bit-identical** to
the scalar reference for every length, including the scalar tails that are not
a multiple of 16 (or 8) samples.

Measured on the reference host with `BossWN-nano`:

| Path (vs `SRI 4×` reference) | ESR      |
|:---------------------------- |:--------:|
| `SRI 2×`                     | −52.9 dB |
| Legacy naive `2×`            | +4.3 dB  |
| Legacy naive `4×`            | +6.1 dB  |
| `Off (1×)`                   | −35.3 dB |

High-gain `5.5 kHz` sine (`BossWN-standard`), non-harmonic spur ratio:
`SRI 4× = −42.4 dB`, legacy naive `2×` = −38.5 dB, `Off` = −27.4 dB.

**Host integration.** Host applications build the bank off-RT during
activation, convert the native oversampling latency to host samples through
`convert_os_latency_to_host`, and report the effective latency through their
host protocol. Installed banks are swapped atomically over an SPSC channel
without dropping on the audio thread. Keeping `Off` free of any bank allocation
ensures the default path pays zero overhead.

**Performance evidence.** The isolated `4×` measurement lives in its own
Criterion suite (`benches/sri_bench.rs`, ids `RT_SRI_*`), deliberately outside
the frozen `regression_gate` id set so the shipped contract baselines stay
valid. On the reference host, measured on an isolated core:

| Path                                       | Before (scalar-store transpose) | After (4×4 SIMD transpose) |
|:------------------------------------------ | -------------------------------:| --------------------------:|
| `RT_SRI_4x_Kernels_Deinterleave`           | 151.9 ns                        | 100.3 ns (−34.0%)          |
| `RT_SRI_4x_Kernels_Reinterleave`           | 119.9 ns                        | 95.3 ns (−20.6%)           |
| `RT_SRI_4x_Bank_Process` (64-sample block) | 196.5 µs                        | 191.3 µs (−2.7%)           |

The `Off` path and the legacy rate-shifting path are untouched: the legacy
`OversampleEngine` does not use the phase-plane kernels, so the frozen
regression-gate contract baselines are unaffected.

### 6.2 Technical and Musical Benefit (Off vs. 2× vs. 4× SRI)

- **Why nonlinear distortion aliases:** Tube-style amp saturation creates new upper harmonics. At a 48 kHz native sample rate, any harmonic generated above the 24 kHz Nyquist limit cannot vanish—it folds back into the audible band at **inharmonic** frequencies (unrelated to the notes being played).
- **How it sounds musically:** In high-gain tones, fuzz, upper-fret leads (above the 12th fret), and string bends, foldover aliasing manifests as metallic harshness, fatiguing "digital fizz," or a faint phantom pitch moving *downward* as a bend goes up.
- **What oversampling + SRI changes:** Temporarily lifting inference to 96 kHz (`2×`) or 192 kHz (`4×`) gives upper harmonics headroom before the >100 dB half-band FIR filter removes everything above 24 kHz prior to downsampling. Unlike naive rate-shifted oversampling—which compresses dilated delays and shifts the amp's tone stack and gain by +1/+2 octaves—**SRI polyphase oversampling** preserves 100% of the model's native tonality and output level while cutting non-harmonic spurs (`-27.4 dB` at `Off` down to `-42.4 dB` at `4×` on the 5.5 kHz high-gain test).
- **Practical selection:** `Off` is ideal for cleans, edge-of-breakup, and minimal-latency tracking (`0` extra samples); `2×` removes most audible fizz on crunchy/high-gain riffs at moderate CPU cost (`+12` native samples); `4×` delivers maximum smoothness on screaming leads and dense mixes (`+18` native samples), while strictly linear models bypass automatically with `0` added latency.

### Rejected Alternative: Antiderivative Anti-Aliasing (ADAA)

ADAA requires analytical antiderivatives per activation function, conflicting with generic polymorphic SIMD vectorization across arbitrary activation graphs. Half-band FIR oversampling is activation-agnostic and universally compatible across all neural topologies.

**Implementation:** [`src/dsp/oversample.rs`](../src/dsp/oversample.rs), [`src/dsp/oversample/sri.rs`](../src/dsp/oversample/sri.rs), [`src/dsp/oversample/kernels.rs`](../src/dsp/oversample/kernels.rs), [`src/dsp/pipeline/stages/inference.rs`](../src/dsp/pipeline/stages/inference.rs).

---

## 7. Denormal Prevention: Hardware FTZ/DAZ

**Architecture:** Native flushing handles vector arithmetic on supported `x86_64` and `aarch64` targets, while scalar remainder tails explicitly flush subnormal values. The full pipeline reasserts hardware state at every audio callback.

1. **Hardware FTZ/DAZ (`MXCSR` / `FPCR` Registers):** Configures hardware subnormal flushing across supported target architectures:
   - **`x86_64` (`SSE2 MXCSR`):** Sets bits 6 (DAZ, Denormals-Are-Zero) and 15 (FTZ, Flush-To-Zero; `0x8040`) via `stmxcsr`/`ldmxcsr`.
   - **`aarch64` (`FPCR`):** Sets bit 24 (`FZ`, `1 << 24`) via `mrs`/`msr fpcr`.
     Hardware flags are reasserted at the entry of every audio buffer callback ([`src/dsp/pipeline/capture.rs`](../src/dsp/pipeline/capture.rs)) to defend against host environments that reset floating-point control registers between callbacks.
2. **Scalar Remainder Tails:** Scalar activation and math helpers invoke `flush_subnormal()` to clamp values with $|x| < \text{f32::MIN\_POSITIVE}$ to signed zero.
3. **No Fixed DC Dither:** The pipeline does not inject a fixed DC offset before inference or subtract one afterward. This avoids a DC perturbation because nonlinear models generally satisfy $f(x + d) - d \neq f(x)$.

**Implementation:** [`src/math/common/ops.rs`](../src/math/common/ops.rs) (`set_daz_ftz`, `flush_subnormal`).

---

## 8. Adaptive Compute (Quality Fallback FSM)

**Architecture:** When real-time audio thread P99 block processing latency exceeds safety budgets ($1.33\text{ ms}$ at 48 kHz / 64 samples), the Adaptive Compute finite state machine (FSM) downgrades model quality tiers (Full → Reduced → Minimal) to avoid buffer underruns (xruns).

- **WaveNet A1 Models:** Use double-pass inference during quality tier transitions to crossfade between sub-models smoothly without click artifacts.
- **WaveNet A2 Models (A2-Full, A2-Lite, A2-Dyn):** Do not support layer-skip mechanisms. A2 models execute single-pass direct state transitions to preserve recurrent history integrity.
- **Control:** Host applications expose [`AdaptiveComputeMode`](../src/common/params.rs) and [`SlimOverride`](../src/common/params.rs) through [`ProcessingParams`](../src/common/params.rs) / [`RtProcessingParams`](../src/common/params.rs).

**Implementation:** [`src/dsp/adaptive.rs`](../src/dsp/adaptive.rs), [`src/models/static_model.rs`](../src/models/static_model.rs) (`supports_layer_skip`).

---

## 9. Cabinet Simulation: Uniform-Partitioned Overlap-Save (UPOLS)

**Architecture:** Cabinet impulse response (IR) simulation uses Uniform-Partitioned Overlap-Save (UPOLS) frequency-domain convolution ([`src/dsp/cabsim/conv.rs`](../src/dsp/cabsim/conv.rs)). Unlike direct FIR convolution ($O(L_{\text{IR}})$ per sample) or unpartitioned FFT convolution (which adds $L_{\text{IR}}$ samples of latency), UPOLS segments an impulse response of length $L_{\text{IR}}$ into $N_p = \lceil L_{\text{IR}} / P \rceil$ equal partitions of length $P$.

### 9.1 Latency vs. FFT Event Rate Trade-Off

Algorithmic latency is strictly bounded by partition size $P$:
$$\text{Latency} = P \text{ samples} \quad \left(\tau = \frac{P}{f_s} \text{ seconds}\right)$$

At each partition step, the engine executes one forward FFT of size $2P$, $N_p$ complex multiply-accumulates across the Frequency Delay Line (FDL), and one inverse FFT of size $2P$. This cycle occurs at event frequency:
$$f_{\text{event}} = \frac{f_s}{P}$$

While total MAC throughput per second remains asymptotically constant ($\approx L_{\text{IR}} \times f_s$), reducing $P$ doubles the event rate $f_{\text{event}}$, increasing twiddle-factor setup and circular pointer overhead.

### 9.2 Empirical Latency and CPU Profile (`benches/cabsim_bench.rs`)

Empirical measurements on x86-64-v3 (AVX2/FMA) for standard guitar cabinet IRs ($L_{\text{IR}} = 2048$ samples @ 48 kHz):

| Partition ($P$) | Latency @ 48 kHz | $N_p$ (2048 taps) | FFT Size ($2P$) | Event Rate ($f_s/P$) | Per-Block Time (µs) | CPU Cost @ 48 kHz | Primary Use Case                   |
|:---------------:|:----------------:|:-----------------:|:---------------:|:--------------------:|:-------------------:|:-----------------:|:---------------------------------- |
| **32**          | **0.67 ms**      | 64                | 64              | 1500 Hz              | ~1.20 µs            | ~1.2%             | Ultra-low latency monitoring (IEM) |
| **64**          | **1.33 ms**      | 32                | 128             | 750 Hz               | ~1.22 µs            | ~0.6%             | Live tracking standard             |
| **128**         | **2.67 ms**      | 16                | 256             | 375 Hz               | ~3.50 µs            | ~0.35%            | **Universal production default**   |
| **256**         | **5.33 ms**      | 8                 | 512             | 187.5 Hz             | ~12.58 µs           | ~0.2%             | Complex multi-track mixing         |
| **512**         | **10.67 ms**     | 4                 | 1024            | 93.75 Hz             | ~26.00 µs           | ~0.1%             | Offline export / mastering         |

Partition construction and FFT pre-computation occur strictly off-RT during loader initialization (~19.6 µs for 2048 taps).

### 9.3 Audio Fidelity & Near Bit-Exact Invariance

Partition sizing in UPOLS has **zero impact on audio fidelity**:

- **Near Bit-Exact Frequency Response:** Output is mathematically identical across all partition sizes ($\text{ESR} < 10^{-11}$ vs direct convolution, bounded only by floating-point MAC summation order).
- **Linear-Phase FIR Reconstruction:** Zero spectral coloration, zero truncation, zero frequency warping.
- **Tail Ring-Out Continuity:** When audio input drops to zero, the impulse response tail renders to completion via the block-agnostic tail drain.

### 9.4 Block-Agnostic Engine Driver

[`CabSimAdapter::process_block`](../src/dsp/cabsim/adapter.rs) and [`CabSimPair::process_block_stereo`](../src/dsp/cabsim/adapter.rs) decouple host audio buffer sizes from partition policy $P$:

- Accepts arbitrary host block sizes (e.g. 16, 64, 128, 256, 333, 512 samples) against fixed partition $P$. The driver chunks blocks internally in a single FIFO pass without reallocation or contract violation flags.
- Host buffer size changes at constant sample rate reuse the active instance in-place with zero memory allocation and zero audio glitches.

**Implementation:** [`src/dsp/cabsim/conv.rs`](../src/dsp/cabsim/conv.rs), [`src/dsp/cabsim/adapter.rs`](../src/dsp/cabsim/adapter.rs), [`benches/cabsim_bench.rs`](../benches/cabsim_bench.rs).

### 9.5 IR Level Policy, DC Blocking and Output Protection Fidelity

- **IR level policy is perceptual, not sample-exact.** `LoudnessNormalized` uses a continuous K-weighted energy integral over the IR kernel; `RmsNormalized`, `PeakNormalized`, `Preserved` and `LegacyNamPlugin` are deterministic scalar gains. All policies are applied once, per channel, off the audio thread. Stereo WAV IRs retain independent L/R kernels.
- **DC blocking is transparent by construction.** The 5 Hz TDF-II `f64` high-pass has unity gain in-band and a monotonic phase response; it removes only sub-audio offset. Golden model/IR parity tests disable it explicitly to keep bit-exact baselines.
- **Output protection preserves the below-threshold signal.** `Clamp` and `SoftClip` are zero-latency; `SoftClip` integrates the ADAA residual so the transfer curve is continuous at the `-1.5 dBFS` knee and asymptotes to `-0.1 dBFS`. `TruePeak` adds a 4× oversampled look-ahead and is the only policy that changes latency; hosts must account for `OutputLimiter::latency_samples()` in PDC.
- **Recording is upstream of protection.** The limiter is a playback-delivery stage, never a capture stage, so recorded float WAVs preserve excursions above 1.0.

---

## 10. Automated Governance & Quality Contract Verification

All fidelity and performance thresholds are governed by the automated verification pipeline:

| Governance Layer                    | Verification Mechanism                                                                                                                                                               | Test Suite & Gate                                                                                                        |
|:----------------------------------- |:------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |:------------------------------------------------------------------------------------------------------------------------ |
| **Layer 0 — Golden Generation**     | [`tests/fixtures/golden_gen_build.sh`](https://github.com/fabiohl/NeuralAmpModeler-rs/blob/main/tests/fixtures/golden_gen_build.sh) + reference pinned in `variables.env` (`v0.6.2`) | Contract & fixture generation; existing measurements retain their original oracle provenance                             |
| **Layer 1 — Pre-committed Goldens** | [`tests/models/golden_vectors.rs`](https://github.com/fabiohl/NeuralAmpModeler-rs/blob/main/tests/models/golden_vectors.rs) — validates Rust output vs `.golden.bin`                 | [`utils/tests-quick.sh`](https://github.com/fabiohl/NeuralAmpModeler-rs/blob/main/utils/tests-quick.sh) (`PHASE: tests`) |
| **Layer 2 — Live Parity**           | [`tests/parity/cpp_parity.rs`](https://github.com/fabiohl/NeuralAmpModeler-rs/blob/main/tests/parity/cpp_parity.rs) — cross-engine C++ execution                                     | [`utils/tests-long.sh`](https://github.com/fabiohl/NeuralAmpModeler-rs/blob/main/utils/tests-long.sh)                    |

The golden freshness manifest [`tests/fixtures/.golden_manifest.sha256`](https://github.com/fabiohl/NeuralAmpModeler-rs/blob/main/tests/fixtures/.golden_manifest.sha256) (along with audited generator attestations in [`tests/fixtures/.golden_attest`](https://github.com/fabiohl/NeuralAmpModeler-rs/blob/main/tests/fixtures/.golden_attest)) is enforced as a hard gate in Phase 1 (`PHASE: freshness`) of [`utils/tests-quick.sh`](https://github.com/fabiohl/NeuralAmpModeler-rs/blob/main/utils/tests-quick.sh) via `nam_freshness` ([`src/testing/freshness.rs`](../src/testing/freshness.rs)). Regression baselines are recorded in [`docs/quality-contract_x86_zen3_laptop.json`](quality-contract_x86_zen3_laptop.json).

---

## 11. Architectural Design Invariants

1. **Unquantized FP32 Math:** Weight matrices and neural activations evaluate in full 32-bit floating point (`f32`) with 64-byte alignment (`AlignedVec<f32>`). Lossy half-precision weight quantization is rejected.
2. **Standard Activation Default:** Taylor/minimax polynomial exp kernels deliver $+89.5\text{ dB}$ average SNR improvement across LSTM models over Padé approximations.
3. **64-Tap Resampler Standard:** 32-tap mode is rejected due to passband SNR collapse to $\sim 24\text{ dB}$.
4. **Half-Band FIR Oversampling:** Selected over ADAA to preserve generic SIMD dispatch across heterogeneous non-linear neural topologies.
5. **Uniform-Partitioned Convolution (UPOLS):** Decouples algorithmic latency ($P$ samples) from total impulse response length ($2048\text{--}16384$ samples) with zero frequency-domain distortion.

---

## 12. Fidelity Drift Analysis & Contract Bisection

### 12.1 Observed Fidelity Drift

To distinguish genuine algorithmic changes from benign compiler code-generation shifts (FMA contraction/reassociation) and upstream reference updates (NAMCore v0.6.0), Quality Dashboard ([`docs/quality-contract_x86_zen3_laptop.json`](quality-contract_x86_zen3_laptop.json)) baselines are audited across both reference axes (`NAMCore` and `f64` oracle). The committed contract enforces 35 non-redundant model entries (uncontracted `(v2)` multi-rate and alias entries emitted during full runs remain verified by `golden_vectors` and `quick_parity`). The matrix below preserves the forensic bisection record (`58e2d02` $\to$ `bfdb21e` / `829b3d3`); current active contract baselines (e.g., `wavenet-a2-dyn-gated` at `esr_namcore = 2.81e-14`, `esr_f64 = 1.84e-14`, `snr_db = 135.5 dB`, `mrstft = 9.33e-6`; `linear-fft-rf2048` at `1.08e-14`) are tracked in [`docs/quality-contract_x86_zen3_laptop.json`](quality-contract_x86_zen3_laptop.json).

#### Fidelity Drift Matrix (`model × commit × ESR_NAMCore × ESR_f64`)

| Model                          | Reference Commit      | Bisected / Active Commit | Contract ESR (NAMCore) | Measured ESR (NAMCore)     | Contract ESR (f64 Oracle) | Measured ESR (f64 Oracle)  | Δ ESR (NAMCore)                   | Root Cause Mechanism                                                                                                                                                                  | Classification                      |
|:------------------------------ |:---------------------:|:------------------------:|:----------------------:|:--------------------------:|:-------------------------:|:--------------------------:|:---------------------------------:|:------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |:-----------------------------------:|
| **`wavenet-a2-dyn-gated`**     | `58e2d02`             | `bfdb21e`                | $5.03 \times 10^{-11}$ | **$2.56 \times 10^{-14}$** | $1.00 \times 10^{-10}$    | **$1.34 \times 10^{-14}$** | **−99.95%** (~4 orders)           | **Algorithmic Fix:** Single-channel condition broadcast bug fixed in `bfdb21e` (`for c in 0..cond_size`). Fixtures untouched.                                                         | **Legitimate Improvement**          |
| **`convnet-nobn`**             | `58e2d02` / `fb24067` | `0e0d09e` / `d059088`    | $3.17 \times 10^{-14}$ | **$8.77 \times 10^{-14}$** | N/A                       | N/A                        | $+177\%$ ($+5.6 \times 10^{-14}$) | **Compiler Codegen:** `rustc 1.98.1` $\to$ `1.99.0` LLVM FMA contraction reordered un-normalized direct convolutions. Still $< 10^{-13}$.                                             | **Expected / Compiler Noise**       |
| **`bosswn-nano`**              | `58e2d02`             | `0e0d09e` / `d059088`    | $6.43 \times 10^{-14}$ | **$8.70 \times 10^{-14}$** | $3.05 \times 10^{-14}$    | **$3.05 \times 10^{-14}$** | $+35\%$ ($+2.3 \times 10^{-14}$)  | **Compiler Codegen:** `rustc 1.98.1` $\to$ `1.99.0` 4-channel AVX2 loop scheduling. **`f64` oracle strictly identical** ($3.05 \times 10^{-14}$), proving zero DSP engine divergence. | **Expected / Compiler Noise**       |
| **`evh-5150-lite`** (optional) | `58e2d02`             | `0e0d09e` / `d059088`    | $7.87 \times 10^{-13}$ | **$1.46 \times 10^{-12}$** | $2.64 \times 10^{-13}$    | **$2.64 \times 10^{-13}$** | $+86\%$ ($+6.7 \times 10^{-13}$)  | **Compiler Codegen:** `rustc 1.98.1` $\to$ `1.99.0` FMA reordering on 12-channel padded convolutions. **`f64` oracle strictly identical** ($2.64 \times 10^{-13}$).                   | **Expected / Compiler Noise**       |
| **`linear-fft-rf4096`**        | `58e2d02`             | `829b3d3`                | $1.62 \times 10^{-14}$ | **$2.14 \times 10^{-14}$** | N/A                       | N/A                        | $+32\%$ ($+5.2 \times 10^{-15}$)  | **Upstream Golden Regen:** Pinned NAMCore upgraded to v0.6.0 (`829b3d3`); Eigen FFT summation reordering shifted golden binary. Still at float32 noise floor.                         | **Expected / Pinned Golden Update** |
| **`linear-fft-rf8192`**        | `58e2d02`             | `829b3d3`                | $1.69 \times 10^{-14}$ | **$2.85 \times 10^{-14}$** | N/A                       | N/A                        | $+69\%$ ($+1.16 \times 10^{-14}$) | **Upstream Golden Regen:** Same as `rf4096`: NAMCore v0.6.0 golden regeneration in commit `829b3d3`.                                                                                  | **Expected / Pinned Golden Update** |

### 12.2 Confirmation of the `wavenet-a2-dyn-gated` Fidelity Improvement

1. **Identification of Root Cause Commit:**
   Forensic commit inspection and bisection pinpoint commit `bfdb21e` ("*feat: add condition broadcast tests and optimize SIMD GEMM kernels for A2 and WaveNet models*") as the exact revision that shifted ESR from $5.03 \times 10^{-11}$ down to $2.56 \times 10^{-14}$.

2. **Algorithmic Defect & Fix:**
   In [`src/models/a2/model/dynamic/process.rs`](../src/models/a2/model/dynamic/process.rs), the single-channel condition broadcast path (`dsp_ch == 1`) contained an off-by-one loop initialization:

   ```rust
   // Prior to bfdb21e (Defective):
   for f in (0..nf).rev() {
       let val = buf[f];
       for c in 1..cond_size { // Bug: c=0 was skipped for frames f >= 1!
           buf[f * cond_size + c] = val;
       }
   }

   // Fixed in bfdb21e:
   for f in (0..nf).rev() {
       let val = buf[f];
       for c in 0..cond_size { // Correct: all condition channels updated
           buf[f * cond_size + c] = val;
       }
   }
   ```

   Prior to `bfdb21e`, channel 0 of the broadcast condition vector was unassigned for all frames $f \ge 1$, retaining stale memory or uninitialized samples during dynamic gated layer evaluation.

3. **Absence of Golden Vector Replacement Artifacts:**
   Both `tests/fixtures/models/a2_dynamic_gated_ch8.nam` and `tests/fixtures/golden_a2_dynamic_gated_ch8.bin` remained bit-identical and untouched since commit `4356666`. The golden vector was **not** regenerated or replaced.

4. **Dual Oracle Corroboration:**
   The improvement was corroborated simultaneously across both reference axes:

   - **Parity Reference (NAMCore f32):** ESR dropped from $5.03 \times 10^{-11}$ to $2.56 \times 10^{-14}$ ($\text{SNR} = 135.9\text{ dB}$, $\text{MR-STFT} = 8.78 \times 10^{-6}$).
   - **Absolute Reference (f64 Oracle):** ESR vs the double-precision `f64` oracle dropped from $\sim 1.0 \times 10^{-10}$ to $1.34 \times 10^{-14}$.
     This simultaneous convergence against independent C++ and 64-bit mathematical implementations proves that the shift represents a genuine bug fix in the dynamic A2 inference engine.

5. **Contract Action & Baseline Renewal:**
   The baseline in [`docs/quality-contract_x86_zen3_laptop.json`](quality-contract_x86_zen3_laptop.json) was renewed from the former $5.03 \times 10^{-11}$ floor (recorded at $2.56 \times 10^{-14}$ during the bisection audit and maintained in the current contract at $2.81 \times 10^{-14}$ vs NAMCore, $1.84 \times 10^{-14}$ vs `f64`, $\text{SNR} = 135.5\text{ dB}$, $\text{MR-STFT} = 9.33 \times 10^{-6}$), cementing the tighter envelope and preventing regressions.

---

## See Also

- [`docs/fastmath-approximations.md`](fastmath-approximations.md) — Numerical error bounds and polynomial activation kernel specifications.
- [`docs/perceptual_validation.md`](perceptual_validation.md) — Measurement methodology, ESR thresholds, and oracle calibration governance.
- [`docs/architecture.md`](architecture.md) — Architectural overview, pipeline lifecycle, and memory layouts.
- [`docs/quality-contract_x86_zen3_laptop.json`](quality-contract_x86_zen3_laptop.json) — Automated Quality Dashboard Baseline (Bare-metal `x86-64-v3` Zen 3).
- [`docs/quality-contract_x86_avx2_c8i.json`](quality-contract_x86_avx2_c8i.json) — Cloud VM Quality Dashboard Baseline (AWS `c8i.4xlarge`, Xeon AVX2 without `avx512`; `worst_esr_parity = 9.995e-12`).
- [`docs/quality-contract_aarch64_graviton4_c8g.json`](quality-contract_aarch64_graviton4_c8g.json) — Cloud VM Quality Dashboard Baseline (AWS `c8g.4xlarge`, Graviton4 NEON; `worst_esr_parity = 8.412e-12`).
- [`docs/fixtures.md`](fixtures.md) — Golden vector test supply chain contract.
