<!--
SPDX-License-Identifier: Apache-2.0
Copyright (c) 2026 Fábio Henrique de Lima Silva (fhl.bsb@gmail.com) All rights reserved.
-->

# C++ ↔ Rust Parity Audit - NeuralAmpModelerCore × NeuralAmpModeler-rs

This document establishes the architectural, structural, and numerical parity mapping between the canonical C++ reference engine, **NeuralAmpModelerCore** ("NAMcore" vendored read-only at `third-party/NeuralAmpModelerCore/`), and the **NeuralAmpModeler-rs** Rust engine (`src/`).

Parity here is achieved **without sacrificing performance or safety**: across the 23 matched real-time topologies benchmarked head-to-head against pinned C++ `NAMCore v0.6.2` ([`benchmarks.md §3.3`](benchmarks.md#33-rust-vs-c-namcore-comparison)), `NeuralAmpModeler-rs` delivers **110.0–150.3 dB SNR** (`ESR` down to `9.33e-16`) while running **2.45× faster (geometric mean, 23/23 targets won, up to 4.62×)** under strict zero-allocation, zero-`drop_glue`, lock-free RT guarantees, fail-closed topology/rate/CRC validation, and verified **0 ULP cross-platform bitwise identity** across Linux, macOS, and Windows (`x86_64` and `aarch64`).

Numerical correctness is evaluated along two complementary, co-equal axes:

- **Market Interoperability (NAMcore Oracle):** Measures agreement with NAMcore within stated floating-point tolerances for the exercised fixtures and configurations, using committed golden vectors and live cross-validation. It does not establish parity for every possible model or configuration.
- **Mathematical Ideality (f64 Oracle):** Measures deviation against exact mathematical formulas via an independent double-precision reference (`src/testing/reference_oracle/mod.rs`), cross-checked against NumPy f64 anchors.

Neither oracle has automatic prevalence over the other; disagreements trigger a `REVIEW_REQUIRED` governance event ([§1.2](#12-two-oracle-governance-policy)).

For an operational triage of active boundaries, known bugs, and accepted tradeoffs, see [§7 Known-Broken & Policy Ledger](#7-known-broken--policy-ledger).

---

## 0. Scope and Declared Exclusions

### 0.1 Architectural Scope & C++ Mirror Exclusions

The current canonical C++ reference is tag **`v0.6.2`** (commit `c52bc01c510fefeb466b674a6f4441719f690177`, pinned in [`variables.env`](https://github.com/fabiohl/NeuralAmpModeler-rs/blob/main/variables.env)). Historical measurements in this document retain their original `v0.6.0`, `v0.6.1`, or other explicitly identified oracle provenance; they are not evidence of a fresh run against `v0.6.2`. The current pin alone does not certify complete behavioral parity.

1. **Headers Audited via Observable Behavior:**

   - `NAM/film.h` (`class FiLM`): Feature-wise Linear Modulation. Conditioned scale and shift operations are exercised and verified through WaveNet A2 dynamic and fast paths ([§4.2](#42-measured-interop-metrics-fast--dynamic-paths)).
   - `NAM/gating_activations.h` (`class GatingActivation`, `BlendingActivation`, `IdentityActivation`): Gating and blend activations are audited via WaveNet A1/A2 activation tests and dynamic dispatch ([§3.4](#34-fail-closed-rejection-of-a2-features-in-a1), [§4.2](#42-measured-interop-metrics-fast--dynamic-paths)).
   - `NAM/ring_buffer.h` (`class RingBuffer`): Circular history buffer employed inside `Conv1D`. FIFO delay line semantics are verified directly in ConvNet ([§6](#6-other-architectures)) and WaveNet ([§3](#3-wavenet-a1-architecture)) convolution kernels.

2. **In-Scope Model Loading, Envelope Validation & Pipeline Infrastructure:**

   - `NAM/get_dsp.h` / `get_dsp.cpp`: Model envelope parsing, `ScopedPrewarmOnResetDefault`, and recursive polymorphic instantiation are audited against `src/loader/` and `src/models/` dispatchers.
   - `NAM/model_config.h`: JSON parsing semantics, activation mappings, default parameters, and multi-I/O geometry invariants are audited against `src/loader/nam_json/`.
   - `NAM/wav.h` / `wav.cpp`: Audio WAV parsing for IR and stimulus loading are verified against `src/dsp/cabsim/` and validation harnesses.
   - `NAM/sequential.h` / `sequential.cpp`: Serial model pipeline composition, child channel routing, saturating prewarm summation, and rate reconciliation are fully audited and verified ([§6.6](#66-sequential-namcore-v060)).

3. **Plumbing and Host Infrastructure Out of Scope (Non-DSP):**

   - `NAM/registry.h`: C++ dynamic dispatch registry (Rust uses static enum and compile-time monomorphization).
   - `NAM/util.h` / `util.cpp`: Host utility and string formatting routines.
   - `NAM/compiler.h`: C++ compiler macros (`NAM_FORCE_INLINE`).
   - `NAM/version.h`: C++ version declaration header (intentionally bypassed in favor of [`variables.env`](https://github.com/fabiohl/NeuralAmpModeler-rs/blob/main/variables.env) commit pinning).
   - `Dependencies/AudioDSPTools/dsp/*` and `ResamplingContainer/*`: Auxiliary tools in upstream repositories not included by `NAM/` core headers and not part of neural inference.

### 0.1.1 Conditioning Blocks Outside the C++ Mirror

The reference renderer has no equivalent of the following engine-only blocks, so
they are **not** part of C++ parity claims:

- 5 Hz `DcBlocker` (`src/dsp/dc_blocker.rs`).
- `OutputLimiter` policies `Clamp`, `SoftClip` and `TruePeak` (`src/dsp/limiter.rs`).
- Per-sample `ParamSmoother` gain ramps (`src/dsp/smoother.rs`).
- `LoudnessNormalized` / `RmsNormalized` IR policies (`src/dsp/cabsim/level_policy.rs`);
  only `LegacyNamPlugin` mirrors the historical `-18 dB` C++ scaling.

Parity tests disable these blocks or select the legacy policy. A host that
enables them is intentionally departing from the reference renderer.

### 0.2 Numerical Scope & ISA Independence

This audit targets **numerical and architectural semantics**. NeuralAmpModeler-rs implements multiple SIMD dispatch backends (`scalar`, `avx2`, and opt-in `avx512`). All vector kernels are required to produce bit-exact or sub-ULP equivalent results to the scalar reference. ISA parity verification is enforced by dedicated cross-ISA test suites (`tests/parity/isa_parity.rs`) and the binary parity vector protocol (`NAMPARV1` via `nam_parity_vector`), maintaining strict separation between bit-exact cross-platform identity (`f32::to_bits()`) and C++ NAMCore/f64 perceptual and mathematical tolerance envelopes.

### 0.3 Architecture Audit Status

A historical isolated-host comparison of engine candidate `d3f2bcb` against baseline `6cdc047` reported `RT_A2_Dyn_Blended_CH3` above the 5% regression limit (approximately +6% to +7.5% in repeated runs), while the baseline control passed. The operator accepted continuation with reservations, not unconditional RT certification; the cause and current-HEAD performance require a fresh controlled investigation against the earlier comparable baseline. A newer quality contract is not, by itself, proof of non-regression against that baseline.

The statuses below summarize the documented fixtures and test scenarios, not exhaustive verification of every valid topology, operating condition, platform, or plugin feature. Intentional divergences and exclusions are recorded in this document; in particular, LSTM at 192 kHz is excluded (§2.7). Numerical measurements described as near-bit-exact are tolerance-based and do not imply bitwise identity. In the live C++ tests, some negative probes classify any renderer failure as a rejected capability; those outcomes do not establish the reason for rejection or constitute a successful audio comparison, even in strict mode. The valid LSTM-conditioner C++ probe verifies sample-by-sample parity between the production loader and NAMCore (`ESR = 4.1760e-12`, `SNR = 113.79 dB` over 512 samples at 48 kHz).

| Architecture         | Status                                                                                                                                                                                                                      | Reference Section                 |
|:-------------------- |:--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |:--------------------------------- |
| **LSTM**             | ✅ Verified in tested cases — Native f32 weights, tolerance-bounded interop vs NAMcore; multi-I/O dynamic path                                                                                                              | [§2](#2-lstm-architecture)        |
| **WaveNet A1**       | ✅ Verified in tested cases — Const-generic fast path & dynamic fallback pass golden gates; fail-closed A2 guards                                                                                                           | [§3](#3-wavenet-a1-architecture)  |
| **WaveNet A2**       | ✅ Verified in tested cases — Dynamic/Fast paths and feature fixture `wavenet_a2_max.nam` parity closed vs NAMcore/f64                                                                                                      | [§4](#4-wavenet-a2-architecture)  |
| **ConvNet**          | ✅ Verified in tested cases — Initialization and arithmetic comparisons, including silence prewarm and selected multi-channel/groups                                                                                        | [§6](#6-other-architectures)      |
| **Linear / CabSim**  | ✅ Verified in tested cases — Affine linear models, `SlimmableContainer`, and FIR CabSim cross-validated (v0.6.0 multi-channel tracked)                                                                                     | [§6](#6-other-architectures)      |
| **SlimmableWavenet** | ✅ Verified in tested cases — Dynamic channel slicing per-array, union breakpoints, and `render --slim` live C++ comparisons                                                                                                | [§6](#6-other-architectures)      |
| **Sequential**       | ✅ Verified in tested cases — Whole-chain live cross-validation vs C++ render (mono-interior/exterior composites, 44.1–192 kHz sweeps), f64 composition oracle, single-prewarm transient identity + detection-power control | [§6](#66-sequential-namcore-v060) |

---

## 1. Methodology & Dual-Oracle Governance

### 1.1 Correctness Axes

1. **Market Interoperability (NAMcore Oracle):** Assesses whether NeuralAmpModeler-rs reproduces the acoustic output of the C++ reference within floating-point tolerance across real community captures. Validated via committed golden fixtures (`tests/fixtures/*.bin`) and live C++ rendering (`tests/parity/cpp_parity.rs`).
2. **Mathematical Fidelity (f64 Oracle):** Assesses distance from pure mathematical evaluation using double precision (`f64`). Isolates precision losses resulting from `f32` accumulation, polynomial approximations, or algorithmic deviations.

### 1.2 Two-Oracle Governance Policy

NAMcore and the f64 oracle operate with **co-equal authority**:

| Oracle      | Question Answered                                                                     | Authority                          |
|:----------- |:------------------------------------------------------------------------------------- |:---------------------------------- |
| **NAMcore** | Does the engine match existing ecosystem captures? (Market interop)                   | Sole arbiter of interop parity     |
| **f64**     | What is the exact mathematical target, and how far is the engine from it? (Precision) | Sole arbiter of mathematical ideal |

**Disagreement Protocol:**
When NAMcore reports acceptable parity but the f64 oracle diverges significantly (or vice versa):

1. The divergence must be documented with measurements from both oracles.
2. A human reviewer must triage the root cause (C++ approximation, Rust structural difference, or oracle bug).
3. The catalog entry and test gates are marked `REVIEW_REQUIRED`.
4. Production code changes justified solely by improving one oracle while regressing the other are prohibited.

### 1.3 Reference Version Pinning

- **Pinned Reference:** Tag `v0.6.2` / commit `c52bc01c510fefeb466b674a6f4441719f690177` (incorporating [Core PR #361](https://github.com/sdatkinson/NeuralAmpModelerCore/pull/361): allocation-free `A2FastModel::Reset`/`SetMaxBufferSize`, 256-frame `kProcessChunkSize` chunking, and incremental tail-mirror writes; `WaveNetA2`/`WaveNetA2Dyn` already chunk at `WAVENET_MAX_NUM_FRAMES = 64`, reset without heap allocation, and use `MirroredBuffer`). Historical `v0.6.0` (`0b3d3c97b0859a3a8c92a8628c4dd89a25eb5842`) and `v0.6.1` (`91d7a1391d01f7081c055560393658828ba825ce`) measurements below retain their original attribution.
- **Plugin reference:** NeuralAmpModelerPlugin `v0.8.2` / `698c4e2f8ebb20da65229d3ebdcbd54efb4e6561` records Core gitlink `c52bc01c510fefeb466b674a6f4441719f690177`, matching the separately pinned Core `v0.6.2`. Earlier Plugin `v0.8.1` / `635c4ad3a88d4542fcecdc7b82707f68af49b126` recorded Core `91d7a1391d01f7081c055560393658828ba825ce` (`v0.6.1`), and `v0.8.0` / `ae6da2af21158f1fb5b10185c504811257a5fe36` recorded Core `d3189ed482ded880c128bf312941266c4fa5ceec`, which includes [Core PR #352](https://github.com/sdatkinson/NeuralAmpModelerCore/pull/352). A matching gitlink establishes source provenance, not numerical validation or plugin behavior.
- **Post-release Linear prewarm:** Rust returns the receptive field and clears FIR/FFT state directly (`src/models/linear.rs`), corresponding to the intent of Core PR #352. This code-level mapping alone is not a fresh numerical or end-to-end certification against that commit.
- **Plugin feature boundary:** The plugin's cabinet slot accepts WAV or NAM and supports 1-input/2-output models; the engine's multichannel model API is distinct from its dual-mono pipeline. A consumer must explicitly route multichannel models rather than infer plugin-level routing parity from model-loader support. Plugin-level state, routing and user-interface behavior are not certified by this engine map.
- **Mirror Location:** `third-party/NeuralAmpModelerCore/` (populated via `utils/setup-third-party.sh`).
- **Build Entry Point:** `utils/ensure_namcore_render.sh` builds the release C++ `render` binary (`build/namcore_render/tools/render`).

### 1.4 Verification Layers

The fixture supply chain and test gates follow a 3-layer architecture detailed in [`docs/fixtures.md`](fixtures.md) and [`docs/testing.md`](testing.md):

- **Layer 0 (Generation):** `tests/fixtures/golden_gen_build.sh` queries the Rust catalog registry (`src/testing/catalog/golden.rs::GOLDEN_GEN_CATALOG`) and executes the C++ `render` tool to emit `.bin` reference files.
- **Layer 1 (Committed Goldens):** `tests/models/golden_vectors.rs` validates the Rust engine against pre-committed `.bin` fixtures without requiring a C++ toolchain.
- **Layer 2 (Live Cross-Validation):** `tests/parity/cpp_parity.rs` builds and executes the C++ `render` tool on the fly, performing live comparison across multiple sample rates.
- **Integrity Gates:** `tests/fixtures/.golden_manifest.sha256` ensures fixture freshness. Thresholds are defended against regressions by meta-tests in `tests/models/threshold_calibration.rs`.
- **f64 helper behavior:** Threshold comparisons use `try_compute_esr_f64`, which rejects mismatched lengths, empty inputs, and non-finite samples. `compute_esr_f64` remains available for backward compatibility and informational metrics, retaining common-prefix and empty-input behavior. The generic `try_oracle_forward` accepts only mono Linear geometry; callers with multichannel Linear models must use `oracle_linear_multichannel`.

---

## 2. LSTM Architecture

Audited against `NAM/lstm.h`, `NAM/lstm.cpp`, and corresponding Rust modules:

- Models: [`src/models/lstm/`](../src/models/lstm/)
- Gate Kernels: [`src/math/lstm/gates.rs`](../src/math/lstm/gates.rs)
- Loader & Transpose: [`src/loader/dispatcher/lstm/`](../src/loader/dispatcher/lstm/), [`src/loader/transpose/lstm.rs`](../src/loader/transpose/lstm.rs)

### 2.0 Supported Sample Rates

| Model                         | Golden Vectors (v1) | Golden Vectors (v2)        | Live C++ Parity (v2)       |
|:----------------------------- |:-------------------:|:--------------------------:|:--------------------------:|
| BossLSTM-1×16                 | 48 kHz              | 44100, 48000, 88200, 96000 | 44100, 48000, 88200, 96000 |
| BossLSTM-2×8                  | 48 kHz              | 44100, 48000, 88200, 96000 | 44100, 48000, 88200, 96000 |
| LSTM Official (1×3)           | 48 kHz              | 48000                      | 48000                      |
| LSTM Synthetic (1/2/3 layers) | 48 kHz              | 48000                      | 44100, 48000, 88200, 96000 |

*Note: 192 kHz is excluded across all LSTM evaluations across long continuous sequences (unadjudicated cause, [§2.7](#27-192-khz-evaluation-exclusion)).*

### 2.1 Reference Algorithm (`NAM/lstm.cpp`)

A stack of $N$ recurrent cells, processing one sample at a time, followed by an affine head:

$$
\begin{aligned}
[i, f, g, o]^T &= W_l \cdot [x_t; h_{t-1}] + b_l \\
c_t &= \sigma(f) \odot c_{t-1} + \sigma(i) \odot \tanh(g) \\
h_t &= \sigma(o) \odot \tanh(c_t) \\
y_t &= W_{\text{head}} \cdot h_{t, \text{last}} + b_{\text{head}}
\end{aligned}
$$

Gate ordering in memory is fixed to **I, F, G, O** at strides `0, H, 2H, 3H` (`lstm.cpp:40-44`). By default (`Activation::using_fast_tanh = false`), C++ evaluates exact libm `expf` for $\sigma$ and $\tanh$.

### 2.2 Structural Implementation Mapping

| C++ Reference (`NeuralAmpModelerCore/`)                            | Rust Implementation (`src/`)                                           | Verdict                                                                                                                                                  |
|:------------------------------------------------------------------ |:---------------------------------------------------------------------- |:-------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `LSTMCell::process_` gate math (`lstm.cpp:31-66`)                  | `math/lstm/gates.rs` + `models/lstm/layer_kernels.rs`                  | ✅ Exact match in gate ordering and arithmetic formulations                                                                                              |
| Row-major gate weights `[4H × (I+H)]` (`lstm.cpp:19-21`)           | `LstmLayer::input_hidden_weights` loaded via `read_lstm_weights_into`  | ✅ Byte-for-byte layout correspondence                                                                                                                   |
| Bias `[4H]`, init hidden `[H]`, init cell `[H]` (`lstm.cpp:22-28`) | `read_lstm_layer` sequentially parses bias, hidden-init, and cell-init | ✅ Exact sequential match                                                                                                                                |
| 2-layer chain (`lstm.cpp:151-153`)                                 | `LstmModel2` software-pipelined chain (`model2.rs`)                    | ✅ Bit-exact sequential stacking, optimized for ILP                                                                                                      |
| Linear head projection (`lstm.cpp:161-164`)                        | `dot_product(..) + head_bias` with compensated accumulation            | ✅ Same mathematical projection; floating-point accumulation can differ                                                                                  |
| Prewarm length: `0.5 × sample_rate` (`lstm.cpp:125-132`)           | `prewarm_samples()` computes identical `(0.5 * sr) as usize`           | ✅ Exact formula match                                                                                                                                   |
| Reset prewarm opt-out (`dsp.cpp:130-139`)                          | `NamModel::reset()` respects `prewarm_on_reset()` (default `true`)     | ⚠️ Deliberate divergence (DEC-03): prewarm policy matches, but a Rust reset always clears LSTM state while C++ without prewarm retains file-loaded state |

### 2.3 Weight Storage & Layout

Weights are laid out sequentially: `[W_ih, W_hh] -> bias -> hidden_init -> cell_init` per layer, followed by `head_weights -> head_bias`. `src/loader/dispatcher/lstm/weights.rs` and `src/loader/transpose/lstm.rs` parse this stream directly into memory. `WeightCursor::verify_exhausted()` enforces fail-closed validation against size mismatches.

### 2.4 Catalog Dispatch

[`src/loader/nam_json/topology/lstm.rs`](../src/loader/nam_json/topology/lstm.rs) routes valid topologies:

- `(1, 3)` → `LstmModel1<3, 4, 12>` (official bundled example)
- `(1, H)` where $H \in \{8, 12, 16, 24, 40\}$ → `LstmModel1<H, H+1, 4H>`
- `(2, H)` where $H \in \{8, 12, 16, 24\}$ → `LstmModel2<H, H+1, 2H+H, 4H>`
- Any other valid geometry → `LstmModelDyn` (heap-allocated dynamic layer chain)

Topologies declaring `num_layers == 0`, `num_layers > 16`, or `hidden_size > 1024` are rejected at detection with `Err(JsonError::UnsupportedTopology)`.

### 2.5 Precision & Measured Parity

Backbone weights are stored in native `f32` vectors (`AlignedVec<f32>`), matching C++ `Eigen::MatrixXf`. This avoids dequantization latency and guarantees high numerical convergence.

In Standard mode (universal default), activation functions execute exact polynomial exp-based kernels (error $\sim 2 \times 10^{-7}$). In Fast mode, Padé [5,4] rational $\tanh$ and minimax degree-17 $\sigma$ are used.

**Measured Interop Results (Standard Mode @ 48 kHz, [`quality-contract_x86_zen3_laptop.json`](quality-contract_x86_zen3_laptop.json)):**

| Model         | ESR vs. NAMcore | ESR vs. f64 Ideal | SNR (dB) | MR-STFT  | Parity Verdict                  |
|:------------- |:---------------:|:-----------------:|:--------:|:--------:|:------------------------------- |
| BossLSTM-1×16 | 8.51e-12        | 9.08e-13          | 110.7    | 2.82e-05 | ✅ Near-bit-exact               |
| BossLSTM-2×8  | 1.00e-11        | 5.78e-13          | 110.0    | 1.65e-05 | ✅ Near-bit-exact / noise floor |
| LSTM Official | 7.86e-13        | 2.71e-12          | 121.0    | 3.08e-05 | ✅ Near-bit-exact               |

### 2.6 Multi-Channel I/O Topology Scope

Canonical const-generic static profiles (`LstmModel1`, `LstmModel2`) are monomorphic mono paths optimized for single-channel guitar/bass workflows. Multi-channel LSTM topologies (`in_channels > 1` or `out_channels > 1`) route to `LstmModelDyn` in the dynamic loader path.

**Provenance & Fail-Closed Bounds (DEC-LSTM-01):**

- **Channel Bounds:** `in_channels` and `out_channels` are strictly bounded by `MAX_LSTM_IO_CHANNELS` (512, aligned with `MAX_LINEAR_CHANNELS` to prevent DoS/OOM on hostile dimensions). Zero channels (`in_channels == 0` or `out_channels == 0`) or channels exceeding 512 are rejected immediately with `NamErrorCode::InvalidFeatureTopology` (`E1316`).
- **`input_size` Handling:** If `input_size` is omitted in the model config, Rust resiliently infers `input_size = in_channels.unwrap_or(1)` for backwards compatibility with synthetic and community models (DEC-LSTM-01). When explicitly provided, `input_size` must strictly match `in_channels` and be $\le 512$; any discrepancy or zero value fails closed with `E1316`.
- **Pre-allocation Arithmetic:** Both `checked_lstm_weight_count_io` and dynamic builders enforce checked multiplication on head projection (`out_channels * hidden_size`) and layer weight counts before any heap allocation, guaranteeing robust fail-closed defense against integer overflows.

### 2.7 192 kHz Evaluation Exclusion

**Status:** Measured at 192 kHz (960,000 samples); golden exclusion retained (`Exclude192k`).
Measured over 5 s (960,000 samples) at 192 kHz (`cpp_parity::test_lstm_192k_long_drift_and_fragmentation_parity`, release). The direct `NAMCore`↔`f64` comparison is now printed by the same probe: full-window `Rust↔C++=93.11 dB`, `Rust↔f64=95.90 dB`, `C++↔f64=93.54 dB` for `BossLSTM-1x16` (`v2_stress`); in the localized `[240k..480k]` window `Rust↔f64=95.87 dB`, `Rust↔C++=88.92 dB`, `C++↔f64=89.26 dB`. Full provenance, 1–5 s cumulative windows, NAMB v1/v2 inventory and golden-scope facts are in [`lstm-192khz-namb-golden-diagnostics.md`](lstm-192khz-namb-golden-diagnostics.md).

- **Determinism & fragmentation:** Both `BossLSTM-1x16` and `BossLSTM-2x8` are bit-identical across regular (`64`) and irregular (`[13, 37, 128, 256]`) block sizes and across `reset()` (`max_diff = 0.0`), with both `v2_stress` and `sine_0.35`.
- **Full 960k vs. windowed fidelity (`v2_stress`):** `BossLSTM-2x8` stays at `SNR = 106.43 dB` vs. NAMCore C++ (`ESR = 2.276e-11`) and `105.81 dB` vs. `f64` (`ESR = 2.627e-11`). `BossLSTM-1x16` measures `SNR = 93.11 dB` overall vs. NAMCore C++ (`ESR = 4.884e-10`) and `95.90 dB` vs. `f64` (`ESR = 2.571e-10`), with a localized dip in `win[240k..480k]` (`SNR = 88.92 dB` vs. C++, `Cpp_vs_f64 = 89.26 dB`, while `Rust_vs_f64 = 95.87 dB`). Uncompensated C++ cell accumulation is a candidate contributor, not an isolated cause ([§2.8.2](#282-technical-analysis-of-oracle-divergence-on-bosslstm-116)). On `sine_0.35`, SNR remains flat across all windows (`109.7 dB` on `1x16`; `119.1 dB` on `2x8`).
- **Policy:** Because `BossLSTM-1x16` @ 192 kHz sits at `93.11 dB` against the `93.0 dB` catalog floor calibrated for 44.1–96 kHz, 192 kHz stays excluded from `V2GenScope::Exclude192k` (`src/testing/catalog/golden.rs`) without relaxing existing thresholds or goldens. All catalog LSTM captures remain verified at `[44100, 48000, 88200, 96000]`.

### 2.8 Activation Functions & Oracle Divergence Analysis

#### 2.8.1 Activation Mapping Matrix

LSTM gate computation relies on hyperbolic tangent ($\tanh$) for cell input activation and output squashing, and sigmoid ($\sigma$) for forget, input, and output gating. The table below details the mathematical formulation and precision implementation across engines and execution modes:

| Engine / Mode                                        | Activation Function | Implementation / Kernel                                                                               | Max Error / Bound                                                             | Source File                                     |
|:---------------------------------------------------- |:------------------- |:----------------------------------------------------------------------------------------------------- |:----------------------------------------------------------------------------- |:----------------------------------------------- |
| **NAMCore C++** (`using_fast_tanh = false`, default) | $\tanh(x)$          | `std::tanh(x)` (libm `float`)                                                                         | IEEE 754 f32 precision                                                        | `NAM/activations.h:20`                          |
|                                                      | $\sigma(x)$         | `1.0f / (1.0f + expf(-x))` (libm `expf`)                                                              | IEEE 754 f32 precision                                                        | `NAM/activations.h:24`                          |
| **NAMCore C++** (`using_fast_tanh = true`, opt-in)   | $\tanh(x)$          | `fast_tanh(x)` rational approximation                                                                 | $\approx 10^{-3}$ relative error                                              | `NAM/activations.h:29`                          |
|                                                      | $\sigma(x)$         | `fast_sigmoid(x)` rational approximation                                                              | $\approx 10^{-3}$ relative error                                              | `NAM/activations.h:34`                          |
| **Rust Prod (`Standard`, default)**                  | $\tanh(x)$          | `simd_tanh_poly_avx2` / `scalar_tanh_poly` (degree-6 Taylor/minimax exp: $\frac{e^{2x}-1}{e^{2x}+1}$) | $< 2.4 \times 10^{-7}$ absolute error                                         | `src/math/activations/tanh/high_fidelity.rs`    |
|                                                      | $\sigma(x)$         | `simd_sigmoid_poly_avx2` / `scalar_sigmoid_poly` ($\frac{1}{1 + e^{-x}}$ via exact exp)               | $\le 2.1 \times 10^{-7}$ absolute error                                       | `src/math/activations/sigmoid/high_fidelity.rs` |
| **Rust Prod (`Fast`, opt-in)**                       | $\tanh(x)$          | `simd_tanh_avx2` (Padé [5,4] rational approximant, clamped $\|x\| \le 4.0$)                           | $\approx 2.32 \times 10^{-3}$ on $[-4, 4]$                                    | `src/math/activations/tanh/production.rs`       |
|                                                      | $\sigma(x)$         | `simd_sigmoid_avx2` / `scalar_minimax_sigmoid` (degree-17 Lawson minimax)                             | $\approx 4.09 \times 10^{-4}$ on $[0, 4]$ ($4.77 \times 10^{-4}$ on $[4, 8]$) | `src/math/activations/sigmoid/production.rs`    |
| **f64 Reference Oracle**                             | $\tanh(x)$          | `f64::tanh(x)` (64-bit IEEE double float)                                                             | Exact machine epsilon ($\approx 2.2 \times 10^{-16}$)                         | `src/testing/reference_oracle/mod.rs`           |
|                                                      | $\sigma(x)$         | `1.0 / (1.0 + (-x).exp())` (64-bit IEEE double float)                                                 | Exact machine epsilon ($\approx 2.2 \times 10^{-16}$)                         | `src/testing/reference_oracle/mod.rs`           |

#### 2.8.2 Technical Analysis of Oracle Divergence on BossLSTM-1×16

On `BossLSTM-1x16`, the measured baseline demonstrates an apparent anomaly where the Rust engine aligns more closely with the ideal mathematical oracle than with the upstream C++ implementation:

- $\text{ESR}(\text{Rust Standard} \times \text{f64 Oracle}) = 9.08 \times 10^{-13}$ ($\text{SNR} = 120.4\text{ dB}$)
- $\text{ESR}(\text{Rust Standard} \times \text{NAMCore C++}) = 8.51 \times 10^{-12}$ ($\text{SNR} = 110.7\text{ dB}$)

**Candidate explanation: Kahan compensation vs. uncompensated float truncation.** The measurements below are consistent with this explanation, but do not isolate its contribution from activation approximations and other numerical differences; a controlled ablation is needed before assigning a definitive root cause:

1. In LSTM recurrent cells, the state recurrence updates as:
   $$c_t = f_t \odot c_{t-1} + i_t \odot g_t$$
2. In NAMCore C++ (`NAM/lstm.cpp:52`), this step is computed as naive uncompensated single-precision float addition:
   `c[i] = f[i] * c[i] + in[i] * g[i];`
   Over sequences of thousands of audio frames, single-precision (24-bit mantissa) floating-point addition accumulates directional roundoff error and low-order truncation bias.
3. In Rust (`src/models/lstm/layer_kernels.rs` and `src/math/lstm/gates.rs`), the recurrent cell state accumulation uses **Kahan-compensated summation** (`cell_error`), explicitly tracking and compensating low-order rounding residual at each frame step.
4. The lower measured error against the f64 oracle is consistent with compensation helping this fixture, but the measurements do not isolate its contribution from activation approximations or other numerical differences.
5. The observed residuals do not by themselves establish the contribution of each source of error. Both comparisons remain above 110 dB SNR for this fixture; no production-kernel change follows from these measurements alone.

---

## 3. WaveNet A1 Architecture

Audited against `NAM/wavenet/model.h`, `NAM/wavenet/model.cpp`, and corresponding Rust modules:

- Models: [`src/models/wavenet/`](../src/models/wavenet/)
- Dispatchers: [`src/loader/dispatcher/wavenet/`](../src/loader/dispatcher/wavenet/)
- Topology: [`src/loader/nam_json/topology/wavenet/`](../src/loader/nam_json/topology/wavenet/)

### 3.1 Architecture Overview: Const-Generic Monomorphization

In C++, `nam::wavenet::WaveNet` is a single generic Eigen-based implementation (`detail::LayerArray` / `detail::Layer`).
NeuralAmpModeler-rs introduces const-generic monomorphization for the four predominant channel geometries:

- **Standard:** 16 channels, dilations `[1, 2, ..., 512]` $\times 2$ arrays (`WaveNetModel<16, 3, 8>`)
- **Lite:** 12 channels, dilations `[1, ..., 64]` + `[128, ..., 512, 1, ..., 512]` (`WaveNetModel<12, 3, 6>`)
- **Feather:** 8 channels, Lite-shaped dilations (`WaveNetModel<8, 3, 4>`)
- **Nano:** 4 channels, Lite-shaped dilations (`WaveNetModel<4, 3, 2>`)
- **Dynamic Fallback:** Non-standard geometries route to `WaveNetModelDyn`.

### 3.2 Structural Implementation Mapping

| C++ Reference (`NAM/wavenet/model.cpp`)                                         | Rust Implementation (`src/models/wavenet/`)                          | Verdict                                                                                                                           |
|:------------------------------------------------------------------------------- |:-------------------------------------------------------------------- |:--------------------------------------------------------------------------------------------------------------------------------- |
| `detail::LayerArray::ProcessInner` cascade (`model.cpp:450-511`)                | `WaveNetLayerArray::process_block_internal` (`layer_array.rs`)       | ✅ Rechannel → layer stack → head accumulate → head rechannel                                                                     |
| `detail::LayerArray` head rechannel `Conv1D` (`model.cpp:399-404, 955-990`)     | `HeadRechannelDyn` (`layer_array_dyn.rs`)                            | ✅ Bit-identical Dense ($k=1, dil=1$) or dilated Conv1d ($k>1 \lor dil>1$)                                                        |
| `detail::Layer::Process` conv + mixin + activation (`model.cpp:166-376`)        | `WaveNetLayer::process_block_internal` (`layer.rs`)                  | ✅ Exact arithmetic match for ungated feedforward processing                                                                      |
| `detail::Layer` `layer1x1_post_film` execution (`model.cpp:285-291, 1228-1232`) | `WaveNetA2Dyn::process_frame`, `conv1d_ch{3,8}` simd                 | ✅ Unconditionally applied outside gating mode; fails closed if `!layer1x1`                                                       |
| `WaveNet::process` conditioning + stack flow (`model.cpp:744-832`)              | `WaveNetModel::process` / `WaveNetModelDyn::process`                 | ✅ Matching cascade flow                                                                                                          |
| Prewarm receptive field calculation (`model.cpp:436-442, 615-620`)              | `FreeWavenetGeometry::receptive_field()`, dynamic prewarm backfill   | ✅ Exact match with C++ receptive field summation ($\Sigma dil \cdot (k-1) + dil_{head} \cdot (k_{head}-1)$)                      |
| Per-layer `kernel_sizes` array (`model.cpp:1003-1032`)                          | `FreeWavenetGeometry::layer_kernel_sizes`, `build_wavenet_array_dyn` | ✅ Verified — distinct kernel per layer, `kernel_size`↔`kernel_sizes` exclusivity, length/ceiling rejection, C++/f64/NumPy parity |

### 3.3 Analytical Prewarm Shortcut

C++'s `DSP::prewarm()` iteratively processes zeros for the duration of the receptive field: $\mathcal{O}(\text{receptive\_field})$ passes.
Because an ungated causal feedforward stack fed by constant zero input converges to a deterministic fixed point, NeuralAmpModeler-rs calculates this fixed point **analytically in $\mathcal{O}(\text{layers})$**:

1. Evaluates a single zero-input frame through the rechannel layer.
2. For each layer in order, replicates the converged output across the entire history buffer (`copy_within`, `layer_array.rs`) before advancing.
3. Propagates the converged scalar to subsequent layers.

This shortcut produces mathematical equivalence to iterative settling while eliminating startup latency.

### 3.4 Fail-Closed Rejection of A2 Features in A1

The A1 path rejects configurations declaring A2 features at topology parsing time (`src/loader/nam_json/topology/wavenet/guardrail.rs` and `mod.rs`):

- `gated: true` or `gating_mode` $\in \{\text{"gated"}, \text{"blended"}\}$
- `head1x1` active
- `layer1x1.active == false` or `layer1x1.groups > 1`
- Any FiLM parameter definition
- Non-trivial `secondary_activation`

Topologies containing any of the above return `WavenetTopologyResult::Rejected("A2 feature not supported in WaveNet A1")`.

**Per-layer `kernel_sizes`.** The A1 free-geometry path now accepts the canonical NAMCore `kernel_sizes` array (`NAM/wavenet/model.cpp:1003-1032`): one kernel per layer, validated against the array `dilations` length, `kernel_size`/`kernel_sizes` are mutually exclusive, and every kernel must be in `1..=MAX_KERNEL_SIZE`. The dynamic engine reads and processes each layer with its own kernel, the shared receptive-field calculation feeds loader/metadata/prewarm, and a catalog SKU is only matched when all per-layer kernels are homogeneous and equal to `3`. Fixture `tests/fixtures/models/wavenet_per_layer_kernels.nam` is accepted by pinned NAMCore `render` and matches the Rust f32 engine, the Rust f64 oracle and the independent NumPy anchor (`tests/models/wavenet_geometry_parity_test.rs`). The legacy scalar `kernel_size` remains the homogeneous fallback.

**`layer1x1` provenance.** The C++ A1 default is `layer1x1_active = true` (`wavenet/model.cpp:945-954`), and the Rust A1 engine always consumes the 1×1 block, so the default-on configuration `{"active": true, "groups": 1}` (or an absent key) is accepted and produces bit-exact output. Only an explicit `active == false` (which the engine cannot reproduce) or `groups > 1` (grouped 1×1 weights the engine does not build) is rejected, with the message marker `"not supported in the Rust A1 engine"`.

### 3.5 Measured Interop Metrics

Measured against NAMcore baseline at 48 kHz ([`quality-contract_x86_zen3_laptop.json`](quality-contract_x86_zen3_laptop.json)):

| Model                   | ESR vs. NAMcore | ESR vs. f64 Ideal | SNR (dB) | MR-STFT  | Parity Verdict          |
|:----------------------- |:---------------:|:-----------------:|:--------:|:--------:|:----------------------- |
| WaveNet Standard (CH16) | 2.31e-14        | 9.05e-15          | 136.4    | 6.46e-06 | ✅ Near-bit-exact floor |
| WaveNet Feather (CH8)   | 4.74e-14        | 2.00e-14          | 133.2    | 8.77e-06 | ✅ Near-bit-exact floor |
| WaveNet Nano (CH4)      | 8.70e-14        | 3.05e-14          | 130.6    | 7.48e-06 | ✅ Near-bit-exact floor |
| EVH-5150-Lite (CH12)    | 1.46e-12        | 2.64e-13          | 118.4    | 4.75e-06 | ✅ Near-bit-exact       |
| WaveNet Official (CH3)  | 9.03e-14        | 6.13e-14          | 130.4    | 1.66e-05 | ✅ Near-bit-exact floor |

**Scenario provenance for WaveNet Official.** The table row above is the short
fidelity fixture at 48 kHz. The five-second v2 stress signal at the same rate is
a different measurement: SNR 121.2 dB, ESR 7.66e-13, MR-STFT 1.26e-4
(`test_golden_vectors_v2_wavenet_official`, local Linux x86-64-v3). The 14 dB
SNR / 3.5e-2 ESR / 0.45 MR-STFT gate applies to that v2 scenario; it is not a
calibration derived from the short row. No threshold change is implied by
either measurement.

### 3.6 Formal `condition_dsp` Specification

`condition_dsp` embeds an auxiliary sub-model that modulates the main network:

- **C++ Sizing & Assertions:** `_condition_output` has dimensions `[condition_dsp->NumOutputChannels(), maxBufferSize]` (`model.cpp:656-660`). C++ enforces construction-time assertions that `condition_dsp->NumInputChannels() == NumInputChannels()` and `layer_array.condition_size == condition_dsp->NumOutputChannels()`, throwing `std::runtime_error` on mismatch.
- **Parent Input, Layer-0, and Output Channel Validation:** Both the A1/dynamic dispatcher (`src/loader/dispatcher/wavenet/dynamic.rs`) and A2 factory (`src/loader/dispatcher/wavenet/static_factory.rs`) validate `condition_dsp.num_input_channels() == parent_in_channels`, enforce `config.in_channels == layers[0].input_size`, and validate `condition_dsp.num_output_channels() <= array.condition_size` across all layer arrays (while preserving documented P5 output broadcast when `dsp_ch < condition_size`; LSTM conditioners are held to exact equality instead — see the Exact-Match bullet below). Core v0.6.2 instead requires exact output equality for every conditioner architecture; non-LSTM broadcast is therefore an intentional Rust acceptance extension, not C++ acceptance parity. Unconditioned multi-array A2 cascades validate `condition_size <= parent_in_channels` across arrays and slice conditioning inputs by `condition_size` rather than residual `input_size` (`src/models/a2/model/dynamic/process.rs`).
- **Python Trainer Constraints:** The upstream trainer (`nam/models/wavenet/_wavenet.py:142-155`) only supports WaveNet as `condition_dsp`; any other architecture raises `NotImplementedError`.
- **Exact-Match Validation for LSTM Condition DSP:** LSTM `condition_dsp` sub-models are accepted only when their output channels exactly match every layer array's `condition_size` (mirrors the C++ construction-time rule); other geometries fail closed. The channel-incompatible fixture is rejected concordantly with C++; the channel-compatible fixture loads (see [§7.5](#75-concordant-rejection-ledger-known_gapcondition_lstm_rejected_by_both)). RT/performance certification (operator host + `tests-long`) remains pending.
- **f64 Oracle Independence:** `tests/parity/reference_oracle_f64.rs::test_oracle_vs_python_anchor_condition_lstm` feeds a fixture through the standalone f64 mathematical oracle, which does not pass through the production loader/dispatcher. The original fixture is structurally invalid and rejected by both engines; the channel-compatible fixture loads in the Rust engine under exact-match validation (see [§7.5](#75-concordant-rejection-ledger-known_gapcondition_lstm_rejected_by_both)).
- **Head Scale Positioning:** Both production and validation oracles read `head_scale` strictly from the final position of the weight stream, matching upstream binary serializations.

---

## 4. WaveNet A2 Architecture

Audited against `NAM/wavenet/a2_fast.h/.cpp` (fast path), `NAM/wavenet/model.cpp` (generic fallback), and corresponding Rust modules:

- Models: [`src/models/a2/`](../src/models/a2/)
- Dynamic Cascade: [`src/models/a2/model/cascade/`](../src/models/a2/model/cascade/)
- Topology: [`src/loader/nam_json/topology/a2.rs`](../src/loader/nam_json/topology/a2.rs)

### 4.0 Provenance

The specification and conceptual foundation of the WaveNet A2 architecture originate from the author's public presentation: <https://youtu.be/24FCS8tFHcE>. See cross-reference in [docs/architecture.md](architecture.md#5-wavenet-a2-architecture).

### 4.1 Topology Classification & Fast Path

`src/loader/nam_json/topology/a2.rs::is_a2_shape` replicates the 20 structural checks defined in `a2_fast.cpp:is_a2_shape()`:

- Layer count = 23, single layer array, no post-stack head.
- Channels $\in \{3, 8\}$ (Lite / Full) with `channels == bottleneck`.
- Exact dilation patterns and kernel sizes ($K=3$, degridded odd dilations).
- Activation = `LeakyReLU(0.01)`.
- Zero active FiLM slots, gating disabled, `head1x1` disabled, groups = 1.

Models matching these constraints route to `WaveNetA2<3>` or `WaveNetA2<8>`. Topologies with FiLM (including empty-object `{}` slots, which default `active = true, shift = true, groups = 1` per `NAM/wavenet/model.cpp:1205-1215`, vs. `a2_fast.cpp:854` only checking explicit `"active": true`), gating (`gating_mode` `"gated"`/`"blended"`, or legacy `gated: true`), blending, cascade arrays, or non-unity groups route to `WaveNetA2Dyn` or `WaveNetA2Cascade`. Malformed FiLM/gating/activation declarations fail closed (`E1221`/`E1305`) via `src/loader/nam_json/topology/a2.rs` and `src/loader/nam_json/topology/wavenet/a2_validation.rs`.

### 4.2 Measured Interop Metrics (Fast & Dynamic Paths)

Measured against NAMcore at 48 kHz ([`quality-contract_x86_zen3_laptop.json`](quality-contract_x86_zen3_laptop.json)):

| Variant / Fixture                | ESR vs. NAMcore | ESR vs. f64 Ideal | SNR (dB) | MR-STFT  | Parity Verdict          |
|:-------------------------------- |:---------------:|:-----------------:|:--------:|:--------:|:----------------------- |
| WaveNet A2-Full (CH8, Fast)      | 1.46e-13        | 7.83e-14          | 128.3    | 1.68e-05 | ✅ Near-bit-exact floor |
| WaveNet A2-Lite (CH3, Fast)      | 8.36e-14        | 1.82e-14          | 130.8    | 9.54e-06 | ✅ Near-bit-exact floor |
| WaveNet A2-FiLM-Full (CH8, Dyn)  | 1.20e-14        | 7.26e-15          | 139.2    | 7.13e-06 | ✅ Near-bit-exact floor |
| WaveNet A2-FiLM-Lite (CH3, Dyn)  | 3.18e-13        | 1.44e-13          | 125.0    | 1.09e-05 | ✅ Near-bit-exact       |
| WaveNet A2 Dynamic Gated (CH8)   | 2.81e-14        | 1.84e-14          | 135.5    | 9.33e-06 | ✅ Near-bit-exact floor |
| WaveNet A2 Dynamic Blended (CH3) | 5.10e-14        | 2.96e-14          | 132.9    | 1.01e-05 | ✅ Near-bit-exact floor |

### 4.3 ✅ Retired A2-Max rejection gate: `wavenet_a2_max.nam` — parity verified

**Status:** Resolved. Former fail-closed guard (`reject_wavenet_a2_max_class`) retired.

Production f32 × C++ golden + f64 oracle:

| Evaluation Pair              | Metric                                                       | Status                               |
|:---------------------------- |:------------------------------------------------------------ |:------------------------------------ |
| **Rust f32 × C++ Golden V1** | **SNR = 135.90 dB** (ESR ≈ 2.57e-14, n=2048)                 | ✅ Parity verified (Gate 1, ≥ 90 dB) |
| **Rust f32 × C++ Golden V2** | **SNR = 135.97 dB** (ESR ≈ 2.53e-14, 48 kHz)                 | ✅ Parity verified (Gate 1, ≥ 90 dB) |
| **Rust f32 × f64 Oracle**    | **SNR = 136.65 dB** (ESR ≈ 2.16e-14, n=2048, prewarm-paired) | ✅ Triple parity closed — Case A     |
| **f64 Oracle × C++ Golden**  | **SNR = 137.01 dB** (ESR ≈ 1.99e-14, n=2048, prewarm-paired) | ✅ Triple parity closed — Case A     |

Root causes fixed (see §4.3.2 historical record below):
secondary-activation parser, grouped-FiLM scale/shift rows, last-layer
residual in cascade, head-seed ring position. The f64 reference oracle
ported these 4 semantics — plus grouped dilated conv (`groups_input`),
per-slot FiLM channel dims, `PReLU`/`LeakyHardTanh` activations, single-value
activation/gating parsers, and zero-feed prewarm pairing — into the f64 oracle
(`src/testing/` only, zero production change), closing the H0 triple to Case A.
Evidence: `test_h0_triple_decomposition --ignored` (all three legs ≥ 90 dB).

#### 4.3.1 Architectural Facts & Verified Invariants

`wavenet_a2_max.nam` combines multiple advanced topology features:

- **Main Network:** $\text{CH}=4, \text{BN}=4, \text{condition\_size}=8, K=4, 2 \text{ layers}$.
- **FiLM Modulation:** 8 FiLM slots active per layer ($16$ total), all with `shift = true`.
- **Grouped Convolutions:** `head1x1.groups = 2`, `groups_input_mixin = 4`, `layer1x1.groups = 2`.
- **Conditioning Sub-Model:** Nested 2-array `WavenetA2Cascade` with `head_size = 4` on Array 0 and `head_size = 8` on Array 1.

**Structural Verification Summary:**

1. **Weight Budget:** Consumes exactly **818** weights in the main network and **1052** weights in `condition_dsp` (Array 0: 617, Array 1: 434, head_scale: 1). Zero orphan or missing weights.
2. **FiLM Layout:** All 16 FiLM slots match theoretical offset formulas (`weights_layout.rs`) with zero memory overlap.
3. **Grouped Layouts:** Row-major group-to-output mapping verified in `src/models/a2/model/dynamic/build.rs`.
4. **Cascade Buffer Stride:** Multi-channel buffer indexing and slicing verified (`max_diff = 0.0` across 64-sample and 256-sample chunks).

#### 4.3.2 Root Divergence Analysis (Historical — Case Closed)

> Historical record. During the investigation, `f64 Oracle × C++ Golden`
> diverged ($ESR \approx 0.89$, Case D): the mathematical reference oracle
> itself diverged from C++ NAMcore for multi-array cascades, so comparing Rust
> against f64 measured only internal consistency, not market parity.
>
> The primary divergence area was isolated to **nested multi-array cascade
> conditioning and multi-head propagation graph interactions** within C++ Eigen.
> Speculative modifications to Rust production code without ground-truth
> intermediate tensor dumps were halted at the time.
>
> **Outcome:** the four production fixes (secondary-activation parser,
> grouped-FiLM scale/shift rows, last-layer residual in cascade, head-seed ring
> position) closed Case D — production f32 × C++ golden now verifies at
> **SNR 135.90 dB (V1)** / **135.97 dB (V2)** (table in §4.3 above). Case D is
> closed and will not be reopened on this evidence.

#### 4.3.3 Reopening Criteria (Historical — Guard Retired)

> Historical record. The former fail-closed guard
> `reject_wavenet_a2_max_class` required, before its retirement:
>
> 1. Intermediate per-frame tensor dumps (Array 0 output, residual projection, Array 1 output, layer FiLM outputs) extracted from instrumented C++ NAMcore.
> 2. A single hypothesis demonstrating isolated $\Delta\text{SNR} \gg 10\text{ dB}$.
> 3. Rust production × C++ golden reaching $\text{SNR} \ge 90.0\text{ dB}$ across standard test inputs with zero regression in neighboring models.
>
> **Current state:** all three conditions are superseded — the guard is retired
> (now unconditional `Ok`), and the active CI gates are listed in §7.1
> (`test_wavenet_a2_max_dispatch_accepted` asserting `Ok`,
> `test_measure_a2_max_snr_vs_golden`, `test_measure_a2_max_v2_snr_vs_golden`,
> `test_golden_vectors_wavenet_a2_max`).

---

## 5. Shared DSP Engine Semantics

### 5.1 Sample Rate Default Policy & Decision DEC-01

- **C++ Reference:** Uses `NAM_UNKNOWN_EXPECTED_SAMPLE_RATE = -1.0` (`NAM/dsp.h:30`) when `sample_rate` is missing from the JSON config, which evaluates prewarm to 1 sample.
- **NeuralAmpModeler-rs Standalone Policy:** Defaults missing `sample_rate` to **48000.0 Hz** (`DEFAULT_SAMPLE_RATE` in `src/loader/loaded_model_pair.rs`).
- *Rationale:* Ensures models settle to their physical steady state during prewarm. Standard community models may omit the field: `BossLSTM-1x16.nam` and `BossLSTM-2x8.nam` are real community captures with no `sample_rate` in their JSON (see [fixtures.md §3](fixtures.md#3-model-inventory--provenance-registry)). For those files the C++ reference computes a 1-sample prewarm (`NAM/lstm.cpp:127-133`) while Rust prewarms 0.5 × 48000 samples, so the initial transient after load is **not** equivalent. This is a property of the load/prewarm policy, not of steady-state inference; golden vectors exercise it with an explicit `prewarm(2048)` call, not with the C++ missing-rate path. See DEC-01 and `docs/architecture.md` §1.7 for the LSTM reset divergence (DEC-03).

#### DEC-01 Decision Record — Missing Sample Rate in Sequential Models

When composing child models inside `Sequential`, interaction between missing rates and child rate reconciliation is governed by **DEC-01**:

- **Decision Choice:** **Option A (Recommended & Adopted)** — Propagate `Option<f32>` (where `None` represents unknown/undeclared rate) strictly through model configuration parsing up to the `Sequential` resolver. Standalone models preserve the 48000 Hz global default when instantiated individually.
- **Sequential Resolution Logic (mirrors C++ `sequential.cpp::resolve_expected_sample_rate` L36–62):**
  1. If top-level declares `sample_rate`, all child models with known rates must match it exactly. Children with missing rate (`None`) inherit the top-level rate.
  2. If top-level omits `sample_rate`, the expected rate is resolved to the first known child rate encountered. Subsequent children with known rates must match this resolved rate; children with missing rates are ignored during validation and adopt the resolved rate.
  3. Any conflict between known declared rates (child vs. child or child vs. top-level) triggers immediate fail-closed rejection (`Err(NamErrorCode::SequentialSampleRateMismatch)`).
  4. If all children and top-level omit `sample_rate`, the resolved rate falls back to 48000.0 Hz (`DEFAULT_SAMPLE_RATE`).

| Child 1 Rate | Child 2 Rate | Top-Level Rate | Resolved Rate / Behavior | Rationale                                                                         |
|:------------:|:------------:|:--------------:|:------------------------ |:--------------------------------------------------------------------------------- |
| ∅            | ∅            | ∅              | **48000 Hz**             | All rates undeclared; global steady-state default applied                         |
| ∅            | 44100 Hz     | ∅              | **44100 Hz**             | Child 1 unknown ignored; Child 2 establishes 44.1 kHz chain                       |
| 44100 Hz     | 48000 Hz     | ∅              | **REJECTED**             | Conflict between known child rates (`NamErrorCode::SequentialSampleRateMismatch`) |
| ∅            | ∅            | 48000 Hz       | **48000 Hz**             | Top-level dictates 48 kHz; unknown children conform                               |
| 44100 Hz     | ∅            | 48000 Hz       | **REJECTED**             | Conflict between Child 1 (44.1 kHz) and Top-Level (48 kHz)                        |

#### DEC-01b Decision Record — Nested Rate Provenance (Container / pair / condition_dsp)

Extends DEC-01 to nested graphs:

- **Effective declared rate.** `effective_known_rate(node)` returns the node's
  own declared rate when present; otherwise, for `Sequential` it resolves
  recursively from `config.models` children and for `SlimmableContainer` from
  `config.submodels[].model`. The 48 kHz default is **never** materialized
  inside the recursion (`None` propagates), so an unknown node never
  masquerades as a declared rate and creates a false conflict against a real
  sibling rate.
- **Sequential builder.** Each child's rate vector entry is its
  `effective_known_rate` (not the raw declared field), so a nested chain
  contributes its grandchildren's resolved rate.
- **Container (mirrors C++ `container.cpp:35-46`).** The published rate is the
  container's own declared rate; when absent, the first known submodel rate;
  when all are unknown, 48000 Hz. A known container rate conflicting with a
  known submodel rate is rejected (`E1309`). The previous
  `unwrap_or(48000)` (which rejected an unknown-rate container holding a
  44.1 kHz submodel) is retired.
- **`LoadedModelPair.sample_rate`.** Publishes the resolved expected rate of
  the root (`resolve_expected_sample_rate`), not `root.unwrap_or(48000)`.
- **condition_dsp (mirrors C++ `wavenet/model.cpp:923-932`).** Strict `Option`
  equality between the condition_dsp effective rate and the WaveNet declared
  rate, in both A1 and A2; an unknown rate never matches a known rate
  (`E1315 NAM_JSON_SAMPLE_RATE_MISMATCH`).

#### DEC-01c Decision Record — Container Child-vs-Child Rate Conflict (Stricter Rust Rule)

`effective_known_rate` for a `SlimmableContainer` with **no own declared rate**
resolves recursively from its `config.submodels[].model` children via
`resolve_known_sample_rate(&rates, None)` (`src/loader/sample_rate.rs:46-58`).
The C++ container only reconciles each submodel against the *container's own*
declared rate (`container.cpp:35-46`); it never compares submodels against each
other, so two submodels declaring different known rates with an absent
container rate are **not** rejected upstream (the first known rate governs).

- **Decision (Option A — adopted):** the Rust loader **keeps the stricter
  rule** and rejects a child-vs-child known-rate conflict inside a
  rate-less container with `E1309 SEQUENTIAL_SAMPLE_RATE_MISMATCH`, rather than
  silently letting the first submodel govern the whole container.
- **Rationale:** a container selects one submodel at a time; if those submodels
  were trained at genuinely different rates, letting the first rate govern the
  others produces wrong-timebase inference on the non-matching submodels. Fail
  closed instead of shipping a silently incorrect rate.
- **Consequence:** container fixtures whose submodels declare mismatched rates
  are rejected by the Rust loader while the C++ `render` tool may accept them.
  No shipped fixture exercises this (all container submodels share a rate or
  omit it), so the divergence is fail-closed-only.

| Container rate | Submodel A rate | Submodel B rate | Rust behavior                 | C++ behavior                         |
|:--------------:|:---------------:|:---------------:|:----------------------------- |:------------------------------------ |
| ∅              | 44100 Hz        | 48000 Hz        | **REJECTED** (`E1309`)        | 44100 Hz governs (no cross-check)    |
| ∅              | 44100 Hz        | ∅               | **44100 Hz**                  | 44100 Hz                             |
| ∅              | ∅               | ∅               | **48000 Hz** (global default) | 48000 Hz                             |
| 48000 Hz       | 44100 Hz        | ∅               | **REJECTED** (`E1309`)        | **REJECTED** (submodel vs container) |
| 48000 Hz       | ∅               | ∅               | **48000 Hz**                  | 48000 Hz                             |

#### DEC-01d Decision Record — Representable Sample Rate Contract (Stricter Rust Rule)

`LoadedModelPair.sample_rate` is a `u32`, while `.nam` JSON and the `.namb`
header carry floating-point rates. The Rust loader therefore requires every
*known* declared/resolved rate to be a positive integer that is exactly
representable in both `f32` and `u32`
(`src/loader/sample_rate.rs::rate_is_representable_u32`).

- **Rejected (fail closed):** positive fractional rates (`0.5`, `44100.5`),
  values above `u32::MAX`, values that round to `2^32` in `f32` (including
  `u32::MAX as f32`), and integers that are not exactly representable in
  `f32` (for example `16_777_217`). JSON validates the original literal as
  `f64` before reducing it to `f32`; `.namb` validates the header `f32`.
- **Preserved:** non-finite JSON values stay rejected; finite non-positive JSON
  values (including the `-1.0` sentinel) remain "unknown" (`None`), while a
  non-positive `.namb` header rate remains an `InvalidHeaderField` error.
- **Divergence from C++:** NAMcore accepts a fractional `double` sample rate.
  The Rust public contract cannot carry it without truncating (`0.5 → 0`) or
  saturating; rejecting it is the explicit, typed decision
  (`E1214 NAM_JSON_INVALID_SAMPLE_RATE`) instead of silent corruption.
- **Error mapping:** a declared `InvalidSampleRate` — at the root or inside
  `config.models`/`config.submodels` — now surfaces as
  `LoadError::Json(JsonError::InvalidSampleRate)` (code `E1214`) rather than
  `LoadError::UnsupportedArchitecture` or `ModelBuildFailed`. The `.namb`
  origin keeps its `NambInvalidHeaderField` classification.

### 5.2 FastLUTActivation (Not Ported)

C++ provides an optional `FastLUTActivation` class (`NAM/activations.h:374-428`) for hardware lacking fast `expf`.

- Classified as **Not Applicable**.
- `FastLUTActivation` is never enabled in the C++ `render` tool (used exclusively in benchmarking tools).
- NeuralAmpModeler-rs's Standard activation mode provides exact-grade mathematical accuracy ($\sim 2 \times 10^{-7}$ error) without lookup tables.

---

## 6. Other Architectures

### 6.1 ConvNet

Implemented in [`src/models/convnet/mod.rs`](../src/models/convnet/mod.rs) and [`src/loader/dispatcher/convnet/`](../src/loader/dispatcher/convnet/):

- **Pre-fused BatchNorm:** Fuses batch normalization parameters directly into convolutional weights and biases during loading.
- **Silence Prewarm:** `ConvNetModel::prewarm()` processes `receptive_field_size + 1` silence samples through the full network, eliminating initialization transients and matching C++ `dsp.cpp:67-96`.
- **Measured Metrics:**
  - Live C++ Cross-Validation: $\text{ESR} = 4.20 \times 10^{-15}$ ($\text{SNR} = 143.8\text{ dB}$, $\text{MR-STFT} = 1.20 \times 10^{-6}$).
  - f64 Reference Oracle: $\text{ESR} = 3.57 \times 10^{-15}$ ($\text{SNR} = 144.5\text{ dB}$).
  - NumPy Anchor: $\text{ESR} = 5.23 \times 10^{-33}$ (bit-exact).

### 6.2 Affine Linear

Direct FIR affine models (receptive fields 2048, 4096, 8192):

- Measured against NAMcore (mono): $\text{ESR} = 1.70 \times 10^{-14}$ ($\text{SNR} = 137.7\text{ dB}$).

#### 6.2.1 NAMcore v0.6.0 Multichannel Topology & Weight Specification

Upstream NAMcore v0.6.0 (`linear.cpp` L120–147) generalized `Linear` to multichannel configurations:

- **Permitted Topologies:** Valid if `in_channels == out_channels` (arbitrary $N \ge 1$), `in_channels == 1` ($1 \to N$ split), or `out_channels == 1` ($N \to 1$ sum).
- **Prohibited Topologies:** Any configuration where both `in_channels > 1` and `out_channels > 1` with `in_channels != out_channels` (e.g. $2 \to 3$) is rejected fail-closed with `"Linear requires equal channel counts or one input/output channel"` (`linear.cpp` L127–128).
- **Kernel Count Formula:**
  $$\text{kernels} = (in == out) \ ? \ 1 : \max(in, out)$$
  *Crucial Invariant:* For $N \to N$ ($N > 1$), all $N$ channels **share a single impulse response** ($\text{kernels} = 1$).
- **Bias Count Formula:**
  $$\text{biases} = (in == out) \ ? \ 1 : out\_channels$$
- **Total Weight Count:**
  $$N_{\text{weights}} = \text{receptive\_field} \times \text{kernels} + (\text{bias} \ ? \ \text{biases} : 0)$$
- **Weight Layout:** Kernel $k \in [0, \text{kernels})$ occupies slice `weights[k * L .. (k + 1) * L)`. If `bias` is enabled, biases are placed at the end of the weight stream.
- **Execution & Partitioning:** Short receptive fields execute via time-domain direct convolution (`LinearImplementation::Direct`); long receptive fields select partitioned FFT convolution (`LinearImplementation::FFT`) via `select_implementation()` (`linear.h` L125).
- **Partitioning Threshold Divergence (Intentional Cost Tradeoff):** Upstream C++ selects direct convolution for receptive fields $\le 1024$ and partitioned FFT for $> 1024$ (`linear.cpp:27-35`). NeuralAmpModeler-rs sets `FFT_AUTO_THRESHOLD = 256`, switching to partitioned FFT at lower receptive fields to optimize cache efficiency and worst-case per-sample CPU cycle budget on x86-64-v3. Both implementations yield identical mathematical outputs (bit-exact / sub-ULP); the divergence is strictly a deliberate cost optimization.

#### 6.2.2 Decision DEC-02 — Sample Rate Adaptation of Linear Models

Upstream NAMcore v0.6.0 introduced arbitrary sample-rate adaptation inside `Linear::Reset(sampleRate)` (`linear.cpp` L165–185) via `_resample_impulse_response` (L46–72):

- **C++ Mechanism:** When `sampleRate != training_rate`, C++ resamples the stored impulse response taps using Catmull-Rom cubic Hermite interpolation with gain compensation `(original_rate / desired_rate)` and pads boundaries with zero.
- **NeuralAmpModeler-rs Mechanism:** NeuralAmpModeler-rs keeps stored impulse response taps identical to training data and performs sample-rate conversion on the streaming audio signal via the 256-phase minimum-phase / linear-phase polyphase sinc FIR resampler (`src/dsp/resampler/`, stopband attenuation $\ge 105\text{ dB}$, passband ripple $< 0.05\text{ dB}$).
- **Quantitative Measurement (DEC-02 Audit):**
  Comparison of C++ cubic Hermite resampled IR ($44.1\text{ kHz} \to 48.0\text{ kHz}$) against bandlimited sinc reference:
  - **256 taps:** $\text{ESR} = 4.63 \times 10^{-4}$ ($\text{SNR} = 33.34\text{ dB}$); Audible band (20 Hz – 20 kHz) $\text{Max } |\Delta\text{Mag}| = 32.11\text{ dB}$, $\text{Mean } |\Delta\text{Mag}| = 1.35\text{ dB}$.
  - **2048 taps:** $\text{ESR} = 7.34 \times 10^{-4}$ ($\text{SNR} = 31.34\text{ dB}$); Audible band (20 Hz – 20 kHz) $\text{Max } |\Delta\text{Mag}| = 22.74\text{ dB}$, $\text{Mean } |\Delta\text{Mag}| = 0.96\text{ dB}$.
- **Decision Outcome:** **Option (a) — Intentional Divergence Documented**.
  Resampling IR taps via cubic interpolation degrades audio fidelity down to $\sim 31\text{--}33\text{ dB}$ SNR with severe high-frequency roll-off and imaging near Nyquist. NeuralAmpModeler-rs's polyphase streaming audio resampler is designed for $>105\text{ dB}$ stopband rejection above the transition band; its measured limits are in `audio_fidelity_map.md`. No baseline thresholds altered.

### 6.3 SlimmableContainer

Multi-model crossfade orchestrator ([`src/models/container.rs`](../src/models/container.rs)):

- Bundles multiple sub-models for dynamic compute scaling.
- **Crossfading:** Executes smooth 32 ms linear crossfades during dynamic compute tier transitions, ensuring click-free handoffs.
- **RT Transition Divergence:** The C++ `SetSlimmableSize` resets the target child inline under a mutex. The Rust engine treats the audio path (`rt_status = Some`) as fallible RT: it arms the target's split prewarm (`prewarm_reset`, zero heap) and drains one host block per callback, starting the crossfade only after convergence. The full-reset behavior remains on the off-RT path (`rt_status = None`), and `ContainerModel::set_slimmable_size_immediate` / `StaticModel::set_slimmable_size_immediate` provide direct off-RT immediate tier switching without crossfade matching C++ `SetSlimmableSize`. This intentionally diverges to keep the callback free of allocation, logging and unbounded work (M-RT-01).
- **Nested Rate Provenance (DEC-01b):** Resolves sample rates across nested submodels without false 48 kHz conflicts ([§5.1.1](#dec-01b-decision-record--nested-rate-provenance-container--pair--condition_dsp)).
- **Prewarm Policy:** `ContainerModel::assemble` runs the construction-time prewarm only when the loader's `LoadOptions.prewarm` is enabled (`src/models/container.rs`, threaded through `ContainerModel::new_with_prewarm` by the dispatcher). `new`/`new_typed` keep the historical prewarm for direct builders and C++ golden references; `LoadOptions::Some(false)` skips it so the raw cleared state is observable.
- Tested on official bundled capture `a2_example.nam` (CH 3→6): $\text{ESR} = 7.28 \times 10^{-14}$ vs. NAMcore ($\text{SNR} = 131.4\text{ dB}$).

### 6.4 Impulse Response CabSim

Uniform-partitioned overlap-save FIR convolution, cross-validated against `NeuralAmpModelerPlugin`'s `dsp::ImpulseResponse` in `tests/parity/cabsim_cpp_parity.rs`.

### 6.5 SlimmableWavenet

Dynamic single-network channel slicing ([`src/models/slimmable.rs`](../src/models/slimmable.rs)):

- Supports adaptive quality scaling via heterogeneous channel slicing per layer array (`allowed_channels: Vec<Vec<usize>>`).
- **Union of Breakpoints:** `slimmable_breakpoints` computes the sorted union of fractional breakpoints ($i / n$) across all layer arrays.
- **Monotonic Reduction Invariant:** Channel slicing strictly **reduces** channel width from the full loaded model ("only reduces, never widens"). Scaling back up requires re-slicing from the preserved full-capacity model storage (`clone_wavenet_for_slimmable_storage`).
- **Parity Scope:** Fully verified. Validated against upstream C++ `render --slim <ratio>` and a single-precision sliced-vs-prefix-masked equivalence oracle (`tests/models/slimmable_2array_parity_test.rs`).

### 6.6 Sequential (NAMcore v0.6.0)

Upstream v0.6.0 introduced the `"Sequential"` serial pipeline model architecture (`sequential.cpp`):

- **Architecture Registration:** Top-level identifier `"Sequential"` (case-sensitive; lowercase `"sequential"` rejected fail-closed).
- **Submodel Array:** `config.models` is mandatory and must be a non-empty array (`sequential.cpp` L82–89).
- **Top-Level Weights Empty Invariant:** Top-level `weights` array must be empty (`[]`); any weights present at top-level trigger immediate runtime error (`sequential.cpp` L224–227). All weights belong strictly to child models.
- **Child Envelope Completeness:** Each child model must be a complete, self-contained `.nam` envelope containing `"version"`, `"architecture"`, `"config"`, and `"weights"` (`sequential.cpp` L93–103). Legacy bare child configs are rejected fail-closed.
- **Recursive Composition:** Child models are constructed recursively via `nam::get_dsp(json)`, allowing nested `Sequential` children (`sequential.cpp` L104).
- **Stage Channel Alignment:** Stage $i$ output channels must match stage $i+1$ input channels (`output_channels(i) == input_channels(i+1)`) (`sequential.cpp` L64–78). Model input channels equal stage 0 input channels; model output channels equal the final stage output channels.
- **Sample Rate Reconciliation:** Resolved via `resolve_expected_sample_rate` (DEC-01): unknown rates (`-1` / `None`) are ignored; conflict between known child rates or between child rate and top-level rate triggers immediate error (`sequential.cpp` L36–62).
- **Prewarm Semantics:** `GetPrewarmSamples()` is the saturating sum of child prewarm sample counts (`sequential.cpp` L189–199). On `Reset()`, child `PrewarmOnReset` flags are saved and disabled, all children are reset, child flags are restored, and a single overall chain prewarm is executed (`sequential.cpp` L152–180). `SetPrewarmOnReset` propagates to all child models (L182–187).
- **Real-Time Safety & Buffering:** Intermediate ping-pong buffers (`stages - 1` buffers $\times$ stage output channels) are allocated off-RT during `SetMaxBufferSize()` (`sequential.cpp` L202–222). Hot-path `process()` operates zero-alloc. The final stage writes directly to the caller's output buffer.

**Rust Robustness Hardening (declared divergences):** Upstream applies no recursion or size limits to `Sequential` trees. The Rust loader fail-closes hostile topologies before any child allocation ([§6.6](#66-sequential-namcore-v060)): maximum nesting depth (`MAX_SEQUENTIAL_DEPTH` = 8, `E1311`), maximum total child count across the whole tree (`MAX_SEQUENTIAL_TOTAL_CHILDREN` = 64, checked arithmetic, `E1314`), and an aggregate child weight budget (`MAX_SEQUENTIAL_TOTAL_WEIGHTS`, the single-model float cap, `E1314`). Every child envelope is additionally validated with the strict `validate_envelope` schema (types enforced; C++ checks key presence only at `build_models` L93–103) — a superset that preserves upstream rejection outcomes with typed diagnostics.

**Rust Status:** The chain engine is registered (`models::SequentialModel` behind `StaticModel::Sequential`, static enum dispatch — no `dyn` on the hot path; stages stored as plain `StaticModel` children). Construction performs the C++ ctor validations in order: presence (`E1306`), DEC-01 rate resolution (`E1309`), channel-link validation (`E1308`) — asymmetric `LinearOneToMany`/`LinearManyToOne` geometries compose freely. Prewarm mirrors the C++ lifecycle: saturating child sum (`usize::MAX` vs the C++ `i32::MAX` — engine-independent overflow point), child flag save/disable/reset/restore with the single chain-wide stabilization pass, and a split flow (`prewarm_reset`/`prewarm_step`/`prewarm_complete`) that is bit-exact against the integral path under arbitrary caller chunking. Inter-stage planes and channel pointer tables are pre-allocated off-RT (`set_max_buffer_size` and the constructor's engine-max default), the last stage writes directly into the caller's output, and blocks beyond the negotiated maximum are truncated with a symmetric `debug_assert!` (trait block contract) — layer-skip adaptivity remains stage-local (does not descend into chains).

#### 6.6.1 Live C++ v0.6.0 Cross-Validation & Single-Prewarm Proof

The `tests/parity/sequential_cpp_parity.rs` module cross-validates whole chains against the C++ `render` tool at engine level and against the double-precision composition oracle, on committed deterministic fixtures (`tests/fixtures/models/sequential_*.nam`). The f64 oracle mirrors the C++ `get_dsp` recursion: each child is re-parsed as a standalone envelope, nested `Sequential` children recurse, `Linear` children route through `oracle_linear_multichannel` (channel planes), and neural children route through the shared f64 kernels; the chain-wide stabilization budget (`model.prewarm_samples()`, the exact mirror of the C++ saturating child sum) is replayed as the same zero-feed the engines execute inside `Reset`, and the pre-signal slice is dropped. The **single-prewarm invariant** is validated on the initial transient — the first 256 frames of the real signal, not just steady state — with a positive control proving the gate has detection power: a no-warm chain (prewarm disabled) drifts the transient six orders of magnitude above the warmed floor (2.291e-3 vs 7.451e-9, double-LSTM fixture).

Block-schedule invariance (fixed 64-frame wheel mirroring `render.cpp` vs irregular 1..=64 chunking) is asserted bit-equal on every run.

Measured parity (release; 64-frame blocks; v2 stress signal at each rate):

| Fixture (chain)                                           | Rate             | Rust × C++ ESR¹ | Rust × C++ SNR | Rust × f64 ESR | Rust × f64 SNR | C++ × f64 ESR | C++ × f64 SNR | Transient² max abs diff | Prewarm frames |
|:--------------------------------------------------------- |:---------------- |:--------------- |:-------------- |:-------------- |:-------------- |:------------- |:------------- |:----------------------- |:-------------- |
| `sequential_linear2.nam` (L→L)                            | 44.1k–192k sweep | 3.21–3.27e-16   | 154.9–155.0    | 4.40–4.53e-16  | 153.4–153.6    | 3.85–3.94e-16 | 154.1         | 7.451e-9                | 0              |
| `sequential_linear_chain.nam` (L→L)                       | 48k              | 1.572e-15       | 148.0          | 1.997e-15      | 147.0          | 1.470e-15     | 148.3         | 3.725e-9                | 0              |
| `sequential_nested.nam` (L→S[L])                          | 48k              | 1.572e-15       | 148.0          | 1.997e-15      | 147.0          | 1.470e-15     | 148.3         | 3.725e-9                | 0              |
| `sequential_multichannel.nam` (1→2→1)                     | 48k              | 3.749e-15       | 144.3          | 3.945e-15      | 144.0          | 3.480e-15     | 144.6         | 1.490e-8                | 0              |
| `sequential_linear_wavenet.nam` (L→WN)                    | 44.1k–192k sweep | 3.46e-15        | 144.6          | 3.86e-15       | 144.1          | 1.42e-15      | 148.5         | 2.328e-10               | 6              |
| `sequential_double_lstm.nam` (LSTM→LSTM)                  | 48k              | 1.023e-14       | 139.9          | 1.022e-14      | 139.9          | 9.217e-16     | 150.4         | 7.451e-9                | 48000          |
| positive control (no prewarm, double LSTM × same renders) | 48k              | —               |                |                |                |               |               | 2.291e-3                | 0 (defect)     |

¹ ESR floors (error-to-signal ratio: noise-to-signal energy, 0 = bit-exact). Gates calibrated in the test module header (`MONO_*_LIMITS`) at the conservative norms — ESR < 1e-12 / SNR > 120 dB — with ≥ 260× / ≥ 20 dB margins over every measured cell, including the recurrent chain.
² First 256 signal frames from frame zero after the single chain-wide warm (windowed SNR gates ≥ 110 dB round-trip at the f32 kernel noise; the WaveNet child's windowed SNR resolved to inf — zero abs diff within the window at the ULP of the chained response). Since the v0.6.1 pin, the Linear-chain fixtures are compared from frame 0 with max |diff| = 0.0 in the previously-skipped RF−1 frames.

**Prewarm count arithmetic verified:** Linear contributes `receptive_field` (`LinearModel::prewarm_samples() == self.receptive_field`, aligned with NAMCore PR #352 `Linear::GetPrewarmSamples()`, present in the pinned v0.6.1 (`91d7a139`)), WaveNet contributes 1 + Σ array RFs (`wavenet/model.cpp` L656–660, RUST mirror = RF-sum), LSTM contributes 0.5·declared rate (24000 @ 48 kHz, `lstm.cpp` L127–133). Standalone `LinearModel::prewarm()` and `reset()` continue to clear FIR history and FFT state directly in O(ring) without heap allocations or `process()` zero-feeds, and `LinearModel::prewarm_reset()` arms a single accounting unit (`prewarm_pending = 1`). Inside `SequentialModel`, returning `receptive_field` ensures that chains with a `Linear` stage downstream of a DC/bias-producing stage feed enough stabilization frames (`saturating_prewarm_sum`) to fill the FIR delay line with the upstream steady-state output on both integral `reset()` and split `prewarm_reset()`/`prewarm_step()`. Against the currently pinned NAMCore v0.6.1 render (PR #352 included), the Linear-chain fixtures (`sequential_linear2` RF=4, `sequential_linear_chain` RF=4, `sequential_nested` RF=4, `sequential_multichannel` RF=8) match Rust **from frame zero**: the first `receptive_field − 1` frames that were excluded under the pre-PR #352 pin measure max |diff| = 0.0 (re-measured 2026-12-08 against `build/namcore_render` with provenance `core_commit=91d7a139…`), so the historical `v060_linear_prewarm_skip` exclusions were removed and the whole-signal gates now cover frames 0..N. Historically (v0.6.0, pre-PR #352), those chains diverged in the first RF−1 frames (`2.955e-2` multichannel, `6.731e-3` linear2, `6.099e-3` chain/nested) while Rust matched the f64 oracle and PR #352. C++ `DSP::prewarm` feeds whole 64-frame chunks (overshoot tolerance, `dsp.cpp` L95–99) while the Rust chain feeds the exact saturating sum (`48000 = 750·64` on the double-LSTM fixture).

**DEC-01/DEC-02 live semantics:** `sequential_linear2.nam`/`sequential_linear_wavenet.nam` declare no rate anywhere (all-unknown branch): the C++ `render` accepts any input WAV rate and runs at it; the Rust chain resets operationally at the WAV rate. The declared-rate double-LSTM chain keeps the DEC-02 contract live: the C++ render rejects non-48k inputs (exit 1, mirrored probe) while the Rust engine accepts and reconfigures — no reinstability at the operational rate.

**Note:** the small WaveNet child of `sequential_linear_wavenet.nam` (Linear → WaveNet) is canonical two-array A1. The f64 oracle requires exactly two arrays for the A1 path; a single-array WaveNet is rejected with `OracleError::UnsupportedTopology` instead of being scored against silence.

### 6.7 Loading-Time Parity Notes

Rust-only loading semantics tightened to remove silent fallbacks while preserving
upstream rejection outcomes:

- **Activation parsing is fallible and fail-closed across primary, secondary, and post-stack heads.**
  `try_parse_activation`, `parse_secondary_activations_from_json`, and post-stack head
  activation parsing (`src/loader/nam_json/activation_parser.rs`,
  `src/models/wavenet/post_stack_head.rs`) mirror C++ `ActivationConfig::from_json`
  (`activations.cpp:59-130`): the full 12-name map (including `Hardtanh`/`Fasttanh`
  aliases), documented parameter defaults (`LeakyReLU` slope `0.01`;
  `LeakyHardtanh` `(-1,1,0.01,0.01)`; `PReLU` bare/scalar/vector with default
  `0.01`), and channel-dimension validation for `PReLU` vector slopes against
  layer `channels` / head `out_channels`. Unknown names or non-string/non-object
  values return `E1221 NAM_JSON_UNKNOWN_ACTIVATION`, wrong-type/length parameters
  or missing secondary activations on `gated`/`blended` layers return
  `E1305` (`InvalidModelTopology`), and gated A2 construction
  (`src/models/a2/model/dynamic/mod.rs`) never silently defaults a missing
  secondary activation to `Sigmoid`.
- **Non-representable `f64 → f32` activation parameters fail closed (`E1221`).**
  `try_parse_activation` (`src/loader/nam_json/activation_parser.rs`) validates
  finiteness **after** narrowing `f64` parameters (`LeakyReLU.negative_slope`,
  `PReLU` scalar `negative_slope` and vector `negative_slopes`, and the four
  `LeakyHardtanh` parameters) to `f32`, and constructors (`WaveNetA2Dyn::new`,
  `ConvNetBlock::new`, `WaveNetLayer::new`, `BlendingActivationConfig::new`)
  enforce parameter finiteness off-RT. Values such as `±1e100` (finite in
  `f64`, `±inf` in `f32`) are rejected before inference with `E1221` across both
  `.nam` and `.namb`, while finite boundary values (`±f32::MAX`, `0.0`,
  subnormals/underflow to `0.0`) remain accepted. **Measured upstream divergence:**
  both then-pinned NAMCore `v0.6.0` (`0b3d3c97`) and post-PR #352 (`d3189ed4`, tested
  in an isolated clone) cast via `nlohmann::json::get<float>()` in
  `NAM/activations.cpp:107,111,116,120-123` without finitude validation,
  accepting `±1e100` on `a2_dynamic_blended_ch3.nam` and emitting `NaN`s on
  inference.
- **WaveNet gating precedence (`gating_mode > gated`).** Mirrors
  `NAM/wavenet/model.cpp:1049-1064` across A1 guardrail
  (`src/loader/nam_json/topology/wavenet/guardrail.rs`), A2 fast-path
  classification (`src/loader/nam_json/topology/a2.rs`), and A2 dynamic weight
  construction: `"gating_mode"` (`"none"`, `"gated"`, `"blended"`) overrides
  legacy `"gated"` when present; invalid strings or non-bool/non-string field
  types reject fail-closed with `E1305` (`InvalidModelTopology`).
- **FiLM parameter parsing (`src/models/a2/model/set_weights.rs`).** Empty
  JSON object `{}` defaults `active = true, shift = true, groups = 1` (matching
  `NAM/wavenet/model.cpp:1205-1215`); `false` disables the slot, whereas
  `true`, non-bool/non-object slot values, non-positive/non-integer `groups`, or
  malformed legacy `config.film` values reject fail-closed with `E1305`
  (`InvalidModelTopology`).
- **Typed `LoadError::code()` preservation.** `build_model_with_prewarm`
  (`src/loader/dispatcher/mod.rs`, invoked by `src/loader/build.rs`) preserves
  `E1221` (`NamJsonUnknownActivation`), `E1305` (`InvalidModelTopology`),
  `E1315` (`NamJsonSampleRateMismatch`), and `E1302` (`WeightCountMismatch`) /
  `E1303` (`ModelBuildFailed` fallback) across loader and consumer
  diagnostics instead of collapsing them into generic build failures.
- **Per-family activation support.** The A1 static/dynamic engines implement only
  `Tanh`/`ReLU`; other *valid* variants are rejected with
  `E1215 NAM_JSON_UNSUPPORTED_TOPOLOGY` (never approximated). ConvNet and the
  post-stack head apply the full `ActivationType` set via `apply_simd`.
- **A1 `layer1x1` default-on accepted (A1-only scope).** See [§3.4](#34-fail-closed-rejection-of-a2-features-in-a1): the accepted `{"active": true, "groups": 1}` configuration applies to the A1 engine path only; A2 `layer1x1` variants (grouped, gated, FiLM-coupled) follow the A2 topology rules, not this acceptance.
- **Nested sample-rate provenance.** See [DEC-01b](#dec-01b-decision-record--nested-rate-provenance-container--pair--condition_dsp):
  `E1309` for `Sequential`/`Container` conflicts and `E1315
  NAM_JSON_SAMPLE_RATE_MISMATCH` for the strict `condition_dsp` comparison.
- **`LoadOptions.prewarm` is load-scoped.** Mirrors the C++
  `ScopedPrewarmOnResetDefault` (`get_dsp.cpp:286-296`): `PrewarmPolicy::SkipInitial` (formerly `Some(false)`) skips the
  initial prewarm and restores the model's persistent `prewarm_on_reset`
  afterwards, so later host resets still stabilize.

---

## 7. Known-Broken & Policy Ledger

### 7.1 ✅ Retired A2-Max rejection gate

| Item / Model         | Symptom (historical)                                                | Status                                                                    |
|:-------------------- |:------------------------------------------------------------------- |:------------------------------------------------------------------------- |
| `wavenet_a2_max.nam` | Rust × C++ $\text{SNR} = 1.69\text{ dB}$; Case D triple divergence. | **Retired.** Parity verified: V1 135.90 dB / V2 135.97 dB. Guard removed. |

- Former guard `reject_wavenet_a2_max_class` retired (now unconditional `Ok`).
- CI Gates: `test_wavenet_a2_max_dispatch_accepted` (asserts `Ok`), `test_measure_a2_max_snr_vs_golden`, `test_measure_a2_max_v2_snr_vs_golden`, `test_golden_vectors_wavenet_a2_max` active.

### 7.2 🟡 Deliberate Engineering Tradeoffs

| Feature                         | Implementation Detail                                                                                              | Impact / Parity State                                                                                                                                                                             |
|:------------------------------- |:------------------------------------------------------------------------------------------------------------------ |:------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Native f32 Weights**          | Retains full precision single-precision storage instead of quantization (bf16/f16c).                               | Near-bit-exact / noise-floor convergence with NAMcore (e.g., BossLSTM-2×8 ESR = 1.00e-11).                                                                                                        |
| **Fast Activation Precision**   | Padé [5,4] $\tanh$ and minimax degree-17 $\sigma$ (opt-in).                                                        | $\sim 10\times$ faster activation kernels; Standard mode remains exact-grade default.                                                                                                             |
| **Analytical WaveNet Prewarm**  | $\mathcal{O}(\text{layers})$ fixed-point fill instead of $\mathcal{O}(\text{receptive\_field})$ iterative rollout. | Exact mathematical convergence with zero startup overhead.                                                                                                                                        |
| **Linear Sample Rate (DEC-02)** | Preserves native IR taps and resamples audio via polyphase sinc FIR (`NamResampler`).                              | Design target $>105\text{ dB}$ stopband vs measured $\sim 31\text{--}33\text{ dB}$ SNR for C++ cubic tap interpolation ([§6.2.2](#622-decision-dec-02--sample-rate-adaptation-of-linear-models)). |
| **Sequential Rate (DEC-01)**    | Option A: ignores unknown rates inside Sequential resolution; defaults to 48 kHz if all absent.                    | Full upstream interop for multi-rate child chains ([§5.1](#dec-01-decision-record--missing-sample-rate-in-sequential-models)).                                                                    |
| **Linear FFT Threshold**        | `FFT_AUTO_THRESHOLD = 256` in Rust vs `Direct <= 1024` in C++ (`linear.cpp:27-35`).                                | Intentional cost divergence: partitioned FFT reduces peak CPU load; identical numerical output.                                                                                                   |
| **Container Crossfade**         | 32 ms linear crossfade on quality transitions.                                                                     | Click-free dynamic compute downgrades/upgrades.                                                                                                                                                   |
| **Nested Prewarm (DEC-01b)**    | Saturating sum of child prewarm counts across Sequential/Container.                                                | Identical transient settling at engine boundaries. Prewarm alignment to `LoadOptions` is tracked as a future enhancement candidate.                                                               |

### 7.3 🟠 Test Infrastructure Boundaries

- **Live Parity Enforcement:** The live C++ parity tests in `tests/parity/cpp_parity.rs` are ignored by the normal `utils/tests-quick.sh` run; they must be explicitly selected by a separate parity discipline. Some use `require_completed()` to fail on missing compilers or crashed render tools, but the valid LSTM-condition probe and the 192 kHz LSTM diagnostic return early when the renderer is absent. An apparently passing invocation of those tests alone does not establish that the oracle ran. A passing quick run alone is not evidence of live C++ parity.
- **Fixture Resolution:** `golden_gen_build.sh` mirrors `tests/common/io_helpers.rs::model_path`, searching standard system paths, environment overrides, and non-distributable community directories.
- **Multichannel Render & `render_multichannel` Parity:** While the upstream mono `render` CLI outputs channel 0 only, the dedicated C++ `render_multichannel` harness (`tests/fixtures/render_multichannel.cpp`, historically measured against NAMCore `v0.6.0`) and `oracle_linear_multichannel` (`f64`) validate full multi-channel topologies across `process_multichannel`, `process_raw`, `PlanarRoute`, and `capture_dsp_pipeline_streaming` (`linear_1x2`: ESR ≤ 2.54e-15 / SNR ≥ 146.0 dB; `linear_2x1`: ESR = 1.97e-15 / SNR = 147.1 dB; `linear_2x2_shared`: ESR ≤ 9.04e-16 / SNR ≥ 150.4 dB; `linear_1x2_fft`: ESR ≤ 9.84e-15 / SNR ≥ 140.1 dB). Cross-validation of `sequential_multichannel.nam` and linear multichannel fixtures against upstream PR `#352` (`d3189ed482ded880c128bf312941266c4fa5ceec`) in an isolated temporary build matches bit-for-bit (`max_diff = 0.000e0`). Chains whose **exterior** is mono with multichannel interior transitions (`1 → 2 → 1`) match live `render` at ESR = 3.753e-15, SNR = 144.3 dB at 48 kHz.

### 7.4 🟡 Policy Rejections & Defensive Gaps

| ID  | Target / Feature                        | Classification           | Contract / Enforcement Mechanism                                                                                                                                                                                                                                                                                                                          |
|:--- |:--------------------------------------- |:------------------------ |:--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| P1  | `wavenet_condition_lstm.nam`            | **Concordant Rejection** | Rejected by both engines: Rust fails closed via `validate_condition_dsp_lstm` (LSTM `condition_dsp` `out_channels` (1) must equal every layer array's `condition_size` (3)); C++ NAMCore rejects at construction for the same mismatch. No golden can be generated. See [§7.5](#75-concordant-rejection-ledger-known_gapcondition_lstm_rejected_by_both). |
| P2  | WaveNet A1 models declaring A2 features | **Fail-Closed**          | Rejects `gated`, FiLM, `head1x1`, `layer1x1` (`active == false` / `groups > 1`), and secondary activations at topology detection with `E1305` (`InvalidModelTopology`; slimmable-metadata divergences use `E1316`) ([§3.4](#34-fail-closed-rejection-of-a2-features-in-a1)).                                                                              |
| P3  | LSTM degenerate topologies              | **Fail-Closed**          | Multi-channel routes to dynamic path; mismatches (`input_size != in_channels` or zero channels) reject with `E1316` ([§2.6](#26-multi-channel-io-topology-scope)).                                                                                                                                                                                        |
| P4  | Multi-array receptive field summation   | **Canonical Sum**        | `prewarm_samples()` sums all array RFs + condition_dsp + post-stack head ([§3.2](#32-structural-implementation-mapping)).                                                                                                                                                                                                                                 |
| P5  | `dsp_ch < condition_size` Broadcast     | **Rust Fallback**        | Broadcasts channel 0 across inputs if sub-model channels are fewer than parent condition size.                                                                                                                                                                                                                                                            |
| P6  | `SlimmableWavenet` Multi-Size Parity    | **Verified Parity**      | Heterogeneous channel slicing per array, union breakpoints, and live `render --slim` cross-validation verified; monotonic reduction invariant ([§6.5](#65-slimmablewavenet)).                                                                                                                                                                             |
| P7  | A2 Fast-Path Fixtures Synthetic Only    | **Documented Caveat**    | Fast-path parity validated on synthetic calibrated weights; community trained captures restricted by third-party licenses.                                                                                                                                                                                                                                |
| P8  | Linear $M \to N$ Channel Mismatch       | **Fail-Closed**          | Rejects topologies where both $in > 1$ and $out > 1$ with $in \neq out$ (e.g. $2 \to 3$) ([§6.2.1](#621-namcore-v060-multichannel-topology--weight-specification)).                                                                                                                                                                                       |
| P9  | Sequential Child & Top-Level Invariants | **Fail-Closed**          | Rejects non-empty top-level weights, non-matching inter-stage channels, and conflicting known sample rates ([§6.6](#66-sequential-namcore-v060)).                                                                                                                                                                                                         |
| P10 | WaveNet A1 per-layer `kernel_sizes`     | **Verified Parity**      | Distinct kernel per layer accepted with dimensional validation; catalog fast-path only for homogeneous `k=3`. Fixture is accepted by pinned C++ `render` and matches engine f32 / Rust f64 / NumPy (`tests/models/wavenet_geometry_parity_test.rs`, §3.2/§3.4). Remaining A1 geometry families below stay fail-closed.                                    |

### 7.5 Concordant Rejection Ledger: `known_gap:condition_lstm_rejected_by_both`

#### 7.5.1 Observable Behavior & Minimal Reproduction

The fixture `tests/fixtures/models/wavenet_condition_lstm.nam` is a WaveNet whose `condition_dsp` is an LSTM. It is not loadable by either engine. When the canonical C++ reference `render` CLI tool is asked to render it, the loader rejects the model and the CLI does not catch the exception, so the process terminates:

**Minimal Reproduction Command:**

```bash
build/namcore_render/tools/render \
  tests/fixtures/models/wavenet_condition_lstm.nam \
  /tmp/test_in.wav \
  /tmp/test_out.wav
```

**Upstream Error Output & Process Termination:**

```text
terminate called after throwing an instance of 'std::runtime_error'
  what():  condition_size of layer 0 (3) doesn't match output channels of condition DSP (1!)
Aborted (core dumped)
```

#### 7.5.2 Root Cause Analysis

The rejection is legitimate and concordant; it is not a defect in either engine.

1. The parent WaveNet layers declare `condition_size = 3`.
2. The embedded `condition_dsp` LSTM declares `{ input_size: 1, hidden_size: 3, num_layers: 1 }` and **omits** `out_channels`.
3. Both engines default `out_channels` to `1` when it is absent (`NAM/lstm.cpp:178-179`; `src/loader/nam_json/topology/lstm.rs`) — the serialized LSTM weight stream of the fixture likewise carries a single output channel (`head = out_channels * hidden + out_channels = 4`; total 70 weights = `lstm_weight_count(1, 3)`). Hence the condition sub-model emits **1** channel, not 3.
4. C++ enforces the structural assertion at construction (`NAM/wavenet/model.cpp:635-641`) and throws. Rust now applies the same exact-match rule at load time (`validate_condition_dsp_lstm`): a 1-channel LSTM conditioner into a `condition_size=3` WaveNet is rejected fail-closed, concordantly with C++.

A parent WaveNet conditioned on 3 channels cannot consume this 1-channel condition sub-model, so the fixture is inconsistent by construction (an intentional rejection probe / generation artifact). Its rejection does not establish how NAMcore handles a channel-compatible LSTM `condition_dsp`, nor does it establish the prevalence of such configurations in the ecosystem.

A deterministic compatible fixture (`tests/fixtures/models/wavenet_condition_lstm_valid.nam`, SHA-256 `84a6a6061d740e07fa7151ff354a409d62726a87d3964126de4866ba7429ad29`, `condition_size == out_channels == 3`) was constructed and probed against both engines (`static_factory_test::test_wavenet_condition_lstm_policy_and_compatible_composition` and `cpp_parity::test_wavenet_condition_lstm_valid_vs_mismatch_cpp_probe`):

- **C++ NAMCore (`v0.6.0` and PR #352 `d3189ed4`):** Accepts `wavenet_condition_lstm_valid.nam` and renders finite non-zero audio.
- **Rust runtime composition vs. C++ & `f64` oracle — parity closed; loader enabled:** Direct `WaveNetModelDyn::from_parts` + `LstmModelDyn` (`out_channels = 3`) executes deterministically and matches C++ (`ESR = 4.904e-12`, `SNR = 113.09 dB` measured in an isolated evaluation clone). The production loader probe (`cpp_parity::test_wavenet_condition_lstm_valid_vs_mismatch_cpp_probe`) compares 512 samples at 48 kHz sample-by-sample against live NAMCore and passes with `ESR = 4.1760e-12`, `SNR = 113.79 dB` (caps: `ESR < 1e-10`, `SNR > 100.0 dB`). The `f64` oracle (`oracle_lstm_channels` in `src/testing/reference_oracle/lstm.rs`) now supports interleaved multi-channel `in_channels`/`out_channels` LSTM I/O (row-major `[out_channels × hidden]` head, per-channel bias), anchored against the independent NumPy f64 reference (`lstm_mc1x3_256_f64.bin`, `lstm_mc2x2_256_f64.bin`, `wavenet_condition_lstm_valid_256_f64.bin`; ESR < 1e-12) and validated by exact-weight-count domain checks (`validate_lstm_domain`). The loader accepts channel-exact LSTM conditioners via `validate_condition_dsp_lstm` on both the A1-dynamic and A2-dynamic paths; the loader-built model is verified against the f64 oracle, block-size invariance, reset determinism and a zero-allocation hot path (`tests/models/condition_lstm_condition_test.rs`, `tests/models/zero_alloc_infer.rs`). Operator RT certification is still pending (§7.5.3).

#### 7.5.3 Rust Engine Behavior & Governance Status

- **Exact-Match Validation:** In `NeuralAmpModeler-rs` (`src/loader/dispatcher/wavenet/static_factory.rs::validate_condition_dsp_lstm`, applied on both the A1-dynamic and A2-dynamic paths), an LSTM `condition_dsp` must emit exactly `condition_size` channels per layer array — the same rule C++ NAMCore enforces at construction (`NAM/wavenet/model.cpp`). Any other geometry (fewer or more channels) is rejected fail-closed with `TopologyError`/`InvalidModelTopology`:

  ```rust
  return Err(ModelError::new(
      NamErrorCode::InvalidModelTopology,
      format!(
          "LSTM condition_dsp output channels ({out}) do not match the condition_size \
           of layer array {i} ({need}); NAMCore requires an exact match between an \
           LSTM condition DSP and every layer array of the parent WaveNet"
      ),
  ));
  ```

  A channel-compatible LSTM `condition_dsp` (`out_channels == condition_size` on every layer array, as in `wavenet_condition_lstm_valid.nam`) **loads successfully** via generic dispatch — no fixture-specific special casing. Other `condition_dsp` architectures keep the Rust broadcast semantics unchanged. The invalid `wavenet_condition_lstm.nam` (1 != 3) remains rejected — concordantly, in both engines. This validation is distinct from the `E1215 NAM_JSON_UNSUPPORTED_TOPOLOGY` parse-time checks; no error-code renumbering was introduced.

- **Certification status:** enabling the geometry-validated path is not the same as certifying it for production RT use. Operator-owned evidence (isolated-host baseline and post-change measurement, `tests-long` gates, heap/RT acceptance profile) is still required before this is considered performance-certified. Until then: functionally enabled, **certification pending**.

- **Memory & Process Safety:** On malformed or rejected model definitions during loading, the loader fails closed cleanly before allocating DSP resources and avoids panicking.

- **Gap Classification:** For the invalid fixture, concordant rejection, not an upstream defect: both oracles refuse it, so no golden binary exists. In test receipts (`receipt.rs`) and parity suites (`tests/parity/cpp_parity.rs`), this gap is tracked under the stable identifier:
  `[STATUS] KNOWN_GAP id="condition_lstm_rejected_by_both" reason="Concordant rejection by both loaders"`
  The gap stays declared in receipts — it is never promoted to a silent pass.

### WaveNet post-stack head

Canonical NAMCore exports (`config.head.kernel_sizes`
array) follow `NAM/wavenet/model.cpp:21-44,86-100,664-673,855-866` exactly:

- one Conv1D per stage, every stage with an implicit bias;
- `channels` is the intermediate width for non-final stages and `out_channels`
  the final width;
- the activation is applied **before** each convolution;
- weight stream order is layer arrays → head stage weights/biases → `head_scale`;
- `head_scale` multiplies the layer-array head outputs **before** the head;
- receptive field is `1 + Σ(kernel_i - 1)`, resolved once by
  `HeadConfig::receptive_field()` and consumed by the topology, metadata and
  prewarm paths.

The Rust-only legacy contract (`config.head.kernel_size`, no `kernel_sizes`) is
preserved unchanged and remains identifiable: singular kernel, optional bias,
convolution then activation, `head_scale` applied after the head, and the
historical `head_scale`-then-head weight order. ConvNet rejects
`head.kernel_sizes` fail-closed because that array is a WaveNet NAMCore
contract, not a ConvNet Layers-format field.

Evidence: `tests/models/post_stack_head_parity_test.rs` drives three committed
fixtures (`wavenet_post_head_k13`, `..._single_k3`, `..._multistage`) through
(a) the production f32 engine vs a NumPy f64 anchor, (b) the Rust f64 oracle vs
the same anchor, and (c) the pinned live `namcore_render`. Measured ESR floors:
engine/f64 `≤ 3.9e-14`, Rust oracle/NumPy `≤ 1.9e-32`, C++/Rust `≤ 5.1e-15`
(≥ 133 dB SNR). Fixtures cover one/multiple stages, intermediate widths distinct
from the final output, non-linear activations and negative `head_scale`; block
invariance and reset/repeatability are also asserted. Before the new fixtures,
zero existing local fixture/example/community models used a config-level
post-stack head, so enabling the canonical contract changed no previously
accepted model's semantics.

End-to-end WaveNet parsing and validation gaps previously noted here are now resolved: secondary activations, `PReLU` bare/scalar/vector forms and channel-dimension validation (`src/loader/nam_json/activation_parser.rs`, `src/models/a2/model/dynamic/mod.rs`), gating precedence (`gating_mode > gated`), FiLM `{}`/`false`/type validation (`src/models/a2/model/set_weights.rs`), and `condition_dsp` parent/output channel validation (`src/loader/dispatcher/wavenet/dynamic.rs`, `src/loader/dispatcher/wavenet/static_factory.rs`) enforce fail-closed semantics with live C++ `namcore_render` and `f64` oracle parity verified in [`tests/models/wavenet_parsing_parity_test.rs`](https://github.com/fabiohl/NeuralAmpModeler-rs/blob/main/tests/models/wavenet_parsing_parity_test.rs). No thresholds, pins or golden data were changed.

### WaveNet general geometry

**Implemented — per-layer `kernel_sizes` (A1):** validated array length against
`dilations`, `kernel_size`/`kernel_sizes` mutual exclusion, kernel ceiling `1..=16`,
per-layer state budget, shared receptive field, and homogeneous-only catalog
matching. Evidence: `tests/models/wavenet_geometry_parity_test.rs` with the
pinned C++ `render` (ESR `4.5e-15`, SNR `143.5 dB`), the Rust f64 oracle against
an independent NumPy anchor (`9.7e-33`) and the f32 engine against the same
anchor (`4.1e-15`). Corpus scan of the 64 allowed fixtures (historical 64-fixture baseline scan; `tests/fixtures/models/` currently holds 72 models): 26 WaveNet models,
0 A1 models rely on per-layer kernels, 0 declare `layer1x1.active=false`,
0 use a non-Tanh/ReLU A1 activation, 1 uses `head1x1` (A2), 4 use FiLM (A2),
and 1 is the intentionally channel-incompatible `condition_dsp` LSTM probe.

**Retained fail-closed GAPs (intentionally unimplemented):**

| Family                                     | Current behavior   | Reason / next evidence required                                                                                                                                                                                                                                                                                                |
|:------------------------------------------ |:------------------ |:------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| A1 `layer1x1.active=false` / `groups>1`    | `E1305` guardrail  | The A1 dynamic engine always builds and reads the 1×1 block; supporting `false` changes the weight stream and residual path, and grouped 1×1 needs a grouped-dense kernel. Not required by any allowed fixture.                                                                                                                |
| A1 non-Tanh/ReLU activation                | `E1215`            | The A1 SIMD layer only implements Tanh/ReLU; other valid activations need new activation kernels and parity fixtures.                                                                                                                                                                                                          |
| A1 `head1x1` / FiLM / secondary activation | `E1305` guardrail  | These are A2 topology features; the A2 path already supports them where shape detection routes there. A1-shape models using them remain rejected.                                                                                                                                                                              |
| Slimmable `bottleneck != channels`         | `E1316` guardrail  | C++ `compute_slim_bottleneck` (`slimmable.cpp:79-85`) scales the bottleneck; the Rust slicer has no distinct-bottleneck representation. Implementing it requires a bottleneck-aware slice/build path plus `render --slim` parity.                                                                                              |
| LSTM as `condition_dsp`                    | Geometry-validated | The invalid `wavenet_condition_lstm.nam` probe is rejected by both engines via the exact `condition_size` rule; the channel-compatible `wavenet_condition_lstm_valid.nam` now loads (Rust loader) with f64-oracle ESR < 1e-6 and zero-alloc hot path; RT certification (operator isolated host + `tests-long`) pending (§7.5). |

These guardrails are intentional, documented and fail-closed; no previously
accepted model changed semantics and no threshold or golden was relaxed.

---

## 8. Delivery Evidence Matrix (Gateway 1.1)

This matrix records what is *implemented and evidenced* in the engine at the
current state. It intentionally distinguishes implemented
support, safe rejection, intentional divergence, and unverified/experimental
scope. Host routing policy (downmix, input averaging) is **not** an engine
contract and is documented by each host separately.

| Capability                                                     | Status                                                  | Evidence (test actually executed)                                                                                                                                                                                                                                                                                                                                                                                                                      | Limits / GAP                                                                                                                                                                                                                                                                                                                                                                                             |
|:-------------------------------------------------------------- |:------------------------------------------------------- |:------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |:-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Dual-mono `1→1` processing (legacy path)                       | Verified                                                | `tests/parity/`, `tests/rt_constraints/`, `cargo quick` baseline; NAMCore `v0.6.0` and `f64` oracles                                                                                                                                                                                                                                                                                                                                                   | Unchanged path; no new host policy in the engine.                                                                                                                                                                                                                                                                                                                                                        |
| Coupled planar `1→1`, `1→2`, `2→1`, `2→2` (`PlanarRoute`)      | Verified functional                                     | `tests/models/multichannel_contract_test.rs`; `render_multichannel` (NAMCore `v0.6.0`) and `oracle_linear_multichannel` (`f64`, ESR ≤ 9.84e-15 / SNR ≥ 140.1 dB); isolated PR #352 clone `d3189ed4` (`max_diff = 0.000e0`); `tests/rt_constraints/sequential_heap_audit.rs` (0 alloc/realloc/dealloc)                                                                                                                                                  | Formal performance/RT certification remains **partial** (see GAP below).                                                                                                                                                                                                                                                                                                                                 |
| Planar capacity beyond 2 channels (`MAX_PLANAR_CHANNELS = 16`) | Experimental / capacity-bounded                         | `benches/planar_route_bench.rs` (`4→4`, `16→16`, in-place variants); heap-audit                                                                                                                                                                                                                                                                                                                                                                        | No production host declares MIMO >2; treat as engine capacity evidence only, not an integration promise.                                                                                                                                                                                                                                                                                                 |
| WaveNet post-stack `config.head`                               | Verified                                                | `tests/models/post_stack_head_parity_test.rs` (engine/f64 ESR ≤ 3.9e-14, C++/Rust SNR ≥ 133 dB)                                                                                                                                                                                                                                                                                                                                                        | Rust-only legacy `head.kernel_size` contract preserved separately.                                                                                                                                                                                                                                                                                                                                       |
| LSTM `condition_dsp` (valid fixture)                           | Accepted by production loader; RT certification pending | `wavenet_condition_lstm_valid.nam` matches C++ `v0.6.0`, PR #352 and Rust at ESR 4.904e-12 / SNR 113.09 dB in an isolated probe; Rust loader accepts channel-exact LSTM conditioners via `validate_condition_dsp_lstm`. Loader path verified against the f64 oracle (ESR < 1e-6, cold start), block-size invariance, reset determinism, zero-allocation hot path (`tests/models/condition_lstm_condition_test.rs`, `tests/models/zero_alloc_infer.rs`) | Operator-owned RT certification pending (isolated-host baseline + post-change measurement, `tests-long`); until then treat as functionally enabled, not RT-certified.                                                                                                                                                                                                                                    |
| LSTM at 192 kHz, long sequences                                | Excluded                                                | §2.7 and §7.5; fragmentation diff 0, SNR floor 93.11 dB (`BossLSTM-1x16`)                                                                                                                                                                                                                                                                                                                                                                              | The cause of the measured divergence remains unconfirmed; exclusion retained.                                                                                                                                                                                                                                                                                                                            |
| Non-finite activation parameters (`±1e100`, `±f32::MAX`)       | Rejected (intentionally stricter than C++)              | `activation_contract_test.rs`; C++ probe produces 64/64 NaNs with `rc=0`                                                                                                                                                                                                                                                                                                                                                                               | Documented intentional divergence (§6.7); no format change.                                                                                                                                                                                                                                                                                                                                              |
| Host downmix / `1→2` input policy                              | Not engine-owned                                        | —                                                                                                                                                                                                                                                                                                                                                                                                                                                      | Engine exposes multichannel processing only; hosts own DAW/standalone policies.                                                                                                                                                                                                                                                                                                                          |
| Performance / deadline / jitter certification                  | **GAP**                                                 | Historical A/B results and the later isolated-host regression are distinct runs; see §0.3.                                                                                                                                                                                                                                                                                                                                                             | Establish current-HEAD performance against a preserved comparable baseline, full `tests-long.sh --strict`, and planar `1→2` deadline/jitter under contention. No public release approval.                                                                                                                                                                                                                |
| Reference provenance                                           | Historical measurements; current pins differ            | Historical NAMCore `v0.6.0` = `0b3d3c97b0859a3a8c92a8628c4dd89a25eb5842`; plugin `v0.8.0` = `ae6da2af21158f1fb5b10185c504811257a5fe36` with Core gitlink `d3189ed482ded880c128bf312941266c4fa5ceec` (PR #352)                                                                                                                                                                                                                                          | Current Core pin is `v0.6.2` = `c52bc01c510fefeb466b674a6f4441719f690177`; current plugin pin is `v0.8.2` = `698c4e2f8ebb20da65229d3ebdcbd54efb4e6561` and has the same Core gitlink (superseding `v0.6.1` = `91d7a1391d01f7081c055560393658828ba825ce` and `v0.8.1` = `635c4ad3a88d4542fcecdc7b82707f68af49b126`). Historical measurements are not automatically re-certified against the current pins. |

---

## See Also

- [`architecture.md`](architecture.md) — Core engine dispatch, SIMD microarchitecture, and pipeline design.
- [`audio_fidelity_map.md`](audio_fidelity_map.md) — In-depth analysis of audio precision floors, resampler, and numerical budgets.
- [`fixtures.md`](fixtures.md) — Golden vector generation, model hash manifests, and fixture supply chain.
- [`perceptual_validation.md`](perceptual_validation.md) — Numerical formulations of ESR, SNR, MR-STFT, and perceptual calibration.
- [`testing.md`](testing.md) — Comprehensive test architecture, suite phases, and quality gates.
