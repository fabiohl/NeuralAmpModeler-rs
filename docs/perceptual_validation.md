<!--
SPDX-License-Identifier: Apache-2.0
Copyright (c) 2026 Fábio Henrique de Lima Silva (fhl.bsb@gmail.com) All rights reserved.
-->

# Perceptual Validation & Measurement Framework

This document specifies the measurement methodology, acoustic metrics, gate hierarchy, and calibration governance used to validate inference fidelity in `NeuralAmpModeler-rs`. The executable implementation resides in [`src/testing/`](../src/testing/) and [`tests/common/validation.rs`](https://github.com/fabiohl/NeuralAmpModeler-rs/blob/main/tests/common/validation.rs).

---

## 1. Measurement Philosophy & Reference Axes

NeuralAmpModeler-rs evaluates audio inference quality along two orthogonal reference axes:

```text
                     ┌───────────────────────────────────────────────┐
                     │            Model Audio Verification           │
                     └───────────────────────┬───────────────────────┘
                                             │
                     ┌───────────────────────┴───────────────────────┐
                     ▼                                               ▼
         [Parity Reference: NAMCore]                     [Absolute Reference: f64 Oracle]
         • C++ NeuralAmpModelerCore (f32)                • Pure f64 double-precision arithmetic
         • Market compatibility arbiter                  • Mathematical ideality arbiter
         • Shared f32 numerical noise floor              • Isolates quantization, activation & FMA drift
         • Enforced via golden vectors & live parity     • Ground-truth anchored against NumPy f64
```

1. **Parity Reference — C++ `NeuralAmpModelerCore` (f32):** Measures implementation agreement against the upstream reference engine. Both engines run f32 arithmetic and exact-grade activations in their production defaults (`ActivationPrecision::Standard` in NeuralAmpModeler-rs; `using_fast_tanh = false` / libm `tanhf` in NAMCore). Parity ESR targets sit orders of magnitude below human auditory perception ($10^{-5}$ to $10^{-14}$), guaranteeing seamless interoperability with the market ecosystem of `.nam` models. See [`tests/parity/cpp_parity.rs`](https://github.com/fabiohl/NeuralAmpModeler-rs/blob/main/tests/parity/cpp_parity.rs) and [`tests/models/golden_vectors.rs`](https://github.com/fabiohl/NeuralAmpModeler-rs/blob/main/tests/models/golden_vectors.rs).

2. **Absolute Reference — f64 Oracle:** Measures the absolute precision floor of the production f32 pipeline against double-precision math with exact transcendental activations (`f64::tanh`, `f64::exp`) and compensated Kahan/Neumaier accumulation. It isolates and quantifies error budgets introduced by each approximation layer (weight representation, activation kernels, accumulation). See [`src/testing/reference_oracle/mod.rs`](../src/testing/reference_oracle/mod.rs).

**Off-RT Execution:** All measurement routines run strictly off the real-time audio thread. They perform heap allocations and extensive mathematical evaluations that are strictly prohibited in audio callback hot paths.

---

## 2. Core Numerical & Perceptual Metrics

### 2.1 ESR — Error-to-Signal Ratio (Primary Parity Metric)

**Files:** [`src/testing/perceptual/mod.rs`](../src/testing/perceptual/mod.rs) | [`tests/common/metrics.rs`](https://github.com/fabiohl/NeuralAmpModeler-rs/blob/main/tests/common/metrics.rs) | **f64 variant:** [`src/testing/reference_oracle/mod.rs`](../src/testing/reference_oracle/mod.rs)

$$\text{ESR} = \frac{\sum_{i=0}^{N-1} (r_i - t_i)^2}{\sum_{i=0}^{N-1} r_i^2}, \quad \text{ESR}_{\text{dB}} = 10 \cdot \log_{10}(\text{ESR})$$

Where $r_i$ is the reference sample and $t_i$ is the test sample.

- **Scale-Robustness:** Absolute Mean Squared Error (MSE) is sensitive to arbitrary signal scaling (e.g., a gain change yields large MSE even when correlation is high). ESR normalizes squared error by reference energy, making it invariant to absolute signal level.
- **DC Offset Masking & Diagnostic DC-Free ESR:** When a golden vector contains a pronounced DC offset (notably `golden_wavenet_a2_max.bin` with mean $\mu \approx 8.19$ and standard deviation $\sigma \approx 2.45$), over $90\%$ of total signal energy ($P_{\text{sig}} \approx 73$) resides in the DC constant. In such cases, standard raw ESR is dominated by the constant term and can mask divergence in the dynamic AC components. To maintain diagnostic rigor, the test harness evaluates both raw ESR and DC-free ESR ($\text{ESR}_{\text{dc-free}}$ after mean removal from reference and test vectors). For `wavenet_a2_max`, raw ESR is $2.57 \times 10^{-14}$ while DC-free ESR is $3.08 \times 10^{-13}$ (~12× ratio, still $\approx -125\text{ dB}$, confirming that both AC and DC components remain at the float32 numerical noise floor). The DC-free metric serves as an informational diagnostic and does not replace the raw ESR parity gate.
- **Limitation:** ESR is a global time-domain metric. It cannot separate harmonic generation from inharmonic aliasing artifacts (Sato & Smith, DAFx 2025) and correlates non-linearly with human loudness perception (Wright & Välimäki, ICASSP 2020). For this reason, NeuralAmpModeler-rs supplements ESR with spectral metrics (MR-STFT, ASR).

| ESR (Linear)                | ESR (dB)                       | Practical Interpretation                                                                         |
|:--------------------------- |:------------------------------ |:------------------------------------------------------------------------------------------------ |
| $0.0$                       | $-\infty\text{ dB}$            | Zero squared numerical error (ESR = 0.0); bitwise identity requires bitwise sample verification. |
| $< 10^{-11}$                | $< -110\text{ dB}$             | Float32 numerical noise floor (near-lossless floating-point precision across ISAs).              |
| $\sim 10^{-7}$ to $10^{-5}$ | $-70\text{ to } -50\text{ dB}$ | High implementation agreement (floating-point summation noise).                                  |
| $\sim 3.3 \times 10^{-3}$   | $-24.8\text{ dB}$              | Tone3000 median error for WaveNet A2-Full vs analog hardware.                                    |
| $\sim 6.2 \times 10^{-3}$   | $-22.1\text{ dB}$              | Tone3000 median error for WaveNet A1-Standard vs analog hardware.                                |
| $\ge 1.0$                   | $\ge 0\text{ dB}$              | Complete signal divergence (placebo boundary).                                                   |

---

### 2.2 MR-STFT — Multi-Resolution STFT Loss (Spectral Regression Gate)

**Files:** [`src/testing/perceptual/esr.rs`](../src/testing/perceptual/esr.rs) | [`src/testing/perceptual/mod.rs`](../src/testing/perceptual/mod.rs)

The Multi-Resolution STFT loss evaluates spectral distance across multiple time-frequency resolutions (Yamamoto, Song & Kim, ICASSP 2020), combining spectral convergence and log-magnitude distance:

$$\mathcal{L}_{\text{MR-STFT}} = \sum_{w \in W} \gamma_w \cdot \frac{1}{M_w} \sum_{m=1}^{M_w} \left( \mathcal{L}_{\text{sc}}^{(w,m)} + \mathcal{L}_{\text{mag}}^{(w,m)} \right)$$

In the concrete implementation ([`compute_mr_stft` in `src/testing/perceptual/esr.rs`](../src/testing/perceptual/esr.rs)):

- **Analysis Windows:** $W = [256, 1024, 4096]$ samples with Hann windowing, hop size $H_w = w / 4$, evaluated via native `FftPlanner<f64>`.
- **Weights:** $\gamma = [0.1, 0.3, 0.5]$ calibrated against the Tone3000 MUSHRA dataset.
- **Frame Metrics:** Evaluates both $L_1$ and $L_2$ norm distances of log-magnitude spectra across frequency bins $f \in [0, w/2]$:
  $$\mathcal{L}_1 = \frac{1}{F} \sum_{f} \left| \ln |X_{\text{ref}}[f]| - \ln |X_{\text{test}}[f]| \right|, \quad \mathcal{L}_2 = \sqrt{\frac{1}{F} \sum_{f} \left( \ln |X_{\text{ref}}[f]| - \ln |X_{\text{test}}[f]| \right)^2}$$
- **Per-Frame Dynamic Noise Floor:** Each frame uses a relative floor at $-80\text{ dB}$ below its own spectral peak (with an absolute fallback floor of $10^{-8}$ for silent frames), preventing artificial distortion blows on low-level spectral bins.

**Dual Gate Enforcement:**

1. **Hard Gate (Native 44.1/48 kHz):** When a model has a calibrated entry in `get_calibrated_threshold()`, MR-STFT must remain strictly below `mrstft_max` (typically $0.05$ to $0.45$). Violations trigger an immediate test assertion failure.
2. **Soft Gate (`MRSTFT_SOFT_THRESHOLD = 0.50`):** Enforced across non-standard rates (88.2, 96, 192 kHz) and uncalibrated models. Set at the anti-placebo ceiling ($0.50$), leaving a $0.05$ margin above the highest non-degenerated hard gate ($0.45$ for `wavenet_official`). Violations emit warning telemetry rather than aborting test execution.

**Sensitivity Caveat on Spectrally Sparse Signals:**
When processing signals with extended near-silent sections or narrow-band harmonics, bins near the noise floor can exhibit small absolute differences ($\sim 10^{-7}$) that produce inflated log-magnitude ratios because $\ln(\epsilon_{\text{ref}}) - \ln(\epsilon_{\text{test}})$ diverges as $\epsilon \to 0$. In such cases, time-domain metrics (ESR $\sim 10^{-14}$) confirm fidelity while MR-STFT shows an artifactual elevation.

---

### 2.3 ASR — Aliasing-to-Signal Ratio (DAFx 2025)

**File:** [`src/testing/aliasing.rs`](../src/testing/aliasing.rs)

$$\text{ASR} = \frac{\sum E_{\text{aliased}}}{\sum E_{\text{harmonic}}}, \quad \text{ASR}_{\text{dB}} = 10 \cdot \log_{10}(\text{ASR})$$

Measures folded non-harmonic spectral components generated when a non-linear network is excited by a pure tone:

1. Pure sine excitation at $f_0 = 2017\text{ Hz}$ driven at $+12\text{ dBFS}$ to force saturation. (The incommensurate $2017\text{ Hz}$ frequency prevents aliased foldover from landing exactly on harmonic bins at 48 kHz).
2. 4-term Blackman-Harris windowing ($a_0=0.35875, a_1=0.48829, a_2=0.14128, a_3=0.01168$).
3. Peak detection via `RfftPlanner<f64>`: identifies local maxima above dynamic noise floor ($\max(\text{median} \times 6.0, \text{peak} \times 10^{-4})$).
4. Peak classification: components within $1.5$ bins of $k \cdot f_0$ are classified as harmonic; all other peaks are classified as aliasing.

---

### 2.4 Farina Exponential Sine Sweep (FR + Harmonic Distortion)

**File:** [`src/testing/spectral/farina.rs`](../src/testing/spectral/farina.rs)

Simultaneous extraction of linear impulse response (frequency response magnitude and phase) and individual harmonic distortion orders ($2^{\text{nd}}$ through $N^{\text{th}}$) using exponential swept-sine excitation and deconvolution (Farina, AES 2000):

$$x(t) = \sin\left[ \frac{\omega_1 \cdot T}{\ln(\omega_2 / \omega_1)} \cdot \left( \exp\left( \frac{t}{T} \ln\frac{\omega_2}{\omega_1} \right) - 1 \right) \right]$$

The inverse filter compensates for the $-3\text{ dB/octave}$ pink spectrum of the sweep:
$$F[k] = \frac{S^*[k]}{|S[k]|^2 + \epsilon}$$

Results populate `FarinaResult`: impulse response `ir_linear`, `fr_magnitude_db`, `fr_phase_rad`, `thd_by_order`, and `thd_total_percent`.

---

### 2.5 Standardized Audio Distortion Metrics

- **THD+N (AES17):** [`src/testing/spectral/thd.rs`](../src/testing/spectral/thd.rs). Measures Total Harmonic Distortion + Noise using a $997\text{ Hz}$ tone. A second-order biquad notch filter removes the fundamental; THD+N is computed as the RMS ratio of notched output to total output.
- **IMD (SMPTE RP 120):** [`src/testing/spectral/thd.rs`](../src/testing/spectral/thd.rs). Measures Intermodulation Distortion using a dual tone: $60\text{ Hz}$ and $7\text{ kHz}$ at a $4:1$ amplitude ratio. Analyzes modulation sidebands around $7\text{ kHz}$ ($\pm 60\text{ Hz}, \pm 120\text{ Hz}, \dots$).

---

### 2.6 Broadcast Loudness & Peak Metrics

**File:** [`src/testing/perceptual/mod.rs`](../src/testing/perceptual/mod.rs)

- **Integrated Loudness (ITU-R BS.1770-4):** Two-pass K-weighted filtering with absolute gating ($-70\text{ LUFS}$) and relative gating ($-10\text{ LU}$). Used in the plausibility sanity gate (`LUFS_PLAUSIBLE_MIN = -50.0`, `LUFS_PLAUSIBLE_MAX = 10.0`). Signals shorter than $400\text{ ms}$ bypass the gate (non-finite LUFS); fixtures with legitimately out-of-window loudness bypass it explicitly through `report_dsp_fidelity_no_lufs`, whose skip message reports the measured LUFS, the window side, and the margin — above the $+10$ ceiling for high-gain IR-convolution goldens, below the $-50$ floor for inherently low-loudness model output (dynamic/free-shape, large-hidden LSTM, ReLU-without-BatchNorm).
- **Loudness Range (EBU Tech 3342):** Macro-dynamic loudness distribution between the $10^{\text{th}}$ and $95^{\text{th}}$ percentiles of gated loudness.
- **True-Peak (ITU-R BS.1770-4 Annex 2):** $4\times$ oversampled polyphase FIR ($48$ taps) measuring inter-sample peaks. **Strictly off-RT only:** hot-path DSP uses sample-peak detection to avoid thread deadline misses.

---

## 3. The 3-Tier Gate Hierarchy

Validation thresholds dynamically adapt across model architectures, sequence lengths, and sample rates:

```text
 ┌────────────────────────────────────────────────────────┐
 │  Tier 1: Per-Model Calibrated Base Thresholds          │  tests/common/validation.rs
 │  (Measured at 48 kHz native rate, 2048-sample v1)      │  (get_calibrated_threshold)
 └──────────────────────────┬─────────────────────────────┘
                            │
                            ▼
 ┌────────────────────────────────────────────────────────┐
 │  Tier 2: Stress Signal × Sample-Rate Relaxation        │  tests/parity/cpp_parity.rs
 │  (Compensates for 5.0s v2 drift & elevated rates)      │  (sr_ratio & sequence scaling)
 └──────────────────────────┬─────────────────────────────┘
                            │
                            ▼
 ┌────────────────────────────────────────────────────────┐
 │  Tier 3: Topology-Specific Absolute Sentinels          │  tests/parity/cpp_parity.rs
 │  (Hard ceilings preventing runaway relaxation)         │  (ABSOLUTE_ESR_CAP_*_HF)
 └────────────────────────────────────────────────────────┘
```

### 3.1 Tier 1 — Per-Model Calibrated Thresholds

Defined in [`tests/common/validation.rs`](https://github.com/fabiohl/NeuralAmpModeler-rs/blob/main/tests/common/validation.rs) (`get_calibrated_threshold`). Measured with 2048-sample v1 stress signal at 48 kHz.

| Model / Architecture                         | Min SNR (dB) | Max ESR               | Max MR-STFT          | Verification Scope & Notes                                                                             |
|:-------------------------------------------- |:------------:|:---------------------:|:--------------------:|:------------------------------------------------------------------------------------------------------ |
| **WaveNet Standard (CH=16)**                 | 105.0        | $3.0 \times 10^{-11}$ | 0.05                 | Near-bit-exact ($>134\text{ dB}$ measured)                                                             |
| **WaveNet Feather (CH=8)**                   | 100.0        | $1.0 \times 10^{-10}$ | 0.05                 | Near-bit-exact ($>133\text{ dB}$ measured)                                                             |
| **WaveNet Nano (CH=4)**                      | 95.0         | $3.0 \times 10^{-10}$ | 0.05                 | Near-bit-exact ($>132\text{ dB}$ measured)                                                             |
| **WaveNet Lite / EVH-5150-Lite (CH=12)**     | 105.0        | $3.5 \times 10^{-11}$ | 0.05                 | Near-bit-exact ($>122\text{ dB}$ measured)                                                             |
| **WaveNet A1 Standard (Official)**           | 85.0         | $3.0 \times 10^{-9}$  | 0.05                 | Live parity fixture                                                                                    |
| **WaveNet Official (CH=3 dynamic path)**     | 14.0         | $3.5 \times 10^{-2}$  | 0.45                 | Free-geometry dynamic path ($130.4\text{ dB}$ SNR)                                                     |
| **WaveNet Condition DSP (CH=3)**             | 100.0        | $1.0 \times 10^{-10}$ | 0.35                 | Sub-model dynamic path ($139.5\text{ dB}$ SNR)                                                         |
| **WaveNet Dyn Free-Shape (CH=7→4)**          | 90.0         | $1.0 \times 10^{-11}$ | 0.18                 | Low head_scale ($\sim -65\text{ LUFS}$)                                                                |
| **WaveNet A2-Full (CH=8)**                   | 105.0        | $3.0 \times 10^{-11}$ | 0.05                 | Native f32 weights ($129.5\text{ dB}$ measured)                                                        |
| **WaveNet A2-Lite (CH=3)**                   | 105.0        | $3.5 \times 10^{-11}$ | 0.05                 | Native f32 weights ($132.2\text{ dB}$ measured)                                                        |
| **WaveNet A2-FiLM-Lite (CH=3)**              | 114.0        | $1.0 \times 10^{-11}$ | $1.0 \times 10^{-4}$ | Native FiLM active ($124.2\text{ dB}$ measured, $\text{ESR} \approx 3.83 \times 10^{-13}$)             |
| **WaveNet A2-FiLM-Full (CH=8)**              | 120.0        | $1.0 \times 10^{-11}$ | $1.0 \times 10^{-4}$ | Native FiLM active ($138.8\text{ dB}$ measured)                                                        |
| **WaveNet A2-FiLM Chaos Stress**             | 120.0        | $1.0 \times 10^{-12}$ | $5.0 \times 10^{-5}$ | Chaos fixture ($139.0\text{ dB}$ measured)                                                             |
| **WaveNet A2-FiLM InputMixinPre**            | 120.0        | $1.0 \times 10^{-11}$ | $1.0 \times 10^{-4}$ | Single-slot FiLM ($134.4\text{ dB}$ measured)                                                          |
| **WaveNet A2 Dynamic Gated CH=8**            | 85.0         | $1.0 \times 10^{-9}$  | 0.05                 | Dynamic Gating + LeakyReLU                                                                             |
| **WaveNet A2 Dynamic Blended CH=3**          | 110.0        | $1.0 \times 10^{-12}$ | 0.05                 | Dynamic Blending + Tanh gate                                                                           |
| **WaveNet A2 Max (CH=4, cond=8)**            | 120.0        | $1.0 \times 10^{-11}$ | $1.0 \times 10^{-4}$ | Generic WaveNet + FiLM ($135.9\text{ dB}$ measured)                                                    |
| **SlimmableContainer A2 Example**            | 120.0        | $3.5 \times 10^{-12}$ | 0.08                 | Multi-submodel container                                                                               |
| **LSTM 1×16**                                | 93.0         | $1.5 \times 10^{-9}$  | 0.20                 | Standard exact activations ($108.5\text{ dB}$)                                                         |
| **LSTM 2×8**                                 | 93.0         | $1.7 \times 10^{-9}$  | 0.12                 | Standard exact activations ($107.8\text{ dB}$)                                                         |
| **LSTM Official (H=3)**                      | 105.0        | $9.0 \times 10^{-11}$ | 0.22                 | Standard exact activations ($120.8\text{ dB}$)                                                         |
| **LSTM-Dyn 1×7**                             | 80.0         | $3.5 \times 10^{-9}$  | 0.10                 | Dynamic path topology ($144.3\text{ dB}$)                                                              |
| **LSTM Synthetic (1×10, 2×24, 3×8)**         | 110.0        | $5.0 \times 10^{-12}$ | $5.0 \times 10^{-4}$ | Uncatalogued geometries                                                                                |
| **ConvNet Test**                             | 120.0        | $1.0 \times 10^{-12}$ | $1.0 \times 10^{-4}$ | C++ render parity ($143.8\text{ dB}$ measured)                                                         |
| **ConvNet Variants (nobn, relu, silu)**      | 115.0        | $1.0 \times 10^{-11}$ | $5.0 \times 10^{-4}$ | Activation & normalization variants                                                                    |
| **Linear FFT (RF=320..8192)**                | 125.0        | $1.0 \times 10^{-10}$ | 0.12                 | Partitioned FFT FIR ($137.9\text{ dB}$ measured at worst RF=2048, $\text{ESR} = 1.62 \times 10^{-14}$) |
| **Linear No Bias**                           | 125.0        | $1.0 \times 10^{-10}$ | 0.12                 | Zero-bias FIR ($144.1\text{ dB}$)                                                                      |
| **Nondist Models (APP-EVH, BD-2, Marshall)** | 100.0        | $1.0 \times 10^{-10}$ | 0.05                 | External production captures                                                                           |

**Uncalibrated Fallback Formulas (`topology_thresholds` & `live_parity_thresholds` in [`tests/common/validation.rs`](https://github.com/fabiohl/NeuralAmpModeler-rs/blob/main/tests/common/validation.rs)):**

- **Shared Channel-Dependent WaveNet Fallback (`wavenet_thresholds`):**
  - $\text{CH} = 4$: $\text{SNR} = 95.0\text{ dB}, \text{ESR} = 3.0 \times 10^{-10}, \text{MR-STFT} = 0.05$.
  - $\text{CH} \in \{8, 12\}$: $\text{SNR} = 100.0\text{ dB}, \text{ESR} = 1.0 \times 10^{-10}, \text{MR-STFT} = 0.05$.
  - $\text{CH} = 16$: $\text{SNR} = 85.0\text{ dB}, \text{ESR} = 3.0 \times 10^{-9}, \text{MR-STFT} = 0.05$.
  - $\text{CH} = 3$ or other: $\text{SNR} = 40.0\text{ dB}, \text{ESR} = 1.0 \times 10^{-3}, \text{MR-STFT} = 0.05$.
- **Golden Vector Suites (`topology_thresholds`):**
  - WaveNet: delegated to `wavenet_thresholds(channels)`.
  - LSTM: $\text{SNR} = \text{clamp}(30.0 - \text{complexity} \times 0.65, 12.0, 30.0)$, $\text{ESR} = 2.0 \times 10^{-\text{SNR}/10}$, $\text{MR-STFT} = 0.25$.
  - Linear: $\text{SNR} = 135.0\text{ dB}, \text{ESR} = 1.0 \times 10^{-10}, \text{MR-STFT} = 0.12$.
  - ConvNet: $\text{SNR} = 140.0\text{ dB}, \text{ESR} = 1.0 \times 10^{-10}, \text{MR-STFT} = 0.05$.
- **Live C++ Cross-Validation Suites (`live_parity_thresholds`):**
  - WaveNet & Linear: identical to `topology_thresholds`.
  - LSTM: $\text{SNR} = \text{clamp}(85.0 - \text{complexity} \times 1.0, 45.0, 75.0)$, $\text{ESR} = 2.0 \times 10^{-\text{SNR}/10}$, $\text{MR-STFT} = 0.25$.
  - ConvNet: $\text{SNR} = 35.0\text{ dB}, \text{ESR} = 1.0 \times 10^{-4}, \text{MR-STFT} = 0.03$.

---

### 3.2 Tier 2 — Stress Signal × Sample-Rate Relaxation

Applied exclusively during multi-sample-rate v2 stress tests ([`tests/parity/cpp_parity.rs`](https://github.com/fabiohl/NeuralAmpModeler-rs/blob/main/tests/parity/cpp_parity.rs)) to compensate for error accumulation across 5.0-second signals ($100\times$ longer than v1) and higher sample rates:

$$\text{sr\_ratio} = \frac{f_s}{48000}$$

1. **Recurrent Architectures (LSTM):**
   $$\Delta_{\text{SNR}} = \min(3.5 \times \text{sr\_ratio}, 10.0\text{ dB})$$
   $$\text{min\_snr\_db} = \max(\text{min\_snr\_db} - \Delta_{\text{SNR}}, 7.0\text{ dB})$$
   $$\text{mse\_limit} \times= 10^{\Delta_{\text{SNR}}/10}, \quad \text{max\_esr} \times= 10^{\Delta_{\text{SNR}}/10}, \quad \text{mrstft\_max} \times= 10^{\Delta_{\text{SNR}}/10}$$

2. **Feedforward Architectures (WaveNet, ConvNet, Linear):**
   $$\Delta_{\text{SNR}} = \min(1.5 \times \text{sr\_ratio}, 4.0\text{ dB})$$
   $$\text{min\_snr\_db} -= \Delta_{\text{SNR}}, \quad \text{mse\_limit} \times= 10^{\Delta_{\text{SNR}}/10}, \quad \text{max\_esr} \times= 10^{\Delta_{\text{SNR}}/10}, \quad \text{mrstft\_max} \times= 10^{\Delta_{\text{SNR}}/10}$$

3. **Sample Rate Conversion Mismatch ($f_{s,\text{actual}} \neq f_{s,\text{model}}$):**
   $$\text{min\_snr\_db} -= 1.5\text{ dB}, \quad \text{mse\_limit} \times= 1.5, \quad \text{max\_esr} \times= 1.5, \quad \text{mrstft\_max} \times= 3.0$$

---

### 3.3 Tier 3 — Topology-Specific Absolute Sentinels

After Tier 2 relaxation, hard sentinel ceilings prevent runaway threshold degradation ([`tests/parity/cpp_parity.rs`](https://github.com/fabiohl/NeuralAmpModeler-rs/blob/main/tests/parity/cpp_parity.rs)):

```rust
const ABSOLUTE_ESR_CAP_WAVENET_HF: f64     = 1.0e-10;
const ABSOLUTE_ESR_CAP_LSTM_NATIVE_HF: f64 = 1.0e-5;  // <= 96 kHz
const ABSOLUTE_ESR_CAP_LSTM_HIRATE_HF: f64 = 1.0e-4;  // > 96 kHz
const ABSOLUTE_ESR_CAP_CONVNET_HF: f64     = 1.0e-10;
const ABSOLUTE_ESR_CAP_FILM_HF: f64        = 0.15;
const ABSOLUTE_SNR_FLOOR: f64              = 5.0;
const ABSOLUTE_MRSTFT_CAP: f64             = 0.95;
const ABSOLUTE_MRSTFT_CAP_FILM: f64        = 1.20;
const FILM_V2_MRSTFT_FLOOR: f64            = 3.0e-2;  // v2 multi-SR FiLM floor
```

If `max_esr > esr_cap`, `max_esr` is clamped to `esr_cap` and `mse_limit` is proportionally tightened (bounded below by `calibrated_mse`). `min_snr_db` is bounded below by `ABSOLUTE_SNR_FLOOR` ($5.0\text{ dB}$). For FiLM topologies on the 5-second v2 stress signal, `mrstft_max` is raised to at least `FILM_V2_MRSTFT_FLOOR` ($3.0 \times 10^{-2}$) to accommodate inherent per-frame modulation spectral drift against NAMCore's Eigen fallback while remaining well below `ABSOLUTE_MRSTFT_CAP_FILM` ($1.20$).

---

### 3.4 Quality Dashboard Envelopes & Dual-Oracle Governance

Build-to-build regression monitoring via `utils/quality-dashboard.sh --check docs/quality-contract_x86_zen3_laptop.json` applies noise envelopes:

- **Noise Limit:** $\text{noise\_limit} = \max(\text{baseline} \times 3.0, \text{baseline} + 5.0 \times 10^{-14})$. Anchored by an absolute floor of $5 \times 10^{-14}$ to prevent false alarms on machine epsilon noise.
- **Safety Ceiling:** $\text{safety\_limit} = \max(\text{baseline} \times 10.0, 1.0 \times 10^{-12})$.
- **Dual-Oracle Governance (`REVIEW_REQUIRED`):**
  - **Threshold Disagreement:** NAMCore parity passes while f64 oracle fails, or vice versa.
  - **Directional Divergence:** One oracle ratio improves ($R < 0.85$) while the other degrades ($R > 1.15$).
  - **Policy:** Neither oracle automatically prevails. Any disagreement blocks automated baseline renewal, requiring human inspection before updating [`docs/quality-contract_x86_zen3_laptop.json`](quality-contract_x86_zen3_laptop.json).

---

## 4. Oversampling Characterization: Anti-Aliasing vs. Recurrent Timbre Shift

**File:** [`tests/models/oversampling_characterization.rs`](https://github.com/fabiohl/NeuralAmpModeler-rs/blob/main/tests/models/oversampling_characterization.rs)

While multi-stage Kaiser half-band FIR oversampling ($2\times / 4\times$) can wrap any model, its acoustic impact differs fundamentally across architectures:

```text
Feedforward (WaveNet / ConvNet / A2):
  Audio ──► [Upsample 2×/4×] ──► [Static Receptive Field] ──► [Downsample] ──► Audio
            Transparent Anti-Aliasing (ΔASR < 0 dB, zero time-constant alteration)

Recurrent (LSTM):
  Audio ──► [Upsample 2×/4×] ──► [State Recurrence: Δt = 1/fs] ──► [Downsample] ──► Audio
            State steps at Δt/2 or Δt/4 → Compresses decay times → Audible Timbre Shift
```

1. **Feedforward Models:** Convolution taps and memoryless activations operate on a fixed sample window. Upsampling broadens Nyquist bandwidth before non-linear saturation, allowing the decimation filter to remove folded harmonics cleanly. The operation is **transparent anti-aliasing**.
2. **Recurrent Models (LSTM):** Discrete state equations ($c_t = f_t \odot c_{t-1} + i_t \odot \tilde{c}_t$, $h_t = o_t \odot \tanh(c_t)$) step at discrete sample intervals ($\Delta t = 1/f_s$). Upsampling causes the recurrence to step at $\Delta t / 2$ or $\Delta t / 4$, compressing the physical decay time and frequency envelope.

### Empirical Characterization Data

| Model         | ASR Off           | ASR 4×            | Anti-Aliasing (ΔASR)         | ESR (4× vs Off)                           | MR-STFT (4× vs Off) | Acoustic Status           |
|:------------- |:-----------------:|:-----------------:|:----------------------------:|:-----------------------------------------:|:-------------------:|:------------------------- |
| **Boss BD-2** | $-32.4\text{ dB}$ | $-61.8\text{ dB}$ | **$-29.4\text{ dB}$ (Pass)** | $-18.2\text{ dB}$ ($1.51 \times 10^{-2}$) | 0.0842              | Measurable acoustic shift |
| **LSTM 1×16** | $-28.7\text{ dB}$ | $-58.4\text{ dB}$ | **$-29.7\text{ dB}$ (Pass)** | $-16.9\text{ dB}$ ($2.04 \times 10^{-2}$) | 0.0915              | Measurable acoustic shift |
| **LSTM 2×8**  | $-31.0\text{ dB}$ | $-60.1\text{ dB}$ | **$-29.1\text{ dB}$ (Pass)** | $-17.5\text{ dB}$ ($1.78 \times 10^{-2}$) | 0.0880              | Measurable acoustic shift |

> **Operational Policy:** Run LSTM models at native sample rate (`Oversample::Off`) for archival hardware capture reproduction. Treat oversampling on LSTMs as a creative tonal shaping option (tighter transient response, reduced aliasing) rather than transparent anti-aliasing.

---

## 5. The f64 Reference Oracle & Numerical Decomposition

**Module:** [`src/testing/reference_oracle/mod.rs`](../src/testing/reference_oracle/mod.rs)

The `f64` reference oracle computes double-precision forward passes for WaveNet, LSTM, ConvNet, Linear (including multichannel FIR via `oracle_linear_multichannel`), and WaveNet A2 (FiLM, Gated, Blended) topologies using exact transcendental functions (`f64::tanh`, `f64::exp`) and Kahan/Neumaier compensated accumulation. Domain coverage is enforced fail-closed via `oracle_domain` and `try_oracle_forward` (`OracleError`), preventing silent fallback on unsupported container or sub-model configurations.

### 5.1 Error Source Decomposition Pipeline

`run_decomposition()` evaluates the model across six configurations (`DecompositionResult`) to isolate individual error sources:

| Field              | Error Source Isolated                                                                                       |
|:------------------ |:----------------------------------------------------------------------------------------------------------- |
| `esr_f32_vs_f64`   | Total error: production `f32` pipeline vs ideal `f64` reference.                                            |
| `esr_quant_f16c`   | Error introduced if weights were truncated to IEEE 754 `f16` (`WeightPrecision::F16C`).                     |
| `esr_quant_bf16`   | Error introduced if weights were truncated to `bfloat16` (`WeightPrecision::BF16`).                         |
| `esr_activation`   | Error from Padé/minimax activation approximations (`ActivationMode::PadeMinimax`) vs exact transcendentals. |
| `esr_accumulation` | Error from `f32` FMA summation (`AccumulationMode::F32Fma`) vs compensated `f64` accumulation.              |
| `esr_combined`     | Simulated combined approximation (`WeightPrecision::F16C` + `ActivationMode::PadeMinimax` + `F32Plain`).    |

### 5.2 Steady-State Prewarm vs. Cold-Start Transients & Empirical Characterization

In early error decomposition telemetry, cold-start runs (evaluating only 256 samples without prewarm) reported an elevated discrepancy of $\text{ESR} \approx 0.0506$ ($5.06 \times 10^{-2}$) for `BossLSTM-1x16`. Empirical characterization isolates the three distinct regimes governing this behavior:

1. **Paired Steady-State (Warmed):** Measured after canonical 24,000-sample warmup ($0.5\text{ s}$ at $48\text{ kHz}$, per NAM specification). Both WaveNet and LSTM models converge to the float32 numerical noise floor ($\text{ESR} \le 1.72 \times 10^{-12}$ vs f64 oracle).
2. **Paired Cold-Start (Both Cold):** When both the production model and the reference oracle start from identical zero states without prewarm:
   - In `Standard` precision (exact-grade exp polynomials), the two engines track each other to $\text{ESR} \sim 10^{-12} \text{ to } 10^{-14}$ even over the first 256 samples.
   - In `Fast` precision (Padé [5,4] $\tanh$ rational approximant), activation approximation errors under saturated stress signals yield $\text{ESR} \sim 1.2 \times 10^{-2} \text{ to } 2.6 \times 10^{-2}$ ($\sim -16\text{ to } -19\text{ dB}$).
3. **Mismatched Transients (Warm vs. Cold):** If the production model is prewarmed while the reference oracle is evaluated from cold zero state (or vice-versa), the un-settled recurrent state vectors ($c_t, h_t$) create a massive transient phase divergence over the first 256 frames, producing the exact historical figure:
   $$\text{ESR} = 5.0600 \times 10^{-2} \quad (-12.96\text{ dB}, \text{SNR} = 13.0\text{ dB})$$

#### 5.2.1 Measured Transient Empirical Matrix across LSTM Topologies

The table below records empirical measurements across window lengths $N \in \{256, 2048, 24000\}$ under 48 kHz excitation:

```text
// Measured: Transient and Steady-State Characterization Matrix
// Input: Stress Signal V2 (240k samples) & Swept Sine (48 kHz)
```

| Model SKU               | Configuration / Regime                   | $N = 256$ ESR   | $N = 2048$ ESR | $N = 24000$ ESR | Steady-State SNR     |
|:----------------------- |:---------------------------------------- |:---------------:|:--------------:|:---------------:|:--------------------:|
| **BossLSTM-1×16**       | Standard (Paired Cold-Start)             | `1.3178e-12`    | `1.2426e-12`   | `1.4981e-12`    | $118.2\text{ dB}$    |
|                         | Standard (Paired Prewarmed 24k)          | `1.5459e-11`    | `5.5015e-12`   | `1.7169e-12`    | $117.7\text{ dB}$    |
|                         | Fast Padé (Stress V2, Cold-Start)        | `2.6173e-2`     | `1.2117e-2`    | `1.9976e-2`     | $17.0\text{ dB}$     |
|                         | Fast Padé (Swept Sine, Cold-Start)       | `9.2308e-4`     | `3.0200e-3`    | `3.9751e-3`     | $24.0\text{ dB}$     |
|                         | **Mismatched (Model Warm, Oracle Cold)** | **`5.0600e-2`** | —              | —               | **$13.0\text{ dB}$** |
| **BossLSTM-2×8**        | Standard (Paired Cold-Start)             | `9.0747e-14`    | `1.0702e-13`   | `2.6375e-13`    | $125.8\text{ dB}$    |
|                         | Standard (Paired Prewarmed 24k)          | `1.0006e-11`    | `2.6395e-12`   | `4.4544e-13`    | $123.5\text{ dB}$    |
|                         | Fast Padé (Stress V2, Cold-Start)        | `2.6093e-3`     | `3.0167e-3`    | `1.5325e-3`     | $28.1\text{ dB}$     |
| **LSTM Official (H=3)** | Standard (Paired Cold-Start)             | `2.7743e-12`    | `2.7025e-12`   | `2.8326e-12`    | $115.5\text{ dB}$    |
|                         | Standard (Paired Prewarmed 24k)          | `3.5966e-12`    | `2.7713e-12`   | `2.8410e-12`    | $115.5\text{ dB}$    |
|                         | Fast Padé (Stress V2, Cold-Start)        | `3.9493e-4`     | `5.0087e-4`    | `7.8907e-4`     | $31.0\text{ dB}$     |

#### 5.2.2 Correlation with Sequential Parity Positive Control

This transient effect directly mirrors the positive control in [`tests/parity/sequential_cpp_parity.rs`](https://github.com/fabiohl/NeuralAmpModeler-rs/blob/main/tests/parity/sequential_cpp_parity.rs) (detailed in [`cpp_parity_map.md §6.6`](cpp_parity_map.md#66-sequential-namcore-v060)). When prewarming was deliberately omitted on a double-LSTM serial chain (`sequential_double_lstm.nam`), the un-warmed initial window exhibited a transient divergence of:
$$\text{max abs diff} = 2.291 \times 10^{-3} \quad (\text{positive defect control})$$
which completely collapsed to zero abs diff ($\text{ESR} = 1.023 \times 10^{-14}$, $\text{SNR} = 139.9\text{ dB}$) once the 48,000-sample prewarm budget was applied.

#### 5.2.3 Formal Prewarm Recommendation for Recurrent Architectures

> [!IMPORTANT]
> **Mandatory Prewarm Specification:** For any fidelity validation, error source decomposition, or audio benchmark of recurrent neural architectures (LSTM), both the model under test and the reference oracle MUST be prewarmed by at least **24,000 samples** ($0.5\text{ s}$ at $48\text{ kHz}$, or $0.5 \times f_s$) before recording measurement vectors. Short windows without prewarm measure initialization state transients, not algorithmic or arithmetic precision.

#### 5.2.4 Reading the `combined` Term: Simulated F16C Quantization vs. Cold-Start

The `combined (F16C+Padé+F32)` term is a *simulation*: it includes the F16C weight-truncation error (`esr_quant_f16c`) that the production f32 path never executes. For several models the measured f32-vs-f64 total sits at the numerical floor (e.g. `A2-Lite` $2.22 \times 10^{-14}$, `WaveNet-official` $1.82 \times 10^{-12}$, `ConvNet` $4.97 \times 10^{-16}$) while `combined` is inflated by `esr_quant_f16c` ($5.41 \times 10^{-7}$, $3.71 \times 10^{-6}$, $6.28 \times 10^{-8}$ respectively). The resulting large `combined/total` ratio is an artifact of the simulated quantization, **not** a cold-start buffer fill-in transient.

The decomposition renderer (`src/testing/qa/render/isa_oracle.rs`) distinguishes three regimes when $\max(\text{total}/\text{combined}, \text{combined}/\text{total}) > 10$:

1. **Quantization-dominated (`combined ≫ total` and `esr_quant_f16c ≥ 0.5·combined`):** emits an uncolored *"combined is dominated by the simulated F16C weight quantization (absent from the production f32 path); the measured total is the real f32-vs-f64 error"* note. Example: `A2-Lite`.
2. **Cold-start transient (`total ≫ combined` on a transient-prone architecture):** emits the uncolored *"expected cold-start buffer fill-in transient"* notice. This is reserved for the case where the measured total exceeds the modeled sources because the receptive field exceeds the `prewarm = 0`, 256-sample window; the notice directs the reader to the paired warmup measurement. Example: `A2-Generic-Max` (≈18×).
3. **Unexplained discrepancy (neither of the above):** emits the yellow `Rule 5 … violated` alert. Example: an out-of-regime `LSTM-1x10` report.

> [!NOTE]
> **Dashboard renderer note (`isa_oracle.rs`):** `render_f64_decomposition` in [`src/testing/qa/render/isa_oracle.rs`](../src/testing/qa/render/isa_oracle.rs) still prints a legacy `(i) These measurements are cold-start (256 samples, NO prewarm)` banner above the decomposition block. In the current suite, `test_decomposition_lstm` (`LSTM-H3`) executes **prewarm-paired** (`24,000 + 4,096` samples on `stress_v2`) with `ActivationPrecision::Fast` forced (`ESR = 2.59e-3`, `activation = 2.58e-3`, `combined = 2.02e-3`); it is **not** an un-warmed 256-sample run and does not reflect the production `Standard` mode (`2.71e-12`).

### 5.3 NumPy Anchor Ground-Truth Floor

Cross-checks between the Rust f64 oracle and Python NumPy f64 reference (`test_oracle_vs_python_anchor_*`) establish a consistent residual error floor:

| Architecture                | Anchor ESR                  | Equivalent dB    |
|:--------------------------- |:---------------------------:|:----------------:|
| **WaveNet (all SKUs)**      | $\sim 5.00 \times 10^{-16}$ | $-153\text{ dB}$ |
| **ConvNet**                 | $\sim 5.00 \times 10^{-16}$ | $-153\text{ dB}$ |
| **WaveNet A2 / FiLM / Dyn** | $\sim 5.00 \times 10^{-16}$ | $-153\text{ dB}$ |
| **LSTM (all SKUs)**         | $\sim 3.49 \times 10^{-30}$ | $-295\text{ dB}$ |

---

## 6. LSTM Recurrent State Drift & Activation Modes

Because LSTM cell states update recurrently:
$$c_t = f_t \odot c_{t-1} + i_t \odot g_t, \quad h_t = o_t \odot \tanh(c_t)$$
small activation approximation errors in $f_t, i_t, g_t, o_t$ accumulate in $c_t$ over time.

### Empirical Activation Precision Comparison

Under `ActivationPrecision::Standard` (exact-grade polynomial exp activations, universal production default), recurrent state drift is eliminated:

| Model Topology          | Fast Mode SNR (Padé) | Standard Mode SNR (Exact) | Δ SNR Gain            |
|:----------------------- |:--------------------:|:-------------------------:|:---------------------:|
| **LSTM 1×16**           | $15.9\text{ dB}$     | $103.2\text{ dB}$         | **$+87.3\text{ dB}$** |
| **LSTM 2×8**            | $24.1\text{ dB}$     | $114.0\text{ dB}$         | **$+89.9\text{ dB}$** |
| **LSTM Official (H=3)** | $29.3\text{ dB}$     | $120.5\text{ dB}$         | **$+91.2\text{ dB}$** |

*Average SNR gain with `Standard` activations across LSTM models: **$+89.5\text{ dB}$**.*

> [!NOTE]
> **Dashboard table distinction (`lstm_activation_precision`):** The dashboard renders two `ACTIVATION PRECISION` tables using the same column headers (`Fast(Pade)` | `Standard(exact)` | `Δ SNR`). Only the second table (`vs f64 Reference Oracle (Cold-Start / Stress)`, backed by `test_lstm_activation_precision_gain_stress_v2`) actively switches between `ActivationPrecision::Fast` and `ActivationPrecision::Standard` ($15.9\text{–}29.3\text{ dB}$ vs. $103.2\text{–}120.5\text{ dB}$). The first table (`vs NAMCore (Warm, Goldens)`, backed by `test_lstm_activation_precision_gain`) invokes default `ActivationPrecision::Standard` (SIMD, `110.7 / 110.0 / 121.0 dB`) against `process_scalar` (`libm` `f32::tanh`, `111.0 / 110.1 / 121.2 dB`, mean $\Delta = +0.2\text{ dB}$).

### LSTM: NAMCore × f64 — Oracle Map

The LSTM telemetry contains measurements that look contradictory unless the **oracle** and the **activation mode** of each test are read explicitly. The production `f32` engine defaults to `Standard` (exact-grade) activations; the decomposition tests deliberately force `Fast` (Padé [5,4]) to isolate the approximation cost; the C++ NAMCore reference shares the same approximation families as `Fast` when `Fast` is simulated.

| Test ([`tests/parity/reference_oracle_f64.rs`](https://github.com/fabiohl/NeuralAmpModeler-rs/blob/main/tests/parity/reference_oracle_f64.rs)) | Model                          | Oracle activation                | Production activation | Prewarm        | Measurement window           | Measured ESR                                                                                     |
|:---------------------------------------------------------------------------------------------------------------------------------------------- |:------------------------------ |:-------------------------------- |:--------------------- |:-------------- |:---------------------------- |:------------------------------------------------------------------------------------------------ |
| `test_oracle_lstm`                                                                                                                             | LSTM Official (H=3)            | exact f64                        | `Standard` (exact)    | 24 000 + 256   | last 256                     | `2.71e-12` ($-115.7\text{ dB}$)                                                                  |
| `test_oracle_warmup_paired_lstm`                                                                                                               | LSTM Official (H=3)            | Padé (`combined`: F16C+Padé+F32) | `Standard` (exact)    | 24 000 + 256   | full 24 256 **and** last 256 | `2.63e-3` → `2.72e-3` (**REFUTED**: prewarm does not close it)                                   |
| `test_combined_simulation_lstm`                                                                                                                | LSTM Official (H=3)            | Padé vs exact                    | `Standard` (exact)    | 24 000 + 256   | last 256                     | `2.66e-3` (Padé↔exact), `2.72e-3` (Padé↔prod)                                                    |
| `test_decomposition_lstm`                                                                                                                      | LSTM Official (H=3)            | exact                            | `Fast` (Padé)         | 24 000 + 4 096 | last 4 096                   | `2.59e-3` (activation term `2.6e-3` dominates)                                                   |
| `test_decomposition_boss_lstm_1x16`                                                                                                            | BossLSTM-1×16                  | exact                            | `Fast` (Padé)         | 24 000 + 4 096 | last 4 096                   | `5.06e-2` (activation term `4.81e-2` dominates)                                                  |
| `test_decomposition_boss_lstm_2x8`                                                                                                             | BossLSTM-2×8                   | exact                            | `Fast` (Padé)         | 24 000 + 4 096 | last 4 096                   | `1.73e-3` (activation term `1.74e-3` dominates)                                                  |
| goldens "vs NAMCore" (dashboard)                                                                                                               | BossLSTM-1×16 / 2×8 / Official | C++ NAMCore f32                  | `Standard`            | golden spec    | golden                       | `8.51e-12` ($110.7\text{ dB}$) / `1.00e-11` ($110.0\text{ dB}$) / `7.86e-13` ($121.0\text{ dB}$) |
| dashboard "vs Ideal (f64)"                                                                                                                     | BossLSTM-1×16                  | exact f64                        | `Standard`            | 24 000         | `// Measured` row            | `9.08e-13` ($110.4\text{ dB}$)                                                                   |

**Why $\approx 110\text{ dB}$ (NAMCore) and $\approx -13\text{ dB}$ (f64) coexist:** they are measurements of *different oracle pairs*, not a single contradictory number.

- **NAMCore parity ($\approx 110\text{ dB}$).** Production `f32` in `Standard` mode is compared to the C++ NAMCore render, which also uses exact-grade activations (`std::tanh`/`std::exp`). Both engines share the same exact activation curves, leaving only `f32` rounding and accumulation residue — the parity contract is satisfied by construction.
- **vs f64 ideal, `Standard` activations ($\approx 110\text{ dB}$, dashboard "vs Ideal (f64)").** With exact-grade activations on both sides the same rounding floor is exposed; this is the number the fidelity table reports.
- **vs f64 ideal, `Fast` activations ($\approx -13\text{ to } -28\text{ dB}$, decomposition).** When production is forced to `Fast`, the Padé $\tanh/\sigma$ approximation is compared against exact transcendentals; its isolated cost is `2.6e-3` (H=3), `1.7e-3` (2×8), and `5.06e-2` (1×16) in ESR, entirely dominated by the `activation` term. This is the isolated cost of the `Fast` approximation — **not** a transient (the paired-prewarm verdict is `REFUTED`) and **not** a NAMCore parity regression. The audibility consequence is quantified in §6.1 below.

#### 6.1 — Measured Audibility Cost of `Fast` (Padé) in LSTM

`test_s4_lstm_pade_activation_cost` ([`tests/parity/reference_oracle_f64.rs`](https://github.com/fabiohl/NeuralAmpModeler-rs/blob/main/tests/parity/reference_oracle_f64.rs)) quantifies the isolated cost of forcing `ActivationPrecision::Fast` in recurrent models under the **canonical paired-prewarm protocol** (`24 000 + 256` @ 48 kHz) against the `f64` ideal oracle (exact activations, `f64` weights, Neumaier accumulation). Two stimuli are measured: `stress_v2` (the multi-segment guitar program: single note, power chord, palm mutes, harmonics, chord decay) and an analytic swept sine. **No external musical/real DI fixture exists in `tests/fixtures/`**, so `stress_v2` supplies the musical material; the swept sine is the analytic reference shared with the other paired-prewarm tests. ESR/SNR are measured on the trailing 256 samples; MR-STFT on the trailing 4 096-sample steady-state window. `Color`/`Verdict` mirror the dashboard legend (`esr_color_class` / `esr_verdict_short` in [`src/testing/qa/render/palette.rs`](../src/testing/qa/render/palette.rs)).

```text
// Measured: `cargo test --locked --features testing --test parity test_s4_lstm_pade_activation_cost`
```

| Model               | Signal     | Production activation | ESR         | SNR (dB) | MR-STFT    | Color  | Verdict            |
|:------------------- |:---------- |:--------------------- |:-----------:|:--------:|:----------:|:------:|:------------------ |
| BossLSTM-1×16       | stress_v2  | `Fast` (Padé)         | `2.969e-2`  | `15.3`   | `5.059e-1` | yellow | **AUDIBLE DIRECT** |
| BossLSTM-1×16       | stress_v2  | `Standard` (exact)    | `5.532e-12` | `112.6`  | `1.964e-4` | green  | IDENTICAL          |
| BossLSTM-1×16       | swept_sine | `Fast` (Padé)         | `2.544e-3`  | `25.9`   | `3.852e-1` | yellow | A/B SCIENTIFIC     |
| BossLSTM-1×16       | swept_sine | `Standard` (exact)    | `9.108e-13` | `120.4`  | `8.210e-5` | green  | IDENTICAL          |
| BossLSTM-2×8        | stress_v2  | `Fast` (Padé)         | `9.221e-4`  | `30.4`   | `5.667e-2` | yellow | A/B SCIENTIFIC     |
| BossLSTM-2×8        | stress_v2  | `Standard` (exact)    | `1.860e-12` | `117.3`  | `6.533e-5` | green  | IDENTICAL          |
| BossLSTM-2×8        | swept_sine | `Fast` (Padé)         | `4.860e-4`  | `33.1`   | `5.614e-2` | yellow | A/B SCIENTIFIC     |
| BossLSTM-2×8        | swept_sine | `Standard` (exact)    | `5.775e-13` | `122.4`  | `3.353e-5` | green  | IDENTICAL          |
| LSTM-Official (H=3) | stress_v2  | `Fast` (Padé)         | `1.504e-3`  | `28.2`   | `4.268e-2` | yellow | A/B SCIENTIFIC     |
| LSTM-Official (H=3) | stress_v2  | `Standard` (exact)    | `1.074e-12` | `119.7`  | `4.947e-5` | green  | IDENTICAL          |
| LSTM-Official (H=3) | swept_sine | `Fast` (Padé)         | `3.406e-3`  | `24.7`   | `1.362e-1` | yellow | A/B SCIENTIFIC     |
| LSTM-Official (H=3) | swept_sine | `Standard` (exact)    | `2.710e-12` | `115.7`  | `7.310e-5` | green  | IDENTICAL          |

**Reading.**

- **`Standard` (exact-grade) is indistinguishable from the f64 ideal.** Across every model × signal it stays at the f64 agreement floor (`ESR ≤ 5.5e-12`, `SNR ≥ 112.6 dB`), renders `green`/`IDENTICAL`, and its MR-STFT (`3.4e-5 … 2.0e-4`) sits at the per-model implementation baselines (`≈ 1e-5 … 3e-5` in `quality-contract_x86_zen3_laptop.json`). `Standard` is the universal production default, so the LSTM parity contract is already satisfied by the shipped configuration — no kernel or default change is required.
- **`Fast` (Padé) is *not* transparent in recurrent models.** The Padé residual feeds back through $c_t$/$h_t$, so every `Fast` row lands in the `yellow` band (`ESR ≥ 4.9e-4`). The most excitable case (`BossLSTM-1×16` × `stress_v2`) crosses the `1e-2` auditory boundary: `ESR = 2.97e-2`, `SNR = 15.3 dB`, `MR-STFT = 5.06e-1` — roughly **four orders of magnitude** above the LSTM MR-STFT baselines/ceilings (`baseline × 10` policy multiplier). The remaining rows (`2×8`, `Official`) are `A/B SCIENTIFIC`: measurable, subtle, but not transparent.
- **Legend note.** The dashboard `esr_color_class` treats the entire `[1e-5, 1e-1)` interval as `yellow`; the auditory boundary used by `esr_verdict_short` sits one decade lower, at `1e-2`. The empirical mapping above reports both, clarifying that the `A/B SCIENTIFIC` verdict corresponds to the $< 10^{-2}$ auditory threshold rather than the broader color band.

The accept/opt-in policy confirms that `Standard` (exact-grade) remains the production default (*accepted by parity*), satisfying the NAMCore parity contract while keeping `Fast` as an explicit opt-in for feed-forward architectures.

---

## 7. Single-Pass Multi-Metric Fidelity Report

**File:** [`tests/common/validation.rs`](https://github.com/fabiohl/NeuralAmpModeler-rs/blob/main/tests/common/validation.rs) (`report_dsp_fidelity`)

Computes all verification metrics simultaneously in a single pass under an atomic thread lock (`REPORT_LOCK`):

| Metric              | Mathematical Basis                                      | Threshold / Gate Target                                    |
|:------------------- |:------------------------------------------------------- |:---------------------------------------------------------- |
| **MSE**             | $\frac{1}{N} \sum (r_i - t_i)^2$                        | $< \text{mse\_limit}$ (Tiers 1–3 relaxed)                  |
| **MAE**             | $\max \vert r_i - t_i \vert$                            | Informational                                              |
| **SNR**             | $10 \log_{10}(\sum r_i^2 / \sum (r_i - t_i)^2)$         | $\ge \text{min\_snr\_db}$ (Tiers 1–3 relaxed)              |
| **PSNR**            | $10 \log_{10}(\text{peak}_{\text{ref}}^2 / \text{MSE})$ | Informational                                              |
| **Equivalent Bits** | $-0.5 \log_2(\text{MSE} / P_{\text{sig}})$              | Informational                                              |
| **ESR**             | $\sum (r_i - t_i)^2 / \sum r_i^2$                       | $< \text{max\_esr}$ (Primary gate, Tiers 1–3)              |
| **MR-STFT**         | Multi-resolution spectral loss                          | $< \text{mrstft\_max}$ (Hard at 44.1/48k; soft 0.50 above) |
| **LUFS (Ref)**      | ITU-R BS.1770-4 2-pass                                  | $[-50.0, +10.0]\text{ LUFS}$ sanity check                  |
| **dBTP (Ref)**      | ITU-R BS.1770-4 Annex 2                                 | Informational                                              |
| **Anchor SNR**      | SNR vs $3.5\text{ kHz}$ 1-pole low-pass                 | Baseline degradation check                                 |
| **Fidelity Margin** | $\text{SNR} - \text{SNR}_{\text{anchor}}$               | $> 8.0\text{ dB}$ target                                   |

Metrics and auxiliary oracle records (`report_f64_table`, `report_f64_decomp`, `report_activation`, `report_isa`, `report_heap_alloc`) are appended as structured JSONL lines to the path resolved by `append_metric_line()`: thread-local override (`MetricJsonlGuard` / `METRIC_JSONL_PATH`), process environment variable `NAM_METRICS_JSONL`, or default fallback `target/logs/fidelity-metrics.jsonl`.

- **Zero & Sub-Epsilon Invariant:** Metrics that diverge to infinity on bit-identical vectors (SNR, PSNR, Equivalent Bits) check for exact zero (`noise_power == 0.0` or `mse == 0.0`) rather than machine epsilon (`f64::EPSILON`). Sub-epsilon error power ($\sim 10^{-16}$, e.g. 5–6 ULPs drift across samples as seen in `convnet_silu`) produces finite logarithmic metrics ($10 \cdot \log_{10}(P_{\text{sig}} / P_{\text{noise}})$) rather than artifactual `+∞` / `null`. Only bit-identical comparisons produce `SNR = +∞`, `PSNR = +∞`, and `Equivalent Bits = +∞`, where positive-infinite `snr_db` serializes as JSON `null` (`json_snr_db`). In addition, `ESR` and `ESR_dB` check for exact zero, returning `0.0` and `-\infty` respectively if and only if `noise_power == 0.0` (non-finite values in general metric fields serialize as explicit string sentinels `"inf"`, `"-inf"`, or `"nan"` via `json_metric`).

---

## 8. Gate Calibration Governance Policy

All thresholds in [`tests/models/threshold_calibration.rs`](https://github.com/fabiohl/NeuralAmpModeler-rs/blob/main/tests/models/threshold_calibration.rs) and [`tests/common/validation.rs`](https://github.com/fabiohl/NeuralAmpModeler-rs/blob/main/tests/common/validation.rs) adhere to seven strict rules:

1. **Rule 1 — Independent Reference Derivation:** Thresholds must derive from an independently validated reference (NumPy f64 oracle or canonical C++ NAMCore). Self-referential baselines ("it passes current code") are prohibited.
2. **Rule 2 — Anti-Placebo Boundary:** Gates must not exceed the placebo boundary: **$\text{ESR} < 1.0$, $\text{MR-STFT} < 0.50$**. Gates above these limits cannot detect signal divergence.
3. **Rule 3 — Mandatory Measurement Comment:** Every calibrated match arm in `get_calibrated_threshold()` must carry a `// Measured:` comment documenting sample rate, signal length, prewarm condition, measured value, and margin.
4. **Rule 4 — Linked Relaxation:** Loosening any threshold requires linking to an independent measurement justifying the change.
5. **Rule 5 — Error Budget Sanity Check:** Summed modeled error sources must match total measured error within a $10\times$ window ($\sum \Delta\text{ESR}(\text{sources}) \approx \text{ESR}_{\text{total}}$). Two discrepant regimes are explained with uncolored notices — simulated F16C quantization inflating `combined` above the measured total, and receptive-field buffer fill-in transients under cold start (§5.2.4); any other discrepancy raises a yellow `Rule 5 violated` alert.
6. **Rule 6 — Non-Circular Independence:** Reference oracles must execute on separate code paths. Modifying an oracle requires re-verifying independence against production paths.
7. **Rule 7 — Fix Code, Never Scope:** When a tightened gate fails, fix the underlying DSP code or document the physical limitation. Never silently drop failing inputs.

---

## 9. Quick Reference File Map

| Metric / Tool         | Core Implementation                                                                                                 | Verification Tests                                                                                                                                                                                                                                                   |
|:--------------------- |:------------------------------------------------------------------------------------------------------------------- |:-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **ESR (f32)**         | [`src/testing/perceptual/mod.rs`](../src/testing/perceptual/mod.rs)                                                 | [`tests/common/metrics.rs`](https://github.com/fabiohl/NeuralAmpModeler-rs/blob/main/tests/common/metrics.rs)                                                                                                                                                        |
| **ESR (f64)**         | [`src/testing/reference_oracle/mod.rs`](../src/testing/reference_oracle/mod.rs)                                     | [`tests/parity/reference_oracle_f64.rs`](https://github.com/fabiohl/NeuralAmpModeler-rs/blob/main/tests/parity/reference_oracle_f64.rs)                                                                                                                              |
| **MR-STFT**           | [`src/testing/perceptual/esr.rs`](../src/testing/perceptual/esr.rs)                                                 | [`tests/common/validation.rs`](https://github.com/fabiohl/NeuralAmpModeler-rs/blob/main/tests/common/validation.rs), [`tests/parity/parity_primitives.rs`](https://github.com/fabiohl/NeuralAmpModeler-rs/blob/main/tests/parity/parity_primitives.rs)               |
| **ASR**               | [`src/testing/aliasing.rs`](../src/testing/aliasing.rs)                                                             | [`src/testing/aliasing_test.rs`](../src/testing/aliasing_test.rs), [`tests/models/spectral_fidelity.rs`](https://github.com/fabiohl/NeuralAmpModeler-rs/blob/main/tests/models/spectral_fidelity.rs)                                                                 |
| **Farina FR+THD**     | [`src/testing/spectral/farina.rs`](../src/testing/spectral/farina.rs)                                               | [`src/testing/spectral_test.rs`](../src/testing/spectral_test.rs)                                                                                                                                                                                                    |
| **THD+N / IMD**       | [`src/testing/spectral/thd.rs`](../src/testing/spectral/thd.rs)                                                     | [`src/testing/spectral_test.rs`](../src/testing/spectral_test.rs)                                                                                                                                                                                                    |
| **LUFS / LRA / dBTP** | [`src/testing/perceptual/mod.rs`](../src/testing/perceptual/mod.rs)                                                 | [`src/testing/perceptual_test.rs`](../src/testing/perceptual_test.rs), [`tests/models/ebu_lufs_compliance.rs`](https://github.com/fabiohl/NeuralAmpModeler-rs/blob/main/tests/models/ebu_lufs_compliance.rs)                                                         |
| **f64 Oracle**        | [`src/testing/reference_oracle/mod.rs`](../src/testing/reference_oracle/mod.rs)                                     | [`tests/parity/reference_oracle_f64.rs`](https://github.com/fabiohl/NeuralAmpModeler-rs/blob/main/tests/parity/reference_oracle_f64.rs)                                                                                                                              |
| **Fidelity Report**   | [`tests/common/validation.rs`](https://github.com/fabiohl/NeuralAmpModeler-rs/blob/main/tests/common/validation.rs) | [`tests/parity/cpp_parity.rs`](https://github.com/fabiohl/NeuralAmpModeler-rs/blob/main/tests/parity/cpp_parity.rs), [`tests/models/golden_vectors.rs`](https://github.com/fabiohl/NeuralAmpModeler-rs/blob/main/tests/models/golden_vectors.rs)                     |
| **ISA Parity**        | [`src/math/common/dispatch/detect.rs`](../src/math/common/dispatch/detect.rs)                                       | [`tests/parity/isa_parity.rs`](https://github.com/fabiohl/NeuralAmpModeler-rs/blob/main/tests/parity/isa_parity.rs)                                                                                                                                                  |
| **Stress Signals**    | [`src/testing/stress.rs`](../src/testing/stress.rs)                                                                 | [`src/testing/stress_test.rs`](../src/testing/stress_test.rs)                                                                                                                                                                                                        |
| **Observed Drift**    | [`docs/audio_fidelity_map.md §12`](audio_fidelity_map.md#12-fidelity-drift-analysis--contract-bisection)            | [`tests/models/golden_vectors.rs`](https://github.com/fabiohl/NeuralAmpModeler-rs/blob/main/tests/models/golden_vectors.rs), [`tests/parity/reference_oracle_f64.rs`](https://github.com/fabiohl/NeuralAmpModeler-rs/blob/main/tests/parity/reference_oracle_f64.rs) |

Fixture hashes and model version pins are catalogued in [`docs/fixtures.md`](fixtures.md).

---

## References

- **Sato & Smith (DAFx 2025):** *Aliasing-to-Signal Ratio (ASR) for Non-linear Audio Systems*.
- **Yamamoto, Song & Kim (ICASSP 2020):** *Parallel WaveGAN: A fast waveform generation model based on multi-resolution spectrogram discriminator*.
- **Farina (AES Convention 108, 2000):** *Simultaneous measurement of impulse response and distortion with a swept-sine technique*.
- **ITU-R BS.1770-4:** *Algorithms to measure audio programme loudness and true-peak audio level*.
- **EBU Tech 3342:** *Loudness Range (LRA) — An objective measure of loudness dynamics in audio*.
- **AES17:** *AES standard method for digital audio engineering — Measurement of digital audio equipment*.
- **SMPTE RP 120:** *Measurement of Intermodulation Distortion in Audio Equipment*.
- **t3k-mushra (Tone3000):** Empirical MUSHRA listening tests on neural amp models (<https://github.com/tone-3000/t3k-mushra>).
