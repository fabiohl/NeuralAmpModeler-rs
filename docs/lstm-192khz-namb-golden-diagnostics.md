<!--
SPDX-License-Identifier: Apache-2.0
Copyright (c) 2026 Fábio Henrique de Lima Silva (fhl.bsb@gmail.com) All rights reserved.
-->

# LSTM 192 kHz, NAMB v1/v2 and multi-rate golden diagnostics

This report records reproducible measurements and coverage facts for three
areas that are frequently mistaken for each other: long-sequence LSTM parity at
192 kHz, `.namb` v1/v2 format coverage, and the multi-rate golden registry. No
DSP implementation or golden threshold was changed.

## 1. Reproducibility and provenance

Measurement command (run from the repository root):

```sh
cargo test --locked --release --features testing \
  --test parity -- --ignored --nocapture \
  test_lstm_192k_long_drift_and_fragmentation_parity
```

Recorded environment:

| Item                        | Value                                                                                                                                                               |
|:--------------------------- |:------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Engine revision             | `71c52f69c91758856d84c13bf6786b72ad6dba8c`                                                                                                                          |
| Engine package              | `NeuralAmpModeler-rs 5.0.0`                                                                                                                                         |
| Toolchain                   | `rustc 1.100.1 (20ddd0174 2026-11-25)`, `cargo 1.100.1`                                                                                                             |
| NAMCore renderer            | `build/namcore_render/tools/render`                                                                                                                                 |
| Renderer SHA-256            | `506662486ba1c2631efdc6ab041627efe9931ebc3d6136d4a6525f14f0554162`                                                                                                  |
| NAMCore version/provenance  | `0.6.2`; core `c52bc01c510fefeb466b674a6f4441719f690177`, plugin `698c4e2f8ebb20da65229d3ebdcbd54efb4e6561`; `g++ 15.3.0`; flags `-fno-fast-math -ffp-contract=off` |
| `BossLSTM-1x16.nam` SHA-256 | `4918e0525790541caba90a0ffeb8f73c407f8ecbb8da88dd44182d9ca7e08be9`                                                                                                  |
| `BossLSTM-2x8.nam` SHA-256  | `7c1a93c6ad9cfcf8fd3b186f3e72b21c4ad602b0b9c85d03e521fc6b7e375817`                                                                                                  |
| Sample rate                 | `192000 Hz`                                                                                                                                                         |
| Length                      | `960000` frames (`5 s`)                                                                                                                                             |
| Stimuli                     | `v2_stress` (multi-segment guitar program) and `sine_0.35` (`0.35 * sin(0.015 * i)`)                                                                                |
| Prewarm / reset             | `prewarm_on_reset = true`, `reset(192000, 64)` before each run; `prewarm_samples = 24000`                                                                           |
| Block patterns              | `64` vs irregular `[13, 37, 128, 256]` (repeated until end)                                                                                                         |
| Windows                     | Segments `[0..60k]`, `[60k..240k]`, `[240k..480k]`, `[480k..720k]`, `[720k..960k]` plus cumulative `[0..1s..5s]`                                                    |

The probe asserts renderer success and prints the renderer and model hashes above;
the output is not a skip. The test also computes the previously missing direct
`NAMCore` vs `f64` comparison.

## 2. Measured facts: LSTM at 192 kHz (5 s)

### 2.1 Determinism and fragmentation

For both models and both stimuli, `64`-frame rendering and irregular block
rendering (`[13, 37, 128, 256]`) after reset are **bit-identical**
(`reset_invariance=bit_exact`). This holds for `BossLSTM-1x16` and
`BossLSTM-2x8`.

### 2.2 Full-window SNR (dB)

| Model           | Stimulus    | Rust vs NAMCore | Rust vs f64 | NAMCore vs f64 |
|:--------------- |:----------- | ---------------:| -----------:| --------------:|
| `BossLSTM-1x16` | `v2_stress` | 93.11           | 95.90       | 93.54          |
| `BossLSTM-1x16` | `sine_0.35` | 109.75          | 108.18      | 107.29         |
| `BossLSTM-2x8`  | `v2_stress` | 106.43          | 105.81      | 104.15         |
| `BossLSTM-2x8`  | `sine_0.35` | 119.05          | 117.35      | 116.89         |

### 2.3 `BossLSTM-1x16`, `v2_stress`: localized dip

| Window         | Rust vs NAMCore | Rust vs f64 | NAMCore vs f64 |
|:-------------- | ---------------:| -----------:| --------------:|
| `[0..60k]`     | 96.56           | 96.24       | 95.68          |
| `[60k..240k]`  | 97.07           | 96.08       | 95.45          |
| `[240k..480k]` | **88.92**       | 95.87       | **89.26**      |
| `[480k..720k]` | 95.78           | 95.53       | 98.18          |
| `[720k..960k]` | 97.28           | 96.62       | 96.29          |

Cumulative prefixes (`[0..N]`):

| End time | Rust vs NAMCore | Rust vs f64 | NAMCore vs f64 |
|:-------- | ---------------:| -----------:| --------------:|
| 1 s      | 94.65           | 93.83       | 93.20          |
| 2 s      | 99.61           | 98.77       | 98.20          |
| 3 s      | 92.61           | 97.76       | 92.73          |
| 4 s      | 92.59           | 95.68       | 93.13          |
| 5 s      | 93.11           | 95.90       | 93.54          |

### 2.4 Measured interpretation

- **Fact:** In the `[240k..480k]` dip, `Rust vs f64` stays at 95.87 dB while
  `NAMCore vs f64` drops to 89.26 dB and `Rust vs NAMCore` drops to 88.92 dB.
  The disagreement in that window is therefore localized to the NAMCore side
  relative to the `f64` oracle; it is not a Rust-only drift in that window.
- **Fact:** The same model on the smooth `sine_0.35` stimulus has no comparable
  dip: every segment is 109.54–109.84 dB vs NAMCore and 107.22–107.37 dB for
  `NAMCore vs f64`. `BossLSTM-2x8` has a minimum segment of 101.50 dB vs
  NAMCore (`[240k..480k]`) and no window below 98.73 dB for `NAMCore vs f64`.
- **Hypothesis (not proven):** Uncompensated `f32` cell-state accumulation in
  the NAMCore LSTM path contributes to the localized dip; activation/function
  differences amplified by the non-stationary stress signal are an alternative
  contributor. The current data localizes the divergence but does not isolate a
  single cause.
- **Policy retained:** `BossLSTM-1x16` at 192 kHz remains excluded from
  `V2GenScope::Exclude192k` (`44100, 48000, 88200, 96000` only). No threshold or
  DSP change was made. The exclusion remains a documented coverage limit until
  the cause is isolated.

## 3. Measured facts: `.namb` v1 × v2 coverage

Command run:

```sh
cargo test --locked --features testing,pinned,rt-hardening \
  --test models namb
```

Result: **18 passed, 0 failed, 6 ignored** (the 6 ignored are the long
`proptest` parser cases).

| Cell                                        | Covered by tests? | Evidence / limit                                                                                                                                                                                                                                                |
|:------------------------------------------- |:----------------- |:--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| v2 + `Original` + every architecture family | Yes               | `namb_matrix` matrix of 14 fixtures (including `BossLSTM-1x16`, `BossLSTM-2x8`, WaveNet A1/A2, Sequential, SlimmableContainer, ConvNet, Linear): bit-exact weights/config/rate round-trip and audio MSE < `1e-12`.                                              |
| v2 + `GateMajorLstm`                        | Yes               | Synthetic 1/2-layer LSTM topologies `1/2 × {8,12,16,24,40}` plus real `BossLSTM-1x16`, `BossLSTM-2x8`, and synthetic 2→2 multichannel; bit-exact layout and inference MSE gates.                                                                                |
| v2 + `Interleaved4WaveNet`                  | Yes               | Synthetic WaveNet topologies plus Conv1D-head geometry; bit-exact layout and MSE gates.                                                                                                                                                                         |
| v2 negative cells                           | Yes               | Recomputed-CRC rejection for unknown layout, layout/architecture mismatch, A2 geometry under Interleaved-4, missing CRC flag; non-finite weights; truncation; header fields.                                                                                    |
| v1 parser / CRC policy                      | Yes               | v1 files are readable; `crc32 == 0` is rejected as `CrcMissingV1` (CRC covers weights only, so header bytes are not protected); `0x06` is reserved/ignored and optimized layouts are rejected by the encoder.                                                   |
| v1 fallback model                           | Yes (parse only)  | A v1 file without JSON metadata synthesizes the WaveNet Standard fallback (2 layers, CH=16, kernel 3, dilations `1..512`, `head_scale=0.02`).                                                                                                                   |
| v1 real legacy corpus                       | **GAP**           | No real legacy v1 corpus is available in the repository fixtures. The matrix v1 cell uses a 4-weight synthetic file and does not build/infer audio or compare against an oracle. Legacy audio parity and real-world header/version variation remain unverified. |
| v1 ↔ v2 same-model audio equivalence        | **GAP**           | v2 round-trip/parity is thorough, and v1 format rules are unit-tested, but there is no committed v1 fixture for a real model to measure audio equivalence with the same model encoded as v2.                                                                    |

The encoder emits v1 with `flags = 0`, `Original` layout only, and refuses an
empty weight stream or a CRC32 collision with the `0` sentinel. A v1 file with a
JSON metadata gap is still parsed after the weight CRC passes; missing metadata
falls back to the standard WaveNet template.

## 4. Measured facts: multi-rate golden registry

Command run:

```sh
cargo test --locked --features testing,pinned,rt-hardening \
  --lib testing::catalog
```

Result: **13 passed, 0 failed**.

Registry facts (`src/testing/catalog/golden.rs::GOLDEN_GEN_CATALOG`):

| Scope         | Entries | Sample rates                       | Models                                                                                                                                                                      |
|:------------- | -------:|:---------------------------------- |:--------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `AllRates`    | 4       | 44100, 48000, 88200, 96000, 192000 | `BossWN-feather`, `BossWN-nano`, `wavenet_a1_standard`, `EVH-5150-Lite`                                                                                                     |
| `Exclude192k` | 2       | 44100, 48000, 88200, 96000         | `BossLSTM-1x16`, `BossLSTM-2x8`                                                                                                                                             |
| `Sr48kOnly`   | 22      | 48000                              | 18 active V2 entries plus 4 V1-only entries (`wavenet_dyn_free`, `lstm_dyn_test`, `convnet_test`, `wavenet_a2_max`)                                                         |
| `NoV2`        | 11      | none                               | 6 dynamic/FiLM captures (`a2_dynamic_gated_ch8`, `a2_dynamic_blended_ch3`, 4 `wavenet_a2_film_*`), 4 `linear_fft_rf*`, and the `wavenet_a1_secondary_act` rejection fixture |
| **Total**     | **39**  | —                                  | **24 active in V2, 15 V1-only**                                                                                                                                             |

- **Fact:** `AllRates` is the only scope that includes 192 kHz. `Exclude192k`
  covers the two catalog LSTM captures and stops at 96 kHz, matching the
  measured exclusion in §2.
- **Fact:** `NoV2` also includes the rejection fixture with a review date and
  the four Linear FFT captures; these are intentional V1-only cells, not silent
  gaps. Dynamic/FiLM models are covered at 48 kHz by V1 goldens and live C++
  parity, not by V2 multi-rate goldens.
- **GAP:** V2 multi-rate golden coverage for `NoV2` and `Sr48kOnly` models is
  intentionally absent; the report records the scope but does not claim a
  multi-rate oracle for those models. The 192 kHz LSTM cause remains
  unisolated (`§2`), and the v1 real-corpus gap remains (`§3`).

## 5. Follow-up boundaries

| Item                                  | Status                                                                       | Next evidence needed                                                                                            |
|:------------------------------------- |:---------------------------------------------------------------------------- |:--------------------------------------------------------------------------------------------------------------- |
| LSTM 1×16 @ 192 kHz long-sequence dip | Measured and localized to NAMCore vs `f64` in `[240k..480k]`; cause unproven | Isolate accumulation vs activation/signal effects before changing DSP, thresholds, or the `Exclude192k` policy. |
| Real v1 corpus                        | GAP                                                                          | Add a legitimate v1 fixture with provenance, validate audio and error behavior against v2/JSON.                 |
| V2 coverage of `NoV2`/`Sr48kOnly`     | Intentional limit                                                            | Extend only if a reliable independent oracle and fixture distribution exist.                                    |
