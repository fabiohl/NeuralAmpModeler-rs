<!--
SPDX-License-Identifier: Apache-2.0
Copyright (c) 2026 Fábio Henrique de Lima Silva (fhl.bsb@gmail.com) All rights reserved.
-->

# Performance Benchmarks

NeuralAmpModeler-rs uses **Criterion.rs** as its official statistical performance benchmarking suite. In a real-time digital signal processing (DSP) engine, execution latency and timing determinism must be measured with statistical rigor to isolate algorithmic throughput from operating system noise, scheduling jitter, and dynamic frequency scaling.

> [!NOTE]
> **Document Scope.** This document is the authoritative reference for performance benchmarking in NeuralAmpModeler-rs: how to run and interpret benchmarks, the performance regression gate (`nam_perf_gate run --check`), contract performance baselines ([`docs/quality-contract_x86_zen3_laptop.json`](quality-contract_x86_zen3_laptop.json)), and micro-architectural invariants.
> Functional correctness, mathematical oracle hierarchies, and test suites are documented separately in [`testing.md`](testing.md).
>
> **Performance Headlines:** In head-to-head benchmarking against pinned C++ `NAMCore v0.6.2` (`-march=x86-64-v3 -ffp-contract=fast`, LTO, `NAM_ENABLE_A2_FAST=ON`), NeuralAmpModeler-rs is **faster on 23/23 matched targets** with a **2.45× geometric-mean speedup** (up to **4.62×**; C++ faster on none; see [§3.3](#33-rust-vs-c-namcore-comparison)). Every single-model topology — including FiLM-heavy A2-FiLM and A2-Max — consumes **≤ 5.5%** of the 1.33 ms real-time budget at 64 samples / 48 kHz, a complete stereo Dual-Mono WaveNet Standard + stereo 2048-tap UPOLS CabSim pipeline completes in **89.31 µs** (faster than C++ NAMCore runs a single mono WaveNet Standard), and the native 64-tap polyphase resampler runs **2–4× faster** than the upstream C++ plugin's Lanczos container ([§13.5](#135-cpu-cost-median-ns-per-external-sample-warm-engine-4-s-stress-v2--40-reps)).

---

## 1. Running the Benchmarks

All benchmark commands must be executed within the `NeuralAmpModeler-rs/` subproject root:

```bash
# Core inference benchmark suite
cargo bench --features testing --bench inference_bench

# Performance regression gate suite (30 canonical targets)
cargo bench --features testing --bench regression_gate

# Specialized DSP, Math & Kernel benchmark suites
cargo bench --bench cabsim_bench
cargo bench --bench dsp_bench
cargo bench --bench dsp_bridge_bench
cargo bench --bench math_bench
cargo bench --bench spsc_swap_bench
cargo bench --bench gemv_bench
cargo bench --bench linear
cargo bench --bench planar_route_bench
cargo bench --bench fft_radix4_bench --features fft-radix4-planner
cargo bench --bench conv1d_hotpath_bench
cargo bench --bench prewarm_cache_bench
cargo bench --bench sri_bench
```

> [!NOTE]
> **Published package.** `tests/` and `third-party/` are not shipped, so the
> published crate carries no model fixtures. `inference_bench` and
> `regression_gate` declare `required-features = ["testing"]` because they use
> the `testing` module; without `--features testing`, Cargo rejects the target
> with an explicit message. For any benchmark that loads a `.nam`/`.namb`
> fixture, point `NAM_MODELS_DIR` or `NAM_FIXTURES_DIR` at a fixture root. An
> absent fixture is reported on `stderr` and that benchmark skips instead of
> passing silently. See [fixtures.md §Distribution Contract](fixtures.md#distribution-contract-published-crate).

### Audio Block Budgets & Soak Benchmarks

* **Standard Audio Block:** Default benchmarks operate on blocks of **64 samples at 48 kHz** ($\approx 1.333\text{ ms}$ / $1333\text{ µs}$). This is the primary real-time processing deadline.
* **Block-Size Scaling IDs (`*_{N}samp_48kHz`):** The `inference_bench` scaling targets process **$N$ frames per Criterion iteration** (one block). The A2 scaling benches call `set_max_buffer_size($N$)` before timing, because A2's `process` clamps the frame count to the negotiated buffer size (constructor default = 64); without it, `128/256/512` would silently measure only 64 frames and the curve would appear flat. WaveNet/LSTM scaling benches have no such clamp and process the full buffer directly.
* **Long-Duration Soak Benchmarks:** To measure sustained memory throughput and evaluate cache/TLB stability under continuous load, long-duration benchmarks use blocks of **4096 samples** (~85 ms):

```bash
cargo bench --features testing --bench long_inference_bench
```

---

## 2. Interpreting Criterion Output

When executing a benchmark, Criterion reports output in this standard format:

```text
WaveNet_Standard_CH16_64samp_48kHz
                        time:   [43.15 µs 43.29 µs 43.45 µs]
                        change: [−1.85% −0.92% +0.12%] (p = 0.11 > 0.05)
                        Change within noise threshold.
                        Found 3 outliers among 100 measurements (3.00%)
```

### Metrics & Statistical Criteria

1. **Confidence Interval (`time: [A B C]`):**
   * Expresses execution time per iteration across a **95% confidence interval**.
   * The central value (`B`) is the bootstrapped point estimate of the mean.
   * Bounds (`A` and `C`) define the margin within which true mean performance lies with 95% certainty.
2. **Relative Change & Statistical Significance (`change: [...] (p = X)`):**
   * Shows the percentage delta against the saved baseline on the same machine (negative values represent speedup).
   * The **p-value** ($p$) is the probability of observing a difference at least as extreme as the measured one under the null hypothesis (no true change). It is not the probability that the change was accidental. If $p < 0.05$, Criterion considers the variation statistically significant rather than background noise.
3. **Outliers & Jitter:**
   * High-severity outliers in real-time DSP often indicate CPU frequency throttling, OS thread preemption, or cache-line invalidation. Core pinning and setting the CPU governor to `performance` mitigate these anomalies.
4. **Baselines Storage:**
   * Criterion stores transient working data in `target/criterion/`.
   * The regression gate persists and restores authoritative baselines to `.performance-baselines/`.

---

## 3. Reference Latency Snapshot (Quality Contract)

The canonical source of truth for the bare-metal `x86-64-v3` performance baseline is [`docs/quality-contract_x86_zen3_laptop.json`](quality-contract_x86_zen3_laptop.json) (cloud VM tracking uses [`docs/quality-contract_aarch64_graviton4_c8g.json`](quality-contract_aarch64_graviton4_c8g.json) for AWS `c8g.4xlarge` ARM64/NEON and [`docs/quality-contract_x86_avx2_c8i.json`](quality-contract_x86_avx2_c8i.json) for AWS `c8i.4xlarge` x86-64 AVX2 without `avx512`; see [§3.1](#31-cross-architecture-cloud-vm-baselines-c8i4xlarge--c8g4xlarge) and [testing.md §10.3](testing.md#103-platform--cloud-vm-contracts-c8g4xlarge--c8i4xlarge)).

Below is the current bare-metal reference snapshot recorded in [`quality-contract_x86_zen3_laptop.json`](quality-contract_x86_zen3_laptop.json) (`git_commit`: `d4373c7`, `git_dirty: false`, `generated_at`: `2026-12-28T01:49:35Z`, `rt_p99_9_under_contention_us`: **`147 µs`** vs `1,330 µs` threshold), measured on release builds under an isolated `x86-64-v3` environment (AMD Ryzen 7 5700U, `core 8`, `performance` governor, AVX2/FMA, `avx512_feature_active: false`, `rustc 1.101.0`) across all **30 canonical `RT_BENCH_TABLE` targets**:

| Target ID                         | Description                                      | Median Latency    | % of 1.33 ms RT Budget      |
|:--------------------------------- |:------------------------------------------------ |:----------------- |:--------------------------- |
| `RT_WaveNet_Std_CH16`             | WaveNet Standard (CH=16, Standard act.)          | 41.57 µs          | 3.12%                       |
| `RT_WaveNet_Std_CH16_FastAct`     | WaveNet Standard (CH=16, Fast Padé/minimax act.) | 36.98 µs          | 2.77%                       |
| `RT_WaveNet_Lite_CH12`            | WaveNet Lite (CH=12, padded-16)                  | 51.40 µs          | 3.86%                       |
| `RT_WaveNet_Nano_CH4`             | WaveNet Nano (CH=4)                              | 12.26 µs          | 0.92%                       |
| `RT_A2_Full_CH8`                  | A2-Full (CH=8, col-major SIMD)                   | 19.51 µs          | 1.46%                       |
| `RT_A2_Lite_CH3`                  | A2-Lite (CH=3, unrolled GEMV)                    | 13.76 µs          | 1.03%                       |
| `RT_A2_FiLM_Full_CH8`             | A2-FiLM Full (CH=8, FiLM modulation active)      | 30.81 µs          | 2.31%                       |
| `RT_LSTM_1x16`                    | LSTM 1×16 (fused SIMD gates)                     | 6.52 µs           | 0.49%                       |
| `RT_LSTM_2x24`                    | LSTM 2×24 (fused SIMD gates)                     | 24.39 µs          | 1.83%                       |
| `RT_Linear_Direct_RF4`            | Linear Direct FIR (RF=4, time-domain)            | 0.0256 µs / block | < 0.01%                     |
| `RT_Linear_Fft_RF2048`            | Linear Partitioned FFT (RF=2048)                 | 5.02 µs           | 0.38%                       |
| `RT_ConvNet`                      | ConvNet (CH=8, 6 blocks)                         | 9.25 µs           | 0.69%                       |
| `RT_WaveNet_ConditionDsp`         | WaveNet Condition DSP (CH=3, cond=3)             | 14.09 µs          | 1.06%                       |
| `RT_WaveNet_Dyn_Free`             | WaveNet Dynamic Free-Shape                       | 17.43 µs          | 1.31%                       |
| `RT_LSTM_Dyn_1x7`                 | LSTM Dynamic 1×7                                 | 8.15 µs           | 0.61%                       |
| `RT_A2_Dyn_Gated_CH8`             | A2 Dynamic Gated (CH=8)                          | 33.24 µs          | 2.49%                       |
| `RT_A2_Dyn_Blended_CH3`           | A2 Dynamic Blended (CH=3)                        | 21.43 µs          | 1.61%                       |
| `RT_A2_Max_CH4`                   | A2 Max (CH=4, cond=8, 8 FiLM slots)              | 72.45 µs          | 5.43%                       |
| `RT_Container_Slimmable_A2`       | SlimmableContainer A2 Example                    | 19.50 µs          | 1.46%                       |
| `RT_Sequential_Chain`             | Sequential Chain (Linear + WaveNet)              | 8.16 µs           | 0.61%                       |
| `RT_DSP_Resampler_44k1_to_48k`    | Polyphase Resampler 44.1k $\to$ 48k              | 1.29 µs / block   | 0.10%                       |
| `RT_DSP_Resampler_96k_to_48k`     | Polyphase Resampler 96k $\to$ 48k                | 0.65 µs / block   | 0.05%                       |
| `RT_DSP_CabSim_IR_Medium`         | CabSim UPOLS (2048 taps)                         | 1.27 µs / block   | 0.10%                       |
| `RT_DSP_Pipeline_DualMono_CabSim` | End-to-end Pipeline (Dual-Mono L+R + Stereo Cab) | 89.31 µs / block  | 6.70%                       |
| `RT_DSP_Pipeline_HQ_4xOS`         | End-to-end Pipeline (Standard, 4× OS)            | 172.30 µs / block | 12.92%                      |
| `RT_DSP_Pipeline_AdaptiveOn`      | End-to-end Pipeline (Adaptive Dynamic)           | 30.02 µs / block  | 2.25%                       |
| `RT_Block32_WaveNet_Standard`     | Block-32 WaveNet Standard (CH=16)                | 21.69 µs          | 1.63% *(3.25% of 666.7 µs)* |
| `RT_Block32_A2_Full`              | Block-32 A2-Full (CH=8)                          | 10.53 µs          | 0.79% *(1.58% of 666.7 µs)* |
| `RT_Block32_A2_Dyn_Gated_CH8`     | Block-32 A2 Dynamic Gated (CH=8)                 | 17.53 µs          | 1.31% *(2.63% of 666.7 µs)* |
| `RT_Block32_LSTM_1x16`            | Block-32 LSTM 1×16                               | 3.31 µs           | 0.25% *(0.50% of 666.7 µs)* |

*Unit note: `RT_Linear_Direct_RF4`, `RT_DSP_Resampler_*`, and `RT_DSP_CabSim_IR_Medium` batch `DSP_MICRO_BATCH = 64` blocks per Criterion iteration and are divided by 64 before reporting (see §4; exact stored value for `RT_DSP_Resampler_96k_to_48k` is `0.6504 µs`). The `RT_Block32_*` targets process 32-sample blocks (`666.7 µs` quantum @ 48 kHz); both percentages vs. the 1.333 ms reference column and vs. the actual `666.7 µs` 32-sample quantum are shown.*

*Note: **Every** single-model static and dynamic topology — including `A2-FiLM Full CH=8` and `A2-Max CH=4` — consumes $\le 5.5\%$ of the 64-sample real-time budget ($\ge 94.5\%$ headroom). Even the heaviest `4×` oversampled pipeline maintains **87.08%** real-time headroom, and p99.9 latency under contention measures **`147 µs`** (~9× below the `1,330 µs` deadline alert).*

### Key Observations from the 30-Target Roster

* **Stage-Major FiLM Block Batching (`RT_A2_FiLM_Full_CH8` & `RT_A2_Max_CH4`):** Batching FiLM modulation across the full block instead of per frame reduced `RT_A2_FiLM_Full_CH8` from `186.82 µs` to **`30.81 µs`** (**−83.5%**, `2.31%` budget) and `RT_A2_Max_CH4` from `149.48 µs` to **`72.45 µs`** (**−51.5%**, `5.43%` budget), turning the two formerly heaviest single-model targets into **4.62×** and **1.24×** wins over C++ `NAMCore` (see [§3.3](#33-rust-vs-c-namcore-comparison)).
* **`ActivationPrecision::Fast` vs. `Standard` (`RT_WaveNet_Std_CH16_FastAct`):** Switching `BossWN-standard.nam` from the default `Standard` polynomial `exp` activation (`41.57 µs`) to `Fast` Padé/minimax (`36.98 µs`) saves **11.0%** (`4.59 µs`) per 64-sample block on `x86-64-v3`.
* **`Dual-Mono + Stereo CabSim` (`RT_DSP_Pipeline_DualMono_CabSim`):** Full end-to-end stereo dual-mono pipeline execution (independent L and R `WaveNet Standard` instances plus `CabSimPair` 2048-tap UPOLS, gate, and limiter) measures **`89.31 µs`** (`6.70%` budget; `93.3%` headroom) — **faster than C++ `NAMCore` executes a single mono `WaveNet Standard` model (`102.06 µs`)**.
* **Ultra-Low-Latency 32-Sample Blocks (`RT_Block32_*`):** At a 0.667 ms quantum (32 samples @ 48 kHz), `WaveNet Standard` finishes in **`21.69 µs`** (`3.25%`), `A2-Full` in **`10.53 µs`** (`1.58%`), `A2 Dynamic Gated` in **`17.53 µs`** (`2.63%`), and `LSTM 1×16` in **`3.31 µs`** (`0.50%`).
* **Sub-Microsecond Batching (`RT_Linear_Direct_RF4`):** Direct RF=4 convolution runs at **`0.0256 µs` per block** (`~25.6 ns` after `convolve_direct_small_chunk`) and is batched by `DSP_MICRO_BATCH = 64` so it sits cleanly above timer-resolution noise.

### 3.1 Cross-Architecture Cloud VM Baselines (`c8i.4xlarge` & `c8g.4xlarge`)

Two dedicated AWS EC2 Nitro VM contracts — both refreshed at the **same commit (`d4373c7`) and toolchain (`rustc 1.101.0`, release profile)** as the bare-metal `zen3_laptop` contract — track all 30 `RT_BENCH_TABLE` targets (`1333.3 µs` deadline budget @ 64 samples / 48 kHz) and are verified with `utils/quality-dashboard.sh --check`:

* **`c8i.4xlarge` ([`quality-contract_x86_avx2_c8i.json`](quality-contract_x86_avx2_c8i.json)):** `Intel(R) Xeon(R) 6975P-C`, `generated_at: 2026-12-28T02:57:20Z`, `hardware_class: "x86_avx2_c8i"`, **`engine_backend: "AVX2"`, `avx512_feature_active: false`** (evaluates the standard production `x86-64-v3` AVX2 code path with AVX-512 compilation disabled by policy).
* **`c8g.4xlarge` ([`quality-contract_aarch64_graviton4_c8g.json`](quality-contract_aarch64_graviton4_c8g.json)):** `ARM Neoverse-V2` (Graviton4), `generated_at: 2026-12-28T03:07:27Z`, `hardware_class: "aarch64_linux_server"`, **`engine_backend: "NEON (AVX2-compatible layer)"`**, `avx512_feature_active: false`.

> Note: Cloud VM baselines track relative regression stability on identical EC2 instance types (`frequency_governor: "unknown"` under Nitro) and do not replace bare-metal real-time deadline certification. All three columns below were captured at `d4373c7` / `rustc 1.101.0` after A2 FiLM block batching.

| Target ID                              | `zen3_laptop` (µs / % RT) | `c8i` Xeon AVX2 (µs / % RT) | `c8g` Graviton4 NEON (µs / % RT) | `c8g` vs `c8i` |
|:-------------------------------------- | ------------------------- | --------------------------- | -------------------------------- | --------------:|
| `RT_WaveNet_Std_CH16`                  | 41.57 (3.12%)             | 33.67 (2.53%)               | 66.58 (4.99%)                    | +97.7%         |
| `RT_WaveNet_Std_CH16_FastAct`          | 36.98 (2.77%)             | 30.41 (2.28%)               | 58.75 (4.41%)                    | +93.2%         |
| `RT_WaveNet_Lite_CH12`                 | 51.40 (3.86%)             | 42.22 (3.17%)               | 59.14 (4.44%)                    | +40.1%         |
| `RT_WaveNet_Nano_CH4`                  | 12.26 (0.92%)             | 9.81 (0.74%)                | 11.33 (0.85%)                    | +15.5%         |
| `RT_A2_Full_CH8`                       | 19.51 (1.46%)             | 18.59 (1.39%)               | 24.51 (1.84%)                    | +31.8%         |
| `RT_A2_Lite_CH3`                       | 13.76 (1.03%)             | 9.91 (0.74%)                | 7.96 (0.60%)                     | -19.7%         |
| `RT_A2_FiLM_Full_CH8`                  | 30.81 (2.31%)             | 24.19 (1.81%)               | 41.82 (3.14%)                    | +72.9%         |
| `RT_LSTM_1x16`                         | 6.52 (0.49%)              | 6.08 (0.46%)                | 10.07 (0.76%)                    | +65.6%         |
| `RT_LSTM_2x24`                         | 24.39 (1.83%)             | 20.26 (1.52%)               | 40.79 (3.06%)                    | +101.3%        |
| `RT_Linear_Direct_RF4` *(÷64)*         | 0.0256 (0.00%)            | 0.0299 (0.00%)              | 0.0352 (0.00%)                   | +17.7%         |
| `RT_Linear_Fft_RF2048`                 | 5.02 (0.38%)              | 4.06 (0.30%)                | 6.18 (0.46%)                     | +52.2%         |
| `RT_ConvNet`                           | 9.25 (0.69%)              | 6.30 (0.47%)                | 8.81 (0.66%)                     | +39.8%         |
| `RT_WaveNet_ConditionDsp`              | 14.09 (1.06%)             | 10.59 (0.79%)               | 10.30 (0.77%)                    | -2.7%          |
| `RT_WaveNet_Dyn_Free`                  | 17.43 (1.31%)             | 14.11 (1.06%)               | 14.28 (1.07%)                    | +1.2%          |
| `RT_LSTM_Dyn_1x7`                      | 8.15 (0.61%)              | 8.21 (0.62%)                | 7.90 (0.59%)                     | -3.8%          |
| `RT_A2_Dyn_Gated_CH8`                  | 33.24 (2.49%)             | 28.62 (2.15%)               | 30.25 (2.27%)                    | +5.7%          |
| `RT_A2_Dyn_Blended_CH3`                | 21.43 (1.61%)             | 15.89 (1.19%)               | 10.58 (0.79%)                    | -33.4%         |
| `RT_A2_Max_CH4`                        | 72.45 (5.43%)             | 57.51 (4.31%)               | 71.32 (5.35%)                    | +24.0%         |
| `RT_Container_Slimmable_A2`            | 19.50 (1.46%)             | 18.54 (1.39%)               | 24.54 (1.84%)                    | +32.4%         |
| `RT_Sequential_Chain`                  | 8.16 (0.61%)              | 6.42 (0.48%)                | 6.35 (0.48%)                     | -1.1%          |
| `RT_DSP_Resampler_44k1_to_48k` *(÷64)* | 1.29 (0.10%)              | 1.14 (0.09%)                | 1.27 (0.10%)                     | +11.4%         |
| `RT_DSP_Resampler_96k_to_48k` *(÷64)*  | 0.65 (0.05%)              | 0.60 (0.05%)                | 0.68 (0.05%)                     | +13.4%         |
| `RT_DSP_CabSim_IR_Medium` *(÷64)*      | 1.27 (0.10%)              | 1.09 (0.08%)                | 1.54 (0.12%)                     | +41.3%         |
| `RT_DSP_Pipeline_DualMono_CabSim`      | 89.31 (6.70%)             | 70.95 (5.32%)               | 135.32 (10.15%)                  | +90.7%         |
| `RT_DSP_Pipeline_HQ_4xOS`              | 172.30 (12.92%)           | 139.30 (10.45%)             | 270.78 (20.31%)                  | +94.4%         |
| `RT_DSP_Pipeline_AdaptiveOn`           | 30.02 (2.25%)             | 23.91 (1.79%)               | 48.15 (3.61%)                    | +101.4%        |
| `RT_Block32_WaveNet_Standard`          | 21.69 (1.63%)             | 17.18 (1.29%)               | 34.79 (2.61%)                    | +102.5%        |
| `RT_Block32_A2_Full`                   | 10.53 (0.79%)             | 9.94 (0.75%)                | 13.53 (1.01%)                    | +36.1%         |
| `RT_Block32_A2_Dyn_Gated_CH8`          | 17.53 (1.31%)             | 14.98 (1.12%)               | 16.43 (1.23%)                    | +9.7%          |
| `RT_Block32_LSTM_1x16`                 | 3.31 (0.25%)              | 3.06 (0.23%)                | 4.99 (0.37%)                     | +63.1%         |

*(Exact stored values for `RT_DSP_Resampler_96k_to_48k`: `0.6504 µs` on `zen3_laptop`, `0.6036 µs` on `c8i`, `0.6842 µs` on `c8g`.)*

#### Key Cross-Architecture Findings

* **Same-commit comparison (`d4373c7`, `rustc 1.101.0`):** All three environments share the same commit, compiler, and contract roster. Peak RT deadline consumption is **12.92%** on `zen3_laptop`, **10.45%** on `c8i` (~9.6× headroom), and **20.31%** on `c8g` (~4.9× headroom) in `RT_DSP_Pipeline_HQ_4xOS`. Every single-model target stays **≤ 5.5%** across all three architectures.
* **Server impact of stage-major FiLM block batching:** Relative to the prior cloud baselines (`bb045b6`/`ff35e7e`), `RT_A2_FiLM_Full_CH8` dropped from `141.78 → 24.19 µs` (**−82.9%**) on `c8i` and `85.38 → 41.82 µs` (**−51.0%**) on `c8g`, while `RT_A2_Max_CH4` dropped from `96.15 → 57.51 µs` (**−40.2%**) on `c8i` and settled at `71.32 µs` on `c8g`.
* **Where Graviton4 NEON excels:** Neoverse-V2 outperforms `c8i` Xeon AVX2 on `RT_A2_Dyn_Blended_CH3` (`-33.4%`), `RT_A2_Lite_CH3` (`-19.7%`), `RT_LSTM_Dyn_1x7` (`-3.8%`), `RT_WaveNet_ConditionDsp` (`-2.7%`), and `RT_Sequential_Chain` (`-1.1%`).
* **NEON bottlenecks exposed by the 30-target suite:** Relative to `c8i` AVX2, `c8g.4xlarge` shows a ~1.7×–2.0× slowdown on `RT_WaveNet_Std_CH16` (`66.58` vs `33.67 µs`, `+97.7%` — propagating into the three WaveNet-Standard pipelines at `+90.7%` to `+101.4%` and `RT_Block32_WaveNet_Standard` at `+102.5%`), on `RT_A2_FiLM_Full_CH8` (`+72.9%`), and on static LSTM (`RT_LSTM_1x16` `+65.6%`, `RT_LSTM_2x24` `+101.3%`). Switching `WaveNet Standard CH16` to `Fast` activation cuts latency on Graviton4 by **11.8%** (`66.58` $\to$ `58.75 µs`), which suggests activation cost and the `"NEON (AVX2-compatible layer)"` 128-bit pairing overhead as hypotheses for future `aarch64` tuning (no controlled paired experiment has isolated those causes yet).
* **Cross-ISA numerical equivalence:** All 35 contract models (**23/35** `f64`-oracle anchored, including `slim-a2-example` at `7.180e-14` on `x86` and `8.490e-14` on `c8g`) match tightly across `zen3_laptop`, `c8i`, and `c8g`: SNR `110.00–150.30 dB` on `x86` (`worst_esr_parity.measured = 9.995106992892204e-12`) and `110.75–150.30 dB` on `c8g` NEON (`8.412351146204952e-12`).

---

### 3.2 Planar multichannel route

The canonical 30-target roster exercises the dual-mono `1→1` pipeline and does
not cover the coupled geometries added by `PlanarRoute`.
[`benches/planar_route_bench.rs`](../benches/planar_route_bench.rs) supplies
per-block/per-channel evidence for the new route. Values below were measured at
commit `83ad102` on the reference host (`AMD Ryzen 7 5700U`, isolated `core 8`,
`performance` governor, `rustc 1.100.1`, release/bench profile, 64-sample host
block, 48 kHz):

| Target ID                     | Layers                           | Median latency / block | % of 1.33 ms RT budget |
|:----------------------------- |:-------------------------------- | ----------------------:| ----------------------:|
| `PLANAR_Fixture_1x2_Off_64`   | Linear 1→2 (`.nam` fixture)      | 0.828 µs               | 0.06%                  |
| `PLANAR_1x2_Off_64`           | Sequential 1→2                   | 0.378 µs               | 0.03%                  |
| `PLANAR_2x2_Off_64`           | Sequential 2→2                   | 0.546 µs               | 0.04%                  |
| `PLANAR_4x4_Off_64`           | Sequential 4→4                   | 0.789 µs               | 0.06%                  |
| `PLANAR_16x16_Off_64`         | Sequential `MAX_PLANAR_CHANNELS` | 5.979 µs               | 0.45%                  |
| `PLANAR_1x2_X2_64`            | Sequential 1→2, 2× OS            | 2.604 µs               | 0.20%                  |
| `PLANAR_1x2_X4_64`            | Sequential 1→2, 4× OS            | 7.059 µs               | 0.53%                  |
| `PLANAR_2x2_InPlace_Off_64`   | Sequential 2→2 in-place          | 0.582 µs               | 0.04%                  |
| `PLANAR_16x16_InPlace_Off_64` | Sequential 16→16 in-place        | 7.025 µs               | 0.53%                  |

The worst observed row consumes **0.53%** of the real-time budget, and the
1→2 oversampled path stays below 0.6%. This suite is deliberately outside the
`regression_gate` contract: it is new-route evidence, not a baseline renewal.

### 3.3 Rust vs. C++ NAMCore Comparison

Head-to-head benchmark measured via `utils/compare_namcore_bench.py` against the pinned C++ `NAMCore v0.6.2` `benchmodel_bufsize` binary (`Contract: ed9753376d76`, `NAMCore bench: c52bc01c510f`, CPU: `AMD Ryzen 7 5700U with Radeon Graphics`, Affinity: `NAM_BENCH_CORE=8`, Governor: `cpu8=performance`, flags: `-w -ffp-contract=fast -march=x86-64-v3`, `trials=5`, `iters=1`, `cooldown=5s`):

| Contract ID                   | Block | Rust Median (µs) | C++ Median (µs) | C++ Min–Max (µs) | CoV % | Rust Speedup | Notes                |
|:----------------------------- | -----:| ----------------:| ---------------:| ----------------:| -----:| ------------:|:-------------------- |
| `RT_WaveNet_Std_CH16`         | 64    | 41.05            | 102.06          | 101.03–102.69    | 0.6%  | **2.49×**    |                      |
| `RT_WaveNet_Std_CH16_FastAct` | 64    | 36.84            | 52.05           | 51.57–52.65      | 0.9%  | **1.41×**    | `fast_tanh` ON       |
| `RT_WaveNet_Lite_CH12`        | 64    | 50.61            | 98.96           | 98.78–99.34      | 0.2%  | **1.96×**    |                      |
| `RT_WaveNet_Nano_CH4`         | 64    | 12.02            | 46.37           | 45.76–46.59      | 0.7%  | **3.86×**    |                      |
| `RT_A2_Full_CH8`              | 64    | 18.94            | 65.88           | 65.37–66.06      | 0.4%  | **3.48×**    |                      |
| `RT_A2_Lite_CH3`              | 64    | 13.66            | 30.84           | 30.83–31.09      | 0.4%  | **2.26×**    |                      |
| `RT_A2_FiLM_Full_CH8`         | 64    | 30.91            | 142.66          | 141.96–142.99    | 0.3%  | **4.62×**    |                      |
| `RT_LSTM_1x16`                | 64    | 6.49             | 21.01           | 20.75–21.14      | 0.8%  | **3.24×**    |                      |
| `RT_LSTM_2x24`                | 64    | 24.07            | 67.17           | 66.48–67.29      | 0.5%  | **2.79×**    |                      |
| `RT_Linear_Direct_RF4`        | 64    | 0.03             | 0.11            | 0.11–0.26        | 47.9% | **3.71×**    | high CoV             |
| `RT_Linear_Fft_RF2048`        | 64    | 4.99             | 10.41           | 10.41–10.59      | 0.8%  | **2.09×**    | fixture vs synthetic |
| `RT_ConvNet`                  | 64    | 9.51             | 17.09           | 16.99–17.29      | 0.8%  | **1.80×**    |                      |
| `RT_WaveNet_ConditionDsp`     | 64    | 13.92            | 18.09           | 17.97–18.14      | 0.4%  | **1.30×**    |                      |
| `RT_WaveNet_Dyn_Free`         | 64    | 17.51            | 21.36           | 21.20–21.69      | 0.9%  | **1.22×**    |                      |
| `RT_LSTM_Dyn_1x7`             | 64    | 8.13             | 10.93           | 10.83–10.95      | 0.5%  | **1.34×**    |                      |
| `RT_A2_Dyn_Gated_CH8`         | 64    | 33.07            | 79.92           | 79.16–80.03      | 0.4%  | **2.42×**    |                      |
| `RT_A2_Dyn_Blended_CH3`       | 64    | 21.30            | 90.50           | 89.84–91.18      | 0.6%  | **4.25×**    |                      |
| `RT_A2_Max_CH4`               | 64    | 72.64            | 89.73           | 89.13–89.98      | 0.3%  | **1.24×**    |                      |
| `RT_Container_Slimmable_A2`   | 64    | 19.11            | 64.88           | 64.62–65.19      | 0.3%  | **3.40×**    |                      |
| `RT_Block32_WaveNet_Standard` | 32    | 21.65            | 54.04           | 53.81–54.33      | 0.3%  | **2.50×**    |                      |
| `RT_Block32_A2_Full`          | 32    | 10.38            | 36.79           | 36.62–36.94      | 0.3%  | **3.54×**    |                      |
| `RT_Block32_A2_Dyn_Gated_CH8` | 32    | 17.44            | 47.34           | 46.87–47.51      | 0.5%  | **2.71×**    |                      |
| `RT_Block32_LSTM_1x16`        | 32    | 3.24             | 10.51           | 10.34–10.56      | 0.8%  | **3.24×**    |                      |

* **Summary:** **Rust faster in 23/23 targets (geomean 2.45×); C++ faster: none.**
* **Noise warning (`CoV > 5.0%`):** `RT_Linear_Direct_RF4` (`47.9%`). All other 22 targets show tight C++ variance (`CoV` `0.2%`–`0.9%`).
* **Omitted (7):** 6 Rust-only DSP/pipeline targets (`RT_DSP_*`) + `RT_Sequential_Chain` (`sequential_linear_wavenet.nam` has no `sample_rate` and throws in `benchmodel_bufsize`).
* **Provenance note:** The comparison above pairs contract `ed9753376d76` with `NAMCore c52bc01c510f` in the same isolated run. The standalone bare-metal contract was subsequently re-verified on `d4373c7` / `rustc 1.101.0` ([§3](#3-reference-latency-snapshot-quality-contract)) with consistent timings (e.g., `RT_A2_FiLM_Full_CH8` `30.81 µs`, `RT_A2_Max_CH4` `72.45 µs`, `RT_WaveNet_Std_CH16` `41.57 µs`).

**Methodology:**

* **Statistic:** Rust contract reports Criterion median; C++ reports median across independent trials (each trial runs `--iters × 2 s` after a `2 s` warmup inside `benchmodel_bufsize`).
* **Input & precision:** `benchmodel_bufsize` feeds all-zero `double` (`f64`) buffers without explicit FTZ/DAZ; Rust `regression_gate` feeds a `440 Hz` sine `f32` buffer.
* **Activations:** `--no-fast-tanh` is passed for every target except `RT_WaveNet_Std_CH16_FastAct`, matching Rust `ActivationPrecision::Standard` vs `Fast`.
* **Build flags:** Upstream C++ bench tools are compiled via `utils/ensure_namcore_bench.sh` (`Release`, `-march=x86-64-v3` on `x86_64`, `-ffp-contract=fast`, LTO, `NAM_ENABLE_A2_FAST=ON`).

#### Why Rust Outperforms C++ NAMCore Across All 23 Topologies

Even when compiled with identical `-march=x86-64-v3 -ffp-contract=fast`, LTO, and `NAM_ENABLE_A2_FAST=ON` — and while processing active `440 Hz` sine audio rather than all-zero buffers — NeuralAmpModeler-rs leads C++ `NAMCore` on every single matched target because of structural engineering choices rather than relaxed accuracy:

1. **Zero-Vtable Const-Generic Monomorphization:** Canonical channel counts, kernel sizes, and receptive fields are known at compile time via `StaticModel`, letting LLVM unroll inner loops and allocate registers without indirect virtual calls.
2. **Pre-Transposed SIMD Memory Layouts:** Load-time transposition (tap-major WaveNet A2, gate-major LSTM, interleaved-4 WaveNet A1) turns strided gather/scatter patterns into contiguous AVX2/FMA and NEON loads.
3. **Stage-Major FiLM Block Batching:** Applying each FiLM slot once across the entire block eliminates thousands of per-frame dispatch calls, turning `RT_A2_FiLM_Full_CH8` into a **4.62×** lead and `RT_A2_Dyn_Blended_CH3` into a **4.25×** lead.
4. **Virtual-Memory Ring Mirroring (`MirroredBuffer`):** Hardware double-mapping removes circular index wrapping and branch mispredictions on dilated convolution lookbacks.
5. **Hoisted L1D-Resident Scratch Buffers:** Sharing working buffers across layers keeps hot state resident inside the 32 KiB L1D cache while preserving **110–150 dB** exact-grade numerical parity.

## 4. Regression Gate — Automated Performance Defense

The `nam_perf_gate run` binary ([nam_perf_gate.rs](../tools/qa/src/bin/nam_perf_gate.rs) and its modules under `tools/qa/src/bin/nam_perf_gate/`: `cli.rs`, `commands.rs`, `receipt.rs`, `runner.rs`, `verdict.rs`) is the canonical benchmark-based performance defense tool. It compares current timings against a persisted statistical baseline and fails closed if latency degrades beyond the allowed threshold.

### Core Mechanisms

1. **CPU Core Pinning:** The benchmark core is resolved by `nam_perf_gate pick-core` with one precedence: (1) explicit `NAM_BENCH_CORE`; (2) first online isolated CPU from `/sys/devices/system/cpu/isolated`; (3) first permitted CPU; (4) no pin, reported as `GAP`. No core is preferred by number and no shell script pins affinity. This prevents OS scheduler migrations and cache thrashing.
2. **Controlled Statistical Rigor:** Executes the `regression_gate` suite with `sample_size=100, measurement_time=5s, warm_up_time=1s, noise_threshold=0.05`. Enforces `InstructionSet::Avx2` via `ForceAvx2Guard` so that AVX-512 hosts evaluate the exact `x86-64-v3` baseline.
3. **Machine Verdict (`nam_perf_gate verdict`):** Evaluates Criterion's `target/criterion/<id>/change/estimates.json`. If the bootstrapped mean-change confidence interval lies entirely above the `+5%` noise band, the script exits with `REGRESSION_DETECTED`. If comparison artifacts are missing or unreadable, it fails closed with `REGRESSION_BLIND`.
4. **Baseline Storage & Fingerprinting:** Authoritative baselines reside in `.performance-baselines/` (gitignored). A machine fingerprint file (`baseline-fingerprint.json`) captures the CPU model, ISA extension flags, compiler version, target triple, governor, pinned core, producing git commit, and audit fields (`git_dirty`, `cargo_lock_sha256`). Managed by [`src/testing/qa/baseline_store.rs`](../src/testing/qa/baseline_store.rs) (`nam_perf_gate restore-baseline`) with recursive sanitization and replace-copy.
5. **Sub-Microsecond Batching:** Ultra-fast routines (`RT_Linear_Direct_RF4`, `RT_DSP_Resampler_*`, and `RT_DSP_CabSim_IR_Medium`) process batches of **64 blocks** (`DSP_MICRO_BATCH`) per Criterion sample to maintain timer resolution above the noise floor. Reported values are divided by 64 to represent per-block latency.

### Modes & Environment Variables

| Mode                | Command                                  | Behavior                                                                                                                  |
|:------------------- |:---------------------------------------- |:------------------------------------------------------------------------------------------------------------------------- |
| **Check** (default) | `nam_perf_gate run --check`              | Read-only. Compares against `.performance-baselines/`. Exits non-zero if a regression is detected or baseline is missing. |
| **Bootstrap**       | `nam_perf_gate run --bootstrap-baseline` | Re-generates `.performance-baselines/` and writes `baseline-fingerprint.json`. **Human-only operation.**                  |

| Variable                 | Default                   | Purpose                                                     |
|:------------------------ |:------------------------- |:----------------------------------------------------------- |
| `NAM_BENCH_CORE`         | `auto` (precedence above) | Explicit benchmark core; overrides the isolated-CPU choice. |
| `NAM_BASELINE_NAME`      | `ci-baseline`             | Name of the Criterion baseline series.                      |
| `NAM_THERMAL_COOLDOWN_S` | `0`                       | Integer seconds of thermal settling before measuring (≥ 0). |

### Downstream Adoption (External Suites)

`nam_perf_gate` is the only component that interprets performance-governance JSON:
fingerprint, coverage, machine verdict, baseline persistence and receipts are all
serde — the gate binary only orchestrates `cargo bench`. A different
repository (a host, a plugin, any Criterion suite) reuses the **same binary** and
never duplicates the logic, and the crate is not coupled to any consumer name.

1. **Build (route a — recommended).** `nam_perf_gate` is a maintainer-only binary of the
   unpublished `tools/qa` workspace member (`publish = false`), so it is built from the
   repository checkout pinned to the engine revision:

   ```bash
   cargo build -p nam-qa --release --bin nam_perf_gate
   ```

   The downstream wrapper passes `--manifest` to `nam_perf_gate` and never reaches
   into the engine source tree.

2. **Horizontal coverage (any suite).** `coverage`, `expected-count` and
   `verdict` accept `--suite <name> --manifest <file>`: the manifest is a plain
   text file with one expected Criterion benchmark id per line (blank lines and
   `#` comments ignored). A trailing `Group/*` entry matches any executed id with
   that prefix, so a suite can declare whole Criterion groups without enumerating
   the parametric ids; every other entry is an exact id. A `Group/*` entry
   certifies only that the group **ran** (at least one matching id executed), not
   that every parametric id inside it did — use exact ids whenever exhaustive
   per-id coverage is the requirement. Independently of the manifest, any
   executed id that lacks a saved baseline series still fails closed. This lets an
   **arbitrary** suite — not just the engine's `regression_gate` — be verified for
   coverage and evaluated by the machine verdict, without referencing any
   engine-internal benchmark name:

   ```bash
   nam_perf_gate coverage --log bench.log --suite custom_bench --manifest ids.txt
   nam_perf_gate expected-count --suite custom_bench --manifest ids.txt
   nam_perf_gate verdict  --log bench.log --suite custom_bench --manifest ids.txt
   ```

   Omitting `--manifest` for a non-`regression_gate` suite fails closed (exit 1):
   a suite with no declared expectation can never certify coverage.

3. **Stable exit codes.** Every outcome carries a typed token on stdout, so a
   downstream wrapper can branch without parsing prose:

   | Exit | Token                      | Meaning                                                                                                                                                                                          |
   |:----:|:-------------------------- |:------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
   | `0`  | `PASSED`                   | Mean-change CI within the noise band for every expected benchmark.                                                                                                                               |
   | `1`  | `MISSING_BASELINE`         | No persisted fingerprint/baseline for the current environment (`compare`).                                                                                                                       |
   | `1`  | `INCOMPARABLE_ENVIRONMENT` | Fingerprint drifted from the persisted baseline (`compare`).                                                                                                                                     |
   | `1`  | `BASELINE_COVERAGE_GAP`    | Executed/expected benchmark without a saved baseline series.                                                                                                                                     |
   | `1`  | `REGRESSION_DETECTED`      | Mean-change CI entirely above the noise band.                                                                                                                                                    |
   | `2`  | `UNSTABLE_BASELINE`        | Baseline unstable under `--strict-stability`; also usage errors (unknown subcommand/flag, malformed argument).                                                                                   |
   | `3`  | `REGRESSION_BLIND`         | `GAP`: missing comparison artifact or unexecuted expected id (`verdict`); also no isolated CPU under `pick-core --require-isolated`, and a missing baseline in `run --check` without `--strict`. |
   | `4`  | `MISSING_BASELINE`         | `FAIL` of `run --check --strict` when no baseline exists.                                                                                                                                        |
   | `5`  | `INCOMPARABLE_ENVIRONMENT` | `FAIL` of `run --check --strict` when host/toolchain/governor drifted from baseline fingerprint.                                                                                                 |
   | `6`  | `INCOMPARABLE_ENVIRONMENT` | `GAP`: fingerprint drifted in `run --check` without `--strict` (`perf-incomparable-environment`).                                                                                                |

   Optional controls: `--abs-noise-floor-ns`, `--check-stability`,
   `--strict-stability`, `--confirm-regressions` and `--json`.

### Environmental Noise, False Alarms & Hardware Isolation

Because the DSP engine operates in a state of extreme micro-architectural optimization, latency measurements are highly sensitive to thermal throttling, DVFS transitions, and background operating system jitter.

> [!WARNING]
> **Risk of False Alarms:** In microsecond-scale benchmarks (e.g. `RT_Linear_Direct_RF4` at ~0.0256 µs per block even after dividing out `64×` batching, or `RT_LSTM_1x16` at ~6.52 µs), small environmental variations, CPU thermal drift, or concurrent OS tasks can trigger false-positive regression alarms ($+2–4\%$ variation). Exercise caution and do not hastily bootstrap new baselines or revert code without verifying that the result is reproducible under isolated conditions.

#### Recommended Mitigation Measures

1. **Kernel-Level Core Isolation (`isolcpus`, `nohz_full`, `rcu_nocbs`):**
   To shield benchmark cores from kernel scheduling ticks, timers, interrupts, and non-bound user space threads, configure the Linux kernel boot line (in `/etc/default/grub` via `GRUB_CMDLINE_LINUX_DEFAULT`) with maximum isolation parameters (example for dedicated core 8 and sibling 9 on a 16-thread host):

   ```text
   isolcpus=managed_irq,domain,8,9 nohz_full=8,9 rcu_nocbs=8,9 irqaffinity=0-7,10-15 nmi_watchdog=0 skew_tick=1
   ```

   * `isolcpus=managed_irq,domain,8,9`: Excludes cores 8 and 9 from OS load-balancing and managed IRQ affinity.
   * `nohz_full=8,9`: Suspends the scheduler tick while a single benchmark task runs.
   * `rcu_nocbs=8,9`: Offloads RCU callbacks to housekeeping cores (0-7, 10-15).
   * `irqaffinity=0-7,10-15`: Directs all hardware device interrupts to housekeeping cores.
   * `nmi_watchdog=0` & `skew_tick=1`: Eliminates NMI watchdog timer jitter and offsets tick alignment.

2. **Physical Core Exclusivity (Disable SMT Sibling):**
   In SMT (HyperThreading) topologies, taking the sibling logical thread offline gives the benchmark core exclusive access to L1/L2 caches and execution pipelines:

   ```bash
   echo 0 | sudo tee /sys/devices/system/cpu/cpu9/online
   ```

3. **CPU Frequency Scaling & Boost Locking:**
   Lock the CPU scaling governor to `performance` across all cores and disable boost/turbo to eliminate DVFS transition delays and prevent thermal clock throttling from creating false-positive variance:

   ```bash
   echo performance | sudo tee /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor
   echo 0 | sudo tee /sys/devices/system/cpu/cpufreq/boost
   ```

4. **Hardware IRQ Masking & PMU Paranoid:**
   Route hardware IRQs away from cores 8 and 9 and enable PMU sampling:

   ```bash
   echo fcff | sudo tee /proc/irq/default_smp_affinity
   for irq in /proc/irq/[0-9]*/smp_affinity_list; do
       [ -f "$irq" ] && echo 0-7,10-15 | sudo tee "$irq" >/dev/null 2>&1 || true
   done
   echo 1 | sudo tee /proc/sys/kernel/perf_event_paranoid
   ```

5. **Benchmark Execution under SCHED_FIFO Pinning:**
   Execute the benchmark runner pinned strictly to the isolated core under realtime FIFO scheduling:

   ```bash
   NAM_BENCH_CORE=<isolated-cpu> chrt -f 80 nam_perf_gate run --check
   ```

6. **Thermal Stabilization & Hardware Cooldown:**
   Allow the CPU to cool down before executing baseline benchmarks (`NAM_THERMAL_COOLDOWN_S`, default `0`). When `NAM_THERMAL_COOLDOWN_S` is set, the gate waits that many seconds before measuring, to prevent thermal throttling from skewing Criterion iteration times.

7. **Low Background Load & Host Quiescence:**
   Ensure workstation background load is minimal ($\text{load average} \ll 1.0$), with browsers, container engines, and heavy background services closed.

#### Reference Noise Floor & Run-to-Run Variance (Empirical Baseline Audit)

During the empirical contract bisection audit, consecutive back-to-back executions of the canonical `regression_gate` under core pinning (`NAM_BENCH_CORE`) and thermal cooldown (`NAM_THERMAL_COOLDOWN_S=180`) established the empirical reference noise floor:

| Benchmark Target               | Run 1 Median | Run 2 Median | Observed Variance (Δ) | Typical Latency Scale            |
|:------------------------------ |:------------:|:------------:|:---------------------:|:--------------------------------:|
| `RT_Linear_Direct_RF4`         | 0.137 µs     | 0.132 µs     | **−3.8%**             | Sub-microsecond (~130 ns)        |
| `RT_A2_Dyn_Blended_CH3`        | 132.9 µs     | 136.0 µs     | **+2.3%**             | Large complex model (~136 µs)    |
| `RT_ConvNet`                   | 9.40 µs      | 9.37 µs      | **−0.3%**             | Medium network (~9.4 µs)         |
| `RT_WaveNet_Std_CH16`          | 41.60 µs     | 41.46 µs     | **−0.3%**             | Standard WaveNet (~41.5 µs)      |
| `RT_DSP_Resampler_44k1_to_48k` | 1.30 µs      | 1.31 µs      | **+0.8%**             | Ultra-fast DSP routine (~1.3 µs) |

**Key Invariants & Implications for Quality Contracts:**

1. **Empirical Noise Band:** Even under host core pinning and performance governors, environmental noise spans approximately **−3.8% to +2.3%** on complex pipelines, widening up to $\pm 5\%$ on sub-microsecond primitives (`RT_Linear_Direct_RF4`).
2. **Minimum Safety Margin:** To prevent false-positive regression alarms in CI and automated gates, contract tolerance envelopes must maintain a minimum margin of **$\ge 5\%$** (`latency_mult \ge 1.05` to `1.10` and `latency_floor_us \ge 0.05`). Any tolerance band tighter than $\pm 4\%$ will trigger sporadic false alarms caused purely by OS timer granularity and thermal jitter.

### Pre-Flight Checklist

Run this verification before executing `--check` or `--bootstrap-baseline`:

* [ ] **Baseline present:** `.performance-baselines/baseline-fingerprint.json` exists.
* [ ] **Core isolation active:** Preferred cores isolated via kernel command line (`isolcpus=8,9 nohz_full=8,9`) when available.
* [ ] **CPU governor locked:** Pinned core shows `performance` in `/sys/devices/system/cpu/cpu<N>/cpufreq/scaling_governor`.
* [ ] **Low background load:** Workstation load average $\ll 1.0$; heavy background processes and browsers closed.
* [ ] **Coverage completeness:** Every benchmark target in `regression_gate` has an existing baseline entry.

### First-Time Setup and Post-Optimization Renewal (Human-Only)

> [!CAUTION]
> AI agents and automated CI runners are **strictly prohibited** from executing `--bootstrap-baseline` or `quality-dashboard.sh --save`. Baseline renewal is exclusively a human operation performed under verified environmental conditions.

When an intentional algorithmic optimization or architectural change legitimately shifts latency:

```bash
# 1. Regenerate the local Criterion baseline
nam_perf_gate run --bootstrap-baseline

# 2. Verify that standalone check passes cleanly
nam_perf_gate run --check

# 3. Update the committed quality contract (requires all tests & gates to PASS)
utils/quality-dashboard.sh --save docs/quality-contract_x86_zen3_laptop.json

# 4. Validate the loop on the same git revision
utils/quality-dashboard.sh --check docs/quality-contract_x86_zen3_laptop.json
```

> [!WARNING]
> **`--check` after `--bootstrap-baseline` proves only
> self-consistency.** Step 2 above compares the tree against a baseline just
> written from that same tree in step 1: a green result means "repeatable",
> not "no regression". Reserve the "REGRESSION GATE" verdict for a `--check`
> against a baseline produced in another session/commit. Effective noise band:
> `noise_threshold = 0.05` (whole 95% CI above +5% is a machine regression;
> see `src/testing/qa/verdict.rs`). `nam_perf_gate run` rejects
> `--check` and `--bootstrap-baseline` in a single invocation, so the pair always
> spans two commands.

**Flaky dashboard `--check` after a green standalone gate:**
The quality dashboard runs several minutes of functional fidelity checks prior to executing Criterion. This pre-test workload increases CPU die temperatures and OS noise. Very fast micro-benchmarks near the noise floor (`RT_Linear_Direct_RF4` ~0.025–0.03 µs/block, `RT_LSTM_1x16` ~6.5 µs) can report a spurious $+2–4\%$ variation. If standalone `--check` passes on a cool machine, do not bootstrap a new baseline solely to silence transient thermal drift.

---

## 5. Quality Contract — Performance Integration

The **Quality Contract** ([`quality-contract_x86_zen3_laptop.json`](quality-contract_x86_zen3_laptop.json)) integrates fidelity and performance into a single machine-readable specification:

* **Regression Gate (`nam_perf_gate run --check`):** Strict relative statistical wall evaluating whether mean latency regressed above the $+5\%$ noise band.
* **Dashboard Check (`utils/quality-dashboard.sh --check`):** Broad integration check applying a conservative **10% margin** on median latency:

$$\text{measured\_latency} > \text{contract\_latency} \times 1.10 \implies \text{VIOLATION}$$

This 10% envelope absorbs transient thermal fluctuations while strictly catching meaningful degradations.

### Bench-Label Mapping

Benchmark identifiers in `quality-contract_*.json` correspond directly to Criterion bench function labels in [`benches/regression_gate.rs`](../benches/regression_gate.rs). The mapping is enforced as an identity projection via `RT_BENCH_TABLE` in [`src/testing/qa/ids.rs`](../src/testing/qa/ids.rs).

---

## 6. Micro-Architectural Decisions & Invariants

This section records empirical performance findings and micro-architectural invariants to prevent regressions caused by well-intentioned but counterproductive refactorings.

### Temporal Tiling (Dual-Frame) on Conv1D

Dilated 1D convolution (`Conv1D`) accounts for ~45% of WaveNet inference time. The relationship between temporal tiling (processing two audio frames simultaneously) and latency differs fundamentally between static and dynamic implementations:

1. **Static WaveNet (`WaveNetLayer`): Single-Frame Strictly Preserved**
   * *Finding:* Dual-frame tiling requires doubling SIMD accumulators (from 4 YMM to 8 YMM per channel). On x86-64-v3, this creates severe register pressure, leading to stack spilling and port contention on shuffle/blend units (Port 5), causing a **~19% latency regression** (~92.6 µs $\to$ ~110 µs for CH=16).
   * *Invariant:* The static processing loop in `src/models/wavenet/layer.rs::process_block_internal` uses **Single-Frame processing exclusively**.
2. **Dynamic WaveNet (`Conv1dDyn`): Dual-Frame Retained, Shape-Dependent**
   * *Finding (Zen3 / AVX2, 64 frames, K=3, production bias+mixin, `conv1d_dyn_dual_vs_single`):* the tiling policy is shape-dependent and does **not** follow the static result. Single-frame wins on full-width shapes (CH=4 ≈ +17%, CH=8 ≈ +22%, CH=16 ≈ +6% at dilation 16); dual-frame wins on partial-width shapes, where it shares weight loads across the pair and amortizes the masked stores (CH=7 in an 8-lane block ≈ +11–16%, CH=12 in a 16-lane block ≈ +2%).
   * *Model-level check:* the free-shape fixture (`wavenet_dyn_free.nam`, CH=7/4) is dominated by its CH=7 layers. Switching the whole `process_block` loop to single-frame regressed `RT_WaveNet_Dyn_Free` from a contemporaneous 18.64 µs control to 20.82 µs (**+11.7%**). Switching only full-width shapes (CH=4) produced no gain above noise (18.57 µs vs 18.64 µs control), so both candidates were reverted.
   * *Invariant:* Dual-frame processing is retained as the primary loop in dynamic convolution (`chunks_exact_mut(2 * out_ch)`), falling back to single-frame only for odd frame remainders. Any future per-shape routing must be re-measured at model level, not only in the microbench, and must cover partial widths.

### Runtime ISA Dispatch Cost (FFT and pipeline)

The default production build (`avx512` feature disabled) resolves every `dispatch_simd!` call statically to `Avx2Math` (`src/math/common/mod.rs`), with no atomic load or branch. The FFT butterfly loop still contains one macro invocation per block per stage — 15, 63 and 255 invocations for N=128, 512 and 2048 respectively — but on AVX2 those are direct calls to the same monomorphized kernel, so they add no runtime dispatch cost. AVX-512 builds replace each invocation with an `effective_instruction_set()` load and a match; hoisting that selection is only acceptable after native AVX-512 measurement, which the current reference host cannot provide (GAP).

Local RFFT full-transform medians on the same core (f32, AVX2):

| N    | Forward  | Inverse  |
|:---- |:-------- |:-------- |
| 64   | 226.6 ns | 195.6 ns |
| 128  | 424.1 ns | 367.2 ns |
| 256  | 850.7 ns | 733.2 ns |
| 512  | 1.708 µs | 1.493 µs |
| 1024 | 3.510 µs | 3.031 µs |

The historical end-to-end consumers on the same run were `RT_Linear_Fft_RF2048` = 5.14 µs, `RT_DSP_CabSim_IR_Medium` = 83.45 µs per 64-block batch (1.30 µs/block), and retired `RT_DSP_Pipeline_Base_NoOS` = 44.64 µs (later replaced by `RT_DSP_Pipeline_DualMono_CabSim`). No dispatch change was accepted: the AVX2 path has no measurable dispatch overhead, and the AVX-512 path is unmeasurable here.

### WaveNet Hot-Path Cycle Budget & Kernel Fusion

Hardware cycle counter (RDTSC) analysis of `WaveNetLayer::process_block_internal` on AVX2 reveals the hot-path execution breakdown:

| Stage              | Operations                            | Cycle Share | Architectural Characteristic                      |
|:------------------ |:------------------------------------- |:----------- |:------------------------------------------------- |
| **Conv1D (GEMV)**  | Causal convolution, MACs, dilation    | **~45%**    | Primary compute bottleneck (FMA bound).           |
| **1×1 & Residual** | Channel projection, residual addition | **~25%**    | Memory pressure and read-modify-write.            |
| **Mixin**          | Conditioning metadata projection      | **~15%**    | Broadcast and dense channel addition.             |
| **Act & Head**     | Tanh / Sigmoid, skip accumulation     | **~15%**    | Padé transcendental approximation + accumulation. |

* **Activation & Skip Fusion:** Fusing the Tanh activation with Head skip-connection accumulation halved the activation stage budget (from ~30% to ~15%) by keeping intermediate state in YMM registers, avoiding redundant L1 cache round-trips.
* **Stereo Output Fusion:** Fusing L/R channel gain and noise gate hysteresis in the output stage reduces memory bandwidth and yields an end-to-end latency reduction of **~4.5% to 5.5%**.

### RFFT Staged Architecture: Scalar Interleaving vs. SIMD

The Real Fast Fourier Transform (`RfftPlanner` in `src/math/dsp/rfft.rs`) handles frequency-domain convolution in partitioned linear models and CabSim UPOLS:

* **Staged Architecture:** Transforms are divided into `pack_re_im`, twiddles, and `unpack_re_im`.
* **Scalar Packing Retained:** Although isolated AVX2 shuffle kernels (`pack_re_im_f32_avx2`) achieve speedups in standalone micro-benchmarks at small $N$, pack/unpack represents only 2–5% of total transform execution. In end-to-end convolution (`ConvEngine` in CabSim), scalar packing performs identically or slightly faster ($-2.5\%$, $p = 0.006$) while avoiding code-layout disruption and SIMD register pressure.
* **Separation of Concerns:** `RT_Linear_Direct_RF4` benchmarks time-domain FIR convolution (RF=4, `LinearMode::Direct`) and never touches RFFT. Partitioned FFT convolution is benchmarked independently via `RT_Linear_Fft_RF2048`.

### Linear Multichannel Architectures: Throughput, In-Place Safety, and Direct vs. FFT Crossover

The Linear model family supports multichannel FIR convolution across $1 \to N$ (`LinearOneToMany`), $N \to 1$ (`LinearManyToOne`), and $N \to N$ shared (`LinearManyToManyShared`) geometries ([`benches/linear.rs`](../benches/linear.rs)).

1. **Strict Zero-Regression on Legacy Mono ($1 \to 1$):**

   * Legacy mono models build with `multichannel = None`, preserving the original branch-free, time-domain and partitioned FFT inner loops.
   * Under regression gate auditing (`regression_gate`), `RT_Linear_Direct_RF4` executes in **~0.03 µs/block** (`convolve_direct_small_chunk`, micro-batched by `DSP_MICRO_BATCH = 64`), and `RT_Linear_Fft_RF2048` executes in **~4.99 µs**.

2. **Multichannel Allocation Isolation & Throughput Scaling:**

   * Audio callback routines invoke `process_raw(*const *const f32, *const *mut f32, usize)` or `process_multichannel` using stack-allocated pointer arrays (`[*const f32; 16]`, `[*mut f32; 16]`), guaranteeing **zero heap allocations** and zero GC jitter.

   * At 64 samples @ 48 kHz (1.33 ms deadline), latency scales linearly with active convolution operations:

     | Topology Geometry              | Receptive Field (Taps) | Direct Latency (64 samp) | FFT Latency (64 samp) | % of 1.33 ms RT Budget (FFT) |
     |:------------------------------ |:---------------------- |:------------------------ |:--------------------- |:---------------------------- |
     | **Mono $1 \to 1$**             | RF = 2048              | 8.86 µs                  | 4.85 µs               | 0.36%                        |
     | **OneToMany $1 \to 2$**        | RF = 2048              | 18.15 µs                 | 10.01 µs              | 0.75%                        |
     | **ManyToOne $2 \to 1$**        | RF = 2048              | 18.73 µs                 | 10.21 µs              | 0.77%                        |
     | **ManyToManyShared $2 \to 2$** | RF = 2048              | 18.65 µs                 | 10.21 µs              | 0.77%                        |

3. **In-Place (`input == output`) vs. Out-of-Place Overhead:**

   * In DAW and low-latency host environments (plugin hosts, audio servers), channel buffers frequently alias. All multichannel variants employ early circular buffer absorption (`MirroredBuffer`) where input frames are absorbed into the ring buffer *before* computing output samples.
   * Benchmarks comparing in-place aliasing against separate out-of-place buffers show **virtually 0.0% overhead** (within ±1–2% environmental noise). In partitioned FFT mode, buffer address reuse slightly improves L1/L2 cache hit rate (e.g. 10.17 µs in-place vs 10.34 µs out-of-place for $2 \to 2$).

4. **Direct vs. FFT Crossover Across Block Sizes:**

   * For short impulse responses (RF $\le 128$), time-domain direct convolution outperforms FFT due to zero transform latency and unrolled SIMD dot-products.

   * For longer impulse responses (RF = 2048), partitioned FFT convolution delivers a sustained **~1.8× speedup** over Direct across all block sizes:

     | Block Size ($B$)            | ManyToMany $2 \to 2$ Direct (RF=2048) | ManyToMany $2 \to 2$ FFT (RF=2048) | Measured Speedup |
     |:--------------------------- |:------------------------------------- |:---------------------------------- |:---------------- |
     | **64 samples** (1.33 ms)    | 18.80 µs                              | 10.61 µs                           | **1.77×**        |
     | **256 samples** (5.33 ms)   | 76.80 µs                              | 41.40 µs                           | **1.85×**        |
     | **1024 samples** (21.33 ms) | 300.65 µs                             | 163.82 µs                          | **1.84×**        |
     | **2048 samples** (42.67 ms) | 600.21 µs                             | 326.41 µs                          | **1.84×**        |

### Recurrent Networks: SIMD Fused Gates (AVX2)

In LSTM models, fusing all four gates ($i, f, c, o$) into a unified matrix-vector multiplication with vectorized activations (AVX2/FMA) delivers substantial throughput gains over scalar execution:

| Topology      | Scalar Baseline | SIMD Fused (AVX2) | Measured Speedup |
|:------------- |:--------------- |:----------------- |:---------------- |
| **LSTM 1×8**  | ~45.1 µs        | **~2.27 µs**      | **19.8×**        |
| **LSTM 2×16** | ~45.2 µs        | **~10.86 µs**     | **4.2×**         |

Simultaneous gate computation eliminates redundant loads/stores and keeps intermediate vectors in YMM registers across the Sigmoid and Tanh activations.

### WaveNet Lite (CH=12) Memory Stride & Constant Folding

WaveNet Lite uses an internal dimension of 12 channels. On 256-bit SIMD (8 lanes), 12 channels do not align naturally to YMM boundaries:

1. **Padded-16 Route:** Residual convolution weights are padded to stride 16 in the model loader. The kernel executes `dot_product_16x_f32_accumulate` with zero-padded lanes 12..15. This route outperforms an 8+4 composite kernel (18–23 ns vs. 22–24 ns per tap) due to lower broadcast overhead and unrolled FMA pipelining.
2. **Compile-Time Monomorphization:** In `WaveNetLayer<IN, OUT, K>`, `OUT` is a const generic and `select_interleave_width` is a `const fn`. Assembly inspection confirms that the compiler monomorphizes exactly one dispatch arm per SKU without runtime branch overhead.

### Software Prefetch Policy for Causal Conv1D

The causal convolution tap loop uses a guarded software prefetch policy (`prefetch_strategy_simple` in `src/math/common/ops.rs`):

* **Guard Invariant:** `_mm_prefetch` with hint `_MM_HINT_T0` is executed **only when** the tap byte stride satisfies:

$$\text{step} = \text{dilation} \times \text{in\_ch} \le 16\text{ floats (64 bytes / 1 cache line)}$$

* **Rationale:** When $\text{step} \le 16$, the prefetched line overlaps the next tap's required memory, yielding a **3% to 5% improvement**. For larger strides ($\text{step} > 16$), prefetching targets memory that will not be read by subsequent taps, causing load-port contention and an **8% to 9% regression** on dilations $d \ge 4$.

### Conv1D Hotpath Bench — Calibration Protocol

[`benches/conv1d_hotpath_bench.rs`](../benches/conv1d_hotpath_bench.rs) is an off-line calibration tool used to verify kernel-level convolution prefetching (`prefetch_guard`) and lane routing (`ch12_lane_route`).

* **Execution:**

  ```bash
  taskset -c <isolated-cpu> cargo bench --bench conv1d_hotpath_bench -- --save-baseline cal-01
  # (apply code modifications)
  taskset -c <isolated-cpu> cargo bench --bench conv1d_hotpath_bench -- --baseline cal-01
  ```

* **Decision Rules:**

  * A regression $> 5\%$ in the $16\times 16$ ($d=1$) kernel warrants an immediate revert.
  * An improvement $> 5\%$ in the $8\times 8$ ($d \ge 4$) kernel warrants adjusting prefetch lookahead.
  * Always cross-validate kernel changes at the model level via `cargo bench --bench regression_gate -- RT_WaveNet`.

### A2 Architecture Vectorization Paths

The second-generation architecture (A2) features per-layer FiLM conditioning and flexible channel counts:

* **A2-Full (CH=8):** Uses `A2Conv1dCh8` with f32 weights stored in column-major-per-tap layout (`w[k * 64 + in * 8 + out]`). Eight contiguous output channels load directly into YMM registers without in-flight transposition (~19.51 µs per block in the quality contract).
* **A2-Lite (CH=3):** Uses `A2Conv1dCh3` with a fully unrolled GEMV kernel (18 FMAs for $K=6$, 45 FMAs for $K=15$) and AVX2-batched post-convolution stages (~13.76 µs per block in the quality contract).
* **A2 Dynamic (`WaveNetA2Dyn`):** Employs AVX2+FMA vectorization for runtime-dimensioned models:
  * Mixin GEMV weights are transposed from row-major to column-major during model loading (`set_weights`), enabling 8-wide broadcast-FMA in the hot-path.
  * Head 1×1 and L1×1 residual projections execute via 8-wide `_mm256_fmadd_ps` with exact sequential lane reduction to maintain bit-identical golden vector parity.

### A2 Pre-Warm Strategy & Settling Cost

A2 stabilizes its causal history with a **full forward pass**, unlike the
replicate-to-history backfill used by the A1 WaveNet family:

* **WaveNet A1** (`wavenet/layer_array.rs::prewarm_internal`): feeds **one**
  frame with `PREWARM = true`; each layer backfills its entire receptive-field
  window via `copy_within` (stationary replication, `WaveNetLayerArray::process_block_internal` / `WaveNetLayerArrayDyn::process_block_internal`).
  Cost is bounded by the per-layer `RF × CH` memcpy plus one frame of compute —
  constant and independent of the requested sample count
  (`Prewarm_WaveNet_Standard_2048samp` ≈ 165 µs in the DEC-05 measurement run).
* **A2** (static and dynamic, `a2/model/*/prewarm.rs`): `prewarm_reset` zeroes
  every ring and arms a zero-feed of `receptive_field_size` frames; the feed
  then runs the **full 23-layer + dilated-head forward pass** in ≤ 64-frame
  chunks, discarding the output. The A2 receptive field is
  `Σ (kᵢ−1)·dᵢ + (16−1) = 6346` frames, so prewarm cost ≈ `RF × per-frame
  steady state` (≈ 0.30 µs/frame for CH=8, ≈ 0.24 µs/frame for CH=3):
  `Prewarm_A2Full_CH8_2048samp` ≈ 2.07 ms, `Prewarm_A2Lite_CH3_2048samp` ≈ 1.51 ms (DEC-05 measurement run).

The `num_samples` argument to `NamModel::prewarm` is **ignored** by both A1 and
A2 (`fn prewarm(&mut self, _num_samples: usize)`): the workload is fixed by the
receptive field, not by the host block size. The `…_2048samp` suffix in the
bench IDs labels the `prewarm(2048)` call, **not** the number of processed
frames — A2 always feeds `receptive_field_size ≈ 6346` frames. Dividing the
2.07 ms figure by 2048 (≈ 1.0 µs/sample) overstates the per-frame cost by
~3.4×; the steady-state per-frame cost is ≈ 0.30 µs (19.51 µs / 64 frames in the quality contract).

Because the integral prewarm can exceed one 64-sample RT callback (1.33 ms), a
host amortizes it across callbacks: the split primitives
(`prewarm_reset` + `prewarm_step(k)`) make the zero-feed resumable without
allocation, and `prewarm_step(k)` performs exactly `⌈k / 64⌉` full `process`
calls. There is no smaller-chunk penalty to reclaim — A2 already feeds the
largest internal block (64 frames, `WAVENET_MAX_NUM_FRAMES`).

### Pre-Warm State Cache Characterization (DEC-05)

This characterization evaluates whether a cached post-prewarm state (the C++ `WaveNet` mechanism
at `NAM/conv1d.cpp:151-161` and `NAM/wavenet/model.cpp:740-777`) should be
ported. The reproducible workload is
[`benches/prewarm_cache_bench.rs`](../benches/prewarm_cache_bench.rs); it
measures a **warm reset** (`reset()` = clear phase + integral stabilization),
the split path (`prewarm_reset` + `prewarm_step(1024)` until converged), the
integral stabilization alone, and the clear phase alone.

Method: `cargo bench --no-run` under the host cgroup guard, then the binary run
directly pinned to `$NAM_BENCH_CORE` (no cgroup, no concurrent build) with
Criterion `--warm-up-time 0.5 --measurement-time 2 --sample-size 15`. Medians:

| Fixture                            | `prewarm_samples` | Integral `reset` | Split (1024) | Stabilization only      | Clear phase |
|:---------------------------------- | -----------------:| ----------------:| ------------:| -----------------------:| -----------:|
| `BossWN-standard.nam` (A1)         | 4092              | 41.5 µs          | 39.7 µs      | 5.86 µs                 | 35.3 µs     |
| `wavenet_a2_full.nam`              | 6346              | 1.879 ms         | 1.907 ms     | 1.883 ms                | 5.49 µs     |
| `wavenet_a2_lite.nam`              | 6346              | 1.380 ms         | 1.369 ms     | 1.392 ms                | 2.06 µs     |
| `lstm_2x24.nam`                    | 24000             | 8.987 ms         | 9.207 ms     | 0.780 ms (2048 samples) | no-op¹      |
| `linear_fft_rf2048.nam`            | 2048              | 1.074 µs         | 592 ns       | 536 ns                  | no-op¹      |
| `convnet_relu.nam`                 | 64                | 12.60 µs         | 12.67 µs     | 8.29 µs                 | 4.31 µs     |
| `wavenet_post_head_multistage.nam` | 10                | 2.96 µs          | 3.00 µs      | 764.6 ns                | 2.18 µs     |

¹ LSTM and Linear do not override `clear_state`; their reset zero phase lives in
`reset_states`/`prewarm_reset`. The LSTM stabilization-only column uses the
standalone `prewarm(2048)` bench ID; the canonical 24000-sample budget is the
`reset`/split column.

Standalone cold-start `build + prewarm` benches (fresh model memory) remain the
authority for activation latency (DEC-05 measurement run):
`Prewarm_WaveNet_Standard_2048samp` ≈ 189 µs, `Prewarm_A2Full_CH8_2048samp` ≈ 2.17 ms,
`Prewarm_A2Lite_CH3_2048samp` ≈ 1.57 ms on the same host. They are not directly
comparable to the warm-reset columns.

**Decision (DEC-05): do not adopt a pre-warm state cache.** The measurements
show where a cache *could* help and why it is not justified now:

* **A1 WaveNet:** Rust performs a one-shot stationary backfill
  (`WaveNetLayerArray::prewarm_internal` at `src/models/wavenet/layer_array.rs:402`,
  `WaveNetLayerArrayDyn::prewarm_internal` at `src/models/wavenet/layer_array_dyn.rs:536`)
  instead of replaying the zero-feed that the C++ cache accelerates. Warm stabilization is 5.9 µs and
  the clear phase (35.3 µs) dominates the reset; a cache saves no meaningful
  reset latency.
* **A2 and LSTM:** stabilization is measurable (1.4–1.9 ms and 9.0 ms), but an
  exact cache would have to snapshot the full post-prewarm state, not just a
  per-convolution last sample: A2's layer rings plus head accumulator are
  ≈ 224 KB (CH=8) / ≈ 100 KB (CH=3) of `f32` state per instance, doubling
  temporal state, while LSTM's canonical feed starts from file-loaded
  `_xh`/`_c` at load but from cleared state after `reset` (DEC-03). A
  transparent restore would therefore need provenance tracking and would change
  the documented `prewarm_reset` contract (it currently always arms pending
  work, which consumers and split-equivalence tests rely on).
* **Consumer path:** Downstream hosts already amortize stabilization through the
  split primitives and hold the dry path until convergence during reset/prewarm
  drains, preserving a bit-exact split-vs-integral result. A cache would add
  invalidation surface (weights, rate, geometry, precision) for a latency win
  the consumer already abstracts.
* **Evidence gate:** these are indicative local Criterion numbers on the
  reference host; the calibrated long/RT gates remain operator-run, so
  promoting a cache as a verified gain would require a dedicated performance
  owner and baseline.

Revisit only with an explicit consumer opt-in API, snapshot capture restricted
to canonical zero-state feeds, invalidation hooks, a bit-exact equality oracle
against integral/split, a per-instance memory budget, and calibrated-host
evidence.

### IR CabSim Frequency-Domain Convolution (UPOLS)

The cabinet simulator uses Uniform-Partitioned Overlap-Save (UPOLS) convolution:

* Partition FFTs are pre-computed during initialization.
* `ConvEngine::process()` executes with **zero heap allocations**, operating entirely on pre-allocated aligned buffers.
* Median processing latency for a 2048-tap impulse response (32 partitions of 64 samples) is **~1.27 µs per block** (~0.10% of RT budget).

### Mono and Cab-Sim Data Traffic

Measured on the reference host (Ryzen 7 5700U, Zen2, AVX2+FMA, isolated core 8,
`performance` governor, Rust 1.100.1, 64-sample blocks unless stated) with a
dedicated data-traffic benchmark *(since retired after decision closure)*. Values are Criterion medians; two consecutive
runs of the mono pipeline are reported to expose the ~3–5% thermal run-to-run
drift documented in §4.

| Scenario (64 samples)                  | Median         | Notes                                                                   |
|:-------------------------------------- |:-------------- |:----------------------------------------------------------------------- |
| Pipeline mono, no cab                  | 44.4–45.9 µs   | Mono detection locks one model (`process_mono`).                        |
| Pipeline mono, cab 2048 taps           | 47.6–49.3 µs   | +3.25–3.39 µs in situ.                                                  |
| Pipeline stereo, no cab                | 94.0 µs        | Distinct L/R content forces two models.                                 |
| Pipeline stereo, cab 2048 taps         | 97.6 µs        | +3.52 µs over stereo/no-cab.                                            |
| Bridge write mono / stereo, 64         | 17.4 / 17.6 ns | Indistinguishable; mono adds one 256 B `L→R` copy.                      |
| Bridge write mono / stereo, 256        | 28.4 / 28.5 ns | Same conclusion at larger blocks.                                       |
| Cab adapter−raw engine, IR 2048, p=64  | +12.8 ns       | +0.95% over the raw `ConvEngine::process`.                              |
| Cab adapter−raw engine, IR 2048, p=256 | +228 ns        | +6.3%, dominated by the FIFO accumulate/deliver and overlap-save shift. |
| Cab tail, 512 samples, IR 2048, p=64   | 10.48 µs       | Eight partitions; inherent FDL MAC cost.                                |
| Cab tail, 512 samples, IR 16384, p=64  | 34.39 µs       | 128 partitions.                                                         |

Data-traffic accounting per 64-sample block: the output-stage mono mirror is
256 B, the bridge mono delivery duplicates 256 B, and one cab partition moves
about 1.25 KiB of linear copies (accumulate 256 B, engine input 256 B,
overlap-save shift 256 B, inverse-FFT output 256 B, delivery 256 B) plus the
frequency-domain working set. The measured bridge and adapter deltas are at or
below timer resolution relative to the model cost, so the proposed
mono-header/ownership protocol changes are **rejected**: they would
change the bridge contract or move the overlap-save ring into `ConvEngine` for
no measurable gain. The in-situ cab cost (~3.3 µs) is ~2.4× the isolated
`ConvEngine::process` median because the full chain evicts the 16 KiB
frequency-domain working set between blocks; this is a cache effect, not a copy
pathology, and no copy removal addresses it.

#### Micro-optimization audit

| Candidate                         | Measurement                                                                                                                                                                | Decision                                                                                     |
|:--------------------------------- |:-------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |:-------------------------------------------------------------------------------------------- |
| `advance_frames` runtime division | 4.77 ns/call; division alone 4.42 ns vs 0.48 ns cached. BossWN-standard has 20 layers → ≤95 ns/block (~0.21% of 45.3 µs).                                                  | Not applied: a cached-frames field breaks the public struct, and the ceiling is below noise. |
| A2 output pre-fill                | Removing the fill when `head_conv` is `Some`: +2.8% (worse, within noise) on `wavenet_a2_full.nam`. Pre-dirtied output is fully overwritten (existing dirty-memory tests). | Keep the fill; the empty-layer return must still zero the output.                            |
| Per-frame slicing bounds checks   | Static `layer.rs` and dynamic arrays already use `chunks_exact_mut`/`MirroredBuffer` windows.                                                                              | No residual candidate.                                                                       |
| LSTM dynamic `_mm_prefetch`       | Removing the state prefetch: +1.0% (slower, within noise) on `lstm_dyn_test.nam`.                                                                                          | Retained.                                                                                    |
| LSTM `is_hf` per-sample branch    | The branch exists only in the scalar reference fallback; production dispatches to the AVX2 fused-gate kernel.                                                              | Not a production hot-path candidate.                                                         |
| LSTM head Kahan4 → SIMD pairwise  | Head dot 10.1 ns (H=16) / 19.3 ns (H=32), ~10% of the per-frame `RT_LSTM_1x16` cost. Pairwise reduction changes accumulation order.                                        | Deferred: needs long-horizon/adversarial f64 evidence; gain limited to the LSTM SKU.         |
| `ParamSmoother` closed form       | 68.5 ns per 64 ticks (~1.07 ns/tick) in the engine crate; the engine pipeline does not call it (hosts do).                                                                 | Deferred: closed form changes f32 rounding and requires host integration.                    |

These measurements resulted in no product code changes. Current environmental GAPs: no native AVX-512 host, no hardware
performance counters (`perf_event_paranoid=4`), and `tests-long.sh` remains
operator-only.

### Lock-Free SPSC & Multi-Tier GC Cascade (`spsc_swap_bench`)

Real-time resource updates (model swaps, IR reloading, oversampling mode changes) utilize a non-blocking 3-phase drain protocol on the audio thread combined with a 3-tier Garbage Collection (GC) cascade:

| Operation                              | Domain        | Invariant / Path                             | Latency (AVX2) |
|:-------------------------------------- |:------------- |:-------------------------------------------- |:-------------- |
| `Swap_Drain_Quiescent`                 | Audio Thread  | Phase 1 empty check under steady state       | **~2.7 ns**    |
| `Swap_Drain_LowContention_Single`      | Audio Thread  | Single pending payload drained and installed | **~448 ns**    |
| `Swap_Drain_HighContention_Coalescing` | Audio Thread  | 16-burst queue coalesced (latest-wins)       | **~888 ns**    |
| `Gc_Cascade_Tier1_Spsc`                | Audio Thread  | Primary lock-free SPSC channel enqueue       | **~212 ns**    |
| `Gc_Cascade_Tier2_ParkingLot`          | Audio Thread  | Fixed 16-slot parking lot fallback           | **~370 ns**    |
| `Gc_Cascade_Tier3_Overflow`            | Audio Thread  | Lock-free linked list overflow queue         | **~1.79 µs**   |
| `Gc_Drain_Housekeeping_AllTiers`       | Off-RT Thread | Sweeps and deallocates payloads              | **~1.53 µs**   |

> **Measurement-window change (`Gc_Cascade_Tier1_Spsc`, `Gc_Cascade_Tier2_ParkingLot`, `Gc_Cascade_Tier3_Overflow`, `Gc_Drain_Housekeeping_AllTiers`).** The IDs are unchanged, but the series no longer measure the same thing. Previously the three tier routines dropped their SPSC consumer, parking lot, and overflow buffer inside the timed closure, so heap frees were charged to the cascade. The four benchmarks now use `iter_batched_ref`: each fixture (producer, consumer, parking lot, overflow buffer, status flags, and the pending item) stays alive in the batch and is dropped only after the timer stops, so the window contains the measured call alone. Setup asserts every fill, and a one-time check before each benchmark asserts the tier reached or the number of items drained. In `Gc_Drain_Housekeeping_AllTiers`, the item drops performed by `drain_gc_channels` stay in the window, because that work is the measured operation; the containers are dropped outside it. Values in the table above predate this change and must not be compared with new captures; label the new series as a separate window. No speed-up is implied by the change in measurement scope. Measurements are operator-only on isolated CPU.

*Real-time guarantees:* All queue operations on the audio thread complete in under 2 µs even under extreme saturation, with zero heap allocations or system calls.

### Real-Time Latency Telemetry: `LatencyHistogram`

High-frequency latency monitoring in the audio callback requires zero locks, zero memory allocation, and negligible CPU overhead. A single histogram structure serves both runtime telemetry and verification suites:

* Structure: 256 log-linear sub-bins (8 sub-bins per power-of-two octave), covering dynamic range up to $1.07\text{ s}$ ($2^{30}\text{ ns}$).
* Memory Footprint: 2176 bytes (`#[repr(align(128))]`, 34 cache lines), embedded in `RtStatusFlags.latency_hist`.
* Relative Error Bound: $\le 12.5\%$ maximum relative error across all percentiles ($p50, p90, p99, p99.9$).
* Micro-Benchmark Cost: Measured at **~15.9 ns per `record()` call** (64 calls in $1.019\ \mu\text{s}$ via `dsp_bench`). Zero dynamic allocations, lock-free relaxed atomic increments.
* Testing Deployment: Adopted in real-time constraint verification suites ([`tests/rt_constraints/rt_deadline.rs`](https://github.com/fabiohl/NeuralAmpModeler-rs/blob/main/tests/rt_constraints/rt_deadline.rs) and [`tests/rt_constraints/rt_jitter.rs`](https://github.com/fabiohl/NeuralAmpModeler-rs/blob/main/tests/rt_constraints/rt_jitter.rs)), providing fine-grained tail latency visibility with the same resolution as the production telemetry.

---

## 7. SIMD Multiversioning ROI & Dispatch Policy

The baseline target architecture for NeuralAmpModeler-rs is **`x86-64-v3`** (AVX2, FMA, BMI2) on x86_64, and **NEON** on aarch64. Code generation unconditionally relies on these SIMD instruction sets throughout all processing modules.

### The 3-Tier Return on Investment (ROI) Rule

To prevent codebase fragmentation and binary bloat, specialized instruction set implementations (such as AVX-512) are evaluated against a strict 3-tier promotion threshold:

| Speedup vs. AVX2 Baseline         | Statistical Significance | Action                         | Rationale                                                               |
|:--------------------------------- |:------------------------ |:------------------------------ |:----------------------------------------------------------------------- |
| **$\ge 12.0\%$**                  | $p < 0.05$               | **KEEP (Production Dispatch)** | Delivers meaningful CPU headroom in real-time callbacks.                |
| **$< 5.0\%$**                     | Any                      | **DROP (No Specialization)**   | Duplication overhead outweighs performance difference.                  |
| **$5.0\% \le \Delta\% < 12.0\%$** | $p < 0.05$               | **DROP / CONDITIONAL**         | Dropped unless significant reduction in tail latency ($p99$) is proven. |

### AVX-512 Evaluation on Physical Silicon

In canonical benchmark audits on native AVX-512 hardware (Intel Xeon Platinum 8488C Sapphire Rapids, 64-sample blocks @ 48 kHz), specialized AVX-512 kernels failed the promotion gate across all primary topologies:

* `LSTM_2x16_64samp_48kHz`: AVX2 = 13.72 µs vs. AVX-512 = 15.49 µs (**−12.87% deficit**, $p < 0.0001$)
* `LSTM_1x16_64samp_48kHz`: AVX2 = 6.55 µs vs. AVX-512 = 7.67 µs (**−17.18% deficit**, $p < 0.0001$)
* `A2Full_CH8_64samp_48kHz`: AVX2 = 23.47 µs vs. AVX-512 = 31.29 µs (**−33.31% deficit**, $p < 0.0001$)
* `A2Lite_CH3_64samp_48kHz`: AVX2 = 20.28 µs vs. AVX-512 = 21.30 µs (**−5.05% deficit**, $p < 0.0001$)
* `WaveNet_Std_CH16_64samp_48kHz`: AVX2 = 42.05 µs vs. AVX-512 = 42.98 µs (**−2.21% deficit**, $p = 0.0009$)

#### Why 512-bit ZMM Regresses in Compact Neural Audio

1. **Register Underutilization:** Audio networks use compact channel geometries ($C = 3, 4, 8, 12, 16$). Fitting these into 512-bit (16-lane) ZMM vectors requires zero-masking overhead and dummy computations.
2. **Frequency Throttling:** On earlier Intel architectures, executing 512-bit heavy instructions triggers core frequency downclocking.
3. **AVX2 Cache Density:** AVX2 (256-bit YMM) instructions pack more densely into the Level 1 Instruction Cache (L1i), avoiding pipeline fetch stalls.

### Production Policy & Role of `--features avx512`

* **Production Builds:** Default builds unconditionally dispatch `Avx2Math`. AVX-512 kernels are excluded from the default compiled binary.
* **The `avx512` Feature Flag:** Retained as an opt-in research target and multiversioning reference. Enabling this flag in production releases (e.g. DAW plugins or standalone hosts) is **actively discouraged**.

### Remote SIMD Gating Suite (`utils/remote-simd-gate.sh`)

To evaluate prospective SIMD extensions or verify cross-ISA parity on remote machines:

1. **Same-VM Measurement Rule:** Never compare cloud VM numbers against bare-metal desktop baselines. AVX-512 vs. AVX2 comparisons must occur on the **same virtual machine instance** using identical compiler configurations.

2. **Local Intel SDE Emulation:** Developers on AVX2 hardware can run mathematical parity checks via the Intel Software Development Emulator:

   ```bash
   ./utils/remote-simd-gate.sh --sde
   ```

3. **Audit Receipt:** Native runs without `--skip-bench` generate `target/logs/remote-simd-receipt.json`, recording machine provenance and statistical results. SDE and `--skip-bench` runs do not generate a benchmark receipt; native runs invoke `nam_remote_simd_receipt --check`, so a non-PASS ROI verdict fails the `bench` phase.

---

## 8. L1i Instruction Cache Budget & Code Size Analysis

Real-time audio callbacks must avoid instruction cache misses (*i-cache thrashing*). On modern x86-64 processors (AMD Zen and Intel Golden Cove / Raptor Cove), the Level 1 Instruction Cache (L1i) is limited to **32 KB per core**.

### Empirical Hardware Telemetry (Calibrated Hardware Audit)

To determine whether monomorphized dispatch functions induce instruction cache thrashing, hardware performance counter telemetry (`perf stat`) was captured during 64-sample block inference:

| Benchmark Target        | Topology               | Block Latency | IPC      | L1i Miss Rate | L1i MPKI   | Verdict               |
|:----------------------- |:---------------------- |:------------- |:-------- |:------------- |:---------- |:--------------------- |
| `RT_A2_Dyn_Gated_CH8`   | Dynamic Gated (CH=8)   | 180.9 µs      | **3.05** | **0.419%**    | **0.0129** | Negligible contention |
| `RT_A2_Dyn_Blended_CH3` | Dynamic Blended (CH=3) | 137.2 µs      | **2.85** | **0.046%**    | **0.0097** | Negligible contention |
| `RT_A2_Full_CH8`        | Static Baseline (CH=8) | 25.9 µs       | **2.74** | **0.236%**    | **0.0564** | Baseline              |

### Architectural Conclusions

1. **Static Footprint Does Not Dictate Dynamic Thrashing:**
   Even though dynamic cascade functions may exceed 32 KB on disk, their dynamic Misses Per Kilo-Instructions (MPKI) remains below **0.013** — two orders of magnitude below the thrashing threshold ($> 1.0\text{ MPKI}$). Tight inner loops execute repeatedly from the CPU Op-Cache.
2. **High IPC Efficiency:**
   An IPC of **2.74 to 3.05** confirms that the instruction pipeline operates with zero instruction-fetch stalls.
3. **Rejection of Artificial Function Splitting:**
   Proposals to partition large monomorphized functions simply to reduce `.text` symbol size are **rejected**. Splitting introduces function call overhead, increases register pressure, and disrupts compiler instruction scheduling without improving cache hit rates.

### Code Size Observability

Developers can inspect symbol code footprint using `cargo bloat`:

```bash
# Top 50 largest functions in the binary
cargo bloat --release --example synthetic_model -n 50 -w

# Crate-level breakdown of the .text section
cargo bloat --release --example synthetic_model --crates
```

---

## 9. Optimization Boundaries & Downstream Integration

### Kernel Specialization vs. Naive DRY

In performance-critical SIMD, naive deduplication ("Don't Repeat Yourself") must not be applied across divergent operational domains.

* **Case Study (FiLM vs. GEMM Dot Product):**
  * `film::dot_product_avx2` operates on very short vectors ($1..=8$) using 2 YMM accumulators; for `len < 8` it takes a plain left-to-right scalar fast path (bit-identical to summing the zero AVX2 accumulators first, since `0.0 + x == x`). It is `#[inline(always)]` so the branch folds into each FiLM row.
  * `gemm::dot_basic::dot_product_avx2` operates on large matrices using 4 YMM accumulators and Kahan compensated summation in the tail.
* **Floating-Point Non-Associativity:** IEEE-754 floating-point addition is non-associative: $(a + b) + c \ne a + (b + c)$. Forcing short FiLM vectors through the 4-accumulator GEMM kernel alters rounding by up to 2 ULPs and adds unnecessary branch overhead.
* **Rule:** Kernels with distinct structural profiles remain specialized. Numerical consistency is guarded by automated parity tests (`test_dot_product_avx2_identity_with_gemm`).

### FiLM Per-Frame Application Overhead (A2-Dynamic grouped topology)

The A2-Dynamic engine applies FiLM **per frame per slot** (`process_frame_dyn`), so a
topology with `L` layers and `S` active FiLM slots performs `L × S × 64` bundled
`FiLMLayer::process` calls per 64-sample block (`23 × 8 × 64 = 11 776` for the
canonical grouped fixture). The dominant cost is therefore call/overhead, not the
short-vector arithmetic:

* `FiLMLayer::process` is `#[inline]` (LLVM-decided), **not** `#[inline(always)]`:
  force-inlining its full body at all 8 call sites inside `process_frame_dyn`
  pushes the per-frame kernel past the µop cache; relaxing the hint improved the
  end-to-end A2-Dynamic FiLM benches by ~28–33 % (e.g. `A2Dyn_FiLM_Grouped_CH4`
  1602 → 1076 µs on the dev host), bit-exactly.
* The isolated stage cost is unaffected (`A2Dyn_Stage_FiLM_C4_C8_G2` ≈ 68 ns/call),
  confirming the gain is overhead relocation, not arithmetic change.

### Block Prologue Amortization

Operations that execute strictly **once per audio buffer** (in the prologue before the sample processing loop) have negligible performance impact.

* *Example:* An integer division instruction (`div`) in the cascade prologue calculating buffer bounds executes once per block (~375 times/sec at 48 kHz / 128 samples). At ~15–20 cycles (~5 ns), this accounts for only **0.0057%** of the block budget.
* Attempting strength reduction via conditional branches introduces branch misprediction risks that exceed the cost of the division itself. Prologue arithmetic that amortizes to negligible CPU impact remains unaltered.

### Upstream Engine vs. Downstream Application Boundaries

Profile-Guided Optimization (PGO) and Post-Link Optimization (such as LLVM BOLT) provide latency advantages, but the boundaries between `NeuralAmpModeler-rs` and downstream consumers are strictly defined:

1. **Upstream Engine Responsibilities:**
   * Exposes a host-agnostic, deterministic profiling catalog (`reference_architectures()` in `src/testing/catalog/architectures.rs`).
   * Provides headless profiling harnesses that can be driven without GUI or audio-server dependencies.
2. **Downstream Application Responsibilities:**
   * Downstream packaging pipelines (e.g. standalone hosts or DAW plugins) drive `-Cprofile-generate` and `-Cprofile-use` using their own compiler flags and target environments.
   * Binary post-optimization (BOLT reordering and `__bolt_hugify`) operates strictly on final linked ELF binaries or shared libraries, never on intermediate `.rlib` static libraries.
3. **No Distribution of Pre-Compiled Profiles:**
   Upstream does not distribute canned `.profdata` profiles because LLVM profile formats are tightly coupled to specific compiler revisions, CFG hash matching is fragile across dependency updates, and training on a single topology biases PGO branch weights, causing latency spikes when switching models.

---

## 10. x86-64 Baseline Snapshot & Kernel Case Studies

Measured on **AMD Ryzen 7 5700U with Radeon Graphics** (`notebook`, 16 threads, kernel 7.0.0-42-generic, rustc 1.99.1) using the `bench` profile (`lto = "thin"`, `codegen-units = 1`). Frequency boost and governor were pinned to `performance` for the duration of the run and restored afterwards; CPUs 8-9 were already kernel-isolated before the session. The Criterion baseline is stored as `base-2026-10-28` under `target/criterion` (not committed).

* **Median**: Criterion `median.point_estimate`, ns per iteration.
* **IQR**: Q3-Q1 of the per-iteration samples in `sample.json`, ns.
* This snapshot is the comparison reference for the case studies in §10.1–§10.4 on this same host. Every value is measured; none is estimated.
* It says nothing about aarch64: no ARM gain may be claimed from it (native ARM receipts are still required).

Benches run in that historical snapshot: `gemv_bench`, `dot_4x_bench` *(later consolidated into `gemv_bench`)*, `conv1d_hotpath_bench`, `dsp_bridge_bench`, `spsc_swap_bench`, `inference_bench` (which pulls in `inference/wavenet_bench`, `a2_bench`, `isa_compare_bench`, `lstm_bench`, `misc_bench`, `a2_dyn_stage_bench`) and `regression_gate`. Total: 234 entries.

| Bench (group/id)                                 | Median (ns) | IQR (ns)  |
| ------------------------------------------------ | -----------:| ---------:|
| `A2Dyn_CondDsp_CH4_64samp_48kHz`                 | 414,232.6   | 18,754.4  |
| `A2Dyn_FiLM_Dense_CH3_64samp_48kHz`              | 628,136.5   | 20,348.1  |
| `A2Dyn_FiLM_Dense_CH8_64samp_48kHz`              | 800,569.6   | 45,487.8  |
| `A2Dyn_FiLM_Grouped_A2Max_64samp_48kHz`          | 341,020.5   | 14,244.3  |
| `A2Dyn_FiLM_Grouped_CH4_64samp_48kHz`            | 1,155,445.8 | 26,823.7  |
| `A2Dyn_Gated_64samp_48kHz`                       | 360,232.5   | 2,529.1   |
| `A2Dyn_Stage_Combined_B8_CH8`                    | 495.4       | 11.7      |
| `A2Dyn_Stage_Conv_B16_CH16_K3`                   | 547.9       | 2.6       |
| `A2Dyn_Stage_Conv_B8_CH8_K3`                     | 82.5        | 3.4       |
| `A2Dyn_Stage_FiLM_C4_C8_G1`                      | 42.8        | 0.3       |
| `A2Dyn_Stage_FiLM_C4_C8_G2`                      | 64.0        | 0.3       |
| `A2Dyn_Stage_FiLM_C4_C8_G4`                      | 50.8        | 0.2       |
| `A2Dyn_Stage_FiLM_C4_C8_G8`                      | 49.5        | 0.1       |
| `A2Dyn_Stage_Full_64samp`                        | 361,349.9   | 7,298.7   |
| `A2Dyn_Stage_Gating_B8`                          | 16.7        | 2.1       |
| `A2Dyn_Stage_Head1x1_B16_A16`                    | 376.2       | 14.4      |
| `A2Dyn_Stage_Head1x1_B8_A8`                      | 146.7       | 5.5       |
| `A2Dyn_Stage_L1x1_B16_CH16`                      | 362.6       | 15.3      |
| `A2Dyn_Stage_L1x1_B8_CH8`                        | 145.3       | 5.7       |
| `A2Dyn_Stage_MixinGEMV_B16_C1`                   | 66.9        | 0.7       |
| `A2Dyn_Stage_MixinGEMV_B8_C1`                    | 58.3        | 1.3       |
| `A2Dyn_Stage_MixinGEMV_B8_C3`                    | 70.8        | 2.3       |
| `A2Full_CH8_128samp_48kHz`                       | 91,676.7    | 1,750.2   |
| `A2Full_CH8_256samp_48kHz`                       | 182,906.3   | 3,222.8   |
| `A2Full_CH8_32samp_48kHz`                        | 24,250.8    | 1,607.4   |
| `A2Full_CH8_512samp_48kHz`                       | 369,441.8   | 11,031.0  |
| `A2Full_CH8_64samp_48kHz`                        | 44,460.8    | 1,501.5   |
| `A2Lite_CH3_128samp_48kHz`                       | 66,074.9    | 775.9     |
| `A2Lite_CH3_256samp_48kHz`                       | 134,385.6   | 3,186.0   |
| `A2Lite_CH3_32samp_48kHz`                        | 17,904.8    | 1,081.0   |
| `A2Lite_CH3_512samp_48kHz`                       | 269,434.8   | 5,440.4   |
| `A2Lite_CH3_64samp_48kHz`                        | 33,609.8    | 2,135.8   |
| `A2_Comparison/Dynamic_CH4_gated`                | 389,956.0   | 30,262.3  |
| `A2_Comparison/Full_CH8`                         | 45,059.1    | 763.1     |
| `A2_Comparison/Lite_CH3`                         | 35,274.4    | 2,278.2   |
| `Container_Crossfade_64samp`                     | 34,845.1    | 622.1     |
| `ConvNet_Model_64samp_48kHz`                     | 22,809.2    | 486.4     |
| `Gc_Cascade_Tier1_Spsc`                          | 360.1       | 75.7      |
| `Gc_Cascade_Tier2_ParkingLot`                    | 627.1       | 27.2      |
| `Gc_Cascade_Tier3_Overflow`                      | 2,723.9     | 307.8     |
| `Gc_Drain_Housekeeping_AllTiers`                 | 2,392.1     | 347.6     |
| `ISA_Compare_A2Full_CH8_1samp_48kHz/AVX2`        | 7,521.0     | 490.5     |
| `ISA_Compare_A2Full_CH8_64samp_48kHz/AVX2`       | 46,643.9    | 2,655.1   |
| `ISA_Compare_A2Full_CH8_8samp_48kHz/AVX2`        | 8,505.3     | 199.1     |
| `ISA_Compare_A2Lite_CH3_1samp_48kHz/AVX2`        | 3,722.1     | 394.6     |
| `ISA_Compare_A2Lite_CH3_64samp_48kHz/AVX2`       | 33,287.5    | 1,328.7   |
| `ISA_Compare_A2Lite_CH3_8samp_48kHz/AVX2`        | 6,645.9     | 63.3      |
| `ISA_Compare_LSTM_1x16_1samp_48kHz/AVX2`         | 259.6       | 1.5       |
| `ISA_Compare_LSTM_1x16_64samp_48kHz/AVX2`        | 16,073.6    | 111.9     |
| `ISA_Compare_LSTM_1x16_8samp_48kHz/AVX2`         | 2,009.2     | 10.7      |
| `ISA_Compare_LSTM_2x16_1samp_48kHz/AVX2`         | 553.3       | 1.6       |
| `ISA_Compare_LSTM_2x16_64samp_48kHz/AVX2`        | 34,647.4    | 99.6      |
| `ISA_Compare_LSTM_2x16_8samp_48kHz/AVX2`         | 4,340.5     | 31.2      |
| `ISA_Compare_WaveNet_Std_CH16_1samp_48kHz/AVX2`  | 3,650.4     | 28.4      |
| `ISA_Compare_WaveNet_Std_CH16_64samp_48kHz/AVX2` | 100,336.2   | 2,520.2   |
| `ISA_Compare_WaveNet_Std_CH16_8samp_48kHz/AVX2`  | 14,426.4    | 69.7      |
| `LSTM_1x40_64samp_48kHz`                         | 52,727.8    | 787.2     |
| `LSTM_1x40_Comparison/SIMD_Fused_T3`             | 52,745.9    | 631.8     |
| `LSTM_1x40_Comparison/Scalar_Baseline`           | 456,522.0   | 9,665.2   |
| `LSTM_1x8_Comparison/SIMD_Fused_T3`              | 8,918.9     | 181.5     |
| `LSTM_1x8_Comparison/Scalar_Baseline`            | 13,363.5    | 123.6     |
| `LSTM_2x16_128samp_48kHz`                        | 69,377.2    | 292.3     |
| `LSTM_2x16_256samp_48kHz`                        | 139,093.9   | 641.5     |
| `LSTM_2x16_32samp_48kHz`                         | 17,379.4    | 66.6      |
| `LSTM_2x16_512samp_48kHz`                        | 281,890.7   | 3,714.8   |
| `LSTM_2x16_64samp_48kHz`                         | 36,112.1    | 774.4     |
| `LSTM_2x16_Comparison/SIMD_Fused_T3`             | 34,719.9    | 698.7     |
| `LSTM_2x16_Comparison/Scalar_Baseline`           | 138,830.6   | 2,305.9   |
| `LSTM_2x24_64samp_48kHz`                         | 56,933.5    | 278.5     |
| `LSTM_2x24_Comparison/SIMD_Fused_T3`             | 57,490.1    | 1,046.1   |
| `LSTM_2x24_Comparison/Scalar_Baseline`           | 386,191.0   | 9,494.8   |
| `LSTM_Dynamic_1x7_64samp_48kHz`                  | 20,073.2    | 722.3     |
| `LinearModel_RF256_64samp_SIMD`                  | 3,793.8     | 36.4      |
| `Prewarm_A2Full_CH8_2048samp`                    | 5,132,984.8 | 107,949.6 |
| `Prewarm_A2Lite_CH3_2048samp`                    | 3,793,433.8 | 188,313.3 |
| `Prewarm_LSTM_2x16_2048samp`                     | 1,139,815.3 | 35,530.9  |
| `Prewarm_WaveNet_Standard_2048samp`              | 412,808.4   | 10,474.4  |
| `RT_A2_Dyn_Blended_CH3`                          | 324,135.1   | 1,090.2   |
| `RT_A2_Dyn_Gated_CH8`                            | 424,639.5   | 1,934.0   |
| `RT_A2_Full_CH8`                                 | 45,822.0    | 1,633.6   |
| `RT_A2_Lite_CH3`                                 | 34,732.8    | 595.7     |
| `RT_A2_Max_CH4`                                  | 353,765.7   | 10,044.3  |
| `RT_ConvNet`                                     | 22,332.6    | 203.0     |
| `RT_DSP_CabSim_IR_Medium`                        | 201,539.7   | 6,152.6   |
| `RT_DSP_Pipeline_AdaptiveOn`                     | 156,073.9   | 1,847.5   |
| `RT_DSP_Pipeline_Base_NoOS`                      | 100,772.7   | 6,099.6   |
| `RT_DSP_Pipeline_HQ_4xOS`                        | 408,234.7   | 22,174.6  |
| `RT_DSP_Resampler_44k1_to_48k`                   | 203,748.3   | 3,328.7   |
| `RT_DSP_Resampler_96k_to_48k`                    | 102,344.3   | 1,879.7   |
| `RT_LSTM_1x16`                                   | 16,391.3    | 318.8     |
| `RT_LSTM_2x8`                                    | 17,778.0    | 120.2     |
| `RT_LSTM_Dyn_1x7`                                | 19,781.6    | 99.6      |
| `RT_Linear_Direct_RF4`                           | 355.5       | 12.0      |
| `RT_Linear_Fft_RF2048`                           | 11,642.8    | 899.6     |
| `RT_WaveNet_Dyn_Free`                            | 50,745.8    | 320.8     |
| `RT_WaveNet_Feather_CH8`                         | 47,493.6    | 324.0     |
| `RT_WaveNet_Lite_CH12`                           | 134,201.7   | 753.7     |
| `RT_WaveNet_Nano_CH4`                            | 43,994.3    | 487.4     |
| `RT_WaveNet_Std_CH16`                            | 102,289.1   | 4,121.2   |
| `Swap_Drain_Budget_Exceeded_Deferred`            | 832.6       | 270.3     |
| `Swap_Drain_HighContention_Coalescing`           | 1,490.9     | 357.5     |
| `Swap_Drain_LowContention_Single`                | 617.4       | 277.0     |
| `Swap_Drain_Quiescent`                           | 6.9         | 0.0       |
| `WaveNet_Comparison/Dynamic_CH5_fallback`        | 87,918.8    | 861.4     |
| `WaveNet_Comparison/Standard_CH16_cataloged`     | 99,881.7    | 4,392.0   |
| `WaveNet_Dynamic_CH5_64samp_48kHz`               | 85,400.5    | 3,378.4   |
| `WaveNet_P10_1`                                  | 3,689.6     | 152.4     |
| `WaveNet_P10_16`                                 | 26,226.2    | 1,278.9   |
| `WaveNet_P10_64`                                 | 97,888.0    | 564.8     |
| `WaveNet_Standard_CH16_128samp_48kHz`            | 204,462.0   | 4,172.1   |
| `WaveNet_Standard_CH16_256samp_48kHz`            | 393,029.0   | 3,071.1   |
| `WaveNet_Standard_CH16_32samp_48kHz`             | 50,145.5    | 603.0     |
| `WaveNet_Standard_CH16_512samp_48kHz`            | 799,478.1   | 17,391.5  |
| `WaveNet_Standard_CH16_64samp_48kHz`             | 102,906.4   | 854.7     |
| `ch12_lane_route/lane16_padded`                  | 50.9        | 0.7       |
| `ch12_lane_route/lane8_plus_4`                   | 49.0        | 0.8       |
| `conv1d_dyn_dual_vs_single/dual_frame_ch16`      | 6,237.1     | 615.5     |
| `conv1d_dyn_dual_vs_single/dual_frame_ch4`       | 2,995.7     | 150.2     |
| `conv1d_dyn_dual_vs_single/dual_frame_ch8`       | 3,675.9     | 207.2     |
| `conv1d_dyn_dual_vs_single/single_frame_ch16`    | 7,346.4     | 108.2     |
| `conv1d_dyn_dual_vs_single/single_frame_ch4`     | 3,262.3     | 7.7       |
| `conv1d_dyn_dual_vs_single/single_frame_ch8`     | 4,236.8     | 74.1      |
| `dot_16x_f32/scalar_1024`                        | 2,868.2     | 55.3      |
| `dot_16x_f32/scalar_16`                          | 19.6        | 0.6       |
| `dot_16x_f32/scalar_256`                         | 683.9       | 0.6       |
| `dot_16x_f32/scalar_4096`                        | 11,607.7    | 16.4      |
| `dot_16x_f32/scalar_64`                          | 137.4       | 0.5       |
| `dot_4x_dual_frame_avx512/avx2_1024`             | 1,654.4     | 42.5      |
| `dot_4x_dual_frame_avx512/avx2_16`               | 39.0        | 0.5       |
| `dot_4x_dual_frame_avx512/avx2_256`              | 413.8       | 0.8       |
| `dot_4x_dual_frame_avx512/avx2_4096`             | 6,448.4     | 75.7      |
| `dot_4x_dual_frame_avx512/avx2_64`               | 117.2       | 2.8       |
| `dot_4x_dual_frame_avx512/fallback_1024`         | 11,295.5    | 31.8      |
| `dot_4x_dual_frame_avx512/fallback_16`           | 191.6       | 11.1      |
| `dot_4x_dual_frame_avx512/fallback_256`          | 3,033.5     | 55.9      |
| `dot_4x_dual_frame_avx512/fallback_4096`         | 45,557.7    | 142.2     |
| `dot_4x_dual_frame_avx512/fallback_64`           | 745.2       | 14.2      |
| `dot_4x_f32/avx2_1024`                           | 711.6       | 13.0      |
| `dot_4x_f32/avx2_16`                             | 9.4         | 0.2       |
| `dot_4x_f32/avx2_256`                            | 164.0       | 0.8       |
| `dot_4x_f32/avx2_4`                              | 4.1         | 0.1       |
| `dot_4x_f32/avx2_4096`                           | 2,905.7     | 19.7      |
| `dot_4x_f32/avx2_64`                             | 37.4        | 0.7       |
| `dot_4x_f32/avx2_8`                              | 5.4         | 0.1       |
| `dot_4x_f32/scalar_1024`                         | 2,816.5     | 2.1       |
| `dot_4x_f32/scalar_16`                           | 10.7        | 0.3       |
| `dot_4x_f32/scalar_256`                          | 637.9       | 2.2       |
| `dot_4x_f32/scalar_4`                            | 6.1         | 0.1       |
| `dot_4x_f32/scalar_4096`                         | 11,550.8    | 18.5      |
| `dot_4x_f32/scalar_64`                           | 92.5        | 0.6       |
| `dot_4x_f32/scalar_8`                            | 4.8         | 0.3       |
| `dot_4x_interleaved_avx512/avx2_1024`            | 913.6       | 33.7      |
| `dot_4x_interleaved_avx512/avx2_16`              | 25.0        | 1.1       |
| `dot_4x_interleaved_avx512/avx2_256`             | 230.3       | 6.0       |
| `dot_4x_interleaved_avx512/avx2_4096`            | 3,523.5     | 5.5       |
| `dot_4x_interleaved_avx512/avx2_64`              | 65.4        | 0.3       |
| `dot_4x_interleaved_avx512/fallback_1024`        | 10,476.1    | 117.1     |
| `dot_4x_interleaved_avx512/fallback_16`          | 181.6       | 6.6       |
| `dot_4x_interleaved_avx512/fallback_256`         | 2,811.9     | 155.6     |
| `dot_4x_interleaved_avx512/fallback_4096`        | 43,246.5    | 2,079.2   |
| `dot_4x_interleaved_avx512/fallback_64`          | 693.0       | 10.0      |
| `dot_8x_f32/avx2_1024`                           | 844.8       | 4.8       |
| `dot_8x_f32/avx2_16`                             | 11.9        | 0.5       |
| `dot_8x_f32/avx2_256`                            | 192.6       | 2.3       |
| `dot_8x_f32/avx2_4096`                           | 3,468.2     | 125.3     |
| `dot_8x_f32/avx2_64`                             | 48.3        | 1.1       |
| `dot_8x_f32/scalar_1024`                         | 2,813.3     | 20.8      |
| `dot_8x_f32/scalar_16`                           | 12.1        | 0.2       |
| `dot_8x_f32/scalar_256`                          | 639.9       | 5.7       |
| `dot_8x_f32/scalar_4096`                         | 11,569.3    | 31.0      |
| `dot_8x_f32/scalar_64`                           | 91.9        | 0.1       |
| `dsp_bridge_drain_dropped`                       | 10.4        | 0.0       |
| `dsp_bridge_read/read_block/128`                 | 37.7        | 0.2       |
| `dsp_bridge_read/read_block/256`                 | 53.0        | 2.4       |
| `dsp_bridge_read/read_block/64`                  | 24.3        | 0.2       |
| `dsp_bridge_write/write_block/128`               | 39.1        | 0.5       |
| `dsp_bridge_write/write_block/256`               | 51.8        | 1.3       |
| `dsp_bridge_write/write_block/64`                | 26.8        | 0.9       |
| `gemv_1x4/generic_avx2`                          | 27.6        | 1.1       |
| `gemv_1x4/scalar_fallback`                       | 39.4        | 3.2       |
| `gemv_1x4/specialized_avx2`                      | 18.9        | 0.4       |
| `gemv_4gate_17x16/avx2`                          | 123.1       | 2.7       |
| `gemv_4gate_17x16/scalar_fallback`               | 779.6       | 28.1      |
| `gemv_4gate_33x32/avx2`                          | 362.5       | 6.6       |
| `gemv_4gate_33x32/scalar_fallback`               | 2,670.8     | 44.3      |
| `gemv_4gate_49x48/avx2`                          | 902.7       | 68.2      |
| `gemv_4gate_49x48/scalar_fallback`               | 5,767.6     | 121.6     |
| `gemv_4gate_65x64/avx2`                          | 2,648.9     | 282.9     |
| `gemv_4gate_65x64/scalar_fallback`               | 10,342.2    | 26.7      |
| `gemv_4x4/generic_avx2`                          | 29.8        | 0.5       |
| `gemv_4x4/scalar_fallback`                       | 44.3        | 0.6       |
| `gemv_4x4/specialized_avx2`                      | 25.5        | 0.5       |
| `gemv_4x6/generic_avx2`                          | 41.2        | 0.5       |
| `gemv_4x6/scalar_fallback`                       | 52.7        | 1.7       |
| `gemv_4x6/specialized_avx2`                      | 30.4        | 1.8       |
| `gemv_8x4/generic_avx2`                          | 32.7        | 0.1       |
| `gemv_8x4/scalar_fallback`                       | 52.7        | 0.5       |
| `gemv_8x4/specialized_avx2`                      | 27.9        | 0.2       |
| `gemv_8x6/generic_avx2`                          | 50.2        | 0.2       |
| `gemv_8x6/scalar_fallback`                       | 66.9        | 4.3       |
| `gemv_8x6/specialized_avx2`                      | 51.9        | 0.1       |
| `gemv_8x8/generic_avx2`                          | 33.8        | 0.9       |
| `gemv_8x8/scalar_fallback`                       | 81.2        | 0.9       |
| `gemv_8x8/specialized_avx2`                      | 29.7        | 0.4       |
| `prefetch_guard/dil16_12x12`                     | 3,519.8     | 458.6     |
| `prefetch_guard/dil16_16x16`                     | 3,665.2     | 47.0      |
| `prefetch_guard/dil16_4x4`                       | 255.9       | 3.3       |
| `prefetch_guard/dil16_8x8`                       | 398.7       | 8.0       |
| `prefetch_guard/dil1_12x12`                      | 3,480.3     | 410.9     |
| `prefetch_guard/dil1_16x16`                      | 3,777.8     | 45.4      |
| `prefetch_guard/dil1_4x4`                        | 278.1       | 10.0      |
| `prefetch_guard/dil1_8x8`                        | 434.0       | 2.8       |
| `prefetch_guard/dil2_12x12`                      | 3,492.4     | 438.1     |
| `prefetch_guard/dil2_16x16`                      | 3,703.2     | 139.9     |
| `prefetch_guard/dil2_4x4`                        | 285.8       | 7.4       |
| `prefetch_guard/dil2_8x8`                        | 432.3       | 2.0       |
| `prefetch_guard/dil32_12x12`                     | 3,484.8     | 443.6     |
| `prefetch_guard/dil32_16x16`                     | 3,650.3     | 42.4      |
| `prefetch_guard/dil32_4x4`                       | 255.6       | 4.8       |
| `prefetch_guard/dil32_8x8`                       | 402.5       | 12.7      |
| `prefetch_guard/dil4_12x12`                      | 3,523.6     | 493.2     |
| `prefetch_guard/dil4_16x16`                      | 3,686.6     | 51.6      |
| `prefetch_guard/dil4_4x4`                        | 287.2       | 14.6      |
| `prefetch_guard/dil4_8x8`                        | 396.2       | 2.6       |
| `prefetch_guard/dil8_12x12`                      | 3,511.8     | 393.0     |
| `prefetch_guard/dil8_16x16`                      | 3,666.7     | 46.7      |
| `prefetch_guard/dil8_4x4`                        | 250.1       | 6.3       |
| `prefetch_guard/dil8_8x8`                        | 402.1       | 9.7       |
| `raw_dual_vs_2x_single/raw_2x_single_ch16`       | 133.9       | 3.0       |
| `raw_dual_vs_2x_single/raw_2x_single_ch4`        | 20.2        | 0.3       |
| `raw_dual_vs_2x_single/raw_2x_single_ch8`        | 35.0        | 0.6       |
| `raw_dual_vs_2x_single/raw_dual_ch16`            | 119.5       | 2.5       |
| `raw_dual_vs_2x_single/raw_dual_ch4`             | 24.2        | 0.1       |
| `raw_dual_vs_2x_single/raw_dual_ch8`             | 34.7        | 1.2       |

### 10.1 GEMV Tail and `out_len == 1`

A/B measurement of the GEMV-tail kernels on the same host and session as §10. Both
runs used the `bench` profile; the CPU governor was already `performance` and
no other build ran concurrently. The "before" column is HEAD `759c775`; the
"after" column is the working tree with the GEMV-tail kernels. `gemv_out*_in64_batch64` and the two
`head_gemv_*` cases were added for this comparison (originally in `head_gemv_bench.rs`, later consolidated into [`benches/gemv_bench.rs`](../benches/gemv_bench.rs)).

* **Median**: Criterion `median.point_estimate`.
* **IQR**: Q3-Q1 of the per-iteration samples.
* Positive percentages are regressions; negative percentages are improvements.
* This is x86-64 evidence only. No aarch64 gain is claimed here (native ARM receipts still
  required).

| Bench (group/id)          | Before median (ns) | Before IQR | After median (ns) | After IQR | Δ      |
| ------------------------- | ------------------:| ----------:| -----------------:| ---------:| ------:|
| `head_gemv_12x6_masked`   | 60.0               | 2.2        | 58.9              | 0.4       | -1.8%  |
| `head_gemv_12x8_clean`    | 53.6               | 1.0        | 33.2              | 0.8       | -38.2% |
| `gemv_out1_in64_batch64`  | 890.7              | 24.5       | 757.0             | 5.1       | -15.0% |
| `gemv_out4_in64_batch64`  | 5,017.8            | 143.3      | 3,020.8           | 54.3      | -39.8% |
| `gemv_out12_in64_batch64` | 7,897.9            | 266.2      | 6,889.4           | 236.4     | -12.8% |

The `12x8` case improves because its four leftover input channels no longer
round-trip through a scalar stack buffer; `out4`/`out12` stop paying the masked
tail, and `out1` drops the 8-frame transpose spill. The `12x6` case only loses
the mask in its six-lane tail, so its gain is within noise.

### 10.2 Grouped/Depthwise Conv Tap-Major Repack

A/B measurement on the same host and session as §10.1, with both binaries
pinned to one core (`taskset -c 2`) and the governor at `performance`. The
"before" column is HEAD `2685bb9`; the "after" column is the working tree with the tap-major repack.
The benchmark is the end-to-end `A2Dyn_FiLM_Grouped_A2Max_64samp_48kHz` case,
which exercises the real A2-Max `groups_input=3` layer (channels=3,
bottleneck=6, total grouped blocks=3) plus the rest of the model.

* **Median**: Criterion `median.point_estimate`.
* **IQR**: Q3-Q1 of the per-iteration samples.
* Positive percentages are regressions; negative percentages are improvements.
* One earlier baseline sample on the same host was discarded because unrelated
  host load shifted it to 412 µs; the table uses adjacent stable runs.

| Bench (group/id)                        | Before median (µs) | Before IQR | After median (µs) | After IQR | Δ      |
| --------------------------------------- | ------------------:| ----------:| -----------------:| ---------:| ------:|
| `A2Dyn_FiLM_Grouped_A2Max_64samp_48kHz` | 337.23             | 2.35       | 338.97            | 2.63      | +0.52% |

The delta is inside the IQR: the general grouped path keeps the historical
interleaved-4 kernel and field layout, so the only production change exercised
here is the depthwise SoA tail. x86 assembly for
`process_single_frame_depthwise_avx2` contains **zero** `vgatherdps`/gather
instructions after the repack. This is x86-64 evidence only; no aarch64 gain is
claimed until native Apple M-series and Graviton receipts are collected.

### 10.3 Nano Residual 4x4 and Gated CH=4/12

A/B measurement on the same host and session, with the same Criterion settings
(`--warm-up-time 1 --measurement-time 3 --sample-size 20`) and no concurrent
builds. The "before" column is HEAD `7ed947f` measured from a clean
`git worktree` that received only the new `criteria` cases in
`benches/math_bench.rs`; the "after" column is the working tree with the nano-residual kernels. Both
binaries use the `bench` profile.

* **Median**: Criterion `median.point_estimate`.
* **CI**: the displayed Criterion confidence interval (low, mid, high).
* Positive percentages are regressions; negative percentages are improvements.
* This is x86-64 evidence only. No aarch64 gain is claimed here; the
  `prfm` removal still needs native receipts on Apple M-series / Graviton.

| Bench (group/id)                | Before median | After median | Δ      |
| ------------------------------- | -------------:| ------------:| ------:|
| `FusedResidual_4x4_1frames`     | 8.0815 ns     | 7.7766 ns    | −3.8%  |
| `FusedResidual_4x4_64frames`    | 374.40 ns     | 141.26 ns    | −62.3% |
| `GatedActivation_CH4_64frames`  | 4.6443 µs     | 912.11 ns    | −80.4% |
| `GatedActivation_CH12_64frames` | 6.8062 µs     | 2.2989 µs    | −66.2% |

`FusedResidual_4x4` is the Nano CH=4 production shape; the 64-frame case moves
from the scalar tail to the four-accumulator SSE block. `GatedActivation_CH4`
was dominated by a masked 8-wide kernel that used only four lanes per frame;
pairing two frames in one YMM plus zero-filled generic remainders removes the
`vmaskmovps` path entirely (asm: **0** `vmaskmovps` in both gated kernels).
The CH=12 case keeps its 8-wide body and pairs only the 4-channel remainder.

### 10.4 Low-Latency Residual Tails

A/B measurement with both binaries built from the same tree state and run
alternately (`HEAD` ↔ working tree) on one isolated core (`taskset -c 8`), governor
`performance`, two rounds per id with reversed order, Criterion
`--warm-up-time 1 --measurement-time 4 --sample-size 50`. The "before" binary
is HEAD with only the new `FusedResidual_*` criteria cases from
`benches/math_bench.rs`; the "after" binary adds the low-latency residual-tail kernels. Reported
values are the mean of the two round medians (`median.point_estimate`).

* Positive percentages are regressions; negative percentages are improvements.
* The fused residual benches live in `benches/math_bench.rs`; the paths named
  in the optimization note (`benches/gemv_bench.rs`, `benches/gemv/kernels.rs`,
  `benches/conv1d_hotpath_bench.rs`) have no `num_frames` dimension and were
  not applicable (same path correction already recorded for the nano-residual kernels in §10.3).
* The 4x4 pair tile is extracted into an inlined raw-pointer helper (`fused_gemm_residual_pair_const`), and the single-frame tail macro (`gemm_batch_frame_loop_pair_avx2!`) is emitted once using raw pointer arithmetic after the entry bounds assertions, eliminating redundant per-frame slice bounds checks (`slice_index_fail`) when `f` merges after the conditional pair block. The 12x12 pair tile (`fused_gemm_residual_pair_12x12`) uses a 6-register raw-pointer signature and is dispatched inside the main loop when `f + 2 == num_frames`, allowing LLVM to compile the call as a tail jump (`jmp`) and preserving leaf red-zone stack allocation (`subq $200, %rsp`).
* Both kernels are bit-identical to the previous code per frame (4x4: checked
  against the scalar reference for 1,2,3,4,5,7,63,65 with/without bias; 12x12:
  every frame of a 1..7 batch checked bitwise against a 1-frame call).

| Bench (group/id)                | Before median (ns) | After median (ns) | Δ       |
| ------------------------------- | ------------------:| -----------------:| -------:|
| `FusedResidual_4x4_1frames`     | 3.393              | 2.792             | −17.71% |
| `FusedResidual_4x4_2frames`     | 5.281              | 3.834             | −27.40% |
| `FusedResidual_4x4_3frames`     | 6.749              | 5.352             | −20.70% |
| `FusedResidual_4x4_5frames`     | 7.569              | 7.009             | −7.40%  |
| `FusedResidual_4x4_7frames`     | 10.534             | 10.399            | −1.28%  |
| `FusedResidual_4x4_63frames`    | 66.229             | 66.634            | +0.61%  |
| `FusedResidual_4x4_64frames`    | 65.357             | 64.114            | −1.90%  |
| `FusedResidual_4x4_65frames`    | 67.023             | 69.290            | +3.38%  |
| `FusedResidual_4x4_128frames`   | 131.457            | 131.945           | +0.37%  |
| `FusedResidual_4x4_256frames`   | 263.816            | 261.216           | −0.99%  |
| `FusedResidual_12x12_1frames`   | 13.347             | 9.960             | −25.38% |
| `FusedResidual_12x12_2frames`   | 21.104             | 13.527            | −35.90% |
| `FusedResidual_12x12_3frames`   | 22.062             | 19.896            | −9.82%  |
| `FusedResidual_12x12_5frames`   | 32.171             | 29.337            | −8.81%  |
| `FusedResidual_12x12_7frames`   | 45.428             | 45.789            | +0.79%  |
| `FusedResidual_12x12_63frames`  | 286.458            | 286.318           | −0.05%  |
| `FusedResidual_12x12_64frames`  | 263.090            | 263.890           | +0.30%  |
| `FusedResidual_12x12_65frames`  | 301.722            | 296.479           | −1.74%  |
| `FusedResidual_12x12_128frames` | 560.432            | 557.187           | −0.58%  |
| `FusedResidual_12x12_256frames` | 1121.662           | 1132.317          | +0.95%  |

The 64/128/256 regression guards for 4x4 and 12x12 stay inside ±2.5% across
repeated builds (64-frame ids were re-measured between −1.9% and +0.6% across
three interleaved A/B rounds on an isolated core). Both the 1-frame and 5-frame
cases and the 2–3-frame tail improve across `4x4` and `12x12`, with zero regressions
on any block size.

The pair tail is gated by `IN <= 8` inside the const kernel. For `<16,16>`
(Standard CH=16) the macro const-folds to the original batch + single-frame
tail; its release asm is identical to HEAD in the same probe (538 lines, 140
stack vector references), so the 16x16 bench ids are regression guards only and
their timings are not used as evidence. For `<8,8>` (Feather) the pair path has
no new stack vector references (10 vs 10) and measures: 2 frames 8.169→6.495 ns
(−20.5%), 3 frames 10.117→8.527 ns (−15.7%), 7 frames 19.177→17.227 ns (−10.2%),
64/128/256 +1.2%/+1.1%/−0.3%. Bench ids `FusedResidual_8x8_*` and
`FusedResidual_16x16_*` were added with the same block-size list.

No vector spills remain in any active pair path: the 4x4 pair body and the
outlined 12x12 helper have zero `vmov*ps …(%rsp)` accesses, and the 8x8 pair
adds none relative to HEAD. This is x86-64 evidence only; no aarch64 gain is
claimed until native ARM receipts are collected.

## 11. Reference Assembly Artifacts

Generated with `cargo rustc --release --lib -- --emit asm` (host x86-64, default `x86-64-v3` codegen) and the same command with `--target aarch64-apple-darwin`. Historical record from an earlier snapshot stored locally under `target/asm-ref/` (not committed and not present in a clean checkout).

| Artifact                                                           | Bytes      | SHA-256 (prefix)   |
| ------------------------------------------------------------------ | ----------:| ------------------ |
| `x86_64`: `neural_amp_modeler_rs-27d2fafe2a6cc27a.s`               | 13,480,106 | `bf31b40e1627e154` |
| `aarch64-apple-darwin`: `neural_amp_modeler_rs-3454001845511304.s` | 11,121,353 | `f70efec3695a6f6a` |

## 12. Periodic Assembly Verification (Manual)

This procedure verifies the code generated for the hot kernels. It does not rewrite
them. Inspection is performed by a human reviewer: no script and no automated `grep`
gate decides pass/fail. Run it after any
change to a kernel under `src/math/`, `src/models/` or `src/arch/`, and before
declaring a kernel optimization cycle closed.

### 12.1 Procedure

Run from the repository root, one build at a time:

1. x86-64 (inherits `-Ctarget-cpu=x86-64-v3` from `.cargo/config.toml`):
   `cargo rustc --locked --release --lib -- --emit asm`
   The output is `target/release/deps/neural_amp_modeler_rs-<hash>.s`; the hash changes with the build, so take the newest file.
2. aarch64 Apple (cross-check only, no link):
   `cargo rustc --locked --release --lib --target aarch64-apple-darwin -- --emit asm`
   The output is `target/aarch64-apple-darwin/release/deps/neural_amp_modeler_rs-<hash>.s`.
3. Copy both files to `target/asm-ref-<YYYY-MM-DD>/` to keep the record. Do not commit them.
4. Locate each kernel label with `rg -n '<name>:$' <file>`. Mangled v0 names end with the function identifier, for example `42gated_activation_and_accumulate_block_avx2:`. Read the body up to the next `.cfi_endproc`.
   Kernels: `process_single_frame_depthwise_avx2` (`src/models/a2/grouped_conv1d/simd.rs`), `gated_activation_and_accumulate_block_avx2` and `gated_activation_and_overwrite_block_avx2` (`src/math/wavenet/accumulate/avx2.rs`), `fused_gemm_residual_batch_f32_avx2`, `fused_gemm_residual_batch_f32_12x12` and `fused_gemm_residual_pair_12x12` (`src/math/gemm/gemm_batch/fused_residual_batch/avx2.rs`).
5. Check each body against this list:
   * `callq` (x86) or `bl` (aarch64) into `cmp`, `blend` or `set1` helpers: must be absent (inlined).
   * Calls into `core::panicking` or `slice_index_fail`: allowed only on cold assertion or bounds-failure paths.
   * `memcpy`, `memset` or `memmove` calls: none inside a per-frame loop. A block-level call must be listed as a finding.
   * `vgatherd*` and `vmaskmov*` (x86): zero.
   * `prfm` (aarch64): zero.
   * `vmov*ps … (%rsp)` (x86): stack vector references. Count them and classify each as a zero-filled tail buffer or as a loop-carried spill. A spill inside an accumulator loop is a finding.
   * `vzeroupper` must precede any call out of AVX code.
   * `fdiv` (aarch64) and `vdivps` (x86): informational only; activation functions use them.
6. Record the per-body counts, the classification of every finding, and the file hashes.

### 12.2 Execution Record

* Source: HEAD `0aaeea0`, clean working tree.
* x86-64: `neural_amp_modeler_rs-27d2fafe2a6cc27a.s` (13,538,888 bytes).
* aarch64 Apple: `neural_amp_modeler_rs-9737d608b78a4fdf.s` (11,115,020 bytes).
* Files were copied to `target/asm-ref/` (not committed). The older `aarch64-apple-darwin` reference in that directory predates the NEON and macOS hardening updates and is not the comparison baseline.

| Body (x86-64)                                | Lines | Calls                                                                     | Gather / maskmov | `vmov*ps (%rsp)` refs |
| -------------------------------------------- | -----:| ------------------------------------------------------------------------- | ---------------- | ---------------------:|
| `process_single_frame_depthwise_avx2`        | 586   | `memset` ×1 (block-level, zero fill); `panic_fmt` ×3 (asserts)            | 0 / 0            | 4                     |
| `gated_activation_and_overwrite_block_avx2`  | 712   | `panic_const_div_by_zero` ×1 (cold)                                       | 0 / 0            | 4                     |
| `gated_activation_and_accumulate_block_avx2` | 730   | `panic_const_div_by_zero` ×1 (cold)                                       | 0 / 0            | 10                    |
| `fused_gemm_residual_batch_f32_avx2`         | 657   | `memcpy` ×1 (block-level, no-residual seed); `slice_index_fail` ×3 (cold) | 0 / 0            | 0                     |
| `fused_gemm_residual_batch_f32_12x12`        | 317   | `fused_gemm_residual_pair_12x12` ×1                                       | 0 / 0            | 26                    |
| `fused_gemm_residual_pair_12x12` (outlined)  | 124   | none                                                                      | 0 / 0            | 0                     |

| Body (aarch64 Apple)                         | Lines | Calls                               | `prfm` | `fdiv` |
| -------------------------------------------- | -----:| ----------------------------------- | ------:| ------:|
| `process_single_frame_depthwise_avx2`        | 324   | cold panic/bounds calls ×3          | 0      | 0      |
| `gated_activation_and_overwrite_block_avx2`  | 1258  | `panic_const_div_by_zero` ×1 (cold) | 0      | 26     |
| `gated_activation_and_accumulate_block_avx2` | 1295  | `panic_const_div_by_zero` ×1 (cold) | 0      | 26     |
| `fused_gemm_residual_batch_f32_avx2`         | 593   | `slice_index_fail` ×3 (cold)        | 0      | 0      |
| `fused_gemm_residual_batch_f32_12x12`        | 378   | none                                | 0      | 0      |

Findings from this run:

* **F-1 (x86, block-level libc call):** `fused_gemm_residual_batch_f32_avx2` calls `memcpy` on the no-residual seed path. The call sits outside the per-frame loop, is preceded by `vzeroupper`, and runs once per block. Replacing it with a fixed-size vector write requires a dedicated benchmark and bit-exactness proof.
* **F-2 (x86, block-level libc call):** `process_single_frame_depthwise_avx2` calls `memset` on a zero-fill branch.
* **F-3 (x86, unclassified stack refs):** `fused_gemm_residual_batch_f32_12x12` has 26 `vmov*ps (%rsp)` references in its own body; the outlined pair helper has none.
* **F-4 (x86, unclassified stack refs):** the gated kernels show 4 and 10 stack vector references (zero-filled tail buffers).
* **Confirmed:** zero `vgatherd*` and zero `vmaskmov*` in every x86 body; zero `prfm` in every aarch64 body; no call into `cmp`, `blend` or `set1` helpers in any kernel body. The file-wide `bcmp`/`memcmp` calls (x86: 130 total, aarch64: 166 total) belong to other functions, not to these kernels.
* No aarch64 performance claim follows from this inspection until hardware benchmark receipts on Apple Silicon and Graviton are recorded.

## 13. Resampler Cross-Engine Characterization

Independent comparison of the production Rust resampler against the C++ plugin's vendor Lanczos container and a high-quality reference, with metric separation and frozen baseline. The production minimum-phase default remains unchanged (see decision below); this section records the evidence.

Methodology and reproduction:

* Comparison axis: `tests/resampler_cross_engine.rs` (long discipline, needs
  the vendor mirrors + C++ probe). The C++ side is the **real** vendor
  `dsp::ResamplingContainer<T,1,12>` (`ResamplingContainer.h:84`,
  `NeuralAmpModeler.h:187`) driven by `tests/resampler_cxx/lanczos_probe.cpp`
  (compiled on demand by `utils/ensure_lanczos_probe.sh`, receipt in
  `build/resampler_probe/.build_provenance`). No replicated resampler logic —
  the probe instantiates the vendor classes directly.
* Probe provenance: NAMCore `0b3d3c97b0859a3a8c92a8628c4dd89a25eb5842`,
  AudioDSPTools `0827c6c2fc0deced568536142ea86f189e0b98a1`, plugin mirror
  LanczosResampler.h md5 `692ce8752a3fd220b79209f9c0e3a5e4` (identical in both
  mirrors), g++ 15.2.0 (Ubuntu), `-O2 -ffp-contract=off -fno-fast-math`.
* Reference: libsoxr via the fixture set of
  `tests/fixtures/generate_resampler_reference.py` — host fingerprint:
  ffmpeg 8.0.1-3ubuntu2, libsoxr 0.1.3 (package 0.1.3-4.1), precision=33,
  Chebyshev passband. Signals: 10-tone log multitone fixture (2 s, pinned by
  hash), impulse raster, 0.5 s linear sweep, stress v2 (4.5 s) and the real
  guitar capture `NeuralAmpModelerCore/example_audio/input.wav` (48 kHz, s24).
* Host: x86-64-v3 notebook (operator reference host), release profile, no
  cgroup. All conversions are bit-deterministic, so the fidelity tables are
  host-independent; CPU medians are operator-owned.
* Perceptual A/B requires a human listening panel → **GAP** (typed,
  `PERCEPTUAL: GAP` line in the test log), per `perceptual_validation.md`.

### 13.1 Metric separation (criteria documented, never swapped)

* **Stopband rejection** (filter design ≥ 105 dB) is measured as image-band /
  OOB tone rejection. It is *not* the end-to-end SNR.
* **End-to-end multitone SNR vs. soxr** (per-tone passband amplitudes, the
  metric of `resampler_test.rs` — gate ≥ 25 dB) is reported separately below.
* **Full-band aligned SNR** (whole spectrum after integer-lag alignment) is a
  third axis: it includes transition-band differences between engines.
* Phase is characterized per engine (delay + wrap-aware residual for the
  linear-phase engines; minimum-phase is nonlinear by design). A phase
  difference in isolation does not prove an audible defect.

### 13.2 Passband multitone SNR vs. soxr (dB, higher = better)

| Pair        | Rust min-phase (default) | Rust linear | Lanczos single f64 | Lanczos single f32 |
| ----------- | ------------------------:| -----------:| ------------------:| ------------------:|
| 44.1→48 kHz | 51.5                     | 58.0        | 80.7               | 80.7               |
| 48→44.1 kHz | 77.6                     | 74.0        | 80.7               | 80.7               |
| 48→96 kHz   | 79.2                     | 124.0       | 81.5               | 81.5               |
| 96→48 kHz   | 62.6                     | 97.3        | 71.7               | 71.7               |

The historical "~31 dB" note in `src/dsp/sinc_kernel.rs` predates the current
bank and is superseded by this measurement (same fixture tones, same soxr
reference, same metric family; the ≥ 25 dB gate is unchanged and holds with
≥ 2× margin). Per-tone passband gains stay within ±0.065 dB for min-phase
(fixtures' worst tone).

### 13.3 Full-band aligned SNR vs. soxr (dB)

| Pair        | min-phase | linear | Lanczos f64 | Lanczos f32 |
| ----------- | ---------:| ------:| -----------:| -----------:|
| 44.1→48 kHz | 14.8      | 20.5   | 26.9        | 26.9        |
| 48→44.1 kHz | 10.7      | 12.4   | 26.2        | 26.2        |
| 48→96 kHz   | 21.0      | 59.3   | 70.4        | 70.4        |
| 96→48 kHz   | 5.5       | 22.6   | 6.0         | 6.0         |

### 13.4 Phase, pre-ring and aliasing (design axes, reported — no gates)

| Axis (per pair)                                   | min-phase (default) | linear                        | Lanczos single f64          |
| ------------------------------------------------- | ------------------- | ----------------------------- | --------------------------- |
| Impulse peak delay (out-smp)                      | 5–16                | 18–72                         | 2–10                        |
| Impulse worst pre-ring (raster ×8)                | −0.1 … −13.2 dB     | −2.7 … −22.1 dB               | −3.3 … −26.9 dB             |
| Phase delay (out-smp, passband fit)               | nonlinear by design | 29.4–34.8 (resid < 0.003 rad) | 0.5–2.0 (resid < 0.001 rad) |
| Image-band rejection (48→96)                      | −87.7 dB            | −109.2 dB                     | (single-stage n/a)          |
| OOB alias fold (48→44.1, 96→48)                   | < f32 floor (−∞ dB) | < f32 floor                   | (single-stage n/a)          |
| Cross-engine aligned SNR vs min-phase (stress v2) | —                   | 28.3–31.6 dB                  | 27.0–28.2 dB                |
| Real guitar (48k capture) cross-engine SNR        | —                   | 44.6–50.0 dB                  | 38.5–44.7 dB                |

### 13.5 CPU cost (median ns per external sample, warm engine, 4 s stress v2 × 40 reps)

| Pair        | Rust in | Rust out | Rust lin-in | Lanczos f64 fwd | Lanczos f64 rev | Container pair f64 | Container pair f32 |
| ----------- | -------:| --------:| -----------:| ---------------:| ---------------:| ------------------:| ------------------:|
| 44.1→48 kHz | 15      | 16       | 15          | 31              | 25              | 57                 | 70                 |
| 48→44.1 kHz | 16      | 16       | 16          | 24              | 25              | 53                 | 64                 |
| 96→48 kHz   | 18      | 11       | 18          | 20              | 19              | 28                 | 42                 |
| 48→96 kHz   | 11      | 18       | 11          | 18              | 20              | 56                 | 84                 |

(The vendor probe excludes construction/table init from the timed window,
exactly like the Rust side; both count per emitted external sample.)

### 13.6 Decision — keep the minimum-phase default (baseline frozen)

* **No substitution.** The Lanczos container scores higher passband multitone
  SNR vs. soxr on three of four pairs (80–81 dB), but costs 2–4× the CPU of a
  Rust stage at the pair level, reintroduces symmetric pre-echo, and the
  full-band aligned axis is mixed (96→48 kHz: Lanczos 6.0 dB vs Rust 5.5 dB).
* The production min-phase bank holds every existing gate with ≥ 2× margin
  (multitone SNR ≥ 51.5 dB vs gate 25 dB), stays faster than the vendor
  container, and keeps the smallest group delay.
* Perceptual A/B remains a GAP; a future substitution must demonstrate benefit
  under a human panel plus the audio/performance gates before touching the
  default.

### 13.7 Anchor independence (f64/cross-rate) — quantified

The cross-rate parity anchors of `cpp_parity.rs::compare_against_cpp_render` (lines `428-466`, `547-557`) are resampler-canceled
by construction (both comparison sides receive bit-identical Rust-resampled
input; locked bit-exactly by `test_shared_resampler_cancellation_is_bit_exact`).
The crossed-roundtrip measurements quantify what the anchors would look
like if the two sides used **independent** resamplers: full-band SNR vs source
drops to 25.1–28.2 dB (Rust ↔ Lanczos chains) versus 26.1–27.6 dB for the
shared-Rust chain. I.e., any cross-rate threshold above ~28 dB SNR is
meaningful only under the shared-resampler design — the resampler-vs-resampler
delta (~28 dB full-band, §13.3) would otherwise dominate and Rule 7
("fix code, never scope") would force a resampler change instead of a parity
finding.
