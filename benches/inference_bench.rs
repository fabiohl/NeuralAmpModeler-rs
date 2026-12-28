// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Fábio Henrique de Lima Silva (fhl.bsb@gmail.com) All rights reserved.

//! End-to-end neural network inference latency benchmarks for the NeuralAmpModeler-rs engine.
//!
//! Measures the processing time of 1 DSP block (64 samples at 48 kHz = 1.33 ms
//! deadline) for WaveNet, LSTM, A2, ConvNet, and Linear neural networks.
//!
//! ## Available benchmarks
//!
//! | ID                                      | Description                             | Practical context                        |
//! | --------------------------------------- | --------------------------------------- | ---------------------------------------- |
//! | `WaveNet_Standard_CH16_64samp_48kHz`    | Complete WaveNet Standard inference     | ~284 KB model, 10+10 dilated layers      |
//! | `LSTM_2x16_64samp_48kHz`                | LSTM 2 layers × 16 hidden inference     | Heaviest supported recurrent network     |
//! | `A2Full_CH8_64samp_48kHz`               | A2-Full (CH=8) inference                | AVX2 col-major T=4 broadcast-FMA         |
//! | `A2Lite_CH3_64samp_48kHz`               | A2-Lite (CH=3) inference                | f32 col-major/interleaved, CPU-efficient |
//! | `WaveNet_Dynamic_CH5_64samp_48kHz`      | WaveNet Dynamic free-geom inference     | Fallback for non-cataloged WaveNet geom  |
//! | `LSTM_Dynamic_1x7_64samp_48kHz`         | LSTM Dynamic 1×7 inference              | Fallback for non-cataloged LSTM geom     |
//! | `ConvNet_Model_64samp_48kHz`            | ConvNet end-to-end model inference      | Full pipeline: 1 block CH=8, K=2, dilations [1..32] |
//! | `A2Dyn_Gated_64samp_48kHz`              | A2 Dynamic CH=4 gated inference         | Fallback for non-cataloged A2 geom       |
//! | `A2Dyn_CondDsp_CH4_64samp_48kHz`        | A2 Dynamic CH=4 + condition_dsp (control) | Control twin of the grouped-FiLM target |
//! | `A2Dyn_FiLM_Grouped_CH4_64samp_48kHz`   | A2 Dynamic CH=4 + grouped FiLM (G2×8)   | Grouped-FiLM hot path, 8 slots / layer   |
//! | `A2Dyn_FiLM_Dense_CH8_64samp_48kHz`     | A2 Dynamic Full (CH=8) + dense FiLM     | FiLM cost at full dimensions (groups=1)  |
//! | `A2Dyn_FiLM_Dense_CH3_64samp_48kHz`     | A2 Dynamic Lite (CH=3) + dense FiLM     | FiLM cost at lite dimensions (groups=1)  |
//! | `A2Dyn_FiLM_Grouped_A2Max_64samp_48kHz` | A2-Max flagship: grouped FiLM + cascade | Grouped FiLM + last-layer residual path  |
//! | `A2Dyn_Ungated_Cond2_CH10_{64,128}samp_48kHz` | A2-Dynamic ungated `CH=10`, `cond_size=2` | Multichannel conditioning, 64/128-frame blocks |
//! | `A2Dyn_Ungated_Cond2_CH8_{64,128}samp_48kHz` | A2-Dynamic ungated `CH=8`, `cond_size=2` | Multichannel conditioning, 64/128-frame blocks |
//! | `A2Dyn_FiLM_ActPre_Projected_CH8_64samp_48kHz` | Activation-pre FiLM projection path | Per-block `cond_to_scale_shift` GEMV |
//! | `A2Dyn_FiLM_ActPre_Precomputed_CH8_64samp_48kHz` | Activation-pre FiLM precomputed path | Block-constant scale/shift, GEMV skipped |
//! | `A2_RuntimeWeightUpdate_StaticCH8` | Isolated `update_weights` on `WaveNetA2<8>` | Hypernetwork block budget (#9) |
//! | `A2_RuntimeWeightUpdate_DynCH8` | Isolated `update_weights` on `WaveNetA2Dyn` (`CH=8`) | Hypernetwork block budget (#9) |
//!
//! ## Interpreting the results
//!
//! - The real-time deadline at 48 kHz with a 64-sample buffer is **1.33 ms**.
//! - If any inference benchmark exceeds this deadline, the engine will cause
//!   xruns (buffer underruns) in production with this buffer size.
//! - Every ID encodes the number of samples processed **per iteration**:
//!   `*_{N}samp_48kHz` feeds one `N`-frame block per Criterion iteration. The
//!   A2 block-size benches negotiate `set_max_buffer_size(N)` first, so the
//!   reported time covers all `N` frames (not just the 64-frame default).
//!
//! ## Running
//!
//! ```sh
//! cargo bench --bench inference_bench
//! ```

mod common;

#[path = "inference/wavenet_bench.rs"]
mod wavenet;

#[path = "inference/lstm_bench.rs"]
mod lstm;

#[path = "inference/a2_bench.rs"]
mod a2;

#[path = "inference/misc_bench.rs"]
mod misc;

#[path = "inference/a2_dyn_stage_bench.rs"]
mod a2_dyn_stage;

#[path = "inference/isa_compare_bench.rs"]
mod isa_compare;

use criterion::{criterion_group, criterion_main};

criterion_group!(
    name = benches;
    config = criterion::Criterion::default().sample_size(50).noise_threshold(0.05);
    targets = wavenet::bench_wavenet_standard_process,
    wavenet::bench_wavenet_p10_small_block_sizes,
    wavenet::bench_wavenet_standard_block_sizes,
    lstm::bench_lstm_2x16_process,
    lstm::bench_lstm_2x16_block_sizes,
    lstm::bench_lstm_1x8_comparison,
    lstm::bench_lstm_2x16_comparison,
    lstm::bench_lstm_1x40_process,
    lstm::bench_lstm_2x24_process,
    lstm::bench_lstm_1x40_comparison,
    lstm::bench_lstm_2x24_comparison,
    a2::bench_a2_full_process,
    a2::bench_a2_full_block_sizes,
    a2::bench_a2_lite_process,
    a2::bench_a2_lite_block_sizes,
    wavenet::bench_prewarm_wavenet_standard,
    lstm::bench_prewarm_lstm_2x16,
    a2::bench_prewarm_a2_full,
    a2::bench_prewarm_a2_lite,
    misc::bench_linear_model_dot_product,
    misc::bench_container_crossfade_64samp,
    wavenet::bench_wavenet_dynamic_process,
    misc::bench_lstm_dynamic_process,
    misc::bench_wavenet_a2_dyn_gated_process,
    misc::bench_wavenet_a2_dyn_cond_dsp_process,
    misc::bench_wavenet_a2_dyn_film_grouped_process,
    misc::bench_wavenet_a2_dyn_film_dense_process,
    misc::bench_wavenet_a2_dyn_ungated_cond2_ch10_process,
    misc::bench_wavenet_a2_dyn_ungated_cond2_ch8_process,
    misc::bench_wavenet_a2_dyn_activation_film_precomputed_process,
    misc::bench_a2_runtime_weight_update,
    misc::bench_wavenet_a2_max_film_grouped_process,
    wavenet::bench_wavenet_comparison,
    a2::bench_a2_comparison,
    a2::bench_a2_grouped_conv,
    misc::bench_nondist_models,
    misc::bench_convnet_model_process,
    a2_dyn_stage::bench_a2dyn_stages,
    isa_compare::bench_isa_compare_lstm_2x16,
    isa_compare::bench_isa_compare_lstm_1x16,
    isa_compare::bench_isa_compare_a2_full,
    isa_compare::bench_isa_compare_a2_lite,
    isa_compare::bench_isa_compare_wavenet_standard
);

criterion_main!(benches);
