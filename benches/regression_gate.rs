// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Fábio Henrique de Lima Silva (fhl.bsb@gmail.com) All rights reserved.

//! Performance regression gate — Criterion benches with adequate statistical power
//! for CI regression detection against persisted baselines.
//!
//! ## Running
//!
//! ```sh
//! # Save a baseline (first run, or after verified optimization):
//! taskset -c <isolated-cpu> cargo bench --bench regression_gate -- --save-baseline ci-baseline
//!
//! # CI run: compare against saved baseline, fail on regression:
//! taskset -c <isolated-cpu> cargo bench --bench regression_gate -- --baseline ci-baseline
//! ```
//!
//! ## Bench layout
//!
//! Each bench function loads/initializes the real model fixture or DSP component,
//! warms up, and measures per-block processing time (64 samples).
//! Criterion handles statistical comparison against the saved baseline.
//!
//! ## Model & DSP coverage
//!
//! ### Model Inference Core:
//! - WaveNet: Standard (CH16, Standard + Fast activation), Lite (CH12), Nano (CH4), Condition DSP, Dyn Free
//! - A2: Full (CH8), Lite (CH3), FiLM Full (CH8), Dyn Gated (CH8), Dyn Blended (CH3), Max (CH4)
//! - LSTM: 1x16, 2x24, Dyn 1x7
//! - Linear & Feed-Forward: Direct (RF=4, batched), FFT (RF=2048), ConvNet
//! - Composite: Container Slimmable A2, Sequential Chain (Linear + WaveNet)
//!
//! ### DSP Infrastructure:
//! - Resampler: 44.1 kHz -> 48 kHz, 96 kHz -> 48 kHz (64-sample block, batched)
//! - CabSim: Medium IR (2048 taps, 64-sample block, batched)
//! - Pipeline: Dual-Mono + Stereo CabSim (48 kHz, 64-sample block)
//! - Pipeline: HQ 4xOS (4x oversampling, 48 kHz, 64-sample block)
//! - Pipeline: Adaptive Dynamic (Conservative mode, 48 kHz, 64-sample block)

#[path = "constants.rs"]
mod bench_constants;
#[path = "common.rs"]
mod common;

use bench_constants::DSP_MICRO_BATCH;

use criterion::{Criterion, criterion_group};
use neural_amp_modeler_rs::common::params::AdaptiveComputeMode;
use neural_amp_modeler_rs::common::spsc::RtStatusFlags;
use neural_amp_modeler_rs::dsp::adaptive::{AdaptiveCompute, AdaptiveState};
use neural_amp_modeler_rs::dsp::cabsim::adapter::{CabSimAdapter, CabSimPair};
use neural_amp_modeler_rs::dsp::cabsim::conv::ConvEngine;
use neural_amp_modeler_rs::dsp::gate::{DynamicHysteresis, GateParams};
use neural_amp_modeler_rs::dsp::oversample::{OversampleEngine, OversampleFactor};
use neural_amp_modeler_rs::dsp::pipeline::{
    DspBridge, DspBridgeWriter, DspBuffers, DspPipelineContext, MAX_RESAMP_BUF,
    capture_dsp_pipeline,
};
use neural_amp_modeler_rs::dsp::resampler::NamResampler;
use neural_amp_modeler_rs::math::activations::{
    ActivationPrecision, set_thread_local_activation_precision,
};
use neural_amp_modeler_rs::models::NamModel;

/// Runs a `$block`-sample bench over an already-built model.
///
/// `$model` must evaluate to a `StaticModel`; the output buffer is sized for
/// the model's channel count (ConvNet and Sequential may emit more than one channel).
macro_rules! regression_bench_model_block {
    ($c:expr, $label:expr, $model:expr, $block:expr) => {
        let mut model = $model;
        let out_channels = match &model {
            neural_amp_modeler_rs::models::StaticModel::ConvNet(c) => c.out_channels(),
            neural_amp_modeler_rs::models::StaticModel::Sequential(s) => s.out_channels(),
            _ => 1,
        };
        let input = common::generate_sine_440hz($block);
        let mut output = vec![0.0f32; $block * out_channels];
        $c.bench_function($label, |b| {
            b.iter(|| {
                model.process(
                    std::hint::black_box(&input),
                    std::hint::black_box(&mut output),
                )
            });
        });
    };
}

/// Runs the standard 64-sample block bench over an already-built model.
macro_rules! regression_bench_model {
    ($c:expr, $label:expr, $model:expr) => {
        regression_bench_model_block!($c, $label, $model, 64);
    };
}

/// Loads a required fixture file and benches it via [`regression_bench_model!`].
macro_rules! regression_bench {
    ($c:expr, $label:expr, $file:expr) => {
        regression_bench_model!($c, $label, common::load_and_prewarm_required($file));
    };
}

/// Loads a required fixture file and benches it with a 32-sample low-latency block.
macro_rules! regression_bench_block32 {
    ($c:expr, $label:expr, $file:expr) => {
        regression_bench_model_block!($c, $label, common::load_and_prewarm_required($file), 32);
    };
}

// ── Model Inference Core: Standard Catalog SKUs ──────────────────────────────

fn bench_wavenet_standard(c: &mut Criterion) {
    regression_bench!(c, "RT_WaveNet_Std_CH16", "BossWN-standard.nam");
}

fn bench_wavenet_standard_fast_act(c: &mut Criterion) {
    let _prec = set_thread_local_activation_precision(Some(ActivationPrecision::Fast));
    regression_bench!(c, "RT_WaveNet_Std_CH16_FastAct", "BossWN-standard.nam");
}

fn bench_wavenet_lite(c: &mut Criterion) {
    regression_bench!(c, "RT_WaveNet_Lite_CH12", "BossWN-lite.nam");
}

fn bench_wavenet_nano(c: &mut Criterion) {
    regression_bench!(c, "RT_WaveNet_Nano_CH4", "BossWN-nano.nam");
}

fn bench_a2_full(c: &mut Criterion) {
    regression_bench!(c, "RT_A2_Full_CH8", "wavenet_a2_full.nam");
}

fn bench_a2_lite(c: &mut Criterion) {
    regression_bench!(c, "RT_A2_Lite_CH3", "wavenet_a2_lite.nam");
}

fn bench_a2_film_full(c: &mut Criterion) {
    regression_bench!(c, "RT_A2_FiLM_Full_CH8", "wavenet_a2_film_full.nam");
}

fn bench_lstm_1x16(c: &mut Criterion) {
    regression_bench!(c, "RT_LSTM_1x16", "BossLSTM-1x16.nam");
}

fn bench_lstm_2x24(c: &mut Criterion) {
    regression_bench!(c, "RT_LSTM_2x24", "lstm_2x24.nam");
}

/// Batched by `DSP_MICRO_BATCH` because a single 64-sample RF=4 Direct pass
/// takes ~25 ns (below `latency_floor_us = 0.05`).
fn bench_linear_direct_rf4(c: &mut Criterion) {
    let mut model = common::load_and_prewarm_required("linear_test.nam");
    let input = common::generate_sine_440hz(64);
    let mut output = vec![0.0f32; 64];
    c.bench_function("RT_Linear_Direct_RF4", |b| {
        b.iter(|| {
            for _ in 0..DSP_MICRO_BATCH {
                model.process(
                    std::hint::black_box(&input),
                    std::hint::black_box(&mut output),
                );
            }
        });
    });
}

/// Synthetic RF=2048 Linear model: `LinearImplementation::Auto` resolves to
/// `LinearMode::Fft`, so this target measures the partitioned-FFT production
/// path (unlike the RF=4 Direct target, which never constructs FFT state).
fn bench_linear_fft_rf2048(c: &mut Criterion) {
    regression_bench_model!(
        c,
        "RT_Linear_Fft_RF2048",
        common::load_and_prewarm_linear_fft_rf2048()
    );
}

fn bench_convnet(c: &mut Criterion) {
    regression_bench!(c, "RT_ConvNet", "convnet_test.nam");
}

fn bench_wavenet_condition_dsp(c: &mut Criterion) {
    regression_bench!(c, "RT_WaveNet_ConditionDsp", "wavenet_condition_dsp.nam");
}

// ── Model Inference Core: Dynamic & Composite Models ─────────────────────────

fn bench_wavenet_dyn_free(c: &mut Criterion) {
    regression_bench!(c, "RT_WaveNet_Dyn_Free", "wavenet_dyn_free.nam");
}

fn bench_lstm_dyn_1x7(c: &mut Criterion) {
    regression_bench!(c, "RT_LSTM_Dyn_1x7", "lstm_dyn_test.nam");
}

fn bench_a2_dyn_gated(c: &mut Criterion) {
    regression_bench!(c, "RT_A2_Dyn_Gated_CH8", "a2_dynamic_gated_ch8.nam");
}

fn bench_a2_dyn_blended(c: &mut Criterion) {
    regression_bench!(c, "RT_A2_Dyn_Blended_CH3", "a2_dynamic_blended_ch3.nam");
}

fn bench_a2_max(c: &mut Criterion) {
    regression_bench!(c, "RT_A2_Max_CH4", "wavenet_a2_max.nam");
}

fn bench_container_slimmable_a2(c: &mut Criterion) {
    regression_bench!(c, "RT_Container_Slimmable_A2", "a2_example.nam");
}

fn bench_sequential_chain(c: &mut Criterion) {
    regression_bench!(c, "RT_Sequential_Chain", "sequential_linear_wavenet.nam");
}

// ── Low-Latency Block Coverage (32 samples) ──────────────────────────────────
//
// Separate Criterion group: the 64-sample labels above are the frozen contract
// for `quality-contract_x86_zen3_laptop.json` and must not be renamed or reshaped.

fn bench_block32_wavenet_standard(c: &mut Criterion) {
    regression_bench_block32!(c, "RT_Block32_WaveNet_Standard", "BossWN-standard.nam");
}

fn bench_block32_a2_full(c: &mut Criterion) {
    regression_bench_block32!(c, "RT_Block32_A2_Full", "wavenet_a2_full.nam");
}

fn bench_block32_a2_dyn_gated(c: &mut Criterion) {
    regression_bench_block32!(c, "RT_Block32_A2_Dyn_Gated_CH8", "a2_dynamic_gated_ch8.nam");
}

fn bench_block32_lstm_1x16(c: &mut Criterion) {
    regression_bench_block32!(c, "RT_Block32_LSTM_1x16", "BossLSTM-1x16.nam");
}

// ── DSP Infrastructure ───────────────────────────────────────────────────────

// Sub-µs kernels need batched work per Criterion sample; the batch size is
// the canonical `DSP_MICRO_BATCH` from `benches/constants.rs` (exported to
// `target/bench_constants.env` by `build.rs` for the quality dashboard).

fn bench_dsp_resampler_44k1_to_48k(c: &mut Criterion) {
    let mut rs =
        NamResampler::new(44_100, 48_000).expect("Failed to initialize 44.1k->48k resampler");
    let in_l = common::generate_sine_440hz(64);
    let in_r = common::generate_sine_440hz(64);
    let mut out_l = vec![0.0f32; 128];
    let mut out_r = vec![0.0f32; 128];

    // Prewarm resampler internal delay lines
    for _ in 0..32 {
        rs.process_input(&in_l, &in_r, &mut out_l, &mut out_r);
    }

    c.bench_function("RT_DSP_Resampler_44k1_to_48k", |b| {
        b.iter(|| {
            for _ in 0..DSP_MICRO_BATCH {
                rs.process_input(
                    std::hint::black_box(&in_l),
                    std::hint::black_box(&in_r),
                    std::hint::black_box(&mut out_l),
                    std::hint::black_box(&mut out_r),
                );
            }
        });
    });
}

fn bench_dsp_resampler_96k_to_48k(c: &mut Criterion) {
    let mut rs =
        NamResampler::new(96_000, 48_000).expect("Failed to initialize 96k->48k resampler");
    let in_l = common::generate_sine_440hz(64);
    let in_r = common::generate_sine_440hz(64);
    let mut out_l = vec![0.0f32; 128];
    let mut out_r = vec![0.0f32; 128];

    // Prewarm resampler internal delay lines
    for _ in 0..32 {
        rs.process_input(&in_l, &in_r, &mut out_l, &mut out_r);
    }

    c.bench_function("RT_DSP_Resampler_96k_to_48k", |b| {
        b.iter(|| {
            for _ in 0..DSP_MICRO_BATCH {
                rs.process_input(
                    std::hint::black_box(&in_l),
                    std::hint::black_box(&in_r),
                    std::hint::black_box(&mut out_l),
                    std::hint::black_box(&mut out_r),
                );
            }
        });
    });
}

fn bench_dsp_cabsim_ir_medium(c: &mut Criterion) {
    let ir = common::synth_ir(2048, 440.0, 10.0);
    let mut engine = ConvEngine::new(&ir, 64).expect("CabSim ConvEngine allocation failed");

    let input = common::generate_sine_440hz(64);
    let mut output = vec![0.0f32; 64];

    // Prewarm partitions
    for _ in 0..engine.num_partitions().max(1) {
        engine.process(&input, &mut output, None);
    }

    c.bench_function("RT_DSP_CabSim_IR_Medium", |b| {
        b.iter(|| {
            for _ in 0..DSP_MICRO_BATCH {
                engine.process(
                    std::hint::black_box(&input),
                    std::hint::black_box(&mut output),
                    None,
                );
            }
        });
    });
}

struct PipelineBenchHarness {
    block_size: usize,
    sample_rate: u32,
    opt_model_l: Option<Box<neural_amp_modeler_rs::models::StaticModel>>,
    opt_model_r: Option<Box<neural_amp_modeler_rs::models::StaticModel>>,
    resampler: NamResampler,
    os_engine_l: OversampleEngine,
    os_engine_r: OversampleEngine,
    rt_status: RtStatusFlags,
    bridge: Box<DspBridge>,
    cab_pair: Option<Box<CabSimPair>>,
    resamp_mid_l: Vec<f32>,
    resamp_mid_r: Vec<f32>,
    resamp_out_l: Vec<f32>,
    resamp_out_r: Vec<f32>,
    model_out_l: Vec<f32>,
    model_out_r: Vec<f32>,
    gate_params: GateParams,
    silence_hysteresis: DynamicHysteresis,
    mono_hysteresis: DynamicHysteresis,
    process_mono: bool,
    adaptive: AdaptiveCompute,
    os_buf: Vec<f32>,
    template_in_l: Vec<f32>,
    template_in_r: Vec<f32>,
    samples_l: Vec<f32>,
    samples_r: Vec<f32>,
}

impl PipelineBenchHarness {
    fn new(
        os_factor: OversampleFactor,
        adaptive_mode: AdaptiveComputeMode,
        dual_mono: bool,
        with_cabsim: bool,
    ) -> Self {
        let block_size = 64;
        let sample_rate = 48_000;
        let model_l = common::load_and_prewarm_required("BossWN-standard.nam");
        let opt_model_l = Some(Box::new(model_l));
        let opt_model_r =
            dual_mono.then(|| Box::new(common::load_and_prewarm_required("BossWN-standard.nam")));

        let cab_pair = with_cabsim.then(|| {
            let ir = common::synth_ir(2048, 440.0, 10.0);
            let make_adapter = || {
                let mut engine =
                    ConvEngine::new(&ir, block_size).expect("CabSim ConvEngine allocation failed");
                let dummy_in = common::generate_sine_440hz(block_size);
                let mut dummy_out = vec![0.0f32; block_size];
                for _ in 0..engine.num_partitions().max(1) {
                    engine.process(&dummy_in, &mut dummy_out, None);
                }
                CabSimAdapter::new(Box::new(engine)).expect("CabSimAdapter allocation failed")
            };
            Box::new(CabSimPair::new(
                Box::new(make_adapter()),
                Box::new(make_adapter()),
                sample_rate,
                true,
            ))
        });

        let template_in_l = common::generate_sine_440hz(block_size);
        let template_in_r = if dual_mono {
            template_in_l.iter().map(|&s| -s * 0.9).collect()
        } else {
            template_in_l.clone()
        };

        Self {
            block_size,
            sample_rate,
            opt_model_l,
            opt_model_r,
            resampler: NamResampler::new(sample_rate, sample_rate).expect("Resampler init failed"),
            os_engine_l: OversampleEngine::new(os_factor, MAX_RESAMP_BUF)
                .expect("OS engine init failed"),
            os_engine_r: OversampleEngine::new(os_factor, MAX_RESAMP_BUF)
                .expect("OS engine init failed"),
            rt_status: RtStatusFlags::default(),
            bridge: DspBridge::new_boxed(),
            cab_pair,
            resamp_mid_l: vec![0.0f32; MAX_RESAMP_BUF],
            resamp_mid_r: vec![0.0f32; MAX_RESAMP_BUF],
            resamp_out_l: vec![0.0f32; MAX_RESAMP_BUF],
            resamp_out_r: vec![0.0f32; MAX_RESAMP_BUF],
            model_out_l: vec![0.0f32; MAX_RESAMP_BUF],
            model_out_r: vec![0.0f32; MAX_RESAMP_BUF],
            gate_params: GateParams::default(),
            silence_hysteresis: DynamicHysteresis::new(),
            mono_hysteresis: DynamicHysteresis::new(),
            process_mono: !dual_mono,
            adaptive: AdaptiveCompute::new(adaptive_mode),
            os_buf: vec![0.0f32; MAX_RESAMP_BUF * 6],
            samples_l: template_in_l.clone(),
            samples_r: template_in_r.clone(),
            template_in_l,
            template_in_r,
        }
    }

    #[inline(always)]
    fn run_block(&mut self) {
        self.samples_l.copy_from_slice(&self.template_in_l);
        self.samples_r.copy_from_slice(&self.template_in_r);
        let (os_in_l_slice, rest) = self.os_buf.split_at_mut(MAX_RESAMP_BUF);
        let (os_in_r_slice, rest) = rest.split_at_mut(MAX_RESAMP_BUF);
        let (os_model_l_slice, rest) = rest.split_at_mut(MAX_RESAMP_BUF);
        let (os_model_r_slice, rest) = rest.split_at_mut(MAX_RESAMP_BUF);
        let (crossfade_scratch_l, crossfade_scratch_r) = rest.split_at_mut(MAX_RESAMP_BUF);

        let ctx = DspPipelineContext {
            channel_mode: neural_amp_modeler_rs::loader::ChannelMode::DualMono,
            resampler: &mut self.resampler,
            os_l: &mut self.os_engine_l,
            os_r: &mut self.os_engine_r,
            active_model_l: &mut self.opt_model_l,
            active_model_r: &mut self.opt_model_r,
            input_gain_mult: 1.0,
            output_gain_mult: 1.0,
            gate_params: &self.gate_params,
            silence_hysteresis: &mut self.silence_hysteresis,
            mono_hysteresis: &mut self.mono_hysteresis,
            threshold_open_sq: 0.0,
            threshold_close_sq: 0.0,
            process_mono: &mut self.process_mono,
            rt_status: &self.rt_status,
            adaptive: &mut self.adaptive,
            bridge_writer: unsafe { Some(DspBridgeWriter::new(&raw mut *self.bridge)) },
            conv: None,
            conv_pair: self.cab_pair.as_deref_mut(),
            sri_l: None,
            sri_r: None,
        };
        let bufs = DspBuffers {
            resamp_mid_l: &mut self.resamp_mid_l,
            resamp_mid_r: &mut self.resamp_mid_r,
            resamp_out_l: &mut self.resamp_out_l,
            resamp_out_r: &mut self.resamp_out_r,
            model_out_l: &mut self.model_out_l,
            model_out_r: &mut self.model_out_r,
            os_in_l: os_in_l_slice,
            os_in_r: os_in_r_slice,
            os_model_l: os_model_l_slice,
            os_model_r: os_model_r_slice,
            crossfade_scratch_l,
            crossfade_scratch_r,
        };
        capture_dsp_pipeline(
            std::hint::black_box(&mut self.samples_l),
            std::hint::black_box(&mut self.samples_r),
            self.block_size,
            ctx,
            bufs,
            self.sample_rate,
        );
    }
}

fn bench_dsp_pipeline_dual_mono_cabsim(c: &mut Criterion) {
    let mut h =
        PipelineBenchHarness::new(OversampleFactor::Off, AdaptiveComputeMode::Off, true, true);
    for _ in 0..16 {
        h.run_block();
    }
    assert!(
        !h.process_mono,
        "dual-mono pipeline benchmark must keep process_mono=false"
    );
    c.bench_function("RT_DSP_Pipeline_DualMono_CabSim", |b| {
        b.iter(|| h.run_block());
    });
}

fn bench_dsp_pipeline_hq_4x_os(c: &mut Criterion) {
    let mut h =
        PipelineBenchHarness::new(OversampleFactor::X4, AdaptiveComputeMode::Off, false, false);
    for _ in 0..16 {
        h.run_block();
    }
    c.bench_function("RT_DSP_Pipeline_HQ_4xOS", |b| {
        b.iter(|| h.run_block());
    });
}

fn bench_dsp_pipeline_adaptive_on(c: &mut Criterion) {
    let budget_us: u64 = 1333; // (64 samples / 48000 Hz) ≈ 1333 µs
    let mut h = PipelineBenchHarness::new(
        OversampleFactor::Off,
        AdaptiveComputeMode::Conservative,
        false,
        false,
    );

    // Warm up pipeline across a full FSM degradation/recovery cycle and settle into
    // steady-state `AdaptiveState::Reduced` (`Idle` crossfade) so the measured loop
    // executes a deterministic path free of Criterion iteration-count phase-aliasing.
    for i in 0..92 {
        h.run_block();
        let latency_us = match i {
            0..=2 => 1100,   // Full -> Reduced
            3..=27 => 700,   // Complete crossfade to Reduced
            28..=32 => 350,  // Reduced -> Full
            33..=63 => 700,  // Complete crossfade back to Full
            64..=66 => 1100, // Full -> Reduced
            _ => 700,        // Settle in steady-state Reduced (Idle)
        };
        h.adaptive
            .update(latency_us, budget_us, h.sample_rate, &h.rt_status);
    }
    assert_eq!(h.adaptive.state(), AdaptiveState::Reduced);
    assert!(!h.adaptive.is_crossfading());

    c.bench_function("RT_DSP_Pipeline_AdaptiveOn", |b| {
        b.iter(|| {
            h.run_block();
            // Deterministic steady-state telemetry update (within Reduced hysteresis band).
            h.adaptive.update(
                std::hint::black_box(700),
                budget_us,
                h.sample_rate,
                &h.rt_status,
            );
        });
    });
}

criterion_group!(
    name = regression_gates;
    config = Criterion::default()
        .sample_size(100)
        .measurement_time(std::time::Duration::from_secs(5))
        .warm_up_time(std::time::Duration::from_secs(1))
        .noise_threshold(0.05);
    targets =
        bench_wavenet_standard,
        bench_wavenet_standard_fast_act,
        bench_wavenet_lite,
        bench_wavenet_nano,
        bench_a2_full,
        bench_a2_lite,
        bench_a2_film_full,
        bench_lstm_1x16,
        bench_lstm_2x24,
        bench_linear_direct_rf4,
        bench_linear_fft_rf2048,
        bench_convnet,
        bench_wavenet_condition_dsp,
        bench_wavenet_dyn_free,
        bench_lstm_dyn_1x7,
        bench_a2_dyn_gated,
        bench_a2_dyn_blended,
        bench_a2_max,
        bench_container_slimmable_a2,
        bench_sequential_chain,
        bench_dsp_resampler_44k1_to_48k,
        bench_dsp_resampler_96k_to_48k,
        bench_dsp_cabsim_ir_medium,
        bench_dsp_pipeline_dual_mono_cabsim,
        bench_dsp_pipeline_hq_4x_os,
        bench_dsp_pipeline_adaptive_on,
);

criterion_group!(
    name = block32_low_latency;
    config = Criterion::default()
        .sample_size(100)
        .measurement_time(std::time::Duration::from_secs(5))
        .warm_up_time(std::time::Duration::from_secs(1))
        .noise_threshold(0.05);
    targets =
        bench_block32_wavenet_standard,
        bench_block32_a2_full,
        bench_block32_a2_dyn_gated,
        bench_block32_lstm_1x16,
);

fn main() {
    let _guard = neural_amp_modeler_rs::testing::ForceAvx2Guard::new();
    regression_gates();
    block32_low_latency();
    Criterion::default().configure_from_args().final_summary();
}
