// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Fábio Henrique de Lima Silva (fhl.bsb@gmail.com) All rights reserved.

#[path = "common.rs"]
mod common;

use criterion::{BatchSize, Criterion, Throughput, criterion_group, criterion_main};
use neural_amp_modeler_rs::common::params::AdaptiveComputeMode;
use neural_amp_modeler_rs::common::spsc::RtStatusFlags;
use neural_amp_modeler_rs::dsp::adaptive::AdaptiveCompute;
use neural_amp_modeler_rs::dsp::dc_blocker::DcBlocker;
use neural_amp_modeler_rs::dsp::gate::{DynamicHysteresis, GateParams};
use neural_amp_modeler_rs::dsp::limiter::{OutputLimitPolicy, OutputLimiter};
use neural_amp_modeler_rs::dsp::oversample::{OversampleEngine, OversampleFactor};
use neural_amp_modeler_rs::dsp::pipeline::{
    DspBuffers, DspPipelineContext, MAX_RESAMP_BUF, capture_dsp_pipeline,
};
use neural_amp_modeler_rs::dsp::resampler::NamResampler;
use neural_amp_modeler_rs::dsp::smoother::ParamSmoother;
use neural_amp_modeler_rs::math::dsp::gain_lut::db_to_linear_fast;
use std::hint::black_box;
use std::time::Duration;

const BLOCK_SIZE: usize = 64;
const SAMPLE_RATE: u32 = 48_000;

fn bench_param_smoother(c: &mut Criterion) {
    let mut group = c.benchmark_group("sprint3_param_smoother");
    group.throughput(Throughput::Elements(BLOCK_SIZE as u64));

    let steady = ParamSmoother::new(1.0, SAMPLE_RATE as f32, 20.0);
    group.bench_function("tick64_steady", |b| {
        b.iter_batched(
            || steady,
            |mut smoother| {
                let mut sum = 0.0_f32;
                for _ in 0..BLOCK_SIZE {
                    sum += black_box(smoother.tick());
                }
                black_box(sum);
            },
            BatchSize::SmallInput,
        );
    });

    let ramp = ParamSmoother::new(0.0, SAMPLE_RATE as f32, 20.0);
    group.bench_function("tick64_ramp", |b| {
        b.iter_batched(
            || {
                let mut smoother = ramp;
                smoother.set_target(1.0);
                smoother
            },
            |mut smoother| {
                let mut sum = 0.0_f32;
                for _ in 0..BLOCK_SIZE {
                    sum += black_box(smoother.tick());
                }
                black_box(sum);
            },
            BatchSize::SmallInput,
        );
    });
    group.finish();
}

fn bench_dc_blocker(c: &mut Criterion) {
    let mut group = c.benchmark_group("sprint3_dc_blocker");
    let mut mono = DcBlocker::new();
    group.throughput(Throughput::Elements(BLOCK_SIZE as u64));
    group.bench_function("mono64", |b| {
        b.iter_batched(
            || [0.75_f32; BLOCK_SIZE],
            |mut samples| {
                mono.process_mono(&mut samples);
                black_box(samples);
            },
            BatchSize::SmallInput,
        );
    });

    let mut stereo = DcBlocker::new();
    group.throughput(Throughput::Elements((BLOCK_SIZE * 2) as u64));
    group.bench_function("stereo64", |b| {
        b.iter_batched(
            || ([0.75_f32; BLOCK_SIZE], [-0.5_f32; BLOCK_SIZE]),
            |(mut left, mut right)| {
                stereo.process_stereo(&mut left, &mut right);
                black_box((left, right));
            },
            BatchSize::SmallInput,
        );
    });
    group.finish();
}

fn bench_output_limiter(c: &mut Criterion) {
    let mut group = c.benchmark_group("sprint3_output_limiter");
    group.throughput(Throughput::Elements(BLOCK_SIZE as u64));
    for (name, policy) in [
        ("mono64_off", OutputLimitPolicy::Off),
        ("mono64_clamp", OutputLimitPolicy::Clamp),
        ("mono64_soft_clip", OutputLimitPolicy::SoftClip),
        ("mono64_true_peak", OutputLimitPolicy::TruePeak),
    ] {
        let mut limiter = OutputLimiter::with_policy(SAMPLE_RATE, policy);
        group.bench_function(name, |b| {
            b.iter_batched(
                || [1.25_f32; BLOCK_SIZE],
                |mut samples| {
                    limiter.process_block_mono(&mut samples);
                    black_box(samples);
                },
                BatchSize::SmallInput,
            );
        });
    }

    let mut mono_below = OutputLimiter::with_policy(SAMPLE_RATE, OutputLimitPolicy::SoftClip);
    group.bench_function("mono64_soft_clip_below_minus_1_5_dbfs", |b| {
        b.iter_batched(
            || [0.75_f32; BLOCK_SIZE],
            |mut samples| {
                mono_below.process_block_mono(&mut samples);
                black_box(samples);
            },
            BatchSize::SmallInput,
        );
    });

    group.throughput(Throughput::Elements((BLOCK_SIZE * 2) as u64));
    for (name, policy) in [
        ("stereo64_soft_clip", OutputLimitPolicy::SoftClip),
        ("stereo64_true_peak", OutputLimitPolicy::TruePeak),
    ] {
        let mut limiter = OutputLimiter::with_policy(SAMPLE_RATE, policy);
        group.bench_function(name, |b| {
            b.iter_batched(
                || ([1.25_f32; BLOCK_SIZE], [-1.25_f32; BLOCK_SIZE]),
                |(mut left, mut right)| {
                    limiter.process_block_stereo(&mut left, &mut right);
                    black_box((left, right));
                },
                BatchSize::SmallInput,
            );
        });
    }

    let mut stereo_below = OutputLimiter::with_policy(SAMPLE_RATE, OutputLimitPolicy::SoftClip);
    group.bench_function("stereo64_soft_clip_below_minus_1_5_dbfs", |b| {
        b.iter_batched(
            || ([0.75_f32; BLOCK_SIZE], [-0.75_f32; BLOCK_SIZE]),
            |(mut left, mut right)| {
                stereo_below.process_block_stereo(&mut left, &mut right);
                black_box((left, right));
            },
            BatchSize::SmallInput,
        );
    });
    group.finish();
}

fn bench_dc_soft_clip(c: &mut Criterion) {
    let mut group = c.benchmark_group("sprint3_dc_plus_soft_clip");
    let mut mono_dc = DcBlocker::new();
    let mut mono_soft_clip = OutputLimiter::with_policy(SAMPLE_RATE, OutputLimitPolicy::SoftClip);
    group.throughput(Throughput::Elements(BLOCK_SIZE as u64));
    group.bench_function("mono64_below_minus_1_5_dbfs", |b| {
        b.iter_batched(
            || [0.75_f32; BLOCK_SIZE],
            |mut samples| {
                mono_dc.process_mono(&mut samples);
                mono_soft_clip.process_block_mono(&mut samples);
                black_box(samples);
            },
            BatchSize::SmallInput,
        );
    });

    let mut stereo_dc = DcBlocker::new();
    let mut stereo_soft_clip = OutputLimiter::with_policy(SAMPLE_RATE, OutputLimitPolicy::SoftClip);
    group.throughput(Throughput::Elements((BLOCK_SIZE * 2) as u64));
    group.bench_function("stereo64_below_minus_1_5_dbfs", |b| {
        b.iter_batched(
            || ([0.75_f32; BLOCK_SIZE], [-0.75_f32; BLOCK_SIZE]),
            |(mut left, mut right)| {
                stereo_dc.process_stereo(&mut left, &mut right);
                stereo_soft_clip.process_block_stereo(&mut left, &mut right);
                black_box((left, right));
            },
            BatchSize::SmallInput,
        );
    });
    group.finish();
}

#[expect(deprecated)]
fn bench_gain_conversion(c: &mut Criterion) {
    use neural_amp_modeler_rs::math::dsp::gain_lut::GainLUT;

    let mut group = c.benchmark_group("sprint3_gain_conversion");
    group.throughput(Throughput::Elements(BLOCK_SIZE as u64));
    let db_values: [f32; BLOCK_SIZE] =
        std::array::from_fn(|i| -24.0 + i as f32 * (48.0 / (BLOCK_SIZE - 1) as f32));
    let lut = GainLUT::new();

    group.bench_function("db_to_linear_fast64", |b| {
        b.iter(|| {
            let mut sum = 0.0_f32;
            for &db in &db_values {
                sum += black_box(db_to_linear_fast(black_box(db)));
            }
            black_box(sum);
        });
    });
    group.bench_function("gain_lut64", |b| {
        b.iter(|| {
            let mut sum = 0.0_f32;
            for &db in &db_values {
                sum += black_box(lut.db_to_linear(black_box(db)));
            }
            black_box(sum);
        });
    });
    group.finish();
}

struct PipelineFixture {
    resampler: NamResampler,
    model_l: Option<Box<neural_amp_modeler_rs::models::StaticModel>>,
    model_r: Option<Box<neural_amp_modeler_rs::models::StaticModel>>,
    os_l: OversampleEngine,
    os_r: OversampleEngine,
    rt_status: RtStatusFlags,
    gate_params: GateParams,
    silence_hysteresis: DynamicHysteresis,
    mono_hysteresis: DynamicHysteresis,
    process_mono: bool,
    adaptive: AdaptiveCompute,
    samples_l: Vec<f32>,
    samples_r: Vec<f32>,
    template_l: Vec<f32>,
    template_r: Vec<f32>,
    resamp_mid_l: Vec<f32>,
    resamp_mid_r: Vec<f32>,
    resamp_out_l: Vec<f32>,
    resamp_out_r: Vec<f32>,
    model_out_l: Vec<f32>,
    model_out_r: Vec<f32>,
    os_buf: Vec<f32>,
}

impl PipelineFixture {
    fn new() -> Self {
        let model = common::load_and_prewarm_required("BossWN-standard.nam");
        let template_l = common::generate_sine_440hz(BLOCK_SIZE);
        let template_r = template_l.clone();
        Self {
            resampler: NamResampler::new_simple(SAMPLE_RATE, SAMPLE_RATE)
                .expect("resampler initialization"),
            model_l: Some(Box::new(model)),
            model_r: None,
            os_l: OversampleEngine::new(OversampleFactor::Off, MAX_RESAMP_BUF)
                .expect("left oversampling initialization"),
            os_r: OversampleEngine::new(OversampleFactor::Off, MAX_RESAMP_BUF)
                .expect("right oversampling initialization"),
            rt_status: RtStatusFlags::default(),
            gate_params: GateParams::default(),
            silence_hysteresis: DynamicHysteresis::new(),
            mono_hysteresis: DynamicHysteresis::new(),
            process_mono: true,
            adaptive: AdaptiveCompute::new(AdaptiveComputeMode::Off),
            samples_l: template_l.clone(),
            samples_r: template_r.clone(),
            template_l,
            template_r,
            resamp_mid_l: vec![0.0_f32; MAX_RESAMP_BUF],
            resamp_mid_r: vec![0.0_f32; MAX_RESAMP_BUF],
            resamp_out_l: vec![0.0_f32; MAX_RESAMP_BUF],
            resamp_out_r: vec![0.0_f32; MAX_RESAMP_BUF],
            model_out_l: vec![0.0_f32; MAX_RESAMP_BUF],
            model_out_r: vec![0.0_f32; MAX_RESAMP_BUF],
            os_buf: vec![0.0_f32; MAX_RESAMP_BUF * 6],
        }
    }

    fn process(&mut self) -> usize {
        self.samples_l.copy_from_slice(&self.template_l);
        self.samples_r.copy_from_slice(&self.template_r);
        let (os_in_l, rest) = self.os_buf.split_at_mut(MAX_RESAMP_BUF);
        let (os_in_r, rest) = rest.split_at_mut(MAX_RESAMP_BUF);
        let (os_model_l, rest) = rest.split_at_mut(MAX_RESAMP_BUF);
        let (os_model_r, rest) = rest.split_at_mut(MAX_RESAMP_BUF);
        let (crossfade_scratch_l, crossfade_scratch_r) = rest.split_at_mut(MAX_RESAMP_BUF);
        let ctx = DspPipelineContext::from_parts(
            &mut self.resampler,
            &mut self.os_l,
            &mut self.os_r,
            &mut self.model_l,
            &mut self.model_r,
            1.0,
            1.0,
            &self.gate_params,
            &mut self.silence_hysteresis,
            &mut self.mono_hysteresis,
            0.0,
            0.0,
            &mut self.process_mono,
            &self.rt_status,
            &mut self.adaptive,
        );
        let bufs = DspBuffers::from_parts(
            &mut self.resamp_mid_l,
            &mut self.resamp_mid_r,
            &mut self.resamp_out_l,
            &mut self.resamp_out_r,
            &mut self.model_out_l,
            &mut self.model_out_r,
            os_in_l,
            os_in_r,
            os_model_l,
            os_model_r,
            crossfade_scratch_l,
            crossfade_scratch_r,
        );
        capture_dsp_pipeline(
            &mut self.samples_l,
            &mut self.samples_r,
            BLOCK_SIZE,
            ctx,
            bufs,
            SAMPLE_RATE,
        )
    }
}

fn bench_full_pipeline(c: &mut Criterion) {
    let mut fixture = PipelineFixture::new();
    for _ in 0..16 {
        fixture.process();
    }

    let mut group = c.benchmark_group("sprint3_full_pipeline");
    group.throughput(Throughput::Elements(BLOCK_SIZE as u64));
    group.bench_function("input_inference_output64", |b| {
        b.iter(|| {
            let processed = fixture.process();
            black_box(processed);
            black_box(&fixture.resamp_out_l[..BLOCK_SIZE]);
        });
    });
    group.finish();
}

criterion_group! {
    name = sprint3_benches;
    config = Criterion::default()
        .sample_size(100)
        .measurement_time(Duration::from_secs(5))
        .warm_up_time(Duration::from_secs(1))
        .noise_threshold(0.05);
    targets =
        bench_param_smoother,
        bench_dc_blocker,
        bench_output_limiter,
        bench_dc_soft_clip,
        bench_gain_conversion,
        bench_full_pipeline,
}

criterion_main!(sprint3_benches);
