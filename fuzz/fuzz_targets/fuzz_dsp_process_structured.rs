// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Fábio Henrique de Lima Silva (fhl.bsb@gmail.com) All rights reserved.

#![no_main]

use arbitrary::Arbitrary;
use libfuzzer_sys::fuzz_target;
use neural_amp_modeler_rs::dsp::gate::{DynamicHysteresis, GateParams};
use neural_amp_modeler_rs::dsp::limiter::{OutputLimitPolicy, OutputLimiter};
use neural_amp_modeler_rs::dsp::oversample::{OversampleEngine, OversampleFactor};
use neural_amp_modeler_rs::dsp::resampler::NamResampler;
use neural_amp_modeler_rs::dsp::smoother::ParamSmoother;
use neural_amp_modeler_rs::dsp::utils::DelayLine;

const MAX_BLOCK_SIZE: usize = 1024;

#[derive(Arbitrary, Debug)]
enum ExtremeSample {
    Raw(f32),
    Zero,
    NegZero,
    SubnormalPos,
    SubnormalNeg,
    Max,
    Min,
    Nan,
    PosInf,
    NegInf,
}

impl ExtremeSample {
    fn to_f32(&self) -> f32 {
        match *self {
            Self::Raw(v) => v,
            Self::Zero => 0.0,
            Self::NegZero => -0.0,
            Self::SubnormalPos => f32::from_bits(1),
            Self::SubnormalNeg => f32::from_bits(0x8000_0001),
            Self::Max => f32::MAX,
            Self::Min => f32::MIN,
            Self::Nan => f32::NAN,
            Self::PosInf => f32::INFINITY,
            Self::NegInf => f32::NEG_INFINITY,
        }
    }
}

#[derive(Arbitrary, Debug, Clone, Copy)]
enum FuzzLimitPolicy {
    Off,
    Clamp,
    SoftClip,
    TruePeak,
}

impl FuzzLimitPolicy {
    fn into_policy(self) -> OutputLimitPolicy {
        match self {
            Self::Off => OutputLimitPolicy::Off,
            Self::Clamp => OutputLimitPolicy::Clamp,
            Self::SoftClip => OutputLimitPolicy::SoftClip,
            Self::TruePeak => OutputLimitPolicy::TruePeak,
        }
    }
}

#[derive(Arbitrary, Debug, Clone, Copy)]
enum FuzzOversampleFactor {
    Off,
    X2,
    X4,
}

impl FuzzOversampleFactor {
    fn into_factor(self) -> OversampleFactor {
        match self {
            Self::Off => OversampleFactor::Off,
            Self::X2 => OversampleFactor::X2,
            Self::X4 => OversampleFactor::X4,
        }
    }
}

#[derive(Arbitrary, Debug, Clone, Copy)]
enum FuzzRate {
    R44100,
    R48000,
    R88200,
    R96000,
}

impl FuzzRate {
    fn hz(self) -> u32 {
        match self {
            Self::R44100 => 44_100,
            Self::R48000 => 48_000,
            Self::R88200 => 88_200,
            Self::R96000 => 96_000,
        }
    }
}

#[derive(Arbitrary, Debug)]
struct DspInput {
    block_size_raw: u16,
    samples: Vec<ExtremeSample>,
    gate_open_db: f32,
    gate_close_db: f32,
    gate_hold_frames: u16,
    gate_fade_frames: u16,
    gate_volume: ExtremeSample,
    limiter_policy: FuzzLimitPolicy,
    limiter_rate: FuzzRate,
    smoother_init: ExtremeSample,
    smoother_target: ExtremeSample,
    smoother_sr: f32,
    smoother_fc: f32,
    delay_capacity: u16,
    delay_target: u16,
    resampler_in: FuzzRate,
    resampler_out: FuzzRate,
    resampler_arbitrary_in: u32,
    resampler_arbitrary_out: u32,
    os_factor: FuzzOversampleFactor,
    os_downsample_len_delta: i8,
}

fn fill_block(dst: &mut [f32], samples: &[ExtremeSample]) {
    if samples.is_empty() {
        dst.fill(0.0);
        return;
    }
    for (i, slot) in dst.iter_mut().enumerate() {
        *slot = samples[i % samples.len()].to_f32();
    }
}

fuzz_target!(|input: DspInput| {
    let block_size = (input.block_size_raw as usize) % (MAX_BLOCK_SIZE + 1);
    let mut signal = vec![0.0_f32; block_size];
    fill_block(&mut signal, &input.samples);

    // 1. DynamicHysteresis gate FSM.
    let gate_params = GateParams::new(
        input.gate_open_db,
        input.gate_close_db,
        input.gate_hold_frames as usize,
        input.gate_fade_frames as usize,
        1e-4,
    );
    let mut gate = DynamicHysteresis::new();
    gate.update(
        input.gate_volume.to_f32(),
        gate_params.threshold_open_db,
        gate_params.threshold_close_db,
        &gate_params,
        block_size,
    );
    let mut gate_buf = signal.clone();
    gate.apply_gain_rt(&mut gate_buf, block_size);

    // 2. OutputLimiter across all policies.
    let policy = input.limiter_policy.into_policy();
    let mut limiter = OutputLimiter::with_policy(input.limiter_rate.hz(), policy);
    let mut lim_mono = signal.clone();
    limiter.process_block_mono(&mut lim_mono);
    if !matches!(policy, OutputLimitPolicy::Off) {
        for &s in &lim_mono {
            assert!(s.is_finite(), "limiter produced non-finite sample: {s}");
            assert!(
                (-1.0..=1.0).contains(&s),
                "limiter output out of [-1, 1]: {s}"
            );
        }
    }
    limiter.reset();
    let mut lim_l = signal.clone();
    let mut lim_r = signal.clone();
    limiter.process_block_stereo(&mut lim_l, &mut lim_r);

    // 3. ParamSmoother.
    let mut smoother = ParamSmoother::new(
        input.smoother_init.to_f32(),
        input.smoother_sr,
        input.smoother_fc,
    );
    smoother.set_target(input.smoother_target.to_f32());
    for _ in 0..block_size.min(64) {
        let v = smoother.tick();
        assert!(v.is_finite(), "smoother tick produced non-finite: {v}");
    }
    let mut sm_buf = signal.clone();
    smoother.apply_block_mono(&mut sm_buf);

    // 4. DelayLine<f32>.
    let cap = (input.delay_capacity as usize) % (MAX_BLOCK_SIZE + 1);
    let target_delay = input.delay_target as usize;
    let mut delay = DelayLine::<f32>::with_capacity(cap, target_delay);
    let mut delay_out = vec![0.0_f32; block_size];
    delay.process_block(&signal, &mut delay_out);
    delay.set_delay(target_delay.wrapping_add(7));
    if !signal.is_empty() {
        delay.push(signal[0]);
        let _ = delay.pop();
    }
    delay.reset();

    // 5. NamResampler (bounded rates for processing, arbitrary rates for checked helpers).
    let _ = NamResampler::min_output_samples_checked(
        block_size,
        input.resampler_arbitrary_in,
        input.resampler_arbitrary_out,
    );
    let _ = NamResampler::max_input_samples_checked(
        block_size,
        input.resampler_arbitrary_in,
        input.resampler_arbitrary_out,
    );
    let in_rate = input.resampler_in.hz();
    let out_rate = input.resampler_out.hz();
    if let Ok(mut resampler) = NamResampler::new(in_rate, out_rate) {
        let out_cap = NamResampler::min_output_samples(block_size, in_rate, out_rate).max(1);
        let mut mid_l = vec![0.0_f32; out_cap];
        let mut mid_r = vec![0.0_f32; out_cap];
        let prog = resampler.process_input(&signal, &signal, &mut mid_l, &mut mid_r);
        let back_cap =
            NamResampler::min_output_samples(prog.samples_written, out_rate, in_rate).max(1);
        let mut out_l = vec![0.0_f32; back_cap];
        let mut out_r = vec![0.0_f32; back_cap];
        let _ = resampler.process_output(
            &mid_l[..prog.samples_written],
            &mid_r[..prog.samples_written],
            &mut out_l,
            &mut out_r,
        );
    }

    // 6. OversampleEngine (Off, X2, X4), including defensive misaligned downsample lengths.
    let factor = input.os_factor.into_factor();
    if let Ok(mut os) = OversampleEngine::new(factor, MAX_BLOCK_SIZE) {
        let mult = factor.multiplier();
        let mut up_buf = vec![0.0_f32; block_size * mult];
        let n_up = os.upsample(&signal, &mut up_buf, None);
        let down_len = (n_up as isize + input.os_downsample_len_delta as isize)
            .clamp(0, up_buf.len() as isize) as usize;
        let mut down_buf = vec![0.0_f32; block_size];
        let _ = os.downsample(&up_buf[..down_len], &mut down_buf, None);
    }
});
