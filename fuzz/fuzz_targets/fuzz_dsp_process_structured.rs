// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Fábio Henrique de Lima Silva (fhl.bsb@gmail.com) All rights reserved.

//! Structure-aware libFuzzer target exercising core DSP primitives (`DynamicHysteresis`,
//! `OutputLimiter`, `ParamSmoother`, `DelayLine`, `NamResampler`, and `OversampleEngine`)
//! against extreme IEEE-754 sample values, varying block sizes, and edge-case parameters.

#![no_main]

use std::cell::RefCell;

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

#[derive(Arbitrary, Debug, Clone, Copy, PartialEq, Eq)]
enum FuzzOversampleFactor {
    Off,
    X2,
    X4,
}

impl FuzzOversampleFactor {
    fn index(self) -> usize {
        match self {
            Self::Off => 0,
            Self::X2 => 1,
            Self::X4 => 2,
        }
    }

    fn into_factor(self) -> OversampleFactor {
        match self {
            Self::Off => OversampleFactor::Off,
            Self::X2 => OversampleFactor::X2,
            Self::X4 => OversampleFactor::X4,
        }
    }
}

#[derive(Arbitrary, Debug, Clone, Copy, PartialEq, Eq)]
enum FuzzRate {
    R44100,
    R48000,
    R88200,
    R96000,
}

impl FuzzRate {
    fn index(self) -> usize {
        match self {
            Self::R44100 => 0,
            Self::R48000 => 1,
            Self::R88200 => 2,
            Self::R96000 => 3,
        }
    }

    fn hz(self) -> u32 {
        match self {
            Self::R44100 => 44_100,
            Self::R48000 => 48_000,
            Self::R88200 => 88_200,
            Self::R96000 => 96_000,
        }
    }
}

#[derive(Default)]
struct FuzzEngineCache {
    resamplers: [[Option<NamResampler>; 4]; 4],
    oversamplers: [Option<OversampleEngine>; 3],
    signal: Vec<f32>,
    gate_buf: Vec<f32>,
    lim_mono: Vec<f32>,
    lim_l: Vec<f32>,
    lim_r: Vec<f32>,
    sm_buf: Vec<f32>,
    delay_out: Vec<f32>,
    mid_l: Vec<f32>,
    mid_r: Vec<f32>,
    out_l: Vec<f32>,
    out_r: Vec<f32>,
    up_buf: Vec<f32>,
    down_buf: Vec<f32>,
}

thread_local! {
    static ENGINE_CACHE: RefCell<FuzzEngineCache> = RefCell::new(FuzzEngineCache::default());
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
    recreate_engines: u8,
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
    ENGINE_CACHE.with(|cell| {
        let mut guard = cell.borrow_mut();
        let cache = &mut *guard;
        cache.signal.resize(block_size, 0.0);
        fill_block(&mut cache.signal, &input.samples);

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
        cache.gate_buf.resize(block_size, 0.0);
        cache.gate_buf.copy_from_slice(&cache.signal);
        gate.apply_gain_rt(&mut cache.gate_buf, block_size);

        // 2. OutputLimiter across all policies.
        let policy = input.limiter_policy.into_policy();
        let mut limiter = OutputLimiter::with_policy(input.limiter_rate.hz(), policy);
        cache.lim_mono.resize(block_size, 0.0);
        cache.lim_mono.copy_from_slice(&cache.signal);
        limiter.process_block_mono(&mut cache.lim_mono);
        // OutputLimitPolicy::Off intentionally passes input straight through (including
        // non-finite or out-of-range fuzzer samples), so only bounded policies are asserted.
        if !matches!(policy, OutputLimitPolicy::Off) {
            for &s in &cache.lim_mono {
                assert!(s.is_finite(), "limiter produced non-finite sample: {s}");
                assert!(
                    (-1.0..=1.0).contains(&s),
                    "limiter output out of [-1, 1]: {s}"
                );
            }
        }
        limiter.reset();
        cache.lim_l.resize(block_size, 0.0);
        cache.lim_l.copy_from_slice(&cache.signal);
        cache.lim_r.resize(block_size, 0.0);
        cache.lim_r.copy_from_slice(&cache.signal);
        limiter.process_block_stereo(&mut cache.lim_l, &mut cache.lim_r);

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
        cache.sm_buf.resize(block_size, 0.0);
        cache.sm_buf.copy_from_slice(&cache.signal);
        smoother.apply_block_mono(&mut cache.sm_buf);

        // 4. DelayLine<f32>.
        let cap = (input.delay_capacity as usize) % (MAX_BLOCK_SIZE + 1);
        let target_delay = input.delay_target as usize;
        let mut delay = DelayLine::<f32>::with_capacity(cap, target_delay);
        cache.delay_out.resize(block_size, 0.0);
        delay.process_block(&cache.signal, &mut cache.delay_out);
        delay.set_delay(target_delay.wrapping_add(7));
        if !cache.signal.is_empty() {
            delay.push(cache.signal[0]);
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
        // Alternate periodically (arbitrary byte 0xAA) between reusing cached engines via reset()
        // and constructing fresh instances so both lifecycle paths get fuzz coverage.
        let recreate = input.recreate_engines == 0xAA;
        let in_rate = input.resampler_in.hz();
        let out_rate = input.resampler_out.hz();
        let out_cap = NamResampler::min_output_samples(block_size, in_rate, out_rate).max(1);
        cache.mid_l.resize(out_cap, 0.0);
        cache.mid_r.resize(out_cap, 0.0);
        let (signal, mid_l, mid_r, out_l, out_r, resamplers) = (
            &cache.signal,
            &mut cache.mid_l,
            &mut cache.mid_r,
            &mut cache.out_l,
            &mut cache.out_r,
            &mut cache.resamplers,
        );
        let slot = &mut resamplers[input.resampler_in.index()][input.resampler_out.index()];
        if recreate || slot.is_none() {
            *slot = NamResampler::new(in_rate, out_rate).ok();
        } else if let Some(rs) = slot.as_mut() {
            rs.reset();
        }
        if let Some(resampler) = slot.as_mut() {
            let prog = resampler.process_input(signal, signal, mid_l, mid_r);
            let back_cap =
                NamResampler::min_output_samples(prog.samples_written, out_rate, in_rate).max(1);
            out_l.resize(back_cap, 0.0);
            out_r.resize(back_cap, 0.0);
            let _ = resampler.process_output(
                &mid_l[..prog.samples_written],
                &mid_r[..prog.samples_written],
                out_l,
                out_r,
            );
        }

        // 6. OversampleEngine (Off, X2, X4), including defensive misaligned downsample lengths.
        let factor = input.os_factor;
        let mult = factor.into_factor().multiplier();
        cache.up_buf.resize(block_size * mult, 0.0);
        cache.down_buf.resize(block_size, 0.0);
        let (signal, up_buf, down_buf, oversamplers) = (
            &cache.signal,
            &mut cache.up_buf,
            &mut cache.down_buf,
            &mut cache.oversamplers,
        );
        let os_slot = &mut oversamplers[factor.index()];
        if recreate || os_slot.is_none() {
            *os_slot = OversampleEngine::new(factor.into_factor(), MAX_BLOCK_SIZE).ok();
        } else if let Some(os) = os_slot.as_mut() {
            os.reset();
        }
        if let Some(os) = os_slot.as_mut() {
            let n_up = os.upsample(signal, up_buf, None);
            // Probe truncated and oversized downsample slices around `n_up` without overflowing `up_buf`.
            let down_len = (n_up as isize + input.os_downsample_len_delta as isize)
                .clamp(0, up_buf.len() as isize) as usize;
            let _ = os.downsample(&up_buf[..down_len], down_buf, None);
        }
    });
});
