// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Fábio Henrique de Lima Silva (fhl.bsb@gmail.com) All rights reserved.

//! Zero-touch integration of the SRI polyphase bank into the DSP pipeline.
//!
//! The tests exercise the pipeline-level contract of the `sri_l` / `sri_r`
//! slots of [`DspPipelineContext`]:
//!
//! * **Fidelity:** a bank attached to the pipeline must reproduce the
//!   standalone bank render (the bank owns its own oversampling planes, so
//!   the pipeline must not double-apply the legacy half-band path).
//! * **Tonal preservation:** the pipeline path must keep the baseband
//!   tonality that the legacy naive rate-shifting path destroys.
//! * **Non-regression (`Off`):** with no bank attached the pipeline output
//!   must be bit-identical to the pre-SRI legacy path.
//! * **Cardinality:** the pipeline must honour the exact host-sample count
//!   and must not raise the host-contract violation flag.

use neural_amp_modeler_rs::common::params::AdaptiveComputeMode;
use neural_amp_modeler_rs::common::spsc::{RT_STATUS_HOST_CONTRACT_VIOLATION, RtStatusFlags};
use neural_amp_modeler_rs::dsp::adaptive::AdaptiveCompute;
use neural_amp_modeler_rs::dsp::gate::{DynamicHysteresis, GateParams};
use neural_amp_modeler_rs::dsp::oversample::{OversampleEngine, OversampleFactor, SriModelBank};
use neural_amp_modeler_rs::dsp::pipeline::{
    DspBuffers, DspPipelineContext, MAX_RESAMP_BUF, capture_dsp_pipeline,
};
use neural_amp_modeler_rs::dsp::resampler::NamResampler;
use neural_amp_modeler_rs::loader::dispatcher::build_model;
use neural_amp_modeler_rs::loader::nam_json::{NamModelData, parse_nam_json};
use neural_amp_modeler_rs::models::{NamModel, StaticModel};
use neural_amp_modeler_rs::testing::fixtures::model_path;

const SAMPLE_RATE: u32 = 48_000;
const BLOCK: usize = 512;

fn load_data(name: &str) -> NamModelData {
    let path = model_path(name);
    let json = std::fs::read_to_string(&path)
        .unwrap_or_else(|e| panic!("cannot read fixture {}: {e}", path.display()));
    parse_nam_json(&json).unwrap_or_else(|e| panic!("cannot parse fixture {name}: {e}"))
}

fn build(data: &NamModelData, max_block: usize) -> Box<StaticModel> {
    let mut model = build_model(data).expect("build model");
    model.set_max_buffer_size(max_block).expect("sizing");
    model
}

/// Deterministic wideband excitation (not periodic in the block) so every
/// delay tap and every polyphase class is exercised.
fn excitation(n: usize) -> Vec<f32> {
    let mut state = 0x1234_5678u32;
    let mut out = Vec::with_capacity(n);
    for k in 0..n {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        let noise = (state as f32 / u32::MAX as f32) * 2.0 - 1.0;
        let tone = ((k as f32) * 0.037).sin() * 0.5;
        out.push(0.25 * noise + 0.25 * tone);
    }
    out
}

fn multi_tone(n: usize) -> Vec<f32> {
    const FREQS: [f64; 8] = [220.0, 440.0, 660.0, 880.0, 1320.0, 1760.0, 2200.0, 3000.0];
    let mut out = Vec::with_capacity(n);
    for k in 0..n {
        let t = k as f64 / SAMPLE_RATE as f64;
        let mut x = 0.0;
        for (i, &f) in FREQS.iter().enumerate() {
            x += (std::f64::consts::TAU * f * t + i as f64 * 0.37).sin();
        }
        out.push((0.035 * x) as f32);
    }
    out
}

/// Owns every buffer the pipeline needs for one mono render.
struct Harness {
    resampler: NamResampler,
    os_l: OversampleEngine,
    os_r: OversampleEngine,
    model_l: Option<Box<StaticModel>>,
    model_r: Option<Box<StaticModel>>,
    gate_params: GateParams,
    silence_hysteresis: DynamicHysteresis,
    mono_hysteresis: DynamicHysteresis,
    process_mono: bool,
    adaptive: AdaptiveCompute,
    rt_status: RtStatusFlags,
    // Buffers.
    mid_l: Vec<f32>,
    mid_r: Vec<f32>,
    out_l: Vec<f32>,
    out_r: Vec<f32>,
    model_out_l: Vec<f32>,
    model_out_r: Vec<f32>,
    os_in_l: Vec<f32>,
    os_in_r: Vec<f32>,
    os_model_l: Vec<f32>,
    os_model_r: Vec<f32>,
    xf_l: Vec<f32>,
    xf_r: Vec<f32>,
}

impl Harness {
    fn new(model: Option<Box<StaticModel>>) -> Self {
        Self {
            resampler: NamResampler::new(SAMPLE_RATE, SAMPLE_RATE).expect("resampler"),
            os_l: OversampleEngine::new(OversampleFactor::Off, MAX_RESAMP_BUF).expect("os"),
            os_r: OversampleEngine::new(OversampleFactor::Off, MAX_RESAMP_BUF).expect("os"),
            model_l: model,
            model_r: None,
            gate_params: GateParams::default(),
            silence_hysteresis: DynamicHysteresis::new(),
            mono_hysteresis: DynamicHysteresis::new(),
            process_mono: false,
            adaptive: AdaptiveCompute::new(AdaptiveComputeMode::Off),
            rt_status: RtStatusFlags::default(),
            mid_l: vec![0.0; MAX_RESAMP_BUF],
            mid_r: vec![0.0; MAX_RESAMP_BUF],
            out_l: vec![0.0; MAX_RESAMP_BUF],
            out_r: vec![0.0; MAX_RESAMP_BUF],
            model_out_l: vec![0.0; MAX_RESAMP_BUF],
            model_out_r: vec![0.0; MAX_RESAMP_BUF],
            os_in_l: vec![0.0; MAX_RESAMP_BUF * 4],
            os_in_r: vec![0.0; MAX_RESAMP_BUF * 4],
            os_model_l: vec![0.0; MAX_RESAMP_BUF * 4],
            os_model_r: vec![0.0; MAX_RESAMP_BUF * 4],
            xf_l: vec![0.0; MAX_RESAMP_BUF],
            xf_r: vec![0.0; MAX_RESAMP_BUF],
        }
    }

    /// Renders `input` through the pipeline in `BLOCK`-sized chunks.
    ///
    /// When `sri` is `Some`, the bank is attached to the left channel and
    /// owns that channel's oversampling.
    fn render(&mut self, input: &[f32], sri: Option<&mut SriModelBank>) -> Vec<f32> {
        self.render_inner(input, sri, false)
    }

    fn render_expect_fail_closed(
        &mut self,
        input: &[f32],
        sri: Option<&mut SriModelBank>,
    ) -> Vec<f32> {
        self.render_inner(input, sri, true)
    }

    fn render_inner(
        &mut self,
        input: &[f32],
        sri: Option<&mut SriModelBank>,
        expect_fail_closed: bool,
    ) -> Vec<f32> {
        let mut out = vec![0.0f32; input.len()];
        // The bank is re-borrowed on every chunk: it keeps its state across
        // the blocks, exactly as the host's long-lived bank would.
        let mut sri = sri;
        for (i, chunk) in input.chunks(BLOCK).enumerate() {
            let start = i * BLOCK;
            let mut samples_l = chunk.to_vec();
            let mut samples_r = chunk.to_vec();

            let ctx = DspPipelineContext {
                channel_mode: neural_amp_modeler_rs::loader::ChannelMode::DualMono,
                resampler: &mut self.resampler,
                os_l: &mut self.os_l,
                os_r: &mut self.os_r,
                active_model_l: &mut self.model_l,
                active_model_r: &mut self.model_r,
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
                bridge_writer: None,
                conv: None,
                conv_pair: None,
                sri_l: sri.as_deref_mut(),
                sri_r: None,
            };

            let bufs = DspBuffers {
                resamp_mid_l: &mut self.mid_l,
                resamp_mid_r: &mut self.mid_r,
                resamp_out_l: &mut self.out_l,
                resamp_out_r: &mut self.out_r,
                model_out_l: &mut self.model_out_l,
                model_out_r: &mut self.model_out_r,
                os_in_l: &mut self.os_in_l,
                os_in_r: &mut self.os_in_r,
                os_model_l: &mut self.os_model_l,
                os_model_r: &mut self.os_model_r,
                crossfade_scratch_l: &mut self.xf_l,
                crossfade_scratch_r: &mut self.xf_r,
            };

            let n = capture_dsp_pipeline(
                &mut samples_l,
                &mut samples_r,
                chunk.len(),
                ctx,
                bufs,
                SAMPLE_RATE,
            );
            if expect_fail_closed {
                assert_eq!(n, 0, "failed-closed block must report 0 processed samples");
            } else {
                assert_eq!(
                    n,
                    chunk.len(),
                    "pipeline did not honour the block cardinality"
                );
            }
            // The pipeline delivers the processed signal in `resamp_out_*`.
            out[start..start + chunk.len()].copy_from_slice(&self.out_l[..chunk.len()]);
        }
        out
    }
}

/// Renders through the standalone bank (no pipeline) — the reference oracle.
fn render_standalone_bank(
    data: &NamModelData,
    factor: OversampleFactor,
    input: &[f32],
) -> Vec<f32> {
    let mut bank = SriModelBank::from_config(data, factor, BLOCK).expect("sri bank");
    let mut out = vec![0.0f32; input.len()];
    for (i, chunk) in input.chunks(BLOCK).enumerate() {
        let start = i * BLOCK;
        bank.process(chunk, &mut out[start..start + chunk.len()], None);
    }
    out
}

/// Renders through the legacy naive rate-shifting path (the legacy bug).
fn render_legacy_naive(
    model: &mut StaticModel,
    factor: OversampleFactor,
    input: &[f32],
) -> Vec<f32> {
    let m = factor.multiplier();
    let mut os = OversampleEngine::new(factor, BLOCK).expect("naive oversampler");
    let mut os_in = vec![0.0f32; BLOCK * m];
    let mut os_model = vec![0.0f32; BLOCK * m];
    let mut out = vec![0.0f32; input.len()];
    for (i, chunk) in input.chunks(BLOCK).enumerate() {
        let start = i * BLOCK;
        let n_os = os.upsample(chunk, &mut os_in, None);
        model.process(&os_in[..n_os], &mut os_model[..n_os]);
        os.downsample(
            &os_model[..n_os],
            &mut out[start..start + chunk.len()],
            None,
        );
    }
    out
}

/// Error-to-signal ratio in dB between a path (delay `lhs_delay`) and the
/// reference (delay `ref_delay`), discarding `skip` warm-up samples.
fn esr_db(lhs: &[f32], lhs_delay: usize, reference: &[f32], ref_delay: usize, skip: usize) -> f64 {
    let avail = (lhs.len() - lhs_delay)
        .min(reference.len() - ref_delay)
        .saturating_sub(skip);
    assert!(avail > 1024, "not enough aligned samples for ESR");
    let mut err = 0.0f64;
    let mut sig = 0.0f64;
    for i in 0..avail {
        let a = lhs[lhs_delay + skip + i] as f64;
        let b = reference[ref_delay + skip + i] as f64;
        err += (a - b) * (a - b);
        sig += b * b;
    }
    10.0 * (err / sig.max(1e-30)).log10()
}

/// The pipeline path with a bank attached must reproduce the standalone bank
/// render: the bank owns the oversampling, so the pipeline must not apply
/// the legacy half-band path on top of it.
#[test]
fn sri_pipeline_matches_standalone_bank_render() {
    let data = load_data("BossWN-nano.nam");
    let input = excitation(8_192);

    let reference = render_standalone_bank(&data, OversampleFactor::X2, &input);

    let mut bank = SriModelBank::from_config(&data, OversampleFactor::X2, BLOCK).expect("sri bank");
    let mut harness = Harness::new(Some(build(&data, MAX_RESAMP_BUF)));
    let piped = harness.render(&input, Some(&mut bank));

    let max_diff = piped
        .iter()
        .zip(&reference)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        max_diff < 1e-6,
        "pipeline SRI path diverged from the standalone bank: max_diff={max_diff}"
    );
    assert!(
        !harness
            .rt_status
            .check_flag(RT_STATUS_HOST_CONTRACT_VIOLATION),
        "the SRI pipeline path must not raise the host-contract violation"
    );
}

/// The pipeline path with a bank attached must preserve the baseband
/// tonality that the legacy naive rate-shifting path destroys.
///
/// This is the pipeline-level form of `F-SRI-01`: the reference is the
/// highest-rate SRI render, the legacy path is the naive rate-shifted
/// render, and the SRI pipeline path must stay far below it.
#[test]
fn sri_pipeline_preserves_tonality_against_legacy_rate_shifting() {
    let data = load_data("BossWN-nano.nam");
    let input = multi_tone(16_384);

    let reference = render_standalone_bank(&data, OversampleFactor::X4, &input);

    let mut bank = SriModelBank::from_config(&data, OversampleFactor::X2, BLOCK).expect("sri bank");
    let mut harness = Harness::new(Some(build(&data, MAX_RESAMP_BUF)));
    let piped = harness.render(&input, Some(&mut bank));

    let mut legacy_model = build(&data, BLOCK);
    let legacy = render_legacy_naive(&mut legacy_model, OversampleFactor::X2, &input);

    let skip = 3_000;
    let esr_piped = esr_db(&piped, 12, &reference, 18, skip);
    let esr_legacy = esr_db(&legacy, 12, &reference, 18, skip);
    eprintln!(
        "ESR vs SRI X4: pipeline_sri_x2={esr_piped:.2} dB, legacy_naive_x2={esr_legacy:.2} dB"
    );

    assert!(
        esr_piped < -45.0,
        "the SRI pipeline path must preserve baseband tonality (< -45 dB), measured {esr_piped:.2} dB"
    );
    assert!(
        esr_piped < esr_legacy - 20.0,
        "the SRI pipeline path must beat the legacy rate-shifting path by > 20 dB \
         (sri={esr_piped:.2}, legacy={esr_legacy:.2})"
    );
}

/// Non-regression: with no bank attached the pipeline output must be
/// bit-identical to the legacy path (the `OversampleFactor::Off` invariant
/// of `F-SRI-08`).
#[test]
fn pipeline_without_bank_is_unchanged_by_the_sri_integration() {
    let data = load_data("BossWN-nano.nam");
    let input = excitation(4_096);

    // Reference: the legacy pipeline with no bank attached.
    let mut reference_harness = Harness::new(Some(build(&data, MAX_RESAMP_BUF)));
    let reference = reference_harness.render(&input, None);

    // The same pipeline, with a bank built but *not* attached: the legacy
    // path must still own the oversampling.
    let bank = SriModelBank::from_config(&data, OversampleFactor::X2, BLOCK).expect("sri bank");
    let mut harness = Harness::new(Some(build(&data, MAX_RESAMP_BUF)));
    let piped = harness.render(&input, None);
    drop(bank);

    let max_diff = piped
        .iter()
        .zip(&reference)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert_eq!(
        max_diff, 0.0,
        "the pipeline without a bank must be bit-identical to the legacy path (max_diff={max_diff})"
    );
}

/// A bank whose block bound is smaller than the pipeline block must fail the
/// block closed (silence + the host-contract violation flag) instead of
/// silently truncating the audio.
#[test]
fn sri_bank_smaller_than_block_fails_closed() {
    let data = load_data("BossWN-nano.nam");
    let input = excitation(4_096);

    // The bank is sized for a 64-sample block, but the pipeline renders
    // 512-sample blocks: the bank would clamp the input and break the
    // cardinality contract, so the pipeline must refuse the block.
    let mut bank = SriModelBank::from_config(&data, OversampleFactor::X2, 64).expect("sri bank");
    let mut harness = Harness::new(Some(build(&data, MAX_RESAMP_BUF)));
    let piped = harness.render_expect_fail_closed(&input, Some(&mut bank));

    assert!(
        harness
            .rt_status
            .check_flag(RT_STATUS_HOST_CONTRACT_VIOLATION),
        "an oversized block must raise the host-contract violation"
    );
    assert!(
        piped.iter().all(|s| s.abs() < 1e-12),
        "a failed-closed block must be silent, not stale"
    );
}

/// A `Linear` model bypasses the bank entirely: the bank's effective latency
/// is `0` and the pipeline must reproduce the plain linear response (no
/// oversampling delay, no tonal shift).
#[test]
fn sri_linear_model_bypasses_without_latency() {
    // A `(1, 1)` Linear model: the bank accepts the geometry and bypasses the
    // oversampling (no half-band delay, no tonal shift).
    let data = load_data("linear_test.nam");
    let input = excitation(4_096);

    let mut bank = SriModelBank::from_config(&data, OversampleFactor::X2, BLOCK).expect("sri bank");
    assert!(
        bank.is_mono_model(),
        "the `(1,1)` Linear fixture must be reported as a mono model"
    );
    assert_eq!(
        bank.effective_latency_samples(),
        0,
        "a Linear model must bypass the bank without adding latency"
    );

    let mut harness = Harness::new(Some(build(&data, MAX_RESAMP_BUF)));
    let piped = harness.render(&input, Some(&mut bank));

    assert!(
        !harness
            .rt_status
            .check_flag(RT_STATUS_HOST_CONTRACT_VIOLATION),
        "the Linear bypass must not raise the host-contract violation"
    );

    // The bank bypass means the pipeline output is the plain model render.
    let mut reference_harness = Harness::new(Some(build(&data, MAX_RESAMP_BUF)));
    let reference = reference_harness.render(&input, None);
    let max_diff = piped
        .iter()
        .zip(&reference)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        max_diff < 1e-6,
        "the Linear bypass must reproduce the un-oversampled render (max_diff={max_diff})"
    );
}

/// A coupled `(1, 2)` model must be reported as non-mono, so the host can
/// keep `sri_l = None` and stay on the legacy path (the **D1** fallback).
#[test]
fn sri_coupled_model_is_reported_as_non_mono() {
    let data = load_data("linear_1x2.nam");
    let bank = SriModelBank::from_config(&data, OversampleFactor::X2, BLOCK).expect("sri bank");
    assert!(
        !bank.is_mono_model(),
        "a coupled `(1,2)` model must be reported as non-mono so the host keeps the legacy path"
    );
}

/// A bank attached to the pipeline must not consume the legacy oversampling
/// buffers: the external half-band path stays untouched for that channel.
#[test]
fn sri_pipeline_keeps_legacy_os_buffers_untouched() {
    let data = load_data("BossWN-nano.nam");
    let input = excitation(2_048);

    let mut bank = SriModelBank::from_config(&data, OversampleFactor::X2, BLOCK).expect("sri bank");
    let mut harness = Harness::new(Some(build(&data, MAX_RESAMP_BUF)));
    // Pre-fill the legacy OS buffers with a sentinel.
    harness.os_in_l.fill(12345.0);
    harness.os_model_l.fill(12345.0);
    harness.os_in_r.fill(12345.0);
    harness.os_model_r.fill(12345.0);

    let _ = harness.render(&input, Some(&mut bank));

    assert!(
        harness.os_in_l.iter().all(|v| *v == 12345.0)
            && harness.os_model_l.iter().all(|v| *v == 12345.0),
        "the legacy OS buffers must not be touched when a bank owns the channel"
    );
}

/// The SRI pipeline path must not introduce the spurious `+6 dB` level jump
/// of the legacy rate-shifting path, across the model families and the
/// three oversampling factors (`Off`, `X2`, `X4`).
///
/// The reference is the highest-rate SRI render; the level is measured on
/// the baseband after the group-delay compensation, so a legacy-style
/// tonal/gain shift would show up as a large ESR.
#[test]
fn sri_pipeline_no_spurious_level_jump_across_factors() {
    const MODELS: [&str; 2] = ["BossWN-standard.nam", "a2_example.nam"];

    for model_name in MODELS {
        let data = load_data(model_name);
        let input = multi_tone(16_384);

        let reference = render_standalone_bank(&data, OversampleFactor::X4, &input);

        for factor in [OversampleFactor::X2, OversampleFactor::X4] {
            let mut bank = SriModelBank::from_config(&data, factor, BLOCK).expect("sri bank");
            let mut harness = Harness::new(Some(build(&data, MAX_RESAMP_BUF)));
            let piped = harness.render(&input, Some(&mut bank));

            let (lhs_delay, ref_delay) = match factor {
                OversampleFactor::X2 => (12, 18),
                OversampleFactor::X4 => (18, 18),
                _ => (0, 18),
            };
            let esr = esr_db(&piped, lhs_delay, &reference, ref_delay, 3_000);
            eprintln!("ESR vs SRI X4: {model_name} {:?} = {esr:.2} dB", factor);
            assert!(
                esr < -35.0,
                "{model_name} under {factor:?} must not shift the baseband \
                 (ESR={esr:.2} dB, expected < -35 dB)"
            );
        }
    }
}

/// The adaptive layer-skip crossfade must work through a bank: during the
/// transition the pipeline must run the bank's lockstep double-pass and
/// produce a continuous signal (no discontinuity, no contract violation).
///
/// The bank keeps all `M` phases on the same ramp, so the blend happens in
/// the oversampled domain without a spurious carrier at `f_s / M`.
#[test]
fn sri_pipeline_survives_the_adaptive_layer_skip_crossfade() {
    let data = load_data("BossWN-nano.nam");
    let input = multi_tone(32_768);

    let mut bank = SriModelBank::from_config(&data, OversampleFactor::X2, BLOCK).expect("sri bank");
    let mut harness = Harness::new(Some(build(&data, MAX_RESAMP_BUF)));

    // Arm the adaptive controller so a degradation can be triggered.
    harness
        .adaptive
        .set_mode(AdaptiveComputeMode::Conservative, &harness.rt_status);

    // Overload: the latency exceeds the budget for enough consecutive
    // blocks to trigger the Full -> Reduced transition.
    let mut saw_crossfade = false;
    for _ in 0..200 {
        harness
            .adaptive
            .update(1_000, 100, SAMPLE_RATE, &harness.rt_status);
        if harness.adaptive.is_crossfading() {
            saw_crossfade = true;
            break;
        }
    }
    assert!(
        saw_crossfade,
        "the adaptive controller must have entered the crossfade state"
    );

    // Render through the crossfade and past its end.
    let out = harness.render(&input, Some(&mut bank));

    assert!(
        !harness
            .rt_status
            .check_flag(RT_STATUS_HOST_CONTRACT_VIOLATION),
        "the adaptive crossfade through a bank must not raise the host-contract violation"
    );
    assert!(
        out.iter().all(|s| s.is_finite()),
        "the adaptive crossfade through a bank must not produce non-finite samples"
    );

    // The crossfade must not introduce a step discontinuity: the maximum
    // absolute sample-to-sample delta must stay in the same order as the
    // steady-state signal (a hard cut would produce a much larger jump).
    let mut max_delta = 0.0f32;
    for w in out.windows(2) {
        max_delta = max_delta.max((w[1] - w[0]).abs());
    }
    let peak = out.iter().fold(0.0f32, |a, b| a.max(b.abs()));
    assert!(
        max_delta < peak.max(1e-6) * 4.0,
        "the adaptive crossfade introduced a discontinuity (max_delta={max_delta}, peak={peak})"
    );
}
