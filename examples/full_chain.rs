// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Fábio Henrique de Lima Silva (fhl.bsb@gmail.com) All rights reserved.

//! # End-to-End In-Memory Signal Chain Example (`full_chain`)
//!
//! Demonstrates wiring the full DSP pipeline through the public API without
//! reading any external `.nam`, `.namb`, or `.wav` files:
//!
//! `host input (44.1 kHz) -> NamResampler -> UnifiedNoiseGate (trigger) ->`
//! `StaticModel (48 kHz) -> UnifiedNoiseGate (apply) -> NamResampler ->`
//! `CabSimPair -> DcBlocker -> OutputLimiter -> stereo output (44.1 kHz)`
//!
//! ## Usage
//!
//! ```bash
//! cargo run --example full_chain
//! ```

use std::f32::consts::PI;

use neural_amp_modeler_rs::models::lstm::Lstm1x3;
use neural_amp_modeler_rs::prelude::*;

const HOST_RATE: u32 = 44_100;
const MODEL_RATE: u32 = 48_000;
const BLOCK_SIZE: usize = 64;
const CAB_PARTITION: usize = 128;

fn build_synthetic_model() -> StaticModel {
    let mut lstm = Lstm1x3::new();
    lstm.layer.bias[0] = 1.5;
    lstm.layer.bias[1] = 1.5;
    lstm.layer.bias[2] = 1.5;
    lstm.layer.bias[3] = 2.0;
    lstm.layer.bias[4] = 2.0;
    lstm.layer.bias[5] = 2.0;
    lstm.layer.bias[9] = 1.5;
    lstm.layer.bias[10] = 1.5;
    lstm.layer.bias[11] = 1.5;
    lstm.layer.input_hidden_weights.0[2][0][0] = 0.8;
    lstm.layer.input_hidden_weights.0[2][0][1] = 0.4;
    lstm.layer.input_hidden_weights.0[2][0][2] = 0.2;
    lstm.head_weights_f32 = [0.5, 0.3, 0.2];
    lstm.head_bias = 0.0;
    StaticModel::Lstm1x3(Box::new(lstm))
}

fn build_synthetic_ir(len: usize, sample_rate: u32) -> Vec<f32> {
    let sr = sample_rate as f32;
    let mut ir = vec![0.0_f32; len];
    for (i, sample) in ir.iter_mut().enumerate() {
        let t = i as f32 / sr;
        let env = (-t * 140.0).exp();
        let body = (2.0 * PI * 1_200.0 * t).cos() * 0.6 + (2.0 * PI * 2_800.0 * t).sin() * 0.4;
        *sample = if i == 0 { 0.5 } else { env * body * 0.25 };
    }
    ir
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // 1. Construct all DSP stages off-RT.
    let mut resampler = NamResampler::new(HOST_RATE, MODEL_RATE)?;
    let mut gate = UnifiedNoiseGate::new(NoiseGateMode::ModernMusical, MODEL_RATE);
    gate.set_threshold(-60.0, true);

    let mut model = build_synthetic_model();
    model.reset(MODEL_RATE, BLOCK_SIZE)?;

    let ir = build_synthetic_ir(256, HOST_RATE);
    let mut cab = CabSimPair::from_samples(&ir, None, HOST_RATE, CAB_PARTITION)?;
    let mut dc_blocker = DcBlocker::with_params(f64::from(HOST_RATE), 5.0);
    let mut limiter = OutputLimiter::with_policy(HOST_RATE, OutputLimitPolicy::SoftClip);

    // 2. Pre-allocate working buffers sized for the resampled block ceilings.
    let max_model_frames = NamResampler::min_output_samples(BLOCK_SIZE, HOST_RATE, MODEL_RATE);
    let max_host_frames = NamResampler::min_output_samples(max_model_frames, MODEL_RATE, HOST_RATE);

    let mut model_in_l = vec![0.0_f32; max_model_frames];
    let mut model_in_r = vec![0.0_f32; max_model_frames];
    let mut model_out_l = vec![0.0_f32; max_model_frames];
    let mut model_out_r = vec![0.0_f32; max_model_frames];
    let mut host_out_l = vec![0.0_f32; max_host_frames];
    let mut host_out_r = vec![0.0_f32; max_host_frames];

    // 3. Generate 0.25 s of synthetic mono input (220 Hz tone + harmonic).
    let total_samples = (HOST_RATE as usize) / 4;
    let input: Vec<f32> = (0..total_samples)
        .map(|i| {
            let t = i as f32 / HOST_RATE as f32;
            0.35 * (2.0 * PI * 220.0 * t).sin() + 0.12 * (2.0 * PI * 440.0 * t).sin()
        })
        .collect();

    let mut processed_out = 0_usize;
    let mut peak_l = 0.0_f32;
    let mut energy_l = 0.0_f64;

    // 4. Process block-by-block through the complete chain (zero allocations inside loop).
    for in_chunk in input.chunks_exact(BLOCK_SIZE) {
        let in_prog = resampler.process_input_mono(in_chunk, &mut model_in_l, &mut model_in_r);
        let n_model = in_prog.samples_written;

        gate.process_trigger(
            &model_in_l[..n_model],
            &model_in_l[..n_model],
            n_model,
            true,
            1.0,
        );
        model.process(&model_in_l[..n_model], &mut model_out_l[..n_model]);
        gate.apply_gain(
            &mut model_out_l[..n_model],
            &mut model_out_r[..n_model],
            n_model,
            true,
        );

        let out_prog = resampler.process_output_mono(
            &model_out_l[..n_model],
            &mut host_out_l,
            &mut host_out_r,
        );
        let n_host = out_prog.samples_written;

        cab.process_block_stereo(&mut host_out_l[..n_host], &mut host_out_r[..n_host], None);
        dc_blocker.process_stereo(&mut host_out_l[..n_host], &mut host_out_r[..n_host]);
        limiter.process_block_stereo(&mut host_out_l[..n_host], &mut host_out_r[..n_host]);

        for &s in &host_out_l[..n_host] {
            peak_l = peak_l.max(s.abs());
            energy_l += f64::from(s) * f64::from(s);
        }
        processed_out += n_host;
    }

    let rms_l = if processed_out > 0 {
        (energy_l / processed_out as f64).sqrt() as f32
    } else {
        0.0
    };

    assert!(peak_l.is_finite(), "output must remain finite");
    assert!(
        processed_out > 0 && rms_l > 0.0,
        "chain must emit non-silent audio"
    );

    println!(
        "full_chain completed: host={HOST_RATE} Hz, model={MODEL_RATE} Hz, blocks={}",
        total_samples / BLOCK_SIZE
    );
    println!(
        "  resampler latency : {} host samples",
        resampler.latency_samples()
    );
    println!(
        "  cabsim latency    : {} host samples",
        cab.partition_size()
    );
    println!("  output frames     : {processed_out}");
    println!("  peak / RMS (L)    : {peak_l:.4} / {rms_l:.4}");

    Ok(())
}
