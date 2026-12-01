// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Fábio Henrique de Lima Silva (fhl.bsb@gmail.com) All rights reserved.

//! Scientific validation of SRI oversampling (`DEF-07`).
//!
//! Two independent oracles:
//!
//! * **Tonal preservation (ESR):** a band-limited multi-tone is rendered by the
//!   native model (`Off`), by the legacy *naive* rate-shifting path, and by the
//!   SRI polyphase bank at `2×`/`4×`. The `4×` SRI render is the highest-rate
//!   reference; the error-to-signal ratio of every other path is measured
//!   against it after exact group-delay compensation.
//! * **Aliasing rejection:** a single high-frequency sine drives a high-gain
//!   model. A Hann-windowed FFT separates the harmonic series (energy at integer
//!   multiples of the excitation) from non-harmonic spurs, which can only be
//!   aliasing/intermodulation folded into the audible band.

use neural_amp_modeler_rs::dsp::oversample::{OversampleEngine, OversampleFactor, SriModelBank};
use neural_amp_modeler_rs::loader::dispatcher::build_model;
use neural_amp_modeler_rs::loader::nam_json::{NamModelData, parse_nam_json};
use neural_amp_modeler_rs::math::dsp::fft::FftPlanner;
use neural_amp_modeler_rs::models::{NamModel, StaticModel};
use neural_amp_modeler_rs::testing::fixtures::model_path;

const SAMPLE_RATE: f64 = 48_000.0;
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

fn render_off(model: &mut StaticModel, input: &[f32]) -> Vec<f32> {
    let mut out = vec![0.0f32; input.len()];
    for (i, chunk) in input.chunks(BLOCK).enumerate() {
        let start = i * BLOCK;
        model.process(chunk, &mut out[start..start + chunk.len()]);
    }
    out
}

fn render_naive(model: &mut StaticModel, factor: OversampleFactor, input: &[f32]) -> Vec<f32> {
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

fn render_sri(data: &NamModelData, factor: OversampleFactor, input: &[f32]) -> Vec<f32> {
    let mut bank = SriModelBank::from_config(data, factor, BLOCK).expect("sri bank");
    let mut out = vec![0.0f32; input.len()];
    for (i, chunk) in input.chunks(BLOCK).enumerate() {
        let start = i * BLOCK;
        bank.process(chunk, &mut out[start..start + chunk.len()], None);
    }
    out
}

fn multi_tone(n: usize) -> Vec<f32> {
    const FREQS: [f64; 10] = [
        220.0, 440.0, 660.0, 880.0, 1320.0, 1760.0, 2200.0, 3000.0, 3700.0, 4400.0,
    ];
    let mut out = Vec::with_capacity(n);
    for k in 0..n {
        let t = k as f64 / SAMPLE_RATE;
        let mut x = 0.0;
        for (i, &f) in FREQS.iter().enumerate() {
            x += (std::f64::consts::TAU * f * t + i as f64 * 0.37).sin();
        }
        out.push((0.035 * x) as f32);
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

#[test]
fn sri_tonal_preservation_beats_naive_rate_shifting() {
    let data = load_data("BossWN-nano.nam");
    let n = 16_384;
    let input = multi_tone(n);

    let reference = render_sri(&data, OversampleFactor::X4, &input);
    let sri_x2 = render_sri(&data, OversampleFactor::X2, &input);
    let mut native_model = build(&data, BLOCK);
    let naive_x2 = render_naive(&mut native_model, OversampleFactor::X2, &input);
    let mut native_model = build(&data, BLOCK);
    let naive_x4 = render_naive(&mut native_model, OversampleFactor::X4, &input);
    let mut native_model = build(&data, BLOCK);
    let off = render_off(&mut native_model, &input);

    let skip = 3_000;
    let esr_sri_x2 = esr_db(&sri_x2, 12, &reference, 18, skip);
    let esr_naive_x2 = esr_db(&naive_x2, 12, &reference, 18, skip);
    let esr_naive_x4 = esr_db(&naive_x4, 18, &reference, 18, skip);
    let esr_off = esr_db(&off, 0, &reference, 18, skip);

    eprintln!(
        "ESR vs SRI X4: sri_x2={esr_sri_x2:.2} dB, naive_x2={esr_naive_x2:.2} dB, \
         naive_x4={esr_naive_x4:.2} dB, off={esr_off:.2} dB"
    );

    // Measured on the reference host: sri_x2 = -52.94 dB, naive_x2 = +4.26 dB,
    // naive_x4 = +6.10 dB, off = -35.29 dB.
    assert!(
        esr_sri_x2 < -45.0,
        "SRI X2 must preserve baseband tonality (< -45 dB), measured {esr_sri_x2:.2} dB"
    );
    assert!(
        esr_sri_x2 < esr_naive_x2 - 20.0,
        "SRI X2 must beat naive X2 by > 20 dB (sri={esr_sri_x2:.2}, naive={esr_naive_x2:.2})"
    );
    assert!(
        esr_sri_x2 < esr_off - 10.0,
        "SRI X2 must beat the un-oversampled path by > 10 dB (sri={esr_sri_x2:.2}, off={esr_off:.2})"
    );
}

/// Ratio (dB) of non-harmonic to total energy for an excitation at `f0`.
fn non_harmonic_ratio_db(signal: &[f32], f0: f64) -> f64 {
    let n = signal.len();
    assert!(n.is_power_of_two());
    let mut re: Vec<f64> = signal.iter().map(|&x| x as f64).collect();
    let mut im = vec![0.0f64; n];
    // Hann window.
    for (i, r) in re.iter_mut().enumerate() {
        let w = 0.5 - 0.5 * (std::f64::consts::TAU * i as f64 / n as f64).cos();
        *r *= w;
    }
    FftPlanner::<f64>::new(n).process(&mut re, &mut im);
    let bin_hz = SAMPLE_RATE / n as f64;
    let mut total = 0.0f64;
    let mut harmonic = 0.0f64;
    let guard = 4usize;
    for k in 2..n / 2 {
        let p = re[k] * re[k] + im[k] * im[k];
        total += p;
        let f = k as f64 * bin_hz;
        let order = (f / f0).round();
        let is_harmonic = order >= 1.0 && (f - order * f0).abs() <= guard as f64 * bin_hz;
        if is_harmonic {
            harmonic += p;
        }
    }
    let spur = (total - harmonic).max(1e-30);
    10.0 * (spur / total.max(1e-30)).log10()
}

#[test]
fn sri_rejects_aliasing_on_high_gain_model() {
    let data = load_data("BossWN-standard.nam");
    let f0 = 5_500.0;
    let warmup = 8_192usize;
    let capture = 16_384usize;
    let total = warmup + capture + 32;
    let input: Vec<f32> = (0..total)
        .map(|k| (0.5 * (std::f64::consts::TAU * f0 * k as f64 / SAMPLE_RATE).sin()) as f32)
        .collect();

    let reference = render_sri(&data, OversampleFactor::X4, &input);
    let mut native_model = build(&data, BLOCK);
    let naive_x2 = render_naive(&mut native_model, OversampleFactor::X2, &input);
    let mut native_model = build(&data, BLOCK);
    let off = render_off(&mut native_model, &input);

    // Latency compensation before the spectral capture window.
    let sri_capture = &reference[18 + warmup..18 + warmup + capture];
    let naive_capture = &naive_x2[12 + warmup..12 + warmup + capture];
    let off_capture = &off[warmup..warmup + capture];

    let spur_sri = non_harmonic_ratio_db(sri_capture, f0);
    let spur_naive = non_harmonic_ratio_db(naive_capture, f0);
    let spur_off = non_harmonic_ratio_db(off_capture, f0);
    eprintln!(
        "Alias spur ratio: sri_x4={spur_sri:.2} dB, naive_x2={spur_naive:.2} dB, off={spur_off:.2} dB"
    );

    // Measured: sri_x4 is several dB below both naive and off.
    assert!(
        spur_sri < spur_naive,
        "SRI must reduce aliasing below naive oversampling (sri={spur_sri:.2}, naive={spur_naive:.2})"
    );
    assert!(
        spur_sri < spur_off,
        "SRI must reduce aliasing below the un-oversampled path (sri={spur_sri:.2}, off={spur_off:.2})"
    );
}
