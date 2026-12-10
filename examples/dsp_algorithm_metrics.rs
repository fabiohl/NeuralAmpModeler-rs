// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Fábio Henrique de Lima Silva (fhl.bsb@gmail.com) All rights reserved.

//! Offline numerical metrics for gate, smoother, resampler, oversampler and activation kernels.
//!
//! ```bash
//! cargo run --example dsp_algorithm_metrics --features testing
//! ```
//!
//! Every value is computed from the kernels in this crate at the reported sample rate. Lines have
//! the form `METRIC <group> <name> <value>`. Execution cost and real-time behaviour are not measured.

use neural_amp_modeler_rs::dsp::musical_gate::{MUSICAL_GATE_RATIO, MusicalNoiseGate};
use neural_amp_modeler_rs::dsp::noise_gate::{
    MODERN_DEFAULT_RATIO, MODERN_SOFT_KNEE_DB, NoiseGateMode, UnifiedNoiseGate,
};
use neural_amp_modeler_rs::dsp::oversample::{OversampleEngine, OversampleFactor};
use neural_amp_modeler_rs::dsp::resampler::NamResampler;
use neural_amp_modeler_rs::dsp::smoother::ParamSmoother;
use neural_amp_modeler_rs::math::activations::{
    ActivationPrecision, set_thread_local_activation_precision, sigmoid_slice, tanh_slice,
};
use neural_amp_modeler_rs::testing::aliasing::{compute_asr, generate_sine};

const GATE_SR: u32 = 48_000;
const GATE_CHUNK: usize = 4_096;
const GATE_THRESHOLD_DB: f64 = -60.0;
const CAL_SCALE: f64 = 2.0;
const LEVELS_DB: [f64; 9] = [
    -80.0, -75.0, -70.0, -65.0, -60.0, -55.0, -50.0, -45.0, -40.0,
];

const SMOOTH_FS: f32 = 48_000.0;
const SMOOTH_FC: f32 = 20.0;
const SMOOTH_SAMPLES: usize = 48_000;

const NAM_SR: u32 = 48_000;
const HOST_HI: u32 = 96_000;
const HOST_44: u32 = 44_100;
const STOP_FREQS: [f64; 6] = [26_000.0, 28_000.0, 30_000.0, 35_000.0, 40_000.0, 45_000.0];

const OS_SR: u32 = 48_000;
const OS_LEN: usize = 65_536;
const OS_ASR_LEN: usize = 32_768;
const OS_FREQS: [f64; 9] = [
    1_100.0, 3_300.0, 5_500.0, 7_700.0, 9_900.0, 11_000.0, 13_200.0, 15_400.0, 17_600.0,
];

const ACT_BIN_EDGES: [f64; 5] = [0.5, 1.0, 2.0, 4.0, 8.0];

#[derive(Clone, Copy)]
enum GateKind {
    Legacy,
    Modern,
}

impl GateKind {
    fn label(self) -> &'static str {
        match self {
            Self::Legacy => "legacy_quadratic",
            Self::Modern => "modern_log",
        }
    }
}

fn metric(group: &str, name: &str, value: f64) {
    if value != 0.0 && value.is_finite() && value.abs() < 1e-3 {
        println!("METRIC {group} {name} {value:.3e}");
    } else {
        println!("METRIC {group} {name} {value:.6}");
    }
}

fn db64(linear: f64) -> f64 {
    20.0 * linear.max(1e-12).log10()
}

fn mean_db(gains: &[f32]) -> f64 {
    gains.iter().map(|&g| db64(f64::from(g))).sum::<f64>() / gains.len() as f64
}

fn p2p_db(gains: &[f32]) -> f64 {
    let (lo, hi) = gains
        .iter()
        .map(|&g| db64(f64::from(g)))
        .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), v| {
            (lo.min(v), hi.max(v))
        });
    hi - lo
}

fn rms(x: &[f32]) -> f64 {
    (x.iter().map(|&v| f64::from(v) * f64::from(v)).sum::<f64>() / x.len() as f64).sqrt()
}

fn level_signal(level_db: f64, seconds: f64) -> Vec<f32> {
    let len = (seconds * f64::from(GATE_SR)) as usize;
    let amp = (2.0 * 10f64.powf(level_db / 10.0)).sqrt();
    generate_sine(1000.0, GATE_SR, len, amp)
}

fn legacy_law_db(level_db: f64) -> f64 {
    if level_db < GATE_THRESHOLD_DB {
        -MUSICAL_GATE_RATIO * (level_db - GATE_THRESHOLD_DB).powi(2)
    } else {
        0.0
    }
}

fn gain_trace(kind: GateKind, trigger: &[f32], trigger_scale: f64) -> Vec<f32> {
    let mut gains = Vec::with_capacity(trigger.len());
    match kind {
        GateKind::Legacy => {
            let mut gate = MusicalNoiseGate::new(GATE_SR);
            gate.set_threshold(GATE_THRESHOLD_DB, true);
            for chunk in trigger.chunks(GATE_CHUNK) {
                let n = chunk.len();
                gate.process_trigger_scaled(chunk, chunk, n, true, trigger_scale);
                let mut out_l = vec![1.0_f32; n];
                let mut out_r = vec![1.0_f32; n];
                gate.apply_gain(&mut out_l, &mut out_r, n, true);
                gains.extend_from_slice(&out_l);
            }
        }
        GateKind::Modern => {
            let mut gate = UnifiedNoiseGate::new(NoiseGateMode::ModernMusical, GATE_SR);
            gate.set_threshold(GATE_THRESHOLD_DB as f32, true);
            for chunk in trigger.chunks(GATE_CHUNK) {
                let n = chunk.len();
                gate.process_trigger(chunk, chunk, n, true, trigger_scale as f32);
                let mut out_l = vec![1.0_f32; n];
                let mut out_r = vec![1.0_f32; n];
                gate.apply_gain(&mut out_l, &mut out_r, n, true);
                gains.extend_from_slice(&out_l);
            }
        }
    }
    gains
}

fn step_response(kind: GateKind, scale: f64) -> (f64, f64) {
    let quiet = level_signal(-80.0, 0.5);
    let loud = level_signal(-40.0, 0.5);
    let ms = |i: usize| i as f64 * 1000.0 / f64::from(GATE_SR);

    let rise: Vec<f32> = quiet.iter().chain(loud.iter()).copied().collect();
    let g_rise = gain_trace(kind, &rise, scale);
    let closed_db = mean_db(&g_rise[quiet.len() / 2..quiet.len()]);
    let attack_ms = g_rise[quiet.len()..]
        .iter()
        .position(|&g| db64(f64::from(g)) >= 0.1 * closed_db)
        .map_or(f64::NAN, ms);

    let fall: Vec<f32> = loud.iter().chain(quiet.iter()).copied().collect();
    let g_fall = gain_trace(kind, &fall, scale);
    let closed_fall_db = mean_db(&g_fall[g_fall.len() * 3 / 4..]);
    let release_ms = g_fall[loud.len()..]
        .iter()
        .position(|&g| db64(f64::from(g)) <= 0.9 * closed_fall_db)
        .map_or(f64::NAN, ms);

    (attack_ms, release_ms)
}

fn gate_metrics() {
    for kind in [GateKind::Legacy, GateKind::Modern] {
        for scale in [1.0, CAL_SCALE] {
            let cal_db = 20.0 * scale.log10();
            let tag = format!("gate.{}.cal{:+.0}dB", kind.label(), cal_db);
            for &level in &LEVELS_DB {
                let trace = gain_trace(kind, &level_signal(level, 1.0), scale);
                let steady = &trace[trace.len() / 2..];
                let steady_db = mean_db(steady);
                let effective = level + cal_db;
                metric(&tag, &format!("steady_gain_db@{level}"), steady_db);
                metric(&tag, &format!("ripple_p2p_db@{level}"), p2p_db(steady));
                match kind {
                    GateKind::Legacy => metric(
                        &tag,
                        &format!("error_vs_cpp_dbtolevel_db@{level}"),
                        steady_db - 2.0 * legacy_law_db(effective),
                    ),
                    GateKind::Modern => {
                        if effective < GATE_THRESHOLD_DB - f64::from(MODERN_SOFT_KNEE_DB) / 2.0 {
                            let slope = 1.0 - 1.0 / f64::from(MODERN_DEFAULT_RATIO);
                            metric(
                                &tag,
                                &format!("error_vs_code_expander_law_db@{level}"),
                                steady_db - slope * (effective - GATE_THRESHOLD_DB),
                            );
                        }
                    }
                }
            }
            let (attack_ms, release_ms) = step_response(kind, scale);
            metric(&tag, "attack_to_90pct_depth_ms", attack_ms);
            metric(&tag, "release_to_90pct_depth_ms", release_ms);
        }
    }
}

fn step_metrics(linear: &[f64], domain: &[f64], from: f64, to: f64) -> [f64; 4] {
    let fs = f64::from(SMOOTH_FS);
    let span = to - from;
    let progress: Vec<f64> = domain.iter().map(|&v| (v - from) / span).collect();
    let overshoot = progress.iter().fold(0.0_f64, |m, &p| m.max(p - 1.0));
    let crossing = |level: f64| {
        progress
            .iter()
            .position(|&p| p >= level)
            .map_or(f64::NAN, |i| i as f64 * 1000.0 / fs)
    };
    let max_step_db = linear
        .windows(2)
        .filter(|w| w[0] > 1e-9 && w[1] > 1e-9)
        .map(|w| (db64(w[1]) - db64(w[0])).abs())
        .fold(0.0_f64, f64::max);
    [overshoot, crossing(0.9), crossing(0.99), max_step_db]
}

fn report_step(group: &str, label: &str, metrics: [f64; 4]) {
    metric(group, &format!("{label}.overshoot_frac"), metrics[0]);
    metric(group, &format!("{label}.t90_ms"), metrics[1]);
    metric(group, &format!("{label}.t99_ms"), metrics[2]);
    metric(
        group,
        &format!("{label}.max_step_db_per_sample"),
        metrics[3],
    );
}

fn smoother_metrics() {
    let fs = f64::from(SMOOTH_FS);
    let fc = f64::from(SMOOTH_FC);
    let tau_ms = 1000.0 / (2.0 * std::f64::consts::PI * fc);
    metric("smoother", "theory_tau_ms", tau_ms);
    metric("smoother", "theory_t90_ms", tau_ms * 10f64.ln());
    metric("smoother", "theory_t99_ms", tau_ms * 100f64.ln());
    let alpha = 1.0 - (-2.0 * std::f64::consts::PI * fc / fs).exp();
    for (label, from, to) in [
        ("down_1.0_to_0.1", 1.0_f32, 0.1_f32),
        ("up_0.1_to_1.0", 0.1, 1.0),
    ] {
        let mut linear = ParamSmoother::new(from, SMOOTH_FS, SMOOTH_FC);
        linear.set_target(to);
        let lin_vals: Vec<f64> = (0..SMOOTH_SAMPLES)
            .map(|_| f64::from(linear.tick()))
            .collect();
        let (from64, to64) = (f64::from(from), f64::from(to));
        report_step(
            "smoother.linear_1pole",
            label,
            step_metrics(&lin_vals, &lin_vals, from64, to64),
        );

        let (db_from, db_to) = (db64(from64), db64(to64));
        let mut y_db = db_from;
        let mut log_lin = Vec::with_capacity(SMOOTH_SAMPLES);
        let mut log_dom = Vec::with_capacity(SMOOTH_SAMPLES);
        for _ in 0..SMOOTH_SAMPLES {
            y_db += alpha * (db_to - y_db);
            log_dom.push(y_db);
            log_lin.push(10f64.powf(y_db / 20.0));
        }
        report_step(
            "smoother.log_domain_1pole",
            label,
            step_metrics(&log_lin, &log_dom, db_from, db_to),
        );
    }
}

fn make_resampler(linear: bool, host: u32, nam: u32) -> NamResampler {
    let built = if linear {
        NamResampler::new_linear_simple_typed(host, nam)
    } else {
        NamResampler::new_simple_typed(host, nam)
    };
    built.expect("resampler construction")
}

fn resample(r: &mut NamResampler, x: &[f32], input_path: bool) -> Vec<f32> {
    const CHUNK: usize = 512;
    let mut out = Vec::with_capacity(x.len());
    let mut ol = vec![0.0_f32; 2 * CHUNK + 64];
    let mut or = vec![0.0_f32; 2 * CHUNK + 64];
    for block in x.chunks(CHUNK) {
        let mut rest = block;
        while !rest.is_empty() {
            let p = if input_path {
                r.process_input(rest, rest, &mut ol, &mut or)
            } else {
                r.process_output(rest, rest, &mut ol, &mut or)
            };
            assert!(
                p.samples_read > 0 || p.samples_written > 0,
                "resampler stalled"
            );
            out.extend_from_slice(&ol[..p.samples_written]);
            rest = &rest[p.samples_read..];
        }
    }
    out
}

fn padded(mut x: Vec<f32>, tail: usize) -> Vec<f32> {
    x.resize(x.len() + tail, 0.0);
    x
}

fn log_freqs(lo: f64, hi: f64, points: usize) -> Vec<f64> {
    let ratio = (hi / lo).powf(1.0 / (points - 1) as f64);
    (0..points).map(|i| lo * ratio.powi(i as i32)).collect()
}

fn roundtrip_db(linear: bool, host: u32, freq: f64) -> f64 {
    let amp = 0.5_f64;
    let x = padded(
        generate_sine(freq, host, 2 * host as usize, amp),
        host as usize / 10,
    );
    let mut r = make_resampler(linear, host, NAM_SR);
    let mid = resample(&mut r, &x, true);
    let y = resample(&mut r, &mid, false);
    let skip = host as usize / 5;
    let end = (skip + host as usize).min(y.len());
    let reference = amp / std::f64::consts::SQRT_2;
    20.0 * (rms(&y[skip..end]) / reference).log10()
}

fn resampler_metrics() {
    for (label, linear) in [("minimum_phase", false), ("linear_phase", true)] {
        let mut worst_stop = f64::NEG_INFINITY;
        for &f in &STOP_FREQS {
            let x = padded(generate_sine(f, HOST_HI, HOST_HI as usize, 1.0), 4096);
            let mut r = make_resampler(linear, HOST_HI, NAM_SR);
            let y = resample(&mut r, &x, true);
            let window = &y[4_800..(4_800 + 40_000).min(y.len())];
            let att = 20.0 * (rms(window) / (1.0 / std::f64::consts::SQRT_2)).log10();
            metric(
                &format!("resampler.{label}.stopband"),
                &format!("host96k_to_nam48k_tone_{f:.0}Hz_db"),
                att,
            );
            worst_stop = worst_stop.max(att);
        }
        metric(
            &format!("resampler.{label}.stopband"),
            "worst_residual_db",
            worst_stop,
        );

        for (rate_label, host) in [("host96k", HOST_HI), ("host44k1", HOST_44)] {
            let freqs = log_freqs(20.0, 20_000.0, 25);
            let gains: Vec<f64> = freqs
                .iter()
                .map(|&f| roundtrip_db(linear, host, f))
                .collect();
            let p2p = |limit: f64| {
                let kept: Vec<f64> = freqs
                    .iter()
                    .zip(gains.iter())
                    .filter(|(f, _)| **f <= limit)
                    .map(|(_, &g)| g)
                    .collect();
                let lo = kept.iter().copied().fold(f64::INFINITY, f64::min);
                let hi = kept.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                hi - lo
            };
            let group = format!("resampler.{label}.passband");
            metric(
                &group,
                &format!("roundtrip_{rate_label}_ripple_p2p_db_20Hz_16kHz"),
                p2p(16_000.0),
            );
            metric(
                &group,
                &format!("roundtrip_{rate_label}_ripple_p2p_db_20Hz_20kHz"),
                p2p(20_000.0),
            );
            metric(
                &group,
                &format!("roundtrip_{rate_label}_gain_at_1kHz_db"),
                roundtrip_db(linear, host, 1_000.0),
            );
            metric(
                &group,
                &format!("roundtrip_{rate_label}_gain_at_16kHz_db"),
                roundtrip_db(linear, host, 16_000.0),
            );
            metric(
                &group,
                &format!("roundtrip_{rate_label}_gain_at_20kHz_db"),
                roundtrip_db(linear, host, 20_000.0),
            );
        }

        let pos = 4_096_usize;
        let mut x = vec![0.0_f32; 8_192];
        x[pos] = 1.0;
        let x = padded(x, 4_096);
        let mut r = make_resampler(linear, HOST_HI, NAM_SR);
        let y = resample(&mut r, &x, true);
        let (peak_idx, peak) =
            y.iter()
                .enumerate()
                .fold((0_usize, 0.0_f32), |(bi, bv), (i, &v)| {
                    if v.abs() > bv.abs() { (i, v) } else { (bi, bv) }
                });
        let pre_max = y[..peak_idx.saturating_sub(4)]
            .iter()
            .fold(0.0_f64, |m, &v| m.max(f64::from(v.abs())));
        metric(
            &format!("resampler.{label}.impulse"),
            "pre_ringing_db_rel_peak",
            20.0 * (pre_max / f64::from(peak.abs())).log10(),
        );
        metric(
            &format!("resampler.{label}.impulse"),
            "latency_ms_host96k_to_nam48k",
            (peak_idx as f64 - pos as f64 / 2.0) * 1000.0 / f64::from(NAM_SR),
        );
    }
}

fn asr_db(factor: OversampleFactor, freq: f64) -> f64 {
    let input = generate_sine(freq, OS_SR, OS_LEN, 0.5);
    let drive = 4.0_f32;
    let output: Vec<f32> = match factor {
        OversampleFactor::Off => input.iter().map(|&x| (drive * x).tanh()).collect(),
        _ => {
            let multiplier = factor.multiplier();
            let mut engine = OversampleEngine::new(factor, OS_LEN).expect("oversample engine");
            let mut up = vec![0.0_f32; OS_LEN * multiplier];
            let written = engine.upsample(&input, &mut up, None);
            for v in &mut up[..written] {
                *v = (drive * *v).tanh();
            }
            let mut out = vec![0.0_f32; OS_LEN];
            let got = engine.downsample(&up[..written], &mut out, None);
            out.truncate(got);
            out
        }
    };
    let tail = &output[output.len() - OS_ASR_LEN..];
    compute_asr(tail, freq, OS_SR).asr_db
}

fn oversampler_metrics() {
    for (label, factor) in [
        ("off", OversampleFactor::Off),
        ("x2", OversampleFactor::X2),
        ("x4", OversampleFactor::X4),
    ] {
        for &f in &OS_FREQS {
            metric(
                &format!("oversample.{label}.asr"),
                &format!("tanh4x_tone_{f:.0}Hz_db"),
                asr_db(factor, f),
            );
        }
    }
}

fn max_error_by_bin(
    kernel: fn(&mut [f32]),
    reference: fn(f64) -> f64,
    precision: ActivationPrecision,
) -> [f64; 5] {
    let points = 160_001_usize;
    let xs: Vec<f32> = (0..points)
        .map(|i| -8.0 + 16.0 * i as f32 / (points - 1) as f32)
        .collect();
    let mut ys = xs.clone();
    {
        let _guard = set_thread_local_activation_precision(Some(precision));
        kernel(&mut ys);
    }
    let mut out = [0.0_f64; 5];
    let mut lo = 0.0_f64;
    for (slot, &hi) in ACT_BIN_EDGES.iter().enumerate() {
        out[slot] = xs
            .iter()
            .zip(ys.iter())
            .filter(|(x, _)| {
                let a = f64::from(x.abs());
                a >= lo && a < hi
            })
            .fold(0.0_f64, |m, (&x, &y)| {
                m.max((f64::from(y) - reference(f64::from(x))).abs())
            });
        lo = hi;
    }
    out
}

fn tanh_ref(x: f64) -> f64 {
    x.tanh()
}

fn sigmoid_ref(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

type Kernel = fn(&mut [f32]);
type Reference = fn(f64) -> f64;

fn activation_metrics() {
    let bins = ["0_to_0.5", "0.5_to_1", "1_to_2", "2_to_4", "4_to_8"];
    let cases: [(&str, Kernel, Reference); 2] = [
        ("tanh", tanh_slice, tanh_ref),
        ("sigmoid", sigmoid_slice, sigmoid_ref),
    ];
    for (name, kernel, reference) in cases {
        for (label, precision) in [
            ("standard", ActivationPrecision::Standard),
            ("fast", ActivationPrecision::Fast),
        ] {
            let errors = max_error_by_bin(kernel, reference, precision);
            for (bin, err) in bins.iter().zip(errors.iter()) {
                metric(
                    &format!("activation.{name}.{label}"),
                    &format!("max_abs_error_|x|_{bin}"),
                    *err,
                );
            }
        }
    }
}

fn main() {
    println!("METRIC meta crate_version {}", env!("CARGO_PKG_VERSION"));
    gate_metrics();
    smoother_metrics();
    resampler_metrics();
    oversampler_metrics();
    activation_metrics();
}
