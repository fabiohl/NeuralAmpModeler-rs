// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Fábio Henrique de Lima Silva (fhl.bsb@gmail.com) All rights reserved.

//! Diagnostic probe comparing step-like threshold jumps (`current_path`) against a synthetic
//! 480-sample linear crossfade ramp (`o1_path`, C1/M1 click characterization) at both
//! block-aligned (`9600`) and misaligned (`9613`) transition boundaries via `excess_ratio`.

use neural_amp_modeler_rs::dsp::musical_gate::MusicalNoiseGate;

const FS: u32 = 48_000;
const BLOCK: usize = 64;
const RAMP: usize = 480;
const WINDOW: usize = 2_400;
const N: usize = 48_000;
const PROFILE_DB: f64 = -80.0;
const EVENT_SPAN: usize = 19_200;

fn sine_len(freq: f64, amp: f32, len: usize) -> Vec<f32> {
    (0..len)
        .map(|i| amp * (2.0 * std::f64::consts::PI * freq * i as f64 / f64::from(FS)).sin() as f32)
        .collect()
}

fn sine(freq: f64, amp: f32) -> Vec<f32> {
    sine_len(freq, amp, N)
}

fn trace_segment(
    gate: &mut MusicalNoiseGate,
    x: &[f32],
    start: usize,
    end: usize,
    out: &mut [f32],
) {
    let mut i = start;
    while i < end {
        let n = (end - i).min(BLOCK);
        gate.process_trigger(&x[i..i + n], &x[i..i + n], n, true);
        let mut gl = vec![1.0f32; n];
        let mut gr = vec![1.0f32; n];
        gate.apply_gain(&mut gl, &mut gr, n, true);
        out[i..i + n].copy_from_slice(&gl);
        i += n;
    }
}

// Exercises direct step changes in gate threshold (`set_threshold` at t0 and t1).
fn current_path(x: &[f32], t0: usize, t1: usize) -> Vec<f32> {
    let n = x.len();
    let mut g = vec![1.0f32; n];
    let mut gate = MusicalNoiseGate::new(FS);
    trace_segment(&mut gate, x, 0, t0, &mut g);
    gate.set_threshold(PROFILE_DB, true);
    trace_segment(&mut gate, x, t0, t1, &mut g);
    gate.set_threshold(-90.0, false);
    trace_segment(&mut gate, x, t1, n, &mut g);
    g
}

// Candidate 10 ms linear crossfade ramp over RAMP (480) samples between bypass and profiled gate.
fn o1_path(x: &[f32], t0: usize, t1: usize) -> Vec<f32> {
    let n = x.len();
    let mut track = vec![1.0f32; n];
    let mut prof = MusicalNoiseGate::new(FS);
    trace_segment(&mut prof, x, 0, t0, &mut track);
    prof.set_threshold(PROFILE_DB, true);
    trace_segment(&mut prof, x, t0, n, &mut track);
    let mut g = vec![1.0f32; n];
    for i in 0..n {
        g[i] = if i < t0 {
            1.0
        } else if i < t0 + RAMP {
            let w = (i - t0 + 1) as f32 / RAMP as f32;
            (1.0 - w) + w * track[i]
        } else if i < t1 {
            track[i]
        } else if i < t1 + RAMP {
            let w = (i - t1 + 1) as f32 / RAMP as f32;
            (1.0 - w) * track[i] + w
        } else {
            1.0
        };
    }
    g
}

fn steady_reference(x: &[f32]) -> Vec<f32> {
    let mut g = vec![1.0f32; N];
    let mut gate = MusicalNoiseGate::new(FS);
    gate.set_threshold(PROFILE_DB, true);
    trace_segment(&mut gate, x, 0, N, &mut g);
    g
}

fn excess_ratio(x: &[f32], g: &[f32], g_ref: &[f32], event: usize) -> f64 {
    let lo = event.saturating_sub(WINDOW).max(1);
    let hi = (event + WINDOW).min(N);
    let e = |i: usize| f64::from(x[i]) * (f64::from(g[i]) - f64::from(g_ref[i]));
    let mut max_de = 0.0f64;
    let mut max_dx = 0.0f64;
    for i in lo..hi {
        max_de = max_de.max((e(i) - e(i - 1)).abs());
        max_dx = max_dx.max(f64::from(x[i] - x[i - 1]).abs());
    }
    max_de / max_dx.max(1e-12)
}

fn db(g: f32) -> f64 {
    20.0 * f64::from(g).max(1e-30).log10()
}

#[derive(Clone, Copy, Default)]
struct Stats {
    max_abs_dy: f64,
    jump_ratio: f64,
    max_db_step: f64,
    min_gain_ramp: f64,
    gain_at_event: f64,
}

fn stats(x: &[f32], g: &[f32], event: usize) -> Stats {
    let lo = event.saturating_sub(WINDOW).max(1);
    let hi = (event + WINDOW).min(N);
    let y = |i: usize| f64::from(x[i]) * f64::from(g[i]);
    let mut max_dy = 0.0f64;
    let mut max_dx = 0.0f64;
    let mut max_db = 0.0f64;
    for i in lo..hi {
        max_dy = max_dy.max((y(i) - y(i - 1)).abs());
        max_dx = max_dx.max(f64::from(x[i] - x[i - 1]).abs());
        max_db = max_db.max((db(g[i]) - db(g[i - 1])).abs());
    }
    let ramp_end = (event + RAMP).min(N);
    let min_gain = g[event..ramp_end]
        .iter()
        .fold(f64::INFINITY, |m, &v| m.min(f64::from(v)));
    Stats {
        max_abs_dy: max_dy,
        jump_ratio: max_dy / max_dx.max(1e-12),
        max_db_step: max_db,
        min_gain_ramp: min_gain,
        gain_at_event: f64::from(g[event]),
    }
}

fn worst(acc: &mut Stats, s: Stats) {
    acc.max_abs_dy = acc.max_abs_dy.max(s.max_abs_dy);
    acc.jump_ratio = acc.jump_ratio.max(s.jump_ratio);
    acc.max_db_step = acc.max_db_step.max(s.max_db_step);
    acc.min_gain_ramp = if acc.min_gain_ramp == 0.0 {
        s.min_gain_ramp
    } else {
        acc.min_gain_ramp.min(s.min_gain_ramp)
    };
}

#[test]
fn gate_profile_transition_bounds_and_continuity() {
    let short_n = 4_800;
    let t0 = 960;
    let t1 = 2_880;
    for &amp in &[0.01f32, 0.5] {
        let x = sine_len(1000.0, amp, short_n);
        let cur = current_path(&x, t0, t1);
        let o1 = o1_path(&x, t0, t1);
        for g in [&cur, &o1] {
            assert!(
                g.iter()
                    .all(|v| v.is_finite() && *v >= 0.0 && *v <= 1.0 + 1e-6),
                "gate transition gain out of bounds for amp={amp}"
            );
        }
        // O1 crossfade ramp starts smoothly from unity gain at `t0`.
        assert!(
            (o1[t0] - 1.0).abs() < 0.02,
            "o1 ramp at t0 jumped unexpectedly: {}",
            o1[t0]
        );
    }
}

#[test]
#[ignore = "long: gate profile transition measurement probe; run explicitly"]
fn gate_profile_transition_probe() {
    let amps: [(&str, f32); 4] = [
        ("-100dBFS", 1e-5),
        ("-40dBFS", 0.01),
        ("-20dBFS", 0.1),
        ("-6dBFS", 0.5),
    ];
    let mut worst_current_fwd = Stats::default();
    let mut worst_current_rev = Stats::default();
    let mut worst_o1_fwd = Stats::default();
    let mut worst_o1_rev = Stats::default();
    let mut worst_excess_cur = 0.0f64;
    let mut worst_excess_o1 = 0.0f64;
    let mut worst_ref_step = 0.0f64;
    let mut worst_o1_step_above = 0.0f64;

    // Pair block-aligned (9600 = 150*64) and unaligned (9613) transition indices against the steady-state baseline.
    for &(label, amp) in &amps {
        for &freq in &[100.0f64, 1000.0] {
            let x = sine(freq, amp);
            let g_ref = steady_reference(&x);
            for &t0 in &[9_600usize, 9_613] {
                let t1 = t0 + EVENT_SPAN;
                let cur = current_path(&x, t0, t1);
                let o1 = o1_path(&x, t0, t1);
                for g in [&cur, &o1] {
                    assert!(
                        g.iter()
                            .all(|v| v.is_finite() && *v >= 0.0 && *v <= 1.0 + 1e-6)
                    );
                }
                let ex_cur = excess_ratio(&x, &cur, &g_ref, t0);
                let ex_o1 = excess_ratio(&x, &o1, &g_ref, t0);
                worst_excess_cur = worst_excess_cur.max(ex_cur);
                worst_excess_o1 = worst_excess_o1.max(ex_o1);
                let cf = stats(&x, &cur, t0);
                let cr = stats(&x, &cur, t1);
                let of = stats(&x, &o1, t0);
                let ref_step = stats(&x, &g_ref, t0).max_db_step;
                worst_ref_step = worst_ref_step.max(ref_step);
                worst_o1_step_above = if amp >= 0.01 {
                    worst_o1_step_above.max(of.max_db_step)
                } else {
                    worst_o1_step_above
                };
                let or = stats(&x, &o1, t1);
                worst(&mut worst_current_fwd, cf);
                worst(&mut worst_current_rev, cr);
                worst(&mut worst_o1_fwd, of);
                worst(&mut worst_o1_rev, or);
                eprintln!(
                    "{label:>9} f={freq:>6.0} t0={t0:>5} | cur fwd dy={:.3e} ratio={:.3} exc={:.3} dB={:.1} g0={:.2e} | o1 fwd dy={:.3e} ratio={:.3} exc={:.3} dB={:.1} minG10ms={:.3e} g0={:.3e} | cur rev dy={:.3e} dB={:.1} | o1 rev dy={:.3e} ratio={:.3} dB={:.1}",
                    cf.max_abs_dy,
                    cf.jump_ratio,
                    ex_cur,
                    cf.max_db_step,
                    cf.gain_at_event,
                    of.max_abs_dy,
                    of.jump_ratio,
                    ex_o1,
                    of.max_db_step,
                    of.min_gain_ramp,
                    of.gain_at_event,
                    cr.max_abs_dy,
                    cr.max_db_step,
                    or.max_abs_dy,
                    or.jump_ratio,
                    or.max_db_step,
                );
            }
        }
    }
    eprintln!("WORST excess cur={worst_excess_cur:.3} o1={worst_excess_o1:.3}");
    eprintln!(
        "M1 informative: max dB/sample O1 (above -40 dBFS)={worst_o1_step_above:.3} regime reference={worst_ref_step:.3}"
    );
    eprintln!(
        "WORST cur_fwd dy={:.3e} ratio={:.3} dB={:.1} | cur_rev dy={:.3e} ratio={:.3} dB={:.1}",
        worst_current_fwd.max_abs_dy,
        worst_current_fwd.jump_ratio,
        worst_current_fwd.max_db_step,
        worst_current_rev.max_abs_dy,
        worst_current_rev.jump_ratio,
        worst_current_rev.max_db_step,
    );
    eprintln!(
        "WORST o1_fwd dy={:.3e} ratio={:.3} dB={:.1} minG={:.3e} | o1_rev dy={:.3e} ratio={:.3} dB={:.1}",
        worst_o1_fwd.max_abs_dy,
        worst_o1_fwd.jump_ratio,
        worst_o1_fwd.max_db_step,
        worst_o1_fwd.min_gain_ramp,
        worst_o1_rev.max_abs_dy,
        worst_o1_rev.jump_ratio,
        worst_o1_rev.max_db_step,
    );
}
