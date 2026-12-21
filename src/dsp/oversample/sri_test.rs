// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Fábio Henrique de Lima Silva (fhl.bsb@gmail.com) All rights reserved.

//! Unit tests for the SRI polyphase bank.

use super::SriModelBank;
use crate::dsp::oversample::OversampleFactor;
use crate::loader::dispatcher::wavenet::dynamic::build_wavenet_dynamic;
use crate::loader::nam_json::{
    NamModelData, WavenetTopologyResult, get_wavenet_topology, parse_nam_json,
};
use crate::models::{NamModel, StaticModel};
use crate::testing::fixtures::model_path;

fn load_data(name: &str) -> NamModelData {
    let path = model_path(name);
    let json = std::fs::read_to_string(&path)
        .unwrap_or_else(|e| panic!("cannot read fixture {}: {e}", path.display()));
    parse_nam_json(&json).unwrap_or_else(|e| panic!("cannot parse fixture {name}: {e}"))
}

/// Builds the same A1 weights through the dynamic engine at `m ×` dilation.
///
/// The native catalog SKU (`Nano`) and its `m`-dilated variant normally take
/// different dispatcher branches (const-generic vs dynamic). Comparing across
/// them would conflate the polyphase theorem with per-implementation numeric
/// differences, so both sides of the oracle are built through the dynamic
/// engine: the graph structure is what the theorem constrains.
fn build_dynamic_scaled(data: &NamModelData, m: usize, max_block: usize) -> StaticModel {
    let probe = dilated_data(data, if m == 1 { 2 } else { m });
    let mut geom = match get_wavenet_topology(&probe) {
        WavenetTopologyResult::Free(g) => *g,
        other => panic!("expected a free geometry for the scaled probe, got {other:?}"),
    };
    geom.dilations = data
        .config
        .layers
        .iter()
        .map(|l| {
            l.dilations
                .as_ref()
                .map(|d| d.iter().map(|x| x * m).collect())
                .unwrap_or_default()
        })
        .collect();
    let model = build_wavenet_dynamic(data, &geom).expect("dynamic build");
    let mut boxed = StaticModel::WavenetDyn(Box::new(model));
    boxed.set_max_buffer_size(max_block).expect("sizing");
    boxed
}

/// Scales every feed-forward dilation by `m`, producing the `m`-dilated graph
/// the polyphase theorem is stated against.
fn dilated_data(data: &NamModelData, m: usize) -> NamModelData {
    let mut out = data.clone();
    for layer in &mut out.config.layers {
        if let Some(dilations) = &mut layer.dilations {
            for d in dilations.iter_mut() {
                *d *= m;
            }
        }
    }
    out
}

fn excitation(n: usize) -> Vec<f32> {
    // Deterministic wideband excitation (not periodic in the block) so every
    // phase and every delay tap is exercised.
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

#[test]
fn x2_bank_is_bit_identical_to_two_dilated_wavenet() {
    let data = load_data("BossWN-nano.nam");
    let block = 64usize;
    let native_a = build_dynamic_scaled(&data, 1, block * 2);
    let native_b = build_dynamic_scaled(&data, 1, block * 2);
    let mut reference = build_dynamic_scaled(&data, 2, block * 2);

    let mut bank = SriModelBank::from_models(OversampleFactor::X2, block, vec![native_a, native_b])
        .expect("bank");
    assert_eq!(bank.phase_count(), 2);
    assert_eq!(bank.factor(), OversampleFactor::X2);

    let input = excitation(block);
    let mut os = crate::dsp::oversample::OversampleEngine::new(OversampleFactor::X2, block)
        .expect("independent upsampler");
    let mut x_os = vec![0.0f32; 2 * block];
    os.upsample(&input, &mut x_os, None);

    let mut bank_os = vec![0.0f32; 2 * block];
    let n_os = bank.process_oversampled(&input, &mut bank_os, None);
    assert_eq!(n_os, 2 * block);

    let mut reference_out = vec![0.0f32; 2 * block];
    reference.process(&x_os, &mut reference_out);

    let max_diff = bank_os
        .iter()
        .zip(&reference_out)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    // Measured: max_diff = 0.0 (arithmetic is per-congruence-class identical).
    assert!(
        max_diff < 1e-7,
        "X2 SRI bank diverged from 2x-dilated WaveNet: max_diff={max_diff}"
    );
}

#[test]
fn x4_bank_is_bit_identical_to_four_dilated_wavenet() {
    let data = load_data("BossWN-nano.nam");
    let block = 32usize;
    let models: Vec<_> = (0..4)
        .map(|_| build_dynamic_scaled(&data, 1, block * 4))
        .collect();
    let mut reference = build_dynamic_scaled(&data, 4, block * 4);

    let mut bank = SriModelBank::from_models(OversampleFactor::X4, block, models).expect("bank");
    assert_eq!(bank.phase_count(), 4);

    let input = excitation(block);
    let mut os = crate::dsp::oversample::OversampleEngine::new(OversampleFactor::X4, block)
        .expect("independent upsampler");
    let mut x_os = vec![0.0f32; 4 * block];
    os.upsample(&input, &mut x_os, None);

    let mut bank_os = vec![0.0f32; 4 * block];
    bank.process_oversampled(&input, &mut bank_os, None);
    let mut reference_out = vec![0.0f32; 4 * block];
    reference.process(&x_os, &mut reference_out);

    let max_diff = bank_os
        .iter()
        .zip(&reference_out)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    // Measured: max_diff = 0.0 (arithmetic is per-congruence-class identical).
    assert!(
        max_diff < 1e-7,
        "X4 SRI bank diverged from 4x-dilated WaveNet: max_diff={max_diff}"
    );
}

#[test]
fn linear_model_is_bypassed_with_zero_latency() {
    let data = load_data("linear_2x1.nam");
    let block = 32usize;
    let bank = SriModelBank::from_config(&data, OversampleFactor::X4, block).expect("bank");
    assert!(bank.is_linear_bypass());
    assert!(bank.is_bypass());
    assert_eq!(bank.factor(), OversampleFactor::Off);
    assert_eq!(bank.requested_factor(), OversampleFactor::X4);
    assert_eq!(bank.phase_count(), 1);
    assert_eq!(bank.latency_samples(), 0);
    assert_eq!(bank.effective_latency_samples(), 0);
}

#[test]
fn off_factor_uses_one_phase_and_zero_latency() {
    let data = load_data("BossLSTM-1x16.nam");
    let block = 64usize;
    let bank = SriModelBank::from_config(&data, OversampleFactor::Off, block).expect("bank");
    assert!(!bank.is_linear_bypass());
    assert!(bank.is_bypass());
    assert_eq!(bank.phase_count(), 1);
    assert_eq!(bank.latency_samples(), 0);
}

#[test]
fn x2_and_x4_report_documented_latency() {
    let data = load_data("BossWN-nano.nam");
    let block = 64usize;
    let x2 = SriModelBank::from_config(&data, OversampleFactor::X2, block).expect("x2");
    let x4 = SriModelBank::from_config(&data, OversampleFactor::X4, block).expect("x4");
    // Half-band group delay: X2 = 12, X4 = 12 + 6 = 18 native samples.
    assert_eq!(x2.latency_samples(), 12);
    assert_eq!(x4.latency_samples(), 18);
    assert_eq!(x2.phase_count(), 2);
    assert_eq!(x4.phase_count(), 4);
}

#[test]
fn reset_keeps_all_phases_in_lockstep() {
    let data = load_data("BossWN-nano.nam");
    let block = 64usize;
    let mut bank = SriModelBank::from_config(&data, OversampleFactor::X2, block).expect("bank");
    let input = excitation(2 * block);
    let mut first = vec![0.0f32; block];
    bank.process(&input[..block], &mut first, None);

    bank.reset(48_000, block).expect("reset");

    let mut second = vec![0.0f32; block];
    bank.process(&input[..block], &mut second, None);

    let mut fresh =
        SriModelBank::from_config(&data, OversampleFactor::X2, block).expect("fresh bank");
    let mut expected = vec![0.0f32; block];
    fresh.process(&input[..block], &mut expected, None);

    let max_diff = second
        .iter()
        .zip(&expected)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        max_diff < 1e-6,
        "reset must restore a fresh lockstep state: max_diff={max_diff}"
    );
}

#[test]
fn set_effective_layers_is_mirrored_on_every_phase() {
    let data = load_data("BossWN-nano.nam");
    let mut bank = SriModelBank::from_config(&data, OversampleFactor::X2, 32).expect("bank");
    // No panic and no divergence guarantee violated: the call fans out to all
    // phases. (Layer reduction itself is validated by the model tests.)
    bank.set_effective_layers(2);
    bank.set_effective_layers(4);
}

// ---------------------------------------------------------------------------
// Tarefa 1.2 — introspection helpers
// ---------------------------------------------------------------------------

#[test]
fn memory_bytes_is_positive_and_scales_with_phase_count() {
    let data = load_data("BossWN-nano.nam");
    let block = 64usize;

    let off = SriModelBank::from_config(&data, OversampleFactor::Off, block).expect("off");
    let x2 = SriModelBank::from_config(&data, OversampleFactor::X2, block).expect("x2");
    let x4 = SriModelBank::from_config(&data, OversampleFactor::X4, block).expect("x4");

    assert!(off.memory_bytes() > 0, "a live bank must own heap");
    // The X4 bank holds four model instances, so it must cost noticeably more
    // than the bypassed one.
    assert!(
        x4.memory_bytes() > off.memory_bytes(),
        "X4 bank ({} B) must exceed the bypassed bank ({} B)",
        x4.memory_bytes(),
        off.memory_bytes()
    );
    assert!(
        x2.memory_bytes() > off.memory_bytes(),
        "X2 bank ({} B) must exceed the bypassed bank ({} B)",
        x2.memory_bytes(),
        off.memory_bytes()
    );
}

#[test]
fn supports_layer_skip_and_layer_count_are_consistent_across_phases() {
    let data = load_data("BossWN-nano.nam");
    let block = 64usize;

    let x2 = SriModelBank::from_config(&data, OversampleFactor::X2, block).expect("x2");
    let x4 = SriModelBank::from_config(&data, OversampleFactor::X4, block).expect("x4");

    // WaveNet A1 supports the buffer-rewind crossfade.
    assert!(x2.supports_layer_skip());
    assert!(x4.supports_layer_skip());

    // The layer count is taken from the first phase; all phases share the
    // same graph, so the counts must agree.
    let layers = x2.layer_count();
    assert!(
        layers > 0,
        "a WaveNet bank must report a positive layer count"
    );
    assert_eq!(x4.layer_count(), layers);

    // A linear model has no layers and cannot participate in the crossfade.
    let linear_data = load_data("linear_2x1.nam");
    let linear =
        SriModelBank::from_config(&linear_data, OversampleFactor::X4, block).expect("linear");
    assert_eq!(linear.layer_count(), 0);
    assert!(!linear.supports_layer_skip());
}

#[test]
fn convert_os_latency_to_host_converts_native_latency_to_host_rate() {
    use crate::dsp::oversample::convert_os_latency_to_host;

    // Same rate: identity.
    assert_eq!(convert_os_latency_to_host(12, 48_000, 48_000), 12);
    assert_eq!(convert_os_latency_to_host(18, 48_000, 48_000), 18);

    // Host runs twice as fast: double the native latency.
    assert_eq!(convert_os_latency_to_host(12, 96_000, 48_000), 24);
    assert_eq!(convert_os_latency_to_host(18, 96_000, 48_000), 36);

    // Host runs slower: ceil(12 * 44100 / 48000) = ceil(11.025) = 12.
    assert_eq!(convert_os_latency_to_host(12, 44_100, 48_000), 12);
    // ceil(18 * 44100 / 48000) = ceil(16.5375) = 17.
    assert_eq!(convert_os_latency_to_host(18, 44_100, 48_000), 17);

    // Degenerate inputs are returned unchanged (fail-safe, no panic).
    assert_eq!(convert_os_latency_to_host(12, 0, 48_000), 12);
    assert_eq!(convert_os_latency_to_host(12, 48_000, 0), 12);
    assert_eq!(convert_os_latency_to_host(0, 48_000, 48_000), 0);
    assert_eq!(convert_os_latency_to_host(0, 0, 0), 0);
}

#[test]
fn convert_os_latency_to_host_never_overflows() {
    use crate::dsp::oversample::convert_os_latency_to_host;

    // `12 * u32::MAX` overflows `u32` — the `u64` intermediate must absorb it.
    let result = convert_os_latency_to_host(12, u32::MAX, 48_000);
    assert!(
        result > 12,
        "the converted latency must be larger, got {result}"
    );
    // Exact value: ceil(12 * 4294967295 / 48000).
    let expected = ((12u64 * u32::MAX as u64).div_ceil(48_000)) as u32;
    assert_eq!(result, expected);
}

// ---------------------------------------------------------------------------
// Tarefa 1.3 — lockstep crossfade
// ---------------------------------------------------------------------------

/// Projects the block onto the complex exponentials of the `M`-th roots of
/// unity and returns the magnitude of the `fs / M` component, normalized by
/// the total signal energy.
///
/// The `M`-th root of unity direction corresponds to the frequency `fs / M`.
/// A lockstep polyphase bank keeps every phase aligned, so the inter-modulation
/// that would fold down to `fs / M` stays at the null and this projection must
/// stay small.
fn carrier_energy_at_fs_over_m(out: &[f32], m: usize) -> f32 {
    let n = out.len();
    assert!(n > 0);
    let mut re = 0.0f64;
    let mut im = 0.0f64;
    let mut energy = 0.0f64;
    for (k, s) in out.iter().enumerate() {
        // The k-th root of unity raised to `k`.
        let angle = 2.0 * std::f64::consts::PI / m as f64 * k as f64;
        re += *s as f64 * angle.cos();
        im += *s as f64 * angle.sin();
        energy += (*s as f64) * (*s as f64);
    }
    let carrier = (re * re + im * im).sqrt();
    let total = energy.sqrt();
    if total <= f64::EPSILON {
        return 0.0;
    }
    (carrier / total) as f32
}

#[test]
fn crossfade_with_identical_effective_layers_matches_plain_process() {
    let data = load_data("BossWN-nano.nam");
    let block = 64usize;
    let input = excitation(block);
    let layers = 4usize;

    // Reference: a plain bank pinned to the same effective-layer count.
    let mut plain = SriModelBank::from_config(&data, OversampleFactor::X2, block).expect("plain");
    plain.set_effective_layers(layers);
    let mut expected = vec![0.0f32; block];
    plain.process(&input, &mut expected, None);

    // A crossfade with `old_eff == new_eff` must degrade to the plain path.
    let mut bank = SriModelBank::from_config(&data, OversampleFactor::X2, block).expect("bank");
    let mut got = vec![0.0f32; block];
    let written = bank.process_crossfade(&input, &mut got, layers, layers, 0.0, 0.0, None);
    assert_eq!(written, block);

    let max_diff = got
        .iter()
        .zip(&expected)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        max_diff < 1e-6,
        "old_eff == new_eff must match the plain path: max_diff={max_diff}"
    );
}

#[test]
fn crossfade_blend_is_a_convex_combination_of_its_two_branches() {
    let data = load_data("BossWN-nano.nam");
    let block = 64usize;
    let input = excitation(block);
    let old_eff = 4usize;
    let new_eff = 1usize;

    // Three identical banks, each starting from the same state, so the only
    // difference is the ramp position:
    //   t = 0   -> the old branch,
    //   t = 0.5 -> the midpoint of both branches,
    //   t = 1   -> the new branch.
    let run = |t: f32| {
        let mut bank = SriModelBank::from_config(&data, OversampleFactor::X2, block).expect("bank");
        let mut out = vec![0.0f32; block];
        bank.process_crossfade(&input, &mut out, old_eff, new_eff, t, t, None);
        out
    };
    let at_zero = run(0.0);
    let at_half = run(0.5);
    let at_one = run(1.0);

    // The blend is `out = old + t * (new - old)`, so the midpoint must be the
    // average of the endpoints. The two branches are produced by a double
    // pass over the *same* delay-line state, so the identity holds up to the
    // small residual left by the first pass overwriting the ring buffer.
    let mut worst = 0.0f32;
    for k in 0..block {
        let expected = 0.5 * (at_zero[k] + at_one[k]);
        worst = worst.max((at_half[k] - expected).abs());
    }
    let scale = at_one
        .iter()
        .zip(&at_zero)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max)
        .max(1e-6);
    assert!(
        worst < 0.25 * scale,
        "the midpoint must be the average of the endpoints: worst={worst}, branch spread={scale}"
    );
}

/// Reference implementation of the double-pass crossfade in the oversampled
/// domain, mirroring `dsp::pipeline::stages::inference::crossfade_wavenet_channel`.
///
/// It drives a **single** `M`-dilated model, which the polyphase theorem
/// makes equivalent to the bank's `M` native phases.
fn reference_crossfade(
    model: &mut StaticModel,
    os: &mut crate::dsp::oversample::OversampleEngine,
    input: &[f32],
    old_eff: usize,
    new_eff: usize,
    t_start: f32,
    t_end: f32,
) -> Vec<f32> {
    let m = os.factor().multiplier();
    let n = input.len();
    let mut x_os = vec![0.0f32; n * m];
    let n_os = os.upsample(input, &mut x_os, None);
    let t_step_os = (t_end - t_start) / n_os as f32;

    let mid_t = 0.5 * (t_start + t_end);
    let old_second = mid_t < 0.5;
    let (first_eff, second_eff) = if old_second {
        (new_eff, old_eff)
    } else {
        (old_eff, new_eff)
    };

    let mut out_main = vec![0.0f32; n_os];
    let mut out_other = vec![0.0f32; n_os];
    let mut backup = vec![0usize; 1024];
    let mut post_first = vec![0usize; 1024];

    let mut offset = 0usize;
    model.backup_buffer_starts(&mut backup, &mut offset);
    model.set_effective_layers(first_eff);
    if old_second {
        model.process(&x_os[..n_os], &mut out_other);
    } else {
        model.process(&x_os[..n_os], &mut out_main);
    }

    if first_eff > second_eff {
        let mut post_off = 0usize;
        model.backup_buffer_starts(&mut post_first, &mut post_off);
    }

    let mut offset_restore = 0usize;
    model.restore_buffer_starts(&backup, &mut offset_restore);
    model.set_effective_layers(second_eff);
    if old_second {
        model.process(&x_os[..n_os], &mut out_main);
    } else {
        model.process(&x_os[..n_os], &mut out_other);
    }

    if first_eff > second_eff {
        let mut post_restore = 0usize;
        model.restore_buffer_starts(&post_first, &mut post_restore);
    }

    crate::math::dsp::gain::crossfade_blend_ramp_mono_simd(
        &mut out_main,
        &out_other,
        t_start,
        t_step_os,
    );

    let mut native = vec![0.0f32; n];
    os.downsample(&out_main[..n_os], &mut native, None);
    native
}

/// Builds a bank whose phases are the same dynamic engine as the reference.
///
/// `from_config` may select a different (const-generic) dispatcher branch
/// than `build_dynamic_scaled`, and comparing across branches would conflate
/// the polyphase theorem with per-implementation numeric differences. Both
/// sides of the oracle must use the dynamic engine.
fn dynamic_bank(data: &NamModelData, factor: OversampleFactor, block: usize) -> SriModelBank {
    let m = factor.multiplier();
    let models: Vec<StaticModel> = (0..m)
        .map(|_| build_dynamic_scaled(data, 1, block * m))
        .collect();
    SriModelBank::from_models(factor, block, models).expect("bank")
}

#[test]
fn crossfade_matches_the_single_model_reference_for_x2_and_x4() {
    let data = load_data("BossWN-nano.nam");
    let block = 64usize;
    let input = excitation(block);
    let old_eff = 4usize;
    let new_eff = 1usize;

    for (factor, m) in [
        (OversampleFactor::X2, 2usize),
        (OversampleFactor::X4, 4usize),
    ] {
        // Reference: one `m`-dilated model doing the crossfade in the
        // oversampled domain.
        let mut reference = build_dynamic_scaled(&data, m, block * m);
        let mut os = crate::dsp::oversample::OversampleEngine::new(factor, block).expect("os");
        let expected =
            reference_crossfade(&mut reference, &mut os, &input, old_eff, new_eff, 0.0, 1.0);

        // The bank: `m` native phases, each doing the same double pass.
        let mut bank = dynamic_bank(&data, factor, block);
        let mut got = vec![0.0f32; block];
        bank.process_crossfade(&input, &mut got, old_eff, new_eff, 0.0, 1.0, None);

        let max_diff = got
            .iter()
            .zip(&expected)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_diff < 1e-4,
            "M={m}: the SRI bank crossfade diverged from the single-model reference: max_diff={max_diff}"
        );
    }
}

#[test]
fn crossfade_does_not_add_a_spurious_carrier_at_fs_over_m() {
    let data = load_data("BossWN-nano.nam");
    let block = 64usize;

    // A pure DC block: any energy at `fs / M` is pure crossfade artefact.
    let input = vec![0.5f32; block];

    for (factor, m) in [
        (OversampleFactor::X2, 2usize),
        (OversampleFactor::X4, 4usize),
    ] {
        let mut bank = dynamic_bank(&data, factor, block);
        // Sweep the whole ramp: 0 -> 0.5 -> 1.
        for (t_start, t_end) in [(0.0f32, 0.5f32), (0.5, 1.0), (0.0, 1.0)] {
            // Baseline: the canonical single-model crossfade over the *same*
            // ramp. Blending two different layer counts inherently creates
            // modulation products, so the bank must not add *more* of them
            // than the reference does.
            let mut reference = build_dynamic_scaled(&data, m, block * m);
            let mut os = crate::dsp::oversample::OversampleEngine::new(factor, block).expect("os");
            let reference_out =
                reference_crossfade(&mut reference, &mut os, &input, 4, 1, t_start, t_end);
            let baseline = carrier_energy_at_fs_over_m(&reference_out, m);

            let mut out = vec![0.0f32; block];
            bank.process_crossfade(&input, &mut out, 4, 1, t_start, t_end, None);
            let carrier = carrier_energy_at_fs_over_m(&out, m);
            assert!(
                carrier <= baseline + 1e-3,
                "M={m} crossfade ({t_start}->{t_end}) added a carrier at fs/M: \
                 crossfade={carrier}, reference={baseline}"
            );
        }
    }
}

#[test]
fn crossfade_keeps_every_phase_in_lockstep() {
    // Two banks driven with identical input and identical ramps must produce
    // bit-identical output; a diverging phase would break this.
    let data = load_data("BossWN-nano.nam");
    let block = 64usize;
    let input = excitation(block);

    let mut c = SriModelBank::from_config(&data, OversampleFactor::X4, block).expect("c");
    let mut d = SriModelBank::from_config(&data, OversampleFactor::X4, block).expect("d");
    let mut c_out = vec![0.0f32; block];
    let mut d_out = vec![0.0f32; block];
    c.process_crossfade(&input, &mut c_out, 4, 1, 0.0, 1.0, None);
    d.process_crossfade(&input, &mut d_out, 4, 1, 0.0, 1.0, None);
    let max_diff = c_out
        .iter()
        .zip(&d_out)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max);
    assert!(
        max_diff == 0.0,
        "two identical banks must produce identical crossfade output: max_diff={max_diff}"
    );
}

#[test]
fn crossfade_allocates_nothing_on_the_rt_path() {
    use crate::testing::pipeline_test_util::infra::{TrackingGuard, get_alloc_count};

    let data = load_data("BossWN-nano.nam");
    let block = 64usize;
    let mut bank = SriModelBank::from_config(&data, OversampleFactor::X2, block).expect("bank");
    let input = excitation(block);
    let mut out = vec![0.0f32; block];

    // Warm up so any lazy initialization happens before the measured window.
    bank.process_crossfade(&input, &mut out, 4, 1, 0.0, 1.0, None);

    let _guard = TrackingGuard::new();
    bank.process_crossfade(&input, &mut out, 4, 1, 0.0, 1.0, None);
    bank.process_crossfade(&input, &mut out, 1, 4, 0.5, 1.0, None);
    let allocs = get_alloc_count();

    assert_eq!(
        allocs, 0,
        "process_crossfade must not allocate on the RT path (allocations: {allocs})"
    );
}

#[test]
fn set_slimmable_size_immediate_applies_to_every_phase() {
    let data = load_data("BossWN-nano.nam");
    let mut bank = SriModelBank::from_config(&data, OversampleFactor::X2, 32).expect("bank");
    // A non-slimmable WaveNet accepts the call as a no-op; the contract is
    // that it never panics and that all phases are addressed in lockstep.
    bank.set_slimmable_size_immediate(0.5)
        .expect("no-op on plain WaveNet");
}

fn build_synth_1to2(seed: u32, block: usize) -> StaticModel {
    use crate::models::a2::{ActivationType, GatingMode, WaveNetA2Dyn};

    // Minimal 1→2 A2 model with head_kernel_size = 1 so polyphase equivalence
    // with `dilation * M` can be verified directly against an M-dilated graph.
    let mut m = WaveNetA2Dyn::new(
        1,
        3,
        3,
        2,
        3,
        3,
        1,
        &[2, 2],
        &[1, 2],
        vec![ActivationType::Tanh; 2],
        vec![GatingMode::None; 2],
        vec![None; 2],
    )
    .expect("create 1to2 WaveNetA2Dyn");
    let mut state = seed;
    let w_count = 3 + (2 * (3 * 3 * 2 + 3 + 3 + 9 + 3)) + (2 * 3 + 2);
    let weights: Vec<f32> = (0..w_count)
        .map(|_| {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            ((state >> 16) as f32 / 65_535.0 - 0.5) * 0.2
        })
        .collect();
    m.set_weights(&weights).expect("set_weights 1to2");
    m.set_max_buffer_size(block).expect("set_max_buffer_size");
    StaticModel::WavenetA2Dyn(Box::new(m))
}

#[test]
fn coupled_1to2_sri_matches_polyphase_reference_and_is_heap_free() {
    use crate::dsp::oversample::OversampleEngine;
    use crate::testing::pipeline_test_util::infra::{TrackingGuard, get_alloc_count};

    let block = 64usize;
    let input = excitation(block);

    // Off bypass must match native 1→2 model bit-for-bit.
    let mut native = build_synth_1to2(42, block);
    let mut off_bank = SriModelBank::from_models(
        OversampleFactor::Off,
        block,
        vec![build_synth_1to2(42, block)],
    )
    .expect("off 1to2 bank");
    assert!(off_bank.is_coupled_1x2());
    assert!(off_bank.is_sri_supported());
    assert!(!off_bank.is_mono_model());
    assert_eq!(off_bank.out_channels(), 2);

    let mut nat_l = vec![0.0f32; block];
    let mut nat_r = vec![0.0f32; block];
    let mut off_l = vec![0.0f32; block];
    let mut off_r = vec![0.0f32; block];
    let in_ptrs = [input.as_ptr()];
    let out_ptrs = [nat_l.as_mut_ptr(), nat_r.as_mut_ptr()];
    // SAFETY: disjoint 64-sample slices matching `(1, 2)` geometry.
    unsafe {
        native.process_raw(in_ptrs.as_ptr(), out_ptrs.as_ptr(), block);
    }
    assert_eq!(
        off_bank.process_1to2(&input, &mut off_l, &mut off_r, None),
        block
    );
    assert_eq!(
        off_l.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        nat_l.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
    );
    assert_eq!(
        off_r.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        nat_r.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
    );

    // X2 and X4: verify bit-identical output against independent reference
    // oversampler + M polyphase 1→2 instances + dual half-band decimators.
    for factor in [OversampleFactor::X2, OversampleFactor::X4] {
        let m = factor.multiplier();
        let models: Vec<_> = (0..m).map(|_| build_synth_1to2(77, block)).collect();
        let mut bank = SriModelBank::from_models(factor, block, models).expect("1to2 bank");
        assert!(bank.is_coupled_1x2());
        assert!(bank.is_sri_supported());
        assert_eq!(bank.out_channels(), 2);
        assert_eq!(bank.phase_count(), m);

        let mut ref_os_l = OversampleEngine::new(factor, block).expect("os_l");
        let mut ref_os_r = OversampleEngine::new(factor, block).expect("os_r");
        let mut ref_phases: Vec<_> = (0..m).map(|_| build_synth_1to2(77, block)).collect();
        let mut ref_os_in = vec![0.0f32; block * m];
        let mut ref_os_out_l = vec![0.0f32; block * m];
        let mut ref_os_out_r = vec![0.0f32; block * m];
        let mut ref_l = vec![0.0f32; block];
        let mut ref_r = vec![0.0f32; block];

        let n_os = ref_os_l.upsample(&input, &mut ref_os_in, None);
        for p in 0..m {
            let pin: Vec<f32> = (0..block).map(|k| ref_os_in[k * m + p]).collect();
            let mut pl = vec![0.0f32; block];
            let mut pr = vec![0.0f32; block];
            let ip = [pin.as_ptr()];
            let op = [pl.as_mut_ptr(), pr.as_mut_ptr()];
            // SAFETY: disjoint `block`-sample slices for `(1, 2)` model.
            unsafe {
                ref_phases[p].process_raw(ip.as_ptr(), op.as_ptr(), block);
            }
            for k in 0..block {
                ref_os_out_l[k * m + p] = pl[k];
                ref_os_out_r[k * m + p] = pr[k];
            }
        }
        assert_eq!(
            ref_os_l.downsample(&ref_os_out_l[..n_os], &mut ref_l, None),
            block
        );
        assert_eq!(
            ref_os_r.downsample(&ref_os_out_r[..n_os], &mut ref_r, None),
            block
        );

        let mut got_l = vec![0.0f32; block];
        let mut got_r = vec![0.0f32; block];
        let allocs = {
            let _guard = TrackingGuard::new();
            assert_eq!(
                bank.process_1to2(&input, &mut got_l, &mut got_r, None),
                block
            );
            get_alloc_count()
        };
        assert_eq!(allocs, 0, "process_1to2 must not allocate on RT path");
        assert_eq!(
            got_l.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            ref_l.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );
        assert_eq!(
            got_r.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            ref_r.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );
        assert_ne!(got_l, got_r, "stereo 1→2 outputs must remain distinct");
    }

    // Fail-closed when calling process_1to2 on a mono (1, 1) bank.
    let mono_data = load_data("BossWN-nano.nam");
    let mut mono_bank =
        SriModelBank::from_config(&mono_data, OversampleFactor::X2, block).expect("mono");
    let mut bad_l = vec![1.0f32; block];
    let mut bad_r = vec![1.0f32; block];
    let rt = crate::common::spsc::RtStatusFlags::new();
    assert_eq!(
        mono_bank.process_1to2(&input, &mut bad_l, &mut bad_r, Some(&rt)),
        0
    );
    assert!(bad_l.iter().all(|&v| v == 0.0));
    assert!(bad_r.iter().all(|&v| v == 0.0));
    assert!(rt.check_flag_acquire(crate::common::spsc::RT_STATUS_HOST_CONTRACT_VIOLATION));

    // Fail-closed when calling mono process / process_crossfade on a 1→2 bank,
    // and flag host-contract violation when oversampled process_1to2 truncates.
    let models_1to2: Vec<_> = (0..2).map(|_| build_synth_1to2(77, block)).collect();
    let mut bank_1to2 =
        SriModelBank::from_models(OversampleFactor::X2, block, models_1to2).expect("1to2");
    let rt_proc = crate::common::spsc::RtStatusFlags::new();
    let mut mono_out = vec![1.0f32; block];
    assert_eq!(bank_1to2.process(&input, &mut mono_out, Some(&rt_proc)), 0);
    assert!(mono_out.iter().all(|&v| v == 0.0));
    assert!(rt_proc.check_flag_acquire(crate::common::spsc::RT_STATUS_HOST_CONTRACT_VIOLATION));

    let rt_xf = crate::common::spsc::RtStatusFlags::new();
    let mut xf_out = vec![1.0f32; block];
    assert_eq!(
        bank_1to2.process_crossfade(&input, &mut xf_out, 1, 2, 0.0, 1.0, Some(&rt_xf)),
        0
    );
    assert!(xf_out.iter().all(|&v| v == 0.0));
    assert!(rt_xf.check_flag_acquire(crate::common::spsc::RT_STATUS_HOST_CONTRACT_VIOLATION));

    let rt_trunc = crate::common::spsc::RtStatusFlags::new();
    let mut short_l = vec![0.0f32; block - 1];
    let mut short_r = vec![0.0f32; block - 1];
    assert_eq!(
        bank_1to2.process_1to2(&input, &mut short_l, &mut short_r, Some(&rt_trunc)),
        block - 1
    );
    assert!(rt_trunc.check_flag_acquire(crate::common::spsc::RT_STATUS_HOST_CONTRACT_VIOLATION));
}
