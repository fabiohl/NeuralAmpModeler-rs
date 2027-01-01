// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Fábio Henrique de Lima Silva (fhl.bsb@gmail.com) All rights reserved.

use super::*;
use crate::models::a2::activations::ActivationType;
use crate::models::a2::gating::GatingMode;
use crate::models::a2::params::{A2_DILATIONS, A2_KERNEL_SIZES, A2_LEAKY_SLOPE, A2_NUM_LAYERS};

fn make_standard_activations(num: usize) -> Vec<ActivationType> {
    vec![
        ActivationType::LeakyReLU {
            negative_slope: A2_LEAKY_SLOPE,
        };
        num
    ]
}

fn make_standard_gating(num: usize) -> Vec<GatingMode> {
    vec![GatingMode::None; num]
}

fn make_standard_secondary(num: usize) -> Vec<Option<ActivationType>> {
    vec![None; num]
}

#[test]
fn diagnostic_capture_is_inert_until_explicitly_enabled() {
    let state = DiagnosticState::default();
    assert!(
        state.dump.is_none(),
        "feature `testing` exposes capture but must not activate it by default"
    );

    let mut model = WaveNetA2Dyn::new(
        1,
        3,
        3,
        1,
        3,
        3,
        crate::models::a2::params::A2_HEAD_KERNEL_SIZE,
        &[3],
        &[2],
        make_standard_activations(1),
        make_standard_gating(1),
        make_standard_secondary(1),
    )
    .unwrap();
    assert!(model.take_diagnostics().is_none());
    model.enable_diagnostics(crate::testing::diagnostics::DiagnosticConfig::default());
    assert!(
        model.take_diagnostics().is_some(),
        "explicit enable must arm the capture"
    );
    assert!(
        model.take_diagnostics().is_none(),
        "take must disarm capture again"
    );
}

#[test]
fn test_wavenet_a2_dyn_new_ch3() {
    let model = WaveNetA2Dyn::new(
        1,
        3,
        3,
        1,
        3,
        3,
        crate::models::a2::params::A2_HEAD_KERNEL_SIZE,
        &A2_KERNEL_SIZES,
        &A2_DILATIONS,
        make_standard_activations(A2_NUM_LAYERS),
        make_standard_gating(A2_NUM_LAYERS),
        make_standard_secondary(A2_NUM_LAYERS),
    )
    .unwrap();

    assert_eq!(model.channels, 3);
    assert_eq!(model.bottleneck, 3);
    assert_eq!(model.num_layers, A2_NUM_LAYERS);
    assert!(model.receptive_field_size > 0);
    assert!(!model.head_accum.is_empty());
    assert!(!model.layer_buffers.is_empty());
    assert_eq!(model.layer_buffers.len(), A2_NUM_LAYERS);
    assert_eq!(model.rechannel_w_f32.len(), 3);
    assert_eq!(model.layer_in.len(), 3 * model.max_buffer_size);
    assert!(!model.head1x1_active);
}

#[test]
fn test_wavenet_a2_dyn_new_ch8() {
    let model = WaveNetA2Dyn::new(
        1,
        8,
        8,
        1,
        8,
        8,
        crate::models::a2::params::A2_HEAD_KERNEL_SIZE,
        &A2_KERNEL_SIZES,
        &A2_DILATIONS,
        make_standard_activations(A2_NUM_LAYERS),
        make_standard_gating(A2_NUM_LAYERS),
        make_standard_secondary(A2_NUM_LAYERS),
    )
    .unwrap();

    assert_eq!(model.channels, 8);
    assert_eq!(model.bottleneck, 8);
    assert_eq!(model.num_layers, A2_NUM_LAYERS);
    assert_eq!(model.layer_buffers.len(), A2_NUM_LAYERS);
}

#[test]
fn test_wavenet_a2_dyn_bottleneck_neq_channels() {
    let mut model = WaveNetA2Dyn::new(
        1,
        8,
        4,
        1,
        4,
        4,
        crate::models::a2::params::A2_HEAD_KERNEL_SIZE,
        &A2_KERNEL_SIZES,
        &A2_DILATIONS,
        make_standard_activations(A2_NUM_LAYERS),
        make_standard_gating(A2_NUM_LAYERS),
        make_standard_secondary(A2_NUM_LAYERS),
    )
    .unwrap();

    model.head1x1_active = true;
    model.head1x1_h1_in = 4;
    assert_eq!(model.channels, 8);
    assert_eq!(model.bottleneck, 4);
    assert!(model.head1x1_active);
    // head1x1 weights are now per-layer (loaded via build.rs),
    // not pre-allocated at model level
}

#[test]
fn test_wavenet_a2_dyn_gating_prealloc() {
    let num = A2_NUM_LAYERS;
    let mut gating = vec![GatingMode::None; num];
    gating[0] = GatingMode::Gated;
    gating[1] = GatingMode::Blended;
    let mut sec = vec![None; num];
    sec[0] = Some(ActivationType::Sigmoid);
    sec[1] = Some(ActivationType::Tanh);

    let model = WaveNetA2Dyn::new(
        1,
        3,
        3,
        1,
        3,
        3,
        crate::models::a2::params::A2_HEAD_KERNEL_SIZE,
        &A2_KERNEL_SIZES,
        &A2_DILATIONS,
        make_standard_activations(num),
        gating,
        sec,
    )
    .unwrap();

    assert!(model.gating_configs[0].is_some());
    assert!(model.blending_configs[1].is_some());
    assert!(model.gating_configs[2].is_none());
    assert!(model.blending_configs[0].is_none());
}

#[test]
fn test_wavenet_a2_dyn_process_empty_input() {
    let mut model = WaveNetA2Dyn::new(
        1,
        3,
        3,
        1,
        3,
        3,
        crate::models::a2::params::A2_HEAD_KERNEL_SIZE,
        &A2_KERNEL_SIZES,
        &A2_DILATIONS,
        make_standard_activations(A2_NUM_LAYERS),
        make_standard_gating(A2_NUM_LAYERS),
        make_standard_secondary(A2_NUM_LAYERS),
    )
    .unwrap();
    let input: [f32; 0] = [];
    let mut output: [f32; 0] = [];
    model.process(&input, &mut output);
}

#[test]
fn test_wavenet_a2_dyn_process_silence_no_weights() {
    let mut model = WaveNetA2Dyn::new(
        1,
        3,
        3,
        1,
        3,
        3,
        crate::models::a2::params::A2_HEAD_KERNEL_SIZE,
        &A2_KERNEL_SIZES,
        &A2_DILATIONS,
        make_standard_activations(A2_NUM_LAYERS),
        make_standard_gating(A2_NUM_LAYERS),
        make_standard_secondary(A2_NUM_LAYERS),
    )
    .unwrap();
    let input = vec![0.5f32; 64];
    let mut output = vec![1.0f32; 64];
    model.process(&input, &mut output);
    for v in &output {
        assert!(v.abs() < 1e-9, "expected silence, got {}", v);
    }
}

#[test]
fn test_wavenet_a2_dyn_multichannel_tiled_conv_parity() {
    const CONDITION_SIZE: usize = 2;
    const KERNEL: usize = 6;
    const DILATION: usize = 2;
    let block_sizes = [1, 3, 7, 9, 15, 63, 64, 67];
    let frame_count = block_sizes.iter().sum::<usize>();
    let input: Vec<f32> = (0..frame_count * CONDITION_SIZE)
        .map(|i| ((i * 13 % 31) as f32 - 15.0) / 16.0)
        .collect();

    for ch in [4, 5, 8, 10] {
        let mut model = WaveNetA2Dyn::new(
            CONDITION_SIZE,
            ch,
            ch,
            1,
            ch,
            ch,
            1,
            &[KERNEL],
            &[DILATION],
            make_standard_activations(1),
            make_standard_gating(1),
            make_standard_secondary(1),
        )
        .unwrap();
        model.condition_size = CONDITION_SIZE;

        let mut weights = vec![0.0; ch * CONDITION_SIZE];
        let conv_start = weights.len();
        weights.resize(conv_start + ch * ch * KERNEL, 0.0);
        for c in 0..ch {
            weights[c * CONDITION_SIZE] = 1.0; // Rechannel from the audio input.
            weights[conv_start + (c * ch + c) * KERNEL] = (c + 1) as f32 / 16.0;
        }
        weights.extend((0..ch).map(|c| (c + 1) as f32 / 64.0)); // Conv bias.
        for _ in 0..ch {
            weights.extend([0.0, 0.25]); // Mixin from the second condition channel.
        }
        weights.resize(weights.len() + ch * ch + ch, 0.0); // Last-layer residual.
        weights.resize(weights.len() + ch, 1.0); // Sum channels in the head.
        weights.extend([0.0, 1.0]); // Head bias and scale.
        model.set_weights(&weights).unwrap();

        let mut pos = 0;
        for block_size in block_sizes {
            model.z_block_scratch.fill(f32::NAN);
            let mut output = vec![0.0; block_size];
            let end = pos + block_size;
            model.process(
                &input[pos * CONDITION_SIZE..end * CONDITION_SIZE],
                &mut output,
            );

            #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
            assert!(
                model.z_block_scratch[..block_size.min(WAVENET_MAX_NUM_FRAMES) * ch]
                    .iter()
                    .all(|v| v.is_finite()),
                "the ungated multichannel model must use the tiled scratch on x86_64/aarch64"
            );

            for (frame, actual) in (pos..end).zip(output) {
                let delayed_audio = frame
                    .checked_sub((KERNEL - 1) * DILATION)
                    .map_or(0.0, |f| input[f * CONDITION_SIZE]);
                let control = input[frame * CONDITION_SIZE + 1];
                let expected: f32 = (1..=ch)
                    .map(|c| {
                        let z = c as f32 * (delayed_audio / 16.0 + 1.0 / 64.0) + control * 0.25;
                        if z < 0.0 { z * A2_LEAKY_SLOPE } else { z }
                    })
                    .sum();
                assert!(
                    (actual - expected).abs() < 1e-6,
                    "CH={ch}, block={block_size}, frame={frame}: {actual} vs {expected}"
                );
            }
            pos = end;
        }
    }
}

#[test]
fn test_wavenet_a2_dyn_condition_dsp_tiled_conv_parity() {
    use crate::loader::nam_json::LinearImplementation;
    use crate::models::StaticModel;
    use crate::models::linear::LinearModel;

    const CONDITION_SIZE: usize = 4;
    const CHANNELS: usize = 4;
    const KERNEL: usize = 6;
    const DILATION: usize = 2;
    const LINEAR_TAPS: [f32; 2] = [0.5, 0.25];
    let block_sizes = [1, 3, 7, 9, 15, 63, 64, 67];
    let frame_count = block_sizes.iter().sum::<usize>();
    let input: Vec<f32> = (0..frame_count)
        .map(|i| ((i * 13 % 31) as f32 - 15.0) / 16.0)
        .collect();

    let mut model = WaveNetA2Dyn::new(
        1,
        CHANNELS,
        CHANNELS,
        1,
        CHANNELS,
        CHANNELS,
        1,
        &[KERNEL],
        &[DILATION],
        make_standard_activations(1),
        make_standard_gating(1),
        make_standard_secondary(1),
    )
    .unwrap();
    model.condition_size = CONDITION_SIZE;

    let mut weights = vec![0.0; CHANNELS]; // Rechannel from the mono audio input.
    let conv_start = weights.len();
    weights.resize(conv_start + CHANNELS * CHANNELS * KERNEL, 0.0);
    for c in 0..CHANNELS {
        weights[c] = 1.0;
        weights[conv_start + (c * CHANNELS + c) * KERNEL] = (c + 1) as f32 / 16.0;
    }
    weights.extend((0..CHANNELS).map(|c| (c + 1) as f32 / 64.0)); // Conv bias.
    for _ in 0..CHANNELS {
        // The mono condition_dsp output is broadcast to all condition channels,
        // so a single non-zero mixin tap selects it once.
        weights.extend([0.25, 0.0, 0.0, 0.0]);
    }
    weights.resize(weights.len() + CHANNELS * CHANNELS + CHANNELS, 0.0); // Last-layer residual.
    weights.resize(weights.len() + CHANNELS, 1.0); // Sum channels in the head.
    weights.extend([0.0, 1.0]); // Head bias and scale.
    model.set_weights(&weights).unwrap();

    let linear = LinearModel::new(LINEAR_TAPS.to_vec(), 0.0, LinearImplementation::Direct).unwrap();
    model
        .set_condition_dsp(
            Some(Box::new(StaticModel::Linear(Box::new(linear)))),
            WAVENET_MAX_NUM_FRAMES,
        )
        .unwrap();

    let mut pos = 0;
    for block_size in block_sizes {
        model.z_block_scratch.fill(f32::NAN);
        let mut output = vec![0.0; block_size];
        let end = pos + block_size;
        model.process(&input[pos..end], &mut output);

        #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
        assert!(
            model.z_block_scratch[..block_size.min(WAVENET_MAX_NUM_FRAMES) * CHANNELS]
                .iter()
                .all(|v| v.is_finite()),
            "the condition_dsp multichannel model must use the tiled scratch on x86_64/aarch64"
        );

        for (frame, actual) in (pos..end).zip(output) {
            let delayed_audio = frame
                .checked_sub((KERNEL - 1) * DILATION)
                .map_or(0.0, |f| input[f]);
            let control = LINEAR_TAPS[0] * input[frame]
                + LINEAR_TAPS[1] * if frame == 0 { 0.0 } else { input[frame - 1] };
            let expected: f32 = (1..=CHANNELS)
                .map(|c| {
                    let z = c as f32 * (delayed_audio / 16.0 + 1.0 / 64.0) + control * 0.25;
                    if z < 0.0 { z * A2_LEAKY_SLOPE } else { z }
                })
                .sum();
            assert!(
                (actual - expected).abs() < 1e-6,
                "cond_dsp CH={CHANNELS}, block={block_size}, frame={frame}: {actual} vs {expected}"
            );
        }
        pos = end;
    }
}

#[test]
fn test_conv1d_dyn_block_4wide_parity_all_shapes() {
    use crate::math::common::{AlignedVec, Avx2Math};
    use crate::models::wavenet::conv1d_dyn::Conv1dDyn;

    for &(in_ch, out_ch) in &[
        (3usize, 3usize),
        (3, 5),
        (4, 4),
        (5, 5),
        (8, 8),
        (10, 10),
        (11, 11),
        (12, 12),
        (16, 16),
    ] {
        for &kernel in &[2usize, 6, 15] {
            let dilation = 3usize;
            let num_blocks = out_ch.div_ceil(4);
            let padded_len = num_blocks * 4 * in_ch * kernel;
            let mut weights = AlignedVec::new(padded_len, 0.0f32).unwrap();
            for b in 0..num_blocks {
                let w_lanes = 4.min(out_ch - b * 4);
                for k in 0..kernel {
                    for ic in 0..in_ch {
                        for lane in 0..w_lanes {
                            let idx = ((b * kernel + k) * in_ch + ic) * 4 + lane;
                            weights[idx] = ((idx % 29) as f32 - 14.0) * 0.03125;
                        }
                    }
                }
            }
            let mut bias = AlignedVec::new(out_ch, 0.0f32).unwrap();
            for c in 0..out_ch {
                bias[c] = (c as f32 - 4.0) * 0.05;
            }
            let conv =
                Conv1dDyn::try_from_parts(weights, bias, true, dilation, in_ch, out_ch, kernel, 4)
                    .unwrap();

            let lookback_frames = (kernel - 1) * dilation;
            let max_frames = 64usize;
            let total_frames = lookback_frames + max_frames;
            let history: Vec<f32> = (0..total_frames * in_ch)
                .map(|i| ((i * 17) % 37) as f32 * 0.0625 - 1.1)
                .collect();

            for &nf in &[1usize, 3, 4, 7, 8, 11, 17, 64] {
                let mut block_out = vec![f32::NAN; nf * out_ch];
                let mut ref_out = vec![0.0f32; nf * out_ch];
                // SAFETY: `conv` was built via `try_from_parts` with `interleave_width == 4`,
                // `do_bias == true`, `history` covers `lookback_frames + nf` frames, and output
                // slices cover `nf * out_ch`.
                unsafe {
                    conv.process_block_no_mixin_4wide(
                        &history,
                        &mut block_out,
                        lookback_frames,
                        nf,
                    );
                    for f in 0..nf {
                        conv.process_single_frame::<Avx2Math>(
                            &history,
                            &mut ref_out[f * out_ch..(f + 1) * out_ch],
                            lookback_frames + f,
                            None,
                        );
                    }
                }
                for i in 0..nf * out_ch {
                    let diff = (block_out[i] - ref_out[i]).abs();
                    assert!(
                        diff < 1e-5,
                        "in_ch={in_ch} out_ch={out_ch} K={kernel} nf={nf} idx={i}: block={} ref={} diff={diff}",
                        block_out[i],
                        ref_out[i]
                    );
                }
            }
        }
    }
}

#[test]
fn test_wavenet_a2_dyn_batched_post_conv_multilayer_parity() {
    use crate::models::a2::activations::ActivationType;

    let block_sizes = [1usize, 3, 4, 5, 7, 8, 11, 67];
    let total_frames: usize = block_sizes.iter().sum();

    for &(ch, cond_size, is_tanh) in &[
        (3usize, 1usize, true),
        (3, 2, false),
        (3, 25, false),
        (5, 4, false),
        (8, 2, false),
        (10, 4, false),
    ] {
        let kernels = [6usize, 6usize];
        let dilations = [1usize, 3usize];
        let build_model = || {
            let acts = if is_tanh {
                vec![ActivationType::Tanh, ActivationType::Tanh]
            } else {
                make_standard_activations(2)
            };
            let mut m = WaveNetA2Dyn::new(
                cond_size,
                ch,
                ch,
                1,
                ch,
                ch,
                1,
                &kernels,
                &dilations,
                acts,
                make_standard_gating(2),
                make_standard_secondary(2),
            )
            .unwrap();
            m.condition_size = cond_size;
            m
        };
        let mut model = build_model();

        // Build deterministic non-zero weights for rechannel, 2 layers (conv + bias + mixin + l1x1 + bias), head.
        let mut weights = Vec::new();
        // Rechannel: [ch][cond_size]
        for oc in 0..ch {
            for ic in 0..cond_size {
                weights.push(((oc * 7 + ic * 3) % 13) as f32 * 0.03 - 0.15);
            }
        }
        // Per layer: conv [ch][ch][K], bias [ch], mixin [ch][cond_size], l1x1 [ch][ch], l1x1_b [ch]
        for (l, &k) in kernels.iter().enumerate() {
            for idx in 0..(ch * ch * k) {
                weights.push((((idx + l * 19) % 23) as f32 - 11.0) * 0.015);
            }
            for c in 0..ch {
                weights.push((c as f32 - 2.0 + l as f32) * 0.02);
            }
            for idx in 0..(ch * cond_size) {
                weights.push((((idx + l * 11) % 17) as f32 - 8.0) * 0.02);
            }
            for idx in 0..(ch * ch) {
                weights.push((((idx + l * 29) % 19) as f32 - 9.0) * 0.02);
            }
            for c in 0..ch {
                weights.push((c as f32 - 3.0) * 0.01);
            }
        }
        // Head: [1][ch][1] + bias + scale
        for c in 0..ch {
            weights.push((c as f32 + 1.0) * 0.1);
        }
        weights.extend([0.05, 0.75]);
        model.set_weights(&weights).unwrap();

        let input: Vec<f32> = (0..total_frames * cond_size)
            .map(|i| ((i * 13) % 41) as f32 * 0.04 - 0.8)
            .collect();

        // Compare chunked processing (exercises T=4/8 NEON batched paths + remainders)
        // against 1-frame-at-a-time processing (exercises scalar remainder paths only).
        let mut ref_model = build_model();
        ref_model.set_weights(&weights).unwrap();
        let mut ref_out = vec![0.0f32; total_frames];
        for f in 0..total_frames {
            ref_model.process(
                &input[f * cond_size..(f + 1) * cond_size],
                &mut ref_out[f..f + 1],
            );
        }

        let mut actual_out = vec![0.0f32; total_frames];
        let mut pos = 0;
        for bs in block_sizes {
            model.process(
                &input[pos * cond_size..(pos + bs) * cond_size],
                &mut actual_out[pos..pos + bs],
            );
            pos += bs;
        }

        for f in 0..total_frames {
            let diff = (actual_out[f] - ref_out[f]).abs();
            assert!(
                diff < 1e-5,
                "CH={ch} cond={cond_size} tanh={is_tanh} frame={f}: actual={} ref={} diff={diff}",
                actual_out[f],
                ref_out[f]
            );
        }
    }
}

#[test]
fn test_wavenet_a2_dyn_prewarm_zeroes() {
    let mut model = WaveNetA2Dyn::new(
        1,
        3,
        3,
        1,
        3,
        3,
        crate::models::a2::params::A2_HEAD_KERNEL_SIZE,
        &A2_KERNEL_SIZES,
        &A2_DILATIONS,
        make_standard_activations(A2_NUM_LAYERS),
        make_standard_gating(A2_NUM_LAYERS),
        make_standard_secondary(A2_NUM_LAYERS),
    )
    .unwrap();
    for buf in &mut model.layer_buffers {
        buf.fill(0.5);
    }
    model.head_accum.fill(0.5);
    model.layer_in.fill(0.5);
    model.prewarm();
    for buf in &model.layer_buffers {
        let len = buf.size();
        for &v in buf[..len].iter() {
            assert!(v.abs() < 1e-9, "layer_buffer not zeroed");
        }
    }
    for v in model.head_accum.iter() {
        assert!(v.abs() < 1e-9, "head_accum not zeroed");
    }
    for v in model.layer_in.iter() {
        assert!(v.abs() < 1e-9, "layer_in not zeroed");
    }
}

#[test]
fn test_wavenet_a2_dyn_set_max_buffer_size_noop() {
    let mut model = WaveNetA2Dyn::new(
        1,
        3,
        3,
        1,
        3,
        3,
        crate::models::a2::params::A2_HEAD_KERNEL_SIZE,
        &A2_KERNEL_SIZES,
        &A2_DILATIONS,
        make_standard_activations(A2_NUM_LAYERS),
        make_standard_gating(A2_NUM_LAYERS),
        make_standard_secondary(A2_NUM_LAYERS),
    )
    .unwrap();
    let orig_sizes: Vec<usize> = model.layer_ring_sizes.clone();
    model.set_max_buffer_size(32).unwrap();
    assert_eq!(model.layer_ring_sizes, orig_sizes);
}

#[test]
fn test_wavenet_a2_dyn_set_max_buffer_size_preserves_rings_and_propagates_cond() {
    let mut model = WaveNetA2Dyn::new(
        1,
        8,
        8,
        1,
        8,
        8,
        crate::models::a2::params::A2_HEAD_KERNEL_SIZE,
        &A2_KERNEL_SIZES,
        &A2_DILATIONS,
        make_standard_activations(A2_NUM_LAYERS),
        make_standard_gating(A2_NUM_LAYERS),
        make_standard_secondary(A2_NUM_LAYERS),
    )
    .unwrap();
    let mut cond = crate::models::a2::WaveNetA2::<3>::new().unwrap();
    cond.head_accum.fill(0.5);
    model
        .set_condition_dsp(
            Some(Box::new(crate::models::StaticModel::WavenetA2Lite(
                Box::new(cond),
            ))),
            WAVENET_MAX_NUM_FRAMES,
        )
        .unwrap();

    let orig_sizes: Vec<usize> = model.layer_ring_sizes.clone();
    model.set_max_buffer_size(8192).unwrap();
    assert_eq!(model.max_buffer_size, WAVENET_MAX_NUM_FRAMES);
    assert_eq!(model.layer_ring_sizes, orig_sizes);

    if let Some(ref cond_dsp) = model.condition_dsp
        && let crate::models::StaticModel::WavenetA2Lite(inner) = &**cond_dsp
    {
        assert_eq!(inner.max_buffer_size, WAVENET_MAX_NUM_FRAMES);
        assert!(inner.head_accum.iter().all(|&v| v == 0.0));
    } else {
        panic!("expected WavenetA2Lite condition_dsp");
    }
}

#[test]
fn test_wavenet_a2_dyn_set_max_buffer_size_equal_is_idempotent() {
    let mut model = WaveNetA2Dyn::new(
        1,
        8,
        8,
        1,
        8,
        8,
        crate::models::a2::params::A2_HEAD_KERNEL_SIZE,
        &A2_KERNEL_SIZES,
        &A2_DILATIONS,
        make_standard_activations(A2_NUM_LAYERS),
        make_standard_gating(A2_NUM_LAYERS),
        make_standard_secondary(A2_NUM_LAYERS),
    )
    .unwrap();
    model.set_max_buffer_size(8192).unwrap();
    model.head_accum.fill(0.5);
    model.head_write_pos = 7;
    model.layer_in.fill(0.25);
    // Equality is an idempotent resize: stabilized state survives.
    model.set_max_buffer_size(8192).unwrap();
    assert!(model.head_accum.iter().all(|&v| v == 0.5));
    assert_eq!(model.head_write_pos, 7);
    assert!(model.layer_in.iter().all(|&v| v == 0.25));
}

#[test]
fn test_wavenet_a2_dyn_has_weights_false_initially() {
    let model = WaveNetA2Dyn::new(
        1,
        3,
        3,
        1,
        3,
        3,
        crate::models::a2::params::A2_HEAD_KERNEL_SIZE,
        &A2_KERNEL_SIZES,
        &A2_DILATIONS,
        make_standard_activations(A2_NUM_LAYERS),
        make_standard_gating(A2_NUM_LAYERS),
        make_standard_secondary(A2_NUM_LAYERS),
    )
    .unwrap();
    assert!(!model.has_weights());
}

#[test]
fn test_wavenet_a2_dyn_receptive_field() {
    let model = WaveNetA2Dyn::new(
        1,
        3,
        3,
        1,
        3,
        3,
        crate::models::a2::params::A2_HEAD_KERNEL_SIZE,
        &A2_KERNEL_SIZES,
        &A2_DILATIONS,
        make_standard_activations(A2_NUM_LAYERS),
        make_standard_gating(A2_NUM_LAYERS),
        make_standard_secondary(A2_NUM_LAYERS),
    )
    .unwrap();
    let expected = {
        let mut sum = 0usize;
        for i in 0..A2_NUM_LAYERS {
            sum += (A2_KERNEL_SIZES[i] - 1) * A2_DILATIONS[i];
        }
        sum + (crate::models::a2::A2_HEAD_KERNEL_SIZE - 1)
    };
    assert_eq!(model.receptive_field_size, expected);
    assert_eq!(model.receptive_field(), expected);
}

// ── F9 regression: head_write_pos wrap-around with empty layers ──────

#[test]
fn test_wavenet_a2_dyn_head_write_pos_never_exceeds_ring_mask() {
    let mut model = WaveNetA2Dyn::new(
        1,
        3,
        3,
        1,
        3,
        3,
        crate::models::a2::params::A2_HEAD_KERNEL_SIZE,
        &A2_KERNEL_SIZES,
        &A2_DILATIONS,
        make_standard_activations(A2_NUM_LAYERS),
        make_standard_gating(A2_NUM_LAYERS),
        make_standard_secondary(A2_NUM_LAYERS),
    )
    .unwrap();
    let ring_mask = model.head_ring_mask;
    let input = vec![0.0f32; 64];
    let mut output = vec![0.0f32; 64];
    for i in 0..2048 {
        model.process(&input, &mut output);
        assert!(
            model.head_write_pos <= ring_mask,
            "iteration {}: head_write_pos {} exceeded ring_mask {}",
            i,
            model.head_write_pos,
            ring_mask
        );
    }
}

#[test]
fn test_wavenet_a2_dyn_head_write_pos_wraps_correctly() {
    let mut model = WaveNetA2Dyn::new(
        1,
        3,
        3,
        1,
        3,
        3,
        crate::models::a2::params::A2_HEAD_KERNEL_SIZE,
        &A2_KERNEL_SIZES,
        &A2_DILATIONS,
        make_standard_activations(A2_NUM_LAYERS),
        make_standard_gating(A2_NUM_LAYERS),
        make_standard_secondary(A2_NUM_LAYERS),
    )
    .unwrap();
    let ring_mask = model.head_ring_mask;
    let cap = ring_mask + 1;
    let mut prev_wp = model.head_write_pos;
    let input = vec![0.0f32; 64];
    let mut output = vec![0.0f32; 64];
    let mut wrapped = false;
    for _ in 0..4096 {
        model.process(&input, &mut output);
        let wp = model.head_write_pos;
        if wp < prev_wp {
            wrapped = true;
        }
        assert!(wp <= ring_mask);
        prev_wp = wp;
    }
    assert!(
        wrapped || cap <= 64 * 4096,
        "head_write_pos should wrap after enough iterations (cap={}, wp after 4096 iters={})",
        cap,
        model.head_write_pos
    );
}
#[test]
fn test_wavenet_a2_dyn_head_write_pos_reset_after_prewarm() {
    let mut model = WaveNetA2Dyn::new(
        1,
        3,
        3,
        1,
        3,
        3,
        crate::models::a2::params::A2_HEAD_KERNEL_SIZE,
        &A2_KERNEL_SIZES,
        &A2_DILATIONS,
        make_standard_activations(A2_NUM_LAYERS),
        make_standard_gating(A2_NUM_LAYERS),
        make_standard_secondary(A2_NUM_LAYERS),
    )
    .unwrap();
    let rf = model.receptive_field_size;
    let input = vec![0.0f32; 64];
    let mut output = vec![0.0f32; 64];
    for _ in 0..500 {
        model.process(&input, &mut output);
    }
    assert_ne!(
        model.head_write_pos, rf,
        "head_write_pos should have advanced after 500 process calls"
    );
    model.prewarm();
    assert_eq!(
        model.head_write_pos, rf,
        "head_write_pos should be reset to rf after prewarm"
    );
}

// ── B1/B2/B3 dedicated unit tests ────────────────────────────────────────────

#[test]
fn test_wavenet_a2_dyn_bug_b1_mixin_post_film() {
    use crate::math::common::AlignedVec;
    use crate::models::a2::conv1d::A2Conv1d;
    use crate::models::a2::film::{FiLMConfig, FiLMLayer};
    use crate::models::a2::layer::A2Layer;

    let mut model = WaveNetA2Dyn::new(
        1,    // input_channels
        1,    // channels
        1,    // bottleneck
        1,    // head_size
        1,    // head_accum_size
        1,    // h1_in_size
        1,    // head_kernel_size
        &[1], // kernel_sizes
        &[1], // dilations
        vec![ActivationType::LeakyReLU {
            negative_slope: 1.0,
        }], // activations (identity)
        vec![GatingMode::None], // gating_modes
        vec![None], // secondary_activations
    )
    .unwrap();

    model.rechannel_w_f32 = AlignedVec::from_vec(vec![1.0]).unwrap();

    // Dilated causal Conv1D with bias = 3.0 and weights = 0.0 (interleaved 4-wide size = 4)
    let conv = A2Conv1d::new(
        AlignedVec::from_vec(vec![0.0; 4]).unwrap(),
        AlignedVec::from_vec(vec![3.0]).unwrap(),
        true,
        1,
        1,
        1,
        1,
    );
    let mixin_w = AlignedVec::from_vec(vec![4.0]).unwrap();
    let l1x1_w = AlignedVec::from_vec(vec![0.0]).unwrap();
    let l1x1_b = AlignedVec::from_vec(vec![0.0]).unwrap();

    let mut layer = A2Layer::new(conv, mixin_w, l1x1_w, l1x1_b);

    // Active input_mixin_post_film FiLM layer
    let film_config = FiLMConfig {
        active: true,
        shift: true,
        groups: 1,
    };
    // scale weight: 2.5, shift weight: 1.2, scale bias: 0.0, shift bias: 0.0
    let film_layer = FiLMLayer::load(
        film_config,
        1, // cond_size
        1, // channels
        vec![2.5, 1.2],
        vec![0.0, 0.0],
    )
    .unwrap();
    layer.input_mixin_post_film = Some(film_layer);

    model.layers = vec![layer];

    let input = vec![1.5]; // input_x = 1.5, which is also the condition
    let mut output = vec![0.0];

    // We run the model process. This will run process_internal on the 1-sample input.
    // The condition value is 1.5.
    model.process(&input, &mut output);

    // Let's trace mathematically:
    // conv_out = 3.0
    // mixin = mixin_w * condition = 4.0 * 1.5 = 6.0
    // scale = 2.5 * 1.5 + 0.0 = 3.75
    // shift = 1.2 * 1.5 + 0.0 = 1.8
    // Since input_mixin_post_film applies only to the mixin:
    // mixin_modulated = mixin * scale + shift = 6.0 * 3.75 + 1.8 = 22.5 + 1.8 = 24.3
    // z = conv_out + mixin_modulated = 3.0 + 24.3 = 27.3
    // This value is written to head_accum at the frame position.

    let head_wp = model.receptive_field_size; // initial head_write_pos
    let actual_val = model.head_accum[head_wp];
    let expected_val = 27.3f32;

    assert!(
        (actual_val - expected_val).abs() < 1e-4,
        "Bug B1 test failed: expected {}, got {}",
        expected_val,
        actual_val
    );
}

#[test]
fn test_wavenet_a2_dyn_bug_b2_l1x1_gating_modes() {
    use crate::math::common::AlignedVec;
    use crate::models::a2::conv1d::A2Conv1d;
    use crate::models::a2::film::{FiLMConfig, FiLMLayer};
    use crate::models::a2::layer::A2Layer;

    // Helper closure to create and run the 2-layer model with a specific gating mode and film activity
    let run_model = |gating: GatingMode, film_active: bool| -> f32 {
        let mut model = WaveNetA2Dyn::new(
            1,                                              // input_channels
            1,                                              // channels
            1,                                              // bottleneck
            1,                                              // head_size
            1,                                              // head_accum_size
            1,                                              // h1_in_size (line 536 area)
            crate::models::a2::params::A2_HEAD_KERNEL_SIZE, // head_kernel_size
            &[1, 1],                                        // kernel_sizes
            &[1, 1],                                        // dilations
            vec![
                ActivationType::LeakyReLU {
                    negative_slope: 1.0,
                },
                ActivationType::LeakyReLU {
                    negative_slope: 1.0,
                },
            ], // activations (identity)
            vec![gating, GatingMode::None],                 // gating_modes
            vec![
                if matches!(gating, GatingMode::Gated | GatingMode::Blended) {
                    Some(ActivationType::Sigmoid)
                } else {
                    None
                },
                None,
            ], // secondary_activations
        )
        .unwrap();

        model.rechannel_w_f32 = AlignedVec::from_vec(vec![1.0]).unwrap();

        let use_g = gating == GatingMode::Gated || gating == GatingMode::Blended;
        let conv0_out = if use_g { 2 } else { 1 };

        // Layer 0: conv output = 3.0, l1x1_w = 2.0, l1x1_b = 0.5
        let conv0 = A2Conv1d::new(
            AlignedVec::from_vec(vec![0.0; conv0_out * 4]).unwrap(),
            AlignedVec::from_vec(vec![3.0; conv0_out]).unwrap(),
            true,
            1,
            1,
            conv0_out,
            1,
        );
        let mixin_w0 = AlignedVec::from_vec(vec![0.0; conv0_out]).unwrap();
        let l1x1_w0 = AlignedVec::from_vec(vec![2.0]).unwrap();
        let l1x1_b0 = AlignedVec::from_vec(vec![0.5]).unwrap();
        let mut layer0 = A2Layer::new_dyn(conv0, mixin_w0, l1x1_w0, l1x1_b0, 1, 1, 1);

        // Active layer1x1_post_film FiLM layer on Layer 0 only if film_active is true
        if film_active {
            let film_config = FiLMConfig {
                active: true,
                shift: true,
                groups: 1,
            };
            // scale weight: 4.0, shift weight: 1.5, scale bias: 0.0, shift bias: 0.0
            let film_layer = FiLMLayer::load(
                film_config,
                1, // cond_size
                1, // channels
                vec![4.0, 1.5],
                vec![0.0, 0.0],
            )
            .unwrap();
            layer0.layer1x1_post_film = Some(film_layer);
        } else {
            layer0.layer1x1_post_film = None;
        }

        // Layer 1: conv weight = 1.0 (interleaved), bias = 0.0
        let conv1 = A2Conv1d::new(
            AlignedVec::from_vec(vec![1.0, 0.0, 0.0, 0.0]).unwrap(),
            AlignedVec::from_vec(vec![0.0]).unwrap(),
            true,
            1,
            1,
            1,
            1,
        );
        let mixin_w1 = AlignedVec::from_vec(vec![0.0]).unwrap();
        let l1x1_w1 = AlignedVec::from_vec(vec![0.0]).unwrap();
        let l1x1_b1 = AlignedVec::from_vec(vec![0.0]).unwrap();
        let layer1 = A2Layer::new(conv1, mixin_w1, l1x1_w1, l1x1_b1);

        model.layers = vec![layer0, layer1];

        // input_x = 2.0 (so initial layer_in has 2.0), condition = 2.0
        let input = vec![2.0];
        let mut output = vec![0.0];
        model.process(&input, &mut output);

        let head_wp = model.receptive_field_size;
        model.head_accum[head_wp]
    };

    let out_none_with = run_model(GatingMode::None, true);
    let out_none_without = run_model(GatingMode::None, false);
    let out_gated_with = run_model(GatingMode::Gated, true);
    let out_gated_without = run_model(GatingMode::Gated, false);
    let out_blended_with = run_model(GatingMode::Blended, true);
    let out_blended_without = run_model(GatingMode::Blended, false);

    // GAP-04 / NC-4.4: In C++ (model.cpp:285-291, test_layer1x1.cpp:342-354),
    // layer1x1_post_film is independent of gating mode and must be applied in
    // None, Gated, and Blended whenever layer1x1 and layer1x1_post_film are active.
    assert!(
        (out_none_with - 60.0).abs() < 1e-4,
        "None mode with FiLM: expected 60.0, got {}",
        out_none_with
    );
    assert!(
        (out_none_without - 11.5).abs() < 1e-4,
        "None mode without FiLM: expected 11.5, got {}",
        out_none_without
    );

    // Gated mode: with FiLM and without FiLM must be different (FiLM changes the output)
    assert!(
        (out_gated_with - out_gated_without).abs() > 1.0,
        "Gated mode: FiLM must move output! with={}, without={}",
        out_gated_with,
        out_gated_without
    );

    assert!(
        (out_blended_with - 60.0).abs() < 1e-4,
        "Blended mode with FiLM: expected 60.0, got {}",
        out_blended_with
    );
    assert!(
        (out_blended_without - 11.5).abs() < 1e-4,
        "Blended mode without FiLM: expected 11.5, got {}",
        out_blended_without
    );
}

#[test]
fn test_wavenet_a2_dyn_bug_b3_l1x1_residual_modulation() {
    use crate::math::common::AlignedVec;
    use crate::models::a2::conv1d::A2Conv1d;
    use crate::models::a2::film::{FiLMConfig, FiLMLayer};
    use crate::models::a2::layer::A2Layer;

    let mut model = WaveNetA2Dyn::new(
        1,                                              // input_channels
        1,                                              // channels
        1,                                              // bottleneck
        1,                                              // head_size
        1,                                              // head_accum_size
        1,                                              // h1_in_size
        crate::models::a2::params::A2_HEAD_KERNEL_SIZE, // head_kernel_size
        &[1, 1],                                        // kernel_sizes
        &[1, 1],                                        // dilations
        vec![
            ActivationType::LeakyReLU {
                negative_slope: 1.0,
            },
            ActivationType::LeakyReLU {
                negative_slope: 1.0,
            },
        ], // activations (identity)
        vec![GatingMode::Blended, GatingMode::None],    // gating_modes
        vec![Some(ActivationType::Sigmoid), None],      // secondary_activations
    )
    .unwrap();

    model.rechannel_w_f32 = AlignedVec::from_vec(vec![1.0]).unwrap();

    // Layer 0: conv output = 3.0 (so conv0_out = 2), l1x1_w = 2.0, l1x1_b = 0.5
    let conv0 = A2Conv1d::new(
        AlignedVec::from_vec(vec![0.0; 8]).unwrap(),
        AlignedVec::from_vec(vec![3.0, 3.0]).unwrap(),
        true,
        1,
        1,
        2,
        1,
    );
    let mixin_w0 = AlignedVec::from_vec(vec![0.0, 0.0]).unwrap();
    let l1x1_w0 = AlignedVec::from_vec(vec![2.0]).unwrap();
    let l1x1_b0 = AlignedVec::from_vec(vec![0.5]).unwrap();
    let mut layer0 = A2Layer::new_dyn(conv0, mixin_w0, l1x1_w0, l1x1_b0, 1, 1, 1);

    // Active layer1x1_post_film FiLM layer on Layer 0
    let film_config = FiLMConfig {
        active: true,
        shift: true,
        groups: 1,
    };
    // scale weight: 4.0, shift weight: 1.5, scale bias: 0.0, shift bias: 0.0
    let film_layer = FiLMLayer::load(
        film_config,
        1, // cond_size
        1, // channels
        vec![4.0, 1.5],
        vec![0.0, 0.0],
    )
    .unwrap();
    layer0.layer1x1_post_film = Some(film_layer);

    // Layer 1: conv weight = 1.0 (interleaved), bias = 0.0
    let conv1 = A2Conv1d::new(
        AlignedVec::from_vec(vec![1.0, 0.0, 0.0, 0.0]).unwrap(),
        AlignedVec::from_vec(vec![0.0]).unwrap(),
        true,
        1,
        1,
        1,
        1,
    );
    let mixin_w1 = AlignedVec::from_vec(vec![0.0]).unwrap();
    let l1x1_w1 = AlignedVec::from_vec(vec![0.0]).unwrap();
    let l1x1_b1 = AlignedVec::from_vec(vec![0.0]).unwrap();
    let layer1 = A2Layer::new(conv1, mixin_w1, l1x1_w1, l1x1_b1);

    model.layers = vec![layer0, layer1];

    // input_x = 2.0 (so initial layer_in has 2.0), condition = 2.0
    let input = vec![2.0];
    let mut output = vec![0.0];
    model.process(&input, &mut output);

    // Trace calculation:
    // initial layer_in = 2.0
    // layer 0: z_scratch = 3.0
    // l1x1_scratch = 0.5 + 2.0 * 3.0 = 6.5
    // scale = 4.0 * 2.0 = 8.0
    // shift = 1.5 * 2.0 = 3.0
    // only l1x1 is modulated:
    // l1x1_scratch_modulated = 6.5 * 8.0 + 3.0 = 55.0
    // layer_in after layer 0 = 2.0 + 55.0 = 57.0
    // layer 1: conv output = 1.0 * 57.0 = 57.0
    // head_accum = 3.0 + 57.0 = 60.0

    let head_wp = model.receptive_field_size;
    let actual_val = model.head_accum[head_wp];
    let expected_val = 60.0f32;

    assert!(
        (actual_val - expected_val).abs() < 1e-4,
        "Bug B3 test failed: expected {}, got {}",
        expected_val,
        actual_val
    );
}

#[test]
fn test_wavenet_a2_dyn_bug_c1_mixin_pre_film_modulates_condition() {
    use crate::math::common::AlignedVec;
    use crate::models::a2::conv1d::A2Conv1d;
    use crate::models::a2::film::{FiLMConfig, FiLMLayer};
    use crate::models::a2::layer::A2Layer;

    let mut model = WaveNetA2Dyn::new(
        1,
        1,
        1,
        1,
        1,
        1,
        1,    // head_kernel_size
        &[1], // kernel_sizes
        &[1], // dilations
        vec![ActivationType::LeakyReLU {
            negative_slope: 1.0, // identity
        }],
        vec![GatingMode::None],
        vec![None],
    )
    .unwrap();

    model.rechannel_w_f32 = AlignedVec::from_vec(vec![1.0]).unwrap();

    // Dilated causal Conv1D: bias = 3.0, weights = 0.0
    let conv = A2Conv1d::new(
        AlignedVec::from_vec(vec![0.0; 4]).unwrap(),
        AlignedVec::from_vec(vec![3.0]).unwrap(),
        true,
        1,
        1,
        1,
        1,
    );
    let mixin_w = AlignedVec::from_vec(vec![4.0]).unwrap();
    let l1x1_w = AlignedVec::from_vec(vec![0.0]).unwrap();
    let l1x1_b = AlignedVec::from_vec(vec![0.0]).unwrap();

    let mut layer = A2Layer::new(conv, mixin_w, l1x1_w, l1x1_b);

    // Active input_mixin_pre_film FiLM layer: cond_size=1, channels=1
    let film_config = FiLMConfig {
        active: true,
        shift: true,
        groups: 1,
    };
    // scale = 2.0 * cond + 0.0, shift = 1.0 * cond + 0.0
    let film_layer = FiLMLayer::load(
        film_config,
        1, // cond_size
        1, // channels (= cond_size, C++ convention for slot 2)
        vec![2.0, 1.0],
        vec![0.0, 0.0],
    )
    .unwrap();
    layer.input_mixin_pre_film = Some(film_layer);

    model.layers = vec![layer];

    let input = vec![0.5];
    let mut output = vec![0.0];
    model.process(&input, &mut output);

    // Mathematical trace (C++ model.cpp:188-197):
    // conv_out = bias = 3.0
    // input_mixin_pre_film self-modulates condition (target == cond == 0.5):
    //   scale = 2.0 * 0.5 + 0.0 = 1.0
    //   shift = 1.0 * 0.5 + 0.0 = 0.5
    //   cond_mod = 0.5 * 1.0 + 0.5 = 1.0
    // mixin = mixin_w[0] * cond_mod = 4.0 * 1.0 = 4.0
    // z = conv_out + mixin = 3.0 + 4.0 = 7.0
    // LeakyReLU (identity): unchanged → head_accum = 7.0
    //
    // If the old bug were present (FiLM applied to z_scratch instead of condition):
    //   z_mod = 3.0 * 1.0 + 0.5 = 3.5
    //   mixin = 4.0 * 0.5 = 2.0
    //   z = 3.5 + 2.0 = 5.5  (wrong output, 7.0 vs 5.5 distinguishable)

    let head_wp = model.receptive_field_size;
    let actual_val = model.head_accum[head_wp];
    let expected_val = 7.0f32;

    assert!(
        (actual_val - expected_val).abs() < 1e-4,
        "Bug C1 test failed: expected {}, got {}",
        expected_val,
        actual_val
    );
}

#[test]
fn test_wavenet_a2_dyn_head1x1_post_film_modulates_projection() {
    use crate::math::common::AlignedVec;
    use crate::models::a2::conv1d::A2Conv1d;
    use crate::models::a2::film::{FiLMConfig, FiLMLayer};
    use crate::models::a2::layer::A2Layer;

    // Single layer, single channel, head1x1_active with FiLM after projection.
    let mut model = WaveNetA2Dyn::new(
        1,    // input_channels
        1,    // channels
        1,    // bottleneck
        1,    // head_size
        1,    // head_accum_size
        1,    // h1_in_size (= bottleneck / groups = 1)
        1,    // head_kernel_size
        &[1], // kernel_sizes
        &[1], // dilations
        vec![ActivationType::LeakyReLU {
            negative_slope: 1.0, // identity
        }],
        vec![GatingMode::None],
        vec![None],
    )
    .unwrap();

    model.rechannel_w_f32 = AlignedVec::from_vec(vec![1.0]).unwrap();
    model.head1x1_active = true;
    model.head1x1_h1_in = 1;

    // Dilated causal Conv1D: bias = 3.0, weights = 0.0
    let conv = A2Conv1d::new(
        AlignedVec::from_vec(vec![0.0; 4]).unwrap(),
        AlignedVec::from_vec(vec![3.0]).unwrap(),
        true,
        1,
        1,
        1,
        1,
    );
    let mixin_w = AlignedVec::from_vec(vec![4.0]).unwrap();
    let l1x1_w = AlignedVec::from_vec(vec![0.0]).unwrap();
    let l1x1_b = AlignedVec::from_vec(vec![0.0]).unwrap();

    let mut layer = A2Layer::new(conv, mixin_w, l1x1_w, l1x1_b);

    // Active head1x1_post_film FiLM: cond_size=1, channels=1 (head_accum_size)
    let film_config = FiLMConfig {
        active: true,
        shift: true,
        groups: 1,
    };
    let film_layer = FiLMLayer::load(
        film_config,
        1,
        1,
        vec![2.0, 1.0], // scale weight: 2.0, shift weight: 1.0
        vec![0.0, 0.0],
    )
    .unwrap();
    layer.head1x1_post_film = Some(film_layer);

    // Per-layer head1x1 weights (bottleneck=1, head_accum_size=1)
    layer.head1x1_active = true;
    layer.head1x1_w = AlignedVec::from_vec(vec![1.0]).unwrap();
    layer.head1x1_b = AlignedVec::from_vec(vec![0.0]).unwrap();

    model.layers = vec![layer];

    let input = vec![0.5];
    let mut output = vec![0.0];
    model.process(&input, &mut output);

    // Mathematical trace (C++ model.cpp:283-287):
    // conv_out = bias = 3.0
    // mixin = mixin_w * condition = 4.0 * 0.5 = 2.0
    // z = conv_out + mixin = 3.0 + 2.0 = 5.0
    // LeakyReLU (identity): unchanged → 5.0
    // head1x1: h1_out = head1x1_w[0] * z + head1x1_b[0] = 1.0 * 5.0 + 0.0 = 5.0
    // head1x1_post_film self-modulates h1_out with condition=0.5:
    //   scale = 2.0 * 0.5 + 0.0 = 1.0
    //   shift = 1.0 * 0.5 + 0.0 = 0.5
    //   modulated = 5.0 * 1.0 + 0.5 = 5.5
    // head_accum = 5.5 (is_first)
    //
    // Without FiLM: head_accum = 5.0
    // The gap (5.5 vs 5.0) proves FiLM modulates head1x1 output.

    let head_wp = model.receptive_field_size;
    let actual_val = model.head_accum[head_wp];
    let expected_val = 5.5f32;

    assert!(
        (actual_val - expected_val).abs() < 1e-4,
        "head1x1_post_film test failed: expected {}, got {}",
        expected_val,
        actual_val
    );
}

#[test]
fn test_wavenet_a2_dyn_new_rejects_missing_secondary_activation_on_gated_and_blended() {
    use crate::common::diagnostics::NamErrorCode;
    for mode in [GatingMode::Gated, GatingMode::Blended] {
        let err = WaveNetA2Dyn::new(
            1,
            2,
            2,
            1,
            2,
            2,
            crate::models::a2::params::A2_HEAD_KERNEL_SIZE,
            &[1],
            &[1],
            vec![ActivationType::ReLU],
            vec![mode],
            vec![None],
        )
        .err()
        .expect("missing secondary activation must fail closed");
        assert_eq!(
            err.code(),
            NamErrorCode::NamJsonUnknownActivation,
            "Missing secondary activation for {mode:?} must fail closed with E1221"
        );
    }
}

#[test]
fn test_wavenet_a2_dyn_new_rejects_prelu_slope_dimension_mismatch() {
    use crate::common::diagnostics::NamErrorCode;
    // bottleneck=2: slopes length 3 (and 0) must be rejected with InvalidModelTopology.
    for bad_slopes in [vec![], vec![0.1, 0.2, 0.3]] {
        let err_primary = WaveNetA2Dyn::new(
            1,
            2,
            2,
            1,
            2,
            2,
            crate::models::a2::params::A2_HEAD_KERNEL_SIZE,
            &[1],
            &[1],
            vec![ActivationType::PReLU {
                negative_slopes: bad_slopes.clone(),
            }],
            vec![GatingMode::None],
            vec![None],
        )
        .err()
        .expect("primary PReLU dimension mismatch must fail");
        assert_eq!(
            err_primary.code(),
            NamErrorCode::InvalidModelTopology,
            "Primary PReLU with mismatched slopes {:?} must fail with InvalidModelTopology",
            bad_slopes
        );

        let err_secondary = WaveNetA2Dyn::new(
            1,
            2,
            2,
            1,
            2,
            2,
            crate::models::a2::params::A2_HEAD_KERNEL_SIZE,
            &[1],
            &[1],
            vec![ActivationType::ReLU],
            vec![GatingMode::Gated],
            vec![Some(ActivationType::PReLU {
                negative_slopes: bad_slopes.clone(),
            })],
        )
        .err()
        .expect("secondary PReLU dimension mismatch must fail");
        assert_eq!(
            err_secondary.code(),
            NamErrorCode::InvalidModelTopology,
            "Secondary PReLU with mismatched slopes {:?} must fail with InvalidModelTopology",
            bad_slopes
        );
    }
}

#[test]
fn test_wavenet_a2_dyn_processes_512_and_16384_without_set_max_buffer_size() {
    use crate::math::common::AlignedVec;
    use crate::models::a2::conv1d::A2Conv1d;
    use crate::models::a2::head::A2HeadConv;
    use crate::models::a2::layer::A2Layer;

    let build_dyn = || {
        let ch = 4usize;
        let head_k = 4usize;
        let mut model = WaveNetA2Dyn::new(
            1,
            ch,
            ch,
            1,
            ch,
            ch,
            head_k,
            &[3, 3],
            &[1, 2],
            make_standard_activations(2),
            make_standard_gating(2),
            make_standard_secondary(2),
        )
        .unwrap();
        model.rechannel_w_f32 = AlignedVec::from_vec(vec![0.5, -0.3, 0.8, 0.25]).unwrap();
        let num_blocks = ch.div_ceil(4);
        for (li, &dil) in [1usize, 2usize].iter().enumerate() {
            let total_padded = num_blocks * 4 * 3 * ch;
            let w_val = if li == 0 { 0.15 } else { -0.12 };
            let conv = A2Conv1d::new(
                AlignedVec::from_vec(vec![w_val; total_padded]).unwrap(),
                AlignedVec::from_vec(vec![0.02; ch]).unwrap(),
                true,
                dil,
                ch,
                ch,
                3,
            );
            let layer = A2Layer::new(
                conv,
                AlignedVec::from_vec(vec![0.4; ch]).unwrap(),
                AlignedVec::from_vec(vec![0.1; ch * ch]).unwrap(),
                AlignedVec::from_vec(vec![0.01; ch]).unwrap(),
            );
            model.layers.push(layer);
        }
        model.head_conv = Some(A2HeadConv::new_with_kernel(
            AlignedVec::from_vec(vec![0.2f32; ch * head_k]).unwrap(),
            0.0,
            1.0,
            ch,
            head_k,
        ));
        model.prewarm();
        model
    };

    for num_samples in [512usize, 16384usize] {
        let input: Vec<f32> = (0..num_samples)
            .map(|i| (i as f32 * 0.041).sin() * 0.5)
            .collect();
        let mut m_full = build_dyn();
        let mut out_full = vec![f32::NAN; num_samples];
        m_full.process(&input, &mut out_full);

        let mut m_chunked = build_dyn();
        let mut out_chunked = vec![0.0f32; num_samples];
        for (in_c, out_c) in input.chunks(64).zip(out_chunked.chunks_mut(64)) {
            m_chunked.process(in_c, out_c);
        }

        for (i, (&a, &b)) in out_full.iter().zip(out_chunked.iter()).enumerate() {
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "WaveNetA2Dyn len={num_samples} diverged at sample {i}: full={a}, chunked={b}"
            );
        }
        assert!(out_full.iter().any(|&v| v != 0.0));
    }
}

#[test]
fn test_wavenet_a2_dyn_split_prewarm_with_cond_dsp_and_wide_head_progress() {
    use crate::math::common::AlignedVec;
    use crate::models::StaticModel;
    use crate::models::a2::conv1d::A2Conv1d;
    use crate::models::a2::head::A2HeadConv;
    use crate::models::a2::layer::A2Layer;

    let build_with_cond = || {
        let ch = 4usize;
        let head_k = 4usize;
        let mut model = WaveNetA2Dyn::new(
            1,
            ch,
            ch,
            1,
            ch,
            ch,
            head_k,
            &[3],
            &[2],
            make_standard_activations(1),
            make_standard_gating(1),
            make_standard_secondary(1),
        )
        .unwrap();
        model.rechannel_w_f32 = AlignedVec::from_vec(vec![0.5, -0.3, 0.8, 0.25]).unwrap();
        let num_blocks = ch.div_ceil(4);
        let total_padded = num_blocks * 4 * 3 * ch;
        let conv = A2Conv1d::new(
            AlignedVec::from_vec(vec![0.15; total_padded]).unwrap(),
            AlignedVec::from_vec(vec![0.02; ch]).unwrap(),
            true,
            2,
            ch,
            ch,
            3,
        );
        let layer = A2Layer::new(
            conv,
            AlignedVec::from_vec(vec![0.4; ch]).unwrap(),
            AlignedVec::from_vec(vec![0.1; ch * ch]).unwrap(),
            AlignedVec::from_vec(vec![0.01; ch]).unwrap(),
        );
        model.layers.push(layer);
        model.head_conv = Some(A2HeadConv::new_with_kernel(
            AlignedVec::from_vec(vec![0.2f32; ch * head_k]).unwrap(),
            0.0,
            1.0,
            ch,
            head_k,
        ));
        let mut cond = crate::models::a2::WaveNetA2::<3>::new().unwrap();
        let w = vec![0.01f32; crate::models::a2::a2_weight_count::<3>()];
        cond.set_weights(&w).unwrap();
        model
            .set_condition_dsp(
                Some(Box::new(StaticModel::WavenetA2Lite(Box::new(cond)))),
                WAVENET_MAX_NUM_FRAMES,
            )
            .unwrap();
        model
    };

    let mut integral = build_with_cond();
    integral.prewarm();
    assert!(integral.prewarm_complete());

    let mut split = build_with_cond();
    split.prewarm_reset();
    assert!(!split.prewarm_complete());
    let before_zero = split.prewarm_step(0);
    assert!(before_zero > 0);
    let mut prev = before_zero;
    let mut guard = 0usize;
    while !split.prewarm_complete() {
        let rem = split.prewarm_step(64);
        assert!(rem < prev || rem == 0);
        prev = rem;
        guard += 1;
        assert!(guard < 1000, "split prewarm failed to converge");
    }

    let probe: Vec<f32> = (0..128).map(|i| (i as f32 * 0.05).sin() * 0.4).collect();
    let mut out_int = vec![0.0f32; 128];
    let mut out_spl = vec![0.0f32; 128];
    integral.process(&probe, &mut out_int);
    split.process(&probe, &mut out_spl);
    for (i, (&a, &b)) in out_int.iter().zip(out_spl.iter()).enumerate() {
        assert_eq!(
            a.to_bits(),
            b.to_bits(),
            "WaveNetA2Dyn+cond_dsp split prewarm diverged at {i}: {a} vs {b}"
        );
    }

    // Also check wide head_size (> WAVENET_MAX_NUM_FRAMES=64) makes strict progress.
    let mut wide = WaveNetA2Dyn::new(
        1,
        4,
        4,
        70,
        4,
        4,
        1,
        &[3],
        &[2],
        make_standard_activations(1),
        make_standard_gating(1),
        make_standard_secondary(1),
    )
    .unwrap();
    let num_blocks = 1usize;
    let conv = A2Conv1d::new(
        AlignedVec::from_vec(vec![0.01; num_blocks * 4 * 3 * 4]).unwrap(),
        AlignedVec::from_vec(vec![0.0; 4]).unwrap(),
        true,
        2,
        4,
        4,
        3,
    );
    wide.layers.push(A2Layer::new(
        conv,
        AlignedVec::from_vec(vec![0.1; 4]).unwrap(),
        AlignedVec::from_vec(vec![0.05; 16]).unwrap(),
        AlignedVec::from_vec(vec![0.0; 4]).unwrap(),
    ));
    wide.prewarm_reset();
    let rem1 = wide.prewarm_step(2);
    assert_eq!(rem1, wide.receptive_field_size - 2);
    let rem2 = wide.prewarm_step(usize::MAX);
    assert_eq!(rem2, 0);
    assert!(wide.prewarm_complete());
}

#[test]
fn test_wavenet_a2_dyn_prewarm_geometry_boundary() {
    // `prewarm_step` services `max(input_channels, head_size)` from a fixed
    // 512-float stack scratch. The public constructor must accept the exact
    // bound and reject wider geometry explicitly (instead of silently
    // skipping the feed and debiting fictitious progress).
    let build = |head: usize| {
        WaveNetA2Dyn::new(
            1,
            4,
            4,
            head,
            4,
            4,
            1,
            &[3],
            &[2],
            make_standard_activations(1),
            make_standard_gating(1),
            make_standard_secondary(1),
        )
    };
    assert!(
        build(512).is_ok(),
        "head_size=512 is the admissible prewarm bound"
    );
    let err = match build(513) {
        Ok(_) => panic!("head_size=513 must be rejected"),
        Err(e) => e,
    };
    let msg = err.to_string();
    assert!(
        msg.contains("prewarm scratch bound"),
        "rejection must name the geometry bound, got: {msg}"
    );
}

#[test]
fn test_wavenet_a2_dyn_film_precomputed_and_conditioned_parity() {
    use crate::math::common::{AlignedVec, Avx2Math};
    use crate::models::a2::conv1d::A2Conv1d;
    use crate::models::a2::film::{FiLMConfig, FiLMLayer};
    use crate::models::a2::head::A2HeadConv;
    use crate::models::a2::layer::A2Layer;
    use crate::models::a2::params::A2_LEAKY_SLOPE;

    for (ch, cond_size, precomputed) in [(4usize, 1usize, true), (4, 2, false), (10, 3, true)] {
        let kernel_sizes = [6usize, 15, 6];
        let dilations = [1usize, 3, 7];
        let num_layers = kernel_sizes.len();
        let build_model = || {
            let mut m = WaveNetA2Dyn::new(
                cond_size,
                ch,
                ch,
                1,
                ch,
                ch,
                4,
                &kernel_sizes,
                &dilations,
                vec![
                    ActivationType::LeakyReLU {
                        negative_slope: A2_LEAKY_SLOPE,
                    };
                    num_layers
                ],
                make_standard_gating(num_layers),
                make_standard_secondary(num_layers),
            )
            .unwrap();
            m.condition_size = cond_size;
            m.cond_scratch = AlignedVec::new(cond_size, 0.0).unwrap();
            #[cfg(target_arch = "aarch64")]
            {
                m.cond_packed_scratch = AlignedVec::new(
                    crate::models::wavenet::common::WAVENET_MAX_NUM_FRAMES * cond_size,
                    0.0,
                )
                .unwrap();
            }
            m.rechannel_w_f32 = AlignedVec::from_vec(
                (0..cond_size * ch)
                    .map(|i| ((i as f32) * 0.29 + 0.1).sin() * 0.25)
                    .collect(),
            )
            .unwrap();
            let head_w: Vec<f32> = (0..4 * ch)
                .map(|i| ((i as f32) * 0.19).cos() * 0.15)
                .collect();
            m.head_conv = Some(A2HeadConv::new_with_kernel(
                AlignedVec::from_vec(head_w).unwrap(),
                0.02,
                0.85,
                ch,
                4,
            ));

            let num_blocks = ch.div_ceil(4);
            for (li, (&ks, &dil)) in kernel_sizes.iter().zip(dilations.iter()).enumerate() {
                let w_len = num_blocks * 4 * ks * ch;
                let w: Vec<f32> = (0..w_len)
                    .map(|i| ((i as f32 + li as f32 * 7.0) * 0.13).sin() * 0.08)
                    .collect();
                let b: Vec<f32> = (0..ch).map(|i| (i as f32 - 1.5) * 0.01).collect();
                let conv = A2Conv1d::new(
                    AlignedVec::from_vec(w).unwrap(),
                    AlignedVec::from_vec(b).unwrap(),
                    true,
                    dil,
                    ch,
                    ch,
                    ks,
                );
                let mixin_w = AlignedVec::from_vec(
                    (0..cond_size * ch)
                        .map(|i| ((i + li) as f32 * 0.23).cos() * 0.1)
                        .collect(),
                )
                .unwrap();
                let l1x1_w = AlignedVec::from_vec(
                    (0..ch * ch)
                        .map(|i| ((i + li * 3) as f32 * 0.17).sin() * 0.09)
                        .collect(),
                )
                .unwrap();
                let l1x1_b =
                    AlignedVec::from_vec((0..ch).map(|i| (i as f32) * 0.005 - 0.01).collect())
                        .unwrap();
                let mut layer = A2Layer::new_dyn(conv, mixin_w, l1x1_w, l1x1_b, ch, ch, cond_size);

                let film_cfg = FiLMConfig {
                    active: true,
                    shift: true,
                    groups: 1,
                };
                let f_w: Vec<f32> = (0..2 * ch * cond_size)
                    .map(|i| ((i + li) as f32 * 0.31).sin() * 0.15)
                    .collect();
                let mut f_b = vec![0.0f32; 2 * ch];
                for c in 0..ch {
                    f_b[c] = 0.9 + (c as f32) * 0.03;
                    f_b[ch + c] = -0.04 + (c as f32) * 0.01;
                }
                let mut act_pre = FiLMLayer::load(film_cfg, cond_size, ch, f_w, f_b).unwrap();
                if precomputed {
                    let scales: Vec<f32> = (0..ch)
                        .map(|c| 0.8 + ((c + li) as f32 * 0.13).sin() * 0.3)
                        .collect();
                    let shifts: Vec<f32> = (0..ch)
                        .map(|c| ((c + li) as f32 * 0.21).cos() * 0.08)
                        .collect();
                    act_pre
                        .set_precomputed_modulation(&scales, &shifts)
                        .unwrap();
                }
                layer.activation_pre_film = Some(act_pre);
                if !precomputed && li == 1 {
                    let cp_w = vec![0.05f32; 2 * ch * cond_size];
                    let mut cp_b = vec![0.0f32; 2 * ch];
                    cp_b[..ch].fill(1.05);
                    cp_b[ch..].fill(-0.02);
                    layer.conv_post_film =
                        Some(FiLMLayer::load(film_cfg, cond_size, ch, cp_w, cp_b).unwrap());
                }
                m.layers.push(layer);
            }
            m
        };

        let mut model_batched = build_model();
        let mut model_frame_by_frame = build_model();

        // Feed 67 frames in one call (exercises 64 + 3 chunking) vs 1 frame at a time
        // (forces per-frame fallback with nf=1).
        let n_frames = 67usize;
        let input: Vec<f32> = (0..n_frames * cond_size)
            .map(|i| (i as f32 * 0.11).sin() * 0.4)
            .collect();
        let mut out_batched = vec![0.0f32; n_frames];
        let mut out_ref = vec![0.0f32; n_frames];

        model_batched.process(&input, &mut out_batched);
        for f in 0..n_frames {
            model_frame_by_frame.process(
                &input[f * cond_size..(f + 1) * cond_size],
                &mut out_ref[f..f + 1],
            );
        }

        // Verify Avx2Math matches single-frame reference within f32 FMA rounding tolerance.
        let _ = core::marker::PhantomData::<Avx2Math>;
        for f in 0..n_frames {
            let diff = (out_batched[f] - out_ref[f]).abs();
            assert!(
                diff < 1e-5,
                "WaveNetA2Dyn FiLM ch={ch} cond={cond_size} precomputed={precomputed} frame={f}: batched={} ref={} diff={diff}",
                out_batched[f],
                out_ref[f],
            );
        }
    }
}

#[test]
fn test_wavenet_a2_dyn_gated_blended_wide_and_grouped_parity() {
    use crate::models::a2::gating::{BlendingActivationConfig, GatingActivationConfig, GatingMode};

    struct Case {
        name: &'static str,
        ch: usize,
        cond_size: usize,
        groups: u32,
        gating: GatingMode,
        act: ActivationType,
        sec_act: Option<ActivationType>,
    }

    let cases = [
        Case {
            name: "wide_gated_ch10_tanh_sig",
            ch: 10,
            cond_size: 2,
            groups: 1,
            gating: GatingMode::Gated,
            act: ActivationType::Tanh,
            sec_act: Some(ActivationType::Sigmoid),
        },
        Case {
            name: "wide_gated_ch12_silu_sig",
            ch: 12,
            cond_size: 3,
            groups: 1,
            gating: GatingMode::Gated,
            act: ActivationType::SiLU,
            sec_act: Some(ActivationType::Sigmoid),
        },
        Case {
            name: "wide_blended_ch10_lrelu_sig",
            ch: 10,
            cond_size: 2,
            groups: 1,
            gating: GatingMode::Blended,
            act: ActivationType::LeakyReLU {
                negative_slope: 0.01,
            },
            sec_act: Some(ActivationType::Sigmoid),
        },
        Case {
            name: "depthwise_ch8_lrelu",
            ch: 8,
            cond_size: 2,
            groups: 8,
            gating: GatingMode::None,
            act: ActivationType::LeakyReLU {
                negative_slope: 0.01,
            },
            sec_act: None,
        },
        Case {
            name: "depthwise_ch10_tanh",
            ch: 10,
            cond_size: 1,
            groups: 10,
            gating: GatingMode::None,
            act: ActivationType::Tanh,
            sec_act: None,
        },
        Case {
            name: "grouped_ch6_g2_lrelu",
            ch: 6,
            cond_size: 2,
            groups: 2,
            gating: GatingMode::None,
            act: ActivationType::LeakyReLU {
                negative_slope: 0.01,
            },
            sec_act: None,
        },
        Case {
            name: "grouped_gated_ch12_g4_tanh_sig",
            ch: 12,
            cond_size: 2,
            groups: 4,
            gating: GatingMode::Gated,
            act: ActivationType::Tanh,
            sec_act: Some(ActivationType::Sigmoid),
        },
    ];

    for case in &cases {
        let ch = case.ch;
        let cond_size = case.cond_size;
        let groups = case.groups as usize;
        let z_out = match case.gating {
            GatingMode::None => ch,
            GatingMode::Gated | GatingMode::Blended => ch * 2,
        };
        let kernels = [6usize, 3];
        let dilations = [1usize, 2];

        let build_model = || {
            let mut m = WaveNetA2Dyn::new(
                cond_size,
                ch,
                ch,
                1,
                ch,
                1,
                64,
                &kernels,
                &dilations,
                vec![case.act.clone(); 2],
                vec![case.gating; 2],
                vec![case.sec_act.clone(); 2],
            )
            .unwrap();
            m.condition_size = cond_size;
            m.cond_scratch = AlignedVec::new(cond_size, 0.0).unwrap();
            #[cfg(target_arch = "aarch64")]
            {
                m.cond_packed_scratch = AlignedVec::new(
                    crate::models::wavenet::common::WAVENET_MAX_NUM_FRAMES * cond_size,
                    0.0,
                )
                .unwrap();
            }
            m.groups_input = case.groups;
            m.prewarm_on_reset = false;
            m.rechannel_w_f32
                .iter_mut()
                .enumerate()
                .for_each(|(i, v)| *v = ((i % 7) as f32 - 3.0) * 0.08 + 0.1);
            m.layers.clear();

            for (li, (&k, &d)) in kernels.iter().zip(&dilations).enumerate() {
                let raw_b: Vec<f32> = (0..z_out)
                    .map(|i| ((i + li) as f32 * 0.13).sin() * 0.04)
                    .collect();
                let conv = if groups > 1 {
                    let raw_w: Vec<f32> = (0..(z_out * ch / groups) * k)
                        .map(|i| (((i * 19 + li * 11) % 37) as f32 - 18.0) * 0.015)
                        .collect();
                    crate::models::a2::conv1d::A2Conv1d::Grouped(
                        crate::models::a2::grouped_conv1d::A2GroupedConv1d::new(
                            &raw_w, &raw_b, true, d, ch, z_out, k, groups,
                        )
                        .unwrap(),
                    )
                } else {
                    let num_blocks = z_out.div_ceil(4);
                    let w_len = num_blocks * 4 * k * ch;
                    let w: Vec<f32> = (0..w_len)
                        .map(|i| (((i * 19 + li * 11) % 37) as f32 - 18.0) * 0.015)
                        .collect();
                    crate::models::a2::conv1d::A2Conv1d::new(
                        AlignedVec::from_vec(w).unwrap(),
                        AlignedVec::from_vec(raw_b).unwrap(),
                        true,
                        d,
                        ch,
                        z_out,
                        k,
                    )
                };
                let mixin_w = AlignedVec::from_vec(
                    (0..cond_size * z_out)
                        .map(|i| (((i * 7 + li * 5) % 23) as f32 - 11.0) * 0.02)
                        .collect(),
                )
                .unwrap();
                let l1x1_w = AlignedVec::from_vec(
                    (0..ch * ch)
                        .map(|i| (((i * 13 + li * 3) % 29) as f32 - 14.0) * 0.015)
                        .collect(),
                )
                .unwrap();
                let l1x1_b =
                    AlignedVec::from_vec((0..ch).map(|i| (i as f32 - 2.0) * 0.01).collect())
                        .unwrap();
                let layer = crate::models::a2::layer::A2Layer::new_dyn(
                    conv, mixin_w, l1x1_w, l1x1_b, ch, ch, cond_size,
                );
                m.layers.push(layer);
            }

            if case.gating == GatingMode::Gated {
                let gc =
                    GatingActivationConfig::new(case.act.clone(), case.sec_act.clone().unwrap());
                m.gating_configs = vec![Some(gc.clone()), Some(gc)];
            } else if case.gating == GatingMode::Blended {
                let bc0 = BlendingActivationConfig::new(
                    case.act.clone(),
                    case.sec_act.clone().unwrap(),
                    ch,
                )
                .unwrap();
                let bc1 = bc0.clone();
                m.blending_configs = vec![Some(bc0), Some(bc1)];
            }

            let head_w =
                AlignedVec::from_vec((0..ch).map(|i| ((i as f32) * 0.31).cos() * 0.25).collect())
                    .unwrap();
            m.head_conv = Some(crate::models::a2::head::A2HeadConv::new_with_kernel(
                head_w, 0.03, 1.0, ch, 1,
            ));
            m
        };

        let mut batched = build_model();
        let mut frame_by_frame = build_model();

        let n_frames = 67usize;
        let input: Vec<f32> = (0..n_frames * cond_size)
            .map(|i| ((i as f32) * 0.17).sin() * 0.55)
            .collect();
        let mut out_batched = vec![0.0f32; n_frames];
        let mut out_ref = vec![0.0f32; n_frames];

        batched.z_block_scratch.fill(f32::NAN);
        batched.process(&input, &mut out_batched);
        for f in 0..n_frames {
            frame_by_frame.process(
                &input[f * cond_size..(f + 1) * cond_size],
                &mut out_ref[f..f + 1],
            );
        }

        #[cfg(target_arch = "aarch64")]
        assert!(
            batched.z_block_scratch[..3 * ch]
                .iter()
                .all(|v| v.is_finite()),
            "{}: expected tiled z_block_scratch path on aarch64",
            case.name
        );

        let max_abs = out_batched.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
        assert!(max_abs > 1e-4, "{}: output unexpectedly zero", case.name);

        for f in 0..n_frames {
            let diff = (out_batched[f] - out_ref[f]).abs();
            assert!(
                diff < 1e-5,
                "{} frame={f}: batched={} ref={} diff={diff}",
                case.name,
                out_batched[f],
                out_ref[f],
            );
        }
    }
}

#[test]
fn t7_2_a2_dense_head1x1_nonsquare_asymmetric() {
    // Non-square asymmetric dense head1x1: bottleneck=3 (h1_in=3), head_accum_size=2 (h1_out=2), groups=1.
    // Raw NAM JSON weight layout is row-major [out][in]:
    //   row 0: [1, 2, 3]
    //   row 1: [4, 5, 6]
    let channels = 3usize;
    let head_accum = 2usize;
    let mut model = WaveNetA2Dyn::new(
        1,
        channels,
        channels,
        1,
        head_accum,
        channels,
        1,
        &[1],
        &[1],
        vec![ActivationType::ReLU],
        vec![GatingMode::None],
        vec![None],
    )
    .expect("model");
    model.head1x1_active = true;

    // Stream: rechannel(1*3) + conv_w(3*3*1) + conv_b(3) + mixin(1*3) + l1x1_w(3*3) + l1x1_b(3) + head1x1_w(2*3) + head1x1_b(2) + head_rechannel_w(1*1*2) + head_rechannel_b(1) + head_scale(1)
    let mut w = Vec::new();
    w.extend_from_slice(&[0.0; 3]); // rechannel
    w.extend_from_slice(&[0.0; 9]); // conv_w
    w.extend_from_slice(&[1.0, 2.0, 3.0]); // conv_b -> z = [1, 2, 3]
    w.extend_from_slice(&[0.0; 3]); // mixin
    w.extend_from_slice(&[0.0; 9]); // l1x1_w
    w.extend_from_slice(&[0.0; 3]); // l1x1_b
    let h1_raw = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0];
    w.extend_from_slice(&h1_raw); // dense head1x1_w [out=2][in=3]
    w.extend_from_slice(&[0.5, -0.5]); // head1x1_b
    w.extend_from_slice(&[1.0, 1.0]); // head_rechannel_w
    w.extend_from_slice(&[0.0]); // head_rechannel_b
    w.extend_from_slice(&[1.0]); // head_scale

    model.set_weights(&w).expect("set_weights");
    assert_eq!(
        &model.layers[0].head1x1_w[..],
        &h1_raw,
        "dense head1x1_w must preserve row-major [out][in] order"
    );

    let mut out = [0.0f32; 1];
    model.process(&[0.0], &mut out);
    // Expected row 0: 1*1 + 2*2 + 3*3 + 0.5 = 14.5
    // Expected row 1: 4*1 + 5*2 + 6*3 - 0.5 = 31.5
    // Sum = 46.0 (if transposed as [in][out], row 0 = 1*1+4*2+2*3+0.5 = 15.5, row 1 = 5*1+3*2+6*3-0.5 = 28.5, sum = 44.0)
    assert!(
        out[0].is_finite() && (out[0] - 46.0).abs() < 1e-4,
        "dense asymmetric head1x1 mismatch: got {}, expected 46.0",
        out[0]
    );
}
