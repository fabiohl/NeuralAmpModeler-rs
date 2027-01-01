// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Fábio Henrique de Lima Silva (fhl.bsb@gmail.com) All rights reserved.

use super::*;
use crate::models::a2::{A2Conv1d, A2ConvCh, ActivationType};

fn make_model(
    ch: usize,
    bn: usize,
    gating: GatingMode,
    kernel: usize,
    head_kernel: usize,
) -> WaveNetA2Dyn {
    WaveNetA2Dyn::new(
        1,
        ch,
        bn,
        1,
        bn,
        bn,
        head_kernel,
        &[2, kernel, 3],
        &[1, 2, 4],
        vec![ActivationType::Tanh; 3],
        vec![gating; 3],
        vec![
            if gating == GatingMode::None {
                None
            } else {
                Some(ActivationType::Sigmoid)
            };
            3
        ],
    )
    .unwrap()
}

fn count(model: &WaveNetA2Dyn) -> usize {
    model.input_channels * model.channels
        + model
            .kernel_sizes
            .iter()
            .enumerate()
            .map(|(i, &k)| {
                let conv_out = model.bottleneck
                    * if model.gating_modes[i] == GatingMode::None {
                        1
                    } else {
                        2
                    };
                conv_out * model.channels * k
                    + conv_out
                    + conv_out * model.condition_size
                    + model.channels * model.bottleneck
                    + model.channels
            })
            .sum::<usize>()
        + model.head_kernel_size * model.head_accum_size
        + 2
}

fn weights(count: usize, mut seed: u32) -> Vec<f32> {
    (0..count)
        .map(|_| {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            ((seed >> 16) as f32 / 65_535.0 - 0.5) * 0.2
        })
        .collect()
}

fn stored_weights(model: &WaveNetA2Dyn) -> Vec<f32> {
    let mut stored = model.rechannel_w_f32.to_vec();
    for layer in &model.layers {
        let A2Conv1d::Standard(conv) = &layer.conv else {
            panic!("dense model required")
        };
        stored.extend_from_slice(&conv.weights);
        stored.extend_from_slice(&conv.bias);
        match &layer.conv_ch {
            Some(A2ConvCh::Ch3(conv)) => {
                stored.extend_from_slice(&conv.weights);
                stored.extend_from_slice(&conv.bias);
            }
            Some(A2ConvCh::Ch8(conv)) => {
                stored.extend_from_slice(&conv.weights);
                stored.extend_from_slice(&conv.bias);
            }
            None => {}
        }
        stored.extend_from_slice(&layer.mixin_w);
        stored.extend_from_slice(&layer.l1x1_w);
        stored.extend_from_slice(&layer.l1x1_b);
    }
    let head = model.head_conv.as_ref().unwrap();
    stored.extend_from_slice(&head.head_w);
    stored.extend([head.head_b, head.head_scale]);
    stored
}

#[test]
fn dynamic_runtime_updates_match_loader_with_live_changes() {
    for (ch, bn, gating, kernel, head_kernel) in [
        (3, 3, GatingMode::None, 6, 16),
        (8, 8, GatingMode::None, 15, 16),
        (5, 7, GatingMode::None, 2, 1),
        (4, 3, GatingMode::Gated, 7, 3),
        (9, 5, GatingMode::Blended, 1, 1),
    ] {
        let mut actual = make_model(ch, bn, gating, kernel, head_kernel);
        let mut reference = make_model(ch, bn, gating, kernel, head_kernel);
        let initial = weights(count(&actual), 17);
        actual.set_weights(&initial).unwrap();
        reference.set_weights(&initial).unwrap();
        actual.set_max_buffer_size(128).unwrap();
        reference.set_max_buffer_size(128).unwrap();
        assert_eq!(actual.runtime_weight_count(), Ok(initial.len()));
        let input: Vec<_> = (0..128).map(|i| (i as f32 * 0.137).sin()).collect();
        for block in 0..160 {
            let size = [1, 13, 32, 64, 128][block % 5];
            if block % 7 == 0 {
                let next = weights(initial.len(), block as u32 + 1);
                let head = actual.head_accum.to_vec();
                let starts = actual.layer_buffer_starts.clone();
                let cursor = actual.head_write_pos;
                let histories: Vec<Vec<f32>> = actual
                    .layer_buffers
                    .iter()
                    .map(|b| b[..b.size()].to_vec())
                    .collect();
                let pointers: Vec<_> = actual.layer_buffers.iter().map(|b| b.as_ptr()).collect();
                actual.update_weights(&next).unwrap();
                reference.set_weights(&next).unwrap();
                assert_eq!(stored_weights(&actual), stored_weights(&reference));
                assert_eq!(&*actual.head_accum, head);
                assert_eq!(actual.layer_buffer_starts, starts);
                assert_eq!(actual.head_write_pos, cursor);
                assert_eq!(actual.negotiated_max_buffer_size, 128);
                for ((buffer, saved), pointer) in
                    actual.layer_buffers.iter().zip(histories).zip(pointers)
                {
                    assert_eq!(&buffer[..buffer.size()], saved);
                    assert_eq!(buffer.as_ptr(), pointer);
                }
            }
            let mut output = [0.0; 128];
            let mut expected = [0.0; 128];
            actual.process(&input[..size], &mut output[..size]);
            reference.process(&input[..size], &mut expected[..size]);
            assert!(output.iter().all(|v| v.is_finite()));
            assert_eq!(output.map(f32::to_bits), expected.map(f32::to_bits));
        }
    }
}

#[test]
fn dynamic_runtime_updates_pack_multichannel_mixin_and_rechannel() {
    let mut actual = make_model(5, 7, GatingMode::None, 6, 16);
    let mut reference = make_model(5, 7, GatingMode::None, 6, 16);
    for model in [&mut actual, &mut reference] {
        model.input_channels = 4;
        model.condition_size = 4;
    }
    let initial = weights(count(&actual), 17);
    let next = weights(initial.len(), 42);
    actual.set_weights(&initial).unwrap();
    reference.set_weights(&next).unwrap();
    actual.update_weights(&next).unwrap();
    assert_eq!(stored_weights(&actual), stored_weights(&reference));
}

#[test]
fn dynamic_try_set_weights_finite_rejects_without_mutation() {
    let shape = make_model(5, 7, GatingMode::None, 2, 1);
    let count = count(&shape);
    for n in [0, count - 1, count + 1] {
        let mut fresh = make_model(5, 7, GatingMode::None, 2, 1);
        let err = fresh.try_set_weights_finite(&vec![0.0f32; n]).unwrap_err();
        assert_eq!(err.code(), NamErrorCode::WeightCountMismatch);
    }

    let initial = weights(count, 17);
    let mut actual = make_model(5, 7, GatingMode::None, 2, 1);
    let mut control = make_model(5, 7, GatingMode::None, 2, 1);
    actual.try_set_weights_finite(&initial).unwrap();
    control.set_weights(&initial).unwrap();
    actual.set_max_buffer_size(128).unwrap();
    control.set_max_buffer_size(128).unwrap();
    actual.prewarm();
    control.prewarm();
    assert_eq!(actual.runtime_weight_count(), Ok(initial.len()));

    let input: Vec<f32> = (0..128)
        .map(|i| (2.0 * std::f32::consts::PI * 440.0 * (i as f32) / 48_000.0).sin())
        .collect();
    let mut warm_actual = vec![0.0f32; input.len()];
    let mut warm_control = vec![0.0f32; input.len()];
    actual.process(&input, &mut warm_actual);
    control.process(&input, &mut warm_control);
    assert!(
        warm_actual
            .iter()
            .zip(&warm_control)
            .all(|(a, b)| a.to_bits() == b.to_bits()),
        "valid try_set_weights_finite must match set_weights before rejection"
    );

    let stored_before = stored_weights(&actual);
    let head_before = actual.head_accum.to_vec();
    let head_pos_before = actual.head_write_pos;
    let starts_before = actual.layer_buffer_starts.clone();
    for index in [0, count / 2, count - 1] {
        for value in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let mut invalid = initial.clone();
            invalid[index] = value;
            let err = actual.try_set_weights_finite(&invalid).unwrap_err();
            assert_eq!(err.code(), NamErrorCode::NamJsonWeightNotFinite);
            assert!(
                err.reason().contains(&format!("weight[{index}]")),
                "non-finite error must identify the offending index: {err}"
            );
            assert_eq!(actual.runtime_weight_count(), Ok(count));
            assert_eq!(stored_weights(&actual), stored_before);
            assert_eq!(&*actual.head_accum, head_before.as_slice());
            assert_eq!(actual.head_write_pos, head_pos_before);
            assert_eq!(actual.layer_buffer_starts, starts_before);
        }
    }

    let mut probe_actual = vec![0.0f32; input.len()];
    let mut probe_control = vec![0.0f32; input.len()];
    actual.process(&input, &mut probe_actual);
    control.process(&input, &mut probe_control);
    assert!(
        probe_actual
            .iter()
            .zip(&probe_control)
            .all(|(a, b)| a.to_bits() == b.to_bits()),
        "non-finite rejection must preserve coefficients and streaming state"
    );
}

#[test]
fn dynamic_runtime_updates_reject_atomically() {
    let mut model = make_model(5, 7, GatingMode::None, 2, 1);
    assert_eq!(
        model.runtime_weight_count(),
        Err(A2WeightUpdateError::NotLoaded)
    );
    let initial = weights(count(&model), 17);
    model.set_weights(&initial).unwrap();
    let before = stored_weights(&model);
    for n in [0, initial.len() - 1, initial.len() + 1] {
        assert_eq!(
            model.update_weights(&vec![0.0; n]),
            Err(A2WeightUpdateError::WeightCountMismatch {
                expected: initial.len(),
                actual: n
            })
        );
    }
    for index in [0, initial.len() / 2, initial.len() - 1] {
        for value in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let mut invalid = initial.clone();
            invalid[index] = value;
            assert_eq!(
                model.update_weights(&invalid),
                Err(A2WeightUpdateError::NonFiniteWeight { index })
            );
            assert_eq!(stored_weights(&model), before);
        }
    }
    for field in [0, 1, 2] {
        match field {
            0 => model.head1x1_active = true,
            1 => model.groups_input = 2,
            _ => model.mixin_groups = 2,
        }
        model.prepare_runtime_weight_layout();
        assert_eq!(
            model.update_weights(&initial),
            Err(A2WeightUpdateError::UnsupportedTopology)
        );
        assert_eq!(stored_weights(&model), before);
        model.head1x1_active = false;
        model.groups_input = 1;
        model.mixin_groups = 1;
    }
    model.condition_size = usize::MAX;
    model.prepare_runtime_weight_layout();
    assert_eq!(
        model.update_weights(&initial),
        Err(A2WeightUpdateError::UnsupportedTopology)
    );
    assert_eq!(stored_weights(&model), before);
    model.condition_size = 1;
    model.input_channels = usize::MAX;
    model.prepare_runtime_weight_layout();
    assert_eq!(
        model.runtime_weight_count(),
        Err(A2WeightUpdateError::UnsupportedTopology)
    );
    model.input_channels = 1;

    // A late destination mismatch must not partially overwrite earlier layers.
    model.layers[2].l1x1_b = crate::math::common::AlignedVec::new(4, 0.0).unwrap();
    model.prepare_runtime_weight_layout();
    let before = stored_weights(&model);
    assert_eq!(
        model.update_weights(&weights(initial.len(), 42)),
        Err(A2WeightUpdateError::UnsupportedTopology)
    );
    assert_eq!(stored_weights(&model), before);
}

#[test]
fn failed_reload_preserves_the_previous_runtime_weight_layout() {
    let mut model = make_model(5, 7, GatingMode::None, 2, 1);
    let initial = weights(count(&model), 17);
    let mut too_long = initial.clone();
    too_long.push(0.0);
    for invalid in [&initial[..initial.len() - 1], &too_long] {
        model.set_weights(&initial).unwrap();
        let before = stored_weights(&model);
        assert_eq!(model.runtime_weight_count(), Ok(initial.len()));
        assert!(model.set_weights(invalid).is_err());
        assert_eq!(stored_weights(&model), before);
        assert_eq!(model.runtime_weight_count(), Ok(initial.len()));
        model.update_weights(&initial).unwrap();
    }
}

#[test]
fn runtime_updates_support_film_and_reject_mismatched_film() {
    use crate::models::a2::{FiLMConfig, FiLMLayer};

    let raw = serde_json::json!({
        "conv_pre_film": { "active": true, "shift": true, "groups": 1 },
        "activation_pre_film": { "active": true, "shift": false, "groups": 2 },
        "layer1x1_post_film": { "active": true, "shift": true, "groups": 2 }
    });
    let mut actual = make_model(4, 4, GatingMode::Gated, 3, 2);
    let mut reference = make_model(4, 4, GatingMode::Gated, 3, 2);
    for m in [&mut actual, &mut reference] {
        m.input_channels = 4;
        m.condition_size = 4;
        m.cond_scratch = crate::math::common::AlignedVec::new(4, 0.0).unwrap();
        m.layer_raw = Some(raw.clone());
    }
    // rechannel_w = 4*4 = 16 (count() already uses self.input_channels * self.channels).
    // conv_pre_film: ch=4, shift=true, g=1 -> w=32, b=8
    // activation_pre_film: conv_out=8, shift=false, g=2 -> w=16, b=8
    // layer1x1_post_film: ch=4, shift=true, g=2 -> w=16, b=8
    let film_per_layer = (32 + 8) + (16 + 8) + (16 + 8);
    let total = count(&actual) + actual.num_layers * film_per_layer;
    let initial = weights(total, 17);
    let next = weights(total, 42);
    actual.set_weights(&initial).unwrap();
    reference.set_weights(&initial).unwrap();
    assert_eq!(actual.runtime_weight_count(), Ok(total));
    let input: Vec<_> = (0..64 * 4).map(|i| (i as f32 * 0.17).sin()).collect();
    let mut out_a = [0.0; 64];
    let mut out_b = [0.0; 64];
    actual.process(&input, &mut out_a);
    reference.process(&input, &mut out_b);
    assert_eq!(out_a.map(f32::to_bits), out_b.map(f32::to_bits));

    actual.update_weights(&next).unwrap();
    reference.set_weights(&next).unwrap();
    actual.process(&input, &mut out_a);
    reference.process(&input, &mut out_b);
    assert_eq!(out_a.map(f32::to_bits), out_b.map(f32::to_bits));

    // A mismatched FiLM slot (wrong cond_size) must still be rejected atomically.
    let bad_film = FiLMLayer::load(
        FiLMConfig {
            active: true,
            shift: true,
            groups: 1,
        },
        1,
        actual.layers[0].conv.out_ch(),
        vec![0.1; actual.layers[0].conv.out_ch() * 2],
        vec![0.2; actual.layers[0].conv.out_ch() * 2],
    )
    .unwrap();
    actual.layers[0].activation_post_film = Some(bad_film);
    actual.prepare_runtime_weight_layout();
    assert_eq!(
        actual.runtime_weight_count(),
        Err(A2WeightUpdateError::UnsupportedTopology)
    );
    assert_eq!(
        actual.update_weights(&next),
        Err(A2WeightUpdateError::UnsupportedTopology)
    );
}

#[test]
fn runtime_updates_support_grouped_conv_mixin_l1x1_and_head1x1() {
    for (groups_in, mg, lg, h1_active, h1_in, h1_out) in [
        (2u32, 2u32, 2u32, true, 2usize, 4usize), // grouped + grouped head1x1
        (4, 1, 1, true, 4, 6),                    // depthwise conv + dense head1x1
    ] {
        let mut actual = make_model(4, 4, GatingMode::None, 3, 2);
        let mut reference = make_model(4, 4, GatingMode::None, 3, 2);
        for m in [&mut actual, &mut reference] {
            m.input_channels = 4;
            m.condition_size = 4;
            m.cond_scratch = crate::math::common::AlignedVec::new(4, 0.0).unwrap();
            m.groups_input = groups_in;
            m.mixin_groups = mg;
            m.l1x1_groups = lg;
            m.head1x1_active = h1_active;
            m.head1x1_h1_in = h1_in;
            let head_cap = (m.receptive_field_size + 64 + 1).next_power_of_two();
            m.head_accum_size = h1_out;
            m.head_accum = crate::math::common::AlignedVec::new(head_cap * h1_out, 0.0).unwrap();
            m.head_ring_mask = head_cap - 1;
            m.head1x1_scratch = crate::math::common::AlignedVec::new(h1_out, 0.0).unwrap();
        }
        let per_layer_non_conv =
            4 + 4 * (4 / mg as usize) + 4 * (4 / lg as usize) + 4 + h1_out * h1_in + h1_out;
        let conv_w_sum: usize = actual
            .kernel_sizes
            .iter()
            .map(|&k| (4 * 4 / groups_in as usize) * k)
            .sum();
        let total = 4 * 4 + conv_w_sum + actual.num_layers * per_layer_non_conv + 2 * h1_out + 2;
        let initial = weights(total, 11);
        let next = weights(total, 73);
        actual.set_weights(&initial).unwrap();
        reference.set_weights(&initial).unwrap();
        assert_eq!(actual.runtime_weight_count(), Ok(total));
        let input: Vec<_> = (0..64 * 4).map(|i| (i as f32 * 0.19).cos() * 0.5).collect();
        let mut out_a = [0.0; 64];
        let mut out_b = [0.0; 64];
        actual.process(&input, &mut out_a);
        reference.process(&input, &mut out_b);
        assert_eq!(out_a.map(f32::to_bits), out_b.map(f32::to_bits));

        actual.update_weights(&next).unwrap();
        reference.set_weights(&next).unwrap();
        actual.process(&input, &mut out_a);
        reference.process(&input, &mut out_b);
        assert_eq!(out_a.map(f32::to_bits), out_b.map(f32::to_bits));
    }
}

#[test]
fn runtime_update_crossfade_blends_single_block_and_matches_new_state() {
    let mut actual = make_model(5, 7, GatingMode::None, 2, 1);
    let mut ref_old = make_model(5, 7, GatingMode::None, 2, 1);
    let mut ref_new = make_model(5, 7, GatingMode::None, 2, 1);
    let initial = weights(count(&actual), 17);
    let next = weights(initial.len(), 99);
    for m in [&mut actual, &mut ref_old, &mut ref_new] {
        m.set_weights(&initial).unwrap();
        m.set_max_buffer_size(64).unwrap();
    }
    let prefix: Vec<_> = (0..64).map(|i| (i as f32 * 0.11).sin()).collect();
    let block: Vec<_> = (0..64).map(|i| (i as f32 * 0.23).cos()).collect();
    let mut tmp = [0.0; 64];
    actual.process(&prefix, &mut tmp);
    ref_old.process(&prefix, &mut tmp);
    ref_new.process(&prefix, &mut tmp);

    let mut scratch = actual.prepare_weight_crossfade_scratch(64).unwrap();
    let mut out_old = [0.0; 64];
    let mut out_new = [0.0; 64];
    let mut out_xf = [0.0; 64];
    ref_old.process(&block, &mut out_old);
    ref_new.set_weights(&next).unwrap();
    ref_new.process(&block, &mut out_new);
    actual
        .update_weights_crossfaded(&next, &block, &mut out_xf, &mut scratch)
        .unwrap();

    for i in 0..64 {
        let t = (i as f32 + 0.5) / 64.0;
        let expected = out_old[i] + (out_new[i] - out_old[i]) * t;
        assert!(
            (out_xf[i] - expected).abs() < 1e-6,
            "sample {i}: got {}, expected {expected}",
            out_xf[i]
        );
    }

    // Subsequent block must match ref_new bit-for-bit (state S1 is consistent).
    let mut post_actual = [0.0; 64];
    let mut post_ref = [0.0; 64];
    actual.process(&prefix, &mut post_actual);
    ref_new.process(&prefix, &mut post_ref);
    assert_eq!(post_actual.map(f32::to_bits), post_ref.map(f32::to_bits));

    // Reject oversized block without mutating weights.
    assert_eq!(
        actual.update_weights_crossfaded(&initial, &prefix, &mut [0.0; 63], &mut scratch),
        Err(A2WeightUpdateError::ScratchMismatch)
    );
}

#[test]
fn runtime_update_crossfade_rejects_multi_input_topology() {
    let mut model = make_model(5, 7, GatingMode::None, 2, 1);
    let initial = weights(count(&model), 17);
    model.set_weights(&initial).unwrap();
    model.set_max_buffer_size(64).unwrap();
    let mut scratch = model.prepare_weight_crossfade_scratch(64).unwrap();

    model.input_channels = 2;
    assert!(model.prepare_weight_crossfade_scratch(64).is_err());

    let input = [0.25f32; 16];
    let mut output = [0.0f32; 16];
    assert_eq!(
        model.update_weights_crossfaded(&initial, &input, &mut output, &mut scratch),
        Err(A2WeightUpdateError::UnsupportedTopology)
    );
}

#[test]
fn set_weights_preserves_previous_model_on_length_errors() {
    let mut model = make_model(4, 4, GatingMode::None, 3, 2);
    let total = count(&model);
    let initial = weights(total, 11);
    model.set_weights(&initial).unwrap();

    let input: Vec<f32> = (0..64).map(|i| (i as f32 * 0.13).sin()).collect();
    let mut baseline = [0.0f32; 64];
    model.process(&input, &mut baseline);
    let baseline_rechannel = model.rechannel_w_f32.to_vec();
    let baseline_count = model.runtime_weight_count();

    let mut trailing = weights(total, 99);
    trailing.push(0.25);
    assert_eq!(
        model.set_weights(&trailing).unwrap_err().code(),
        crate::common::diagnostics::NamErrorCode::WeightCountMismatch
    );
    assert_eq!(&*model.rechannel_w_f32, baseline_rechannel.as_slice());
    assert_eq!(model.runtime_weight_count(), baseline_count);

    let truncated = weights(total - 1, 77);
    assert!(model.set_weights(&truncated).is_err());
    assert_eq!(&*model.rechannel_w_f32, baseline_rechannel.as_slice());
    assert_eq!(model.runtime_weight_count(), baseline_count);

    let mut after = [0.0f32; 64];
    let mut expected_model = make_model(4, 4, GatingMode::None, 3, 2);
    expected_model.set_weights(&initial).unwrap();
    let mut expected = [0.0f32; 64];
    expected_model.process(&input, &mut expected);
    assert_eq!(baseline.map(f32::to_bits), expected.map(f32::to_bits));
    model.process(&input, &mut after);
    expected_model.process(&input, &mut expected);
    assert_eq!(after.map(f32::to_bits), expected.map(f32::to_bits));
}

#[test]
#[ignore = "long: measures A2 weight update validation and repacking cost"]
fn runtime_update_cost_probe() {
    use std::time::Instant;

    const ITERS: u32 = 2_000;
    for (ch, bn, gating, kernel) in [
        (3usize, 3usize, GatingMode::None, 6usize),
        (8, 8, GatingMode::None, 15),
        (5, 7, GatingMode::None, 2),
        (4, 3, GatingMode::Gated, 7),
        (9, 5, GatingMode::Blended, 1),
    ] {
        let mut model = make_model(ch, bn, gating, kernel, 1);
        let initial = weights(count(&model), 17);
        let next = weights(initial.len(), 42);
        model.set_weights(&initial).unwrap();
        for _ in 0..64 {
            model.update_weights(&initial).unwrap();
        }
        let start = Instant::now();
        for _ in 0..ITERS {
            model.update_weights(std::hint::black_box(&next)).unwrap();
        }
        let ns = start.elapsed().as_nanos() as f64 / f64::from(ITERS);
        std::hint::black_box(&model);
        println!(
            "[MEASURED] A2 update ch={ch} bn={bn} gating={gating:?} kernel={kernel} \
             weights={} cost={ns:.0} ns/call",
            initial.len()
        );
    }
}
