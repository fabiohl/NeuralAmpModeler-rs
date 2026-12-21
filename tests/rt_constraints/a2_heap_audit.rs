// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Fábio Henrique de Lima Silva (fhl.bsb@gmail.com) All rights reserved.

//  Integration Test for WaveNetA2 Heap-Audit Coverage (RT-Safety).
//
//  Validates zero heap allocations on the A2 hot-path using CountingAllocator.

#[cfg(feature = "heap-audit")]
mod audit_tests {
    use neural_amp_modeler_rs::loader::dispatcher::build_model;
    use neural_amp_modeler_rs::loader::nam_json::parse_nam_json;
    use neural_amp_modeler_rs::models::NamModel;
    use neural_amp_modeler_rs::models::a2::{A2_KERNEL_SIZES, WaveNetA2, a2_weight_count};

    use crate::common::alloc_audit::{
        TrackingGuard, get_alloc_count, get_dealloc_count, get_realloc_count,
    };
    use crate::common::validation::report_heap_alloc;

    fn assert_zero_heap(allocs: usize, reallocs: usize, deallocs: usize, label: &str) {
        assert_eq!(
            allocs, 0,
            "Heap allocations detected on {label} hot-path! allocs={allocs}"
        );
        assert_eq!(
            reallocs, 0,
            "Heap reallocations detected on {label} hot-path! reallocs={reallocs}"
        );
        assert_eq!(
            deallocs, 0,
            "Heap deallocations detected on {label} hot-path! deallocs={deallocs}"
        );
    }

    #[test]
    fn cascade_runtime_weight_updates_are_heap_free() {
        use neural_amp_modeler_rs::models::a2::{
            ActivationType, GatingMode, WaveNetA2Cascade, WaveNetA2Dyn,
        };
        // Build a two-stage A2 cascade with distinct channel widths (1 -> 3 -> 1) and load weights.
        let mut first = WaveNetA2Dyn::new(
            1,
            3,
            3,
            5,
            3,
            3,
            2,
            &[2, 6],
            &[1, 2],
            vec![ActivationType::Tanh; 2],
            vec![GatingMode::None; 2],
            vec![None; 2],
        )
        .expect("create first array");
        let mut second = WaveNetA2Dyn::new(
            3,
            5,
            5,
            1,
            5,
            5,
            3,
            &[3, 2],
            &[1, 3],
            vec![ActivationType::Tanh; 2],
            vec![GatingMode::None; 2],
            vec![None; 2],
        )
        .expect("create second array");
        first
            .set_weights(&vec![0.01; 146])
            .expect("load first array");
        second
            .set_weights(&vec![0.01; 237])
            .expect("load second array");
        let mut model =
            WaveNetA2Cascade::try_new(vec![first, second], None, 1).expect("create cascade");
        let next = vec![0.02; 383];
        assert_eq!(model.runtime_weight_count(), Ok(next.len()));
        let mut invalid = next.clone();
        invalid[382] = f32::INFINITY;
        let input = [0.1; 128];
        let mut output = [0.0; 128];
        // Exercise valid updates, rejected updates (non-finite / empty), and live processing under TrackingGuard.
        let (allocs, reallocs, deallocs) = {
            let _guard = TrackingGuard::new();
            for _ in 0..100 {
                assert!(
                    model
                        .update_weights(std::hint::black_box(&next), 0.9)
                        .is_ok()
                );
                assert!(model.update_weights(&invalid, 0.9).is_err());
                assert!(model.update_weights(&next, f32::NAN).is_err());
                assert!(model.update_weights(&[], 0.9).is_err());
                model.process(&input, &mut output);
            }
            (get_alloc_count(), get_realloc_count(), get_dealloc_count())
        };
        assert_zero_heap(
            allocs,
            reallocs,
            deallocs,
            "A2 cascade runtime updates + processing",
        );
        assert!(output.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn dynamic_runtime_weight_updates_are_heap_free() {
        use neural_amp_modeler_rs::models::a2::{ActivationType, GatingMode, WaveNetA2Dyn};
        let mut model = WaveNetA2Dyn::new(
            1,
            3,
            3,
            1,
            3,
            3,
            1,
            &[2, 2],
            &[1, 2],
            vec![ActivationType::Tanh; 2],
            vec![GatingMode::None; 2],
            vec![None; 2],
        )
        .expect("create dynamic A2");
        let initial = vec![0.01; 80];
        let next = vec![0.02; 80];
        model.set_weights(&initial).expect("load dynamic A2");
        assert_eq!(model.runtime_weight_count(), Ok(initial.len()));
        let mut invalid = next.clone();
        invalid[79] = f32::INFINITY;
        let input = [0.1; 128];
        let mut output = [0.0; 128];
        // Exercise valid updates, rejected updates (non-finite / empty), and live processing under TrackingGuard.
        let (allocs, reallocs, deallocs) = {
            let _guard = TrackingGuard::new();
            for block in 0..100 {
                let weights = if block % 2 == 0 { &initial } else { &next };
                assert!(model.update_weights(std::hint::black_box(weights)).is_ok());
                assert!(model.update_weights(&invalid).is_err());
                assert!(model.update_weights(&[]).is_err());
                model.process(&input, &mut output);
            }
            (get_alloc_count(), get_realloc_count(), get_dealloc_count())
        };
        assert_zero_heap(
            allocs,
            reallocs,
            deallocs,
            "dynamic A2 runtime weight updates + processing",
        );
        assert!(output.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn dynamic_extended_runtime_updates_and_crossfade_are_heap_free() {
        use neural_amp_modeler_rs::models::StaticModel;

        // Per layer (ch=4, bn=4, cond=1, head_out=4, h1_in=2, k=3):
        //   conv(24+4) + mixin(4) + l1x1(8+4) + head1x1(8+4)
        //   + conv_pre_film(8+8) + activation_pre_film(4+4) = 80
        let total = 4 + 2 * 80 + 2 * 4 + 2;
        let initial = vec![0.01f32; total];
        let next = vec![0.02f32; total];
        let json = serde_json::json!({
            "version": "0.5.4",
            "architecture": "WaveNet",
            "config": {
                "layers": [{
                    "input_size": 1,
                    "condition_size": 1,
                    "channels": 4,
                    "bottleneck": 4,
                    "kernel_sizes": [3, 3],
                    "dilations": [1, 2],
                    "activation": ["Tanh", "Tanh"],
                    "gating_mode": ["none", "none"],
                    "groups_input": 2,
                    "layer1x1": { "active": true, "groups": 2 },
                    "head1x1": { "active": true, "out_channels": 4, "groups": 2 },
                    "conv_pre_film": { "active": true, "shift": true, "groups": 1 },
                    "activation_pre_film": { "active": true, "shift": false, "groups": 1 },
                    "head": { "in_channels": 4, "kernel_size": 2, "out_channels": 1, "bias": true }
                }],
                "head_scale": 1.0
            },
            "weights": initial
        })
        .to_string();
        let data = parse_nam_json(&json).expect("parse extended A2 JSON");
        let built = build_model(&data).expect("build extended A2");
        let StaticModel::WavenetA2Dyn(mut model) = *built else {
            panic!("expected WaveNetA2Dyn for extended A2 fixture");
        };
        model.set_max_buffer_size(64).expect("size extended A2");
        assert_eq!(model.runtime_weight_count(), Ok(total));
        let mut scratch = model
            .prepare_weight_crossfade_scratch(64)
            .expect("prepare crossfade scratch");
        let input = [0.1f32; 64];
        let mut output = [0.0f32; 64];
        let (allocs, reallocs, deallocs) = {
            let _guard = TrackingGuard::new();
            for block in 0..32 {
                let w = if block % 2 == 0 { &next } else { &initial };
                assert!(model.update_weights(std::hint::black_box(w)).is_ok());
                assert!(
                    model
                        .update_weights_crossfaded(
                            std::hint::black_box(w),
                            &input,
                            &mut output,
                            &mut scratch
                        )
                        .is_ok()
                );
            }
            (get_alloc_count(), get_realloc_count(), get_dealloc_count())
        };
        assert_zero_heap(
            allocs,
            reallocs,
            deallocs,
            "extended A2 FiLM+grouped+head1x1 updates + crossfade",
        );
        assert!(output.iter().all(|v| v.is_finite()));
    }

    fn audit_runtime_updates<const CH: usize>() {
        let mut model = build_a2::<CH>(0.01);
        let weights = a2_synth_weights::<CH>(0.02);
        let mut invalid = weights.clone();
        invalid[weights.len() - 1] = f32::NAN;
        // Positive control for this exact operation: loading replaces storage.
        let (load_allocs, load_deallocs) = {
            let _guard = TrackingGuard::new();
            assert!(model.set_weights(&weights).is_ok());
            (get_alloc_count(), get_dealloc_count())
        };
        assert!(load_allocs > 0 && load_deallocs > 0);
        let mut unloaded = WaveNetA2::<CH>::new().expect("create unloaded A2");
        let mut unsupported = WaveNetA2::<4>::new().expect("create unsupported A2");
        // Exercise valid updates, rejected updates (non-finite / empty), and live processing under TrackingGuard.
        let (allocs, reallocs, deallocs) = {
            let _guard = TrackingGuard::new();
            for _ in 0..100 {
                assert!(model.update_weights(std::hint::black_box(&weights)).is_ok());
                assert!(model.update_weights(&weights[..weights.len() - 1]).is_err());
                assert!(model.update_weights(&invalid).is_err());
                assert!(unloaded.update_weights(&weights).is_err());
                assert!(unsupported.update_weights(&weights).is_err());
            }
            (get_alloc_count(), get_realloc_count(), get_dealloc_count())
        };
        assert_zero_heap(allocs, reallocs, deallocs, "A2 runtime weight updates");
    }

    #[test]
    fn runtime_weight_updates_are_heap_free() {
        audit_runtime_updates::<3>();
        audit_runtime_updates::<8>();
    }

    /// Affirmative positive control: proves TrackingGuard detects allocations and deallocations.
    #[test]
    fn test_heap_audit_positive_control() {
        let (allocs, deallocs) = {
            let _guard = TrackingGuard::new();
            let boxed = Box::new(42u64);
            std::hint::black_box(&boxed);
            let a = get_alloc_count();
            drop(boxed);
            let d = get_dealloc_count();
            (a, d)
        };
        assert!(
            allocs >= 1,
            "Positive control failed: TrackingGuard did not detect heap allocation (allocs={allocs})"
        );
        assert!(
            deallocs >= 1,
            "Positive control failed: TrackingGuard did not detect heap deallocation (deallocs={deallocs})"
        );
    }

    // =============================================================================
    // A2 Helper — Synthetic Weights
    // =============================================================================

    /// Assembles synthetic A2 weight stream.
    fn a2_synth_weights<const CH: usize>(weight_val: f32) -> Vec<f32> {
        let num_weights = a2_weight_count::<CH>();
        let mut w = Vec::with_capacity(num_weights);

        w.extend(std::iter::repeat_n(weight_val, CH));
        for &k in &A2_KERNEL_SIZES {
            w.extend(std::iter::repeat_n(weight_val, CH * CH * k));
            w.extend(std::iter::repeat_n(0.0f32, CH));
            w.extend(std::iter::repeat_n(weight_val, CH));
            w.extend(std::iter::repeat_n(weight_val, CH * CH));
            w.extend(std::iter::repeat_n(0.0f32, CH));
        }
        w.extend(std::iter::repeat_n(weight_val, 16 * CH));
        w.push(0.0);
        w.push(0.02);

        assert_eq!(w.len(), num_weights);
        w
    }

    /// Builds a synthetically-weighted A2 model.
    fn build_a2<const CH: usize>(weight_val: f32) -> WaveNetA2<CH> {
        let weights = a2_synth_weights::<CH>(weight_val);
        let mut model = WaveNetA2::<CH>::new().expect("Failed to create WaveNetA2");
        model.set_weights(&weights).expect("A2 set_weights failed");
        model
    }

    // =============================================================================
    // Audit Tests
    // =============================================================================

    fn run_a2_audit<const CH: usize>(label: &str) {
        let mut model = build_a2::<CH>(0.01);
        model.prewarm();

        let block_sizes = [1usize, 16, 32, 48, 64];

        // Pre-allocate buffers outside the audit guard
        let mut inputs: Vec<Vec<f32>> = block_sizes.iter().map(|&bs| vec![0.0f32; bs]).collect();
        let mut outputs: Vec<Vec<f32>> = block_sizes.iter().map(|&bs| vec![0.0f32; bs]).collect();

        let mut sample_offset = 0usize;
        for (bi, &block_size) in block_sizes.iter().enumerate() {
            for (i, v) in inputs[bi].iter_mut().enumerate().take(block_size) {
                let t = (sample_offset + i) as f32;
                *v = (2.0 * std::f32::consts::PI * 440.0 * t / 48000.0).sin();
            }
            model.process(&inputs[bi], &mut outputs[bi]);
            sample_offset += block_size;
        }

        // Audit — must have zero allocations, reallocations, and deallocations on hot-path
        let iters = if cfg!(debug_assertions) { 50 } else { 1000 };
        // Exercise valid updates, rejected updates (non-finite / empty), and live processing under TrackingGuard.
        let (allocs, reallocs, deallocs) = {
            let _guard = TrackingGuard::new();
            for _ in 0..iters {
                for (bi, &block_size) in block_sizes.iter().enumerate() {
                    for (i, v) in inputs[bi].iter_mut().enumerate().take(block_size) {
                        let t = (sample_offset + i) as f32;
                        *v = (2.0 * std::f32::consts::PI * 440.0 * t / 48000.0).sin();
                    }
                    model.process(
                        std::hint::black_box(&inputs[bi]),
                        std::hint::black_box(&mut outputs[bi]),
                    );
                    sample_offset += block_size;
                }
            }
            (get_alloc_count(), get_realloc_count(), get_dealloc_count())
        };

        assert_zero_heap(allocs, reallocs, deallocs, &format!("A2-{label}"));
        report_heap_alloc(&format!("a2-{label}"), allocs);
    }

    #[test]
    fn test_a2_full_heap_audit() {
        run_a2_audit::<8>("Full");
    }

    #[test]
    fn test_a2_lite_heap_audit() {
        run_a2_audit::<3>("Lite");
    }

    /// Dynamic/cascade path heap-audit using `wavenet_a2_max.nam`.
    ///
    /// Exercises `WaveNetA2Dyn` (cascaded FiLM condition_dsp with groups > 1,
    /// head1x1, skip_last_residual=false) on the production model graph to certify
    /// zero heap allocations on the hot-path after prewarm.
    #[test]
    fn test_a2_dyn_max_heap_audit() {
        let path = crate::common::model_path("wavenet_a2_max.nam");
        if !path.exists() {
            neural_amp_modeler_rs::testing::report_skip(
                "test_a2_dyn_max_heap_audit",
                "model_not_found:wavenet_a2_max.nam",
            );
            return;
        }
        let json_data = std::fs::read_to_string(&path).expect("Failed to read wavenet_a2_max.nam");
        let model_data = parse_nam_json(&json_data).expect("Failed to parse wavenet_a2_max.nam");
        let mut model = build_model(&model_data).expect("Dispatcher failed for wavenet_a2_max.nam");
        model.prewarm(2048);

        let block_sizes = [1usize, 16, 32, 48, 64];

        // Pre-allocate buffers outside the audit guard
        let mut inputs: Vec<Vec<f32>> = block_sizes.iter().map(|&bs| vec![0.0f32; bs]).collect();
        let mut outputs: Vec<Vec<f32>> = block_sizes.iter().map(|&bs| vec![0.0f32; bs]).collect();

        let mut sample_offset = 0usize;
        for (bi, &block_size) in block_sizes.iter().enumerate() {
            for (i, v) in inputs[bi].iter_mut().enumerate().take(block_size) {
                let t = (sample_offset + i) as f32;
                *v = (2.0 * std::f32::consts::PI * 440.0 * t / 48000.0).sin();
            }
            model.process(&inputs[bi], &mut outputs[bi]);
            sample_offset += block_size;
        }

        // Audit — must have zero allocations, reallocations, and deallocations on hot-path
        let iters = if cfg!(debug_assertions) { 50 } else { 1000 };
        // Exercise valid updates, rejected updates (non-finite / empty), and live processing under TrackingGuard.
        let (allocs, reallocs, deallocs) = {
            let _guard = TrackingGuard::new();
            for _ in 0..iters {
                for (bi, &block_size) in block_sizes.iter().enumerate() {
                    for (i, v) in inputs[bi].iter_mut().enumerate().take(block_size) {
                        let t = (sample_offset + i) as f32;
                        *v = (2.0 * std::f32::consts::PI * 440.0 * t / 48000.0).sin();
                    }
                    model.process(
                        std::hint::black_box(&inputs[bi]),
                        std::hint::black_box(&mut outputs[bi]),
                    );
                    sample_offset += block_size;
                }
            }
            (get_alloc_count(), get_realloc_count(), get_dealloc_count())
        };

        assert_zero_heap(allocs, reallocs, deallocs, "A2-Max dynamic");
        report_heap_alloc("a2-max-dynamic", allocs);
    }
}
