// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Fábio Henrique de Lima Silva (fhl.bsb@gmail.com) All rights reserved.

//! Parameterized heap allocation audit across combined cascade/FiLM/resampler topologies.

#[cfg(feature = "heap-audit")]
mod audit_tests {
    use neural_amp_modeler_rs::models::a2::{
        ActivationType, GatingMode, WaveNetA2Cascade, WaveNetA2Dyn,
    };

    use crate::common::alloc_audit::{
        TrackingGuard, get_alloc_count, get_dealloc_count, get_realloc_count,
    };

    fn cascade_array(input: usize, channels: usize, head: usize, kernel: usize) -> WaveNetA2Dyn {
        let mut model = WaveNetA2Dyn::new(
            input,
            channels,
            channels,
            head,
            channels,
            channels,
            16,
            &[kernel],
            &[1],
            vec![ActivationType::Tanh],
            vec![GatingMode::None],
            vec![None],
        )
        .expect("create cascade array");
        let conv_out = channels;
        let mut weights = vec![0.01; input * channels];
        weights.resize(weights.len() + conv_out * channels * kernel, 0.01);
        weights.resize(weights.len() + conv_out, 0.0);
        weights.resize(weights.len() + conv_out, 0.01);
        weights.resize(weights.len() + channels * channels, 0.01);
        weights.resize(weights.len() + channels, 0.0);
        if head == 1 {
            weights.resize(weights.len() + 16 * channels + 2, 0.01);
        } else {
            weights.resize(weights.len() + head * 16 * channels + head, 0.01);
        }
        model
            .set_weights(&weights)
            .expect("load cascade array weights");
        model
    }

    fn one_layer_with_film() -> WaveNetA2Dyn {
        let mut model = WaveNetA2Dyn::new(
            1,
            5,
            5,
            1,
            5,
            5,
            16,
            &[6],
            &[1],
            vec![ActivationType::Tanh],
            vec![GatingMode::None],
            vec![None],
        )
        .expect("create dynamic A2");
        model.set_layer_raw(Some(serde_json::json!({
            "activation_pre_film": {"active": true, "shift": true, "groups": 1}
        })));
        let mut weights = vec![0.01; 5];
        let padded_conv = 5_usize.div_ceil(4) * 4 * 5 * 6;
        weights.resize(weights.len() + padded_conv, 0.01);
        weights.resize(weights.len() + 5, 0.0);
        weights.resize(weights.len() + 5, 0.01);
        weights.resize(weights.len() + 5 * 5, 0.01);
        weights.resize(weights.len() + 5, 0.0);
        weights.resize(weights.len() + 5 * 2 + 2, 0.01);
        model.set_weights(&weights).expect("load FiLM A2 weights");
        model
    }

    fn cascade() -> WaveNetA2Cascade {
        let first = cascade_array(1, 3, 3, 2);
        let second = cascade_array(3, 5, 1, 2);
        WaveNetA2Cascade::try_new(vec![first, second], None, 1).expect("create A2 cascade")
    }

    #[test]
    fn conditioned_prewarm_modulation_and_resume_are_heap_free() {
        let mut actual = one_layer_with_film();
        let mut reference = one_layer_with_film();
        let modulation_size = actual.activation_modulation_size().expect("prepared FiLM");
        assert_eq!(modulation_size, 5);
        let scales = [1.1; 5];
        let shifts = [0.01; 5];
        actual
            .set_activation_modulation(&scales, &shifts)
            .expect("set activation override");
        reference
            .set_activation_modulation(&scales, &shifts)
            .expect("set reference override");

        let rf = actual.receptive_field_size();
        let silence = [0.0; 64];
        let mut actual_silence = [0.0; 64];
        let mut reference_silence = [0.0; 64];
        let (allocs, reallocs, deallocs) = {
            let _guard = TrackingGuard::new();
            actual.prewarm_reset();
            reference.prewarm_reset();
            actual.process(&silence[..rf], &mut actual_silence[..rf]);
            reference.process(&silence[..rf], &mut reference_silence[..rf]);
            assert_eq!(&actual_silence[..rf], &reference_silence[..rf]);

            let mut actual_output = [0.0; 67];
            let mut reference_output = [0.0; 67];
            let input = [0.125; 67];
            for block in [1, 13, 32, 64, 67] {
                actual
                    .set_activation_modulation(&scales, &shifts)
                    .expect("update modulation");
                reference
                    .set_activation_modulation(&scales, &shifts)
                    .expect("update reference modulation");
                actual.process(&input[..block], &mut actual_output[..block]);
                reference.process(&input[..block], &mut reference_output[..block]);
                assert_eq!(&actual_output[..block], &reference_output[..block]);
            }
            actual
                .resume_activation_conditioning()
                .expect("resume conditioning");
            reference
                .resume_activation_conditioning()
                .expect("resume reference conditioning");
            actual.process(&input, &mut actual_output);
            reference.process(&input, &mut reference_output);
            assert_eq!(actual_output, reference_output);
            (get_alloc_count(), get_realloc_count(), get_dealloc_count())
        };
        assert_eq!((allocs, reallocs, deallocs), (0, 0, 0));
        assert!(actual_silence[..rf].iter().all(|sample| sample.is_finite()));
        assert!(actual_output_finite(actual));
    }

    fn actual_output_finite(mut model: WaveNetA2Dyn) -> bool {
        let input = [0.25; 67];
        let mut output = [0.0; 67];
        model.process(&input, &mut output);
        output.iter().all(|sample| sample.is_finite())
    }

    #[test]
    fn cascade_weight_updates_and_partial_processing_are_heap_free() {
        let mut model = cascade();
        let count = model.runtime_weight_count().expect("loaded runtime layout");
        let weights_a = vec![0.01; count];
        let weights_b = vec![0.02; count];
        let mut invalid = weights_b.clone();
        invalid[count - 1] = f32::NAN;
        let mut output = [0.0; 80];
        let mut input = [0.0; 80];
        let (allocs, reallocs, deallocs) = {
            let _guard = TrackingGuard::new();
            for block in [1, 17, 64, 80] {
                input[..block].fill(0.1);
                assert!(model.update_weights(&weights_a, 0.9).is_ok());
                model.process(&input[..block], &mut output[..block]);
                assert!(model.update_weights(&invalid, 1.0).is_err());
                model.process(&input[..block], &mut output[..block]);
                assert!(model.update_weights(&weights_b, 0.8).is_ok());
            }
            (get_alloc_count(), get_realloc_count(), get_dealloc_count())
        };
        assert_eq!((allocs, reallocs, deallocs), (0, 0, 0));
        assert!(output.iter().all(|sample| sample.is_finite()));
    }
}
