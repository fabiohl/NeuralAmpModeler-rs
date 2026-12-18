// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Fábio Henrique de Lima Silva (fhl.bsb@gmail.com) All rights reserved.

use super::super::*;
use crate::common::params::AdaptiveComputeMode;
use crate::common::spsc::RtStatusFlags;
use crate::dsp::adaptive::AdaptiveCompute;
use crate::dsp::gate::{DynamicHysteresis, GateParams};
use crate::dsp::oversample::{OversampleEngine, OversampleFactor};
use crate::dsp::resampler::NamResampler;
use crate::testing::pipeline_test_util::infra::{TrackingGuard, get_alloc_count};

#[test]
fn test_silent_relu_pipeline_matches_model_reference_without_dc_dither() {
    use crate::loader::dispatcher::build_model;
    use crate::loader::nam_json::parse_nam_json;
    use crate::models::NamModel;

    const DC_PROBE_OFFSET: f32 = 1.0e-11;

    let json = r#"{
        "version": "0.5.4",
        "architecture": "ConvNet",
        "config": {
            "channels": 1,
            "dilations": [1],
            "batchnorm": false,
            "activation": "ReLU"
        },
        "weights": [2.0, 0.0, 0.0, 1.0, 0.0],
        "sample_rate": 48000
    }"#;
    let model_data = parse_nam_json(json).expect("parse ReLU pipeline model");
    let n = 64;
    let zero_input = vec![0.0_f32; n];
    let mut reference_model = build_model(&model_data).expect("build reference model");
    let mut reference = vec![0.0_f32; n];
    reference_model.process(&zero_input, &mut reference);

    let positive_input = vec![DC_PROBE_OFFSET; n];
    let mut positive_model = build_model(&model_data).expect("build positive probe model");
    let mut positive_response = vec![0.0_f32; n];
    positive_model.process(&positive_input, &mut positive_response);
    let mut negative_model = build_model(&model_data).expect("build negative probe model");
    let negative_input = vec![-DC_PROBE_OFFSET; n];
    let mut negative_response = vec![0.0_f32; n];
    negative_model.process(&negative_input, &mut negative_response);
    assert!(positive_response[1..].iter().any(|&sample| sample > 0.0));
    assert!(negative_response.iter().all(|&sample| sample == 0.0));
    assert_ne!(positive_response[1] - DC_PROBE_OFFSET, reference[1]);

    let mut model_l = Some(build_model(&model_data).expect("build pipeline model"));
    let mut model_r = None;
    let mut samples_l = zero_input;
    let mut samples_r = vec![0.0_f32; n];
    let mut resampler = NamResampler::new(48000, 48000).unwrap();
    let mut os_engine_l = OversampleEngine::new(OversampleFactor::Off, MAX_RESAMP_BUF).unwrap();
    let mut os_engine_r = OversampleEngine::new(OversampleFactor::Off, MAX_RESAMP_BUF).unwrap();
    let rt_status = RtStatusFlags::default();
    let gate_params = GateParams::new(-70.0, -80.0, 0, 0, 1e-4);
    let mut silence_hysteresis = DynamicHysteresis::new();
    let mut mono_hysteresis = DynamicHysteresis::new();
    let mut process_mono = false;
    let mut adaptive = AdaptiveCompute::new(AdaptiveComputeMode::Off);
    let mut resamp_mid_l = vec![0.0_f32; MAX_RESAMP_BUF];
    let mut resamp_mid_r = vec![0.0_f32; MAX_RESAMP_BUF];
    let mut resamp_out_l = vec![0.0_f32; MAX_RESAMP_BUF];
    let mut resamp_out_r = vec![0.0_f32; MAX_RESAMP_BUF];
    let mut model_out_l = vec![0.0_f32; MAX_RESAMP_BUF];
    let mut model_out_r = vec![0.0_f32; MAX_RESAMP_BUF];
    let mut os_buf = vec![0.0_f32; MAX_RESAMP_BUF * 6];
    let (os_in_l, rest) = os_buf.split_at_mut(MAX_RESAMP_BUF);
    let (os_in_r, rest) = rest.split_at_mut(MAX_RESAMP_BUF);
    let (os_model_l, rest) = rest.split_at_mut(MAX_RESAMP_BUF);
    let (os_model_r, rest) = rest.split_at_mut(MAX_RESAMP_BUF);
    let (crossfade_scratch_l, crossfade_scratch_r) = rest.split_at_mut(MAX_RESAMP_BUF);
    let ctx = DspPipelineContext {
        channel_mode: crate::loader::ChannelMode::DualMono,
        resampler: &mut resampler,
        os_l: &mut os_engine_l,
        os_r: &mut os_engine_r,
        active_model_l: &mut model_l,
        active_model_r: &mut model_r,
        input_gain_mult: 1.0,
        output_gain_mult: 1.0,
        gate_params: &gate_params,
        silence_hysteresis: &mut silence_hysteresis,
        mono_hysteresis: &mut mono_hysteresis,
        threshold_open_sq: 0.0,
        threshold_close_sq: 0.0,
        process_mono: &mut process_mono,
        rt_status: &rt_status,
        adaptive: &mut adaptive,
        bridge_writer: None,
        conv: None,
        conv_pair: None,
        sri_l: None,
        sri_r: None,
    };
    let bufs = DspBuffers {
        resamp_mid_l: &mut resamp_mid_l,
        resamp_mid_r: &mut resamp_mid_r,
        resamp_out_l: &mut resamp_out_l,
        resamp_out_r: &mut resamp_out_r,
        model_out_l: &mut model_out_l,
        model_out_r: &mut model_out_r,
        os_in_l,
        os_in_r,
        os_model_l,
        os_model_r,
        crossfade_scratch_l,
        crossfade_scratch_r,
    };

    let processed = capture_dsp_pipeline(&mut samples_l, &mut samples_r, n, ctx, bufs, 48000);

    assert_eq!(processed, n);
    assert_eq!(&resamp_out_l[..n], reference.as_slice());
    assert_eq!(&resamp_out_r[..n], reference.as_slice());
    assert!(
        resamp_out_l[..n]
            .iter()
            .all(|sample| !sample.is_subnormal())
    );
}

/// TEST: Dither addition SIMD vs Scalar parity.
/// Ensures that the SIMD-optimized dither implementation is bit-exact with the
/// scalar reference implementation, across various buffer sizes and offsets,
/// and performs zero heap allocations (RT-safe).
#[test]
fn test_dither_simd_vs_scalar_bit_exact() {
    use crate::math::common::scalar_ref::apply_dither_add_fallback;
    use crate::math::dsp::gain::apply_dither_add_simd;

    let lengths = [
        0, 1, 2, 3, 7, 8, 9, 15, 16, 17, 31, 32, 33, 64, 127, 256, 512, 1024,
    ];
    let offsets = [1.0e-11_f32, -1.0e-11_f32, 0.5_f32, -0.5_f32];

    for &len in &lengths {
        for &offset in &offsets {
            let mut buf_simd: Vec<f32> = (0..len).map(|i| (i as f32 * 0.01).sin()).collect();
            let mut buf_scalar = buf_simd.clone();

            // Track allocations to ensure RT-safety of dither operations.
            let _guard = TrackingGuard::new();
            let start_allocs = get_alloc_count();

            // Apply SIMD-dispatched dither.
            apply_dither_add_simd(&mut buf_simd, offset);

            // Apply scalar reference dither.
            // SAFETY: buffer is valid for its lifetime, size is matching.
            unsafe {
                apply_dither_add_fallback(&mut buf_scalar, offset);
            }

            let end_allocs = get_alloc_count();
            drop(_guard);

            assert_eq!(
                end_allocs - start_allocs,
                0,
                "Allocation detected in dither hot-path for len {}",
                len
            );

            assert_eq!(
                buf_simd, buf_scalar,
                "Dither SIMD output is not bit-exact with scalar reference for len {} and offset {}",
                len, offset
            );
        }
    }
}
