// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Fábio Henrique de Lima Silva (fhl.bsb@gmail.com) All rights reserved.

//! Fail-closed contract for the safe multichannel helpers.
//!
//! `NamModel::process_multichannel` / `process_multichannel_in_place` must
//! reject host plane sets that do not satisfy the model's declared geometry
//! with [`NamErrorCode::HostFormatContractViolation`] (`E2304`) **before** any
//! raw pointer is dereferenced. Under-sized inputs previously produced
//! null-pointer reads inside the Linear kernels; these tests pin the
//! fail-closed behaviour, the surplus-plane ignoring rule and the
//! minimum-length frame accounting.

use neural_amp_modeler_rs::common::diagnostics::NamErrorCode;
use neural_amp_modeler_rs::common::params::AdaptiveComputeMode;
use neural_amp_modeler_rs::common::spsc::{RT_STATUS_HOST_CONTRACT_VIOLATION, RtStatusFlags};
use neural_amp_modeler_rs::dsp::adaptive::AdaptiveCompute;
use neural_amp_modeler_rs::dsp::gate::{DynamicHysteresis, GateParams};
use neural_amp_modeler_rs::dsp::oversample::{OversampleEngine, OversampleFactor};
use neural_amp_modeler_rs::dsp::pipeline::{
    DspBuffers, DspPipelineContext, MAX_PLANAR_CHANNELS, PlanarGeometry, PlanarRoute,
    StreamingDspBuffers, capture_dsp_pipeline, capture_dsp_pipeline_streaming,
};
use neural_amp_modeler_rs::dsp::resampler::NamResampler;
use neural_amp_modeler_rs::dsp::resampling::StreamingResampleBuffer;
use neural_amp_modeler_rs::loader::dispatcher::build_model;
use neural_amp_modeler_rs::loader::nam_json::{
    LinearImplementation, LinearTopology, parse_nam_json,
};
use neural_amp_modeler_rs::models::container::ContainerModel;
use neural_amp_modeler_rs::models::linear::LinearModel;
use neural_amp_modeler_rs::models::sequential::SequentialModel;
use neural_amp_modeler_rs::models::slimmable::SlimmableModel;
use neural_amp_modeler_rs::models::{NamModel, StaticModel};
use std::sync::atomic::Ordering;

/// Builds a Linear model with explicit deterministic weights/biases.
fn make_linear(in_ch: usize, out_ch: usize, weights: Vec<f32>, biases: Vec<f32>) -> LinearModel {
    let topo = LinearTopology {
        in_channels: in_ch,
        out_channels: out_ch,
        receptive_field: weights.len() / topo_kernels(in_ch, out_ch).max(1),
        has_bias: !biases.is_empty(),
        implementation: LinearImplementation::Direct,
    };
    LinearModel::new_with_topology(topo, weights, biases).expect("synthetic Linear model")
}

/// Number of FIR kernels required by a Linear geometry (mirrors the loader).
fn topo_kernels(in_ch: usize, out_ch: usize) -> usize {
    if in_ch == out_ch {
        1
    } else {
        in_ch.max(out_ch)
    }
}

/// Builds a Linear model with `rf` identical taps per kernel.
fn make_linear_uniform(in_ch: usize, out_ch: usize, rf: usize) -> LinearModel {
    let weights = vec![0.25f32; topo_kernels(in_ch, out_ch) * rf];
    let biases = vec![0.0f32; if in_ch == out_ch { 1 } else { out_ch }];
    let topo = LinearTopology {
        in_channels: in_ch,
        out_channels: out_ch,
        receptive_field: rf,
        has_bias: true,
        implementation: LinearImplementation::Direct,
    };
    LinearModel::new_with_topology(topo, weights, biases).expect("synthetic Linear model")
}

#[test]
fn linear_2to1_with_one_plane_is_rejected() {
    let mut model = make_linear_uniform(2, 1, 8);
    let input = [0.0f32; 32];
    let mut output = [0.0f32; 32];

    let result = model.process_multichannel(&[&input[..]], &mut [&mut output[..]]);
    assert_eq!(result, Err(NamErrorCode::HostFormatContractViolation));
}

#[test]
fn linear_1to2_in_place_with_one_plane_is_rejected() {
    let mut model = make_linear_uniform(1, 2, 8);
    let mut plane = [0.0f32; 32];

    let result = model.process_multichannel_in_place(&mut [&mut plane[..]]);
    assert_eq!(result, Err(NamErrorCode::HostFormatContractViolation));
}

#[test]
fn extra_planes_are_ignored_and_frames_use_required_only() {
    // 1 -> 1: only one input and one output plane are required. A shorter
    // surplus plane must not shrink the frame count.
    let mut model = make_linear_uniform(1, 1, 8);
    let long = [0.5f32; 64];
    let short = [0.1f32; 8];
    let mut out = [0.0f32; 64];

    let frames = model
        .process_multichannel(&[&long[..], &short[..]], &mut [&mut out[..]])
        .expect("required geometry present");
    assert_eq!(frames, 64, "surplus short plane must be ignored");
}

#[test]
fn mismatched_lengths_process_min_frames() {
    let mut model = make_linear_uniform(2, 1, 8);
    let a = [0.5f32; 64];
    let b = [0.25f32; 40];
    let mut out = [0.0f32; 100];

    let frames = model
        .process_multichannel(&[&a[..], &b[..]], &mut [&mut out[..]])
        .expect("required geometry present");
    assert_eq!(frames, 40, "frames must be the min across required planes");
}

#[test]
fn rejected_geometry_leaves_outputs_and_state_untouched() {
    // A rejected call must fail before any pointer is dereferenced: the output
    // planes stay untouched and the model's temporal state does not advance.
    let w = [1.0f32, 0.5, 0.25, 0.0];
    let bias = 0.125f32;
    let x0 = [0.5f32; 32];
    let x1 = [0.25f32; 32];

    // Seed the recurrent (delay-line) state of both models identically.
    let mut model = make_linear(2, 2, w.to_vec(), vec![bias]);
    let mut seed0 = [0.0f32; 16];
    let mut seed1 = [0.0f32; 16];
    model
        .process_multichannel(
            &[&x0[..16], &x1[..16]],
            &mut [&mut seed0[..], &mut seed1[..]],
        )
        .expect("warm-up geometry is valid");

    // A rejected call (only one output plane for a 2-output model) must not
    // write the sentinel-filled output plane.
    let mut sentinel = [7.5f32; 32];
    let result = model.process_multichannel(&[&x0[..], &x1[..]], &mut [&mut sentinel[..]]);
    assert_eq!(result, Err(NamErrorCode::HostFormatContractViolation));
    assert!(
        sentinel.iter().all(|&v| v == 7.5),
        "rejected call must not touch the output plane"
    );

    // State must be unchanged: the continuation must match a model that only
    // ever saw the same seed (both get one seed call, then one continuation).
    let mut reference = make_linear(2, 2, w.to_vec(), vec![bias]);
    let mut scratch0 = [0.0f32; 16];
    let mut scratch1 = [0.0f32; 16];
    reference
        .process_multichannel(
            &[&x0[..16], &x1[..16]],
            &mut [&mut scratch0[..], &mut scratch1[..]],
        )
        .expect("reference seed is valid");

    let mut r0 = [0.0f32; 16];
    let mut r1 = [0.0f32; 16];
    reference
        .process_multichannel(&[&x0[..16], &x1[..16]], &mut [&mut r0[..], &mut r1[..]])
        .expect("reference continuation is valid");

    let mut m0 = [0.0f32; 16];
    let mut m1 = [0.0f32; 16];
    model
        .process_multichannel(&[&x0[..16], &x1[..16]], &mut [&mut m0[..], &mut m1[..]])
        .expect("continuation after rejection is valid");

    assert_eq!(m0, r0, "rejected call must not advance channel 0 state");
    assert_eq!(m1, r1, "rejected call must not advance channel 1 state");
}

#[test]
fn linear_2to2_in_place_matches_f64_oracle() {
    // In-place 2 -> 2: each output channel maps onto its own input plane and
    // must reproduce the FIR oracle, proving reads happen before writes.
    let w = [1.0f32, 0.5, 0.25, 0.0];
    let bias = 0.125f32;
    let mut model = make_linear(2, 2, w.to_vec(), vec![bias]);

    let mut p0 = [0.0f32; 16];
    p0[0] = 1.0;
    let mut p1 = [0.0f32; 16];

    let frames = model
        .process_multichannel_in_place(&mut [&mut p0[..], &mut p1[..]])
        .expect("2 -> 2 in-place geometry is valid");
    assert_eq!(frames, 16);

    for i in 0..16 {
        let expected0 = bias as f64 + if i < w.len() { w[i] as f64 } else { 0.0 };
        let expected1 = bias as f64;
        assert!(
            (p0[i] as f64 - expected0).abs() < 1e-6,
            "in-place ch0[{i}] = {} vs f64 oracle {expected0}",
            p0[i]
        );
        assert!(
            (p1[i] as f64 - expected1).abs() < 1e-6,
            "in-place ch1[{i}] = {} vs f64 oracle {expected1}",
            p1[i]
        );
    }
}

#[test]
fn linear_2to2_matches_f64_fir_oracle() {
    // Shared forward-time kernel `w`; y_c[n] = bias + Σ_k w[k] * x_c[n-k].
    let w = [1.0f32, 0.5, 0.25, 0.0];
    let bias = 0.125f32;
    let mut model = make_linear(2, 2, w.to_vec(), vec![bias]);

    let mut x0 = [0.0f32; 16];
    x0[0] = 1.0;
    let x1 = [0.0f32; 16];
    let mut out0 = [0.0f32; 16];
    let mut out1 = [0.0f32; 16];

    let frames = model
        .process_multichannel(&[&x0[..], &x1[..]], &mut [&mut out0[..], &mut out1[..]])
        .expect("2 -> 2 geometry present");
    assert_eq!(frames, 16);

    for i in 0..16 {
        let expected0 = bias as f64 + if i < w.len() { w[i] as f64 } else { 0.0 };
        let expected1 = bias as f64;
        assert!(
            (out0[i] as f64 - expected0).abs() < 1e-6,
            "ch0[{i}] = {} vs f64 oracle {expected0}",
            out0[i]
        );
        assert!(
            (out1[i] as f64 - expected1).abs() < 1e-6,
            "ch1[{i}] = {} vs f64 oracle {expected1}",
            out1[i]
        );
    }
}

#[test]
fn sequential_1to2_and_2to2_truncate_zeroes_surplus_tail_and_rejects_oversized() {
    let st0 = StaticModel::Linear(Box::new(make_linear(
        1,
        2,
        vec![1.0, 0.5, 2.0, -0.5],
        vec![0.1, -0.2],
    )));
    let st1 = StaticModel::Linear(Box::new(make_linear(2, 2, vec![1.0, 0.0], vec![0.0])));
    let mut seq = SequentialModel::new(vec![st0, st1], vec![None, None], Some(48000.0))
        .expect("1->2->2 sequential");
    seq.reset(48_000, 16).expect("reset 16");
    assert_eq!(seq.max_process_frames(), 16);

    let x = [0.25f32; 32];
    let mut y0 = [99.0f32; 32];
    let mut y1 = [99.0f32; 32];
    let err = seq
        .process_multichannel(&[&x[..]], &mut [&mut y0[..], &mut y1[..]])
        .expect_err("process_multichannel must reject frames > max_process_frames");
    assert_eq!(err, NamErrorCode::HostFormatContractViolation);
    assert_eq!(y0, [99.0; 32]);
    assert_eq!(y1, [99.0; 32]);

    // `process_raw` over-sized call traps in debug (matching C++ assert), and in
    // release truncates safely and zeroes `[16..32]` across all out planes.
    #[cfg(not(debug_assertions))]
    {
        let in_ptrs = [x.as_ptr()];
        let out_ptrs = [y0.as_mut_ptr(), y1.as_mut_ptr()];
        unsafe {
            seq.process_raw(in_ptrs.as_ptr(), out_ptrs.as_ptr(), 32);
        }
        assert!(y0[..16].iter().all(|v| *v != 99.0 && v.is_finite()));
        assert!(y1[..16].iter().all(|v| *v != 99.0 && v.is_finite()));
        assert_eq!(&y0[16..], &[0.0; 16], "surplus tail ch0 must be zeroed");
        assert_eq!(&y1[16..], &[0.0; 16], "surplus tail ch1 must be zeroed");
    }
    #[cfg(debug_assertions)]
    {
        let mut y0_ok = [0.0f32; 16];
        let mut y1_ok = [0.0f32; 16];
        assert_eq!(
            seq.process_multichannel(&[&x[..16]], &mut [&mut y0_ok[..], &mut y1_ok[..]]),
            Ok(16)
        );
    }

    // 0-frame call is a safe no-op leaving buffers intact.
    y0[0] = 7.0;
    y1[0] = -7.0;
    assert_eq!(
        seq.process_multichannel(&[&x[..0]], &mut [&mut y0[..0], &mut y1[..0]]),
        Ok(0)
    );
    assert_eq!(y0[0], 7.0);
    assert_eq!(y1[0], -7.0);
}

#[test]
fn container_rejects_mismatched_submodel_geometries_and_crossfades_1to2() {
    let m1x1 = Box::new(StaticModel::Linear(Box::new(make_linear_uniform(1, 1, 2))));
    let m1x2 = Box::new(StaticModel::Linear(Box::new(make_linear(
        1,
        2,
        vec![1.0, 0.0, 0.5, 0.0],
        vec![0.0, 0.0],
    ))));
    match ContainerModel::new_typed(vec![(0.5, m1x1), (1.0, m1x2)], 48_000) {
        Err(code) => assert_eq!(code, NamErrorCode::InvalidModelTopology),
        Ok(_) => panic!("mixed 1->1 and 1->2 submodels must be rejected"),
    }

    // JSON parse + build path rejects mismatched container submodels fail-closed too.
    let bad_json = r#"{
        "version": "0.6.0",
        "architecture": "SlimmableContainer",
        "config": {
            "submodels": [
                {"max_value": 0.5, "model": {"version": "0.6.0", "architecture": "Linear", "config": {"receptive_field": 1, "bias": false, "in_channels": 1, "out_channels": 1}, "weights": [1.0]}},
                {"max_value": 1.0, "model": {"version": "0.6.0", "architecture": "Linear", "config": {"receptive_field": 1, "bias": false, "in_channels": 1, "out_channels": 2}, "weights": [1.0, 2.0]}}
            ]
        },
        "weights": []
    }"#;
    let parsed = parse_nam_json(bad_json).expect("valid JSON");
    assert!(
        build_model(&parsed).is_err(),
        "mixed container JSON must fail build"
    );

    // Uniform 1->2 ContainerModel crossfades both output channels.
    let s0 = Box::new(StaticModel::Linear(Box::new(make_linear(
        1,
        2,
        vec![1.0, 2.0],
        vec![],
    ))));
    let s1 = Box::new(StaticModel::Linear(Box::new(make_linear(
        1,
        2,
        vec![3.0, -4.0],
        vec![],
    ))));
    let mut container = ContainerModel::new_typed(vec![(0.4, s0), (1.0, s1)], 48_000)
        .expect("uniform 1->2 container");
    assert_eq!(container.num_input_channels(), 1);
    assert_eq!(container.num_output_channels(), 2);
    container.reset(48_000, 64).expect("container reset");
    container
        .set_slimmable_size_immediate(0.2)
        .expect("select s0");

    let x = [0.5f32; 32];
    let mut y0 = [0.0f32; 32];
    let mut y1 = [0.0f32; 32];
    container
        .process_multichannel(&[&x[..]], &mut [&mut y0[..], &mut y1[..]])
        .expect("initial 1->2 container");
    assert!((y0[0] - 0.5).abs() < 1e-6);
    assert!((y1[0] - 1.0).abs() < 1e-6);

    SlimmableModel::set_slimmable_size(&mut container, 0.9, None);
    // Block 1 completes split-prewarm handoff for the incoming submodel.
    container
        .process_multichannel(&[&x[..]], &mut [&mut y0[..], &mut y1[..]])
        .expect("prepare step 1->2 container");
    // Run through the 32ms (1536-frame @ 48k) crossfade ramp and verify intermediate blend & settled target.
    container
        .process_multichannel(&[&x[..]], &mut [&mut y0[..], &mut y1[..]])
        .expect("crossfade block 0");
    // Wait: ramp started at elapsed=0 over 1536 samples; feed 800 more samples to hit midpoint (~50%).
    let x_mid = [0.5f32; 64];
    let mut y0_mid = [0.0f32; 64];
    let mut y1_mid = [0.0f32; 64];
    for _ in 0..12 {
        container
            .process_multichannel(&[&x_mid[..]], &mut [&mut y0_mid[..], &mut y1_mid[..]])
            .expect("mid-ramp 1->2 container");
    }
    assert!(
        y0_mid[63] > 0.7 && y0_mid[63] < 1.3 && y1_mid[63] < 0.0 && y1_mid[63] > -1.8,
        "expected mid-ramp blend across both channels: y0={}, y1={}",
        y0_mid[63],
        y1_mid[63]
    );
    for _ in 0..16 {
        container
            .process_multichannel(&[&x_mid[..]], &mut [&mut y0_mid[..], &mut y1_mid[..]])
            .expect("finish crossfade 1->2 container");
    }
    assert!((y0_mid[63] - 1.5).abs() < 1e-6);
    assert!((y1_mid[63] + 2.0).abs() < 1e-6);
}

#[test]
fn planar_route_covers_4to4_mimo_dual_mono_surplus_zeroing_and_os_prepare() {
    assert_eq!(
        PlanarGeometry::new(0, 1).expect_err("0 in_ch rejected"),
        NamErrorCode::InvalidModelTopology
    );
    assert_eq!(
        PlanarGeometry::new(1, MAX_PLANAR_CHANNELS + 1).expect_err(">16 out_ch rejected"),
        NamErrorCode::InvalidModelTopology
    );

    // 4->4 MIMO via PlanarRoute with OversampleFactor::Off + prepare_model for SequentialModel.
    let st0 = StaticModel::Linear(Box::new(make_linear(4, 4, vec![0.5, 0.25], vec![])));
    let seq_stage = StaticModel::Sequential(Box::new(
        SequentialModel::new(vec![st0], vec![None], Some(48000.0)).expect("4x4 seq"),
    ));
    let mut route = PlanarRoute::new(
        PlanarGeometry::new(4, 4).unwrap(),
        64,
        OversampleFactor::Off,
    )
    .expect("4->4 route");
    let mut model_4x4 = Box::new(seq_stage);
    route.prepare_model(&mut model_4x4).expect("prepare_model");

    let x0 = [1.0f32; 64];
    let x1 = [0.5f32; 64];
    let x2 = [-0.25f32; 64];
    let x3 = [0.125f32; 64];
    let mut y = vec![vec![55.0f32; 64]; 6]; // 2 surplus planes [4], [5]
    let status = RtStatusFlags::default();

    // Irregular block sequence `[1, 17, 46]` summing to 64, plus surplus plane zeroing.
    let mut off = 0;
    for blk in [1usize, 17, 46] {
        let end = off + blk;
        let ins: [&[f32]; 4] = [&x0[off..end], &x1[off..end], &x2[off..end], &x3[off..end]];
        let mut out_slices: Vec<&mut [f32]> = y.iter_mut().map(|c| &mut c[off..end]).collect();
        let written = route.process_planar(&mut model_4x4, &ins, &mut out_slices, Some(&status));
        assert_eq!(written, Ok(blk));
        off = end;
    }
    assert_eq!(status.status_bits.load(Ordering::Relaxed), 0);
    // Surplus planes 4 and 5 must have been zeroed across all 64 frames.
    assert_eq!(y[4], vec![0.0f32; 64]);
    assert_eq!(y[5], vec![0.0f32; 64]);

    // In-place equivalence check for 4->4 MIMO (reset model first).
    let mut in_place_planes = [x0.to_vec(), x1.to_vec(), x2.to_vec(), x3.to_vec()];
    model_4x4.reset(48_000, 64).unwrap();
    route.prepare_model(&mut model_4x4).unwrap();
    let mut ip_refs: Vec<&mut [f32]> = in_place_planes.iter_mut().map(|v| &mut v[..]).collect();
    let ip_written = route.process_planar_in_place(&mut model_4x4, &mut ip_refs, Some(&status));
    assert_eq!(ip_written, Ok(64));
    for ch in 0..4 {
        assert_eq!(in_place_planes[ch], y[ch], "in-place mismatch ch {ch}");
    }

    // Unequal input plane length fails closed on missing samples beyond min-len? Notice
    // PlanarRoute processes up to `min(len)`; oversized block > max_frames fails closed!
    let oversized_x = [0.1f32; 65];
    let bad_ins: [&[f32]; 4] = [
        &oversized_x[..],
        &oversized_x[..],
        &oversized_x[..],
        &oversized_x[..],
    ];
    let mut bad_y = vec![vec![77.0f32; 65]; 4];
    let mut bad_outs: Vec<&mut [f32]> = bad_y.iter_mut().map(|c| &mut c[..]).collect();
    assert_eq!(
        route.process_planar(&mut model_4x4, &bad_ins, &mut bad_outs, Some(&status)),
        Err(NamErrorCode::HostFormatContractViolation)
    );
    assert!(status.check_flag(RT_STATUS_HOST_CONTRACT_VIOLATION));
    assert_eq!(bad_y[0], vec![0.0f32; 65]);

    // `prepare_model` with OversampleFactor::X4 sizes SequentialModel for max_frames * 4.
    let seq_1x2 = StaticModel::Linear(Box::new(make_linear(
        1,
        2,
        vec![1.0, 0.5, -0.5, 0.25],
        vec![],
    )));
    let mut os_seq = Box::new(StaticModel::Sequential(Box::new(
        SequentialModel::new(vec![seq_1x2], vec![None], Some(48000.0)).expect("1x2 seq"),
    )));
    let mut os_route =
        PlanarRoute::new(PlanarGeometry::new(1, 2).unwrap(), 32, OversampleFactor::X4)
            .expect("1->2 X4 route");
    os_route.prepare_model(&mut os_seq).expect("prepare X4");
    assert_eq!(NamModel::max_process_frames(&*os_seq), Some(128));
    let mut out_l = [0.0f32; 32];
    let mut out_r = [0.0f32; 32];
    let status_os = RtStatusFlags::default();
    assert_eq!(
        os_route.process_planar(
            &mut os_seq,
            &[&x0[..32]],
            &mut [&mut out_l[..], &mut out_r[..]],
            Some(&status_os),
        ),
        Ok(32)
    );
    assert_eq!(status_os.status_bits.load(Ordering::Relaxed), 0);
    os_route.reset_oversamplers();

    // Dual-mono 1->1 keeps L and R strictly independent.
    let mut m_l = Box::new(StaticModel::Linear(Box::new(make_linear(
        1,
        1,
        vec![2.0],
        vec![],
    ))));
    let mut m_r = Box::new(StaticModel::Linear(Box::new(make_linear(
        1,
        1,
        vec![3.0],
        vec![],
    ))));
    let mut dm_route = PlanarRoute::new(
        PlanarGeometry::new(1, 1).unwrap(),
        16,
        OversampleFactor::Off,
    )
    .expect("1->1 dm route");
    let zero_r = [0.0f32; 16];
    let mut dm_out_l = [0.0f32; 16];
    let mut dm_out_r = [0.0f32; 16];
    assert_eq!(
        dm_route.process_dual_mono(
            &mut m_l,
            Some(&mut m_r),
            &x0[..16],
            &zero_r[..16],
            &mut dm_out_l[..],
            &mut dm_out_r[..],
            false,
            None,
        ),
        Ok(16)
    );
    assert!(dm_out_l.iter().all(|v| (*v - 2.0).abs() < 1e-6));
    assert!(dm_out_r.iter().all(|v| v.abs() < 1e-6));
}

#[test]
fn capture_pipeline_routes_1to2_even_in_mono_and_2to2_stereo() {
    const N: usize = 64;
    const BUF: usize = 8192;

    // 1->2 model fed via process_mono = true must emit independent L and R outputs!
    for &(host_sr, nam_sr) in &[(48_000u32, 48_000u32), (44_100u32, 48_000u32)] {
        let m1x2 = StaticModel::Linear(Box::new(make_linear(1, 2, vec![0.5, -0.25], vec![])));
        let mut resamp = NamResampler::new_simple(host_sr, nam_sr).unwrap();
        let mut stream = StreamingResampleBuffer::new(host_sr, nam_sr, N).unwrap();
        let mut os_l = OversampleEngine::new(OversampleFactor::X2, BUF * 2).unwrap();
        let mut os_r = OversampleEngine::new(OversampleFactor::X2, BUF * 2).unwrap();
        let mut active_l = Some(Box::new(m1x2));
        let mut active_r = None;
        let gate = GateParams::default();
        let mut sil = DynamicHysteresis::new();
        let mut mono_h = DynamicHysteresis::new();
        let mut process_mono = true;
        let rt_status = RtStatusFlags::default();
        let mut adaptive = AdaptiveCompute::new(AdaptiveComputeMode::Off);

        let mut resamp_mid_l = vec![0.0f32; BUF];
        let mut resamp_mid_r = vec![0.0f32; BUF];
        let mut resamp_out_l = vec![0.0f32; BUF];
        let mut resamp_out_r = vec![0.0f32; BUF];
        let mut model_out_l = vec![0.0f32; BUF];
        let mut model_out_r = vec![0.0f32; BUF];
        let mut os_in_l = vec![0.0f32; BUF * 2];
        let mut os_in_r = vec![0.0f32; BUF * 2];
        let mut os_model_l = vec![0.0f32; BUF * 2];
        let mut os_model_r = vec![0.0f32; BUF * 2];
        let mut xfade_l = vec![0.0f32; BUF];
        let mut xfade_r = vec![0.0f32; BUF];

        let mut in_l = [0.4f32; N];
        let mut in_r = [0.0f32; N];

        let ctx = DspPipelineContext::from_parts(
            &mut resamp,
            &mut os_l,
            &mut os_r,
            &mut active_l,
            &mut active_r,
            1.0,
            1.0,
            &gate,
            &mut sil,
            &mut mono_h,
            0.0,
            0.0,
            &mut process_mono,
            &rt_status,
            &mut adaptive,
        );
        let bufs = StreamingDspBuffers::new(
            &mut resamp_out_l,
            &mut resamp_out_r,
            &mut os_in_l,
            &mut os_in_r,
            &mut model_out_l,
            &mut model_out_r,
        );
        let written = capture_dsp_pipeline_streaming(
            &mut in_l,
            &mut in_r,
            N,
            ctx,
            &mut stream,
            bufs,
            host_sr,
        );
        assert_eq!(written, N);
        assert_eq!(rt_status.status_bits.load(Ordering::Relaxed), 0);
        // After streaming + X2 settle, left > 0 and right < 0 (never mirrored!).
        let tail_l = resamp_out_l[N - 4..N].iter().sum::<f32>();
        let tail_r = resamp_out_r[N - 4..N].iter().sum::<f32>();
        assert!(
            tail_l > 0.1 && tail_r < -0.05,
            "expected opposite signs: L={tail_l}, R={tail_r}"
        );

        // Also verify non-streaming `capture_dsp_pipeline` at 48k bypass for 2->2 stereo!
        if host_sr == 48_000 {
            let m2x2 = StaticModel::Linear(Box::new(make_linear(2, 2, vec![1.0], vec![])));
            let mut active2_l = Some(Box::new(m2x2));
            let mut active2_r = None;
            let mut pm2 = false;
            let mut in2_l = [0.5f32; N];
            let mut in2_r = [-0.75f32; N];
            resamp.reset();
            let mut os2_l = OversampleEngine::new(OversampleFactor::Off, BUF).unwrap();
            let mut os2_r = OversampleEngine::new(OversampleFactor::Off, BUF).unwrap();
            let ctx2 = DspPipelineContext::from_parts(
                &mut resamp,
                &mut os2_l,
                &mut os2_r,
                &mut active2_l,
                &mut active2_r,
                1.0,
                1.0,
                &gate,
                &mut sil,
                &mut mono_h,
                0.0,
                0.0,
                &mut pm2,
                &rt_status,
                &mut adaptive,
            );
            let bufs2 = DspBuffers::from_parts(
                &mut resamp_mid_l,
                &mut resamp_mid_r,
                &mut resamp_out_l,
                &mut resamp_out_r,
                &mut model_out_l,
                &mut model_out_r,
                &mut os_in_l,
                &mut os_in_r,
                &mut os_model_l,
                &mut os_model_r,
                &mut xfade_l,
                &mut xfade_r,
            );
            let w2 = capture_dsp_pipeline(&mut in2_l, &mut in2_r, N, ctx2, bufs2, 48_000);
            assert_eq!(w2, N);
            assert!((resamp_out_l[N - 1] - 0.5).abs() < 1e-6);
            assert!((resamp_out_r[N - 1] + 0.75).abs() < 1e-6);
        }
    }
}
