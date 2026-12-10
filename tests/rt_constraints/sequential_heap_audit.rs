// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Fábio Henrique de Lima Silva (fhl.bsb@gmail.com) All rights reserved.

//  Integration Test for SequentialModel Heap-Audit Coverage (RT-Safety).
//
//  Mirrors C++ `test_sequential.cpp:191 test_sequential_process_is_realtime_
//  safe_after_warmup` (zero allocations after a warm process call) and
//  extends the invariant to the multichannel `process_raw` pointer-table hot
//  path (NC-2.2 geometries) and to the split chain-stabilization drain
//  (`prewarm_step`), which runs between audio callbacks on the RT thread.
//
//  Invariant: zero alloc/realloc/free on the chain hot path, observed with
//  `TrackingGuard` over the harness's counting global allocator. The smoke
//  test `audit_harness_counts_allocations` (harness root) certifies the
//  counting facility itself in every feature configuration.
//
//  Marked `#[ignore]` per the testing rules — runs exclusively in
//  `utils/tests-long.sh` phase 4 (`--release --features heap-audit -- --ignored`).

#[cfg(feature = "heap-audit")]
mod audit_tests {
    use neural_amp_modeler_rs::common::params::AdaptiveComputeMode;
    use neural_amp_modeler_rs::common::spsc::{RT_STATUS_HOST_CONTRACT_VIOLATION, RtStatusFlags};
    use neural_amp_modeler_rs::dsp::adaptive::AdaptiveCompute;
    use neural_amp_modeler_rs::dsp::cabsim::adapter::{CabSimAdapter, CabSimPair};
    use neural_amp_modeler_rs::dsp::cabsim::conv::ConvEngine;
    use neural_amp_modeler_rs::dsp::gate::{DynamicHysteresis, GateParams};
    use neural_amp_modeler_rs::dsp::oversample::OversampleFactor;
    use neural_amp_modeler_rs::dsp::pipeline::{
        MAX_PLANAR_CHANNELS, PlanarGeometry, PlanarRoute, StreamingDspBuffers,
        capture_dsp_pipeline_streaming,
    };
    use neural_amp_modeler_rs::dsp::resampling::StreamingResampleBuffer;
    use neural_amp_modeler_rs::loader::nam_json::{LinearImplementation, LinearTopology};
    use neural_amp_modeler_rs::models::linear::LinearModel;
    use neural_amp_modeler_rs::models::lstm::LstmModel1;
    use neural_amp_modeler_rs::models::sequential::SequentialModel;
    use neural_amp_modeler_rs::models::{NamModel, StaticModel};
    use std::sync::atomic::Ordering;

    use crate::common::alloc_audit::{
        TrackingGuard, get_alloc_count, get_dealloc_count, get_realloc_count,
    };
    use crate::common::validation::report_heap_alloc;

    // =========================================================================
    // Sequential Helper — synthetic Linear stages (public API surface)
    // =========================================================================

    /// Builds a static Linear stage with one FIR kernel per channel pair
    /// (`max(in, out)` kernels, identity semantics for `[1.0, 0.0]` taps),
    /// bias-free so the audit holds a strictly bounded arithmetic surface.
    fn linear_stage(in_ch: usize, out_ch: usize, kernel: &[f32]) -> StaticModel {
        let rf = kernel.len();
        let fan = in_ch.max(out_ch);
        let mut weights = Vec::with_capacity(fan * rf);
        for _ in 0..fan {
            weights.extend_from_slice(kernel);
        }
        let topo = LinearTopology {
            in_channels: in_ch,
            out_channels: out_ch,
            receptive_field: rf,
            has_bias: false,
            implementation: LinearImplementation::Direct,
        };
        StaticModel::Linear(Box::new(
            LinearModel::new_with_topology(topo, weights, Vec::new())
                .expect("Linear stage allocation"),
        ))
    }

    /// Zero-weight LSTM stage: carries a non-zero chain stabilization budget
    /// (24000 samples at the LSTM's internal 48 kHz) so the split-drain
    /// audit exercises the recurrent feed path, not merely a zero-budget
    /// fast-out.
    fn lstm_stage() -> StaticModel {
        StaticModel::Lstm1x3(Box::new(LstmModel1::<3, 4, 12>::new()))
    }

    /// Two-stage mono chain mirroring the C++ realtime-safety fixture weights
    /// (`{0.5}` → `{-2.0}`, `test_sequential.cpp:192`).
    fn two_stage_mono_chain() -> Box<SequentialModel> {
        let stages = vec![linear_stage(1, 1, &[0.5]), linear_stage(1, 1, &[-2.0])];
        Box::new(SequentialModel::new(stages, vec![None, None], Some(48000.0)).expect("chain"))
    }

    /// Asserts the full zero-heap invariant (alloc/realloc/free) and fails
    /// with a readable message pointing at the audited path.
    fn assert_zero_heap(allocs: usize, reallocs: usize, deallocs: usize, label: &str) {
        assert_eq!(
            allocs, 0,
            "Heap allocations detected on {label} hot-path! count={allocs}"
        );
        assert_eq!(
            reallocs, 0,
            "Heap reallocations detected on {label} hot-path! count={reallocs}"
        );
        assert_eq!(
            deallocs, 0,
            "Heap deallocations detected on {label} hot-path! count={deallocs}"
        );
    }

    /// Deterministic pseudo-audio block (stable across runs/platforms).
    fn test_input(num_samples: usize) -> Vec<f32> {
        (0..num_samples)
            .map(|i| (i as f32 * 0.017_3).sin() * 0.5)
            .collect()
    }

    // =========================================================================
    // Audit Tests
    // =========================================================================

    /// Mirrors test_sequential.cpp:191 `test_sequential_process_is_realtime_
    /// safe_after_warmup`: one warm call first (the C++ notes Linear lazily
    /// initializes an output buffer on its first process; the Rust chain has
    /// an analogous first-touch casing on the interior plane memory), then a
    /// sustained mixed-block audit window with the tracking guard active.
    #[test]
    #[ignore = "long: heap audit da cadeia sequencial"]
    fn test_sequential_process_heap_audit_after_warmup() {
        let mut chain = two_stage_mono_chain();
        chain.reset(48000, 64).expect("chain reset at 64 frames");

        let block_sizes = [1usize, 7, 32, 64];
        let inputs: Vec<Vec<f32>> = block_sizes.iter().map(|&bs| test_input(bs)).collect();
        let mut outputs: Vec<Vec<f32>> = block_sizes.iter().map(|&bs| vec![0.0f32; bs]).collect();

        // Warmup: boot the full chain path once per block size.
        for (bi, input) in inputs.iter().enumerate() {
            chain.process(input, &mut outputs[bi]);
        }
        for &o in outputs.iter().flatten() {
            assert!(o.is_finite(), "identity-weighted chain must stay finite");
        }

        // Audit — mixed-block scheduling (1..64 frames) on the hot path.
        let iters = if cfg!(debug_assertions) { 50 } else { 1000 };
        let (allocs, reallocs, deallocs) = {
            let _guard = TrackingGuard::new();
            for _ in 0..iters {
                for (bi, input) in inputs.iter().enumerate() {
                    chain.process(
                        std::hint::black_box(input),
                        std::hint::black_box(&mut outputs[bi]),
                    );
                }
            }
            (get_alloc_count(), get_realloc_count(), get_dealloc_count())
        };
        report_heap_alloc("sequential-mono-process", allocs);
        assert_zero_heap(allocs, reallocs, deallocs, "Sequential mono process");
    }

    /// Extends the invariant to the multichannel pointer-table path (C++ ping-
    /// pong over `_stage_buffer_ptrs`): an asymmetric `1 -> 2 -> 2 -> 1` chain
    /// (NC-2.2 geometries) driven through `process_raw` with stack channel
    /// arrays — the exact invocation form the RT host uses for multichannel
    /// chains — over boundary planes sized by each stage's output channels.
    #[test]
    #[ignore = "long: heap audit da cadeia sequencial"]
    fn test_sequential_process_raw_multichannel_heap_audit() {
        let stages = vec![
            linear_stage(1, 2, &[0.75, -0.125]),
            linear_stage(2, 2, &[1.0, 0.5]),
            linear_stage(2, 1, &[-2.0]),
        ];
        let mut chain =
            SequentialModel::new(stages, vec![None, None, None], Some(48000.0)).expect("chain");
        chain.reset(48000, 64).expect("chain reset at 64 frames");

        // The chain face is mono (stage 0 in = 1 channel, last stage out = 1
        // channel): the 2-channel interior hops happen inside the chain over
        // the prebuilt boundary plane pointer tables.
        let input_mono = test_input(64);
        let mut output = vec![0.0f32; 64];
        let in_arr: [*const f32; 1] = [input_mono.as_ptr()];
        let out_arr: [*mut f32; 1] = [output.as_mut_ptr()];

        // Warmup over preallocated pointer tables.
        // SAFETY: `in_arr`/`out_arr` provide the chain's `in_channels`/`out_
        // channels` (1/1) valid borrows of 64 elements each (prewarm-reset
        // contract of `process_raw`).
        unsafe { chain.process_raw(in_arr.as_ptr(), out_arr.as_ptr(), 64) };

        // Audit — the entire chain hot path: stage 0 reads the caller plane,
        // interior stages run over the prebuilt boundary pointer tables, the
        // last stage writes the caller output directly.
        let iters = if cfg!(debug_assertions) { 50 } else { 1000 };
        let (allocs, reallocs, deallocs) = {
            let _guard = TrackingGuard::new();
            for _ in 0..iters {
                // SAFETY: same pointer-table contract as the warm call.
                unsafe {
                    chain.process_raw(in_arr.as_ptr(), out_arr.as_ptr(), 64);
                }
            }
            (get_alloc_count(), get_realloc_count(), get_dealloc_count())
        };
        for &o in output.iter() {
            assert!(o.is_finite(), "multichannel chain must stay finite");
        }
        report_heap_alloc("sequential-multichannel-process-raw", allocs);
        assert_zero_heap(
            allocs,
            reallocs,
            deallocs,
            "Sequential multichannel process_raw",
        );
    }

    /// Audits the split chain-stabilization drain: `prewarm_reset` disarms
    /// every child and arms the saturating sum; `prewarm_step` executes the
    /// zero-feed chain pass between audio callbacks on the RT thread — it
    /// must drain strictly over preallocated planes with zero heap traffic.
    #[test]
    #[ignore = "long: heap audit da cadeia sequencial"]
    fn test_sequential_prewarm_step_split_heap_audit() {
        // LSTM child (24000-sample budget at 48 kHz) + FIR tail: the chain
        // budget is non-zero and the feed exercises the recurrent stage.
        let stages = vec![lstm_stage(), linear_stage(1, 1, &[0.5, -0.25])];
        let mut chain =
            SequentialModel::new(stages, vec![None, None], Some(48000.0)).expect("chain");
        assert_eq!(
            chain.prewarm_samples(),
            24002usize,
            "LSTM + Linear RF budget"
        );

        // Warmup (off-guard): arms the split flow and passes the first steps.
        chain.prewarm_reset();
        assert!(!chain.prewarm_complete(), "split stabilization armed");
        let mut drained = chain.prewarm_step(64);
        for _ in 0..371 {
            drained = std::hint::black_box(chain.prewarm_step(std::hint::black_box(64)));
        }
        assert!(drained < 24000, "drain must be mid-flight after warmup");

        // Audit — the remaining RT-side drain in irregular chunks.
        let chunk_cycle = [1usize, 33, 64, 4096, 2048, 777];
        let (allocs, reallocs, deallocs) = {
            let _guard = TrackingGuard::new();
            let mut chunk_index = 0usize;
            while !chain.prewarm_complete() {
                chain.prewarm_step(chunk_cycle[chunk_index % chunk_cycle.len()]);
                chunk_index += 1;
            }
            (get_alloc_count(), get_realloc_count(), get_dealloc_count())
        };
        assert!(chain.prewarm_complete(), "split drain must complete");
        report_heap_alloc("sequential-split-prewarm-drain", allocs);
        assert_zero_heap(allocs, reallocs, deallocs, "Sequential split prewarm drain");
    }

    #[test]
    #[ignore = "long: heap audit da cadeia sequencial"]
    fn test_planar_route_multichannel_and_os_heap_audit() {
        for &(in_ch, out_ch, os_factor) in &[
            (1usize, 2usize, OversampleFactor::Off),
            (1, 2, OversampleFactor::X2),
            (2, 2, OversampleFactor::X4),
            (4, 4, OversampleFactor::Off),
            (
                MAX_PLANAR_CHANNELS,
                MAX_PLANAR_CHANNELS,
                OversampleFactor::Off,
            ),
        ] {
            let max_frames = 64usize;
            let stage = linear_stage(in_ch, out_ch, &[0.5, -0.25]);
            let mut model = Box::new(StaticModel::Sequential(Box::new(
                SequentialModel::new(vec![stage], vec![None], Some(48_000.0)).expect("chain"),
            )));
            let mut route = PlanarRoute::new(
                PlanarGeometry::new(in_ch, out_ch).expect("valid geom"),
                max_frames,
                os_factor,
            )
            .expect("PlanarRoute::new");
            route.prepare_model(&mut model).expect("prepare_model");

            let inputs = vec![test_input(max_frames); in_ch];
            let mut outputs = vec![vec![0.0f32; max_frames]; out_ch];
            let mut ip_planes = inputs.clone();
            let status = RtStatusFlags::default();

            // Build slice-view tables off the RT audit window so test harness
            // Vec construction is not counted against `PlanarRoute`.
            let in_refs: Vec<&[f32]> = inputs.iter().map(|v| &v[..]).collect();
            let mut out_refs: Vec<&mut [f32]> = outputs.iter_mut().map(|v| &mut v[..]).collect();
            let mut ip_refs: Vec<&mut [f32]> = ip_planes.iter_mut().map(|v| &mut v[..]).collect();

            // Warmup out-of-place and in-place (when square).
            route
                .process_planar(&mut model, &in_refs, &mut out_refs, Some(&status))
                .expect("warmup process_planar");
            if in_ch == out_ch {
                route
                    .process_planar_in_place(&mut model, &mut ip_refs, Some(&status))
                    .expect("warmup in_place");
            }

            let iters = if cfg!(debug_assertions) { 40 } else { 400 };
            let (allocs, reallocs, deallocs) = {
                let _guard = TrackingGuard::new();
                for _ in 0..iters {
                    let _ = std::hint::black_box(route.process_planar(
                        &mut model,
                        &in_refs,
                        &mut out_refs,
                        Some(&status),
                    ));
                    if in_ch == out_ch {
                        let _ = std::hint::black_box(route.process_planar_in_place(
                            &mut model,
                            &mut ip_refs,
                            Some(&status),
                        ));
                    }
                }
                (get_alloc_count(), get_realloc_count(), get_dealloc_count())
            };
            assert_eq!(status.status_bits.load(Ordering::Relaxed), 0);
            let tag = format!("planar-{in_ch}x{out_ch}-{os_factor:?}");
            report_heap_alloc(&tag, allocs);
            assert_zero_heap(allocs, reallocs, deallocs, &tag);
        }
    }

    #[test]
    #[ignore = "long: heap audit da cadeia sequencial"]
    fn test_capture_pipeline_streaming_1to2_heap_audit() {
        const N: usize = 64;
        const BUF: usize = 8192;
        let stage = linear_stage(1, 2, &[0.75, -0.25]);
        let mut model = Box::new(StaticModel::Sequential(Box::new(
            SequentialModel::new(vec![stage], vec![None], Some(48_000.0)).expect("chain"),
        )));
        model.reset(48_000, BUF * 2).expect("reset");

        let mut resampler =
            neural_amp_modeler_rs::dsp::resampler::NamResampler::new_simple(44_100, 48_000)
                .expect("resampler");
        let mut stream = StreamingResampleBuffer::new(44_100, 48_000, N).expect("stream");
        let mut os_l = neural_amp_modeler_rs::dsp::oversample::OversampleEngine::new(
            OversampleFactor::X2,
            BUF * 2,
        )
        .unwrap();
        let mut os_r = neural_amp_modeler_rs::dsp::oversample::OversampleEngine::new(
            OversampleFactor::X2,
            BUF * 2,
        )
        .unwrap();
        let mut active_l = Some(model);
        let mut active_r = None;
        let gate_params = GateParams::default();
        let mut sil = DynamicHysteresis::new();
        let mut mono_h = DynamicHysteresis::new();
        let mut process_mono = true;
        let rt_status = RtStatusFlags::default();
        let mut adaptive = AdaptiveCompute::new(AdaptiveComputeMode::Off);
        let mut ir = vec![0.0f32; 64];
        ir[0] = 0.5;
        ir[1] = 0.25;
        let conv_l = Box::new(
            CabSimAdapter::new(Box::new(ConvEngine::new(&ir, 64).expect("eng l"))).expect("conv l"),
        );
        let conv_r = Box::new(
            CabSimAdapter::new(Box::new(ConvEngine::new(&ir, 64).expect("eng r"))).expect("conv r"),
        );
        let mut conv_pair = CabSimPair {
            l: conv_l,
            r: conv_r,
            sample_rate: 44_100,
            ir_is_mono: true,
        };

        let mut resamp_out_l = vec![0.0f32; BUF];
        let mut resamp_out_r = vec![0.0f32; BUF];
        let mut os_in_l = vec![0.0f32; BUF * 2];
        let mut os_in_r = vec![0.0f32; BUF * 2];
        let mut os_model_l = vec![0.0f32; BUF * 2];
        let mut os_model_r = vec![0.0f32; BUF * 2];
        let mut in_l = test_input(N);
        let mut in_r = vec![0.0f32; N];

        // Warmup with open gate
        for _ in 0..8 {
            in_l.copy_from_slice(&test_input(N));
            let ctx = neural_amp_modeler_rs::dsp::pipeline::DspPipelineContext::from_parts(
                &mut resampler,
                &mut os_l,
                &mut os_r,
                &mut active_l,
                &mut active_r,
                1.0,
                1.0,
                &gate_params,
                &mut sil,
                &mut mono_h,
                0.0,
                0.0,
                &mut process_mono,
                &rt_status,
                &mut adaptive,
            )
            .with_conv_pair(&mut conv_pair);
            let bufs = StreamingDspBuffers::new(
                &mut resamp_out_l,
                &mut resamp_out_r,
                &mut os_in_l,
                &mut os_in_r,
                &mut os_model_l,
                &mut os_model_r,
            );
            capture_dsp_pipeline_streaming(&mut in_l, &mut in_r, N, ctx, &mut stream, bufs, 44_100);
        }

        let iters = if cfg!(debug_assertions) { 50 } else { 500 };
        let (allocs, reallocs, deallocs) = {
            let _guard = TrackingGuard::new();
            for _ in 0..iters {
                in_l.fill(0.25);
                let ctx = neural_amp_modeler_rs::dsp::pipeline::DspPipelineContext::from_parts(
                    &mut resampler,
                    &mut os_l,
                    &mut os_r,
                    &mut active_l,
                    &mut active_r,
                    1.0,
                    1.0,
                    &gate_params,
                    &mut sil,
                    &mut mono_h,
                    0.0,
                    0.0,
                    &mut process_mono,
                    &rt_status,
                    &mut adaptive,
                )
                .with_conv_pair(&mut conv_pair);
                let bufs = StreamingDspBuffers::new(
                    &mut resamp_out_l,
                    &mut resamp_out_r,
                    &mut os_in_l,
                    &mut os_in_r,
                    &mut os_model_l,
                    &mut os_model_r,
                );
                capture_dsp_pipeline_streaming(
                    &mut in_l,
                    &mut in_r,
                    N,
                    ctx,
                    &mut stream,
                    bufs,
                    44_100,
                );
            }
            (get_alloc_count(), get_realloc_count(), get_dealloc_count())
        };
        assert_eq!(
            rt_status.status_bits.load(Ordering::Relaxed) & RT_STATUS_HOST_CONTRACT_VIOLATION,
            0
        );
        report_heap_alloc("capture-streaming-1to2-x2", allocs);
        assert_zero_heap(
            allocs,
            reallocs,
            deallocs,
            "capture_dsp_pipeline_streaming 1->2 X2",
        );
    }
}
