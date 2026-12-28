// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Fábio Henrique de Lima Silva (fhl.bsb@gmail.com) All rights reserved.

//  Pipeline Integration Soak Test (Numerical, Telemetry, and RSS Stability).
//
//  Evaluates the full DSP pipeline context (Capture -> DSP -> Bridge -> Playback)
//  under prolonged load of 10M frames with alternating white noise and silence.
//
//  Run manually via: `cargo test --release --features testing,pinned --test soak_pinned pipeline_soak:: -- --ignored --nocapture`

mod tests {
    use std::fs;
    use std::sync::atomic::Ordering;
    use std::time::Instant;

    use crate::common::alloc_audit::{
        TrackingGuard, get_alloc_count, get_dealloc_count, get_realloc_count,
    };

    use neural_amp_modeler_rs::common::params::AdaptiveComputeMode;
    use neural_amp_modeler_rs::common::spsc::RtStatusFlags;
    use neural_amp_modeler_rs::dsp::adaptive::AdaptiveCompute;
    use neural_amp_modeler_rs::dsp::gate::{DynamicHysteresis, GateParams};
    use neural_amp_modeler_rs::dsp::oversample::{OversampleEngine, OversampleFactor};
    use neural_amp_modeler_rs::dsp::pipeline::{
        DspBridge, DspBridgeReader, DspBridgeWriter, DspBuffers, DspPipelineContext,
        MAX_RESAMP_BUF, capture_dsp_pipeline,
    };
    use neural_amp_modeler_rs::dsp::resampler::NamResampler;
    use neural_amp_modeler_rs::loader::dispatcher::build_model;
    use neural_amp_modeler_rs::loader::nam_json::parse_nam_json;
    use neural_amp_modeler_rs::models::NamModel;

    use crate::common::model_path;

    /// Simple deterministic LCG PRNG for reproducible white noise.
    struct SimplePcg {
        state: u64,
    }

    impl SimplePcg {
        fn new(seed: u64) -> Self {
            Self { state: seed }
        }

        fn next_f32(&mut self) -> f32 {
            let old_state = self.state;
            self.state = old_state.wrapping_mul(6364136223846793005).wrapping_add(1);
            let xorshifted = (((old_state >> 18) ^ old_state) >> 27) as u32;
            let rot = (old_state >> 59) as u32;
            let res = (xorshifted >> rot) | (xorshifted << ((!rot).wrapping_add(1) & 31));
            (res as f32 / u32::MAX as f32) * 2.0 - 1.0
        }
    }

    fn run_pipeline_soak_core(
        model_file: &str,
        total_frames: usize,
        budget_mult: f64,
        label: &str,
    ) {
        let path = model_path(model_file);
        if !path.exists() {
            neural_amp_modeler_rs::testing::report_skip(
                &format!("pipeline_soak::{label}"),
                &format!("fixture_not_found:{model_file}"),
            );
            return;
        }

        println!("--- {} Pipeline Soak ({} frames) ---", label, total_frames);

        let json_data = fs::read_to_string(&path).expect("Failed to read model file");
        let model_data = parse_nam_json(&json_data).expect("Failed to parse JSON");
        let mut model_l = build_model(&model_data).expect("Failed to build model (L)");
        let mut model_r = build_model(&model_data).expect("Failed to build model (R)");

        model_l.prewarm(2048);
        model_r.prewarm(2048);

        let input_sr = 96000;
        let output_sr = 48000;
        let block_size = 64;

        let mut resampler =
            NamResampler::new(input_sr, output_sr).expect("Failed to create NamResampler");
        let mut os_engine_l = OversampleEngine::new(OversampleFactor::Off, MAX_RESAMP_BUF).unwrap();
        let mut os_engine_r = OversampleEngine::new(OversampleFactor::Off, MAX_RESAMP_BUF).unwrap();

        let rt_status = RtStatusFlags::default();

        let mut bridge = DspBridge::new_boxed();

        let mut resamp_mid_l = vec![0.0; MAX_RESAMP_BUF];
        let mut resamp_mid_r = vec![0.0; MAX_RESAMP_BUF];
        let mut resamp_out_l = vec![0.0; MAX_RESAMP_BUF];
        let mut resamp_out_r = vec![0.0; MAX_RESAMP_BUF];
        let mut model_out_l = vec![0.0; MAX_RESAMP_BUF];
        let mut model_out_r = vec![0.0; MAX_RESAMP_BUF];
        let mut os_buf: [f32; MAX_RESAMP_BUF * 6] = [0.0f32; MAX_RESAMP_BUF * 6];

        let gate_params = GateParams::default();
        let mut silence_hysteresis = DynamicHysteresis::new();
        let mut mono_hysteresis = DynamicHysteresis::new();
        let mut process_mono = false;

        let mut opt_model_l = Some(model_l);
        let mut opt_model_r = Some(model_r);

        let mut samples_l = vec![0.0f32; block_size];
        let mut samples_r = vec![0.0f32; block_size];

        let mut pcg = SimplePcg::new(42);

        let mut processed_frames = 0;

        let mut adaptive = AdaptiveCompute::new(AdaptiveComputeMode::Off);
        for _ in 0..1000 {
            for j in 0..block_size {
                samples_l[j] = pcg.next_f32();
                samples_r[j] = pcg.next_f32();
            }

            let ctx = DspPipelineContext {
                channel_mode: neural_amp_modeler_rs::loader::ChannelMode::DualMono,
                resampler: &mut resampler,
                os_l: &mut os_engine_l,
                os_r: &mut os_engine_r,
                active_model_l: &mut opt_model_l,
                active_model_r: &mut opt_model_r,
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
                bridge_writer: unsafe { Some(DspBridgeWriter::new(&raw mut *bridge)) },
                conv: None,
                conv_pair: None,
                sri_l: None,
                sri_r: None,
            };

            let (os_in_l_slice, rest) = os_buf.split_at_mut(MAX_RESAMP_BUF);
            let (os_in_r_slice, rest) = rest.split_at_mut(MAX_RESAMP_BUF);
            let (os_model_l_slice, rest) = rest.split_at_mut(MAX_RESAMP_BUF);
            let (os_model_r_slice, rest) = rest.split_at_mut(MAX_RESAMP_BUF);
            let (crossfade_scratch_l, crossfade_scratch_r) = rest.split_at_mut(MAX_RESAMP_BUF);

            let bufs = DspBuffers {
                resamp_mid_l: &mut resamp_mid_l,
                resamp_mid_r: &mut resamp_mid_r,
                resamp_out_l: &mut resamp_out_l,
                resamp_out_r: &mut resamp_out_r,
                model_out_l: &mut model_out_l,
                model_out_r: &mut model_out_r,
                os_in_l: os_in_l_slice,
                os_in_r: os_in_r_slice,
                os_model_l: os_model_l_slice,
                os_model_r: os_model_r_slice,
                crossfade_scratch_l,
                crossfade_scratch_r,
            };
            capture_dsp_pipeline(
                &mut samples_l,
                &mut samples_r,
                block_size,
                ctx,
                bufs,
                output_sr,
            );
        }

        let threshold_open_sq = (10.0f32.powf(-60.0 / 20.0)).powi(2);
        let threshold_close_sq = (10.0f32.powf(-80.0 / 20.0)).powi(2);

        let audio_duration_s = total_frames as f64 / input_sr as f64;
        let start_time = Instant::now();

        let mut generation_counter: u64 = bridge.generation.load(Ordering::Relaxed);

        // Thread-local allocation guard isolates this soak loop from sibling
        // `concurrency_stress` tests that intentionally leak in other threads.
        let (allocs, deallocs, reallocs) = {
            let _alloc_guard = TrackingGuard::new();

            while processed_frames < total_frames {
                let is_noise = (processed_frames / 50_000) % 2 == 0;

                if is_noise {
                    for j in 0..block_size {
                        samples_l[j] = pcg.next_f32();
                        samples_r[j] = pcg.next_f32();
                    }
                } else {
                    for j in 0..block_size {
                        samples_l[j] = 0.0;
                        samples_r[j] = 0.0;
                    }
                }

                let start_cycle = Instant::now();

                let ctx = DspPipelineContext {
                    channel_mode: neural_amp_modeler_rs::loader::ChannelMode::DualMono,
                    resampler: &mut resampler,
                    os_l: &mut os_engine_l,
                    os_r: &mut os_engine_r,
                    active_model_l: &mut opt_model_l,
                    active_model_r: &mut opt_model_r,
                    input_gain_mult: 1.0,
                    output_gain_mult: 1.0,
                    gate_params: &gate_params,
                    silence_hysteresis: &mut silence_hysteresis,
                    mono_hysteresis: &mut mono_hysteresis,
                    threshold_open_sq,
                    threshold_close_sq,
                    process_mono: &mut process_mono,
                    rt_status: &rt_status,
                    adaptive: &mut adaptive,
                    bridge_writer: unsafe { Some(DspBridgeWriter::new(&raw mut *bridge)) },
                    conv: None,
                    conv_pair: None,
                    sri_l: None,
                    sri_r: None,
                };

                let (os_in_l_slice, rest) = os_buf.split_at_mut(MAX_RESAMP_BUF);
                let (os_in_r_slice, rest) = rest.split_at_mut(MAX_RESAMP_BUF);
                let (os_model_l_slice, rest) = rest.split_at_mut(MAX_RESAMP_BUF);
                let (os_model_r_slice, rest) = rest.split_at_mut(MAX_RESAMP_BUF);
                let (crossfade_scratch_l, crossfade_scratch_r) = rest.split_at_mut(MAX_RESAMP_BUF);

                let bufs = DspBuffers {
                    resamp_mid_l: &mut resamp_mid_l,
                    resamp_mid_r: &mut resamp_mid_r,
                    resamp_out_l: &mut resamp_out_l,
                    resamp_out_r: &mut resamp_out_r,
                    model_out_l: &mut model_out_l,
                    model_out_r: &mut model_out_r,
                    os_in_l: os_in_l_slice,
                    os_in_r: os_in_r_slice,
                    os_model_l: os_model_l_slice,
                    os_model_r: os_model_r_slice,
                    crossfade_scratch_l,
                    crossfade_scratch_r,
                };

                capture_dsp_pipeline(
                    &mut samples_l,
                    &mut samples_r,
                    block_size,
                    ctx,
                    bufs,
                    output_sr,
                );

                let elapsed_cycle_ns = start_cycle.elapsed().as_nanos() as u64;
                rt_status.latency_hist.record(elapsed_cycle_ns);

                for &s in &resamp_out_l[..block_size / 2] {
                    assert!(s.is_finite(), "NaN/Inf detected in resamp_out_l!");
                }
                for &s in &resamp_out_r[..block_size / 2] {
                    assert!(s.is_finite(), "NaN/Inf detected in resamp_out_r!");
                }

                let new_generation = bridge.generation.load(Ordering::Relaxed);
                assert!(
                    new_generation >= generation_counter,
                    "DspBridge generation count decreased! ({} < {})",
                    new_generation,
                    generation_counter
                );
                generation_counter = new_generation;

                processed_frames += block_size;
            }

            (get_alloc_count(), get_dealloc_count(), get_realloc_count())
        };

        let elapsed = start_time.elapsed().as_secs_f64();
        println!(
            "Elapsed time: {:.3}s for {:.3}s of audio",
            elapsed, audio_duration_s
        );

        assert!(
            elapsed < budget_mult * audio_duration_s,
            "Real-time processing took too long: {:.3}s (allowed: {:.3}s)",
            elapsed,
            budget_mult * audio_duration_s
        );

        assert_eq!(
            (allocs, deallocs, reallocs),
            (0, 0, 0),
            "Heap activity detected in soak loop: allocs={allocs}, deallocs={deallocs}, reallocs={reallocs}"
        );

        let count = rt_status.latency_hist.total_count();
        assert!(count > 0, "Telemetry latency_hist was never populated!");
        println!("Telemetry total count: {}", count);
        println!(
            "Telemetry max latency: {} ns",
            rt_status.latency_hist.get_max()
        );
        println!(
            "Telemetry P50 latency: {} ns",
            rt_status.latency_hist.get_percentile(0.50)
        );
        println!(
            "Telemetry P99 latency: {} ns",
            rt_status.latency_hist.get_percentile(0.99)
        );
    }

    /// Integration Soak Test for the integrated DSP pipeline (A1 Nano).
    #[test]
    #[ignore = "long: soak / pipeline stress"]
    fn test_pipeline_soak_integrated() {
        run_pipeline_soak_core("BossWN-nano.nam", 10_000_000, 2.5, "A1-Nano");
    }

    /// Integration Soak Test for A2-Full (CH=8) through the full DSP pipeline.
    #[test]
    #[ignore = "long: soak / pipeline stress"]
    fn test_pipeline_soak_a2_full() {
        run_pipeline_soak_core("wavenet_a2_full.nam", 2_000_000, 10.0, "A2-Full");
    }

    /// Integration Soak Test for A2-Lite (CH=3) through the full DSP pipeline.
    #[test]
    #[ignore = "long: soak / pipeline stress"]
    fn test_pipeline_soak_a2_lite() {
        run_pipeline_soak_core("wavenet_a2_lite.nam", 5_000_000, 5.0, "A2-Lite");
    }

    /// DspBridge skip-on-overflow stress test: Writer at 3× Reader rate.
    ///
    /// Verifies that when the writer is significantly faster than the reader,
    /// the skip-on-overflow mitigation kicks in, preventing buffer overwrite
    /// and producing measurable dropped frames.
    ///
    /// Concurrency coverage is provided by this deterministic stress test and
    /// the existing Loom model-checking phase, both on the stable toolchain.
    #[test]
    #[ignore = "long: soak / concurrency stress"]
    fn test_dsp_bridge_skip_on_overflow() {
        use std::sync::Barrier;
        use std::sync::atomic::Ordering;
        use std::thread;
        use std::time::Duration;

        struct BridgeDropGuard(*mut DspBridge);
        impl Drop for BridgeDropGuard {
            fn drop(&mut self) {
                // SAFETY: `self.0` was allocated via `Box::into_raw(DspBridge::new_boxed())` and
                // outlives `writer`/`reader` (which drop either before unwind or inside `thread::scope`).
                unsafe { drop(Box::from_raw(self.0)) };
            }
        }
        let _bridge_guard = BridgeDropGuard(Box::into_raw(DspBridge::new_boxed()));
        let bridge_ptr = _bridge_guard.0;

        // SAFETY: `_bridge_guard` outlives `writer` and `reader`, which drop in
        // reverse declaration order on early unwind or inside `thread::scope`.
        let writer = unsafe { DspBridgeWriter::new(bridge_ptr) };
        let reader = unsafe { DspBridgeReader::new(bridge_ptr) };

        let barrier = Barrier::new(2);
        let stop = std::sync::atomic::AtomicBool::new(false);
        let barrier_ref = &barrier;
        let stop_ref = &stop;

        thread::scope(|scope| {
            scope.spawn(move || {
                let writer = writer;
                let mut counter: u64 = 0;
                barrier_ref.wait();
                while !stop_ref.load(Ordering::Relaxed) {
                    let mut buf_l = [0.0f32; 64];
                    let mut buf_r = [0.0f32; 64];
                    let base = counter.wrapping_mul(64);
                    for i in 0..64 {
                        buf_l[i] = base.wrapping_add(i as u64) as f32;
                        buf_r[i] = base.wrapping_add(i as u64) as f32;
                    }
                    writer.write_block(&buf_l, &buf_r, 64, false);
                    counter = counter.wrapping_add(1);
                }
            });

            scope.spawn(move || {
                let reader = reader;
                let mut last_gen: u64 = 0;
                let mut seen_gens: u64 = 0;
                barrier_ref.wait();
                while !stop_ref.load(Ordering::Relaxed) {
                    let res = reader.read_block(&mut last_gen, |l, r| {
                        for &s in l {
                            assert!(s.is_finite(), "NaN/Inf in reader buf_l");
                        }
                        for &s in r {
                            assert!(s.is_finite(), "NaN/Inf in reader buf_r");
                        }
                        l.len()
                    });
                    if res.is_some() {
                        seen_gens = seen_gens.wrapping_add(1);
                    }
                    thread::sleep(Duration::from_micros(500));
                }
                let _ = seen_gens;
            });

            thread::sleep(Duration::from_secs(2));
            stop_ref.store(true, Ordering::Relaxed);
        });

        // SAFETY: `thread::scope` joined both worker threads, `_bridge_guard` is still alive, and no `&mut` exists.
        let bridge = unsafe { &*bridge_ptr };
        let dropped = bridge.drain_dropped_frames();
        println!(
            "DspBridge skip-on-overflow: dropped_frames={}, generation={}",
            dropped,
            bridge.generation.load(Ordering::Relaxed)
        );
        assert!(
            dropped > 0,
            "Expected dropped frames with fast writer / slow reader, got 0"
        );
    }
}
