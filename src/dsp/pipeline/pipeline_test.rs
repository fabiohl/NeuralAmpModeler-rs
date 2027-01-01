// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Fábio Henrique de Lima Silva (fhl.bsb@gmail.com) All rights reserved.

#[cfg(test)]
mod tests {
    use super::super::*;
    use crate::common::params::AdaptiveComputeMode;
    use crate::common::spsc::RtStatusFlags;
    use crate::dsp::adaptive::AdaptiveCompute;
    use crate::dsp::gate::{DynamicHysteresis, GateParams};
    use crate::dsp::oversample::{OversampleEngine, OversampleFactor};
    use crate::dsp::resampler::NamResampler;
    use crate::testing::pipeline_test_util::infra::{TrackingGuard, get_alloc_count};

    use std::sync::atomic::Ordering;

    /// Helper function that simulates a lab for testing the audio engine (pipeline).
    /// It sets up everything needed to check if sound enters and exits correctly.
    pub(super) fn run_pipeline_test(
        host_rate: u32,
        nam_rate: u32,
        input_l: &[f32],
        input_r: &[f32],
        force_hold_zero: bool,
    ) -> (Vec<f32>, Vec<f32>) {
        let n = input_l.len();
        let rt_status = RtStatusFlags::default();
        run_pipeline_test_with_status(
            host_rate,
            nam_rate,
            input_l,
            input_r,
            n,
            force_hold_zero,
            &rt_status,
        )
    }

    /// Same as [`run_pipeline_test`], but with an explicit `n_samples` and a
    /// caller-provided [`RtStatusFlags`] handle — used by the host-contract
    /// fault-injection tests (F-12).
    pub(super) fn run_pipeline_test_with_status(
        host_rate: u32,
        nam_rate: u32,
        input_l: &[f32],
        input_r: &[f32],
        n_samples: usize,
        force_hold_zero: bool,
        rt_status: &RtStatusFlags,
    ) -> (Vec<f32>, Vec<f32>) {
        let n = n_samples;
        let mut resampler = NamResampler::new(host_rate, nam_rate).unwrap();

        let mut bridge = DspBridge::new_boxed();

        let mut resamp_mid_l = vec![0.0; MAX_RESAMP_BUF];
        let mut resamp_mid_r = vec![0.0; MAX_RESAMP_BUF];
        let mut resamp_out_l = vec![0.0; MAX_RESAMP_BUF];
        let mut resamp_out_r = [0.0; MAX_RESAMP_BUF];
        let mut model_out_l = [0.0; MAX_RESAMP_BUF];
        let mut model_out_r = [0.0; MAX_RESAMP_BUF];

        let mut gate_params = GateParams::default();
        if force_hold_zero {
            gate_params.hold_frames = 0;
            gate_params.mono_epsilon = 1.0;
        }
        let mut silence_hysteresis = DynamicHysteresis::new();
        let mut mono_hysteresis = DynamicHysteresis::new();
        let mut process_mono = false;

        let mut samples_l = input_l.to_vec();
        let mut samples_r = input_r.to_vec();

        let mut adaptive = AdaptiveCompute::new(AdaptiveComputeMode::Off);

        let mut os_engine_l = OversampleEngine::new(OversampleFactor::Off, MAX_RESAMP_BUF).unwrap();
        let mut os_engine_r = OversampleEngine::new(OversampleFactor::Off, MAX_RESAMP_BUF).unwrap();

        let ctx = DspPipelineContext {
            channel_mode: crate::loader::ChannelMode::DualMono,
            resampler: &mut resampler,
            os_l: &mut os_engine_l,
            os_r: &mut os_engine_r,
            active_model_l: &mut None,
            active_model_r: &mut None,
            input_gain_mult: 1.0,
            output_gain_mult: 1.0,
            gate_params: &gate_params,
            silence_hysteresis: &mut silence_hysteresis,
            mono_hysteresis: &mut mono_hysteresis,
            threshold_open_sq: 0.0,
            threshold_close_sq: 0.0,
            process_mono: &mut process_mono,
            rt_status,
            adaptive: &mut adaptive,
            // SAFETY: `bridge` is a heap-allocated `Box` kept alive for the whole test
            // function, outliving `ctx` and the `capture_dsp_pipeline` call, so the raw
            // pointer passed to `DspBridgeWriter::new` stays valid and non-null.
            bridge_writer: unsafe { Some(DspBridgeWriter::new(&raw mut *bridge)) },
            conv: None,
            conv_pair: None,
            sri_l: None,
            sri_r: None,
        };

        let mut os_buf: [f32; MAX_RESAMP_BUF * 6] = [0.0f32; MAX_RESAMP_BUF * 6];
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

        let _guard = TrackingGuard::new();
        let n_processed = capture_dsp_pipeline(&mut samples_l, &mut samples_r, n, ctx, bufs, 48000);
        let allocs = get_alloc_count();
        drop(_guard);

        assert_eq!(
            allocs, 0,
            "Allocation detected on hot-path! The system cannot allocate memory while processing audio."
        );

        let read_idx = bridge.active_read_idx.load(Ordering::Acquire);
        // SAFETY: single-threaded read after the pipeline stopped writing; the
        // front buffer is read race-free through `UnsafeCell::get`.
        let out_buf = unsafe { &*bridge.buffers[read_idx].get() };
        let n_out = out_buf.n_samples as usize;

        assert_eq!(
            n_processed, n_out,
            "capture_dsp_pipeline return value n_processed must equal bridge n_out"
        );

        (
            out_buf.buf_l[..n_out].to_vec(),
            out_buf.buf_r[..n_out].to_vec(),
        )
    }

    /// Host contract guard (F-12): a host passing `n_samples` beyond the slice lengths must
    /// be clamped defensively — no slice OOB panic on the pipeline entry — and
    /// the `RT_STATUS_HOST_CONTRACT_VIOLATION` flag must be raised.
    #[test]
    fn divergent_n_samples_clamps_and_raises_flag() {
        use crate::common::spsc::RT_STATUS_HOST_CONTRACT_VIOLATION;

        let input_l = vec![0.01f32; 64];
        let input_r = vec![0.01f32; 64];
        let rt_status = RtStatusFlags::default();

        let (out_l, out_r) = run_pipeline_test_with_status(
            48000, 48000, &input_l, &input_r, 128, // 2× the slice length
            false, &rt_status,
        );

        assert!(
            rt_status.check_flag(RT_STATUS_HOST_CONTRACT_VIOLATION),
            "divergent n_samples must raise HOST_CONTRACT_VIOLATION"
        );
        assert_eq!(out_l.len(), 64, "pipeline clamps to the slice length");
        assert_eq!(out_r.len(), 64, "pipeline clamps to the slice length");
    }

    /// Host contract guard (F-12): `n_samples` beyond `MAX_RESAMP_BUF` (with longer slices)
    /// must be clamped and raise `RT_STATUS_HOST_CONTRACT_VIOLATION`.
    #[test]
    fn over_max_resamp_buf_clamps_and_raises_flag() {
        use crate::common::spsc::RT_STATUS_HOST_CONTRACT_VIOLATION;

        let input_l = vec![0.01f32; MAX_RESAMP_BUF + 512];
        let input_r = vec![0.01f32; MAX_RESAMP_BUF + 512];
        let rt_status = RtStatusFlags::default();

        let (out_l, _out_r) = run_pipeline_test_with_status(
            48000,
            48000,
            &input_l,
            &input_r,
            MAX_RESAMP_BUF + 512,
            false,
            &rt_status,
        );

        assert!(
            rt_status.check_flag(RT_STATUS_HOST_CONTRACT_VIOLATION),
            "n_samples > MAX_RESAMP_BUF must raise HOST_CONTRACT_VIOLATION"
        );
        assert!(
            out_l.len() <= MAX_RESAMP_BUF,
            "pipeline clamps to MAX_RESAMP_BUF, got {}",
            out_l.len()
        );
    }

    /// Host contract guard (F-12): compliant `n_samples` must not raise the flag.
    #[test]
    fn contract_compliant_n_samples_does_not_raise_flag() {
        use crate::common::spsc::RT_STATUS_HOST_CONTRACT_VIOLATION;

        let input_l = vec![0.01f32; 256];
        let input_r = vec![0.01f32; 256];
        let rt_status = RtStatusFlags::default();

        let (_out_l, _out_r) =
            run_pipeline_test_with_status(48000, 48000, &input_l, &input_r, 256, false, &rt_status);

        assert!(!rt_status.check_flag(RT_STATUS_HOST_CONTRACT_VIOLATION));
    }

    /// Buffer capacity guard (R-16): a host or consumer passing insufficient slice capacity
    /// in `DspBuffers` (e.g. 64 input samples with a 1-sample output buffer) must not panic or
    /// segfault, must return 0, must safely zero the buffer up to safe capacity, and must raise
    /// `RT_STATUS_HOST_CONTRACT_VIOLATION`.
    #[test]
    fn short_dsp_buffers_resamp_out_returns_zero_and_raises_flag() {
        use crate::common::spsc::RT_STATUS_HOST_CONTRACT_VIOLATION;

        let mut resampler = NamResampler::new(48000, 48000).unwrap();
        let mut bridge = DspBridge::new_boxed();
        let rt_status = RtStatusFlags::default();

        let mut resamp_mid_l = vec![0.0; MAX_RESAMP_BUF];
        let mut resamp_mid_r = vec![0.0; MAX_RESAMP_BUF];
        let mut short_resamp_out_l = vec![1.234f32; 1]; // 1-element slice as in finding R-16
        let mut resamp_out_r = vec![0.0; MAX_RESAMP_BUF];
        let mut model_out_l = [0.0; MAX_RESAMP_BUF];
        let mut model_out_r = [0.0; MAX_RESAMP_BUF];

        let gate_params = GateParams::default();
        let mut silence_hysteresis = DynamicHysteresis::new();
        let mut mono_hysteresis = DynamicHysteresis::new();
        let mut process_mono = false;

        let mut samples_l = vec![0.05f32; 64];
        let mut samples_r = vec![0.05f32; 64];
        let mut adaptive = AdaptiveCompute::new(AdaptiveComputeMode::Off);

        let mut os_engine_l = OversampleEngine::new(OversampleFactor::Off, MAX_RESAMP_BUF).unwrap();
        let mut os_engine_r = OversampleEngine::new(OversampleFactor::Off, MAX_RESAMP_BUF).unwrap();

        let ctx = DspPipelineContext {
            channel_mode: crate::loader::ChannelMode::DualMono,
            resampler: &mut resampler,
            os_l: &mut os_engine_l,
            os_r: &mut os_engine_r,
            active_model_l: &mut None,
            active_model_r: &mut None,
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
            // SAFETY: `bridge` is kept alive for the duration of this test and the raw pointer
            // to the boxed bridge is valid and non-null.
            bridge_writer: unsafe { Some(DspBridgeWriter::new(&raw mut *bridge)) },
            conv: None,
            conv_pair: None,
            sri_l: None,
            sri_r: None,
        };

        let mut os_buf: [f32; MAX_RESAMP_BUF * 6] = [0.0f32; MAX_RESAMP_BUF * 6];
        let (os_in_l_slice, rest) = os_buf.split_at_mut(MAX_RESAMP_BUF);
        let (os_in_r_slice, rest) = rest.split_at_mut(MAX_RESAMP_BUF);
        let (os_model_l_slice, rest) = rest.split_at_mut(MAX_RESAMP_BUF);
        let (os_model_r_slice, rest) = rest.split_at_mut(MAX_RESAMP_BUF);
        let (crossfade_scratch_l, crossfade_scratch_r) = rest.split_at_mut(MAX_RESAMP_BUF);

        let bufs = DspBuffers {
            resamp_mid_l: &mut resamp_mid_l,
            resamp_mid_r: &mut resamp_mid_r,
            resamp_out_l: &mut short_resamp_out_l,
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

        let n_processed =
            capture_dsp_pipeline(&mut samples_l, &mut samples_r, 64, ctx, bufs, 48000);

        assert_eq!(n_processed, 0, "insufficient output slice must return 0");
        assert!(
            rt_status.check_flag(RT_STATUS_HOST_CONTRACT_VIOLATION),
            "insufficient output slice must raise HOST_CONTRACT_VIOLATION"
        );
        assert_eq!(
            short_resamp_out_l[0], 0.0,
            "safe portion of output must be zeroed"
        );
    }

    /// Buffer capacity guard in `run_inference` (R-16): insufficient `model_out_l` must return 0
    /// and raise `RT_STATUS_HOST_CONTRACT_VIOLATION` without panic.
    #[test]
    fn short_model_out_in_run_inference_returns_zero_and_raises_flag() {
        use crate::common::spsc::RT_STATUS_HOST_CONTRACT_VIOLATION;

        let mut resampler = NamResampler::new(48000, 48000).unwrap();
        let rt_status = RtStatusFlags::default();

        let mut resamp_mid_l = vec![0.0; MAX_RESAMP_BUF];
        let mut resamp_mid_r = vec![0.0; MAX_RESAMP_BUF];
        let mut resamp_out_l = vec![0.0; MAX_RESAMP_BUF];
        let mut resamp_out_r = vec![0.0; MAX_RESAMP_BUF];
        let mut short_model_out_l = [0.0; 1]; // insufficient: 1 < 64
        let mut model_out_r = [0.0; MAX_RESAMP_BUF];

        let gate_params = GateParams::default();
        let mut silence_hysteresis = DynamicHysteresis::new();
        let mut mono_hysteresis = DynamicHysteresis::new();
        let mut process_mono = false;

        let mut samples_l = vec![0.05f32; 64];
        let mut samples_r = vec![0.05f32; 64];
        let mut adaptive = AdaptiveCompute::new(AdaptiveComputeMode::Off);

        let mut os_engine_l = OversampleEngine::new(OversampleFactor::Off, MAX_RESAMP_BUF).unwrap();
        let mut os_engine_r = OversampleEngine::new(OversampleFactor::Off, MAX_RESAMP_BUF).unwrap();

        let mut ctx = DspPipelineContext {
            channel_mode: crate::loader::ChannelMode::DualMono,
            resampler: &mut resampler,
            os_l: &mut os_engine_l,
            os_r: &mut os_engine_r,
            active_model_l: &mut None,
            active_model_r: &mut None,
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

        let mut os_buf: [f32; MAX_RESAMP_BUF * 6] = [0.0f32; MAX_RESAMP_BUF * 6];
        let (os_in_l_slice, rest) = os_buf.split_at_mut(MAX_RESAMP_BUF);
        let (os_in_r_slice, rest) = rest.split_at_mut(MAX_RESAMP_BUF);
        let (os_model_l_slice, rest) = rest.split_at_mut(MAX_RESAMP_BUF);
        let (os_model_r_slice, rest) = rest.split_at_mut(MAX_RESAMP_BUF);
        let (crossfade_scratch_l, crossfade_scratch_r) = rest.split_at_mut(MAX_RESAMP_BUF);

        let n = run_inference(
            &mut samples_l,
            &mut samples_r,
            64,
            &mut ctx,
            &mut resamp_mid_l,
            &mut resamp_mid_r,
            &mut resamp_out_l,
            &mut resamp_out_r,
            &mut short_model_out_l,
            &mut model_out_r,
            os_in_l_slice,
            os_in_r_slice,
            os_model_l_slice,
            os_model_r_slice,
            crossfade_scratch_l,
            crossfade_scratch_r,
        );

        assert_eq!(n, 0, "short model_out must return 0");
        assert!(
            rt_status.check_flag(RT_STATUS_HOST_CONTRACT_VIOLATION),
            "short model_out must raise HOST_CONTRACT_VIOLATION"
        );
    }

    /// Zero samples input in `capture_dsp_pipeline` must return 0 without panic.
    #[test]
    fn zero_samples_input_returns_zero() {
        let input_l = vec![0.0f32; 0];
        let input_r = vec![0.0f32; 0];
        let rt_status = RtStatusFlags::default();

        let (out_l, out_r) =
            run_pipeline_test_with_status(48000, 48000, &input_l, &input_r, 0, false, &rt_status);

        assert_eq!(out_l.len(), 0);
        assert_eq!(out_r.len(), 0);
    }

    /// The pipeline entry point must reassert FTZ (MXCSR bit 15)
    /// and DAZ (MXCSR bit 6) on the audio thread. The test clears both bits
    /// first, runs a full `capture_dsp_pipeline` call, then asserts the bits
    /// are active again — proving the entry point configures the per-thread
    /// MXCSR register, not just the helper function in isolation.
    #[cfg(target_arch = "x86_64")]
    #[test]
    fn pipeline_entry_reasserts_ftz_daz() {
        const DAZ_FTZ_MASK: u32 = 0x8040;

        // SAFETY: stmxcsr/ldmxcsr manipulate only the MXCSR register of the
        // current test thread; the operands are properly aligned `u32` locals
        // and `DAZ_FTZ_MASK` contains valid MXCSR control-flag bits.
        unsafe {
            let mut original: u32 = 0;
            core::arch::asm!("stmxcsr [{0}]", in(reg) &mut original);
            core::arch::asm!(
                "ldmxcsr [{0}]",
                in(reg) &(original & !DAZ_FTZ_MASK)
            );
        }

        let input_l = vec![0.01f32; 64];
        let input_r = vec![0.01f32; 64];
        let _ = run_pipeline_test(48000, 48000, &input_l, &input_r, false);

        // SAFETY: stmxcsr reads the current thread's MXCSR into a properly
        // aligned `u32` local; no memory is accessed.
        let after = unsafe {
            let mut mxcsr: u32 = 0;
            core::arch::asm!("stmxcsr [{0}]", in(reg) &mut mxcsr);
            mxcsr
        };

        assert_eq!(
            after & DAZ_FTZ_MASK,
            DAZ_FTZ_MASK,
            "pipeline entry must reassert FTZ+DAZ: MXCSR=0x{:08X}",
            after
        );
    }

    /// aarch64 counterpart: the pipeline entry must set FPCR.FZ (bit 24),
    /// which flushes denormal inputs and outputs (DAZ + FTZ).
    #[cfg(target_arch = "aarch64")]
    #[test]
    fn pipeline_entry_reasserts_ftz_daz() {
        const FZ: u64 = 1 << 24;

        // SAFETY: FPCR access is unprivileged and only affects this test thread.
        let original = unsafe {
            let fpcr: u64;
            core::arch::asm!("mrs {0}, fpcr", out(reg) fpcr);
            core::arch::asm!("msr fpcr, {0}", in(reg) fpcr & !FZ);
            fpcr
        };

        let input_l = vec![0.01f32; 64];
        let input_r = vec![0.01f32; 64];
        let _ = run_pipeline_test(48000, 48000, &input_l, &input_r, false);

        // SAFETY: as above; the original FPCR is restored.
        let after = unsafe {
            let fpcr: u64;
            core::arch::asm!("mrs {0}, fpcr", out(reg) fpcr);
            core::arch::asm!("msr fpcr, {0}", in(reg) original);
            fpcr
        };

        assert_eq!(
            after & FZ,
            FZ,
            "pipeline entry must set FPCR.FZ: 0x{after:08X}"
        );
    }

    /// Streaming pipeline contract (F-PERF-002): `capture_dsp_pipeline_streaming` must return exactly `n_samples`
    /// across fractional sample rates without any real-time heap allocations.
    #[test]
    #[ignore = "long: teste pesado (> 2.0s em debug)"]
    fn streaming_pipeline_strict_cardinality_and_zero_alloc() {
        use crate::dsp::resampling::StreamingResampleBuffer;

        let host_rate = 44100;
        let nam_rate = 48000;
        let n_samples = 64;

        let mut resampler = NamResampler::new(host_rate, nam_rate).unwrap();
        let mut stream = StreamingResampleBuffer::new(host_rate, nam_rate, MAX_RESAMP_BUF).unwrap();

        let mut bridge = DspBridge::new_boxed();

        let mut resamp_mid_l = vec![0.0; MAX_RESAMP_BUF];
        let mut resamp_mid_r = vec![0.0; MAX_RESAMP_BUF];
        let mut resamp_out_l = vec![0.0; MAX_RESAMP_BUF];
        let mut resamp_out_r = [0.0; MAX_RESAMP_BUF];
        let mut model_out_l = [0.0; MAX_RESAMP_BUF];
        let mut model_out_r = [0.0; MAX_RESAMP_BUF];
        let mut os_in_l = [0.0; MAX_RESAMP_BUF];
        let mut os_in_r = [0.0; MAX_RESAMP_BUF];
        let mut os_model_l = [0.0; MAX_RESAMP_BUF];
        let mut os_model_r = [0.0; MAX_RESAMP_BUF];
        let mut crossfade_scratch_l = [0.0; MAX_RESAMP_BUF];
        let mut crossfade_scratch_r = [0.0; MAX_RESAMP_BUF];

        let gate_params = GateParams {
            hold_frames: 0,
            mono_epsilon: 1.0,
            ..Default::default()
        };
        let mut silence_hysteresis = DynamicHysteresis::new();
        let mut mono_hysteresis = DynamicHysteresis::new();
        let mut process_mono = false;
        let mut adaptive = AdaptiveCompute::new(AdaptiveComputeMode::Off);
        let mut os_engine_l = OversampleEngine::new(OversampleFactor::Off, MAX_RESAMP_BUF).unwrap();
        let mut os_engine_r = OversampleEngine::new(OversampleFactor::Off, MAX_RESAMP_BUF).unwrap();
        let rt_status = RtStatusFlags::default();

        let mut samples_l = vec![0.05f32; n_samples];
        let mut samples_r = vec![0.05f32; n_samples];

        // Process several blocks under tracking guard to verify zero heap allocations.
        for _ in 0..10 {
            let ctx = DspPipelineContext {
                channel_mode: crate::loader::ChannelMode::DualMono,
                resampler: &mut resampler,
                os_l: &mut os_engine_l,
                os_r: &mut os_engine_r,
                active_model_l: &mut None,
                active_model_r: &mut None,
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
                // SAFETY: bridge pointer points to valid Box<DspBridge> allocated above.
                bridge_writer: unsafe { Some(DspBridgeWriter::new(&raw mut *bridge)) },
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
                os_in_l: &mut os_in_l,
                os_in_r: &mut os_in_r,
                os_model_l: &mut os_model_l,
                os_model_r: &mut os_model_r,
                crossfade_scratch_l: &mut crossfade_scratch_l,
                crossfade_scratch_r: &mut crossfade_scratch_r,
            };

            let _guard = TrackingGuard::new();
            let start_allocs = get_alloc_count();
            let n_out = capture_dsp_pipeline_streaming(
                &mut samples_l,
                &mut samples_r,
                n_samples,
                ctx,
                &mut stream,
                bufs,
                host_rate,
            );
            let end_allocs = get_alloc_count();

            assert_eq!(n_out, n_samples, "must return exactly n_samples");
            assert_eq!(
                start_allocs, end_allocs,
                "must not allocate on heap during processing"
            );
        }
    }

    /// Streaming pipeline with StreamingDspBuffers (F-PERF-17):
    /// Verify that `capture_dsp_pipeline_streaming` accepts `StreamingDspBuffers`
    /// (omitting dead intermediate `resamp_mid` and `model_out` buffers),
    /// processes audio with zero allocations, and preserves signal sanity.
    #[test]
    fn streaming_pipeline_with_streaming_dsp_buffers() {
        use crate::dsp::resampling::StreamingResampleBuffer;

        let host_rate = 44100;
        let nam_rate = 48000;
        let n_samples = 64;

        let mut resampler = NamResampler::new(host_rate, nam_rate).unwrap();
        let mut stream = StreamingResampleBuffer::new(host_rate, nam_rate, MAX_RESAMP_BUF).unwrap();

        let mut bridge = DspBridge::new_boxed();

        let mut resamp_out_l = vec![0.0; MAX_RESAMP_BUF];
        let mut resamp_out_r = [0.0; MAX_RESAMP_BUF];
        let mut os_in_l = [0.0; MAX_RESAMP_BUF];
        let mut os_in_r = [0.0; MAX_RESAMP_BUF];
        let mut os_model_l = [0.0; MAX_RESAMP_BUF];
        let mut os_model_r = [0.0; MAX_RESAMP_BUF];
        let mut crossfade_scratch_l = [0.0; MAX_RESAMP_BUF];
        let mut crossfade_scratch_r = [0.0; MAX_RESAMP_BUF];

        let gate_params = GateParams {
            hold_frames: 0,
            mono_epsilon: 1.0,
            ..Default::default()
        };
        let mut silence_hysteresis = DynamicHysteresis::new();
        let mut mono_hysteresis = DynamicHysteresis::new();
        let mut process_mono = false;
        let mut adaptive = AdaptiveCompute::new(AdaptiveComputeMode::Off);
        let mut os_engine_l = OversampleEngine::new(OversampleFactor::Off, MAX_RESAMP_BUF).unwrap();
        let mut os_engine_r = OversampleEngine::new(OversampleFactor::Off, MAX_RESAMP_BUF).unwrap();
        let rt_status = RtStatusFlags::default();

        let mut samples_l = vec![0.05f32; n_samples];
        let mut samples_r = vec![0.05f32; n_samples];

        let ctx = DspPipelineContext {
            channel_mode: crate::loader::ChannelMode::DualMono,
            resampler: &mut resampler,
            os_l: &mut os_engine_l,
            os_r: &mut os_engine_r,
            active_model_l: &mut None,
            active_model_r: &mut None,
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
            // SAFETY: `bridge` is a heap-allocated `Box` kept alive for the whole test,
            // so the raw pointer passed to `DspBridgeWriter::new` stays valid and non-null.
            bridge_writer: unsafe { Some(DspBridgeWriter::new(&raw mut *bridge)) },
            conv: None,
            conv_pair: None,
            sri_l: None,
            sri_r: None,
        };

        let streaming_bufs = StreamingDspBuffers {
            resamp_out_l: &mut resamp_out_l,
            resamp_out_r: &mut resamp_out_r,
            os_in_l: &mut os_in_l,
            os_in_r: &mut os_in_r,
            os_model_l: &mut os_model_l,
            os_model_r: &mut os_model_r,
            crossfade_scratch_l: &mut crossfade_scratch_l,
            crossfade_scratch_r: &mut crossfade_scratch_r,
        };

        let _guard = TrackingGuard::new();
        let start_allocs = get_alloc_count();
        let n_out = capture_dsp_pipeline_streaming(
            &mut samples_l,
            &mut samples_r,
            n_samples,
            ctx,
            &mut stream,
            streaming_bufs,
            host_rate,
        );
        let end_allocs = get_alloc_count();

        assert_eq!(n_out, n_samples, "must return exactly n_samples");
        assert_eq!(
            start_allocs, end_allocs,
            "must not allocate on heap during processing"
        );
        for &s in &samples_l {
            assert!(s.is_finite());
        }
        for &s in &samples_r {
            assert!(s.is_finite());
        }
        let energy_l: f64 = samples_l.iter().map(|&s| (s as f64) * (s as f64)).sum();
        let energy_r: f64 = samples_r.iter().map(|&s| (s as f64) * (s as f64)).sum();
        assert!(
            energy_l > 0.0 && energy_r > 0.0,
            "streaming pipeline must deliver non-silent finite output (energy_l={energy_l}, energy_r={energy_r})"
        );
    }

    /// Non-finite containment guard (F-PERF-16):
    /// NaN or Inf on pipeline input must be detected in the input stage, raise
    /// `RT_STATUS_NON_FINITE_INPUT_DETECTED`, sanitize the buffers (in-place zeroing),
    /// and prevent poisonous values from propagating to downstream stages and outputs.
    #[test]
    fn non_finite_input_is_detected_contained_and_sanitized() {
        use crate::common::spsc::RT_STATUS_NON_FINITE_INPUT_DETECTED;

        let mut input_l = vec![0.05f32; 64];
        let mut input_r = vec![0.05f32; 64];
        input_l[10] = f32::NAN;
        input_r[20] = f32::INFINITY;

        let rt_status = RtStatusFlags::default();
        let (out_l, out_r) =
            run_pipeline_test_with_status(48000, 48000, &input_l, &input_r, 64, false, &rt_status);

        assert!(
            rt_status.check_flag(RT_STATUS_NON_FINITE_INPUT_DETECTED),
            "NaN/Inf input must trigger RT_STATUS_NON_FINITE_INPUT_DETECTED flag"
        );
        for (i, &sample) in out_l.iter().enumerate() {
            assert!(
                sample.is_finite(),
                "Output L sample at {} must be finite, got {}",
                i,
                sample
            );
        }
        for (i, &sample) in out_r.iter().enumerate() {
            assert!(
                sample.is_finite(),
                "Output R sample at {} must be finite, got {}",
                i,
                sample
            );
        }
    }
}

#[cfg(test)]
#[path = "pipeline_bypass_test.rs"]
mod bypass_test;

#[cfg(test)]
#[path = "pipeline_gate_test.rs"]
mod gate_test;

#[cfg(test)]
#[path = "pipeline_dither_test.rs"]
mod dither_test;

#[cfg(test)]
#[path = "pipeline_mono_contract_test.rs"]
mod mono_contract_test;
