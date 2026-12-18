// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Fábio Henrique de Lima Silva (fhl.bsb@gmail.com) All rights reserved.

//! Heap-audit coverage for the SRI polyphase bank inside the DSP pipeline.
//!
//! The bank owns pre-allocated planes, so the pipeline's SRI path must
//! perform zero heap allocations on the audio thread — exactly like the
//! legacy path it replaces.

#[cfg(feature = "heap-audit")]
mod audit_tests {
    use neural_amp_modeler_rs::common::params::AdaptiveComputeMode;
    use neural_amp_modeler_rs::common::spsc::RtStatusFlags;
    use neural_amp_modeler_rs::dsp::adaptive::AdaptiveCompute;
    use neural_amp_modeler_rs::dsp::gate::{DynamicHysteresis, GateParams};
    use neural_amp_modeler_rs::dsp::oversample::{
        OversampleEngine, OversampleFactor, SriModelBank,
    };
    use neural_amp_modeler_rs::dsp::pipeline::{
        DspBuffers, DspPipelineContext, MAX_RESAMP_BUF, capture_dsp_pipeline,
    };
    use neural_amp_modeler_rs::dsp::resampler::NamResampler;
    use neural_amp_modeler_rs::loader::dispatcher::build_model;
    use neural_amp_modeler_rs::loader::nam_json::parse_nam_json;
    use neural_amp_modeler_rs::models::NamModel;
    use neural_amp_modeler_rs::testing::fixtures::model_path;

    use crate::common::alloc_audit::{TrackingGuard, get_alloc_count};
    use crate::common::validation::report_heap_alloc;

    const SAMPLE_RATE: u32 = 48_000;
    const BLOCK: usize = 512;

    fn load_bank(factor: OversampleFactor) -> SriModelBank {
        let path = model_path("BossWN-nano.nam");
        let json = std::fs::read_to_string(&path)
            .unwrap_or_else(|e| panic!("cannot read fixture {}: {e}", path.display()));
        let data = parse_nam_json(&json).expect("parse fixture");
        SriModelBank::from_config(&data, factor, BLOCK).expect("sri bank")
    }

    fn load_model() -> Box<neural_amp_modeler_rs::models::StaticModel> {
        let path = model_path("BossWN-nano.nam");
        let json = std::fs::read_to_string(&path)
            .unwrap_or_else(|e| panic!("cannot read fixture {}: {e}", path.display()));
        let data = parse_nam_json(&json).expect("parse fixture");
        let mut model = build_model(&data).expect("build model");
        model.set_max_buffer_size(MAX_RESAMP_BUF).expect("sizing");
        model
    }

    fn run_sri_pipeline_audit(factor: OversampleFactor, label: &str) {
        let mut bank = load_bank(factor);
        let mut model_l = Some(load_model());
        let mut model_r = None;
        let mut resampler = NamResampler::new(SAMPLE_RATE, SAMPLE_RATE).expect("resampler");
        let mut os_l = OversampleEngine::new(OversampleFactor::Off, MAX_RESAMP_BUF).expect("os");
        let mut os_r = OversampleEngine::new(OversampleFactor::Off, MAX_RESAMP_BUF).expect("os");
        let gate_params = GateParams::default();
        let mut silence_hysteresis = DynamicHysteresis::new();
        let mut mono_hysteresis = DynamicHysteresis::new();
        let mut process_mono = false;
        let mut adaptive = AdaptiveCompute::new(AdaptiveComputeMode::Off);
        let rt_status = RtStatusFlags::default();

        let mut mid_l = vec![0.0f32; MAX_RESAMP_BUF];
        let mut mid_r = vec![0.0f32; MAX_RESAMP_BUF];
        let mut out_l = vec![0.0f32; MAX_RESAMP_BUF];
        let mut out_r = vec![0.0f32; MAX_RESAMP_BUF];
        let mut model_out_l = vec![0.0f32; MAX_RESAMP_BUF];
        let mut model_out_r = vec![0.0f32; MAX_RESAMP_BUF];
        let mut os_in_l = vec![0.0f32; MAX_RESAMP_BUF * 4];
        let mut os_in_r = vec![0.0f32; MAX_RESAMP_BUF * 4];
        let mut os_model_l = vec![0.0f32; MAX_RESAMP_BUF * 4];
        let mut os_model_r = vec![0.0f32; MAX_RESAMP_BUF * 4];
        let mut xf_l = vec![0.0f32; MAX_RESAMP_BUF];
        let mut xf_r = vec![0.0f32; MAX_RESAMP_BUF];

        let mut samples_l = vec![0.05f32; BLOCK];
        let mut samples_r = vec![0.02f32; BLOCK];

        // Warmup: the first call may touch lazily-initialized state.
        for _ in 0..5 {
            let ctx = DspPipelineContext {
                channel_mode: neural_amp_modeler_rs::loader::ChannelMode::DualMono,
                resampler: &mut resampler,
                os_l: &mut os_l,
                os_r: &mut os_r,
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
                sri_l: Some(&mut bank),
                sri_r: None,
            };
            let bufs = DspBuffers {
                resamp_mid_l: &mut mid_l,
                resamp_mid_r: &mut mid_r,
                resamp_out_l: &mut out_l,
                resamp_out_r: &mut out_r,
                model_out_l: &mut model_out_l,
                model_out_r: &mut model_out_r,
                os_in_l: &mut os_in_l,
                os_in_r: &mut os_in_r,
                os_model_l: &mut os_model_l,
                os_model_r: &mut os_model_r,
                crossfade_scratch_l: &mut xf_l,
                crossfade_scratch_r: &mut xf_r,
            };
            capture_dsp_pipeline(
                &mut samples_l,
                &mut samples_r,
                BLOCK,
                ctx,
                bufs,
                SAMPLE_RATE,
            );
        }

        let count = {
            let _guard = TrackingGuard::new();
            let iters = if cfg!(debug_assertions) { 20 } else { 200 };
            for _ in 0..iters {
                let ctx = DspPipelineContext {
                    channel_mode: neural_amp_modeler_rs::loader::ChannelMode::DualMono,
                    resampler: &mut resampler,
                    os_l: &mut os_l,
                    os_r: &mut os_r,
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
                    sri_l: Some(&mut bank),
                    sri_r: None,
                };
                let bufs = DspBuffers {
                    resamp_mid_l: &mut mid_l,
                    resamp_mid_r: &mut mid_r,
                    resamp_out_l: &mut out_l,
                    resamp_out_r: &mut out_r,
                    model_out_l: &mut model_out_l,
                    model_out_r: &mut model_out_r,
                    os_in_l: &mut os_in_l,
                    os_in_r: &mut os_in_r,
                    os_model_l: &mut os_model_l,
                    os_model_r: &mut os_model_r,
                    crossfade_scratch_l: &mut xf_l,
                    crossfade_scratch_r: &mut xf_r,
                };
                capture_dsp_pipeline(
                    &mut samples_l,
                    &mut samples_r,
                    BLOCK,
                    ctx,
                    bufs,
                    SAMPLE_RATE,
                );
            }
            get_alloc_count()
        };

        report_heap_alloc(label, count);
        assert_eq!(
            count, 0,
            "Allocations detected on the SRI pipeline path! (label={label})"
        );
    }

    #[test]
    fn test_sri_pipeline_heap_audit_x2() {
        run_sri_pipeline_audit(OversampleFactor::X2, "sri-pipeline-x2");
    }

    #[test]
    fn test_sri_pipeline_heap_audit_x4() {
        run_sri_pipeline_audit(OversampleFactor::X4, "sri-pipeline-x4");
    }
}
