// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Fábio Henrique de Lima Silva (fhl.bsb@gmail.com) All rights reserved.

//! Stage 1: Gate, Input Gains, Mono Detection, and Silence Bypass.

#[cfg(feature = "testing")]
use std::sync::atomic::{AtomicBool, Ordering};

use crate::common::spsc::RtStatusFlags;
use crate::dsp::gate::GateState;
use crate::loader::ChannelMode;
use crate::math::common::SimdMath;

use super::super::bridge::DspBridgeWriter;
use super::super::context::DspPipelineContext;

#[cfg(feature = "testing")]
#[cfg_attr(docsrs, doc(cfg(feature = "testing")))]
/// Global control to disable the noise gate/silence bypass during profiling/benchmarks.
/// Only available in testing builds — production host plugin builds must not share
/// this state across instances.
pub static DISABLE_GATE: AtomicBool = AtomicBool::new(false);

/// Silence Bypass: signals silence and zeros the bridge so that playback emits silence.
/// Delegates gate-flag reporting to the canonical `report_gate_flags`.
#[cold]
#[inline(never)]
pub fn handle_silence_bypass(bridge: Option<&DspBridgeWriter>, rt_status: &RtStatusFlags) {
    crate::dsp::gate_flags::report_gate_flags(rt_status, crate::dsp::gate::GateState::Closed);

    if let Some(writer) = bridge {
        writer.write_silence();
    }
}

/// Stage 1: Gate, Input Gains, and Mono Detection.
#[inline(always)]
pub fn apply_input_stage(
    samples_l: &mut [f32],
    samples_r: &mut [f32],
    n_samples: usize,
    ctx: &mut DspPipelineContext<'_>,
) -> GateState {
    #[cfg(nam_avx512)]
    {
        use crate::math::common::{
            Avx2Math, Avx512Math, InstructionSet, effective_instruction_set,
        };
        match effective_instruction_set() {
            InstructionSet::Avx512 => {
                // SAFETY: `effective_instruction_set()` verified AVX-512 support; slice borrows are valid for `&mut [f32]`.
                unsafe {
                    apply_input_stage_inner::<Avx512Math>(samples_l, samples_r, n_samples, ctx)
                }
            }
            InstructionSet::Avx2 => {
                // SAFETY: x86-64-v3 (AVX2+FMA) is enabled by the crate build target and slices are valid borrows.
                unsafe { apply_input_stage_inner::<Avx2Math>(samples_l, samples_r, n_samples, ctx) }
            }
        }
    }
    #[cfg(not(nam_avx512))]
    {
        use crate::math::common::Avx2Math;
        // SAFETY: baseline SIMD ISA (`x86-64-v3` or `aarch64` NEON) is enabled by target configuration and slices are valid borrows.
        unsafe { apply_input_stage_inner::<Avx2Math>(samples_l, samples_r, n_samples, ctx) }
    }
}

/// Stage 1 (Mono): Gate and Input Gain for a single channel.
///
/// Bypasses right-channel energy calculation and stereo difference detection,
/// locking `*ctx.process_mono = true`.
#[inline(always)]
pub fn apply_input_stage_mono(
    samples_l: &mut [f32],
    n_samples: usize,
    ctx: &mut DspPipelineContext<'_>,
) -> GateState {
    #[cfg(nam_avx512)]
    {
        use crate::math::common::{
            Avx2Math, Avx512Math, InstructionSet, effective_instruction_set,
        };
        match effective_instruction_set() {
            InstructionSet::Avx512 => {
                // SAFETY: `effective_instruction_set()` verified AVX-512 support and `samples_l` is a valid mutable slice.
                unsafe { apply_input_stage_mono_inner::<Avx512Math>(samples_l, n_samples, ctx) }
            }
            InstructionSet::Avx2 => {
                // SAFETY: x86-64-v3 (AVX2+FMA) is enabled by the crate build target and `samples_l` is a valid mutable slice.
                unsafe { apply_input_stage_mono_inner::<Avx2Math>(samples_l, n_samples, ctx) }
            }
        }
    }
    #[cfg(not(nam_avx512))]
    {
        use crate::math::common::Avx2Math;
        // SAFETY: baseline SIMD ISA (`x86-64-v3` or `aarch64` NEON) is enabled by target configuration and `samples_l` is a valid mutable slice.
        unsafe { apply_input_stage_mono_inner::<Avx2Math>(samples_l, n_samples, ctx) }
    }
}

/// Inner generic implementation of the mono input stage, monomorphized over SIMD backend.
///
/// # Safety
/// Caller must ensure valid buffer reference and that the SIMD backend is
/// supported by the CPU.
#[inline(always)]
pub(crate) unsafe fn apply_input_stage_mono_inner<M: SimdMath>(
    samples_l: &mut [f32],
    n_samples: usize,
    ctx: &mut DspPipelineContext<'_>,
) -> GateState {
    let max_len = samples_l.len();
    let n_samples = if crate::common::unlikely(n_samples > max_len) {
        ctx.rt_status
            .set_flag(crate::common::spsc::RT_STATUS_HOST_CONTRACT_VIOLATION);
        max_len
    } else {
        n_samples
    };

    let (mut energy_ms, non_finite_energy) = {
        // SAFETY: `samples_l[..n_samples]` is a valid slice and caller upholds `M: SimdMath` CPU ISA support.
        unsafe { M::compute_energy(&samples_l[..n_samples]) }
    };

    if non_finite_energy {
        ctx.rt_status
            .set_flag(crate::common::spsc::RT_STATUS_NON_FINITE_INPUT_DETECTED);
        energy_ms = 0.0;
        crate::math::dsp::sanitize_nonfinite_f32(&mut samples_l[..n_samples]);
    }

    // 1. UPDATE THE NOISE GATE
    ctx.silence_hysteresis.update(
        energy_ms,
        ctx.threshold_open_sq,
        ctx.threshold_close_sq,
        ctx.gate_params,
        n_samples,
    );

    if ctx.silence_hysteresis.state() == GateState::Closed {
        #[cfg(feature = "testing")]
        if DISABLE_GATE.load(Ordering::Relaxed) {
            return GateState::Open;
        }
        return GateState::Closed;
    }

    // 2. MONO FORCED
    *ctx.process_mono = true;

    if (ctx.input_gain_mult - 1.0).abs() >= 1e-6 {
        // SAFETY: `samples_l[..n_samples]` is a valid mutable slice and caller upholds `M: SimdMath` CPU ISA support.
        unsafe { M::apply_gain(&mut samples_l[..n_samples], ctx.input_gain_mult) };
    }

    ctx.silence_hysteresis.state()
}

/// Inner generic implementation of the input stage, monomorphized over SIMD backend.
///
/// # Safety
/// Caller must ensure valid buffer references and that the SIMD backend is
/// supported by the CPU.
#[inline(always)]
pub(crate) unsafe fn apply_input_stage_inner<M: SimdMath>(
    samples_l: &mut [f32],
    samples_r: &mut [f32],
    n_samples: usize,
    ctx: &mut DspPipelineContext<'_>,
) -> GateState {
    let dual = ctx.channel_mode == ChannelMode::DualMono;
    let max_len = if dual {
        samples_l.len().min(samples_r.len())
    } else {
        samples_l.len()
    };
    let n_samples = if crate::common::unlikely(n_samples > max_len) {
        ctx.rt_status
            .set_flag(crate::common::spsc::RT_STATUS_HOST_CONTRACT_VIOLATION);
        max_len
    } else {
        n_samples
    };

    let (mut energy_ms, non_finite_energy) = if dual {
        // SAFETY: both sub-slices have length `n_samples <= max_len` and caller upholds `M: SimdMath` CPU ISA support.
        unsafe { M::compute_energy_stereo(&samples_l[..n_samples], &samples_r[..n_samples]) }
    } else {
        // SAFETY: `samples_l[..n_samples]` is in bounds and caller upholds `M: SimdMath` CPU ISA support.
        unsafe { M::compute_energy(&samples_l[..n_samples]) }
    };

    if non_finite_energy {
        ctx.rt_status
            .set_flag(crate::common::spsc::RT_STATUS_NON_FINITE_INPUT_DETECTED);
        energy_ms = 0.0;
        crate::math::dsp::sanitize_nonfinite_f32(&mut samples_l[..n_samples]);
        if dual {
            crate::math::dsp::sanitize_nonfinite_f32(&mut samples_r[..n_samples]);
        }
    }

    // 1. UPDATE THE NOISE GATE
    ctx.silence_hysteresis.update(
        energy_ms,
        ctx.threshold_open_sq,
        ctx.threshold_close_sq,
        ctx.gate_params,
        n_samples,
    );

    if ctx.silence_hysteresis.state() == GateState::Closed {
        #[cfg(feature = "testing")]
        if DISABLE_GATE.load(Ordering::Relaxed) {
            return GateState::Open;
        }
        return GateState::Closed;
    }

    if dual {
        // 2. MONO SOUND DETECTION (SAME ON BOTH SIDES)
        // SAFETY: both slices are valid references of identical length.
        let (max_diff, non_finite_diff) =
            unsafe { M::compute_max_diff(&samples_l[..n_samples], &samples_r[..n_samples]) };

        if non_finite_diff {
            ctx.rt_status
                .set_flag(crate::common::spsc::RT_STATUS_NON_FINITE_INPUT_DETECTED);
            crate::math::dsp::sanitize_nonfinite_f32(&mut samples_l[..n_samples]);
            crate::math::dsp::sanitize_nonfinite_f32(&mut samples_r[..n_samples]);
        }

        ctx.mono_hysteresis.update(
            max_diff,
            ctx.gate_params.mono_epsilon,
            ctx.gate_params.mono_epsilon * 0.9,
            ctx.gate_params,
            n_samples,
        );

        *ctx.process_mono = ctx.mono_hysteresis.state() == GateState::Closed
            || ctx.mono_hysteresis.state() == GateState::FadingOut;
    } else {
        *ctx.process_mono = true;
    }

    if (ctx.input_gain_mult - 1.0).abs() >= 1e-6 {
        // SAFETY: slice is valid and gain is finite.
        unsafe { M::apply_gain(&mut samples_l[..n_samples], ctx.input_gain_mult) };

        if dual && !*ctx.process_mono {
            // SAFETY: slice is valid and gain is finite.
            unsafe { M::apply_gain(&mut samples_r[..n_samples], ctx.input_gain_mult) };
        }
    }

    ctx.silence_hysteresis.state()
}

#[cfg(test)]
#[path = "input_test.rs"]
mod input_test;
