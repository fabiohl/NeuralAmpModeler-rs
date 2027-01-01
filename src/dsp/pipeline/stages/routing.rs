// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Fábio Henrique de Lima Silva (fhl.bsb@gmail.com) All rights reserved.

//! Routing helpers — stereo/mono dispatch, oversampled model processing, and passthrough.

use crate::common::spsc::{RT_STATUS_HOST_CONTRACT_VIOLATION, RtStatusFlags};
use crate::dsp::oversample::{OversampleEngine, SriModelBank};
use crate::models::{NamModel, StaticModel};

#[inline(always)]
pub(crate) fn fail_closed_routing(
    n_out: usize,
    native_out_l: &mut [f32],
    native_out_r: &mut [f32],
    rt_status: Option<&RtStatusFlags>,
) {
    let len_l = n_out.min(native_out_l.len());
    native_out_l[..len_l].fill(0.0);
    let len_r = n_out.min(native_out_r.len());
    native_out_r[..len_r].fill(0.0);
    if let Some(s) = rt_status {
        s.set_flag(RT_STATUS_HOST_CONTRACT_VIOLATION);
    }
}

/// Processes stereo/mono through neural models with optional half-band oversampling.
///
/// Supports dual-mono/mono `(1, 1)` models (keeping `active_model_l` and
/// `active_model_r` independent) as well as coupled stereo/asymmetric models
/// `(1, 2)`, `(2, 1)`, and `(2, 2)` held in `active_model_l`. Unsupported
/// channel counts or capacity violations fail closed before advancing temporal state.
#[inline(always)]
#[expect(
    clippy::too_many_arguments,
    reason = "FFI design or complex DSP kernel signature required by construction"
)]
pub(crate) fn model_process_stereo_with_os(
    os_l: &mut OversampleEngine,
    os_r: &mut OversampleEngine,
    active_model_l: &mut Option<Box<StaticModel>>,
    active_model_r: &mut Option<Box<StaticModel>>,
    model_in_l: &[f32],
    model_in_r: &[f32],
    os_buf_l: &mut [f32],
    os_buf_r: &mut [f32],
    os_model_l: &mut [f32],
    os_model_r: &mut [f32],
    native_out_l: &mut [f32],
    native_out_r: &mut [f32],
    process_mono: bool,
    rt_status: Option<&RtStatusFlags>,
) {
    if let Some(m_l) = active_model_l.as_deref() {
        let in_ch = m_l.in_channels();
        let out_ch = m_l.num_output_channels();
        if in_ch != 1 || out_ch != 1 {
            let n = model_in_l.len();
            if n == 0 {
                return;
            }
            if !matches!((in_ch, out_ch), (1, 2) | (2, 1) | (2, 2)) {
                fail_closed_routing(n, native_out_l, native_out_r, rt_status);
                return;
            }
            let Some(m) = active_model_l.as_deref_mut() else {
                fail_closed_routing(n, native_out_l, native_out_r, rt_status);
                return;
            };
            let factor = os_l.factor().multiplier();
            let need_os = !os_l.is_bypass();
            let os_ok = os_l.factor() == os_r.factor()
                && (!need_os
                    || (n.checked_mul(factor).is_some_and(|req| {
                        os_buf_l.len() >= req
                            && os_model_l.len() >= req
                            && (in_ch < 2 || os_buf_r.len() >= req)
                            && (out_ch < 2 || os_model_r.len() >= req)
                    })));
            let io_ok = native_out_l.len() >= n
                && (out_ch < 2 || native_out_r.len() >= n)
                && (in_ch < 2 || process_mono || model_in_r.len() >= n);
            let max_ok = n
                .checked_mul(factor)
                .is_some_and(|req| m.max_process_frames().is_none_or(|max_f| req <= max_f));

            if !os_ok || !io_ok || !max_ok {
                fail_closed_routing(n, native_out_l, native_out_r, rt_status);
                return;
            }

            if !need_os {
                let mut in_ptrs = [core::ptr::null::<f32>(); 2];
                let mut out_ptrs = [core::ptr::null_mut::<f32>(); 2];
                in_ptrs[0] = model_in_l.as_ptr();
                if in_ch == 2 {
                    in_ptrs[1] = if process_mono {
                        model_in_l.as_ptr()
                    } else {
                        model_in_r.as_ptr()
                    };
                }
                out_ptrs[0] = native_out_l.as_mut_ptr();
                if out_ch == 2 {
                    out_ptrs[1] = native_out_r.as_mut_ptr();
                }
                // SAFETY: `in_ptrs[..in_ch]` and `out_ptrs[..out_ch]` hold valid,
                // distinct channel pointers for at least `n` samples, and `n <= max_f`.
                unsafe {
                    m.process_raw(in_ptrs.as_ptr(), out_ptrs.as_ptr(), n);
                }
            } else {
                let n_os = os_l.upsample(&model_in_l[..n], os_buf_l, rt_status);
                let n_os_match = if in_ch == 2 {
                    let in_r = if process_mono {
                        &model_in_l[..n]
                    } else {
                        &model_in_r[..n]
                    };
                    os_r.upsample(in_r, os_buf_r, rt_status) == n_os
                } else {
                    true
                };
                let max_os_ok = m.max_process_frames().is_none_or(|max_f| n_os <= max_f);
                if !n_os_match
                    || !max_os_ok
                    || os_model_l.len() < n_os
                    || (out_ch == 2 && os_model_r.len() < n_os)
                {
                    fail_closed_routing(n, native_out_l, native_out_r, rt_status);
                    return;
                }
                let mut in_ptrs = [core::ptr::null::<f32>(); 2];
                let mut out_ptrs = [core::ptr::null_mut::<f32>(); 2];
                in_ptrs[0] = os_buf_l.as_ptr();
                if in_ch == 2 {
                    in_ptrs[1] = os_buf_r.as_ptr();
                }
                out_ptrs[0] = os_model_l.as_mut_ptr();
                if out_ch == 2 {
                    out_ptrs[1] = os_model_r.as_mut_ptr();
                }
                // SAFETY: Oversampled planes hold `>= n_os` samples, disjoint input/output,
                // and `n_os <= max_f`.
                unsafe {
                    m.process_raw(in_ptrs.as_ptr(), out_ptrs.as_ptr(), n_os);
                }
                let w0 = os_l.downsample(&os_model_l[..n_os], native_out_l, rt_status);
                finish_downsample(w0, n, native_out_l, rt_status);
                if out_ch == 2 {
                    let w1 = os_r.downsample(&os_model_r[..n_os], native_out_r, rt_status);
                    finish_downsample(w1, n, native_out_r, rt_status);
                }
            }

            if out_ch == 1 && native_out_r.len() >= n {
                passthru(&native_out_l[..n], &mut native_out_r[..n]);
            }
            return;
        }

        // Dual-mono/mono (1, 1) route: enforce max_process_frames before mutating either model.
        let req_l = model_in_l.len().saturating_mul(os_l.factor().multiplier());
        if m_l.max_process_frames().is_some_and(|max_f| req_l > max_f) {
            fail_closed_routing(model_in_l.len(), native_out_l, native_out_r, rt_status);
            return;
        }
        if !process_mono && let Some(m_r) = active_model_r.as_deref() {
            let req_r = model_in_r.len().saturating_mul(os_r.factor().multiplier());
            if m_r.in_channels() != 1
                || m_r.num_output_channels() != 1
                || m_r.max_process_frames().is_some_and(|max_f| req_r > max_f)
            {
                fail_closed_routing(
                    model_in_l.len().max(model_in_r.len()),
                    native_out_l,
                    native_out_r,
                    rt_status,
                );
                return;
            }
        }
    }

    // L channel
    if os_l.is_bypass() {
        if let Some(m) = active_model_l {
            m.process(model_in_l, native_out_l);
        } else {
            passthru(model_in_l, native_out_l);
        }
    } else {
        let n_os = os_l.upsample(model_in_l, os_buf_l, rt_status);
        if let Some(m) = active_model_l {
            m.process(&os_buf_l[..n_os], &mut os_model_l[..n_os]);
        } else {
            passthru(&os_buf_l[..n_os], &mut os_model_l[..n_os]);
        }
        let written = os_l.downsample(&os_model_l[..n_os], native_out_l, rt_status);
        finish_downsample(written, model_in_l.len(), native_out_l, rt_status);
    }

    // R channel (or mono copy)
    if process_mono {
        if native_out_r.len() >= native_out_l.len() {
            passthru(native_out_l, native_out_r);
        }
    } else if os_r.is_bypass() {
        if let Some(m) = active_model_r {
            m.process(model_in_r, native_out_r);
        } else {
            passthru(model_in_r, native_out_r);
        }
    } else {
        let n_os = os_r.upsample(model_in_r, os_buf_r, rt_status);
        if let Some(m) = active_model_r {
            m.process(&os_buf_r[..n_os], &mut os_model_r[..n_os]);
        } else {
            passthru(&os_buf_r[..n_os], &mut os_model_r[..n_os]);
        }
        let written = os_r.downsample(&os_model_r[..n_os], native_out_r, rt_status);
        finish_downsample(written, model_in_r.len(), native_out_r, rt_status);
    }
}

/// Enforces the downsample cardinality contract at the native boundary.
///
/// An X2/X4 stage emits exactly `input.len() / factor` samples, so a well-formed
/// host block yields `written == n_native`. If a stage ever under-produces, the tail is
/// zero-filled (never stale samples from a previous block) and
/// `RT_STATUS_HOST_CONTRACT_VIOLATION` is latched — fail-closed and RT-safe.
#[inline(always)]
pub(crate) fn finish_downsample(
    written: usize,
    n_native: usize,
    native_out: &mut [f32],
    rt_status: Option<&RtStatusFlags>,
) {
    debug_assert_eq!(
        written, n_native,
        "downsample cardinality contract violated: wrote {written}, expected {n_native}"
    );
    if written < n_native {
        let end = n_native.min(native_out.len());
        if written < end {
            native_out[written..end].fill(0.0);
        }
        if let Some(s) = rt_status {
            s.set_flag(crate::common::spsc::RT_STATUS_HOST_CONTRACT_VIOLATION);
        }
    }
}

/// Zeroes a channel buffer and latches the host-contract violation flag.
///
/// Used when a single-channel operation cannot honor the cardinality
/// contract: the channel is silenced (never left with stale samples) and
/// the violation is reported to the main thread.
#[inline(always)]
pub(crate) fn fail_closed_channel(native_out: &mut [f32], rt_status: Option<&RtStatusFlags>) {
    native_out.fill(0.0);
    if let Some(s) = rt_status {
        s.set_flag(RT_STATUS_HOST_CONTRACT_VIOLATION);
    }
}

/// Copies `model_in` through to `model_out` when no model is active.
#[inline(always)]
pub(crate) fn passthru(in_buf: &[f32], out_buf: &mut [f32]) {
    let n = in_buf.len().min(out_buf.len());
    // SAFETY: `n` is the minimum of the two lengths, so the copy of `n` initialized
    // `f32` values stays within both ranges; `in_buf`/`out_buf` are distinct buffers.
    unsafe {
        core::ptr::copy_nonoverlapping(in_buf.as_ptr(), out_buf.as_mut_ptr(), n);
    }
}

/// Runs a single `(1, 1)` channel through the legacy half-band oversampling path.
///
/// This is the per-channel decomposition of [`model_process_stereo_with_os`]
/// used when only one of the two channels is owned by a polyphase bank. The
/// channel keeps the exact native behaviour: the model is processed at
/// `M × fs` and the half-band filters bring it back down.
///
/// Returns `true` when the channel was processed; `false` signals that the
/// caller must fail the whole block closed.
#[inline(always)]
pub(crate) fn model_process_channel_with_os(
    os: &mut OversampleEngine,
    active_model: &mut Option<Box<StaticModel>>,
    model_in: &[f32],
    os_buf: &mut [f32],
    os_model: &mut [f32],
    native_out: &mut [f32],
    rt_status: Option<&RtStatusFlags>,
) -> bool {
    let n = model_in.len().min(native_out.len());
    if n == 0 {
        return true;
    }

    if let Some(m) = active_model.as_deref_mut() {
        let in_ch = m.in_channels();
        let out_ch = m.num_output_channels();
        if in_ch != 1 || out_ch != 1 {
            // Coupled models are not handled by the single-channel path; the
            // caller must route them through `model_process_stereo_with_os`.
            fail_closed_channel(native_out, rt_status);
            return false;
        }
        let factor = os.factor().multiplier();
        let need_os = !os.is_bypass();
        let req = n.saturating_mul(factor);
        let os_ok = !need_os || (os_buf.len() >= req && os_model.len() >= req);
        let max_ok = m.max_process_frames().is_none_or(|max_f| req <= max_f);
        if !os_ok || !max_ok {
            fail_closed_channel(native_out, rt_status);
            return false;
        }

        if !need_os {
            m.process(&model_in[..n], &mut native_out[..n]);
        } else {
            let n_os = os.upsample(&model_in[..n], os_buf, rt_status);
            if n_os > os_buf.len() || n_os > os_model.len() {
                fail_closed_channel(native_out, rt_status);
                return false;
            }
            m.process(&os_buf[..n_os], &mut os_model[..n_os]);
            let written = os.downsample(&os_model[..n_os], &mut native_out[..n], rt_status);
            finish_downsample(written, n, &mut native_out[..n], rt_status);
            if written < n {
                return false;
            }
        }
    } else {
        // No model active: bypass the channel.
        passthru(&model_in[..n], &mut native_out[..n]);
    }
    true
}

/// Runs one channel through a polyphase oversampling bank.
///
/// The bank owns its internal upsample/deinterleave/reinterleave/downsample
/// planes, so the pipeline's external `os_in_*` / `os_model_*` buffers are not
/// touched for this channel.
///
/// Returns `true` when the channel was processed; `false` signals that the
/// caller must fail the whole block closed (a capacity or cardinality
/// violation was detected before any state was mutated).
#[inline(always)]
pub(crate) fn process_sri_channel(
    bank: &mut SriModelBank,
    model_in: &[f32],
    native_out: &mut [f32],
    rt_status: Option<&RtStatusFlags>,
) -> bool {
    let n = model_in.len().min(native_out.len());
    if n == 0 {
        return true;
    }
    // The bank clamps its input to `max_block`; a larger block would break the
    // host-sample cardinality contract, so refuse it before mutating state.
    if n > bank.max_block() {
        fail_closed_channel(native_out, rt_status);
        return false;
    }
    let written = bank.process(&model_in[..n], &mut native_out[..n], rt_status);
    if written < n {
        fail_closed_channel(native_out, rt_status);
        return false;
    }
    true
}

/// Runs a coupled mono-to-stereo `(1, 2)` polyphase oversampling bank.
///
/// The single bank in `sri_l` produces both left and right outputs using its
/// two internal half-band decimators. Returns `false` when the block fails
/// closed.
#[inline(always)]
pub(crate) fn process_sri_1to2(
    bank: &mut SriModelBank,
    model_in_l: &[f32],
    native_out_l: &mut [f32],
    native_out_r: &mut [f32],
    rt_status: Option<&RtStatusFlags>,
) -> bool {
    let n = model_in_l
        .len()
        .min(native_out_l.len())
        .min(native_out_r.len());
    if n == 0 {
        return true;
    }
    if n > bank.max_block() {
        fail_closed_routing(n, native_out_l, native_out_r, rt_status);
        return false;
    }
    let written = bank.process_1to2(
        &model_in_l[..n],
        &mut native_out_l[..n],
        &mut native_out_r[..n],
        rt_status,
    );
    if written < n {
        fail_closed_routing(n, native_out_l, native_out_r, rt_status);
        return false;
    }
    true
}

/// Crossfades one channel through a polyphase bank during an adaptive
/// layer-skip transition.
///
/// All `M` phases share the same ramp bounds, so the blend happens in the
/// oversampled domain without introducing a spurious carrier at `f_s / M`.
#[inline(always)]
#[expect(
    clippy::too_many_arguments,
    reason = "the crossfade entry point needs the ramp bounds, the layer counts and the RT status"
)]
pub(crate) fn crossfade_sri_channel(
    bank: &mut SriModelBank,
    model_in: &[f32],
    native_out: &mut [f32],
    old_eff: usize,
    new_eff: usize,
    t_start: f32,
    t_end: f32,
    rt_status: Option<&RtStatusFlags>,
) -> bool {
    let n = model_in.len().min(native_out.len());
    if n == 0 {
        return true;
    }
    if n > bank.max_block() {
        fail_closed_channel(native_out, rt_status);
        return false;
    }
    let written = bank.process_crossfade(
        &model_in[..n],
        &mut native_out[..n],
        old_eff,
        new_eff,
        t_start,
        t_end,
        rt_status,
    );
    if written < n {
        fail_closed_channel(native_out, rt_status);
        return false;
    }
    true
}
