// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Fábio Henrique de Lima Silva (fhl.bsb@gmail.com) All rights reserved.

use super::super::OversampleEngine;
use super::super::kernels::{deinterleave_x2, deinterleave_x4, reinterleave_x2, reinterleave_x4};
use crate::common::spsc::RtStatusFlags;
use crate::models::NamModel;
use crate::models::StaticModel;

/// Fans the upsample/deinterleave/process/reinterleave steps over the `M`
/// phase planes for a coupled `(1, 2)` model.
#[expect(
    clippy::too_many_arguments,
    reason = "splits the bank fields to satisfy the borrow checker without allocating"
)]
#[inline(always)]
pub(super) fn run_oversampled_1to2(
    os: &mut OversampleEngine,
    phases: &mut [StaticModel],
    os_in: &mut [f32],
    phase_in: &mut [f32],
    phase_out_l: &mut [f32],
    phase_out_r: &mut [f32],
    os_out_l: &mut [f32],
    os_out_r: &mut [f32],
    input: &[f32],
    rt_status: Option<&RtStatusFlags>,
) -> usize {
    let m = os.factor().multiplier();
    let n_os = os.upsample(input, os_in, rt_status);
    debug_assert_eq!(n_os, input.len() * m);
    let n = n_os / m;
    match m {
        2 => {
            let (p0_in, p1_in) = phase_in[..n_os].split_at_mut(n);
            deinterleave_x2(&os_in[..n_os], p0_in, p1_in);
            let (p0_l, p1_l) = phase_out_l[..n_os].split_at_mut(n);
            let (p0_r, p1_r) = phase_out_r[..n_os].split_at_mut(n);
            for ((phase, (pin, pl)), pr) in phases
                .iter_mut()
                .zip([p0_in, p1_in].into_iter().zip([p0_l, p1_l]))
                .zip([p0_r, p1_r])
            {
                let in_ptrs = [pin.as_ptr()];
                let out_ptrs = [pl.as_mut_ptr(), pr.as_mut_ptr()];
                // SAFETY: caller verified `(1, 2)` topology and disjoint `n`-sample planes.
                unsafe {
                    phase.process_raw(in_ptrs.as_ptr(), out_ptrs.as_ptr(), n);
                }
            }
            let (p0_l, p1_l) = phase_out_l[..n_os].split_at(n);
            let (p0_r, p1_r) = phase_out_r[..n_os].split_at(n);
            reinterleave_x2(p0_l, p1_l, &mut os_out_l[..n_os]);
            reinterleave_x2(p0_r, p1_r, &mut os_out_r[..n_os]);
        }
        4 => {
            let (p0_in, rest_in) = phase_in[..n_os].split_at_mut(n);
            let (p1_in, rest_in) = rest_in.split_at_mut(n);
            let (p2_in, p3_in) = rest_in.split_at_mut(n);
            deinterleave_x4(&os_in[..n_os], p0_in, p1_in, p2_in, p3_in);
            let (p0_l, rest_l) = phase_out_l[..n_os].split_at_mut(n);
            let (p1_l, rest_l) = rest_l.split_at_mut(n);
            let (p2_l, p3_l) = rest_l.split_at_mut(n);
            let (p0_r, rest_r) = phase_out_r[..n_os].split_at_mut(n);
            let (p1_r, rest_r) = rest_r.split_at_mut(n);
            let (p2_r, p3_r) = rest_r.split_at_mut(n);
            for ((phase, (pin, pl)), pr) in phases
                .iter_mut()
                .zip(
                    [p0_in, p1_in, p2_in, p3_in]
                        .into_iter()
                        .zip([p0_l, p1_l, p2_l, p3_l]),
                )
                .zip([p0_r, p1_r, p2_r, p3_r])
            {
                let in_ptrs = [pin.as_ptr()];
                let out_ptrs = [pl.as_mut_ptr(), pr.as_mut_ptr()];
                // SAFETY: caller verified `(1, 2)` topology and disjoint `n`-sample planes.
                unsafe {
                    phase.process_raw(in_ptrs.as_ptr(), out_ptrs.as_ptr(), n);
                }
            }
            let (p0_l, rest_l) = phase_out_l[..n_os].split_at(n);
            let (p1_l, rest_l) = rest_l.split_at(n);
            let (p2_l, p3_l) = rest_l.split_at(n);
            let (p0_r, rest_r) = phase_out_r[..n_os].split_at(n);
            let (p1_r, rest_r) = rest_r.split_at(n);
            let (p2_r, p3_r) = rest_r.split_at(n);
            reinterleave_x4(p0_l, p1_l, p2_l, p3_l, &mut os_out_l[..n_os]);
            reinterleave_x4(p0_r, p1_r, p2_r, p3_r, &mut os_out_r[..n_os]);
        }
        _ => unreachable!("OversampleFactor only yields M ∈ {{1, 2, 4}}"),
    }
    n_os
}

/// Fans the upsample/deinterleave/process/reinterleave steps over the `M`
/// phase planes. Returns the oversampled sample count.
#[expect(
    clippy::too_many_arguments,
    reason = "splits the bank fields to satisfy the borrow checker without allocating"
)]
#[inline(always)]
pub(super) fn run_oversampled(
    os: &mut OversampleEngine,
    phases: &mut [StaticModel],
    os_in: &mut [f32],
    phase_in: &mut [f32],
    phase_out: &mut [f32],
    os_out: &mut [f32],
    input: &[f32],
    rt_status: Option<&RtStatusFlags>,
) -> usize {
    let m = os.factor().multiplier();
    let n_os = os.upsample(input, os_in, rt_status);
    debug_assert_eq!(n_os, input.len() * m);
    let n = n_os / m;
    match m {
        2 => {
            let (p0_in, p1_in) = phase_in[..n_os].split_at_mut(n);
            deinterleave_x2(&os_in[..n_os], p0_in, p1_in);
            let (p0_out, p1_out) = phase_out[..n_os].split_at_mut(n);
            phases[0].process(p0_in, p0_out);
            phases[1].process(p1_in, p1_out);
            reinterleave_x2(p0_out, p1_out, &mut os_out[..n_os]);
        }
        4 => {
            let (p0_in, rest_in) = phase_in[..n_os].split_at_mut(n);
            let (p1_in, rest_in) = rest_in.split_at_mut(n);
            let (p2_in, p3_in) = rest_in.split_at_mut(n);
            deinterleave_x4(&os_in[..n_os], p0_in, p1_in, p2_in, p3_in);
            let (p0_out, rest_out) = phase_out[..n_os].split_at_mut(n);
            let (p1_out, rest_out) = rest_out.split_at_mut(n);
            let (p2_out, p3_out) = rest_out.split_at_mut(n);
            phases[0].process(p0_in, p0_out);
            phases[1].process(p1_in, p1_out);
            phases[2].process(p2_in, p2_out);
            phases[3].process(p3_in, p3_out);
            reinterleave_x4(p0_out, p1_out, p2_out, p3_out, &mut os_out[..n_os]);
        }
        _ => unreachable!("OversampleFactor only yields M ∈ {{1, 2, 4}}"),
    }
    n_os
}

/// Latches the host-contract violation flag when a malformed block was truncated.
#[inline(always)]
pub(super) fn flag_contract(rt_status: Option<&RtStatusFlags>) {
    if let Some(rt) = rt_status {
        rt.set_flag(crate::common::spsc::RT_STATUS_HOST_CONTRACT_VIOLATION);
    }
}

/// Returns the `p`-th phase plane of a deinterleaved buffer.
///
/// The planes are laid out contiguously: plane `p` occupies
/// `[p * frames, (p + 1) * frames)`.
#[inline(always)]
pub(super) fn phase_plane(planes: &[f32], frames: usize, p: usize) -> &[f32] {
    let base = p * frames;
    &planes[base..base + frames]
}

/// Mutable counterpart of [`phase_plane`].
#[inline(always)]
pub(super) fn phase_plane_mut(planes: &mut [f32], frames: usize, p: usize) -> &mut [f32] {
    let base = p * frames;
    &mut planes[base..base + frames]
}

/// Deinterleaves an oversampled block into `m` contiguous phase planes.
///
/// Dispatches to the SIMD `x2` / `x4` kernels. `m` is either `2` or `4`.
#[inline]
pub(super) fn deinterleave_phases(
    interleaved: &[f32],
    planes: &mut [f32],
    m: usize,
    frames: usize,
) {
    match m {
        2 => {
            let (p0, p1) = planes[..frames * 2].split_at_mut(frames);
            deinterleave_x2(interleaved, p0, p1);
        }
        4 => {
            let (p0, rest) = planes[..frames * 4].split_at_mut(frames);
            let (p1, rest) = rest.split_at_mut(frames);
            let (p2, p3) = rest.split_at_mut(frames);
            deinterleave_x4(interleaved, p0, p1, p2, p3);
        }
        _ => unreachable!("OversampleFactor only yields M ∈ {{1, 2, 4}}"),
    }
}

/// Reinterleaves `m` contiguous phase planes into one oversampled block.
///
/// The inverse of [`deinterleave_phases`].
#[inline]
pub(super) fn reinterleave_phases(
    planes: &[f32],
    interleaved: &mut [f32],
    m: usize,
    frames: usize,
) {
    match m {
        2 => {
            let (p0, p1) = planes[..frames * 2].split_at(frames);
            reinterleave_x2(p0, p1, interleaved);
        }
        4 => {
            let (p0, rest) = planes[..frames * 4].split_at(frames);
            let (p1, rest) = rest.split_at(frames);
            let (p2, p3) = rest.split_at(frames);
            reinterleave_x4(p0, p1, p2, p3, interleaved);
        }
        _ => unreachable!("OversampleFactor only yields M ∈ {{1, 2, 4}}"),
    }
}
