// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Fábio Henrique de Lima Silva (fhl.bsb@gmail.com) All rights reserved.

//! Host-agnostic planar multichannel DSP route with off-RT sizing and zero-allocation
//! real-time execution.
//!
//! # Contract
//! - **Geometries:** Supports any coupled model geometry `(in_channels, out_channels)`
//!   within `1..=MAX_PLANAR_CHANNELS` (and explicit `1→1` dual-mono as a separate
//!   route). Channel counts of `0` or above `MAX_PLANAR_CHANNELS` are rejected
//!   deterministically off-RT before activation.
//! - **Off-RT Sizing:** Buffers, channel pointer tables (`usize` addresses rebuilt
//!   off-RT), oversampling engines, and fixed-scratch models (`SequentialModel`)
//!   are sized for `max_frames * os_factor.multiplier()` during construction or
//!   [`PlanarRoute::prepare_model`].
//! - **Real-Time Guarantees:** [`PlanarRoute::process_planar`],
//!   [`PlanarRoute::process_planar_in_place`], and
//!   [`PlanarRoute::process_dual_mono`] perform zero heap allocations, zero locks,
//!   zero I/O, and zero panics.
//! - **Preconditions & Surplus Outputs:** Missing planes, oversized frame blocks,
//!   or model-geometry mismatches fail closed before advancing temporal state,
//!   zeroing writable output planes and latching
//!   [`RT_STATUS_HOST_CONTRACT_VIOLATION`]. Surplus output planes beyond
//!   `out_channels` are zeroed so stale samples from prior blocks are never exposed.
//! - **Aliasing:** [`PlanarRoute::process_planar`] enforces disjoint input/output
//!   borrows via Rust's slice rules. [`PlanarRoute::process_planar_in_place`]
//!   supports exact per-index aliasing (`planes[i]` read and written), which all
//!   engine families handle safely. Partial/shifted overlap on raw pointers is a
//!   contract violation detected in debug builds.

use crate::common::diagnostics::NamErrorCode;
use crate::common::spsc::{RT_STATUS_HOST_CONTRACT_VIOLATION, RtStatusFlags};
use crate::dsp::oversample::{OversampleEngine, OversampleFactor};
use crate::math::common::AlignedVec;
use crate::models::{NamModel, StaticModel};

use super::bridge::MAX_RESAMP_BUF;
use super::stages::routing::{finish_downsample, passthru};

/// Maximum number of input or output channels supported by the zero-allocation
/// real-time [`PlanarRoute`] (aligned with the stack pointer ceiling of
/// [`NamModel::process_multichannel`]).
pub const MAX_PLANAR_CHANNELS: usize = 16;

/// External channel geometry of a planar DSP stage or model.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PlanarGeometry {
    /// Required number of input planes (`>= 1`).
    pub in_channels: usize,
    /// Required number of output planes (`>= 1`).
    pub out_channels: usize,
}

impl PlanarGeometry {
    /// Creates a validated [`PlanarGeometry`], returning
    /// [`NamErrorCode::InvalidModelTopology`] (`E1305`) if either channel count
    /// is zero or exceeds [`MAX_PLANAR_CHANNELS`].
    pub fn new(in_channels: usize, out_channels: usize) -> Result<Self, NamErrorCode> {
        if in_channels == 0
            || out_channels == 0
            || in_channels > MAX_PLANAR_CHANNELS
            || out_channels > MAX_PLANAR_CHANNELS
        {
            return Err(NamErrorCode::InvalidModelTopology);
        }
        Ok(Self {
            in_channels,
            out_channels,
        })
    }

    /// Reads the external channel geometry declared by `model`.
    pub fn from_model(model: &StaticModel) -> Result<Self, NamErrorCode> {
        Self::new(model.in_channels(), model.num_output_channels())
    }
}

/// Pre-allocated, host-agnostic planar multichannel processor state.
///
/// All pointer tables, oversampling engines, and oversampled channel planes are
/// allocated off-RT in [`PlanarRoute::new`]. During RT audio callbacks,
/// [`process_planar`](Self::process_planar) and
/// [`process_planar_in_place`](Self::process_planar_in_place) drive
/// [`NamModel::process_raw`] directly with zero heap allocations.
pub struct PlanarRoute {
    geometry: PlanarGeometry,
    max_frames: usize,
    os_factor: OversampleFactor,
    max_os_frames: usize,
    in_ptrs: AlignedVec<usize>,
    out_ptrs: AlignedVec<usize>,
    os_in_planes: Vec<AlignedVec<f32>>,
    os_out_planes: Vec<AlignedVec<f32>>,
    os_in_ptrs: AlignedVec<usize>,
    os_out_ptrs: AlignedVec<usize>,
    os_in_engines: Vec<OversampleEngine>,
    os_out_engines: Vec<OversampleEngine>,
}

impl PlanarRoute {
    /// Allocates and validates all off-RT planar routing resources for `geometry`,
    /// `max_frames` (native host/model block cap, `1..=MAX_RESAMP_BUF`), and
    /// `os_factor`.
    pub fn new(
        geometry: PlanarGeometry,
        max_frames: usize,
        os_factor: OversampleFactor,
    ) -> Result<Self, NamErrorCode> {
        let geometry = PlanarGeometry::new(geometry.in_channels, geometry.out_channels)?;
        if max_frames == 0 || max_frames > MAX_RESAMP_BUF {
            return Err(NamErrorCode::HostFormatContractViolation);
        }
        let mult = os_factor.multiplier();
        let max_os_frames = max_frames
            .checked_mul(mult)
            .ok_or(NamErrorCode::OutOfMemory)?;

        let in_ptrs = AlignedVec::new(geometry.in_channels, 0usize)?;
        let out_ptrs = AlignedVec::new(geometry.out_channels, 0usize)?;

        let (os_in_planes, os_out_planes, os_in_ptrs, os_out_ptrs, os_in_engines, os_out_engines) =
            if os_factor == OversampleFactor::Off {
                (
                    Vec::new(),
                    Vec::new(),
                    AlignedVec::empty(),
                    AlignedVec::empty(),
                    Vec::new(),
                    Vec::new(),
                )
            } else {
                let scratch_len = OversampleEngine::required_scratch_len(os_factor, max_frames);
                let mut in_planes = Vec::with_capacity(geometry.in_channels);
                let mut in_os_ptrs_vec = Vec::with_capacity(geometry.in_channels);
                let mut in_engines = Vec::with_capacity(geometry.in_channels);
                for _ in 0..geometry.in_channels {
                    let plane = AlignedVec::new(scratch_len, 0.0f32)?;
                    in_os_ptrs_vec.push(plane.as_ptr() as usize);
                    in_planes.push(plane);
                    in_engines.push(OversampleEngine::new(os_factor, max_frames)?);
                }

                let mut out_planes = Vec::with_capacity(geometry.out_channels);
                let mut out_os_ptrs_vec = Vec::with_capacity(geometry.out_channels);
                let mut out_engines = Vec::with_capacity(geometry.out_channels);
                for _ in 0..geometry.out_channels {
                    let mut plane = AlignedVec::new(scratch_len, 0.0f32)?;
                    out_os_ptrs_vec.push(plane.as_mut_ptr() as usize);
                    out_planes.push(plane);
                    out_engines.push(OversampleEngine::new(os_factor, max_frames)?);
                }

                (
                    in_planes,
                    out_planes,
                    AlignedVec::from_vec(in_os_ptrs_vec)?,
                    AlignedVec::from_vec(out_os_ptrs_vec)?,
                    in_engines,
                    out_engines,
                )
            };

        Ok(Self {
            geometry,
            max_frames,
            os_factor,
            max_os_frames,
            in_ptrs,
            out_ptrs,
            os_in_planes,
            os_out_planes,
            os_in_ptrs,
            os_out_ptrs,
            os_in_engines,
            os_out_engines,
        })
    }

    /// Declared geometry of this route.
    #[inline]
    pub const fn geometry(&self) -> PlanarGeometry {
        self.geometry
    }

    /// Maximum native frames per RT call.
    #[inline]
    pub const fn max_frames(&self) -> usize {
        self.max_frames
    }

    /// Configured oversampling factor.
    #[inline]
    pub const fn os_factor(&self) -> OversampleFactor {
        self.os_factor
    }

    /// Maximum frames seen by the model after oversampling (`max_frames * os_factor`).
    #[inline]
    pub const fn max_model_frames(&self) -> usize {
        self.max_os_frames
    }

    /// Validates that `model` matches this route's geometry and is internally sound.
    pub fn validate_model(&self, model: &StaticModel) -> Result<(), NamErrorCode> {
        if model.in_channels() != self.geometry.in_channels
            || model.num_output_channels() != self.geometry.out_channels
        {
            return Err(NamErrorCode::InvalidModelTopology);
        }
        match model {
            StaticModel::Linear(m) => {
                if !m.validate_state() || !m.validate_multichannel_state() {
                    return Err(NamErrorCode::InvalidModelTopology);
                }
            }
            StaticModel::WavenetDyn(m) if !m.validate_state() => {
                return Err(NamErrorCode::InvalidModelTopology);
            }
            _ => {}
        }
        Ok(())
    }

    /// Validates `model` and sizes its internal stage buffers (e.g. `SequentialModel`)
    /// off-RT for `max_model_frames()` (`max_frames * os_factor`).
    pub fn prepare_model(&self, model: &mut StaticModel) -> Result<(), NamErrorCode> {
        self.validate_model(model)?;
        model
            .set_max_buffer_size(self.max_os_frames)
            .map_err(|_| NamErrorCode::OutOfMemory)?;
        if let Some(limit) = NamModel::max_process_frames(model)
            && limit < self.max_os_frames
        {
            return Err(NamErrorCode::HostFormatContractViolation);
        }
        Ok(())
    }

    /// Resets oversampler FIR delay lines off-RT without reallocating.
    pub fn reset_oversamplers(&mut self) {
        for eng in &mut self.os_in_engines {
            eng.reset();
        }
        for eng in &mut self.os_out_engines {
            eng.reset();
        }
    }

    /// Processes disjoint planar `inputs` into `outputs` with zero RT allocations.
    ///
    /// Surplus planes in `outputs[out_channels..]` are zero-filled so stale
    /// buffers are never exposed.
    pub fn process_planar(
        &mut self,
        model: &mut StaticModel,
        inputs: &[&[f32]],
        outputs: &mut [&mut [f32]],
        rt_status: Option<&RtStatusFlags>,
    ) -> Result<usize, NamErrorCode> {
        let in_ch = self.geometry.in_channels;
        let out_ch = self.geometry.out_channels;

        if model.in_channels() != in_ch || model.num_output_channels() != out_ch {
            fail_closed_zero_outputs(outputs, rt_status);
            return Err(NamErrorCode::InvalidModelTopology);
        }
        if inputs.len() < in_ch || outputs.len() < out_ch {
            fail_closed_zero_outputs(outputs, rt_status);
            return Err(NamErrorCode::HostFormatContractViolation);
        }

        let frames = inputs[..in_ch]
            .iter()
            .map(|p| p.len())
            .chain(outputs[..out_ch].iter().map(|p| p.len()))
            .min()
            .unwrap_or(0);

        if frames > self.max_frames {
            fail_closed_zero_outputs(outputs, rt_status);
            return Err(NamErrorCode::HostFormatContractViolation);
        }

        let model_frames = frames.saturating_mul(self.os_factor.multiplier());
        if let Some(limit) = NamModel::max_process_frames(model)
            && model_frames > limit
        {
            fail_closed_zero_outputs(outputs, rt_status);
            return Err(NamErrorCode::HostFormatContractViolation);
        }

        // Zero surplus output planes unconditionally so excess channels never carry stale data.
        for plane in outputs[out_ch..].iter_mut() {
            plane.fill(0.0);
        }

        if frames == 0 {
            return Ok(0);
        }

        // Direct 1x path: dual-mono stereo if model_r is present, otherwise model_l on L + dry passthru on R.
        if self.os_factor == OversampleFactor::Off {
            for (slot, plane) in self.in_ptrs.iter_mut().zip(inputs[..in_ch].iter()) {
                *slot = plane.as_ptr() as usize;
            }
            for (slot, plane) in self.out_ptrs.iter_mut().zip(outputs[..out_ch].iter_mut()) {
                *slot = plane.as_mut_ptr() as usize;
            }
            // SAFETY: `in_ptrs`/`out_ptrs` hold exact `in_ch`/`out_ch` disjoint valid
            // channel pointers covering at least `frames` samples; `model` matches
            // `(in_ch, out_ch)` and `model.max_process_frames() >= frames`.
            unsafe {
                model.process_raw(
                    self.in_ptrs.as_ptr().cast::<*const f32>(),
                    self.out_ptrs.as_ptr().cast::<*mut f32>(),
                    frames,
                );
            }
            return Ok(frames);
        }

        let expected_os = frames * self.os_factor.multiplier();
        for ch in 0..in_ch {
            let n_os = self.os_in_engines[ch].upsample(
                &inputs[ch][..frames],
                &mut self.os_in_planes[ch],
                rt_status,
            );
            if n_os != expected_os || self.os_in_planes[ch].len() < expected_os {
                fail_closed_zero_outputs(outputs, rt_status);
                return Err(NamErrorCode::HostFormatContractViolation);
            }
        }
        if self
            .os_out_planes
            .iter()
            .take(out_ch)
            .any(|p| p.len() < expected_os)
        {
            fail_closed_zero_outputs(outputs, rt_status);
            return Err(NamErrorCode::HostFormatContractViolation);
        }

        // SAFETY: `os_in_ptrs` and `os_out_ptrs` were built off-RT over disjoint
        // pre-allocated `AlignedVec` planes of length >= `expected_os`.
        unsafe {
            model.process_raw(
                self.os_in_ptrs.as_ptr().cast::<*const f32>(),
                self.os_out_ptrs.as_ptr().cast::<*mut f32>(),
                expected_os,
            );
        }

        for ch in 0..out_ch {
            let written = self.os_out_engines[ch].downsample(
                &self.os_out_planes[ch][..expected_os],
                &mut outputs[ch][..frames],
                rt_status,
            );
            finish_downsample(written, frames, &mut outputs[ch][..frames], rt_status);
        }

        Ok(frames)
    }

    /// Processes planar `planes` in-place (exact per-index aliasing) with zero
    /// RT allocations.
    ///
    /// Surplus planes in `planes[out_channels..]` are zero-filled when
    /// `out_channels < planes.len()`.
    pub fn process_planar_in_place(
        &mut self,
        model: &mut StaticModel,
        planes: &mut [&mut [f32]],
        rt_status: Option<&RtStatusFlags>,
    ) -> Result<usize, NamErrorCode> {
        let in_ch = self.geometry.in_channels;
        let out_ch = self.geometry.out_channels;
        let required = in_ch.max(out_ch);

        if model.in_channels() != in_ch || model.num_output_channels() != out_ch {
            fail_closed_zero_outputs(planes, rt_status);
            return Err(NamErrorCode::InvalidModelTopology);
        }
        if planes.len() < required {
            fail_closed_zero_outputs(planes, rt_status);
            return Err(NamErrorCode::HostFormatContractViolation);
        }

        let frames = planes[..required]
            .iter()
            .map(|p| p.len())
            .min()
            .unwrap_or(0);

        if frames > self.max_frames {
            fail_closed_zero_outputs(planes, rt_status);
            return Err(NamErrorCode::HostFormatContractViolation);
        }

        let model_frames = frames.saturating_mul(self.os_factor.multiplier());
        if let Some(limit) = NamModel::max_process_frames(model)
            && model_frames > limit
        {
            fail_closed_zero_outputs(planes, rt_status);
            return Err(NamErrorCode::HostFormatContractViolation);
        }

        if frames == 0 {
            for plane in planes[out_ch..].iter_mut() {
                plane.fill(0.0);
            }
            return Ok(0);
        }

        // Direct 1x path: dual-mono stereo if model_r is present, otherwise model_l on L + dry passthru on R.
        if self.os_factor == OversampleFactor::Off {
            for (slot, plane) in self.in_ptrs.iter_mut().zip(planes[..in_ch].iter()) {
                *slot = plane.as_ptr() as usize;
            }
            for (slot, plane) in self.out_ptrs.iter_mut().zip(planes[..out_ch].iter_mut()) {
                *slot = plane.as_mut_ptr() as usize;
            }
            // SAFETY: Every plane in `planes[..required]` is distinct across channel
            // indices and covers at least `frames` samples; exact per-index alias
            // (`in_ptrs[i] == out_ptrs[i]`) is guaranteed safe by `process_raw`.
            unsafe {
                model.process_raw(
                    self.in_ptrs.as_ptr().cast::<*const f32>(),
                    self.out_ptrs.as_ptr().cast::<*mut f32>(),
                    frames,
                );
            }
            for plane in planes[out_ch..].iter_mut() {
                plane.fill(0.0);
            }
            return Ok(frames);
        }

        let expected_os = frames * self.os_factor.multiplier();
        for ch in 0..in_ch {
            let n_os = self.os_in_engines[ch].upsample(
                &planes[ch][..frames],
                &mut self.os_in_planes[ch],
                rt_status,
            );
            if n_os != expected_os || self.os_in_planes[ch].len() < expected_os {
                fail_closed_zero_outputs(planes, rt_status);
                return Err(NamErrorCode::HostFormatContractViolation);
            }
        }
        if self
            .os_out_planes
            .iter()
            .take(out_ch)
            .any(|p| p.len() < expected_os)
        {
            fail_closed_zero_outputs(planes, rt_status);
            return Err(NamErrorCode::HostFormatContractViolation);
        }

        // SAFETY: `os_in_ptrs` and `os_out_ptrs` address distinct pre-allocated
        // oversampling planes of length >= `expected_os`.
        unsafe {
            model.process_raw(
                self.os_in_ptrs.as_ptr().cast::<*const f32>(),
                self.os_out_ptrs.as_ptr().cast::<*mut f32>(),
                expected_os,
            );
        }

        for ch in 0..out_ch {
            let written = self.os_out_engines[ch].downsample(
                &self.os_out_planes[ch][..expected_os],
                &mut planes[ch][..frames],
                rt_status,
            );
            finish_downsample(written, frames, &mut planes[ch][..frames], rt_status);
        }
        for plane in planes[out_ch..].iter_mut() {
            plane.fill(0.0);
        }

        Ok(frames)
    }

    /// Executes independent dual-mono `1→1` instances as an explicit distinct
    /// route from coupled multichannel processing.
    #[expect(
        clippy::too_many_arguments,
        reason = "Disjoint L/R slice interface for dual-mono 1->1 execution"
    )]
    pub fn process_dual_mono(
        &mut self,
        model_l: &mut StaticModel,
        model_r: Option<&mut StaticModel>,
        in_l: &[f32],
        in_r: &[f32],
        out_l: &mut [f32],
        out_r: &mut [f32],
        process_mono: bool,
        rt_status: Option<&RtStatusFlags>,
    ) -> Result<usize, NamErrorCode> {
        // Fail closed and mute outputs if either model slot rejects the 1->1 dual-mono channel contract.
        if model_l.in_channels() != 1 || model_l.num_output_channels() != 1 {
            out_l.fill(0.0);
            out_r.fill(0.0);
            if let Some(s) = rt_status {
                s.set_flag(RT_STATUS_HOST_CONTRACT_VIOLATION);
            }
            return Err(NamErrorCode::InvalidModelTopology);
        }
        if let Some(mr) = model_r.as_deref()
            && (mr.in_channels() != 1 || mr.num_output_channels() != 1)
        {
            out_l.fill(0.0);
            out_r.fill(0.0);
            if let Some(s) = rt_status {
                s.set_flag(RT_STATUS_HOST_CONTRACT_VIOLATION);
            }
            return Err(NamErrorCode::InvalidModelTopology);
        }

        // Enforce configured buffer and per-model oversampled block bounds before processing.
        let frames = if process_mono {
            in_l.len().min(out_l.len()).min(out_r.len())
        } else {
            in_l.len().min(in_r.len()).min(out_l.len()).min(out_r.len())
        };
        if frames > self.max_frames {
            out_l.fill(0.0);
            out_r.fill(0.0);
            if let Some(s) = rt_status {
                s.set_flag(RT_STATUS_HOST_CONTRACT_VIOLATION);
            }
            return Err(NamErrorCode::HostFormatContractViolation);
        }
        let model_frames = frames.saturating_mul(self.os_factor.multiplier());
        if let Some(limit) = NamModel::max_process_frames(model_l)
            && model_frames > limit
        {
            out_l.fill(0.0);
            out_r.fill(0.0);
            if let Some(s) = rt_status {
                s.set_flag(RT_STATUS_HOST_CONTRACT_VIOLATION);
            }
            return Err(NamErrorCode::HostFormatContractViolation);
        }
        if !process_mono
            && let Some(mr) = model_r.as_deref()
            && let Some(limit) = NamModel::max_process_frames(mr)
            && model_frames > limit
        {
            out_l.fill(0.0);
            out_r.fill(0.0);
            if let Some(s) = rt_status {
                s.set_flag(RT_STATUS_HOST_CONTRACT_VIOLATION);
            }
            return Err(NamErrorCode::HostFormatContractViolation);
        }
        if frames == 0 {
            return Ok(0);
        }

        // Direct 1x path: dual-mono stereo if model_r is present, otherwise model_l on L + dry passthru on R.
        if self.os_factor == OversampleFactor::Off {
            model_l.process(&in_l[..frames], &mut out_l[..frames]);
            if process_mono {
                passthru(&out_l[..frames], &mut out_r[..frames]);
            } else if let Some(mr) = model_r {
                mr.process(&in_r[..frames], &mut out_r[..frames]);
            } else {
                passthru(&in_r[..frames], &mut out_r[..frames]);
            }
            return Ok(frames);
        }

        // Oversampled path requires initialized per-lane resamplers and scratch planes.
        // Pre-validate lane 1 as well when a stereo right model is active so lane 0
        // never advances before a missing right lane fails the call.
        let need_lanes = if !process_mono && model_r.is_some() {
            2
        } else {
            1
        };
        if self.os_in_engines.len() < need_lanes
            || self.os_out_engines.len() < need_lanes
            || self.os_in_planes.len() < need_lanes
            || self.os_out_planes.len() < need_lanes
        {
            out_l.fill(0.0);
            out_r.fill(0.0);
            if let Some(s) = rt_status {
                s.set_flag(RT_STATUS_HOST_CONTRACT_VIOLATION);
            }
            return Err(NamErrorCode::HostFormatContractViolation);
        }

        // Execute lane 0 (upsample -> model -> downsample), mirroring L->R in mono or processing/bypassing lane 1 in stereo.
        let n_os_l =
            self.os_in_engines[0].upsample(&in_l[..frames], &mut self.os_in_planes[0], rt_status);
        model_l.process(
            &self.os_in_planes[0][..n_os_l],
            &mut self.os_out_planes[0][..n_os_l],
        );
        let wl = self.os_out_engines[0].downsample(
            &self.os_out_planes[0][..n_os_l],
            &mut out_l[..frames],
            rt_status,
        );
        finish_downsample(wl, frames, &mut out_l[..frames], rt_status);

        if process_mono {
            passthru(&out_l[..frames], &mut out_r[..frames]);
        } else if let Some(mr) = model_r {
            if self.os_in_engines.len() < 2
                || self.os_out_engines.len() < 2
                || self.os_in_planes.len() < 2
                || self.os_out_planes.len() < 2
            {
                out_r.fill(0.0);
                if let Some(s) = rt_status {
                    s.set_flag(RT_STATUS_HOST_CONTRACT_VIOLATION);
                }
                return Err(NamErrorCode::HostFormatContractViolation);
            }
            let n_os_r = self.os_in_engines[1].upsample(
                &in_r[..frames],
                &mut self.os_in_planes[1],
                rt_status,
            );
            mr.process(
                &self.os_in_planes[1][..n_os_r],
                &mut self.os_out_planes[1][..n_os_r],
            );
            let wr = self.os_out_engines[1].downsample(
                &self.os_out_planes[1][..n_os_r],
                &mut out_r[..frames],
                rt_status,
            );
            finish_downsample(wr, frames, &mut out_r[..frames], rt_status);
        } else {
            passthru(&in_r[..frames], &mut out_r[..frames]);
        }

        Ok(frames)
    }
}

#[cold]
fn fail_closed_zero_outputs(outputs: &mut [&mut [f32]], rt_status: Option<&RtStatusFlags>) {
    for plane in outputs.iter_mut() {
        plane.fill(0.0);
    }
    if let Some(s) = rt_status {
        s.set_flag(RT_STATUS_HOST_CONTRACT_VIOLATION);
    }
}

#[cfg(test)]
mod t6_1_planar_tests {
    use super::*;
    use crate::models::linear::LinearModel;

    #[test]
    fn t6_1_planar_dual_mono_missing_right_lane_does_not_advance_left() {
        let weights = vec![1.0, 0.5, 0.25, 0.125];
        let mk_model = || {
            StaticModel::Linear(Box::new(
                LinearModel::new(
                    weights.clone(),
                    0.0,
                    crate::loader::nam_json::LinearImplementation::Direct,
                )
                .unwrap(),
            ))
        };
        let mut model_l = mk_model();
        let mut model_l_ref = mk_model();
        let mut model_r = mk_model();
        let mut route =
            PlanarRoute::new(PlanarGeometry::new(1, 1).unwrap(), 16, OversampleFactor::X2).unwrap();

        let in_l = [0.2f32; 8];
        let in_r = [0.4f32; 8];
        let mut out_l = [1.0f32; 8];
        let mut out_r = [1.0f32; 8];
        let rt_status = RtStatusFlags::default();

        let err = route.process_dual_mono(
            &mut model_l,
            Some(&mut model_r),
            &in_l,
            &in_r,
            &mut out_l,
            &mut out_r,
            false,
            Some(&rt_status),
        );
        assert_eq!(err, Err(NamErrorCode::HostFormatContractViolation));
        assert!(out_l.iter().all(|&s| s == 0.0));
        assert!(out_r.iter().all(|&s| s == 0.0));
        assert!(rt_status.check_flag(RT_STATUS_HOST_CONTRACT_VIOLATION));

        // Confirm `model_l` was not advanced by comparing subsequent direct output to reference.
        let mut actual_next = [0.0f32; 8];
        let mut ref_next = [0.0f32; 8];
        let probe = [0.3f32, -0.1, 0.5, 0.0, 0.2, -0.4, 0.1, 0.6];
        model_l.process(&probe, &mut actual_next);
        model_l_ref.process(&probe, &mut ref_next);
        assert_eq!(actual_next, ref_next);
    }
}
