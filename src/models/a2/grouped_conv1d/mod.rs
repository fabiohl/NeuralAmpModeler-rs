// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Fábio Henrique de Lima Silva (fhl.bsb@gmail.com) All rights reserved.

// Grouped convolution module using internal helper signatures.
#![allow(clippy::too_many_arguments)]

//! Grouped dilated causal Conv1D (`groups > 1`) for the A2 architecture.
//!
//! FiLM modulation requires `_cond_to_scale_shift` — a `Conv1x1` that maps
//! condition channels to scale (and optionally shift) channels using `groups > 1`
//! for independent per-group projections (C++ `NAM/film.h`).
//!
//! ## Layout
//!
//! NAM JSON weight order: `raw[out_ch][in_ch][kernel]` (row-major).
//! Internal grouped-interleaved-4-wide: `[group][num_blocks][kernel][in_per_group][4]`
//!
//! For each `(group, block, kernel-tap, input-channel)` the 4 output-channel weights
//! are contiguous — one `_mm_loadu_ps` load, one `_mm_fmadd_ps` broadcast-FMA.
//!
//! ## Fast-path
//!
//! When `groups == 1` the computation is identical to a standard dilated Conv1D —
//! this module delegates directly to `Conv1dDyn` to preserve the extreme fast-path.
//!
//! ## Source of truth
//! - `NAM/conv1d.h:11-136` (`Conv1D` with `_num_groups`, `_is_depthwise`)
//! - `NAM/conv1d.cpp:55-252` (grouped weight loading + depthwise execution)
//! - `NAM/film.h:28-85` (`_cond_to_scale_shift` pattern)

use crate::common::diagnostics::NamErrorCode;
use crate::math::common::AlignedVec;
use crate::models::wavenet::common::MAX_KERNEL;

/// Scalar reference grouped/depthwise 1D convolution kernels.
pub mod reference;
/// AVX2 SIMD grouped and depthwise 1D convolution kernels.
pub mod simd;

pub use reference::{grouped_conv1d_block_ref, grouped_conv1d_single_frame_ref};

use simd::{grouped_conv1d_single_frame_simd, process_single_frame_depthwise_avx2};

/// Grouped dilated causal Conv1D with interleaved-4-wide weights and a
/// depthwise tap-major SoA copy.
///
/// Divides input and output channels into `groups` independent sub-convolutions.
/// Each group operates on `in_per_group = in_ch / groups` input channels and
/// produces `out_per_group = out_ch / groups` output channels — no cross-group
/// connections.
///
/// When `groups == in_ch && groups == out_ch` this is a **depthwise** convolution:
/// each channel is filtered independently.
#[derive(Clone)]
#[repr(align(64))]
pub struct A2GroupedConv1d {
    /// Grouped-conv weights.
    ///
    /// The grouped-interleaved-4-wide `[group][num_blocks][kernel][in_per_group][4]`
    /// block comes first and is consumed by the general kernel and by
    /// [`reference::grouped_conv1d_single_frame_ref`].
    ///
    /// Depthwise convolutions append a tap-major SoA copy
    /// `[kernel][channel]` after that block; the depthwise kernel reads it by
    /// offset, so the hot general path keeps the historical field layout and
    /// the reference keeps validating the pre-repack bytes.
    pub(crate) weights: AlignedVec<f32>,
    /// Bias vector `[out_ch]`.
    pub(crate) bias: AlignedVec<f32>,
    /// Whether to add bias to the accumulator.
    pub(crate) do_bias: bool,
    /// Temporal dilation factor.
    pub(crate) dilation: usize,
    /// Number of input channels (must be divisible by `groups`).
    pub(crate) in_ch: usize,
    /// Number of output channels (must be divisible by `groups`).
    pub(crate) out_ch: usize,
    /// Number of groups for the grouped convolution.
    pub(crate) groups: usize,
    /// Input channels per group (`in_ch / groups`).
    pub(crate) in_per_group: usize,
    /// Output channels per group (`out_ch / groups`).
    pub(crate) out_per_group: usize,
    /// Number of 4-channel blocks per group (`ceil(out_per_group / 4)`).
    pub(crate) num_blocks_per_group: usize,
    /// Total 4-channel blocks across all groups (`groups * num_blocks_per_group`).
    pub(crate) total_blocks: usize,
    /// Kernel size.
    pub(crate) kernel: usize,
}

impl A2GroupedConv1d {
    /// Returns the number of heap bytes owned by this grouped convolution.
    ///
    /// Covers the grouped-interleaved weight matrix (including the optional
    /// depthwise tap-major tail) and the bias vector.
    #[inline]
    pub fn memory_bytes(&self) -> usize {
        self.weights.memory_bytes() + self.bias.memory_bytes()
    }

    /// Builds a grouped conv1d from raw NAM JSON row-major weights.
    ///
    /// `raw_weights` is in `[out_ch][in_ch][kernel]` order.
    /// The constructor permutes to grouped-interleaved-4-wide:
    /// `[group][num_blocks][kernel][in_per_group][4]`.
    ///
    /// # Errors
    /// Returns [`NamErrorCode::InvalidModelTopology`] when `in_ch == 0`,
    /// `out_ch == 0`, `groups == 0`, `dilation == 0`,
    /// `dilation > MAX_DILATION`, when `kernel` is zero or exceeds
    /// `MAX_KERNEL`, when `in_ch`/`out_ch` are not exactly divisible by
    /// `groups`, or when geometry/lookback calculations overflow. Returns
    /// [`NamErrorCode::WeightCountMismatch`] when `raw_weights` does not hold
    /// exactly `(out_ch * in_ch / groups) * kernel` values, or when `raw_bias`
    /// is absent, short, or mismatched with `out_ch` (when `do_bias` is enabled,
    /// or when a non-empty bias vector is supplied with `do_bias` disabled).
    /// The constructor is reachable from hostile `.nam` parsing (public loader
    /// path), so every violation is a typed `Err` — never `assert!`, which
    /// would panic the host process in release builds too (F-RES2-01).
    /// Rejection logging happens at the off-RT loader call site (this file also
    /// hosts the SIMD hot-path kernels, so no `log::` calls are allowed here).
    pub fn new(
        raw_weights: &[f32],
        raw_bias: &[f32],
        do_bias: bool,
        dilation: usize,
        in_ch: usize,
        out_ch: usize,
        kernel: usize,
        groups: usize,
    ) -> Result<Self, NamErrorCode> {
        if in_ch == 0
            || out_ch == 0
            || groups == 0
            || dilation == 0
            || dilation > crate::loader::nam_json::MAX_DILATION
            || !in_ch.is_multiple_of(groups)
            || !out_ch.is_multiple_of(groups)
        {
            return Err(NamErrorCode::InvalidModelTopology);
        }
        // The SIMD kernels read taps through a fixed `MAX_KERNEL`-entry pointer
        // array with `get_unchecked(k)` (`simd.rs`, `tap_ptrs`), so a `kernel`
        // beyond the ceiling would index past the array and dereference
        // null/garbage pointers. Defense-in-depth mirroring the validated
        // `Conv1dDyn::try_from_parts` ceiling — hostile input must not rely on
        // the loader's upstream validation alone.
        if kernel == 0 || kernel > MAX_KERNEL {
            return Err(NamErrorCode::InvalidModelTopology);
        }
        if dilation.checked_mul(kernel.saturating_sub(1)).is_none() {
            return Err(NamErrorCode::InvalidModelTopology);
        }
        // The divisibility checks above make `out_ch / groups` exact, so this
        // product equals `out_ch * in_ch / groups` with no truncation;
        // `checked_mul` keeps hostile dimensions from wrapping the expected
        // count into a bogus (smaller) contract.
        let expected_weights = (out_ch / groups)
            .checked_mul(in_ch)
            .and_then(|prod| prod.checked_mul(kernel));
        let Some(expected_weights) = expected_weights else {
            return Err(NamErrorCode::WeightCountMismatch);
        };
        if raw_weights.len() != expected_weights {
            return Err(NamErrorCode::WeightCountMismatch);
        }

        let in_per_group = in_ch / groups;
        let out_per_group = out_ch / groups;
        let num_blocks_per_group = out_per_group.div_ceil(4);
        let total_blocks = groups
            .checked_mul(num_blocks_per_group)
            .ok_or(NamErrorCode::InvalidModelTopology)?;
        let total_padded = total_blocks
            .checked_mul(4)
            .and_then(|p| p.checked_mul(in_per_group))
            .and_then(|p| p.checked_mul(kernel))
            .ok_or(NamErrorCode::InvalidModelTopology)?;
        let is_depthwise = groups == in_ch && groups == out_ch;

        // Depthwise appends a compact `[kernel][channel]` SoA tail after the
        // interleaved block; every other shape uses exactly `total_padded`.
        let soa_len = if is_depthwise {
            kernel
                .checked_mul(in_ch)
                .ok_or(NamErrorCode::InvalidModelTopology)?
        } else {
            0
        };
        let total_alloc = total_padded
            .checked_add(soa_len)
            .ok_or(NamErrorCode::InvalidModelTopology)?;
        let mut weights = AlignedVec::new(total_alloc, 0.0f32)?;

        // Bias contract (R-18):
        // When `do_bias` is true, `raw_bias` must hold exactly `out_ch` elements.
        // If `raw_bias` is absent/empty or short (`raw_bias.len() < out_ch`), the
        // constructor rejects it with `WeightCountMismatch` before SIMD accesses.
        // When `do_bias` is false, `raw_bias` may be empty (in which case `bias`
        // is safely pre-allocated with `out_ch` zeros for alignment and safe bounds),
        // or hold exactly `out_ch` elements; any non-empty mismatched slice is rejected.
        let bias = if do_bias {
            if raw_bias.len() != out_ch {
                return Err(NamErrorCode::WeightCountMismatch);
            }
            AlignedVec::from_vec(raw_bias.to_vec())?
        } else if raw_bias.is_empty() {
            AlignedVec::new(out_ch, 0.0f32)?
        } else {
            if raw_bias.len() != out_ch {
                return Err(NamErrorCode::WeightCountMismatch);
            }
            AlignedVec::from_vec(raw_bias.to_vec())?
        };

        pack_grouped_weights(
            &mut weights,
            raw_weights,
            groups,
            in_per_group,
            out_per_group,
            num_blocks_per_group,
            kernel,
            is_depthwise,
            total_padded,
        );

        let conv = Self {
            weights,
            bias,
            do_bias,
            dilation,
            in_ch,
            out_ch,
            groups,
            in_per_group,
            out_per_group,
            num_blocks_per_group,
            total_blocks,
            kernel,
        };
        if !conv.is_sound() {
            return Err(NamErrorCode::InvalidModelTopology);
        }
        Ok(conv)
    }

    /// Validates that this grouped convolution can receive an in-place runtime
    /// update matching `(in_ch, out_ch, kernel, dilation, groups)`.
    #[inline]
    pub(crate) fn is_update_valid(
        &self,
        in_ch: usize,
        out_ch: usize,
        kernel: usize,
        dilation: usize,
        groups: usize,
    ) -> bool {
        self.do_bias
            && self.in_ch == in_ch
            && self.out_ch == out_ch
            && self.kernel == kernel
            && self.dilation == dilation
            && self.groups == groups
            && self.is_sound()
    }

    /// Repacks raw NAM JSON `[out_ch][in_ch][kernel]` weights and bias into
    /// this convolution's prepared buffers without allocating.
    ///
    /// Caller must have validated [`Self::is_update_valid`] and slice lengths
    /// (`raw_weights.len() == (out_ch / groups) * in_ch * kernel`,
    /// `raw_bias.len() == out_ch`) beforehand.
    #[inline]
    pub(crate) fn update_weights(&mut self, raw_weights: &[f32], raw_bias: &[f32]) {
        let is_depthwise = self.groups == self.in_ch && self.groups == self.out_ch;
        let total_padded = self.total_blocks * 4 * self.in_per_group * self.kernel;
        pack_grouped_weights(
            &mut self.weights,
            raw_weights,
            self.groups,
            self.in_per_group,
            self.out_per_group,
            self.num_blocks_per_group,
            self.kernel,
            is_depthwise,
            total_padded,
        );
        self.bias.copy_from_slice(raw_bias);
    }

    /// Returns whether this grouped convolution still satisfies every invariant
    /// the unchecked SIMD kernels rely on.
    ///
    /// The fields are private and only the constructor mutates them, but this
    /// predicate is the shared release-stable gate used by the safe
    /// single-frame helper, which may receive a grouped conv through the public
    /// `A2Conv1d` wrappers. It also cross-checks the derived layout fields
    /// (`in_per_group`, `out_per_group`, `num_blocks_per_group`,
    /// `total_blocks`) that the kernels index directly against the canonical
    /// geometry, so a future layout change cannot silently pass validation with
    /// a buffer smaller than the kernel reads.
    #[inline]
    pub(crate) fn is_sound(&self) -> bool {
        let groups = self.groups;
        if groups == 0 || self.in_ch == 0 || self.out_ch == 0 {
            return false;
        }
        if !self.in_ch.is_multiple_of(groups) || !self.out_ch.is_multiple_of(groups) {
            return false;
        }
        if self.kernel == 0 || self.kernel > MAX_KERNEL {
            return false;
        }
        if self
            .dilation
            .checked_mul(self.kernel.saturating_sub(1))
            .is_none()
        {
            return false;
        }

        let in_per_group = self.in_ch / groups;
        let out_per_group = self.out_ch / groups;
        let blocks_per_group = out_per_group.div_ceil(4);
        if self.in_per_group != in_per_group
            || self.out_per_group != out_per_group
            || self.num_blocks_per_group != blocks_per_group
        {
            return false;
        }
        let Some(total_blocks) = groups.checked_mul(blocks_per_group) else {
            return false;
        };
        if self.total_blocks != total_blocks {
            return false;
        }
        let Some(interleaved) = total_blocks
            .checked_mul(4)
            .and_then(|total| total.checked_mul(in_per_group))
            .and_then(|total| total.checked_mul(self.kernel))
        else {
            return false;
        };
        let required = if groups == self.in_ch && groups == self.out_ch {
            let Some(soa) = self.kernel.checked_mul(self.in_ch) else {
                return false;
            };
            let Some(total) = interleaved.checked_add(soa) else {
                return false;
            };
            total
        } else {
            interleaved
        };
        if self.weights.len() < required {
            return false;
        }
        if self.do_bias && self.bias.len() < self.out_ch {
            return false;
        }
        true
    }

    /// Returns the grouped-interleaved weight slice.
    #[inline(always)]
    pub fn weights(&self) -> &[f32] {
        &self.weights
    }

    /// Returns the bias slice (`[out_ch]`).
    #[inline(always)]
    pub fn bias(&self) -> &[f32] {
        &self.bias
    }

    /// Returns whether bias is enabled.
    #[inline(always)]
    pub fn do_bias(&self) -> bool {
        self.do_bias
    }

    /// Returns the temporal dilation factor.
    #[inline(always)]
    pub fn dilation(&self) -> usize {
        self.dilation
    }

    /// Returns the number of input channels.
    #[inline(always)]
    pub fn in_ch(&self) -> usize {
        self.in_ch
    }

    /// Returns the number of output channels.
    #[inline(always)]
    pub fn out_ch(&self) -> usize {
        self.out_ch
    }

    /// Returns the number of groups.
    #[inline(always)]
    pub fn groups(&self) -> usize {
        self.groups
    }

    /// Returns the number of input channels per group.
    #[inline(always)]
    pub fn in_per_group(&self) -> usize {
        self.in_per_group
    }

    /// Returns the number of output channels per group.
    #[inline(always)]
    pub fn out_per_group(&self) -> usize {
        self.out_per_group
    }

    /// Returns the number of 4-channel blocks per group.
    #[inline(always)]
    pub fn num_blocks_per_group(&self) -> usize {
        self.num_blocks_per_group
    }

    /// Returns the total number of 4-channel blocks across all groups.
    #[inline(always)]
    pub fn total_blocks(&self) -> usize {
        self.total_blocks
    }

    /// Returns the kernel size.
    #[inline(always)]
    pub fn kernel(&self) -> usize {
        self.kernel
    }

    /// Processes a single frame through the grouped dilated convolution using SIMD AVX2.
    /// Dispatches to the depthwise fast-path when `groups == in_ch == out_ch`,
    /// otherwise uses the general grouped AVX2 kernel.
    ///
    /// # Safety
    /// `layer_buffer` must contain valid elements for the dilated tap indices.
    /// `out_frame` must have length at least `self.out_ch`.
    #[inline(always)]
    /// # Safety
    ///
    /// Caller must ensure `layer_buffer`, `out_frame`, and optional `mixin` satisfy
    /// the layer's channel and frame-index bounds and active SIMD CPU features.
    pub unsafe fn process_single_frame(
        &self,
        layer_buffer: &[f32],
        out_frame: &mut [f32],
        frame_idx: usize,
        mixin: Option<&[f32]>,
    ) {
        assert!(
            out_frame.len() >= self.out_ch,
            "out_frame len {} < out_ch {}",
            out_frame.len(),
            self.out_ch
        );
        let lookback = self.dilation * (self.kernel.saturating_sub(1));
        assert!(
            frame_idx >= lookback,
            "frame_idx {} < lookback {} (dilation={} * kernel-1={})",
            frame_idx,
            lookback,
            self.dilation,
            self.kernel.saturating_sub(1)
        );
        let end_idx = frame_idx
            .checked_add(1)
            .and_then(|f| f.checked_mul(self.in_ch))
            .expect("frame_idx overflow");
        assert!(
            layer_buffer.len() >= end_idx,
            "layer_buffer len {} < (frame_idx {} + 1) * in_ch {} ({})",
            layer_buffer.len(),
            frame_idx,
            self.in_ch,
            end_idx
        );
        assert!(
            mixin.is_none_or(|m| m.len() >= self.out_ch),
            "mixin len {:?} < out_ch {}",
            mixin.map(|m| m.len()),
            self.out_ch
        );

        // SAFETY: the `assert!`s above guarantee the documented preconditions of this
        // `unsafe fn`: `out_frame.len() >= self.out_ch`, `frame_idx >= lookback`,
        // `layer_buffer.len() >= (frame_idx + 1) * self.in_ch`, and the `mixin` length check,
        // keeping the raw pointer arithmetic in the kernels in-bounds.
        unsafe {
            if self.groups == self.in_ch && self.groups == self.out_ch {
                process_single_frame_depthwise_avx2(self, layer_buffer, out_frame, frame_idx);
                if let Some(m) = mixin {
                    for c in 0..self.out_ch {
                        *out_frame.get_unchecked_mut(c) += *m.get_unchecked(c);
                    }
                }
            } else {
                grouped_conv1d_single_frame_simd(self, layer_buffer, out_frame, frame_idx, mixin);
            }
        }
    }

    /// Processes a block of `num_frames` consecutive frames.
    ///
    /// # Safety
    /// `layer_buffer` must be large enough for the dilated lookback.
    /// `block` must have size at least `num_frames * out_ch`.
    #[cfg(test)]
    #[inline(always)]
    pub(crate) unsafe fn process_block(
        &self,
        layer_buffer: &[f32],
        block: &mut [f32],
        buffer_start: usize,
        num_frames: usize,
        mixin: Option<&[f32]>,
    ) {
        // SAFETY-CRITICAL: gates the per-frame slicing below, which feeds
        // directly into the unsafe SIMD kernel's raw pointer arithmetic.
        // Must be `assert!`, not `debug_assert!` — see note in
        // `process_single_frame` above.
        assert!(
            block.len() >= num_frames * self.out_ch,
            "process_block: block len {} < num_frames {} * out_ch {}",
            block.len(),
            num_frames,
            self.out_ch
        );
        assert!(
            mixin.is_none_or(|m| m.len() >= num_frames * self.out_ch),
            "process_block: mixin len {:?} < num_frames {} * out_ch {}",
            mixin.map(|m| m.len()),
            num_frames,
            self.out_ch
        );
        for f in 0..num_frames {
            let out_slice = &mut block[f * self.out_ch..(f + 1) * self.out_ch];
            let m = mixin.map(|full| &full[f * self.out_ch..(f + 1) * self.out_ch]);
            // SAFETY: the asserts above guarantee `out_slice` has exactly `self.out_ch`
            // elements and `m` (if present) has at least `self.out_ch`; the kernel
            // re-asserts the `layer_buffer`/`frame_idx` lookback bounds before any raw
            // pointer arithmetic.
            unsafe {
                grouped_conv1d_single_frame_simd(
                    self,
                    layer_buffer,
                    out_slice,
                    buffer_start + f,
                    m,
                );
            }
        }
    }

    /// Frame-tiled (T=8) AArch64 NEON block convolution without mixin.
    ///
    /// # Safety
    /// Caller must run on aarch64 (baseline NEON). All slice bounds are checked
    /// fail-closed before raw pointer access.
    #[cfg(target_arch = "aarch64")]
    #[inline]
    pub(crate) unsafe fn process_block_no_mixin_neon(
        &self,
        layer_buffer: &[f32],
        z_out: &mut [f32],
        frame_start: usize,
        num_frames: usize,
    ) {
        // SAFETY: NEON is baseline on aarch64 and `simd::process_block_no_mixin_neon`
        // validates all slice lengths and geometry fail-closed.
        unsafe {
            simd::process_block_no_mixin_neon(self, layer_buffer, z_out, frame_start, num_frames);
        }
    }

    /// Frame-tiled (T=8) x86-64-v3 block convolution without mixin.
    ///
    /// # Safety
    /// Caller must run on a CPU with AVX2+FMA (x86-64-v3). All slice bounds are checked
    /// fail-closed before raw pointer access.
    #[cfg(target_arch = "x86_64")]
    #[inline]
    pub(crate) unsafe fn process_block_no_mixin_avx2(
        &self,
        layer_buffer: &[f32],
        z_out: &mut [f32],
        frame_start: usize,
        num_frames: usize,
    ) {
        // SAFETY: AVX2+FMA is the x86-64-v3 caller contract and
        // `simd::process_block_no_mixin_avx2` validates all slice lengths and geometry
        // fail-closed.
        unsafe {
            simd::process_block_no_mixin_avx2(self, layer_buffer, z_out, frame_start, num_frames);
        }
    }
}

#[cfg(test)]
pub(crate) fn make_test_weights_grouped(
    in_ch: usize,
    out_ch: usize,
    kernel: usize,
    groups: usize,
    seed: u32,
) -> (Vec<f32>, Vec<f32>) {
    let total_w = (out_ch * in_ch / groups) * kernel;
    let mut raw_weights = Vec::with_capacity(total_w);
    let mut state = seed;
    for _ in 0..total_w {
        state = state.wrapping_mul(1664525).wrapping_add(1013904223);
        raw_weights.push(((state as f32) / (u32::MAX as f32)) * 0.5 - 0.25);
    }
    let mut bias = Vec::with_capacity(out_ch);
    for _ in 0..out_ch {
        state = state.wrapping_mul(1664525).wrapping_add(1013904223);
        bias.push(((state as f32) / (u32::MAX as f32)) * 0.2 - 0.1);
    }
    (raw_weights, bias)
}

#[cfg(test)]
pub(crate) fn make_layer_buffer(buf_frames: usize, in_ch: usize, seed: u32) -> Vec<f32> {
    let mut buf = vec![0.0f32; buf_frames * in_ch];
    let mut state = seed;
    for val in &mut buf {
        state = state.wrapping_mul(1664525).wrapping_add(1013904223);
        *val = ((state as f32) / (u32::MAX as f32)) * 2.0 - 1.0;
    }
    buf
}

/// Repacks raw NAM JSON `[out_ch][in_ch][kernel]` weights into
/// grouped-interleaved-4-wide storage plus the optional depthwise SoA tail.
#[inline]
fn pack_grouped_weights(
    weights: &mut [f32],
    raw_weights: &[f32],
    groups: usize,
    in_per_group: usize,
    out_per_group: usize,
    num_blocks_per_group: usize,
    kernel: usize,
    is_depthwise: bool,
    total_padded: usize,
) {
    weights[..total_padded].fill(0.0);
    for g in 0..groups {
        for b in 0..num_blocks_per_group {
            for k in 0..kernel {
                for ic in 0..in_per_group {
                    for lane in 0..4 {
                        let out_idx = b * 4 + lane;
                        if out_idx < out_per_group {
                            let src = g * (out_per_group * in_per_group * kernel)
                                + out_idx * (in_per_group * kernel)
                                + ic * kernel
                                + k;
                            let dst = g * (num_blocks_per_group * kernel * in_per_group * 4)
                                + b * (kernel * in_per_group * 4)
                                + k * (in_per_group * 4)
                                + ic * 4
                                + lane;
                            weights[dst] = raw_weights[src];
                        }
                    }
                }
            }
        }
    }

    // Depthwise compact repack appended after the interleaved block:
    // collapse the one-valid-lane 4-wide blocks to `[kernel][channel]`.
    if is_depthwise {
        let soa_base = total_padded;
        for g in 0..groups {
            for k in 0..kernel {
                weights[soa_base + k * groups + g] = weights[g * (kernel * 4) + k * 4];
            }
        }
    }
}

#[cfg(test)]
#[path = "../grouped_conv1d_test.rs"]
mod tests;
