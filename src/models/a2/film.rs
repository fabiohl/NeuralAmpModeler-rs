// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Fábio Henrique de Lima Silva (fhl.bsb@gmail.com) All rights reserved.

//! Feature-wise Linear Modulation (FiLM) module for the NAM A2 architecture.
//!
//! FiLM enables the model to adapt its behavior based on external
//! conditioning signals, applying per-channel scale and shift:
//!
//! `output[c] = input[c] * scale[c] + shift[c]`
//!
//! The `_cond_to_scale_shift` operation (C++ `NAM/film.h:28-85`) maps
//! the condition vector to per-channel scale+shift via a Conv1x1
//! implemented as a dense GEMV (matrix-vector multiply with AVX2 FMA).
//!
//! # RT-Safety
//! - The `scale_shift_buf` is pre-allocated in `load()` — zero allocation
//!   on the hot-path.
//! - The `apply_modulation` inner loop uses `chunks_exact_mut` with no
//!   internal branches.
//! - All SIMD operates on 64-byte aligned `AlignedVec` buffers.
//!
//! # Source of truth
//! - `NAM/film.h:28-85` (`_cond_to_scale_shift` via Conv1x1 / Dense)
//! - `NeuralAmpModelerCore/NAM/film.cpp` (per-channel modulation)

pub(crate) mod modulation;
pub use modulation::FiLMModulationError;

#[cfg(any(not(target_arch = "aarch64"), test))]
mod avx2;
#[cfg(target_arch = "aarch64")]
mod neon;

#[cfg(any(not(target_arch = "aarch64"), test))]
use avx2::dot_product_avx2;
#[cfg(target_arch = "x86_64")]
use avx2::{dot_masked_avx2, fma_rows_avx2, tail_mask_avx2};

use crate::common::diagnostics::NamErrorCode;
use crate::math::common::AlignedVec;

#[cfg(not(target_arch = "aarch64"))]
use crate::arch::simd::*;

/// Configuration for a FiLM layer or operation.
///
/// Corresponds to the `_FiLMParams` struct in C++.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FiLMConfig {
    /// Whether FiLM is active at this location.
    pub active: bool,
    /// Whether to apply both scale and shift (true) or only scale (false).
    pub shift: bool,
    /// Number of groups for grouped convolution in the conditioning submodule.
    pub groups: u32,
}

impl Default for FiLMConfig {
    fn default() -> Self {
        Self {
            active: false,
            shift: true,
            groups: 1,
        }
    }
}

/// Concrete FiLM layer — `_cond_to_scale_shift` + per-channel modulation.
///
/// # Weight layout
/// Row-major `[out_rows][cond_size]` where:
/// - When `groups == 1`: `out_rows = channels * (shift ? 2 : 1)`.
///   First `channels` rows produce `scale`; next `channels` rows produce `shift`.
/// - When `groups > 1`: weights are partitioned into `groups` independent blocks,
///   each of size `out_per_group * (cond_size / groups)`.
///
/// The `scale_shift_buf` always has `channels * 2` elements — when `shift == false`
/// the second half remains zero so the modulation step stays branch-free.
#[derive(Clone)]
#[repr(align(64))]
pub struct FiLMLayer {
    /// FiLM configuration (active, shift, groups).
    pub config: FiLMConfig,
    /// Dimension of the conditioning vector.
    pub cond_size: usize,
    /// Number of feature channels to modulate.
    pub channels: usize,
    /// Row-major weight matrix for `_cond_to_scale_shift`.
    pub weights: AlignedVec<f32>,
    /// Bias vector, indexed by global output channel.
    pub bias: AlignedVec<f32>,
    /// Pre-allocated scratch buffer: `[scale[..channels], shift[..channels]]`.
    scale_shift_buf: AlignedVec<f32>,
    // Set only after a complete, validated host modulation update.
    precomputed_modulation: bool,
}

impl FiLMLayer {
    /// Returns the number of heap bytes owned by this FiLM modulation layer.
    ///
    /// Covers the modulation weight matrix, the bias vector and the
    /// pre-allocated scale/shift scratch buffer.
    #[inline]
    pub fn memory_bytes(&self) -> usize {
        self.weights.memory_bytes() + self.bias.memory_bytes() + self.scale_shift_buf.memory_bytes()
    }

    /// Allocates a FiLM layer with the given topology and copies in the weights.
    ///
    /// `weights` must hold at least `groups * out_per_group * cond_per_group`
    /// elements — the exact extent walked by [`FiLMLayer::process`] via
    /// `get_unchecked` (see `cond_to_scale_shift`). The constructor owns this
    /// invariant so the hot-path reader never depends on caller discipline
    /// (pattern: `A2HeadConv::new_with_kernel`).
    ///
    /// # Buffers
    /// `scale_shift_buf` is pre-allocated here — no heap traffic on the DSP
    /// hot-path.
    ///
    /// # Errors
    /// Returns [`NamErrorCode::InvalidModelTopology`] for `groups == 0`
    /// (division by zero in the grouped reader; defense-in-depth — the JSON
    /// parser already rejects it, but `FiLMConfig` is a plain public struct)
    /// and [`NamErrorCode::WeightCountMismatch`] when `weights` cannot cover
    /// the row layout above (count overflow included).
    pub fn load(
        config: FiLMConfig,
        cond_size: usize,
        channels: usize,
        weights: Vec<f32>,
        bias: Vec<f32>,
    ) -> Result<Self, NamErrorCode> {
        // Mirror of the `cond_to_scale_shift` row layout (truncated per-group
        // divisions included), so the check proves exactly what the hot-path
        // reads — no more, no less.
        let groups = config.groups as usize;
        if groups == 0 {
            return Err(NamErrorCode::InvalidModelTopology);
        }
        let out_rows = if config.shift {
            channels.checked_mul(2)
        } else {
            Some(channels)
        };
        let Some(out_rows) = out_rows else {
            return Err(NamErrorCode::WeightCountMismatch);
        };
        let cond_per_group = cond_size / groups;
        let out_per_group = out_rows / groups;
        let Some(needed_rows) = out_per_group
            .checked_mul(cond_per_group)
            .and_then(|rows| rows.checked_mul(groups))
        else {
            return Err(NamErrorCode::WeightCountMismatch);
        };
        if weights.len() < needed_rows {
            return Err(NamErrorCode::WeightCountMismatch);
        }
        let Some(scale_shift_len) = channels.checked_mul(2) else {
            return Err(NamErrorCode::WeightCountMismatch);
        };
        let expected_bias = out_rows;
        let mut bias_padded = bias;
        if bias_padded.len() < expected_bias {
            bias_padded.resize(expected_bias, 0.0);
        }
        Ok(Self {
            config,
            cond_size,
            channels,
            weights: AlignedVec::from_vec(weights)?,
            bias: AlignedVec::from_vec(bias_padded)?,
            scale_shift_buf: AlignedVec::new(scale_shift_len, 0.0f32)?,
            precomputed_modulation: false,
        })
    }

    /// Processes FiLM modulation over the input buffer.
    ///
    /// 1. `_cond_to_scale_shift`: maps `condition` → `scale[..channels]` +
    ///    `shift[..channels]` via a dense GEMV with AVX2 FMA.
    /// 2. Per-channel modulation: `input[c] = input[c] * scale[c] + shift[c]`.
    ///
    /// With [`Self::set_precomputed_modulation`] active, step 1 is skipped and
    /// the installed scale/shift vectors are reused across samples and blocks.
    ///
    /// # Safety
    /// `condition.len()` must be ≥ `self.cond_size`.
    /// `input.len()` may be ≤ `self.channels` (e.g. activation_post_film on
    /// bottleneck-sized slice when bottleneck < channels).
    /// The CPU must support the crate's architecture baseline: x86-64-v3
    /// (AVX2+FMA) or aarch64 NEON. `.cargo/config.toml` targets x86-64-v3 on
    /// x86, but this method does not runtime-check the host ISA.
    ///
    /// `#[inline]` (relaxed, LLVM-decided) rather than `#[inline(always)]`:
    /// `process_frame_dyn` calls this up to 8× per frame for the grouped-FiLM
    /// A2 topologies, and force-inlining the full `cond_to_scale_shift` +
    /// `apply_modulation` body at every site bloats the per-frame kernel past
    /// the µop-cache, regressing the end-to-end A2-Dynamic FiLM benches by
    /// ~30-45% (measured). The relaxed hint lets LLVM inline where hot and
    /// keep a single out-of-line body where the aggregate call count dominates.
    #[inline]
    pub unsafe fn process(&mut self, input: &mut [f32], condition: &[f32]) {
        debug_assert!(
            condition.len() >= self.cond_size,
            "FiLM process: condition slice length ({}) must be >= cond_size ({})",
            condition.len(),
            self.cond_size
        );
        if !self.precomputed_modulation {
            // SAFETY: `condition.len() >= self.cond_size` is the caller contract
            // above; `cond_to_scale_shift` only reads `cond_size` lanes of
            // `condition` and stays within the `weights`/`bias` buffers whose
            // extents were validated by `load()`. ISA: the x86 build requires a
            // CPU compatible with x86-64-v3 (AVX2+FMA); aarch64 uses baseline
            // NEON. The call does not check runtime CPU support.
            unsafe { self.cond_to_scale_shift(condition) };
        }
        // SAFETY: `apply_modulation` restricts its work to
        // `input.len().min(channels)` and reads only `scale_shift_buf`, which is
        // sized to `channels * 2` at `load()`; it is sound for any `input` slice.
        // ISA: its `_mm256_*` intrinsics are covered by the same x86-64-v3
        // baseline / aarch64 NEON lowering described above.
        unsafe { self.apply_modulation(input) };
    }

    // ── _cond_to_scale_shift ──────────────────────────────────────────

    #[inline(always)]
    unsafe fn cond_to_scale_shift(&mut self, condition: &[f32]) {
        debug_assert!(
            condition.len() >= self.cond_size,
            "FiLM cond_to_scale_shift: condition slice length ({}) must be >= cond_size ({})",
            condition.len(),
            self.cond_size
        );
        #[cfg(target_arch = "aarch64")]
        {
            // SAFETY: NEON is baseline on aarch64 and `cond_to_scale_shift_neon`
            // mirrors the exact same group/row layout validated in `load()`.
            unsafe {
                self.cond_to_scale_shift_neon(condition);
            }
        }
        #[cfg(not(target_arch = "aarch64"))]
        {
            let g = self.config.groups as usize;
            assert!(g > 0, "FiLMLayer groups must be non-zero");
            let out_rows = if self.config.shift {
                self.channels
                    .checked_mul(2)
                    .expect("FiLMLayer channels * 2 overflow")
            } else {
                self.channels
            };
            let cond_per_group = self.cond_size / g;
            let out_per_group = out_rows / g;
            let needed_w = g
                .checked_mul(out_per_group)
                .and_then(|v| v.checked_mul(cond_per_group))
                .expect("FiLMLayer weight extent overflow");
            assert!(
                self.weights.len() >= needed_w
                    && self.bias.len() >= out_rows
                    && self.scale_shift_buf.len()
                        >= self
                            .channels
                            .checked_mul(2)
                            .expect("FiLMLayer channels * 2 overflow"),
                "FiLMLayer buffers inconsistent with geometry"
            );

            if cond_per_group == 1 {
                for grp in 0..g {
                    let base = grp * out_per_group;
                    // SAFETY: `load()` guarantees `weights` covers `g * out_per_group`
                    // rows of one tap, `bias` covers `out_rows >= base + out_per_group`,
                    // `scale_shift_buf` covers `2 * channels >= out_rows`, and
                    // `condition` covers `g` taps (`cond_size >= g` since `cond_per_group == 1`).
                    unsafe {
                        fma_rows_avx2(
                            self.weights.as_ptr().add(base),
                            self.bias.as_ptr().add(base),
                            *condition.get_unchecked(grp),
                            self.scale_shift_buf.as_mut_ptr().add(base),
                            out_per_group,
                        );
                    }
                }
            } else {
                for grp in 0..g {
                    // SAFETY: `process` requires `condition.len() >= cond_size` and
                    // `grp < g`, so `grp * cond_per_group .. (grp + 1) * cond_per_group`
                    // lies within `cond_size` (truncated `cond_per_group` keeps the
                    // upper bound ≤ `cond_size`).
                    let cond_slice = unsafe {
                        condition.get_unchecked(grp * cond_per_group..(grp + 1) * cond_per_group)
                    };
                    let w_offset = grp * out_per_group * cond_per_group;

                    for row in 0..out_per_group {
                        // Conv1x1 groups partition all output rows; scale/shift are
                        // split only after projection, not within each group.
                        let global_out = grp * out_per_group + row;

                        // SAFETY: `load()` sizes `bias` to at least `channels` (or
                        // `2 * channels` when shifting) and `global_out < out_rows`, so
                        // this read is in bounds.
                        let mut sum = unsafe { *self.bias.get_unchecked(global_out) };
                        let w_start = w_offset + row * cond_per_group;
                        // SAFETY: `load()` guarantees `weights.len() >= groups *
                        // out_per_group * cond_per_group` (same truncated-division
                        // layout), so `w_start + cond_per_group` ≤ that extent for
                        // every `grp < g`, `row < out_per_group`.
                        let w_row = unsafe {
                            self.weights
                                .get_unchecked(w_start..w_start + cond_per_group)
                        };
                        // SAFETY: `cond_slice` and `w_row` both hold `cond_per_group`
                        // elements. Short taps use masked AVX2 lanes (no tail reads past
                        // the slice); long taps use the bit-pinned `dot_product_avx2`.
                        sum += unsafe {
                            if cond_per_group < 8 {
                                dot_masked_avx2(w_row, cond_slice)
                            } else {
                                dot_product_avx2(w_row, cond_slice)
                            }
                        };
                        // SAFETY: `scale_shift_buf` always has `channels * 2` elements
                        // and `global_out < out_rows <= 2 * channels`.
                        unsafe { *self.scale_shift_buf.get_unchecked_mut(global_out) = sum };
                    }
                }
            }

            if !self.config.shift {
                for c in self.channels..self.channels * 2 {
                    // SAFETY: `scale_shift_buf` has `channels * 2` elements, so
                    // `c < channels * 2` is in bounds.
                    unsafe { *self.scale_shift_buf.get_unchecked_mut(c) = 0.0 };
                }
            }
        }
    }

    // ── Per-channel modulation ────────────────────────────────────────

    /// `input[c] *= scale[c]; input[c] += shift[c]` — AVX2 8-wide on x86-64, NEON 4-wide on aarch64.
    ///
    /// Uses [`as_chunks_mut`](core::slice::slice::as_chunks_mut) for the SIMD
    /// block, yielding fixed-width chunks with compile-time guaranteed width.
    /// The remainder tail uses safe indexing — bounds are guaranteed by the
    /// chunk decomposition.
    #[inline(always)]
    unsafe fn apply_modulation(&mut self, input: &mut [f32]) {
        let scale = &self.scale_shift_buf[..self.channels];
        let shift = &self.scale_shift_buf[self.channels..self.channels * 2];
        let limit = input.len().min(self.channels);

        #[cfg(target_arch = "aarch64")]
        {
            use core::arch::aarch64::{vfmaq_f32, vld1q_f32, vst1q_f32};
            let (in_chunks, in_rem) = input[..limit].as_chunks_mut::<4>();
            let (scale_chunks, _) = scale[..limit].as_chunks::<4>();
            let (shift_chunks, _) = shift[..limit].as_chunks::<4>();
            for i in 0..in_chunks.len() {
                // SAFETY: `in_chunks`, `scale_chunks`, and `shift_chunks` all hold
                // `limit / 4` initialized 4-f32 chunks; NEON is baseline on aarch64.
                unsafe {
                    let v_in = vld1q_f32(in_chunks[i].as_ptr());
                    let v_scale = vld1q_f32(scale_chunks[i].as_ptr());
                    let v_shift = vld1q_f32(shift_chunks[i].as_ptr());
                    vst1q_f32(in_chunks[i].as_mut_ptr(), vfmaq_f32(v_shift, v_in, v_scale));
                }
            }
            let off = in_chunks.len() * 4;
            for c in 0..in_rem.len() {
                input[off + c] = input[off + c].mul_add(scale[off + c], shift[off + c]);
            }
        }

        #[cfg(not(target_arch = "aarch64"))]
        {
            let (in_chunks, in_rem) = input[..limit].as_chunks_mut::<8>();
            let (scale_chunks, _) = scale[..limit].as_chunks::<8>();
            let (shift_chunks, _) = shift[..limit].as_chunks::<8>();

            for i in 0..in_chunks.len() {
                // SAFETY: `in_chunks`, `scale_chunks`, and `shift_chunks` all have
                // `limit / 8` elements of exactly 8 f32 lanes, so each load reads 8
                // initialized values and the store targets the same 8-lane mutable
                // chunk. `loadu`/`storeu` accept unaligned addresses. ISA: callers must
                // use an x86-64-v3-compatible CPU (AVX2+FMA). This function does not
                // runtime-check CPU support.
                unsafe {
                    let v_in = _mm256_loadu_ps(in_chunks[i].as_ptr());
                    let v_scale = _mm256_loadu_ps(scale_chunks[i].as_ptr());
                    let v_shift = _mm256_loadu_ps(shift_chunks[i].as_ptr());
                    _mm256_storeu_ps(
                        in_chunks[i].as_mut_ptr(),
                        _mm256_fmadd_ps(v_in, v_scale, v_shift),
                    );
                }
            }

            let off = in_chunks.len() * 8;
            let rem = in_rem.len();
            if rem > 0 {
                // SAFETY: `off + rem == limit <= min(input.len(), channels)`, and `scale` /
                // `shift` cover `channels` lanes. The masked loads/store touch only the
                // first `rem` lanes, so no lane past `limit` is read or written.
                unsafe {
                    let mask = tail_mask_avx2(rem);
                    let dst = input.as_mut_ptr().add(off);
                    let v_in = _mm256_maskload_ps(dst, mask);
                    let v_scale = _mm256_maskload_ps(scale.as_ptr().add(off), mask);
                    let v_shift = _mm256_maskload_ps(shift.as_ptr().add(off), mask);
                    _mm256_maskstore_ps(dst, mask, _mm256_fmadd_ps(v_in, v_scale, v_shift));
                }
            }
        }
    }
}

/// Applies one FiLM stage over a contiguous `[nf][ch]` block (`data[..nf * ch]`)
/// with the widest available block kernel for the target.
///
/// This is the single source of truth for "batch one FiLM slot across the whole
/// block": on `x86_64` it dispatches to [`FiLMLayer::process_block_avx2`], on
/// `aarch64` to [`FiLMLayer::process_block_neon`], and on any other target it
/// falls back to the per-frame [`FiLMLayer::process`] loop. All three are
/// bit-exact with one another, so callers never diverge per ISA. Every block
/// kernel validates its own slice lengths fail-closed.
///
/// # Safety
/// The CPU must provide the target's block-kernel ISA (`x86_64`: AVX2+FMA;
/// `aarch64`: NEON baseline). `data` must cover `nf * ch` values, `cond` must
/// hold `nf` frames of the layer's `cond_size` condition channels, and
/// `ch <= film.channels()`.
#[inline]
pub(crate) unsafe fn film_block_apply(
    film: &mut FiLMLayer,
    data: &mut [f32],
    cond: &[f32],
    nf: usize,
    ch: usize,
) {
    #[cfg(target_arch = "x86_64")]
    {
        // SAFETY: caller contract — AVX2+FMA target and validated lengths;
        // `process_block_avx2` re-checks slice extents fail-closed.
        unsafe { film.process_block_avx2(data, cond, nf, ch) };
    }
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: caller contract — NEON baseline and validated lengths;
        // `process_block_neon` re-checks slice extents fail-closed.
        unsafe { film.process_block_neon(data, cond, nf, ch) };
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    {
        for f in 0..nf {
            let cond_slice = &cond[f * film.cond_size..(f + 1) * film.cond_size];
            // SAFETY: caller contract — `cond` holds `nf` condition frames and
            // `data` covers `nf * ch` values with `ch <= film.channels`.
            unsafe { film.process(&mut data[f * ch..(f + 1) * ch], cond_slice) };
        }
    }
}

// ── FilmBlock: mutable FiLM references for block-level dispatch ──────────

/// Bundle of mutable references to the 8 FiLM insertion points in an A2 layer.
///
/// Used by `layer_forward_ch{3,8}_block` to conditionally apply FiLM
/// at the correct positions in the signal chain without per-point parameter
/// explosion.
///
/// Callers must hoist presence tests out of per-frame loops: each `Option`
/// is fixed at load time, so `film.active_mask()` is evaluated once per
/// block and the per-frame path becomes a single predictable `u8` test
/// (see `layer_forward_ch8_block` / `layer_forward_ch3_block`). This keeps
/// the hot loop linear in the I-cache and avoids re-testing 8 pointers
/// per frame.
pub struct FilmBlock<'a> {
    /// FiLM before dilated convolution.
    pub conv_pre_film: Option<&'a mut FiLMLayer>,
    /// FiLM after dilated convolution.
    pub conv_post_film: Option<&'a mut FiLMLayer>,
    /// FiLM before input mixin (same insertion point as conv_post_film).
    pub input_mixin_pre_film: Option<&'a mut FiLMLayer>,
    /// FiLM after input mixin, before activation.
    pub input_mixin_post_film: Option<&'a mut FiLMLayer>,
    /// FiLM before activation (same insertion point as input_mixin_post_film).
    pub activation_pre_film: Option<&'a mut FiLMLayer>,
    /// FiLM after activation.
    pub activation_post_film: Option<&'a mut FiLMLayer>,
    /// FiLM after layer 1x1 residual.
    pub layer1x1_post_film: Option<&'a mut FiLMLayer>,
    /// FiLM after head 1x1 (reserved for future general A2 engine).
    pub head1x1_post_film: Option<&'a mut FiLMLayer>,
}

impl<'a> FilmBlock<'a> {
    /// Creates an empty `FilmBlock` with all fields set to `None`.
    /// Useful for tests and for the fast-path when no FiLM is active.
    pub fn empty() -> Self {
        Self {
            conv_pre_film: None,
            conv_post_film: None,
            input_mixin_pre_film: None,
            input_mixin_post_film: None,
            activation_pre_film: None,
            activation_post_film: None,
            layer1x1_post_film: None,
            head1x1_post_film: None,
        }
    }

    pub(crate) const MASK_CONV_POST: u8 = 1 << 0;
    pub(crate) const MASK_MIXIN_PRE: u8 = 1 << 1;
    pub(crate) const MASK_MIXIN_POST: u8 = 1 << 2;
    pub(crate) const MASK_ACT_PRE: u8 = 1 << 3;
    pub(crate) const MASK_ACT_POST: u8 = 1 << 4;
    pub(crate) const MASK_L1X1_POST: u8 = 1 << 5;

    /// Pre-computed per-insertion-point presence mask for one block dispatch.
    ///
    /// Bit assignment (LSB-first): 0 = `conv_post`, 1 = `mixin_pre`,
    /// 2 = `mixin_post`, 3 = `act_pre`, 4 = `act_post`, 5 = `l1x1_post`.
    /// `conv_pre` is intentionally excluded: it runs once per layer in
    /// `layer_forward_dispatch`, before the block kernel is entered.
    ///
    /// The mask is a plain `u8` snapshot evaluated once per block, so the
    /// per-frame loops below test a single predictable integer instead of
    /// 5-6 `Option` discriminants. Bit-exact: presence is load-time fixed,
    /// no allocation, no behaviour change.
    #[inline(always)]
    pub fn active_mask(&self) -> u8 {
        (self.conv_post_film.is_some() as u8)
            | ((self.input_mixin_pre_film.is_some() as u8) << 1)
            | ((self.input_mixin_post_film.is_some() as u8) << 2)
            | ((self.activation_pre_film.is_some() as u8) << 3)
            | ((self.activation_post_film.is_some() as u8) << 4)
            | ((self.layer1x1_post_film.is_some() as u8) << 5)
    }
}

impl super::layer::A2Layer {
    /// Returns a [`FilmBlock`] with mutable references to all 8 FiLM insertion points.
    #[inline]
    pub fn film_block(&mut self) -> FilmBlock<'_> {
        FilmBlock {
            conv_pre_film: self.conv_pre_film.as_mut(),
            conv_post_film: self.conv_post_film.as_mut(),
            input_mixin_pre_film: self.input_mixin_pre_film.as_mut(),
            input_mixin_post_film: self.input_mixin_post_film.as_mut(),
            activation_pre_film: self.activation_pre_film.as_mut(),
            activation_post_film: self.activation_post_film.as_mut(),
            layer1x1_post_film: self.layer1x1_post_film.as_mut(),
            head1x1_post_film: self.head1x1_post_film.as_mut(),
        }
    }
}

#[cfg(test)]
#[path = "film_test.rs"]
mod tests;
