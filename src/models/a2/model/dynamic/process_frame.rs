// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Fábio Henrique de Lima Silva (fhl.bsb@gmail.com) All rights reserved.

//! WaveNet A2 Dynamic model — per-frame inner processing kernel.
//!
//! The per-stage helpers in this module operate on one frame slice at a time. They
//! are shared by the per-frame driver `process_frame_dyn` and by the stage-major
//! block driver in `process.rs`, which runs each stage over every frame of a block
//! before moving to the next one (so FiLM slots can be applied block-wide).

use crate::math::common::SimdMath;
use crate::models::a2::activations::ActivationType;
use crate::models::a2::gating::{BlendingActivationConfig, GatingActivationConfig};
use crate::models::a2::layer::A2Layer;

use crate::arch::simd::{
    _mm256_add_ps, _mm256_fmadd_ps, _mm256_loadu_ps, _mm256_set1_ps, _mm256_setzero_ps,
    _mm256_storeu_ps,
};

/// Per-frame inner core: optional dilated conv (`DO_CONV = true`), FiLM, mixin,
/// activation/gating/blending, head accumulation, and l1x1 residual for a single
/// frame in one layer.
///
/// When `DO_CONV` is `false`, the caller has already populated `z_scratch[..z_out_ch]`
/// via a block-tiled convolution kernel and only the post-conv pipeline executes.
///
/// `M` is the ISA monomorphization type propagated from the top-level
/// `dispatch_simd!` in [`WaveNetA2Dyn::process`](super::WaveNetA2Dyn::process).
#[expect(
    clippy::too_many_arguments,
    reason = "Audio DSP kernel with many dimension parameters and explicit SIMD indexing — struct consolidation would add indirection overhead in the hot path"
)]
#[inline(always)]
pub(crate) unsafe fn process_frame_dyn<M: SimdMath, const DO_CONV: bool>(
    layer: &mut A2Layer,
    history: &[f32],
    f: usize,
    max_lookback_cols: usize,
    head_wp: usize,
    z_out_ch: usize,
    use_gating: bool,
    use_blending: bool,
    is_first: bool,
    is_last: bool,
    channels: usize,
    head_accum_size: usize,
    bottleneck: usize,
    z_scratch: &mut [f32],
    mixin_scratch: &mut [f32],
    l1x1_scratch: &mut [f32],
    head_accum: &mut [f32],
    layer_in: &mut [f32],
    head1x1_scratch: &mut [f32],
    cond_scratch: &mut [f32],
    gating_config: Option<&GatingActivationConfig>,
    blending_config: Option<&mut BlendingActivationConfig>,
    activation: &ActivationType,
    cond_buf: &[f32],
    cond_size: usize,
    is_hf: bool,
    skip_conv_post: bool,
) {
    let cond_slice = &cond_buf[f * cond_size..(f + 1) * cond_size];

    if DO_CONV {
        let frame_idx = max_lookback_cols + f;
        // 1. Dilated conv → z_scratch.
        // SAFETY: `process_single_frame::<M>` is an `unsafe fn`; its preconditions hold:
        // `history` spans `bs - lookback .. bs + nf*channels` (buffer start already
        // advanced with wrap), `z_scratch[..z_out_ch]` has length ≥ the conv's out channels,
        // `frame_idx = max_lookback_cols + f` allows the kernel lookback taps, and `M`
        // matches the CPU ISA (top-level `dispatch_simd!`).
        unsafe {
            layer.conv.process_single_frame::<M>(
                history,
                &mut z_scratch[..z_out_ch],
                frame_idx,
                None,
            );
        }
    }

    // FiLM post-conv + pre-mixin.
    if !skip_conv_post && let Some(ref mut film) = layer.conv_post_film {
        // SAFETY: `cond_slice` has length exactly `cond_size` (matching this FiLM
        // layer's `cond_size`) and `z_scratch[..z_out_ch]` is a valid in-bounds
        // sub-slice of length ≤ `channels`; both satisfy `film.process`'s
        // documented preconditions.
        unsafe {
            film.process(&mut z_scratch[..z_out_ch], cond_slice);
        }
    }

    // 2. Input mixin — matrix-vector multiply.
    // When input_mixin_pre_film is active, the condition vector is first
    // modulated by FiLM (self-modulation, C++ model.cpp:188-197), then the
    // modulated condition feeds the mixin instead of the raw condition.
    {
        let mut cond_is_modulated = false;
        if let Some(ref mut film) = layer.input_mixin_pre_film {
            debug_assert!(
                cond_size <= cond_scratch.len(),
                "cond_size ({cond_size}) exceeds cond_scratch capacity ({})",
                cond_scratch.len()
            );
            cond_scratch[..cond_size].copy_from_slice(cond_slice);
            // SAFETY: `cond_scratch[..cond_size]` is in-bounds by the `debug_assert!`
            // above (`cond_size <= cond_scratch.len()`), `cond_slice` has length
            // `cond_size` matching this FiLM layer's `cond_size`, and the input slice
            // is a valid sub-slice of length ≤ `channels`; all satisfy `film.process`'s
            // documented preconditions.
            unsafe {
                film.process(&mut cond_scratch[..cond_size], cond_slice);
            }
            cond_is_modulated = true;
        }
        let cond_for_mixin: &[f32] = if cond_is_modulated {
            &cond_scratch[..cond_size]
        } else {
            cond_slice
        };

        if layer.input_mixin_post_film.is_none() {
            // Fast path: no post-mixin FiLM, so accumulate mixin directly into `z_scratch`
            // without a store/load round-trip through `mixin_scratch`.
            // SAFETY: `z_scratch[..z_out_ch]` is in-bounds; `mixin_w` covers the layout
            // validated by the builder for `cond_size` / `mixin_groups`.
            unsafe {
                mixin_accumulate_row(
                    &layer.mixin_w,
                    cond_for_mixin,
                    cond_size,
                    layer.mixin_groups,
                    z_out_ch,
                    &mut z_scratch[..z_out_ch],
                );
            }
        } else {
            // SAFETY: `mixin_scratch[..z_out_ch]` is in-bounds (capacity ≥ `2 * bottleneck`).
            unsafe {
                mixin_store_row(
                    &layer.mixin_w,
                    cond_for_mixin,
                    cond_size,
                    layer.mixin_groups,
                    z_out_ch,
                    &mut mixin_scratch[..z_out_ch],
                );
            }
            // FiLM post-mixin + pre-activation.
            // Apply FiLM on the isolated mixin buffer before summing.
            if let Some(ref mut film) = layer.input_mixin_post_film {
                // SAFETY: `cond_slice` has length exactly `cond_size` (matching this FiLM
                // layer's `cond_size`) and `mixin_scratch[..z_out_ch]` is a valid in-bounds
                // sub-slice of length ≤ `channels`; both satisfy `film.process`'s
                // documented preconditions.
                unsafe {
                    film.process(&mut mixin_scratch[..z_out_ch], cond_slice);
                }
            }
            // SAFETY: both slices hold exactly `z_out_ch` elements.
            unsafe {
                add_row(&mut z_scratch[..z_out_ch], &mixin_scratch[..z_out_ch]);
            }
        }
    }

    if let Some(ref mut film) = layer.activation_pre_film {
        // SAFETY: `cond_slice` has length exactly `cond_size` (matching this FiLM
        // layer's `cond_size`) and `z_scratch[..z_out_ch]` is a valid in-bounds
        // sub-slice of length ≤ `channels`; both satisfy `film.process`'s
        // documented preconditions.
        unsafe {
            film.process(&mut z_scratch[..z_out_ch], cond_slice);
        }
    }

    // 3. Activation or Gating/Blending (`is_hf` hoisted once per block by the
    // caller — avoids a TLS read per frame; LSTM hoist pattern).
    // SAFETY: `z_scratch[..z_out_ch]` is in-bounds; see `activation_row`.
    unsafe {
        activation_row::<M>(
            &mut z_scratch[..z_out_ch],
            bottleneck,
            use_gating,
            use_blending,
            gating_config,
            blending_config,
            activation,
            is_hf,
        );
    }

    // FiLM post-activation.
    if let Some(ref mut film) = layer.activation_post_film {
        // SAFETY: `cond_slice` has length exactly `cond_size` (matching this FiLM
        // layer's `cond_size`) and `z_scratch[..bottleneck]` is a valid in-bounds
        // sub-slice of length ≤ `channels`; both satisfy `film.process`'s
        // documented preconditions.
        unsafe {
            film.process(&mut z_scratch[..bottleneck], cond_slice);
        }
    }

    let head1x1_active = layer.head1x1_active;
    let head_off = (head_wp + f) * head_accum_size;
    if head1x1_active {
        // SAFETY: `z_scratch[..bottleneck]` holds the activation output; `head1x1_scratch`
        // covers `head_accum_size` (see `head1x1_row`).
        unsafe {
            head1x1_row(
                &layer.head1x1_w,
                &layer.head1x1_b,
                &z_scratch[..bottleneck],
                bottleneck,
                head_accum_size,
                head1x1_scratch,
            );
        }
        // FiLM after head1x1 projection (C++ model.cpp:283-287).
        if let Some(ref mut film) = layer.head1x1_post_film {
            // SAFETY: `cond_slice` has length exactly `cond_size` (matching this FiLM
            // layer's `cond_size`) and `head1x1_scratch[..head_accum_size]` is a valid
            // in-bounds sub-slice of length ≤ `channels`; both satisfy `film.process`'s
            // documented preconditions.
            unsafe {
                film.process(&mut head1x1_scratch[..head_accum_size], cond_slice);
            }
        }
        // SAFETY: `head_off + head_accum_size <= head_accum.len()` because the caller's
        // `advance_head_ring` keeps `head_wp + nf <= head_cap`.
        unsafe {
            head_accumulate_row(
                &mut head_accum[head_off..head_off + head_accum_size],
                &head1x1_scratch[..head_accum_size],
                is_first,
            );
        }
    } else {
        debug_assert_eq!(
            bottleneck, head_accum_size,
            "head1x1 must be active when bottleneck != head_accum_size"
        );
        // SAFETY: `bottleneck == head_accum_size` (debug_assert above), so the destination
        // slice stays inside `head_accum` under the same ring bound as above.
        unsafe {
            head_accumulate_row(
                &mut head_accum[head_off..head_off + bottleneck],
                &z_scratch[..bottleneck],
                is_first,
            );
        }
    }

    // 5. L1x1 residual (skip on last layer).
    if !is_last {
        let base = f * channels;
        // SAFETY: `z_scratch[..bottleneck]` is the activation output; `l1x1_scratch`
        // covers `channels` (see `l1x1_row`).
        unsafe {
            l1x1_row(
                &layer.l1x1_w,
                &layer.l1x1_b,
                &z_scratch[..bottleneck],
                bottleneck,
                channels,
                layer.l1x1_groups,
                l1x1_scratch,
            );
        }
        if let Some(ref mut film) = layer.layer1x1_post_film.as_mut() {
            // SAFETY: `cond_slice` has length exactly `cond_size` (matching this FiLM
            // layer's `cond_size`) and `l1x1_scratch[..channels]` is a valid in-bounds
            // sub-slice of length ≤ `channels`; both satisfy `film.process`'s
            // documented preconditions.
            unsafe {
                film.process(&mut l1x1_scratch[..channels], cond_slice);
            }
        }
        // SAFETY: `base + channels <= layer_in.len()` (capacity ≥ `nf * channels`) and
        // `l1x1_scratch[..channels]` is in-bounds.
        unsafe {
            add_row(
                &mut layer_in[base..base + channels],
                &l1x1_scratch[..channels],
            );
        }
    }
}

/// Mixin accumulate: `z[..z_out_ch] += W · cond` for one frame (no post-mixin FiLM).
///
/// Weights are col-major `[in_pg][out_per_g]` per group (col-major transposition in
/// `builder.rs`). Each condition channel broadcasts into 8-wide SIMD FMA over the
/// contiguous output weights.
///
/// # Safety
/// `mixin_w` must hold `num_groups * in_pg * out_per_g` values, `cond` must hold
/// `cond_size` values, `z` must hold `z_out_ch` values, and the CPU must support the
/// x86-64-v3 (AVX2+FMA) / aarch64 NEON build baseline used by the 8-wide paths.
#[inline(always)]
pub(crate) unsafe fn mixin_accumulate_row(
    mixin_w: &[f32],
    cond: &[f32],
    cond_size: usize,
    mixin_groups: u32,
    z_out_ch: usize,
    z: &mut [f32],
) {
    let in_pg = if mixin_groups <= 1 {
        cond_size
    } else {
        cond_size / mixin_groups as usize
    };
    let out_per_g = if mixin_groups <= 1 {
        z_out_ch
    } else {
        z_out_ch / mixin_groups as usize
    };
    let num_groups = mixin_groups.max(1) as usize;

    if cond_size == 1 {
        let c0 = cond[0];
        if z_out_ch >= 8 {
            // SAFETY: `while oc + 8 <= z_out_ch` keeps 8-lane loads/stores within
            // `mixin_w` (`z_out_ch` elems) and `z` (len ≥ `z_out_ch`).
            unsafe {
                let cond_v = _mm256_set1_ps(c0);
                let mut oc = 0;
                while oc + 8 <= z_out_ch {
                    let w = _mm256_loadu_ps(mixin_w.as_ptr().add(oc));
                    let zv = _mm256_loadu_ps(z.as_ptr().add(oc));
                    _mm256_storeu_ps(z.as_mut_ptr().add(oc), _mm256_fmadd_ps(cond_v, w, zv));
                    oc += 8;
                }
                for oc in oc..z_out_ch {
                    z[oc] += mixin_w[oc] * c0;
                }
            }
        } else {
            for oc in 0..z_out_ch {
                z[oc] += mixin_w[oc] * c0;
            }
        }
    } else if out_per_g >= 8 {
        for g in 0..num_groups {
            let group_base = g * out_per_g * in_pg;
            let in_start = g * in_pg;
            let out_start = g * out_per_g;
            // SAFETY: `while oc + 8 <= out_per_g` keeps the 8-lane `loadu`/`storeu`
            // within `mixin_w` and `z` (len ≥ `z_out_ch`); `loadu`/`storeu` need no alignment.
            unsafe {
                let mut oc = 0;
                while oc + 8 <= out_per_g {
                    let mut acc = _mm256_loadu_ps(z.as_ptr().add(out_start + oc));
                    for ic in 0..in_pg {
                        let cond_v = _mm256_set1_ps(cond[in_start + ic]);
                        let w =
                            _mm256_loadu_ps(mixin_w.as_ptr().add(group_base + ic * out_per_g + oc));
                        acc = _mm256_fmadd_ps(cond_v, w, acc);
                    }
                    _mm256_storeu_ps(z.as_mut_ptr().add(out_start + oc), acc);
                    oc += 8;
                }
                for oc in oc..out_per_g {
                    let mut sum = z[out_start + oc];
                    for ic in 0..in_pg {
                        sum += mixin_w[group_base + ic * out_per_g + oc] * cond[in_start + ic];
                    }
                    z[out_start + oc] = sum;
                }
            }
        }
    } else {
        for g in 0..num_groups {
            let group_base = g * out_per_g * in_pg;
            let in_start = g * in_pg;
            let out_start = g * out_per_g;
            for oc in 0..out_per_g {
                let mut sum = z[out_start + oc];
                for ic in 0..in_pg {
                    sum += mixin_w[group_base + ic * out_per_g + oc] * cond[in_start + ic];
                }
                z[out_start + oc] = sum;
            }
        }
    }
}

/// Mixin store: `out[..z_out_ch] = W · cond` for one frame (feeds post-mixin FiLM).
///
/// # Safety
/// Same layout contract as [`mixin_accumulate_row`]; `out` must hold `z_out_ch` values.
#[inline(always)]
pub(crate) unsafe fn mixin_store_row(
    mixin_w: &[f32],
    cond: &[f32],
    cond_size: usize,
    mixin_groups: u32,
    z_out_ch: usize,
    out: &mut [f32],
) {
    let in_pg = if mixin_groups <= 1 {
        cond_size
    } else {
        cond_size / mixin_groups as usize
    };
    let out_per_g = if mixin_groups <= 1 {
        z_out_ch
    } else {
        z_out_ch / mixin_groups as usize
    };
    let num_groups = mixin_groups.max(1) as usize;

    if out_per_g >= 8 {
        for g in 0..num_groups {
            let group_base = g * out_per_g * in_pg;
            let in_start = g * in_pg;
            let out_start = g * out_per_g;
            // SAFETY: `while oc + 8 <= out_per_g` keeps the 8-lane `loadu`/`storeu` at
            // `group_base + ic*out_per_g + oc` within `mixin_w` and at `out_start + oc`
            // within `out` (len ≥ `z_out_ch`); `loadu`/`storeu` need no alignment.
            unsafe {
                let mut oc = 0;
                while oc + 8 <= out_per_g {
                    let mut acc = _mm256_setzero_ps();
                    for ic in 0..in_pg {
                        let cond_v = _mm256_set1_ps(cond[in_start + ic]);
                        let w =
                            _mm256_loadu_ps(mixin_w.as_ptr().add(group_base + ic * out_per_g + oc));
                        acc = _mm256_fmadd_ps(cond_v, w, acc);
                    }
                    _mm256_storeu_ps(out.as_mut_ptr().add(out_start + oc), acc);
                    oc += 8;
                }
                // Scalar tail for remaining output channels in this group.
                for oc in oc..out_per_g {
                    let mut sum = 0.0;
                    for ic in 0..in_pg {
                        sum += mixin_w[group_base + ic * out_per_g + oc] * cond[in_start + ic];
                    }
                    out[out_start + oc] = sum;
                }
            }
        }
    } else {
        // Scalar fallback for small groups (out_per_g < 8).
        for g in 0..num_groups {
            let group_base = g * out_per_g * in_pg;
            let in_start = g * in_pg;
            let out_start = g * out_per_g;
            for oc in 0..out_per_g {
                let mut sum = 0.0;
                for ic in 0..in_pg {
                    sum += mixin_w[group_base + ic * out_per_g + oc] * cond[in_start + ic];
                }
                out[out_start + oc] = sum;
            }
        }
    }
}

/// Activation / gating / blending applied in place to `z[..z_out_ch]` for one frame.
/// The first `bottleneck` lanes of `z` hold the output afterwards.
///
/// # Safety
/// `M` must match the CPU ISA; `z.len() == z_out_ch` with `z_out_ch == 2 * bottleneck`
/// when gating or blending is active.
#[expect(
    clippy::too_many_arguments,
    reason = "Stage kernel mirrors the per-frame activation inputs; a parameter struct would add indirection in the hot path"
)]
#[inline(always)]
pub(crate) unsafe fn activation_row<M: SimdMath>(
    z: &mut [f32],
    bottleneck: usize,
    use_gating: bool,
    use_blending: bool,
    gating_config: Option<&GatingActivationConfig>,
    blending_config: Option<&mut BlendingActivationConfig>,
    activation: &ActivationType,
    is_hf: bool,
) {
    if use_gating {
        if let Some(gc) = gating_config {
            // SAFETY: `M` matches the CPU ISA and `z` is a valid in-bounds slice; gating's
            // `debug_assert!` requires an even length, which holds because
            // `z_out_ch = bottleneck * 2` when gating is active.
            unsafe {
                gc.apply_gating_simd_with_precision::<M>(z, is_hf);
            }
        }
    } else if use_blending {
        if let Some(bc) = blending_config {
            // SAFETY: `M` matches the CPU ISA and `z` is a valid in-bounds slice; blending's
            // `debug_assert!`s require an even length and pre-allocated scratch, which hold
            // because `z_out_ch = bottleneck * 2` when blending is active.
            unsafe {
                bc.apply_blending_simd_with_precision::<M>(z, is_hf);
            }
        }
    } else {
        // SAFETY: `M` matches the CPU ISA and `z[..bottleneck]` is a valid in-bounds slice
        // (documented precondition of `apply_simd`).
        unsafe {
            activation.apply_simd_with_precision::<M>(&mut z[..bottleneck], is_hf);
        }
    }
}

/// Head 1x1 projection of one frame: `out[oc] = b[oc] + Σ w[oc][ic] · act[ic]`, with
/// `head1x1_w` row-major `[head_accum_size][h1_in]` and
/// grouped by `bottleneck / h1_in` blocks.
///
/// # Safety
/// `act` must hold `bottleneck` values, `out` must hold `head_accum_size` values, and
/// the CPU must support the AVX2+FMA build baseline used by the 8-wide inner product.
#[inline(always)]
pub(crate) unsafe fn head1x1_row(
    head1x1_w: &[f32],
    head1x1_b: &[f32],
    act: &[f32],
    bottleneck: usize,
    head_accum_size: usize,
    out: &mut [f32],
) {
    // head1x1_w is [head_accum_size][h1_in] row-major (matches NAMCore Conv1x1).
    if head_accum_size == 0 || head1x1_w.is_empty() {
        return;
    }
    let h1_in = head1x1_w.len() / head_accum_size;
    if h1_in == 0 {
        return;
    }
    let h1_groups = bottleneck.checked_div(h1_in).unwrap_or(1);
    let ch_per_group = head_accum_size / h1_groups;
    for grp in 0..h1_groups {
        let z_off = grp * h1_in;
        let ch_start = grp * ch_per_group;
        let ch_end = (grp + 1) * ch_per_group;
        // Vectorized inner dot product for each output channel.
        // Processes h1_in in 8-wide SIMD steps, extracting lanes
        // sequentially to preserve exact left-to-right accumulation.
        if h1_in >= 8 {
            for oc in ch_start..ch_end {
                // SAFETY: `while ic + 8 <= h1_in` keeps the 8-lane loads at `z_off + ic`
                // within `act` (`z_off + h1_in <= bottleneck`) and at `oc*h1_in + ic`
                // within `head1x1_w` (len `head_accum_size*h1_in`); `loadu` needs no alignment.
                unsafe {
                    let mut acc = _mm256_setzero_ps();
                    let mut ic = 0;
                    while ic + 8 <= h1_in {
                        let inputs = _mm256_loadu_ps(act.as_ptr().add(z_off + ic));
                        let weights = _mm256_loadu_ps(head1x1_w.as_ptr().add(oc * h1_in + ic));
                        acc = _mm256_fmadd_ps(inputs, weights, acc);
                        ic += 8;
                    }
                    // Extract lanes preserving left-to-right accumulation order.
                    let mut sum = head1x1_b[oc];
                    {
                        let mut lane_buf = [0.0f32; 8];
                        _mm256_storeu_ps(lane_buf.as_mut_ptr(), acc);
                        for v in &lane_buf {
                            sum += *v;
                        }
                    }
                    // Scalar tail for remaining h1_in.
                    for ic in ic..h1_in {
                        sum += head1x1_w[oc * h1_in + ic] * act[z_off + ic];
                    }
                    out[oc] = sum;
                }
            }
        } else {
            for oc in ch_start..ch_end {
                let mut sum = head1x1_b[oc];
                let b_start = oc * h1_in;
                for ic in 0..h1_in {
                    sum += head1x1_w[b_start + ic] * act[z_off + ic];
                }
                out[oc] = sum;
            }
        }
    }
}

/// Accumulates one frame's head contribution into the head ring slot `dst`: copy on
/// the first layer (`is_first`), otherwise `dst += src`.
///
/// # Safety
/// `dst` and `src` must have equal length; the CPU must support the AVX2 build baseline.
#[inline(always)]
pub(crate) unsafe fn head_accumulate_row(dst: &mut [f32], src: &[f32], is_first: bool) {
    if is_first {
        dst.copy_from_slice(src);
    } else {
        // SAFETY: the caller passes equal-length slices, so every 8-lane `loadu`/`storeu`
        // at `c` (with `c + 8 <= len`) stays inside both.
        unsafe { add_row(dst, src) };
    }
}

/// L1x1 projection of one frame: `out[oc] = b[oc] + Σ w[oc][ic] · act[ic]`.
///
/// Dense (`l1x1_groups <= 1`) weights are col-major `[bottleneck][channels]`; grouped
/// weights are row-major `[channels][in_pg]`.
///
/// # Safety
/// `act` must hold `bottleneck` values, `out` must hold `channels` values, and the CPU
/// must support the AVX2+FMA build baseline.
#[inline(always)]
pub(crate) unsafe fn l1x1_row(
    l1x1_w: &[f32],
    l1x1_b: &[f32],
    act: &[f32],
    bottleneck: usize,
    channels: usize,
    l1x1_groups: u32,
    out: &mut [f32],
) {
    if l1x1_groups <= 1 {
        // Dense L1x1: weights are col-major [bottleneck][channels].
        // Each ic row has `channels` contiguous weights, enabling
        // 8-wide SIMD across output channels with broadcast input.
        if channels >= 8 {
            let channels_aligned = channels & !7;
            // SAFETY: `channels_aligned = channels & !7` is a multiple of 8, so each
            // `step_by(8)` iteration keeps `oc + 8 <= channels`; the 8-lane `loadu`/`storeu`
            // at `oc`, `ic*channels + oc`, and `out` offset `oc` stay within buffers of
            // length ≥ `channels`; `loadu`/`storeu` need no alignment.
            unsafe {
                for oc in (0..channels_aligned).step_by(8) {
                    let mut acc = _mm256_loadu_ps(l1x1_b.as_ptr().add(oc));
                    for (ic, &a) in act[..bottleneck].iter().enumerate() {
                        let z = _mm256_set1_ps(a);
                        let w = _mm256_loadu_ps(l1x1_w.as_ptr().add(ic * channels + oc));
                        acc = _mm256_fmadd_ps(z, w, acc);
                    }
                    _mm256_storeu_ps(out.as_mut_ptr().add(oc), acc);
                }
            }
            // Scalar tail.
            for oc in channels_aligned..channels {
                let mut sum = l1x1_b[oc];
                for (ic, &a) in act[..bottleneck].iter().enumerate() {
                    sum += l1x1_w[ic * channels + oc] * a;
                }
                out[oc] = sum;
            }
        } else {
            for oc in 0..channels {
                let mut sum = l1x1_b[oc];
                for (ic, &a) in act[..bottleneck].iter().enumerate() {
                    sum += l1x1_w[ic * channels + oc] * a;
                }
                out[oc] = sum;
            }
        }
    } else {
        let in_pg = bottleneck / l1x1_groups as usize;
        let out_per_g = channels / l1x1_groups as usize;
        // Grouped L1x1: weights are row-major [channels][in_pg].
        // Vectorize inner dot product over in_pg dimension.
        if in_pg >= 8 {
            for g in 0..l1x1_groups as usize {
                let in_start = g * in_pg;
                let out_start = g * out_per_g;
                for oc in out_start..out_start + out_per_g {
                    // SAFETY: `while ic + 8 <= in_pg` keeps the 8-lane loads at `in_start + ic`
                    // within `act` (`in_start + in_pg <= bottleneck`) and at `oc*in_pg + ic`
                    // within `l1x1_w` (row-major len `channels*in_pg`); `loadu` needs no alignment.
                    unsafe {
                        let mut acc = _mm256_setzero_ps();
                        let mut ic = 0;
                        while ic + 8 <= in_pg {
                            let inputs = _mm256_loadu_ps(act.as_ptr().add(in_start + ic));
                            let weights = _mm256_loadu_ps(l1x1_w.as_ptr().add(oc * in_pg + ic));
                            acc = _mm256_fmadd_ps(inputs, weights, acc);
                            ic += 8;
                        }
                        let mut sum = l1x1_b[oc];
                        {
                            let mut lane_buf = [0.0f32; 8];
                            _mm256_storeu_ps(lane_buf.as_mut_ptr(), acc);
                            for v in &lane_buf {
                                sum += *v;
                            }
                        }
                        for ic in ic..in_pg {
                            sum += l1x1_w[oc * in_pg + ic] * act[in_start + ic];
                        }
                        out[oc] = sum;
                    }
                }
            }
        } else {
            for g in 0..l1x1_groups as usize {
                let in_start = g * in_pg;
                let out_start = g * out_per_g;
                for oc in out_start..out_start + out_per_g {
                    let mut sum = l1x1_b[oc];
                    let w_base = oc * in_pg;
                    for ic in 0..in_pg {
                        sum += l1x1_w[w_base + ic] * act[in_start + ic];
                    }
                    out[oc] = sum;
                }
            }
        }
    }
}

/// Vectorized `dst[..n] += src[..n]` with `n = min(dst.len(), src.len())`.
///
/// # Safety
/// The CPU must support the AVX2 build baseline; the 8-lane accesses are bounded by `n`.
#[inline(always)]
pub(crate) unsafe fn add_row(dst: &mut [f32], src: &[f32]) {
    let n = dst.len().min(src.len());
    // SAFETY: `while c + 8 <= n` keeps the 8-lane `loadu`/`storeu` at `c` within both
    // slices; `loadu`/`storeu` need no alignment.
    unsafe {
        let mut c = 0;
        while c + 8 <= n {
            let s = _mm256_loadu_ps(src.as_ptr().add(c));
            let d = _mm256_loadu_ps(dst.as_ptr().add(c));
            _mm256_storeu_ps(dst.as_mut_ptr().add(c), _mm256_add_ps(d, s));
            c += 8;
        }
        for c in c..n {
            dst[c] += src[c];
        }
    }
}
