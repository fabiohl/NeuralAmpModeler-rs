// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Fábio Henrique de Lima Silva (fhl.bsb@gmail.com) All rights reserved.

//! CH=3 A2 fast-path SIMD kernels (AVX2+FMA).
//!
//! These functions use f32 native weights and AVX2 batching for the post-conv stage.

use super::A2Conv1dCh3;
use crate::arch::simd::*;
use crate::models::a2::film::FilmBlock;
use crate::models::a2::params::A2_LEAKY_SLOPE;
use crate::models::wavenet::common::WAVENET_MAX_NUM_FRAMES;

/// Maximum frames per kernel invocation.
/// Guaranteed by `process()` internal chunking.
const MAX_KERNEL_FRAMES: usize = WAVENET_MAX_NUM_FRAMES;

// AVX2 kernels — unrolled CH=3, f32 native weights, no f16 decode
// =============================================================================

/// Fully unrolled K=6 GEMV for CH=3 with f32 native weights.
///
/// 6 taps × 3 input channels = 18 `_mm_fmadd_ps` instructions.
/// Split across 3 independent accumulators (interleaved by tap index)
/// to break the FMA dependency chain. Each accumulator handles 6 FMAs.
/// Each FMA loads 4 f32 weights (3 valid + 1 zero padding) via `_mm_loadu_ps`.
///
/// # Safety
/// - `weights` must have at least `kernel * 16` f32 elements.
/// - `layer_buffer` positions for all 6 taps must be valid.
/// - `out_frame` must have at least 4 elements (3 valid + 1 scratch).
#[cfg_attr(target_arch = "x86_64", target_feature(enable = "fma"))]
#[cfg_attr(target_arch = "aarch64", target_feature(enable = "neon"))]
unsafe fn conv1d_ch3_k6_f32(
    weights: &[f32],
    bias: &[f32],
    dilation: usize,
    layer_buffer: &[f32],
    frame_idx: usize,
    out_frame: &mut [f32],
) {
    const CH: usize = 3;
    let d = dilation as isize;
    let fi = frame_idx as isize;
    let buf = layer_buffer.as_ptr();
    let w_ptr = weights.as_ptr();

    // Pre-compute tap base offsets (in elements, CH=3 stride).
    // Defensive clamp: mirrors the pattern from crate::models::wavenet::conv1d (F-01/R-2).
    let t0 = (fi + d * (1 - 6)).max(0) as usize * CH;
    let t1 = (fi + d * (2 - 6)).max(0) as usize * CH;
    let t2 = (fi + d * (3 - 6)).max(0) as usize * CH;
    let t3 = (fi + d * (4 - 6)).max(0) as usize * CH;
    let t4 = (fi + d * (5 - 6)).max(0) as usize * CH;
    let t5 = fi.max(0) as usize * CH; // tap 5 = current frame (offset 0)

    let mut acc0 = _mm_loadu_ps(bias.as_ptr());
    let mut acc1 = _mm_setzero_ps();
    let mut acc2 = _mm_setzero_ps();

    // Unrolled: 6 taps × 3 input channels = 18 FMAs
    // Split across 3 independent accumulators (interleaved by tap index)
    // to break the single FMA dependency chain.  acc0: taps 0,3  acc1: taps 1,4  acc2: taps 2,5
    macro_rules! fma3_to {
        ($acc:ident, $tap_base:expr, $k:expr) => {
            // in=0
            {
                let wp = w_ptr.add($k * 16 + 0 * 4);
                let wv = _mm_loadu_ps(wp);
                let sv = _mm_set1_ps(*buf.add($tap_base + 0));
                $acc = _mm_fmadd_ps(wv, sv, $acc);
            }
            // in=1
            {
                let wp = w_ptr.add($k * 16 + 1 * 4);
                let wv = _mm_loadu_ps(wp);
                let sv = _mm_set1_ps(*buf.add($tap_base + 1));
                $acc = _mm_fmadd_ps(wv, sv, $acc);
            }
            // in=2
            {
                let wp = w_ptr.add($k * 16 + 2 * 4);
                let wv = _mm_loadu_ps(wp);
                let sv = _mm_set1_ps(*buf.add($tap_base + 2));
                $acc = _mm_fmadd_ps(wv, sv, $acc);
            }
        };
    }

    fma3_to!(acc0, t0, 0);
    fma3_to!(acc1, t1, 1);
    fma3_to!(acc2, t2, 2);
    fma3_to!(acc0, t3, 3);
    fma3_to!(acc1, t4, 4);
    fma3_to!(acc2, t5, 5);

    let acc = _mm_add_ps(_mm_add_ps(acc0, acc1), acc2);
    _mm_storeu_ps(out_frame.as_mut_ptr(), acc);
}

/// Fully unrolled K=15 GEMV for CH=3 with f32 native weights.
///
/// 15 taps × 3 input channels = 45 `_mm_fmadd_ps` instructions.
/// Split across 3 independent accumulators (interleaved by tap index)
/// to break the FMA dependency chain. Each accumulator handles 15 FMAs.
#[cfg_attr(target_arch = "x86_64", target_feature(enable = "fma"))]
#[cfg_attr(target_arch = "aarch64", target_feature(enable = "neon"))]
unsafe fn conv1d_ch3_k15_f32(
    weights: &[f32],
    bias: &[f32],
    dilation: usize,
    layer_buffer: &[f32],
    frame_idx: usize,
    out_frame: &mut [f32],
) {
    const CH: usize = 3;
    let d = dilation as isize;
    let k_limit: isize = 15;
    let buf = layer_buffer.as_ptr();
    let w_ptr = weights.as_ptr();

    let fi = frame_idx as isize;

    macro_rules! tap {
        ($idx:expr) => {
            // Defensive clamp: mirrors the pattern from crate::models::wavenet::conv1d (F-01/R-2).
            (fi + d * (($idx as isize) + 1 - k_limit)).max(0) as usize * CH
        };
    }

    let t0 = tap!(0);
    let t1 = tap!(1);
    let t2 = tap!(2);
    let t3 = tap!(3);
    let t4 = tap!(4);
    let t5 = tap!(5);
    let t6 = tap!(6);
    let t7 = tap!(7);
    let t8 = tap!(8);
    let t9 = tap!(9);
    let t10 = tap!(10);
    let t11 = tap!(11);
    let t12 = tap!(12);
    let t13 = tap!(13);
    let t14 = tap!(14);

    let mut acc0 = _mm_loadu_ps(bias.as_ptr());
    let mut acc1 = _mm_setzero_ps();
    let mut acc2 = _mm_setzero_ps();

    macro_rules! fma3_to {
        ($acc:ident, $tap_base:expr, $k:expr) => {{
            let wp = w_ptr.add($k * 16 + 0 * 4);
            let wv = _mm_loadu_ps(wp);
            let sv = _mm_set1_ps(*buf.add($tap_base + 0));
            $acc = _mm_fmadd_ps(wv, sv, $acc);
        }
        {
            let wp = w_ptr.add($k * 16 + 1 * 4);
            let wv = _mm_loadu_ps(wp);
            let sv = _mm_set1_ps(*buf.add($tap_base + 1));
            $acc = _mm_fmadd_ps(wv, sv, $acc);
        }
        {
            let wp = w_ptr.add($k * 16 + 2 * 4);
            let wv = _mm_loadu_ps(wp);
            let sv = _mm_set1_ps(*buf.add($tap_base + 2));
            $acc = _mm_fmadd_ps(wv, sv, $acc);
        }};
    }

    // Split 15 taps across 3 independent accumulators (interleaved by tap index)
    // acc0: taps 0,3,6,9,12  acc1: taps 1,4,7,10,13  acc2: taps 2,5,8,11,14
    fma3_to!(acc0, t0, 0);
    fma3_to!(acc1, t1, 1);
    fma3_to!(acc2, t2, 2);
    fma3_to!(acc0, t3, 3);
    fma3_to!(acc1, t4, 4);
    fma3_to!(acc2, t5, 5);
    fma3_to!(acc0, t6, 6);
    fma3_to!(acc1, t7, 7);
    fma3_to!(acc2, t8, 8);
    fma3_to!(acc0, t9, 9);
    fma3_to!(acc1, t10, 10);
    fma3_to!(acc2, t11, 11);
    fma3_to!(acc0, t12, 12);
    fma3_to!(acc1, t13, 13);
    fma3_to!(acc2, t14, 14);

    let acc = _mm_add_ps(_mm_add_ps(acc0, acc1), acc2);
    _mm_storeu_ps(out_frame.as_mut_ptr(), acc);
}

/// Dispatches to the unrolled K=6 or K=15 f32-native kernel.
#[inline(always)]
pub unsafe fn conv1d_ch3_f32_dispatch(
    conv: &A2Conv1dCh3,
    layer_buffer: &[f32],
    frame_idx: usize,
    out_frame: &mut [f32],
) {
    match conv.kernel {
        6 => conv1d_ch3_k6_f32(
            &conv.weights,
            &conv.bias,
            conv.dilation,
            layer_buffer,
            frame_idx,
            out_frame,
        ),
        15 => conv1d_ch3_k15_f32(
            &conv.weights,
            &conv.bias,
            conv.dilation,
            layer_buffer,
            frame_idx,
            out_frame,
        ),
        _ => {
            debug_assert!(
                false,
                "A2 CH3 conv kernel must be 6 or 15; got {} — silencing output frame",
                conv.kernel
            );
            out_frame[..3].fill(0.0);
        }
    }
}

// =============================================================================
// Full layer forward pass — conv + post-conv with AVX2 batching
// =============================================================================

/// Full layer forward pass for CH=3 using f32-native conv + AVX2 post-conv batching.
///
/// Processes `num_frames` through:
/// 1. Dilated conv (frame-by-frame, unrolled SSE+FMA, f32 native weights)
/// 2. Post-conv in pairs of frames via `__m256` (AVX2 x86-64-v3 baseline):
///    [FiLM post-conv] → mixin → [FiLM post-mixin] → LeakyReLU → [FiLM post-activation] →
///    head accumulate → l1x1 residual → [FiLM post-l1x1]
///
/// FiLM presence is hoisted once per block into an `active_mask` bitmask
/// (see `FilmBlock::active_mask`): layers with no FiLM take a single
/// straight-line fast path with zero per-frame `Option` tests, while
/// FiLM-active layers pay exactly one predictable `u8` test per insertion
/// point per frame pair. `is_first` / `is_last` select straight-line
/// head/l1x1 tails once per block (no per-frame branch). Bit-exact: mask
/// reflects load-time `Option` presence, no allocation, no arithmetic change.
///
/// ## AVX2 batching (T=2 per YMM)
///
/// Each frame produces 4 floats (3 channels + 1 zero padding), fitting one XMM.
/// Two consecutive frames are packed into one YMM (`__m256`, 8 floats = 2×4).
/// This allows mixin, LeakyReLU, head-acc and l1x1 to run as 256-bit operations,
/// halving the number of SIMD instructions in the post-conv stage.
///
/// The scalar tail (0 or 1 frame) is handled without AVX2.
///
/// # Safety
/// Buffers must be sized as indicated by the `debug_assert!` guards.
#[expect(
    clippy::too_many_arguments,
    reason = "A2 CH=3 SIMD convolution kernel requiring many shape/stride parameters for optimized audio processing"
)]
#[cfg_attr(target_arch = "x86_64", target_feature(enable = "avx2,fma"))]
#[cfg_attr(target_arch = "aarch64", target_feature(enable = "neon"))]
pub unsafe fn layer_forward_ch3_block(
    conv: &A2Conv1dCh3,
    mixin_w: &[f32], // [3] f32 mixin weights
    l1x1_w: &[f32],  // [9] f32 col-major l1x1 weights (padded to [12]? no, use 3×3)
    l1x1_b: &[f32],  // [3] f32 l1x1 bias
    film: &mut FilmBlock<'_>,
    _use_blending: bool,
    layer_buffer: &[f32],
    frame_start: usize,
    num_frames: usize,
    input_cond: &[f32],
    head_accum: &mut [f32],
    head_col: usize,
    layer_in: &mut [f32],
    is_first: bool,
    is_last: bool,
) {
    let mask = film.active_mask();
    // Fast path: no FiLM active anywhere in this layer — straight-line SIMD
    // with zero per-frame `Option` tests. Covers the canonical A2-Lite
    // fixture (all `active: false`).
    if mask == 0 {
        // SAFETY: same contract as this function (caller-verified buffer
        // capacities, linear ring history with lookback + block frames);
        // `layer_forward_ch3_block_no_film` is the straight-line twin with
        // identical numerics.
        unsafe {
            layer_forward_ch3_block_no_film(
                conv,
                mixin_w,
                l1x1_w,
                l1x1_b,
                layer_buffer,
                frame_start,
                num_frames,
                input_cond,
                head_accum,
                head_col,
                layer_in,
                is_first,
                is_last,
            );
        }
        return;
    }

    #[cfg(target_arch = "aarch64")]
    {
        const M_ACT_PRE_ONLY: u8 = 1 << 3;
        if mask == M_ACT_PRE_ONLY
            && (conv.kernel == 6 || conv.kernel == 15)
            && frame_start >= (conv.kernel - 1) * conv.dilation
            && let Some(ref act_pre) = film.activation_pre_film
        {
            let film_mode = if let Some((scale, shift)) = act_pre.precomputed_scale_shift()
                && scale.len() >= 3
                && shift.len() >= 3
            {
                Some(neon::ActPreFilmNeon::Precomputed { scale, shift })
            } else if act_pre.cond_size == 1 && act_pre.channels == 3 && act_pre.config.groups == 1
            {
                let needed = if act_pre.config.shift { 6 } else { 3 };
                if act_pre.weights.len() >= needed && act_pre.bias.len() >= needed {
                    Some(neon::ActPreFilmNeon::LiveCond1 {
                        weights: &act_pre.weights,
                        bias: &act_pre.bias,
                        has_shift: act_pre.config.shift,
                    })
                } else {
                    None
                }
            } else {
                None
            };
            if let Some(mode) = film_mode {
                // SAFETY: NEON is baseline on aarch64, `frame_start >= (kernel - 1) * dilation`,
                // `mode` slices are validated above, and `layer_forward_ch3_fused_neon` validates
                // all remaining buffer lengths fail-closed.
                unsafe {
                    neon::layer_forward_ch3_fused_neon(
                        conv,
                        mixin_w,
                        l1x1_w,
                        l1x1_b,
                        mode,
                        layer_buffer,
                        frame_start,
                        num_frames,
                        input_cond,
                        head_accum,
                        head_col,
                        layer_in,
                        is_first,
                        is_last,
                    );
                }
                return;
            }
        }
    }

    const CH: usize = 3;
    const CH_PAD: usize = 4; // SIMD stride (CH=3 padded to 4)

    debug_assert!(mixin_w.len() >= CH);
    debug_assert!(l1x1_w.len() >= CH * CH);
    debug_assert!(l1x1_b.len() >= CH);
    debug_assert!(num_frames <= MAX_KERNEL_FRAMES); // process() guarantees ≤ MAX_KERNEL_FRAMES
    debug_assert!(layer_in.len() >= num_frames * CH);
    debug_assert!(input_cond.len() >= num_frames);

    // Snapshot presence once — load-time fixed, one predictable `u8` test
    // per insertion point instead of an `Option` discriminant per frame.
    const M_CONV_POST: u8 = 1 << 0;
    const M_MIXIN_PRE: u8 = 1 << 1;
    const M_MIXIN_POST: u8 = 1 << 2;
    const M_ACT_PRE: u8 = 1 << 3;
    const M_ACT_POST: u8 = 1 << 4;
    const M_L1X1_POST: u8 = 1 << 5;
    let has_conv_post = mask & M_CONV_POST != 0;
    let has_mixin_pre = mask & M_MIXIN_PRE != 0;
    let has_mixin_post = mask & M_MIXIN_POST != 0;
    let has_act_pre = mask & M_ACT_PRE != 0;
    let has_act_post = mask & M_ACT_POST != 0;
    let has_l1x1_post = mask & M_L1X1_POST != 0;

    // ── 1. Conv: frame-by-frame unrolled f32-native kernel ─────────────────
    // z_buf stores conv output: [num_frames][4] (CH=3 + 1 pad lane)
    let mut z_buf = [0.0f32; MAX_KERNEL_FRAMES * CH_PAD]; // 256 f32, stack-allocated

    for f in 0..num_frames {
        let frame_idx = frame_start + f;
        let z_slice = &mut z_buf[f * CH_PAD..(f + 1) * CH_PAD];
        conv1d_ch3_f32_dispatch(conv, layer_buffer, frame_idx, z_slice);
    }

    // 1b. FiLM: conv_post_film (post-conv, pre-mixin).
    if has_conv_post && let Some(ref mut film) = film.conv_post_film {
        for f in 0..num_frames {
            let cond = &input_cond[f..f + 1];
            let z_slice = &mut z_buf[f * CH_PAD..f * CH_PAD + CH];
            film.process(z_slice, cond);
        }
    }

    // ── 2. Post-conv: AVX2 T=2 pairs ───────────────────────────────────────
    // Layout in z_buf: frame f is at z_buf[f * 4 .. f * 4 + 4]
    // Pair (f, f+1) occupies 8 contiguous floats → one __m256 load/store.

    // Broadcast mixin and l1x1 constants as __m128 (4-wide, CH=3+pad).
    let mixin_v4 = _mm_setr_ps(mixin_w[0], mixin_w[1], mixin_w[2], 0.0);
    // Broadcast mixin as __m256 (two frames at once).
    let mixin_v8 = _mm256_set_m128(mixin_v4, mixin_v4);

    // l1x1 row-major for GEMV: l1x1_w[u * CH + c] = weight from input u to output c.
    let l1x1_row0 = _mm_setr_ps(l1x1_w[0], l1x1_w[1], l1x1_w[2], 0.0);
    let l1x1_row1 = _mm_setr_ps(l1x1_w[CH], l1x1_w[CH + 1], l1x1_w[CH + 2], 0.0);
    let l1x1_row2 = _mm_setr_ps(l1x1_w[2 * CH], l1x1_w[2 * CH + 1], l1x1_w[2 * CH + 2], 0.0);
    let l1x1_b_v4 = _mm_setr_ps(l1x1_b[0], l1x1_b[1], l1x1_b[2], 0.0);

    // Broadcast rows as __m256 for processing 2 frames at once.
    let l1x1_b_v8 = _mm256_set_m128(l1x1_b_v4, l1x1_b_v4);
    let l1x1_row0_v8 = _mm256_set_m128(l1x1_row0, l1x1_row0);
    let l1x1_row1_v8 = _mm256_set_m128(l1x1_row1, l1x1_row1);
    let l1x1_row2_v8 = _mm256_set_m128(l1x1_row2, l1x1_row2);

    let slope_v8 = _mm256_set1_ps(A2_LEAKY_SLOPE);
    let zero_v8 = _mm256_setzero_ps();

    let n_paired = (num_frames / 2) * 2;

    for f in (0..n_paired).step_by(2) {
        let z_off = f * CH_PAD;
        let mut cond0 = input_cond[f];
        let mut cond1 = input_cond[f + 1];

        // 2a. Apply input_mixin_pre_film to condition values (self-modulation,
        // C++ model.cpp:188-197). For cond_size == 1 this is: cond = scale * cond + shift.
        if has_mixin_pre && let Some(ref mut film) = film.input_mixin_pre_film {
            let orig0 = cond0;
            let orig1 = cond1;
            // SAFETY: `from_mut`/`from_ref` on stack-local `f32` values create valid
            // 1-element slices (cond_size == 1 here); `film.process` reads/writes only
            // this one element per lane.
            unsafe {
                film.process(
                    core::slice::from_mut(&mut cond0),
                    core::slice::from_ref(&orig0),
                );
                film.process(
                    core::slice::from_mut(&mut cond1),
                    core::slice::from_ref(&orig1),
                );
            }
        }

        // Load z pair [z_f0[0..4], z_f1[0..4]] as one __m256.
        let mut zv = _mm256_loadu_ps(z_buf.as_ptr().add(z_off));

        // Mixin: z += mixin_w * cond (per-frame scalar broadcast) — isolated mixin scratch buffer.
        let cond_v8 = _mm256_setr_ps(cond0, cond0, cond0, cond0, cond1, cond1, cond1, cond1);
        let mix_v8 = _mm256_mul_ps(mixin_v8, cond_v8);

        let mut mixin_scratch = [0.0f32; 8];
        _mm256_storeu_ps(mixin_scratch.as_mut_ptr(), mix_v8);

        // Apply input_mixin_post_film on isolated mixin scratch buffer.
        if has_mixin_post && let Some(ref mut film) = film.input_mixin_post_film {
            {
                let cond = &input_cond[f..f + 1];
                film.process(&mut mixin_scratch[0..CH], cond);
            }
            {
                let cond = &input_cond[f + 1..f + 2];
                film.process(&mut mixin_scratch[CH_PAD..CH_PAD + CH], cond);
            }
        }

        // Sum modulated mixin back into post-conv output.
        let mix_v8_modulated = _mm256_loadu_ps(mixin_scratch.as_ptr());
        zv = _mm256_add_ps(zv, mix_v8_modulated);
        _mm256_storeu_ps(z_buf.as_mut_ptr().add(z_off), zv);

        // Apply activation_pre_film on the summed output.
        if has_act_pre && let Some(ref mut film) = film.activation_pre_film {
            {
                let cond = &input_cond[f..f + 1];
                film.process(&mut z_buf[z_off..z_off + CH], cond);
            }
            {
                let cond = &input_cond[f + 1..f + 2];
                film.process(&mut z_buf[z_off + CH_PAD..z_off + CH_PAD + CH], cond);
            }
        }

        // Reload zv after activation_pre_film.
        zv = _mm256_loadu_ps(z_buf.as_ptr().add(z_off));

        // 2b. LeakyReLU(0.01) branchless.
        let mask = _mm256_cmp_ps(zv, zero_v8, _CMP_LT_OS);
        let zv_leaky = _mm256_mul_ps(zv, slope_v8);
        zv = _mm256_blendv_ps(zv, zv_leaky, mask);

        // Store back for FiLM post-activation access + l1x1 pass.
        _mm256_storeu_ps(z_buf.as_mut_ptr().add(z_off), zv);

        // 2b-fiLM: activation_post_film (post-activation).
        if has_act_post && let Some(ref mut film) = film.activation_post_film {
            {
                let cond = &input_cond[f..f + 1];
                film.process(&mut z_buf[z_off..z_off + CH], cond);
            }
            {
                let cond = &input_cond[f + 1..f + 2];
                film.process(&mut z_buf[z_off + CH_PAD..z_off + CH_PAD + CH], cond);
            }
        }

        // Reload zv after FiLM post-activation.
        zv = _mm256_loadu_ps(z_buf.as_ptr().add(z_off));

        // 2c. Head accumulate (both frames) — `is_first` is loop-invariant
        // (layer 0 assigns, layers 1-22 accumulate): one predictable branch
        // per frame-pair, learned by the predictor on the first pair.
        let head_off0 = (head_col + f) * CH;
        let head_off1 = (head_col + f + 1) * CH;
        let zv_lo = _mm256_castps256_ps128(zv);
        let zv_hi = _mm256_extractf128_ps(zv, 1);
        let z0_lo = _mm_cvtss_f32(zv_lo);
        let z1_lo = _mm_cvtss_f32(_mm_shuffle_ps(zv_lo, zv_lo, 0x55));
        let z2_lo = _mm_cvtss_f32(_mm_shuffle_ps(zv_lo, zv_lo, 0xAA));
        let z0_hi = _mm_cvtss_f32(zv_hi);
        let z1_hi = _mm_cvtss_f32(_mm_shuffle_ps(zv_hi, zv_hi, 0x55));
        let z2_hi = _mm_cvtss_f32(_mm_shuffle_ps(zv_hi, zv_hi, 0xAA));
        if is_first {
            *head_accum.get_unchecked_mut(head_off0) = z0_lo;
            *head_accum.get_unchecked_mut(head_off0 + 1) = z1_lo;
            *head_accum.get_unchecked_mut(head_off0 + 2) = z2_lo;
            *head_accum.get_unchecked_mut(head_off1) = z0_hi;
            *head_accum.get_unchecked_mut(head_off1 + 1) = z1_hi;
            *head_accum.get_unchecked_mut(head_off1 + 2) = z2_hi;
        } else {
            *head_accum.get_unchecked_mut(head_off0) += z0_lo;
            *head_accum.get_unchecked_mut(head_off0 + 1) += z1_lo;
            *head_accum.get_unchecked_mut(head_off0 + 2) += z2_lo;
            *head_accum.get_unchecked_mut(head_off1) += z0_hi;
            *head_accum.get_unchecked_mut(head_off1 + 1) += z1_hi;
            *head_accum.get_unchecked_mut(head_off1 + 2) += z2_hi;
        }

        // 2d. L1x1 residual (skipped on last layer) — pair of frames via AVX2 with isolated scratch buffer.
        if !is_last {
            let z0_f0 = _mm_cvtss_f32(zv_lo);
            let z1_f0 = _mm_cvtss_f32(_mm_shuffle_ps(zv_lo, zv_lo, 0x55));
            let z2_f0 = _mm_cvtss_f32(_mm_shuffle_ps(zv_lo, zv_lo, 0xAA));
            let z0_f1 = _mm_cvtss_f32(zv_hi);
            let z1_f1 = _mm_cvtss_f32(_mm_shuffle_ps(zv_hi, zv_hi, 0x55));
            let z2_f1 = _mm_cvtss_f32(_mm_shuffle_ps(zv_hi, zv_hi, 0xAA));

            let zu0_v8 = _mm256_setr_ps(z0_f0, z0_f0, z0_f0, z0_f0, z0_f1, z0_f1, z0_f1, z0_f1);
            let zu1_v8 = _mm256_setr_ps(z1_f0, z1_f0, z1_f0, z1_f0, z1_f1, z1_f1, z1_f1, z1_f1);
            let zu2_v8 = _mm256_setr_ps(z2_f0, z2_f0, z2_f0, z2_f0, z2_f1, z2_f1, z2_f1, z2_f1);

            let mut acc8 = l1x1_b_v8;
            acc8 = _mm256_fmadd_ps(zu0_v8, l1x1_row0_v8, acc8);
            acc8 = _mm256_fmadd_ps(zu1_v8, l1x1_row1_v8, acc8);
            acc8 = _mm256_fmadd_ps(zu2_v8, l1x1_row2_v8, acc8);

            let mut l1x1_scratch = [0.0f32; 8];
            _mm256_storeu_ps(l1x1_scratch.as_mut_ptr(), acc8);

            // Apply layer1x1_post_film on isolated l1x1 scratch buffer (blending mode only).
            // `has_l1x1_post` folds `use_blending` + presence once per block.
            if has_l1x1_post && let Some(ref mut film) = film.layer1x1_post_film {
                {
                    let cond = &input_cond[f..f + 1];
                    film.process(&mut l1x1_scratch[0..CH], cond);
                }
                {
                    let cond = &input_cond[f + 1..f + 2];
                    film.process(&mut l1x1_scratch[CH_PAD..CH_PAD + CH], cond);
                }
            }

            // Sum back to layer_in.
            let lin_off0 = f * CH;
            let lin_off1 = (f + 1) * CH;
            *layer_in.get_unchecked_mut(lin_off0) += l1x1_scratch[0];
            *layer_in.get_unchecked_mut(lin_off0 + 1) += l1x1_scratch[1];
            *layer_in.get_unchecked_mut(lin_off0 + 2) += l1x1_scratch[2];
            *layer_in.get_unchecked_mut(lin_off1) += l1x1_scratch[CH_PAD];
            *layer_in.get_unchecked_mut(lin_off1 + 1) += l1x1_scratch[CH_PAD + 1];
            *layer_in.get_unchecked_mut(lin_off1 + 2) += l1x1_scratch[CH_PAD + 2];
        }
    }

    // ── 3. Scalar tail (0 or 1 remaining frame) ─────────────────────────────
    #[expect(
        clippy::needless_range_loop,
        reason = "Range loop required for explicit SIMD lane indexing not expressible via iterator"
    )]
    for f in n_paired..num_frames {
        let z_off = f * CH_PAD;
        let cond = &input_cond[f..f + 1];
        let z_slice = &mut z_buf[z_off..z_off + CH];

        // 3a. FiLM: input_mixin_post_film + activation_pre_film (post-mixin, pre-activation).
        // input_mixin_pre_film is applied to condition below, before mixin.

        // 3b. Mixin (isolated) — with optional input_mixin_pre_film on condition.
        // Hoisted `has_mixin_pre`: single predictable test on the 0/1-frame tail.
        let cond_val = input_cond[f];
        let cond_for_mixin = if has_mixin_pre && let Some(ref mut film) = film.input_mixin_pre_film
        {
            let mut modulated = cond_val;
            let orig = cond_val;
            // SAFETY: `from_mut`/`from_ref` on stack-local `f32` values create valid
            // 1-element slices (cond_size == 1 here); `film.process` reads/writes only
            // this one element.
            unsafe {
                film.process(
                    core::slice::from_mut(&mut modulated),
                    core::slice::from_ref(&orig),
                );
            }
            modulated
        } else {
            cond_val
        };
        let mut mixin_scratch = [0.0f32; CH];
        for c in 0..CH {
            mixin_scratch[c] = mixin_w[c] * cond_for_mixin;
        }

        if has_mixin_post && let Some(ref mut film) = film.input_mixin_post_film {
            film.process(&mut mixin_scratch, cond);
        }

        for c in 0..CH {
            z_slice[c] += mixin_scratch[c];
        }

        if has_act_pre && let Some(ref mut film) = film.activation_pre_film {
            film.process(z_slice, cond);
        }

        // 3c. LeakyReLU — single-multiply select form (identical numerics to
        // the scalar `if v < 0 { v * slope }`; LLVM lowers the `if`
        // expression to a cmov, so no data-dependent branch on the signal).
        for c in 0..CH {
            let v = z_slice[c];
            z_slice[c] = if v < 0.0 { v * A2_LEAKY_SLOPE } else { v };
        }

        // 3c-fiLM: activation_post_film.
        if has_act_post && let Some(ref mut film) = film.activation_post_film {
            film.process(z_slice, cond);
        }

        // 3d. Head accumulate — `is_first` uniform per layer, one predictable
        // branch on the ≤1-frame tail.
        let head_off = (head_col + f) * CH;
        if is_first {
            head_accum[head_off..head_off + CH].copy_from_slice(z_slice);
        } else {
            for c in 0..CH {
                head_accum[head_off + c] += z_slice[c];
            }
        }

        // 3e. L1x1 residual (isolated).
        if !is_last {
            let lin_off = f * CH;
            let mut l1x1_scratch = [0.0f32; CH];
            for c in 0..CH {
                let mut sum = l1x1_b[c];
                for u in 0..CH {
                    sum += l1x1_w[u * CH + c] * z_slice[u];
                }
                l1x1_scratch[c] = sum;
            }

            if has_l1x1_post && let Some(ref mut film) = film.layer1x1_post_film {
                film.process(&mut l1x1_scratch, cond);
            }

            for c in 0..CH {
                layer_in[lin_off + c] += l1x1_scratch[c];
            }
        }
    }
}

/// Straight-line CH=3 layer forward pass for layers with no active FiLM.
///
/// Bit-exact twin of [`layer_forward_ch3_block`] with an empty [`FilmBlock`]
/// (canonical A2-Lite fixture): f32-native conv → AVX2-paired mixin +
/// branchless LeakyReLU → head assign/accumulate → l1x1 residual, plus the
/// ≤1-frame scalar tail. Zero `Option` tests and zero per-pair `is_first`
/// tests — `is_first` / `is_last` select straight-line tails once per block.
///
/// # Safety
/// Same contract as [`layer_forward_ch3_block`]: caller-verified buffer
/// capacities and linear ring history with lookback + block frames.
#[cfg_attr(target_arch = "x86_64", target_feature(enable = "avx2,fma"))]
#[cfg_attr(target_arch = "aarch64", target_feature(enable = "neon"))]
pub unsafe fn layer_forward_ch3_block_no_film(
    conv: &A2Conv1dCh3,
    mixin_w: &[f32],
    l1x1_w: &[f32],
    l1x1_b: &[f32],
    layer_buffer: &[f32],
    frame_start: usize,
    num_frames: usize,
    input_cond: &[f32],
    head_accum: &mut [f32],
    head_col: usize,
    layer_in: &mut [f32],
    is_first: bool,
    is_last: bool,
) {
    const CH: usize = 3;
    const CH_PAD: usize = 4;

    #[cfg(target_arch = "aarch64")]
    {
        if (conv.kernel == 6 || conv.kernel == 15)
            && frame_start >= (conv.kernel - 1) * conv.dilation
        {
            // SAFETY: NEON is baseline on aarch64, `frame_start >= (kernel - 1) * dilation`,
            // and `layer_forward_ch3_fused_neon` validates buffer lengths fail-closed.
            unsafe {
                neon::layer_forward_ch3_fused_neon(
                    conv,
                    mixin_w,
                    l1x1_w,
                    l1x1_b,
                    neon::ActPreFilmNeon::None,
                    layer_buffer,
                    frame_start,
                    num_frames,
                    input_cond,
                    head_accum,
                    head_col,
                    layer_in,
                    is_first,
                    is_last,
                );
            }
            return;
        }
    }

    debug_assert!(mixin_w.len() >= CH);
    debug_assert!(l1x1_w.len() >= CH * CH);
    debug_assert!(l1x1_b.len() >= CH);
    debug_assert!(num_frames <= MAX_KERNEL_FRAMES);
    debug_assert!(layer_in.len() >= num_frames * CH);
    debug_assert!(input_cond.len() >= num_frames);

    let mut z_buf = [0.0f32; MAX_KERNEL_FRAMES * CH_PAD];

    for f in 0..num_frames {
        let frame_idx = frame_start + f;
        let z_slice = &mut z_buf[f * CH_PAD..(f + 1) * CH_PAD];
        conv1d_ch3_f32_dispatch(conv, layer_buffer, frame_idx, z_slice);
    }

    let mixin_v4 = _mm_setr_ps(mixin_w[0], mixin_w[1], mixin_w[2], 0.0);
    let mixin_v8 = _mm256_set_m128(mixin_v4, mixin_v4);

    let l1x1_row0 = _mm_setr_ps(l1x1_w[0], l1x1_w[1], l1x1_w[2], 0.0);
    let l1x1_row1 = _mm_setr_ps(l1x1_w[CH], l1x1_w[CH + 1], l1x1_w[CH + 2], 0.0);
    let l1x1_row2 = _mm_setr_ps(l1x1_w[2 * CH], l1x1_w[2 * CH + 1], l1x1_w[2 * CH + 2], 0.0);
    let l1x1_b_v4 = _mm_setr_ps(l1x1_b[0], l1x1_b[1], l1x1_b[2], 0.0);

    let l1x1_b_v8 = _mm256_set_m128(l1x1_b_v4, l1x1_b_v4);
    let l1x1_row0_v8 = _mm256_set_m128(l1x1_row0, l1x1_row0);
    let l1x1_row1_v8 = _mm256_set_m128(l1x1_row1, l1x1_row1);
    let l1x1_row2_v8 = _mm256_set_m128(l1x1_row2, l1x1_row2);

    let slope_v8 = _mm256_set1_ps(A2_LEAKY_SLOPE);
    let zero_v8 = _mm256_setzero_ps();

    let n_paired = (num_frames / 2) * 2;

    for f in (0..n_paired).step_by(2) {
        let z_off = f * CH_PAD;
        let cond_v8 = _mm256_setr_ps(
            input_cond[f],
            input_cond[f],
            input_cond[f],
            input_cond[f],
            input_cond[f + 1],
            input_cond[f + 1],
            input_cond[f + 1],
            input_cond[f + 1],
        );

        let mut zv = _mm256_loadu_ps(z_buf.as_ptr().add(z_off));
        zv = _mm256_add_ps(zv, _mm256_mul_ps(mixin_v8, cond_v8));
        zv = _mm256_blendv_ps(
            zv,
            _mm256_mul_ps(zv, slope_v8),
            _mm256_cmp_ps(zv, zero_v8, _CMP_LT_OS),
        );
        _mm256_storeu_ps(z_buf.as_mut_ptr().add(z_off), zv);

        let zv_reload = _mm256_loadu_ps(z_buf.as_ptr().add(z_off));
        let zv_lo = _mm256_castps256_ps128(zv_reload);
        let zv_hi = _mm256_extractf128_ps(zv_reload, 1);

        if is_first {
            let head_off0 = (head_col + f) * CH;
            let head_off1 = (head_col + f + 1) * CH;
            *head_accum.get_unchecked_mut(head_off0) = _mm_cvtss_f32(zv_lo);
            *head_accum.get_unchecked_mut(head_off0 + 1) =
                _mm_cvtss_f32(_mm_shuffle_ps(zv_lo, zv_lo, 0x55));
            *head_accum.get_unchecked_mut(head_off0 + 2) =
                _mm_cvtss_f32(_mm_shuffle_ps(zv_lo, zv_lo, 0xAA));
            *head_accum.get_unchecked_mut(head_off1) = _mm_cvtss_f32(zv_hi);
            *head_accum.get_unchecked_mut(head_off1 + 1) =
                _mm_cvtss_f32(_mm_shuffle_ps(zv_hi, zv_hi, 0x55));
            *head_accum.get_unchecked_mut(head_off1 + 2) =
                _mm_cvtss_f32(_mm_shuffle_ps(zv_hi, zv_hi, 0xAA));
        } else {
            let head_off0 = (head_col + f) * CH;
            let head_off1 = (head_col + f + 1) * CH;
            *head_accum.get_unchecked_mut(head_off0) += _mm_cvtss_f32(zv_lo);
            *head_accum.get_unchecked_mut(head_off0 + 1) +=
                _mm_cvtss_f32(_mm_shuffle_ps(zv_lo, zv_lo, 0x55));
            *head_accum.get_unchecked_mut(head_off0 + 2) +=
                _mm_cvtss_f32(_mm_shuffle_ps(zv_lo, zv_lo, 0xAA));
            *head_accum.get_unchecked_mut(head_off1) += _mm_cvtss_f32(zv_hi);
            *head_accum.get_unchecked_mut(head_off1 + 1) +=
                _mm_cvtss_f32(_mm_shuffle_ps(zv_hi, zv_hi, 0x55));
            *head_accum.get_unchecked_mut(head_off1 + 2) +=
                _mm_cvtss_f32(_mm_shuffle_ps(zv_hi, zv_hi, 0xAA));
        }

        if !is_last {
            let zu0_v8 = _mm256_setr_ps(
                _mm_cvtss_f32(zv_lo),
                _mm_cvtss_f32(zv_lo),
                _mm_cvtss_f32(zv_lo),
                _mm_cvtss_f32(zv_lo),
                _mm_cvtss_f32(zv_hi),
                _mm_cvtss_f32(zv_hi),
                _mm_cvtss_f32(zv_hi),
                _mm_cvtss_f32(zv_hi),
            );
            let zu1_v8 = _mm256_setr_ps(
                _mm_cvtss_f32(_mm_shuffle_ps(zv_lo, zv_lo, 0x55)),
                _mm_cvtss_f32(_mm_shuffle_ps(zv_lo, zv_lo, 0x55)),
                _mm_cvtss_f32(_mm_shuffle_ps(zv_lo, zv_lo, 0x55)),
                _mm_cvtss_f32(_mm_shuffle_ps(zv_lo, zv_lo, 0x55)),
                _mm_cvtss_f32(_mm_shuffle_ps(zv_hi, zv_hi, 0x55)),
                _mm_cvtss_f32(_mm_shuffle_ps(zv_hi, zv_hi, 0x55)),
                _mm_cvtss_f32(_mm_shuffle_ps(zv_hi, zv_hi, 0x55)),
                _mm_cvtss_f32(_mm_shuffle_ps(zv_hi, zv_hi, 0x55)),
            );
            let zu2_v8 = _mm256_setr_ps(
                _mm_cvtss_f32(_mm_shuffle_ps(zv_lo, zv_lo, 0xAA)),
                _mm_cvtss_f32(_mm_shuffle_ps(zv_lo, zv_lo, 0xAA)),
                _mm_cvtss_f32(_mm_shuffle_ps(zv_lo, zv_lo, 0xAA)),
                _mm_cvtss_f32(_mm_shuffle_ps(zv_lo, zv_lo, 0xAA)),
                _mm_cvtss_f32(_mm_shuffle_ps(zv_hi, zv_hi, 0xAA)),
                _mm_cvtss_f32(_mm_shuffle_ps(zv_hi, zv_hi, 0xAA)),
                _mm_cvtss_f32(_mm_shuffle_ps(zv_hi, zv_hi, 0xAA)),
                _mm_cvtss_f32(_mm_shuffle_ps(zv_hi, zv_hi, 0xAA)),
            );

            let mut acc8 = l1x1_b_v8;
            acc8 = _mm256_fmadd_ps(zu0_v8, l1x1_row0_v8, acc8);
            acc8 = _mm256_fmadd_ps(zu1_v8, l1x1_row1_v8, acc8);
            acc8 = _mm256_fmadd_ps(zu2_v8, l1x1_row2_v8, acc8);

            let mut l1x1_scratch = [0.0f32; 8];
            _mm256_storeu_ps(l1x1_scratch.as_mut_ptr(), acc8);

            let lin_off0 = f * CH;
            let lin_off1 = (f + 1) * CH;
            *layer_in.get_unchecked_mut(lin_off0) += l1x1_scratch[0];
            *layer_in.get_unchecked_mut(lin_off0 + 1) += l1x1_scratch[1];
            *layer_in.get_unchecked_mut(lin_off0 + 2) += l1x1_scratch[2];
            *layer_in.get_unchecked_mut(lin_off1) += l1x1_scratch[CH_PAD];
            *layer_in.get_unchecked_mut(lin_off1 + 1) += l1x1_scratch[CH_PAD + 1];
            *layer_in.get_unchecked_mut(lin_off1 + 2) += l1x1_scratch[CH_PAD + 2];
        }
    }

    #[expect(
        clippy::needless_range_loop,
        reason = "Range loop required for explicit SIMD lane indexing not expressible via iterator"
    )]
    for f in n_paired..num_frames {
        let z_off = f * CH_PAD;
        let z_slice = &mut z_buf[z_off..z_off + CH];
        for c in 0..CH {
            z_slice[c] += mixin_w[c] * input_cond[f];
        }
        for c in 0..CH {
            let v = z_slice[c];
            z_slice[c] = if v < 0.0 { v * A2_LEAKY_SLOPE } else { v };
        }

        let head_off = (head_col + f) * CH;
        if is_first {
            head_accum[head_off..head_off + CH].copy_from_slice(z_slice);
        } else {
            for c in 0..CH {
                head_accum[head_off + c] += z_slice[c];
            }
        }

        if !is_last {
            let lin_off = f * CH;
            for c in 0..CH {
                let mut sum = l1x1_b[c];
                for u in 0..CH {
                    sum += l1x1_w[u * CH + c] * z_slice[u];
                }
                layer_in[lin_off + c] += sum;
            }
        }
    }
}

/// Native AArch64 NEON fused SoA `T=8` / `T=4` kernel for `CH=3` layers.
///
/// Keeps all 3 channels of 8 consecutive frames in 6 NEON registers
/// (`float32x4x3_t` × 2, 0% wasted lanes, zero intermediate `z_buf` stack array):
/// dilated conv → mixin → optional precomputed `activation_pre_film` →
/// LeakyReLU(0.01) → head accumulate → L1x1 residual.
#[cfg(target_arch = "aarch64")]
mod neon {
    use super::A2Conv1dCh3;
    use crate::models::a2::params::A2_LEAKY_SLOPE;
    use core::arch::aarch64::{
        float32x4x3_t, vaddq_f32, vdupq_n_f32, vfmaq_f32, vfmaq_laneq_f32, vld1q_f32, vld3q_f32,
        vmaxq_f32, vmulq_f32, vst3q_f32,
    };

    pub(super) enum ActPreFilmNeon<'a> {
        None,
        Precomputed {
            scale: &'a [f32],
            shift: &'a [f32],
        },
        LiveCond1 {
            weights: &'a [f32],
            bias: &'a [f32],
            has_shift: bool,
        },
    }

    const FILM_NONE: u8 = 0;
    const FILM_PRECOMPUTED: u8 = 1;
    const FILM_LIVE_COND1: u8 = 2;

    #[inline]
    #[target_feature(enable = "neon")]
    pub(super) unsafe fn layer_forward_ch3_fused_neon(
        conv: &A2Conv1dCh3,
        mixin_w: &[f32],
        l1x1_w: &[f32],
        l1x1_b: &[f32],
        act_pre_film: ActPreFilmNeon<'_>,
        layer_buffer: &[f32],
        frame_start: usize,
        num_frames: usize,
        input_cond: &[f32],
        head_accum: &mut [f32],
        head_col: usize,
        layer_in: &mut [f32],
        is_first: bool,
        is_last: bool,
    ) {
        // SAFETY: NEON is baseline on aarch64 and each specialized kernel validates
        // all slice lengths fail-closed before reading/writing.
        unsafe {
            match act_pre_film {
                ActPreFilmNeon::None => layer_forward_ch3_fused_neon_impl::<FILM_NONE>(
                    conv,
                    mixin_w,
                    l1x1_w,
                    l1x1_b,
                    act_pre_film,
                    layer_buffer,
                    frame_start,
                    num_frames,
                    input_cond,
                    head_accum,
                    head_col,
                    layer_in,
                    is_first,
                    is_last,
                ),
                ActPreFilmNeon::Precomputed { .. } => {
                    layer_forward_ch3_fused_neon_impl::<FILM_PRECOMPUTED>(
                        conv,
                        mixin_w,
                        l1x1_w,
                        l1x1_b,
                        act_pre_film,
                        layer_buffer,
                        frame_start,
                        num_frames,
                        input_cond,
                        head_accum,
                        head_col,
                        layer_in,
                        is_first,
                        is_last,
                    )
                }
                ActPreFilmNeon::LiveCond1 { .. } => {
                    layer_forward_ch3_fused_neon_impl::<FILM_LIVE_COND1>(
                        conv,
                        mixin_w,
                        l1x1_w,
                        l1x1_b,
                        act_pre_film,
                        layer_buffer,
                        frame_start,
                        num_frames,
                        input_cond,
                        head_accum,
                        head_col,
                        layer_in,
                        is_first,
                        is_last,
                    )
                }
            }
        }
    }

    #[inline(never)]
    #[target_feature(enable = "neon")]
    unsafe fn layer_forward_ch3_fused_neon_impl<const FILM_MODE: u8>(
        conv: &A2Conv1dCh3,
        mixin_w: &[f32],
        l1x1_w: &[f32],
        l1x1_b: &[f32],
        act_pre_film: ActPreFilmNeon<'_>,
        layer_buffer: &[f32],
        frame_start: usize,
        num_frames: usize,
        input_cond: &[f32],
        head_accum: &mut [f32],
        head_col: usize,
        layer_in: &mut [f32],
        is_first: bool,
        is_last: bool,
    ) {
        use core::arch::aarch64::{vcombine_f32, vdup_n_f32, vld1_f32};

        const CH: usize = 3;
        if num_frames == 0 {
            return;
        }
        let kernel = conv.kernel;
        let dilation = conv.dilation;
        let lookback = match kernel.checked_sub(1).and_then(|k| k.checked_mul(dilation)) {
            Some(lb) if frame_start >= lb => lb,
            _ => return,
        };
        let _ = lookback;
        if conv.weights.len() < kernel * 16
            || conv.bias.len() < CH
            || mixin_w.len() < CH
            || l1x1_w.len() < CH * CH
            || l1x1_b.len() < CH
            || input_cond.len() < num_frames
            || layer_buffer.len() < (frame_start + num_frames) * CH
            || head_accum.len() < (head_col + num_frames) * CH
            || (!is_last && layer_in.len() < num_frames * CH)
        {
            return;
        }

        let buf = layer_buffer.as_ptr();
        let w_ptr = conv.weights.as_ptr();
        let cond_ptr = input_cond.as_ptr();
        let head_ptr = head_accum.as_mut_ptr();
        let lin_ptr = layer_in.as_mut_ptr();

        // SAFETY: all slice lengths (`weights`, `bias`, `mixin_w`, `l1x1_w`, `l1x1_b`,
        // `layer_buffer`, `input_cond`, `head_accum`, `layer_in`) are validated above.
        unsafe {
            let b0 = vdupq_n_f32(*conv.bias.as_ptr());
            let b1 = vdupq_n_f32(*conv.bias.as_ptr().add(1));
            let b2 = vdupq_n_f32(*conv.bias.as_ptr().add(2));
            let mw0 = vdupq_n_f32(*mixin_w.as_ptr());
            let mw1 = vdupq_n_f32(*mixin_w.as_ptr().add(1));
            let mw2 = vdupq_n_f32(*mixin_w.as_ptr().add(2));

            let (
                bsc0_s,
                bsc1_s,
                bsc2_s,
                bsh0_s,
                bsh1_s,
                bsh2_s,
                wsc0_s,
                wsc1_s,
                wsc2_s,
                wsh0_s,
                wsh1_s,
                wsh2_s,
            ) = if FILM_MODE == FILM_PRECOMPUTED {
                match act_pre_film {
                    ActPreFilmNeon::Precomputed { scale, shift } => (
                        scale[0], scale[1], scale[2], shift[0], shift[1], shift[2], 0.0, 0.0, 0.0,
                        0.0, 0.0, 0.0,
                    ),
                    _ => return,
                }
            } else if FILM_MODE == FILM_LIVE_COND1 {
                match act_pre_film {
                    ActPreFilmNeon::LiveCond1 {
                        weights,
                        bias,
                        has_shift,
                    } => {
                        let (bsh0, bsh1, bsh2, wsh0, wsh1, wsh2) = if has_shift {
                            (
                                bias[3], bias[4], bias[5], weights[3], weights[4], weights[5],
                            )
                        } else {
                            (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
                        };
                        (
                            bias[0], bias[1], bias[2], bsh0, bsh1, bsh2, weights[0], weights[1],
                            weights[2], wsh0, wsh1, wsh2,
                        )
                    }
                    _ => return,
                }
            } else {
                (1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
            };

            let slope_v = vdupq_n_f32(A2_LEAKY_SLOPE);

            let lb0 = vdupq_n_f32(*l1x1_b.as_ptr());
            let lb1 = vdupq_n_f32(*l1x1_b.as_ptr().add(1));
            let lb2 = vdupq_n_f32(*l1x1_b.as_ptr().add(2));
            let lw0 = vcombine_f32(
                vld1_f32(l1x1_w.as_ptr()),
                vdup_n_f32(*l1x1_w.as_ptr().add(2)),
            );
            let lw1 = vcombine_f32(
                vld1_f32(l1x1_w.as_ptr().add(3)),
                vdup_n_f32(*l1x1_w.as_ptr().add(5)),
            );
            let lw2 = vcombine_f32(
                vld1_f32(l1x1_w.as_ptr().add(6)),
                vdup_n_f32(*l1x1_w.as_ptr().add(8)),
            );

            let n8 = num_frames & !7;
            let n4 = num_frames & !3;
            let mut f = 0usize;

            while f < n8 {
                let frame0 = frame_start + f;
                let mut acc_a = float32x4x3_t(b0, b1, b2);
                let mut acc_b = float32x4x3_t(b0, b1, b2);

                for k in 0..kernel {
                    let taps_back = (kernel - 1 - k) * dilation;
                    let hb = buf.add((frame0 - taps_back) * CH);
                    let wk = w_ptr.add(k * 16);

                    let ha = vld3q_f32(hb);
                    let hb_v = vld3q_f32(hb.add(12));
                    let w0 = vld1q_f32(wk);
                    let w1 = vld1q_f32(wk.add(4));
                    let w2 = vld1q_f32(wk.add(8));

                    acc_a.0 = vfmaq_laneq_f32::<0>(acc_a.0, ha.0, w0);
                    acc_a.1 = vfmaq_laneq_f32::<1>(acc_a.1, ha.0, w0);
                    acc_a.2 = vfmaq_laneq_f32::<2>(acc_a.2, ha.0, w0);
                    acc_b.0 = vfmaq_laneq_f32::<0>(acc_b.0, hb_v.0, w0);
                    acc_b.1 = vfmaq_laneq_f32::<1>(acc_b.1, hb_v.0, w0);
                    acc_b.2 = vfmaq_laneq_f32::<2>(acc_b.2, hb_v.0, w0);

                    acc_a.0 = vfmaq_laneq_f32::<0>(acc_a.0, ha.1, w1);
                    acc_a.1 = vfmaq_laneq_f32::<1>(acc_a.1, ha.1, w1);
                    acc_a.2 = vfmaq_laneq_f32::<2>(acc_a.2, ha.1, w1);
                    acc_b.0 = vfmaq_laneq_f32::<0>(acc_b.0, hb_v.1, w1);
                    acc_b.1 = vfmaq_laneq_f32::<1>(acc_b.1, hb_v.1, w1);
                    acc_b.2 = vfmaq_laneq_f32::<2>(acc_b.2, hb_v.1, w1);

                    acc_a.0 = vfmaq_laneq_f32::<0>(acc_a.0, ha.2, w2);
                    acc_a.1 = vfmaq_laneq_f32::<1>(acc_a.1, ha.2, w2);
                    acc_a.2 = vfmaq_laneq_f32::<2>(acc_a.2, ha.2, w2);
                    acc_b.0 = vfmaq_laneq_f32::<0>(acc_b.0, hb_v.2, w2);
                    acc_b.1 = vfmaq_laneq_f32::<1>(acc_b.1, hb_v.2, w2);
                    acc_b.2 = vfmaq_laneq_f32::<2>(acc_b.2, hb_v.2, w2);
                }

                // Mixin (cond_size == 1).
                let ca = vld1q_f32(cond_ptr.add(f));
                let cb = vld1q_f32(cond_ptr.add(f + 4));
                acc_a.0 = vfmaq_f32(acc_a.0, ca, mw0);
                acc_a.1 = vfmaq_f32(acc_a.1, ca, mw1);
                acc_a.2 = vfmaq_f32(acc_a.2, ca, mw2);
                acc_b.0 = vfmaq_f32(acc_b.0, cb, mw0);
                acc_b.1 = vfmaq_f32(acc_b.1, cb, mw1);
                acc_b.2 = vfmaq_f32(acc_b.2, cb, mw2);

                // Optional activation_pre_film (precomputed or live cond_size == 1).
                if FILM_MODE == FILM_LIVE_COND1 {
                    let zero_v = vdupq_n_f32(0.0);
                    let sc0 = vdupq_n_f32(bsc0_s);
                    let sc1 = vdupq_n_f32(bsc1_s);
                    let sc2 = vdupq_n_f32(bsc2_s);
                    let sh0 = vdupq_n_f32(bsh0_s);
                    let sh1 = vdupq_n_f32(bsh1_s);
                    let sh2 = vdupq_n_f32(bsh2_s);
                    let wsc0 = vdupq_n_f32(wsc0_s);
                    let wsc1 = vdupq_n_f32(wsc1_s);
                    let wsc2 = vdupq_n_f32(wsc2_s);
                    let wsh0 = vdupq_n_f32(wsh0_s);
                    let wsh1 = vdupq_n_f32(wsh1_s);
                    let wsh2 = vdupq_n_f32(wsh2_s);

                    let s0a = vaddq_f32(sc0, vaddq_f32(zero_v, vmulq_f32(wsc0, ca)));
                    let s1a = vaddq_f32(sc1, vaddq_f32(zero_v, vmulq_f32(wsc1, ca)));
                    let s2a = vaddq_f32(sc2, vaddq_f32(zero_v, vmulq_f32(wsc2, ca)));
                    let t0a = vaddq_f32(sh0, vaddq_f32(zero_v, vmulq_f32(wsh0, ca)));
                    let t1a = vaddq_f32(sh1, vaddq_f32(zero_v, vmulq_f32(wsh1, ca)));
                    let t2a = vaddq_f32(sh2, vaddq_f32(zero_v, vmulq_f32(wsh2, ca)));
                    acc_a.0 = vfmaq_f32(t0a, acc_a.0, s0a);
                    acc_a.1 = vfmaq_f32(t1a, acc_a.1, s1a);
                    acc_a.2 = vfmaq_f32(t2a, acc_a.2, s2a);

                    let s0b = vaddq_f32(sc0, vaddq_f32(zero_v, vmulq_f32(wsc0, cb)));
                    let s1b = vaddq_f32(sc1, vaddq_f32(zero_v, vmulq_f32(wsc1, cb)));
                    let s2b = vaddq_f32(sc2, vaddq_f32(zero_v, vmulq_f32(wsc2, cb)));
                    let t0b = vaddq_f32(sh0, vaddq_f32(zero_v, vmulq_f32(wsh0, cb)));
                    let t1b = vaddq_f32(sh1, vaddq_f32(zero_v, vmulq_f32(wsh1, cb)));
                    let t2b = vaddq_f32(sh2, vaddq_f32(zero_v, vmulq_f32(wsh2, cb)));
                    acc_b.0 = vfmaq_f32(t0b, acc_b.0, s0b);
                    acc_b.1 = vfmaq_f32(t1b, acc_b.1, s1b);
                    acc_b.2 = vfmaq_f32(t2b, acc_b.2, s2b);
                } else if FILM_MODE == FILM_PRECOMPUTED {
                    let sc0 = vdupq_n_f32(bsc0_s);
                    let sc1 = vdupq_n_f32(bsc1_s);
                    let sc2 = vdupq_n_f32(bsc2_s);
                    let sh0 = vdupq_n_f32(bsh0_s);
                    let sh1 = vdupq_n_f32(bsh1_s);
                    let sh2 = vdupq_n_f32(bsh2_s);
                    acc_a.0 = vfmaq_f32(sh0, acc_a.0, sc0);
                    acc_a.1 = vfmaq_f32(sh1, acc_a.1, sc1);
                    acc_a.2 = vfmaq_f32(sh2, acc_a.2, sc2);
                    acc_b.0 = vfmaq_f32(sh0, acc_b.0, sc0);
                    acc_b.1 = vfmaq_f32(sh1, acc_b.1, sc1);
                    acc_b.2 = vfmaq_f32(sh2, acc_b.2, sc2);
                }

                // LeakyReLU(0.01).
                acc_a.0 = vmaxq_f32(acc_a.0, vmulq_f32(acc_a.0, slope_v));
                acc_a.1 = vmaxq_f32(acc_a.1, vmulq_f32(acc_a.1, slope_v));
                acc_a.2 = vmaxq_f32(acc_a.2, vmulq_f32(acc_a.2, slope_v));
                acc_b.0 = vmaxq_f32(acc_b.0, vmulq_f32(acc_b.0, slope_v));
                acc_b.1 = vmaxq_f32(acc_b.1, vmulq_f32(acc_b.1, slope_v));
                acc_b.2 = vmaxq_f32(acc_b.2, vmulq_f32(acc_b.2, slope_v));

                // Head accumulate.
                let hp_a = head_ptr.add((head_col + f) * CH);
                let hp_b = hp_a.add(12);
                if is_first {
                    vst3q_f32(hp_a, acc_a);
                    vst3q_f32(hp_b, acc_b);
                } else {
                    let mut ha = vld3q_f32(hp_a);
                    let mut hb = vld3q_f32(hp_b);
                    ha.0 = vaddq_f32(ha.0, acc_a.0);
                    ha.1 = vaddq_f32(ha.1, acc_a.1);
                    ha.2 = vaddq_f32(ha.2, acc_a.2);
                    hb.0 = vaddq_f32(hb.0, acc_b.0);
                    hb.1 = vaddq_f32(hb.1, acc_b.1);
                    hb.2 = vaddq_f32(hb.2, acc_b.2);
                    vst3q_f32(hp_a, ha);
                    vst3q_f32(hp_b, hb);
                }

                // L1x1 residual.
                if !is_last {
                    let lp_a = lin_ptr.add(f * CH);
                    let lp_b = lp_a.add(12);
                    let mut la = vld3q_f32(lp_a);
                    let mut lb = vld3q_f32(lp_b);

                    let mut o0 = vfmaq_laneq_f32::<0>(lb0, acc_a.0, lw0);
                    let mut o1 = vfmaq_laneq_f32::<1>(lb1, acc_a.0, lw0);
                    let mut o2 = vfmaq_laneq_f32::<2>(lb2, acc_a.0, lw0);
                    let mut p0 = vfmaq_laneq_f32::<0>(lb0, acc_b.0, lw0);
                    let mut p1 = vfmaq_laneq_f32::<1>(lb1, acc_b.0, lw0);
                    let mut p2 = vfmaq_laneq_f32::<2>(lb2, acc_b.0, lw0);

                    o0 = vfmaq_laneq_f32::<0>(o0, acc_a.1, lw1);
                    o1 = vfmaq_laneq_f32::<1>(o1, acc_a.1, lw1);
                    o2 = vfmaq_laneq_f32::<2>(o2, acc_a.1, lw1);
                    p0 = vfmaq_laneq_f32::<0>(p0, acc_b.1, lw1);
                    p1 = vfmaq_laneq_f32::<1>(p1, acc_b.1, lw1);
                    p2 = vfmaq_laneq_f32::<2>(p2, acc_b.1, lw1);

                    o0 = vfmaq_laneq_f32::<0>(o0, acc_a.2, lw2);
                    o1 = vfmaq_laneq_f32::<1>(o1, acc_a.2, lw2);
                    o2 = vfmaq_laneq_f32::<2>(o2, acc_a.2, lw2);
                    p0 = vfmaq_laneq_f32::<0>(p0, acc_b.2, lw2);
                    p1 = vfmaq_laneq_f32::<1>(p1, acc_b.2, lw2);
                    p2 = vfmaq_laneq_f32::<2>(p2, acc_b.2, lw2);

                    la.0 = vaddq_f32(la.0, o0);
                    la.1 = vaddq_f32(la.1, o1);
                    la.2 = vaddq_f32(la.2, o2);
                    lb.0 = vaddq_f32(lb.0, p0);
                    lb.1 = vaddq_f32(lb.1, p1);
                    lb.2 = vaddq_f32(lb.2, p2);
                    vst3q_f32(lp_a, la);
                    vst3q_f32(lp_b, lb);
                }

                f += 8;
            }

            while f < n4 {
                let frame0 = frame_start + f;
                let mut acc_a = float32x4x3_t(b0, b1, b2);

                for k in 0..kernel {
                    let taps_back = (kernel - 1 - k) * dilation;
                    let hb = buf.add((frame0 - taps_back) * CH);
                    let wk = w_ptr.add(k * 16);

                    let ha = vld3q_f32(hb);
                    let w0 = vld1q_f32(wk);
                    let w1 = vld1q_f32(wk.add(4));
                    let w2 = vld1q_f32(wk.add(8));

                    acc_a.0 = vfmaq_laneq_f32::<0>(acc_a.0, ha.0, w0);
                    acc_a.1 = vfmaq_laneq_f32::<1>(acc_a.1, ha.0, w0);
                    acc_a.2 = vfmaq_laneq_f32::<2>(acc_a.2, ha.0, w0);
                    acc_a.0 = vfmaq_laneq_f32::<0>(acc_a.0, ha.1, w1);
                    acc_a.1 = vfmaq_laneq_f32::<1>(acc_a.1, ha.1, w1);
                    acc_a.2 = vfmaq_laneq_f32::<2>(acc_a.2, ha.1, w1);
                    acc_a.0 = vfmaq_laneq_f32::<0>(acc_a.0, ha.2, w2);
                    acc_a.1 = vfmaq_laneq_f32::<1>(acc_a.1, ha.2, w2);
                    acc_a.2 = vfmaq_laneq_f32::<2>(acc_a.2, ha.2, w2);
                }

                let ca = vld1q_f32(cond_ptr.add(f));
                acc_a.0 = vfmaq_f32(acc_a.0, ca, mw0);
                acc_a.1 = vfmaq_f32(acc_a.1, ca, mw1);
                acc_a.2 = vfmaq_f32(acc_a.2, ca, mw2);

                if FILM_MODE == FILM_LIVE_COND1 {
                    let zero_v = vdupq_n_f32(0.0);
                    let sc0 = vdupq_n_f32(bsc0_s);
                    let sc1 = vdupq_n_f32(bsc1_s);
                    let sc2 = vdupq_n_f32(bsc2_s);
                    let sh0 = vdupq_n_f32(bsh0_s);
                    let sh1 = vdupq_n_f32(bsh1_s);
                    let sh2 = vdupq_n_f32(bsh2_s);
                    let wsc0 = vdupq_n_f32(wsc0_s);
                    let wsc1 = vdupq_n_f32(wsc1_s);
                    let wsc2 = vdupq_n_f32(wsc2_s);
                    let wsh0 = vdupq_n_f32(wsh0_s);
                    let wsh1 = vdupq_n_f32(wsh1_s);
                    let wsh2 = vdupq_n_f32(wsh2_s);
                    let s0a = vaddq_f32(sc0, vaddq_f32(zero_v, vmulq_f32(wsc0, ca)));
                    let s1a = vaddq_f32(sc1, vaddq_f32(zero_v, vmulq_f32(wsc1, ca)));
                    let s2a = vaddq_f32(sc2, vaddq_f32(zero_v, vmulq_f32(wsc2, ca)));
                    let t0a = vaddq_f32(sh0, vaddq_f32(zero_v, vmulq_f32(wsh0, ca)));
                    let t1a = vaddq_f32(sh1, vaddq_f32(zero_v, vmulq_f32(wsh1, ca)));
                    let t2a = vaddq_f32(sh2, vaddq_f32(zero_v, vmulq_f32(wsh2, ca)));
                    acc_a.0 = vfmaq_f32(t0a, acc_a.0, s0a);
                    acc_a.1 = vfmaq_f32(t1a, acc_a.1, s1a);
                    acc_a.2 = vfmaq_f32(t2a, acc_a.2, s2a);
                } else if FILM_MODE == FILM_PRECOMPUTED {
                    let sc0 = vdupq_n_f32(bsc0_s);
                    let sc1 = vdupq_n_f32(bsc1_s);
                    let sc2 = vdupq_n_f32(bsc2_s);
                    let sh0 = vdupq_n_f32(bsh0_s);
                    let sh1 = vdupq_n_f32(bsh1_s);
                    let sh2 = vdupq_n_f32(bsh2_s);
                    acc_a.0 = vfmaq_f32(sh0, acc_a.0, sc0);
                    acc_a.1 = vfmaq_f32(sh1, acc_a.1, sc1);
                    acc_a.2 = vfmaq_f32(sh2, acc_a.2, sc2);
                }

                acc_a.0 = vmaxq_f32(acc_a.0, vmulq_f32(acc_a.0, slope_v));
                acc_a.1 = vmaxq_f32(acc_a.1, vmulq_f32(acc_a.1, slope_v));
                acc_a.2 = vmaxq_f32(acc_a.2, vmulq_f32(acc_a.2, slope_v));

                let hp_a = head_ptr.add((head_col + f) * CH);
                if is_first {
                    vst3q_f32(hp_a, acc_a);
                } else {
                    let mut ha = vld3q_f32(hp_a);
                    ha.0 = vaddq_f32(ha.0, acc_a.0);
                    ha.1 = vaddq_f32(ha.1, acc_a.1);
                    ha.2 = vaddq_f32(ha.2, acc_a.2);
                    vst3q_f32(hp_a, ha);
                }

                if !is_last {
                    let lp_a = lin_ptr.add(f * CH);
                    let mut la = vld3q_f32(lp_a);
                    let o0 = vfmaq_laneq_f32::<0>(
                        vfmaq_laneq_f32::<0>(vfmaq_laneq_f32::<0>(lb0, acc_a.0, lw0), acc_a.1, lw1),
                        acc_a.2,
                        lw2,
                    );
                    let o1 = vfmaq_laneq_f32::<1>(
                        vfmaq_laneq_f32::<1>(vfmaq_laneq_f32::<1>(lb1, acc_a.0, lw0), acc_a.1, lw1),
                        acc_a.2,
                        lw2,
                    );
                    let o2 = vfmaq_laneq_f32::<2>(
                        vfmaq_laneq_f32::<2>(vfmaq_laneq_f32::<2>(lb2, acc_a.0, lw0), acc_a.1, lw1),
                        acc_a.2,
                        lw2,
                    );
                    la.0 = vaddq_f32(la.0, o0);
                    la.1 = vaddq_f32(la.1, o1);
                    la.2 = vaddq_f32(la.2, o2);
                    vst3q_f32(lp_a, la);
                }

                f += 4;
            }

            for f in n4..num_frames {
                let frame_idx = frame_start + f;
                let mut z0 = *conv.bias.as_ptr();
                let mut z1 = *conv.bias.as_ptr().add(1);
                let mut z2 = *conv.bias.as_ptr().add(2);
                for k in 0..kernel {
                    let taps_back = (kernel - 1 - k) * dilation;
                    let hb = buf.add((frame_idx - taps_back) * CH);
                    let wk = w_ptr.add(k * 16);
                    let h0 = *hb;
                    let h1 = *hb.add(1);
                    let h2 = *hb.add(2);
                    z0 = (*wk).mul_add(h0, z0);
                    z1 = (*wk.add(1)).mul_add(h0, z1);
                    z2 = (*wk.add(2)).mul_add(h0, z2);
                    z0 = (*wk.add(4)).mul_add(h1, z0);
                    z1 = (*wk.add(5)).mul_add(h1, z1);
                    z2 = (*wk.add(6)).mul_add(h1, z2);
                    z0 = (*wk.add(8)).mul_add(h2, z0);
                    z1 = (*wk.add(9)).mul_add(h2, z1);
                    z2 = (*wk.add(10)).mul_add(h2, z2);
                }
                let c0 = *cond_ptr.add(f);
                z0 = (*mixin_w.as_ptr()).mul_add(c0, z0);
                z1 = (*mixin_w.as_ptr().add(1)).mul_add(c0, z1);
                z2 = (*mixin_w.as_ptr().add(2)).mul_add(c0, z2);
                if FILM_MODE == FILM_LIVE_COND1 {
                    let s0 = bsc0_s + (0.0f32 + wsc0_s * c0);
                    let s1 = bsc1_s + (0.0f32 + wsc1_s * c0);
                    let s2 = bsc2_s + (0.0f32 + wsc2_s * c0);
                    let t0 = bsh0_s + (0.0f32 + wsh0_s * c0);
                    let t1 = bsh1_s + (0.0f32 + wsh1_s * c0);
                    let t2 = bsh2_s + (0.0f32 + wsh2_s * c0);
                    z0 = z0.mul_add(s0, t0);
                    z1 = z1.mul_add(s1, t1);
                    z2 = z2.mul_add(s2, t2);
                } else if FILM_MODE == FILM_PRECOMPUTED {
                    z0 = z0.mul_add(bsc0_s, bsh0_s);
                    z1 = z1.mul_add(bsc1_s, bsh1_s);
                    z2 = z2.mul_add(bsc2_s, bsh2_s);
                }
                if z0 < 0.0 {
                    z0 *= A2_LEAKY_SLOPE;
                }
                if z1 < 0.0 {
                    z1 *= A2_LEAKY_SLOPE;
                }
                if z2 < 0.0 {
                    z2 *= A2_LEAKY_SLOPE;
                }
                let hp = head_ptr.add((head_col + f) * CH);
                if is_first {
                    *hp = z0;
                    *hp.add(1) = z1;
                    *hp.add(2) = z2;
                } else {
                    *hp += z0;
                    *hp.add(1) += z1;
                    *hp.add(2) += z2;
                }
                if !is_last {
                    let lp = lin_ptr.add(f * CH);
                    for oc in 0..CH {
                        let sum = (*l1x1_w.as_ptr().add(6 + oc)).mul_add(
                            z2,
                            (*l1x1_w.as_ptr().add(3 + oc)).mul_add(
                                z1,
                                (*l1x1_w.as_ptr().add(oc)).mul_add(z0, *l1x1_b.as_ptr().add(oc)),
                            ),
                        );
                        *lp.add(oc) += sum;
                    }
                }
            }
        }
    }
}
