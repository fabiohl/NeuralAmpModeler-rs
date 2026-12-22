// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Fábio Henrique de Lima Silva (fhl.bsb@gmail.com) All rights reserved.

//! SIMD block-tiled forward kernels for WaveNet A2 `CH = 8` layers.

use super::A2Conv1dCh8;
use super::MAX_KERNEL_FRAMES;
use crate::arch::simd::*;
use crate::math::common::SimdMath;
use crate::models::a2::film::{FilmBlock, film_block_apply};
use crate::models::a2::params::A2_LEAKY_SLOPE;

/// T=8 frame-tiled tap-major dilated conv for CH=8, AVX2+FMA.
///
/// Processes frames in groups of 8, accumulating all K taps into `T*C`
/// register-allocated accumulators. For each (tap, input_channel) pair,
/// loads the 8 output-channel weights once and broadcasts the history
/// value for each of the 8 frames via `_mm256_set1_ps`.
///
/// Maintaining 8 independent accumulator chains (a0..a7) saturates the
/// 2 FMA ports (~4-5 cycle latency → 8 in-flight chains needed for full
/// throughput). Register pressure: 8 accumulators + wcol + temp ≈ 10 YMM
/// (fits within 16 YMM of x86-64-v3).
///
/// # Safety
/// - `weights` must have at least `kernel * 64` valid f32 elements.
/// - `layer_buffer` must be large enough for all frame lookbacks.
/// - `z_out` must have at least `num_frames * 8` elements.
#[cfg_attr(target_arch = "x86_64", target_feature(enable = "avx2,fma"))]
#[cfg_attr(target_arch = "aarch64", target_feature(enable = "neon"))]
pub unsafe fn conv1d_ch8_t8_avx2(
    weights: &[f32],
    bias: &[f32],
    dilation: usize,
    kernel: usize,
    layer_buffer: &[f32],
    frame_start: usize,
    num_frames: usize,
    z_out: &mut [f32],
) {
    debug_assert!(z_out.len() >= num_frames * 8);
    debug_assert!(weights.len() >= kernel * 64);
    debug_assert!(bias.len() >= 8);

    let ch: usize = 8;
    let d = dilation as isize;
    let k_i = kernel as isize;
    let buf = layer_buffer.as_ptr();
    let w_ptr = weights.as_ptr();

    let bias_v = _mm256_loadu_ps(bias.as_ptr());

    const T: usize = 8;
    let n_tiled = (num_frames / T) * T;

    for f in (0..n_tiled).step_by(T) {
        let frame0 = (frame_start + f) as isize;
        // aarch64: a NEON-native tile (vector history loads, lane FMAs)
        // instead of the AVX2 shape, whose 64 scalar history loads per tap
        // and register spills dominate on NEON. Same FMA order: bit-exact.
        #[cfg(target_arch = "aarch64")]
        neon::ch8_tile(
            w_ptr,
            bias.as_ptr(),
            buf,
            frame0,
            d,
            kernel,
            z_out.as_mut_ptr().add(f * ch),
        );
        #[cfg(not(target_arch = "aarch64"))]
        {
            let mut a0 = bias_v;
            let mut a1 = bias_v;
            let mut a2 = bias_v;
            let mut a3 = bias_v;
            let mut a4 = bias_v;
            let mut a5 = bias_v;
            let mut a6 = bias_v;
            let mut a7 = bias_v;

            for k in 0..kernel {
                let wk_base = (k * 64) as isize;
                let taps_back = k_i - 1 - k as isize;
                // Defensive clamp: mirrors the pattern from crate::models::wavenet::conv1d (F-01/R-2).
                let tap0 = (frame0 - d * taps_back).max(0);
                let hb = buf.offset(tap0 * ch as isize);
                for cp in 0..ch {
                    let wcol = _mm256_loadu_ps(w_ptr.offset(wk_base + (cp * 8) as isize));
                    let h0 = *hb.add(cp);
                    let h1 = *hb.add(ch + cp);
                    let h2 = *hb.add(2 * ch + cp);
                    let h3 = *hb.add(3 * ch + cp);
                    let h4 = *hb.add(4 * ch + cp);
                    let h5 = *hb.add(5 * ch + cp);
                    let h6 = *hb.add(6 * ch + cp);
                    let h7 = *hb.add(7 * ch + cp);
                    a0 = _mm256_fmadd_ps(wcol, _mm256_set1_ps(h0), a0);
                    a1 = _mm256_fmadd_ps(wcol, _mm256_set1_ps(h1), a1);
                    a2 = _mm256_fmadd_ps(wcol, _mm256_set1_ps(h2), a2);
                    a3 = _mm256_fmadd_ps(wcol, _mm256_set1_ps(h3), a3);
                    a4 = _mm256_fmadd_ps(wcol, _mm256_set1_ps(h4), a4);
                    a5 = _mm256_fmadd_ps(wcol, _mm256_set1_ps(h5), a5);
                    a6 = _mm256_fmadd_ps(wcol, _mm256_set1_ps(h6), a6);
                    a7 = _mm256_fmadd_ps(wcol, _mm256_set1_ps(h7), a7);
                }
            }

            _mm256_storeu_ps(z_out.as_mut_ptr().add(f * ch), a0);
            _mm256_storeu_ps(z_out.as_mut_ptr().add((f + 1) * ch), a1);
            _mm256_storeu_ps(z_out.as_mut_ptr().add((f + 2) * ch), a2);
            _mm256_storeu_ps(z_out.as_mut_ptr().add((f + 3) * ch), a3);
            _mm256_storeu_ps(z_out.as_mut_ptr().add((f + 4) * ch), a4);
            _mm256_storeu_ps(z_out.as_mut_ptr().add((f + 5) * ch), a5);
            _mm256_storeu_ps(z_out.as_mut_ptr().add((f + 6) * ch), a6);
            _mm256_storeu_ps(z_out.as_mut_ptr().add((f + 7) * ch), a7);
        }
    }

    for f in n_tiled..num_frames {
        let frame_idx = (frame_start + f) as isize;
        let mut acc = bias_v;
        for k in 0..kernel {
            let wk_base = (k * 64) as isize;
            let taps_back = k_i - 1 - k as isize;
            // Defensive clamp: mirrors the pattern from crate::models::wavenet::conv1d (F-01/R-2).
            let tap_base = (frame_idx - d * taps_back).max(0);
            let hb = buf.offset(tap_base * ch as isize);
            for cp in 0..ch {
                let wcol = _mm256_loadu_ps(w_ptr.offset(wk_base + (cp * 8) as isize));
                let hv = *hb.add(cp);
                acc = _mm256_fmadd_ps(wcol, _mm256_set1_ps(hv), acc);
            }
        }
        _mm256_storeu_ps(z_out.as_mut_ptr().add(f * ch), acc);
    }
}

/// Full layer forward pass for CH=8 using T=8 tiled tap-major conv.
///
/// Processes `num_frames` through: dilated conv → [FiLM post-conv] → bias → mixin →
/// [FiLM post-mixin] → LeakyReLU → [FiLM post-activation] → head accumulate →
/// l1x1 residual → [FiLM post-l1x1]. All operations use SIMD block processing
/// on `__m256` vectors.
///
/// FiLM presence is hoisted once per block into an `active_mask` bitmask
/// (see `FilmBlock::active_mask`): layers with no FiLM take a single
/// fast path with zero per-frame `Option` tests, while FiLM-active layers
/// pay exactly one predictable `u8` test per insertion point per frame.
/// `is_first` / `is_last` select one of four straight-line head/l1x1 tails
/// (no per-frame branch). Bit-exact: mask reflects load-time `Option`
/// presence, no allocation, no arithmetic change.
///
/// # Safety
/// Buffers must be sized appropriately. Caller ensures linear ring history
/// includes lookback + block frames.
#[expect(
    clippy::too_many_arguments,
    reason = "A2 CH=8 SIMD convolution kernel requiring many shape/stride parameters for optimized audio processing"
)]
#[cfg_attr(target_arch = "x86_64", target_feature(enable = "avx2,fma"))]
#[cfg_attr(target_arch = "aarch64", target_feature(enable = "neon"))]
pub unsafe fn layer_forward_ch8_block(
    conv: &A2Conv1dCh8,
    mixin_w: &[f32],
    l1x1_w: &[f32],
    l1x1_b: &[f32],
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
    // Fast path: no FiLM active anywhere in this layer — straight-line SIMD
    // with zero per-frame `Option` tests. Covers the canonical A2-Full/Lite
    // fixtures (all `active: false`) and therefore the measured
    // `WaveNet_A2_64_samp` certification scenario.
    let mask = film.active_mask();
    if mask == 0 {
        // SAFETY: same contract as this function (caller-verified buffer
        // capacities, linear ring history with lookback + block frames);
        // `layer_forward_ch8_block_no_film` is the `#[target_feature]`
        // straight-line twin with identical numerics.
        unsafe {
            layer_forward_ch8_block_no_film(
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
            && let Some(ref act_pre) = film.activation_pre_film
        {
            let film_mode = if let Some((scale, shift)) = act_pre.precomputed_scale_shift()
                && scale.len() >= 8
                && shift.len() >= 8
            {
                Some(neon::ActPreFilmNeon::Precomputed { scale, shift })
            } else if act_pre.cond_size == 1 && act_pre.channels == 8 && act_pre.config.groups == 1
            {
                let needed = if act_pre.config.shift { 16 } else { 8 };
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
                // SAFETY: NEON is baseline on aarch64, `mode` slices are validated above,
                // and `layer_forward_ch8_fused_neon` validates remaining buffer bounds fail-closed.
                unsafe {
                    neon::layer_forward_ch8_fused_neon(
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

    let ch: usize = 8;
    debug_assert!(mixin_w.len() >= ch);
    debug_assert!(l1x1_w.len() >= ch * ch);
    debug_assert!(l1x1_b.len() >= ch);
    debug_assert!(layer_in.len() >= num_frames * ch);
    debug_assert!(input_cond.len() >= num_frames);

    // `process()` guarantees ≤ MAX_KERNEL_FRAMES via internal chunking.
    debug_assert!(num_frames <= MAX_KERNEL_FRAMES);
    let mut z_buf = [0.0f32; MAX_KERNEL_FRAMES * 8];

    conv1d_ch8_t8_avx2(
        &conv.weights,
        &conv.bias,
        conv.dilation,
        conv.kernel,
        layer_buffer,
        frame_start,
        num_frames,
        &mut z_buf[..num_frames * ch],
    );

    // Snapshot presence once per block — the `Option`s below are load-time
    // fixed, so a single `u8` test per insertion point per frame replaces
    // 6 pointer-discriminant tests and keeps one predictable branch.
    const M_CONV_POST: u8 = 1 << 0;
    const M_MIXIN_PRE: u8 = 1 << 1;
    const M_MIXIN_POST: u8 = 1 << 2;
    const M_ACT_PRE: u8 = 1 << 3;
    const M_ACT_POST: u8 = 1 << 4;
    const M_L1X1_POST: u8 = 1 << 5;

    // 1b. FiLM: conv_post_film (post-conv, pre-mixin). Batch over the whole
    // block: bit-exact with the per-frame `process` loop, but reuses each
    // weight across frames instead of re-reading it per frame.
    if mask & M_CONV_POST != 0
        && let Some(ref mut film) = film.conv_post_film
    {
        // SAFETY: AVX2+FMA / NEON build contract; `film_block_apply` validates
        // all slice lengths fail-closed and is the single shared batched entry.
        unsafe {
            film_block_apply(
                film,
                &mut z_buf[..num_frames * ch],
                input_cond,
                num_frames,
                ch,
            );
        }
    }

    // 2. Post-conv: mixin (isolated scratch buffer).
    //
    // Presence is hoisted: `has_*` are plain bools computed once, so the
    // per-frame loop sees one predictable test per insertion point instead
    // of an `Option` discriminant load per frame.
    let has_mixin_pre = mask & M_MIXIN_PRE != 0;
    let has_mixin_post = mask & M_MIXIN_POST != 0;
    let has_act_pre = mask & M_ACT_PRE != 0;
    {
        // When `input_mixin_post_film` is active, build the whole block's
        // mixin vectors into a contiguous `[nf][ch]` scratch and FiLM them in
        // one batched pass (bit-exact with the per-frame loop). Otherwise the
        // mixin is a pure broadcast, accumulated straight into `z_buf`, and the
        // scratch is never allocated or zero-initialised.
        let mut mixin_blk_storage;
        let mixin_blk: &mut [f32] = if has_mixin_post {
            mixin_blk_storage = [0.0f32; MAX_KERNEL_FRAMES * 8];
            &mut mixin_blk_storage[..]
        } else {
            &mut []
        };
        let z = z_buf.as_mut_ptr();
        let mixin_v = _mm256_loadu_ps(mixin_w.as_ptr());
        for (f, cond_val) in input_cond.iter().take(num_frames).enumerate() {
            let off = f * ch;
            // 2a. Apply input_mixin_pre_film to condition (self-modulation,
            // C++ model.cpp:188-197). For cond_size == 1: cond = scale * cond + shift.
            let mut cond_mod = *cond_val;
            if has_mixin_pre && let Some(ref mut film) = film.input_mixin_pre_film {
                let orig = cond_mod;
                // SAFETY: `from_mut`/`from_ref` on stack-local `f32` values create valid
                // 1-element slices (cond_size == 1 here); `film.process` reads/writes only
                // this one element.
                unsafe {
                    film.process(
                        core::slice::from_mut(&mut cond_mod),
                        core::slice::from_ref(&orig),
                    );
                }
            }
            let cond_v = _mm256_set1_ps(cond_mod);
            let mix_v = _mm256_mul_ps(mixin_v, cond_v);
            if has_mixin_post {
                _mm256_storeu_ps(mixin_blk.as_mut_ptr().add(off), mix_v);
            } else {
                let mut zv = _mm256_loadu_ps(z.add(off));
                zv = _mm256_add_ps(zv, mix_v);
                _mm256_storeu_ps(z.add(off), zv);
            }
        }
        if has_mixin_post && let Some(ref mut film) = film.input_mixin_post_film {
            // SAFETY: AVX2+FMA / NEON build contract; buffer is `[nf][ch]` sized.
            unsafe {
                film_block_apply(
                    film,
                    &mut mixin_blk[..num_frames * ch],
                    input_cond,
                    num_frames,
                    ch,
                );
            }
            for f in 0..num_frames {
                let off = f * ch;
                let mix_v_modulated = _mm256_loadu_ps(mixin_blk.as_ptr().add(off));
                let mut zv = _mm256_loadu_ps(z.add(off));
                zv = _mm256_add_ps(zv, mix_v_modulated);
                _mm256_storeu_ps(z.add(off), zv);
            }
        }
        if has_act_pre && let Some(ref mut film) = film.activation_pre_film {
            for f in 0..num_frames {
                let off = f * ch;
                let cond = &input_cond[f..f + 1];
                let z_slice = &mut z_buf[off..off + ch];
                film.process(z_slice, cond);
            }
        }
    }

    // 3. LeakyReLU (in-place on z_buf).
    {
        let z = z_buf.as_mut_ptr();
        let slope_v = _mm256_set1_ps(A2_LEAKY_SLOPE);
        let zero_v = _mm256_setzero_ps();
        for f in 0..num_frames {
            let off = f * ch;
            let zv = _mm256_loadu_ps(z.add(off));
            let mask = _mm256_cmp_ps(zv, zero_v, _CMP_LT_OS);
            let zv_leaky = _mm256_mul_ps(zv, slope_v);
            _mm256_storeu_ps(z.add(off), _mm256_blendv_ps(zv, zv_leaky, mask));
        }
    }

    // 3b. FiLM: activation_post_film (post-activation). Batched over the block.
    if mask & M_ACT_POST != 0
        && let Some(ref mut film) = film.activation_post_film
    {
        // SAFETY: AVX2+FMA / NEON build contract; `film_block_apply` validates
        // slice lengths fail-closed.
        unsafe {
            film_block_apply(
                film,
                &mut z_buf[..num_frames * ch],
                input_cond,
                num_frames,
                ch,
            );
        }
    }

    // 4. Head accumulate — `is_first` is loop-invariant (layer 0 assigns,
    // layers 1-22 accumulate), so split into two straight-line tails instead
    // of testing it per frame.
    if is_first {
        let head = head_accum.as_mut_ptr();
        for f in 0..num_frames {
            let head_off = (head_col + f) * ch;
            let zv = _mm256_loadu_ps(z_buf.as_ptr().add(f * ch));
            _mm256_storeu_ps(head.add(head_off), zv);
        }
    } else {
        let head = head_accum.as_mut_ptr();
        for f in 0..num_frames {
            let head_off = (head_col + f) * ch;
            let zv = _mm256_loadu_ps(z_buf.as_ptr().add(f * ch));
            let hv = _mm256_loadu_ps(head.add(head_off));
            _mm256_storeu_ps(head.add(head_off), _mm256_add_ps(hv, zv));
        }
    }

    // 5. Layer1x1 residual (skipped on last layer) — isolated scratch buffer.
    if !is_last {
        let has_l1x1_post = mask & M_L1X1_POST != 0;
        let lin = layer_in.as_mut_ptr();
        let l1x1_b_v = _mm256_loadu_ps(l1x1_b.as_ptr());
        let l1x1_w_ptr = l1x1_w.as_ptr();
        // Compute the block's l1x1 outputs into a contiguous `[nf][ch]` scratch
        // so an active `layer1x1_post_film` runs as one batched pass instead of
        // per frame (bit-exact with the per-frame loop). Without FiLM we write
        // straight into `layer_in` and the scratch is never allocated.
        let mut l1x1_blk_storage;
        let l1x1_blk: &mut [f32] = if has_l1x1_post {
            l1x1_blk_storage = [0.0f32; MAX_KERNEL_FRAMES * 8];
            &mut l1x1_blk_storage[..]
        } else {
            &mut []
        };
        for f in 0..num_frames {
            let off = f * ch;
            let mut acc = l1x1_b_v;
            for u in 0..ch {
                let zu = *z_buf.get_unchecked(off + u);
                let zu_v = _mm256_set1_ps(zu);
                let w_col = _mm256_loadu_ps(l1x1_w_ptr.add(u * ch));
                acc = _mm256_fmadd_ps(zu_v, w_col, acc);
            }
            if has_l1x1_post {
                _mm256_storeu_ps(l1x1_blk.as_mut_ptr().add(off), acc);
            } else {
                let lv = _mm256_loadu_ps(lin.add(off));
                _mm256_storeu_ps(lin.add(off), _mm256_add_ps(lv, acc));
            }
        }
        if has_l1x1_post && let Some(ref mut film) = film.layer1x1_post_film {
            // SAFETY: AVX2+FMA / NEON build contract; buffer is `[nf][ch]` sized.
            unsafe {
                film_block_apply(
                    film,
                    &mut l1x1_blk[..num_frames * ch],
                    input_cond,
                    num_frames,
                    ch,
                );
            }
            for f in 0..num_frames {
                let off = f * ch;
                let l1x1_v_modulated = _mm256_loadu_ps(l1x1_blk.as_ptr().add(off));
                let lv = _mm256_loadu_ps(lin.add(off));
                _mm256_storeu_ps(lin.add(off), _mm256_add_ps(lv, l1x1_v_modulated));
            }
        }
    }
}

/// Straight-line CH=8 layer forward pass for layers with no active FiLM.
///
/// Bit-exact twin of [`layer_forward_ch8_block`] with `mask == 0` and
/// `use_blending == false` (canonical A2-Full/Lite fixtures): dilated conv →
/// mixin → branchless LeakyReLU → head assign/accumulate → l1x1 residual.
/// Zero `Option` tests and zero per-frame `is_first` tests — `is_first` /
/// `is_last` select straight-line tails once per block.
///
/// # Safety
/// Same contract as [`layer_forward_ch8_block`]: caller-verified buffer
/// capacities and linear ring history with lookback + block frames.
#[expect(
    clippy::too_many_arguments,
    reason = "A2 CH=8 SIMD convolution kernel requiring many shape/stride parameters for optimized audio processing"
)]
#[cfg_attr(target_arch = "x86_64", target_feature(enable = "avx2,fma"))]
#[cfg_attr(target_arch = "aarch64", target_feature(enable = "neon"))]
pub unsafe fn layer_forward_ch8_block_no_film(
    conv: &A2Conv1dCh8,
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
    let ch: usize = 8;

    #[cfg(target_arch = "aarch64")]
    {
        let _ = ch;
        // SAFETY: NEON is baseline on aarch64 and `layer_forward_ch8_fused_neon`
        // validates buffer lengths fail-closed.
        unsafe {
            neon::layer_forward_ch8_fused_neon(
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
    }

    #[cfg(not(target_arch = "aarch64"))]
    {
        debug_assert!(mixin_w.len() >= ch);
        debug_assert!(l1x1_w.len() >= ch * ch);
        debug_assert!(l1x1_b.len() >= ch);
        debug_assert!(layer_in.len() >= num_frames * ch);
        debug_assert!(input_cond.len() >= num_frames);
        debug_assert!(num_frames <= MAX_KERNEL_FRAMES);

        let mut z_buf = [0.0f32; MAX_KERNEL_FRAMES * 8];

        conv1d_ch8_t8_avx2(
            &conv.weights,
            &conv.bias,
            conv.dilation,
            conv.kernel,
            layer_buffer,
            frame_start,
            num_frames,
            &mut z_buf[..num_frames * ch],
        );

        // Mixin + LeakyReLU fused: one pass, branchless activation.
        {
            let z = z_buf.as_mut_ptr();
            let mixin_v = _mm256_loadu_ps(mixin_w.as_ptr());
            let slope_v = _mm256_set1_ps(A2_LEAKY_SLOPE);
            let zero_v = _mm256_setzero_ps();
            for (f, cond_val) in input_cond.iter().take(num_frames).enumerate() {
                let off = f * ch;
                let cond_v = _mm256_set1_ps(*cond_val);
                let mix_v = _mm256_mul_ps(mixin_v, cond_v);
                let mut zv = _mm256_loadu_ps(z.add(off));
                zv = _mm256_add_ps(zv, mix_v);
                let leaky = _mm256_mul_ps(zv, slope_v);
                _mm256_storeu_ps(
                    z.add(off),
                    _mm256_blendv_ps(zv, leaky, _mm256_cmp_ps(zv, zero_v, _CMP_LT_OS)),
                );
            }
        }

        // Head accumulate — loop-invariant split, no per-frame branch.
        if is_first {
            let head = head_accum.as_mut_ptr();
            for f in 0..num_frames {
                _mm256_storeu_ps(
                    head.add((head_col + f) * ch),
                    _mm256_loadu_ps(z_buf.as_ptr().add(f * ch)),
                );
            }
        } else {
            let head = head_accum.as_mut_ptr();
            for f in 0..num_frames {
                let head_off = (head_col + f) * ch;
                let zv = _mm256_loadu_ps(z_buf.as_ptr().add(f * ch));
                let hv = _mm256_loadu_ps(head.add(head_off));
                _mm256_storeu_ps(head.add(head_off), _mm256_add_ps(hv, zv));
            }
        }

        if !is_last {
            let lin = layer_in.as_mut_ptr();
            let l1x1_b_v = _mm256_loadu_ps(l1x1_b.as_ptr());
            let l1x1_w_ptr = l1x1_w.as_ptr();
            for f in 0..num_frames {
                let off = f * ch;
                let mut acc = l1x1_b_v;
                for u in 0..ch {
                    let zu_v = _mm256_set1_ps(*z_buf.get_unchecked(off + u));
                    acc = _mm256_fmadd_ps(zu_v, _mm256_loadu_ps(l1x1_w_ptr.add(u * ch)), acc);
                }
                let lv = _mm256_loadu_ps(lin.add(off));
                _mm256_storeu_ps(lin.add(off), _mm256_add_ps(lv, acc));
            }
        }
    }
}

/// Shared straight-line post-conv tail for the SimdMath CH=8 path.
///
/// Operates on an already-computed `z_conv` (conv outputs, `num_frames * 8`)
/// with no FiLM anywhere: fused mixin + branchless LeakyReLU, split head
/// tails, direct l1x1 accumulation. Bit-exact with the `mask == 0` path of
/// [`layer_forward_ch8_block`]; factored out so both the AVX2 and SimdMath
/// entry points share one verified tail.
///
/// # Safety
/// `z_conv` must hold `num_frames * 8` conv outputs; remaining buffers follow
/// the `no_film` tail contract (same capacities as the caller-verified inputs).
#[cfg_attr(target_arch = "x86_64", target_feature(enable = "avx2,fma"))]
#[cfg_attr(target_arch = "aarch64", target_feature(enable = "neon"))]
unsafe fn layer_forward_ch8_postconv_no_film(
    z_conv: &[f32],
    mixin_w: &[f32],
    l1x1_w: &[f32],
    l1x1_b: &[f32],
    num_frames: usize,
    input_cond: &[f32],
    head_accum: &mut [f32],
    head_col: usize,
    layer_in: &mut [f32],
    is_first: bool,
    is_last: bool,
) {
    const CH: usize = 8;
    debug_assert!(z_conv.len() >= num_frames * CH);
    debug_assert!(mixin_w.len() >= CH);
    debug_assert!(l1x1_w.len() >= CH * CH);
    debug_assert!(l1x1_b.len() >= CH);
    debug_assert!(layer_in.len() >= num_frames * CH);
    debug_assert!(input_cond.len() >= num_frames);
    debug_assert!(num_frames <= MAX_KERNEL_FRAMES);

    let mut z_buf = [0.0f32; MAX_KERNEL_FRAMES * 8];
    z_buf[..num_frames * CH].copy_from_slice(&z_conv[..num_frames * CH]);

    {
        let z = z_buf.as_mut_ptr();
        let mixin_v = _mm256_loadu_ps(mixin_w.as_ptr());
        let slope_v = _mm256_set1_ps(A2_LEAKY_SLOPE);
        let zero_v = _mm256_setzero_ps();
        for (f, cond_val) in input_cond.iter().take(num_frames).enumerate() {
            let off = f * CH;
            let zv = _mm256_add_ps(
                _mm256_loadu_ps(z.add(off)),
                _mm256_mul_ps(mixin_v, _mm256_set1_ps(*cond_val)),
            );
            let leaky = _mm256_mul_ps(zv, slope_v);
            _mm256_storeu_ps(
                z.add(off),
                _mm256_blendv_ps(zv, leaky, _mm256_cmp_ps(zv, zero_v, _CMP_LT_OS)),
            );
        }
    }

    if is_first {
        let head = head_accum.as_mut_ptr();
        for f in 0..num_frames {
            _mm256_storeu_ps(
                head.add((head_col + f) * CH),
                _mm256_loadu_ps(z_buf.as_ptr().add(f * CH)),
            );
        }
    } else {
        let head = head_accum.as_mut_ptr();
        for f in 0..num_frames {
            let head_off = (head_col + f) * CH;
            let zv = _mm256_loadu_ps(z_buf.as_ptr().add(f * CH));
            _mm256_storeu_ps(
                head.add(head_off),
                _mm256_add_ps(_mm256_loadu_ps(head.add(head_off)), zv),
            );
        }
    }

    if !is_last {
        let lin = layer_in.as_mut_ptr();
        let l1x1_b_v = _mm256_loadu_ps(l1x1_b.as_ptr());
        let l1x1_w_ptr = l1x1_w.as_ptr();
        for f in 0..num_frames {
            let off = f * CH;
            let mut acc = l1x1_b_v;
            for u in 0..CH {
                let zu_v = _mm256_set1_ps(*z_buf.get_unchecked(off + u));
                acc = _mm256_fmadd_ps(zu_v, _mm256_loadu_ps(l1x1_w_ptr.add(u * CH)), acc);
            }
            let lv = _mm256_loadu_ps(lin.add(off));
            _mm256_storeu_ps(lin.add(off), _mm256_add_ps(lv, acc));
        }
    }
}

/// SimdMath-dispatched full layer forward pass for CH=8.
///
/// Same semantics as `layer_forward_ch8_block` but uses `M::dot_product_8x_f32`
/// for the convolution step via monomorphized SimdMath dispatch, enabling ISA-optimal
/// kernel selection at compile time. Post-conv operations (mixin, LeakyReLU, head,
/// l1x1) remain on raw `__m256` intrinsics.
///
/// Only used for the AVX-512 ISA path in `layer_forward_dispatch`; the AVX2
/// production path uses [`layer_forward_ch8_block`]. FiLM presence is hoisted
/// identically (single fast path when `mask == 0`).
///
/// # Safety
/// Buffers must be sized appropriately. Caller ensures linear ring history
/// includes lookback + block frames.
#[expect(
    clippy::too_many_arguments,
    reason = "A2 CH=8 SIMD convolution kernel requiring many shape/stride parameters for optimized audio processing"
)]
#[inline(always)]
pub unsafe fn layer_forward_ch8_block_simdmath<M: SimdMath>(
    conv: &A2Conv1dCh8,
    mixin_w: &[f32],
    l1x1_w: &[f32],
    l1x1_b: &[f32],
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
    let ch: usize = 8;
    debug_assert!(mixin_w.len() >= ch);
    debug_assert!(l1x1_w.len() >= ch * ch);
    debug_assert!(l1x1_b.len() >= ch);
    debug_assert!(layer_in.len() >= num_frames * ch);
    debug_assert!(input_cond.len() >= num_frames);
    debug_assert!(num_frames <= MAX_KERNEL_FRAMES);

    let mut z_buf = [0.0f32; MAX_KERNEL_FRAMES * 8];
    let ch_pad = 8usize;
    let stride = ch_pad * ch_pad;
    let d = conv.dilation as isize;
    let k_i = conv.kernel as isize;
    let buf = layer_buffer.as_ptr();
    let w_ptr = conv.weights.as_ptr();

    let bias = &conv.bias;

    for f in 0..num_frames {
        let frame_idx = (frame_start + f) as isize;
        let mut acc = [
            bias[0], bias[1], bias[2], bias[3], bias[4], bias[5], bias[6], bias[7],
        ];

        for k in 0..conv.kernel {
            let taps_back = k_i - 1 - k as isize;
            // Defensive clamp: mirrors the pattern from crate::models::wavenet::conv1d (F-01/R-2).
            let tap_base = (frame_idx - d * taps_back).max(0);
            let hb = buf.offset(tap_base * ch as isize);
            let in_slice = core::slice::from_raw_parts(hb, ch);

            let w_slice: &[[f32; 8]] = {
                let ptr = w_ptr.add(k * stride) as *const [f32; 8];
                core::slice::from_raw_parts(ptr, ch)
            };

            let t = M::dot_product_8x_f32(w_slice, in_slice);
            for c in 0..8 {
                acc[c] += t[c];
            }
        }

        let off = f * ch;
        z_buf[off..off + ch].copy_from_slice(&acc);
    }

    // Hoisted fast path: no FiLM in this layer — reuse the straight-line
    // no-Film tail for mixin/activation/head/l1x1. The conv step above used
    // `M::dot_product_8x_f32`; here only the post-conv tail is shared, which
    // is bit-exact (mask == 0 ⇒ no FiLM arithmetic, `use_blending` moot).
    if film.active_mask() == 0 {
        // SAFETY: `z_buf[..num_frames*ch]` holds the conv outputs computed
        // above; remaining slices satisfy the `no_film` tail contract
        // (same capacities as the caller-verified inputs).
        unsafe {
            layer_forward_ch8_postconv_no_film(
                &z_buf[..num_frames * ch],
                mixin_w,
                l1x1_w,
                l1x1_b,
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

    // 1b. FiLM: conv_post_film (post-conv, pre-mixin). Batched over the block;
    // `film_block_apply` is the same primitive `layer_forward_ch8_block` uses,
    // so AVX-512 and AVX2 stay bit-identical.
    if film.active_mask() & (1 << 0) != 0
        && let Some(ref mut film) = film.conv_post_film
    {
        // SAFETY: AVX2 / NEON build contract; `film_block_apply` validates
        // slice lengths fail-closed.
        unsafe {
            film_block_apply(
                film,
                &mut z_buf[..num_frames * ch],
                input_cond,
                num_frames,
                ch,
            );
        }
    }

    // 2. Post-conv: mixin (isolated scratch buffer).
    let has_mixin_pre = film.active_mask() & (1 << 1) != 0;
    let has_mixin_post = film.active_mask() & (1 << 2) != 0;
    let has_act_pre = film.active_mask() & (1 << 3) != 0;
    {
        // Contiguous `[nf][ch]` mixin scratch, allocated only when the
        // post-mixin FiLM is active (see `layer_forward_ch8_block`).
        let mut mixin_blk_storage;
        let mixin_blk: &mut [f32] = if has_mixin_post {
            mixin_blk_storage = [0.0f32; MAX_KERNEL_FRAMES * 8];
            &mut mixin_blk_storage[..]
        } else {
            &mut []
        };
        let z = z_buf.as_mut_ptr();
        let mixin_v = _mm256_loadu_ps(mixin_w.as_ptr());
        for (f, cond_val) in input_cond.iter().take(num_frames).enumerate() {
            let off = f * ch;
            // 2a. Apply input_mixin_pre_film to condition (self-modulation,
            // C++ model.cpp:188-197). For cond_size == 1: cond = scale * cond + shift.
            let mut cond_mod = *cond_val;
            if has_mixin_pre && let Some(ref mut film) = film.input_mixin_pre_film {
                let orig = cond_mod;
                // SAFETY: `from_mut`/`from_ref` on stack-local `f32` values create valid
                // 1-element slices (cond_size == 1 here); `film.process` reads/writes only
                // this one element.
                unsafe {
                    film.process(
                        core::slice::from_mut(&mut cond_mod),
                        core::slice::from_ref(&orig),
                    );
                }
            }
            let cond_v = _mm256_set1_ps(cond_mod);
            let mix_v = _mm256_mul_ps(mixin_v, cond_v);
            if has_mixin_post {
                _mm256_storeu_ps(mixin_blk.as_mut_ptr().add(off), mix_v);
            } else {
                let mut zv = _mm256_loadu_ps(z.add(off));
                zv = _mm256_add_ps(zv, mix_v);
                _mm256_storeu_ps(z.add(off), zv);
            }
        }
        if has_mixin_post && let Some(ref mut film) = film.input_mixin_post_film {
            // SAFETY: AVX2 / NEON build contract; buffer is `[nf][ch]` sized.
            unsafe {
                film_block_apply(
                    film,
                    &mut mixin_blk[..num_frames * ch],
                    input_cond,
                    num_frames,
                    ch,
                );
            }
            for f in 0..num_frames {
                let off = f * ch;
                let mix_v_modulated = _mm256_loadu_ps(mixin_blk.as_ptr().add(off));
                let mut zv = _mm256_loadu_ps(z.add(off));
                zv = _mm256_add_ps(zv, mix_v_modulated);
                _mm256_storeu_ps(z.add(off), zv);
            }
        }
        if has_act_pre && let Some(ref mut film) = film.activation_pre_film {
            for f in 0..num_frames {
                let off = f * ch;
                let cond = &input_cond[f..f + 1];
                let z_slice = &mut z_buf[off..off + ch];
                film.process(z_slice, cond);
            }
        }
    }

    // 3. LeakyReLU (in-place on z_buf).
    {
        let z = z_buf.as_mut_ptr();
        let slope_v = _mm256_set1_ps(A2_LEAKY_SLOPE);
        let zero_v = _mm256_setzero_ps();
        for f in 0..num_frames {
            let off = f * ch;
            let zv = _mm256_loadu_ps(z.add(off));
            let mask = _mm256_cmp_ps(zv, zero_v, _CMP_LT_OS);
            let zv_leaky = _mm256_mul_ps(zv, slope_v);
            _mm256_storeu_ps(z.add(off), _mm256_blendv_ps(zv, zv_leaky, mask));
        }
    }

    // 3b. FiLM: activation_post_film (post-activation). Batched over the block.
    if film.active_mask() & (1 << 4) != 0
        && let Some(ref mut film) = film.activation_post_film
    {
        // SAFETY: AVX2 / NEON build contract; `film_block_apply` validates lengths.
        unsafe {
            film_block_apply(
                film,
                &mut z_buf[..num_frames * ch],
                input_cond,
                num_frames,
                ch,
            );
        }
    }

    // 4. Head accumulate — loop-invariant split, no per-frame branch.
    if is_first {
        let head = head_accum.as_mut_ptr();
        for f in 0..num_frames {
            let head_off = (head_col + f) * ch;
            _mm256_storeu_ps(
                head.add(head_off),
                _mm256_loadu_ps(z_buf.as_ptr().add(f * ch)),
            );
        }
    } else {
        let head = head_accum.as_mut_ptr();
        for f in 0..num_frames {
            let head_off = (head_col + f) * ch;
            let zv = _mm256_loadu_ps(z_buf.as_ptr().add(f * ch));
            let hv = _mm256_loadu_ps(head.add(head_off));
            _mm256_storeu_ps(head.add(head_off), _mm256_add_ps(hv, zv));
        }
    }

    // 5. Layer1x1 residual (skipped on last layer) — isolated scratch buffer.
    if !is_last {
        let has_l1x1_post = film.active_mask() & (1 << 5) != 0;
        let lin = layer_in.as_mut_ptr();
        let l1x1_b_v = _mm256_loadu_ps(l1x1_b.as_ptr());
        let l1x1_w_ptr = l1x1_w.as_ptr();
        // Contiguous `[nf][ch]` l1x1 scratch, allocated only when active.
        let mut l1x1_blk_storage;
        let l1x1_blk: &mut [f32] = if has_l1x1_post {
            l1x1_blk_storage = [0.0f32; MAX_KERNEL_FRAMES * 8];
            &mut l1x1_blk_storage[..]
        } else {
            &mut []
        };
        for f in 0..num_frames {
            let off = f * ch;
            let mut acc = l1x1_b_v;
            for u in 0..ch {
                let zu = *z_buf.get_unchecked(off + u);
                let zu_v = _mm256_set1_ps(zu);
                let w_col = _mm256_loadu_ps(l1x1_w_ptr.add(u * ch));
                acc = _mm256_fmadd_ps(zu_v, w_col, acc);
            }
            if has_l1x1_post {
                _mm256_storeu_ps(l1x1_blk.as_mut_ptr().add(off), acc);
            } else {
                let lv = _mm256_loadu_ps(lin.add(off));
                _mm256_storeu_ps(lin.add(off), _mm256_add_ps(lv, acc));
            }
        }
        if has_l1x1_post && let Some(ref mut film) = film.layer1x1_post_film {
            // SAFETY: AVX2 / NEON build contract; buffer is `[nf][ch]` sized.
            unsafe {
                film_block_apply(
                    film,
                    &mut l1x1_blk[..num_frames * ch],
                    input_cond,
                    num_frames,
                    ch,
                );
            }
            for f in 0..num_frames {
                let off = f * ch;
                let l1x1_v_modulated = _mm256_loadu_ps(l1x1_blk.as_ptr().add(off));
                let lv = _mm256_loadu_ps(lin.add(off));
                _mm256_storeu_ps(lin.add(off), _mm256_add_ps(lv, l1x1_v_modulated));
            }
        }
    }
}

/// NEON kernel for the CH=8 tiled conv (aarch64).
#[cfg(target_arch = "aarch64")]
mod neon {
    use std::arch::aarch64::{float32x4_t, vfmaq_laneq_f32, vld1q_f32, vst1q_f32};

    /// One 8-frame tile of [`conv1d_ch8_t8_avx2`](super::conv1d_ch8_t8_avx2).
    ///
    /// Keeps the AVX2 kernel's 16 independent accumulator chains (8 frames x
    /// 2 output halves), which the FMA pipes need to stay busy, but loads
    /// the history as vectors (each frame's input channels 0-3, then 4-7)
    /// and applies it with lane FMAs, instead of 64 scalar loads per tap.
    /// 16 accumulators + 8 history + 2 weight registers: no spills. The
    /// accumulation order (taps, then input channels) matches the AVX2
    /// kernel, so results are bit-identical.
    ///
    /// # Safety
    /// As for `conv1d_ch8_t8_avx2` for the tile starting at `frame0`:
    /// `weights` holds `kernel * 64` values, `bias` 8, the history for
    /// every tap of frames `frame0..frame0 + 8` is readable from `buf`, and
    /// `out` has room for 64 values.
    #[target_feature(enable = "neon")]
    pub(super) unsafe fn ch8_tile(
        weights: *const f32,
        bias: *const f32,
        buf: *const f32,
        frame0: isize,
        dilation: isize,
        kernel: usize,
        out: *mut f32,
    ) {
        let b = [vld1q_f32(bias), vld1q_f32(bias.add(4))];
        let mut acc: [[float32x4_t; 2]; 8] = [b; 8];
        let k_i = kernel as isize;
        for k in 0..kernel {
            let taps_back = k_i - 1 - k as isize;
            // Defensive clamp, as in the AVX2 kernel.
            let tap0 = (frame0 - dilation * taps_back).max(0);
            let hb = buf.offset(tap0 * 8);
            let wk = weights.add(k * 64);
            // Input channel `cp` is lane `lane` of `h[frame]`.
            macro_rules! input_channel {
                ($h:ident, $cp:literal, $lane:literal) => {{
                    let w0 = vld1q_f32(wk.add($cp * 8));
                    let w1 = vld1q_f32(wk.add($cp * 8 + 4));
                    for j in 0..8 {
                        acc[j][0] = vfmaq_laneq_f32::<$lane>(acc[j][0], w0, $h[j]);
                        acc[j][1] = vfmaq_laneq_f32::<$lane>(acc[j][1], w1, $h[j]);
                    }
                }};
            }
            let low: [float32x4_t; 8] = core::array::from_fn(|j| vld1q_f32(hb.add(j * 8)));
            input_channel!(low, 0, 0);
            input_channel!(low, 1, 1);
            input_channel!(low, 2, 2);
            input_channel!(low, 3, 3);
            let high: [float32x4_t; 8] = core::array::from_fn(|j| vld1q_f32(hb.add(j * 8 + 4)));
            input_channel!(high, 4, 0);
            input_channel!(high, 5, 1);
            input_channel!(high, 6, 2);
            input_channel!(high, 7, 3);
        }
        for (j, a) in acc.iter().enumerate() {
            vst1q_f32(out.add(j * 8), a[0]);
            vst1q_f32(out.add(j * 8 + 4), a[1]);
        }
    }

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
    unsafe fn l1x1_tile3_ch8_neon(
        z: [[float32x4_t; 2]; 3],
        l1x1_w: *const f32,
        lb0: float32x4_t,
        lb1: float32x4_t,
        lin: *mut f32,
    ) {
        use core::arch::aarch64::vaddq_f32;
        let mut out: [[float32x4_t; 2]; 3] = [[lb0, lb1]; 3];
        macro_rules! step_half {
            ($half:literal, $u_base:literal, $lane:literal) => {{
                let w0 = vld1q_f32(l1x1_w.add(($u_base + $lane) * 8));
                let w1 = vld1q_f32(l1x1_w.add(($u_base + $lane) * 8 + 4));
                for j in 0..3 {
                    out[j][0] = vfmaq_laneq_f32::<$lane>(out[j][0], w0, z[j][$half]);
                    out[j][1] = vfmaq_laneq_f32::<$lane>(out[j][1], w1, z[j][$half]);
                }
            }};
        }
        step_half!(0, 0, 0);
        step_half!(0, 0, 1);
        step_half!(0, 0, 2);
        step_half!(0, 0, 3);
        step_half!(1, 4, 0);
        step_half!(1, 4, 1);
        step_half!(1, 4, 2);
        step_half!(1, 4, 3);

        for (j, o) in out.iter().enumerate() {
            let p = lin.add(j * 8);
            vst1q_f32(p, vaddq_f32(vld1q_f32(p), o[0]));
            vst1q_f32(p.add(4), vaddq_f32(vld1q_f32(p.add(4)), o[1]));
        }
    }

    #[inline]
    #[target_feature(enable = "neon")]
    unsafe fn l1x1_tile4_ch8_neon(
        z: [[float32x4_t; 2]; 4],
        l1x1_w: *const f32,
        lb0: float32x4_t,
        lb1: float32x4_t,
        lin: *mut f32,
    ) {
        use core::arch::aarch64::vaddq_f32;
        let mut out: [[float32x4_t; 2]; 4] = [[lb0, lb1]; 4];
        macro_rules! step_half {
            ($half:literal, $u_base:literal, $lane:literal) => {{
                let w0 = vld1q_f32(l1x1_w.add(($u_base + $lane) * 8));
                let w1 = vld1q_f32(l1x1_w.add(($u_base + $lane) * 8 + 4));
                for j in 0..4 {
                    out[j][0] = vfmaq_laneq_f32::<$lane>(out[j][0], w0, z[j][$half]);
                    out[j][1] = vfmaq_laneq_f32::<$lane>(out[j][1], w1, z[j][$half]);
                }
            }};
        }
        step_half!(0, 0, 0);
        step_half!(0, 0, 1);
        step_half!(0, 0, 2);
        step_half!(0, 0, 3);
        step_half!(1, 4, 0);
        step_half!(1, 4, 1);
        step_half!(1, 4, 2);
        step_half!(1, 4, 3);

        for (j, o) in out.iter().enumerate() {
            let p = lin.add(j * 8);
            vst1q_f32(p, vaddq_f32(vld1q_f32(p), o[0]));
            vst1q_f32(p.add(4), vaddq_f32(vld1q_f32(p.add(4)), o[1]));
        }
    }

    /// Fused AArch64 NEON CH=8 layer forward pass:
    /// dilated conv → mixin → optional `activation_pre_film` (precomputed or
    /// live `cond_size == 1`) → LeakyReLU(0.01) → head accumulate → L1x1 residual,
    /// completely in registers with zero intermediate `z_buf` memory traffic.
    #[inline]
    #[target_feature(enable = "neon")]
    pub(super) unsafe fn layer_forward_ch8_fused_neon(
        conv: &super::A2Conv1dCh8,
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
                ActPreFilmNeon::None => layer_forward_ch8_fused_neon_impl::<FILM_NONE>(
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
                    layer_forward_ch8_fused_neon_impl::<FILM_PRECOMPUTED>(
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
                    layer_forward_ch8_fused_neon_impl::<FILM_LIVE_COND1>(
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
    unsafe fn layer_forward_ch8_fused_neon_impl<const FILM_MODE: u8>(
        conv: &super::A2Conv1dCh8,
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
        use crate::models::a2::params::A2_LEAKY_SLOPE;
        use core::arch::aarch64::{
            vaddq_f32, vdupq_n_f32, vfmaq_f32, vmaxq_f32, vmulq_f32, vmulq_laneq_f32,
        };

        const CH: usize = 8;
        if num_frames == 0 {
            return;
        }
        let kernel = conv.kernel;
        let dilation = conv.dilation;
        let dilation_i = dilation as isize;
        let k_i = kernel as isize;
        if conv.weights.len() < kernel * 64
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
        let l1x1_w_ptr = l1x1_w.as_ptr();

        let lookback_opt = kernel
            .checked_sub(1)
            .and_then(|km1| km1.checked_mul(dilation));
        let unclamped = matches!(lookback_opt, Some(lb) if frame_start >= lb);
        let lookback = lookback_opt.unwrap_or(0);

        // SAFETY: all slice lengths are validated above; `unclamped` guarantees
        // `frame_start >= (kernel - 1) * dilation`, and the clamped path defensively
        // clamps `tap >= 0`, keeping every load/store strictly in bounds.
        unsafe {
            let bias_pair = [
                vld1q_f32(conv.bias.as_ptr()),
                vld1q_f32(conv.bias.as_ptr().add(4)),
            ];
            let mw0 = vld1q_f32(mixin_w.as_ptr());
            let mw1 = vld1q_f32(mixin_w.as_ptr().add(4));
            let slope_v = vdupq_n_f32(A2_LEAKY_SLOPE);
            let lb0 = vld1q_f32(l1x1_b.as_ptr());
            let lb1 = vld1q_f32(l1x1_b.as_ptr().add(4));

            let (sc_ptr, sh_ptr, wsc_ptr, wsh_ptr, has_shift) = if FILM_MODE == FILM_PRECOMPUTED {
                match act_pre_film {
                    ActPreFilmNeon::Precomputed { scale, shift } => (
                        scale.as_ptr(),
                        shift.as_ptr(),
                        core::ptr::null::<f32>(),
                        core::ptr::null::<f32>(),
                        true,
                    ),
                    _ => return,
                }
            } else if FILM_MODE == FILM_LIVE_COND1 {
                match act_pre_film {
                    ActPreFilmNeon::LiveCond1 {
                        weights,
                        bias,
                        has_shift,
                    } => (
                        bias.as_ptr(),
                        if has_shift {
                            bias.as_ptr().add(CH)
                        } else {
                            core::ptr::null()
                        },
                        weights.as_ptr(),
                        if has_shift {
                            weights.as_ptr().add(CH)
                        } else {
                            core::ptr::null()
                        },
                        has_shift,
                    ),
                    _ => return,
                }
            } else {
                (
                    core::ptr::null(),
                    core::ptr::null(),
                    core::ptr::null(),
                    core::ptr::null(),
                    false,
                )
            };

            let mut f = 0usize;

            // T=6 main loop: 12 acc + 12 history + 2 weight = 26 Q-regs (zero spills
            // even when LLVM pairs low+high loads into `ldp`), with unclamped pointer
            // stepping and by-value L1x1 halves.
            while f + 6 <= num_frames {
                let mut acc: [[float32x4_t; 2]; 6] = [bias_pair; 6];

                if unclamped {
                    let mut hb = buf.add((frame_start + f - lookback) * CH);
                    let mut wk = w_ptr;
                    let step_h = dilation * CH;
                    for _ in 0..kernel {
                        macro_rules! input_channel6 {
                            ($h:ident, $cp:literal, $lane:literal) => {{
                                let w0 = vld1q_f32(wk.add($cp * 8));
                                let w1 = vld1q_f32(wk.add($cp * 8 + 4));
                                for j in 0..6 {
                                    acc[j][0] = vfmaq_laneq_f32::<$lane>(acc[j][0], w0, $h[j]);
                                    acc[j][1] = vfmaq_laneq_f32::<$lane>(acc[j][1], w1, $h[j]);
                                }
                            }};
                        }
                        let low: [float32x4_t; 6] =
                            core::array::from_fn(|j| vld1q_f32(hb.add(j * 8)));
                        input_channel6!(low, 0, 0);
                        input_channel6!(low, 1, 1);
                        input_channel6!(low, 2, 2);
                        input_channel6!(low, 3, 3);
                        let high: [float32x4_t; 6] =
                            core::array::from_fn(|j| vld1q_f32(hb.add(j * 8 + 4)));
                        input_channel6!(high, 4, 0);
                        input_channel6!(high, 5, 1);
                        input_channel6!(high, 6, 2);
                        input_channel6!(high, 7, 3);
                        hb = hb.add(step_h);
                        wk = wk.add(64);
                    }
                } else {
                    let frame0 = (frame_start + f) as isize;
                    for k in 0..kernel {
                        let taps_back = k_i - 1 - k as isize;
                        let tap0 = (frame0 - dilation_i * taps_back).max(0);
                        let hb = buf.offset(tap0 * 8);
                        let wk = w_ptr.add(k * 64);
                        macro_rules! input_channel6c {
                            ($h:ident, $cp:literal, $lane:literal) => {{
                                let w0 = vld1q_f32(wk.add($cp * 8));
                                let w1 = vld1q_f32(wk.add($cp * 8 + 4));
                                for j in 0..6 {
                                    acc[j][0] = vfmaq_laneq_f32::<$lane>(acc[j][0], w0, $h[j]);
                                    acc[j][1] = vfmaq_laneq_f32::<$lane>(acc[j][1], w1, $h[j]);
                                }
                            }};
                        }
                        let low: [float32x4_t; 6] =
                            core::array::from_fn(|j| vld1q_f32(hb.add(j * 8)));
                        input_channel6c!(low, 0, 0);
                        input_channel6c!(low, 1, 1);
                        input_channel6c!(low, 2, 2);
                        input_channel6c!(low, 3, 3);
                        let high: [float32x4_t; 6] =
                            core::array::from_fn(|j| vld1q_f32(hb.add(j * 8 + 4)));
                        input_channel6c!(high, 4, 0);
                        input_channel6c!(high, 5, 1);
                        input_channel6c!(high, 6, 2);
                        input_channel6c!(high, 7, 3);
                    }
                }

                // Mixin (cond_size == 1): separate mul + add to stay bit-identical with
                // `layer_forward_ch8_block`'s isolated mixin path.
                let c0 = vld1q_f32(cond_ptr.add(f));
                let c4 = vdupq_n_f32(*cond_ptr.add(f + 4));
                let c5 = vdupq_n_f32(*cond_ptr.add(f + 5));
                macro_rules! mixin_lane6 {
                    ($j:literal, $lane:literal) => {{
                        acc[$j][0] = vaddq_f32(acc[$j][0], vmulq_laneq_f32::<$lane>(mw0, c0));
                        acc[$j][1] = vaddq_f32(acc[$j][1], vmulq_laneq_f32::<$lane>(mw1, c0));
                    }};
                }
                mixin_lane6!(0, 0);
                mixin_lane6!(1, 1);
                mixin_lane6!(2, 2);
                mixin_lane6!(3, 3);
                acc[4][0] = vaddq_f32(acc[4][0], vmulq_f32(mw0, c4));
                acc[4][1] = vaddq_f32(acc[4][1], vmulq_f32(mw1, c4));
                acc[5][0] = vaddq_f32(acc[5][0], vmulq_f32(mw0, c5));
                acc[5][1] = vaddq_f32(acc[5][1], vmulq_f32(mw1, c5));

                // Optional activation_pre_film + LeakyReLU(0.01).
                if FILM_MODE == FILM_PRECOMPUTED {
                    let sc0 = vld1q_f32(sc_ptr);
                    let sc1 = vld1q_f32(sc_ptr.add(4));
                    let sh0 = vld1q_f32(sh_ptr);
                    let sh1 = vld1q_f32(sh_ptr.add(4));
                    for a in &mut acc {
                        a[0] = vfmaq_f32(sh0, a[0], sc0);
                        a[1] = vfmaq_f32(sh1, a[1], sc1);
                    }
                } else if FILM_MODE == FILM_LIVE_COND1 {
                    let zero_v = vdupq_n_f32(0.0);
                    let bsc0 = vld1q_f32(sc_ptr);
                    let bsc1 = vld1q_f32(sc_ptr.add(4));
                    let wsc0 = vld1q_f32(wsc_ptr);
                    let wsc1 = vld1q_f32(wsc_ptr.add(4));
                    let (bsh0, bsh1, wsh0, wsh1) = if has_shift {
                        (
                            vld1q_f32(sh_ptr),
                            vld1q_f32(sh_ptr.add(4)),
                            vld1q_f32(wsh_ptr),
                            vld1q_f32(wsh_ptr.add(4)),
                        )
                    } else {
                        (zero_v, zero_v, zero_v, zero_v)
                    };
                    macro_rules! live_film_lane6 {
                        ($j:literal, $lane:literal) => {{
                            let s0 = vaddq_f32(
                                bsc0,
                                vaddq_f32(zero_v, vmulq_laneq_f32::<$lane>(wsc0, c0)),
                            );
                            let s1 = vaddq_f32(
                                bsc1,
                                vaddq_f32(zero_v, vmulq_laneq_f32::<$lane>(wsc1, c0)),
                            );
                            let t0 = vaddq_f32(
                                bsh0,
                                vaddq_f32(zero_v, vmulq_laneq_f32::<$lane>(wsh0, c0)),
                            );
                            let t1 = vaddq_f32(
                                bsh1,
                                vaddq_f32(zero_v, vmulq_laneq_f32::<$lane>(wsh1, c0)),
                            );
                            acc[$j][0] = vfmaq_f32(t0, acc[$j][0], s0);
                            acc[$j][1] = vfmaq_f32(t1, acc[$j][1], s1);
                        }};
                    }
                    live_film_lane6!(0, 0);
                    live_film_lane6!(1, 1);
                    live_film_lane6!(2, 2);
                    live_film_lane6!(3, 3);
                    for (j, cv) in [(4usize, c4), (5usize, c5)] {
                        let s0 = vaddq_f32(bsc0, vaddq_f32(zero_v, vmulq_f32(wsc0, cv)));
                        let s1 = vaddq_f32(bsc1, vaddq_f32(zero_v, vmulq_f32(wsc1, cv)));
                        let t0 = vaddq_f32(bsh0, vaddq_f32(zero_v, vmulq_f32(wsh0, cv)));
                        let t1 = vaddq_f32(bsh1, vaddq_f32(zero_v, vmulq_f32(wsh1, cv)));
                        acc[j][0] = vfmaq_f32(t0, acc[j][0], s0);
                        acc[j][1] = vfmaq_f32(t1, acc[j][1], s1);
                    }
                }

                for a in &mut acc {
                    a[0] = vmaxq_f32(a[0], vmulq_f32(a[0], slope_v));
                    a[1] = vmaxq_f32(a[1], vmulq_f32(a[1], slope_v));
                }

                // Head accumulate.
                if is_first {
                    for (j, a) in acc.iter().enumerate() {
                        let hp = head_ptr.add((head_col + f + j) * CH);
                        vst1q_f32(hp, a[0]);
                        vst1q_f32(hp.add(4), a[1]);
                    }
                } else {
                    for (j, a) in acc.iter().enumerate() {
                        let hp = head_ptr.add((head_col + f + j) * CH);
                        vst1q_f32(hp, vaddq_f32(vld1q_f32(hp), a[0]));
                        vst1q_f32(hp.add(4), vaddq_f32(vld1q_f32(hp.add(4)), a[1]));
                    }
                }

                // L1x1 residual: two register-resident T=3 halves passed by value.
                if !is_last {
                    let lo_half = [acc[0], acc[1], acc[2]];
                    let hi_half = [acc[3], acc[4], acc[5]];
                    l1x1_tile3_ch8_neon(lo_half, l1x1_w_ptr, lb0, lb1, lin_ptr.add(f * CH));
                    l1x1_tile3_ch8_neon(hi_half, l1x1_w_ptr, lb0, lb1, lin_ptr.add((f + 3) * CH));
                }

                f += 6;
            }

            // T=4 remainder (handles 64 % 6 == 4 with zero scalar tail for 64/128-frame blocks).
            if f + 4 <= num_frames {
                let mut acc: [[float32x4_t; 2]; 4] = [bias_pair; 4];

                if unclamped {
                    let mut hb = buf.add((frame_start + f - lookback) * CH);
                    let mut wk = w_ptr;
                    let step_h = dilation * CH;
                    for _ in 0..kernel {
                        macro_rules! input_channel4 {
                            ($h:ident, $cp:literal, $lane:literal) => {{
                                let w0 = vld1q_f32(wk.add($cp * 8));
                                let w1 = vld1q_f32(wk.add($cp * 8 + 4));
                                for j in 0..4 {
                                    acc[j][0] = vfmaq_laneq_f32::<$lane>(acc[j][0], w0, $h[j]);
                                    acc[j][1] = vfmaq_laneq_f32::<$lane>(acc[j][1], w1, $h[j]);
                                }
                            }};
                        }
                        let low: [float32x4_t; 4] =
                            core::array::from_fn(|j| vld1q_f32(hb.add(j * 8)));
                        input_channel4!(low, 0, 0);
                        input_channel4!(low, 1, 1);
                        input_channel4!(low, 2, 2);
                        input_channel4!(low, 3, 3);
                        let high: [float32x4_t; 4] =
                            core::array::from_fn(|j| vld1q_f32(hb.add(j * 8 + 4)));
                        input_channel4!(high, 4, 0);
                        input_channel4!(high, 5, 1);
                        input_channel4!(high, 6, 2);
                        input_channel4!(high, 7, 3);
                        hb = hb.add(step_h);
                        wk = wk.add(64);
                    }
                } else {
                    let frame0 = (frame_start + f) as isize;
                    for k in 0..kernel {
                        let taps_back = k_i - 1 - k as isize;
                        let tap0 = (frame0 - dilation_i * taps_back).max(0);
                        let hb = buf.offset(tap0 * 8);
                        let wk = w_ptr.add(k * 64);
                        macro_rules! input_channel4c {
                            ($h:ident, $cp:literal, $lane:literal) => {{
                                let w0 = vld1q_f32(wk.add($cp * 8));
                                let w1 = vld1q_f32(wk.add($cp * 8 + 4));
                                for j in 0..4 {
                                    acc[j][0] = vfmaq_laneq_f32::<$lane>(acc[j][0], w0, $h[j]);
                                    acc[j][1] = vfmaq_laneq_f32::<$lane>(acc[j][1], w1, $h[j]);
                                }
                            }};
                        }
                        let low: [float32x4_t; 4] =
                            core::array::from_fn(|j| vld1q_f32(hb.add(j * 8)));
                        input_channel4c!(low, 0, 0);
                        input_channel4c!(low, 1, 1);
                        input_channel4c!(low, 2, 2);
                        input_channel4c!(low, 3, 3);
                        let high: [float32x4_t; 4] =
                            core::array::from_fn(|j| vld1q_f32(hb.add(j * 8 + 4)));
                        input_channel4c!(high, 4, 0);
                        input_channel4c!(high, 5, 1);
                        input_channel4c!(high, 6, 2);
                        input_channel4c!(high, 7, 3);
                    }
                }

                let c0 = vld1q_f32(cond_ptr.add(f));
                macro_rules! mixin_lane4 {
                    ($j:literal, $lane:literal) => {{
                        acc[$j][0] = vaddq_f32(acc[$j][0], vmulq_laneq_f32::<$lane>(mw0, c0));
                        acc[$j][1] = vaddq_f32(acc[$j][1], vmulq_laneq_f32::<$lane>(mw1, c0));
                    }};
                }
                mixin_lane4!(0, 0);
                mixin_lane4!(1, 1);
                mixin_lane4!(2, 2);
                mixin_lane4!(3, 3);

                if FILM_MODE == FILM_PRECOMPUTED {
                    let sc0 = vld1q_f32(sc_ptr);
                    let sc1 = vld1q_f32(sc_ptr.add(4));
                    let sh0 = vld1q_f32(sh_ptr);
                    let sh1 = vld1q_f32(sh_ptr.add(4));
                    for a in &mut acc {
                        a[0] = vfmaq_f32(sh0, a[0], sc0);
                        a[1] = vfmaq_f32(sh1, a[1], sc1);
                    }
                } else if FILM_MODE == FILM_LIVE_COND1 {
                    let zero_v = vdupq_n_f32(0.0);
                    let bsc0 = vld1q_f32(sc_ptr);
                    let bsc1 = vld1q_f32(sc_ptr.add(4));
                    let wsc0 = vld1q_f32(wsc_ptr);
                    let wsc1 = vld1q_f32(wsc_ptr.add(4));
                    let (bsh0, bsh1, wsh0, wsh1) = if has_shift {
                        (
                            vld1q_f32(sh_ptr),
                            vld1q_f32(sh_ptr.add(4)),
                            vld1q_f32(wsh_ptr),
                            vld1q_f32(wsh_ptr.add(4)),
                        )
                    } else {
                        (zero_v, zero_v, zero_v, zero_v)
                    };
                    macro_rules! live_film_lane4 {
                        ($j:literal, $lane:literal) => {{
                            let s0 = vaddq_f32(
                                bsc0,
                                vaddq_f32(zero_v, vmulq_laneq_f32::<$lane>(wsc0, c0)),
                            );
                            let s1 = vaddq_f32(
                                bsc1,
                                vaddq_f32(zero_v, vmulq_laneq_f32::<$lane>(wsc1, c0)),
                            );
                            let t0 = vaddq_f32(
                                bsh0,
                                vaddq_f32(zero_v, vmulq_laneq_f32::<$lane>(wsh0, c0)),
                            );
                            let t1 = vaddq_f32(
                                bsh1,
                                vaddq_f32(zero_v, vmulq_laneq_f32::<$lane>(wsh1, c0)),
                            );
                            acc[$j][0] = vfmaq_f32(t0, acc[$j][0], s0);
                            acc[$j][1] = vfmaq_f32(t1, acc[$j][1], s1);
                        }};
                    }
                    live_film_lane4!(0, 0);
                    live_film_lane4!(1, 1);
                    live_film_lane4!(2, 2);
                    live_film_lane4!(3, 3);
                }

                for a in &mut acc {
                    a[0] = vmaxq_f32(a[0], vmulq_f32(a[0], slope_v));
                    a[1] = vmaxq_f32(a[1], vmulq_f32(a[1], slope_v));
                }

                if is_first {
                    for (j, a) in acc.iter().enumerate() {
                        let hp = head_ptr.add((head_col + f + j) * CH);
                        vst1q_f32(hp, a[0]);
                        vst1q_f32(hp.add(4), a[1]);
                    }
                } else {
                    for (j, a) in acc.iter().enumerate() {
                        let hp = head_ptr.add((head_col + f + j) * CH);
                        vst1q_f32(hp, vaddq_f32(vld1q_f32(hp), a[0]));
                        vst1q_f32(hp.add(4), vaddq_f32(vld1q_f32(hp.add(4)), a[1]));
                    }
                }

                if !is_last {
                    l1x1_tile4_ch8_neon(acc, l1x1_w_ptr, lb0, lb1, lin_ptr.add(f * CH));
                }

                f += 4;
            }

            // Vectorized single-frame tail (`0..3` remaining frames).
            while f < num_frames {
                let frame_idx = (frame_start + f) as isize;
                let mut a0 = bias_pair[0];
                let mut a1 = bias_pair[1];
                for k in 0..kernel {
                    let taps_back = k_i - 1 - k as isize;
                    let tap = (frame_idx - dilation_i * taps_back).max(0);
                    let hb = buf.offset(tap * 8);
                    let wk = w_ptr.add(k * 64);
                    let h_lo = vld1q_f32(hb);
                    let h_hi = vld1q_f32(hb.add(4));
                    macro_rules! tail_ch {
                        ($h:ident, $cp:literal, $lane:literal) => {{
                            a0 = vfmaq_laneq_f32::<$lane>(a0, vld1q_f32(wk.add($cp * 8)), $h);
                            a1 = vfmaq_laneq_f32::<$lane>(a1, vld1q_f32(wk.add($cp * 8 + 4)), $h);
                        }};
                    }
                    tail_ch!(h_lo, 0, 0);
                    tail_ch!(h_lo, 1, 1);
                    tail_ch!(h_lo, 2, 2);
                    tail_ch!(h_lo, 3, 3);
                    tail_ch!(h_hi, 4, 0);
                    tail_ch!(h_hi, 5, 1);
                    tail_ch!(h_hi, 6, 2);
                    tail_ch!(h_hi, 7, 3);
                }

                let cv = vdupq_n_f32(*cond_ptr.add(f));
                a0 = vaddq_f32(a0, vmulq_f32(mw0, cv));
                a1 = vaddq_f32(a1, vmulq_f32(mw1, cv));
                if FILM_MODE == FILM_PRECOMPUTED {
                    a0 = vfmaq_f32(vld1q_f32(sh_ptr), a0, vld1q_f32(sc_ptr));
                    a1 = vfmaq_f32(vld1q_f32(sh_ptr.add(4)), a1, vld1q_f32(sc_ptr.add(4)));
                } else if FILM_MODE == FILM_LIVE_COND1 {
                    let zero_v = vdupq_n_f32(0.0);
                    let bsc0 = vld1q_f32(sc_ptr);
                    let bsc1 = vld1q_f32(sc_ptr.add(4));
                    let wsc0 = vld1q_f32(wsc_ptr);
                    let wsc1 = vld1q_f32(wsc_ptr.add(4));
                    let (bsh0, bsh1, wsh0, wsh1) = if has_shift {
                        (
                            vld1q_f32(sh_ptr),
                            vld1q_f32(sh_ptr.add(4)),
                            vld1q_f32(wsh_ptr),
                            vld1q_f32(wsh_ptr.add(4)),
                        )
                    } else {
                        (zero_v, zero_v, zero_v, zero_v)
                    };
                    let s0 = vaddq_f32(bsc0, vaddq_f32(zero_v, vmulq_f32(wsc0, cv)));
                    let s1 = vaddq_f32(bsc1, vaddq_f32(zero_v, vmulq_f32(wsc1, cv)));
                    let t0 = vaddq_f32(bsh0, vaddq_f32(zero_v, vmulq_f32(wsh0, cv)));
                    let t1 = vaddq_f32(bsh1, vaddq_f32(zero_v, vmulq_f32(wsh1, cv)));
                    a0 = vfmaq_f32(t0, a0, s0);
                    a1 = vfmaq_f32(t1, a1, s1);
                }
                a0 = vmaxq_f32(a0, vmulq_f32(a0, slope_v));
                a1 = vmaxq_f32(a1, vmulq_f32(a1, slope_v));

                let hp = head_ptr.add((head_col + f) * CH);
                if is_first {
                    vst1q_f32(hp, a0);
                    vst1q_f32(hp.add(4), a1);
                } else {
                    vst1q_f32(hp, vaddq_f32(vld1q_f32(hp), a0));
                    vst1q_f32(hp.add(4), vaddq_f32(vld1q_f32(hp.add(4)), a1));
                }

                if !is_last {
                    let mut o0 = lb0;
                    let mut o1 = lb1;
                    macro_rules! tail_l1x1 {
                        ($zv:ident, $u_base:literal, $lane:literal) => {{
                            o0 = vfmaq_laneq_f32::<$lane>(
                                o0,
                                vld1q_f32(l1x1_w_ptr.add(($u_base + $lane) * 8)),
                                $zv,
                            );
                            o1 = vfmaq_laneq_f32::<$lane>(
                                o1,
                                vld1q_f32(l1x1_w_ptr.add(($u_base + $lane) * 8 + 4)),
                                $zv,
                            );
                        }};
                    }
                    tail_l1x1!(a0, 0, 0);
                    tail_l1x1!(a0, 0, 1);
                    tail_l1x1!(a0, 0, 2);
                    tail_l1x1!(a0, 0, 3);
                    tail_l1x1!(a1, 4, 0);
                    tail_l1x1!(a1, 4, 1);
                    tail_l1x1!(a1, 4, 2);
                    tail_l1x1!(a1, 4, 3);
                    let lp = lin_ptr.add(f * CH);
                    vst1q_f32(lp, vaddq_f32(vld1q_f32(lp), o0));
                    vst1q_f32(lp.add(4), vaddq_f32(vld1q_f32(lp.add(4)), o1));
                }
                f += 1;
            }
        }
    }
}
