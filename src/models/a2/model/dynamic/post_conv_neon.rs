// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Fábio Henrique de Lima Silva (fhl.bsb@gmail.com) All rights reserved.

//! Chunk-batched AArch64 NEON post-convolution pipeline for `WaveNetA2Dyn`.
//!
//! When a layer has no active FiLM, no gating/blending, no `head1x1`, and dense
//! (`groups <= 1`) mixin and `l1x1`, this module processes the entire tiled
//! chunk (`nf <= WAVENET_MAX_NUM_FRAMES`) in four cache-friendly NEON passes:
//! 1. Batched input mixin (using condition tiles packed once per chunk)
//! 2. Whole-chunk activation (fast NEON LeakyReLU or chunk-wide `SimdMath`)
//! 3. Contiguous head accumulation
//! 4. Frame-batched L1x1 residual accumulation directly into `layer_in`

#![cfg(target_arch = "aarch64")]

use core::arch::aarch64::{
    float32x2_t, float32x4_t, vadd_f32, vaddq_f32, vdup_n_f32, vdupq_n_f32, vfma_f32,
    vfma_lane_f32, vfma_laneq_f32, vfmaq_f32, vfmaq_lane_f32, vfmaq_laneq_f32, vld1_dup_f32,
    vld1_f32, vld1q_dup_f32, vld1q_f32, vld3q_f32, vmax_f32, vmaxq_f32, vminq_f32, vmul_f32,
    vmulq_f32, vreinterpretq_f32_f64, vreinterpretq_f64_f32, vst1_f32, vst1q_f32, vst3q_f32,
    vsubq_f32, vtrn1q_f32, vtrn1q_f64, vtrn2q_f32, vtrn2q_f64,
};

use crate::math::common::SimdMath;
use crate::models::a2::activations::ActivationType;
use crate::models::a2::gating::{BlendingActivationConfig, GatingActivationConfig};
use crate::models::a2::layer::A2Layer;

/// Transposes complete 4-frame condition tiles `[nf][cond_size]` into
/// `[nf / 4][cond_size][4]` once per chunk so all layers reuse contiguous
/// 4-frame condition vectors without gathering.
///
/// Returns the number of packed frames (`nf & !3`), or `0` if packing is
/// skipped (fail-closed when buffers are too small or `cond_size <= 1`).
#[inline(never)]
#[target_feature(enable = "neon")]
pub(crate) unsafe fn pack_condition_tiles_neon(
    cond_buf: &[f32],
    cond_packed: &mut [f32],
    nf: usize,
    cond_size: usize,
) -> usize {
    let n_tiled = nf & !3;
    if n_tiled == 0 || cond_size <= 1 {
        return 0;
    }
    let needed = match n_tiled.checked_mul(cond_size) {
        Some(n) => n,
        None => return 0,
    };
    if cond_buf.len() < needed || cond_packed.len() < needed {
        return 0;
    }

    let src = cond_buf.as_ptr();
    let dst = cond_packed.as_mut_ptr();
    let tile_stride = cond_size * 4;

    for tile in 0..(n_tiled / 4) {
        let f = tile * 4;
        // SAFETY: `tile < n_tiled / 4`, so `f + 3 < n_tiled` and
        // `tile * tile_stride + cond_size * 4 <= needed <= cond_packed.len()`;
        // all source offsets `(f + 0..4) * cond_size + ic` stay within `needed <= cond_buf.len()`.
        unsafe {
            let r0_ptr = src.add(f * cond_size);
            let r1_ptr = r0_ptr.add(cond_size);
            let r2_ptr = r1_ptr.add(cond_size);
            let r3_ptr = r2_ptr.add(cond_size);
            let out_ptr = dst.add(tile * tile_stride);

            let mut ic = 0usize;
            while ic + 4 <= cond_size {
                let r0 = vld1q_f32(r0_ptr.add(ic));
                let r1 = vld1q_f32(r1_ptr.add(ic));
                let r2 = vld1q_f32(r2_ptr.add(ic));
                let r3 = vld1q_f32(r3_ptr.add(ic));

                let t0 = vreinterpretq_f64_f32(vtrn1q_f32(r0, r1));
                let t1 = vreinterpretq_f64_f32(vtrn2q_f32(r0, r1));
                let t2 = vreinterpretq_f64_f32(vtrn1q_f32(r2, r3));
                let t3 = vreinterpretq_f64_f32(vtrn2q_f32(r2, r3));

                vst1q_f32(
                    out_ptr.add(ic * 4),
                    vreinterpretq_f32_f64(vtrn1q_f64(t0, t2)),
                );
                vst1q_f32(
                    out_ptr.add((ic + 1) * 4),
                    vreinterpretq_f32_f64(vtrn1q_f64(t1, t3)),
                );
                vst1q_f32(
                    out_ptr.add((ic + 2) * 4),
                    vreinterpretq_f32_f64(vtrn2q_f64(t0, t2)),
                );
                vst1q_f32(
                    out_ptr.add((ic + 3) * 4),
                    vreinterpretq_f32_f64(vtrn2q_f64(t1, t3)),
                );
                ic += 4;
            }
            while ic < cond_size {
                let packed = [
                    *r0_ptr.add(ic),
                    *r1_ptr.add(ic),
                    *r2_ptr.add(ic),
                    *r3_ptr.add(ic),
                ];
                vst1q_f32(out_ptr.add(ic * 4), vld1q_f32(packed.as_ptr()));
                ic += 1;
            }
        }
    }

    n_tiled
}

/// Runs the complete post-conv pipeline for one dense layer (ungated, gated, or
/// blended; optionally with `conv_post_film`, `activation_pre_film`, and/or
/// `activation_post_film`) across all `nf` frames in `z_block`.
#[expect(
    clippy::too_many_arguments,
    reason = "NEON chunk post-conv kernel taking pre-validated model buffers without struct indirection"
)]
#[inline(never)]
#[target_feature(enable = "neon")]
pub(crate) unsafe fn layer_post_conv_block_neon<M: SimdMath>(
    layer: &mut A2Layer,
    z_block: &mut [f32],
    head_accum: &mut [f32],
    layer_in: &mut [f32],
    cond_buf: &[f32],
    cond_packed: &[f32],
    cond_packed_frames: usize,
    activation: &ActivationType,
    use_gating: bool,
    use_blending: bool,
    gating_config: Option<&GatingActivationConfig>,
    blending_config: Option<&mut BlendingActivationConfig>,
    nf: usize,
    channels: usize,
    bottleneck: usize,
    head_wp: usize,
    cond_size: usize,
    is_first: bool,
    is_last: bool,
    is_hf: bool,
) {
    let z_out_ch = if use_gating || use_blending {
        match bottleneck.checked_mul(2) {
            Some(n) => n,
            None => return,
        }
    } else {
        bottleneck
    };
    let total_z_in = match nf.checked_mul(z_out_ch) {
        Some(n) if n > 0 && n <= z_block.len() => n,
        _ => return,
    };
    let total_z_out = match nf.checked_mul(bottleneck) {
        Some(n) if n > 0 && n <= z_block.len() => n,
        _ => return,
    };
    let head_off = head_wp * bottleneck;
    if head_off + total_z_out > head_accum.len() {
        return;
    }

    // Fast fused single-pass pipelines for ungated non-FiLM LeakyReLU conditioned layers (CH=3, CH=8, CH=10).
    if !use_gating
        && !use_blending
        && layer.conv_post_film.is_none()
        && layer.activation_pre_film.is_none()
        && layer.activation_post_film.is_none()
        && cond_size > 1
        && cond_buf.len() >= nf * cond_size
        && layer.mixin_w.len() >= cond_size * bottleneck
        && let ActivationType::LeakyReLU { negative_slope } = *activation
        && (0.0..=1.0).contains(&negative_slope)
    {
        let n_tiled = nf & !3;
        let packed_ready = n_tiled > 0
            && cond_packed_frames >= n_tiled
            && cond_packed.len() >= n_tiled * cond_size;
        let l1x1_ready = is_last
            || (layer_in.len() >= nf * channels
                && layer.l1x1_b.len() >= channels
                && layer.l1x1_w.len() >= bottleneck * channels);

        if packed_ready && l1x1_ready {
            if channels == 3 && bottleneck == 3 {
                // SAFETY: all slice bounds (`z_block`, `head_accum`, `layer_in`, `mixin_w`,
                // `l1x1_w`, `l1x1_b`, `cond_buf`, `cond_packed`) are validated above.
                unsafe {
                    fused_post_conv_ch3_neon(
                        &z_block[..total_z_out],
                        &layer.mixin_w,
                        &layer.l1x1_w,
                        &layer.l1x1_b,
                        &mut head_accum[head_off..head_off + total_z_out],
                        layer_in,
                        cond_buf,
                        cond_packed,
                        nf,
                        cond_size,
                        negative_slope,
                        is_first,
                        is_last,
                    );
                }
                return;
            }
            if channels == 8 && bottleneck == 8 {
                // SAFETY: all slice bounds are validated above.
                unsafe {
                    fused_post_conv_ch8_neon(
                        &z_block[..total_z_out],
                        &layer.mixin_w,
                        &layer.l1x1_w,
                        &layer.l1x1_b,
                        &mut head_accum[head_off..head_off + total_z_out],
                        layer_in,
                        cond_buf,
                        cond_packed,
                        nf,
                        cond_size,
                        negative_slope,
                        is_first,
                        is_last,
                    );
                }
                return;
            }
            if channels == 10 && bottleneck == 10 {
                // SAFETY: all slice bounds are validated above.
                unsafe {
                    fused_mixin_leaky_head_ch10_neon(
                        &mut z_block[..total_z_out],
                        &layer.mixin_w,
                        &mut head_accum[head_off..head_off + total_z_out],
                        cond_buf,
                        cond_packed,
                        nf,
                        cond_size,
                        negative_slope,
                        is_first,
                        is_last,
                    );
                    if !is_last {
                        l1x1_residual_block_neon(
                            &z_block[..total_z_out],
                            &layer.l1x1_w,
                            &layer.l1x1_b,
                            &mut layer_in[..nf * 10],
                            nf,
                            10,
                            10,
                        );
                    }
                }
                return;
            }
        }
    }

    // 0. Optional post-conv FiLM (width `z_out_ch`).
    if let Some(ref mut film) = layer.conv_post_film {
        // SAFETY: NEON is enabled and `process_block_neon` checks all slice lengths fail-closed.
        unsafe {
            film.process_block_neon(&mut z_block[..total_z_in], cond_buf, nf, z_out_ch);
        }
    }

    // 1. Batched input mixin directly into `z_block[..total_z_in]` (width `z_out_ch`).
    if cond_size > 0
        && cond_buf.len() >= nf * cond_size
        && layer.mixin_w.len() >= cond_size * z_out_ch
    {
        // SAFETY: length checks above guarantee `z_block`, `mixin_w`, and `cond_buf`
        // cover all indexed lanes; `cond_packed` is validated inside `mixin_block_neon`.
        unsafe {
            mixin_block_neon(
                &mut z_block[..total_z_in],
                &layer.mixin_w,
                cond_buf,
                cond_packed,
                cond_packed_frames,
                nf,
                z_out_ch,
                cond_size,
            );
        }
    }

    // 2. Optional pre-activation FiLM + activation / gating / blending.
    if use_gating {
        if let Some(ref mut film) = layer.activation_pre_film {
            // SAFETY: NEON is enabled and `process_block_neon` validates slice lengths.
            unsafe {
                film.process_block_neon(&mut z_block[..total_z_in], cond_buf, nf, z_out_ch);
            }
        }
        if let Some(gc) = gating_config {
            // SAFETY: `z_block[..total_z_in]` holds `nf * (2 * bottleneck)` floats and `M`
            // matches the dispatched CPU ISA.
            unsafe {
                gating_compact_block_neon::<M>(
                    &mut z_block[..total_z_in],
                    nf,
                    bottleneck,
                    gc,
                    is_hf,
                );
            }
        }
    } else if use_blending {
        if let Some(ref mut film) = layer.activation_pre_film {
            // SAFETY: NEON is enabled and `process_block_neon` validates slice lengths.
            unsafe {
                film.process_block_neon(&mut z_block[..total_z_in], cond_buf, nf, z_out_ch);
            }
        }
        if let Some(bc) = blending_config {
            // SAFETY: `z_block[..total_z_in]` holds `nf * (2 * bottleneck)` floats and `M`
            // matches the dispatched CPU ISA.
            unsafe {
                blending_compact_block_neon::<M>(
                    &mut z_block[..total_z_in],
                    nf,
                    bottleneck,
                    bc,
                    is_hf,
                );
            }
        }
    } else {
        let pre_film_fused = match (layer.activation_pre_film.as_ref(), activation) {
            (Some(film), ActivationType::LeakyReLU { negative_slope })
                if (0.0..=1.0).contains(negative_slope) =>
            {
                if let Some((scale, shift)) = film.precomputed_scale_shift() {
                    if scale.len() >= bottleneck && shift.len() >= bottleneck {
                        // SAFETY: `z_block[..total_z_out]` covers `nf * bottleneck`, and `scale`/`shift`
                        // each cover at least `bottleneck` elements.
                        unsafe {
                            film_precomputed_leaky_relu_block_neon(
                                &mut z_block[..total_z_out],
                                scale,
                                shift,
                                nf,
                                bottleneck,
                                *negative_slope,
                            );
                        }
                        true
                    } else {
                        false
                    }
                } else {
                    false
                }
            }
            _ => false,
        };

        if !pre_film_fused {
            if let Some(ref mut film) = layer.activation_pre_film {
                // SAFETY: NEON is enabled and `process_block_neon` validates slice lengths.
                unsafe {
                    film.process_block_neon(&mut z_block[..total_z_out], cond_buf, nf, bottleneck);
                }
            }

            match activation {
                ActivationType::LeakyReLU { negative_slope }
                    if (0.0..=1.0).contains(negative_slope) =>
                {
                    // SAFETY: `z_block[..total_z_out]` is a valid mutable slice and NEON is enabled.
                    unsafe {
                        leaky_relu_block_neon(&mut z_block[..total_z_out], *negative_slope);
                    }
                }
                _ => {
                    // SAFETY: `M` matches the dispatched CPU ISA and `z_block[..total_z_out]` is valid.
                    unsafe {
                        activation
                            .apply_simd_with_precision::<M>(&mut z_block[..total_z_out], is_hf);
                    }
                }
            }
        }
    }

    // 2b. Optional post-activation FiLM (width `bottleneck`).
    if let Some(ref mut film) = layer.activation_post_film {
        // SAFETY: NEON is enabled and `process_block_neon` validates slice lengths.
        unsafe {
            film.process_block_neon(&mut z_block[..total_z_out], cond_buf, nf, bottleneck);
        }
    }

    // 3. Whole-chunk head accumulation (`bottleneck == head_accum_size`).
    if is_first {
        head_accum[head_off..head_off + total_z_out].copy_from_slice(&z_block[..total_z_out]);
    } else {
        // SAFETY: `head_off + total_z_out <= head_accum.len()` verified above.
        unsafe {
            add_slice_neon(
                &mut head_accum[head_off..head_off + total_z_out],
                &z_block[..total_z_out],
            );
        }
    }

    // 4. Batched dense L1x1 residual directly into `layer_in[..nf * channels]`.
    if !is_last
        && channels > 0
        && layer_in.len() >= nf * channels
        && layer.l1x1_b.len() >= channels
        && layer.l1x1_w.len() >= bottleneck * channels
    {
        // SAFETY: all slice bounds (`z_block`, `layer_in`, `l1x1_w`, `l1x1_b`) are checked above.
        unsafe {
            l1x1_residual_block_neon(
                &z_block[..total_z_out],
                &layer.l1x1_w,
                &layer.l1x1_b,
                &mut layer_in[..nf * channels],
                nf,
                bottleneck,
                channels,
            );
        }
    }
}

#[inline]
fn is_neon_fast_activation(act: &ActivationType) -> bool {
    match act {
        ActivationType::Tanh
        | ActivationType::Sigmoid
        | ActivationType::SiLU
        | ActivationType::ReLU
        | ActivationType::HardTanh => true,
        ActivationType::LeakyReLU { negative_slope } => (0.0..=1.0).contains(negative_slope),
        _ => false,
    }
}

#[inline]
#[target_feature(enable = "neon")]
unsafe fn apply_act_vec4_neon(v: float32x4_t, act: &ActivationType, is_hf: bool) -> float32x4_t {
    use crate::math::activations::sigmoid::high_fidelity::simd_sigmoid_poly_neon;
    use crate::math::activations::sigmoid::production::simd_sigmoid_neon;
    use crate::math::activations::tanh::high_fidelity::simd_tanh_poly_neon;
    use crate::math::activations::tanh::production::simd_tanh_neon;

    // SAFETY: NEON is baseline on aarch64.
    unsafe {
        match *act {
            ActivationType::Tanh => {
                if is_hf {
                    simd_tanh_poly_neon(v)
                } else {
                    simd_tanh_neon(v)
                }
            }
            ActivationType::Sigmoid => {
                if is_hf {
                    simd_sigmoid_poly_neon(v)
                } else {
                    simd_sigmoid_neon(v)
                }
            }
            ActivationType::SiLU => {
                let sig = if is_hf {
                    simd_sigmoid_poly_neon(v)
                } else {
                    simd_sigmoid_neon(v)
                };
                vmulq_f32(v, sig)
            }
            ActivationType::LeakyReLU { negative_slope } => {
                let sv = vdupq_n_f32(negative_slope);
                vmaxq_f32(v, vmulq_f32(v, sv))
            }
            ActivationType::ReLU => vmaxq_f32(v, vdupq_n_f32(0.0)),
            ActivationType::HardTanh => {
                vmaxq_f32(vdupq_n_f32(-1.0), vminq_f32(vdupq_n_f32(1.0), v))
            }
            _ => v,
        }
    }
}

/// Chunk-batched AArch64 NEON gating with in-place compaction `[nf][2*b]` → `[nf][b]`.
#[target_feature(enable = "neon")]
unsafe fn gating_compact_block_neon<M: SimdMath>(
    z_block: &mut [f32],
    nf: usize,
    b: usize,
    gc: &GatingActivationConfig,
    is_hf: bool,
) {
    let z_ch = b * 2;
    if z_block.len() < nf * z_ch || b == 0 {
        return;
    }

    if is_neon_fast_activation(&gc.input_activation)
        && is_neon_fast_activation(&gc.gating_activation)
    {
        let z_ptr = z_block.as_mut_ptr();
        // SAFETY: for every `f in 0..nf`, output range `[f * b .. f * b + b]` never overlaps
        // any unread input range `[f' * 2b .. f' * 2b + 2b]` (`f' >= f`), and all indices stay
        // within `nf * 2b <= z_block.len()`.
        unsafe {
            for f in 0..nf {
                let in_ptr = z_ptr.add(f * z_ch);
                let gate_ptr = in_ptr.add(b);
                let out_ptr = z_ptr.add(f * b);

                let mut c = 0usize;
                while c + 4 <= b {
                    let vin =
                        apply_act_vec4_neon(vld1q_f32(in_ptr.add(c)), &gc.input_activation, is_hf);
                    let vgt = apply_act_vec4_neon(
                        vld1q_f32(gate_ptr.add(c)),
                        &gc.gating_activation,
                        is_hf,
                    );
                    vst1q_f32(out_ptr.add(c), vmulq_f32(vin, vgt));
                    c += 4;
                }
                if c < b {
                    let rem = b - c;
                    let mut tmp_in = [0.0f32; 4];
                    let mut tmp_gt = [0.0f32; 4];
                    let mut tmp_out = [0.0f32; 4];
                    for k in 0..rem {
                        tmp_in[k] = *in_ptr.add(c + k);
                        tmp_gt[k] = *gate_ptr.add(c + k);
                    }
                    let vin = apply_act_vec4_neon(
                        vld1q_f32(tmp_in.as_ptr()),
                        &gc.input_activation,
                        is_hf,
                    );
                    let vgt = apply_act_vec4_neon(
                        vld1q_f32(tmp_gt.as_ptr()),
                        &gc.gating_activation,
                        is_hf,
                    );
                    vst1q_f32(tmp_out.as_mut_ptr(), vmulq_f32(vin, vgt));
                    for (k, &val) in tmp_out.iter().enumerate().take(rem) {
                        *out_ptr.add(c + k) = val;
                    }
                }
            }
        }
        return;
    }

    for f in 0..nf {
        let src_start = f * z_ch;
        // SAFETY: `z_block[src_start..src_start + z_ch]` has even length `2 * b` and `M` matches CPU ISA.
        unsafe {
            gc.apply_gating_simd_with_precision::<M>(
                &mut z_block[src_start..src_start + z_ch],
                is_hf,
            );
        }
        if f > 0 {
            z_block.copy_within(src_start..src_start + b, f * b);
        }
    }
}

/// Chunk-batched AArch64 NEON blending with in-place compaction `[nf][2*b]` → `[nf][b]`.
#[target_feature(enable = "neon")]
unsafe fn blending_compact_block_neon<M: SimdMath>(
    z_block: &mut [f32],
    nf: usize,
    b: usize,
    bc: &mut BlendingActivationConfig,
    is_hf: bool,
) {
    let z_ch = b * 2;
    if z_block.len() < nf * z_ch || b == 0 {
        return;
    }

    if is_neon_fast_activation(&bc.input_activation)
        && is_neon_fast_activation(&bc.blending_activation)
    {
        let z_ptr = z_block.as_mut_ptr();
        // SAFETY: output `[f * b .. f * b + b]` never overlaps unread input `[f' * 2b ..]`.
        unsafe {
            for f in 0..nf {
                let in_ptr = z_ptr.add(f * z_ch);
                let gate_ptr = in_ptr.add(b);
                let out_ptr = z_ptr.add(f * b);

                let mut c = 0usize;
                while c + 4 <= b {
                    let orig = vld1q_f32(in_ptr.add(c));
                    let act = apply_act_vec4_neon(orig, &bc.input_activation, is_hf);
                    let alpha = apply_act_vec4_neon(
                        vld1q_f32(gate_ptr.add(c)),
                        &bc.blending_activation,
                        is_hf,
                    );
                    let blended = vfmaq_f32(orig, vsubq_f32(act, orig), alpha);
                    vst1q_f32(out_ptr.add(c), blended);
                    c += 4;
                }
                if c < b {
                    let rem = b - c;
                    let mut tmp_in = [0.0f32; 4];
                    let mut tmp_gt = [0.0f32; 4];
                    let mut tmp_out = [0.0f32; 4];
                    for k in 0..rem {
                        tmp_in[k] = *in_ptr.add(c + k);
                        tmp_gt[k] = *gate_ptr.add(c + k);
                    }
                    let orig = vld1q_f32(tmp_in.as_ptr());
                    let act = apply_act_vec4_neon(orig, &bc.input_activation, is_hf);
                    let alpha = apply_act_vec4_neon(
                        vld1q_f32(tmp_gt.as_ptr()),
                        &bc.blending_activation,
                        is_hf,
                    );
                    let blended = vfmaq_f32(orig, vsubq_f32(act, orig), alpha);
                    vst1q_f32(tmp_out.as_mut_ptr(), blended);
                    for (k, &val) in tmp_out.iter().enumerate().take(rem) {
                        *out_ptr.add(c + k) = val;
                    }
                }
            }
        }
        return;
    }

    for f in 0..nf {
        let src_start = f * z_ch;
        // SAFETY: `z_block[src_start..src_start + z_ch]` has even length `2 * b` and `M` matches CPU ISA.
        unsafe {
            bc.apply_blending_simd_with_precision::<M>(
                &mut z_block[src_start..src_start + z_ch],
                is_hf,
            );
        }
        if f > 0 {
            z_block.copy_within(src_start..src_start + b, f * b);
        }
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "NEON fused CH=3 post-conv micro-kernel taking validated slices directly"
)]
#[target_feature(enable = "neon")]
unsafe fn fused_post_conv_ch3_neon(
    z_block: &[f32],
    mixin_w: &[f32],
    l1x1_w: &[f32],
    l1x1_b: &[f32],
    head_dst: &mut [f32],
    layer_in: &mut [f32],
    cond_buf: &[f32],
    cond_packed: &[f32],
    nf: usize,
    cond_size: usize,
    slope: f32,
    is_first: bool,
    is_last: bool,
) {
    let z = z_block.as_ptr();
    let mw = mixin_w.as_ptr();
    let cp = cond_packed.as_ptr();
    let c_raw = cond_buf.as_ptr();
    let hp = head_dst.as_mut_ptr();
    let lp = layer_in.as_mut_ptr();
    let tile_stride = cond_size * 4;
    let last_ic = cond_size - 1;
    let sv = vdupq_n_f32(slope);

    let n8 = nf & !7;
    let n4 = nf & !3;

    // SAFETY: caller validated all slice extents for `nf` frames, `ch == 3`, `cond_size > 1`,
    // and `l1x1` buffers whenever `!is_last`.
    unsafe {
        let (lb0, lb1, lb2, lw0, lw1, lw2) = if !is_last {
            let b = l1x1_b.as_ptr();
            let w = l1x1_w.as_ptr();
            let w0_arr = [*w, *w.add(1), *w.add(2), 0.0];
            let w1_arr = [*w.add(3), *w.add(4), *w.add(5), 0.0];
            let w2_arr = [*w.add(6), *w.add(7), *w.add(8), 0.0];
            (
                vdupq_n_f32(*b),
                vdupq_n_f32(*b.add(1)),
                vdupq_n_f32(*b.add(2)),
                vld1q_f32(w0_arr.as_ptr()),
                vld1q_f32(w1_arr.as_ptr()),
                vld1q_f32(w2_arr.as_ptr()),
            )
        } else {
            let zero = vdupq_n_f32(0.0);
            (zero, zero, zero, zero, zero, zero)
        };

        let mut f = 0usize;
        while f < n8 {
            let mut za = vld3q_f32(z.add(f * 3));
            let mut zb = vld3q_f32(z.add((f + 4) * 3));
            let ca_base = cp.add((f / 4) * tile_stride);
            let cb_base = ca_base.add(tile_stride);

            for ic in 0..last_ic {
                let wv = vld1q_f32(mw.add(ic * 3));
                let ca = vld1q_f32(ca_base.add(ic * 4));
                let cb = vld1q_f32(cb_base.add(ic * 4));
                za.0 = vfmaq_laneq_f32::<0>(za.0, ca, wv);
                za.1 = vfmaq_laneq_f32::<1>(za.1, ca, wv);
                za.2 = vfmaq_laneq_f32::<2>(za.2, ca, wv);
                zb.0 = vfmaq_laneq_f32::<0>(zb.0, cb, wv);
                zb.1 = vfmaq_laneq_f32::<1>(zb.1, cb, wv);
                zb.2 = vfmaq_laneq_f32::<2>(zb.2, cb, wv);
            }
            let w01 = vld1_f32(mw.add(last_ic * 3));
            let w2 = vld1q_dup_f32(mw.add(last_ic * 3 + 2));
            let ca = vld1q_f32(ca_base.add(last_ic * 4));
            let cb = vld1q_f32(cb_base.add(last_ic * 4));
            za.0 = vfmaq_lane_f32::<0>(za.0, ca, w01);
            za.1 = vfmaq_lane_f32::<1>(za.1, ca, w01);
            za.2 = vfmaq_f32(za.2, ca, w2);
            zb.0 = vfmaq_lane_f32::<0>(zb.0, cb, w01);
            zb.1 = vfmaq_lane_f32::<1>(zb.1, cb, w01);
            zb.2 = vfmaq_f32(zb.2, cb, w2);

            // LeakyReLU in-register.
            za.0 = vmaxq_f32(za.0, vmulq_f32(za.0, sv));
            za.1 = vmaxq_f32(za.1, vmulq_f32(za.1, sv));
            za.2 = vmaxq_f32(za.2, vmulq_f32(za.2, sv));
            zb.0 = vmaxq_f32(zb.0, vmulq_f32(zb.0, sv));
            zb.1 = vmaxq_f32(zb.1, vmulq_f32(zb.1, sv));
            zb.2 = vmaxq_f32(zb.2, vmulq_f32(zb.2, sv));

            // Head accumulate.
            let hp_a = hp.add(f * 3);
            let hp_b = hp_a.add(12);
            if is_first {
                vst3q_f32(hp_a, za);
                vst3q_f32(hp_b, zb);
            } else {
                let mut ha = vld3q_f32(hp_a);
                let mut hb = vld3q_f32(hp_b);
                ha.0 = vaddq_f32(ha.0, za.0);
                ha.1 = vaddq_f32(ha.1, za.1);
                ha.2 = vaddq_f32(ha.2, za.2);
                hb.0 = vaddq_f32(hb.0, zb.0);
                hb.1 = vaddq_f32(hb.1, zb.1);
                hb.2 = vaddq_f32(hb.2, zb.2);
                vst3q_f32(hp_a, ha);
                vst3q_f32(hp_b, hb);
            }

            // L1x1 residual directly from registers.
            if !is_last {
                let lp_a = lp.add(f * 3);
                let lp_b = lp_a.add(12);
                let mut la = vld3q_f32(lp_a);
                let mut lb = vld3q_f32(lp_b);

                let mut o0 = vfmaq_laneq_f32::<0>(lb0, za.0, lw0);
                let mut o1 = vfmaq_laneq_f32::<1>(lb1, za.0, lw0);
                let mut o2 = vfmaq_laneq_f32::<2>(lb2, za.0, lw0);
                let mut p0 = vfmaq_laneq_f32::<0>(lb0, zb.0, lw0);
                let mut p1 = vfmaq_laneq_f32::<1>(lb1, zb.0, lw0);
                let mut p2 = vfmaq_laneq_f32::<2>(lb2, zb.0, lw0);

                o0 = vfmaq_laneq_f32::<0>(o0, za.1, lw1);
                o1 = vfmaq_laneq_f32::<1>(o1, za.1, lw1);
                o2 = vfmaq_laneq_f32::<2>(o2, za.1, lw1);
                p0 = vfmaq_laneq_f32::<0>(p0, zb.1, lw1);
                p1 = vfmaq_laneq_f32::<1>(p1, zb.1, lw1);
                p2 = vfmaq_laneq_f32::<2>(p2, zb.1, lw1);

                o0 = vfmaq_laneq_f32::<0>(o0, za.2, lw2);
                o1 = vfmaq_laneq_f32::<1>(o1, za.2, lw2);
                o2 = vfmaq_laneq_f32::<2>(o2, za.2, lw2);
                p0 = vfmaq_laneq_f32::<0>(p0, zb.2, lw2);
                p1 = vfmaq_laneq_f32::<1>(p1, zb.2, lw2);
                p2 = vfmaq_laneq_f32::<2>(p2, zb.2, lw2);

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
            let mut za = vld3q_f32(z.add(f * 3));
            let ca_base = cp.add((f / 4) * tile_stride);
            for ic in 0..last_ic {
                let wv = vld1q_f32(mw.add(ic * 3));
                let ca = vld1q_f32(ca_base.add(ic * 4));
                za.0 = vfmaq_laneq_f32::<0>(za.0, ca, wv);
                za.1 = vfmaq_laneq_f32::<1>(za.1, ca, wv);
                za.2 = vfmaq_laneq_f32::<2>(za.2, ca, wv);
            }
            let w01 = vld1_f32(mw.add(last_ic * 3));
            let w2 = vld1q_dup_f32(mw.add(last_ic * 3 + 2));
            let ca = vld1q_f32(ca_base.add(last_ic * 4));
            za.0 = vfmaq_lane_f32::<0>(za.0, ca, w01);
            za.1 = vfmaq_lane_f32::<1>(za.1, ca, w01);
            za.2 = vfmaq_f32(za.2, ca, w2);

            za.0 = vmaxq_f32(za.0, vmulq_f32(za.0, sv));
            za.1 = vmaxq_f32(za.1, vmulq_f32(za.1, sv));
            za.2 = vmaxq_f32(za.2, vmulq_f32(za.2, sv));

            let hp_a = hp.add(f * 3);
            if is_first {
                vst3q_f32(hp_a, za);
            } else {
                let mut ha = vld3q_f32(hp_a);
                ha.0 = vaddq_f32(ha.0, za.0);
                ha.1 = vaddq_f32(ha.1, za.1);
                ha.2 = vaddq_f32(ha.2, za.2);
                vst3q_f32(hp_a, ha);
            }

            if !is_last {
                let lp_a = lp.add(f * 3);
                let mut la = vld3q_f32(lp_a);
                let o0 = vfmaq_laneq_f32::<0>(
                    vfmaq_laneq_f32::<0>(vfmaq_laneq_f32::<0>(lb0, za.0, lw0), za.1, lw1),
                    za.2,
                    lw2,
                );
                let o1 = vfmaq_laneq_f32::<1>(
                    vfmaq_laneq_f32::<1>(vfmaq_laneq_f32::<1>(lb1, za.0, lw0), za.1, lw1),
                    za.2,
                    lw2,
                );
                let o2 = vfmaq_laneq_f32::<2>(
                    vfmaq_laneq_f32::<2>(vfmaq_laneq_f32::<2>(lb2, za.0, lw0), za.1, lw1),
                    za.2,
                    lw2,
                );
                la.0 = vaddq_f32(la.0, o0);
                la.1 = vaddq_f32(la.1, o1);
                la.2 = vaddq_f32(la.2, o2);
                vst3q_f32(lp_a, la);
            }
            f += 4;
        }

        for f in n4..nf {
            let zf = z.add(f * 3);
            let cf = c_raw.add(f * cond_size);
            let mut v0 = *zf;
            let mut v1 = *zf.add(1);
            let mut v2 = *zf.add(2);
            for ic in 0..cond_size {
                let c = *cf.add(ic);
                v0 = (*mw.add(ic * 3)).mul_add(c, v0);
                v1 = (*mw.add(ic * 3 + 1)).mul_add(c, v1);
                v2 = (*mw.add(ic * 3 + 2)).mul_add(c, v2);
            }
            if v0 < 0.0 {
                v0 *= slope;
            }
            if v1 < 0.0 {
                v1 *= slope;
            }
            if v2 < 0.0 {
                v2 *= slope;
            }
            let h = hp.add(f * 3);
            if is_first {
                *h = v0;
                *h.add(1) = v1;
                *h.add(2) = v2;
            } else {
                *h += v0;
                *h.add(1) += v1;
                *h.add(2) += v2;
            }
            if !is_last {
                let l = lp.add(f * 3);
                let w = l1x1_w.as_ptr();
                let b = l1x1_b.as_ptr();
                for oc in 0..3 {
                    let sum = (*w.add(6 + oc)).mul_add(
                        v2,
                        (*w.add(3 + oc)).mul_add(v1, (*w.add(oc)).mul_add(v0, *b.add(oc))),
                    );
                    *l.add(oc) += sum;
                }
            }
        }
    }
}

#[inline]
#[target_feature(enable = "neon")]
unsafe fn l1x1_tile4_ch8_inreg_neon(
    z0: &[float32x4_t; 4],
    z1: &[float32x4_t; 4],
    l1x1_w: *const f32,
    lb0: float32x4_t,
    lb1: float32x4_t,
    lin: *mut f32,
) {
    let mut o0 = [lb0; 4];
    let mut o1 = [lb1; 4];
    // SAFETY: caller guarantees `l1x1_w` covers 64 floats and `lin` covers 32 floats.
    unsafe {
        macro_rules! step_half {
            ($z:ident, $u_base:literal, $lane:literal) => {{
                let w0 = vld1q_f32(l1x1_w.add(($u_base + $lane) * 8));
                let w1 = vld1q_f32(l1x1_w.add(($u_base + $lane) * 8 + 4));
                for j in 0..4 {
                    o0[j] = vfmaq_laneq_f32::<$lane>(o0[j], w0, $z[j]);
                    o1[j] = vfmaq_laneq_f32::<$lane>(o1[j], w1, $z[j]);
                }
            }};
        }
        step_half!(z0, 0, 0);
        step_half!(z0, 0, 1);
        step_half!(z0, 0, 2);
        step_half!(z0, 0, 3);
        step_half!(z1, 4, 0);
        step_half!(z1, 4, 1);
        step_half!(z1, 4, 2);
        step_half!(z1, 4, 3);

        for j in 0..4 {
            let p = lin.add(j * 8);
            vst1q_f32(p, vaddq_f32(vld1q_f32(p), o0[j]));
            vst1q_f32(p.add(4), vaddq_f32(vld1q_f32(p.add(4)), o1[j]));
        }
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "NEON fused CH=8 post-conv micro-kernel taking validated slices directly"
)]
#[target_feature(enable = "neon")]
unsafe fn fused_post_conv_ch8_neon(
    z_block: &[f32],
    mixin_w: &[f32],
    l1x1_w: &[f32],
    l1x1_b: &[f32],
    head_dst: &mut [f32],
    layer_in: &mut [f32],
    cond_buf: &[f32],
    cond_packed: &[f32],
    nf: usize,
    cond_size: usize,
    slope: f32,
    is_first: bool,
    is_last: bool,
) {
    let z = z_block.as_ptr();
    let mw = mixin_w.as_ptr();
    let cp = cond_packed.as_ptr();
    let c_raw = cond_buf.as_ptr();
    let hp = head_dst.as_mut_ptr();
    let lp = layer_in.as_mut_ptr();
    let lw = l1x1_w.as_ptr();
    let tile_stride = cond_size * 4;
    let sv = vdupq_n_f32(slope);

    let n8 = nf & !7;
    let n4 = nf & !3;

    // SAFETY: caller validated all slice extents for `nf` frames, `ch == 8`, `cond_size > 1`,
    // and `l1x1` buffers whenever `!is_last`.
    unsafe {
        let (lb0, lb1) = if !is_last {
            (
                vld1q_f32(l1x1_b.as_ptr()),
                vld1q_f32(l1x1_b.as_ptr().add(4)),
            )
        } else {
            let zero = vdupq_n_f32(0.0);
            (zero, zero)
        };

        let mut f = 0usize;
        while f < n8 {
            let mut a0: [float32x4_t; 8] = core::array::from_fn(|j| vld1q_f32(z.add((f + j) * 8)));
            let mut a1: [float32x4_t; 8] =
                core::array::from_fn(|j| vld1q_f32(z.add((f + j) * 8 + 4)));
            let ca_base = cp.add((f / 4) * tile_stride);
            let cb_base = ca_base.add(tile_stride);

            for ic in 0..cond_size {
                let ca = vld1q_f32(ca_base.add(ic * 4));
                let cb = vld1q_f32(cb_base.add(ic * 4));
                let wp = mw.add(ic * 8);
                let w0 = vld1q_f32(wp);
                let w1 = vld1q_f32(wp.add(4));
                macro_rules! step8 {
                    ($j:literal, $j4:literal) => {{
                        a0[$j] = vfmaq_laneq_f32::<$j>(a0[$j], w0, ca);
                        a1[$j] = vfmaq_laneq_f32::<$j>(a1[$j], w1, ca);
                        a0[$j4] = vfmaq_laneq_f32::<$j>(a0[$j4], w0, cb);
                        a1[$j4] = vfmaq_laneq_f32::<$j>(a1[$j4], w1, cb);
                    }};
                }
                step8!(0, 4);
                step8!(1, 5);
                step8!(2, 6);
                step8!(3, 7);
            }

            // LeakyReLU in-register.
            for j in 0..8 {
                a0[j] = vmaxq_f32(a0[j], vmulq_f32(a0[j], sv));
                a1[j] = vmaxq_f32(a1[j], vmulq_f32(a1[j], sv));
            }

            // Head accumulate.
            if is_first {
                for j in 0..8 {
                    let h = hp.add((f + j) * 8);
                    vst1q_f32(h, a0[j]);
                    vst1q_f32(h.add(4), a1[j]);
                }
            } else {
                for j in 0..8 {
                    let h = hp.add((f + j) * 8);
                    vst1q_f32(h, vaddq_f32(vld1q_f32(h), a0[j]));
                    vst1q_f32(h.add(4), vaddq_f32(vld1q_f32(h.add(4)), a1[j]));
                }
            }

            // L1x1 residual directly from registers (two T=4 halves, zero z_block write/re-read).
            if !is_last {
                let z0_lo = [a0[0], a0[1], a0[2], a0[3]];
                let z1_lo = [a1[0], a1[1], a1[2], a1[3]];
                let z0_hi = [a0[4], a0[5], a0[6], a0[7]];
                let z1_hi = [a1[4], a1[5], a1[6], a1[7]];
                l1x1_tile4_ch8_inreg_neon(&z0_lo, &z1_lo, lw, lb0, lb1, lp.add(f * 8));
                l1x1_tile4_ch8_inreg_neon(&z0_hi, &z1_hi, lw, lb0, lb1, lp.add((f + 4) * 8));
            }
            f += 8;
        }

        while f < n4 {
            let mut a0: [float32x4_t; 4] = core::array::from_fn(|j| vld1q_f32(z.add((f + j) * 8)));
            let mut a1: [float32x4_t; 4] =
                core::array::from_fn(|j| vld1q_f32(z.add((f + j) * 8 + 4)));
            let c_base = cp.add((f / 4) * tile_stride);
            for ic in 0..cond_size {
                let cv = vld1q_f32(c_base.add(ic * 4));
                let wp = mw.add(ic * 8);
                let w0 = vld1q_f32(wp);
                let w1 = vld1q_f32(wp.add(4));
                macro_rules! step4 {
                    ($j:literal) => {{
                        a0[$j] = vfmaq_laneq_f32::<$j>(a0[$j], w0, cv);
                        a1[$j] = vfmaq_laneq_f32::<$j>(a1[$j], w1, cv);
                    }};
                }
                step4!(0);
                step4!(1);
                step4!(2);
                step4!(3);
            }
            for j in 0..4 {
                a0[j] = vmaxq_f32(a0[j], vmulq_f32(a0[j], sv));
                a1[j] = vmaxq_f32(a1[j], vmulq_f32(a1[j], sv));
            }
            if is_first {
                for j in 0..4 {
                    let h = hp.add((f + j) * 8);
                    vst1q_f32(h, a0[j]);
                    vst1q_f32(h.add(4), a1[j]);
                }
            } else {
                for j in 0..4 {
                    let h = hp.add((f + j) * 8);
                    vst1q_f32(h, vaddq_f32(vld1q_f32(h), a0[j]));
                    vst1q_f32(h.add(4), vaddq_f32(vld1q_f32(h.add(4)), a1[j]));
                }
            }
            if !is_last {
                l1x1_tile4_ch8_inreg_neon(&a0, &a1, lw, lb0, lb1, lp.add(f * 8));
            }
            f += 4;
        }

        for f in n4..nf {
            let zf = z.add(f * 8);
            let cf = c_raw.add(f * cond_size);
            let mut a0 = vld1q_f32(zf);
            let mut a1 = vld1q_f32(zf.add(4));
            for ic in 0..cond_size {
                let cv = vld1q_dup_f32(cf.add(ic));
                let wp = mw.add(ic * 8);
                a0 = vfmaq_f32(a0, vld1q_f32(wp), cv);
                a1 = vfmaq_f32(a1, vld1q_f32(wp.add(4)), cv);
            }
            a0 = vmaxq_f32(a0, vmulq_f32(a0, sv));
            a1 = vmaxq_f32(a1, vmulq_f32(a1, sv));
            let h = hp.add(f * 8);
            if is_first {
                vst1q_f32(h, a0);
                vst1q_f32(h.add(4), a1);
            } else {
                vst1q_f32(h, vaddq_f32(vld1q_f32(h), a0));
                vst1q_f32(h.add(4), vaddq_f32(vld1q_f32(h.add(4)), a1));
            }
            if !is_last {
                let mut o0 = lb0;
                let mut o1 = lb1;
                macro_rules! tail_l1x1 {
                    ($zv:ident, $u_base:literal, $lane:literal) => {{
                        o0 = vfmaq_laneq_f32::<$lane>(
                            o0,
                            vld1q_f32(lw.add(($u_base + $lane) * 8)),
                            $zv,
                        );
                        o1 = vfmaq_laneq_f32::<$lane>(
                            o1,
                            vld1q_f32(lw.add(($u_base + $lane) * 8 + 4)),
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
                let l = lp.add(f * 8);
                vst1q_f32(l, vaddq_f32(vld1q_f32(l), o0));
                vst1q_f32(l.add(4), vaddq_f32(vld1q_f32(l.add(4)), o1));
            }
        }
    }
}

/// Fused T=8 Mixin + LeakyReLU + Head Accumulate for `CH=10` (4 + 4 + 2 split).
/// Skips writing activated `z_block` back on the last layer (`is_last == true`).
#[expect(
    clippy::too_many_arguments,
    reason = "NEON fused CH=10 mixin/activation/head kernel taking validated slices directly"
)]
#[target_feature(enable = "neon")]
unsafe fn fused_mixin_leaky_head_ch10_neon(
    z_block: &mut [f32],
    mixin_w: &[f32],
    head_dst: &mut [f32],
    cond_buf: &[f32],
    cond_packed: &[f32],
    nf: usize,
    cond_size: usize,
    slope: f32,
    is_first: bool,
    is_last: bool,
) {
    let z = z_block.as_mut_ptr();
    let mw = mixin_w.as_ptr();
    let cp = cond_packed.as_ptr();
    let c_raw = cond_buf.as_ptr();
    let hp = head_dst.as_mut_ptr();
    let tile_stride = cond_size * 4;
    let sv = vdupq_n_f32(slope);
    let sv2 = vdup_n_f32(slope);

    let n8 = nf & !7;
    let n4 = nf & !3;

    // SAFETY: caller validated `z_block`/`head_dst` cover `nf * 10`, `mixin_w` covers
    // `cond_size * 10`, and `cond_packed` covers `n4 * cond_size`.
    unsafe {
        let mut f = 0usize;
        while f < n8 {
            let mut a0: [float32x4_t; 8] = core::array::from_fn(|j| vld1q_f32(z.add((f + j) * 10)));
            let mut a1: [float32x4_t; 8] =
                core::array::from_fn(|j| vld1q_f32(z.add((f + j) * 10 + 4)));
            let mut a2: [float32x2_t; 8] =
                core::array::from_fn(|j| vld1_f32(z.add((f + j) * 10 + 8)));
            let ca_base = cp.add((f / 4) * tile_stride);
            let cb_base = ca_base.add(tile_stride);

            for ic in 0..cond_size {
                let ca = vld1q_f32(ca_base.add(ic * 4));
                let cb = vld1q_f32(cb_base.add(ic * 4));
                let wp = mw.add(ic * 10);
                let w0 = vld1q_f32(wp);
                let w1 = vld1q_f32(wp.add(4));
                let w2 = vld1_f32(wp.add(8));
                macro_rules! step10_8 {
                    ($j:literal, $j4:literal) => {{
                        a0[$j] = vfmaq_laneq_f32::<$j>(a0[$j], w0, ca);
                        a1[$j] = vfmaq_laneq_f32::<$j>(a1[$j], w1, ca);
                        a2[$j] = vfma_laneq_f32::<$j>(a2[$j], w2, ca);
                        a0[$j4] = vfmaq_laneq_f32::<$j>(a0[$j4], w0, cb);
                        a1[$j4] = vfmaq_laneq_f32::<$j>(a1[$j4], w1, cb);
                        a2[$j4] = vfma_laneq_f32::<$j>(a2[$j4], w2, cb);
                    }};
                }
                step10_8!(0, 4);
                step10_8!(1, 5);
                step10_8!(2, 6);
                step10_8!(3, 7);
            }

            for j in 0..8 {
                let y0 = vmaxq_f32(a0[j], vmulq_f32(a0[j], sv));
                let y1 = vmaxq_f32(a1[j], vmulq_f32(a1[j], sv));
                let y2 = vmax_f32(a2[j], vmul_f32(a2[j], sv2));
                if !is_last {
                    let dst = z.add((f + j) * 10);
                    vst1q_f32(dst, y0);
                    vst1q_f32(dst.add(4), y1);
                    vst1_f32(dst.add(8), y2);
                }
                let h = hp.add((f + j) * 10);
                if is_first {
                    vst1q_f32(h, y0);
                    vst1q_f32(h.add(4), y1);
                    vst1_f32(h.add(8), y2);
                } else {
                    vst1q_f32(h, vaddq_f32(vld1q_f32(h), y0));
                    vst1q_f32(h.add(4), vaddq_f32(vld1q_f32(h.add(4)), y1));
                    vst1_f32(h.add(8), vadd_f32(vld1_f32(h.add(8)), y2));
                }
            }
            f += 8;
        }

        while f < n4 {
            let mut a0: [float32x4_t; 4] = core::array::from_fn(|j| vld1q_f32(z.add((f + j) * 10)));
            let mut a1: [float32x4_t; 4] =
                core::array::from_fn(|j| vld1q_f32(z.add((f + j) * 10 + 4)));
            let mut a2: [float32x2_t; 4] =
                core::array::from_fn(|j| vld1_f32(z.add((f + j) * 10 + 8)));
            let c_base = cp.add((f / 4) * tile_stride);
            for ic in 0..cond_size {
                let cv = vld1q_f32(c_base.add(ic * 4));
                let wp = mw.add(ic * 10);
                let w0 = vld1q_f32(wp);
                let w1 = vld1q_f32(wp.add(4));
                let w2 = vld1_f32(wp.add(8));
                macro_rules! step10_4 {
                    ($j:literal) => {{
                        a0[$j] = vfmaq_laneq_f32::<$j>(a0[$j], w0, cv);
                        a1[$j] = vfmaq_laneq_f32::<$j>(a1[$j], w1, cv);
                        a2[$j] = vfma_laneq_f32::<$j>(a2[$j], w2, cv);
                    }};
                }
                step10_4!(0);
                step10_4!(1);
                step10_4!(2);
                step10_4!(3);
            }
            for j in 0..4 {
                let y0 = vmaxq_f32(a0[j], vmulq_f32(a0[j], sv));
                let y1 = vmaxq_f32(a1[j], vmulq_f32(a1[j], sv));
                let y2 = vmax_f32(a2[j], vmul_f32(a2[j], sv2));
                if !is_last {
                    let dst = z.add((f + j) * 10);
                    vst1q_f32(dst, y0);
                    vst1q_f32(dst.add(4), y1);
                    vst1_f32(dst.add(8), y2);
                }
                let h = hp.add((f + j) * 10);
                if is_first {
                    vst1q_f32(h, y0);
                    vst1q_f32(h.add(4), y1);
                    vst1_f32(h.add(8), y2);
                } else {
                    vst1q_f32(h, vaddq_f32(vld1q_f32(h), y0));
                    vst1q_f32(h.add(4), vaddq_f32(vld1q_f32(h.add(4)), y1));
                    vst1_f32(h.add(8), vadd_f32(vld1_f32(h.add(8)), y2));
                }
            }
            f += 4;
        }

        for f in n4..nf {
            let zf = z.add(f * 10);
            let cf = c_raw.add(f * cond_size);
            let mut a0 = vld1q_f32(zf);
            let mut a1 = vld1q_f32(zf.add(4));
            let mut a2 = vld1_f32(zf.add(8));
            for ic in 0..cond_size {
                let cp_s = cf.add(ic);
                let cv = vld1q_dup_f32(cp_s);
                let cv2 = vld1_dup_f32(cp_s);
                let wp = mw.add(ic * 10);
                a0 = vfmaq_f32(a0, vld1q_f32(wp), cv);
                a1 = vfmaq_f32(a1, vld1q_f32(wp.add(4)), cv);
                a2 = vfma_f32(a2, vld1_f32(wp.add(8)), cv2);
            }
            let y0 = vmaxq_f32(a0, vmulq_f32(a0, sv));
            let y1 = vmaxq_f32(a1, vmulq_f32(a1, sv));
            let y2 = vmax_f32(a2, vmul_f32(a2, sv2));
            if !is_last {
                vst1q_f32(zf, y0);
                vst1q_f32(zf.add(4), y1);
                vst1_f32(zf.add(8), y2);
            }
            let h = hp.add(f * 10);
            if is_first {
                vst1q_f32(h, y0);
                vst1q_f32(h.add(4), y1);
                vst1_f32(h.add(8), y2);
            } else {
                vst1q_f32(h, vaddq_f32(vld1q_f32(h), y0));
                vst1q_f32(h.add(4), vaddq_f32(vld1q_f32(h.add(4)), y1));
                vst1_f32(h.add(8), vadd_f32(vld1_f32(h.add(8)), y2));
            }
        }
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "NEON mixin micro-kernel taking validated slices and dimensions"
)]
#[target_feature(enable = "neon")]
unsafe fn mixin_block_neon(
    z_block: &mut [f32],
    mixin_w: &[f32],
    cond_buf: &[f32],
    cond_packed: &[f32],
    cond_packed_frames: usize,
    nf: usize,
    ch: usize,
    cond_size: usize,
) {
    let z = z_block.as_mut_ptr();
    let w = mixin_w.as_ptr();
    let c_raw = cond_buf.as_ptr();

    if cond_size == 1 {
        let n4 = nf & !3;
        if ch == 3 {
            // SAFETY: `ch == 3`, `n4 <= nf`, `z` covers `nf * 3`, `w` covers `3`, `c_raw` covers `nf`.
            unsafe {
                let w_arr = [*w, *w.add(1), *w.add(2), 0.0];
                let wv = vld1q_f32(w_arr.as_ptr());
                let mut f = 0usize;
                while f < n4 {
                    let cv = vld1q_f32(c_raw.add(f));
                    let mut z3 = vld3q_f32(z.add(f * 3));
                    z3.0 = vfmaq_laneq_f32::<0>(z3.0, cv, wv);
                    z3.1 = vfmaq_laneq_f32::<1>(z3.1, cv, wv);
                    z3.2 = vfmaq_laneq_f32::<2>(z3.2, cv, wv);
                    vst3q_f32(z.add(f * 3), z3);
                    f += 4;
                }
                for f in n4..nf {
                    let c0 = *c_raw.add(f);
                    *z.add(f * 3) = (*w).mul_add(c0, *z.add(f * 3));
                    *z.add(f * 3 + 1) = (*w.add(1)).mul_add(c0, *z.add(f * 3 + 1));
                    *z.add(f * 3 + 2) = (*w.add(2)).mul_add(c0, *z.add(f * 3 + 2));
                }
            }
            return;
        }
        // SAFETY: `z` covers `nf * ch`, `w` covers `ch`, `c_raw` covers `nf`.
        unsafe {
            let mut f = 0usize;
            while f < n4 {
                let cv = vld1q_f32(c_raw.add(f));
                let mut oc = 0usize;
                while oc + 4 <= ch {
                    let wv = vld1q_f32(w.add(oc));
                    macro_rules! lane_f {
                        ($j:literal) => {{
                            let zp = z.add((f + $j) * ch + oc);
                            vst1q_f32(zp, vfmaq_laneq_f32::<$j>(vld1q_f32(zp), wv, cv));
                        }};
                    }
                    lane_f!(0);
                    lane_f!(1);
                    lane_f!(2);
                    lane_f!(3);
                    oc += 4;
                }
                if oc + 2 <= ch {
                    let wv = vld1_f32(w.add(oc));
                    macro_rules! lane_f2 {
                        ($j:literal) => {{
                            let zp = z.add((f + $j) * ch + oc);
                            vst1_f32(zp, vfma_laneq_f32::<$j>(vld1_f32(zp), wv, cv));
                        }};
                    }
                    lane_f2!(0);
                    lane_f2!(1);
                    lane_f2!(2);
                    lane_f2!(3);
                    oc += 2;
                }
                if oc < ch {
                    let ws = *w.add(oc);
                    for j in 0..4 {
                        let zp = z.add((f + j) * ch + oc);
                        *zp = ws.mul_add(*c_raw.add(f + j), *zp);
                    }
                }
                f += 4;
            }
            for f in n4..nf {
                let c0 = *c_raw.add(f);
                let cv = vdupq_n_f32(c0);
                let mut oc = 0usize;
                while oc + 4 <= ch {
                    let zp = z.add(f * ch + oc);
                    vst1q_f32(zp, vfmaq_f32(vld1q_f32(zp), vld1q_f32(w.add(oc)), cv));
                    oc += 4;
                }
                while oc < ch {
                    let zp = z.add(f * ch + oc);
                    *zp = (*w.add(oc)).mul_add(c0, *zp);
                    oc += 1;
                }
            }
        }
        return;
    }

    let n_tiled = nf & !3;
    let packed_ready =
        n_tiled > 0 && cond_packed_frames >= n_tiled && cond_packed.len() >= n_tiled * cond_size;

    let mut f_done = 0usize;
    if packed_ready {
        let cp = cond_packed.as_ptr();
        let tile_stride = cond_size * 4;
        if ch == 3 {
            // T=8 using hardware `vld3q_f32` / `vst3q_f32` — zero wasted SIMD lanes.
            let n8 = nf & !7;
            // SAFETY: `f + 8 <= n8 <= n_tiled <= nf`, `cond_packed` covers `n_tiled * cond_size`,
            // `w` covers `cond_size * 3`. For `ic < cond_size - 1`, `ic * 3 + 4 <= cond_size * 3`.
            unsafe {
                let mut f = 0usize;
                while f < n8 {
                    let mut za = vld3q_f32(z.add(f * 3));
                    let mut zb = vld3q_f32(z.add((f + 4) * 3));
                    let ca_base = cp.add((f / 4) * tile_stride);
                    let cb_base = ca_base.add(tile_stride);

                    let last_ic = cond_size - 1;
                    for ic in 0..last_ic {
                        let wv = vld1q_f32(w.add(ic * 3));
                        let ca = vld1q_f32(ca_base.add(ic * 4));
                        let cb = vld1q_f32(cb_base.add(ic * 4));
                        za.0 = vfmaq_laneq_f32::<0>(za.0, ca, wv);
                        za.1 = vfmaq_laneq_f32::<1>(za.1, ca, wv);
                        za.2 = vfmaq_laneq_f32::<2>(za.2, ca, wv);
                        zb.0 = vfmaq_laneq_f32::<0>(zb.0, cb, wv);
                        zb.1 = vfmaq_laneq_f32::<1>(zb.1, cb, wv);
                        zb.2 = vfmaq_laneq_f32::<2>(zb.2, cb, wv);
                    }
                    let w01 = vld1_f32(w.add(last_ic * 3));
                    let w2 = vld1q_dup_f32(w.add(last_ic * 3 + 2));
                    let ca = vld1q_f32(ca_base.add(last_ic * 4));
                    let cb = vld1q_f32(cb_base.add(last_ic * 4));
                    za.0 = vfmaq_lane_f32::<0>(za.0, ca, w01);
                    za.1 = vfmaq_lane_f32::<1>(za.1, ca, w01);
                    za.2 = vfmaq_f32(za.2, ca, w2);
                    zb.0 = vfmaq_lane_f32::<0>(zb.0, cb, w01);
                    zb.1 = vfmaq_lane_f32::<1>(zb.1, cb, w01);
                    zb.2 = vfmaq_f32(zb.2, cb, w2);

                    vst3q_f32(z.add(f * 3), za);
                    vst3q_f32(z.add((f + 4) * 3), zb);
                    f += 8;
                }
                while f < n_tiled {
                    let mut za = vld3q_f32(z.add(f * 3));
                    let ca_base = cp.add((f / 4) * tile_stride);
                    let last_ic = cond_size - 1;
                    for ic in 0..last_ic {
                        let wv = vld1q_f32(w.add(ic * 3));
                        let ca = vld1q_f32(ca_base.add(ic * 4));
                        za.0 = vfmaq_laneq_f32::<0>(za.0, ca, wv);
                        za.1 = vfmaq_laneq_f32::<1>(za.1, ca, wv);
                        za.2 = vfmaq_laneq_f32::<2>(za.2, ca, wv);
                    }
                    let w01 = vld1_f32(w.add(last_ic * 3));
                    let w2 = vld1q_dup_f32(w.add(last_ic * 3 + 2));
                    let ca = vld1q_f32(ca_base.add(last_ic * 4));
                    za.0 = vfmaq_lane_f32::<0>(za.0, ca, w01);
                    za.1 = vfmaq_lane_f32::<1>(za.1, ca, w01);
                    za.2 = vfmaq_f32(za.2, ca, w2);
                    vst3q_f32(z.add(f * 3), za);
                    f += 4;
                }
            }
            f_done = n_tiled;
        } else if ch == 10 {
            // Dedicated 10-channel (4 + 4 + 2) T=4 pass — hits the CH=10 switch pedal in one pass.
            // SAFETY: `f + 4 <= n_tiled <= nf`, `z` covers `nf * 10`, `w` covers `cond_size * 10`,
            // `cond_packed` covers `n_tiled * cond_size`.
            unsafe {
                let mut f = 0usize;
                while f < n_tiled {
                    let mut a0: [float32x4_t; 4] =
                        core::array::from_fn(|j| vld1q_f32(z.add((f + j) * 10)));
                    let mut a1: [float32x4_t; 4] =
                        core::array::from_fn(|j| vld1q_f32(z.add((f + j) * 10 + 4)));
                    let mut a2: [float32x2_t; 4] =
                        core::array::from_fn(|j| vld1_f32(z.add((f + j) * 10 + 8)));
                    let c_base = cp.add((f / 4) * tile_stride);

                    for ic in 0..cond_size {
                        let cv = vld1q_f32(c_base.add(ic * 4));
                        let wp = w.add(ic * 10);
                        let w0 = vld1q_f32(wp);
                        let w1 = vld1q_f32(wp.add(4));
                        let w2 = vld1_f32(wp.add(8));
                        macro_rules! step10 {
                            ($j:literal) => {{
                                a0[$j] = vfmaq_laneq_f32::<$j>(a0[$j], w0, cv);
                                a1[$j] = vfmaq_laneq_f32::<$j>(a1[$j], w1, cv);
                                a2[$j] = vfma_laneq_f32::<$j>(a2[$j], w2, cv);
                            }};
                        }
                        step10!(0);
                        step10!(1);
                        step10!(2);
                        step10!(3);
                    }

                    for j in 0..4 {
                        let dst = z.add((f + j) * 10);
                        vst1q_f32(dst, a0[j]);
                        vst1q_f32(dst.add(4), a1[j]);
                        vst1_f32(dst.add(8), a2[j]);
                    }
                    f += 4;
                }
            }
            f_done = n_tiled;
        } else if ch == 8 {
            // T=8 8-channel pass (16 accumulators, 4.0 FMAs per load).
            let n8 = nf & !7;
            // SAFETY: `z` covers `nf * 8`, `w` covers `cond_size * 8`, `cond_packed` covers `n_tiled * cond_size`.
            unsafe {
                let mut f = 0usize;
                while f < n8 {
                    let mut a0: [float32x4_t; 8] =
                        core::array::from_fn(|j| vld1q_f32(z.add((f + j) * 8)));
                    let mut a1: [float32x4_t; 8] =
                        core::array::from_fn(|j| vld1q_f32(z.add((f + j) * 8 + 4)));
                    let ca_base = cp.add((f / 4) * tile_stride);
                    let cb_base = ca_base.add(tile_stride);

                    for ic in 0..cond_size {
                        let ca = vld1q_f32(ca_base.add(ic * 4));
                        let cb = vld1q_f32(cb_base.add(ic * 4));
                        let wp = w.add(ic * 8);
                        let w0 = vld1q_f32(wp);
                        let w1 = vld1q_f32(wp.add(4));
                        macro_rules! step8 {
                            ($j:literal, $j4:literal) => {{
                                a0[$j] = vfmaq_laneq_f32::<$j>(a0[$j], w0, ca);
                                a1[$j] = vfmaq_laneq_f32::<$j>(a1[$j], w1, ca);
                                a0[$j4] = vfmaq_laneq_f32::<$j>(a0[$j4], w0, cb);
                                a1[$j4] = vfmaq_laneq_f32::<$j>(a1[$j4], w1, cb);
                            }};
                        }
                        step8!(0, 4);
                        step8!(1, 5);
                        step8!(2, 6);
                        step8!(3, 7);
                    }

                    for j in 0..8 {
                        let dst = z.add((f + j) * 8);
                        vst1q_f32(dst, a0[j]);
                        vst1q_f32(dst.add(4), a1[j]);
                    }
                    f += 8;
                }
                while f < n_tiled {
                    let mut a0: [float32x4_t; 4] =
                        core::array::from_fn(|j| vld1q_f32(z.add((f + j) * 8)));
                    let mut a1: [float32x4_t; 4] =
                        core::array::from_fn(|j| vld1q_f32(z.add((f + j) * 8 + 4)));
                    let c_base = cp.add((f / 4) * tile_stride);
                    for ic in 0..cond_size {
                        let cv = vld1q_f32(c_base.add(ic * 4));
                        let wp = w.add(ic * 8);
                        let w0 = vld1q_f32(wp);
                        let w1 = vld1q_f32(wp.add(4));
                        macro_rules! step4 {
                            ($j:literal) => {{
                                a0[$j] = vfmaq_laneq_f32::<$j>(a0[$j], w0, cv);
                                a1[$j] = vfmaq_laneq_f32::<$j>(a1[$j], w1, cv);
                            }};
                        }
                        step4!(0);
                        step4!(1);
                        step4!(2);
                        step4!(3);
                    }
                    for j in 0..4 {
                        let dst = z.add((f + j) * 8);
                        vst1q_f32(dst, a0[j]);
                        vst1q_f32(dst.add(4), a1[j]);
                    }
                    f += 4;
                }
            }
            f_done = n_tiled;
        } else {
            // Generic T=4 packed mixin for any other width (4-wide + 2-wide + scalar).
            // SAFETY: `z` covers `nf * ch`, `w` covers `cond_size * ch`, `cond_packed` covers `n_tiled * cond_size`.
            unsafe {
                let mut f = 0usize;
                while f < n_tiled {
                    let c_base = cp.add((f / 4) * tile_stride);
                    let mut oc = 0usize;
                    while oc + 4 <= ch {
                        let mut a: [float32x4_t; 4] =
                            core::array::from_fn(|j| vld1q_f32(z.add((f + j) * ch + oc)));
                        for ic in 0..cond_size {
                            let cv = vld1q_f32(c_base.add(ic * 4));
                            let wv = vld1q_f32(w.add(ic * ch + oc));
                            a[0] = vfmaq_laneq_f32::<0>(a[0], wv, cv);
                            a[1] = vfmaq_laneq_f32::<1>(a[1], wv, cv);
                            a[2] = vfmaq_laneq_f32::<2>(a[2], wv, cv);
                            a[3] = vfmaq_laneq_f32::<3>(a[3], wv, cv);
                        }
                        for (j, &acc) in a.iter().enumerate() {
                            vst1q_f32(z.add((f + j) * ch + oc), acc);
                        }
                        oc += 4;
                    }
                    if oc + 2 <= ch {
                        let mut a: [float32x2_t; 4] =
                            core::array::from_fn(|j| vld1_f32(z.add((f + j) * ch + oc)));
                        for ic in 0..cond_size {
                            let cv = vld1q_f32(c_base.add(ic * 4));
                            let wv = vld1_f32(w.add(ic * ch + oc));
                            a[0] = vfma_laneq_f32::<0>(a[0], wv, cv);
                            a[1] = vfma_laneq_f32::<1>(a[1], wv, cv);
                            a[2] = vfma_laneq_f32::<2>(a[2], wv, cv);
                            a[3] = vfma_laneq_f32::<3>(a[3], wv, cv);
                        }
                        for (j, &acc) in a.iter().enumerate() {
                            vst1_f32(z.add((f + j) * ch + oc), acc);
                        }
                        oc += 2;
                    }
                    if oc < ch {
                        for j in 0..4 {
                            let zp = z.add((f + j) * ch + oc);
                            let mut sum = *zp;
                            let cf = c_raw.add((f + j) * cond_size);
                            for ic in 0..cond_size {
                                sum = (*w.add(ic * ch + oc)).mul_add(*cf.add(ic), sum);
                            }
                            *zp = sum;
                        }
                    }
                    f += 4;
                }
            }
            f_done = n_tiled;
        }
    }

    // Remainder frames (`f_done..nf`) or fallback when `cond_packed` was not sized.
    // SAFETY: `f < nf`, so `z` covers `(f + 1) * ch`, `c_raw` covers `(f + 1) * cond_size`,
    // and `w` covers `cond_size * ch`.
    unsafe {
        for f in f_done..nf {
            let cf = c_raw.add(f * cond_size);
            let zf = z.add(f * ch);
            let mut oc = 0usize;
            while oc + 4 <= ch {
                let mut acc = vld1q_f32(zf.add(oc));
                let mut ic = 0usize;
                while ic + 4 <= cond_size {
                    let cv = vld1q_f32(cf.add(ic));
                    acc = vfmaq_laneq_f32::<0>(acc, vld1q_f32(w.add(ic * ch + oc)), cv);
                    acc = vfmaq_laneq_f32::<1>(acc, vld1q_f32(w.add((ic + 1) * ch + oc)), cv);
                    acc = vfmaq_laneq_f32::<2>(acc, vld1q_f32(w.add((ic + 2) * ch + oc)), cv);
                    acc = vfmaq_laneq_f32::<3>(acc, vld1q_f32(w.add((ic + 3) * ch + oc)), cv);
                    ic += 4;
                }
                while ic < cond_size {
                    let cv = vld1q_dup_f32(cf.add(ic));
                    acc = vfmaq_f32(acc, vld1q_f32(w.add(ic * ch + oc)), cv);
                    ic += 1;
                }
                vst1q_f32(zf.add(oc), acc);
                oc += 4;
            }
            if oc + 2 <= ch {
                let mut acc = vld1_f32(zf.add(oc));
                let mut ic = 0usize;
                while ic + 4 <= cond_size {
                    let cv = vld1q_f32(cf.add(ic));
                    acc = vfma_laneq_f32::<0>(acc, vld1_f32(w.add(ic * ch + oc)), cv);
                    acc = vfma_laneq_f32::<1>(acc, vld1_f32(w.add((ic + 1) * ch + oc)), cv);
                    acc = vfma_laneq_f32::<2>(acc, vld1_f32(w.add((ic + 2) * ch + oc)), cv);
                    acc = vfma_laneq_f32::<3>(acc, vld1_f32(w.add((ic + 3) * ch + oc)), cv);
                    ic += 4;
                }
                while ic < cond_size {
                    let cv = vld1_dup_f32(cf.add(ic));
                    acc = vfma_f32(acc, vld1_f32(w.add(ic * ch + oc)), cv);
                    ic += 1;
                }
                vst1_f32(zf.add(oc), acc);
                oc += 2;
            }
            if oc < ch {
                let mut sum = *zf.add(oc);
                for ic in 0..cond_size {
                    sum = (*w.add(ic * ch + oc)).mul_add(*cf.add(ic), sum);
                }
                *zf.add(oc) = sum;
            }
        }
    }
}

/// Fast 16-wide NEON LeakyReLU for `0.0 <= slope <= 1.0`: `max(x, x * slope)`.
///
/// Fused precomputed FiLM (`z = z * scale + shift`) + LeakyReLU (`0.0 <= slope <= 1.0`)
/// over `nf` frames of width `ch` in a single pass over `data`.
#[target_feature(enable = "neon")]
unsafe fn film_precomputed_leaky_relu_block_neon(
    data: &mut [f32],
    scale: &[f32],
    shift: &[f32],
    nf: usize,
    ch: usize,
    slope: f32,
) {
    if nf == 0 || ch == 0 || data.len() < nf * ch || scale.len() < ch || shift.len() < ch {
        return;
    }
    let ptr = data.as_mut_ptr();
    let sc_ptr = scale.as_ptr();
    let sh_ptr = shift.as_ptr();
    let sv = vdupq_n_f32(slope);

    // SAFETY: bounds checked above (`data.len() >= nf * ch`, `scale.len() >= ch`, `shift.len() >= ch`).
    unsafe {
        if ch == 4 {
            let sc = vld1q_f32(sc_ptr);
            let sh = vld1q_f32(sh_ptr);
            let n4 = nf & !3;
            let mut f = 0usize;
            while f < n4 {
                let p0 = ptr.add(f * 4);
                let p1 = p0.add(4);
                let p2 = p0.add(8);
                let p3 = p0.add(12);
                let y0 = vfmaq_f32(sh, vld1q_f32(p0), sc);
                let y1 = vfmaq_f32(sh, vld1q_f32(p1), sc);
                let y2 = vfmaq_f32(sh, vld1q_f32(p2), sc);
                let y3 = vfmaq_f32(sh, vld1q_f32(p3), sc);
                vst1q_f32(p0, vmaxq_f32(y0, vmulq_f32(y0, sv)));
                vst1q_f32(p1, vmaxq_f32(y1, vmulq_f32(y1, sv)));
                vst1q_f32(p2, vmaxq_f32(y2, vmulq_f32(y2, sv)));
                vst1q_f32(p3, vmaxq_f32(y3, vmulq_f32(y3, sv)));
                f += 4;
            }
            for f in n4..nf {
                let p = ptr.add(f * 4);
                let y = vfmaq_f32(sh, vld1q_f32(p), sc);
                vst1q_f32(p, vmaxq_f32(y, vmulq_f32(y, sv)));
            }
        } else if ch == 3 {
            let sc0 = vdupq_n_f32(*sc_ptr);
            let sc1 = vdupq_n_f32(*sc_ptr.add(1));
            let sc2 = vdupq_n_f32(*sc_ptr.add(2));
            let sh0 = vdupq_n_f32(*sh_ptr);
            let sh1 = vdupq_n_f32(*sh_ptr.add(1));
            let sh2 = vdupq_n_f32(*sh_ptr.add(2));
            let n4 = nf & !3;
            let mut f = 0usize;
            while f < n4 {
                let p = ptr.add(f * 3);
                let mut v = vld3q_f32(p);
                v.0 = vfmaq_f32(sh0, v.0, sc0);
                v.1 = vfmaq_f32(sh1, v.1, sc1);
                v.2 = vfmaq_f32(sh2, v.2, sc2);
                v.0 = vmaxq_f32(v.0, vmulq_f32(v.0, sv));
                v.1 = vmaxq_f32(v.1, vmulq_f32(v.1, sv));
                v.2 = vmaxq_f32(v.2, vmulq_f32(v.2, sv));
                vst3q_f32(p, v);
                f += 4;
            }
            let s0 = *sc_ptr;
            let s1 = *sc_ptr.add(1);
            let s2 = *sc_ptr.add(2);
            let b0 = *sh_ptr;
            let b1 = *sh_ptr.add(1);
            let b2 = *sh_ptr.add(2);
            for f in n4..nf {
                let p = ptr.add(f * 3);
                let mut v0 = (*p).mul_add(s0, b0);
                let mut v1 = (*p.add(1)).mul_add(s1, b1);
                let mut v2 = (*p.add(2)).mul_add(s2, b2);
                if v0 < 0.0 {
                    v0 *= slope;
                }
                if v1 < 0.0 {
                    v1 *= slope;
                }
                if v2 < 0.0 {
                    v2 *= slope;
                }
                *p = v0;
                *p.add(1) = v1;
                *p.add(2) = v2;
            }
        } else if ch == 8 {
            let sc0 = vld1q_f32(sc_ptr);
            let sc1 = vld1q_f32(sc_ptr.add(4));
            let sh0 = vld1q_f32(sh_ptr);
            let sh1 = vld1q_f32(sh_ptr.add(4));
            for f in 0..nf {
                let p = ptr.add(f * 8);
                let y0 = vfmaq_f32(sh0, vld1q_f32(p), sc0);
                let y1 = vfmaq_f32(sh1, vld1q_f32(p.add(4)), sc1);
                vst1q_f32(p, vmaxq_f32(y0, vmulq_f32(y0, sv)));
                vst1q_f32(p.add(4), vmaxq_f32(y1, vmulq_f32(y1, sv)));
            }
        } else {
            for f in 0..nf {
                let p = ptr.add(f * ch);
                let mut c = 0usize;
                while c + 4 <= ch {
                    let y = vfmaq_f32(
                        vld1q_f32(sh_ptr.add(c)),
                        vld1q_f32(p.add(c)),
                        vld1q_f32(sc_ptr.add(c)),
                    );
                    vst1q_f32(p.add(c), vmaxq_f32(y, vmulq_f32(y, sv)));
                    c += 4;
                }
                while c < ch {
                    let mut y = (*p.add(c)).mul_add(*sc_ptr.add(c), *sh_ptr.add(c));
                    if y < 0.0 {
                        y *= slope;
                    }
                    *p.add(c) = y;
                    c += 1;
                }
            }
        }
    }
}

/// Exact for all finite `f32` values (`x >= 0 => x >= x*slope`; `x < 0 => x*slope > x`),
/// using 2 NEON instructions (`fmul` + `fmax`) per 4 lanes with 4× unrolling.
#[target_feature(enable = "neon")]
unsafe fn leaky_relu_block_neon(data: &mut [f32], slope: f32) {
    let len = data.len();
    let ptr = data.as_mut_ptr();
    let sv = vdupq_n_f32(slope);
    let mut i = 0usize;
    // SAFETY: loop bounds guarantee `i + 16 <= len` and `i + 4 <= len`.
    unsafe {
        while i + 16 <= len {
            let x0 = vld1q_f32(ptr.add(i));
            let x1 = vld1q_f32(ptr.add(i + 4));
            let x2 = vld1q_f32(ptr.add(i + 8));
            let x3 = vld1q_f32(ptr.add(i + 12));
            let y0 = vmaxq_f32(x0, vmulq_f32(x0, sv));
            let y1 = vmaxq_f32(x1, vmulq_f32(x1, sv));
            let y2 = vmaxq_f32(x2, vmulq_f32(x2, sv));
            let y3 = vmaxq_f32(x3, vmulq_f32(x3, sv));
            vst1q_f32(ptr.add(i), y0);
            vst1q_f32(ptr.add(i + 4), y1);
            vst1q_f32(ptr.add(i + 8), y2);
            vst1q_f32(ptr.add(i + 12), y3);
            i += 16;
        }
        while i + 4 <= len {
            let x = vld1q_f32(ptr.add(i));
            vst1q_f32(ptr.add(i), vmaxq_f32(x, vmulq_f32(x, sv)));
            i += 4;
        }
    }
    for v in &mut data[i..] {
        if *v < 0.0 {
            *v *= slope;
        }
    }
}

/// Contiguous 16-wide NEON slice addition: `dst[i] += src[i]`.
#[target_feature(enable = "neon")]
unsafe fn add_slice_neon(dst: &mut [f32], src: &[f32]) {
    let len = dst.len().min(src.len());
    let dp = dst.as_mut_ptr();
    let sp = src.as_ptr();
    let mut i = 0usize;
    // SAFETY: loop bounds keep every 16- and 4-lane access within `len`.
    unsafe {
        while i + 16 <= len {
            let d0 = vld1q_f32(dp.add(i));
            let s0 = vld1q_f32(sp.add(i));
            let d1 = vld1q_f32(dp.add(i + 4));
            let s1 = vld1q_f32(sp.add(i + 4));
            let d2 = vld1q_f32(dp.add(i + 8));
            let s2 = vld1q_f32(sp.add(i + 8));
            let d3 = vld1q_f32(dp.add(i + 12));
            let s3 = vld1q_f32(sp.add(i + 12));
            vst1q_f32(dp.add(i), vaddq_f32(d0, s0));
            vst1q_f32(dp.add(i + 4), vaddq_f32(d1, s1));
            vst1q_f32(dp.add(i + 8), vaddq_f32(d2, s2));
            vst1q_f32(dp.add(i + 12), vaddq_f32(d3, s3));
            i += 16;
        }
        while i + 4 <= len {
            vst1q_f32(
                dp.add(i),
                vaddq_f32(vld1q_f32(dp.add(i)), vld1q_f32(sp.add(i))),
            );
            i += 4;
        }
    }
    for j in i..len {
        dst[j] += src[j];
    }
}

/// Frame-batched dense L1x1 residual accumulation directly into `layer_in`:
/// `layer_in[f][oc] += l1x1_b[oc] + sum_ic z_block[f][ic] * l1x1_w[ic * ch + oc]`.
#[target_feature(enable = "neon")]
unsafe fn l1x1_residual_block_neon(
    z_block: &[f32],
    l1x1_w: &[f32],
    l1x1_b: &[f32],
    layer_in: &mut [f32],
    nf: usize,
    bottleneck: usize,
    channels: usize,
) {
    let z = z_block.as_ptr();
    let w = l1x1_w.as_ptr();
    let b = l1x1_b.as_ptr();
    let lin = layer_in.as_mut_ptr();

    if channels == 3 && bottleneck == 3 {
        // 3x3 L1x1 via `vld3q_f32` / `vst3q_f32` — all weight rows stay in registers
        // across the entire chunk (9 FMAs per 4 frames, zero weight reloads).
        let n8 = nf & !7;
        let n4 = nf & !3;
        // SAFETY: `channels == bottleneck == 3`, `l1x1_w` has 9 floats, `l1x1_b` has 3 floats,
        // `z` and `lin` each have `nf * 3` floats.
        unsafe {
            let b0 = vdupq_n_f32(*b);
            let b1 = vdupq_n_f32(*b.add(1));
            let b2 = vdupq_n_f32(*b.add(2));
            let w0_arr = [*w, *w.add(1), *w.add(2), 0.0];
            let w1_arr = [*w.add(3), *w.add(4), *w.add(5), 0.0];
            let w2_arr = [*w.add(6), *w.add(7), *w.add(8), 0.0];
            let w0 = vld1q_f32(w0_arr.as_ptr());
            let w1 = vld1q_f32(w1_arr.as_ptr());
            let w2 = vld1q_f32(w2_arr.as_ptr());

            let mut f = 0usize;
            while f < n8 {
                let za = vld3q_f32(z.add(f * 3));
                let zb = vld3q_f32(z.add((f + 4) * 3));
                let mut la = vld3q_f32(lin.add(f * 3));
                let mut lb = vld3q_f32(lin.add((f + 4) * 3));

                let mut a0 = vfmaq_laneq_f32::<0>(b0, za.0, w0);
                let mut a1 = vfmaq_laneq_f32::<1>(b1, za.0, w0);
                let mut a2 = vfmaq_laneq_f32::<2>(b2, za.0, w0);
                let mut c0 = vfmaq_laneq_f32::<0>(b0, zb.0, w0);
                let mut c1 = vfmaq_laneq_f32::<1>(b1, zb.0, w0);
                let mut c2 = vfmaq_laneq_f32::<2>(b2, zb.0, w0);

                a0 = vfmaq_laneq_f32::<0>(a0, za.1, w1);
                a1 = vfmaq_laneq_f32::<1>(a1, za.1, w1);
                a2 = vfmaq_laneq_f32::<2>(a2, za.1, w1);
                c0 = vfmaq_laneq_f32::<0>(c0, zb.1, w1);
                c1 = vfmaq_laneq_f32::<1>(c1, zb.1, w1);
                c2 = vfmaq_laneq_f32::<2>(c2, zb.1, w1);

                a0 = vfmaq_laneq_f32::<0>(a0, za.2, w2);
                a1 = vfmaq_laneq_f32::<1>(a1, za.2, w2);
                a2 = vfmaq_laneq_f32::<2>(a2, za.2, w2);
                c0 = vfmaq_laneq_f32::<0>(c0, zb.2, w2);
                c1 = vfmaq_laneq_f32::<1>(c1, zb.2, w2);
                c2 = vfmaq_laneq_f32::<2>(c2, zb.2, w2);

                la.0 = vaddq_f32(la.0, a0);
                la.1 = vaddq_f32(la.1, a1);
                la.2 = vaddq_f32(la.2, a2);
                lb.0 = vaddq_f32(lb.0, c0);
                lb.1 = vaddq_f32(lb.1, c1);
                lb.2 = vaddq_f32(lb.2, c2);

                vst3q_f32(lin.add(f * 3), la);
                vst3q_f32(lin.add((f + 4) * 3), lb);
                f += 8;
            }
            while f < n4 {
                let za = vld3q_f32(z.add(f * 3));
                let mut la = vld3q_f32(lin.add(f * 3));
                let a0 = vfmaq_laneq_f32::<0>(
                    vfmaq_laneq_f32::<0>(vfmaq_laneq_f32::<0>(b0, za.0, w0), za.1, w1),
                    za.2,
                    w2,
                );
                let a1 = vfmaq_laneq_f32::<1>(
                    vfmaq_laneq_f32::<1>(vfmaq_laneq_f32::<1>(b1, za.0, w0), za.1, w1),
                    za.2,
                    w2,
                );
                let a2 = vfmaq_laneq_f32::<2>(
                    vfmaq_laneq_f32::<2>(vfmaq_laneq_f32::<2>(b2, za.0, w0), za.1, w1),
                    za.2,
                    w2,
                );
                la.0 = vaddq_f32(la.0, a0);
                la.1 = vaddq_f32(la.1, a1);
                la.2 = vaddq_f32(la.2, a2);
                vst3q_f32(lin.add(f * 3), la);
                f += 4;
            }
            for f in n4..nf {
                let z0 = *z.add(f * 3);
                let z1 = *z.add(f * 3 + 1);
                let z2 = *z.add(f * 3 + 2);
                for oc in 0..3 {
                    let sum = (*w.add(6 + oc)).mul_add(
                        z2,
                        (*w.add(3 + oc)).mul_add(z1, (*w.add(oc)).mul_add(z0, *b.add(oc))),
                    );
                    *lin.add(f * 3 + oc) += sum;
                }
            }
        }
        return;
    }

    if channels == 4 && bottleneck == 4 {
        // Dedicated 4x4 L1x1 T=8 kernel: hoists all 4 weight rows and bias once per chunk.
        let n8 = nf & !7;
        let n4 = nf & !3;
        // SAFETY: `channels == bottleneck == 4`, `l1x1_w` has 16 floats, `l1x1_b` has 4 floats,
        // `z` and `lin` each cover `nf * 4` floats.
        unsafe {
            let bv = vld1q_f32(b);
            let w0 = vld1q_f32(w);
            let w1 = vld1q_f32(w.add(4));
            let w2 = vld1q_f32(w.add(8));
            let w3 = vld1q_f32(w.add(12));

            let mut f = 0usize;
            while f < n8 {
                let zb = z.add(f * 4);
                let lb = lin.add(f * 4);
                let z0 = vld1q_f32(zb);
                let z1 = vld1q_f32(zb.add(4));
                let z2 = vld1q_f32(zb.add(8));
                let z3 = vld1q_f32(zb.add(12));
                let z4 = vld1q_f32(zb.add(16));
                let z5 = vld1q_f32(zb.add(20));
                let z6 = vld1q_f32(zb.add(24));
                let z7 = vld1q_f32(zb.add(28));

                macro_rules! l1x1_frame4 {
                    ($zv:expr, $lp:expr) => {{
                        let mut a = vfmaq_laneq_f32::<0>(bv, w0, $zv);
                        a = vfmaq_laneq_f32::<1>(a, w1, $zv);
                        a = vfmaq_laneq_f32::<2>(a, w2, $zv);
                        a = vfmaq_laneq_f32::<3>(a, w3, $zv);
                        vst1q_f32($lp, vaddq_f32(vld1q_f32($lp), a));
                    }};
                }
                l1x1_frame4!(z0, lb);
                l1x1_frame4!(z1, lb.add(4));
                l1x1_frame4!(z2, lb.add(8));
                l1x1_frame4!(z3, lb.add(12));
                l1x1_frame4!(z4, lb.add(16));
                l1x1_frame4!(z5, lb.add(20));
                l1x1_frame4!(z6, lb.add(24));
                l1x1_frame4!(z7, lb.add(28));
                f += 8;
            }
            while f < n4 {
                let zb = z.add(f * 4);
                let lb = lin.add(f * 4);
                for j in 0..4 {
                    let zv = vld1q_f32(zb.add(j * 4));
                    let mut a = vfmaq_laneq_f32::<0>(bv, w0, zv);
                    a = vfmaq_laneq_f32::<1>(a, w1, zv);
                    a = vfmaq_laneq_f32::<2>(a, w2, zv);
                    a = vfmaq_laneq_f32::<3>(a, w3, zv);
                    let lp = lb.add(j * 4);
                    vst1q_f32(lp, vaddq_f32(vld1q_f32(lp), a));
                }
                f += 4;
            }
            for f in n4..nf {
                let zv = vld1q_f32(z.add(f * 4));
                let mut a = vfmaq_laneq_f32::<0>(bv, w0, zv);
                a = vfmaq_laneq_f32::<1>(a, w1, zv);
                a = vfmaq_laneq_f32::<2>(a, w2, zv);
                a = vfmaq_laneq_f32::<3>(a, w3, zv);
                let lp = lin.add(f * 4);
                vst1q_f32(lp, vaddq_f32(vld1q_f32(lp), a));
            }
        }
        return;
    }

    if channels == 10 && bottleneck == 10 {
        // Dedicated 10x10 L1x1 T=6 + T=4 kernel (4 + 4 + 2 output split, 27 V regs, zero spills).
        // SAFETY: `channels == bottleneck == 10`, `l1x1_w` has 100 floats, `l1x1_b` has 10 floats,
        // `z` and `lin` each have `nf * 10` floats.
        unsafe {
            let b0 = vld1q_f32(b);
            let b1 = vld1q_f32(b.add(4));
            let b2 = vld1_f32(b.add(8));

            let mut f = 0usize;
            while f + 6 <= nf {
                let mut a0 = [b0; 6];
                let mut a1 = [b1; 6];
                let mut a2 = [b2; 6];
                let zb = z.add(f * 10);

                // ic = 0..4 and 4..8 via 4-wide vector loads.
                for ic_base in [0usize, 4usize] {
                    let h: [float32x4_t; 6] = [
                        vld1q_f32(zb.add(ic_base)),
                        vld1q_f32(zb.add(10 + ic_base)),
                        vld1q_f32(zb.add(20 + ic_base)),
                        vld1q_f32(zb.add(30 + ic_base)),
                        vld1q_f32(zb.add(40 + ic_base)),
                        vld1q_f32(zb.add(50 + ic_base)),
                    ];
                    macro_rules! step_q6 {
                        ($lane:literal) => {{
                            let wp = w.add((ic_base + $lane) * 10);
                            let w0 = vld1q_f32(wp);
                            let w1 = vld1q_f32(wp.add(4));
                            let w2 = vld1_f32(wp.add(8));
                            for j in 0..6 {
                                a0[j] = vfmaq_laneq_f32::<$lane>(a0[j], w0, h[j]);
                                a1[j] = vfmaq_laneq_f32::<$lane>(a1[j], w1, h[j]);
                                a2[j] = vfma_laneq_f32::<$lane>(a2[j], w2, h[j]);
                            }
                        }};
                    }
                    step_q6!(0);
                    step_q6!(1);
                    step_q6!(2);
                    step_q6!(3);
                }
                // ic = 8..10 via 2-wide vector loads.
                {
                    let h: [float32x2_t; 6] = [
                        vld1_f32(zb.add(8)),
                        vld1_f32(zb.add(18)),
                        vld1_f32(zb.add(28)),
                        vld1_f32(zb.add(38)),
                        vld1_f32(zb.add(48)),
                        vld1_f32(zb.add(58)),
                    ];
                    macro_rules! step_d6 {
                        ($lane:literal) => {{
                            let wp = w.add((8 + $lane) * 10);
                            let w0 = vld1q_f32(wp);
                            let w1 = vld1q_f32(wp.add(4));
                            let w2 = vld1_f32(wp.add(8));
                            for j in 0..6 {
                                a0[j] = vfmaq_lane_f32::<$lane>(a0[j], w0, h[j]);
                                a1[j] = vfmaq_lane_f32::<$lane>(a1[j], w1, h[j]);
                                a2[j] = vfma_lane_f32::<$lane>(a2[j], w2, h[j]);
                            }
                        }};
                    }
                    step_d6!(0);
                    step_d6!(1);
                }

                for j in 0..6 {
                    let dst = lin.add((f + j) * 10);
                    vst1q_f32(dst, vaddq_f32(vld1q_f32(dst), a0[j]));
                    vst1q_f32(dst.add(4), vaddq_f32(vld1q_f32(dst.add(4)), a1[j]));
                    vst1_f32(dst.add(8), vadd_f32(vld1_f32(dst.add(8)), a2[j]));
                }
                f += 6;
            }
            if f + 4 <= nf {
                let mut a0 = [b0; 4];
                let mut a1 = [b1; 4];
                let mut a2 = [b2; 4];
                let zb = z.add(f * 10);

                for ic_base in [0usize, 4usize] {
                    let h: [float32x4_t; 4] = [
                        vld1q_f32(zb.add(ic_base)),
                        vld1q_f32(zb.add(10 + ic_base)),
                        vld1q_f32(zb.add(20 + ic_base)),
                        vld1q_f32(zb.add(30 + ic_base)),
                    ];
                    macro_rules! step_q {
                        ($lane:literal) => {{
                            let wp = w.add((ic_base + $lane) * 10);
                            let w0 = vld1q_f32(wp);
                            let w1 = vld1q_f32(wp.add(4));
                            let w2 = vld1_f32(wp.add(8));
                            for j in 0..4 {
                                a0[j] = vfmaq_laneq_f32::<$lane>(a0[j], w0, h[j]);
                                a1[j] = vfmaq_laneq_f32::<$lane>(a1[j], w1, h[j]);
                                a2[j] = vfma_laneq_f32::<$lane>(a2[j], w2, h[j]);
                            }
                        }};
                    }
                    step_q!(0);
                    step_q!(1);
                    step_q!(2);
                    step_q!(3);
                }
                {
                    let h: [float32x2_t; 4] = [
                        vld1_f32(zb.add(8)),
                        vld1_f32(zb.add(18)),
                        vld1_f32(zb.add(28)),
                        vld1_f32(zb.add(38)),
                    ];
                    macro_rules! step_d {
                        ($lane:literal) => {{
                            let wp = w.add((8 + $lane) * 10);
                            let w0 = vld1q_f32(wp);
                            let w1 = vld1q_f32(wp.add(4));
                            let w2 = vld1_f32(wp.add(8));
                            for j in 0..4 {
                                a0[j] = vfmaq_lane_f32::<$lane>(a0[j], w0, h[j]);
                                a1[j] = vfmaq_lane_f32::<$lane>(a1[j], w1, h[j]);
                                a2[j] = vfma_lane_f32::<$lane>(a2[j], w2, h[j]);
                            }
                        }};
                    }
                    step_d!(0);
                    step_d!(1);
                }

                for j in 0..4 {
                    let dst = lin.add((f + j) * 10);
                    vst1q_f32(dst, vaddq_f32(vld1q_f32(dst), a0[j]));
                    vst1q_f32(dst.add(4), vaddq_f32(vld1q_f32(dst.add(4)), a1[j]));
                    vst1_f32(dst.add(8), vadd_f32(vld1_f32(dst.add(8)), a2[j]));
                }
                f += 4;
            }
            for f in f..nf {
                let mut a0 = b0;
                let mut a1 = b1;
                let mut a2 = b2;
                let zb = z.add(f * 10);
                for ic_base in [0usize, 4usize] {
                    let h = vld1q_f32(zb.add(ic_base));
                    macro_rules! step1 {
                        ($lane:literal) => {{
                            let wp = w.add((ic_base + $lane) * 10);
                            a0 = vfmaq_laneq_f32::<$lane>(a0, vld1q_f32(wp), h);
                            a1 = vfmaq_laneq_f32::<$lane>(a1, vld1q_f32(wp.add(4)), h);
                            a2 = vfma_laneq_f32::<$lane>(a2, vld1_f32(wp.add(8)), h);
                        }};
                    }
                    step1!(0);
                    step1!(1);
                    step1!(2);
                    step1!(3);
                }
                let h2 = vld1_f32(zb.add(8));
                let wp8 = w.add(80);
                a0 = vfmaq_lane_f32::<0>(a0, vld1q_f32(wp8), h2);
                a1 = vfmaq_lane_f32::<0>(a1, vld1q_f32(wp8.add(4)), h2);
                a2 = vfma_lane_f32::<0>(a2, vld1_f32(wp8.add(8)), h2);
                let wp9 = w.add(90);
                a0 = vfmaq_lane_f32::<1>(a0, vld1q_f32(wp9), h2);
                a1 = vfmaq_lane_f32::<1>(a1, vld1q_f32(wp9.add(4)), h2);
                a2 = vfma_lane_f32::<1>(a2, vld1_f32(wp9.add(8)), h2);

                let dst = lin.add(f * 10);
                vst1q_f32(dst, vaddq_f32(vld1q_f32(dst), a0));
                vst1q_f32(dst.add(4), vaddq_f32(vld1q_f32(dst.add(4)), a1));
                vst1_f32(dst.add(8), vadd_f32(vld1_f32(dst.add(8)), a2));
            }
        }
        return;
    }

    if channels == 8 {
        // Dedicated 8-channel T=8 L1x1 kernel (16 accumulators, zero spills).
        let n8 = nf & !7;
        // SAFETY: `channels == 8`, `l1x1_w` covers `bottleneck * 8`, `l1x1_b` covers `8`,
        // `z` covers `nf * bottleneck`, `lin` covers `nf * 8`.
        unsafe {
            let b0 = vld1q_f32(b);
            let b1 = vld1q_f32(b.add(4));
            let mut f = 0usize;
            while f < n8 {
                let mut a0 = [b0; 8];
                let mut a1 = [b1; 8];
                let zb = z.add(f * bottleneck);
                let mut ic = 0usize;
                while ic + 4 <= bottleneck {
                    let h: [float32x4_t; 8] =
                        core::array::from_fn(|j| vld1q_f32(zb.add(j * bottleneck + ic)));
                    macro_rules! step_q {
                        ($lane:literal) => {{
                            let wp = w.add((ic + $lane) * 8);
                            let w0 = vld1q_f32(wp);
                            let w1 = vld1q_f32(wp.add(4));
                            for j in 0..8 {
                                a0[j] = vfmaq_laneq_f32::<$lane>(a0[j], w0, h[j]);
                                a1[j] = vfmaq_laneq_f32::<$lane>(a1[j], w1, h[j]);
                            }
                        }};
                    }
                    step_q!(0);
                    step_q!(1);
                    step_q!(2);
                    step_q!(3);
                    ic += 4;
                }
                if ic + 2 <= bottleneck {
                    let h: [float32x2_t; 8] =
                        core::array::from_fn(|j| vld1_f32(zb.add(j * bottleneck + ic)));
                    macro_rules! step_d {
                        ($lane:literal) => {{
                            let wp = w.add((ic + $lane) * 8);
                            let w0 = vld1q_f32(wp);
                            let w1 = vld1q_f32(wp.add(4));
                            for j in 0..8 {
                                a0[j] = vfmaq_lane_f32::<$lane>(a0[j], w0, h[j]);
                                a1[j] = vfmaq_lane_f32::<$lane>(a1[j], w1, h[j]);
                            }
                        }};
                    }
                    step_d!(0);
                    step_d!(1);
                    ic += 2;
                }
                if ic < bottleneck {
                    let wp = w.add(ic * 8);
                    let w0 = vld1q_f32(wp);
                    let w1 = vld1q_f32(wp.add(4));
                    for j in 0..8 {
                        let hv = vld1q_dup_f32(zb.add(j * bottleneck + ic));
                        a0[j] = vfmaq_f32(a0[j], w0, hv);
                        a1[j] = vfmaq_f32(a1[j], w1, hv);
                    }
                }
                for j in 0..8 {
                    let dst = lin.add((f + j) * 8);
                    vst1q_f32(dst, vaddq_f32(vld1q_f32(dst), a0[j]));
                    vst1q_f32(dst.add(4), vaddq_f32(vld1q_f32(dst.add(4)), a1[j]));
                }
                f += 8;
            }
            for f in n8..nf {
                let mut a0 = b0;
                let mut a1 = b1;
                let zb = z.add(f * bottleneck);
                let mut ic = 0usize;
                while ic + 4 <= bottleneck {
                    let h = vld1q_f32(zb.add(ic));
                    macro_rules! step1 {
                        ($lane:literal) => {{
                            let wp = w.add((ic + $lane) * 8);
                            a0 = vfmaq_laneq_f32::<$lane>(a0, vld1q_f32(wp), h);
                            a1 = vfmaq_laneq_f32::<$lane>(a1, vld1q_f32(wp.add(4)), h);
                        }};
                    }
                    step1!(0);
                    step1!(1);
                    step1!(2);
                    step1!(3);
                    ic += 4;
                }
                while ic < bottleneck {
                    let hv = vld1q_dup_f32(zb.add(ic));
                    let wp = w.add(ic * 8);
                    a0 = vfmaq_f32(a0, vld1q_f32(wp), hv);
                    a1 = vfmaq_f32(a1, vld1q_f32(wp.add(4)), hv);
                    ic += 1;
                }
                let dst = lin.add(f * 8);
                vst1q_f32(dst, vaddq_f32(vld1q_f32(dst), a0));
                vst1q_f32(dst.add(4), vaddq_f32(vld1q_f32(dst.add(4)), a1));
            }
        }
        return;
    }

    // Generic T=4 L1x1 for arbitrary `(bottleneck, channels)`.
    let n4 = nf & !3;
    // SAFETY: caller verified `z_block`, `l1x1_w`, `l1x1_b`, and `layer_in` extents.
    unsafe {
        let mut f = 0usize;
        while f < n4 {
            let zb = z.add(f * bottleneck);
            let mut oc = 0usize;
            while oc + 4 <= channels {
                let bv = vld1q_f32(b.add(oc));
                let mut a = [bv; 4];
                let mut ic = 0usize;
                while ic + 4 <= bottleneck {
                    let h: [float32x4_t; 4] =
                        core::array::from_fn(|j| vld1q_f32(zb.add(j * bottleneck + ic)));
                    macro_rules! step_q {
                        ($lane:literal) => {{
                            let wv = vld1q_f32(w.add((ic + $lane) * channels + oc));
                            for j in 0..4 {
                                a[j] = vfmaq_laneq_f32::<$lane>(a[j], wv, h[j]);
                            }
                        }};
                    }
                    step_q!(0);
                    step_q!(1);
                    step_q!(2);
                    step_q!(3);
                    ic += 4;
                }
                if ic + 2 <= bottleneck {
                    let h: [float32x2_t; 4] =
                        core::array::from_fn(|j| vld1_f32(zb.add(j * bottleneck + ic)));
                    let w0 = vld1q_f32(w.add(ic * channels + oc));
                    let w1 = vld1q_f32(w.add((ic + 1) * channels + oc));
                    for j in 0..4 {
                        a[j] = vfmaq_lane_f32::<0>(a[j], w0, h[j]);
                        a[j] = vfmaq_lane_f32::<1>(a[j], w1, h[j]);
                    }
                    ic += 2;
                }
                if ic < bottleneck {
                    let wv = vld1q_f32(w.add(ic * channels + oc));
                    for (j, acc) in a.iter_mut().enumerate() {
                        *acc = vfmaq_f32(*acc, wv, vld1q_dup_f32(zb.add(j * bottleneck + ic)));
                    }
                }
                for (j, &acc) in a.iter().enumerate() {
                    let dst = lin.add((f + j) * channels + oc);
                    vst1q_f32(dst, vaddq_f32(vld1q_f32(dst), acc));
                }
                oc += 4;
            }
            if oc + 2 <= channels {
                let bv = vld1_f32(b.add(oc));
                let mut a = [bv; 4];
                let mut ic = 0usize;
                while ic + 4 <= bottleneck {
                    let h: [float32x4_t; 4] =
                        core::array::from_fn(|j| vld1q_f32(zb.add(j * bottleneck + ic)));
                    macro_rules! step_q2 {
                        ($lane:literal) => {{
                            let wv = vld1_f32(w.add((ic + $lane) * channels + oc));
                            for j in 0..4 {
                                a[j] = vfma_laneq_f32::<$lane>(a[j], wv, h[j]);
                            }
                        }};
                    }
                    step_q2!(0);
                    step_q2!(1);
                    step_q2!(2);
                    step_q2!(3);
                    ic += 4;
                }
                while ic < bottleneck {
                    let wv = vld1_f32(w.add(ic * channels + oc));
                    for (j, acc) in a.iter_mut().enumerate() {
                        *acc = vfma_f32(*acc, wv, vld1_dup_f32(zb.add(j * bottleneck + ic)));
                    }
                    ic += 1;
                }
                for (j, &acc) in a.iter().enumerate() {
                    let dst = lin.add((f + j) * channels + oc);
                    vst1_f32(dst, vadd_f32(vld1_f32(dst), acc));
                }
                oc += 2;
            }
            if oc < channels {
                let bs = *b.add(oc);
                for j in 0..4 {
                    let mut sum = bs;
                    let zf = zb.add(j * bottleneck);
                    for ic in 0..bottleneck {
                        sum = (*w.add(ic * channels + oc)).mul_add(*zf.add(ic), sum);
                    }
                    *lin.add((f + j) * channels + oc) += sum;
                }
            }
            f += 4;
        }
        for f in n4..nf {
            let zf = z.add(f * bottleneck);
            let lf = lin.add(f * channels);
            let mut oc = 0usize;
            while oc + 4 <= channels {
                let mut acc = vld1q_f32(b.add(oc));
                for ic in 0..bottleneck {
                    acc = vfmaq_f32(
                        acc,
                        vld1q_f32(w.add(ic * channels + oc)),
                        vld1q_dup_f32(zf.add(ic)),
                    );
                }
                vst1q_f32(lf.add(oc), vaddq_f32(vld1q_f32(lf.add(oc)), acc));
                oc += 4;
            }
            while oc < channels {
                let mut sum = *b.add(oc);
                for ic in 0..bottleneck {
                    sum = (*w.add(ic * channels + oc)).mul_add(*zf.add(ic), sum);
                }
                *lf.add(oc) += sum;
                oc += 1;
            }
        }
    }
}
