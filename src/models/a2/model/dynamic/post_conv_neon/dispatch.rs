// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Fábio Henrique de Lima Silva (fhl.bsb@gmail.com) All rights reserved.

use crate::math::common::SimdMath;
use crate::models::a2::activations::ActivationType;
use crate::models::a2::gating::{BlendingActivationConfig, GatingActivationConfig};
use crate::models::a2::layer::A2Layer;

use super::film_activation::{film_precomputed_leaky_relu_block_neon, leaky_relu_block_neon};
use super::gating::{blending_compact_block_neon, gating_compact_block_neon};
use super::l1x1::{add_slice_neon, l1x1_residual_block_neon};
use super::mixin::mixin_block_neon;
use super::post_conv::{
    fused_mixin_leaky_head_ch10_neon, fused_post_conv_ch3_neon, fused_post_conv_ch8_neon,
};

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
