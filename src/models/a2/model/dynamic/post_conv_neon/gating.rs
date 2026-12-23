// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Fábio Henrique de Lima Silva (fhl.bsb@gmail.com) All rights reserved.

use core::arch::aarch64::{
    float32x4_t, vdupq_n_f32, vfmaq_f32, vld1q_f32, vmaxq_f32, vminq_f32, vmulq_f32, vst1q_f32,
    vsubq_f32,
};

use crate::math::common::SimdMath;
use crate::models::a2::activations::ActivationType;
use crate::models::a2::gating::{BlendingActivationConfig, GatingActivationConfig};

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
pub(super) unsafe fn gating_compact_block_neon<M: SimdMath>(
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
pub(super) unsafe fn blending_compact_block_neon<M: SimdMath>(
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
