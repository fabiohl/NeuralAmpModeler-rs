// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Fábio Henrique de Lima Silva (fhl.bsb@gmail.com) All rights reserved.

use core::arch::aarch64::{
    vld1q_f32, vreinterpretq_f32_f64, vreinterpretq_f64_f32, vst1q_f32, vtrn1q_f32, vtrn1q_f64,
    vtrn2q_f32, vtrn2q_f64,
};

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
