// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Fábio Henrique de Lima Silva (fhl.bsb@gmail.com) All rights reserved.

//! WaveNet A2 static model — processing methods.
//!
//! ## Block Size Contract
//!
//! Any input size is processed in full: processing is internally chunked into
//! sub-blocks of ≤ `WAVENET_MAX_NUM_FRAMES` (64), matching the kernel scratch
//! buffer capacity and `MirroredBuffer` / `head_accum` ring margins.
//!
//! The `dispatch_simd!` macro evaluates `M::ISA` (compile-time constant
//! through the `SimdMath` trait) to monomorphize the full forward pass,
//! eliminating per-frame `is_x86_feature_detected` branches and the dynamic
//! read of `SIMD_MATH` in the inner loop.

use crate::math::common::SimdMath;
use crate::models::wavenet::common::WAVENET_MAX_NUM_FRAMES;

use super::super::super::params::{A2_HEAD_KERNEL_SIZE, A2_NUM_LAYERS};
use super::WaveNetA2;

impl<const CH: usize> WaveNetA2<CH> {
    /// Full forward pass through the A2 model.
    ///
    /// Processes `input` samples and writes to `output`.
    /// Requires layers to be populated via `set_weights`.
    /// Outputs silence until weights are loaded.
    ///
    /// ## Ring buffer architecture
    ///
    /// Layer history uses `MirroredBuffer<f32>` with power-of-2 sizes.
    /// Writes go to unmasked positions in the 2× virtual mapping; reads are
    /// branchless because the mirror maps `[S, 2S)` → `[0, S)`. When
    /// `buffer_start` approaches the 2× boundary, it rewinds by subtracting
    /// `ring_size`. No `copy_within` / memmove on the hot path.
    ///
    /// Head accumulator uses a plain `AlignedVec` with pow2 mask (`& ring_mask`).
    /// A pre-write memmove preserves `K-1` tail samples when the ring is about
    /// to overflow, keeping the write-positions unmasked for vectorized stores.
    pub fn process(&mut self, input: &[f32], output: &mut [f32]) {
        // SAFETY: `dispatch_simd!` dispatches on runtime CPUID feature checks to a
        // matching `#[target_feature]` backend; `input`/`output` are the same valid
        // slices passed to this safe wrapper.
        unsafe {
            crate::math::common::dispatch_simd!(self, process_internal, input, output);
        }
    }

    /// Monomorphized inner loop — see [`process`](Self::process) for contract.
    #[inline(always)]
    unsafe fn process_internal<M: SimdMath>(&mut self, input: &[f32], output: &mut [f32]) {
        let total = input.len().min(output.len());
        if total == 0 {
            return;
        }

        if self.layers.is_empty() {
            output[..total].fill(0.0);
            self.head_write_pos = (self.head_write_pos + total) & self.head_ring_mask;
            return;
        }
        if self.head_conv.is_none() {
            output[..total].fill(0.0);
        }

        let mut pos = 0;
        while pos < total {
            let nf = (total - pos).min(WAVENET_MAX_NUM_FRAMES);

            self.rechannel_prescale(input, pos, nf);
            let head_wp = self.advance_head_ring(nf);

            for li in 0..A2_NUM_LAYERS {
                // SAFETY: `layer_forward_dispatch` is an `unsafe fn`; its documented
                // preconditions hold: `li < A2_NUM_LAYERS` (loop bound) and `nf` frames
                // of valid data at `input[pos..pos+nf]` (chunked so `pos + nf <= nf_total`).
                unsafe {
                    self.layer_forward_dispatch::<M>(li, nf, input, pos, head_wp);
                }
            }

            self.head_finalize(head_wp, nf, &mut output[pos..pos + nf]);
            pos += nf;
        }
    }

    /// Phase 0: input rechannel pre-scaling — `input × rechannel_w_f32 → layer_in`.
    #[inline(always)]
    fn rechannel_prescale(&mut self, input: &[f32], pos: usize, nf: usize) {
        #[cfg(target_arch = "aarch64")]
        {
            use core::arch::aarch64::{
                float32x4x3_t, vdupq_n_f32, vld1q_f32, vmulq_f32, vmulq_laneq_f32, vst1q_f32,
                vst3q_f32,
            };
            if CH == 8
                && self.rechannel_w_f32.len() >= 8
                && self.layer_in.len() >= nf * 8
                && pos + nf <= input.len()
            {
                // SAFETY: all slice lengths are validated above; NEON is baseline on aarch64.
                unsafe {
                    let rw0 = vld1q_f32(self.rechannel_w_f32.as_ptr());
                    let rw1 = vld1q_f32(self.rechannel_w_f32.as_ptr().add(4));
                    let in_ptr = input.as_ptr().add(pos);
                    let out_ptr = self.layer_in.as_mut_ptr();
                    let n4 = nf & !3;
                    let mut f = 0usize;
                    while f < n4 {
                        let xv = vld1q_f32(in_ptr.add(f));
                        let op = out_ptr.add(f * 8);
                        vst1q_f32(op, vmulq_laneq_f32::<0>(rw0, xv));
                        vst1q_f32(op.add(4), vmulq_laneq_f32::<0>(rw1, xv));
                        vst1q_f32(op.add(8), vmulq_laneq_f32::<1>(rw0, xv));
                        vst1q_f32(op.add(12), vmulq_laneq_f32::<1>(rw1, xv));
                        vst1q_f32(op.add(16), vmulq_laneq_f32::<2>(rw0, xv));
                        vst1q_f32(op.add(20), vmulq_laneq_f32::<2>(rw1, xv));
                        vst1q_f32(op.add(24), vmulq_laneq_f32::<3>(rw0, xv));
                        vst1q_f32(op.add(28), vmulq_laneq_f32::<3>(rw1, xv));
                        f += 4;
                    }
                    while f < nf {
                        let xv = vdupq_n_f32(*in_ptr.add(f));
                        let op = out_ptr.add(f * 8);
                        vst1q_f32(op, vmulq_f32(rw0, xv));
                        vst1q_f32(op.add(4), vmulq_f32(rw1, xv));
                        f += 1;
                    }
                }
                return;
            }
            if CH == 3
                && self.rechannel_w_f32.len() >= 3
                && self.layer_in.len() >= nf * 3
                && pos + nf <= input.len()
            {
                // SAFETY: all slice lengths are validated above; NEON is baseline on aarch64.
                unsafe {
                    let rw0_s = *self.rechannel_w_f32.as_ptr();
                    let rw1_s = *self.rechannel_w_f32.as_ptr().add(1);
                    let rw2_s = *self.rechannel_w_f32.as_ptr().add(2);
                    let rw0 = vdupq_n_f32(rw0_s);
                    let rw1 = vdupq_n_f32(rw1_s);
                    let rw2 = vdupq_n_f32(rw2_s);
                    let in_ptr = input.as_ptr().add(pos);
                    let out_ptr = self.layer_in.as_mut_ptr();
                    let n4 = nf & !3;
                    let mut f = 0usize;
                    while f < n4 {
                        let xv = vld1q_f32(in_ptr.add(f));
                        vst3q_f32(
                            out_ptr.add(f * 3),
                            float32x4x3_t(
                                vmulq_f32(rw0, xv),
                                vmulq_f32(rw1, xv),
                                vmulq_f32(rw2, xv),
                            ),
                        );
                        f += 4;
                    }
                    while f < nf {
                        let x = *in_ptr.add(f);
                        let op = out_ptr.add(f * 3);
                        *op = rw0_s * x;
                        *op.add(1) = rw1_s * x;
                        *op.add(2) = rw2_s * x;
                        f += 1;
                    }
                }
                return;
            }
        }

        if CH == 8 {
            use crate::arch::simd::{
                _mm256_load_ps, _mm256_mul_ps, _mm256_set1_ps, _mm256_store_ps,
            };
            // SAFETY: `rechannel_w_f32` has exactly `CH == 8` elements and `layer_in`
            // has capacity ≥ `nf*8`, so the aligned 8-lane load/store at `f*8` for
            // `f < nf` stays in-bounds; both are `AlignedVec`s, guaranteeing the
            // 32-byte alignment `_mm256_load_ps`/`_mm256_store_ps` require.
            unsafe {
                let rw_vec = _mm256_load_ps(self.rechannel_w_f32.as_ptr());
                for (f, &x) in input[pos..pos + nf].iter().enumerate() {
                    let x_vec = _mm256_set1_ps(x);
                    let res = _mm256_mul_ps(rw_vec, x_vec);
                    _mm256_store_ps(self.layer_in.as_mut_ptr().add(f * 8), res);
                }
            }
        } else {
            for (f, &x) in input[pos..pos + nf].iter().enumerate() {
                let base = f * CH;
                for c in 0..CH {
                    self.layer_in[base + c] = self.rechannel_w_f32[c] * x;
                }
            }
        }
    }

    /// Advances the head accumulator ring buffer.
    ///
    /// When the write cursor plus `nf` would overflow the ring capacity,
    /// the tail `K-1` samples are memmove'd to the start and the write
    /// position wraps around. Returns the (possibly wrapped) write position
    /// for use by the layer loop.
    #[inline(always)]
    fn advance_head_ring(&mut self, nf: usize) -> usize {
        let head_keep = A2_HEAD_KERNEL_SIZE - 1;
        let head_cap = self.head_ring_mask + 1;
        if self.head_write_pos + nf > head_cap {
            let keep_start = self.head_write_pos - head_keep;
            let keep_bytes = head_keep * CH;
            let src = keep_start * CH;
            self.head_accum.copy_within(src..src + keep_bytes, 0);
            self.head_write_pos = head_keep;
        }
        self.head_write_pos
    }

    /// Per-layer forward dispatch for a single layer index.
    ///
    /// # Safety
    ///
    /// Caller must ensure `li < A2_NUM_LAYERS` and that `nf` frames of valid
    /// data are available at `input[pos..pos+nf]`. Internal conv/film/head
    /// accesses assume caller-verified buffer capacities.
    #[inline(always)]
    unsafe fn layer_forward_dispatch<M: SimdMath>(
        &mut self,
        li: usize,
        nf: usize,
        input: &[f32],
        pos: usize,
        head_wp: usize,
    ) {
        let is_first = li == 0;
        let is_last = li == A2_NUM_LAYERS - 1;
        let ch = CH;
        let ring_size = self.layer_ring_sizes[li];
        let lookback = self.layer_lookbacks[li];
        let max_lookback_cols = lookback / ch;
        let bs = self.layer_buffer_starts[li];

        debug_assert!(bs >= lookback);
        debug_assert!(bs + nf * ch <= ring_size * 2);

        // Copy layer_in → history buffer, then apply conv_pre_film.
        //
        // Loop-invariant hoist: `conv_pre_film` presence is fixed at load time,
        // so testing it per frame punishes the branch predictor on every block.
        // Evaluate once per layer instead — bit-exact, zero extra allocation.
        {
            let buf = self.layer_buffers[li].window_mut(bs, nf * ch);
            buf.copy_from_slice(&self.layer_in[..nf * ch]);
            if let Some(ref mut film) = self.layers[li].conv_pre_film {
                for f in 0..nf {
                    // SAFETY: `cond` is a 1-element slice of the input, matching this
                    // FiLM layer's `cond_size == 1`, and `&mut buf[f * ch..(f + 1) * ch]`
                    // is an in-bounds sub-slice of length `ch` ≤ `channels`; both satisfy
                    // `film.process`'s documented preconditions.
                    unsafe {
                        film.process(&mut buf[f * ch..(f + 1) * ch], &input[pos + f..pos + f + 1]);
                    }
                }
            }
        }

        if bs + nf * ch + WAVENET_MAX_NUM_FRAMES * ch > ring_size * 2 {
            self.layer_buffer_starts[li] = bs + nf * ch - ring_size;
        } else {
            self.layer_buffer_starts[li] = bs + nf * ch;
        }

        {
            let history = &self.layer_buffers[li][bs - lookback..bs + nf * ch];
            let layer = &mut self.layers[li];

            let conv_ch = layer.conv_ch.as_ref();
            let mixin_w = &layer.mixin_w;
            let l1x1_w = &layer.l1x1_w;
            let l1x1_b = &layer.l1x1_b;

            let mut film_block = super::super::super::film::FilmBlock {
                conv_pre_film: layer.conv_pre_film.as_mut(),
                conv_post_film: layer.conv_post_film.as_mut(),
                input_mixin_pre_film: layer.input_mixin_pre_film.as_mut(),
                input_mixin_post_film: layer.input_mixin_post_film.as_mut(),
                activation_pre_film: layer.activation_pre_film.as_mut(),
                activation_post_film: layer.activation_post_film.as_mut(),
                layer1x1_post_film: layer.layer1x1_post_film.as_mut(),
                head1x1_post_film: layer.head1x1_post_film.as_mut(),
            };

            if let Some(conv_ch) = conv_ch {
                match conv_ch {
                    // SAFETY: `layer_forward_ch3_block` is an `unsafe fn`; the
                    // caller-verified preconditions hold: `nf` frames of valid data at
                    // `input[pos..pos+nf]`, `history` covers `bs - lookback .. bs + nf*ch`
                    // (guaranteed by the `debug_assert!`s above), and all scratch/ring
                    // buffers are sized for CH=3.
                    super::super::super::layer::A2ConvCh::Ch3(ch3_conv) => unsafe {
                        super::super::super::conv1d_ch3::layer_forward_ch3_block(
                            ch3_conv,
                            mixin_w,
                            l1x1_w,
                            l1x1_b,
                            &mut film_block,
                            false,
                            history,
                            max_lookback_cols,
                            nf,
                            &input[pos..pos + nf],
                            &mut self.head_accum,
                            head_wp,
                            &mut self.layer_in,
                            is_first,
                            is_last,
                        );
                    },
                    // SAFETY: `layer_forward_ch8_block*` are `unsafe fn`s; the
                    // caller-verified preconditions hold: `nf` frames of valid data at
                    // `input[pos..pos+nf]`, `history` covers `bs - lookback .. bs + nf*ch`
                    // (guaranteed by the `debug_assert!`s above), and all scratch/ring
                    // buffers are sized for CH=8.
                    super::super::super::layer::A2ConvCh::Ch8(ch8_conv) => unsafe {
                        #[expect(deprecated)]
                        match M::ISA {
                            crate::math::common::InstructionSet::Avx512
                            | crate::math::common::InstructionSet::Avx512VnniBf16 => {
                                super::super::super::conv1d_ch8::layer_forward_ch8_block_simdmath::<
                                    M,
                                >(
                                    ch8_conv,
                                    mixin_w,
                                    l1x1_w,
                                    l1x1_b,
                                    &mut film_block,
                                    false,
                                    history,
                                    max_lookback_cols,
                                    nf,
                                    &input[pos..pos + nf],
                                    &mut self.head_accum,
                                    head_wp,
                                    &mut self.layer_in,
                                    is_first,
                                    is_last,
                                );
                            }
                            _ => {
                                super::super::super::conv1d_ch8::layer_forward_ch8_block(
                                    ch8_conv,
                                    mixin_w,
                                    l1x1_w,
                                    l1x1_b,
                                    &mut film_block,
                                    false,
                                    history,
                                    max_lookback_cols,
                                    nf,
                                    &input[pos..pos + nf],
                                    &mut self.head_accum,
                                    head_wp,
                                    &mut self.layer_in,
                                    is_first,
                                    is_last,
                                );
                            }
                        }
                    },
                }
                return;
            }
            // Fallback: per-frame path using the generic A2Conv1d enum.
            // Internal gate active in tests; the former public `dynamic-engine` cargo feature was removed.
            #[cfg(test)]
            {
                use super::super::super::params::A2_LEAKY_SLOPE;

                debug_assert!(self.z_scratch.len() >= ch);
                for f in 0..nf {
                    let frame_idx = max_lookback_cols + f;

                    // 1. Dilated conv → z_buf.
                    // SAFETY: `process_single_frame::<M>` is an `unsafe fn`; its
                    // preconditions hold: `history` spans `bs - lookback .. bs + nf*ch`,
                    // `z_scratch[..ch]` has length ≥ the conv's out channels,
                    // `frame_idx = max_lookback_cols + f` allows kernel lookback, and
                    // `M` matches the CPU ISA (top-level `dispatch_simd!`).
                    unsafe {
                        layer.conv.process_single_frame::<M>(
                            history,
                            &mut self.z_scratch[..ch],
                            frame_idx,
                            None,
                        );
                    }

                    // 1b. FiLM post-conv.
                    let cond = &input[pos + f..pos + f + 1];
                    if let Some(ref mut film) = film_block.conv_post_film {
                        // SAFETY: `cond` is a 1-element slice matching this FiLM layer's
                        // `cond_size == 1`, and `z_scratch[..ch]` is a valid in-bounds
                        // slice of length `ch` ≤ `channels`; both satisfy
                        // `film.process`'s documented preconditions.
                        unsafe {
                            film.process(&mut self.z_scratch[..ch], cond);
                        }
                    }

                    // 2. Input mixin — input_mixin_pre_film applied to condition (self-modulation).
                    let cond_val = input[pos + f];
                    let cond_for_mixin = if let Some(ref mut film) = film_block.input_mixin_pre_film
                    {
                        let mut modulated = cond_val;
                        let orig = cond_val;
                        // SAFETY: `from_mut`/`from_ref` on stack-local `f32` values
                        // create valid 1-element slices matching this FiLM layer's
                        // `cond_size == 1`.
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
                    for c in 0..ch {
                        self.z_scratch[c] += mixin_w[c] * cond_for_mixin;
                    }

                    // 2b. FiLM post-mixin.
                    if let Some(ref mut film) = film_block.input_mixin_post_film {
                        // SAFETY: `cond` is a 1-element slice matching this FiLM layer's
                        // `cond_size == 1`, and `z_scratch[..ch]` is a valid in-bounds
                        // slice of length `ch` ≤ `channels`; both satisfy
                        // `film.process`'s documented preconditions.
                        unsafe {
                            film.process(&mut self.z_scratch[..ch], cond);
                        }
                    }
                    if let Some(ref mut film) = film_block.activation_pre_film {
                        // SAFETY: `cond` is a 1-element slice matching this FiLM layer's
                        // `cond_size == 1`, and `z_scratch[..ch]` is a valid in-bounds
                        // slice of length `ch` ≤ `channels`; both satisfy
                        // `film.process`'s documented preconditions.
                        unsafe {
                            film.process(&mut self.z_scratch[..ch], cond);
                        }
                    }

                    // 3. LeakyReLU.
                    for z in self.z_scratch.iter_mut().take(ch) {
                        if *z < 0.0 {
                            *z *= A2_LEAKY_SLOPE;
                        }
                    }

                    // 3b. FiLM post-activation.
                    if let Some(ref mut film) = film_block.activation_post_film {
                        // SAFETY: `cond` is a 1-element slice matching this FiLM layer's
                        // `cond_size == 1`, and `z_scratch[..ch]` is a valid in-bounds
                        // slice of length `ch` ≤ `channels`; both satisfy
                        // `film.process`'s documented preconditions.
                        unsafe {
                            film.process(&mut self.z_scratch[..ch], cond);
                        }
                    }

                    // 4. Head accumulator.
                    let head_off = (head_wp + f) * ch;
                    if is_first {
                        self.head_accum[head_off..head_off + ch]
                            .copy_from_slice(&self.z_scratch[..ch]);
                    } else {
                        for (c, z) in self.z_scratch.iter().enumerate().take(ch) {
                            self.head_accum[head_off + c] += *z;
                        }
                    }

                    // 5. L1x1 residual.
                    if !is_last {
                        let base = f * ch;
                        for c in 0..ch {
                            let mut sum = l1x1_b[c];
                            for u in 0..ch {
                                sum += l1x1_w[u * ch + c] * self.z_scratch[u];
                            }
                            self.layer_in[base + c] += sum;
                        }
                        if let Some(ref mut film) = film_block.layer1x1_post_film {
                            // SAFETY: `cond` is a 1-element slice matching this FiLM
                            // layer's `cond_size == 1`, and `layer_in[base..base+ch]` is
                            // a valid in-bounds slice of length `ch` ≤ `channels`; both
                            // satisfy `film.process`'s documented preconditions.
                            unsafe {
                                film.process(&mut self.layer_in[base..base + ch], cond);
                            }
                        }
                    }
                }
            }
            #[cfg(not(test))]
            {
                // RT-safe fallback: this branch is unreachable per set_weights
                // invariant (A2 layers always have CH=3 or CH=8 conv). Retained
                // as a panic-free guard for future model format changes — never
                // panics on the audio thread.
                if let Some(ref rt) = self.rt_status {
                    rt.set_flag(crate::common::spsc::RT_STATUS_A2_FALLBACK_TRIGGERED);
                }
                debug_assert!(
                    false,
                    "A2 layers always have ch3 or ch8 conv; \
                     scalar fallback triggered — silencing layer output"
                );
                self.z_scratch[..ch].fill(0.0);
                for f in 0..nf {
                    let head_off = (head_wp + f) * ch;
                    if is_first {
                        self.head_accum[head_off..head_off + ch]
                            .copy_from_slice(&self.z_scratch[..ch]);
                    }
                    if !is_last {
                        let base = f * ch;
                        for c in 0..ch {
                            let mut sum = l1x1_b[c];
                            for u in 0..ch {
                                sum += l1x1_w[u * ch + c] * self.z_scratch[u];
                            }
                            self.layer_in[base + c] += sum;
                        }
                        if let Some(ref mut film) = film_block.layer1x1_post_film {
                            // SAFETY: `layer_in[base..base+ch]` has `ch <= channels`
                            // elements and the condition slice is 1 element, matching
                            // `cond_size == 1` — the preconditions documented in
                            // `FiLMLayer::process`'s `# Safety` section.
                            unsafe {
                                film.process(
                                    &mut self.layer_in[base..base + ch],
                                    &input[pos + f..pos + f + 1],
                                );
                            }
                        }
                    }
                }
            }
        }
    }

    /// Finalizes the head convolution and advances the head write position.
    #[inline(always)]
    fn head_finalize(&mut self, head_wp: usize, nf: usize, output: &mut [f32]) {
        self.head_write_pos = (head_wp + nf) & self.head_ring_mask;

        if let Some(ref head) = self.head_conv {
            head.process(
                &self.head_accum,
                self.head_write_pos,
                self.head_ring_mask,
                nf,
                output,
            );
        }
    }
}
