// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Fábio Henrique de Lima Silva (fhl.bsb@gmail.com) All rights reserved.

//! Dynamic LSTM layer processing kernels — SIMD paths and scalar fallback.
//!
//! Reuses the existing `gemv_4gate_*` and `fused_lstm_gates_dyn_*` functions
//! from `crate::math::gemm` and `crate::math::lstm`, which infer dimensions
//! directly from slice lengths at runtime.

#[cfg(target_arch = "x86_64")]
use crate::arch::simd::*;
use crate::math::activations::ActivationPrecision;
use crate::math::activations::activation_precision;
use crate::math::activations::scalar_minimax_sigmoid;
use crate::math::activations::sigmoid::high_fidelity::scalar_sigmoid_poly;
use crate::math::activations::tanh::high_fidelity::scalar_tanh_poly;
use crate::math::activations::tanh::scalar_pade_tanh;

use super::layer_dyn::LstmLayerDyn;

// =========================================================================
// Scalar fallback — reference implementation for validation
// =========================================================================

impl LstmLayerDyn {
    /// Scalar processing (fallback) for tests and benchmarks.
    ///
    /// This is the fully manual version, used as a reference to ensure that
    /// the SIMD-accelerated paths produce mathematically identical results.
    #[inline(always)]
    pub fn process_sample_scalar(&mut self, input: &[f32]) {
        let i = self.input_size;
        let h = self.hidden_size;
        let ih = i + h;

        self.state[..i].copy_from_slice(&input[..i]);

        // Manual weight-input multiplication (4 gates).
        for k in 0..4 {
            let target_gate_offset = k * h;
            let w_start = k * ih * h;
            for hi in 0..h {
                let mut sum = 0.0;
                for j in 0..ih {
                    let s = self.state[j];
                    let w = self.input_hidden_weights[w_start + j * h + hi];
                    sum += w * s;
                }
                self.gates[target_gate_offset + hi] = sum + self.bias[target_gate_offset + hi];
            }
        }

        // Manual activation of the LSTM gates.
        let is_hf = activation_precision() == ActivationPrecision::Standard;
        for j in 0..h {
            let gf = self.gates[j + h];
            let gi = self.gates[j];
            let gg = self.gates[j + 2 * h];
            let go = self.gates[j + 3 * h];
            let cs = self.cell_state[j];
            let cs_err = self.cell_error[j];

            if is_hf {
                let f = scalar_sigmoid_poly(gf);
                let in_gate = scalar_sigmoid_poly(gi);
                let g = scalar_tanh_poly(gg);
                let o = scalar_sigmoid_poly(go);

                let f_cs = f * cs;
                let f_err = f * cs_err;
                let i_g = in_gate * g;
                let y = i_g - f_err;
                let new_cs = f_cs + y;
                let new_cs_err = (new_cs - f_cs) - y;

                self.cell_state[j] = new_cs;
                self.cell_error[j] = new_cs_err;
                self.state[i + j] = o * scalar_tanh_poly(new_cs);
            } else {
                let f = scalar_minimax_sigmoid(gf);
                let in_gate = scalar_minimax_sigmoid(gi);
                let g = scalar_pade_tanh(gg);
                let o = scalar_minimax_sigmoid(go);

                let f_cs = f * cs;
                let f_err = f * cs_err;
                let i_g = in_gate * g;
                let y = i_g - f_err;
                let new_cs = f_cs + y;
                let new_cs_err = (new_cs - f_cs) - y;

                self.cell_state[j] = new_cs;
                self.cell_error[j] = new_cs_err;
                self.state[i + j] = o * scalar_pade_tanh(new_cs);
            }
        }
    }
}

// =========================================================================
// AVX2 specialization (x86-64-v3 baseline)
// =========================================================================

impl LstmLayerDyn {
    /// Processes a sample through the dynamic LSTM layer on AArch64 NEON with
    /// caller-hoisted activation precision (avoids per-sample TLS reads).
    #[cfg(target_arch = "aarch64")]
    #[inline]
    #[target_feature(enable = "neon")]
    pub(crate) unsafe fn process_sample_neon_with_precision(&mut self, input: &[f32], is_hf: bool) {
        let i = self.input_size;
        let h = self.hidden_size;
        let ih = i + h;
        let stride = ih * h;
        if input.len() < i {
            return;
        }
        self.state[..i].copy_from_slice(&input[..i]);

        // SAFETY: NEON is baseline on aarch64; slice lengths match layer geometry.
        unsafe {
            crate::math::gemm::gemv_4gate_avx2(
                &self.state[..ih],
                &self.input_hidden_weights[0..stride],
                &self.input_hidden_weights[stride..2 * stride],
                &self.input_hidden_weights[2 * stride..3 * stride],
                &self.input_hidden_weights[3 * stride..4 * stride],
                &self.bias[..4 * h],
                &mut self.gates[..4 * h],
                true,
            );
            let (gates_slice, _) = self.gates.split_at_mut(4 * h);
            let (cell_slice, _) = self.cell_state.split_at_mut(h);
            let (cell_err_slice, _) = self.cell_error.split_at_mut(h);
            let hidden_slice = &mut self.state[i..];
            crate::math::lstm::fused_lstm_gates_dyn_neon_with_precision(
                gates_slice,
                cell_slice,
                cell_err_slice,
                hidden_slice,
                h,
                is_hf,
            );
        }
    }

    /// Processes a sample through the dynamic LSTM layer using AVX2+FMA+F16C (x86_64) or NEON (aarch64).
    ///
    /// # Safety
    /// Caller must ensure `input.len() >= self.input_size` and CPU support
    /// for AVX2+FMA+F16C on `x86_64` or NEON on `aarch64`.
    #[cfg_attr(target_arch = "x86_64", target_feature(enable = "avx2,fma,f16c"))]
    #[cfg_attr(target_arch = "aarch64", target_feature(enable = "neon"))]
    pub unsafe fn process_sample_avx2(&mut self, input: &[f32]) {
        let i = self.input_size;
        let h = self.hidden_size;
        let ih = i + h;
        let stride = ih * h;

        // 1. Copy audio sample into the consolidated state buffer.
        self.state[..i].copy_from_slice(&input[..i]);

        // 2. Prefetch state to minimise DRAM stalls during the GEMV (x86_64 only;
        // on aarch64 `_mm_prefetch` emits an inline-asm scheduling barrier).
        #[cfg(target_arch = "x86_64")]
        _mm_prefetch::<_MM_HINT_T0>(self.state.as_ptr().cast::<i8>());

        // 3. Compute the 4 LSTM gates via the AVX2 GEMV kernel.
        // SAFETY: this `unsafe fn` is `#[target_feature]` (AVX2+FMA+F16C on x86_64, NEON on aarch64)
        // and only reachable under its documented ISA precondition. The slices are
        // the layer's own `ih`/`stride`/`4h` sized buffers, matching `gemv_4gate_avx2`.
        unsafe {
            crate::math::gemm::gemv_4gate_avx2(
                &self.state[..ih],
                &self.input_hidden_weights[0..stride],
                &self.input_hidden_weights[stride..2 * stride],
                &self.input_hidden_weights[2 * stride..3 * stride],
                &self.input_hidden_weights[3 * stride..4 * stride],
                &self.bias[..4 * h],
                &mut self.gates[..4 * h],
                true,
            );
        }

        // 4. Update cell state and hidden state via fused-gate kernel.
        let (gates_slice, _rest) = &mut self.gates.split_at_mut(4 * h);
        let (cell_slice, _) = &mut self.cell_state.split_at_mut(h);
        let (cell_err_slice, _) = &mut self.cell_error.split_at_mut(h);
        let hidden_slice = &mut self.state[i..];
        // SAFETY: same `#[target_feature]` (AVX2+FMA+F16C on x86_64, NEON on aarch64) precondition
        // as the GEMV call above; the gate/cell/error/hidden slices are split
        // from `self` and all have length `h`, matching the fused-gate kernel's
        // length contract.
        unsafe {
            crate::math::lstm::fused_lstm_gates_dyn_avx2(
                gates_slice,
                cell_slice,
                cell_err_slice,
                hidden_slice,
                h,
            );
        }
    }
}

// =========================================================================
// Dispatch helper — selects the right kernel at call site
// =========================================================================

impl LstmLayerDyn {
    /// Processes a sample through the dynamic LSTM layer.
    ///
    /// Routes to the baseline SIMD kernel (`x86-64-v3` AVX2+FMA+F16C on `x86_64`,
    /// NEON on `aarch64`; dynamic LSTM is a fallback topology where AVX-512 duplication
    /// has low ROI).
    #[inline]
    pub fn process(&mut self, input: &[f32]) {
        assert!(
            input.len() >= self.input_size,
            "LstmLayerDyn::process: input slice too short ({} < {})",
            input.len(),
            self.input_size
        );
        // SAFETY: `process_sample_avx2` requires AVX2+FMA+F16C on `x86_64` (guaranteed
        // by `-Ctarget-cpu=x86-64-v3` in `.cargo/config.toml`) or baseline NEON on
        // `aarch64`, and `input.len() >= self.input_size` was asserted above.
        unsafe {
            self.process_sample_avx2(input);
        }
    }
}
