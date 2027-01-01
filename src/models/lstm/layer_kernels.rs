// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Fábio Henrique de Lima Silva (fhl.bsb@gmail.com) All rights reserved.

//! LSTM layer kernel dispatch — SIMD processing paths and scalar fallback.

#[cfg(not(target_arch = "aarch64"))]
use crate::arch::simd::*;

use super::layer::LstmLayer;
use crate::math::activations::ActivationPrecision;
use crate::math::activations::activation_precision;
use crate::math::activations::scalar_minimax_sigmoid;
use crate::math::activations::sigmoid::high_fidelity::scalar_sigmoid_poly;
use crate::math::activations::tanh::high_fidelity::scalar_tanh_poly;
use crate::math::activations::tanh::scalar_pade_tanh;

#[cfg(not(target_arch = "aarch64"))]
macro_rules! define_lstm_process {
    (
        $fn_name:ident,
        $fn_hf:ident,
        $fn_std:ident,
        [$($target_meta:meta),+ $(,)?],
        $gemv_4gate:path,
        $step:expr,
        $load:ident,
        $store:ident,
        $fused_gates_hf:path,
        $fused_gates_std:path,
    ) => {
        /// Processes a sample through the LSTM layer.
        ///
        /// # Safety
        /// The caller must guarantee support for the specified SIMD instructions.
        // NOTE: $target_meta allows injecting #[inline(always)] for AVX2 (our x86-64-v3 baseline)
        // or #[target_feature] for higher extensions, ensuring correct codegen.
        //
        // Hoists the TLS `activation_precision()` read and branch out of the
        // SIMD lane loop: the precision is resolved once per sample and the
        // call is forwarded to the specialized `_hf` / `_std` fused-gate
        // variants, keeping the inner loop free of TLS reads and branches.
        $(#[$target_meta])+
        pub unsafe fn $fn_name(&mut self, input: &[f32]) {
            if activation_precision() == ActivationPrecision::Standard {
                // SAFETY: `$fn_hf` is an `unsafe fn` compiled under `$target_meta`
                // with a `# Safety` doc; this `unsafe fn` body is only reachable
                // under those preconditions (caller guarantees the SIMD features).
                unsafe { self.$fn_hf(input) }
            } else {
                // SAFETY: `$fn_std` carries the same `# Safety` doc and
                // `$target_meta` SIMD requirement as `$fn_hf` above.
                unsafe { self.$fn_std(input) }
            }
        }

        define_lstm_process_impl!(
            $fn_hf,
            [$($target_meta),+],
            $gemv_4gate,
            $step,
            $load,
            $store,
            $fused_gates_hf,
        );
        define_lstm_process_impl!(
            $fn_std,
            [$($target_meta),+],
            $gemv_4gate,
            $step,
            $load,
            $store,
            $fused_gates_std,
        );
    };
}

/// Shared SIMD loop body for the LSTM layer, specialized on a single
/// fused-gate kernel (`_hf` or `_std`) so no precision branch exists
/// inside the lane loop.
#[cfg(not(target_arch = "aarch64"))]
macro_rules! define_lstm_process_impl {
    (
        $fn_name:ident,
        [$($target_meta:meta),+ $(,)?],
        $gemv_4gate:path,
        $step:expr,
        $load:ident,
        $store:ident,
        $fused_gates:path,
    ) => {
        $(#[$target_meta])+
        pub(crate) unsafe fn $fn_name(&mut self, input: &[f32]) {
            assert!(
                IH == I + H && H4 == 4 * H,
                "LstmLayer::process_sample: inconsistent geometry (I={I}, H={H}, IH={IH}, H4={H4})"
            );
            assert!(
                input.len() >= I,
                "LstmLayer::process_sample: input slice too short ({} < {})",
                input.len(),
                I
            );
            // SAFETY: this `unsafe fn` is `#[target_feature]`-annotated via
            // `$target_meta`; callers guarantee the SIMD features and
            // `input.len() >= I` (also enforced by the assert above). `state[..I]`/`input[..I]` obey that contract;
            // the loop guard `i + $step <= H` keeps every `$load`/`$store`
            // offset in-bounds (the tail stages `H - i` lanes in `$step`-lane
            // stack buffers first); `$gemv_4gate`/`$fused_gates` share the same
            // `# Safety` SIMD requirement.
            unsafe {
                // 1. Ingest input: copy current audio sample x_t into the input slot of the state buffer.
                // State buffer layout: [x_t (size I) | h_{t-1} (size H)].
                self.state[..I].copy_from_slice(&input[..I]);

                // 2. Affine Gate Pre-activations (GEMV):
                // Multiplies concatenated state [x_t, h_{t-1}] by the 4 gate weight matrices plus bias:
                //   z = [x_t, h_{t-1}] * W^T + b
                // yielding pre-activation vectors for the 4 LSTM gates:
                //   i (input gate), f (forget gate), g (cell candidate), o (output gate).
                $gemv_4gate(
                    &self.state.0,
                    self.input_hidden_weights[0].as_flattened(),
                    self.input_hidden_weights[1].as_flattened(),
                    self.input_hidden_weights[2].as_flattened(),
                    self.input_hidden_weights[3].as_flattened(),
                    &self.bias.0,
                    &mut self.gates.0,
                    true,
                );

                // 3. Memory offsets for the four gate pre-activations in the flattened gate buffer:
                //   - Input gate (i): index 0..H
                //   - Forget gate (f): offset H..2H
                //   - Cell candidate gate (g): offset 2H..3H
                //   - Output gate (o): offset 3H..4H
                //   - Recurrent hidden state destination (h): offset I in self.state
                let f_offset = H; // Forget Gate (f)
                let g_offset = 2 * H; // Cell Candidate (g)
                let o_offset = 3 * H; // Output Gate (o)
                let h_offset = I; // Hidden state destination (h) in state buffer

                let mut i = 0;
                // 4. Vectorized Recurrence & Cell State Update:
                // Evaluates the standard LSTM non-linearities and state recurrence in SIMD lanes:
                //   f_t = σ(z_f)
                //   i_t = σ(z_i)
                //   g_t = tanh(z_g)
                //   o_t = σ(z_o)
                //   c_t = f_t ⊙ c_{t-1} + i_t ⊙ g_t   (with Kahan compensated summation)
                //   h_t = o_t ⊙ tanh(c_t)
                while i + $step <= H {
                    // Load pre-activations and persistent cell state / error accumulator.
                    let g_f = $load(self.gates.as_ptr().add(i + f_offset));
                    let g_i = $load(self.gates.as_ptr().add(i));
                    let g_g = $load(self.gates.as_ptr().add(i + g_offset));
                    let g_o = $load(self.gates.as_ptr().add(i + o_offset));
                    let c_s = $load(self.cell_state.as_ptr().add(i));
                    let c_err = $load(self.cell_error.as_ptr().add(i));

                    // Fused gate evaluation: non-linear activations, elementwise gate products,
                    // and Kahan-compensated cell state recurrence (new_c_s, new_c_err, h_s).
                    let (new_c_s, new_c_err, h_s) = $fused_gates(g_f, g_i, g_g, g_o, c_s, c_err);

                    // Commit updated cell state c_t, Kahan error e_t, and recurrent hidden state h_t.
                    $store(self.cell_state.as_mut_ptr().add(i), new_c_s);
                    $store(self.cell_error.as_mut_ptr().add(i), new_c_err);
                    $store(self.state.as_mut_ptr().add(h_offset + i), h_s);

                    i += $step;
                }

                // 5. 'Tail' Handling: If the number of neurons is not an exact multiple of the
                // parallel processing, we handle the last elements individually.
                if i < H {
                    let tail_len = H - i;
                    let mut temp_gf = [0.0; $step];
                    let mut temp_gi = [0.0; $step];
                    let mut temp_gg = [0.0; $step];
                    let mut temp_go = [0.0; $step];
                    let mut temp_cs = [0.0; $step];
                    let mut temp_cerr = [0.0; $step];

                    for j in 0..tail_len {
                        temp_gf[j] = self.gates[i + j + f_offset];
                        temp_gi[j] = self.gates[i + j];
                        temp_gg[j] = self.gates[i + j + g_offset];
                        temp_go[j] = self.gates[i + j + o_offset];
                        temp_cs[j] = self.cell_state[i + j];
                        temp_cerr[j] = self.cell_error[i + j];
                    }

                    let g_f = $load(temp_gf.as_ptr());
                    let g_i = $load(temp_gi.as_ptr());
                    let g_g = $load(temp_gg.as_ptr());
                    let g_o = $load(temp_go.as_ptr());
                    let c_s = $load(temp_cs.as_ptr());
                    let c_err = $load(temp_cerr.as_ptr());

                    let (new_c_s, new_c_err, h_val) = $fused_gates(g_f, g_i, g_g, g_o, c_s, c_err);

                    let mut out_cs = [0.0; $step];
                    let mut out_err = [0.0; $step];
                    let mut out_h = [0.0; $step];
                    $store(out_cs.as_mut_ptr(), new_c_s);
                    $store(out_err.as_mut_ptr(), new_c_err);
                    $store(out_h.as_mut_ptr(), h_val);

                    for j in 0..tail_len {
                        self.cell_state[i + j] = out_cs[j];
                        self.cell_error[i + j] = out_err[j];
                        self.state[i + j + h_offset] = out_h[j];
                    }
                }
            }
        }
    };
}

impl<const I: usize, const H: usize, const IH: usize, const H4: usize> LstmLayer<I, H, IH, H4> {
    // --- Hardware (SIMD) Specializations ---
    // We create different versions of the same logic to get the most out of each CPU.

    // 1. AVX2 Specialization (Default for x86-64-v3):
    // Uses 256-bit registers (processing 8 floats in parallel) with fast
    // Tanh and Sigmoid approximators via AVX2 SIMD.
    #[cfg(not(target_arch = "aarch64"))]
    define_lstm_process!(
        process_sample_avx2,
        process_sample_avx2_hf,
        process_sample_avx2_std,
        [cfg_attr(
            target_arch = "x86_64",
            target_feature(enable = "avx2,fma,f16c")
        )],
        crate::math::gemm::gemv_4gate_avx2,
        8,
        _mm256_loadu_ps,
        _mm256_storeu_ps,
        crate::math::lstm::fused_lstm_gates_avx2_hf,
        crate::math::lstm::fused_lstm_gates_avx2_std,
    );

    /// Native AArch64 NEON sample processor with caller-hoisted activation precision.
    ///
    /// Uses native 4-wide NEON `gemv_4gate` and interleaved 4-wide NEON LSTM
    /// gates, avoiding AVX2-emulated 8-wide register pressure and stack-buffer
    /// tails for non-multiple-of-8 hidden sizes (`H = 3, 12`, etc.).
    ///
    /// # Safety
    /// Requires AArch64 NEON (baseline on `aarch64`).
    #[cfg(target_arch = "aarch64")]
    #[inline]
    #[target_feature(enable = "neon")]
    pub(crate) unsafe fn process_sample_neon_with_precision(&mut self, input: &[f32], is_hf: bool) {
        assert!(
            IH == I + H && H4 == 4 * H,
            "LstmLayer::process_sample_neon_with_precision: inconsistent geometry (I={I}, H={H}, IH={IH}, H4={H4})"
        );
        if input.len() < I {
            return;
        }
        self.state[..I].copy_from_slice(&input[..I]);

        // SAFETY: NEON is baseline on aarch64 and all array dimensions match
        // the const-generic layer geometry (`IH = I + H`, `H4 = 4 * H`).
        unsafe {
            crate::math::gemm::gemv_4gate_avx2(
                &self.state.0,
                self.input_hidden_weights[0].as_flattened(),
                self.input_hidden_weights[1].as_flattened(),
                self.input_hidden_weights[2].as_flattened(),
                self.input_hidden_weights[3].as_flattened(),
                &self.bias.0,
                &mut self.gates.0,
                true,
            );
            crate::math::lstm::fused_lstm_gates_dyn_neon_with_precision(
                &mut self.gates.0,
                &mut self.cell_state.0,
                &mut self.cell_error.0,
                &mut self.state.0[I..],
                H,
                is_hf,
            );
        }
    }

    /// Processes a sample through the LSTM layer using native AArch64 NEON.
    ///
    /// # Safety
    /// Requires AArch64 NEON (baseline on `aarch64`).
    #[cfg(target_arch = "aarch64")]
    #[target_feature(enable = "neon")]
    pub unsafe fn process_sample_avx2(&mut self, input: &[f32]) {
        let is_hf = activation_precision() == ActivationPrecision::Standard;
        // SAFETY: NEON is baseline on aarch64.
        unsafe { self.process_sample_neon_with_precision(input, is_hf) }
    }

    // 2. AVX-512 (F/VL) Specialization:
    // Uses 256-bit EVEX registers with 4-way input unrolling for 4-gate GEMV,
    // eliminating register spilling and serial FMA latency bottlenecks.
    #[cfg(nam_avx512)]
    define_lstm_process!(
        process_sample_avx512,
        process_sample_avx512_hf,
        process_sample_avx512_std,
        [target_feature(enable = "avx512f,avx512vl")],
        crate::math::gemm::gemv_4gate_avx512vl,
        16,
        _mm512_loadu_ps,
        _mm512_storeu_ps,
        crate::math::lstm::fused_lstm_gates_avx512_hf,
        crate::math::lstm::fused_lstm_gates_avx512_std,
    );

    /// Scalar processing (fallback) for tests, reference oracles, and validation.
    ///
    /// Reference implementation expressing the exact mathematical LSTM formulation
    /// without vectorization, used as an oracle to verify bit-level parity with
    /// the SIMD-accelerated kernels.
    #[inline(always)]
    pub fn process_sample_scalar(&mut self, input: &[f32]) {
        assert!(
            IH == I + H && H4 == 4 * H,
            "LstmLayer::process_sample_scalar: inconsistent geometry (I={I}, H={H}, IH={IH}, H4={H4})"
        );
        let ih = I + H;
        let h = H;
        self.state[..I].copy_from_slice(&input[..I]);

        // 1. Affine Projection (GEMV):
        //   z_k = [x_t, h_{t-1}] * W_k^T + b_k  for gate index k in {0, 1, 2, 3}
        // Computes linear combinations of current input and prior hidden state.
        for k in 0..4 {
            let target_gate_offset = k * h;
            for i in 0..h {
                let mut sum = 0.0;
                for (j, &s) in self.state.iter().enumerate().take(ih) {
                    let w = self.input_hidden_weights[k][j][i];
                    sum += w * s;
                }
                self.gates[target_gate_offset + i] = sum + self.bias[target_gate_offset + i];
            }
        }

        // 2. Non-linear Gate Activations and State Recurrence:
        //   f_t = σ(z_f)
        //   i_t = σ(z_i)
        //   g_t = tanh(z_g)
        //   o_t = σ(z_o)
        //
        // Cell state update with Kahan compensated summation to eliminate f32 numerical drift:
        //   f_cs  = f_t * c_{t-1}
        //   f_err = f_t * e_{t-1}
        //   i_g   = i_t * g_t
        //   y     = i_g - f_err
        //   c_t   = f_cs + y
        //   e_t   = (c_t - f_cs) - y
        //
        // Recurrent hidden state output:
        //   h_t   = o_t * tanh(c_t)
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
                self.state[I + j] = o * scalar_tanh_poly(new_cs);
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
                self.state[I + j] = o * scalar_pade_tanh(new_cs);
            }
        }
    }
}
