// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Fábio Henrique de Lima Silva (fhl.bsb@gmail.com) All rights reserved.

//! 2-layer LSTM model with pipelining and SIMD dispatch.

use super::layer::LstmLayer;
use crate::math::activations::{ActivationPrecision, activation_precision};

#[cfg(not(target_arch = "aarch64"))]
macro_rules! define_lstm2_process_pipelined {
    (
        $fn_name:ident,
        [$($target_meta:meta),+ $(,)?],
        $layer_hf:ident,
        $layer_std:ident,
    ) => {
        $(#[$target_meta])+
        unsafe fn $fn_name(&mut self, input: &[f32], output: &mut [f32]) {
            // SAFETY: this `unsafe fn` is `#[target_feature]`-annotated via
            // `$target_meta` and only reachable under its documented
            // preconditions (the dispatch path guarantees the SIMD features).
            // Callers pass `input`/`output` of equal length (clamped in
            // `process`), so every `input[i]`/`output[i-1]`/`output[len-1]`
            // index is in bounds; `$layer_hf`/`$layer_std` are `unsafe fn`s
            // requiring the same features.
            unsafe {
                // Resolve the thread-local activation precision once per block:
                // reading it inside the per-sample loop costs a TLS access (and
                // potentially `__tls_get_addr`) on every audio sample.
                let is_hf = activation_precision() == ActivationPrecision::Standard;
                let len = input.len();
                if len >= 1 {
                    if is_hf {
                        self.layer1.$layer_hf(&[input[0]]);
                    } else {
                        self.layer1.$layer_std(&[input[0]]);
                    }
                    let mut prev_h1 = [0.0; H];
                    prev_h1.copy_from_slice(self.layer1.get_hidden_state());

                    for i in 1..len {
                        if is_hf {
                            self.layer1.$layer_hf(&[input[i]]);
                            self.layer2.$layer_hf(&prev_h1);
                        } else {
                            self.layer1.$layer_std(&[input[i]]);
                            self.layer2.$layer_std(&prev_h1);
                        }
                        let h_f32 = self.layer2.get_hidden_state();
                        output[i - 1] =
                            $crate::math::common::scalar_ref::dot_product_f32_native_kahan4(
                                h_f32,
                                &self.head_weights_f32,
                            ) + self.head_bias;
                        prev_h1.copy_from_slice(self.layer1.get_hidden_state());
                    }

                    if is_hf {
                        self.layer2.$layer_hf(&prev_h1);
                    } else {
                        self.layer2.$layer_std(&prev_h1);
                    }
                    let h_f32 = self.layer2.get_hidden_state();
                    output[len - 1] =
                        $crate::math::common::scalar_ref::dot_product_f32_native_kahan4(
                            h_f32,
                            &self.head_weights_f32,
                        ) + self.head_bias;
                }
            }
        }
    };
}

/// 2-layer LSTM model.
pub struct LstmModel2<const H: usize, const H1_IH: usize, const H2_IH: usize, const H_H4: usize> {
    /// Model layer 1.
    pub layer1: LstmLayer<1, H, H1_IH, H_H4>,
    /// Model layer 2.
    pub layer2: LstmLayer<H, H, H2_IH, H_H4>,
    /// Output head weights.
    pub head_weights_f32: [f32; H],
    /// Output head bias.
    pub head_bias: f32,
    /// Whether to execute prewarm during `reset()`. Default: `true`.
    pub prewarm_on_reset: bool,
    /// Expected sample rate (Hz) for prewarm calculation. Default: `48000.0`.
    pub expected_sample_rate: f64,
    /// Zeroed-sample stabilization work still pending for the deferred split
    /// pass armed by [`Self::prewarm_reset`](super::NamModel::prewarm_reset).
    /// Always `0` for freshly built models; the integral
    /// [`Self::prewarm`](super::NamModel::prewarm) / [`Self::reset`](super::NamModel::reset)
    /// paths neither consult nor alter it.
    pub prewarm_pending: usize,
}

impl<const H: usize, const H1_IH: usize, const H2_IH: usize, const H_H4: usize>
    LstmModel2<H, H1_IH, H2_IH, H_H4>
{
    /// Returns the number of heap bytes owned by this model.
    ///
    /// The static LSTM layers store their weights and recurrent state in
    /// fixed-size inline buffers, so the heap footprint is `0`.
    #[inline]
    pub fn memory_bytes(&self) -> usize {
        self.layer1.memory_bytes() + self.layer2.memory_bytes()
    }

    /// Creates a new 2-layer LSTM model.
    pub fn new() -> Self {
        assert!(
            H1_IH == 1 + H,
            "LstmModel2: H1_IH ({H1_IH}) must equal 1 + H ({})",
            1 + H
        );
        assert!(
            H2_IH == H + H,
            "LstmModel2: H2_IH ({H2_IH}) must equal 2 * H ({})",
            H + H
        );
        assert!(
            H_H4 == 4 * H,
            "LstmModel2: H_H4 ({H_H4}) must equal 4 * H ({})",
            4 * H
        );
        Self {
            layer1: LstmLayer::new(),
            layer2: LstmLayer::new(),
            head_weights_f32: [0.0f32; H],
            head_bias: 0.0,
            prewarm_on_reset: true,
            expected_sample_rate: 48000.0,
            prewarm_pending: 0,
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    define_lstm2_process_pipelined!(
        process_avx2,
        [cfg_attr(
            target_arch = "x86_64",
            target_feature(enable = "avx2,fma,f16c")
        )],
        process_sample_avx2_hf,
        process_sample_avx2_std,
    );

    #[cfg(target_arch = "aarch64")]
    #[target_feature(enable = "neon")]
    unsafe fn process_avx2(&mut self, input: &[f32], output: &mut [f32]) {
        let is_hf = activation_precision() == ActivationPrecision::Standard;
        let head_bias = self.head_bias;
        // SAFETY: NEON is baseline on aarch64; `input` and `output` are equal
        // length (clamped in `process`), and `layer1`/`layer2` are disjoint fields.
        unsafe {
            if is_hf {
                for (&val, out) in input.iter().zip(output.iter_mut()) {
                    self.layer1.process_sample_neon_with_precision(&[val], true);
                    let h1 = self.layer1.get_hidden_state();
                    self.layer2.process_sample_neon_with_precision(h1, true);
                    let h2 = self.layer2.get_hidden_state();
                    *out = super::head_projection::dot_product_neon(h2, &self.head_weights_f32)
                        + head_bias;
                }
            } else {
                for (&val, out) in input.iter().zip(output.iter_mut()) {
                    self.layer1
                        .process_sample_neon_with_precision(&[val], false);
                    let h1 = self.layer1.get_hidden_state();
                    self.layer2.process_sample_neon_with_precision(h1, false);
                    let h2 = self.layer2.get_hidden_state();
                    *out = super::head_projection::dot_product_neon(h2, &self.head_weights_f32)
                        + head_bias;
                }
            }
        }
    }

    #[cfg(nam_avx512)]
    define_lstm2_process_pipelined!(
        process_avx512,
        [target_feature(enable = "avx512f,avx512vl")],
        process_sample_avx512_hf,
        process_sample_avx512_std,
    );
    /// Processes an audio block through the model (SIMD dispatch).
    pub fn process(&mut self, input: &[f32], output: &mut [f32]) {
        // Length contract: clamp to the shorter buffer; never index past
        // `output.len()` even with asymmetric caller buffers.
        let n = input.len().min(output.len());
        let input = &input[..n];
        let output = &mut output[..n];
        // SAFETY: `dispatch_simd!` selects `process_avx512` or `process_avx2`
        // based on `effective_instruction_set()`, which reflects the CPU's
        // verified SIMD support, so the chosen `#[target_feature]` kernel's
        // preconditions hold; `input`/`output` were clamped to the same length
        // `n` above, matching the kernels' length contract.
        unsafe {
            crate::math::common::dispatch_simd!(
                @self,
                process_avx512,
                process_avx2,
                input,
                output
            );
        }
    }
    /// Scalar processing (fallback).
    ///
    /// # Note
    /// Exclusively for parity tests. Extremely slow.
    pub fn process_scalar(&mut self, input: &[f32], output: &mut [f32]) {
        let n = input.len().min(output.len());
        for i in 0..n {
            self.layer1.process_sample_scalar(&[input[i]]);
            self.layer2
                .process_sample_scalar(self.layer1.get_hidden_state());
            let hidden2 = self.layer2.get_hidden_state();
            let dot = crate::math::common::scalar_ref::dot_product_f32_native_kahan4(
                hidden2,
                &self.head_weights_f32,
            );
            output[i] = dot + self.head_bias;
        }
    }
    /// Resets the internal states.
    pub fn reset_states(&mut self) {
        self.layer1.reset_states();
        self.layer2.reset_states();
    }
}

impl<const H: usize, const H1_IH: usize, const H2_IH: usize, const H_H4: usize> Default
    for LstmModel2<H, H1_IH, H2_IH, H_H4>
{
    fn default() -> Self {
        Self::new()
    }
}
