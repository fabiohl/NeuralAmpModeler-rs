// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Fábio Henrique de Lima Silva (fhl.bsb@gmail.com) All rights reserved.

//! 8x Dot Product Kernels (8 simultaneous output channels) — AVX2/FMA.
//!
//! Processes 8 output channels per invocation, reducing outer loop iteration
//! count and maximizing register reuse.

/// AVX2 8x dot-product kernels using native `f32` weights.
pub mod dot_f32_avx2;
/// Scalar reference 8x dot-product kernels.
pub mod scalar;

pub use dot_f32_avx2::dot_product_8x_f32_avx2;
pub(crate) use dot_f32_avx2::{
    dot_product_8x_f32_accumulate_avx2, dot_product_8x_f32_dual_accumulate_avx2,
    dot_product_8x_f32_dual_avx2,
};

#[cfg(test)]
#[path = "dot_8x_test.rs"]
mod dot_8x_test;
