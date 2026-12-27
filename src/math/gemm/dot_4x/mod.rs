// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Fábio Henrique de Lima Silva (fhl.bsb@gmail.com) All rights reserved.

//! 4x Dot Product Kernels (`f32` native) — AVX2 and AVX-512.
//!
//! Organized into submodules by ISA and variant:
//! - `dot_f32_avx2`: AVX2 native `f32` kernels.
//! - `dot_f32_avx512` / `dot_f32_avx512vl`: AVX-512 native `f32` kernels.
//! - `scalar`: reference scalar implementations.

/// AVX2 4x dot-product kernels using native `f32` weights.
pub mod dot_f32_avx2;
/// AVX-512 4x dot-product kernels using native `f32` weights.
#[cfg(nam_avx512)]
#[cfg_attr(docsrs, doc(cfg(all(feature = "avx512", target_arch = "x86_64"))))]
pub mod dot_f32_avx512;
/// AVX-512VL 4x dot-product kernels using native `f32` weights.
#[cfg(nam_avx512)]
#[cfg_attr(docsrs, doc(cfg(all(feature = "avx512", target_arch = "x86_64"))))]
pub mod dot_f32_avx512vl;
pub(crate) mod kernel_macro;
/// Scalar reference 4x dot-product kernels.
pub mod scalar;

pub use dot_f32_avx2::dot_product_4x_f32_avx2;
pub(crate) use dot_f32_avx2::{
    dot_product_4x_f32_accumulate_avx2, dot_product_4x_f32_dual_accumulate_avx2,
    dot_product_4x_f32_dual_avx2,
};
#[cfg(all(test, nam_avx512))]
pub(crate) use dot_f32_avx512::*;
#[cfg(nam_avx512)]
pub(crate) use dot_f32_avx512vl::*;
pub use scalar::*;

#[cfg(test)]
#[path = "dot_4x_test.rs"]
mod dot_4x_test;
