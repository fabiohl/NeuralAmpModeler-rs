// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Fábio Henrique de Lima Silva (fhl.bsb@gmail.com) All rights reserved.

//! 4x Dot Product Kernels (ILP interleaved, dual frame, batch) — AVX2 and AVX-512.
//!
//! Organized into submodules by ISA and variant:
//! - `avx2` / `avx2_dual`: AVX2 kernels with F16C.
//! - `avx512` / `avx512_dual`: AVX-512 kernels with permutexvar.
//! - `scalar`: reference scalar implementations.

/// AVX2 single-frame 4x dot-product kernels (F16C weights).
pub mod avx2;
/// AVX2 dual-frame 4x dot-product kernels (F16C weights).
pub mod avx2_dual;
/// AVX-512 single-frame 4x dot-product kernels (F16C weights).
#[cfg(nam_avx512)]
#[cfg_attr(docsrs, doc(cfg(feature = "avx512")))]
pub mod avx512;
/// AVX-512 dual-frame 4x dot-product kernels (F16C weights).
#[cfg(nam_avx512)]
#[cfg_attr(docsrs, doc(cfg(feature = "avx512")))]
pub mod avx512_dual;
/// AVX2 4x dot-product kernels using native `f32` weights.
pub mod dot_f32_avx2;
/// AVX-512 4x dot-product kernels using native `f32` weights.
#[cfg(nam_avx512)]
#[cfg_attr(docsrs, doc(cfg(feature = "avx512")))]
pub mod dot_f32_avx512;
/// AVX-512VL 4x dot-product kernels using native `f32` weights.
#[cfg(nam_avx512)]
#[cfg_attr(docsrs, doc(cfg(feature = "avx512")))]
pub mod dot_f32_avx512vl;
pub(crate) mod kernel_macro;
/// Scalar reference 4x dot-product kernels.
pub mod scalar;

pub use avx2::*;
pub use avx2_dual::*;
#[cfg(nam_avx512)]
#[cfg_attr(docsrs, doc(cfg(feature = "avx512")))]
pub use avx512::*;
#[cfg(nam_avx512)]
#[cfg_attr(docsrs, doc(cfg(feature = "avx512")))]
pub use avx512_dual::*;
pub use dot_f32_avx2::*;
#[cfg(nam_avx512)]
#[cfg_attr(docsrs, doc(cfg(feature = "avx512")))]
pub use dot_f32_avx512::*;
#[cfg(nam_avx512)]
#[cfg_attr(docsrs, doc(cfg(feature = "avx512")))]
pub use dot_f32_avx512vl::*;
pub use scalar::*;

#[cfg(test)]
#[path = "dot_4x_test.rs"]
mod dot_4x_test;
