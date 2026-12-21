// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Fábio Henrique de Lima Silva (fhl.bsb@gmail.com) All rights reserved.

//! Modularized Fused Residual Batch GEMM kernels across ISAs.

mod avx2;
#[cfg(nam_avx512)]
mod avx512;
#[cfg(test)]
mod scalar;

pub(crate) use avx2::*;
pub use avx2::{fused_gemm_residual_batch_f32_12x12, fused_gemm_residual_batch_f32_const};
#[cfg(nam_avx512)]
pub(crate) use avx512::*;
#[cfg(test)]
pub(crate) use scalar::*;

#[cfg(test)]
#[path = "fused_residual_batch_test.rs"]
mod tests;
