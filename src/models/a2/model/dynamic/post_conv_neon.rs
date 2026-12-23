// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Fábio Henrique de Lima Silva (fhl.bsb@gmail.com) All rights reserved.

//! Chunk-batched AArch64 NEON post-convolution pipeline for `WaveNetA2Dyn`.
//!
//! When a layer has no active FiLM, no gating/blending, no `head1x1`, and dense
//! (`groups <= 1`) mixin and `l1x1`, this module processes the entire tiled
//! chunk (`nf <= WAVENET_MAX_NUM_FRAMES`) in four cache-friendly NEON passes:
//! 1. Batched input mixin (using condition tiles packed once per chunk)
//! 2. Whole-chunk activation (fast NEON LeakyReLU or chunk-wide `SimdMath`)
//! 3. Contiguous head accumulation
//! 4. Frame-batched L1x1 residual accumulation directly into `layer_in`

#![cfg(target_arch = "aarch64")]

mod dispatch;
mod film_activation;
mod gating;
mod l1x1;
mod mixin;
mod pack;
mod post_conv;

pub(crate) use dispatch::layer_post_conv_block_neon;
pub(crate) use pack::pack_condition_tiles_neon;
