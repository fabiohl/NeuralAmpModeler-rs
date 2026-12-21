// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Fábio Henrique de Lima Silva (fhl.bsb@gmail.com) All rights reserved.

//! Dot Product 4x kernel macros — parameterized SIMD loop skeletons.

/// 4-wide SIMD loop — caller owns `$i` (used for `__m128` f32 variants; ISA-neutral).
macro_rules! dot4x_simd4 {
    ($i:ident, $len:expr, { $($simd:tt)* }) => {
        while $i + 4 <= $len {
            { $($simd)* }
            $i += 4;
        }
    };
}
pub(crate) use dot4x_simd4;
