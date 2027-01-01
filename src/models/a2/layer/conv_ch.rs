// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Fábio Henrique de Lima Silva (fhl.bsb@gmail.com) All rights reserved.

//! CH-specialized convolution wrapper (`CH = 3` and `CH = 8`) for A2 fast paths.

use super::super::conv1d::A2Conv1d;
use super::super::conv1d_ch::A2Conv1dCh;
use crate::math::common::AlignedVec;

/// CH-optimized conv wrapper (enum dispatch).
///
/// Both variants hold the same underlying `A2Conv1dCh<CH>` type; the enum
/// preserves the monomorphized type so the hot-path can call the correct
/// SIMD kernel without indirect dispatch.
pub enum A2ConvCh {
    /// CH=3 variant (SSE 128-bit, stride-16).
    Ch3(A2Conv1dCh<3>),
    /// CH=8 variant (AVX2 256-bit, stride-64).
    Ch8(A2Conv1dCh<8>),
}

impl A2ConvCh {
    /// Returns the number of heap bytes owned by this CH-specialized conv.
    #[inline]
    pub fn memory_bytes(&self) -> usize {
        match self {
            Self::Ch3(conv) => conv.memory_bytes(),
            Self::Ch8(conv) => conv.memory_bytes(),
        }
    }

    /// Constructs a CH-specialized convolution wrapper from a standard `A2Conv1d`
    /// when the geometry matches the CH=3 or CH=8 fast-path (`groups == 1`,
    /// `in_ch == out_ch ∈ {3, 8}`, `kernel ∈ {6, 15}`, `do_bias`, `interleave_width == 4`).
    pub fn try_from_conv(conv: &A2Conv1d) -> Option<Self> {
        let A2Conv1d::Standard(c) = conv else {
            return None;
        };
        if !c.do_bias || c.interleave_width != 4 || c.in_ch != c.out_ch {
            return None;
        }
        if c.kernel != 6 && c.kernel != 15 {
            return None;
        }
        match c.out_ch {
            3 => Some(Self::Ch3(deinterleave_4wide_to_ch::<3>(c)?)),
            8 => Some(Self::Ch8(deinterleave_4wide_to_ch::<8>(c)?)),
            _ => None,
        }
    }
}

fn deinterleave_4wide_to_ch<const CH: usize>(
    c: &crate::models::wavenet::conv1d_dyn::Conv1dDyn,
) -> Option<A2Conv1dCh<CH>> {
    let ch_pad = super::super::conv1d_ch::ch_pad::<CH>();
    let num_blocks = CH.div_ceil(4);
    let expected_w = num_blocks
        .checked_mul(4)?
        .checked_mul(CH)?
        .checked_mul(c.kernel)?;
    if c.weights.len() < expected_w || c.bias.len() < CH {
        return None;
    }
    let stride = ch_pad * ch_pad;
    let mut weights = AlignedVec::new(c.kernel * stride, 0.0f32).ok()?;
    for b in 0..num_blocks {
        for k in 0..c.kernel {
            for in_c in 0..CH {
                for lane in 0..4 {
                    let out_c = b * 4 + lane;
                    if out_c < CH {
                        let src = b * (c.kernel * CH * 4) + k * (CH * 4) + in_c * 4 + lane;
                        let dst = k * stride + in_c * ch_pad + out_c;
                        weights[dst] = c.weights[src];
                    }
                }
            }
        }
    }
    let mut bias = AlignedVec::new(ch_pad, 0.0f32).ok()?;
    bias[..CH].copy_from_slice(&c.bias[..CH]);
    Some(A2Conv1dCh {
        weights,
        bias,
        dilation: c.dilation,
        kernel: c.kernel,
    })
}
