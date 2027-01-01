// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Fábio Henrique de Lima Silva (fhl.bsb@gmail.com) All rights reserved.
// SAFETY: Preconditions (alignment, bounds, size) are guaranteed by caller of this SIMD/unsafe function.
#![warn(clippy::undocumented_unsafe_blocks)]

//! Common foundation for mathematical operations and SIMD.
//!
//! This module contains the structural definitions that allow NeuralAmpModeler-rs to be
//! hardware-agnostic while maintaining native performance.
//!
//! # Components
//! - `traits`: The `SimdMath` trait defining the interface for all kernels.
//! - `dispatch`: Dynamic architecture selection mechanism (AVX2, AVX-512, etc.).
//! - `avx2_impl` / `avx512`: Concrete kernel implementations for x86-64.
//! - `scalar_ref`: Fallback implementations for compatibility and testing.
//! - `aligned`: Structures to guarantee memory alignment (RT-Safety).

/// 64-byte aligned memory primitives: `Aligned64` newtype and `AlignedVec`.
pub mod aligned;
/// AVX2 kernel implementations: activations, DSP, GEMV, reductions.
pub(crate) mod avx2_impl;
/// Half-precision (f16/bf16) conversion and helper types.
pub mod half;
/// Huge-page allocation support: `HugePageVec` for 2 MB TLB-friendly buffers.
#[doc(hidden)]
pub mod huge_alloc;
pub use huge_alloc::HugePageVec;
/// AVX-512 kernel implementations: activations, DSP, reductions.
///
/// **Notice:** AVX-512 is discouraged in production. See `docs/audio_fidelity_map.md` and `docs/architecture.md`.
#[cfg(nam_avx512)]
#[cfg_attr(docsrs, doc(cfg(all(feature = "avx512", target_arch = "x86_64"))))]
pub mod avx512;
/// Unit tests for the common math infrastructure.
#[cfg(test)]
pub mod common_test;
/// Instruction set dispatch: runtime CPU feature detection and ISA selection.
pub mod dispatch;
/// Kahan compensated summation: error-bounded floating-point accumulation kernels.
pub mod kahan;
/// Common mathematical operations and SIMD utility functions.
pub mod ops;
/// Scalar reference implementations: portable fallback kernels for testing and oracles.
#[doc(hidden)]
pub mod scalar_ref;
/// SIMD traits: abstract interfaces for architecture-specific math kernels.
pub mod traits;
/// General-purpose SIMD utility functions (horizontal sums, shuffles, broadcasts).
pub mod utility;

pub use aligned::Aligned64;
pub use aligned::AlignedVec;
pub use avx2_impl::Avx2Math;
/// aarch64 name for the 256-bit kernel family. `Avx2Math` runs on aarch64 through the NEON
/// layer (each 256-bit operation is two 128-bit NEON operations, same per-lane order), so this
/// alias is additive and carries no separate implementation.
#[cfg(target_arch = "aarch64")]
#[cfg_attr(docsrs, doc(cfg(target_arch = "aarch64")))]
pub type NeonMath = Avx2Math;
#[cfg(nam_avx512)]
#[cfg_attr(docsrs, doc(cfg(all(feature = "avx512", target_arch = "x86_64"))))]
pub use avx512::Avx512Math;
pub use dispatch::{InstructionSet, SIMD_MATH, SimdMathConfig};
pub use dispatch::{
    IsaOverrideError, avx512_capability_complete, decode_isa_override, effective_instruction_set,
    encode_isa_override,
};
#[cfg(any(test, feature = "testing"))]
#[cfg_attr(docsrs, doc(cfg(feature = "testing")))]
pub use dispatch::{clear_test_isa_override, set_test_isa_override};
#[cfg(nam_avx512)]
#[cfg_attr(docsrs, doc(cfg(all(feature = "avx512", target_arch = "x86_64"))))]
pub use dispatch::{has_full_avx512, missing_avx512_features};
/// Kahan compensated summation types and accumulator.
pub use kahan::{Kahan4F32, KahanF32, kahan_add};
pub use ops::*;
pub use scalar_ref::*;
pub use traits::SimdMath;
pub use utility::*;

/// Macro for dynamic SIMD dispatch based on global configuration.
///
/// Dispatches execution to the optimal SIMD math implementation ([`Avx2Math`] or
/// [`Avx512Math`]) based on the detected host CPU capabilities or test overrides.
///
/// # Baseline and Dynamic Dispatch Policy
/// - **Baseline (`x86-64-v3`):** The crate compiles unconditionally with AVX2 + FMA + BMI2
///   support. [`Avx2Math`] is the default baseline backend.
/// - **Upward-only Dispatch:** Runtime CPU feature detection (`SIMD_MATH` via `detect_best_simd`)
///   checks for AVX-512 (`avx512f` + `avx512vl` + `avx512bw` + `avx512dq`). If supported and the `avx512` Cargo feature is enabled,
///   [`InstructionSet::Avx512`] is active.
/// - **Production Inference is `f32`:** Runtime detection never selects a BF16 backend; the
///   [`InstructionSet::Avx512`] path runs [`Avx512Math`] (f32) to ensure numerical parity with C++ NAMCore.
///
/// # Modes
/// - **Mode 1 (Generic Method):** `dispatch_simd!(target, method, args...)`
///   Calls `$target.$method::<Avx512Math>(...)` (with feature) or `$target.$method::<Avx2Math>(...)`.
/// - **Mode 2 (Specific Method / Multi-branch):** `dispatch_simd!(@ target, m512, m256, args...)`
///   Calls `$target.$m512(...)` for AVX-512 arms (with feature), and `$target.$m256(...)` for AVX2.
/// - **Mode 3 (Static Associated Function):** `dispatch_simd!(method(args...))`
///   Calls `<Avx512Math as SimdMath>::$method(...)` (with feature) or `<Avx2Math as SimdMath>::$method(...)`.
///   Every `SimdMath` kernel is an `unsafe fn`, and the macro does not wrap it: the caller must
///   place the invocation in an `unsafe` block that also covers the argument expressions.
///
/// # Test Overrides
/// Checks `TEST_ISA_OVERRIDE` via [`effective_instruction_set()`] before consulting
/// `SIMD_MATH.instruction_set`. This allows integration tests (such as `tests/parity/isa_parity.rs`)
/// to deterministically force an ISA path in serial execution.
#[cfg(nam_avx512)]
macro_rules! dispatch_simd {
    // Mode 2: Dispatch to specific methods of an object (e.g.: lstm.rs)
    (@ $target:expr, $m512:ident, $m256:ident $(, $arg:expr)*) => {
        {
            let __isa = $crate::math::common::effective_instruction_set();
            if __isa == $crate::math::common::InstructionSet::Avx512 {
                $target.$m512($($arg),*)
            } else {
                $target.$m256($($arg),*)
            }
        }
    };

    // Mode 1: Dispatch to generic method of an object (e.g.: wavenet.rs)
    ($target:expr, $method:ident $(, $arg:expr)*) => {
        {
            let __isa = $crate::math::common::effective_instruction_set();
            if __isa == $crate::math::common::InstructionSet::Avx512 {
                $target.$method::<$crate::math::common::Avx512Math>($($arg),*)
            } else {
                $target.$method::<$crate::math::common::Avx2Math>($($arg),*)
            }
        }
    };

    // Mode 3: Static dispatch to SimdMath trait associated functions.
    // The expansion is an `unsafe` call chain: the caller must be in an
    // `unsafe` context that covers both the kernel and its arguments.
    ($method:ident ($($arg:expr),*)) => {
        {
            use $crate::math::common::traits::SimdMath;
            let __isa = $crate::math::common::effective_instruction_set();
            if __isa == $crate::math::common::InstructionSet::Avx512 {
                $crate::math::common::Avx512Math::$method($($arg),*)
            } else {
                $crate::math::common::Avx2Math::$method($($arg),*)
            }
        }
    };
}

/// Macro for dynamic SIMD dispatch based on global configuration (AVX2 baseline).
///
/// In this default configuration (`feature = "avx512"` disabled), all invocations
/// directly resolve to [`Avx2Math`] with zero branching, zero function pointers,
/// and no compilation of AVX-512 symbols.
#[cfg(not(nam_avx512))]
macro_rules! dispatch_simd {
    // Mode 2: Dispatch to specific methods of an object (e.g.: lstm.rs)
    (@ $target:expr, $m512:ident, $m256:ident $(, $arg:expr)*) => {
        {
            $target.$m256($($arg),*)
        }
    };

    // Mode 1: Dispatch to generic method of an object (e.g.: wavenet.rs)
    ($target:expr, $method:ident $(, $arg:expr)*) => {
        {
            $target.$method::<$crate::math::common::Avx2Math>($($arg),*)
        }
    };

    // Mode 3: Static dispatch to SimdMath trait associated functions.
    // The expansion is an `unsafe` call: the caller must be in an `unsafe`
    // context that covers both the kernel and its arguments.
    ($method:ident ($($arg:expr),*)) => {
        {
            use $crate::math::common::traits::SimdMath;
            <$crate::math::common::Avx2Math as SimdMath>::$method($($arg),*)
        }
    };
}

/// Mode 3 kernels are `unsafe fn`: the invocation must sit inside an `unsafe` block that also covers its
/// arguments. Dispatch does not add an `unsafe` boundary of its own.
///
/// The ISA requirement is a build/runtime precondition, not a check performed per call: `x86_64`
/// builds assume the x86-64-v3 (AVX2 + FMA) baseline, and the `avx512` selection trusts the validated
/// detection state read by [`effective_instruction_set()`]. Pointer validity, bounds, alignment,
/// aliasing, and initialized-data requirements of each kernel remain the caller's obligation.
pub(crate) use dispatch_simd;
