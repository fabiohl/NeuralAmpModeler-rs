// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Fábio Henrique de Lima Silva (fhl.bsb@gmail.com) All rights reserved.

//! Fast dB-to-linear conversion.
//!
//! [`db_to_linear_fast`] evaluates `exp(db · ln(10) / 20)` with the engine's
//! pure-Rust polynomial exp kernel: no LUT, no `libm`, and no cache footprint.

use crate::math::constants::*;

/// Natural-log factor converting dB to the `exp` argument (`ln(10) / 20`).
const LN10_OVER_20: f64 = std::f64::consts::LN_10 / 20.0;
/// Lower bound accepted by [`db_to_linear_fast`] before clamping.
pub const DB_TO_LINEAR_MIN_DB: f32 = -120.0;
/// Upper bound accepted by [`db_to_linear_fast`] before clamping.
pub const DB_TO_LINEAR_MAX_DB: f32 = 60.0;

/// Wide-accumulator variant of the engine's Cody-Waite/Taylor exp kernel.
///
/// The same degree-7 Taylor coefficients are evaluated in `f64` because the
/// `f32` activation kernel accumulates up to `~6.4e-7` relative error, above
/// the `5e-7` contract for gain conversion. Range reduction is `x = k·ln2 + r`
/// with `|r| ≤ ln2/2`, and `2^k` is built by exponent-bit assembly (no `libm`).
#[inline]
pub(crate) fn exp_poly_f64(x: f64) -> f64 {
    let x = x.clamp(-40.0, 40.0);
    let k = (x * f64::from(POLY_LOG2_E)).round_ties_even();
    let r = (-k).mul_add(f64::from(POLY_LN2), x);

    let mut p: f64 = 1.0 / 5040.0;
    p = p.mul_add(r, f64::from(POLY_EXP_C6));
    p = p.mul_add(r, f64::from(POLY_EXP_C5));
    p = p.mul_add(r, f64::from(POLY_EXP_C4));
    p = p.mul_add(r, f64::from(POLY_EXP_C3));
    p = p.mul_add(r, f64::from(POLY_EXP_C2));
    p = p.mul_add(r, 1.0);
    p = p.mul_add(r, 1.0);

    let scale = f64::from_bits(((k as i64 + 1023) as u64) << 52);
    p * scale
}

/// Converts `db` to a linear gain using the polynomial exp kernel.
///
/// The result is bit-exact `1.0` at `0 dB`, clamped to
/// `[DB_TO_LINEAR_MIN_DB, DB_TO_LINEAR_MAX_DB]`, and `0.0` for non-finite
/// inputs. Maximum relative error is below `5e-7` over the clamped range.
#[inline]
pub fn db_to_linear_fast(db: f32) -> f32 {
    if db == 0.0 {
        return 1.0;
    }
    if !db.is_finite() {
        return 0.0;
    }
    let x = f64::from(db.clamp(DB_TO_LINEAR_MIN_DB, DB_TO_LINEAR_MAX_DB)) * LN10_OVER_20;
    exp_poly_f64(x) as f32
}

#[cfg(test)]
mod tests {
    use super::*;

    fn exact(db: f32) -> f64 {
        10.0_f64.powf(f64::from(db) / 20.0)
    }

    #[test]
    fn db_to_linear_fast_is_exact_at_zero_and_handles_non_finite() {
        assert_eq!(db_to_linear_fast(0.0), 1.0);
        assert_eq!(db_to_linear_fast(f32::NAN), 0.0);
        assert_eq!(db_to_linear_fast(f32::INFINITY), 0.0);
        assert_eq!(db_to_linear_fast(f32::NEG_INFINITY), 0.0);
        assert!(db_to_linear_fast(1000.0).is_finite());
        assert!(db_to_linear_fast(-1000.0).is_finite());
    }

    #[test]
    fn db_to_linear_fast_relative_error_below_5e7() {
        let mut max_rel = 0.0f64;
        for i in 0..=10_000 {
            let db = -96.0 + (126.0 * i as f32) / 10_000.0;
            let got = f64::from(db_to_linear_fast(db));
            let want = exact(db);
            max_rel = max_rel.max(((got - want) / want).abs());
        }
        // Measured: max_rel_err ≈ 2.5e-7 (f32 rounding floor)
        assert!(max_rel < 5e-7, "max relative error too high: {max_rel:e}");
        let plus30 = f64::from(db_to_linear_fast(30.0));
        assert!(((plus30 - exact(30.0)) / exact(30.0)).abs() < 5e-7);
    }
}
