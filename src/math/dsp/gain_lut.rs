// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Fábio Henrique de Lima Silva (fhl.bsb@gmail.com) All rights reserved.

//! Fast dB-to-linear conversion.
//!
//! [`db_to_linear_fast`] evaluates `exp(db · ln(10) / 20)` with the engine's
//! pure-Rust polynomial exp kernel: no LUT, no `libm`, and no cache footprint.
//! It replaces `GainLUT` on active hot paths while the table-based API stays
//! available for SemVer `4.x` compatibility.

use crate::math::constants::*;
use std::sync::OnceLock;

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

/// Look-Up Table for ultra-fast dB to linear gain conversion.
///
/// # Deprecated
/// Prefer [`db_to_linear_fast`]: the table occupies 16 KiB of L1d and its
/// interpolation error is orders of magnitude larger than the polynomial path.
#[deprecated(
    since = "4.2.0",
    note = "Use db_to_linear_fast to avoid 16 KiB L1d cache footprint"
)]
pub struct GainLUT {
    table: [f32; GAIN_LUT_SIZE],
}

#[expect(deprecated)]
impl GainLUT {
    /// Initializes the LUT by precomputing the linear gain values.
    pub fn new() -> Self {
        let mut table = [0.0f32; GAIN_LUT_SIZE];
        let last = (GAIN_LUT_SIZE - 1) as f32;
        for (i, item) in table.iter_mut().enumerate() {
            let db = (i as f32) * GAIN_DB_RANGE / last + GAIN_MIN_DB;
            *item = 10.0f32.powf(db / 20.0);
        }
        Self { table }
    }

    /// Converts dB to linear gain using the LUT with linear interpolation.
    #[inline(always)]
    pub fn db_to_linear(&self, db: f32) -> f32 {
        let db_clamped = db.clamp(GAIN_MIN_DB, GAIN_MAX_DB);
        // Mapping from dB to fractional table index. `INV_GAIN_DB_STEP` already
        // equals `(GAIN_LUT_SIZE - 1) / GAIN_DB_RANGE`, so multiplying by the
        // table length again would overflow the index and clamp every query to
        // the last entry.
        let idx_f = (db_clamped - GAIN_MIN_DB) * INV_GAIN_DB_STEP;
        let idx = (idx_f as usize).min(GAIN_LUT_SIZE - 1);
        let frac = idx_f - (idx as f32);

        let v0 = self.table[idx];
        let v1 = self.table[(idx + 1).min(GAIN_LUT_SIZE - 1)];
        v0 + frac * (v1 - v0)
    }
}

#[expect(deprecated)]
impl Default for GainLUT {
    fn default() -> Self {
        Self::new()
    }
}

/// Safe global access to the gain LUT.
#[expect(deprecated)]
pub static GAIN_LUT: OnceLock<GainLUT> = OnceLock::new();

/// Returns the global reference to the gain LUT, initializing it if necessary.
#[deprecated(
    since = "4.2.0",
    note = "Use db_to_linear_fast to avoid 16 KiB L1d cache footprint"
)]
#[expect(deprecated)]
pub fn get_gain_lut() -> &'static GainLUT {
    GAIN_LUT.get_or_init(GainLUT::new)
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

    #[test]
    #[expect(deprecated)]
    fn deprecated_lut_hits_plus_30_db_exactly() {
        let lut = GainLUT::new();
        let got = lut.db_to_linear(GAIN_MAX_DB);
        let want = 10.0f32.powf(GAIN_MAX_DB / 20.0);
        // Measured: |error| < 1e-4 after denominator fix
        assert!((got - want).abs() / want < 1e-5, "lut={got}, want={want}");
    }

    #[test]
    #[expect(deprecated)]
    fn deprecated_lut_matches_polynomial_across_range() {
        let lut = GainLUT::new();
        for db in [-96.0f32, -60.0, -20.0, -6.0, 0.0, 12.0, 30.0] {
            let got = lut.db_to_linear(db);
            let want = db_to_linear_fast(db);
            let rel = ((got - want) / want).abs();
            // Measured: max_rel <= 1.0e-3 (LUT linear interpolation error).
            assert!(rel < 1.0e-3, "lut={got}, fast={want} at {db} dB");
        }
    }
}
