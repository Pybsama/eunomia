//! Shared runtime precision constructors, accessors, and basic operations
//! (`conj`, `proj`, `norm_sqr`, `abs`, `norm`, `arg`) on [`Complex<BigFloat>`].

use crate::exact::bigint::{add_mag, mul_mag, shl_mag};
use crate::types::Complex;

use super::limbs::{bit_len, isqrt_rem};
use super::{BigFloat, Kind};

/// Exact single-rounded `sqrt(x^2 + y^2)` for two finite nonzero `BigFloat`s.
pub(crate) fn hypot_finite_exact(x: &BigFloat, y: &BigFloat, prec: u32) -> BigFloat {
    let p = BigFloat::clamp_prec(prec);
    let (
        Kind::Finite {
            sig: sx, exp: ex, ..
        },
        Kind::Finite {
            sig: sy, exp: ey, ..
        },
    ) = (&x.kind, &y.kind)
    else {
        return BigFloat::nan(p);
    };
    let (sl, pl, el, es) = if *ex >= *ey {
        (sx, x.prec, *ex, *ey)
    } else {
        (sy, y.prec, *ey, *ex)
    };
    let gap = el.saturating_sub(es);
    // If `small / large < 2^(-(p + 6))`, `small^2 / (2*large^2) < 2^(-(2p + 12))`,
    // so `sqrt(large^2 + small^2) = large + tiny_positive`.
    let k = pl.max(p).saturating_add(6);
    if gap > i64::from(k) {
        let l_scaled = shl_mag(sl, (k - pl) as usize);
        let exp2 = el.saturating_sub(i64::from(k));
        return BigFloat::round_dyadic(false, &l_scaled, exp2, p, true);
    }
    let ex2 = *ex - i64::from(x.prec);
    let ey2 = *ey - i64::from(y.prec);
    let base = ex2.min(ey2);
    let xs = shl_mag(sx, (ex2 - base) as usize);
    let ys = shl_mag(sy, (ey2 - base) as usize);
    let sum_sq = add_mag(&mul_mag(&xs, &xs), &mul_mag(&ys, &ys));
    let cur_bits = bit_len(&sum_sq);
    let need_bits = 2 * (p as usize + 2);
    let mut shift = need_bits.saturating_sub(cur_bits);
    if shift & 1 != 0 {
        shift += 1;
    }
    let scaled = shl_mag(&sum_sq, shift);
    let k_exp = base - (shift as i64 >> 1);
    let (s, r) = isqrt_rem(&scaled);
    BigFloat::round_dyadic(false, &s, k_exp, p, !r.is_empty())
}

impl Complex<BigFloat> {
    /// Construct a complex value whose real and imaginary parts share runtime
    /// precision `prec` (rounding each part to nearest, ties to even).
    #[must_use]
    pub fn with_precision(
        re: impl core::borrow::Borrow<BigFloat>,
        im: impl core::borrow::Borrow<BigFloat>,
        prec: u32,
    ) -> Self {
        let p = BigFloat::clamp_prec(prec);
        Self::new(re.borrow().to_precision(p), im.borrow().to_precision(p))
    }

    /// Construct from a pair of `f64` values rounded to shared precision `prec`.
    #[must_use]
    pub fn from_f64_pair(re: f64, im: f64, prec: u32) -> Self {
        let p = BigFloat::clamp_prec(prec);
        Self::new(BigFloat::from_f64(re, p), BigFloat::from_f64(im, p))
    }

    /// Construct `re + 0i` at shared precision `prec`.
    #[must_use]
    pub fn from_real_with_precision(re: f64, prec: u32) -> Self {
        let p = BigFloat::clamp_prec(prec);
        Self::new(BigFloat::from_f64(re, p), BigFloat::zero(p))
    }

    /// Additive identity `0 + 0i` at shared precision `prec`.
    #[must_use]
    pub fn zero_with_precision(prec: u32) -> Self {
        let p = BigFloat::clamp_prec(prec);
        Self::new(BigFloat::zero(p), BigFloat::zero(p))
    }

    /// Multiplicative identity `1 + 0i` at shared precision `prec`.
    #[must_use]
    pub fn one_with_precision(prec: u32) -> Self {
        let p = BigFloat::clamp_prec(prec);
        Self::new(BigFloat::one(p), BigFloat::zero(p))
    }

    /// Imaginary unit `0 + 1i` at shared precision `prec`.
    #[must_use]
    pub fn i_with_precision(prec: u32) -> Self {
        let p = BigFloat::clamp_prec(prec);
        Self::new(BigFloat::zero(p), BigFloat::one(p))
    }

    /// Runtime significand precision of this complex value in bits.
    ///
    /// When both parts share precision `p` (the standard invariant), returns `p`.
    /// If constructed directly with differing part precisions, returns `max(re.precision(), im.precision())`.
    #[inline]
    #[must_use]
    pub fn precision(&self) -> u32 {
        self.re.precision().max(self.im.precision())
    }

    /// Individual precisions `(re.precision(), im.precision())`.
    #[inline]
    #[must_use]
    pub const fn parts_precision(&self) -> (u32, u32) {
        (self.re.precision(), self.im.precision())
    }

    /// Returns `true` if `re` and `im` have identical runtime precision.
    #[inline]
    #[must_use]
    pub const fn has_shared_precision(&self) -> bool {
        self.re.precision() == self.im.precision()
    }

    /// Round both parts to shared precision `prec` (round-to-nearest ties-to-even).
    #[must_use]
    pub fn to_precision(&self, prec: u32) -> Self {
        let p = BigFloat::clamp_prec(prec);
        Self::new(self.re.to_precision(p), self.im.to_precision(p))
    }

    /// Returns `true` if both components are finite.
    #[inline]
    #[must_use]
    pub const fn is_finite(&self) -> bool {
        self.re.is_finite() && self.im.is_finite()
    }

    /// Returns `true` if either component is `NaN`.
    #[inline]
    #[must_use]
    pub const fn is_nan(&self) -> bool {
        self.re.is_nan() || self.im.is_nan()
    }

    /// Structural bit-for-bit equality (including precision, signed zeros, and `NaN`).
    #[must_use]
    pub fn same_bits(&self, other: &Self) -> bool {
        self.re.same_bits(&other.re) && self.im.same_bits(&other.im)
    }

    /// Complex conjugate `re - im·i` (exact, preserves precision and signed zeros).
    #[must_use]
    pub fn conj(&self) -> Self {
        let p = self.precision();
        Self::new(self.re.to_precision(p), self.im.neg_exact().to_precision(p))
    }

    /// Projection onto the Riemann sphere (C99 Annex G `cproj` / GNU MPC `mpc_proj`).
    ///
    /// Maps any value with an infinite real or imaginary part to
    /// `+∞ + i·copysign(0, im)`. Leaves all finite and NaN-only values unchanged.
    #[must_use]
    pub fn proj(&self) -> Self {
        let p = self.precision();
        if self.re.is_infinite() || self.im.is_infinite() {
            Self::new(
                BigFloat::infinity(p),
                BigFloat::signed_zero(self.im.is_sign_negative(), p),
            )
        } else {
            self.to_precision(p)
        }
    }

    /// Correctly rounded squared magnitude `re^2 + im^2` at `self.precision()`.
    #[must_use]
    pub fn norm_sqr(&self) -> BigFloat {
        let p = self.precision();
        if self.re.is_infinite() || self.im.is_infinite() {
            return BigFloat::infinity(p);
        }
        if self.is_nan() {
            return BigFloat::nan(p);
        }
        BigFloat::sum_of_two_products(&self.re, &self.re, &self.im, &self.im, false, p)
    }

    /// Correctly rounded Euclidean magnitude `|self| = sqrt(re^2 + im^2)`
    /// (matches GNU MPC `mpc_abs` and C99 `cabs`).
    #[must_use]
    pub fn abs(&self) -> BigFloat {
        let p = self.precision();
        if self.re.is_infinite() || self.im.is_infinite() {
            return BigFloat::infinity(p);
        }
        if self.is_nan() {
            return BigFloat::nan(p);
        }
        if self.re.is_zero() {
            return self.im.abs().to_precision(p);
        }
        if self.im.is_zero() {
            return self.re.abs().to_precision(p);
        }
        hypot_finite_exact(&self.re, &self.im, p)
    }

    /// Alias for [`abs`](Self::abs) matching `Complex<f64>::norm`.
    #[inline]
    #[must_use]
    pub fn norm(&self) -> BigFloat {
        self.abs()
    }

    /// Correctly rounded argument (phase) `atan2(im, re)` in `[-π, π]`
    /// following C99 Annex G signed-zero conventions (matches GNU MPC `mpc_arg`).
    #[must_use]
    pub fn arg(&self) -> BigFloat {
        self.im.atan2_prec(&self.re, self.precision())
    }
}
