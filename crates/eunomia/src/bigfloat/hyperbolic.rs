//! Arbitrary-precision real hyperbolic and inverse hyperbolic functions
//! (`sinh`, `cosh`, `tanh`, `asinh`, `acosh`, `atanh`) with Ziv rounding.

use super::consts::ln_2_raw;
use super::exp_ln::{atanh_small_raw, exp_raw, expm1_small_raw, ln_1p_small_raw, ln_raw, ziv_real};
use super::{BigFloat, Kind};

/// Working-precision `sinh(x)` for finite nonzero `x`, accurate to `w - 10` bits.
pub(crate) fn sinh_raw(x: &BigFloat, w: u32) -> BigFloat {
    let w_work = w.saturating_add(24);
    if x.exponent().is_some_and(|e| e <= 0) {
        let em = expm1_small_raw(x, w_work);
        let one = BigFloat::one(w_work);
        let denom = one.add_prec(&em, w_work);
        return em.add_prec(&em.div_prec(&denom, w_work), w).mul_pow2(-1);
    }
    let ex = exp_raw(&x.abs(), w_work);
    if !ex.is_finite() {
        return BigFloat::signed_infinity(x.is_sign_negative(), w);
    }
    let inv = BigFloat::one(w_work).div_prec(&ex, w_work);
    let mag = ex.sub_prec(&inv, w).mul_pow2(-1);
    mag.copysign(x)
}

/// Working-precision `cosh(x)` for finite nonzero `x`, accurate to `w - 10` bits.
pub(crate) fn cosh_raw(x: &BigFloat, w: u32) -> BigFloat {
    let w_work = w.saturating_add(24);
    let ex = exp_raw(&x.abs(), w_work);
    if !ex.is_finite() {
        return BigFloat::infinity(w);
    }
    let inv = BigFloat::one(w_work).div_prec(&ex, w_work);
    ex.add_prec(&inv, w).mul_pow2(-1)
}

/// Working-precision `tanh(x)` for finite nonzero `x`, accurate to `w - 10` bits.
pub(crate) fn tanh_raw(x: &BigFloat, w: u32) -> BigFloat {
    let w_work = w.saturating_add(24);
    let ax = x.abs();
    if ax.exponent().is_some_and(|e| e > 29)
        || (ax.exponent().is_some_and(|e| e > 19) && i64::from(w_work) < (1_i64 << 19))
    {
        // `exp(-2|x|) < 2^(-w_work - 10)`: `tanh(|x|) = 1 - 2*exp(-2|x|)` rounds to `1`.
        return BigFloat::one(w).copysign(x);
    }
    let two_ax = ax.mul_pow2(1);
    let mag = if ax.exponent().is_some_and(|e| e <= 0) {
        let em = expm1_small_raw(&two_ax, w_work);
        let two = BigFloat::from_u64(2, w_work);
        em.div_prec(&em.add_prec(&two, w_work), w)
    } else {
        let e2 = exp_raw(&two_ax, w_work);
        if e2.is_finite() {
            let one = BigFloat::one(w_work);
            let two = BigFloat::from_u64(2, w_work);
            one.sub_prec(&two.div_prec(&e2.add_prec(&one, w_work), w_work), w)
        } else {
            BigFloat::one(w)
        }
    };
    mag.copysign(x)
}

/// Working-precision `asinh(x)` for finite nonzero `x`, accurate to `w - 12` bits.
pub(crate) fn asinh_raw(x: &BigFloat, w: u32) -> BigFloat {
    let w_work = w.saturating_add(32);
    let ax = x.abs();
    if ax.exponent().is_some_and(|e| e < -(i64::from(w_work)) - 8) {
        return x.to_precision(w);
    }
    let one = BigFloat::one(w_work);
    let mag = if ax.exponent().is_some_and(|e| e <= -2) {
        let x2 = ax.mul_prec(&ax, w_work);
        let root = one.add_prec(&x2, w_work).sqrt_prec(w_work);
        let arg = ax.add_prec(&x2.div_prec(&one.add_prec(&root, w_work), w_work), w_work);
        ln_1p_small_raw(&arg, w)
    } else if ax.exponent().is_some_and(|e| e > i64::from(w_work)) {
        // Huge `|x|`: `asinh(|x|) = ln(|x|) + ln(2) + O(1/x^2)`.
        ln_raw(&ax, w_work).add_prec(&ln_2_raw(w_work), w)
    } else {
        let x2 = ax.mul_prec(&ax, w_work);
        let root = one.add_prec(&x2, w_work).sqrt_prec(w_work);
        ln_raw(&ax.add_prec(&root, w_work), w)
    };
    mag.copysign(x)
}

/// Working-precision `acosh(x)` for finite `x > 1`, accurate to `w - 12` bits.
pub(crate) fn acosh_raw(x: &BigFloat, w: u32) -> BigFloat {
    let w_work = w.saturating_add(32);
    let one = BigFloat::one(w_work.max(x.prec));
    let d = x.sub_prec(&one, w_work.max(x.prec));
    if d.exponent().is_some_and(|e| e <= -4) {
        let xp1 = x.add_prec(&one, w_work);
        let root = d.mul_prec(&xp1, w_work).sqrt_prec(w_work);
        return ln_1p_small_raw(&d.add_prec(&root, w_work), w);
    }
    if x.exponent().is_some_and(|e| e > i64::from(w_work)) {
        return ln_raw(x, w_work).add_prec(&ln_2_raw(w_work), w);
    }
    let xp1 = x.add_prec(&one, w_work);
    let root = d.mul_prec(&xp1, w_work).sqrt_prec(w_work);
    ln_raw(&x.add_prec(&root, w_work), w)
}

/// Working-precision `atanh(x)` for finite `0 < |x| < 1`, accurate to `w - 12` bits.
pub(crate) fn atanh_raw(x: &BigFloat, w: u32) -> BigFloat {
    let w_work = w.saturating_add(32);
    let ax = x.abs();
    let mag = if ax.exponent().is_some_and(|e| e <= -2) {
        atanh_small_raw(&ax, w)
    } else {
        let one = BigFloat::one(w_work.max(ax.prec));
        let num = one.add_prec(&ax, w_work);
        let den = one.sub_prec(&ax, w_work.max(ax.prec));
        ln_raw(&num.div_prec(&den, w_work), w).mul_pow2(-1)
    };
    mag.copysign(x)
}

impl BigFloat {
    /// Correctly rounded hyperbolic sine `sinh(self)` at `self.precision()`.
    #[must_use]
    pub fn sinh(&self) -> Self {
        let p = self.prec;
        match &self.kind {
            Kind::Nan => Self::nan(p),
            Kind::Zero { neg } => Self::signed_zero(*neg, p),
            Kind::Inf { neg } => Self::signed_infinity(*neg, p),
            Kind::Finite { .. } => ziv_real(p, |w| (sinh_raw(self, w), 12)),
        }
    }

    /// Correctly rounded hyperbolic cosine `cosh(self)` at `self.precision()`.
    #[must_use]
    pub fn cosh(&self) -> Self {
        let p = self.prec;
        match &self.kind {
            Kind::Nan => Self::nan(p),
            Kind::Zero { .. } => Self::one(p),
            Kind::Inf { .. } => Self::infinity(p),
            Kind::Finite { .. } => ziv_real(p, |w| (cosh_raw(self, w), 12)),
        }
    }

    /// Correctly rounded hyperbolic tangent `tanh(self)` at `self.precision()`.
    #[must_use]
    pub fn tanh(&self) -> Self {
        let p = self.prec;
        match &self.kind {
            Kind::Nan => Self::nan(p),
            Kind::Zero { neg } => Self::signed_zero(*neg, p),
            Kind::Inf { neg } => {
                let one = Self::one(p);
                if *neg {
                    one.neg_exact()
                } else {
                    one
                }
            }
            Kind::Finite { .. } => ziv_real(p, |w| (tanh_raw(self, w), 12)),
        }
    }

    /// Correctly rounded inverse hyperbolic sine `asinh(self)` at `self.precision()`.
    #[must_use]
    pub fn asinh(&self) -> Self {
        let p = self.prec;
        match &self.kind {
            Kind::Nan => Self::nan(p),
            Kind::Zero { neg } => Self::signed_zero(*neg, p),
            Kind::Inf { neg } => Self::signed_infinity(*neg, p),
            Kind::Finite { .. } => ziv_real(p, |w| (asinh_raw(self, w), 14)),
        }
    }

    /// Correctly rounded inverse hyperbolic cosine `acosh(self)` at `self.precision()`.
    #[must_use]
    pub fn acosh(&self) -> Self {
        let p = self.prec;
        let one = Self::one(p);
        match &self.kind {
            Kind::Nan => Self::nan(p),
            Kind::Inf { neg } => {
                if *neg {
                    Self::nan(p)
                } else {
                    Self::infinity(p)
                }
            }
            _ if *self < one => Self::nan(p),
            _ if *self == one => Self::zero(p),
            _ => ziv_real(p, |w| (acosh_raw(self, w), 14)),
        }
    }

    /// Correctly rounded inverse hyperbolic tangent `atanh(self)` at `self.precision()`.
    #[must_use]
    pub fn atanh(&self) -> Self {
        let p = self.prec;
        let one = Self::one(p);
        match &self.kind {
            Kind::Nan | Kind::Inf { .. } => Self::nan(p),
            Kind::Zero { neg } => Self::signed_zero(*neg, p),
            Kind::Finite { neg, .. } => {
                let ax = self.abs();
                if ax > one {
                    Self::nan(p)
                } else if ax == one {
                    Self::signed_infinity(*neg, p)
                } else {
                    ziv_real(p, |w| (atanh_raw(self, w), 14))
                }
            }
        }
    }
}
