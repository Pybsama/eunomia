//! Arbitrary-precision real exponential, logarithmic, and hyperbolic functions
//! with Ziv correct rounding.

use crate::exact::bigint::shr_mag;
use crate::exact::BigInt;

use super::consts::ln_2_raw;
use super::{BigFloat, Kind};

/// Run a Ziv refinement loop for a single finite nonzero real output.
///
/// `eval(w)` returns `(approx, err_bits)` where `approx` is either non-finite
/// (returned immediately at `prec`) or finite nonzero with proven error
/// `<= 2^(approx.exp - approx.prec + err_bits)`.
pub(crate) fn ziv_real(prec: u32, mut eval: impl FnMut(u32) -> (BigFloat, u32)) -> BigFloat {
    let p = BigFloat::clamp_prec(prec);
    let mut extra = 24_u32;
    loop {
        let w = p.saturating_add(extra);
        let (approx, err_bits) = eval(w);
        if !approx.is_finite() || approx.is_zero() {
            return approx.to_precision(p);
        }
        if let Some(rounded) = approx.can_round(err_bits, p) {
            return rounded;
        }
        extra = extra.saturating_mul(2);
    }
}

/// Round a finite [`BigFloat`] to the nearest [`BigInt`] (ties away from zero).
pub(crate) fn round_to_bigint(x: &BigFloat) -> BigInt {
    match &x.kind {
        Kind::Zero { .. } | Kind::Inf { .. } | Kind::Nan => BigInt::zero(),
        Kind::Finite { neg, sig, exp } => {
            if *exp <= 0 {
                // `|x| < 1`. If `exp == 0`, `0.5 <= |x| < 1`, round to ±1.
                if *exp == 0 {
                    return if *neg {
                        BigInt::from(-1_i32)
                    } else {
                        BigInt::one()
                    };
                }
                return BigInt::zero();
            }
            let p = i64::from(x.prec);
            if *exp >= p {
                let shift = (*exp - p) as usize;
                BigInt::from_parts(*neg, crate::exact::bigint::shl_mag(sig, shift))
            } else {
                let shift = (p - *exp) as usize;
                let mut q = shr_mag(sig, shift);
                if super::limbs::get_bit(sig, shift - 1) {
                    q = super::limbs::add_limb(&q, 1);
                }
                BigInt::from_parts(*neg, q)
            }
        }
    }
}

/// Convert a small finite [`BigFloat`] to nearest `i64`, returning `None` if
/// `|x| >= 2^61`.
fn round_to_checked_int(x: &BigFloat) -> Option<i64> {
    let Kind::Finite { neg, sig, exp } = &x.kind else {
        return Some(0);
    };
    if *exp > 61 {
        return None;
    }
    if *exp <= 0 {
        return if *exp == 0 {
            Some(if *neg { -1 } else { 1 })
        } else {
            Some(0)
        };
    }
    let p = i64::from(x.prec);
    let val_u64 = if *exp >= p {
        let shifted = crate::exact::bigint::shl_mag(sig, (*exp - p) as usize);
        u64::from(*shifted.first().unwrap_or(&0)) | (u64::from(*shifted.get(1).unwrap_or(&0)) << 32)
    } else {
        let shift = (p - *exp) as usize;
        let q = shr_mag(sig, shift);
        let mut v =
            u64::from(*q.first().unwrap_or(&0)) | (u64::from(*q.get(1).unwrap_or(&0)) << 32);
        if super::limbs::get_bit(sig, shift - 1) {
            v += 1;
        }
        v
    };
    let signed = if *neg {
        -(val_u64 as i64)
    } else {
        val_u64 as i64
    };
    Some(signed)
}

/// Working-precision `expm1(x) = e^x - 1` for finite `x` with `|x| <= 1`.
/// Accurate to at least `w - 8` significant bits even for tiny `|x|`.
pub(crate) fn expm1_small_raw(x: &BigFloat, w: u32) -> BigFloat {
    if !x.is_finite() {
        return if x.is_nan() {
            BigFloat::nan(w)
        } else if x.is_sign_negative() {
            BigFloat::one(w).neg_exact()
        } else {
            BigFloat::infinity(w)
        };
    }
    if x.is_zero() {
        return x.to_precision(w);
    }
    let x_exp = x.exponent().unwrap_or(0);
    let s = if x_exp < -16 {
        0_u32
    } else {
        (w / 16).clamp(4, 24)
    };
    let w_work = w.saturating_add(2 * s + 24);
    let u = x.to_precision(w_work).mul_pow2(-(i64::from(s)));
    let u_exp = u.exponent().unwrap_or(0);
    let mut sum = u.clone();
    let mut term = u.clone();
    let mut n = 2_u64;
    loop {
        let denom = BigFloat::from_u64(n, w_work);
        term = term.mul_prec(&u, w_work).div_prec(&denom, w_work);
        if term.is_zero() {
            break;
        }
        sum = sum.add_prec(&term, w_work);
        if let Some(te) = term.exponent() {
            if te < u_exp - i64::from(w_work) - 4 {
                break;
            }
        }
        n += 1;
    }
    // Exact doubling: `expm1(2a) = 2·expm1(a) + expm1(a)^2`.
    let mut y = sum;
    for _ in 0..s {
        let y2 = y.mul_prec(&y, w_work);
        y = y.mul_pow2(1).add_prec(&y2, w_work);
    }
    y.to_precision(w)
}

/// Working-precision `exp(x)` for finite `x`, accurate to `w - 8` bits.
pub(crate) fn exp_raw(x: &BigFloat, w: u32) -> BigFloat {
    if !x.is_finite() {
        return if x.is_nan() {
            BigFloat::nan(w)
        } else if x.is_sign_negative() {
            BigFloat::zero(w)
        } else {
            BigFloat::infinity(w)
        };
    }
    if x.is_zero() {
        return BigFloat::one(w);
    }
    let x_exp = x.exponent().unwrap_or(0);
    if x_exp > 61 {
        return if x.is_sign_negative() {
            BigFloat::zero(w)
        } else {
            BigFloat::infinity(w)
        };
    }
    if x_exp <= -2 {
        let em = expm1_small_raw(x, w + 16);
        return BigFloat::one(w + 16).add_prec(&em, w);
    }
    // Reduce `x = k * ln(2) + r` with `|r| <= ln(2) / 2`.
    let extra_k = (x_exp.max(0) as u32).saturating_add(32);
    let w_red = w.saturating_add(extra_k);
    let ln2 = ln_2_raw(w_red);
    let q = x.div_prec(&ln2, 80);
    let Some(k) = round_to_checked_int(&q) else {
        return if x.is_sign_negative() {
            BigFloat::zero(w)
        } else {
            BigFloat::infinity(w)
        };
    };
    if k > BigFloat::EMAX + 4 {
        return BigFloat::infinity(w);
    }
    if k < BigFloat::EMIN - 4 {
        return BigFloat::zero(w);
    }
    let k_ln2 = BigFloat::from_i64(k, w_red).mul_prec(&ln2, w_red);
    let r = x.sub_prec(&k_ln2, w + 24);
    let em = expm1_small_raw(&r, w + 24);
    let er = BigFloat::one(w + 24).add_prec(&em, w);
    er.mul_pow2(k)
}

/// Working-precision `atanh(t)` for `|t| < 0.5`, accurate to `w - 8` bits.
pub(crate) fn atanh_small_raw(t: &BigFloat, w: u32) -> BigFloat {
    if t.is_zero() {
        return t.to_precision(w);
    }
    let w_work = w.saturating_add(24);
    let t_w = t.to_precision(w_work);
    let t2 = t_w.mul_prec(&t_w, w_work);
    let t_exp = t_w.exponent().unwrap_or(0);
    let mut power = t_w.clone();
    let mut sum = t_w;
    let mut denom = 3_u64;
    loop {
        power = power.mul_prec(&t2, w_work);
        let term = power.div_prec(&BigFloat::from_u64(denom, w_work), w_work);
        if term.is_zero() {
            break;
        }
        sum = sum.add_prec(&term, w_work);
        if let Some(te) = term.exponent() {
            if te < t_exp - i64::from(w_work) - 4 {
                break;
            }
        }
        denom += 2;
    }
    sum.to_precision(w)
}

/// Working-precision `ln(1 + x)` for `|x| <= 0.25`, accurate to `w - 8` bits.
pub(crate) fn ln_1p_small_raw(x: &BigFloat, w: u32) -> BigFloat {
    if x.is_zero() || x.exponent().is_some_and(|e| e < -(i64::from(w)) - 8) {
        return x.to_precision(w);
    }
    let w_work = w.saturating_add(24);
    let two = BigFloat::from_u64(2, w_work);
    let t = x.div_prec(&two.add_prec(x, w_work), w_work);
    atanh_small_raw(&t, w + 8).mul_pow2(1).to_precision(w)
}

/// Working-precision `ln(x)` for finite `x > 0` (`x != 1`), accurate to `w - 8` bits.
pub(crate) fn ln_raw(x: &BigFloat, w: u32) -> BigFloat {
    let Kind::Finite { exp, .. } = &x.kind else {
        return BigFloat::nan(w);
    };
    let w_work = w.saturating_add(32);
    // Check if `x` is close to `1` (`0.75 <= x <= 1.25`) to avoid cancellation.
    let one = BigFloat::one(w_work.max(x.prec));
    let diff = x.sub_prec(&one, w_work.max(x.prec));
    if diff.is_zero() {
        return BigFloat::zero(w);
    }
    if diff.exponent().is_some_and(|e| e <= -2) {
        return ln_1p_small_raw(&diff, w);
    }
    // Scale `x = m * 2^k` with `m in [sqrt(2)/2, sqrt(2)]`.
    let mut k = *exp;
    let mut m = x.mul_pow2(-k); // in `[0.5, 1)`
    let inv_sqrt2 = BigFloat::from_f64(core::f64::consts::FRAC_1_SQRT_2, 53);
    if m < inv_sqrt2 {
        m = m.mul_pow2(1);
        k -= 1;
    }
    let s = (w / 32).clamp(4, 14);
    let w_sqrt = w_work.saturating_add(s + 16);
    let mut v = m.to_precision(w_sqrt);
    for _ in 0..s {
        v = v.sqrt_prec(w_sqrt);
    }
    let one_s = BigFloat::one(w_sqrt);
    let t = v
        .sub_prec(&one_s, w_sqrt)
        .div_prec(&v.add_prec(&one_s, w_sqrt), w_sqrt);
    let ln_m = atanh_small_raw(&t, w_sqrt).mul_pow2(i64::from(s) + 1);
    if k == 0 {
        return ln_m.to_precision(w);
    }
    let ln2 = ln_2_raw(w_work);
    let k_ln2 = BigFloat::from_i64(k, w_work).mul_prec(&ln2, w_work);
    ln_m.add_prec(&k_ln2, w)
}

impl BigFloat {
    /// Correctly rounded exponential `e^self` at `self.precision()`.
    #[must_use]
    pub fn exp(&self) -> Self {
        let p = self.prec;
        match &self.kind {
            Kind::Nan => Self::nan(p),
            Kind::Zero { .. } => Self::one(p),
            Kind::Inf { neg } => {
                if *neg {
                    Self::zero(p)
                } else {
                    Self::infinity(p)
                }
            }
            Kind::Finite { .. } => ziv_real(p, |w| (exp_raw(self, w), 10)),
        }
    }

    /// Correctly rounded natural logarithm `ln(self)` at `self.precision()`.
    #[must_use]
    pub fn ln(&self) -> Self {
        let p = self.prec;
        match &self.kind {
            Kind::Nan => Self::nan(p),
            Kind::Zero { .. } => Self::neg_infinity(p),
            Kind::Inf { neg } => {
                if *neg {
                    Self::nan(p)
                } else {
                    Self::infinity(p)
                }
            }
            Kind::Finite { neg, .. } => {
                if *neg {
                    return Self::nan(p);
                }
                if *self == Self::one(p) {
                    return Self::zero(p);
                }
                ziv_real(p, |w| (ln_raw(self, w), 10))
            }
        }
    }
}
