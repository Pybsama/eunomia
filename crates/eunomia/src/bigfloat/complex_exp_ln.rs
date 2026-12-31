//! Correctly rounded complex exponential and natural logarithm
//! ([`Complex<BigFloat>::exp`] and [`Complex<BigFloat>::ln`]).

use crate::types::Complex;

use super::complex_core::hypot_finite_exact;
use super::complex_ops::{ziv_complex_pair, ziv_component};
use super::consts::ln_2_raw;
use super::exp_ln::{exp_raw, ln_1p_small_raw, ln_raw};
use super::trig::sincos_raw;
use super::BigFloat;

/// near the unit circle (`x^2 + y^2 ≈ 1`).
pub(crate) fn log_abs_finite_nonzero_raw(x: &BigFloat, y: &BigFloat, w: u32) -> BigFloat {
    let w_work = w.saturating_add(32);
    let max_exp = x.exponent().unwrap_or(0).max(y.exponent().unwrap_or(0));
    // Near the unit circle (`max_exp in {-1, 0, 1}`), evaluate
    // `x^2 + y^2 - 1 = (|x| - 1)(|x| + 1) + y^2` (or swapped if `|y| > |x|`)
    // so `1` cancels out before adding the tiny square — zero precision loss
    // even for `x = 1, y = 2^-100000`.
    if (-1..=1).contains(&max_exp) {
        let ax = x.abs();
        let ay = y.abs();
        let (big, small) = if ax >= ay { (&ax, &ay) } else { (&ay, &ax) };
        let bp = big.prec.max(w_work);
        let one = BigFloat::one(bp);
        let delta = big.sub_prec(&one, bp);
        let sum_b = big.add_prec(&one, bp.saturating_add(2));
        let diff = BigFloat::sum_of_two_products(&delta, &sum_b, small, small, false, w_work);
        if diff.is_zero() {
            return BigFloat::zero(w);
        }
        if diff.exponent().is_some_and(|e| e <= -2) {
            return ln_1p_small_raw(&diff, w_work).mul_pow2(-1).to_precision(w);
        }
    }
    let sx = x.mul_pow2(-max_exp);
    let sy = y.mul_pow2(-max_exp);
    let r = hypot_finite_exact(&sx, &sy, w_work);
    let ln_r = ln_raw(&r, w_work);
    if max_exp == 0 {
        ln_r.to_precision(w)
    } else {
        let shift = BigFloat::from_i64(max_exp, w_work).mul_prec(&ln_2_raw(w_work), w_work);
        ln_r.add_prec(&shift, w)
    }
}

/// Real `ln(|x + iy|)` correctly rounded to `prec` for finite nonzero `x, y`.
fn log_abs_finite_nonzero(x: &BigFloat, y: &BigFloat, prec: u32) -> BigFloat {
    ziv_component(prec, |w| (log_abs_finite_nonzero_raw(x, y, w), 14))
}

impl Complex<BigFloat> {
    /// (matches GNU MPC `mpc_exp` and C99 Annex G).
    #[must_use]
    pub fn exp(&self) -> Self {
        let p = self.precision();
        let y_neg = self.im.is_sign_negative();
        if self.im.is_zero() {
            if self.re.is_nan() {
                return Self::new(BigFloat::nan(p), BigFloat::signed_zero(y_neg, p));
            }
            return Self::new(
                self.re.to_precision(p).exp(),
                BigFloat::signed_zero(y_neg, p),
            );
        }
        if self.re.is_infinite() {
            if self.re.is_sign_negative() {
                if !self.im.is_finite() {
                    return Self::new(BigFloat::zero(p), BigFloat::zero(p));
                }
                let (s, c) = sincos_raw(&self.im, 32);
                return Self::new(
                    BigFloat::signed_zero(c.is_sign_negative(), p),
                    BigFloat::signed_zero(s.is_sign_negative(), p),
                );
            }
            if !self.im.is_finite() {
                return Self::new(BigFloat::infinity(p), BigFloat::nan(p));
            }
            let (s, c) = sincos_raw(&self.im, 32);
            return Self::new(
                BigFloat::signed_infinity(c.is_sign_negative(), p),
                BigFloat::signed_infinity(s.is_sign_negative(), p),
            );
        }
        if self.re.is_nan() || !self.im.is_finite() {
            return Self::new(BigFloat::nan(p), BigFloat::nan(p));
        }
        ziv_complex_pair(p, |w| {
            let w_work = w.saturating_add(20);
            let r = exp_raw(&self.re, w_work);
            let (s, c) = sincos_raw(&self.im, w_work);
            (r.mul_prec(&c, w), r.mul_prec(&s, w), 16, 16)
        })
    }

    /// Correctly rounded principal complex natural logarithm `ln|self| + i·arg(self)`
    /// (matches GNU MPC `mpc_log` and C99 Annex G).
    #[must_use]
    pub fn ln(&self) -> Self {
        let p = self.precision();
        let im = self.arg();
        let re = if self.re.is_infinite() || self.im.is_infinite() {
            BigFloat::infinity(p)
        } else if self.is_nan() {
            BigFloat::nan(p)
        } else if self.re.is_zero() && self.im.is_zero() {
            BigFloat::neg_infinity(p)
        } else if self.re.is_zero() {
            self.im.abs().to_precision(p).ln()
        } else if self.im.is_zero() {
            self.re.abs().to_precision(p).ln()
        } else {
            log_abs_finite_nonzero(&self.re, &self.im, p)
        };
        Self::new(re, im)
    }
}
