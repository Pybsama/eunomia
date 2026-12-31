//! Correctly rounded inverse tangent functions (`atanh`, `atan`) on
//! [`Complex<BigFloat>`] with C99 Annex G branch cuts.

use crate::types::Complex;

use super::complex_exp_ln::log_abs_finite_nonzero_raw;
use super::complex_ops::ziv_complex_pair;
use super::consts::pi_raw;
use super::exp_ln::{ln_1p_small_raw, ln_raw, ziv_real};
use super::hyperbolic::atanh_raw;
use super::trig::atan2_finite_nonzero_raw;
use super::BigFloat;

/// Finite nonzero `atanh(x + iy)` at working precision `w`.
fn atanh_finite_nonzero_raw(x: &BigFloat, y: &BigFloat, w: u32) -> (BigFloat, BigFloat) {
    let w_work = w.saturating_add(40);
    let u = x.abs();
    let v = y.abs();
    let max_exp = u.exponent().unwrap_or(0).max(v.exponent().unwrap_or(0));

    // Real part: `sign(x) * 0.25 * ln(((1 + u)^2 + v^2) / ((1 - u)^2 + v^2))`.
    let re_mag = if max_exp > i64::from(w_work) + 16 {
        // Huge `|z|`: `atanh(z) ≈ 1/z`, so `Re ≈ x / (x^2 + y^2)`.
        let su = u.mul_pow2(-max_exp);
        let sv = v.mul_pow2(-max_exp);
        let r2 = BigFloat::sum_of_two_products(&su, &su, &sv, &sv, false, w_work);
        su.div_prec(&r2, w).mul_pow2(-max_exp)
    } else {
        let one = BigFloat::one(w_work.max(u.prec));
        let delta = one.sub_prec(&u, w_work.max(u.prec)).abs();
        let r2 = if delta.is_zero() {
            v.mul_prec(&v, w_work)
        } else {
            BigFloat::sum_of_two_products(&delta, &delta, &v, &v, false, w_work)
        };
        let ratio = u.mul_pow2(2).div_prec(&r2, w_work);
        if ratio.exponent().is_some_and(|e| e <= -2) {
            ln_1p_small_raw(&ratio, w_work).mul_pow2(-2).to_precision(w)
        } else {
            let l1 = log_abs_finite_nonzero_raw(&one.add_prec(&u, w_work), &v, w_work);
            let l2 = if delta.is_zero() {
                ln_raw(&v, w_work)
            } else {
                log_abs_finite_nonzero_raw(&delta, &v, w_work)
            };
            l1.sub_prec(&l2, w).mul_pow2(-1)
        }
    };
    let re = re_mag.copysign(x);

    // Imaginary part: `0.5 * atan2(2*y, 1 - x^2 - y^2)` with exact unit-circle subtraction.
    let im = if max_exp > 16 {
        // Scale by `2^(-2*max_exp)` to avoid overflow in `x^2 + y^2`.
        let sx = x.mul_pow2(-max_exp);
        let sy = y.mul_pow2(-max_exp);
        let r2 = BigFloat::sum_of_two_products(&sx, &sx, &sy, &sy, false, w_work);
        let scaled_one = BigFloat::one(w_work).mul_pow2(-2 * max_exp);
        let den = scaled_one.sub_prec(&r2, w_work);
        let num = y.mul_pow2(1 - 2 * max_exp);
        atan2_finite_nonzero_raw(&num, &den, w).mul_pow2(-1)
    } else {
        let ax = x.abs();
        let ay = y.abs();
        let (big, small) = if ax >= ay { (&ax, &ay) } else { (&ay, &ax) };
        let bp = big.prec.max(w_work);
        let one = BigFloat::one(bp);
        let delta = one.sub_prec(big, bp);
        let sum_b = one.add_prec(big, bp.saturating_add(2));
        let den = BigFloat::sum_of_two_products(&delta, &sum_b, small, small, true, w_work);
        let num = y.mul_pow2(1);
        if den.is_zero() {
            pi_raw(w).mul_pow2(-2).copysign(y)
        } else {
            atan2_finite_nonzero_raw(&num, &den, w).mul_pow2(-1)
        }
    };

    (re, im)
}

impl Complex<BigFloat> {
    /// Correctly rounded principal complex inverse hyperbolic tangent `atanh(self)`
    /// following C99 Annex G branch cuts `(-∞, -1]` and `[1, +∞)` and signed zeros
    /// (matches GNU MPC `mpc_atanh`).
    #[must_use]
    pub fn atanh(&self) -> Self {
        let p = self.precision();
        let x_neg = self.re.is_sign_negative();
        let y_neg = self.im.is_sign_negative();

        if self.re.is_infinite() || self.im.is_infinite() {
            let im = if self.im.is_nan() {
                BigFloat::nan(p)
            } else {
                BigFloat::frac_pi_2(p).copysign(&self.im)
            };
            return Self::new(BigFloat::signed_zero(x_neg, p), im);
        }
        if self.re.is_zero() && self.im.is_nan() {
            return Self::new(BigFloat::signed_zero(x_neg, p), BigFloat::nan(p));
        }
        if self.is_nan() {
            return Self::new(BigFloat::nan(p), BigFloat::nan(p));
        }
        if self.re.is_zero() {
            return Self::new(
                BigFloat::signed_zero(x_neg, p),
                self.im.to_precision(p).atan(),
            );
        }
        if self.im.is_zero() {
            let ax = self.re.abs();
            let one = BigFloat::one(self.re.prec);
            if ax < one {
                return Self::new(
                    self.re.to_precision(p).atanh(),
                    BigFloat::signed_zero(y_neg, p),
                );
            }
            if ax == one {
                return Self::new(
                    BigFloat::signed_infinity(x_neg, p),
                    BigFloat::signed_zero(y_neg, p),
                );
            }
            // `|x| > 1`: `atanh(x ± 0i) = atanh(1/x) ± (π/2)i` (branch cut).
            let re = ziv_real(p, |w| {
                let recip = BigFloat::one(w + 16).div_prec(&self.re, w + 16);
                (atanh_raw(&recip, w), 18)
            });
            return Self::new(re, BigFloat::frac_pi_2(p).copysign(&self.im));
        }

        ziv_complex_pair(p, |w| {
            let (re, im) = atanh_finite_nonzero_raw(&self.re, &self.im, w);
            (re, im, 22, 22)
        })
    }

    /// Correctly rounded principal complex arctangent `atan(self)` following
    /// C99 Annex G branch cuts `(-i∞, -i]` and `[i, +i∞)` and signed zeros
    /// (matches GNU MPC `mpc_atan`).
    #[must_use]
    pub fn atan(&self) -> Self {
        // Exact identity preserving all C99 Annex G signed zeros:
        // `atan(x + iy) = (Im(atanh(y + ix)), Re(atanh(y + ix)))`!
        let swapped = Self::new(self.im.clone(), self.re.clone()).atanh();
        Self::new(swapped.im, swapped.re)
    }
}
