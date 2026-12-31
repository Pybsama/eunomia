//! Correctly rounded complex power (`pow`, `powc`, `powf`, `powi`) on
//! [`Complex<BigFloat>`] with exact axis/diagonal zero handling and exact
//! midpoint termination.

use core::borrow::Borrow;

use crate::exact::BigInt;
use crate::types::Complex;

use super::complex_exp_ln::log_abs_finite_nonzero_raw;
use super::complex_ops::{mul_complex, ziv_component};
use super::complex_pow_exact::{
    pow_inf_re_nan_im, pow_int_scaled, pow_unit_axis_complex, pow_zero_exp_im_sign,
    small_nonzero_int,
};
use super::consts::pi_raw;
use super::exp_ln::{exp_raw, ln_raw, round_to_bigint};
use super::trig::{atan2_finite_nonzero_raw, sincos_raw};
use super::BigFloat;

/// Helper for `z^w` when `w` is finite real and `arg(z)` is an exact multiple of `π/4`
/// (`x == 0 || y == 0 || |x| == |y|`), avoiding exact-zero non-termination in Ziv loops.
fn pow_special_angle(
    z: &Complex<BigFloat>,
    w_re: &BigFloat,
    w_im_neg: bool,
    p: u32,
) -> Option<Complex<BigFloat>> {
    let q: i32 = if z.im.is_zero() {
        if z.re.is_sign_negative() {
            if z.im.is_sign_negative() {
                -4
            } else {
                4
            }
        } else {
            0
        }
    } else if z.re.is_zero() {
        if z.im.is_sign_negative() {
            -2
        } else {
            2
        }
    } else if z.re.abs() == z.im.abs() {
        match (z.re.is_sign_negative(), z.im.is_sign_negative()) {
            (false, false) => 1,
            (false, true) => -1,
            (true, false) => 3,
            (true, true) => -3,
        }
    } else {
        return None;
    };

    // `w_re * arg(z) = (w_re * q / 2) * (π/2)`.
    let turns = w_re
        .mul_prec(
            &BigFloat::from_i64(i64::from(q), 8),
            w_re.prec.saturating_add(4),
        )
        .mul_pow2(-1);
    if !turns.is_integer() {
        return None;
    }

    let k = round_to_bigint(&turns);
    let rem4 = (&k % &BigInt::from(4_i32)).to_f64() as i32;
    let quad = rem4.rem_euclid(4) as u8;

    let one_re = BigFloat::one(z.re.prec);
    let mag = if (z.im.is_zero() && z.re.abs() == one_re)
        || (z.re.is_zero() && z.im.abs() == BigFloat::one(z.im.prec))
    {
        BigFloat::one(p)
    } else {
        ziv_component(p, |w| {
            let ln_r = if z.im.is_zero() {
                ln_raw(&z.re.abs(), w.saturating_add(24))
            } else if z.re.is_zero() {
                ln_raw(&z.im.abs(), w.saturating_add(24))
            } else {
                log_abs_finite_nonzero_raw(&z.re, &z.im, w.saturating_add(24))
            };
            let prod = w_re.mul_prec(&ln_r, w.saturating_add(16));
            (exp_raw(&prod, w), 16)
        })
    };

    // Exact signed-zero conventions matching GNU MPC 1.4.1 on axis/diagonal powers.
    let z_re_neg = z.re.is_sign_negative();
    let z_im_neg = z.im.is_sign_negative();
    let w_neg = w_re.is_sign_negative();
    let zero_sign = if z.im.is_zero() {
        if z_re_neg {
            quad == 0 || quad == 2
        } else if z.re.abs() == one_re {
            w_neg ^ z_im_neg
        } else {
            let p1_neg = w_neg ^ z_im_neg;
            let p2_neg = w_im_neg ^ (z.re.abs() < one_re);
            p1_neg && p2_neg
        }
    } else if z.re.is_zero() {
        match quad {
            0 => z_re_neg ^ (!z_im_neg) ^ w_neg,
            1 | 2 => z_re_neg ^ z_im_neg ^ w_neg,
            _ => (!z_re_neg) ^ z_im_neg ^ w_neg,
        }
    } else {
        false
    };

    let z0 = BigFloat::signed_zero(zero_sign, p);
    Some(match quad {
        0 => Complex::new(mag, z0),
        1 => Complex::new(z0, mag),
        2 => Complex::new(mag.neg_exact(), z0),
        _ => Complex::new(z0, mag.neg_exact()),
    })
}

impl Complex<BigFloat> {
    /// Correctly rounded principal complex power `self^exp` (matches GNU MPC `mpc_pow`).
    #[must_use]
    pub fn pow(&self, exp: impl Borrow<Self>) -> Self {
        let w = exp.borrow();
        let p = self.precision().max(w.precision());
        if w.re.is_zero() && w.im.is_zero() {
            return Self::new(
                BigFloat::one(p),
                BigFloat::signed_zero(pow_zero_exp_im_sign(self, w), p),
            );
        }
        if self.re.is_zero() && self.im.is_zero() && !w.re.is_nan() {
            if w.re.is_sign_positive() && !w.re.is_zero() {
                if w.re.is_infinite()
                    && w.im.is_infinite()
                    && self.re.is_sign_negative()
                    && (w.im.is_sign_negative() != self.im.is_sign_negative())
                {
                    return Self::new(BigFloat::nan(p), BigFloat::nan(p));
                }
                if w.re.is_infinite() || w.im.is_finite() {
                    return Self::new(BigFloat::zero(p), BigFloat::zero(p));
                }
            }
            if w.re.is_sign_negative()
                && !w.re.is_zero()
                && (w.re.is_infinite() || w.im.is_finite())
            {
                return Self::new(BigFloat::infinity(p), BigFloat::nan(p));
            }
            return Self::new(BigFloat::nan(p), BigFloat::nan(p));
        }
        if w.re.is_infinite() && w.im.is_nan() {
            if let Some(res) = pow_inf_re_nan_im(self, w.re.is_sign_negative(), p) {
                return res;
            }
        }
        if self.is_nan() || w.is_nan() {
            return Self::new(BigFloat::nan(p), BigFloat::nan(p));
        }
        if !self.is_finite() || !w.is_finite() {
            if (self.re.is_infinite() || self.im.is_infinite())
                && w.re.is_infinite()
                && w.im.is_infinite()
            {
                let arg = self.arg();
                if !arg.is_zero()
                    && (w.re.is_sign_negative()
                        != (w.im.is_sign_negative() == arg.is_sign_negative()))
                {
                    return Self::new(BigFloat::nan(p), BigFloat::nan(p));
                }
            }
            return (w.clone() * self.ln()).exp().to_precision(p);
        }
        // Exact axis/diagonal powers with real exponent (prevents Ziv spin on exact zeros).
        if w.im.is_zero() {
            if let Some(exact) = pow_special_angle(self, &w.re, w.im.is_sign_negative(), p) {
                return exact;
            }
            if let Some(n) = small_nonzero_int(&w.re) {
                if let Some(exact) = pow_int_scaled(self, n, p) {
                    return exact;
                }
            }
            if w.re == BigFloat::from_f64(0.5, w.re.prec) {
                return self.to_precision(p).sqrt();
            }
        }
        if let Some(exact) = pow_unit_axis_complex(self, w, p) {
            return exact;
        }

        // General finite `(z, w)`: evaluate `exp(w * ln(z))` with component-wise
        // cancellation and trig-zero error certification.
        let mut extra = 32_u32;
        let mut re_done: Option<BigFloat> = None;
        let mut im_done: Option<BigFloat> = None;
        loop {
            let w_prec = p.saturating_add(extra);
            let w_in = w_prec.saturating_add(32);
            let ln_r = if self.im.is_zero() {
                ln_raw(&self.re.abs(), w_in)
            } else if self.re.is_zero() {
                ln_raw(&self.im.abs(), w_in)
            } else {
                log_abs_finite_nonzero_raw(&self.re, &self.im, w_in)
            };
            let theta = if self.im.is_zero() {
                if self.re.is_sign_negative() {
                    let pi = pi_raw(w_in);
                    if self.im.is_sign_negative() {
                        pi.neg_exact()
                    } else {
                        pi
                    }
                } else {
                    BigFloat::signed_zero(self.im.is_sign_negative(), w_in)
                }
            } else if self.re.is_zero() {
                let hp = pi_raw(w_in).mul_pow2(-1);
                if self.im.is_sign_negative() {
                    hp.neg_exact()
                } else {
                    hp
                }
            } else {
                atan2_finite_nonzero_raw(&self.im, &self.re, w_in)
            };

            let a = BigFloat::sum_of_two_products(&w.re, &ln_r, &w.im, &theta, true, w_prec);
            let b = BigFloat::sum_of_two_products(&w.re, &theta, &w.im, &ln_r, false, w_prec);
            let prod_exp = |x: &BigFloat, y: &BigFloat| -> i64 {
                match (x.exponent(), y.exponent()) {
                    (Some(ex), Some(ey)) => ex.saturating_add(ey),
                    _ => i64::MIN / 4,
                }
            };
            let term_a_max = prod_exp(&w.re, &ln_r).max(prod_exp(&w.im, &theta));
            let term_b_max = prod_exp(&w.re, &theta).max(prod_exp(&w.im, &ln_r));
            let err_a_abs = if term_a_max == i64::MIN / 4 {
                -i64::from(w_in)
            } else {
                term_a_max - i64::from(w_in) + 20
            };
            let err_b_abs = if term_b_max == i64::MIN / 4 {
                -i64::from(w_in)
            } else {
                term_b_max - i64::from(w_in) + 20
            };

            let err_r = err_a_abs.saturating_add(i64::from(w_prec)).max(20);
            let need_more_a = err_a_abs > -8;
            let need_more_b = err_b_abs > -8;

            let mut max_err_u32 = (err_r.max(0) as u32).saturating_add(16);
            if !need_more_a && !need_more_b {
                let r = exp_raw(&a, w_prec);
                let (s, c) = if b.is_zero() {
                    (BigFloat::zero(w_prec), BigFloat::one(w_prec))
                } else {
                    sincos_raw(&b, w_prec)
                };
                let c_exp = c.exponent().unwrap_or(-i64::from(w_prec));
                let s_exp = s.exponent().unwrap_or(-i64::from(w_prec));
                let err_c = err_b_abs
                    .saturating_sub(c_exp)
                    .saturating_add(i64::from(w_prec))
                    .max(20);
                let err_s = err_b_abs
                    .saturating_sub(s_exp)
                    .saturating_add(i64::from(w_prec))
                    .max(20);
                let err_re = err_r.max(err_c).saturating_add(14);
                let err_im = err_r.max(err_s).saturating_add(14);
                max_err_u32 = max_err_u32
                    .max(err_re.clamp(0, i64::from(u32::MAX / 2)) as u32)
                    .max(err_im.clamp(0, i64::from(u32::MAX / 2)) as u32);

                let re_raw = r.mul_prec(&c, w_prec);
                let im_raw = r.mul_prec(&s, w_prec);
                if re_done.is_none() {
                    if (!re_raw.is_finite() || r.is_zero()) && err_re < i64::from(extra) {
                        re_done = Some(re_raw.to_precision(p));
                    } else if err_re < i64::from(extra) {
                        if let Some(val) = re_raw.can_round(err_re as u32, p) {
                            re_done = Some(val);
                        }
                    }
                }
                if im_done.is_none() {
                    if (!im_raw.is_finite() || r.is_zero()) && err_im < i64::from(extra) {
                        im_done = Some(im_raw.to_precision(p));
                    } else if err_im < i64::from(extra) {
                        if let Some(val) = im_raw.can_round(err_im as u32, p) {
                            im_done = Some(val);
                        }
                    }
                }
                if let (Some(re), Some(im)) = (&re_done, &im_done) {
                    return Self::new(re.clone(), im.clone());
                }
            } else {
                let extra_need = (err_a_abs.max(err_b_abs).saturating_add(i64::from(w_prec)))
                    .clamp(0, i64::from(u32::MAX / 2)) as u32;
                max_err_u32 = max_err_u32.max(extra_need);
            }

            // Half-integer Pythagorean square exact fallback if Ziv stalls on a midpoint.
            if extra > p.saturating_mul(2).saturating_add(128) && w.im.is_zero() {
                if let Some(m) = small_nonzero_int(&w.re.mul_pow2(1)) {
                    let s = self.to_precision(p.saturating_add(4)).sqrt();
                    let sq = mul_complex(&s, &s);
                    if sq.re == self.re && sq.im == self.im {
                        if let Some(exact) = pow_int_scaled(&s, m, p) {
                            return exact;
                        }
                    }
                }
            }

            extra = extra.saturating_mul(2).max(max_err_u32.saturating_add(48));
        }
    }

    /// Alias for [`pow`](Self::pow) matching `Complex<f64>::powc`.
    #[inline]
    #[must_use]
    pub fn powc(&self, exp: impl Borrow<Self>) -> Self {
        self.pow(exp)
    }

    /// Correctly rounded real power `self^n` (`self^(n + 0i)`).
    #[must_use]
    pub fn powf(&self, n: impl Borrow<BigFloat>) -> Self {
        let nb = n.borrow();
        let p = self.precision().max(nb.precision());
        self.pow(Self::new(nb.clone(), BigFloat::zero(p)))
    }

    /// Correctly rounded integer power `self^n`.
    #[must_use]
    pub fn powi(&self, n: i32) -> Self {
        let p = self.precision();
        if n == 0 {
            return Self::one_with_precision(p);
        }
        if self.is_finite()
            && !self.re.is_zero()
            && !self.im.is_zero()
            && self.re.abs() != self.im.abs()
            && n.unsigned_abs() <= 64
        {
            if let Some(exact) = pow_int_scaled(self, i64::from(n), p) {
                return exact;
            }
        }
        self.powf(BigFloat::from_i64(i64::from(n), p))
    }
}
