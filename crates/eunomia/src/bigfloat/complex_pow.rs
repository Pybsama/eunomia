//! Correctly rounded complex power (`pow`, `powc`, `powf`, `powi`) on
//! [`Complex<BigFloat>`] with exact axis/diagonal zero handling.

use core::borrow::Borrow;

use crate::exact::BigInt;
use crate::types::Complex;

use super::complex_exp_ln::log_abs_finite_nonzero_raw;
use super::complex_ops::{div_complex, mul_complex, ziv_component};
use super::consts::pi_raw;
use super::exp_ln::{exp_raw, ln_raw, round_to_bigint};
use super::trig::{atan2_finite_nonzero_raw, sincos_raw};
use super::BigFloat;

/// Exact integer power `z^n` via binary exponentiation at working precision `w`.
fn pow_uint_raw(z: &Complex<BigFloat>, mut n: u64, w: u32) -> Complex<BigFloat> {
    let mut base = z.to_precision(w);
    let mut acc = Complex::<BigFloat>::one_with_precision(w);
    while n > 0 {
        if n & 1 != 0 {
            acc = mul_complex(&acc, &base);
        }
        n >>= 1;
        if n > 0 {
            base = mul_complex(&base, &base);
        }
    }
    acc
}

/// Helper for `z^w` when `w` is finite real and `arg(z)` is an exact multiple of `π/4`
/// (`x == 0 || y == 0 || |x| == |y|`), avoiding exact-zero non-termination in Ziv loops.
fn pow_special_angle(z: &Complex<BigFloat>, w_re: &BigFloat, p: u32) -> Option<Complex<BigFloat>> {
    // Express `arg(z) = q * (π/4)` with exact integer `q in -4..=4`.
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

    // Magnitude `|z|^(w_re)`:
    let mag = if (z.im.is_zero() && z.re.abs() == BigFloat::one(z.re.prec))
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
        // Real base `(x, ±0)` raised to real `w`: negative real with `quad == 2` gives `-0`;
        // positive real and other quadrants give `+0` (matching GNU MPC `mpc_pow`).
        z_re_neg && quad == 2
    } else if z.re.is_zero() {
        // Purely imaginary `(±0, y)`: derivative `w * z^(w-1) * dx` sets the zero sign.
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
            return Self::new(BigFloat::one(p), BigFloat::zero(p));
        }
        if self.is_nan() || w.is_nan() {
            return Self::new(BigFloat::nan(p), BigFloat::nan(p));
        }
        if self.re.is_zero() && self.im.is_zero() {
            if w.re.is_sign_positive() && !w.re.is_zero() && w.im.is_finite() {
                return Self::new(BigFloat::zero(p), BigFloat::zero(p));
            }
            if w.re.is_sign_negative() && !w.re.is_zero() {
                return Self::new(BigFloat::infinity(p), BigFloat::nan(p));
            }
            return Self::new(BigFloat::nan(p), BigFloat::nan(p));
        }
        if !self.is_finite() || !w.is_finite() {
            return (w.clone() * self.ln()).exp().to_precision(p);
        }
        // Exact axis/diagonal powers with real exponent (prevents Ziv spin on exact zeros).
        if w.im.is_zero() {
            if let Some(exact) = pow_special_angle(self, &w.re, p) {
                return exact;
            }
        }
        // Unit-circle axis inputs `(±1, 0)` or `(0, ±1)` with complex exponent `w`: `ln|z| == 0`.
        let on_unit_axis = (self.im.is_zero() && self.re.abs() == BigFloat::one(self.re.prec))
            || (self.re.is_zero() && self.im.abs() == BigFloat::one(self.im.prec));
        if on_unit_axis && !w.im.is_zero() {
            let q: i32 = if self.im.is_zero() {
                if self.re.is_sign_negative() {
                    if self.im.is_sign_negative() {
                        -2
                    } else {
                        2
                    }
                } else {
                    0
                }
            } else if self.im.is_sign_negative() {
                -1
            } else {
                1
            };
            let turns =
                w.re.mul_prec(&BigFloat::from_i64(i64::from(q), 8), w.re.prec + 4);
            if turns.is_integer() {
                let k = round_to_bigint(&turns);
                let quad = ((&k % &BigInt::from(4_i32)).to_f64() as i32).rem_euclid(4) as u8;
                let mag = if q == 0 {
                    BigFloat::one(p)
                } else {
                    ziv_component(p, |wp| {
                        let theta = pi_raw(wp + 16)
                            .mul_pow2(-1)
                            .mul_prec(&BigFloat::from_i64(i64::from(q), 8), wp + 16);
                        let a = w.im.mul_prec(&theta, wp + 16).neg_exact();
                        (exp_raw(&a, wp), 16)
                    })
                };
                let z0 = BigFloat::signed_zero(
                    self.im.is_zero() && self.re.is_sign_negative() && self.im.is_sign_negative(),
                    p,
                );
                return match quad {
                    0 => Self::new(mag, z0),
                    1 => Self::new(z0, mag),
                    2 => Self::new(mag.neg_exact(), z0),
                    _ => Self::new(z0, mag.neg_exact()),
                };
            }
        }

        // General finite `(z, w)`: evaluate `exp(w * ln(z))` with adaptive cancellation guard.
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
            let b_exp = b.exponent().unwrap_or(0);
            let a_exp = a.exponent().unwrap_or(0);
            let term_a_max = w.re.exponent().unwrap_or(-1000) + ln_r.exponent().unwrap_or(-1000);
            let term_b_max = w.re.exponent().unwrap_or(-1000) + theta.exponent().unwrap_or(-1000);
            let lost_a = (term_a_max - a_exp).max(0) as u32;
            let lost_b = (term_b_max - b_exp).max(0) as u32;
            let err_bits = 24_u32
                .saturating_add(lost_a)
                .saturating_add(lost_b)
                .saturating_add(b_exp.max(0) as u32)
                .saturating_add(a_exp.max(0) as u32);
            if err_bits + 8 < extra {
                let r = exp_raw(&a, w_prec);
                let (s, c) = if b.is_zero() {
                    (BigFloat::zero(w_prec), BigFloat::one(w_prec))
                } else {
                    sincos_raw(&b, w_prec)
                };
                let re_raw = r.mul_prec(&c, w_prec);
                let im_raw = r.mul_prec(&s, w_prec);
                if re_done.is_none() {
                    if !re_raw.is_finite() || r.is_zero() {
                        re_done = Some(re_raw.to_precision(p));
                    } else if let Some(val) = re_raw.can_round(err_bits, p) {
                        re_done = Some(val);
                    }
                }
                if im_done.is_none() {
                    if !im_raw.is_finite() || r.is_zero() {
                        im_done = Some(im_raw.to_precision(p));
                    } else if let Some(val) = im_raw.can_round(err_bits, p) {
                        im_done = Some(val);
                    }
                }
                if let (Some(re), Some(im)) = (&re_done, &im_done) {
                    return Self::new(re.clone(), im.clone());
                }
            }
            extra = extra.saturating_mul(2).max(err_bits.saturating_add(48));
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
        if !self.is_finite()
            || self.re.is_zero()
            || self.im.is_zero()
            || self.re.abs() == self.im.abs()
        {
            return self.powf(BigFloat::from_i64(i64::from(n), p));
        }
        let abs_n = n.unsigned_abs();
        if abs_n <= 64 {
            let mut extra = 32_u32;
            loop {
                let w = p.saturating_add(extra);
                let mut res = pow_uint_raw(self, u64::from(abs_n), w);
                if n < 0 {
                    res = div_complex(&Self::one_with_precision(w), &res);
                }
                let err = 16_u32.saturating_add(abs_n);
                if let (Some(re), Some(im)) = (res.re.can_round(err, p), res.im.can_round(err, p)) {
                    return Self::new(re, im);
                }
                extra = extra.saturating_mul(2);
            }
        }
        self.powf(BigFloat::from_i64(i64::from(n), p))
    }
}
