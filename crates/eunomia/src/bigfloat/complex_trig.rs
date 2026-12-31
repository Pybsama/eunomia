//! Correctly rounded complex circular and hyperbolic functions
//! (`sin`, `cos`, `tan`, `sinh`, `cosh`, `tanh`) on [`Complex<BigFloat>`].

use crate::types::Complex;

use super::complex_ops::ziv_complex_pair;
use super::exp_ln::exp_raw;
use super::hyperbolic::{cosh_raw, sinh_raw};
use super::trig::sincos_raw;
use super::BigFloat;

/// Asymptotic `(small_osc, near_one)` for `tan(angle + i*mag)` (returning `(re, im)`)
/// and `tanh(mag + i*angle)` (returning `(im, re)`) when `|mag| >= 2^19`.
fn large_tan_pair_raw(
    angle: &BigFloat,
    mag: &BigFloat,
    w: u32,
    w_work: u32,
) -> (BigFloat, BigFloat) {
    let am = mag.abs();
    let (sa, ca) = sincos_raw(
        angle,
        if am.exponent().is_some_and(|e| e > 29) {
            32
        } else {
            w_work
        },
    );
    if am.exponent().is_some_and(|e| e > 29) {
        let z0 = BigFloat::signed_zero(sa.is_sign_negative() ^ ca.is_sign_negative(), w);
        return (z0, BigFloat::one(w).copysign(mag));
    }
    let two_am = am.mul_pow2(1);
    let em2 = exp_raw(&two_am.neg_exact(), w_work);
    if em2.is_zero() {
        let z0 = BigFloat::signed_zero(sa.is_sign_negative() ^ ca.is_sign_negative(), w);
        return (z0, BigFloat::one(w).copysign(mag));
    }
    let s2 = sa.mul_prec(&ca, w_work).mul_pow2(1);
    let c2 = BigFloat::sum_of_two_products(&ca, &ca, &sa, &sa, true, w_work);
    let one = BigFloat::one(w_work);
    let em4 = em2.mul_prec(&em2, w_work);
    let denom = one
        .add_prec(&c2.mul_prec(&em2, w_work).mul_pow2(1), w_work)
        .add_prec(&em4, w_work);
    let osc = s2.mul_prec(&em2, w_work).mul_pow2(1).div_prec(&denom, w);
    let near_one = one.sub_prec(&em4, w_work).div_prec(&denom, w).copysign(mag);
    (osc, near_one)
}

impl Complex<BigFloat> {
    /// Correctly rounded complex sine `sin(self)` (matches GNU MPC `mpc_sin`).
    #[must_use]
    pub fn sin(&self) -> Self {
        let p = self.precision();
        let x_neg = self.re.is_sign_negative();
        let y_neg = self.im.is_sign_negative();
        if self.re.is_zero() {
            let im = self.im.to_precision(p).sinh();
            return Self::new(BigFloat::signed_zero(x_neg, p), im);
        }
        if self.im.is_zero() {
            if !self.re.is_finite() {
                return Self::new(BigFloat::nan(p), BigFloat::signed_zero(y_neg, p));
            }
            let re = self.re.to_precision(p).sin();
            let c_neg = sincos_raw(&self.re, 32).1.is_sign_negative();
            return Self::new(re, BigFloat::signed_zero(y_neg ^ c_neg, p));
        }
        if self.im.is_infinite() {
            if !self.re.is_finite() {
                return Self::new(BigFloat::nan(p), BigFloat::signed_infinity(y_neg, p));
            }
            let (s, c) = sincos_raw(&self.re, 32);
            return Self::new(
                BigFloat::signed_infinity(s.is_sign_negative(), p),
                BigFloat::signed_infinity(c.is_sign_negative() ^ y_neg, p),
            );
        }
        if !self.is_finite() {
            return Self::new(BigFloat::nan(p), BigFloat::nan(p));
        }
        ziv_complex_pair(p, |w| {
            let w_work = w.saturating_add(20);
            let (sx, cx) = sincos_raw(&self.re, w_work);
            let shy = sinh_raw(&self.im, w_work);
            let chy = cosh_raw(&self.im, w_work);
            (sx.mul_prec(&chy, w), cx.mul_prec(&shy, w), 16, 16)
        })
    }

    /// Correctly rounded complex cosine `cos(self)` (matches GNU MPC `mpc_cos`).
    #[must_use]
    pub fn cos(&self) -> Self {
        let p = self.precision();
        let x_neg = self.re.is_sign_negative();
        let y_neg = self.im.is_sign_negative();
        if self.re.is_zero() {
            if self.im.is_nan() {
                return Self::new(BigFloat::nan(p), BigFloat::signed_zero(x_neg, p));
            }
            let re = self.im.to_precision(p).cosh();
            return Self::new(re, BigFloat::signed_zero(!(x_neg ^ y_neg), p));
        }
        if self.im.is_zero() {
            if self.re.is_nan() {
                return Self::new(BigFloat::nan(p), BigFloat::signed_zero(y_neg, p));
            }
            if self.re.is_infinite() {
                return Self::new(BigFloat::nan(p), BigFloat::signed_zero(!(x_neg ^ y_neg), p));
            }
            let re = self.re.to_precision(p).cos();
            let s_neg = sincos_raw(&self.re, 32).0.is_sign_negative();
            return Self::new(re, BigFloat::signed_zero(!(s_neg ^ y_neg), p));
        }
        if self.im.is_infinite() {
            if self.re.is_nan() {
                return Self::new(BigFloat::infinity(p), BigFloat::nan(p));
            }
            if self.re.is_infinite() {
                return Self::new(
                    BigFloat::signed_infinity(!(x_neg ^ y_neg), p),
                    BigFloat::nan(p),
                );
            }
            let (s, c) = sincos_raw(&self.re, 32);
            return Self::new(
                BigFloat::signed_infinity(c.is_sign_negative(), p),
                BigFloat::signed_infinity(!(s.is_sign_negative() ^ y_neg), p),
            );
        }
        if !self.is_finite() {
            return Self::new(BigFloat::nan(p), BigFloat::nan(p));
        }
        ziv_complex_pair(p, |w| {
            let w_work = w.saturating_add(20);
            let (sx, cx) = sincos_raw(&self.re, w_work);
            let shy = sinh_raw(&self.im, w_work);
            let chy = cosh_raw(&self.im, w_work);
            (
                cx.mul_prec(&chy, w),
                sx.mul_prec(&shy, w).neg_exact(),
                16,
                16,
            )
        })
    }

    /// Correctly rounded complex tangent `tan(self)` (matches GNU MPC `mpc_tan`).
    #[must_use]
    pub fn tan(&self) -> Self {
        let p = self.precision();
        let x_neg = self.re.is_sign_negative();
        let y_neg = self.im.is_sign_negative();
        if self.im.is_infinite() {
            let re_zero = if self.re.is_nan() {
                BigFloat::zero(p)
            } else if self.re.is_infinite() || self.re.is_zero() {
                BigFloat::signed_zero(x_neg, p)
            } else {
                let (s, c) = sincos_raw(&self.re, 32);
                BigFloat::signed_zero(s.is_sign_negative() ^ c.is_sign_negative(), p)
            };
            let im_one = if y_neg {
                BigFloat::one(p).neg_exact()
            } else {
                BigFloat::one(p)
            };
            return Self::new(re_zero, im_one);
        }
        if self.re.is_zero() {
            return Self::new(
                BigFloat::signed_zero(x_neg, p),
                self.im.to_precision(p).tanh(),
            );
        }
        if self.im.is_zero() {
            if !self.re.is_finite() {
                return Self::new(BigFloat::nan(p), BigFloat::nan(p));
            }
            return Self::new(
                self.re.to_precision(p).tan(),
                BigFloat::signed_zero(y_neg, p),
            );
        }
        if !self.is_finite() {
            return Self::new(BigFloat::nan(p), BigFloat::nan(p));
        }
        ziv_complex_pair(p, |w| {
            let w_work = w.saturating_add(24);
            if self.im.exponent().is_some_and(|e| e > 19) {
                let (re_out, im_out) = large_tan_pair_raw(&self.re, &self.im, w, w_work);
                return (re_out, im_out, 20, 20);
            }
            let (sx, cx) = sincos_raw(&self.re, w_work);
            let shy = sinh_raw(&self.im, w_work);
            let chy = cosh_raw(&self.im, w_work);
            let denom = cx
                .mul_prec(&cx, w_work)
                .add_prec(&shy.mul_prec(&shy, w_work), w_work);
            let re_out = sx.mul_prec(&cx, w_work).div_prec(&denom, w);
            let im_out = shy.mul_prec(&chy, w_work).div_prec(&denom, w);
            (re_out, im_out, 20, 20)
        })
    }

    /// Correctly rounded complex hyperbolic sine `sinh(self)` (matches GNU MPC `mpc_sinh`).
    #[must_use]
    pub fn sinh(&self) -> Self {
        // `sinh(x + iy) = -i * sin(y + i(-x))` — handle Annex G signs directly.
        let p = self.precision();
        let x_neg = self.re.is_sign_negative();
        let y_neg = self.im.is_sign_negative();
        if self.re.is_zero() {
            if !self.im.is_finite() {
                return Self::new(BigFloat::signed_zero(x_neg, p), BigFloat::nan(p));
            }
            let im = self.im.to_precision(p).sin();
            let c_neg = if self.im.is_zero() {
                false
            } else {
                sincos_raw(&self.im, 32).1.is_sign_negative()
            };
            return Self::new(BigFloat::signed_zero(x_neg ^ c_neg, p), im);
        }
        if self.im.is_zero() {
            if self.re.is_nan() {
                return Self::new(BigFloat::nan(p), BigFloat::signed_zero(y_neg, p));
            }
            return Self::new(
                self.re.to_precision(p).sinh(),
                BigFloat::signed_zero(y_neg, p),
            );
        }
        if self.re.is_infinite() {
            if !self.im.is_finite() {
                return Self::new(BigFloat::signed_infinity(x_neg, p), BigFloat::nan(p));
            }
            let (s, c) = sincos_raw(&self.im, 32);
            return Self::new(
                BigFloat::signed_infinity(x_neg ^ c.is_sign_negative(), p),
                BigFloat::signed_infinity(s.is_sign_negative(), p),
            );
        }
        if !self.is_finite() {
            return Self::new(BigFloat::nan(p), BigFloat::nan(p));
        }
        ziv_complex_pair(p, |w| {
            let w_work = w.saturating_add(20);
            let shx = sinh_raw(&self.re, w_work);
            let chx = cosh_raw(&self.re, w_work);
            let (sy, cy) = sincos_raw(&self.im, w_work);
            (shx.mul_prec(&cy, w), chx.mul_prec(&sy, w), 16, 16)
        })
    }

    /// Correctly rounded complex hyperbolic cosine `cosh(self)` (matches GNU MPC `mpc_cosh`).
    #[must_use]
    pub fn cosh(&self) -> Self {
        let p = self.precision();
        let x_neg = self.re.is_sign_negative();
        let y_neg = self.im.is_sign_negative();
        if self.re.is_zero() {
            if self.im.is_nan() {
                return Self::new(BigFloat::nan(p), BigFloat::signed_zero(x_neg, p));
            }
            if self.im.is_infinite() {
                return Self::new(BigFloat::nan(p), BigFloat::signed_zero(x_neg ^ y_neg, p));
            }
            let re = self.im.to_precision(p).cos();
            let s_neg = if self.im.is_zero() {
                y_neg
            } else {
                sincos_raw(&self.im, 32).0.is_sign_negative()
            };
            return Self::new(re, BigFloat::signed_zero(x_neg ^ s_neg, p));
        }
        if self.im.is_zero() {
            if self.re.is_nan() {
                return Self::new(BigFloat::nan(p), BigFloat::signed_zero(!y_neg, p));
            }
            return Self::new(
                self.re.to_precision(p).cosh(),
                BigFloat::signed_zero(x_neg ^ y_neg, p),
            );
        }
        if self.re.is_infinite() {
            if self.im.is_nan() {
                return Self::new(BigFloat::infinity(p), BigFloat::nan(p));
            }
            if self.im.is_infinite() {
                return Self::new(
                    BigFloat::signed_infinity(x_neg ^ y_neg, p),
                    BigFloat::nan(p),
                );
            }
            let (s, c) = sincos_raw(&self.im, 32);
            return Self::new(
                BigFloat::signed_infinity(c.is_sign_negative(), p),
                BigFloat::signed_infinity(x_neg ^ s.is_sign_negative(), p),
            );
        }
        if !self.is_finite() {
            return Self::new(BigFloat::nan(p), BigFloat::nan(p));
        }
        ziv_complex_pair(p, |w| {
            let w_work = w.saturating_add(20);
            let shx = sinh_raw(&self.re, w_work);
            let chx = cosh_raw(&self.re, w_work);
            let (sy, cy) = sincos_raw(&self.im, w_work);
            (chx.mul_prec(&cy, w), shx.mul_prec(&sy, w), 16, 16)
        })
    }

    /// Correctly rounded complex hyperbolic tangent `tanh(self)` (matches GNU MPC `mpc_tanh`).
    #[must_use]
    pub fn tanh(&self) -> Self {
        let p = self.precision();
        let x_neg = self.re.is_sign_negative();
        let y_neg = self.im.is_sign_negative();
        if self.re.is_infinite() {
            let re_one = if x_neg {
                BigFloat::one(p).neg_exact()
            } else {
                BigFloat::one(p)
            };
            let im_zero = if self.im.is_nan() {
                BigFloat::zero(p)
            } else if self.im.is_infinite() || self.im.is_zero() {
                BigFloat::signed_zero(y_neg, p)
            } else {
                let (s, c) = sincos_raw(&self.im, 32);
                BigFloat::signed_zero(s.is_sign_negative() ^ c.is_sign_negative(), p)
            };
            return Self::new(re_one, im_zero);
        }
        if self.im.is_zero() {
            if self.re.is_nan() {
                return Self::new(BigFloat::nan(p), BigFloat::signed_zero(y_neg, p));
            }
            return Self::new(
                self.re.to_precision(p).tanh(),
                BigFloat::signed_zero(y_neg, p),
            );
        }
        if self.re.is_zero() {
            if !self.im.is_finite() {
                return Self::new(BigFloat::nan(p), BigFloat::nan(p));
            }
            return Self::new(
                BigFloat::signed_zero(x_neg, p),
                self.im.to_precision(p).tan(),
            );
        }
        if !self.is_finite() {
            return Self::new(BigFloat::nan(p), BigFloat::nan(p));
        }
        ziv_complex_pair(p, |w| {
            let w_work = w.saturating_add(24);
            if self.re.exponent().is_some_and(|e| e > 19) {
                let (im_out, re_out) = large_tan_pair_raw(&self.im, &self.re, w, w_work);
                return (re_out, im_out, 20, 20);
            }
            let shx = sinh_raw(&self.re, w_work);
            let chx = cosh_raw(&self.re, w_work);
            let (sy, cy) = sincos_raw(&self.im, w_work);
            let denom = shx
                .mul_prec(&shx, w_work)
                .add_prec(&cy.mul_prec(&cy, w_work), w_work);
            let re_out = shx.mul_prec(&chx, w_work).div_prec(&denom, w);
            let im_out = sy.mul_prec(&cy, w_work).div_prec(&denom, w);
            (re_out, im_out, 20, 20)
        })
    }
}
