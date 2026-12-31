//! Correctly rounded complex circular and hyperbolic functions
//! (`sin`, `cos`, `tan`, `sinh`, `cosh`, `tanh`) on [`Complex<BigFloat>`].

use crate::types::Complex;

use super::complex_ops::ziv_complex_pair;
use super::exp_ln::exp_raw;
use super::hyperbolic::{cosh_raw, sinh_raw};
use super::trig::sincos_raw;
use super::BigFloat;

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
                let s2 = sincos_raw(&self.re.mul_pow2(1), 32).0;
                BigFloat::signed_zero(s2.is_sign_negative(), p)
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
            let ay = self.im.abs();
            // For large `|y|`, avoid overflowing `sinh(y)^2`:
            // `tan(x + iy) = 2 sin(2x) e^(-2|y|) / D + i sign(y) (1 - e^(-4|y|)) / D`.
            if ay.exponent().is_some_and(|e| e > 20) {
                let two_ay = ay.mul_pow2(1);
                let em2y = exp_raw(&two_ay.neg_exact(), w_work);
                let (s2x, c2x) = sincos_raw(&self.re.mul_pow2(1), w_work);
                let one = BigFloat::one(w_work);
                let re_out = s2x.mul_prec(&em2y, w).mul_pow2(1);
                let im_out = if two_ay.exponent().is_some_and(|e| e > i64::from(w_work)) {
                    one.to_precision(w).copysign(&self.im)
                } else {
                    let denom = one.add_prec(&c2x.mul_prec(&em2y, w_work).mul_pow2(1), w_work);
                    one.div_prec(&denom, w).copysign(&self.im)
                };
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
                let s2 = sincos_raw(&self.im.mul_pow2(1), 32).0;
                BigFloat::signed_zero(s2.is_sign_negative(), p)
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
            let ax = self.re.abs();
            if ax.exponent().is_some_and(|e| e > 20) {
                let two_ax = ax.mul_pow2(1);
                let em2x = exp_raw(&two_ax.neg_exact(), w_work);
                let (s2y, c2y) = sincos_raw(&self.im.mul_pow2(1), w_work);
                let one = BigFloat::one(w_work);
                let im_out = s2y.mul_prec(&em2x, w).mul_pow2(1);
                let re_out = if two_ax.exponent().is_some_and(|e| e > i64::from(w_work)) {
                    one.to_precision(w).copysign(&self.re)
                } else {
                    let denom = one.add_prec(&c2y.mul_prec(&em2x, w_work).mul_pow2(1), w_work);
                    one.div_prec(&denom, w).copysign(&self.re)
                };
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
