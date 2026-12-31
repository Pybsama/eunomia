//! Correctly rounded elliptic inverse functions (`asin`, `acos`, `acosh`,
//! `asinh`) on [`Complex<BigFloat>`] with C99 Annex G branch cuts.

use crate::types::Complex;

use super::complex_core::hypot_finite_exact;
use super::complex_exp_ln::log_abs_finite_nonzero_raw;
use super::complex_ops::ziv_complex_pair;
use super::consts::{ln_2_raw, pi_raw};
use super::exp_ln::ziv_real;
use super::hyperbolic::asinh_raw;
use super::trig::atan2_finite_nonzero_raw;
use super::BigFloat;

/// - `COSINE == false`: `t = atan2(x, sqrt(A^2 - x^2))` (for `asin`), or
/// - `COSINE == true`: `t = atan2(sqrt(A^2 - x^2), x)` (for `acos` / `acosh`).
fn ellipse_raw<const COSINE: bool>(x: &BigFloat, y: &BigFloat, w: u32) -> (BigFloat, BigFloat) {
    let w_work = w.saturating_add(36);
    let u = x.abs();
    let v = y.abs();
    let max_exp = u.exponent().unwrap_or(0).max(v.exponent().unwrap_or(0));
    if max_exp > i64::from(w_work) + 16 {
        // Asymptotic regime where `1 / |z|^2 < 2^(-2*w_work - 32)`.
        let r = log_abs_finite_nonzero_raw(&u, &v, w_work).add_prec(&ln_2_raw(w_work), w);
        let t = if COSINE {
            atan2_finite_nonzero_raw(&v, x, w)
        } else {
            atan2_finite_nonzero_raw(x, &v, w)
        };
        return (r, t);
    }

    let one = BigFloat::one(w_work.max(u.prec).max(v.prec));
    let far = u.add_prec(&one, w_work.max(u.prec));
    let near = u.sub_prec(&one, w_work.max(u.prec)).abs();
    let p = hypot_finite_exact(&far, &v, w_work);
    let q = if near.is_zero() {
        v.to_precision(w_work)
    } else {
        hypot_finite_exact(&near, &v, w_work)
    };
    let a = p.add_prec(&q, w_work).mul_pow2(-1);

    // Rationalized excess `b2 = A - max(1, |x|) > 0` without cancellation.
    let v2 = v.mul_prec(&v, w_work);
    let term1 = v2.div_prec(&p.add_prec(&far, w_work), w_work);
    let term2 = if near.is_zero() {
        v.to_precision(w_work)
    } else {
        v2.div_prec(&q.add_prec(&near, w_work), w_work)
    };
    let b2 = term1.add_prec(&term2, w_work).mul_pow2(-1);

    let (h, w_e) = if u <= one {
        (b2.clone(), near.add_prec(&b2, w_work))
    } else {
        (near.add_prec(&b2, w_work), b2)
    };
    let height = h
        .mul_prec(&a.add_prec(&one, w_work), w_work)
        .sqrt_prec(w_work);
    let width = w_e
        .mul_prec(&a.add_prec(&u, w_work), w_work)
        .sqrt_prec(w_work);

    let r = asinh_raw(&height, w);
    let t = if COSINE {
        atan2_finite_nonzero_raw(&width, x, w)
    } else {
        atan2_finite_nonzero_raw(x, &width, w)
    };
    (r, t)
}

impl Complex<BigFloat> {
    /// C99 Annex G branch cuts `(-∞, -1)` and `(1, +∞)` and signed zeros
    /// (matches GNU MPC `mpc_asin`).
    #[must_use]
    pub fn asin(&self) -> Self {
        let p = self.precision();
        let x_neg = self.re.is_sign_negative();
        let y_neg = self.im.is_sign_negative();

        if self.re.is_infinite() {
            if self.im.is_nan() {
                return Self::new(BigFloat::nan(p), BigFloat::infinity(p));
            }
            if self.im.is_infinite() {
                let q = BigFloat::pi(p).mul_pow2(-2);
                return Self::new(
                    if x_neg { q.neg_exact() } else { q },
                    BigFloat::signed_infinity(y_neg, p),
                );
            }
            let hp = BigFloat::frac_pi_2(p);
            return Self::new(
                if x_neg { hp.neg_exact() } else { hp },
                BigFloat::signed_infinity(y_neg, p),
            );
        }
        if self.im.is_infinite() {
            if self.re.is_nan() {
                return Self::new(BigFloat::nan(p), BigFloat::signed_infinity(y_neg, p));
            }
            return Self::new(
                BigFloat::signed_zero(x_neg, p),
                BigFloat::signed_infinity(y_neg, p),
            );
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
                self.im.to_precision(p).asinh(),
            );
        }
        if self.im.is_zero() {
            let ax = self.re.abs();
            let one = BigFloat::one(self.re.prec);
            if ax <= one {
                return Self::new(
                    self.re.to_precision(p).asin(),
                    BigFloat::signed_zero(y_neg, p),
                );
            }
            let hp = BigFloat::frac_pi_2(p);
            let re = if x_neg { hp.neg_exact() } else { hp };
            let im = ax.to_precision(p).acosh().copysign(&self.im);
            return Self::new(re, im);
        }

        ziv_complex_pair(p, |w| {
            let (r, t) = ellipse_raw::<false>(&self.re, &self.im, w);
            (t, r.copysign(&self.im), 20, 20)
        })
    }

    /// Correctly rounded principal complex arccosine `acos(self)` following
    /// C99 Annex G branch cuts `(-∞, -1)` and `(1, +∞)` and signed zeros
    /// (matches GNU MPC `mpc_acos`).
    #[must_use]
    pub fn acos(&self) -> Self {
        let p = self.precision();
        let x_neg = self.re.is_sign_negative();
        let y_neg = self.im.is_sign_negative();

        if self.re.is_infinite() {
            if self.im.is_nan() {
                return Self::new(BigFloat::nan(p), BigFloat::neg_infinity(p));
            }
            if self.im.is_infinite() {
                let re = if x_neg {
                    ziv_real(p, |w| {
                        (
                            pi_raw(w)
                                .mul_prec(&BigFloat::from_u64(3, w), w)
                                .mul_pow2(-2),
                            8,
                        )
                    })
                } else {
                    BigFloat::pi(p).mul_pow2(-2)
                };
                return Self::new(re, BigFloat::signed_infinity(!y_neg, p));
            }
            let re = if x_neg {
                BigFloat::pi(p)
            } else {
                BigFloat::zero(p)
            };
            return Self::new(re, BigFloat::signed_infinity(!y_neg, p));
        }
        if self.im.is_infinite() {
            if self.re.is_nan() {
                return Self::new(BigFloat::nan(p), BigFloat::signed_infinity(!y_neg, p));
            }
            return Self::new(BigFloat::frac_pi_2(p), BigFloat::signed_infinity(!y_neg, p));
        }
        if self.re.is_zero() && self.im.is_nan() {
            return Self::new(BigFloat::frac_pi_2(p), BigFloat::nan(p));
        }
        if self.is_nan() {
            return Self::new(BigFloat::nan(p), BigFloat::nan(p));
        }
        if self.re.is_zero() {
            return Self::new(
                BigFloat::frac_pi_2(p),
                self.im.to_precision(p).asinh().neg_exact(),
            );
        }
        if self.im.is_zero() {
            let ax = self.re.abs();
            let one = BigFloat::one(self.re.prec);
            if ax <= one {
                return Self::new(
                    self.re.to_precision(p).acos(),
                    BigFloat::signed_zero(!y_neg, p),
                );
            }
            let re = if x_neg {
                BigFloat::pi(p)
            } else {
                BigFloat::zero(p)
            };
            let im = ax.to_precision(p).acosh().copysign(&self.im).neg_exact();
            return Self::new(re, im);
        }

        ziv_complex_pair(p, |w| {
            let (r, t) = ellipse_raw::<true>(&self.re, &self.im, w);
            (t, r.copysign(&self.im).neg_exact(), 20, 20)
        })
    }

    /// Correctly rounded principal complex inverse hyperbolic cosine `acosh(self)`
    /// following C99 Annex G branch cut `(-∞, 1)` and signed zeros
    /// (matches GNU MPC `mpc_acosh`).
    #[must_use]
    pub fn acosh(&self) -> Self {
        let p = self.precision();
        let x_neg = self.re.is_sign_negative();
        let y_neg = self.im.is_sign_negative();

        if self.re.is_infinite() {
            if self.im.is_nan() {
                return Self::new(BigFloat::infinity(p), BigFloat::nan(p));
            }
            if self.im.is_infinite() {
                let im = if x_neg {
                    ziv_real(p, |w| {
                        (
                            pi_raw(w)
                                .mul_prec(&BigFloat::from_u64(3, w), w)
                                .mul_pow2(-2),
                            8,
                        )
                    })
                } else {
                    BigFloat::pi(p).mul_pow2(-2)
                };
                return Self::new(BigFloat::infinity(p), im.copysign(&self.im));
            }
            let im = if x_neg {
                BigFloat::pi(p).copysign(&self.im)
            } else {
                BigFloat::signed_zero(y_neg, p)
            };
            return Self::new(BigFloat::infinity(p), im);
        }
        if self.im.is_infinite() {
            if self.re.is_nan() {
                return Self::new(BigFloat::infinity(p), BigFloat::nan(p));
            }
            return Self::new(
                BigFloat::infinity(p),
                BigFloat::frac_pi_2(p).copysign(&self.im),
            );
        }
        if self.is_nan() {
            return Self::new(BigFloat::nan(p), BigFloat::nan(p));
        }
        if self.re.is_zero() {
            return Self::new(
                self.im.abs().to_precision(p).asinh(),
                BigFloat::frac_pi_2(p).copysign(&self.im),
            );
        }
        if self.im.is_zero() {
            let ax = self.re.abs();
            let one = BigFloat::one(self.re.prec);
            if ax <= one {
                return Self::new(
                    BigFloat::zero(p),
                    self.re.to_precision(p).acos().copysign(&self.im),
                );
            }
            let re = ax.to_precision(p).acosh();
            let im = if x_neg {
                BigFloat::pi(p).copysign(&self.im)
            } else {
                BigFloat::signed_zero(y_neg, p)
            };
            return Self::new(re, im);
        }

        ziv_complex_pair(p, |w| {
            let (r, t) = ellipse_raw::<true>(&self.re, &self.im, w);
            (r, t.copysign(&self.im), 20, 20)
        })
    }

    /// Correctly rounded principal complex inverse hyperbolic sine `asinh(self)`
    /// following C99 Annex G branch cuts `(-i∞, -i)` and `(i, +i∞)` and signed zeros
    /// (matches GNU MPC `mpc_asinh`).
    #[must_use]
    pub fn asinh(&self) -> Self {
        // Exact identity preserving all C99 Annex G signed zeros:
        // `asinh(x + iy) = (Im(asin(y + ix)), Re(asin(y + ix)))`!
        let swapped = Self::new(self.im.clone(), self.re.clone()).asin();
        Self::new(swapped.im, swapped.re)
    }
}
