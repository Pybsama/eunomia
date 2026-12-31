//! Correctly rounded principal complex square root [`Complex<BigFloat>::sqrt`]
//! with C99 Annex G branch cuts, signed zeros, and exact algebraic midpoint
//! resolution.

use core::cmp::Ordering;

use crate::exact::bigint::{add_mag, shl_mag, sub_mag};
use crate::types::Complex;

use super::complex_core::hypot_finite_exact;
use super::{BigFloat, Kind};

/// Exact midpoint decision for `sqrt(x + iy)` component `a`:
/// `4 a^4 - 4 |x| a^2 - y^2` when `plus_x == true` (the larger root `sqrt((r + |x|)/2)`),
/// or `4 a^4 + 4 |x| a^2 - y^2` when `plus_x == false` (the smaller root `|y| / (2*big)`).
fn sqrt_component_exact_midpoint(
    approx: &BigFloat,
    ax: &BigFloat,
    ay: &BigFloat,
    plus_x: bool,
    neg_out: bool,
    p: u32,
) -> BigFloat {
    // Round `approx` to `p` bits; the midpoint lies halfway between adjacent `p`-bit values.
    let lo = approx.to_precision(p);
    let Kind::Finite { sig, exp, .. } = &lo.kind else {
        return lo;
    };
    let exp2 = *exp - i64::from(p);
    // Construct exact midpoint `m = (2*sig + 1) * 2^(exp2 - 1)` (or `2*sig - 1` if `approx < lo`).
    let cmp_lo = approx
        .abs()
        .partial_cmp(&lo.abs())
        .unwrap_or(Ordering::Equal);
    let (mid_sig, mid_exp2, lo_cand, hi_cand) = if cmp_lo == Ordering::Less {
        let two_sig = shl_mag(sig, 1);
        let m_sig = sub_mag(&two_sig, &[1]);
        let prev = BigFloat::round_dyadic(neg_out, &sub_mag(sig, &[1]), exp2, p, false);
        (
            m_sig,
            exp2 - 1,
            prev,
            lo.copysign(&BigFloat::signed_zero(neg_out, p)),
        )
    } else {
        let two_sig = shl_mag(sig, 1);
        let m_sig = add_mag(&two_sig, &[1]);
        let next = BigFloat::round_dyadic(neg_out, &add_mag(sig, &[1]), exp2, p, false);
        (
            m_sig,
            exp2 - 1,
            lo.copysign(&BigFloat::signed_zero(neg_out, p)),
            next,
        )
    };
    let m = BigFloat::round_dyadic(false, &mid_sig, mid_exp2, p + 2, false);
    let m2 = m.mul_prec(&m, 2 * p + 6);
    let m4_4 = m2.mul_prec(&m2, 4 * p + 12).mul_pow2(2);
    let x_m2_4 = ax.mul_prec(&m2, ax.prec + 2 * p + 8).mul_pow2(2);
    let y2 = ay.mul_prec(ay, 2 * ay.prec + 4);
    let poly_prec = (4 * p + 2 * ax.prec + 2 * ay.prec + 32).max(256);
    let poly = if plus_x {
        m4_4.sub_prec(&x_m2_4, poly_prec).sub_prec(&y2, poly_prec)
    } else {
        m4_4.add_prec(&x_m2_4, poly_prec).sub_prec(&y2, poly_prec)
    };
    if poly.is_zero() {
        // Exact tie: round to even LSB.
        let Kind::Finite { sig: lo_sig, .. } = &lo_cand.kind else {
            return lo_cand;
        };
        if lo_sig.first().is_some_and(|&w| (w & 1) == 0) {
            lo_cand
        } else {
            hi_cand
        }
    } else if poly.is_sign_negative() {
        // `f(m) < 0` => true root `> m` => round up in magnitude.
        hi_cand
    } else {
        // `f(m) > 0` => true root `< m` => round down in magnitude.
        lo_cand
    }
}

impl Complex<BigFloat> {
    /// Correctly rounded principal complex square root `sqrt(self)` following
    /// C99 Annex G branch cuts and signed-zero conventions (matches GNU MPC `mpc_sqrt`).
    #[must_use]
    pub fn sqrt(&self) -> Self {
        let p = self.precision();
        let y_neg = self.im.is_sign_negative();
        // C99 Annex G / MPC special values.
        if self.im.is_infinite() {
            return Self::new(BigFloat::infinity(p), BigFloat::signed_infinity(y_neg, p));
        }
        if self.re.is_infinite() {
            if self.re.is_sign_negative() {
                if self.im.is_nan() {
                    return Self::new(BigFloat::nan(p), BigFloat::infinity(p));
                }
                return Self::new(BigFloat::zero(p), BigFloat::signed_infinity(y_neg, p));
            }
            if self.im.is_nan() {
                return Self::new(BigFloat::infinity(p), BigFloat::nan(p));
            }
            return Self::new(BigFloat::infinity(p), BigFloat::signed_zero(y_neg, p));
        }
        if self.is_nan() {
            return Self::new(BigFloat::nan(p), BigFloat::nan(p));
        }
        if self.im.is_zero() {
            if self.re.is_zero() {
                return Self::new(BigFloat::zero(p), BigFloat::signed_zero(y_neg, p));
            }
            if self.re.is_sign_negative() {
                return Self::new(
                    BigFloat::zero(p),
                    self.re.abs().sqrt_prec(p).copysign(&self.im),
                );
            }
            return Self::new(self.re.sqrt_prec(p), BigFloat::signed_zero(y_neg, p));
        }
        if self.re.is_zero() {
            let r = self.im.abs().mul_pow2(-1).sqrt_prec(p);
            return Self::new(r.clone(), r.copysign(&self.im));
        }

        // General finite nonzero `x + iy`: rescale by `2^(-2k)` so inputs are O(1).
        let max_exp = self
            .re
            .exponent()
            .unwrap_or(0)
            .max(self.im.exponent().unwrap_or(0));
        let k = max_exp >> 1;
        let ax = self.re.abs().mul_pow2(-2 * k);
        let ay = self.im.abs().mul_pow2(-2 * k);
        let x_neg = self.re.is_sign_negative();

        let mut extra = 24_u32;
        let mut re_done: Option<BigFloat> = None;
        let mut im_done: Option<BigFloat> = None;
        loop {
            let w = p.saturating_add(extra);
            let r = hypot_finite_exact(&ax, &ay, w.saturating_add(16));
            let big = r
                .add_prec(&ax, w.saturating_add(16))
                .mul_pow2(-1)
                .sqrt_prec(w);
            let small = ay.div_prec(&big.mul_pow2(1), w);
            let (re_raw, im_raw) = if x_neg {
                (small.mul_pow2(k), big.mul_pow2(k).copysign(&self.im))
            } else {
                (big.mul_pow2(k), small.mul_pow2(k).copysign(&self.im))
            };
            if re_done.is_none() {
                if let Some(val) = re_raw.can_round(8, p) {
                    re_done = Some(val);
                } else if extra > p.saturating_mul(2).saturating_add(64) {
                    re_done = Some(
                        sqrt_component_exact_midpoint(
                            &re_raw.mul_pow2(-k),
                            &ax,
                            &ay,
                            !x_neg,
                            false,
                            p,
                        )
                        .mul_pow2(k),
                    );
                }
            }
            if im_done.is_none() {
                if let Some(val) = im_raw.can_round(8, p) {
                    im_done = Some(val);
                } else if extra > p.saturating_mul(2).saturating_add(64) {
                    im_done = Some(
                        sqrt_component_exact_midpoint(
                            &im_raw.mul_pow2(-k),
                            &ax,
                            &ay,
                            x_neg,
                            y_neg,
                            p,
                        )
                        .mul_pow2(k),
                    );
                }
            }
            if let (Some(re), Some(im)) = (&re_done, &im_done) {
                return Self::new(re.clone(), im.clone());
            }
            extra = extra.saturating_mul(2);
        }
    }
}
