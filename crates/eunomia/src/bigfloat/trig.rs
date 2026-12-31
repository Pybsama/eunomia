//! Arbitrary-precision real trigonometric and inverse trigonometric functions
//! (`sin`, `cos`, `tan`, `asin`, `acos`, `atan`, `atan2`) with Payne-Hanek
//! range reduction and Ziv correct rounding.

use super::consts::pi_raw;
use super::exp_ln::{round_to_bigint, ziv_real};
use super::{BigFloat, Kind};

/// Working-precision `(sin(x), cos(x))` for finite nonzero `x`, accurate to
/// at least `w - 10` significant bits in each component.
pub(crate) fn sincos_raw(x: &BigFloat, w: u32) -> (BigFloat, BigFloat) {
    if !x.is_finite() {
        return (BigFloat::nan(w), BigFloat::nan(w));
    }
    let x_exp = x.exponent().unwrap_or(0);
    // Reduce `x = q * (pi/2) + r` with `|r| <= pi/4`.
    let (q_mod4, r) = if x_exp <= -1 {
        // `|x| < 0.5 < pi/4`, no range reduction needed.
        (0_u8, x.to_precision(w.saturating_add(32)))
    } else {
        let mut extra_pi = (x_exp.max(0) as u32).saturating_add(48);
        loop {
            let w_pi = w.saturating_add(extra_pi);
            let half_pi = pi_raw(w_pi).mul_pow2(-1);
            let q_prec = (x_exp.max(0) as u32).saturating_add(64);
            let q_bf = x.div_prec(&half_pi, q_prec);
            let q = round_to_bigint(&q_bf);
            let q_bf_exact = BigFloat::from_bigint(&q, w_pi);
            let prod = q_bf_exact.mul_prec(&half_pi, w_pi);
            let r = x.sub_prec(&prod, w_pi);
            let r_exp = r.exponent().unwrap_or(-1000);
            let lost = (x_exp.max(0) - r_exp).max(0) as u32;
            if !r.is_zero() && extra_pi >= lost.saturating_add(36) {
                let rem4 = (&q % &crate::exact::BigInt::from(4_i32)).to_f64() as i32;
                let q_mod4 = rem4.rem_euclid(4) as u8;
                break (q_mod4, r.to_precision(w.saturating_add(32)));
            }
            extra_pi = lost.saturating_add(64).max(extra_pi.saturating_mul(2));
        }
    };

    let r_exp = r.exponent().unwrap_or(0);
    let s = if r_exp < -16 {
        0_u32
    } else {
        (w / 16).clamp(4, 24)
    };
    let w_work = w.saturating_add(2 * s + 32);
    let u = r.to_precision(w_work).mul_pow2(-(i64::from(s)));
    let u2 = u.mul_prec(&u, w_work);
    let u_exp = u.exponent().unwrap_or(0);

    // `sin(u) = u - u^3/3! + u^5/5! - ...`
    // `1 - cos(u) = u^2/2! - u^4/4! + ...` (avoids cancellation near 0).
    let mut su = u.clone();
    let mut term_s = u;
    let mut c1 = u2.mul_pow2(-1);
    let mut term_c = c1.clone();
    let mut k = 1_u64;
    loop {
        let d1 = BigFloat::from_u64(2 * k * (2 * k + 1), w_work);
        term_s = term_s
            .mul_prec(&u2, w_work)
            .div_prec(&d1, w_work)
            .neg_exact();
        let d2 = BigFloat::from_u64((2 * k + 1) * (2 * k + 2), w_work);
        term_c = term_c
            .mul_prec(&u2, w_work)
            .div_prec(&d2, w_work)
            .neg_exact();
        su = su.add_prec(&term_s, w_work);
        c1 = c1.add_prec(&term_c, w_work);
        let s_done = term_s
            .exponent()
            .is_none_or(|e| e < u_exp - i64::from(w_work) - 4);
        let c_done = term_c
            .exponent()
            .is_none_or(|e| e < 2 * u_exp - i64::from(w_work) - 4);
        if s_done && c_done {
            break;
        }
        k += 1;
    }

    // Exact angle doubling: `sin(2a) = 2 sin(a) (1 - c1(a))`, `c1(2a) = 2 sin(a)^2`.
    let one = BigFloat::one(w_work);
    for _ in 0..s {
        let cos_a = one.sub_prec(&c1, w_work);
        let next_s = su.mul_prec(&cos_a, w_work).mul_pow2(1);
        let next_c1 = su.mul_prec(&su, w_work).mul_pow2(1);
        su = next_s;
        c1 = next_c1;
    }
    let cr = one.sub_prec(&c1, w_work).to_precision(w);
    let sr = su.to_precision(w);
    match q_mod4 {
        0 => (sr, cr),
        1 => (cr, sr.neg_exact()),
        2 => (sr.neg_exact(), cr.neg_exact()),
        _ => (cr.neg_exact(), sr),
    }
}

/// Working-precision `tan(x)` for finite nonzero `x`, accurate to `w - 12` bits.
pub(crate) fn tan_raw(x: &BigFloat, w: u32) -> BigFloat {
    let (s, c) = sincos_raw(x, w.saturating_add(16));
    s.div_prec(&c, w)
}

/// Working-precision `atan(x)` for finite nonzero `x`, accurate to `w - 12` bits.
pub(crate) fn atan_raw(x: &BigFloat, w: u32) -> BigFloat {
    let ax = x.abs();
    let w_work = w.saturating_add(32);
    let one = BigFloat::one(w_work);
    let (recip_mode, mut u) = if ax > one {
        (true, one.div_prec(&ax, w_work))
    } else {
        (false, ax.to_precision(w_work))
    };

    // Half-angle reduction `atan(u) = 2 * atan(u / (1 + sqrt(1 + u^2)))`.
    let s = if u.exponent().is_some_and(|e| e <= -10) {
        0_u32
    } else {
        (w / 24).clamp(4, 16)
    };
    let w_iter = w_work.saturating_add(s + 16);
    let one_i = BigFloat::one(w_iter);
    u = u.to_precision(w_iter);
    for _ in 0..s {
        let u2 = u.mul_prec(&u, w_iter);
        let root = one_i.add_prec(&u2, w_iter).sqrt_prec(w_iter);
        u = u.div_prec(&one_i.add_prec(&root, w_iter), w_iter);
    }
    let u2 = u.mul_prec(&u, w_iter);
    let u_exp = u.exponent().unwrap_or(0);
    let mut power = u.clone();
    let mut sum = u;
    let mut denom = 3_u64;
    let mut neg = true;
    loop {
        power = power.mul_prec(&u2, w_iter);
        let mut term = power.div_prec(&BigFloat::from_u64(denom, w_iter), w_iter);
        if neg {
            term = term.neg_exact();
        }
        if term.is_zero() {
            break;
        }
        sum = sum.add_prec(&term, w_iter);
        if let Some(te) = term.exponent() {
            if te < u_exp - i64::from(w_iter) - 4 {
                break;
            }
        }
        denom += 2;
        neg = !neg;
    }
    let val = sum.mul_pow2(i64::from(s));
    let mag = if recip_mode {
        pi_raw(w_iter).mul_pow2(-1).sub_prec(&val, w)
    } else {
        val.to_precision(w)
    };
    mag.copysign(x)
}

/// Working-precision `atan2(y, x)` for finite nonzero `x, y`, accurate to `w - 14` bits.
pub(crate) fn atan2_finite_nonzero_raw(y: &BigFloat, x: &BigFloat, w: u32) -> BigFloat {
    let w_work = w.saturating_add(32);
    let ax = x.abs();
    let ay = y.abs();
    let mag = if x.is_sign_negative() {
        // Second/third quadrant: `pi - atan(|y| / |x|) = pi/2 + atan(|x| / |y|)`.
        if ay <= ax {
            let a = atan_raw(&ay.div_prec(&ax, w_work), w_work);
            pi_raw(w_work).sub_prec(&a, w)
        } else {
            let a = atan_raw(&ax.div_prec(&ay, w_work), w_work);
            pi_raw(w_work).mul_pow2(-1).add_prec(&a, w)
        }
    } else {
        // First/fourth quadrant: `atan(|y| / |x|)`.
        if ay <= ax {
            atan_raw(&ay.div_prec(&ax, w_work), w)
        } else {
            let a = atan_raw(&ax.div_prec(&ay, w_work), w_work);
            pi_raw(w_work).mul_pow2(-1).sub_prec(&a, w)
        }
    };
    mag.copysign(y)
}

/// Working-precision `asin(x)` for finite `0 < |x| < 1`, accurate to `w - 14` bits.
pub(crate) fn asin_raw(x: &BigFloat, w: u32) -> BigFloat {
    let w_work = w.saturating_add(32);
    let ax = x.abs();
    let one = BigFloat::one(w_work.max(ax.prec));
    let omx = one.sub_prec(&ax, w_work.max(ax.prec));
    let opx = one.add_prec(&ax, w_work);
    let denom = omx.mul_prec(&opx, w_work).sqrt_prec(w_work);
    atan_raw(&ax.div_prec(&denom, w_work), w).copysign(x)
}

/// Working-precision `acos(x)` for finite `|x| < 1`, accurate to `w - 14` bits.
pub(crate) fn acos_raw(x: &BigFloat, w: u32) -> BigFloat {
    let w_work = w.saturating_add(32);
    let one = BigFloat::one(w_work.max(x.prec));
    let omx = one.sub_prec(x, w_work.max(x.prec));
    let opx = one.add_prec(x, w_work.max(x.prec));
    let ratio = omx.div_prec(&opx, w_work).sqrt_prec(w_work);
    atan_raw(&ratio, w).mul_pow2(1)
}

impl BigFloat {
    /// Correctly rounded sine `sin(self)` at `self.precision()`.
    #[must_use]
    pub fn sin(&self) -> Self {
        let p = self.prec;
        match &self.kind {
            Kind::Nan | Kind::Inf { .. } => Self::nan(p),
            Kind::Zero { neg } => Self::signed_zero(*neg, p),
            Kind::Finite { .. } => ziv_real(p, |w| (sincos_raw(self, w).0, 12)),
        }
    }

    /// Correctly rounded cosine `cos(self)` at `self.precision()`.
    #[must_use]
    pub fn cos(&self) -> Self {
        let p = self.prec;
        match &self.kind {
            Kind::Nan | Kind::Inf { .. } => Self::nan(p),
            Kind::Zero { .. } => Self::one(p),
            Kind::Finite { .. } => ziv_real(p, |w| (sincos_raw(self, w).1, 12)),
        }
    }

    /// Correctly rounded tangent `tan(self)` at `self.precision()`.
    #[must_use]
    pub fn tan(&self) -> Self {
        let p = self.prec;
        match &self.kind {
            Kind::Nan | Kind::Inf { .. } => Self::nan(p),
            Kind::Zero { neg } => Self::signed_zero(*neg, p),
            Kind::Finite { .. } => ziv_real(p, |w| (tan_raw(self, w), 14)),
        }
    }

    /// Correctly rounded arcsine `asin(self)` at `self.precision()`.
    #[must_use]
    pub fn asin(&self) -> Self {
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
                    let hp = Self::frac_pi_2(p);
                    if *neg {
                        hp.neg_exact()
                    } else {
                        hp
                    }
                } else {
                    ziv_real(p, |w| (asin_raw(self, w), 16))
                }
            }
        }
    }

    /// Correctly rounded arccosine `acos(self)` at `self.precision()`.
    #[must_use]
    pub fn acos(&self) -> Self {
        let p = self.prec;
        let one = Self::one(p);
        match &self.kind {
            Kind::Nan | Kind::Inf { .. } => Self::nan(p),
            Kind::Zero { .. } => Self::frac_pi_2(p),
            Kind::Finite { neg, .. } => {
                let ax = self.abs();
                if ax > one {
                    Self::nan(p)
                } else if ax == one {
                    if *neg {
                        Self::pi(p)
                    } else {
                        Self::zero(p)
                    }
                } else {
                    ziv_real(p, |w| (acos_raw(self, w), 16))
                }
            }
        }
    }

    /// Correctly rounded arctangent `atan(self)` at `self.precision()`.
    #[must_use]
    pub fn atan(&self) -> Self {
        let p = self.prec;
        match &self.kind {
            Kind::Nan => Self::nan(p),
            Kind::Zero { neg } => Self::signed_zero(*neg, p),
            Kind::Inf { neg } => {
                let hp = Self::frac_pi_2(p);
                if *neg {
                    hp.neg_exact()
                } else {
                    hp
                }
            }
            Kind::Finite { .. } => ziv_real(p, |w| (atan_raw(self, w), 14)),
        }
    }

    /// Correctly rounded four-quadrant arctangent `atan2(self, x)` following
    /// C99 Annex G / IEEE 754 / GNU MPFR signed-zero and infinity rules.
    #[must_use]
    pub fn atan2(&self, x: &Self) -> Self {
        self.atan2_prec(x, self.prec.max(x.prec))
    }

    /// Correctly rounded `atan2(self, x)` at explicit target precision `prec`.
    #[must_use]
    pub fn atan2_prec(&self, x: &Self, prec: u32) -> Self {
        let p = Self::clamp_prec(prec);
        if self.is_nan() || x.is_nan() {
            return Self::nan(p);
        }
        let y_neg = self.is_sign_negative();
        let x_neg = x.is_sign_negative();
        let signed = |v: Self| if y_neg { v.neg_exact() } else { v };
        match (&self.kind, &x.kind) {
            (Kind::Zero { .. }, _) => {
                if x_neg {
                    signed(Self::pi(p))
                } else {
                    Self::signed_zero(y_neg, p)
                }
            }
            (Kind::Inf { .. }, Kind::Inf { .. }) => {
                let quarter = Self::pi(p).mul_pow2(-2);
                if x_neg {
                    signed(ziv_real(p, |w| {
                        (pi_raw(w).mul_prec(&Self::from_u64(3, w), w).mul_pow2(-2), 8)
                    }))
                } else {
                    signed(quarter)
                }
            }
            (_, Kind::Zero { .. }) | (Kind::Inf { .. }, _) => signed(Self::frac_pi_2(p)),
            (_, Kind::Inf { .. }) => {
                if x_neg {
                    signed(Self::pi(p))
                } else {
                    Self::signed_zero(y_neg, p)
                }
            }
            (Kind::Finite { .. }, Kind::Finite { .. }) => {
                ziv_real(p, |w| (atan2_finite_nonzero_raw(self, x, w), 16))
            }
            _ => Self::nan(p),
        }
    }
}
