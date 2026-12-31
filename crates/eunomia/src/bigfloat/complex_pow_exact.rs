//! Exact integer-power and C99 Annex G / GNU MPC special-value helpers for
//! [`Complex<BigFloat>::pow`] and [`Complex<BigFloat>::powi`].

use crate::exact::BigInt;
use crate::types::Complex;

use super::complex_ops::{div_complex, mul_complex, ziv_component};
use super::consts::pi_raw;
use super::exp_ln::{exp_raw, round_to_bigint};
use super::limbs::{bit_len, div_rem_fast};
use super::{BigFloat, Kind};
use crate::exact::bigint::shl_mag;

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

/// Exact Gaussian-integer binary exponentiation `(a + bi)^n` in `BigInt`.
fn gaussian_pow_bigint(a: BigInt, b: BigInt, mut n: u64) -> (BigInt, BigInt) {
    let mut br = a;
    let mut bi = b;
    let mut ar = BigInt::one();
    let mut ai = BigInt::zero();
    while n > 0 {
        if n & 1 != 0 {
            let nr = &ar * &br - &ai * &bi;
            let ni = &ar * &bi + &ai * &br;
            ar = nr;
            ai = ni;
        }
        n >>= 1;
        if n > 0 {
            let nr = &br * &br - &bi * &bi;
            let ni = (&br * &bi) << 1;
            br = nr;
            bi = ni;
        }
    }
    (ar, ai)
}

/// Exact single-rounded `z^n` via Gaussian `BigInt` arithmetic for finite nonzero `z`
/// with modest component exponent gap (`|ex - ey| <= 2048`) and `1 <= |n| <= 64`.
fn pow_int_bigint_fallback(z: &Complex<BigFloat>, n: i64, p: u32) -> Complex<BigFloat> {
    let to_dyadic = |x: &BigFloat| -> (BigInt, i64) {
        match &x.kind {
            Kind::Finite { neg, sig, exp } => (
                BigInt::from_parts(*neg, sig.clone()),
                *exp - i64::from(x.prec),
            ),
            _ => (BigInt::zero(), 0),
        }
    };
    let (ir, er) = to_dyadic(&z.re);
    let (ii, ei) = to_dyadic(&z.im);
    let base = er.min(ei);
    let xr = ir << (er - base) as usize;
    let xi = ii << (ei - base) as usize;
    let abs_n = n.unsigned_abs();
    let (pr, pi) = gaussian_pow_bigint(xr, xi, abs_n);
    let total_e = base.saturating_mul(abs_n as i64);

    if n > 0 {
        let re = if pr.is_zero() {
            BigFloat::zero(p)
        } else {
            BigFloat::round_dyadic(pr.is_negative(), pr.mag_limbs(), total_e, p, false)
        };
        let im = if pi.is_zero() {
            BigFloat::zero(p)
        } else {
            BigFloat::round_dyadic(pi.is_negative(), pi.mag_limbs(), total_e, p, false)
        };
        return Complex::new(re, im);
    }

    // Negative integer power: `1 / (pr + pi*i) * 2^(-total_e) = (pr - pi*i) / (pr^2 + pi^2) * 2^(-total_e)`.
    let den = &pr * &pr + &pi * &pi;
    let den_m = den.mag_limbs();
    let db = bit_len(den_m) as i64;
    let div_round = |num: &BigInt, neg: bool| -> BigFloat {
        if num.is_zero() {
            return BigFloat::zero(p);
        }
        let nm = num.mag_limbs();
        let nb = bit_len(nm) as i64;
        let shift = (i64::from(p) + 4 + db - nb).max(0) as usize;
        let scaled = shl_mag(nm, shift);
        let (q, r) = div_rem_fast(&scaled, den_m);
        BigFloat::round_dyadic(neg, &q, -total_e - shift as i64, p, !r.is_empty())
    };
    Complex::new(
        div_round(&pr, pr.is_negative()),
        div_round(&pi, !pi.is_negative()),
    )
}

/// Correctly rounded integer power `z^n` for finite nonzero `z` (`z.re != 0`, `z.im != 0`,
/// `|z.re| != |z.im|`) and `1 <= |n| <= 64`, guaranteed to terminate on exact midpoints,
/// overflows, and underflows. Returns `None` if `|ex - ey| > 2048` (caller uses `exp(w*ln(z))`).
pub(crate) fn pow_int_scaled(z: &Complex<BigFloat>, n: i64, p: u32) -> Option<Complex<BigFloat>> {
    let ex = z.re.exponent()?;
    let ey = z.im.exponent()?;
    if (ex - ey).abs() > 2048 {
        return None;
    }
    let e_max = ex.max(ey);
    let zs = Complex::new(z.re.mul_pow2(-e_max), z.im.mul_pow2(-e_max));
    let abs_n = n.unsigned_abs();
    let shift = n.saturating_mul(e_max);

    let mut extra = 32_u32;
    let mut re_done: Option<BigFloat> = None;
    let mut im_done: Option<BigFloat> = None;
    loop {
        let w = p.saturating_add(extra);
        let mut res = pow_uint_raw(&zs, abs_n, w);
        if n < 0 {
            res = div_complex(&Complex::<BigFloat>::one_with_precision(w), &res);
        }
        let err = 16_u32.saturating_add(abs_n as u32);
        let try_finish = |comp: &BigFloat, done: &mut Option<BigFloat>| {
            if done.is_some() {
                return;
            }
            if let Some(ce) = comp.exponent() {
                let fe = ce.saturating_add(shift);
                if fe > BigFloat::EMAX + 2 {
                    *done = Some(BigFloat::signed_infinity(comp.is_sign_negative(), p));
                } else if fe < BigFloat::EMIN - 2 {
                    *done = Some(BigFloat::signed_zero(comp.is_sign_negative(), p));
                } else if (BigFloat::EMIN..=BigFloat::EMAX).contains(&fe) {
                    if let Some(val) = comp.mul_pow2(shift).can_round(err, p) {
                        *done = Some(val);
                    }
                }
            }
        };
        try_finish(&res.re, &mut re_done);
        try_finish(&res.im, &mut im_done);
        if let (Some(re), Some(im)) = (&re_done, &im_done) {
            return Some(Complex::new(re.clone(), im.clone()));
        }
        if extra > p.saturating_mul(2).saturating_add(64) {
            return Some(pow_int_bigint_fallback(z, n, p));
        }
        extra = extra.saturating_mul(2);
    }
}

/// Exact imaginary signed-zero sign of `z^(±0 ± 0i)` matching GNU MPC 1.4.1.
pub(crate) fn pow_zero_exp_im_sign(z: &Complex<BigFloat>, w: &Complex<BigFloat>) -> bool {
    let w_re_neg = w.re.is_sign_negative();
    let w_im_neg = w.im.is_sign_negative();
    if z.is_nan() {
        return w_re_neg;
    }
    if z.re.is_zero() && z.im.is_zero() {
        return false;
    }
    if z.re.is_infinite() || z.im.is_infinite() {
        return w_im_neg;
    }
    let p_chk = z.precision().saturating_mul(2).saturating_add(4);
    let one = BigFloat::one(p_chk);
    let n2 = BigFloat::sum_of_two_products(&z.re, &z.re, &z.im, &z.im, false, p_chk);
    if n2 > one {
        w_im_neg
    } else if n2 < one {
        !w_im_neg
    } else {
        w_re_neg ^ z.im.is_sign_negative()
    }
}

/// Check if `x` is a small exact integer with `1 <= |x| <= 64`, returning `Some(n)`.
pub(crate) fn small_nonzero_int(x: &BigFloat) -> Option<i64> {
    if !x.is_finite() || x.is_zero() || !x.is_integer() {
        return None;
    }
    let e = x.exponent()?;
    if e > 7 {
        return None;
    }
    let v = x.to_f64() as i64;
    (v != 0 && v.abs() <= 64).then_some(v)
}

/// Handle `z^(±Inf + NaN*i)` when `|z| != 1` on the real axis or at infinity (matching GNU MPC).
pub(crate) fn pow_inf_re_nan_im(
    z: &Complex<BigFloat>,
    w_re_neg: bool,
    p: u32,
) -> Option<Complex<BigFloat>> {
    if z.is_nan() {
        return None;
    }
    let gt_one = if z.re.is_infinite() || z.im.is_infinite() {
        Some(true)
    } else if z.im.is_zero() {
        let ax = z.re.abs();
        let one = BigFloat::one(z.re.prec);
        if ax > one {
            Some(true)
        } else if ax < one {
            Some(false)
        } else {
            None
        }
    } else {
        None
    }?;
    let overflows = gt_one ^ w_re_neg;
    Some(if overflows {
        Complex::new(BigFloat::infinity(p), BigFloat::nan(p))
    } else {
        Complex::new(BigFloat::zero(p), BigFloat::zero(p))
    })
}

/// Unit-circle axis inputs `(±1, 0)` or `(0, ±1)` with complex exponent `w`: `ln|z| == 0`.
pub(crate) fn pow_unit_axis_complex(
    z: &Complex<BigFloat>,
    w: &Complex<BigFloat>,
    p: u32,
) -> Option<Complex<BigFloat>> {
    let on_unit_axis = (z.im.is_zero() && z.re.abs() == BigFloat::one(z.re.prec))
        || (z.re.is_zero() && z.im.abs() == BigFloat::one(z.im.prec));
    if !on_unit_axis || w.im.is_zero() {
        return None;
    }
    let q: i32 = if z.im.is_zero() {
        if z.re.is_sign_negative() {
            if z.im.is_sign_negative() {
                -2
            } else {
                2
            }
        } else {
            0
        }
    } else if z.im.is_sign_negative() {
        -1
    } else {
        1
    };
    let turns =
        w.re.mul_prec(&BigFloat::from_i64(i64::from(q), 8), w.re.prec + 4);
    if !turns.is_integer() {
        return None;
    }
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
    let zero_sign = match q.cmp(&0) {
        core::cmp::Ordering::Equal => w.re.is_sign_negative() ^ z.im.is_sign_negative(),
        core::cmp::Ordering::Less => quad == 0 || quad == 2,
        core::cmp::Ordering::Greater => false,
    };
    let z0 = BigFloat::signed_zero(zero_sign, p);
    Some(match quad {
        0 => Complex::new(mag, z0),
        1 => Complex::new(z0, mag),
        2 => Complex::new(mag.neg_exact(), z0),
        _ => Complex::new(z0, mag.neg_exact()),
    })
}
