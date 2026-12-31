//! Core [`Complex<BigFloat>`] operations: shared runtime precision, correctly
//! rounded complex multiplication and division, `abs`/`norm`, `norm_sqr`, `arg`,
//! `conj`, `proj`, and principal `sqrt` with C99 Annex G signed-zero and
//! branch-cut semantics.

use crate::exact::bigint::shl_mag;
use crate::exact::BigInt;
use crate::types::Complex;

use super::limbs::bit_len;
use super::{BigFloat, Kind};

/// Run a Ziv refinement loop for a single complex component that is known to be
/// nonzero and finite (unless overflowing/underflowing).
pub(crate) fn ziv_component(prec: u32, mut eval: impl FnMut(u32) -> (BigFloat, u32)) -> BigFloat {
    let p = BigFloat::clamp_prec(prec);
    let mut extra = 24_u32;
    loop {
        let w = p.saturating_add(extra);
        let (approx, err_bits) = eval(w);
        if !approx.is_finite() || approx.is_zero() {
            return approx.to_precision(p);
        }
        if let Some(rounded) = approx.can_round(err_bits, p) {
            return rounded;
        }
        extra = extra.saturating_mul(2);
    }
}

/// Run a Ziv refinement loop for a complex pair `(re, im)` where each component
/// may be computed simultaneously or individually.
pub(crate) fn ziv_complex_pair(
    prec: u32,
    mut eval: impl FnMut(u32) -> (BigFloat, BigFloat, u32, u32),
) -> Complex<BigFloat> {
    let p = BigFloat::clamp_prec(prec);
    let mut extra = 24_u32;
    let mut re_done: Option<BigFloat> = None;
    let mut im_done: Option<BigFloat> = None;
    loop {
        let w = p.saturating_add(extra);
        let (re_approx, im_approx, err_re, err_im) = eval(w);
        if re_done.is_none() {
            if !re_approx.is_finite() || re_approx.is_zero() {
                re_done = Some(re_approx.to_precision(p));
            } else if let Some(r) = re_approx.can_round(err_re, p) {
                re_done = Some(r);
            }
        }
        if im_done.is_none() {
            if !im_approx.is_finite() || im_approx.is_zero() {
                im_done = Some(im_approx.to_precision(p));
            } else if let Some(i) = im_approx.can_round(err_im, p) {
                im_done = Some(i);
            }
        }
        if let (Some(re), Some(im)) = (&re_done, &im_done) {
            return Complex::new(re.clone(), im.clone());
        }
        extra = extra.saturating_mul(2);
    }
}

/// Exact single-rounded complex multiplication dispatched from `Complex<BigFloat> * Complex<BigFloat>`.
pub(crate) fn mul_complex(a: &Complex<BigFloat>, b: &Complex<BigFloat>) -> Complex<BigFloat> {
    let p = a.precision().max(b.precision());
    if a.is_finite() && b.is_finite() {
        let re = BigFloat::sum_of_two_products(&a.re, &b.re, &a.im, &b.im, true, p);
        let im = BigFloat::sum_of_two_products(&a.re, &b.im, &a.im, &b.re, false, p);
        return Complex::new(re, im);
    }
    // Non-finite C99 Annex G / MPC rules: compute `(ac - bd, ad + bc)` with
    // exact product signs, recovering infinities per Annex G.5.1 when one
    // operand is infinite and the other is nonzero finite.
    let re =
        a.re.mul_prec(&b.re, p)
            .sub_prec(&a.im.mul_prec(&b.im, p), p);
    let im =
        a.re.mul_prec(&b.im, p)
            .add_prec(&a.im.mul_prec(&b.re, p), p);
    if !re.is_nan() || !im.is_nan() {
        return Complex::new(re, im);
    }
    let a_inf = a.re.is_infinite() || a.im.is_infinite();
    let b_inf = b.re.is_infinite() || b.im.is_infinite();
    let mut recalc = false;
    let mut ac = a.re.clone();
    let mut bd = a.im.clone();
    let mut cc = b.re.clone();
    let mut dd = b.im.clone();
    if a_inf {
        ac = if ac.is_infinite() {
            BigFloat::one(p).copysign(&ac)
        } else {
            BigFloat::signed_zero(ac.is_sign_negative(), p)
        };
        bd = if bd.is_infinite() {
            BigFloat::one(p).copysign(&bd)
        } else {
            BigFloat::signed_zero(bd.is_sign_negative(), p)
        };
        if cc.is_nan() {
            cc = BigFloat::zero(p);
        }
        if dd.is_nan() {
            dd = BigFloat::zero(p);
        }
        recalc = true;
    }
    if b_inf {
        cc = if cc.is_infinite() {
            BigFloat::one(p).copysign(&cc)
        } else {
            BigFloat::signed_zero(cc.is_sign_negative(), p)
        };
        dd = if dd.is_infinite() {
            BigFloat::one(p).copysign(&dd)
        } else {
            BigFloat::signed_zero(dd.is_sign_negative(), p)
        };
        if ac.is_nan() {
            ac = BigFloat::zero(p);
        }
        if bd.is_nan() {
            bd = BigFloat::zero(p);
        }
        recalc = true;
    }
    if !recalc {
        return Complex::new(re, im);
    }
    let inf = BigFloat::infinity(p);
    let r_part = ac.mul_prec(&cc, p).sub_prec(&bd.mul_prec(&dd, p), p);
    let i_part = ac.mul_prec(&dd, p).add_prec(&bd.mul_prec(&cc, p), p);
    Complex::new(inf.mul_prec(&r_part, p), inf.mul_prec(&i_part, p))
}

/// Exact single-rounded complex division dispatched from `Complex<BigFloat> / Complex<BigFloat>`.
pub(crate) fn div_complex(a: &Complex<BigFloat>, b: &Complex<BigFloat>) -> Complex<BigFloat> {
    let p = a.precision().max(b.precision());
    if a.is_nan() || b.is_nan() {
        return Complex::new(BigFloat::nan(p), BigFloat::nan(p));
    }
    let b_inf = b.re.is_infinite() || b.im.is_infinite();
    let a_inf = a.re.is_infinite() || a.im.is_infinite();
    if b.re.is_zero() && b.im.is_zero() {
        if a.re.is_zero() && a.im.is_zero() {
            return Complex::new(BigFloat::nan(p), BigFloat::nan(p));
        }
        return Complex::new(a.re.div_prec(&b.re, p), a.im.div_prec(&b.re, p));
    }
    if b_inf {
        if a_inf {
            return Complex::new(BigFloat::nan(p), BigFloat::nan(p));
        }
        let c = if b.re.is_infinite() {
            BigFloat::one(p).copysign(&b.re)
        } else {
            BigFloat::signed_zero(b.re.is_sign_negative(), p)
        };
        let d = if b.im.is_infinite() {
            BigFloat::one(p).copysign(&b.im)
        } else {
            BigFloat::signed_zero(b.im.is_sign_negative(), p)
        };
        let z = BigFloat::zero(p);
        let re = z.mul_prec(&a.re.mul_prec(&c, p).add_prec(&a.im.mul_prec(&d, p), p), p);
        let im = z.mul_prec(&a.im.mul_prec(&c, p).sub_prec(&a.re.mul_prec(&d, p), p), p);
        return Complex::new(re, im);
    }
    if a_inf {
        let re =
            a.re.mul_prec(&b.re, p)
                .add_prec(&a.im.mul_prec(&b.im, p), p);
        let im =
            a.im.mul_prec(&b.re, p)
                .sub_prec(&a.re.mul_prec(&b.im, p), p);
        return Complex::new(re, im);
    }
    // Purely real or purely imaginary finite nonzero divisor: two scalar divisions,
    // preserving exact cross-product signed zeros when a numerator component is zero.
    if b.im.is_zero() {
        let re = if a.re.is_zero() {
            BigFloat::sum_of_two_products(&a.re, &b.re, &a.im, &b.im, false, p)
        } else {
            a.re.div_prec(&b.re, p)
        };
        let im = if a.im.is_zero() {
            BigFloat::sum_of_two_products(&a.im, &b.re, &a.re, &b.im, true, p)
        } else {
            a.im.div_prec(&b.re, p)
        };
        return Complex::new(re, im);
    }
    if b.re.is_zero() {
        let re = if a.im.is_zero() {
            BigFloat::sum_of_two_products(&a.re, &b.re, &a.im, &b.im, false, p)
        } else {
            a.im.div_prec(&b.im, p)
        };
        let im = if a.re.is_zero() {
            BigFloat::sum_of_two_products(&a.im, &b.re, &a.re, &b.im, true, p)
        } else {
            a.re.div_prec(&b.im, p).neg_exact()
        };
        return Complex::new(re, im);
    }
    // General finite nonzero divisor: rescale to avoid overflow/underflow.
    let ea =
        a.re.exponent()
            .unwrap_or(i64::MIN)
            .max(a.im.exponent().unwrap_or(i64::MIN));
    let eb =
        b.re.exponent()
            .unwrap_or(i64::MIN)
            .max(b.im.exponent().unwrap_or(i64::MIN));
    if ea == i64::MIN {
        // `a == 0 + 0i`
        let nr = BigFloat::sum_of_two_products(&a.re, &b.re, &a.im, &b.im, false, p);
        let ni = BigFloat::sum_of_two_products(&a.im, &b.re, &a.re, &b.im, true, p);
        return Complex::new(nr, ni);
    }
    let scale = ea.saturating_sub(eb);
    let ar = a.re.mul_pow2(-ea);
    let ai = a.im.mul_pow2(-ea);
    let br = b.re.mul_pow2(-eb);
    let bi = b.im.mul_pow2(-eb);

    let re = div_component_exact(&ar, &br, &ai, &bi, false, scale, p);
    let im = div_component_exact(&ai, &br, &ar, &bi, true, scale, p);
    Complex::new(re, im)
}

/// Correctly rounded `(u*v ± s*t) / (br^2 + bi^2) * 2^scale` where operands are
/// normalized to `<= 1` and `(br, bi)` are finite nonzero.
fn div_component_exact(
    u: &BigFloat,
    v: &BigFloat,
    s: &BigFloat,
    t: &BigFloat,
    sub: bool,
    scale: i64,
    p: u32,
) -> BigFloat {
    // Check exact zero numerator first (guaranteed termination on exact zeros).
    let check_prec = u
        .prec
        .saturating_add(v.prec)
        .max(s.prec.saturating_add(t.prec))
        .saturating_add(4);
    let num_exact = BigFloat::sum_of_two_products(u, v, s, t, sub, check_prec);
    if num_exact.is_zero() {
        return num_exact.to_precision(p);
    }
    let br = v;
    let bi = t;
    let mut extra = 24_u32;
    loop {
        let w = p.saturating_add(extra);
        let num = BigFloat::sum_of_two_products(u, v, s, t, sub, w.saturating_add(16));
        let den = BigFloat::sum_of_two_products(br, br, bi, bi, false, w.saturating_add(16));
        let q = num.div_prec(&den, w).mul_pow2(scale);
        if !q.is_finite() {
            return q.to_precision(p);
        }
        if let Some(rounded) = q.can_round(8, p) {
            return rounded;
        }
        if extra > p.saturating_mul(2).saturating_add(128) {
            // Exact rational fallback for an exact rational midpoint.
            return div_component_rational(u, v, s, t, sub, br, bi, scale, p);
        }
        extra = extra.saturating_mul(2);
    }
}

/// Exact integer-ratio fallback when `(u*v ± s*t)/(br^2 + bi^2)` lands on an
/// exact rounding midpoint.
#[allow(clippy::too_many_arguments)]
fn div_component_rational(
    u: &BigFloat,
    v: &BigFloat,
    s: &BigFloat,
    t: &BigFloat,
    sub: bool,
    br: &BigFloat,
    bi: &BigFloat,
    scale: i64,
    p: u32,
) -> BigFloat {
    let to_dyadic = |x: &BigFloat| -> (BigInt, i64) {
        match &x.kind {
            Kind::Finite { neg, sig, exp } => (
                BigInt::from_parts(*neg, sig.clone()),
                *exp - i64::from(x.prec),
            ),
            _ => (BigInt::zero(), 0),
        }
    };
    let (iu, eu) = to_dyadic(u);
    let (iv, ev) = to_dyadic(v);
    let (is, es) = to_dyadic(s);
    let (it, et) = to_dyadic(t);
    let (ibr, ebr) = to_dyadic(br);
    let (ibi, ebi) = to_dyadic(bi);

    let p1 = &iu * &iv;
    let e1 = eu + ev;
    let p2 = &is * &it;
    let e2 = es + et;
    let num_e = e1.min(e2);
    let p1s = p1 << (e1 - num_e) as usize;
    let p2s = p2 << (e2 - num_e) as usize;
    let num_i = if sub { p1s - p2s } else { p1s + p2s };

    let d1 = &ibr * &ibr;
    let ed1 = 2 * ebr;
    let d2 = &ibi * &ibi;
    let ed2 = 2 * ebi;
    let den_e = ed1.min(ed2);
    let den_i = (d1 << (ed1 - den_e) as usize) + (d2 << (ed2 - den_e) as usize);

    let neg = num_i.is_negative();
    let num_m = num_i.mag_limbs();
    let den_m = den_i.mag_limbs();
    let nb = bit_len(num_m) as i64;
    let db = bit_len(den_m) as i64;
    let shift = (i64::from(p) + 2 + db - nb).max(0) as usize;
    let scaled = shl_mag(num_m, shift);
    let (q, r) = super::limbs::div_rem_fast(&scaled, den_m);
    let exp2 = num_e - den_e + scale - shift as i64;
    BigFloat::round_dyadic(neg, &q, exp2, p, !r.is_empty())
}
