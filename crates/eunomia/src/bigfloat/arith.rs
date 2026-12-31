//! Correctly rounded arithmetic (`+`, `-`, `*`, `/`, `sqrt`), Ziv rounding
//! certification, and hex/decimal formatting for [`BigFloat`].

use core::cmp::Ordering;
use core::ops::{Add, AddAssign, Div, DivAssign, Mul, MulAssign, Neg, Sub, SubAssign};

use crate::exact::bigint::{add_mag, cmp_mag, mul_mag, shl_mag, sub_mag};

use super::limbs::{bit_len, div_rem_fast, isqrt_rem};
use super::{BigFloat, Kind};

impl BigFloat {
    /// Correctly rounded addition `self + rhs` at target precision `prec`
    /// (round-to-nearest ties-to-even).
    #[must_use]
    pub fn add_prec(&self, rhs: &Self, prec: u32) -> Self {
        let p = Self::clamp_prec(prec);
        match (&self.kind, &rhs.kind) {
            (Kind::Nan, _) | (_, Kind::Nan) => Self::nan(p),
            (Kind::Inf { neg: na }, Kind::Inf { neg: nb }) => {
                if na == nb {
                    Self::signed_infinity(*na, p)
                } else {
                    Self::nan(p)
                }
            }
            (Kind::Inf { neg }, _) | (_, Kind::Inf { neg }) => Self::signed_infinity(*neg, p),
            (Kind::Zero { neg: na }, Kind::Zero { neg: nb }) => {
                // IEEE 754 RN: (-0) + (-0) = -0; all other zero sums give +0.
                Self::signed_zero(*na && *nb, p)
            }
            (Kind::Zero { .. }, _) => rhs.to_precision(p),
            (_, Kind::Zero { .. }) => self.to_precision(p),
            (
                Kind::Finite {
                    neg: na,
                    sig: sa,
                    exp: ea,
                },
                Kind::Finite {
                    neg: nb,
                    sig: sb,
                    exp: eb,
                },
            ) => add_finite((*na, sa, self.prec, *ea), (*nb, sb, rhs.prec, *eb), p),
        }
    }

    /// Correctly rounded subtraction `self - rhs` at target precision `prec`.
    #[must_use]
    pub fn sub_prec(&self, rhs: &Self, prec: u32) -> Self {
        self.add_prec(&rhs.neg_exact(), prec)
    }

    /// Correctly rounded multiplication `self * rhs` at target precision `prec`.
    #[must_use]
    pub fn mul_prec(&self, rhs: &Self, prec: u32) -> Self {
        let p = Self::clamp_prec(prec);
        match (&self.kind, &rhs.kind) {
            (Kind::Nan, _)
            | (_, Kind::Nan)
            | (Kind::Zero { .. }, Kind::Inf { .. })
            | (Kind::Inf { .. }, Kind::Zero { .. }) => Self::nan(p),
            (Kind::Inf { neg: na }, Kind::Inf { neg: nb } | Kind::Finite { neg: nb, .. })
            | (Kind::Finite { neg: na, .. }, Kind::Inf { neg: nb }) => {
                Self::signed_infinity(*na ^ *nb, p)
            }
            (Kind::Zero { neg: na }, Kind::Zero { neg: nb } | Kind::Finite { neg: nb, .. })
            | (Kind::Finite { neg: na, .. }, Kind::Zero { neg: nb }) => {
                Self::signed_zero(*na ^ *nb, p)
            }
            (
                Kind::Finite {
                    neg: na,
                    sig: sa,
                    exp: ea,
                },
                Kind::Finite {
                    neg: nb,
                    sig: sb,
                    exp: eb,
                },
            ) => {
                let prod = mul_mag(sa, sb);
                let exp2 = (*ea - i64::from(self.prec)).saturating_add(*eb - i64::from(rhs.prec));
                Self::round_dyadic(*na ^ *nb, &prod, exp2, p, false)
            }
        }
    }

    /// Correctly rounded division `self / rhs` at target precision `prec`.
    #[must_use]
    pub fn div_prec(&self, rhs: &Self, prec: u32) -> Self {
        let p = Self::clamp_prec(prec);
        match (&self.kind, &rhs.kind) {
            (Kind::Nan, _)
            | (_, Kind::Nan)
            | (Kind::Zero { .. }, Kind::Zero { .. })
            | (Kind::Inf { .. }, Kind::Inf { .. }) => Self::nan(p),
            (Kind::Inf { neg: na }, Kind::Zero { neg: nb } | Kind::Finite { neg: nb, .. })
            | (Kind::Finite { neg: na, .. }, Kind::Zero { neg: nb }) => {
                Self::signed_infinity(*na ^ *nb, p)
            }
            (Kind::Zero { neg: na }, Kind::Finite { neg: nb, .. } | Kind::Inf { neg: nb })
            | (Kind::Finite { neg: na, .. }, Kind::Inf { neg: nb }) => {
                Self::signed_zero(*na ^ *nb, p)
            }
            (
                Kind::Finite {
                    neg: na,
                    sig: sa,
                    exp: ea,
                },
                Kind::Finite {
                    neg: nb,
                    sig: sb,
                    exp: eb,
                },
            ) => {
                let need = i64::from(p) + 2;
                let shift = (need + i64::from(rhs.prec) - i64::from(self.prec)).max(0) as usize;
                let scaled = shl_mag(sa, shift);
                let (q, r) = div_rem_fast(&scaled, sb);
                let exp2 = (*ea - i64::from(self.prec))
                    .saturating_sub(*eb - i64::from(rhs.prec))
                    .saturating_sub(shift as i64);
                Self::round_dyadic(*na ^ *nb, &q, exp2, p, !r.is_empty())
            }
        }
    }

    /// Correctly rounded square root `sqrt(self)` at target precision `prec`.
    #[must_use]
    pub fn sqrt_prec(&self, prec: u32) -> Self {
        let p = Self::clamp_prec(prec);
        match &self.kind {
            Kind::Nan => Self::nan(p),
            Kind::Zero { neg } => Self::signed_zero(*neg, p),
            Kind::Inf { neg } => {
                if *neg {
                    Self::nan(p)
                } else {
                    Self::infinity(p)
                }
            }
            Kind::Finite { neg, sig, exp } => {
                if *neg {
                    return Self::nan(p);
                }
                let exp2 = *exp - i64::from(self.prec);
                let need_bits = 2 * (p as usize + 2);
                let mut shift = need_bits.saturating_sub(self.prec as usize);
                if (exp2 - shift as i64) & 1 != 0 {
                    shift += 1;
                }
                let scaled = shl_mag(sig, shift);
                let k = (exp2 - shift as i64) >> 1;
                let (s, r) = isqrt_rem(&scaled);
                Self::round_dyadic(false, &s, k, p, !r.is_empty())
            }
        }
    }

    /// Correctly rounded square root at `self.precision()`.
    #[must_use]
    pub fn sqrt(&self) -> Self {
        self.sqrt_prec(self.prec)
    }

    /// Exact sum or difference of two products `a * b + c * d` (or `a * b - c * d`
    /// when `sub == true`), rounded once to `prec` without intermediate overflow
    /// or underflow when all operands are finite.
    pub(crate) fn sum_of_two_products(
        a: &Self,
        b: &Self,
        c: &Self,
        d: &Self,
        sub: bool,
        prec: u32,
    ) -> Self {
        let p = Self::clamp_prec(prec);
        if a.is_finite() && b.is_finite() && c.is_finite() && d.is_finite() {
            return sum_two_finite_products(a, b, c, d, sub, p, false).0;
        }
        let p1_prec = a.prec.saturating_add(b.prec);
        let p2_prec = c.prec.saturating_add(d.prec);
        let ab = a.mul_prec(b, p1_prec);
        let cd = c.mul_prec(d, p2_prec);
        if sub {
            ab.sub_prec(&cd, p)
        } else {
            ab.add_prec(&cd, p)
        }
    }

    /// Exact sum or difference of two finite products `(a * b ± c * d)` returned
    /// as `(mantissa, shift)` representing `mantissa * 2^shift` with no
    /// intermediate `EMIN`/`EMAX` clipping.
    pub(crate) fn sum_of_two_products_scaled(
        a: &Self,
        b: &Self,
        c: &Self,
        d: &Self,
        sub: bool,
        prec: u32,
    ) -> (Self, i64) {
        let p = Self::clamp_prec(prec);
        sum_two_finite_products(a, b, c, d, sub, p, true)
    }

    /// Certified monotonic Ziv rounding check.
    ///
    /// Given a working-precision approximation `self` with proven error bound
    /// `|self - true_val| <= 2^(self.exp - self.prec + err_bits)`, returns
    /// `Some(rounded)` iff every real value in `[self - err, self + err]` rounds
    /// to the exact same `target_prec`-bit [`BigFloat`].
    pub(crate) fn can_round(&self, err_bits: u32, target_prec: u32) -> Option<Self> {
        let Kind::Finite { neg, sig, exp } = &self.kind else {
            return None;
        };
        if u64::from(err_bits) + 2 >= u64::from(self.prec) {
            return None;
        }
        let delta = shl_mag(&[1], err_bits as usize);
        if cmp_mag(sig, &delta) != Ordering::Greater {
            return None;
        }
        let exp2 = *exp - i64::from(self.prec);
        let lo_mag = sub_mag(sig, &delta);
        let hi_mag = add_mag(sig, &delta);
        let lo = Self::round_dyadic(*neg, &lo_mag, exp2, target_prec, false);
        let hi = Self::round_dyadic(*neg, &hi_mag, exp2, target_prec, false);
        lo.same_bits(&hi).then_some(lo)
    }
}

/// Exact product `(neg, mag, bits, exp)` for two finite `BigFloat`s (`None` mag = zero).
fn finite_prod_parts(
    a: &BigFloat,
    b: &BigFloat,
) -> (bool, Option<(alloc::vec::Vec<u32>, u32, i64)>) {
    match (&a.kind, &b.kind) {
        (
            Kind::Finite {
                neg: na,
                sig: sa,
                exp: ea,
            },
            Kind::Finite {
                neg: nb,
                sig: sb,
                exp: eb,
            },
        ) => {
            let prod = mul_mag(sa, sb);
            let bits = bit_len(&prod) as u32;
            let exp = (*ea - i64::from(a.prec)) + (*eb - i64::from(b.prec)) + i64::from(bits);
            (*na ^ *nb, Some((prod, bits, exp)))
        }
        _ => (a.is_sign_negative() ^ b.is_sign_negative(), None),
    }
}

fn sum_two_finite_products(
    a: &BigFloat,
    b: &BigFloat,
    c: &BigFloat,
    d: &BigFloat,
    sub: bool,
    prec: u32,
    scaled: bool,
) -> (BigFloat, i64) {
    let (n1, p1) = finite_prod_parts(a, b);
    let (n2_raw, p2) = finite_prod_parts(c, d);
    let n2 = n2_raw ^ sub;
    match (p1, p2) {
        (None, None) => (BigFloat::signed_zero(n1 && n2, prec), 0),
        (Some((m, bits, exp)), None) => {
            let shift = if scaled { exp } else { 0 };
            let val = BigFloat::round_dyadic(n1, &m, exp - shift - i64::from(bits), prec, false);
            (val, shift)
        }
        (None, Some((m, bits, exp))) => {
            let shift = if scaled { exp } else { 0 };
            let val = BigFloat::round_dyadic(n2, &m, exp - shift - i64::from(bits), prec, false);
            (val, shift)
        }
        (Some((m1, b1, e1)), Some((m2, b2, e2))) => {
            let shift = if scaled { e1.max(e2) } else { 0 };
            let val = add_finite((n1, &m1, b1, e1 - shift), (n2, &m2, b2, e2 - shift), prec);
            if val.is_zero() {
                (val, 0)
            } else {
                (val, shift)
            }
        }
    }
}

/// Correctly rounded addition of two finite nonzero `BigFloat` operands.
fn add_finite(a: (bool, &[u32], u32, i64), b: (bool, &[u32], u32, i64), prec: u32) -> BigFloat {
    let (na, sa, pa, ea) = a;
    let (nb, sb, pb, eb) = b;
    // Order so `|first| >= |second|`.
    let (na, sa, pa, ea, nb, sb, pb, eb) = match BigFloat::cmp_finite_mag(sa, pa, ea, sb, pb, eb) {
        Ordering::Less => (nb, sb, pb, eb, na, sa, pa, ea),
        Ordering::Equal if na != nb => return BigFloat::zero(prec),
        _ => (na, sa, pa, ea, nb, sb, pb, eb),
    };
    let gap = ea.saturating_sub(eb);
    let k = pa.max(prec).saturating_add(4);
    if gap > i64::from(k) {
        // `|b|` lies strictly below `2^(ea - k)`, so it acts purely as a sticky tail.
        let shift_a = (k - pa) as usize;
        let a_scaled = shl_mag(sa, shift_a);
        let exp2 = ea.saturating_sub(i64::from(k));
        let mag = if na == nb {
            a_scaled
        } else {
            sub_mag(&a_scaled, &[1])
        };
        return BigFloat::round_dyadic(na, &mag, exp2, prec, true);
    }
    let ea2 = ea - i64::from(pa);
    let eb2 = eb - i64::from(pb);
    let base = ea2.min(eb2);
    let a_shifted = shl_mag(sa, (ea2 - base) as usize);
    let b_shifted = shl_mag(sb, (eb2 - base) as usize);
    let mag = if na == nb {
        add_mag(&a_shifted, &b_shifted)
    } else {
        sub_mag(&a_shifted, &b_shifted)
    };
    if bit_len(&mag) == 0 {
        BigFloat::zero(prec)
    } else {
        BigFloat::round_dyadic(na, &mag, base, prec, false)
    }
}

impl Neg for BigFloat {
    type Output = Self;
    fn neg(self) -> Self {
        self.neg_exact()
    }
}
impl Neg for &BigFloat {
    type Output = BigFloat;
    fn neg(self) -> BigFloat {
        self.neg_exact()
    }
}

macro_rules! impl_bf_binop {
    ($tr:ident, $method:ident, $assign_tr:ident, $assign_method:ident, $fn_prec:ident) => {
        impl $tr for &BigFloat {
            type Output = BigFloat;
            fn $method(self, rhs: Self) -> BigFloat {
                self.$fn_prec(rhs, self.prec.max(rhs.prec))
            }
        }
        impl $tr for BigFloat {
            type Output = Self;
            fn $method(self, rhs: Self) -> Self {
                self.$fn_prec(&rhs, self.prec.max(rhs.prec))
            }
        }
        impl $tr<&BigFloat> for BigFloat {
            type Output = Self;
            fn $method(self, rhs: &Self) -> Self {
                self.$fn_prec(rhs, self.prec.max(rhs.prec))
            }
        }
        impl $tr<BigFloat> for &BigFloat {
            type Output = BigFloat;
            fn $method(self, rhs: BigFloat) -> BigFloat {
                self.$fn_prec(&rhs, self.prec.max(rhs.prec))
            }
        }
        impl $assign_tr for BigFloat {
            fn $assign_method(&mut self, rhs: Self) {
                *self = self.$fn_prec(&rhs, self.prec.max(rhs.prec));
            }
        }
        impl $assign_tr<&BigFloat> for BigFloat {
            fn $assign_method(&mut self, rhs: &Self) {
                *self = self.$fn_prec(rhs, self.prec.max(rhs.prec));
            }
        }
    };
}

impl_bf_binop!(Add, add, AddAssign, add_assign, add_prec);
impl_bf_binop!(Sub, sub, SubAssign, sub_assign, sub_prec);
impl_bf_binop!(Mul, mul, MulAssign, mul_assign, mul_prec);
impl_bf_binop!(Div, div, DivAssign, div_assign, div_prec);
