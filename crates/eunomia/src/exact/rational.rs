//! Canonical arbitrary-precision rational number ([`Rational`]).

use core::cmp::Ordering;
use core::fmt;
use core::ops::{Add, AddAssign, Div, DivAssign, Mul, MulAssign, Neg, Sub, SubAssign};

use super::bigint::{div_rem_mag, shl_mag, BigInt};
use crate::traits::{Field, OrderedField};

/// An exact, canonically reduced arbitrary-precision rational number
/// `num / den`.
///
/// Representation invariant:
/// - `den > 0`.
/// - `gcd(|num|, den) == 1`.
/// - Zero is uniquely `0 / 1`.
///
/// Because every rational has one unique representation, derived `Eq`,
/// `PartialEq`, and `Hash` are exact mathematical equality.
#[derive(Clone, Eq, Hash, PartialEq)]
pub struct Rational {
    num: BigInt,
    den: BigInt,
}

impl Default for Rational {
    fn default() -> Self {
        Self::zero()
    }
}

impl Rational {
    /// Additive identity `0`.
    #[inline]
    #[must_use]
    pub fn zero() -> Self {
        Self {
            num: BigInt::zero(),
            den: BigInt::one(),
        }
    }

    /// Multiplicative identity `1`.
    #[inline]
    #[must_use]
    pub fn one() -> Self {
        Self {
            num: BigInt::one(),
            den: BigInt::one(),
        }
    }

    /// Embed an exact [`BigInt`] as `value / 1`.
    #[inline]
    #[must_use]
    pub fn from_integer(value: BigInt) -> Self {
        Self {
            num: value,
            den: BigInt::one(),
        }
    }

    /// Construct the reduced rational `num / den`.
    ///
    /// # Panics
    ///
    /// Panics if `den` is zero.
    #[must_use]
    pub fn new(num: BigInt, den: BigInt) -> Self {
        Self::try_new(num, den).expect("Rational denominator must be nonzero")
    }

    /// Construct the reduced rational `num / den`, returning `None` if
    /// `den == 0`.
    #[must_use]
    pub fn try_new(mut num: BigInt, mut den: BigInt) -> Option<Self> {
        if den.is_zero() {
            return None;
        }
        if num.is_zero() {
            return Some(Self::zero());
        }
        if den.is_negative() {
            num = -num;
            den = -den;
        }
        let g = num.gcd(&den);
        if g != BigInt::one() {
            num = &num / &g;
            den = &den / &g;
        }
        Some(Self { num, den })
    }

    /// Construct `numerator / denominator`, returning `None` if
    /// `denominator == 0`.
    #[must_use]
    pub fn from_ratio(numerator: i64, denominator: i64) -> Option<Self> {
        Self::try_new(BigInt::from(numerator), BigInt::from(denominator))
    }

    /// Exact numerator (carries the sign).
    #[inline]
    #[must_use]
    pub fn numer(&self) -> &BigInt {
        &self.num
    }

    /// Exact positive denominator.
    #[inline]
    #[must_use]
    pub fn denom(&self) -> &BigInt {
        &self.den
    }

    /// Returns `true` if `self == 0`.
    #[inline]
    #[must_use]
    pub fn is_zero(&self) -> bool {
        self.num.is_zero()
    }

    /// Returns `true` if `self` is an exact integer (`den == 1`).
    #[inline]
    #[must_use]
    pub fn is_integer(&self) -> bool {
        self.den == BigInt::one()
    }

    /// Absolute value `|self|`.
    #[inline]
    #[must_use]
    pub fn abs(&self) -> Self {
        Self {
            num: self.num.abs(),
            den: self.den.clone(),
        }
    }

    /// Multiplicative inverse `1 / self`.
    ///
    /// # Panics
    ///
    /// Panics if `self` is zero.
    #[must_use]
    pub fn recip(&self) -> Self {
        self.try_recip()
            .expect("cannot take reciprocal of zero Rational")
    }

    /// Checked multiplicative inverse, returning `None` if `self == 0`.
    #[must_use]
    pub fn try_recip(&self) -> Option<Self> {
        if self.is_zero() {
            None
        } else if self.num.is_negative() {
            Some(Self {
                num: -(&self.den),
                den: self.num.abs(),
            })
        } else {
            Some(Self {
                num: self.den.clone(),
                den: self.num.clone(),
            })
        }
    }

    /// Exact conversion from a finite `f64` (returns `None` for `NaN`/`±inf`).
    #[must_use]
    pub fn from_f64_exact(x: f64) -> Option<Self> {
        if !x.is_finite() {
            return None;
        }
        if x == 0.0 {
            return Some(Self::zero());
        }
        let bits = x.to_bits();
        let neg = (bits >> 63) != 0;
        let exp_bits = ((bits >> 52) & 0x7FF) as i32;
        let frac = bits & ((1_u64 << 52) - 1);
        let (mant, exp2) = if exp_bits == 0 {
            (frac, -1074_i32)
        } else {
            (frac | (1_u64 << 52), exp_bits - 1075)
        };
        let mut num = BigInt::from(mant);
        if neg {
            num = -num;
        }
        if exp2 >= 0 {
            Some(Self::from_integer(num << (exp2 as usize)))
        } else {
            Self::try_new(num, BigInt::one() << ((-exp2) as usize))
        }
    }

    /// Exact conversion from a finite `f32` (returns `None` for `NaN`/`±inf`).
    #[must_use]
    pub fn from_f32_exact(x: f32) -> Option<Self> {
        Self::from_f64_exact(f64::from(x))
    }

    /// Correctly rounded conversion to `f64` (nearest, ties to even).
    /// Overflows to `±inf`; tiny values round to subnormals or `±0`.
    #[must_use]
    pub fn to_f64(&self) -> f64 {
        if self.is_zero() {
            return 0.0;
        }
        let neg = self.num.is_negative();
        let n_bits = self.num.bit_len() as i64;
        let d_bits = self.den.bit_len() as i64;
        // `floor(log2(|self|))` is either `n_bits - d_bits` or `n_bits - d_bits - 1`.
        let mut exp2 = n_bits - d_bits;
        if self.compare_pow2(exp2) == Ordering::Less {
            exp2 -= 1;
        }
        if exp2 > 1023 {
            return if neg {
                f64::NEG_INFINITY
            } else {
                f64::INFINITY
            };
        }
        if exp2 < -1075 {
            return 0.0;
        }
        let mag = if exp2 >= -1022 {
            // Normal range: round `|self| * 2^(52 - exp2)` to integer with ties to even.
            let q = self.round_scaled_pow2(52 - exp2);
            let (mut mant, mut e) = (q, exp2 as i32);
            if mant == (1_u64 << 53) {
                mant >>= 1;
                e += 1;
            }
            if e > 1023 {
                f64::INFINITY
            } else {
                let biased = (e + 1023) as u64;
                f64::from_bits((biased << 52) | (mant & ((1_u64 << 52) - 1)))
            }
        } else {
            // Subnormal range: weight `2^-1074`.
            let mant = self.round_scaled_pow2(1074);
            if mant >= (1_u64 << 52) {
                f64::from_bits(1_u64 << 52)
            } else {
                f64::from_bits(mant)
            }
        };
        if neg {
            -mag
        } else {
            mag
        }
    }

    /// Correctly rounded conversion to `f32` (nearest, ties to even).
    /// Overflows to `±inf`; tiny values round to subnormals or `±0`.
    #[must_use]
    pub fn to_f32(&self) -> f32 {
        if self.is_zero() {
            return 0.0;
        }
        let neg = self.num.is_negative();
        let n_bits = self.num.bit_len() as i64;
        let d_bits = self.den.bit_len() as i64;
        let mut exp2 = n_bits - d_bits;
        if self.compare_pow2(exp2) == Ordering::Less {
            exp2 -= 1;
        }
        if exp2 > 127 {
            return if neg {
                f32::NEG_INFINITY
            } else {
                f32::INFINITY
            };
        }
        if exp2 < -150 {
            return 0.0;
        }
        let mag = if exp2 >= -126 {
            let q = self.round_scaled_pow2(23 - exp2) as u32;
            let (mut mant, mut e) = (q, exp2 as i32);
            if mant == (1_u32 << 24) {
                mant >>= 1;
                e += 1;
            }
            if e > 127 {
                f32::INFINITY
            } else {
                let biased = (e + 127) as u32;
                f32::from_bits((biased << 23) | (mant & ((1_u32 << 23) - 1)))
            }
        } else {
            let mant = self.round_scaled_pow2(149) as u32;
            if mant >= (1_u32 << 23) {
                f32::from_bits(1_u32 << 23)
            } else {
                f32::from_bits(mant)
            }
        };
        if neg {
            -mag
        } else {
            mag
        }
    }

    /// Compare `|self|` with `2^exp2`.
    fn compare_pow2(&self, exp2: i64) -> Ordering {
        let nm = self.num.mag_limbs();
        let dm = self.den.mag_limbs();
        if exp2 >= 0 {
            let rhs = shl_mag(dm, exp2 as usize);
            super::bigint::cmp_mag(nm, &rhs)
        } else {
            let lhs = shl_mag(nm, (-exp2) as usize);
            super::bigint::cmp_mag(&lhs, dm)
        }
    }

    /// Compute `round_ties_even(|self| * 2^scale)` as `u64`.
    fn round_scaled_pow2(&self, scale: i64) -> u64 {
        let (nm, dm) = if scale >= 0 {
            (
                shl_mag(self.num.mag_limbs(), scale as usize),
                self.den.mag_limbs().to_vec(),
            )
        } else {
            (
                self.num.mag_limbs().to_vec(),
                shl_mag(self.den.mag_limbs(), (-scale) as usize),
            )
        };
        let (q_limbs, r_limbs) = div_rem_mag(&nm, &dm);
        let mut q = u64::from(*q_limbs.first().unwrap_or(&0))
            | (u64::from(*q_limbs.get(1).unwrap_or(&0)) << 32);
        if !r_limbs.is_empty() {
            let two_r = shl_mag(&r_limbs, 1);
            match super::bigint::cmp_mag(&two_r, &dm) {
                Ordering::Greater => q += 1,
                Ordering::Equal if (q & 1) == 1 => q += 1,
                _ => {}
            }
        }
        q
    }
}

impl Ord for Rational {
    fn cmp(&self, other: &Self) -> Ordering {
        if self == other {
            return Ordering::Equal;
        }
        let s1 = self.num.signum();
        let s2 = other.num.signum();
        if s1 != s2 {
            return s1.cmp(&s2);
        }
        let lhs = &self.num * &other.den;
        let rhs = &other.num * &self.den;
        lhs.cmp(&rhs)
    }
}

impl PartialOrd for Rational {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl fmt::Debug for Rational {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Display::fmt(self, f)
    }
}

impl fmt::Display for Rational {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.is_integer() {
            write!(f, "{}", self.num)
        } else {
            write!(f, "{}/{}", self.num, self.den)
        }
    }
}

impl Neg for Rational {
    type Output = Self;
    #[inline]
    fn neg(self) -> Self {
        Self {
            num: -self.num,
            den: self.den,
        }
    }
}

impl Neg for &Rational {
    type Output = Rational;
    #[inline]
    fn neg(self) -> Rational {
        Rational {
            num: -(&self.num),
            den: self.den.clone(),
        }
    }
}

fn add_rat(a: &Rational, b: &Rational) -> Rational {
    if a.is_zero() {
        return b.clone();
    }
    if b.is_zero() {
        return a.clone();
    }
    if a.den == b.den {
        return Rational::new(&a.num + &b.num, a.den.clone());
    }
    let num = &a.num * &b.den + &b.num * &a.den;
    let den = &a.den * &b.den;
    Rational::new(num, den)
}

fn sub_rat(a: &Rational, b: &Rational) -> Rational {
    if b.is_zero() {
        return a.clone();
    }
    if a.is_zero() {
        return -b;
    }
    if a.den == b.den {
        return Rational::new(&a.num - &b.num, a.den.clone());
    }
    let num = &a.num * &b.den - &b.num * &a.den;
    let den = &a.den * &b.den;
    Rational::new(num, den)
}

fn mul_rat(a: &Rational, b: &Rational) -> Rational {
    if a.is_zero() || b.is_zero() {
        return Rational::zero();
    }
    Rational::new(&a.num * &b.num, &a.den * &b.den)
}

fn div_rat(a: &Rational, b: &Rational) -> Rational {
    assert!(!b.is_zero(), "Rational division by zero");
    if a.is_zero() {
        return Rational::zero();
    }
    Rational::new(&a.num * &b.den, &a.den * &b.num)
}

impl Add for &Rational {
    type Output = Rational;
    fn add(self, rhs: Self) -> Rational {
        add_rat(self, rhs)
    }
}
impl Add for Rational {
    type Output = Self;
    fn add(self, rhs: Self) -> Self {
        add_rat(&self, &rhs)
    }
}
impl Add<&Rational> for Rational {
    type Output = Self;
    fn add(self, rhs: &Self) -> Self {
        add_rat(&self, rhs)
    }
}
impl Add<Rational> for &Rational {
    type Output = Rational;
    fn add(self, rhs: Rational) -> Rational {
        add_rat(self, &rhs)
    }
}
impl AddAssign for Rational {
    fn add_assign(&mut self, rhs: Self) {
        *self = add_rat(self, &rhs);
    }
}
impl AddAssign<&Rational> for Rational {
    fn add_assign(&mut self, rhs: &Self) {
        *self = add_rat(self, rhs);
    }
}

impl Sub for &Rational {
    type Output = Rational;
    fn sub(self, rhs: Self) -> Rational {
        sub_rat(self, rhs)
    }
}
impl Sub for Rational {
    type Output = Self;
    fn sub(self, rhs: Self) -> Self {
        sub_rat(&self, &rhs)
    }
}
impl Sub<&Rational> for Rational {
    type Output = Self;
    fn sub(self, rhs: &Self) -> Self {
        sub_rat(&self, rhs)
    }
}
impl Sub<Rational> for &Rational {
    type Output = Rational;
    fn sub(self, rhs: Rational) -> Rational {
        sub_rat(self, &rhs)
    }
}
impl SubAssign for Rational {
    fn sub_assign(&mut self, rhs: Self) {
        *self = sub_rat(self, &rhs);
    }
}
impl SubAssign<&Rational> for Rational {
    fn sub_assign(&mut self, rhs: &Self) {
        *self = sub_rat(self, rhs);
    }
}

impl Mul for &Rational {
    type Output = Rational;
    fn mul(self, rhs: Self) -> Rational {
        mul_rat(self, rhs)
    }
}
impl Mul for Rational {
    type Output = Self;
    fn mul(self, rhs: Self) -> Self {
        mul_rat(&self, &rhs)
    }
}
impl Mul<&Rational> for Rational {
    type Output = Self;
    fn mul(self, rhs: &Self) -> Self {
        mul_rat(&self, rhs)
    }
}
impl Mul<Rational> for &Rational {
    type Output = Rational;
    fn mul(self, rhs: Rational) -> Rational {
        mul_rat(self, &rhs)
    }
}
impl MulAssign for Rational {
    fn mul_assign(&mut self, rhs: Self) {
        *self = mul_rat(self, &rhs);
    }
}
impl MulAssign<&Rational> for Rational {
    fn mul_assign(&mut self, rhs: &Self) {
        *self = mul_rat(self, rhs);
    }
}

impl Div for &Rational {
    type Output = Rational;
    fn div(self, rhs: Self) -> Rational {
        div_rat(self, rhs)
    }
}
impl Div for Rational {
    type Output = Self;
    fn div(self, rhs: Self) -> Self {
        div_rat(&self, &rhs)
    }
}
impl Div<&Rational> for Rational {
    type Output = Self;
    fn div(self, rhs: &Self) -> Self {
        div_rat(&self, rhs)
    }
}
impl Div<Rational> for &Rational {
    type Output = Rational;
    fn div(self, rhs: Rational) -> Rational {
        div_rat(self, &rhs)
    }
}
impl DivAssign for Rational {
    fn div_assign(&mut self, rhs: Self) {
        *self = div_rat(self, &rhs);
    }
}
impl DivAssign<&Rational> for Rational {
    fn div_assign(&mut self, rhs: &Self) {
        *self = div_rat(self, rhs);
    }
}

impl From<BigInt> for Rational {
    fn from(v: BigInt) -> Self {
        Self::from_integer(v)
    }
}
impl From<i32> for Rational {
    fn from(v: i32) -> Self {
        Self::from_integer(BigInt::from(v))
    }
}
impl From<i64> for Rational {
    fn from(v: i64) -> Self {
        Self::from_integer(BigInt::from(v))
    }
}
impl From<i128> for Rational {
    fn from(v: i128) -> Self {
        Self::from_integer(BigInt::from(v))
    }
}

impl Field for Rational {
    #[inline]
    fn zero() -> Self {
        Self::zero()
    }
    #[inline]
    fn one() -> Self {
        Self::one()
    }
    #[inline]
    fn is_zero(&self) -> bool {
        Rational::is_zero(self)
    }
    #[inline]
    fn recip(self) -> Self {
        Rational::recip(&self)
    }
    #[inline]
    fn from_i64(n: i64) -> Self {
        Self::from(n)
    }
}

impl OrderedField for Rational {
    #[inline]
    fn abs(self) -> Self {
        Rational::abs(&self)
    }
}
