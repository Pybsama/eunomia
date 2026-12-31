//! Error-free transformations (EFT) and 106-bit [`DoubleWord`] arithmetic.
//!
//! All items in this module are `#![no_std]`-compatible and allocation-free.
//! Products use a hardware fused multiply-add residual when that is a single
//! instruction (`std` with `fma` on `x86`/`x86_64`, or `aarch64`) and an
//! overflow-safe scaled Dekker split otherwise, producing identical results on
//! every target.

use core::ops::{Add, AddAssign, Div, DivAssign, Mul, MulAssign, Neg, Sub, SubAssign};

use crate::traits::{FloatElement, NumericElement};
use crate::types::{Bf16, F16, F32, F64};

/// Whether `mul_add` compiles to a single hardware instruction on this target.
/// Without `std` only software `libm::fma` is available, so the kernels use
/// Dekker's split instead.
pub(crate) const HARDWARE_FMA: bool = cfg!(all(
    feature = "std",
    any(target_feature = "fma", target_arch = "aarch64")
));

/// Veltkamp's splitting constant for `f64`: `2^27 + 1`.
const SPLITTER_F64: f64 = 134_217_729.0;
/// Largest `f64` factor whose Veltkamp split cannot overflow.
const SPLIT_MAX_F64: f64 = 1e299;
/// Exact power-of-two rescaling pair (`2^128` and `2^-128`) for `f64`.
const SHIFT_UP_F64: f64 = 340_282_366_920_938_463_463_374_607_431_768_211_456.0;
const SHIFT_DOWN_F64: f64 = 1.0 / SHIFT_UP_F64;

/// Veltkamp's splitting constant for `f32`: `2^12 + 1`.
const SPLITTER_F32: f32 = 4097.0;
/// Largest `f32` factor whose Veltkamp split cannot overflow.
const SPLIT_MAX_F32: f32 = 1e34;
/// Exact power-of-two rescaling pair (`2^32` and `2^-32`) for `f32`.
const SHIFT_UP_F32: f32 = 4_294_967_296.0;
const SHIFT_DOWN_F32: f32 = 1.0 / SHIFT_UP_F32;

/// `a * b + c`, fused when that is a single hardware instruction.
#[inline(always)]
pub(crate) fn fast_mul_add(a: f64, b: f64, c: f64) -> f64 {
    if HARDWARE_FMA {
        <f64 as NumericElement>::scalar_fmadd(a, b, c)
    } else {
        a * b + c
    }
}

/// Knuth's two-sum: returns `(s, e)` with `a + b = s + e` exactly for finite
/// `a` and `b` whose sum does not overflow.
#[inline(always)]
#[must_use]
pub fn two_sum(a: f64, b: f64) -> (f64, f64) {
    let s = a + b;
    let b_virtual = s - a;
    let a_virtual = s - b_virtual;
    (s, (a - a_virtual) + (b - b_virtual))
}

/// Dekker's fast two-sum: returns `(s, e)` with `a + b = s + e` exactly when
/// `|a| >= |b|` or `a == 0` (and the sum does not overflow).
#[inline(always)]
#[must_use]
pub fn fast_two_sum(a: f64, b: f64) -> (f64, f64) {
    let s = a + b;
    (s, b - (s - a))
}

/// Error-free product for `f64`: returns `(p, e)` with `a * b = p + e` exactly
/// unless the product overflows or underflows into the subnormal range.
///
/// Uses hardware FMA when available, otherwise Dekker's product with exact
/// power-of-two rescaling for factors beyond `1e299`.
#[inline(always)]
#[must_use]
pub fn two_prod(a: f64, b: f64) -> (f64, f64) {
    let p = a * b;
    if HARDWARE_FMA {
        return (p, <f64 as NumericElement>::scalar_fmadd(a, b, -p));
    }
    if a.abs() > SPLIT_MAX_F64 || b.abs() > SPLIT_MAX_F64 || !p.is_finite() {
        return two_prod_wide(a, b, p);
    }
    (p, dekker_f64(a, b, p))
}

/// Dekker's residual of `p = a * b` for `f64` factors within `SPLIT_MAX_F64`.
#[inline(always)]
fn dekker_f64(a: f64, b: f64, p: f64) -> f64 {
    let scaled = SPLITTER_F64 * a;
    let a_hi = scaled - (scaled - a);
    let a_lo = a - a_hi;
    let scaled = SPLITTER_F64 * b;
    let b_hi = scaled - (scaled - b);
    let b_lo = b - b_hi;
    ((a_hi * b_hi - p) + a_hi * b_lo + a_lo * b_hi) + a_lo * b_lo
}

/// [`two_prod`] off its fast path: a factor beyond `SPLIT_MAX_F64` or a
/// non-finite product. Kept out of line so the common path stays compact.
#[cold]
#[inline(never)]
fn two_prod_wide(a: f64, b: f64, p: f64) -> (f64, f64) {
    if !p.is_finite() {
        return (p, 0.0);
    }
    let (a, b) = if a.abs() > SPLIT_MAX_F64 {
        (a * SHIFT_DOWN_F64, b * SHIFT_UP_F64)
    } else {
        (a * SHIFT_UP_F64, b * SHIFT_DOWN_F64)
    };
    (p, dekker_f64(a, b, p))
}

/// Knuth's two-sum for `f32`: returns `(s, e)` with `a + b = s + e` exactly
/// for finite `a` and `b` whose sum does not overflow.
#[inline(always)]
#[must_use]
pub fn two_sum_f32(a: f32, b: f32) -> (f32, f32) {
    let s = a + b;
    let b_virtual = s - a;
    let a_virtual = s - b_virtual;
    (s, (a - a_virtual) + (b - b_virtual))
}

/// Dekker's fast two-sum for `f32`: returns `(s, e)` with `a + b = s + e`
/// exactly when `|a| >= |b|` or `a == 0` (and the sum does not overflow).
#[inline(always)]
#[must_use]
pub fn fast_two_sum_f32(a: f32, b: f32) -> (f32, f32) {
    let s = a + b;
    (s, b - (s - a))
}

/// Error-free product for `f32`: returns `(p, e)` with `a * b = p + e` exactly
/// unless the product overflows or underflows into the subnormal range.
///
/// Uses hardware FMA when available, otherwise Dekker's product with exact
/// power-of-two rescaling for factors beyond `1e34`.
#[inline(always)]
#[must_use]
pub fn two_prod_f32(a: f32, b: f32) -> (f32, f32) {
    let p = a * b;
    if HARDWARE_FMA {
        return (p, <f32 as NumericElement>::scalar_fmadd(a, b, -p));
    }
    if a.abs() > SPLIT_MAX_F32 || b.abs() > SPLIT_MAX_F32 || !p.is_finite() {
        return two_prod_wide_f32(a, b, p);
    }
    (p, dekker_f32(a, b, p))
}

/// Dekker's residual of `p = a * b` for `f32` factors within `SPLIT_MAX_F32`.
#[inline(always)]
fn dekker_f32(a: f32, b: f32, p: f32) -> f32 {
    let scaled = SPLITTER_F32 * a;
    let a_hi = scaled - (scaled - a);
    let a_lo = a - a_hi;
    let scaled = SPLITTER_F32 * b;
    let b_hi = scaled - (scaled - b);
    let b_lo = b - b_hi;
    ((a_hi * b_hi - p) + a_hi * b_lo + a_lo * b_hi) + a_lo * b_lo
}

/// [`two_prod_f32`] off its fast path: a factor beyond `SPLIT_MAX_F32` or a
/// non-finite product.
#[cold]
#[inline(never)]
fn two_prod_wide_f32(a: f32, b: f32, p: f32) -> (f32, f32) {
    if !p.is_finite() {
        return (p, 0.0);
    }
    let (a, b) = if a.abs() > SPLIT_MAX_F32 {
        (a * SHIFT_DOWN_F32, b * SHIFT_UP_F32)
    } else {
        (a * SHIFT_UP_F32, b * SHIFT_DOWN_F32)
    };
    (p, dekker_f32(a, b, p))
}

/// `numerator - q * denominator` (exact away from underflow), for the residual
/// of a quotient `q`. Rescales by `2^-128` when `|numerator| > SPLIT_MAX_F64`
/// so `q * denominator` cannot overflow.
#[inline(always)]
pub(crate) fn residual(numerator: f64, q: f64, denominator: f64) -> f64 {
    if numerator.abs() > SPLIT_MAX_F64 {
        let (p, e) = two_prod(q * SHIFT_DOWN_F64, denominator);
        return ((numerator * SHIFT_DOWN_F64 - p) - e) * SHIFT_UP_F64;
    }
    let (p, e) = two_prod(q, denominator);
    (numerator - p) - e
}

/// An unevaluated sum `hi + lo` of two `f64` values (~106 bits of precision).
///
/// Normalized values satisfy `|lo| <= 0.5 * ulp(hi)` (or `|lo| <= ulp(hi)`
/// after intermediate arithmetic). The derived [`PartialEq`] and [`PartialOrd`]
/// compare `(hi, lo)` lexicographically, which matches numeric order for
/// normalized values.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, PartialOrd)]
pub struct DoubleWord {
    /// Leading (most significant) word.
    pub hi: f64,
    /// Trailing correction word.
    pub lo: f64,
}

impl DoubleWord {
    /// Construct a normalized `DoubleWord` from `hi + lo` (any magnitudes).
    #[inline(always)]
    #[must_use]
    pub fn new(hi: f64, lo: f64) -> Self {
        Self::from_sum(hi, lo)
    }

    /// Construct a `DoubleWord` directly from raw `(hi, lo)` words without
    /// renormalizing.
    #[inline(always)]
    #[must_use]
    pub const fn from_raw(hi: f64, lo: f64) -> Self {
        Self { hi, lo }
    }

    /// Promote an exact `f64` value into a `DoubleWord`.
    #[inline(always)]
    #[must_use]
    pub const fn from_f64(value: f64) -> Self {
        Self { hi: value, lo: 0.0 }
    }

    /// Form the exact sum `a + b` as a normalized `DoubleWord` via [`two_sum`].
    #[inline(always)]
    #[must_use]
    pub fn from_sum(a: f64, b: f64) -> Self {
        let (hi, lo) = two_sum(a, b);
        Self { hi, lo }
    }

    /// Form the exact product `a * b` as a `DoubleWord` via [`two_prod`].
    #[inline(always)]
    #[must_use]
    pub fn from_prod(a: f64, b: f64) -> Self {
        let (hi, lo) = two_prod(a, b);
        Self { hi, lo }
    }

    /// Round `self` back to a single `f64` (`self.hi + self.lo`).
    #[inline(always)]
    #[must_use]
    pub fn to_f64(self) -> f64 {
        self.hi + self.lo
    }

    /// Renormalize `(hi, lo)` using [`fast_two_sum`] (or [`two_sum`] when
    /// `|lo| > |hi|` is possible).
    #[inline(always)]
    #[must_use]
    pub fn renormalize(self) -> Self {
        let (hi, lo) = two_sum(self.hi, self.lo);
        Self { hi, lo }
    }

    /// Magnitude `|self|`.
    #[inline(always)]
    #[must_use]
    pub fn abs(self) -> Self {
        if self.hi.is_sign_negative() {
            -self
        } else {
            self
        }
    }

    /// Exact power-of-two scaling `self * 2^exponent`.
    #[inline(always)]
    #[must_use]
    pub fn scale_binary(self, exponent: i32) -> Self {
        if self.hi.is_nan() || self.lo.is_nan() {
            return Self::NAN;
        }
        let hi = libm::scalbn(self.hi, exponent);
        if !hi.is_finite() {
            return Self { hi, lo: 0.0 };
        }
        Self {
            hi,
            lo: libm::scalbn(self.lo, exponent),
        }
    }

    /// Add an `f64` scalar to `self`.
    #[inline(always)]
    #[must_use]
    pub fn add_f64(self, rhs: f64) -> Self {
        let (s, e) = two_sum(self.hi, rhs);
        let (hi, lo) = fast_two_sum(s, e + self.lo);
        Self { hi, lo }
    }

    /// Multiply `self` by an `f64` scalar.
    #[inline(always)]
    #[must_use]
    pub fn mul_f64(self, rhs: f64) -> Self {
        let p = self.hi * rhs;
        if !p.is_finite() || p == 0.0 {
            return mul_nonfinite_or_zero(self, Self::from_f64(rhs), p);
        }
        let (p, e) = two_prod(self.hi, rhs);
        let (hi, lo) = fast_two_sum(p, fast_mul_add(self.lo, rhs, e));
        Self { hi, lo }
    }

    /// Divide `self` by an `f64` scalar.
    #[inline(always)]
    #[must_use]
    pub fn div_f64(self, rhs: f64) -> Self {
        let q = self.hi / rhs;
        let r = residual(self.hi, q, rhs) + self.lo;
        let (hi, lo) = fast_two_sum(q, r / rhs);
        Self { hi, lo }
    }

    /// Reciprocal `1 / self`.
    #[inline(always)]
    #[must_use]
    pub fn recip(self) -> Self {
        let q = 1.0 / self.hi;
        let r = residual(1.0, q, self.hi) - q * self.lo;
        let (hi, lo) = fast_two_sum(q, r * q);
        Self { hi, lo }
    }

    /// Square root `sqrt(self)` for `self.hi >= 0`.
    #[inline]
    #[must_use]
    pub fn sqrt(self) -> Self {
        let root = <f64 as NumericElement>::sqrt(self.hi);
        if root == 0.0 || !root.is_finite() {
            return Self::from_f64(root);
        }
        let remainder = residual(self.hi, root, root) + self.lo;
        Self::from_sum(root, remainder / (2.0 * root))
    }
}

impl Neg for DoubleWord {
    type Output = Self;

    #[inline(always)]
    fn neg(self) -> Self {
        Self {
            hi: -self.hi,
            lo: -self.lo,
        }
    }
}

impl Add for DoubleWord {
    type Output = Self;

    #[inline(always)]
    fn add(self, rhs: Self) -> Self {
        let (s1, s2) = two_sum(self.hi, rhs.hi);
        let (t1, t2) = two_sum(self.lo, rhs.lo);
        let (vh, vl) = fast_two_sum(s1, s2 + t1);
        let (hi, lo) = fast_two_sum(vh, t2 + vl);
        Self { hi, lo }
    }
}

impl Sub for DoubleWord {
    type Output = Self;

    #[inline(always)]
    fn sub(self, rhs: Self) -> Self {
        self + (-rhs)
    }
}

#[cold]
#[inline(never)]
fn mul_nonfinite_or_zero(lhs: DoubleWord, rhs: DoubleWord, p: f64) -> DoubleWord {
    if lhs.is_nan()
        || rhs.is_nan()
        || p.is_nan()
        || (p == 0.0 && (!lhs.is_finite() || !rhs.is_finite()))
    {
        return DoubleWord::NAN;
    }
    DoubleWord { hi: p, lo: 0.0 }
}

impl Mul for DoubleWord {
    type Output = Self;

    #[inline(always)]
    fn mul(self, rhs: Self) -> Self {
        let p = self.hi * rhs.hi;
        if !p.is_finite() || p == 0.0 {
            return mul_nonfinite_or_zero(self, rhs, p);
        }
        let (p, e) = two_prod(self.hi, rhs.hi);
        let (hi, lo) = fast_two_sum(p, e + (self.hi * rhs.lo + self.lo * rhs.hi));
        Self { hi, lo }
    }
}

impl Div for DoubleWord {
    type Output = Self;

    #[inline(always)]
    fn div(self, rhs: Self) -> Self {
        let q = self.hi / rhs.hi;
        let r = (residual(self.hi, q, rhs.hi) + self.lo) - q * rhs.lo;
        let (hi, lo) = fast_two_sum(q, r / rhs.hi);
        Self { hi, lo }
    }
}

impl AddAssign for DoubleWord {
    #[inline(always)]
    fn add_assign(&mut self, rhs: Self) {
        *self = *self + rhs;
    }
}

impl SubAssign for DoubleWord {
    #[inline(always)]
    fn sub_assign(&mut self, rhs: Self) {
        *self = *self - rhs;
    }
}

impl MulAssign for DoubleWord {
    #[inline(always)]
    fn mul_assign(&mut self, rhs: Self) {
        *self = *self * rhs;
    }
}

impl DivAssign for DoubleWord {
    #[inline(always)]
    fn div_assign(&mut self, rhs: Self) {
        *self = *self / rhs;
    }
}

/// Generic Knuth's two-sum over any [`FloatElement`]: returns `(s, e)` with
/// `a + b = s + e` exactly for finite values whose intermediates do not overflow.
///
/// Executes strictly in `T` with no widening, matching `leto-ops`'s
/// `Weight<T>` contract for `f32`, `f64`, `F16`, and `Bf16`.
#[inline(always)]
#[must_use]
pub fn two_sum_scalar<T: FloatElement>(a: T, b: T) -> (T, T) {
    let s = a + b;
    let b_virtual = s - a;
    let a_virtual = s - b_virtual;
    (s, (a - a_virtual) + (b - b_virtual))
}

/// Generic Dekker's fast two-sum over any [`FloatElement`]: returns `(s, e)`
/// with `a + b = s + e` exactly when `|a| >= |b|` or `a == 0` (and intermediates
/// do not overflow).
#[inline(always)]
#[must_use]
pub fn fast_two_sum_scalar<T: FloatElement>(a: T, b: T) -> (T, T) {
    let s = a + b;
    (s, b - (s - a))
}

/// Floating-point scalars providing error-free transformations (`two_sum`,
/// `fast_two_sum`, and `two_prod`).
pub trait EftScalar: FloatElement {
    /// Knuth's two-sum: `(s, e)` with `self + b = s + e` away from overflow.
    #[must_use]
    fn two_sum(self, b: Self) -> (Self, Self) {
        two_sum_scalar(self, b)
    }

    /// Dekker's fast two-sum: `(s, e)` with `self + b = s + e` when
    /// `|self| >= |b|` or `self == 0`.
    #[must_use]
    fn fast_two_sum(self, b: Self) -> (Self, Self) {
        fast_two_sum_scalar(self, b)
    }

    /// Error-free product: `(p, e)` with `self * b = p + e` away from overflow
    /// and subnormal underflow.
    #[must_use]
    fn two_prod(self, b: Self) -> (Self, Self);
}

/// Generic error-free product over any [`EftScalar`].
#[inline(always)]
#[must_use]
pub fn two_prod_scalar<T: EftScalar>(a: T, b: T) -> (T, T) {
    a.two_prod(b)
}

impl EftScalar for f64 {
    #[inline(always)]
    fn two_sum(self, b: Self) -> (Self, Self) {
        two_sum(self, b)
    }

    #[inline(always)]
    fn fast_two_sum(self, b: Self) -> (Self, Self) {
        fast_two_sum(self, b)
    }

    #[inline(always)]
    fn two_prod(self, b: Self) -> (Self, Self) {
        two_prod(self, b)
    }
}

impl EftScalar for f32 {
    #[inline(always)]
    fn two_sum(self, b: Self) -> (Self, Self) {
        two_sum_f32(self, b)
    }

    #[inline(always)]
    fn fast_two_sum(self, b: Self) -> (Self, Self) {
        fast_two_sum_f32(self, b)
    }

    #[inline(always)]
    fn two_prod(self, b: Self) -> (Self, Self) {
        two_prod_f32(self, b)
    }
}

impl EftScalar for F64 {
    #[inline(always)]
    fn two_sum(self, b: Self) -> (Self, Self) {
        let (s, e) = two_sum(self.0, b.0);
        (Self(s), Self(e))
    }

    #[inline(always)]
    fn fast_two_sum(self, b: Self) -> (Self, Self) {
        let (s, e) = fast_two_sum(self.0, b.0);
        (Self(s), Self(e))
    }

    #[inline(always)]
    fn two_prod(self, b: Self) -> (Self, Self) {
        let (p, e) = two_prod(self.0, b.0);
        (Self(p), Self(e))
    }
}

impl EftScalar for F32 {
    #[inline(always)]
    fn two_sum(self, b: Self) -> (Self, Self) {
        let (s, e) = two_sum_f32(self.0, b.0);
        (Self(s), Self(e))
    }

    #[inline(always)]
    fn fast_two_sum(self, b: Self) -> (Self, Self) {
        let (s, e) = fast_two_sum_f32(self.0, b.0);
        (Self(s), Self(e))
    }

    #[inline(always)]
    fn two_prod(self, b: Self) -> (Self, Self) {
        let (p, e) = two_prod_f32(self.0, b.0);
        (Self(p), Self(e))
    }
}

impl EftScalar for F16 {
    #[inline(always)]
    fn two_prod(self, b: Self) -> (Self, Self) {
        let p = self * b;
        // Exact product of two binary16 values fits exactly in binary32 (<= 22 bits).
        let exact = self.to_f32() * b.to_f32();
        (p, Self::from_f32(exact - p.to_f32()))
    }
}

impl EftScalar for Bf16 {
    #[inline(always)]
    fn two_prod(self, b: Self) -> (Self, Self) {
        let p = self * b;
        // Exact product of two bfloat16 values fits exactly in binary32 (<= 16 bits).
        let exact = self.to_f32() * b.to_f32();
        (p, Self::from_f32(exact - p.to_f32()))
    }
}

#[cfg(test)]
mod generic_tests {
    use super::{fast_two_sum_scalar, two_prod_scalar, two_sum_scalar, EftScalar};
    use crate::traits::FloatElement;
    use crate::types::{Bf16, F16, F32, F64};

    fn roundtrip_two_sum<T: FloatElement>(a: T, b: T) -> (T, T) {
        two_sum_scalar(a, b)
    }

    fn roundtrip_fast_two_sum<T: FloatElement>(a: T, b: T) -> (T, T) {
        fast_two_sum_scalar(a, b)
    }

    fn roundtrip_two_prod<T: EftScalar>(a: T, b: T) -> (T, T) {
        two_prod_scalar(a, b)
    }

    #[test]
    fn generic_eft_f64_and_wrapped() {
        let (a, b) = (1.0_f64, 1e-20_f64);
        let (s, e) = roundtrip_two_sum(a, b);
        assert_eq!(s, 1.0);
        assert_eq!(e, 1e-20);
        let (sf, ef) = roundtrip_fast_two_sum(a, b);
        assert_eq!((sf, ef), (s, e));
        let (ws, we) = roundtrip_two_sum(F64(a), F64(b));
        assert_eq!((ws.0, we.0), (s, e));

        let x = 1.0_f64 + 2.0_f64.powi(-27);
        let y = 1.0_f64 + 2.0_f64.powi(-27);
        let (p, pe) = roundtrip_two_prod(x, y);
        assert_eq!(p, 1.0 + 2.0_f64.powi(-26));
        assert_eq!(pe, 2.0_f64.powi(-54));
        let (wp, wpe) = roundtrip_two_prod(F64(x), F64(y));
        assert_eq!((wp.0, wpe.0), (p, pe));
    }

    #[test]
    fn generic_eft_f32_and_wrapped() {
        let (a, b) = (1.0_f32, 2.0_f32.powi(-30));
        let (s, e) = roundtrip_two_sum(a, b);
        assert_eq!(s, 1.0);
        assert_eq!(e, 2.0_f32.powi(-30));
        let (sf, ef) = roundtrip_fast_two_sum(a, b);
        assert_eq!((sf, ef), (s, e));
        let (ws, we) = roundtrip_two_sum(F32(a), F32(b));
        assert_eq!((ws.0, we.0), (s, e));

        let x = 1.0_f32 + 2.0_f32.powi(-12);
        let (p, pe) = roundtrip_two_prod(x, x);
        assert_eq!(p, 1.0 + 2.0_f32.powi(-11));
        assert_eq!(pe, 2.0_f32.powi(-24));
        let (wp, wpe) = roundtrip_two_prod(F32(x), F32(x));
        assert_eq!((wp.0, wpe.0), (p, pe));
    }

    #[test]
    fn generic_eft_f16_and_bf16() {
        let (a16, b16) = (F16::from_f32(1.0), F16::from_f32(2.0_f32.powi(-12)));
        let (s16, e16) = roundtrip_two_sum(a16, b16);
        assert_eq!(s16.to_f32() + e16.to_f32(), a16.to_f32() + b16.to_f32());
        let x16 = F16::from_f32(1.0 + 2.0_f32.powi(-6));
        let (p16, pe16) = roundtrip_two_prod(x16, x16);
        assert_eq!(p16.to_f32() + pe16.to_f32(), x16.to_f32() * x16.to_f32());

        let (ab, bb) = (Bf16::from_f32(1.0), Bf16::from_f32(2.0_f32.powi(-10)));
        let (sb, eb) = roundtrip_two_sum(ab, bb);
        assert_eq!(sb.to_f32() + eb.to_f32(), ab.to_f32() + bb.to_f32());
        let xb = Bf16::from_f32(1.0 + 2.0_f32.powi(-4));
        let (pb, peb) = roundtrip_two_prod(xb, xb);
        assert_eq!(pb.to_f32() + peb.to_f32(), xb.to_f32() * xb.to_f32());
    }
}
