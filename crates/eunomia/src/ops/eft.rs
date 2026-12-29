//! Error-free transformations (EFT) and 106-bit [`DoubleWord`] arithmetic.
//!
//! All items in this module are `#![no_std]`-compatible and allocation-free.
//! Products use a hardware fused multiply-add residual when that is a single
//! instruction (`std` with `fma` on `x86`/`x86_64`, or `aarch64`) and an
//! overflow-safe scaled Dekker split otherwise, producing identical results on
//! every target.

use core::ops::{Add, AddAssign, Div, DivAssign, Mul, MulAssign, Neg, Sub, SubAssign};

use crate::traits::NumericElement;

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
        Self {
            hi: libm::scalbn(self.hi, exponent),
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

impl Mul for DoubleWord {
    type Output = Self;

    #[inline(always)]
    fn mul(self, rhs: Self) -> Self {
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
