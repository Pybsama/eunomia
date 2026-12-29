//! Certified directed-rounding interval arithmetic ([`Interval`]) with an
//! explicit [`Uncertified`] marker for operations whose rounding is not proven.
//!
//! Pure `#![no_std]`, zero allocations, zero `unsafe`. Elementary operations
//! (`+`, `-`, `*`, `/`, `recip`, `try_sqrt`) certify their endpoints with
//! error-free transformations ([`crate::ops::eft`]) so the true mathematical
//! range is guaranteed to lie inside `[lo, hi]`. Transcendentals return
//! [`Uncertified<Interval<T>>`] so uncertified estimates can never masquerade
//! as certified enclosures (addressing Numerica finding N1).

use core::fmt;
use core::ops::{Add, Div, Mul, Neg, Sub};

mod directed;

/// Explicit marker wrapping a value whose rounding or enclosure is **not**
/// certified.
///
/// There is intentionally no `Deref`, `AsRef`, or `From` back to `T`: callers
/// must acknowledge the lack of certification by calling
/// [`Uncertified::into_inner_uncertified`] or
/// [`Uncertified::as_inner_uncertified`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Uncertified<T>(T);

impl<T> Uncertified<T> {
    /// Wrap an uncertified value.
    #[inline]
    #[must_use]
    pub const fn new(value: T) -> Self {
        Self(value)
    }

    /// Unwrap the inner value, explicitly acknowledging it is not certified.
    #[inline]
    #[must_use]
    pub fn into_inner_uncertified(self) -> T {
        self.0
    }

    /// Borrow the inner value, explicitly acknowledging it is not certified.
    #[inline]
    #[must_use]
    pub const fn as_inner_uncertified(&self) -> &T {
        &self.0
    }
}

/// A closed interval `[lo, hi]` with certified outward-rounded endpoints.
///
/// Invariant: neither endpoint is `NaN`, and `lo <= hi`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Interval<T> {
    lo: T,
    hi: T,
}

impl<T: Copy> Interval<T> {
    /// Lower (left) endpoint of the enclosure.
    #[inline]
    #[must_use]
    pub const fn lo(self) -> T {
        self.lo
    }

    /// Upper (right) endpoint of the enclosure.
    #[inline]
    #[must_use]
    pub const fn hi(self) -> T {
        self.hi
    }
}

impl<T: PartialOrd> Interval<T> {
    /// Returns `true` if `value` lies inside `[self.lo, self.hi]`.
    #[inline]
    #[must_use]
    pub fn contains(&self, value: T) -> bool {
        value >= self.lo && value <= self.hi
    }

    /// Returns `true` if `other` is entirely contained inside `self`.
    #[inline]
    #[must_use]
    pub fn contains_interval(&self, other: &Self) -> bool {
        other.lo >= self.lo && other.hi <= self.hi
    }
}

impl<T: fmt::Display> fmt::Display for Interval<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "[{}, {}]", self.lo, self.hi)
    }
}

macro_rules! impl_interval {
    (
        $t:ty,
        add_down = $add_down:path,
        add_up = $add_up:path,
        mul_down = $mul_down:path,
        mul_up = $mul_up:path,
        div_down = $div_down:path,
        div_up = $div_up:path,
        sqrt_down = $sqrt_down:path,
        sqrt_up = $sqrt_up:path,
        exp_fn = $exp_fn:path,
        ln_fn = $ln_fn:path,
        sin_fn = $sin_fn:path,
        cos_fn = $cos_fn:path $(,)?
    ) => {
        impl Interval<$t> {
            /// Construct the closed interval `[lo, hi]`.
            ///
            /// # Panics
            ///
            /// Panics if either endpoint is `NaN` or `lo > hi`.
            #[inline]
            #[must_use]
            pub const fn new(lo: $t, hi: $t) -> Self {
                assert!(
                    !lo.is_nan() && !hi.is_nan(),
                    "interval endpoints must not be NaN"
                );
                assert!(lo <= hi, "interval requires lo <= hi");
                Self { lo, hi }
            }

            /// Checked interval constructor returning `None` for `NaN` or `lo > hi`.
            #[inline]
            #[must_use]
            pub fn try_new(lo: $t, hi: $t) -> Option<Self> {
                if lo.is_nan() || hi.is_nan() || lo > hi {
                    None
                } else {
                    Some(Self { lo, hi })
                }
            }

            /// Degenerate point interval `[x, x]`.
            ///
            /// # Panics
            ///
            /// Panics if `x` is `NaN`.
            #[inline]
            #[must_use]
            pub const fn point(x: $t) -> Self {
                assert!(!x.is_nan(), "point interval must not be NaN");
                Self { lo: x, hi: x }
            }

            /// Checked point interval returning `None` if `x` is `NaN`.
            #[inline]
            #[must_use]
            pub fn try_point(x: $t) -> Option<Self> {
                (!x.is_nan()).then_some(Self { lo: x, hi: x })
            }

            /// The entire extended real line `[-inf, +inf]`.
            #[inline]
            #[must_use]
            pub const fn entire() -> Self {
                Self {
                    lo: <$t>::NEG_INFINITY,
                    hi: <$t>::INFINITY,
                }
            }

            /// Returns `true` if both endpoints are finite.
            #[inline]
            #[must_use]
            pub fn is_finite(self) -> bool {
                self.lo.is_finite() && self.hi.is_finite()
            }

            /// Certified upper bound on the interval width `hi - lo`.
            #[inline]
            #[must_use]
            pub fn width(self) -> $t {
                $add_up(self.hi, -self.lo)
            }

            /// Representative midpoint `(lo + hi) / 2` (finite when endpoints are).
            #[inline]
            #[must_use]
            pub fn midpoint(self) -> $t {
                if self.lo.is_finite() && self.hi.is_finite() {
                    self.lo * 0.5 + self.hi * 0.5
                } else if self.lo.is_infinite() && self.hi.is_infinite() {
                    0.0
                } else if self.lo.is_infinite() {
                    <$t>::NEG_INFINITY
                } else {
                    <$t>::INFINITY
                }
            }

            /// Smallest closed interval containing both `self` and `other`.
            #[inline]
            #[must_use]
            pub fn hull(self, other: Self) -> Self {
                Self {
                    lo: self.lo.min(other.lo),
                    hi: self.hi.max(other.hi),
                }
            }

            /// Intersection of two intervals, or `None` if disjoint.
            #[inline]
            #[must_use]
            pub fn intersect(self, other: Self) -> Option<Self> {
                let lo = self.lo.max(other.lo);
                let hi = self.hi.min(other.hi);
                (lo <= hi).then_some(Self { lo, hi })
            }

            /// Certified absolute-value enclosure `{|x| : x in self}`.
            #[inline]
            #[must_use]
            pub fn abs(self) -> Self {
                if self.lo >= 0.0 {
                    self
                } else if self.hi <= 0.0 {
                    Self {
                        lo: -self.hi,
                        hi: -self.lo,
                    }
                } else {
                    Self {
                        lo: 0.0,
                        hi: (-self.lo).max(self.hi),
                    }
                }
            }

            /// Exact negation `[-hi, -lo]`.
            #[inline]
            #[must_use]
            pub fn neg(self) -> Self {
                Self {
                    lo: -self.hi,
                    hi: -self.lo,
                }
            }

            /// Certified interval sum `self + rhs`.
            #[inline]
            #[must_use]
            pub fn add(self, rhs: Self) -> Self {
                let lo = $add_down(self.lo, rhs.lo);
                let hi = $add_up(self.hi, rhs.hi);
                Self {
                    lo: if lo.is_nan() { <$t>::NEG_INFINITY } else { lo },
                    hi: if hi.is_nan() { <$t>::INFINITY } else { hi },
                }
            }

            /// Certified interval difference `self - rhs`.
            #[inline]
            #[must_use]
            pub fn sub(self, rhs: Self) -> Self {
                self.add(rhs.neg())
            }

            /// Certified interval product `self * rhs`.
            #[inline]
            #[must_use]
            pub fn mul(self, rhs: Self) -> Self {
                // Handle infinite endpoints multiplied by exact zero safely.
                if (self.lo == 0.0 && self.hi == 0.0) && rhs.is_finite()
                    || (rhs.lo == 0.0 && rhs.hi == 0.0) && self.is_finite()
                {
                    return Self::point(0.0);
                }
                if !self.is_finite() || !rhs.is_finite() {
                    if (self.lo == 0.0 && self.hi == 0.0) || (rhs.lo == 0.0 && rhs.hi == 0.0) {
                        return Self::entire();
                    }
                }
                let corners_lo = [
                    $mul_down(self.lo, rhs.lo),
                    $mul_down(self.lo, rhs.hi),
                    $mul_down(self.hi, rhs.lo),
                    $mul_down(self.hi, rhs.hi),
                ];
                let corners_hi = [
                    $mul_up(self.lo, rhs.lo),
                    $mul_up(self.lo, rhs.hi),
                    $mul_up(self.hi, rhs.lo),
                    $mul_up(self.hi, rhs.hi),
                ];
                let lo = corners_lo
                    .into_iter()
                    .filter(|v| !v.is_nan())
                    .fold(<$t>::INFINITY, <$t>::min);
                let hi = corners_hi
                    .into_iter()
                    .filter(|v| !v.is_nan())
                    .fold(<$t>::NEG_INFINITY, <$t>::max);
                if lo > hi {
                    Self::entire()
                } else {
                    Self { lo, hi }
                }
            }

            /// Certified interval reciprocal `1 / self`.
            #[inline]
            #[must_use]
            pub fn recip(self) -> Self {
                if self.lo > 0.0 || self.hi < 0.0 {
                    Self {
                        lo: $div_down(1.0, self.hi),
                        hi: $div_up(1.0, self.lo),
                    }
                } else if self.lo == 0.0 && self.hi > 0.0 {
                    Self {
                        lo: $div_down(1.0, self.hi),
                        hi: <$t>::INFINITY,
                    }
                } else if self.lo < 0.0 && self.hi == 0.0 {
                    Self {
                        lo: <$t>::NEG_INFINITY,
                        hi: $div_up(1.0, self.lo),
                    }
                } else {
                    Self::entire()
                }
            }

            /// Certified interval quotient `self / rhs`.
            ///
            /// When `rhs` strictly contains `0`, returns [`Self::entire`].
            /// One-sided zero endpoints produce exact half-infinite rays when
            /// `self` does not also contain `0`.
            #[inline]
            #[must_use]
            pub fn div(self, rhs: Self) -> Self {
                if rhs.lo < 0.0 && rhs.hi > 0.0 {
                    return Self::entire();
                }
                if rhs.lo == 0.0 && rhs.hi == 0.0 {
                    return Self::entire();
                }
                if rhs.lo > 0.0 || rhs.hi < 0.0 {
                    if !rhs.is_finite() && !self.is_finite() {
                        return Self::entire();
                    }
                    let corners_lo = [
                        $div_down(self.lo, rhs.lo),
                        $div_down(self.lo, rhs.hi),
                        $div_down(self.hi, rhs.lo),
                        $div_down(self.hi, rhs.hi),
                    ];
                    let corners_hi = [
                        $div_up(self.lo, rhs.lo),
                        $div_up(self.lo, rhs.hi),
                        $div_up(self.hi, rhs.lo),
                        $div_up(self.hi, rhs.hi),
                    ];
                    let lo = corners_lo
                        .into_iter()
                        .filter(|v| !v.is_nan())
                        .fold(<$t>::INFINITY, <$t>::min);
                    let hi = corners_hi
                        .into_iter()
                        .filter(|v| !v.is_nan())
                        .fold(<$t>::NEG_INFINITY, <$t>::max);
                    return if lo > hi {
                        Self::entire()
                    } else {
                        Self { lo, hi }
                    };
                }
                // One-sided zero divisor: `[0, hi]` or `[lo, 0]`.
                self.mul(rhs.recip())
            }

            /// Certified interval square root.
            ///
            /// Returns `None` when the entire interval is negative (`hi < 0`).
            /// When `lo < 0 <= hi`, clamps the domain to `[0, hi]`.
            #[inline]
            #[must_use]
            pub fn try_sqrt(self) -> Option<Self> {
                if self.hi < 0.0 {
                    return None;
                }
                let lo_clamped = self.lo.max(0.0);
                Some(Self {
                    lo: $sqrt_down(lo_clamped),
                    hi: $sqrt_up(self.hi),
                })
            }

            /// Uncertified exponential estimate wrapped in [`Uncertified`].
            #[inline]
            #[must_use]
            pub fn exp_uncertified(self) -> Uncertified<Self> {
                let lo = $exp_fn(self.lo);
                let hi = $exp_fn(self.hi);
                Uncertified::new(Self {
                    lo: if lo.is_nan() { 0.0 } else { lo },
                    hi: if hi.is_nan() { <$t>::INFINITY } else { hi },
                })
            }

            /// Uncertified natural logarithm estimate wrapped in [`Uncertified`].
            /// Returns `None` when `hi <= 0`.
            #[inline]
            #[must_use]
            pub fn ln_uncertified(self) -> Option<Uncertified<Self>> {
                if self.hi <= 0.0 {
                    return None;
                }
                let lo = if self.lo <= 0.0 {
                    <$t>::NEG_INFINITY
                } else {
                    $ln_fn(self.lo)
                };
                let hi = $ln_fn(self.hi);
                Some(Uncertified::new(Self { lo, hi }))
            }

            /// Uncertified sine estimate wrapped in [`Uncertified`].
            #[inline]
            #[must_use]
            pub fn sin_uncertified(self) -> Uncertified<Self> {
                if self.lo == self.hi && self.lo.is_finite() {
                    let v = $sin_fn(self.lo);
                    Uncertified::new(Self::point(v))
                } else {
                    Uncertified::new(Self { lo: -1.0, hi: 1.0 })
                }
            }

            /// Uncertified cosine estimate wrapped in [`Uncertified`].
            #[inline]
            #[must_use]
            pub fn cos_uncertified(self) -> Uncertified<Self> {
                if self.lo == self.hi && self.lo.is_finite() {
                    let v = $cos_fn(self.lo);
                    Uncertified::new(Self::point(v))
                } else {
                    Uncertified::new(Self { lo: -1.0, hi: 1.0 })
                }
            }
        }

        impl Add for Interval<$t> {
            type Output = Self;
            #[inline]
            fn add(self, rhs: Self) -> Self {
                Interval::<$t>::add(self, rhs)
            }
        }

        impl Sub for Interval<$t> {
            type Output = Self;
            #[inline]
            fn sub(self, rhs: Self) -> Self {
                Interval::<$t>::sub(self, rhs)
            }
        }

        impl Mul for Interval<$t> {
            type Output = Self;
            #[inline]
            fn mul(self, rhs: Self) -> Self {
                Interval::<$t>::mul(self, rhs)
            }
        }

        impl Div for Interval<$t> {
            type Output = Self;
            #[inline]
            fn div(self, rhs: Self) -> Self {
                Interval::<$t>::div(self, rhs)
            }
        }

        impl Neg for Interval<$t> {
            type Output = Self;
            #[inline]
            fn neg(self) -> Self {
                Interval::<$t>::neg(self)
            }
        }
    };
}

impl_interval!(
    f64,
    add_down = directed::add_down_f64,
    add_up = directed::add_up_f64,
    mul_down = directed::mul_down_f64,
    mul_up = directed::mul_up_f64,
    div_down = directed::div_down_f64,
    div_up = directed::div_up_f64,
    sqrt_down = directed::sqrt_down_f64,
    sqrt_up = directed::sqrt_up_f64,
    exp_fn = libm::exp,
    ln_fn = libm::log,
    sin_fn = libm::sin,
    cos_fn = libm::cos,
);

impl_interval!(
    f32,
    add_down = directed::add_down_f32,
    add_up = directed::add_up_f32,
    mul_down = directed::mul_down_f32,
    mul_up = directed::mul_up_f32,
    div_down = directed::div_down_f32,
    div_up = directed::div_up_f32,
    sqrt_down = directed::sqrt_down_f32,
    sqrt_up = directed::sqrt_up_f32,
    exp_fn = libm::expf,
    ln_fn = libm::logf,
    sin_fn = libm::sinf,
    cos_fn = libm::cosf,
);
