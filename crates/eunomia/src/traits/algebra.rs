//! Generic algebraic field traits ([`Field`] and [`OrderedField`]).
//!
//! These unsealed traits let generic solvers and verification oracles (such as
//! Gaussian elimination or polynomial evaluation) instantiate uniformly over
//! hardware floats, [`DoubleWord`](crate::DoubleWord), complex numbers, and
//! arbitrary-precision [`Rational`](crate::Rational) without requiring
//! floating-point transcendentals or `Copy`.

use core::fmt::Debug;
use core::ops::{Add, Div, Mul, Neg, Sub};

/// A mathematical field supporting exact or approximate `+`, `-`, `*`, `/`,
/// and negation.
pub trait Field:
    Clone
    + PartialEq
    + Debug
    + Add<Output = Self>
    + Sub<Output = Self>
    + Mul<Output = Self>
    + Div<Output = Self>
    + Neg<Output = Self>
{
    /// Additive identity `0`.
    fn zero() -> Self;

    /// Multiplicative identity `1`.
    fn one() -> Self;

    /// Returns `true` if `self` equals zero.
    fn is_zero(&self) -> bool {
        *self == Self::zero()
    }

    /// Multiplicative inverse `1 / self`.
    fn recip(self) -> Self {
        Self::one() / self
    }

    /// Embed a signed 64-bit integer into the field.
    fn from_i64(n: i64) -> Self;
}

/// A totally or partially ordered field with magnitude [`OrderedField::abs`].
pub trait OrderedField: Field + PartialOrd {
    /// Absolute value `|self|`.
    fn abs(self) -> Self {
        if self < Self::zero() {
            -self
        } else {
            self
        }
    }
}
