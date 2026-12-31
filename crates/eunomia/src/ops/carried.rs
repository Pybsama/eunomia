//! Exponent-carried finite values with checked `i64` binary exponents.
//!
//! Keeps intermediate multiplications in normalized `[1, 2)` significands with a
//! checked `i64` binary exponent so multi-factor products do not lose precision
//! to intermediate subnormal rounding or overflow/underflow before final scaling.

use crate::traits::power::try_square_and_multiply;
use crate::FloatElement;

/// A finite nonzero floating-point value represented as `significand · 2^exponent`
/// with `|significand| ∈ [1, 2)` and a checked `i64` binary exponent.
///
/// The significand carries the value's sign; every product renormalizes by at
/// most one exact power-of-two shift so intermediate values never leave the
/// normal range of `T`.
///
/// # Rounding and exponent range
///
/// - Normalizing a finite nonzero `T` via [`from_finite`](Self::from_finite) or
///   [`from_scaled`](Self::from_scaled) is exact for both normal and subnormal
///   inputs.
/// - Each [`checked_mul`](Self::checked_mul) performs one normal-range
///   multiplication in `T` (relative error at most `u`, the unit roundoff of
///   `T`) plus an exact power-of-two renormalization. Multi-factor products of
///   non-dyadic values retain the accumulated `T`-precision rounding of their
///   multiplication schedule rather than arbitrary-precision exact rounding.
/// - Binary exponents accumulate with checked `i64` arithmetic; operations
///   return `None` rather than saturating if the carried exponent leaves
///   `i64::MIN..=i64::MAX`.
/// - Converting back via [`to_value`](Self::to_value) is exact for normal
///   results, performs one rounding into `T` for subnormal results, and follows
///   `T`'s overflow/underflow rules (signed infinity or finite-only saturation,
///   signed zero) outside `T`'s representable range.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CarriedFinite<T> {
    significand: T,
    exponent: i64,
}

impl<T: FloatElement> CarriedFinite<T> {
    /// The multiplicative identity `1 · 2^0`.
    #[inline(always)]
    #[must_use]
    pub fn one() -> Self {
        Self {
            significand: T::ONE,
            exponent: 0,
        }
    }

    /// Normalize a finite nonzero `value` into `significand · 2^exponent`.
    ///
    /// Returns `None` for `±0`, `±∞`, and `NaN`. Subnormal inputs are
    /// normalized without rounding.
    #[inline]
    #[must_use]
    pub fn from_finite(value: T) -> Option<Self> {
        let exponent = value.binary_exponent()?;
        Some(Self {
            significand: value.scale_binary(-exponent),
            exponent: i64::from(exponent),
        })
    }

    /// Normalize `value · 2^scale_exponent` with checked `i64` exponent addition.
    ///
    /// Returns `None` if `value` is zero or nonfinite, or if the combined binary
    /// exponent overflows `i64`.
    #[inline]
    #[must_use]
    pub fn from_scaled(value: T, scale_exponent: i64) -> Option<Self> {
        let base_exponent = value.binary_exponent()?;
        let exponent = i64::from(base_exponent).checked_add(scale_exponent)?;
        Some(Self {
            significand: value.scale_binary(-base_exponent),
            exponent,
        })
    }

    /// Construct from an already-normalized significand (`|significand| ∈ [1, 2)`)
    /// and exponent.
    #[inline(always)]
    pub(crate) fn from_normalized(significand: T, exponent: i64) -> Self {
        Self {
            significand,
            exponent,
        }
    }

    /// The normalized signed significand, with magnitude in `[1, 2)`.
    #[inline(always)]
    #[must_use]
    pub const fn significand(self) -> T {
        self.significand
    }

    /// The carried binary exponent.
    #[inline(always)]
    #[must_use]
    pub const fn exponent(self) -> i64 {
        self.exponent
    }

    /// Whether the carried value carries a negative sign bit.
    #[inline(always)]
    #[must_use]
    pub fn is_sign_negative(self) -> bool {
        is_negative_sign(self.significand)
    }

    /// Checked product of two carried finite values.
    ///
    /// Returns `None` only if the renormalized binary exponent leaves
    /// `i64::MIN..=i64::MAX`.
    #[inline(always)]
    #[must_use]
    pub fn checked_mul(self, other: Self) -> Option<Self> {
        let product = self.significand * other.significand;
        // Magnitudes in `[1, 2)` multiply to `[1, 4)`: finite, nonzero,
        // binary exponent in `{-1, 0, 1}` (`-1` only for `DoubleWord` below 1).
        let carry = product.binary_exponent()?;
        let sum = i128::from(self.exponent) + i128::from(other.exponent) + i128::from(carry);
        let exponent = i64::try_from(sum).ok()?;
        Some(Self {
            significand: product.scale_binary(-carry),
            exponent,
        })
    }

    /// Raise `self` to an unsigned `u32` exponent using the shared
    /// square-and-multiply schedule.
    ///
    /// `exp = 0` returns `Some(Self::one())`. Returns `None` only if the carried
    /// exponent overflows `i64`.
    #[inline]
    #[must_use]
    pub fn checked_powu(self, exp: u32) -> Option<Self> {
        match exp {
            0 => Some(Self::one()),
            1 => Some(self),
            _ => try_square_and_multiply(self, exp, Self::one(), Self::checked_mul),
        }
    }

    /// Multiply `self` by `base^exp` with checked `i64` exponent arithmetic.
    #[inline]
    #[must_use]
    pub fn checked_mul_powu(self, base: Self, exp: u32) -> Option<Self> {
        match exp {
            0 => Some(self),
            1 => self.checked_mul(base),
            _ => self.checked_mul(base.checked_powu(exp)?),
        }
    }

    /// Scale `self` back into `T` in a single [`FloatElement::scale_binary`] step.
    #[inline]
    #[must_use]
    pub fn to_value(self) -> T {
        self.significand
            .scale_binary(clamp_exponent_to_i32(self.exponent))
    }
}

/// Clamp a carried `i64` binary exponent to `i32` for final [`FloatElement::scale_binary`].
#[inline(always)]
pub(crate) fn clamp_exponent_to_i32(exponent: i64) -> i32 {
    exponent.clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32
}

/// Sign bit test for non-NaN `FloatElement` values (including signed zero).
///
/// All shipped reduced formats widen to binary64 without losing the sign;
/// `DoubleWord` exposes its leading word (the word its `signum` also uses).
/// This avoids evaluating a signum, which redundantly classifies NaN on
/// inputs already admitted by the carried product.
#[inline(always)]
pub(crate) fn is_negative_sign<T: FloatElement>(value: T) -> bool {
    value.to_f64().is_sign_negative()
}
