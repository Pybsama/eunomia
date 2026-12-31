//! Multi-factor exponent-carried products with IEEE zero/nonfinite semantics
//! and normal-range fast-path fallback.

use crate::ops::carried::{is_negative_sign, CarriedFinite};
use crate::traits::power::saturates;
use crate::FloatElement;

#[derive(Clone, Copy, Debug, PartialEq)]
enum ProductState<T> {
    Finite(CarriedFinite<T>),
    Zero { negative: bool },
    Infinite { negative: bool },
    Nan,
    ExponentOverflow,
}

/// Allocation-free multi-factor product accumulator with checked `i64` binary
/// exponent carry and explicit zero, sign-parity, and nonfinite semantics.
///
/// # Semantics
///
/// - **Zero exponent (`exp = 0`)**: every factor `(base, 0)` evaluates to `+1`
///   (matching [`FloatElement::powu`] and IEEE 754 `pown`), even when `base` is
///   `±0`, `±∞`, or `NaN`.
/// - **Exact zero**: any zero factor with `exp ≥ 1` drives a finite product to
///   signed zero regardless of sibling overflow or factor ordering, preserving
///   sign parity (`(-0)^odd = -0`, `(-0)^even = +0`, odd-order negative factors
///   flip the sign). Combining an exact zero with `±∞` or `NaN` yields `NaN`.
/// - **Nonfinite inputs**: `NaN` (with `exp ≥ 1`) is absorbing. `±∞` (with
///   `exp ≥ 1`) preserves sign parity against finite nonzero factors (even if
///   the uncarried finite factor would underflow) and yields `NaN` when
///   combined with exact zero or `NaN`.
/// - **Exponent range**: finite exponents accumulate in checked `i64`. Every
///   admitted `FloatElement` factor raised to `u32` contributes at most
///   `1074 · (2^32 − 1) ≈ 4.61 × 10^12 ≪ i64::MAX`. If an extreme accumulation
///   exceeds `i64::MIN..=i64::MAX`, [`try_to_value`](Self::try_to_value)
///   returns `None` and [`to_value`](Self::to_value) returns `NaN` rather than
///   silently saturating.
/// - **Final rounding**: finite nonzero results scale into `T` once via
///   [`CarriedFinite::to_value`]; non-dyadic factors retain `T`-precision
///   rounding from the multiplication schedule.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CarriedProduct<T> {
    state: ProductState<T>,
}

impl<T: FloatElement> CarriedProduct<T> {
    /// The multiplicative identity `+1`.
    #[inline(always)]
    #[must_use]
    pub fn one() -> Self {
        Self {
            state: ProductState::Finite(CarriedFinite::one()),
        }
    }

    /// Initialize a product from a single scalar factor `value`.
    #[inline]
    #[must_use]
    pub fn from_scalar(value: T) -> Self {
        let state = if value.is_nan() {
            ProductState::Nan
        } else if !value.is_finite() {
            ProductState::Infinite {
                negative: is_negative_sign(value),
            }
        } else if let Some(carried) = CarriedFinite::from_finite(value) {
            ProductState::Finite(carried)
        } else {
            ProductState::Zero {
                negative: is_negative_sign(value),
            }
        };
        Self { state }
    }

    /// Initialize a product from an already-normalized [`CarriedFinite`].
    #[inline(always)]
    #[must_use]
    pub const fn from_carried(carried: CarriedFinite<T>) -> Self {
        Self {
            state: ProductState::Finite(carried),
        }
    }

    /// Multiply `self` by a scalar factor `value`.
    #[inline]
    #[must_use]
    pub fn mul_scalar(self, value: T) -> Self {
        self.mul_powu(value, 1)
    }

    /// Multiply `self` by an already-normalized [`CarriedFinite`].
    #[inline]
    #[must_use]
    pub fn mul_carried(self, factor: CarriedFinite<T>) -> Self {
        let state = match self.state {
            ProductState::Finite(acc) => match acc.checked_mul(factor) {
                Some(next) => ProductState::Finite(next),
                None => ProductState::ExponentOverflow,
            },
            ProductState::Zero { negative } => ProductState::Zero {
                negative: negative ^ factor.is_sign_negative(),
            },
            ProductState::Infinite { negative } => ProductState::Infinite {
                negative: negative ^ factor.is_sign_negative(),
            },
            ProductState::Nan => ProductState::Nan,
            ProductState::ExponentOverflow => ProductState::ExponentOverflow,
        };
        Self { state }
    }

    /// Multiply `self` by `base^exp` for any `u32` exponent `exp`.
    #[inline]
    #[must_use]
    pub fn mul_powu(self, base: T, exp: u32) -> Self {
        if exp == 0 {
            return self;
        }
        let state = match self.state {
            ProductState::Zero { negative } => match exact_zero_factor(negative, base, exp) {
                Some(negative) => ProductState::Zero { negative },
                None => ProductState::Nan,
            },
            ProductState::Nan => ProductState::Nan,
            ProductState::ExponentOverflow => {
                if base.is_nan() {
                    ProductState::Nan
                } else {
                    ProductState::ExponentOverflow
                }
            }
            ProductState::Infinite { negative } => {
                if base.is_nan() || base == T::ZERO {
                    ProductState::Nan
                } else {
                    ProductState::Infinite {
                        negative: negative ^ factor_negative(base, exp),
                    }
                }
            }
            ProductState::Finite(acc) => {
                if base.is_nan() {
                    ProductState::Nan
                } else if !base.is_finite() {
                    ProductState::Infinite {
                        negative: acc.is_sign_negative() ^ factor_negative(base, exp),
                    }
                } else if base == T::ZERO {
                    ProductState::Zero {
                        negative: acc.is_sign_negative() ^ factor_negative(base, exp),
                    }
                } else if let Some(carried_base) = CarriedFinite::from_finite(base) {
                    match acc.checked_mul_powu(carried_base, exp) {
                        Some(next) => ProductState::Finite(next),
                        None => ProductState::ExponentOverflow,
                    }
                } else {
                    ProductState::Zero {
                        negative: acc.is_sign_negative() ^ factor_negative(base, exp),
                    }
                }
            }
        };
        Self { state }
    }

    /// Convert the accumulated product into `T`, returning `None` if the checked
    /// `i64` binary exponent range was exceeded.
    #[inline]
    #[must_use]
    pub fn try_to_value(self) -> Option<T> {
        match self.state {
            ProductState::Finite(acc) => Some(acc.to_value()),
            ProductState::Zero { negative } => Some(signed_zero(negative)),
            ProductState::Infinite { negative } => Some(signed_infinity(negative)),
            ProductState::Nan => Some(T::NAN),
            ProductState::ExponentOverflow => None,
        }
    }

    /// Convert the accumulated product into `T`, returning `NaN` if the checked
    /// `i64` binary exponent range was exceeded.
    #[inline]
    #[must_use]
    pub fn to_value(self) -> T {
        self.try_to_value().unwrap_or(T::NAN)
    }
}

/// Evaluate `scale · ∏ (base_i ^ exp_i)` without intermediate overflow,
/// underflow, or subnormal rounding when the final product is representable.
///
/// Uses an allocation-free fast path guarded by [`FloatElement::is_normal`] so
/// ordinary normal-range workloads execute direct [`FloatElement::powu`] and
/// native multiplication without entering exponent-carried scaling. As soon as
/// `scale`, any factor power, or any partial product leaves the unclamped
/// normal range, evaluation hands off in-place to [`CarriedProduct`] on a cold
/// path without re-iterating earlier terms.
///
/// See [`CarriedProduct`] for the exact zero, sign-parity, nonfinite,
/// exponent-range, and final-rounding contracts.
///
/// # Examples
///
/// ```
/// use eunomia::carried_power_product;
///
/// let n = (1_u32 << 30) - 1;
/// let unit = carried_power_product(1.0_f64, [(2.0_f64.powi(100), n), (2.0_f64.powi(-100), n)]);
/// assert_eq!(unit, 1.0);
///
/// // Recovers exact value even when c^2 would round to a binary64 subnormal.
/// let rate = carried_power_product(2.0_f64.powi(1000), [(3.0 * 2.0_f64.powi(-539), 2)]);
/// assert_eq!(rate, 9.0 * 2.0_f64.powi(-78));
/// ```
#[inline]
#[must_use]
pub fn carried_power_product<T, I>(scale: T, terms: I) -> T
where
    T: FloatElement,
    I: IntoIterator<Item = (T, u32)>,
{
    let mut iter = terms.into_iter();
    if !is_unclamped_normal(scale) {
        if scale == T::ZERO {
            return carried_power_product_zero_tail(is_negative_sign(scale), iter);
        }
        return carried_power_product_scale_cold(scale, iter);
    }
    let mut acc = scale;
    while let Some((base, exp)) = iter.next() {
        if exp == 0 {
            continue;
        }
        let power = base.powu(exp);
        let next = acc * power;
        if !(is_unclamped_normal(power) & is_unclamped_normal(next)) {
            // acc is known normal. An exact-zero base needs only sign and
            // nonfinite classification for the remaining factors; do not
            // normalize acc or evaluate further powers.
            if base == T::ZERO {
                return carried_power_product_zero_tail(
                    is_negative_sign(acc) ^ factor_negative(base, exp),
                    iter,
                );
            }
            return carried_power_product_handoff(acc, base, exp, iter);
        }
        acc = next;
    }
    acc
}

/// Sign of an unsigned power, including an exact-zero base.
#[inline(always)]
fn factor_negative<T: FloatElement>(base: T, exp: u32) -> bool {
    exp & 1 != 0 && is_negative_sign(base)
}

/// Update an established exact-zero product without evaluating a power.
/// An actual nonfinite factor makes the result NaN, but exponent zero is +1.
#[inline(always)]
fn exact_zero_factor<T: FloatElement>(negative: bool, base: T, exp: u32) -> Option<bool> {
    if exp == 0 {
        Some(negative)
    } else if base.is_finite() {
        Some(negative ^ factor_negative(base, exp))
    } else {
        None
    }
}

#[inline]
fn carried_power_product_zero_tail<T, I>(negative: bool, iter: I) -> T
where
    T: FloatElement,
    I: Iterator<Item = (T, u32)>,
{
    // Preserve single-pass iterator consumption even if NaN is established.
    let sign = iter.fold(Some(negative), |sign, (base, exp)| {
        sign.and_then(|negative| exact_zero_factor(negative, base, exp))
    });
    sign.map_or(T::NAN, signed_zero::<T>)
}

#[cold]
#[inline(never)]
fn carried_power_product_scale_cold<T, I>(scale: T, iter: I) -> T
where
    T: FloatElement,
    I: Iterator<Item = (T, u32)>,
{
    carried_power_product_cold(CarriedProduct::from_scalar(scale), iter)
}

#[cold]
#[inline(never)]
fn carried_power_product_handoff<T, I>(acc: T, base: T, exp: u32, iter: I) -> T
where
    T: FloatElement,
    I: Iterator<Item = (T, u32)>,
{
    let carried = CarriedProduct::from_scalar(acc).mul_powu(base, exp);
    carried_power_product_cold(carried, iter)
}

#[cold]
#[inline(never)]
fn carried_power_product_cold<T, I>(mut acc: CarriedProduct<T>, iter: I) -> T
where
    T: FloatElement,
    I: Iterator<Item = (T, u32)>,
{
    for (base, exp) in iter {
        acc = acc.mul_powu(base, exp);
    }
    acc.to_value()
}

/// Whether `value` is in the format's normal range and not clamped to the
/// maximum finite magnitude of a finite-only format.
///
/// For IEEE formats with infinity (`f32`, `f64`, `F32`, `F64`, `F16`, `Bf16`,
/// `Bf8`, `DoubleWord`), `saturates` constant-folds to `false`.
#[inline(always)]
fn is_unclamped_normal<T: FloatElement>(value: T) -> bool {
    value.is_normal() && !saturates(value)
}

#[inline(always)]
fn signed_zero<T: FloatElement>(negative: bool) -> T {
    if negative {
        T::from_f32(-0.0)
    } else {
        T::ZERO
    }
}

#[inline(always)]
fn signed_infinity<T: FloatElement>(negative: bool) -> T {
    if negative {
        T::from_f32(f32::NEG_INFINITY)
    } else {
        T::INFINITY
    }
}
