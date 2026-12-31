//! Arbitrary-precision binary floating-point scalar ([`BigFloat`]) and its
//! correctly rounded [`Complex<BigFloat>`](crate::Complex) arithmetic layer.
//!
//! Pure `#![no_std]` + `alloc` implementation with zero external dependencies.
//! Every [`BigFloat`] carries a runtime significand precision `p >= 2` (in bits)
//! and follows IEEE 754 / GNU MPFR round-to-nearest-even semantics with signed
//! zeros, signed infinities, quiet NaN, and a wide `i64` exponent range.
//!
//! Complex arithmetic over [`Complex<BigFloat>`](crate::Complex) implements the
//! GNU MPC / C99 Annex G contract: shared runtime precision, correctly rounded
//! field operations and elementary functions, and Annex G branch cuts and
//! signed-zero conventions.

use alloc::vec;
use alloc::vec::Vec;

use crate::exact::bigint::{dyadic_to_f64, shl_mag, shr_mag};
use crate::exact::{BigInt, Rational};

mod arith;
mod complex_core;
mod complex_exp_ln;
mod complex_inv_hyp;
mod complex_inv_trig;
pub(crate) mod complex_ops;
mod complex_pow;
mod complex_sqrt;
mod complex_trig;
mod consts;
mod exp_ln;
mod hex;
mod hyperbolic;
pub(crate) mod limbs;
mod order;
mod trig;

use limbs::{add_u32, bit_len, div_rem_fast, get_bit, has_any_bit_below, trim};

/// Internal value classification for [`BigFloat`].
#[derive(Clone, Debug)]
pub(crate) enum Kind {
    Zero {
        neg: bool,
    },
    Inf {
        neg: bool,
    },
    Nan,
    /// Normalized finite nonzero value `(-1)^neg * (sig / 2^prec) * 2^exp`,
    /// where `bit_len(&sig) == prec`.
    Finite {
        neg: bool,
        sig: Vec<u32>,
        exp: i64,
    },
}

/// An arbitrary-precision binary floating-point real scalar with runtime
/// significand precision.
///
/// Representation invariant for finite nonzero values:
/// - `prec >= MIN_PRECISION` (`2`).
/// - `sig` holds `prec` significant bits (`2^(prec - 1) <= sig < 2^prec`) in
///   little-endian base `2^32` with no trailing zero limbs.
/// - The represented real value is `(-1)^neg * sig * 2^(exp - prec)`, matching
///   GNU MPFR's exponent convention (`0.5 <= |x| * 2^(-exp) < 1`).
#[derive(Clone, Debug)]
pub struct BigFloat {
    pub(crate) prec: u32,
    pub(crate) kind: Kind,
}

impl Default for BigFloat {
    fn default() -> Self {
        Self::zero(Self::DEFAULT_PRECISION)
    }
}

impl BigFloat {
    /// Minimum supported significand precision in bits (matches `MPFR_PREC_MIN`).
    pub const MIN_PRECISION: u32 = 2;
    /// Default precision used by [`Default::default`] (`53` bits, binary64).
    pub const DEFAULT_PRECISION: u32 = 53;
    /// Minimum representable binary exponent (`-2^30 + 1`, matching GNU MPFR default `emin`).
    pub const EMIN: i64 = -(1_i64 << 30) + 1;
    /// Maximum representable binary exponent (`2^30 - 1`, matching GNU MPFR default `emax`).
    pub const EMAX: i64 = (1_i64 << 30) - 1;

    #[inline]
    pub(crate) fn clamp_prec(prec: u32) -> u32 {
        prec.max(Self::MIN_PRECISION)
    }

    /// Positive zero `+0` at precision `prec`.
    #[inline]
    #[must_use]
    pub const fn zero(prec: u32) -> Self {
        let p = if prec < Self::MIN_PRECISION {
            Self::MIN_PRECISION
        } else {
            prec
        };
        Self {
            prec: p,
            kind: Kind::Zero { neg: false },
        }
    }

    /// Negative zero `-0` at precision `prec`.
    #[inline]
    #[must_use]
    pub const fn neg_zero(prec: u32) -> Self {
        let p = if prec < Self::MIN_PRECISION {
            Self::MIN_PRECISION
        } else {
            prec
        };
        Self {
            prec: p,
            kind: Kind::Zero { neg: true },
        }
    }

    /// Signed zero `±0` at precision `prec`.
    #[inline]
    #[must_use]
    pub const fn signed_zero(neg: bool, prec: u32) -> Self {
        if neg {
            Self::neg_zero(prec)
        } else {
            Self::zero(prec)
        }
    }

    /// Multiplicative identity `1` at precision `prec`.
    #[must_use]
    pub fn one(prec: u32) -> Self {
        let p = Self::clamp_prec(prec);
        Self {
            prec: p,
            kind: Kind::Finite {
                neg: false,
                sig: shl_mag(&[1], (p - 1) as usize),
                exp: 1,
            },
        }
    }

    /// Positive infinity `+∞` at precision `prec`.
    #[inline]
    #[must_use]
    pub const fn infinity(prec: u32) -> Self {
        let p = if prec < Self::MIN_PRECISION {
            Self::MIN_PRECISION
        } else {
            prec
        };
        Self {
            prec: p,
            kind: Kind::Inf { neg: false },
        }
    }

    /// Negative infinity `-∞` at precision `prec`.
    #[inline]
    #[must_use]
    pub const fn neg_infinity(prec: u32) -> Self {
        let p = if prec < Self::MIN_PRECISION {
            Self::MIN_PRECISION
        } else {
            prec
        };
        Self {
            prec: p,
            kind: Kind::Inf { neg: true },
        }
    }

    /// Signed infinity `±∞` at precision `prec`.
    #[inline]
    #[must_use]
    pub const fn signed_infinity(neg: bool, prec: u32) -> Self {
        if neg {
            Self::neg_infinity(prec)
        } else {
            Self::infinity(prec)
        }
    }

    /// Quiet `NaN` at precision `prec`.
    #[inline]
    #[must_use]
    pub const fn nan(prec: u32) -> Self {
        let p = if prec < Self::MIN_PRECISION {
            Self::MIN_PRECISION
        } else {
            prec
        };
        Self {
            prec: p,
            kind: Kind::Nan,
        }
    }

    /// Construct from an `f64`, rounding to nearest ties-to-even at precision `prec`.
    #[must_use]
    pub fn from_f64(val: f64, prec: u32) -> Self {
        let p = Self::clamp_prec(prec);
        if val.is_nan() {
            return Self::nan(p);
        }
        let bits = val.to_bits();
        let neg = (bits >> 63) != 0;
        let exp_bits = ((bits >> 52) & 0x7ff) as i64;
        let frac = bits & ((1_u64 << 52) - 1);
        if exp_bits == 0x7ff {
            return Self::signed_infinity(neg, p);
        }
        if exp_bits == 0 && frac == 0 {
            return Self::signed_zero(neg, p);
        }
        let (sig64, exp2) = if exp_bits == 0 {
            (frac, -1074_i64)
        } else {
            ((1_u64 << 52) | frac, exp_bits - 1023 - 52)
        };
        let mag = trim(vec![sig64 as u32, (sig64 >> 32) as u32]);
        Self::round_dyadic(neg, &mag, exp2, p, false)
    }

    /// Construct from a signed 64-bit integer, rounding to precision `prec`.
    #[must_use]
    pub fn from_i64(val: i64, prec: u32) -> Self {
        let p = Self::clamp_prec(prec);
        if val == 0 {
            return Self::zero(p);
        }
        let neg = val < 0;
        let mag_u = val.unsigned_abs();
        let mag = trim(vec![mag_u as u32, (mag_u >> 32) as u32]);
        Self::round_dyadic(neg, &mag, 0, p, false)
    }

    /// Construct from an unsigned 64-bit integer, rounding to precision `prec`.
    #[must_use]
    pub fn from_u64(val: u64, prec: u32) -> Self {
        let p = Self::clamp_prec(prec);
        if val == 0 {
            return Self::zero(p);
        }
        let mag = trim(vec![val as u32, (val >> 32) as u32]);
        Self::round_dyadic(false, &mag, 0, p, false)
    }

    /// Construct from an exact [`BigInt`], rounding to precision `prec`.
    #[must_use]
    pub fn from_bigint(val: &BigInt, prec: u32) -> Self {
        let p = Self::clamp_prec(prec);
        if val.is_zero() {
            return Self::zero(p);
        }
        Self::round_dyadic(val.is_negative(), val.mag_limbs(), 0, p, false)
    }

    /// Construct from an exact [`Rational`], rounding once to precision `prec`.
    #[must_use]
    pub fn from_rational(val: &Rational, prec: u32) -> Self {
        let p = Self::clamp_prec(prec);
        if val.is_zero() {
            return Self::zero(p);
        }
        let neg = val.numer().is_negative();
        let num = val.numer().mag_limbs();
        let den = val.denom().mag_limbs();
        let nb = bit_len(num) as i64;
        let db = bit_len(den) as i64;
        let shift = (i64::from(p) + 2 + db - nb).max(0) as usize;
        let scaled = shl_mag(num, shift);
        let (q, r) = div_rem_fast(&scaled, den);
        Self::round_dyadic(neg, &q, -(shift as i64), p, !r.is_empty())
    }

    /// Round exact (or sticky-tailed) dyadic `(-1)^neg * (mag + eps) * 2^exp2`
    /// to precision `prec` using round-to-nearest ties-to-even.
    pub(crate) fn round_dyadic(
        neg: bool,
        mag: &[u32],
        exp2: i64,
        prec: u32,
        sticky_below: bool,
    ) -> Self {
        let p = Self::clamp_prec(prec);
        let bits = bit_len(mag);
        if bits == 0 {
            return Self::signed_zero(neg, p);
        }
        let mut exp = exp2.saturating_add(bits as i64);
        let p_usize = p as usize;
        let sig = if bits <= p_usize {
            shl_mag(mag, p_usize - bits)
        } else {
            let shift = bits - p_usize;
            let mut q = shr_mag(mag, shift);
            let half = get_bit(mag, shift - 1);
            if half {
                let tail = sticky_below || has_any_bit_below(mag, shift - 1);
                let odd = q.first().is_some_and(|&w| (w & 1) != 0);
                if tail || odd {
                    q = add_u32(&q, 1);
                    if bit_len(&q) > p_usize {
                        q = shr_mag(&q, 1);
                        exp = exp.saturating_add(1);
                    }
                }
            }
            q
        };
        if exp > Self::EMAX {
            return Self::signed_infinity(neg, p);
        }
        if exp < Self::EMIN {
            return Self::signed_zero(neg, p);
        }
        Self {
            prec: p,
            kind: Kind::Finite { neg, sig, exp },
        }
    }

    /// Significand precision of `self` in bits.
    #[inline]
    #[must_use]
    pub const fn precision(&self) -> u32 {
        self.prec
    }

    /// Round `self` to a new precision `prec` (round-to-nearest ties-to-even).
    #[must_use]
    pub fn to_precision(&self, prec: u32) -> Self {
        let p = Self::clamp_prec(prec);
        match &self.kind {
            Kind::Zero { neg } => Self::signed_zero(*neg, p),
            Kind::Inf { neg } => Self::signed_infinity(*neg, p),
            Kind::Nan => Self::nan(p),
            Kind::Finite { neg, sig, exp } => {
                if p == self.prec {
                    self.clone()
                } else {
                    Self::round_dyadic(*neg, sig, *exp - i64::from(self.prec), p, false)
                }
            }
        }
    }

    /// Convert `self` to `f64`, rounding to nearest ties-to-even.
    #[must_use]
    pub fn to_f64(&self) -> f64 {
        match &self.kind {
            Kind::Zero { neg } => {
                if *neg {
                    -0.0
                } else {
                    0.0
                }
            }
            Kind::Inf { neg } => {
                if *neg {
                    f64::NEG_INFINITY
                } else {
                    f64::INFINITY
                }
            }
            Kind::Nan => f64::NAN,
            Kind::Finite { neg, sig, exp } => {
                if *exp > 1025 {
                    return if *neg {
                        f64::NEG_INFINITY
                    } else {
                        f64::INFINITY
                    };
                }
                if *exp < -1076 {
                    return if *neg { -0.0 } else { 0.0 };
                }
                let exp2 = (*exp - i64::from(self.prec))
                    .clamp(i64::from(i32::MIN), i64::from(i32::MAX))
                    as i32;
                dyadic_to_f64(*neg, sig, exp2)
            }
        }
    }
}
