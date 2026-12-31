//! Classification predicates, sign manipulation, exact scaling, and
//! IEEE 754 ordering for [`BigFloat`].

use core::cmp::Ordering;

use crate::exact::bigint::{cmp_mag, shl_mag};

use super::limbs::has_any_bit_below;
use super::{BigFloat, Kind};

impl BigFloat {
    /// Returns `true` if `self` is `+0` or `-0`.
    #[inline]
    #[must_use]
    pub const fn is_zero(&self) -> bool {
        matches!(self.kind, Kind::Zero { .. })
    }

    /// Returns `true` if `self` is `NaN`.
    #[inline]
    #[must_use]
    pub const fn is_nan(&self) -> bool {
        matches!(self.kind, Kind::Nan)
    }

    /// Returns `true` if `self` is `+∞` or `-∞`.
    #[inline]
    #[must_use]
    pub const fn is_infinite(&self) -> bool {
        matches!(self.kind, Kind::Inf { .. })
    }

    /// Returns `true` if `self` is neither `NaN` nor infinite.
    #[inline]
    #[must_use]
    pub const fn is_finite(&self) -> bool {
        matches!(self.kind, Kind::Zero { .. } | Kind::Finite { .. })
    }

    /// Returns `true` if the sign bit is negative (`-0`, `-∞`, or `< 0`).
    #[inline]
    #[must_use]
    pub const fn is_sign_negative(&self) -> bool {
        match self.kind {
            Kind::Zero { neg } | Kind::Inf { neg } | Kind::Finite { neg, .. } => neg,
            Kind::Nan => false,
        }
    }

    /// Returns `true` if the sign bit is positive (`+0`, `+∞`, or `> 0`).
    #[inline]
    #[must_use]
    pub const fn is_sign_positive(&self) -> bool {
        !self.is_nan() && !self.is_sign_negative()
    }

    /// Binary exponent `exp` where `0.5 <= |self| * 2^(-exp) < 1`, or `None`
    /// for zero, infinity, and `NaN`.
    #[inline]
    #[must_use]
    pub const fn exponent(&self) -> Option<i64> {
        match self.kind {
            Kind::Finite { exp, .. } => Some(exp),
            _ => None,
        }
    }

    /// Returns `true` if `self` is a finite exact mathematical integer.
    #[must_use]
    pub fn is_integer(&self) -> bool {
        match &self.kind {
            Kind::Zero { .. } => true,
            Kind::Inf { .. } | Kind::Nan => false,
            Kind::Finite { sig, exp, .. } => {
                if *exp <= 0 {
                    return false;
                }
                let p = i64::from(self.prec);
                if *exp >= p {
                    return true;
                }
                let frac_bits = (p - *exp) as usize;
                !has_any_bit_below(sig, frac_bits)
            }
        }
    }

    /// Negate `self` (flips the sign bit for zero, finite, and infinity).
    #[must_use]
    pub fn neg_exact(&self) -> Self {
        let kind = match &self.kind {
            Kind::Zero { neg } => Kind::Zero { neg: !neg },
            Kind::Inf { neg } => Kind::Inf { neg: !neg },
            Kind::Nan => Kind::Nan,
            Kind::Finite { neg, sig, exp } => Kind::Finite {
                neg: !neg,
                sig: sig.clone(),
                exp: *exp,
            },
        };
        Self {
            prec: self.prec,
            kind,
        }
    }

    /// Absolute value `|self|` (clears the sign bit).
    #[must_use]
    pub fn abs(&self) -> Self {
        let kind = match &self.kind {
            Kind::Zero { .. } => Kind::Zero { neg: false },
            Kind::Inf { .. } => Kind::Inf { neg: false },
            Kind::Nan => Kind::Nan,
            Kind::Finite { sig, exp, .. } => Kind::Finite {
                neg: false,
                sig: sig.clone(),
                exp: *exp,
            },
        };
        Self {
            prec: self.prec,
            kind,
        }
    }

    /// Copy the sign bit of `sign` onto the magnitude of `self`.
    #[must_use]
    pub fn copysign(&self, sign: &Self) -> Self {
        let neg = sign.is_sign_negative();
        let kind = match &self.kind {
            Kind::Zero { .. } => Kind::Zero { neg },
            Kind::Inf { .. } => Kind::Inf { neg },
            Kind::Nan => Kind::Nan,
            Kind::Finite { sig, exp, .. } => Kind::Finite {
                neg,
                sig: sig.clone(),
                exp: *exp,
            },
        };
        Self {
            prec: self.prec,
            kind,
        }
    }

    /// Exact scaling `self * 2^shift` (no significand rounding).
    #[must_use]
    pub fn mul_pow2(&self, shift: i64) -> Self {
        match &self.kind {
            Kind::Zero { .. } | Kind::Inf { .. } | Kind::Nan => self.clone(),
            Kind::Finite { neg, sig, exp } => {
                let new_exp = exp.saturating_add(shift);
                if new_exp > Self::EMAX {
                    Self::signed_infinity(*neg, self.prec)
                } else if new_exp < Self::EMIN {
                    if new_exp == Self::EMIN - 1 && has_any_bit_below(sig, (self.prec - 1) as usize)
                    {
                        Self {
                            prec: self.prec,
                            kind: Kind::Finite {
                                neg: *neg,
                                sig: shl_mag(&[1], (self.prec - 1) as usize),
                                exp: Self::EMIN,
                            },
                        }
                    } else {
                        Self::signed_zero(*neg, self.prec)
                    }
                } else {
                    Self {
                        prec: self.prec,
                        kind: Kind::Finite {
                            neg: *neg,
                            sig: sig.clone(),
                            exp: new_exp,
                        },
                    }
                }
            }
        }
    }

    /// Exact structural equality including precision, sign of zero, and `NaN`.
    #[must_use]
    pub fn same_bits(&self, other: &Self) -> bool {
        if self.prec != other.prec {
            return false;
        }
        match (&self.kind, &other.kind) {
            (Kind::Nan, Kind::Nan) => true,
            (Kind::Zero { neg: a }, Kind::Zero { neg: b })
            | (Kind::Inf { neg: a }, Kind::Inf { neg: b }) => a == b,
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
            ) => na == nb && ea == eb && sa == sb,
            _ => false,
        }
    }

    /// Compare magnitudes of two finite nonzero values.
    pub(crate) fn cmp_finite_mag(
        sa: &[u32],
        pa: u32,
        ea: i64,
        sb: &[u32],
        pb: u32,
        eb: i64,
    ) -> Ordering {
        ea.cmp(&eb).then_with(|| match pa.cmp(&pb) {
            Ordering::Equal => cmp_mag(sa, sb),
            Ordering::Less => cmp_mag(&shl_mag(sa, (pb - pa) as usize), sb),
            Ordering::Greater => cmp_mag(sa, &shl_mag(sb, (pa - pb) as usize)),
        })
    }
}

impl PartialEq for BigFloat {
    fn eq(&self, other: &Self) -> bool {
        self.partial_cmp(other) == Some(Ordering::Equal)
    }
}

impl PartialOrd for BigFloat {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        if self.is_nan() || other.is_nan() {
            return None;
        }
        match (&self.kind, &other.kind) {
            (Kind::Zero { .. }, Kind::Zero { .. }) => Some(Ordering::Equal),
            (Kind::Zero { .. }, Kind::Inf { neg } | Kind::Finite { neg, .. })
            | (Kind::Finite { .. }, Kind::Inf { neg }) => Some(if *neg {
                Ordering::Greater
            } else {
                Ordering::Less
            }),
            (Kind::Inf { neg } | Kind::Finite { neg, .. }, Kind::Zero { .. })
            | (Kind::Inf { neg }, Kind::Finite { .. }) => Some(if *neg {
                Ordering::Less
            } else {
                Ordering::Greater
            }),
            (Kind::Inf { neg: a }, Kind::Inf { neg: b }) => Some(b.cmp(a)),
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
                if na != nb {
                    return Some(if *na {
                        Ordering::Less
                    } else {
                        Ordering::Greater
                    });
                }
                let mag_ord = Self::cmp_finite_mag(sa, self.prec, *ea, sb, other.prec, *eb);
                Some(if *na { mag_ord.reverse() } else { mag_ord })
            }
            _ => None,
        }
    }
}
