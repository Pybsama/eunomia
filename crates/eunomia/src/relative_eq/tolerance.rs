//! Unified tolerance vocabulary (`Tol`, `CloseTolerance`) and core comparison
//! helpers behind [`assert_close!`](crate::assert_close!) and
//! [`assert_slice_close!`](crate::assert_slice_close!).
//!
//! Covers the tolerance semantics collected in `ryancinsight/eunomia#326`:
//! absolute, blended relative/absolute (OR), `c·ε·(floor + |expected|)`,
//! operation-count `k·ε`, and IEEE-754 ULP distance, with optional `NaN == NaN`.

use core::fmt;

/// Tolerance specification for [`assert_close!`](crate::assert_close!) and
/// [`assert_slice_close!`](crate::assert_slice_close!).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Tol {
    /// Absolute difference bound: `|got - want| <= tol`.
    Abs(f64),
    /// Blended absolute or relative bound: `|got - want| <= abs || |got - want| <= rel * max(|got|, |want|)`.
    Rel {
        /// Absolute floor term.
        abs: f64,
        /// Relative factor.
        rel: f64,
    },
    /// Epsilon-scaled bound: `|got - want| <= c * ε * (floor + |want|)`.
    EpsScaled {
        /// Multiplier on the type's machine epsilon.
        c: f64,
        /// Additive floor inside the scale factor (`1.0` for `1 + |want|`).
        floor: f64,
    },
    /// Monotonic IEEE-754 ULP distance bound.
    Ulps(u64),
    /// Operation-count bound: `|got - want| <= k * ε`.
    OpCount(u64),
}

impl Tol {
    /// Absolute difference tolerance `|got - want| <= tol`.
    #[inline]
    #[must_use]
    pub const fn abs(tol: f64) -> Self {
        Self::Abs(tol)
    }

    /// Blended OR tolerance with absolute floor `abs` and relative factor `rel`.
    #[inline]
    #[must_use]
    pub const fn rel(abs: f64, rel: f64) -> Self {
        Self::Rel { abs, rel }
    }

    /// Epsilon-scaled tolerance `c * ε * (1 + |want|)`.
    #[inline]
    #[must_use]
    pub const fn eps_scaled(c: f64) -> Self {
        Self::EpsScaled { c, floor: 1.0 }
    }

    /// Epsilon-scaled tolerance `c * ε * (floor + |want|)`.
    #[inline]
    #[must_use]
    pub const fn eps_floor(c: f64, floor: f64) -> Self {
        Self::EpsScaled { c, floor }
    }

    /// ULP distance tolerance.
    #[inline]
    #[must_use]
    pub const fn ulps(n: u64) -> Self {
        Self::Ulps(n)
    }

    /// Operation-count tolerance `k * ε`.
    #[inline]
    #[must_use]
    pub const fn op_count(k: u64) -> Self {
        Self::OpCount(k)
    }

    /// Return a [`CloseTolerance`] treating `NaN` vs `NaN` as equal.
    #[inline]
    #[must_use]
    pub const fn with_nan_equal(self) -> CloseTolerance {
        CloseTolerance {
            tol: self,
            nan_equal: true,
        }
    }
}

/// A [`Tol`] paired with a NaN-equality policy.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CloseTolerance {
    /// Tolerance rule.
    pub tol: Tol,
    /// When `true`, `NaN` matches `NaN` (useful for IEEE/libm differentials where payload is unspecified).
    pub nan_equal: bool,
}

impl From<Tol> for CloseTolerance {
    #[inline]
    fn from(tol: Tol) -> Self {
        Self {
            tol,
            nan_equal: false,
        }
    }
}

/// Failure detail produced by [`CloseComparable::check_close`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CloseMismatch {
    /// Absolute difference between `got` and `want` (when applicable).
    pub diff: f64,
    /// Bound that was exceeded (when applicable).
    pub bound: f64,
    /// Exact ULP distance when evaluated under [`Tol::Ulps`].
    pub ulp: Option<u64>,
}

impl fmt::Display for CloseMismatch {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if let Some(ulp) = self.ulp {
            write!(f, "{ulp} ulp > bound {}", self.bound)
        } else {
            write!(f, "diff {} > bound {}", self.diff, self.bound)
        }
    }
}

/// Types comparable under [`Tol`] / [`CloseTolerance`].
pub trait CloseComparable: Copy + fmt::Debug {
    /// Compare `self` (`got`) against `want` under `tol`.
    ///
    /// # Errors
    ///
    /// Returns [`CloseMismatch`] when `self` and `want` exceed `tol` (or contain
    /// disallowed `NaN` values).
    fn check_close(self, want: Self, tol: CloseTolerance) -> Result<(), CloseMismatch>;
}

#[inline]
pub(super) fn ulp_key_u16(bits: u16) -> i32 {
    let mag = i32::from(bits & 0x7FFF);
    if (bits & 0x8000) != 0 {
        -mag
    } else {
        mag
    }
}

#[inline]
pub(super) fn ulp_key_f32(x: f32) -> i64 {
    let bits = x.to_bits();
    let mag = i64::from(bits & 0x7FFF_FFFF);
    if (bits & 0x8000_0000) != 0 {
        -mag
    } else {
        mag
    }
}

#[inline]
pub(super) fn ulp_key_f64(x: f64) -> i128 {
    let bits = x.to_bits();
    let mag = i128::from(bits & 0x7FFF_FFFF_FFFF_FFFF);
    if (bits & 0x8000_0000_0000_0000) != 0 {
        -mag
    } else {
        mag
    }
}

#[inline]
pub(super) fn check_float(
    got: f64,
    want: f64,
    type_eps: f64,
    ulp_dist: Option<u64>,
    spec: CloseTolerance,
) -> Result<(), CloseMismatch> {
    if got.is_nan() && want.is_nan() {
        return if spec.nan_equal {
            Ok(())
        } else {
            Err(CloseMismatch {
                diff: f64::NAN,
                bound: 0.0,
                ulp: None,
            })
        };
    }
    if got.is_nan() || want.is_nan() {
        return Err(CloseMismatch {
            diff: f64::NAN,
            bound: 0.0,
            ulp: None,
        });
    }
    if got == want {
        return Ok(());
    }
    let diff = (got - want).abs();
    match spec.tol {
        Tol::Abs(abs) => {
            if diff <= abs {
                Ok(())
            } else {
                Err(CloseMismatch {
                    diff,
                    bound: abs,
                    ulp: None,
                })
            }
        }
        Tol::Rel { abs, rel } => {
            let scale = got.abs().max(want.abs());
            if super::finite::relative_eq(got, want, abs, rel) {
                Ok(())
            } else {
                Err(CloseMismatch {
                    diff,
                    bound: abs.max(rel * scale),
                    ulp: None,
                })
            }
        }
        Tol::EpsScaled { c, floor } => {
            let bound = c * type_eps * (floor + want.abs());
            if diff <= bound {
                Ok(())
            } else {
                Err(CloseMismatch {
                    diff,
                    bound,
                    ulp: None,
                })
            }
        }
        Tol::OpCount(k) => {
            let bound = (k as f64) * type_eps;
            if diff <= bound {
                Ok(())
            } else {
                Err(CloseMismatch {
                    diff,
                    bound,
                    ulp: None,
                })
            }
        }
        Tol::Ulps(limit) => {
            if got.is_infinite() || want.is_infinite() {
                return Err(CloseMismatch {
                    diff,
                    bound: limit as f64,
                    ulp: None,
                });
            }
            let dist = ulp_dist.unwrap_or(u64::MAX);
            if dist <= limit {
                Ok(())
            } else {
                Err(CloseMismatch {
                    diff,
                    bound: limit as f64,
                    ulp: Some(dist),
                })
            }
        }
    }
}
