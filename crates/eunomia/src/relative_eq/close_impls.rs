//! [`CloseComparable`] implementations and panic helpers for
//! [`assert_close!`](crate::assert_close!) and
//! [`assert_slice_close!`](crate::assert_slice_close!).

use super::tolerance::{
    check_float, ulp_key_f32, ulp_key_f64, ulp_key_u16, CloseComparable, CloseMismatch,
    CloseTolerance,
};
use crate::types::{Bf16, Complex, F16, F32, F64};

impl CloseComparable for f32 {
    #[inline]
    fn check_close(self, want: Self, tol: CloseTolerance) -> Result<(), CloseMismatch> {
        let ulp = if self.is_finite() && want.is_finite() {
            Some(ulp_key_f32(self).abs_diff(ulp_key_f32(want)))
        } else {
            None
        };
        check_float(
            f64::from(self),
            f64::from(want),
            f64::from(f32::EPSILON),
            ulp,
            tol,
        )
    }
}

impl CloseComparable for f64 {
    #[inline]
    fn check_close(self, want: Self, tol: CloseTolerance) -> Result<(), CloseMismatch> {
        let ulp = if self.is_finite() && want.is_finite() {
            Some(ulp_key_f64(self).abs_diff(ulp_key_f64(want)) as u64)
        } else {
            None
        };
        check_float(self, want, f64::EPSILON, ulp, tol)
    }
}

impl CloseComparable for F32 {
    #[inline]
    fn check_close(self, want: Self, tol: CloseTolerance) -> Result<(), CloseMismatch> {
        self.0.check_close(want.0, tol)
    }
}

impl CloseComparable for F64 {
    #[inline]
    fn check_close(self, want: Self, tol: CloseTolerance) -> Result<(), CloseMismatch> {
        self.0.check_close(want.0, tol)
    }
}

impl CloseComparable for F16 {
    #[inline]
    fn check_close(self, want: Self, tol: CloseTolerance) -> Result<(), CloseMismatch> {
        // binary16 machine epsilon is 2^-10.
        let eps = 1.0 / 1024.0;
        let a = self.to_f32();
        let b = want.to_f32();
        let ulp = if a.is_finite() && b.is_finite() {
            Some(u64::from(ulp_key_u16(self.0).abs_diff(ulp_key_u16(want.0))))
        } else {
            None
        };
        check_float(f64::from(a), f64::from(b), eps, ulp, tol)
    }
}

impl CloseComparable for Bf16 {
    #[inline]
    fn check_close(self, want: Self, tol: CloseTolerance) -> Result<(), CloseMismatch> {
        // bfloat16 machine epsilon is 2^-7.
        let eps = 1.0 / 128.0;
        let a = self.to_f32();
        let b = want.to_f32();
        let ulp = if a.is_finite() && b.is_finite() {
            Some(u64::from(ulp_key_u16(self.0).abs_diff(ulp_key_u16(want.0))))
        } else {
            None
        };
        check_float(f64::from(a), f64::from(b), eps, ulp, tol)
    }
}

impl<T: CloseComparable> CloseComparable for Complex<T> {
    #[inline]
    fn check_close(self, want: Self, tol: CloseTolerance) -> Result<(), CloseMismatch> {
        self.re.check_close(want.re, tol)?;
        self.im.check_close(want.im, tol)
    }
}

/// Panic helper for [`assert_close!`](crate::assert_close!).
#[doc(hidden)]
#[cold]
#[inline(never)]
pub fn __assert_close_impl<T: CloseComparable>(
    label: Option<&str>,
    got: T,
    want: T,
    tol: CloseTolerance,
) {
    if let Err(mismatch) = got.check_close(want, tol) {
        match label {
            Some(l) => panic!("{l}: {got:?} vs {want:?} ({mismatch})"),
            None => panic!("assert_close failed: {got:?} vs {want:?} ({mismatch})"),
        }
    }
}

/// Panic helper for [`assert_slice_close!`](crate::assert_slice_close!).
#[doc(hidden)]
pub fn __assert_slice_close_impl<T: CloseComparable>(
    label: Option<&str>,
    got: &[T],
    want: &[T],
    tol: CloseTolerance,
) {
    if got.len() != want.len() {
        match label {
            Some(l) => panic!("{l}: slice length mismatch {} vs {}", got.len(), want.len()),
            None => panic!(
                "assert_slice_close failed: length mismatch {} vs {}",
                got.len(),
                want.len()
            ),
        }
    }
    for (idx, (&g, &w)) in got.iter().zip(want.iter()).enumerate() {
        if let Err(mismatch) = g.check_close(w, tol) {
            match label {
                Some(l) => panic!("{l}[{idx}]: {g:?} vs {w:?} ({mismatch})"),
                None => panic!("assert_slice_close failed at [{idx}]: {g:?} vs {w:?} ({mismatch})"),
            }
        }
    }
}

/// Assert two scalars or [`Complex`] values agree within a [`Tol`](crate::Tol) or
/// [`CloseTolerance`](crate::CloseTolerance).
#[macro_export]
macro_rules! assert_close {
    ($got:expr, $want:expr, $tol:expr $(,)?) => {{
        let tol: $crate::CloseTolerance = ($tol).into();
        $crate::relative_eq::__assert_close_impl(None, $got, $want, tol);
    }};
    ($label:expr, $got:expr, $want:expr, $tol:expr $(,)?) => {{
        let tol: $crate::CloseTolerance = ($tol).into();
        $crate::relative_eq::__assert_close_impl(Some($label), $got, $want, tol);
    }};
}

/// Assert two slices agree element-wise within a [`Tol`](crate::Tol) or
/// [`CloseTolerance`](crate::CloseTolerance).
#[macro_export]
macro_rules! assert_slice_close {
    ($got:expr, $want:expr, $tol:expr $(,)?) => {{
        let tol: $crate::CloseTolerance = ($tol).into();
        $crate::relative_eq::__assert_slice_close_impl(None, $got, $want, tol);
    }};
    ($label:expr, $got:expr, $want:expr, $tol:expr $(,)?) => {{
        let tol: $crate::CloseTolerance = ($tol).into();
        $crate::relative_eq::__assert_slice_close_impl(Some($label), $got, $want, tol);
    }};
}
