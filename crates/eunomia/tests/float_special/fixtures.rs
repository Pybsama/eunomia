//! The comparison oracles every leaf asserts through, delegating to
//! [`eunomia::assert_close!`] with [`eunomia::Tol`].

pub(super) fn close(a: f64, b: f64, tol: f64, label: &str) {
    eunomia::assert_close!(label, a, b, eunomia::Tol::abs(tol));
}

/// Assert `a` and `b` agree within `ulp` units in the last place, treating
/// NaN-vs-NaN as agreement (NaN payload/sign is unspecified by IEEE 754 and
/// libm implementations are free to differ there). `ulp` must be a bound
/// derived at the call site (see the single-precision route test below),
/// never fit to an observed failure.
pub(super) fn assert_close_within_ulp(a: f32, b: f32, ulp: i64, label: &str) {
    eunomia::assert_close!(label, a, b, eunomia::Tol::ulps(ulp as u64).with_nan_equal());
}
