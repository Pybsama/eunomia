//! Directed-rounding EFT helpers for certified [`Interval`](super::Interval)
//! endpoints.

use crate::ops::eft::{two_prod, two_prod_f32, two_sum, two_sum_f32};
use crate::traits::RealField;

/// Below this magnitude, an `f64` product residual `e = a*b - p` may itself
/// underflow into subnormals, so outward rounding widens by at most 1 ULP.
const SAFE_PROD_F64: f64 = 1e-290;
/// Same threshold for `f32`.
const SAFE_PROD_F32: f32 = 1e-30;

/// Smallest positive subnormal for `f64`.
const MIN_SUB_F64: f64 = f64::from_bits(1);
/// Smallest positive subnormal for `f32`.
const MIN_SUB_F32: f32 = f32::from_bits(1);

/// Certified lower/upper sum `a + b` for `f64`.
#[inline]
pub(super) fn add_down_f64(a: f64, b: f64) -> f64 {
    if !a.is_finite() || !b.is_finite() {
        return a + b;
    }
    let (s, e) = two_sum(a, b);
    if !s.is_finite() {
        return if s.is_sign_positive() {
            f64::MAX
        } else {
            f64::NEG_INFINITY
        };
    }
    if e < 0.0 {
        RealField::next_down(s)
    } else {
        s
    }
}

/// Certified upper sum `a + b` for `f64`.
#[inline]
pub(super) fn add_up_f64(a: f64, b: f64) -> f64 {
    if !a.is_finite() || !b.is_finite() {
        return a + b;
    }
    let (s, e) = two_sum(a, b);
    if !s.is_finite() {
        return if s.is_sign_positive() {
            f64::INFINITY
        } else {
            f64::MIN
        };
    }
    if e > 0.0 {
        RealField::next_up(s)
    } else {
        s
    }
}

/// Certified lower sum `a + b` for `f32`.
#[inline]
pub(super) fn add_down_f32(a: f32, b: f32) -> f32 {
    if !a.is_finite() || !b.is_finite() {
        return a + b;
    }
    let (s, e) = two_sum_f32(a, b);
    if !s.is_finite() {
        return if s.is_sign_positive() {
            f32::MAX
        } else {
            f32::NEG_INFINITY
        };
    }
    if e < 0.0 {
        RealField::next_down(s)
    } else {
        s
    }
}

/// Certified upper sum `a + b` for `f32`.
#[inline]
pub(super) fn add_up_f32(a: f32, b: f32) -> f32 {
    if !a.is_finite() || !b.is_finite() {
        return a + b;
    }
    let (s, e) = two_sum_f32(a, b);
    if !s.is_finite() {
        return if s.is_sign_positive() {
            f32::INFINITY
        } else {
            f32::MIN
        };
    }
    if e > 0.0 {
        RealField::next_up(s)
    } else {
        s
    }
}

/// Certified lower product `a * b` for finite `f64`.
#[inline]
pub(super) fn mul_down_f64(a: f64, b: f64) -> f64 {
    if a == 0.0 || b == 0.0 {
        return 0.0;
    }
    if !a.is_finite() || !b.is_finite() {
        return a * b;
    }
    let neg = a.is_sign_negative() != b.is_sign_negative();
    let p = a * b;
    if !p.is_finite() {
        return if neg { f64::NEG_INFINITY } else { f64::MAX };
    }
    if p == 0.0 {
        return if neg { -MIN_SUB_F64 } else { 0.0 };
    }
    if p.abs() < SAFE_PROD_F64 {
        // Check exact sign via scaled `two_prod` if still representable, else
        // widen strictly downward by 1 ULP.
        return RealField::next_down(p);
    }
    let (_, e) = two_prod(a, b);
    if e < 0.0 {
        RealField::next_down(p)
    } else {
        p
    }
}

/// Certified upper product `a * b` for finite `f64`.
#[inline]
pub(super) fn mul_up_f64(a: f64, b: f64) -> f64 {
    if a == 0.0 || b == 0.0 {
        return 0.0;
    }
    if !a.is_finite() || !b.is_finite() {
        return a * b;
    }
    let neg = a.is_sign_negative() != b.is_sign_negative();
    let p = a * b;
    if !p.is_finite() {
        return if neg { f64::MIN } else { f64::INFINITY };
    }
    if p == 0.0 {
        return if neg { 0.0 } else { MIN_SUB_F64 };
    }
    if p.abs() < SAFE_PROD_F64 {
        return RealField::next_up(p);
    }
    let (_, e) = two_prod(a, b);
    if e > 0.0 {
        RealField::next_up(p)
    } else {
        p
    }
}

/// Certified lower product `a * b` for finite `f32`.
#[inline]
pub(super) fn mul_down_f32(a: f32, b: f32) -> f32 {
    if a == 0.0 || b == 0.0 {
        return 0.0;
    }
    if !a.is_finite() || !b.is_finite() {
        return a * b;
    }
    let neg = a.is_sign_negative() != b.is_sign_negative();
    let p = a * b;
    if !p.is_finite() {
        return if neg { f32::NEG_INFINITY } else { f32::MAX };
    }
    if p == 0.0 {
        return if neg { -MIN_SUB_F32 } else { 0.0 };
    }
    if p.abs() < SAFE_PROD_F32 {
        return RealField::next_down(p);
    }
    let (_, e) = two_prod_f32(a, b);
    if e < 0.0 {
        RealField::next_down(p)
    } else {
        p
    }
}

/// Certified upper product `a * b` for finite `f32`.
#[inline]
pub(super) fn mul_up_f32(a: f32, b: f32) -> f32 {
    if a == 0.0 || b == 0.0 {
        return 0.0;
    }
    if !a.is_finite() || !b.is_finite() {
        return a * b;
    }
    let neg = a.is_sign_negative() != b.is_sign_negative();
    let p = a * b;
    if !p.is_finite() {
        return if neg { f32::MIN } else { f32::INFINITY };
    }
    if p == 0.0 {
        return if neg { 0.0 } else { MIN_SUB_F32 };
    }
    if p.abs() < SAFE_PROD_F32 {
        return RealField::next_up(p);
    }
    let (_, e) = two_prod_f32(a, b);
    if e > 0.0 {
        RealField::next_up(p)
    } else {
        p
    }
}

/// Sign of `(a - q * b) / b` for finite `a`, finite nonzero `b`, and `q = a / b`.
/// Returns `Some(-1 | 0 | 1)` when exact, `None` when product might underflow/overflow.
#[inline]
fn div_residual_sign_f64(a: f64, b: f64, q: f64) -> Option<i8> {
    if a.abs() < SAFE_PROD_F64 {
        return None;
    }
    let (p, e) = two_prod(q, b);
    if !p.is_finite() || p.abs() < SAFE_PROD_F64 {
        return None;
    }
    // Exact `a - (p + e) = (s + se) - e` where `two_sum(a, -p) = (s, se)`.
    let (s, se) = two_sum(a, -p);
    if !s.is_finite() {
        return None;
    }
    let (r, re) = two_sum(s, -e);
    let (final_r, final_e) = two_sum(r, se);
    let sign_r = if final_r != 0.0 {
        final_r.signum() as i8
    } else if final_e != 0.0 {
        final_e.signum() as i8
    } else if re != 0.0 {
        re.signum() as i8
    } else {
        0
    };
    Some(if b > 0.0 { sign_r } else { -sign_r })
}

/// Certified lower quotient `a / b` for nonzero finite `b` (`f64`).
#[inline]
pub(super) fn div_down_f64(a: f64, b: f64) -> f64 {
    if a == 0.0 {
        return 0.0;
    }
    if !a.is_finite() {
        return a / b;
    }
    let neg = a.is_sign_negative() != b.is_sign_negative();
    let q = a / b;
    if !q.is_finite() {
        return if neg { f64::NEG_INFINITY } else { f64::MAX };
    }
    if q == 0.0 {
        return if neg { -MIN_SUB_F64 } else { 0.0 };
    }
    match div_residual_sign_f64(a, b, q) {
        Some(0 | 1) => q,
        Some(_) | None => RealField::next_down(q),
    }
}

/// Certified upper quotient `a / b` for nonzero finite `b` (`f64`).
#[inline]
pub(super) fn div_up_f64(a: f64, b: f64) -> f64 {
    if a == 0.0 {
        return 0.0;
    }
    if !a.is_finite() {
        return a / b;
    }
    let neg = a.is_sign_negative() != b.is_sign_negative();
    let q = a / b;
    if !q.is_finite() {
        return if neg { f64::MIN } else { f64::INFINITY };
    }
    if q == 0.0 {
        return if neg { 0.0 } else { MIN_SUB_F64 };
    }
    match div_residual_sign_f64(a, b, q) {
        Some(-1 | 0) => q,
        Some(_) | None => RealField::next_up(q),
    }
}

/// Exact sign of `(a - q * b) / b` for `f32`, evaluated losslessly in `f64`.
#[inline]
fn div_residual_sign_f32(a: f32, b: f32, q: f32) -> i8 {
    let af = f64::from(a);
    let bf = f64::from(b);
    let qf = f64::from(q);
    let (p, e) = two_prod(qf, bf);
    let (s, se) = two_sum(af, -p);
    let r = (s - e) + se;
    let sign_r = if r > 0.0 {
        1
    } else if r < 0.0 {
        -1
    } else {
        0
    };
    if b > 0.0 {
        sign_r
    } else {
        -sign_r
    }
}

/// Certified lower quotient `a / b` for nonzero finite `b` (`f32`).
#[inline]
pub(super) fn div_down_f32(a: f32, b: f32) -> f32 {
    if a == 0.0 {
        return 0.0;
    }
    if !a.is_finite() {
        return a / b;
    }
    let neg = a.is_sign_negative() != b.is_sign_negative();
    let q = a / b;
    if !q.is_finite() {
        return if neg { f32::NEG_INFINITY } else { f32::MAX };
    }
    if q == 0.0 {
        return if neg { -MIN_SUB_F32 } else { 0.0 };
    }
    if div_residual_sign_f32(a, b, q) < 0 {
        RealField::next_down(q)
    } else {
        q
    }
}

/// Certified upper quotient `a / b` for nonzero finite `b` (`f32`).
#[inline]
pub(super) fn div_up_f32(a: f32, b: f32) -> f32 {
    if a == 0.0 {
        return 0.0;
    }
    if !a.is_finite() {
        return a / b;
    }
    let neg = a.is_sign_negative() != b.is_sign_negative();
    let q = a / b;
    if !q.is_finite() {
        return if neg { f32::MIN } else { f32::INFINITY };
    }
    if q == 0.0 {
        return if neg { 0.0 } else { MIN_SUB_F32 };
    }
    if div_residual_sign_f32(a, b, q) > 0 {
        RealField::next_up(q)
    } else {
        q
    }
}

/// Exact comparison of `a` with `s * s` for finite `a > 0`, `s = sqrt(a)`.
#[inline]
fn sqrt_residual_sign_f64(a: f64, s: f64) -> i8 {
    // Rescale both tiny and huge inputs into the middle normal range so
    // `two_prod(ss, ss)` and its residual never overflow or underflow on any
    // target (including `no_std` Dekker splits).
    let (as_, ss) = if a < SAFE_PROD_F64 {
        (libm::scalbn(a, 120), libm::scalbn(s, 60))
    } else if a > 1e290 {
        (libm::scalbn(a, -120), libm::scalbn(s, -60))
    } else {
        (a, s)
    };
    let (p, e) = two_prod(ss, ss);
    let (d, de) = two_sum(as_, -p);
    let (r, re) = two_sum(d, -e);
    let sum = r + (de + re);
    if sum > 0.0 {
        1
    } else if sum < 0.0 {
        -1
    } else {
        0
    }
}

/// Certified lower `sqrt(a)` for `a >= 0` (`f64`).
#[inline]
pub(super) fn sqrt_down_f64(a: f64) -> f64 {
    if a == 0.0 || !a.is_finite() {
        return a;
    }
    let s = libm::sqrt(a);
    if sqrt_residual_sign_f64(a, s) < 0 {
        RealField::next_down(s)
    } else {
        s
    }
}

/// Certified upper `sqrt(a)` for `a >= 0` (`f64`).
#[inline]
pub(super) fn sqrt_up_f64(a: f64) -> f64 {
    if a == 0.0 || !a.is_finite() {
        return a;
    }
    let s = libm::sqrt(a);
    if sqrt_residual_sign_f64(a, s) > 0 {
        RealField::next_up(s)
    } else {
        s
    }
}

/// Certified lower `sqrt(a)` for `a >= 0` (`f32`).
#[inline]
pub(super) fn sqrt_down_f32(a: f32) -> f32 {
    if a == 0.0 || !a.is_finite() {
        return a;
    }
    let s = libm::sqrtf(a);
    let sf = f64::from(s);
    if sf * sf > f64::from(a) {
        RealField::next_down(s)
    } else {
        s
    }
}

/// Certified upper `sqrt(a)` for `a >= 0` (`f32`).
#[inline]
pub(super) fn sqrt_up_f32(a: f32) -> f32 {
    if a == 0.0 || !a.is_finite() {
        return a;
    }
    let s = libm::sqrtf(a);
    let sf = f64::from(s);
    if sf * sf < f64::from(a) {
        RealField::next_up(s)
    } else {
        s
    }
}
