//! Bitwise contract tests for [`RealField::LN_10`] and
//! [`RealField::MIN_POSITIVE`] across every `RealField` implementation.

use eunomia::{RealField, F32, F64};

fn check_constants<T: RealField, B: Copy + Eq + core::fmt::Debug>(
    to_bits: fn(T) -> B,
    expected_ln_10: B,
    expected_min_positive: B,
) {
    assert_eq!(to_bits(T::LN_10), expected_ln_10);
    assert_eq!(to_bits(T::MIN_POSITIVE), expected_min_positive);
}

#[test]
fn real_field_ln_10_and_min_positive_match_core_constants() {
    check_constants::<f32, u32>(
        f32::to_bits,
        core::f32::consts::LN_10.to_bits(),
        f32::MIN_POSITIVE.to_bits(),
    );
    check_constants::<f64, u64>(
        f64::to_bits,
        core::f64::consts::LN_10.to_bits(),
        f64::MIN_POSITIVE.to_bits(),
    );
    check_constants::<F32, u32>(
        |value| value.0.to_bits(),
        core::f32::consts::LN_10.to_bits(),
        f32::MIN_POSITIVE.to_bits(),
    );
    check_constants::<F64, u64>(
        |value| value.0.to_bits(),
        core::f64::consts::LN_10.to_bits(),
        f64::MIN_POSITIVE.to_bits(),
    );
}
