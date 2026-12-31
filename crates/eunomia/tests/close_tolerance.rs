//! Tests for `Tol`, `CloseTolerance`, `assert_close!`, and `assert_slice_close!` (#326).

use eunomia::{
    assert_close, assert_slice_close, Bf16, CloseComparable, Complex64, Tol, F16, F32, F64,
};

#[test]
fn all_tol_modes_and_complex() {
    assert_close!(1.0_f64, 1.0 + 1e-12, Tol::abs(1e-11));
    assert_close!(100.0_f64, 100.001, Tol::rel(1e-9, 1e-4));
    assert_close!(10.0_f32, 10.0 + 16.0 * f32::EPSILON, Tol::eps_scaled(256.0));
    assert_close!(1.0_f64, 1.0 + 4.0 * f64::EPSILON, Tol::op_count(4));
    assert_close!(1.0_f32, f32::from_bits(1.0_f32.to_bits() + 2), Tol::ulps(2));
    assert_close!(0.0_f32, -0.0_f32, Tol::ulps(0));
    assert_close!(f32::NAN, f32::NAN, Tol::ulps(0).with_nan_equal());
    assert_close!(F64(2.0), F64(2.0 + 1e-12), Tol::abs(1e-10));
    assert_close!(F32(2.0), F32(2.0), Tol::ulps(0));
    assert_close!(
        Complex64::new(1.0, -2.0),
        Complex64::new(1.0 + 1e-12, -2.0 - 1e-12),
        Tol::abs(1e-10)
    );
    assert_slice_close!(
        "vec",
        &[1.0_f64, 2.0, 3.0],
        &[1.0, 2.0 + 1e-12, 3.0],
        Tol::abs(1e-10)
    );
}

#[test]
fn ulps_across_zero_and_signed_zero() {
    // -subnormal_min and +subnormal_min are separated by exactly 2 ULPs (via 0).
    let neg_sub_f32 = f32::from_bits(0x8000_0001);
    let pos_sub_f32 = f32::from_bits(0x0000_0001);
    assert_close!(neg_sub_f32, pos_sub_f32, Tol::ulps(2));
    assert_eq!(
        neg_sub_f32
            .check_close(pos_sub_f32, Tol::ulps(1).into())
            .err()
            .and_then(|m| m.ulp),
        Some(2)
    );

    let neg_sub_f64 = f64::from_bits(0x8000_0000_0000_0001);
    let pos_sub_f64 = f64::from_bits(0x0000_0000_0000_0001);
    assert_close!(neg_sub_f64, pos_sub_f64, Tol::ulps(2));
    assert_eq!(
        neg_sub_f64
            .check_close(pos_sub_f64, Tol::ulps(1).into())
            .err()
            .and_then(|m| m.ulp),
        Some(2)
    );

    assert_close!(F16::from_bits(0x0000), F16::from_bits(0x8000), Tol::ulps(0));
    let neg_sub_f16 = F16::from_bits(0x8001);
    let pos_sub_f16 = F16::from_bits(0x0001);
    assert_close!(neg_sub_f16, pos_sub_f16, Tol::ulps(2));
    assert_eq!(
        neg_sub_f16
            .check_close(pos_sub_f16, Tol::ulps(1).into())
            .err()
            .and_then(|m| m.ulp),
        Some(2)
    );

    assert_close!(
        Bf16::from_bits(0x0000),
        Bf16::from_bits(0x8000),
        Tol::ulps(0)
    );
    let neg_sub_bf16 = Bf16::from_bits(0x8001);
    let pos_sub_bf16 = Bf16::from_bits(0x0001);
    assert_close!(neg_sub_bf16, pos_sub_bf16, Tol::ulps(2));
    assert_eq!(
        neg_sub_bf16
            .check_close(pos_sub_bf16, Tol::ulps(1).into())
            .err()
            .and_then(|m| m.ulp),
        Some(2)
    );
}

#[test]
#[should_panic(expected = "bad[1]")]
fn slice_close_reports_index_and_label() {
    assert_slice_close!("bad", &[1.0_f64, 2.5], &[1.0, 2.0], Tol::abs(1e-3));
}

#[test]
#[should_panic(expected = "assert_close failed")]
fn nan_fails_without_nan_equal() {
    assert_close!(f64::NAN, f64::NAN, Tol::abs(1.0));
}

#[test]
fn nonfinite_mismatches_are_rejected_across_all_tolerances() {
    // Matching infinities succeed.
    assert_close!(f64::INFINITY, f64::INFINITY, Tol::eps_scaled(1.0));
    assert_close!(f64::NEG_INFINITY, f64::NEG_INFINITY, Tol::abs(0.0));

    // Finite vs infinity and opposite infinities must fail under every Tol variant.
    let tols = [
        Tol::abs(1.0),
        Tol::abs(f64::INFINITY),
        Tol::rel(1.0, 1.0),
        Tol::eps_scaled(1.0),
        Tol::eps_floor(1.0, 0.0),
        Tol::op_count(1),
        Tol::ulps(u64::MAX),
    ];
    for tol in tols {
        assert!(
            1.0_f64.check_close(f64::INFINITY, tol.into()).is_err(),
            "1.0 vs +inf unexpectedly passed under {tol:?}"
        );
        assert!(
            f64::INFINITY.check_close(1.0_f64, tol.into()).is_err(),
            "+inf vs 1.0 unexpectedly passed under {tol:?}"
        );
        assert!(
            f64::NEG_INFINITY
                .check_close(f64::INFINITY, tol.into())
                .is_err(),
            "-inf vs +inf unexpectedly passed under {tol:?}"
        );
    }
}
