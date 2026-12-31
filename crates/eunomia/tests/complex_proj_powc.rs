//! Integration tests for `Complex::proj` (#394) and `Complex::powc` (#395).

use eunomia::{Bf16, Complex, Complex32, Complex64, F16};

#[test]
fn proj_matches_c99_annex_g_table() {
    let a = Complex64::new(f64::INFINITY, 3.0).proj();
    assert_eq!(a.re, f64::INFINITY);
    assert_eq!(a.im, 0.0);
    assert!(!a.im.is_sign_negative());

    let b = Complex64::new(3.0, f64::NEG_INFINITY).proj();
    assert_eq!(b.re, f64::INFINITY);
    assert_eq!(b.im, 0.0);
    assert!(b.im.is_sign_negative());

    let c = Complex64::new(f64::NEG_INFINITY, -0.0).proj();
    assert_eq!(c.re, f64::INFINITY);
    assert_eq!(c.im, 0.0);
    assert!(c.im.is_sign_negative());

    let d = Complex64::new(5.0, -0.0).proj();
    assert_eq!(d.re.to_bits(), 5.0_f64.to_bits());
    assert_eq!(d.im.to_bits(), (-0.0_f64).to_bits());

    let e = Complex64::new(f64::NAN, f64::INFINITY).proj();
    assert_eq!(e.re, f64::INFINITY);
    assert_eq!(e.im, 0.0);
    assert!(!e.im.is_sign_negative());

    let n = Complex64::new(f64::NAN, 1.0).proj();
    assert!(n.re.is_nan() && n.im == 1.0);
}

#[test]
fn proj_across_float_component_types() {
    let p32 = Complex32::new(f32::NEG_INFINITY, -0.0).proj();
    assert_eq!(p32.re, f32::INFINITY);
    assert!(p32.im == 0.0 && p32.im.is_sign_negative());

    let p16 = Complex::new(F16::INFINITY, F16::from_f32(-2.0)).proj();
    assert_eq!(p16.re.to_f32(), f32::INFINITY);
    assert!(p16.im.to_f32() == 0.0 && p16.im.to_f32().is_sign_negative());

    let pb = Complex::new(Bf16::from_f32(3.0), Bf16::NEG_INFINITY).proj();
    assert_eq!(pb.re.to_f32(), f32::INFINITY);
    assert!(pb.im.to_f32() == 0.0 && pb.im.to_f32().is_sign_negative());

    let fin16 = Complex::new(F16::from_f32(2.0), F16::from_f32(-0.0)).proj();
    assert_eq!(fin16.re.to_f32(), 2.0);
    assert_eq!(fin16.im.to_f32().to_bits(), (-0.0_f32).to_bits());
}

#[test]
fn powc_principal_branch_and_branch_cuts() {
    // (-8 + 0i)^(1/3) = 1 + sqrt(3)i
    let pos = Complex64::new(-8.0, 0.0).powc(Complex64::new(1.0 / 3.0, 0.0));
    assert!((pos.re - 1.0).abs() < 1e-12, "got {pos:?}");
    assert!((pos.im - 3.0_f64.sqrt()).abs() < 1e-12, "got {pos:?}");

    // (-8 - 0i)^(1/3) = 1 - sqrt(3)i
    let neg = Complex64::new(-8.0, -0.0).powc(Complex64::new(1.0 / 3.0, 0.0));
    assert!((neg.re - 1.0).abs() < 1e-12, "got {neg:?}");
    assert!((neg.im + 3.0_f64.sqrt()).abs() < 1e-12, "got {neg:?}");

    // (1 + i)^2 = 2i via complex path
    let sq = Complex64::new(1.0, 1.0).powc(Complex64::new(2.0, 0.0));
    assert!(
        sq.re.abs() < 1e-12 && (sq.im - 2.0).abs() < 1e-12,
        "got {sq:?}"
    );

    // i^i = exp(-pi/2)
    let ii = Complex64::new(0.0, 1.0).powc(Complex64::new(0.0, 1.0));
    let expected_ii = (-core::f64::consts::FRAC_PI_2).exp();
    assert!(
        (ii.re - expected_ii).abs() < 1e-14 && ii.im.abs() < 1e-14,
        "got {ii:?}"
    );

    // (1 + i)^(1 + i)
    let w = Complex64::new(1.0, 1.0).powc(Complex64::new(1.0, 1.0));
    let r = 2.0_f64.sqrt();
    let mag = r * (-core::f64::consts::FRAC_PI_4).exp();
    let ang = core::f64::consts::FRAC_PI_4 + 0.5_f64 * 2.0_f64.ln();
    assert!((w.re - mag * ang.cos()).abs() < 1e-13, "got {w:?}");
    assert!((w.im - mag * ang.sin()).abs() < 1e-13, "got {w:?}");
}

#[test]
fn powc_zero_edges_and_narrow_floats() {
    assert_eq!(
        Complex64::new(0.0, 0.0).powc(Complex64::new(0.0, 0.0)),
        Complex64::new(1.0, 0.0)
    );
    assert_eq!(
        Complex64::new(0.0, 0.0).powc(Complex64::new(2.0, 3.0)),
        Complex64::new(0.0, 0.0)
    );
    let zero_neg_real = Complex64::new(0.0, 0.0).powc(Complex64::new(-1.0, 0.0));
    assert!(zero_neg_real.re.is_infinite() && zero_neg_real.re > 0.0);
    let zero_imag = Complex64::new(0.0, 0.0).powc(Complex64::new(0.0, 1.0));
    assert!(zero_imag.re.is_nan() && zero_imag.im.is_nan());
    let zero_neg_complex = Complex64::new(0.0, 0.0).powc(Complex64::new(-1.0, 1.0));
    assert!(zero_neg_complex.re.is_nan() && zero_neg_complex.im.is_nan());
    let nan_pow_zero = Complex64::new(f64::NAN, 0.0).powc(Complex64::new(0.0, 0.0));
    assert!(nan_pow_zero.re.is_nan() && nan_pow_zero.im.is_nan());

    let p32 = Complex32::new(0.0, 1.0).powc(Complex32::new(0.0, 1.0));
    assert!((p32.re - (-core::f32::consts::FRAC_PI_2).exp()).abs() < 1e-6);

    let p16 = Complex::new(F16::from_f32(1.0), F16::from_f32(1.0))
        .powc(Complex::new(F16::from_f32(2.0), F16::from_f32(0.0)));
    assert!((p16.re.to_f32()).abs() < 1e-2 && (p16.im.to_f32() - 2.0).abs() < 1e-2);

    let pb = Complex::new(Bf16::from_f32(1.0), Bf16::from_f32(1.0))
        .powc(Complex::new(Bf16::from_f32(2.0), Bf16::from_f32(0.0)));
    assert!((pb.re.to_f32()).abs() < 5e-2 && (pb.im.to_f32() - 2.0).abs() < 5e-2);
}
