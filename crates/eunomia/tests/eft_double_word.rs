//! Integration tests for public error-free transformations and [`DoubleWord`]
//! (`eunomia::ops::eft`).

use eunomia::eft::{fast_two_sum_f32, two_prod_f32, two_sum_f32};
use eunomia::layout::{bytes_of, Pod, Zeroable};
use eunomia::{fast_two_sum, two_prod, two_sum, DoubleWord};

fn exact_f64_split(value: f64) -> (i128, i32) {
    assert!(value.is_finite());
    if value == 0.0 {
        return (0, 0);
    }
    let bits = value.to_bits();
    let sign = if bits >> 63 != 0 { -1_i128 } else { 1_i128 };
    let exp = ((bits >> 52) & 0x7FF) as i32;
    let frac = (bits & ((1_u64 << 52) - 1)) as i128;
    if exp == 0 {
        (sign * frac, -1074)
    } else {
        (sign * (frac | (1_i128 << 52)), exp - 1075)
    }
}

fn assert_eft_eq_f64(a: f64, b: f64, s: f64, e: f64, exact_sum: bool) {
    let (am, ae) = exact_f64_split(a);
    let (bm, be) = exact_f64_split(b);
    let (sm, se) = exact_f64_split(s);
    let (em, ee) = exact_f64_split(e);
    let base = ae.min(be).min(se).min(ee);
    let shift = |m: i128, exp: i32| m.checked_shl((exp - base) as u32);
    if let (Some(sa), Some(sb), Some(ss), Some(se)) =
        (shift(am, ae), shift(bm, be), shift(sm, se), shift(em, ee))
    {
        let lhs = if exact_sum { sa + sb } else { sa * sb };
        let rhs = ss + se;
        assert_eq!(lhs, rhs, "mismatch for ({a:e}, {b:e}) -> ({s:e}, {e:e})");
    }
}

#[test]
fn two_sum_and_fast_two_sum_are_exact_f64() {
    let pairs = [
        (1.0_f64, 2.0_f64.powi(-53)),
        (1.0_f64, -2.0_f64.powi(-54)),
        (1.0_f64, 1.0_f64 + 1e-12),
        (1e20_f64, 1.0_f64),
        (1e-20_f64, 1.0_f64),
        (-core::f64::consts::PI, core::f64::consts::E),
        (f64::MIN_POSITIVE, f64::from_bits(1)),
        (f64::from_bits(3), f64::from_bits(5)),
        (0.0, -0.0),
        (1e150, -1e150 + 1e134),
    ];
    for (a, b) in pairs {
        let (s, e) = two_sum(a, b);
        assert_eq!(s, a + b);
        assert_eft_eq_f64(a, b, s, e, true);

        let (big, small) = if a.abs() >= b.abs() { (a, b) } else { (b, a) };
        let (fs, fe) = fast_two_sum(big, small);
        assert_eq!(fs, big + small);
        assert_eq!((fs, fe), (s, e));
    }
}

#[test]
fn two_prod_is_exact_including_near_overflow_factors() {
    let pairs = [
        (1.0 + f64::EPSILON, 1.0 - f64::EPSILON),
        (core::f64::consts::PI, core::f64::consts::E),
        (1.0 + 2.0_f64.powi(-27), 1.0 + 2.0_f64.powi(-26)),
        (1e299 * 1.5, 1e-299 * 1.25),
        (f64::MAX / 4.0, 2.0 - f64::EPSILON),
        (f64::MIN_POSITIVE, 2.0),
        (-core::f64::consts::PI, core::f64::consts::E),
        (1.3e305, 1e-305),
    ];
    for (a, b) in pairs {
        let (p, e) = two_prod(a, b);
        assert_eq!(p, a * b);
        assert_eq!(e, (a.mul_add(b, -p)), "residual mismatch at ({a:e}, {b:e})");
    }
    // Extreme factor beyond Veltkamp's SPLIT_MAX = 1e299: exact residual.
    let huge = 1e305_f64;
    let tiny = 1.0 + f64::EPSILON;
    let (p, e) = two_prod(huge, tiny);
    assert_eq!(p, huge * tiny);
    assert_eq!(e, huge.mul_add(tiny, -p));
}

#[test]
fn f32_eft_primitives_are_exact() {
    let pairs = [
        (1.0_f32, 2.0_f32.powi(-24)),
        (1.0_f32, -2.0_f32.powi(-25)),
        (core::f32::consts::PI, core::f32::consts::E),
        (1e10_f32, 1.0_f32),
        (f32::MIN_POSITIVE, f32::from_bits(1)),
    ];
    for (a, b) in pairs {
        let (s, e) = two_sum_f32(a, b);
        assert_eq!(f64::from(s) + f64::from(e), f64::from(a) + f64::from(b));

        let (big, small) = if a.abs() >= b.abs() { (a, b) } else { (b, a) };
        let (fs, fe) = fast_two_sum_f32(big, small);
        assert_eq!((fs, fe), (s, e));
    }

    let prod_pairs = [
        (1.0_f32 + f32::EPSILON, 1.0_f32 - f32::EPSILON),
        (core::f32::consts::PI, core::f32::consts::E),
        (1e35_f32 * 1.1, 1e-35_f32 * 1.3),
        (1.5_f32, 1.0_f32 + 2.0_f32.powi(-13)),
    ];
    for (a, b) in prod_pairs {
        let (p, e) = two_prod_f32(a, b);
        assert_eq!(p, a * b);
        assert_eq!(f64::from(p) + f64::from(e), f64::from(a) * f64::from(b));
    }
}

#[test]
fn double_word_arithmetic_keeps_full_106_bit_precision() {
    let one = DoubleWord::from_f64(1.0);
    let tiny = DoubleWord::from_f64(2.0_f64.powi(-70));
    let sum = one + tiny;
    assert_eq!(sum.hi, 1.0);
    assert_eq!(sum.lo, 2.0_f64.powi(-70));
    assert_eq!((sum - one).to_f64(), 2.0_f64.powi(-70));

    // (1 + 2^-52)(1 - 2^-52) - 1 = -2^-104 exactly.
    let a = DoubleWord::from_f64(1.0 + f64::EPSILON);
    let b = DoubleWord::from_f64(1.0 - f64::EPSILON);
    let diff = a * b - one;
    assert_eq!(diff.to_f64(), -(2.0_f64).powi(-104));

    // (sqrt(2))^2 - 2 is within ~1e-31 (2^-103).
    let two = DoubleWord::from_f64(2.0);
    let root2 = two.sqrt();
    let err = (root2 * root2 - two).abs().to_f64();
    assert!(err < 1e-30, "sqrt(2)^2 error too large: {err:e}");

    // 1 / 3 * 3 - 1 is within ~1e-31.
    let three = DoubleWord::from_f64(3.0);
    let third = three.recip();
    let rerr = (third * three - one).abs().to_f64();
    assert!(rerr < 1e-30, "recip(3)*3 error too large: {rerr:e}");

    // Division (7 / 3) * 3 - 7 within ~1e-30.
    let seven = DoubleWord::from_f64(7.0);
    let q = seven / three;
    let derr = (q * three - seven).abs().to_f64();
    assert!(derr < 1e-30, "(7/3)*3 error too large: {derr:e}");

    // Scalar ops, scale_binary, and Pod/Zeroable layout.
    assert_eq!(two.scale_binary(3).to_f64(), 16.0);
    assert_eq!(two.add_f64(2.0_f64.powi(-60)).lo, 2.0_f64.powi(-60));
    assert_eq!(two.mul_f64(3.0).to_f64(), 6.0);
    assert_eq!(two.div_f64(4.0).to_f64(), 0.5);

    fn assert_pod<T: Pod + Zeroable>() {}
    assert_pod::<DoubleWord>();
    assert_eq!(bytes_of(&DoubleWord::zeroed()), &[0_u8; 16]);
}

#[test]
fn double_word_implements_real_field_and_ordered_field() {
    use eunomia::{Field, FloatElement, NumericElement, OrderedField, RealField};

    fn quadratic_discriminant<T: RealField>(a: T, b: T, c: T) -> T {
        b * b - T::from_f64(4.0) * a * c
    }

    fn field_identity<T: OrderedField>(x: &T) -> T {
        ((x.clone() + T::one()) - T::one()) * x.clone().recip()
    }

    let one = DoubleWord::from_f64(1.0);
    let two = DoubleWord::from_f64(2.0);
    let eps = DoubleWord::from_f64(2.0_f64.powi(-40));
    let disc = quadratic_discriminant(one, two + eps, one + eps);
    assert!(disc.abs().to_f64() < 1e-23, "unexpected disc: {disc}");

    let f_id = field_identity(&DoubleWord::from_i64(7));
    assert!((f_id - one).abs().to_f64() < 1e-30);

    // Generic OrderedField sanity across native/wrapped/DoubleWord.
    assert!((field_identity(&7.0_f64) - 1.0).abs() < 1e-15);
    assert!((field_identity(&7.0_f32) - 1.0).abs() < 1e-6);

    // 106-bit constants satisfy algebraic identities to ~1e-31.
    assert!((DoubleWord::TAU - DoubleWord::PI * two).abs().to_f64() < 1e-31);
    assert!(
        (DoubleWord::FRAC_PI_2 * two - DoubleWord::PI)
            .abs()
            .to_f64()
            < 1e-31
    );
    assert!(
        (DoubleWord::SQRT_2 * DoubleWord::SQRT_2 - two)
            .abs()
            .to_f64()
            < 1e-30
    );
    assert!(DoubleWord::PI.lo.abs() > 0.0);
    assert!(DoubleWord::E.lo.abs() > 0.0);
    assert!(DoubleWord::LN_2.lo.abs() > 0.0);
    assert!(DoubleWord::LN_10.lo.abs() > 0.0);
    assert_eq!(DoubleWord::EPSILON.to_f64(), 2.0_f64.powi(-105));
    assert_eq!(DoubleWord::MIN_POSITIVE.to_f64(), f64::MIN_POSITIVE);

    // Rounding and integer powers.
    assert_eq!(DoubleWord::from_sum(2.0, 2.0_f64.powi(-60)).floor(), two);
    assert_eq!(
        DoubleWord::from_sum(2.0, 2.0_f64.powi(-60)).ceil(),
        DoubleWord::from_f64(3.0)
    );
    assert_eq!(
        DoubleWord::from_sum(2.0, -2.0_f64.powi(-60)).floor(),
        DoubleWord::from_f64(1.0)
    );
    assert_eq!(DoubleWord::from_f64(2.5).round_ties_even(), two);
    assert_eq!(
        DoubleWord::from_f64(3.5).round_ties_even(),
        DoubleWord::from_f64(4.0)
    );
    assert_eq!(two.powi(10), DoubleWord::from_f64(1024.0));
    assert_eq!(two.powi(-3), DoubleWord::from_f64(0.125));
    assert_eq!(FloatElement::to_f32(two), 2.0_f32);
    assert_eq!(<DoubleWord as NumericElement>::to_f64(two), 2.0_f64);
    assert_eq!(
        <DoubleWord as Field>::from_i64(1 << 54),
        DoubleWord::from_f64((1_i64 << 54) as f64)
    );
    assert_eq!(<DoubleWord as Field>::from_i64((1_i64 << 54) + 1).lo, 1.0);
}
