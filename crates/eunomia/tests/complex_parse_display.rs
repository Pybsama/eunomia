//! Integration tests for `Complex<T>` `Display` sign formatting and `FromStr` (#396).

use core::fmt::Display;
use core::str::FromStr;

use eunomia::{Bf16, Complex, Complex32, Complex64, F16, F32, F64};

fn parse<T>(s: &str) -> Complex<T>
where
    T: FromStr,
    T::Err: Display,
{
    s.parse::<Complex<T>>()
        .unwrap_or_else(|e| panic!("failed to parse {s:?}: {e}"))
}

#[test]
fn display_formats_imaginary_sign_once() {
    assert_eq!(Complex64::new(3.0, 5.0).to_string(), "3+5i");
    assert_eq!(Complex64::new(3.0, -5.0).to_string(), "3-5i");
    assert_eq!(Complex64::new(-3.0, -5.0).to_string(), "-3-5i");
    assert_eq!(Complex64::new(3.0, -0.0).to_string(), "3-0i");
    assert_eq!(Complex64::new(-0.0, -0.0).to_string(), "-0-0i");
    assert_eq!(Complex64::new(0.0, 0.0).to_string(), "0+0i");
}

#[test]
fn from_str_accepts_standard_forms() {
    assert_eq!(parse::<f64>("3+5i"), Complex64::new(3.0, 5.0));
    assert_eq!(parse::<f64>("3-5i"), Complex64::new(3.0, -5.0));
    assert_eq!(parse::<f64>(" 3 - 5i "), Complex64::new(3.0, -5.0));
    assert_eq!(parse::<f64>("3 + 5i"), Complex64::new(3.0, 5.0));
    assert_eq!(parse::<f64>("3+i"), Complex64::new(3.0, 1.0));
    assert_eq!(parse::<f64>("3-i"), Complex64::new(3.0, -1.0));
    assert_eq!(parse::<f64>("i"), Complex64::new(0.0, 1.0));
    assert_eq!(parse::<f64>("+i"), Complex64::new(0.0, 1.0));
    assert_eq!(parse::<f64>("-i"), Complex64::new(0.0, -1.0));
    assert_eq!(parse::<f64>("4.5i"), Complex64::new(0.0, 4.5));
    assert_eq!(parse::<f64>("-4.5i"), Complex64::new(0.0, -4.5));
    assert_eq!(parse::<f64>("42"), Complex64::new(42.0, 0.0));
    assert_eq!(parse::<f64>("1e-3-2e-4i"), Complex64::new(1e-3, -2e-4));
    assert_eq!(
        parse::<f64>("-1.5E+2+3.2E-1i"),
        Complex64::new(-1.5e2, 3.2e-1)
    );
    assert_eq!(parse::<i32>("2-3i"), Complex::new(2, -3));
}

#[test]
fn from_str_rejects_malformed_inputs() {
    for bad in ["", "   ", "3+4", "3+-5i", "3-+5i", "foo", "1+2k", "+-i"] {
        assert!(
            bad.parse::<Complex64>().is_err(),
            "expected error for {bad:?}"
        );
    }
}

#[test]
fn display_parse_round_trips_bit_exact() {
    let f64_cases = [
        Complex64::new(0.0, 0.0),
        Complex64::new(0.0, -0.0),
        Complex64::new(-0.0, 0.0),
        Complex64::new(-0.0, -0.0),
        Complex64::new(3.0, -5.0),
        Complex64::new(-1.25e-100, 9.5e200),
        Complex64::new(f64::MIN_POSITIVE / 2.0, -f64::MIN_POSITIVE / 4.0),
        Complex64::new(f64::INFINITY, f64::NEG_INFINITY),
        Complex64::new(f64::NEG_INFINITY, -0.0),
    ];
    for z in f64_cases {
        let s = z.to_string();
        let back: Complex64 = parse(&s);
        assert_eq!(back.re.to_bits(), z.re.to_bits(), "re mismatch for {s:?}");
        assert_eq!(back.im.to_bits(), z.im.to_bits(), "im mismatch for {s:?}");
    }

    let f32_cases = [
        Complex32::new(0.0, -0.0),
        Complex32::new(-0.0, -0.0),
        Complex32::new(1.5, -2.25),
        Complex32::new(f32::INFINITY, -f32::INFINITY),
    ];
    for z in f32_cases {
        let s = z.to_string();
        let back: Complex32 = parse(&s);
        assert_eq!(back.re.to_bits(), z.re.to_bits());
        assert_eq!(back.im.to_bits(), z.im.to_bits());
    }

    let wf64 = Complex::new(F64(3.0), F64(-4.0));
    assert_eq!(parse::<F64>(&wf64.to_string()), wf64);
    let wf32 = Complex::new(F32(-1.5), F32(2.5));
    assert_eq!(parse::<F32>(&wf32.to_string()), wf32);
    let w16 = Complex::new(F16::from_f32(1.5), F16::from_f32(-2.0));
    assert_eq!(parse::<F16>(&w16.to_string()), w16);
    let wb = Complex::new(Bf16::from_f32(-3.0), Bf16::from_f32(4.0));
    assert_eq!(parse::<Bf16>(&wb.to_string()), wb);
}
