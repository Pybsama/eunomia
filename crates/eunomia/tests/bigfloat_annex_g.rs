//! C99 Annex G signed-zero, branch-cut, and non-termination conformance
//! tests for `Complex<BigFloat>` (issue #393 acceptance criteria 3 & 4).

use eunomia::{BigFloat, Complex};

fn assert_hex_eq(actual: &BigFloat, expected_hex: &str, prec: u32, label: &str) {
    let expected = BigFloat::from_hex_str(expected_hex, prec).expect("valid golden hex float");
    assert!(
        actual.same_bits(&expected),
        "{label} (prec={prec}): got {}, expected {expected_hex}",
        actual.to_hex_string()
    );
}

fn assert_complex_hex(
    actual: &Complex<BigFloat>,
    re_hex: &str,
    im_hex: &str,
    prec: u32,
    label: &str,
) {
    assert_eq!(actual.precision(), prec, "{label}: output precision");
    assert!(
        actual.has_shared_precision(),
        "{label}: shared part precision"
    );
    assert_hex_eq(&actual.re, re_hex, prec, &format!("{label}.re"));
    assert_hex_eq(&actual.im, im_hex, prec, &format!("{label}.im"));
}

#[test]
fn annex_g_signed_zeros_and_branch_cuts() {
    for prec in [53_u32, 113, 256] {
        // sqrt(-4 - 0i) = +0 - 2i and sqrt(-4 + 0i) = +0 + 2i
        let s_neg = Complex::from_f64_pair(-4.0, -0.0, prec).sqrt();
        assert!(s_neg.re.same_bits(&BigFloat::zero(prec)));
        assert!(s_neg.im.same_bits(&BigFloat::from_i64(-2, prec)));

        let s_pos = Complex::from_f64_pair(-4.0, 0.0, prec).sqrt();
        assert!(s_pos.re.same_bits(&BigFloat::zero(prec)));
        assert!(s_pos.im.same_bits(&BigFloat::from_i64(2, prec)));

        // arg over all four signed-zero combinations
        let pi = BigFloat::pi(prec);
        assert!(Complex::from_f64_pair(0.0, 0.0, prec)
            .arg()
            .same_bits(&BigFloat::zero(prec)));
        assert!(Complex::from_f64_pair(0.0, -0.0, prec)
            .arg()
            .same_bits(&BigFloat::neg_zero(prec)));
        assert!(Complex::from_f64_pair(-0.0, 0.0, prec).arg().same_bits(&pi));
        assert!(Complex::from_f64_pair(-0.0, -0.0, prec)
            .arg()
            .same_bits(&pi.neg_exact()));

        // Branch cuts on inverse functions for both sides of zero
        let hp = BigFloat::frac_pi_2(prec);
        let neg_two_p = Complex::from_f64_pair(-2.0, 0.0, prec);
        let neg_two_m = Complex::from_f64_pair(-2.0, -0.0, prec);
        assert!(neg_two_p.acosh().im.same_bits(&pi));
        assert!(neg_two_m.acosh().im.same_bits(&pi.neg_exact()));
        assert!(neg_two_p.atanh().im.same_bits(&hp));
        assert!(neg_two_m.atanh().im.same_bits(&hp.neg_exact()));
        assert!(neg_two_p.asin().im.is_sign_positive());
        assert!(neg_two_m.asin().im.is_sign_negative());
        assert!(neg_two_p.acos().im.is_sign_negative());
        assert!(neg_two_m.acos().im.is_sign_positive());

        let imag_p = Complex::from_f64_pair(0.0, 2.0, prec);
        let imag_m = Complex::from_f64_pair(-0.0, 2.0, prec);
        assert!(imag_p.atan().re.same_bits(&hp));
        assert!(imag_m.atan().re.same_bits(&hp.neg_exact()));
        assert!(imag_p.asinh().re.is_sign_positive());
        assert!(imag_m.asinh().re.is_sign_negative());

        // conj and proj (C99 Annex G cproj)
        let c = Complex::from_f64_pair(3.0, -0.0, prec).conj();
        assert!(c.re.same_bits(&BigFloat::from_i64(3, prec)));
        assert!(c.im.same_bits(&BigFloat::zero(prec)));

        let pr = Complex::from_f64_pair(f64::NEG_INFINITY, -0.0, prec).proj();
        assert!(pr.re.same_bits(&BigFloat::infinity(prec)));
        assert!(pr.im.same_bits(&BigFloat::neg_zero(prec)));
        let pr_nan = Complex::from_f64_pair(f64::NAN, f64::INFINITY, prec).proj();
        assert!(pr_nan.re.same_bits(&BigFloat::infinity(prec)));
        assert!(pr_nan.im.same_bits(&BigFloat::zero(prec)));
    }

    // Acceptance (3): asin(2 + 0i) = pi/2 + 1.3169578969248168...i bit-exact at 53/113/256 bits
    const ASIN_TWO: &[(u32, &str, &str)] = &[
        (53, "0x1.921fb54442d18p+0", "0x1.5124271980435p+0"),
        (
            113,
            "0x1.921fb54442d18469898cc51701b8p+0",
            "0x1.51242719804349be684bd0188d53p+0",
        ),
        (
            256,
            "0x1.921fb54442d18469898cc51701b839a252049c1114cf98e804177d4c76273644p+0",
            "0x1.51242719804349be684bd0188d52cecca6fe0b5b28c71976e990acef4eabd1aep+0",
        ),
    ];
    for &(prec, re_hex, im_hex) in ASIN_TWO {
        let out = Complex::from_f64_pair(2.0, 0.0, prec).asin();
        assert_complex_hex(&out, re_hex, im_hex, prec, "asin(2+0i)");
        assert!((out.im.to_f64() - 1.316_957_896_924_816_8).abs() < 1e-15);
    }
}

#[test]
fn axis_aligned_diagonal_and_boundary_inputs_terminate() {
    for prec in [53_u32, 113, 256] {
        let axis_inputs = [
            (0.0, 0.0),
            (0.0, -0.0),
            (-0.0, 0.0),
            (-0.0, -0.0),
            (1.0, 0.0),
            (-1.0, 0.0),
            (1.0, -0.0),
            (-1.0, -0.0),
            (0.0, 1.0),
            (-0.0, 1.0),
            (0.0, -1.0),
            (-0.0, -1.0),
            (0.5, 0.0),
            (-0.5, -0.0),
            (0.0, 0.5),
            (-0.0, -0.5),
            (-4.0, 0.0),
            (-4.0, -0.0),
            (0.0, 4.0),
            (0.0, -4.0),
            (1.0, 1.0),
            (1.0, -1.0),
            (-1.0, 1.0),
            (-1.0, -1.0),
            (1.0, 1e-30),
            (-1.0, -1e-30),
            (2.0_f64.powi(50), 2.0_f64.powi(-50)),
        ];
        for (x, y) in axis_inputs {
            let z = Complex::from_f64_pair(x, y, prec);
            let _ = (
                z.exp(),
                z.ln(),
                z.sqrt(),
                z.sin(),
                z.cos(),
                z.tan(),
                z.sinh(),
                z.cosh(),
                z.tanh(),
                z.asin(),
                z.acos(),
                z.atan(),
                z.asinh(),
                z.acosh(),
                z.atanh(),
                z.abs(),
                z.arg(),
                z.conj(),
                z.proj(),
            );
            for exp_re in [-3.0, -1.5, -0.5, 0.0, 0.5, 1.5, 2.0, 3.0, 4.0] {
                let r = z.powf(BigFloat::from_f64(exp_re, prec));
                assert_eq!(r.precision(), prec);
            }
            let r_i = z.pow(Complex::from_f64_pair(0.0, 1.0, prec));
            assert_eq!(r_i.precision(), prec);
        }

        // Exact sqrt(-4 - 0i) == (-4 - 0i)^0.5 == +0 - 2i
        let p_half = Complex::from_f64_pair(-4.0, -0.0, prec).powf(BigFloat::from_f64(0.5, prec));
        assert!(p_half.re.same_bits(&BigFloat::zero(prec)));
        assert!(p_half.im.same_bits(&BigFloat::from_i64(-2, prec)));

        // Compound assignment operators on Complex<BigFloat>
        let mut acc = Complex::from_f64_pair(2.0, 3.0, prec);
        acc += Complex::from_f64_pair(1.0, -1.0, prec);
        acc -= Complex::from_f64_pair(1.0, 0.0, prec);
        acc *= Complex::from_f64_pair(0.0, 1.0, prec);
        acc /= Complex::from_f64_pair(0.0, 1.0, prec);
        assert_eq!(acc, Complex::from_f64_pair(2.0, 2.0, prec));
    }
}
