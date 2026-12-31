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
        let s_neg = Complex::from_re_im(-4.0, -0.0, prec).sqrt();
        assert!(s_neg.re.same_bits(&BigFloat::zero(prec)));
        assert!(s_neg.im.same_bits(&BigFloat::from_i64(-2, prec)));

        let s_pos = Complex::from_re_im(-4.0, 0.0, prec).sqrt();
        assert!(s_pos.re.same_bits(&BigFloat::zero(prec)));
        assert!(s_pos.im.same_bits(&BigFloat::from_i64(2, prec)));

        // arg over all four signed-zero combinations
        let pi = BigFloat::pi(prec);
        assert!(Complex::from_re_im(0.0, 0.0, prec)
            .arg()
            .same_bits(&BigFloat::zero(prec)));
        assert!(Complex::from_re_im(0.0, -0.0, prec)
            .arg()
            .same_bits(&BigFloat::neg_zero(prec)));
        assert!(Complex::from_re_im(-0.0, 0.0, prec).arg().same_bits(&pi));
        assert!(Complex::from_re_im(-0.0, -0.0, prec)
            .arg()
            .same_bits(&pi.neg_exact()));

        // Branch cuts on inverse functions for both sides of zero
        let hp = BigFloat::frac_pi_2(prec);
        let neg_two_p = Complex::from_re_im(-2.0, 0.0, prec);
        let neg_two_m = Complex::from_re_im(-2.0, -0.0, prec);
        assert!(neg_two_p.acosh().im.same_bits(&pi));
        assert!(neg_two_m.acosh().im.same_bits(&pi.neg_exact()));
        assert!(neg_two_p.atanh().im.same_bits(&hp));
        assert!(neg_two_m.atanh().im.same_bits(&hp.neg_exact()));
        assert!(neg_two_p.asin().im.is_sign_positive());
        assert!(neg_two_m.asin().im.is_sign_negative());
        assert!(neg_two_p.acos().im.is_sign_negative());
        assert!(neg_two_m.acos().im.is_sign_positive());

        let imag_p = Complex::from_re_im(0.0, 2.0, prec);
        let imag_m = Complex::from_re_im(-0.0, 2.0, prec);
        assert!(imag_p.atan().re.same_bits(&hp));
        assert!(imag_m.atan().re.same_bits(&hp.neg_exact()));
        assert!(imag_p.asinh().re.is_sign_positive());
        assert!(imag_m.asinh().re.is_sign_negative());

        // conj and proj (C99 Annex G cproj)
        let c = Complex::from_re_im(3.0, -0.0, prec).conj();
        assert!(c.re.same_bits(&BigFloat::from_i64(3, prec)));
        assert!(c.im.same_bits(&BigFloat::zero(prec)));

        let pr = Complex::from_re_im(f64::NEG_INFINITY, -0.0, prec).proj();
        assert!(pr.re.same_bits(&BigFloat::infinity(prec)));
        assert!(pr.im.same_bits(&BigFloat::neg_zero(prec)));
        let pr_nan = Complex::from_re_im(f64::NAN, f64::INFINITY, prec).proj();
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
        let out = Complex::from_re_im(2.0, 0.0, prec).asin();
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
            let z = Complex::from_re_im(x, y, prec);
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
            let r_i = z.pow(Complex::from_re_im(0.0, 1.0, prec));
            assert_eq!(r_i.precision(), prec);
        }

        // Exact sqrt(-4 - 0i) == (-4 - 0i)^0.5 == +0 - 2i
        let p_half = Complex::from_re_im(-4.0, -0.0, prec).powf(BigFloat::from_f64(0.5, prec));
        assert!(p_half.re.same_bits(&BigFloat::zero(prec)));
        assert!(p_half.im.same_bits(&BigFloat::from_i64(-2, prec)));

        // Compound assignment operators on Complex<BigFloat>
        let mut acc = Complex::from_re_im(2.0, 3.0, prec);
        acc += Complex::from_re_im(1.0, -1.0, prec);
        acc -= Complex::from_re_im(1.0, 0.0, prec);
        acc *= Complex::from_re_im(0.0, 1.0, prec);
        acc /= Complex::from_re_im(0.0, 1.0, prec);
        assert_eq!(acc, Complex::from_re_im(2.0, 2.0, prec));
    }
}

#[test]
fn extreme_exponents_midpoints_and_trig_cancellation_regressions() {
    // 1. EMAX-boundary termination in BigFloat::tanh, Complex::tan, and Complex::tanh
    let huge = BigFloat::one(53).mul_pow2(BigFloat::EMAX - 1);
    assert!(huge.tanh().same_bits(&BigFloat::one(53)));
    let t_huge = Complex::new(BigFloat::one(53), huge.clone()).tan();
    assert!(t_huge.re.same_bits(&BigFloat::zero(53)));
    assert!(t_huge.im.same_bits(&BigFloat::one(53)));
    let th_huge = Complex::new(huge, BigFloat::one(53)).tanh();
    assert!(th_huge.re.same_bits(&BigFloat::one(53)));
    assert!(th_huge.im.same_bits(&BigFloat::zero(53)));

    // 2. Exact rounding midpoints and overflow/underflow in pow and powi
    let z_mid = Complex::from_re_im(1.0, 2.0_f64.powi(-27), 53);
    let w_two = Complex::from_re_im(2.0, 0.0, 53);
    for out in [z_mid.powi(2), z_mid.pow(&w_two)] {
        assert!(out.re.same_bits(&BigFloat::one(53)));
        assert!(out.im.same_bits(&BigFloat::from_f64(2.0_f64.powi(-26), 53)));
    }
    // Pythagorean half-integer exact midpoint: (3 + 4i)^1.5 = 2 + 11i -> 2 + 12i at p=3
    let pyth = Complex::from_re_im(3.0, 4.0, 3).pow(Complex::from_re_im(1.5, 0.0, 3));
    assert_complex_hex(&pyth, "0x1p+1", "0x1.8p+3", 3, "pow((3+4i),1.5)@p3");

    let ov = Complex::new(
        BigFloat::one(53).mul_pow2(100_000_000),
        BigFloat::one(53).mul_pow2(99_999_999),
    )
    .powi(20);
    assert!(ov.re.is_infinite() && ov.im.is_infinite());
    let un = Complex::new(
        BigFloat::one(53).mul_pow2(-100_000_000),
        BigFloat::one(53).mul_pow2(-100_000_001),
    )
    .powi(20);
    assert!(un.re.is_zero() && un.im.is_zero());

    // 3. MPFR RNE underflow threshold at EMIN and asinh(min_normal)
    let min_norm = BigFloat::one(53).mul_pow2(BigFloat::EMIN - 1);
    assert!(min_norm.asinh().same_bits(&min_norm));
    let half = BigFloat::from_f64(0.5, 53);
    let exact_tie = BigFloat::from_f64(0.5, 53).mul_pow2(BigFloat::EMIN);
    assert!((&exact_tie * &half).same_bits(&BigFloat::zero(53)));
    let above_tie = BigFloat::from_f64(0.75, 53).mul_pow2(BigFloat::EMIN);
    assert!((&above_tie * &half).same_bits(&min_norm));

    // 4. Extreme-scale sqrt, div, and mul overflow cancellation
    let sq_ext = Complex::new(
        BigFloat::one(53).mul_pow2(600_000_000),
        BigFloat::one(53).mul_pow2(-600_000_000),
    )
    .sqrt();
    assert!(sq_ext
        .re
        .same_bits(&BigFloat::one(53).mul_pow2(300_000_000)));
    assert!(sq_ext
        .im
        .same_bits(&BigFloat::one(53).mul_pow2(-900_000_001)));

    let a_ext = Complex::new(
        BigFloat::one(53).mul_pow2(600_000_000),
        BigFloat::one(53).mul_pow2(-500_000_000),
    );
    let b_ext = Complex::new(
        BigFloat::one(53).mul_pow2(400_000_000),
        BigFloat::one(53).mul_pow2(-1_000_000_000),
    );
    let q_ext = &a_ext / &b_ext;
    assert!(q_ext.re.same_bits(&BigFloat::one(53).mul_pow2(200_000_000)));
    assert!(q_ext
        .im
        .same_bits(&BigFloat::one(53).mul_pow2(-900_000_000)));

    let big_half = BigFloat::one(53).mul_pow2(1 << 29);
    let z_ov = Complex::new(big_half.clone(), big_half);
    let prod_ov = &z_ov * &z_ov;
    assert!(prod_ov.re.same_bits(&BigFloat::zero(53)));
    assert!(prod_ov.im.same_bits(&BigFloat::infinity(53)));

    // 5. C99 Annex G.5.1 (Inf, -Inf) / finite_nonzero
    let inf_div = Complex::from_re_im(f64::INFINITY, f64::NEG_INFINITY, 53)
        / Complex::from_re_im(2.0, -3.0, 53);
    assert!(inf_div.re.same_bits(&BigFloat::infinity(53)));
    assert!(inf_div.im.same_bits(&BigFloat::infinity(53)));

    // 6. pow(2, i*pi/ln(2)) near-zero sin(b) cancellation golden vectors (GNU MPC 1.4.1)
    const POW_NEAR_PI: &[(u32, &str, &str)] = &[
        (53, "-0x1p+0", "-0x1.145a7dd097c11p-52"),
        (113, "-0x1p+0", "0x1.fe4e05287f78c3d26f025fca9157p-112"),
        (
            256,
            "-0x1p+0",
            "0x1.1bbf1b45609252385ef272b54c80299ad32342ab692abc19d36dbe8debb8d612p-254",
        ),
    ];
    for &(prec, re_hex, im_hex) in POW_NEAR_PI {
        let w_im = BigFloat::pi(prec).div_prec(&BigFloat::ln_2(prec), prec);
        let out = Complex::from_re_im(2.0, 0.0, prec).pow(Complex::new(BigFloat::zero(prec), w_im));
        assert_complex_hex(&out, re_hex, im_hex, prec, "pow(2, i*pi/ln2)");
    }
}
