//! Adversarial enclosure tests for [`Interval`] against exact [`Rational`]
//! endpoint arithmetic, plus [`Uncertified`] API verification.

use eunomia::{Interval, Rational, RealField, Uncertified};

type I64 = Interval<f64>;
type I32 = Interval<f32>;

fn rat_f64(x: f64) -> Rational {
    Rational::from_f64_exact(x).expect("valid interval test value")
}

fn rat_f32(x: f32) -> Rational {
    Rational::from_f32_exact(x).expect("valid interval test value")
}

fn assert_encloses_f64(iv: Interval<f64>, exact_lo: &Rational, exact_hi: &Rational, label: &str) {
    let lo_ok = iv.lo() == f64::NEG_INFINITY || rat_f64(iv.lo()) <= *exact_lo;
    let hi_ok = iv.hi() == f64::INFINITY || rat_f64(iv.hi()) >= *exact_hi;
    assert!(
        lo_ok && hi_ok,
        "{label}: {iv} failed to enclose [{exact_lo}, {exact_hi}]"
    );
    if iv.is_finite() {
        let exact_w = exact_hi - exact_lo;
        let max_lo_slack = rat_f64(iv.lo().abs().max(f64::MIN_POSITIVE) * f64::EPSILON * 2.0);
        let max_hi_slack = rat_f64(iv.hi().abs().max(f64::MIN_POSITIVE) * f64::EPSILON * 2.0);
        let iv_w = rat_f64(iv.hi()) - rat_f64(iv.lo());
        assert!(
            iv_w <= &exact_w + &max_lo_slack + &max_hi_slack,
            "{label}: width too loose: {iv}"
        );
    }
}

fn assert_encloses_f32(iv: Interval<f32>, exact_lo: &Rational, exact_hi: &Rational, label: &str) {
    let lo_ok = iv.lo() == f32::NEG_INFINITY || rat_f32(iv.lo()) <= *exact_lo;
    let hi_ok = iv.hi() == f32::INFINITY || rat_f32(iv.hi()) >= *exact_hi;
    assert!(
        lo_ok && hi_ok,
        "{label}: {iv} failed to enclose [{exact_lo}, {exact_hi}]"
    );
}

#[test]
fn f64_interval_ops_enclose_exact_rational_range() {
    let intervals = [
        I64::new(1.0_f64, 1.0 + f64::EPSILON),
        I64::new(-3.0_f64, 2.0),
        I64::new(0.1_f64, 0.3),
        I64::new(-1.0_f64, -1e-12),
        I64::new(1e-12_f64, 1e12),
        I64::new(f64::from_bits(1), f64::from_bits(7)),
        I64::new(f64::MAX / 2.0, f64::MAX),
    ];

    for a in intervals {
        let al = rat_f64(a.lo());
        let ah = rat_f64(a.hi());
        for b in intervals {
            let bl = rat_f64(b.lo());
            let bh = rat_f64(b.hi());

            // Add
            assert_encloses_f64(a + b, &(&al + &bl), &(&ah + &bh), "add");
            // Sub
            assert_encloses_f64(a - b, &(&al - &bh), &(&ah - &bl), "sub");
            // Mul
            let prods = [&al * &bl, &al * &bh, &ah * &bl, &ah * &bh];
            let p_lo = prods.iter().min().expect("valid interval test value");
            let p_hi = prods.iter().max().expect("valid interval test value");
            assert_encloses_f64(a * b, p_lo, p_hi, "mul");
            // Div when divisor avoids 0
            if b.lo() > 0.0 || b.hi() < 0.0 {
                let quots = [&al / &bl, &al / &bh, &ah / &bl, &ah / &bh];
                let q_lo = quots.iter().min().expect("valid interval test value");
                let q_hi = quots.iter().max().expect("valid interval test value");
                assert_encloses_f64(a / b, q_lo, q_hi, "div");
            } else {
                assert_eq!(a / b, I64::entire());
            }
        }
        if a.lo() > 0.0 || a.hi() < 0.0 {
            let r_lo = ah.recip();
            let r_hi = al.recip();
            assert_encloses_f64(a.recip(), &r_lo, &r_hi, "recip");
        }
        // Sqrt verified by squaring the exact endpoints: lo^2 <= a.lo_clamped, hi^2 >= a.hi
        match a.try_sqrt() {
            None => assert!(a.hi() < 0.0),
            Some(s) => {
                let lo_c = rat_f64(a.lo().max(0.0));
                let sl = rat_f64(s.lo());
                let sh = rat_f64(s.hi());
                assert!(&sl * &sl <= lo_c, "sqrt lo too high: {a} -> {s}");
                assert!(&sh * &sh >= ah, "sqrt hi too low: {a} -> {s}");
                if s.is_finite() && s.lo() > 0.0 {
                    let next = rat_f64(RealField::next_up(s.lo()));
                    assert!(&next * &next > lo_c, "sqrt lo not tight: {a} -> {s}");
                }
            }
        }
    }
}

#[test]
fn f32_interval_ops_enclose_exact_rational_range() {
    let intervals = [
        I32::new(1.0_f32, 1.0 + f32::EPSILON),
        I32::new(-2.5_f32, 3.25),
        I32::new(0.1_f32, 0.3),
        I32::new(f32::from_bits(1), f32::from_bits(5)),
        I32::new(f32::MAX / 2.0, f32::MAX),
    ];
    for a in intervals {
        let al = rat_f32(a.lo());
        let ah = rat_f32(a.hi());
        for b in intervals {
            let bl = rat_f32(b.lo());
            let bh = rat_f32(b.hi());
            assert_encloses_f32(a + b, &(&al + &bl), &(&ah + &bh), "f32 add");
            assert_encloses_f32(a - b, &(&al - &bh), &(&ah - &bl), "f32 sub");
            let prods = [&al * &bl, &al * &bh, &ah * &bl, &ah * &bh];
            assert_encloses_f32(
                a * b,
                prods.iter().min().expect("valid interval test value"),
                prods.iter().max().expect("valid interval test value"),
                "f32 mul",
            );
            if b.lo() > 0.0 || b.hi() < 0.0 {
                let quots = [&al / &bl, &al / &bh, &ah / &bl, &ah / &bh];
                assert_encloses_f32(
                    a / b,
                    quots.iter().min().expect("valid interval test value"),
                    quots.iter().max().expect("valid interval test value"),
                    "f32 div",
                );
            }
        }
        if let Some(s) = a.try_sqrt() {
            let lo_c = rat_f32(a.lo().max(0.0));
            let sl = rat_f32(s.lo());
            let sh = rat_f32(s.hi());
            assert!(&sl * &sl <= lo_c);
            assert!(&sh * &sh >= ah);
        }
    }
}

#[test]
fn special_div_zero_and_uncertified_marker() {
    let pos = I64::new(1.0_f64, 2.0);
    let zero_pos = I64::new(0.0_f64, 2.0);
    let zero_neg = I64::new(-2.0_f64, 0.0);
    let straddle = I64::new(-1.0_f64, 1.0);
    assert_eq!(zero_pos.recip(), I64::new(0.5, f64::INFINITY));
    assert_eq!(zero_neg.recip(), I64::new(f64::NEG_INFINITY, -0.5));
    assert_eq!(straddle.recip(), I64::entire());
    assert_eq!(pos / straddle, I64::entire());
    assert!(I64::new(-4.0_f64, -1.0).try_sqrt().is_none());
    assert_eq!(I64::new(-4.0_f64, 9.0).try_sqrt(), Some(I64::new(0.0, 3.0)));

    // Transcendentals return explicit Uncertified<Interval<T>>.
    let e: Uncertified<I64> = I64::point(1.0_f64).exp_uncertified();
    assert!((e.as_inner_uncertified().lo() - core::f64::consts::E).abs() <= 4.0 * f64::EPSILON);
    assert!(e.into_inner_uncertified().is_finite());
    assert!(I64::new(-1.0_f64, 0.0).ln_uncertified().is_none());
    let l: Uncertified<I64> = I64::point(1.0_f64)
        .ln_uncertified()
        .expect("valid interval test value");
    assert_eq!(l.into_inner_uncertified(), I64::point(0.0));
    let s: Uncertified<I64> = I64::new(0.0, 1.0).sin_uncertified();
    assert_eq!(s.into_inner_uncertified(), I64::new(-1.0, 1.0));
    let c: Uncertified<I64> = I64::point(0.0_f64).cos_uncertified();
    assert_eq!(c.into_inner_uncertified(), I64::point(1.0));
}
