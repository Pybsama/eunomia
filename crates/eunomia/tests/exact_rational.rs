//! Tests for `eunomia::exact::{BigInt, Rational}`, including Hilbert H₅/H₈,
//! 6×6 Vandermonde solves with exact zero residual, float round-trips, and
//! `DoubleWord` accuracy against exact `Rational`.

use eunomia::{BigInt, DoubleWord, OrderedField, Rational};

/// Generic Gaussian elimination with partial pivoting over any [`OrderedField`].
fn solve_linear<T: OrderedField>(a: &[Vec<T>], b: &[T]) -> Vec<T> {
    let n = b.len();
    let mut m: Vec<Vec<T>> = a
        .iter()
        .enumerate()
        .map(|(i, row)| {
            let mut r = row.clone();
            r.push(b[i].clone());
            r
        })
        .collect();

    for col in 0..n {
        let mut pivot = col;
        let mut best = m[col][col].clone().abs();
        for (row, entry) in m.iter().enumerate().skip(col + 1) {
            let cand = entry[col].clone().abs();
            if cand > best {
                best = cand;
                pivot = row;
            }
        }
        assert!(!best.is_zero(), "singular matrix at column {col}");
        m.swap(col, pivot);
        let p = m[col][col].clone();
        for row in (col + 1)..n {
            let factor = m[row][col].clone() / p.clone();
            m[row][col] = T::zero();
            let pivot_tail: Vec<T> = m[col][(col + 1)..=n].to_vec();
            for (dst, pv) in m[row][(col + 1)..=n].iter_mut().zip(pivot_tail) {
                let sub = factor.clone() * pv;
                *dst = dst.clone() - sub;
            }
        }
    }

    let mut x = vec![T::zero(); n];
    for i in (0..n).rev() {
        let mut sum = m[i][n].clone();
        for j in (i + 1)..n {
            sum = sum - m[i][j].clone() * x[j].clone();
        }
        x[i] = sum / m[i][i].clone();
    }
    x
}

fn assert_exact_solve(a: &[Vec<Rational>], x_true: &[Rational]) {
    let n = x_true.len();
    let b: Vec<Rational> = (0..n)
        .map(|i| (0..n).fold(Rational::zero(), |acc, j| acc + (&a[i][j] * &x_true[j])))
        .collect();
    let x_hat = solve_linear(a, &b);
    assert_eq!(x_hat, x_true);
    for (i, row) in a.iter().enumerate() {
        let ax = (0..n).fold(Rational::zero(), |acc, j| acc + (&row[j] * &x_hat[j]));
        assert_eq!(ax - &b[i], Rational::zero(), "nonzero residual at row {i}");
    }
}

#[test]
fn bigint_arithmetic_gcd_shifts_and_display() {
    let a = BigInt::from(123_456_789_012_345_678_901_234_567_890_i128);
    let b = BigInt::from(-98_765_432_109_876_543_210_987_654_321_i128);
    assert_eq!(a.to_string(), "123456789012345678901234567890");
    assert_eq!(b.to_string(), "-98765432109876543210987654321");
    assert_eq!((&a + &b) - &b, a);
    let (q, r) = a.div_rem(&b);
    assert_eq!(&q * &b + &r, a);
    assert!(r.abs() < b.abs());
    assert_eq!(BigInt::from(48).gcd(&BigInt::from(-18)), BigInt::from(6));
    assert_eq!(BigInt::zero().gcd(&BigInt::from(-42)), BigInt::from(42));
    assert_eq!((BigInt::one() << 100) >> 100, BigInt::one());
    let big_sq = &a * &a;
    assert_eq!(big_sq.div_rem(&a), (a, BigInt::zero()));
}

#[test]
fn rational_canonical_form_and_field_axioms() {
    let r1 = Rational::from_ratio(6, -9).expect("valid exact rational");
    let r2 = Rational::from_ratio(-2, 3).expect("valid exact rational");
    assert_eq!(r1, r2);
    assert_eq!(r1.numer(), &BigInt::from(-2));
    assert_eq!(r1.denom(), &BigInt::from(3));
    assert_eq!(r1.to_string(), "-2/3");
    assert!(Rational::from_ratio(1, 0).is_none());
    assert_eq!(
        Rational::from_ratio(0, -5).expect("valid exact rational"),
        Rational::zero()
    );
    assert_eq!(
        Rational::from_ratio(8, 4)
            .expect("valid exact rational")
            .to_string(),
        "2"
    );
    assert_eq!((&r1 * r1.recip()), Rational::one());
    assert!((&r1 + Rational::from_ratio(2, 3).expect("valid exact rational")).is_zero());
    assert!(r1 < Rational::zero());
    assert!(
        Rational::from_ratio(1, 3).expect("valid exact rational")
            < Rational::from_ratio(1, 2).expect("valid exact rational")
    );
}

#[test]
fn rational_float_conversions_are_exact_and_correctly_rounded() {
    for &x in &[
        0.0_f64,
        1.0,
        -1.5,
        core::f64::consts::PI,
        f64::MIN_POSITIVE,
        f64::from_bits(1),
        f64::from_bits(7),
        f64::MAX,
        -f64::MAX,
    ] {
        let r = Rational::from_f64_exact(x).expect("valid exact rational");
        assert_eq!(
            r.to_f64().to_bits(),
            x.to_bits(),
            "round-trip failed for {x:e}"
        );
    }
    assert!(Rational::from_f64_exact(f64::NAN).is_none());
    assert!(Rational::from_f64_exact(f64::INFINITY).is_none());

    // Exact ties-to-even midpoint at 1 + 2^-53 -> 1.0 (even).
    let tie_even = Rational::one() + Rational::new(BigInt::one(), BigInt::one() << 53);
    assert_eq!(tie_even.to_f64(), 1.0);
    // Exact ties-to-even midpoint at 1 + 3*2^-53 -> 1 + 2*2^-52 (even).
    let tie_odd = Rational::one() + Rational::new(BigInt::from(3), BigInt::one() << 53);
    assert_eq!(tie_odd.to_f64(), 1.0 + 2.0 * f64::EPSILON);

    // f32 round-trips including subnormals.
    for &x in &[
        0.0_f32,
        1.0,
        -3.25,
        f32::MIN_POSITIVE,
        f32::from_bits(1),
        f32::MAX,
    ] {
        let r = Rational::from_f32_exact(x).expect("valid exact rational");
        assert_eq!(r.to_f32().to_bits(), x.to_bits());
    }
    // Overflow to ±inf.
    let huge = Rational::from_integer(BigInt::one() << 1024);
    assert_eq!(huge.to_f64(), f64::INFINITY);
    assert_eq!((-huge).to_f64(), f64::NEG_INFINITY);
}

#[test]
fn exact_hilbert_h5_h8_and_vandermonde_6x6_zero_residual() {
    for n in [5_usize, 8] {
        let h: Vec<Vec<Rational>> = (0..n)
            .map(|i| {
                (0..n)
                    .map(|j| {
                        Rational::from_ratio(1, (i + j + 1) as i64).expect("valid exact rational")
                    })
                    .collect()
            })
            .collect();
        let x_true: Vec<Rational> = (1..=n).map(|k| Rational::from(k as i64)).collect();
        assert_exact_solve(&h, &x_true);
    }

    let nodes = [1_i64, -2, 3, -5, 7, 11];
    let v: Vec<Vec<Rational>> = nodes
        .iter()
        .map(|&node| {
            let xn = Rational::from(node);
            let mut pow = Rational::one();
            (0..6)
                .map(|_| {
                    let cur = pow.clone();
                    pow = &pow * &xn;
                    cur
                })
                .collect()
        })
        .collect();
    let x_true: Vec<Rational> = (0..6)
        .map(|k| {
            Rational::from_ratio((k as i64) * 2 - 5, (k as i64) + 2).expect("valid exact rational")
        })
        .collect();
    assert_exact_solve(&v, &x_true);
}

#[test]
fn double_word_matches_exact_rational_within_one_dw_ulp() {
    let pairs = [
        (
            DoubleWord::from_sum(1.0, 2.0_f64.powi(-60)),
            DoubleWord::from_sum(1.0, -2.0_f64.powi(-55)),
        ),
        (
            DoubleWord::from_sum(core::f64::consts::PI, 1.224_646_799_147_353_2e-16),
            DoubleWord::from_sum(core::f64::consts::E, 1.445_646_891_729_250_2e-16),
        ),
        (
            DoubleWord::from_sum(1e5, 1e-12),
            DoubleWord::from_sum(-1e5, 3e-12),
        ),
        (DoubleWord::from_f64(7.0), DoubleWord::from_f64(3.0)),
    ];
    let dw_to_rat = |d: DoubleWord| {
        Rational::from_f64_exact(d.hi).expect("valid exact rational")
            + Rational::from_f64_exact(d.lo).expect("valid exact rational")
    };
    let tol = Rational::new(BigInt::one(), BigInt::one() << 102);

    for (a, b) in pairs {
        let ra = dw_to_rat(a);
        let rb = dw_to_rat(b);
        for (op, dw_res, exact) in [
            ("+", a + b, &ra + &rb),
            ("-", a - b, &ra - &rb),
            ("*", a * b, &ra * &rb),
            ("/", a / b, &ra / &rb),
        ] {
            let err = (dw_to_rat(dw_res) - &exact).abs();
            let scale = exact.abs().max(Rational::one());
            assert!(
                err <= &scale * &tol,
                "DoubleWord {op} on ({a:?}, {b:?}): err={err} > 2^-102 * {scale} (dw={dw_res:?})"
            );
        }
    }
}
