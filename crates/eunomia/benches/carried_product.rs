//! Benchmarks for [`carried_power_product`] ordinary-path throughput vs naive
//! sequential evaluation and cold-path exponent-carried recovery (#373).

use criterion::measurement::WallTime;
use criterion::{black_box, criterion_group, criterion_main, BenchmarkGroup, Criterion};
use eunomia::{carried_power_product, FloatElement};
use std::time::Duration;

#[inline]
fn naive_product<T: FloatElement>(scale: T, terms: &[(T, u32)]) -> T {
    terms
        .iter()
        .copied()
        .fold(scale, |acc, (base, exp)| acc * base.powu(exp))
}

/// Both exact-zero entry routes and a late zero after normal products.
/// Every fixture is finite and exact; the naive product is a valid
/// throughput control here, but not for the separate range witnesses.
fn zero_benchmarks<T: FloatElement>(group: &mut BenchmarkGroup<'_, WallTime>, scalar: &str) {
    let one = T::ONE;
    let two = T::from_f64(2.0);
    let negative_zero = T::from_f64(-0.0);
    let cases = [
        (
            "zero_coefficient",
            negative_zero,
            [(two, 2), (one, 1), (two, 1)],
        ),
        ("zero_first", one, [(negative_zero, 1), (two, 2), (one, 1)]),
        ("zero_last", one, [(two, 2), (one, 1), (negative_zero, 1)]),
    ];
    for (name, coefficient, factors) in cases {
        assert_eq!(
            carried_power_product(coefficient, factors)
                .to_f64()
                .to_bits(),
            (-0.0_f64).to_bits()
        );
        assert_eq!(
            naive_product(coefficient, &factors).to_f64().to_bits(),
            (-0.0_f64).to_bits()
        );
        group.bench_function(format!("{scalar}_{name}_carried"), |b| {
            b.iter(|| {
                black_box(carried_power_product(
                    black_box(coefficient),
                    black_box(factors),
                ))
            });
        });
        group.bench_function(format!("{scalar}_{name}_naive"), |b| {
            b.iter(|| black_box(naive_product(black_box(coefficient), black_box(&factors))));
        });
    }
}

fn carried_product_benchmarks(c: &mut Criterion) {
    let mut group = c.benchmark_group("carried_product");
    group.sample_size(20);
    group.warm_up_time(Duration::from_millis(200));
    group.measurement_time(Duration::from_secs(1));

    let ordinary64 = (
        0.125_f64,
        [(1.35_f64, 2_u32), (0.85_f64, 1_u32), (2.1_f64, 1_u32)],
    );
    let ordinary32 = (
        0.125_f32,
        [(1.35_f32, 2_u32), (0.85_f32, 1_u32), (2.1_f32, 1_u32)],
    );
    let subnormal64 = (2.0_f64.powi(1000), [(3.0 * 2.0_f64.powi(-539), 2_u32)]);
    let cancel64 = (
        1.0_f64,
        [
            (2.0_f64.powi(100), (1_u32 << 30) - 1),
            (2.0_f64.powi(-100), (1_u32 << 30) - 1),
        ],
    );

    group.bench_function("f64_ordinary_carried", |b| {
        b.iter(|| {
            let (k, terms) = black_box(ordinary64);
            black_box(carried_power_product(k, terms))
        });
    });
    group.bench_function("f64_ordinary_naive_baseline", |b| {
        b.iter(|| {
            let (k, terms) = black_box(ordinary64);
            black_box(naive_product(k, &terms))
        });
    });
    group.bench_function("f32_ordinary_carried", |b| {
        b.iter(|| {
            let (k, terms) = black_box(ordinary32);
            black_box(carried_power_product(k, terms))
        });
    });
    group.bench_function("f32_ordinary_naive_baseline", |b| {
        b.iter(|| {
            let (k, terms) = black_box(ordinary32);
            black_box(naive_product(k, &terms))
        });
    });
    group.bench_function("f64_subnormal_recovery", |b| {
        b.iter(|| {
            let (k, terms) = black_box(subnormal64);
            black_box(carried_power_product(k, terms))
        });
    });
    group.bench_function("f64_dyadic_cancel_2p30", |b| {
        b.iter(|| {
            let (k, terms) = black_box(cancel64);
            black_box(carried_power_product(k, terms))
        });
    });

    zero_benchmarks::<f32>(&mut group, "f32");
    zero_benchmarks::<f64>(&mut group, "f64");
    group.finish();
}

criterion_group!(benches, carried_product_benchmarks);
criterion_main!(benches);
