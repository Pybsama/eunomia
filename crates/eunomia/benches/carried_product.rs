//! Benchmarks for [`carried_power_product`] ordinary-path throughput vs naive
//! sequential evaluation and cold-path exponent-carried recovery (#373).

use criterion::{black_box, criterion_group, criterion_main, Criterion};
use eunomia::{carried_power_product, FloatElement};
use std::time::Duration;

#[inline]
fn naive_product<T: FloatElement>(scale: T, terms: &[(T, u32)]) -> T {
    terms
        .iter()
        .copied()
        .fold(scale, |acc, (base, exp)| acc * base.powu(exp))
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

    group.finish();
}

criterion_group!(benches, carried_product_benchmarks);
criterion_main!(benches);
