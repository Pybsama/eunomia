//! Benchmarks for [`RealElement::fused_product_sum`] (#364).

use criterion::{black_box, criterion_group, criterion_main, Criterion};
use eunomia::RealElement;
use std::time::Duration;

fn fused_product_sum_benchmarks(c: &mut Criterion) {
    let mut group = c.benchmark_group("fused_product_sum");
    group.sample_size(20);
    group.warm_up_time(Duration::from_millis(200));
    group.measurement_time(Duration::from_secs(1));

    let ordinary64 = ([1.234_567_89_f64, 9.876_543_21], [0.25, 0.75], 0.0);
    let quantile_opposite64 = (
        [
            -f64::from_bits(0x4008_0000_0000_0003),
            f64::from_bits(0x3FF0_0000_0000_0001),
        ],
        [0.25, 0.75],
        0.0,
    );
    let cancel64 = ([1.0 + f64::EPSILON, -1.0], [1.0 - f64::EPSILON, 1.0], 0.0);
    let ordinary32 = ([1.234_567_f32, 9.876_543], [0.25, 0.75], 0.0);

    group.bench_function("f64_ordinary_zero_addend", |b| {
        b.iter(|| {
            black_box(f64::fused_product_sum(
                black_box(ordinary64.0),
                black_box(ordinary64.1),
                black_box(ordinary64.2),
            ))
        });
    });
    group.bench_function("f64_quantile_opposite_sign", |b| {
        b.iter(|| {
            black_box(f64::fused_product_sum(
                black_box(quantile_opposite64.0),
                black_box(quantile_opposite64.1),
                black_box(quantile_opposite64.2),
            ))
        });
    });
    group.bench_function("f64_cancellation", |b| {
        b.iter(|| {
            black_box(f64::fused_product_sum(
                black_box(cancel64.0),
                black_box(cancel64.1),
                black_box(cancel64.2),
            ))
        });
    });
    group.bench_function("f32_ordinary_zero_addend", |b| {
        b.iter(|| {
            black_box(f32::fused_product_sum(
                black_box(ordinary32.0),
                black_box(ordinary32.1),
                black_box(ordinary32.2),
            ))
        });
    });
    group.bench_function("f64_fma_baseline", |b| {
        b.iter(|| {
            let l = black_box(ordinary64.0);
            let r = black_box(ordinary64.1);
            black_box(l[0].mul_add(r[0], l[1] * r[1]))
        });
    });

    group.finish();
}

criterion_group!(benches, fused_product_sum_benchmarks);
criterion_main!(benches);
