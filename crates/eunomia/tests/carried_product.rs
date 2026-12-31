//! Independent regression tests for `FloatElement::is_normal`,
//! `FloatElement::powu`, `CarriedFinite`, `CarriedProduct`, and
//! `carried_power_product` (ryancinsight/eunomia#373, prometheus#131).

#![allow(clippy::float_cmp)]

use core::alloc::{GlobalAlloc, Layout};
use core::cell::Cell;
use std::alloc::System;

use eunomia::{
    carried_power_product, Bf16, Bf4, Bf8, CarriedFinite, CarriedProduct, DoubleWord, FloatElement,
    NumericElement, F16, F32, F4, F64, F8,
};

struct CountingAlloc;

thread_local! {
    static THREAD_ALLOCATIONS: Cell<usize> = const { Cell::new(0) };
}

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let _ = THREAD_ALLOCATIONS.try_with(|count| count.set(count.get() + 1));
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;

fn assert_signed_zero_f64(value: f64, negative: bool) {
    assert_eq!(value, 0.0);
    assert_eq!(value.is_sign_negative(), negative);
}

fn assert_signed_zero_f32(value: f32, negative: bool) {
    assert_eq!(value, 0.0);
    assert_eq!(value.is_sign_negative(), negative);
}

#[test]
fn exact_dyadic_cancellation_past_i32_exponent_range() {
    let n = (1_u32 << 30) - 1;

    // binary64 and F64: ±100 * (2^30 - 1) = ±107_374_182_300 exceeds i32.
    let big64 = 2.0_f64.powi(100);
    let small64 = 2.0_f64.powi(-100);
    assert_eq!(
        carried_power_product(1.0_f64, [(big64, n), (small64, n)]),
        1.0
    );
    assert_eq!(
        carried_power_product(1.0_f64, [(small64, n), (big64, n)]),
        1.0
    );
    assert_eq!(
        carried_power_product(1.0_f64, [(big64, n), (small64, n - 1)]),
        big64
    );
    assert_eq!(
        carried_power_product(1.0_f64, [(small64, n - 1), (big64, n)]),
        big64
    );
    assert_eq!(
        carried_power_product(F64(1.0), [(F64(big64), n), (F64(small64), n)]),
        F64(1.0)
    );
    assert_eq!(
        carried_power_product(F64(1.0), [(F64(big64), n), (F64(small64), n - 1)]),
        F64(big64)
    );

    // binary32 and F32: same witness is representable in binary32.
    let big32 = 2.0_f32.powi(100);
    let small32 = 2.0_f32.powi(-100);
    assert_eq!(
        carried_power_product(1.0_f32, [(big32, n), (small32, n)]),
        1.0
    );
    assert_eq!(
        carried_power_product(1.0_f32, [(small32, n), (big32, n)]),
        1.0
    );
    assert_eq!(
        carried_power_product(1.0_f32, [(big32, n), (small32, n - 1)]),
        big32
    );
    assert_eq!(
        carried_power_product(F32(1.0), [(F32(big32), n), (F32(small32), n)]),
        F32(1.0)
    );
    assert_eq!(
        carried_power_product(F32(1.0), [(F32(big32), n), (F32(small32), n - 1)]),
        F32(big32)
    );
}

#[test]
fn prometheus_131_overflow_and_subnormal_witnesses() {
    // Overflow witnesses (binary64 / F64 and binary32 / F32).
    assert_eq!(
        carried_power_product(2.0_f64.powi(-600), [(2.0_f64.powi(600), 2)]),
        2.0_f64.powi(600)
    );
    assert_eq!(
        carried_power_product(F64(2.0_f64.powi(-600)), [(F64(2.0_f64.powi(600)), 2)]),
        F64(2.0_f64.powi(600))
    );
    assert_eq!(
        carried_power_product(2.0_f32.powi(-80), [(2.0_f32.powi(80), 2)]),
        2.0_f32.powi(80)
    );
    assert_eq!(
        carried_power_product(F32(2.0_f32.powi(-80)), [(F32(2.0_f32.powi(80)), 2)]),
        F32(2.0_f32.powi(80))
    );

    // Subnormal intermediate rounding witnesses (c^2 rounds to min-subnormal in naive evaluation).
    let k64 = 2.0_f64.powi(1000);
    let c64 = 3.0 * 2.0_f64.powi(-539);
    let exact64 = 9.0 * 2.0_f64.powi(-78);
    assert_eq!(carried_power_product(k64, [(c64, 2)]), exact64);
    assert_eq!(
        carried_power_product(F64(k64), [(F64(c64), 2)]),
        F64(exact64)
    );
    // Also verify split product (order-1 factors forming a subnormal partial product).
    assert_eq!(carried_power_product(c64, [(c64, 1), (k64, 1)]), exact64);

    let k32 = 2.0_f32.powi(100);
    let c32 = 3.0 * 2.0_f32.powi(-76);
    let exact32 = 9.0 * 2.0_f32.powi(-52);
    assert_eq!(carried_power_product(k32, [(c32, 2)]), exact32);
    assert_eq!(
        carried_power_product(F32(k32), [(F32(c32), 2)]),
        F32(exact32)
    );
    assert_eq!(carried_power_product(c32, [(c32, 1), (k32, 1)]), exact32);
}

#[test]
fn subnormal_normal_boundaries_and_genuine_overflow_underflow() {
    // Subnormal input lifted back into normal range without precision loss.
    let min_sub64 = f64::from_bits(1);
    assert_eq!(
        carried_power_product(min_sub64, [(2.0_f64.powi(537), 2)]),
        1.0
    );
    let min_sub32 = f32::from_bits(1);
    assert_eq!(
        carried_power_product(min_sub32, [(2.0_f32.powi(75), 2)]),
        2.0
    );

    // Normal inputs landing exactly on a representable subnormal.
    assert_eq!(
        carried_power_product(3.0_f64, [(2.0_f64.powi(-537), 2)]),
        3.0 * f64::from_bits(1)
    );
    assert_eq!(
        carried_power_product(3.0_f32, [(2.0_f32.powi(-74), 2)]),
        f32::from_bits(6) // 3 * 2^-148 = 6 * 2^-149
    );

    // Genuine overflow / underflow keep sign parity.
    assert_eq!(
        carried_power_product(2.0_f64.powi(600), [(2.0_f64.powi(600), 1)]),
        f64::INFINITY
    );
    assert_eq!(
        carried_power_product(2.0_f64.powi(600), [(-2.0_f64.powi(600), 1)]),
        f64::NEG_INFINITY
    );
    assert_eq!(
        carried_power_product(-2.0_f64.powi(600), [(-2.0_f64.powi(600), 2)]),
        f64::NEG_INFINITY
    );
    assert_signed_zero_f64(
        carried_power_product(2.0_f64.powi(-600), [(2.0_f64.powi(-600), 1)]),
        false,
    );
    assert_signed_zero_f64(
        carried_power_product(2.0_f64.powi(-600), [(-2.0_f64.powi(-600), 1)]),
        true,
    );
    assert_signed_zero_f32(
        carried_power_product(2.0_f32.powi(-100), [(-2.0_f32.powi(-100), 3)]),
        true,
    );
}

#[test]
fn signed_zero_parity_and_order_independence() {
    // Exact zero wins over overflowing finite siblings regardless of order.
    assert_signed_zero_f64(carried_power_product(0.0_f64, [(f64::MAX, 2)]), false);
    assert_signed_zero_f64(
        carried_power_product(f64::MAX, [(f64::MAX, 1), (0.0, 1)]),
        false,
    );
    assert_signed_zero_f64(carried_power_product(-0.0_f64, [(-f64::MAX, 3)]), false);
    assert_signed_zero_f64(carried_power_product(-0.0_f64, [(-f64::MAX, 2)]), true);
    assert_signed_zero_f64(
        carried_power_product(f64::MAX, [(-f64::MAX, 3), (0.0, 1)]),
        true,
    );
    assert_signed_zero_f64(carried_power_product(2.0_f64, [(-0.0, 3)]), true);
    assert_signed_zero_f64(carried_power_product(2.0_f64, [(-0.0, 2)]), false);
    assert_signed_zero_f64(carried_power_product(-2.0_f64, [(-0.0, 3)]), false);
    assert_signed_zero_f32(carried_power_product(-0.0_f32, [(-f32::MAX, 2)]), true);
    assert_signed_zero_f32(
        carried_power_product(f32::MAX, [(-f32::MAX, 1), (0.0, 1)]),
        true,
    );

    // Zero exponent yields +1 regardless of base (including ±0, ±inf, NaN).
    assert_eq!(
        carried_power_product(
            3.5_f64,
            [(0.0, 0), (-0.0, 0), (f64::NAN, 0), (f64::INFINITY, 0)]
        ),
        3.5
    );
    assert_signed_zero_f64(
        carried_power_product(-0.0_f64, [(f64::NAN, 0), (f64::INFINITY, 0)]),
        true,
    );
}

#[test]
fn nonfinite_controls_and_zero_infinity_indeterminates() {
    assert!(carried_power_product(0.0_f64, [(f64::INFINITY, 1)]).is_nan());
    assert!(carried_power_product(f64::INFINITY, [(0.0, 1)]).is_nan());
    assert!(carried_power_product(-0.0_f64, [(f64::NEG_INFINITY, 2)]).is_nan());
    assert!(carried_power_product(0.0_f64, [(f64::NAN, 1)]).is_nan());
    assert!(carried_power_product(f64::NAN, [(0.0, 1)]).is_nan());
    assert!(
        carried_power_product(f64::MAX, [(f64::MAX, 1), (0.0, 1), (f64::INFINITY, 1)]).is_nan()
    );

    // Genuine infinity multiplied by finite nonzero (even underflowing) stays signed infinity.
    assert_eq!(
        carried_power_product(f64::INFINITY, [(2.0_f64.powi(-1000), 2)]),
        f64::INFINITY
    );
    assert_eq!(
        carried_power_product(f64::NEG_INFINITY, [(-2.0_f64.powi(-1000), 3)]),
        f64::INFINITY
    );
    assert_eq!(
        carried_power_product(f64::NEG_INFINITY, [(-2.0_f64.powi(-1000), 2)]),
        f64::NEG_INFINITY
    );
    assert_eq!(
        carried_power_product(1.0_f64, [(f64::NEG_INFINITY, 2)]),
        f64::INFINITY
    );
    assert_eq!(
        carried_power_product(1.0_f64, [(f64::NEG_INFINITY, 3)]),
        f64::NEG_INFINITY
    );
}

#[test]
fn checked_i64_exponent_overflow_never_saturates_silently() {
    let huge = CarriedFinite::from_scaled(1.0_f64, i64::MAX).expect("exact i64::MAX fits");
    let two = CarriedFinite::from_finite(2.0_f64).expect("2.0 is finite nonzero");
    assert_eq!(huge.checked_mul(two), None);
    // Exact cancellation with negative exponent stays in range.
    let cancel = huge
        .checked_mul(CarriedFinite::from_scaled(1.0_f64, -i64::MAX).expect("exact -i64::MAX fits"))
        .expect("exact cancellation fits");
    assert_eq!(cancel.to_value(), 1.0);

    // Three-way carry sum `(i64::MAX) + (-1) + (carry=1) == i64::MAX` fits, while
    // `(i64::MAX) + 0 + (carry=1)` overflows.
    let near_max = CarriedFinite::from_scaled(1.5_f64, i64::MAX).expect("i64::MAX fits");
    let half = CarriedFinite::from_scaled(1.5_f64, -1).expect("-1 fits");
    assert_eq!(
        near_max
            .checked_mul(half)
            .expect("3-way sum stays in i64")
            .exponent(),
        i64::MAX
    );
    let one_half = CarriedFinite::from_finite(1.5_f64).expect("1.5 is finite nonzero");
    assert_eq!(near_max.checked_mul(one_half), None);

    // `checked_powu` detects exponent overflow.
    let half_max = CarriedFinite::from_scaled(1.5_f64, i64::MAX / 2).expect("i64::MAX / 2 fits");
    assert_eq!(half_max.checked_powu(3), None);

    // `CarriedProduct` surfaces overflow via `try_to_value() == None` and `to_value().is_nan()`.
    let overflowed = CarriedProduct::from_carried(huge).mul_scalar(2.0_f64);
    assert_eq!(overflowed.try_to_value(), None);
    assert!(overflowed.to_value().is_nan());
    // Overflow remains sticky rather than silently recovering via a subsequent factor.
    assert_eq!(overflowed.mul_scalar(0.5_f64).try_to_value(), None);
    assert_eq!(overflowed.mul_scalar(0.0_f64).try_to_value(), None);
    assert!(overflowed.mul_scalar(f64::NAN).to_value().is_nan());

    // Extreme clamping in `to_value()` at `i64::MIN` and `i64::MAX`.
    assert_eq!(huge.to_value(), f64::INFINITY);
    let tiny = CarriedFinite::from_scaled(-1.5_f64, i64::MIN).expect("i64::MIN fits");
    assert_signed_zero_f64(tiny.to_value(), true);
}

#[test]
fn float_element_is_normal_and_powu_cover_all_formats() {
    // Native and wrapper binary32 / binary64.
    assert!(FloatElement::is_normal(f64::MIN_POSITIVE));
    assert!(!FloatElement::is_normal(0.0_f64));
    assert!(!FloatElement::is_normal(-0.0_f64));
    assert!(!FloatElement::is_normal(f64::from_bits(1)));
    assert!(!FloatElement::is_normal(f64::INFINITY));
    assert!(!FloatElement::is_normal(f64::NAN));
    assert!(FloatElement::is_normal(F64(1.0)));
    assert!(!FloatElement::is_normal(F64(f64::from_bits(1))));
    assert!(FloatElement::is_normal(f32::MIN_POSITIVE));
    assert!(!FloatElement::is_normal(f32::from_bits(1)));
    assert!(FloatElement::is_normal(F32(1.0)));
    assert!(!FloatElement::is_normal(F32(f32::from_bits(1))));

    // Reduced IEEE formats: subnormals in target format are NOT normal even though they are normal in f32!
    assert!(F16::MIN_POSITIVE.is_normal());
    assert!(!F16::ZERO.is_normal());
    assert!(!F16::from_bits(0x0001).is_normal()); // F16 subnormal
    assert!(!F16::INFINITY.is_normal());
    assert!(!F16::NAN.is_normal());

    assert!(Bf16::MIN_POSITIVE.is_normal());
    assert!(!Bf16::ZERO.is_normal());
    assert!(!Bf16::from_bits(0x0001).is_normal()); // Bf16 subnormal
    assert!(!Bf16::INFINITY.is_normal());
    assert!(!Bf16::NAN.is_normal());

    assert!(Bf8::from_f32(1.0).is_normal());
    assert!(!Bf8(0x01).is_normal()); // E5M2 subnormal
    assert!(!Bf8::INFINITY.is_normal());
    assert!(!Bf8::NAN.is_normal());

    // Finite-only formats: exponent 0 is zero/subnormal, top exponent is NaN.
    assert!(F8::from_f32(1.0).is_normal());
    assert!(F8::MAX_VALUE.is_normal());
    assert!(!F8(0x00).is_normal());
    assert!(!F8(0x01).is_normal()); // E4M3 subnormal
    assert!(!F8::NAN.is_normal());

    assert!(Bf4::from_f32(1.0).is_normal());
    assert!(!Bf4(0x00).is_normal());
    assert!(!Bf4(0x01).is_normal()); // E2M1 subnormal (0.5)
    assert!(!Bf4::NAN.is_normal());

    assert!(F4::from_f32(1.0).is_normal());
    assert!(!F4(0x00).is_normal());
    assert!(!F4::NAN.is_normal());

    // DoubleWord.
    assert!(DoubleWord::from_f64(1.0).is_normal());
    assert!(!DoubleWord::from_f64(0.0).is_normal());
    assert!(!DoubleWord::from_f64(f64::from_bits(1)).is_normal());
    assert!(!DoubleWord::from_raw(f64::MIN_POSITIVE, -f64::from_bits(1)).is_normal());
    assert_eq!(
        DoubleWord::from_f64(-0.0).signum(),
        DoubleWord::from_f64(-1.0)
    );

    // Full u32 powu parity and zero exponent.
    assert_eq!(FloatElement::powu(1.0_f64, u32::MAX), 1.0);
    assert_eq!(FloatElement::powu(-1.0_f64, u32::MAX), -1.0);
    assert_eq!(FloatElement::powu(-1.0_f64, u32::MAX - 1), 1.0);
    assert_eq!(FloatElement::powu(2.0_f64, 3), 8.0);
    assert_eq!(FloatElement::powu(f64::NAN, 0), 1.0);
    assert_signed_zero_f64(FloatElement::powu(-0.0_f64, 3), true);
    assert_signed_zero_f64(FloatElement::powu(-0.0_f64, 2), false);
    assert_eq!(FloatElement::powu(-0.0_f64, 0), 1.0);
}

#[test]
fn finite_only_and_double_word_carried_products() {
    // F8 (max 240): naive 16^2 saturates to 240 so 240 * 0.5 = 120; carried recovers exact 128.
    let recovered = carried_power_product(F8::from_f32(0.5), [(F8::from_f32(16.0), 2)]);
    assert_eq!(recovered, F8::from_f32(128.0));

    // F16 (max 65504): 256^2 = 65536 overflows F16, but 0.5 * 256^2 = 32768 is exact.
    let recovered_f16 = carried_power_product(F16::from_f32(0.5), [(F16::from_f32(256.0), 2)]);
    assert_eq!(recovered_f16, F16::from_f32(32768.0));

    // DoubleWord: exact dyadic cancellation.
    let n = (1_u32 << 30) - 1;
    let dw = carried_power_product(
        DoubleWord::from_f64(1.0),
        [
            (DoubleWord::from_f64(2.0_f64.powi(100)), n),
            (DoubleWord::from_f64(2.0_f64.powi(-100)), n),
        ],
    );
    assert_eq!(dw, DoubleWord::from_f64(1.0));
}

#[test]
fn carried_product_paths_are_allocation_free() {
    let before = THREAD_ALLOCATIONS.with(Cell::get);
    let mut sum = 0.0_f64;

    // Fast normal path.
    sum += carried_power_product(0.25_f64, [(1.5, 2), (0.75, 1), (2.0, 3)]);
    // Overflow recovery path.
    sum += carried_power_product(2.0_f64.powi(-600), [(2.0_f64.powi(600), 2)]);
    // Subnormal recovery path.
    sum += carried_power_product(2.0_f64.powi(1000), [(3.0 * 2.0_f64.powi(-539), 2)]);
    // Exact zero path.
    sum += carried_power_product(-0.0_f64, [(-f64::MAX, 3)]);
    // Dyadic cancellation path.
    let n = (1_u32 << 30) - 1;
    sum += carried_power_product(1.0_f64, [(2.0_f64.powi(100), n), (2.0_f64.powi(-100), n)]);

    let after = THREAD_ALLOCATIONS.with(Cell::get);
    assert!(sum.is_finite() && sum > 0.0);
    assert_eq!(before, after, "carried_power_product must not allocate");
}
