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
fn double_word_preserves_106_bit_precision_in_gradual_underflow_band() {
    // 2^-1000 is normal in f64 but below DoubleWord's 106-bit normal floor (2^-968):
    // c^2 = 2^-1000 * (1 + 2^-51 + 2^-104) loses its low word in naive DoubleWord::mul.
    let k = DoubleWord::from_f64(2.0_f64.powi(1000));
    let c = DoubleWord::from_f64(2.0_f64.powi(-500) * (1.0 + 2.0_f64.powi(-52)));
    assert!(!DoubleWord::from_f64(2.0_f64.powi(-1000)).is_normal());
    assert!(DoubleWord::from_f64(2.0_f64.powi(-968)).is_normal());
    assert!(!DoubleWord::from_f64(2.0_f64.powi(-969)).is_normal());

    let product = carried_power_product(k, [(c, 2)]);
    assert_eq!(product.hi, 1.0 + 2.0_f64.powi(-51));
    assert_eq!(product.lo, 2.0_f64.powi(-104));
}

#[test]
fn double_word_overflow_signed_zero_and_nonfinite_low_word_contracts() {
    // Overflow with negative low word must produce canonical +INFINITY, never (+inf, -inf) -> NaN.
    let x = DoubleWord::new(1.5, -2.0_f64.powi(-54));
    let overflowed = x.scale_binary(2000);
    assert_eq!(overflowed, DoubleWord::INFINITY);
    assert_eq!(overflowed.to_f64(), f64::INFINITY);

    let carried_overflow =
        carried_power_product(x, [(DoubleWord::from_f64(2.0_f64.powi(1000)), 2)]);
    assert_eq!(carried_overflow, DoubleWord::INFINITY);
    assert_eq!(carried_overflow.to_f64(), f64::INFINITY);

    // DoubleWord powu preserves signed-zero parity and overflow infinity (not NaN on FMA).
    let neg_zero = DoubleWord::from_f64(-0.0);
    let neg_zero_cubed = FloatElement::powu(neg_zero, 3);
    assert_eq!(neg_zero_cubed, DoubleWord::ZERO);
    assert!(neg_zero_cubed.hi.is_sign_negative());
    let neg_zero_sq = FloatElement::powu(neg_zero, 2);
    assert_eq!(neg_zero_sq, DoubleWord::ZERO);
    assert!(neg_zero_sq.hi.is_sign_positive());

    assert_eq!(
        FloatElement::powu(DoubleWord::from_f64(2.0_f64.powi(600)), 2),
        DoubleWord::INFINITY
    );
    assert_eq!(
        FloatElement::powu(DoubleWord::from_f64(-2.0_f64.powi(600)), 3),
        -DoubleWord::INFINITY
    );
    assert_eq!(DoubleWord::ONE * DoubleWord::INFINITY, DoubleWord::INFINITY);
    assert_eq!(
        FloatElement::powu(DoubleWord::INFINITY, 2),
        DoubleWord::INFINITY
    );

    // Non-finite low word must be detected by signum and binary_exponent / CarriedFinite.
    let nan_lo = DoubleWord::from_raw(1.0, f64::NAN);
    assert!(nan_lo.signum().is_nan());
    assert_eq!(nan_lo.binary_exponent(), None);
    assert_eq!(CarriedFinite::from_finite(nan_lo), None);

    let inf_lo = DoubleWord::from_raw(1.0, f64::INFINITY);
    assert_eq!(inf_lo.binary_exponent(), None);
    assert_eq!(CarriedFinite::from_finite(inf_lo), None);

    // `mul_f64` matches `Mul` on signed zero, overflow, and NaN.
    let neg_zero_scaled = neg_zero.mul_f64(2.0);
    assert_eq!(neg_zero_scaled, DoubleWord::ZERO);
    assert!(neg_zero_scaled.hi.is_sign_negative());
    assert_eq!(
        DoubleWord::from_f64(2.0_f64.powi(600)).mul_f64(2.0_f64.powi(600)),
        DoubleWord::INFINITY
    );
    assert!(DoubleWord::ZERO.mul_f64(f64::INFINITY).is_nan());
}

#[test]
fn reduced_formats_subnormal_saturation_and_signed_zero_parity() {
    // F8 subnormal recovery: (1.5 * 2^-4)^2 = 9 * 2^-10 rounds coarsely in F8 subnormals,
    // but carried_power_product recovers exact 128 * 9 * 2^-10 = 1.125.
    assert_eq!(
        carried_power_product(F8::from_f32(128.0), [(F8::from_f32(1.5 * 0.0625), 2)]),
        F8::from_f32(1.125)
    );
    // Bf4 (E2M1, max 3.0, subnormal 0.5): 2^2 saturates to 3.0, carried recovers 2^2 * 0.5 = 2.0.
    assert_eq!(
        carried_power_product(Bf4::from_f32(0.5), [(Bf4::from_f32(2.0), 2)]),
        Bf4::from_f32(2.0)
    );
    // F4 (E3M0, max 8.0): 4^2 saturates to 8.0, carried recovers 4^2 * 0.25 = 4.0.
    assert_eq!(
        carried_power_product(F4::from_f32(0.25), [(F4::from_f32(4.0), 2)]),
        F4::from_f32(4.0)
    );
    // Bf8 (E5M2, min normal 2^-14): 2^-10 squared underflows/subnormalizes, cancelled by 2^20.
    assert_eq!(
        carried_power_product(
            Bf8::from_f32(1.0),
            [
                (Bf8::from_f32(2.0_f32.powi(-10)), 2),
                (Bf8::from_f32(2.0_f32.powi(10)), 2)
            ]
        ),
        Bf8::from_f32(1.0)
    );
    // Bf16 subnormal recovery: (3 * 2^-68)^2 is subnormal in Bf16, cancelled by 2^120.
    assert_eq!(
        carried_power_product(
            Bf16::from_f32(2.0_f32.powi(120)),
            [(Bf16::from_f32(3.0 * 2.0_f32.powi(-68)), 2)]
        ),
        Bf16::from_f32(9.0 * 2.0_f32.powi(-16))
    );

    // Signed-zero parity across reduced formats and DoubleWord.
    fn check_signed_zero_parity<T: FloatElement>() {
        let neg_zero = T::from_f32(-0.0);
        let neg_one = T::from_f32(-1.0);
        assert_eq!(FloatElement::powu(neg_zero, 0), T::ONE);
        let z2 = FloatElement::powu(neg_zero, 2);
        assert_eq!(z2, T::ZERO);
        assert_eq!(z2.signum(), T::ONE);
        let z3 = FloatElement::powu(neg_zero, 3);
        assert_eq!(z3, T::ZERO);
        assert_eq!(z3.signum(), neg_one);

        let cp_neg = carried_power_product(T::from_f32(2.0), [(neg_zero, 3)]);
        assert_eq!(cp_neg, T::ZERO);
        assert_eq!(cp_neg.signum(), neg_one);
        let cp_pos = carried_power_product(T::from_f32(2.0), [(neg_zero, 2)]);
        assert_eq!(cp_pos, T::ZERO);
        assert_eq!(cp_pos.signum(), T::ONE);
    }

    check_signed_zero_parity::<f32>();
    check_signed_zero_parity::<f64>();
    check_signed_zero_parity::<F32>();
    check_signed_zero_parity::<F64>();
    check_signed_zero_parity::<F16>();
    check_signed_zero_parity::<Bf16>();
    check_signed_zero_parity::<Bf8>();
    check_signed_zero_parity::<F8>();
    check_signed_zero_parity::<Bf4>();
    check_signed_zero_parity::<F4>();
    check_signed_zero_parity::<DoubleWord>();

    // Exact i64::MIN / i64::MAX boundary edges in CarriedFinite::checked_powu.
    let min_half = CarriedFinite::from_scaled(1.0_f64, i64::MIN / 2).expect("i64::MIN / 2 fits");
    assert_eq!(
        min_half
            .checked_powu(2)
            .expect("2 * (i64::MIN / 2) == i64::MIN")
            .exponent(),
        i64::MIN
    );
    let below_min_half =
        CarriedFinite::from_scaled(1.0_f64, i64::MIN / 2 - 1).expect("i64::MIN / 2 - 1 fits");
    assert_eq!(below_min_half.checked_powu(2), None);
    let max_half_carry =
        CarriedFinite::from_scaled(1.5_f64, i64::MAX / 2).expect("i64::MAX / 2 fits");
    assert_eq!(
        max_half_carry
            .checked_powu(2)
            .expect("2 * (i64::MAX / 2) + 1 == i64::MAX")
            .exponent(),
        i64::MAX
    );
    let above_max_half =
        CarriedFinite::from_scaled(1.0_f64, i64::MAX / 2 + 1).expect("i64::MAX / 2 + 1 fits");
    assert_eq!(above_max_half.checked_powu(2), None);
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

#[test]
fn exact_zero_tail_consumes_each_factor_once_and_preserves_parity() {
    // Test both entry routes (zero coefficient and first normal-path exact
    // zero) and the cold route reached after an overflowing finite factor.
    for (scale, factors, negative) in [
        (
            -0.0_f64,
            [(-f64::MAX, 3), (f64::NAN, 0), (f64::MAX, 2)],
            false,
        ),
        (2.0, [(-0.0, 1), (-f64::MAX, 2), (f64::INFINITY, 0)], true),
        (2.0, [(-f64::MAX, 3), (0.0, 1), (f64::NAN, 0)], true),
    ] {
        let seen = Cell::new(0);
        let value = carried_power_product(
            scale,
            factors.into_iter().inspect(|_| seen.set(seen.get() + 1)),
        );
        assert_signed_zero_f64(value, negative);
        assert_eq!(seen.get(), factors.len());
    }

    assert_signed_zero_f32(
        carried_power_product(2.0_f32, [(-0.0, 3), (-f32::MAX, 2), (f32::NAN, 0)]),
        true,
    );
    assert_signed_zero_f32(
        carried_power_product(-0.0_f32, [(-f32::MAX, 3), (0.0, 1)]),
        false,
    );

    // Even after a true indeterminate has established NaN, an arbitrary
    // one-pass iterator is consumed exactly once; zero powers still ignore
    // NaN/infinity, but positive powers of nonfinite inputs do not.
    let seen = Cell::new(0);
    let factors = [(f64::INFINITY, 1), (f64::NAN, 0), (2.0, 3)];
    assert!(carried_power_product(
        0.0_f64,
        factors.into_iter().inspect(|_| seen.set(seen.get() + 1)),
    )
    .is_nan());
    assert_eq!(seen.get(), factors.len());
    assert!(carried_power_product(2.0_f32, [(0.0, 1), (f32::NAN, 1)]).is_nan());

    // Finite-only and extended representations use the same shared parity
    // predicate, not a native-float-specific substitute.
    assert_eq!(
        carried_power_product(F8::ZERO, [(F8::MAX_VALUE, 2)]),
        F8::ZERO
    );
    assert_eq!(
        carried_power_product(
            DoubleWord::from_f64(1.0),
            [
                (DoubleWord::from_f64(-0.0), 1),
                (DoubleWord::from_f64(-2.0), 2),
            ],
        )
        .signum(),
        DoubleWord::from_f64(-1.0)
    );
}

fn sign_widening_witness<T: FloatElement>(value: T) {
    if value.is_finite() && !value.is_nan() {
        let expected = if value.signum() != T::ONE {
            T::from_f32(-0.0)
        } else {
            T::ZERO
        };
        let actual = carried_power_product(T::ZERO, [(value, 1)]);
        assert_eq!(actual.to_f64().to_bits(), expected.to_f64().to_bits());
    }
}

#[test]
fn sign_only_zero_products_match_signum_for_all_reduced_encodings() {
    // Exhaustive reduced representations, independent of the new widening
    // predicate. Include negative zero, subnormals and finite-only formats.
    for bits in 0_u16..=u16::MAX {
        sign_widening_witness(F16::from_bits(bits));
        sign_widening_witness(Bf16::from_bits(bits));
        if let Ok(bits) = u8::try_from(bits) {
            sign_widening_witness(Bf8(bits));
            sign_widening_witness(F8(bits));
            if bits < 16 {
                sign_widening_witness(Bf4(bits));
                sign_widening_witness(F4(bits));
            }
        }
    }
    for value in [-0.0_f64, 0.0, -f64::from_bits(1), f64::MAX, -f64::MAX] {
        sign_widening_witness(value);
        sign_widening_witness(F64(value));
        sign_widening_witness(DoubleWord::from_f64(value));
    }
    // The low word may have the opposite sign to the normalized high word.
    sign_widening_witness(DoubleWord::from_raw(1.0, -f64::EPSILON / 4.0));
    sign_widening_witness(DoubleWord::from_raw(-1.0, f64::EPSILON / 4.0));
}

#[test]
fn zero_power_preserves_existing_normal_path_word_normalization() {
    // DoubleWord carries a high and low word; multiplication by ONE can
    // renormalize a raw (noncanonical) pair even when its value is unchanged.
    // Preserve the existing normal-path schedule for exponent zero.
    let cases = [
        (
            DoubleWord::from_raw(1.0, f64::EPSILON),
            1.0 + f64::EPSILON,
            0.0,
        ),
        (
            DoubleWord::from_raw(1.0 + f64::EPSILON, f64::EPSILON / 2.0),
            1.0 + 2.0 * f64::EPSILON,
            -f64::EPSILON / 2.0,
        ),
    ];
    for (raw, hi, lo) in cases {
        let value = carried_power_product(raw, [(DoubleWord::NAN, 0)]);
        assert_eq!(value.hi.to_bits(), hi.to_bits());
        assert_eq!(value.lo.to_bits(), lo.to_bits());
    }
    assert_eq!(
        carried_power_product(F32(1.25), [(F32::NAN, 0), (F32::INFINITY, 0)]),
        F32(1.25)
    );
    assert_eq!(
        carried_power_product(F64(1.25), [(F64::NAN, 0), (F64::INFINITY, 0)]),
        F64(1.25)
    );
}
