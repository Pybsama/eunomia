//! Exhaustive 16-bit (`F16` and `Bf16`) verification that default
//! `FloatElement` transcendentals evaluate in `f64` and narrow once (#345).

#[cfg(feature = "std")]
mod exhaustive {
    use eunomia::{Bf16, FloatElement, NumericElement, F16};

    fn assert_same_bits_or_nan<T: FloatElement + Copy + core::fmt::Debug>(
        got: T,
        expected: T,
        to_bits: fn(T) -> u16,
        op: &str,
        raw: u16,
    ) {
        if expected.is_nan() {
            assert!(got.is_nan(), "{op}({raw:#06x}): expected NaN, got {got:?}");
        } else {
            assert_eq!(
                to_bits(got),
                to_bits(expected),
                "{op}({raw:#06x}): got {got:?} ({:#06x}), expected {expected:?} ({:#06x})",
                to_bits(got),
                to_bits(expected),
            );
        }
    }

    fn sweep_format<T: FloatElement + Copy + core::fmt::Debug>(
        from_bits: fn(u16) -> T,
        to_bits: fn(T) -> u16,
    ) {
        for raw in 0..=u16::MAX {
            let x = from_bits(raw);
            let xd = <T as NumericElement>::to_f64(x);

            assert_same_bits_or_nan(x.cbrt(), T::from_f64(xd.cbrt()), to_bits, "cbrt", raw);
            assert_same_bits_or_nan(x.exp(), T::from_f64(xd.exp()), to_bits, "exp", raw);
            assert_same_bits_or_nan(x.ln(), T::from_f64(xd.ln()), to_bits, "ln", raw);
            assert_same_bits_or_nan(x.sin(), T::from_f64(xd.sin()), to_bits, "sin", raw);
            assert_same_bits_or_nan(x.cos(), T::from_f64(xd.cos()), to_bits, "cos", raw);
            assert_same_bits_or_nan(x.atan(), T::from_f64(xd.atan()), to_bits, "atan", raw);
            assert_same_bits_or_nan(x.sinh(), T::from_f64(xd.sinh()), to_bits, "sinh", raw);
            assert_same_bits_or_nan(x.tanh(), T::from_f64(xd.tanh()), to_bits, "tanh", raw);
        }
    }

    #[test]
    fn f16_transcendentals_match_single_rounded_f64_exhaustively() {
        sweep_format::<F16>(F16::from_bits, F16::to_bits);
    }

    #[test]
    fn bf16_transcendentals_match_single_rounded_f64_exhaustively() {
        sweep_format::<Bf16>(Bf16::from_bits, Bf16::to_bits);
    }
}
