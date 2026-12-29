//! Shared native-`f32` transcendental method overrides, expanded inside
//! `impl FloatElement for f32` and `impl FloatElement for F32` so binary32
//! keeps native `libm::*f` calls after reduced-precision defaults moved to
//! `f64` evaluation (#345).

macro_rules! impl_native_f32_transcendentals {
    ($unwrap:expr, $wrap:expr) => {
        #[inline]
        fn exp(self) -> Self {
            $wrap(libm::expf($unwrap(self)))
        }
        #[inline]
        fn exp2(self) -> Self {
            $wrap(libm::exp2f($unwrap(self)))
        }
        #[inline]
        fn exp_m1(self) -> Self {
            $wrap(libm::expm1f($unwrap(self)))
        }
        #[inline]
        fn ln(self) -> Self {
            $wrap(libm::logf($unwrap(self)))
        }
        #[inline]
        fn ln_1p(self) -> Self {
            $wrap(libm::log1pf($unwrap(self)))
        }
        #[inline]
        fn sin(self) -> Self {
            $wrap(libm::sinf($unwrap(self)))
        }
        #[inline]
        fn asin(self) -> Self {
            $wrap(libm::asinf($unwrap(self)))
        }
        #[inline]
        fn cos(self) -> Self {
            $wrap(libm::cosf($unwrap(self)))
        }
        #[inline]
        fn acos(self) -> Self {
            $wrap(libm::acosf($unwrap(self)))
        }
        #[inline]
        fn tan(self) -> Self {
            $wrap(libm::tanf($unwrap(self)))
        }
        #[inline]
        fn atan(self) -> Self {
            $wrap(libm::atanf($unwrap(self)))
        }
        #[inline]
        fn sinh(self) -> Self {
            $wrap(libm::sinhf($unwrap(self)))
        }
        #[inline]
        fn asinh(self) -> Self {
            $wrap(libm::asinhf($unwrap(self)))
        }
        #[inline]
        fn cosh(self) -> Self {
            $wrap(libm::coshf($unwrap(self)))
        }
        #[inline]
        fn acosh(self) -> Self {
            $wrap(libm::acoshf($unwrap(self)))
        }
        #[inline]
        fn tanh(self) -> Self {
            $wrap(libm::tanhf($unwrap(self)))
        }
        #[inline]
        fn atanh(self) -> Self {
            $wrap(libm::atanhf($unwrap(self)))
        }
        #[inline]
        fn atan2(self, other: Self) -> Self {
            $wrap(libm::atan2f($unwrap(self), $unwrap(other)))
        }
        #[inline]
        fn powf(self, n: Self) -> Self {
            $wrap(libm::powf($unwrap(self), $unwrap(n)))
        }
        #[inline]
        fn cbrt(self) -> Self {
            $wrap(libm::cbrtf($unwrap(self)))
        }
        #[inline]
        fn log10(self) -> Self {
            $wrap(libm::log10f($unwrap(self)))
        }
        #[inline]
        fn log2(self) -> Self {
            $wrap(libm::log2f($unwrap(self)))
        }
        #[inline]
        fn erf(self) -> Self {
            $wrap(libm::erff($unwrap(self)))
        }
        #[inline]
        fn erfc(self) -> Self {
            $wrap(libm::erfcf($unwrap(self)))
        }
        #[inline]
        fn lgamma(self) -> Self {
            $wrap(libm::lgammaf($unwrap(self)))
        }
    };
}

pub(crate) use impl_native_f32_transcendentals;
