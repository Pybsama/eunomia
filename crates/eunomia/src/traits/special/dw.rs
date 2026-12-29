//! Double-word (`hi + lo`) special-function helpers for the exponents of the
//! incomplete gamma and beta prefactors.
//!
//! Arithmetic and error-free transformations live in [`crate::ops::eft`]; this
//! module layers logarithms, `t - ln(1 + t)`, scaled exponentials, and Horner
//! evaluation on top of [`crate::ops::eft::DoubleWord`].

pub(super) use crate::ops::eft::{
    fast_mul_add as mul_add, residual, two_prod, two_sum, DoubleWord as Dw,
};

impl Dw {
    #[inline(always)]
    pub(super) const fn exact(x: f64) -> Self {
        Self::from_f64(x)
    }

    /// Normalises `hi + lo` (any magnitudes) into a double word.
    #[inline(always)]
    pub(super) fn sum(hi: f64, lo: f64) -> Self {
        Self::from_sum(hi, lo)
    }

    #[inline(always)]
    pub(super) fn plus(self, other: Self) -> Self {
        self + other
    }

    /// `hi + lo` rounded.
    #[inline(always)]
    pub(super) fn value(self) -> f64 {
        self.to_f64()
    }

    #[inline(always)]
    pub(super) fn negated(self) -> Self {
        -self
    }

    #[inline(always)]
    pub(super) fn minus(self, other: Self) -> Self {
        self - other
    }

    #[inline(always)]
    pub(super) fn scaled(self, b: f64) -> Self {
        self.mul_f64(b)
    }

    #[inline(always)]
    pub(super) fn times(self, other: Self) -> Self {
        self * other
    }

    #[inline(always)]
    pub(super) fn divided(self, b: f64) -> Self {
        self.div_f64(b)
    }

    #[inline(always)]
    pub(super) fn over(self, other: Self) -> Self {
        self / other
    }

    /// `1/(hi + lo)`.
    #[inline(always)]
    pub(super) fn reciprocal(self) -> Self {
        self.recip()
    }
}

/// `ln 2` split so that `k * LN2_HI` is exact for `|k| < 2^20`.
pub(super) const LN2_HI: f64 = f64::from_bits(0x3FE6_2E42_FEE0_0000);
pub(super) const LN2_LO: f64 = f64::from_bits(0x3DEA_39EF_3579_3C76);

/// Euler's constant as a double word.
pub(super) const EULER_HI: f64 = f64::from_bits(0x3FE2_788C_FC6F_B619);
pub(super) const EULER_LO: f64 = -4.942_915_152_430_645e-18;

/// `1/(2j + 3)`, j = 0..=11: `ln m = 2 s + 2 s^3 sum s^(2j)/(2j+3)` with
/// `s = (m - 1)/(m + 1)`, `|s| <= 0.1716`; the first omitted term is below
/// `2^-70` of `2 s`.
const ATANH_ODD: [f64; 12] = [
    1.0 / 3.0,
    1.0 / 5.0,
    1.0 / 7.0,
    1.0 / 9.0,
    1.0 / 11.0,
    1.0 / 13.0,
    1.0 / 15.0,
    1.0 / 17.0,
    1.0 / 19.0,
    1.0 / 21.0,
    1.0 / 23.0,
    1.0 / 25.0,
];

/// `c[0] + x (c[1] + x (c[2] + ...))`, coefficients in ascending degree, by
/// fused (or emulated fused) multiply-adds.
#[inline(always)]
pub(super) fn horner(x: f64, coefficients: &[f64]) -> f64 {
    let mut sum = 0.0;
    for &c in coefficients.iter().rev() {
        sum = mul_add(sum, x, c);
    }
    sum
}

/// The same with coefficients in descending degree, as published tables
/// such as AS 241 list them.
#[inline(always)]
pub(super) fn horner_descending(x: f64, coefficients: &[f64]) -> f64 {
    coefficients
        .iter()
        .fold(0.0, |value, &coefficient| mul_add(value, x, coefficient))
}

/// `ln(hi + lo)` as a double word, for finite `hi > 0`.
///
/// `hi = 2^k m` with `m` in `[1/sqrt 2, sqrt 2)`; `ln m = 2 atanh s`, where
/// `s = (m - 1)/(m + 1)` and the odd tail are double words and only terms
/// below `s^5 / 3` are rounded. The absolute error is below about
/// `2^-64 |ln m| + 2^-85 |k|`.
pub(super) fn ln(x: Dw) -> Dw {
    let (mut m, mut k) = libm::frexp(x.hi);
    if m < core::f64::consts::FRAC_1_SQRT_2 {
        m *= 2.0;
        k -= 1;
    }
    let lo = libm::scalbn(x.lo, -k);
    // m - 1 is exact (Sterbenz); m + 1 is not, so keep its residual.
    let numerator = Dw::sum(m - 1.0, lo);
    let (d_hi, d_lo) = two_sum(m, 1.0);
    let denominator = Dw::sum(d_hi, d_lo + lo);
    let s = numerator.over(denominator);
    let kf = f64::from(k);
    let log2k = Dw::sum(kf * LN2_HI, kf * LN2_LO);
    log2k.plus(s.scaled(2.0)).plus(odd_tail(s, &ATANH_ODD))
}

/// `ln x` for finite `x > 0` as `k ln 2 + ln m`, `x = 2^k m`,
/// `m` in `[1/sqrt 2, sqrt 2)`, with `k ln 2` a double word and `ln m`
/// rounded once: absolute error below `2^-55`, where a rounded `ln x` has
/// half an ulp of `ln x` (up to `2^-44` near `1e300`). Far cheaper than
/// [`ln`], for a logarithm that is only needed to an absolute `2^-55`.
pub(super) fn ln_split(x: f64) -> Dw {
    let (mut m, mut k) = libm::frexp(x);
    if m < core::f64::consts::FRAC_1_SQRT_2 {
        m *= 2.0;
        k -= 1;
    }
    let kf = f64::from(k);
    Dw::sum(kf * LN2_HI, mul_add(kf, LN2_LO, libm::log(m)))
}

/// `2 z^3 sum_j c_j z^(2j)` for `c_j = 1/(2j + 3)` as a double word.
///
/// The first two coefficients and the products are double words; only the
/// remaining terms, at most `3 z^4 / 7` of the sum, are rounded. With
/// `|z| <= 1/3` that leaves a relative error below `2^-59` of the tail, so
/// that a tail which is itself a sizeable part of a large exponent costs it
/// far less than an ulp.
fn odd_tail(z: Dw, coefficients: &[f64]) -> Dw {
    let z2 = z.times(z);
    let rest = horner(z2.hi, &coefficients[2..]);
    let mut poly = Dw::exact(rest);
    for denominator in [5.0, 3.0] {
        let hi = 1.0 / denominator;
        let lo = residual(1.0, hi, denominator) / denominator;
        poly = Dw { hi, lo }.plus(z2.times(poly));
    }
    z.times(z2).times(poly).scaled(2.0)
}

/// `1/(2j + 3)`, j = 0..=20, for `t - ln(1 + t) = t z - 2 z^3 sum z^(2j)/(2j+3)`
/// with `z = t/(2 + t)`, `|z| <= 1/3`: the first omitted term is below
/// `2^-63` of the leading `t z`.
const LOG1PMX_ODD: [f64; 21] = [
    1.0 / 3.0,
    1.0 / 5.0,
    1.0 / 7.0,
    1.0 / 9.0,
    1.0 / 11.0,
    1.0 / 13.0,
    1.0 / 15.0,
    1.0 / 17.0,
    1.0 / 19.0,
    1.0 / 21.0,
    1.0 / 23.0,
    1.0 / 25.0,
    1.0 / 27.0,
    1.0 / 29.0,
    1.0 / 31.0,
    1.0 / 33.0,
    1.0 / 35.0,
    1.0 / 37.0,
    1.0 / 39.0,
    1.0 / 41.0,
    1.0 / 43.0,
];

/// `t - ln(1 + t) >= 0` as a double word, given `t > -1` and `r = 1 + t`,
/// each a double word computed without cancellation by the caller.
///
/// For `|t| <= 1/2`, `t z - 2 z^3 sum z^(2j)/(2j + 3)` with `z = t/(2 + t)`,
/// `|z| <= 1/3`, the leading terms in double words ([`odd_tail`]); elsewhere
/// `t - ln r`, which cancels by at most a factor of 4. Either way the relative
/// error is a few `2^-64`, so `a (t - ln(1 + t))` stays within an ulp's
/// fraction of an exponent near 745.
pub(super) fn t_minus_log1p(t: Dw, r: Dw) -> Dw {
    if t.hi.abs() <= 0.5 {
        let z = t.over(Dw::exact(2.0).plus(t));
        t.times(z).minus(odd_tail(z, &LOG1PMX_ODD))
    } else {
        t.minus(ln(r))
    }
}

/// `exp(-(hi + lo))` for a normalised double word, as `exp(-hi) (1 - lo)`.
#[inline]
pub(super) fn exp_neg(e: Dw) -> f64 {
    libm::exp(-e.hi) * (1.0 - e.lo)
}

/// `exp(-e) * scale` without premature underflow: one `exp` while
/// `exp(-e)` stays normal, otherwise the exponent is applied in two halves
/// around the scale, so a scale up to `2^1023` and an `e` up to about 1490
/// lose nothing to intermediate underflow.
#[inline]
pub(super) fn exp_neg_scaled(e: Dw, scale: f64) -> f64 {
    if e.hi <= 700.0 {
        return exp_neg(e) * scale;
    }
    let half = Dw {
        hi: 0.5 * e.hi,
        lo: 0.5 * e.lo,
    };
    let factor = exp_neg(half);
    (factor * scale) * factor
}

/// `m exp(-e) = v 2^k` for a normalised exponent `e` and a scale `m`, with
/// `v` a double word rounded only through `exp`: a scale beyond `2^±300` is
/// brought to `[1, 2)` and `k ln 2` is taken out of an exponent beyond 550,
/// so that the double-word product neither overflows nor forms subnormal
/// residuals (each a microcode assist on x86), whatever the sizes of `m` and
/// `e`.
#[inline]
pub(super) fn exp_neg_times(e: Dw, m: Dw) -> (Dw, i32) {
    let mut m = m;
    let mut k = 0;
    if m.hi != 0.0 {
        let j = libm::ilogb(m.hi);
        if j.abs() > 300 {
            m = Dw {
                hi: libm::scalbn(m.hi, -j),
                lo: libm::scalbn(m.lo, -j),
            };
            k = j;
        }
    }
    let mut e = e;
    if e.hi.abs() > 550.0 {
        let shift = libm::trunc(e.hi / core::f64::consts::LN_2);
        e = e.minus(Dw::sum(shift * LN2_HI, shift * LN2_LO));
        k -= shift as i32;
    }
    let product = m.scaled(libm::exp(-e.hi));
    (product.plus(Dw::exact(-product.hi * e.lo)), k)
}

/// `m e^l 2^k`, rounded once, for a normalised exponent `l` and a scale
/// `m > 0`: zero or `+inf` where the value is far outside the binary64 range
/// (an estimate beyond `e^±1600`, so no exponent shift below reaches an
/// integer overflow), otherwise [`exp_neg_times`] with the powers of two
/// applied once at the end, so neither a large `m` nor a large `|l|` loses
/// anything to an intermediate overflow or underflow.
#[inline]
pub(super) fn exp_scaled(l: Dw, m: Dw, k: i32) -> f64 {
    let estimate = l.hi + f64::from(k.saturating_add(libm::ilogb(m.hi))) * core::f64::consts::LN_2;
    if estimate < -1600.0 {
        return 0.0;
    }
    if estimate > 1600.0 {
        return f64::INFINITY;
    }
    let (value, j) = exp_neg_times(l.negated(), m);
    libm::scalbn(value.hi + value.lo, j + k)
}
