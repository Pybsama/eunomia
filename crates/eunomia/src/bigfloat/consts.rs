//! Arbitrary-precision mathematical constants (`π`, `π/2`, `2π`, `ln 2`)
//! computed via algebraically verified Machin-like series with single-limb
//! integer arithmetic.

use alloc::vec::Vec;

use crate::exact::bigint::{add_mag, shl_mag, sub_mag};

use super::limbs::{div_rem_limb, mul_limb};
use super::BigFloat;

/// Fixed-point `floor(2^scale_bits * atan(1 / m))` for `m >= 2` with `m^2 < 2^32`.
fn atan_inv_fixed(m: u32, scale_bits: usize) -> Vec<u32> {
    let m2 = m * m;
    let one = shl_mag(&[1], scale_bits);
    let (mut power, _) = div_rem_limb(&one, m);
    let mut sum = Vec::new();
    let mut k = 0_u32;
    while !power.is_empty() {
        let denom = 2 * k + 1;
        let (term, _) = div_rem_limb(&power, denom);
        if term.is_empty() {
            break;
        }
        if k & 1 == 0 {
            sum = add_mag(&sum, &term);
        } else {
            sum = sub_mag(&sum, &term);
        }
        (power, _) = div_rem_limb(&power, m2);
        k += 1;
    }
    sum
}

/// Fixed-point `floor(2^scale_bits * atanh(1 / m))` for `m >= 2` with `m^2 < 2^32`.
fn atanh_inv_fixed(m: u32, scale_bits: usize) -> Vec<u32> {
    let m2 = m * m;
    let one = shl_mag(&[1], scale_bits);
    let (mut power, _) = div_rem_limb(&one, m);
    let mut sum = Vec::new();
    let mut k = 0_u32;
    while !power.is_empty() {
        let denom = 2 * k + 1;
        let (term, _) = div_rem_limb(&power, denom);
        if term.is_empty() {
            break;
        }
        sum = add_mag(&sum, &term);
        (power, _) = div_rem_limb(&power, m2);
        k += 1;
    }
    sum
}

/// Working-precision `π` accurate to at least `w - 2` significant bits.
///
/// Uses Størmer's exact identity:
/// `π/4 = 44·atan(1/57) + 7·atan(1/239) − 12·atan(1/682) + 24·atan(1/12943)`.
pub(crate) fn pi_raw(w: u32) -> BigFloat {
    let p = BigFloat::clamp_prec(w);
    let scale = p as usize + 32;
    let t1 = mul_limb(&atan_inv_fixed(57, scale), 44);
    let t2 = mul_limb(&atan_inv_fixed(239, scale), 7);
    let t3 = mul_limb(&atan_inv_fixed(682, scale), 12);
    let t4 = mul_limb(&atan_inv_fixed(12_943, scale), 24);
    let pos = add_mag(&add_mag(&t1, &t2), &t4);
    let quarter_pi = sub_mag(&pos, &t3);
    BigFloat::round_dyadic(false, &quarter_pi, 2 - scale as i64, p, false)
}

/// Working-precision `ln(2)` accurate to at least `w - 2` significant bits.
///
/// Uses the exact identity:
/// `ln(2) = 18·atanh(1/26) − 2·atanh(1/4801) + 8·atanh(1/8749)`.
pub(crate) fn ln_2_raw(w: u32) -> BigFloat {
    let p = BigFloat::clamp_prec(w);
    let scale = p as usize + 32;
    let t1 = mul_limb(&atanh_inv_fixed(26, scale), 18);
    let t2 = mul_limb(&atanh_inv_fixed(4801, scale), 2);
    let t3 = mul_limb(&atanh_inv_fixed(8749, scale), 8);
    let pos = add_mag(&t1, &t3);
    let ln2 = sub_mag(&pos, &t2);
    BigFloat::round_dyadic(false, &ln2, -(scale as i64), p, false)
}

impl BigFloat {
    /// Correctly rounded Archimedes' constant `π` at precision `prec`.
    #[must_use]
    pub fn pi(prec: u32) -> Self {
        let p = Self::clamp_prec(prec);
        let mut extra = 24_u32;
        loop {
            let w = p.saturating_add(extra);
            let approx = pi_raw(w);
            if let Some(rounded) = approx.can_round(4, p) {
                return rounded;
            }
            extra = extra.saturating_mul(2);
        }
    }

    /// Correctly rounded `π/2` at precision `prec`.
    #[must_use]
    pub fn frac_pi_2(prec: u32) -> Self {
        Self::pi(prec).mul_pow2(-1)
    }

    /// Correctly rounded `2π` at precision `prec`.
    #[must_use]
    pub fn tau(prec: u32) -> Self {
        Self::pi(prec).mul_pow2(1)
    }

    /// Correctly rounded natural logarithm `ln(2)` at precision `prec`.
    #[must_use]
    pub fn ln_2(prec: u32) -> Self {
        let p = Self::clamp_prec(prec);
        let mut extra = 24_u32;
        loop {
            let w = p.saturating_add(extra);
            let approx = ln_2_raw(w);
            if let Some(rounded) = approx.can_round(4, p) {
                return rounded;
            }
            extra = extra.saturating_mul(2);
        }
    }
}
