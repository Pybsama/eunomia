//! Numeric ordering of reduced sign-magnitude float encodings.

use core::cmp::Ordering;

use super::kernel::SpecialValues;

/// Compare valid value bits, ignoring unused storage bits above the sign.
#[inline]
pub(crate) fn compare_encoded<P: SpecialValues, const E: u32, const M: u32>(
    left: u16,
    right: u16,
) -> Option<Ordering> {
    let sign_bit = 1_u16 << (E + M);
    let left_magnitude = left & (sign_bit - 1);
    let right_magnitude = right & (sign_bit - 1);
    let max_ordered = max_ordered_magnitude::<P, E, M>();
    if left_magnitude > max_ordered || right_magnitude > max_ordered {
        return None;
    }
    Some(
        signed_magnitude(left, sign_bit, left_magnitude).cmp(&signed_magnitude(
            right,
            sign_bit,
            right_magnitude,
        )),
    )
}

/// Tests the same ordered range used by the comparator.
#[inline]
pub(crate) fn is_nan_encoded<P: SpecialValues, const E: u32, const M: u32>(bits: u16) -> bool {
    let magnitude = bits & ((1_u16 << (E + M)) - 1);
    magnitude > max_ordered_magnitude::<P, E, M>()
}

/// Whether `bits` encodes a normal finite nonzero value in an `(E, M)` format.
///
/// For both IEEE and finite-only formats in this crate, exponent `0` holds zero
/// and subnormals and the top exponent `(1 << E) - 1` holds infinities/NaNs.
#[inline(always)]
pub(crate) fn is_normal_encoded<const E: u32, const M: u32>(bits: u16) -> bool {
    let max_exponent = (1_u16 << E) - 1;
    let exponent = (bits >> M) & max_exponent;
    exponent != 0 && exponent != max_exponent
}

#[inline]
fn max_ordered_magnitude<P: SpecialValues, const E: u32, const M: u32>() -> u16 {
    let top_exponent = ((1_u16 << E) - 1) << M;
    top_exponent - u16::from(!P::HAS_INFINITY)
}

/// The exponent and fraction sort by absolute value. Both zero signs map to 0.
#[inline]
fn signed_magnitude(bits: u16, sign_bit: u16, magnitude: u16) -> i32 {
    let magnitude = i32::from(magnitude);
    if bits & sign_bit == 0 {
        magnitude
    } else {
        -magnitude
    }
}
