//! Multi-limb unsigned integer helpers for arbitrary-precision floating-point
//! arithmetic (Knuth Algorithm D division, Newton integer square root, and
//! word-level bit inspection).

use alloc::vec;
use alloc::vec::Vec;
use core::cmp::Ordering;

use crate::exact::bigint::{add_mag, cmp_mag, mul_mag, shl_mag, shr_mag, sub_mag};

/// Trim trailing zero limbs in place.
#[inline]
pub(crate) fn trim(mut v: Vec<u32>) -> Vec<u32> {
    while v.last() == Some(&0) {
        v.pop();
    }
    v
}

/// Number of significant bits in `a` (`0` for empty / zero).
#[inline]
pub(crate) fn bit_len(a: &[u32]) -> usize {
    let mut n = a.len();
    while n > 0 && a[n - 1] == 0 {
        n -= 1;
    }
    if n == 0 {
        0
    } else {
        (n - 1) * 32 + (32 - a[n - 1].leading_zeros() as usize)
    }
}

/// Extract bit at index `bit` (`0` = LSB).
#[inline]
pub(crate) fn get_bit(a: &[u32], bit: usize) -> bool {
    let word = bit / 32;
    word < a.len() && ((a[word] >> (bit % 32)) & 1) != 0
}

/// Returns `true` if any bit strictly below index `bit` is nonzero.
#[inline]
pub(crate) fn has_any_bit_below(a: &[u32], bit: usize) -> bool {
    if bit == 0 || a.is_empty() {
        return false;
    }
    let full_words = (bit / 32).min(a.len());
    for &w in &a[..full_words] {
        if w != 0 {
            return true;
        }
    }
    let rem = bit % 32;
    if rem != 0 && full_words < a.len() {
        let mask = (1_u32 << rem) - 1;
        if (a[full_words] & mask) != 0 {
            return true;
        }
    }
    false
}

/// Add a single `u32` limb to magnitude `a`.
pub(crate) fn add_limb(a: &[u32], rhs: u32) -> Vec<u32> {
    if rhs == 0 {
        return trim(a.to_vec());
    }
    let mut out = Vec::with_capacity(a.len() + 1);
    let mut carry = u64::from(rhs);
    for &av in a {
        let sum = u64::from(av) + carry;
        out.push(sum as u32);
        carry = sum >> 32;
    }
    if carry != 0 {
        out.push(carry as u32);
    }
    trim(out)
}

/// Multiply magnitude `a` by a single `u32` limb `rhs`.
pub(crate) fn mul_limb(a: &[u32], rhs: u32) -> Vec<u32> {
    if a.is_empty() || rhs == 0 {
        return Vec::new();
    }
    let m = u64::from(rhs);
    let mut out = Vec::with_capacity(a.len() + 1);
    let mut carry = 0_u64;
    for &av in a {
        let prod = u64::from(av) * m + carry;
        out.push(prod as u32);
        carry = prod >> 32;
    }
    if carry != 0 {
        out.push(carry as u32);
    }
    trim(out)
}

/// Divide magnitude `num` by a nonzero `u32` limb `den`, returning `(q, r)`.
pub(crate) fn div_rem_limb(num: &[u32], den: u32) -> (Vec<u32>, u32) {
    debug_assert!(den != 0);
    let d = u64::from(den);
    let mut q = vec![0_u32; num.len()];
    let mut rem = 0_u64;
    for i in (0..num.len()).rev() {
        let cur = (rem << 32) | u64::from(num[i]);
        q[i] = (cur / d) as u32;
        rem = cur % d;
    }
    (trim(q), rem as u32)
}

/// Fast multi-limb unsigned division using Knuth Algorithm D (base `2^32`).
///
/// Requires `den` to be nonzero. Returns `(quotient, remainder)`.
pub(crate) fn div_rem_fast(num: &[u32], den: &[u32]) -> (Vec<u32>, Vec<u32>) {
    let nl = trim_slice_len(num);
    let dl = trim_slice_len(den);
    debug_assert!(dl > 0);
    if nl == 0 {
        return (Vec::new(), Vec::new());
    }
    let num = &num[..nl];
    let den = &den[..dl];
    match cmp_mag(num, den) {
        Ordering::Less => return (Vec::new(), num.to_vec()),
        Ordering::Equal => return (vec![1], Vec::new()),
        Ordering::Greater => {}
    }
    if dl == 1 {
        let (q, r) = div_rem_limb(num, den[0]);
        let rv = if r == 0 { Vec::new() } else { vec![r] };
        return (q, rv);
    }

    // D1: Normalize so the top bit of divisor's highest limb is set.
    let shift = den[dl - 1].leading_zeros() as usize;
    let v = shl_mag(den, shift);
    let mut u = shl_mag(num, shift);
    let m = nl - dl;
    if u.len() <= nl {
        u.resize(nl + 1, 0);
    }
    let mut q = vec![0_u32; m + 1];
    let vn1 = u64::from(v[dl - 1]);
    let vn2 = u64::from(v[dl - 2]);
    let base = 1_u64 << 32;

    // D2-D7: Loop over quotient limbs from most to least significant.
    for j in (0..=m).rev() {
        let u_hi = (u64::from(u[j + dl]) << 32) | u64::from(u[j + dl - 1]);
        let mut qhat = u_hi / vn1;
        let mut rhat = u_hi % vn1;
        while qhat >= base || qhat * vn2 > (rhat << 32) + u64::from(u[j + dl - 2]) {
            qhat -= 1;
            rhat += vn1;
            if rhat >= base {
                break;
            }
        }
        // D4: Multiply and subtract `qhat * v` from `u[j..=j + dl]`.
        let mut borrow = 0_i128;
        for i in 0..dl {
            let prod = i128::from(qhat) * i128::from(v[i]);
            let diff = i128::from(u[j + i]) - (prod & 0xffff_ffff) - borrow;
            u[j + i] = (diff & 0xffff_ffff) as u32;
            borrow = (prod >> 32) - (diff >> 32);
        }
        let top = i128::from(u[j + dl]) - borrow;
        u[j + dl] = (top & 0xffff_ffff) as u32;
        if top < 0 {
            // D6: Add back one multiple of `v`.
            qhat -= 1;
            let mut carry = 0_u64;
            for i in 0..dl {
                let sum = u64::from(u[j + i]) + u64::from(v[i]) + carry;
                u[j + i] = sum as u32;
                carry = sum >> 32;
            }
            u[j + dl] = u[j + dl].wrapping_add(carry as u32);
        }
        q[j] = qhat as u32;
    }

    // D8: Unnormalize remainder.
    let rem = shr_mag(&u[..dl], shift);
    (trim(q), trim(rem))
}

/// Exact integer square root `s = floor(sqrt(n))` and remainder `r = n - s^2`.
pub(crate) fn isqrt_rem(n: &[u32]) -> (Vec<u32>, Vec<u32>) {
    let bits = bit_len(n);
    if bits == 0 {
        return (Vec::new(), Vec::new());
    }
    if bits <= 64 {
        let v = u64::from(*n.first().unwrap_or(&0)) | (u64::from(*n.get(1).unwrap_or(&0)) << 32);
        let s = v.isqrt();
        let r = v - s * s;
        let sv = if s == 0 {
            Vec::new()
        } else {
            trim(vec![s as u32, (s >> 32) as u32])
        };
        let rv = if r == 0 {
            Vec::new()
        } else {
            trim(vec![r as u32, (r >> 32) as u32])
        };
        return (sv, rv);
    }

    // Initial overestimate `s >= floor(sqrt(n))` guarantees monotone descent.
    let mut s = shl_mag(&[1], bits.div_ceil(2));
    loop {
        let (q, _) = div_rem_fast(n, &s);
        let sum = add_mag(&s, &q);
        let next = shr_mag(&sum, 1);
        if cmp_mag(&next, &s) != Ordering::Less {
            break;
        }
        s = next;
    }
    let sq = mul_mag(&s, &s);
    let rem = sub_mag(n, &sq);
    (s, rem)
}

#[inline]
fn trim_slice_len(a: &[u32]) -> usize {
    let mut n = a.len();
    while n > 0 && a[n - 1] == 0 {
        n -= 1;
    }
    n
}
