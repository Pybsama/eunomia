//! Arbitrary-precision signed integer ([`BigInt`]) backed by canonical
//! little-endian `u32` limbs.

use alloc::vec;
use alloc::vec::Vec;
use core::cmp::Ordering;
use core::fmt;
use core::ops::{
    Add, AddAssign, Div, Mul, MulAssign, Neg, Rem, Shl, ShlAssign, Shr, ShrAssign, Sub, SubAssign,
};

/// An arbitrary-precision signed integer.
///
/// Representation invariant:
/// - `limbs` holds the magnitude in little-endian base `2^32` with no trailing
///   zero limbs.
/// - Zero is represented uniquely as `neg == false` and `limbs.is_empty()`.
#[derive(Clone, Default, Eq, Hash, PartialEq)]
pub struct BigInt {
    neg: bool,
    limbs: Vec<u32>,
}

impl BigInt {
    /// Additive identity `0`.
    #[inline]
    #[must_use]
    pub const fn zero() -> Self {
        Self {
            neg: false,
            limbs: Vec::new(),
        }
    }

    /// Multiplicative identity `1`.
    #[inline]
    #[must_use]
    pub fn one() -> Self {
        Self {
            neg: false,
            limbs: vec![1],
        }
    }

    /// Construct from a sign flag and little-endian `u32` limbs.
    pub(crate) fn from_parts(neg: bool, mut limbs: Vec<u32>) -> Self {
        while limbs.last() == Some(&0) {
            limbs.pop();
        }
        if limbs.is_empty() {
            Self::zero()
        } else {
            Self { neg, limbs }
        }
    }

    /// Returns `true` if `self == 0`.
    #[inline]
    #[must_use]
    pub fn is_zero(&self) -> bool {
        self.limbs.is_empty()
    }

    /// Returns `true` if `self < 0`.
    #[inline]
    #[must_use]
    pub fn is_negative(&self) -> bool {
        self.neg && !self.limbs.is_empty()
    }

    /// Returns `true` if `self > 0`.
    #[inline]
    #[must_use]
    pub fn is_positive(&self) -> bool {
        !self.neg && !self.limbs.is_empty()
    }

    /// Returns `-1`, `0`, or `1` according to the sign of `self`.
    #[inline]
    #[must_use]
    pub fn signum(&self) -> i8 {
        if self.limbs.is_empty() {
            0
        } else if self.neg {
            -1
        } else {
            1
        }
    }

    /// Absolute value `|self|`.
    #[inline]
    #[must_use]
    pub fn abs(&self) -> Self {
        Self {
            neg: false,
            limbs: self.limbs.clone(),
        }
    }

    /// Number of bits in the binary representation of `|self|` (`0` for `0`).
    #[must_use]
    pub fn bit_len(&self) -> usize {
        match self.limbs.last() {
            None => 0,
            Some(&top) => (self.limbs.len() - 1) * 32 + (32 - top.leading_zeros() as usize),
        }
    }

    /// Extract the bit at position `bit` (0 = LSB) of `|self|`.
    #[inline]
    fn get_bit_mag(limbs: &[u32], bit: usize) -> bool {
        let word = bit / 32;
        if word >= limbs.len() {
            false
        } else {
            ((limbs[word] >> (bit % 32)) & 1) != 0
        }
    }

    /// Set the bit at position `bit` of `limbs` (growing if needed).
    #[inline]
    fn set_bit_mag(limbs: &mut Vec<u32>, bit: usize) {
        let word = bit / 32;
        if word >= limbs.len() {
            limbs.resize(word + 1, 0);
        }
        limbs[word] |= 1_u32 << (bit % 32);
    }

    /// Number of trailing zero bits in `|self|` (`None` when `limbs` is empty).
    fn trailing_zeros_mag(limbs: &[u32]) -> Option<usize> {
        for (i, &w) in limbs.iter().enumerate() {
            if w != 0 {
                return Some(i * 32 + w.trailing_zeros() as usize);
            }
        }
        None
    }

    /// Returns `true` if `self` is even (`0` is even).
    #[inline]
    #[must_use]
    pub fn is_even(&self) -> bool {
        self.limbs.first().is_none_or(|&w| (w & 1) == 0)
    }

    /// Greatest common divisor `gcd(|self|, |other|) >= 0` (`gcd(0, 0) == 0`).
    #[must_use]
    pub fn gcd(&self, other: &Self) -> Self {
        if self.is_zero() {
            return other.abs();
        }
        if other.is_zero() {
            return self.abs();
        }
        let mut a = self.limbs.clone();
        let mut b = other.limbs.clone();

        let shift_a = Self::trailing_zeros_mag(&a).unwrap_or(0);
        let shift_b = Self::trailing_zeros_mag(&b).unwrap_or(0);
        let common_shift = shift_a.min(shift_b);
        a = shr_mag(&a, shift_a);
        b = shr_mag(&b, shift_b);

        loop {
            match cmp_mag(&a, &b) {
                Ordering::Equal => break,
                Ordering::Greater => {
                    a = sub_mag(&a, &b);
                    let s = Self::trailing_zeros_mag(&a).unwrap_or(0);
                    a = shr_mag(&a, s);
                }
                Ordering::Less => {
                    b = sub_mag(&b, &a);
                    let s = Self::trailing_zeros_mag(&b).unwrap_or(0);
                    b = shr_mag(&b, s);
                }
            }
        }
        Self::from_parts(false, shl_mag(&a, common_shift))
    }

    /// Truncated signed division and remainder `(q, r)` with
    /// `self == q * rhs + r`, `|r| < |rhs|`, and `r` sharing `self`'s sign.
    ///
    /// # Panics
    ///
    /// Panics if `rhs` is zero.
    #[must_use]
    pub fn div_rem(&self, rhs: &Self) -> (Self, Self) {
        assert!(!rhs.is_zero(), "BigInt division by zero");
        if self.is_zero() {
            return (Self::zero(), Self::zero());
        }
        let (q_mag, r_mag) = div_rem_mag(&self.limbs, &rhs.limbs);
        let q = Self::from_parts(self.neg != rhs.neg, q_mag);
        let r = Self::from_parts(self.neg, r_mag);
        (q, r)
    }

    /// Convert `self` to `f64`, rounding to nearest with ties to even.
    /// Overflows to `±inf`.
    #[must_use]
    pub fn to_f64(&self) -> f64 {
        dyadic_to_f64(self.neg, &self.limbs, 0)
    }

    /// Convert `self` to `f32`, rounding to nearest with ties to even.
    /// Overflows to `±inf`.
    #[must_use]
    pub fn to_f32(&self) -> f32 {
        dyadic_to_f32(self.neg, &self.limbs, 0)
    }

    /// Access little-endian `u32` magnitude limbs.
    #[inline]
    pub(crate) fn mag_limbs(&self) -> &[u32] {
        &self.limbs
    }
}

/// Compare two normalized magnitude slices.
pub(crate) fn cmp_mag(a: &[u32], b: &[u32]) -> Ordering {
    let al = trim_len(a);
    let bl = trim_len(b);
    al.cmp(&bl).then_with(|| {
        for i in (0..al).rev() {
            match a[i].cmp(&b[i]) {
                Ordering::Equal => {}
                ord => return ord,
            }
        }
        Ordering::Equal
    })
}

#[inline]
fn trim_len(a: &[u32]) -> usize {
    let mut n = a.len();
    while n > 0 && a[n - 1] == 0 {
        n -= 1;
    }
    n
}

fn trim(mut v: Vec<u32>) -> Vec<u32> {
    while v.last() == Some(&0) {
        v.pop();
    }
    v
}

/// Add two magnitudes `a + b`.
pub(crate) fn add_mag(a: &[u32], b: &[u32]) -> Vec<u32> {
    let n = a.len().max(b.len());
    let mut out = Vec::with_capacity(n + 1);
    let mut carry = 0_u64;
    for i in 0..n {
        let av = u64::from(*a.get(i).unwrap_or(&0));
        let bv = u64::from(*b.get(i).unwrap_or(&0));
        let sum = av + bv + carry;
        out.push(sum as u32);
        carry = sum >> 32;
    }
    if carry != 0 {
        out.push(carry as u32);
    }
    trim(out)
}

/// Subtract magnitudes `a - b` (requires `a >= b`).
pub(crate) fn sub_mag(a: &[u32], b: &[u32]) -> Vec<u32> {
    let mut out = Vec::with_capacity(a.len());
    let mut borrow = 0_i64;
    for (i, &av) in a.iter().enumerate() {
        let bv = i64::from(*b.get(i).unwrap_or(&0));
        let diff = i64::from(av) - bv - borrow;
        if diff < 0 {
            out.push((diff + (1_i64 << 32)) as u32);
            borrow = 1;
        } else {
            out.push(diff as u32);
            borrow = 0;
        }
    }
    debug_assert_eq!(borrow, 0);
    trim(out)
}

/// Multiply two magnitudes `a * b`.
pub(crate) fn mul_mag(a: &[u32], b: &[u32]) -> Vec<u32> {
    if a.is_empty() || b.is_empty() {
        return Vec::new();
    }
    let mut out = vec![0_u32; a.len() + b.len()];
    for (i, &av) in a.iter().enumerate() {
        if av == 0 {
            continue;
        }
        let mut carry = 0_u64;
        for (j, &bv) in b.iter().enumerate() {
            let prod = u64::from(av) * u64::from(bv) + u64::from(out[i + j]) + carry;
            out[i + j] = prod as u32;
            carry = prod >> 32;
        }
        let mut k = i + b.len();
        while carry != 0 {
            let sum = u64::from(out[k]) + carry;
            out[k] = sum as u32;
            carry = sum >> 32;
            k += 1;
        }
    }
    trim(out)
}

/// Shift magnitude left by `shift` bits.
pub(crate) fn shl_mag(a: &[u32], shift: usize) -> Vec<u32> {
    if a.is_empty() || trim_len(a) == 0 {
        return Vec::new();
    }
    if shift == 0 {
        return trim(a.to_vec());
    }
    let word_shift = shift / 32;
    let bit_shift = (shift % 32) as u32;
    let mut out = vec![0_u32; word_shift + a.len() + usize::from(bit_shift != 0)];
    if bit_shift == 0 {
        out[word_shift..word_shift + a.len()].copy_from_slice(a);
    } else {
        let mut carry = 0_u32;
        for (i, &w) in a.iter().enumerate() {
            out[word_shift + i] = (w << bit_shift) | carry;
            carry = w >> (32 - bit_shift);
        }
        out[word_shift + a.len()] = carry;
    }
    trim(out)
}

/// Shift magnitude right by `shift` bits (truncating).
pub(crate) fn shr_mag(a: &[u32], shift: usize) -> Vec<u32> {
    let al = trim_len(a);
    let word_shift = shift / 32;
    if word_shift >= al {
        return Vec::new();
    }
    let bit_shift = (shift % 32) as u32;
    if bit_shift == 0 {
        return trim(a[word_shift..al].to_vec());
    }
    let mut out = Vec::with_capacity(al - word_shift);
    for i in word_shift..al {
        let lo = a[i] >> bit_shift;
        let hi = a.get(i + 1).map_or(0, |&next| next << (32 - bit_shift));
        out.push(lo | hi);
    }
    trim(out)
}

/// Divide magnitude `num` by single `u32` limb `den` (> 0).
fn div_rem_u32_mag(num: &[u32], den: u32) -> (Vec<u32>, u32) {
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

/// Divide magnitude `num` by nonzero magnitude `den`, returning `(q, r)`.
pub(crate) fn div_rem_mag(num: &[u32], den: &[u32]) -> (Vec<u32>, Vec<u32>) {
    let nl = trim_len(num);
    let dl = trim_len(den);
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
        let (q, r) = div_rem_u32_mag(num, den[0]);
        let rv = if r == 0 { Vec::new() } else { vec![r] };
        return (q, rv);
    }

    let num_bits = (nl - 1) * 32 + (32 - num[nl - 1].leading_zeros() as usize);
    let mut q = Vec::new();
    let mut rem = Vec::new();
    for bit in (0..num_bits).rev() {
        rem = shl_mag(&rem, 1);
        if BigInt::get_bit_mag(num, bit) {
            if rem.is_empty() {
                rem.push(1);
            } else {
                rem[0] |= 1;
            }
        }
        if cmp_mag(&rem, den) != Ordering::Less {
            rem = sub_mag(&rem, den);
            BigInt::set_bit_mag(&mut q, bit);
        }
    }
    (trim(q), trim(rem))
}

/// Convert `(-1)^neg * mag * 2^exp2` to `f64`, rounding to nearest ties-to-even.
pub(crate) fn dyadic_to_f64(neg: bool, mag: &[u32], exp2: i32) -> f64 {
    let Some(bits) = bit_len_mag(mag) else {
        return if neg { -0.0 } else { 0.0 };
    };
    let max_pos = i64::from(exp2) + bits as i64 - 1;
    if max_pos > 1023 {
        return if neg {
            f64::NEG_INFINITY
        } else {
            f64::INFINITY
        };
    }
    if max_pos < -1075 {
        return if neg { -0.0 } else { 0.0 };
    }
    let val = if max_pos >= -1022 {
        round_to_f64_bits(mag, bits, 53, max_pos as i32)
    } else {
        // Subnormal: round at fixed weight `2^-1074`.
        let shift_right = -1074_i64 - i64::from(exp2);
        let mant = round_shift_right(mag, shift_right);
        if mant >= (1_u64 << 52) {
            f64::from_bits(1023_u64.wrapping_sub(1022) << 52)
        } else {
            f64::from_bits(mant)
        }
    };
    if neg {
        -val
    } else {
        val
    }
}

/// Convert `(-1)^neg * mag * 2^exp2` to `f32`, rounding to nearest ties-to-even.
pub(crate) fn dyadic_to_f32(neg: bool, mag: &[u32], exp2: i32) -> f32 {
    let Some(bits) = bit_len_mag(mag) else {
        return if neg { -0.0 } else { 0.0 };
    };
    let max_pos = i64::from(exp2) + bits as i64 - 1;
    if max_pos > 127 {
        return if neg {
            f32::NEG_INFINITY
        } else {
            f32::INFINITY
        };
    }
    if max_pos < -150 {
        return if neg { -0.0 } else { 0.0 };
    }
    let val = if max_pos >= -126 {
        round_to_f32_bits(mag, bits, 24, max_pos as i32)
    } else {
        let shift_right = -149_i64 - i64::from(exp2);
        let mant = round_shift_right(mag, shift_right) as u32;
        if mant >= (1_u32 << 23) {
            f32::from_bits(1_u32 << 23)
        } else {
            f32::from_bits(mant)
        }
    };
    if neg {
        -val
    } else {
        val
    }
}

fn bit_len_mag(mag: &[u32]) -> Option<usize> {
    let n = trim_len(mag);
    if n == 0 {
        None
    } else {
        Some((n - 1) * 32 + (32 - mag[n - 1].leading_zeros() as usize))
    }
}

/// Extract top `prec` bits from `mag` (with `bits` significant bits), rounding
/// ties to even.
fn round_shift_right(mag: &[u32], shift_right: i64) -> u64 {
    if shift_right <= 0 {
        let s = (-shift_right) as usize;
        let shifted = shl_mag(mag, s);
        let lo = u64::from(*shifted.first().unwrap_or(&0));
        let hi = u64::from(*shifted.get(1).unwrap_or(&0));
        return lo | (hi << 32);
    }
    let sr = shift_right as usize;
    let q_limbs = shr_mag(mag, sr);
    let mut q = u64::from(*q_limbs.first().unwrap_or(&0))
        | (u64::from(*q_limbs.get(1).unwrap_or(&0)) << 32);
    let half_bit = BigInt::get_bit_mag(mag, sr - 1);
    if half_bit {
        let mut sticky = false;
        for b in 0..(sr - 1) {
            if BigInt::get_bit_mag(mag, b) {
                sticky = true;
                break;
            }
        }
        if sticky || (q & 1) == 1 {
            q += 1;
        }
    }
    q
}

fn round_to_f64_bits(mag: &[u32], bits: usize, prec: usize, mut exp: i32) -> f64 {
    let shift = bits as i64 - prec as i64;
    let mut mant = round_shift_right(mag, shift);
    if mant == (1_u64 << prec) {
        mant >>= 1;
        exp += 1;
    }
    if exp > 1023 {
        return f64::INFINITY;
    }
    let biased = (exp + 1023) as u64;
    f64::from_bits((biased << 52) | (mant & ((1_u64 << 52) - 1)))
}

fn round_to_f32_bits(mag: &[u32], bits: usize, prec: usize, mut exp: i32) -> f32 {
    let shift = bits as i64 - prec as i64;
    let mut mant = round_shift_right(mag, shift) as u32;
    if mant == (1_u32 << prec) {
        mant >>= 1;
        exp += 1;
    }
    if exp > 127 {
        return f32::INFINITY;
    }
    let biased = (exp + 127) as u32;
    f32::from_bits((biased << 23) | (mant & ((1_u32 << 23) - 1)))
}

impl Ord for BigInt {
    fn cmp(&self, other: &Self) -> Ordering {
        match (self.signum(), other.signum()) {
            (a, b) if a != b => a.cmp(&b),
            (0, 0) => Ordering::Equal,
            (1, 1) => cmp_mag(&self.limbs, &other.limbs),
            (-1, -1) => cmp_mag(&other.limbs, &self.limbs),
            _ => unreachable!(),
        }
    }
}

impl PartialOrd for BigInt {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl fmt::Debug for BigInt {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Display::fmt(self, f)
    }
}

impl fmt::Display for BigInt {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.is_zero() {
            return f.write_str("0");
        }
        if self.neg {
            f.write_str("-")?;
        }
        const BASE: u32 = 1_000_000_000;
        let mut cur = self.limbs.clone();
        let mut chunks = Vec::new();
        while !cur.is_empty() {
            let (q, r) = div_rem_u32_mag(&cur, BASE);
            chunks.push(r);
            cur = q;
        }
        if let Some((&top, rest)) = chunks.split_last() {
            write!(f, "{top}")?;
            for &chunk in rest.iter().rev() {
                write!(f, "{chunk:09}")?;
            }
        }
        Ok(())
    }
}

impl Neg for BigInt {
    type Output = Self;
    #[inline]
    fn neg(mut self) -> Self {
        if !self.limbs.is_empty() {
            self.neg = !self.neg;
        }
        self
    }
}

impl Neg for &BigInt {
    type Output = BigInt;
    #[inline]
    fn neg(self) -> BigInt {
        BigInt {
            neg: !self.limbs.is_empty() && !self.neg,
            limbs: self.limbs.clone(),
        }
    }
}

fn add_signed(a: &BigInt, b: &BigInt) -> BigInt {
    if a.is_zero() {
        return b.clone();
    }
    if b.is_zero() {
        return a.clone();
    }
    if a.neg == b.neg {
        BigInt::from_parts(a.neg, add_mag(&a.limbs, &b.limbs))
    } else {
        match cmp_mag(&a.limbs, &b.limbs) {
            Ordering::Equal => BigInt::zero(),
            Ordering::Greater => BigInt::from_parts(a.neg, sub_mag(&a.limbs, &b.limbs)),
            Ordering::Less => BigInt::from_parts(b.neg, sub_mag(&b.limbs, &a.limbs)),
        }
    }
}

fn sub_signed(a: &BigInt, b: &BigInt) -> BigInt {
    if b.is_zero() {
        return a.clone();
    }
    if a.is_zero() {
        return -b;
    }
    if a.neg == b.neg {
        match cmp_mag(&a.limbs, &b.limbs) {
            Ordering::Equal => BigInt::zero(),
            Ordering::Greater => BigInt::from_parts(a.neg, sub_mag(&a.limbs, &b.limbs)),
            Ordering::Less => BigInt::from_parts(!a.neg, sub_mag(&b.limbs, &a.limbs)),
        }
    } else {
        BigInt::from_parts(a.neg, add_mag(&a.limbs, &b.limbs))
    }
}

impl Add for &BigInt {
    type Output = BigInt;
    fn add(self, rhs: Self) -> BigInt {
        add_signed(self, rhs)
    }
}
impl Add for BigInt {
    type Output = Self;
    fn add(self, rhs: Self) -> Self {
        add_signed(&self, &rhs)
    }
}
impl Add<&BigInt> for BigInt {
    type Output = Self;
    fn add(self, rhs: &Self) -> Self {
        add_signed(&self, rhs)
    }
}
impl Add<BigInt> for &BigInt {
    type Output = BigInt;
    fn add(self, rhs: BigInt) -> BigInt {
        add_signed(self, &rhs)
    }
}
impl Add<u8> for BigInt {
    type Output = Self;
    fn add(self, rhs: u8) -> Self {
        add_signed(&self, &Self::from(rhs))
    }
}
impl AddAssign for BigInt {
    fn add_assign(&mut self, rhs: Self) {
        *self = add_signed(self, &rhs);
    }
}
impl AddAssign<&BigInt> for BigInt {
    fn add_assign(&mut self, rhs: &Self) {
        *self = add_signed(self, rhs);
    }
}
impl AddAssign<u8> for BigInt {
    fn add_assign(&mut self, rhs: u8) {
        *self = add_signed(self, &Self::from(rhs));
    }
}

impl Sub for &BigInt {
    type Output = BigInt;
    fn sub(self, rhs: Self) -> BigInt {
        sub_signed(self, rhs)
    }
}
impl Sub for BigInt {
    type Output = Self;
    fn sub(self, rhs: Self) -> Self {
        sub_signed(&self, &rhs)
    }
}
impl Sub<&BigInt> for BigInt {
    type Output = Self;
    fn sub(self, rhs: &Self) -> Self {
        sub_signed(&self, rhs)
    }
}
impl Sub<BigInt> for &BigInt {
    type Output = BigInt;
    fn sub(self, rhs: BigInt) -> BigInt {
        sub_signed(self, &rhs)
    }
}
impl SubAssign for BigInt {
    fn sub_assign(&mut self, rhs: Self) {
        *self = sub_signed(self, &rhs);
    }
}
impl SubAssign<&BigInt> for BigInt {
    fn sub_assign(&mut self, rhs: &Self) {
        *self = sub_signed(self, rhs);
    }
}

impl Mul for &BigInt {
    type Output = BigInt;
    fn mul(self, rhs: Self) -> BigInt {
        if self.is_zero() || rhs.is_zero() {
            BigInt::zero()
        } else {
            BigInt::from_parts(self.neg != rhs.neg, mul_mag(&self.limbs, &rhs.limbs))
        }
    }
}
impl Mul for BigInt {
    type Output = Self;
    fn mul(self, rhs: Self) -> Self {
        (&self) * (&rhs)
    }
}
impl Mul<&BigInt> for BigInt {
    type Output = Self;
    fn mul(self, rhs: &Self) -> Self {
        (&self) * rhs
    }
}
impl Mul<BigInt> for &BigInt {
    type Output = BigInt;
    fn mul(self, rhs: BigInt) -> BigInt {
        self * (&rhs)
    }
}
impl MulAssign for BigInt {
    fn mul_assign(&mut self, rhs: Self) {
        *self = (&*self) * (&rhs);
    }
}
impl MulAssign<&BigInt> for BigInt {
    fn mul_assign(&mut self, rhs: &Self) {
        *self = (&*self) * rhs;
    }
}

impl Div for &BigInt {
    type Output = BigInt;
    fn div(self, rhs: Self) -> BigInt {
        self.div_rem(rhs).0
    }
}
impl Div for BigInt {
    type Output = Self;
    fn div(self, rhs: Self) -> Self {
        self.div_rem(&rhs).0
    }
}
impl Rem for &BigInt {
    type Output = BigInt;
    fn rem(self, rhs: Self) -> BigInt {
        self.div_rem(rhs).1
    }
}
impl Rem for BigInt {
    type Output = Self;
    fn rem(self, rhs: Self) -> Self {
        self.div_rem(&rhs).1
    }
}

impl Shl<usize> for BigInt {
    type Output = Self;
    fn shl(self, rhs: usize) -> Self {
        Self::from_parts(self.neg, shl_mag(&self.limbs, rhs))
    }
}
impl Shl<usize> for &BigInt {
    type Output = BigInt;
    fn shl(self, rhs: usize) -> BigInt {
        BigInt::from_parts(self.neg, shl_mag(&self.limbs, rhs))
    }
}
impl ShlAssign<usize> for BigInt {
    fn shl_assign(&mut self, rhs: usize) {
        self.limbs = shl_mag(&self.limbs, rhs);
        if self.limbs.is_empty() {
            self.neg = false;
        }
    }
}

impl Shr<usize> for BigInt {
    type Output = Self;
    fn shr(self, rhs: usize) -> Self {
        Self::from_parts(self.neg, shr_mag(&self.limbs, rhs))
    }
}
impl Shr<usize> for &BigInt {
    type Output = BigInt;
    fn shr(self, rhs: usize) -> BigInt {
        BigInt::from_parts(self.neg, shr_mag(&self.limbs, rhs))
    }
}
impl ShrAssign<usize> for BigInt {
    fn shr_assign(&mut self, rhs: usize) {
        self.limbs = shr_mag(&self.limbs, rhs);
        if self.limbs.is_empty() {
            self.neg = false;
        }
    }
}

impl From<u32> for BigInt {
    fn from(v: u32) -> Self {
        if v == 0 {
            Self::zero()
        } else {
            Self {
                neg: false,
                limbs: vec![v],
            }
        }
    }
}
impl From<u8> for BigInt {
    fn from(v: u8) -> Self {
        Self::from(u32::from(v))
    }
}
impl From<u16> for BigInt {
    fn from(v: u16) -> Self {
        Self::from(u32::from(v))
    }
}
impl From<u64> for BigInt {
    fn from(v: u64) -> Self {
        if v == 0 {
            Self::zero()
        } else {
            Self::from_parts(false, vec![v as u32, (v >> 32) as u32])
        }
    }
}
impl From<u128> for BigInt {
    fn from(v: u128) -> Self {
        if v == 0 {
            Self::zero()
        } else {
            Self::from_parts(
                false,
                vec![
                    v as u32,
                    (v >> 32) as u32,
                    (v >> 64) as u32,
                    (v >> 96) as u32,
                ],
            )
        }
    }
}
impl From<usize> for BigInt {
    fn from(v: usize) -> Self {
        Self::from(v as u128)
    }
}
impl From<i32> for BigInt {
    fn from(v: i32) -> Self {
        Self::from_parts(v < 0, vec![v.unsigned_abs()])
    }
}
impl From<i8> for BigInt {
    fn from(v: i8) -> Self {
        Self::from(i32::from(v))
    }
}
impl From<i16> for BigInt {
    fn from(v: i16) -> Self {
        Self::from(i32::from(v))
    }
}
impl From<i64> for BigInt {
    fn from(v: i64) -> Self {
        let mut r = Self::from(v.unsigned_abs());
        if v < 0 && !r.is_zero() {
            r.neg = true;
        }
        r
    }
}
impl From<i128> for BigInt {
    fn from(v: i128) -> Self {
        let mut r = Self::from(v.unsigned_abs());
        if v < 0 && !r.is_zero() {
            r.neg = true;
        }
        r
    }
}
