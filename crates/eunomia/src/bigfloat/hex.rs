//! Exact hexadecimal floating-point formatting and parsing (`±0x1.<hex>p±<exp>`)
//! and [`Display`](core::fmt::Display) for [`BigFloat`].

use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;
use core::fmt::{self, Write as _};

use crate::exact::bigint::shl_mag;

use super::limbs::{get_bit, trim};
use super::{BigFloat, Kind};

impl BigFloat {
    /// Exact hexadecimal floating-point representation `±0x1.<hex>p±<exp>` (with
    /// `0` / `-0` / `inf` / `-inf` / `nan` for special values).
    ///
    /// Encodes the exact significand bits aligned at the top nibble so that two
    /// values with the same precision have identical hex strings iff they are
    /// bit-identical.
    #[must_use]
    pub fn to_hex_string(&self) -> String {
        match &self.kind {
            Kind::Nan => String::from("nan"),
            Kind::Zero { neg } => String::from(if *neg { "-0x0p+0" } else { "0x0p+0" }),
            Kind::Inf { neg } => String::from(if *neg { "-inf" } else { "inf" }),
            Kind::Finite { neg, sig, exp } => {
                let sign = if *neg { "-" } else { "" };
                // Format as `0x1.<frac_hex>p<exp - 1>` where `1` is the MSB.
                let frac_bits = (self.prec - 1) as usize;
                let pad = (4 - (frac_bits % 4)) % 4;
                let total_nibbles = (frac_bits + pad) / 4;
                let shifted = shl_mag(sig, pad);
                let mut hex = String::with_capacity(total_nibbles + 16);
                let p_exp = *exp - 1;
                let exp_sign = if p_exp >= 0 { "+" } else { "" };
                if total_nibbles == 0 {
                    return format!("{sign}0x1p{exp_sign}{p_exp}");
                }
                hex.push_str(sign);
                hex.push_str("0x1.");
                for n in (0..total_nibbles).rev() {
                    let mut nib = 0_u8;
                    for b in 0..4 {
                        if get_bit(&shifted, n * 4 + b) {
                            nib |= 1 << b;
                        }
                    }
                    let ch = if nib < 10 {
                        (b'0' + nib) as char
                    } else {
                        (b'a' + (nib - 10)) as char
                    };
                    hex.push(ch);
                }
                // Strip trailing zero hex digits for canonical comparison with MPFR `%a`.
                while hex.ends_with('0') {
                    hex.pop();
                }
                if hex.ends_with('.') {
                    hex.pop();
                }
                hex.push('p');
                hex.push_str(exp_sign);
                let _ = write!(hex, "{p_exp}");
                hex
            }
        }
    }

    /// Parse a hexadecimal floating-point literal (such as `0x1.921fb54442d18p+1`,
    /// `-0x0p+0`, `inf`, `-inf`, `nan`) and round to precision `prec`.
    #[must_use]
    pub fn from_hex_str(s: &str, prec: u32) -> Option<Self> {
        let p = Self::clamp_prec(prec);
        let s = s.trim();
        let (neg, rest) = if let Some(r) = s.strip_prefix('-') {
            (true, r)
        } else if let Some(r) = s.strip_prefix('+') {
            (false, r)
        } else {
            (false, s)
        };
        if rest.eq_ignore_ascii_case("nan") {
            return Some(Self::nan(p));
        }
        if rest.eq_ignore_ascii_case("inf") || rest.eq_ignore_ascii_case("infinity") {
            return Some(Self::signed_infinity(neg, p));
        }
        let body = rest
            .strip_prefix("0x")
            .or_else(|| rest.strip_prefix("0X"))?;
        let (mant_str, exp_str) = match body.find(['p', 'P']) {
            Some(idx) => (&body[..idx], Some(&body[idx + 1..])),
            None => (body, None),
        };
        let exp_p: i64 = match exp_str {
            Some(es) => es.parse().ok()?,
            None => 0,
        };
        let (int_str, frac_str) = match mant_str.find('.') {
            Some(idx) => (&mant_str[..idx], &mant_str[idx + 1..]),
            None => (mant_str, ""),
        };
        if int_str.is_empty() && frac_str.is_empty() {
            return None;
        }
        let mut mag: Vec<u32> = Vec::new();
        for ch in int_str.bytes().chain(frac_str.bytes()) {
            let d = match ch {
                b'0'..=b'9' => u32::from(ch - b'0'),
                b'a'..=b'f' => u32::from(ch - b'a' + 10),
                b'A'..=b'F' => u32::from(ch - b'A' + 10),
                _ => return None,
            };
            mag = shl_mag(&mag, 4);
            if d != 0 {
                if mag.is_empty() {
                    mag.push(d);
                } else {
                    mag[0] |= d;
                }
            }
        }
        let mag = trim(mag);
        if mag.is_empty() {
            return Some(Self::signed_zero(neg, p));
        }
        let exp2 = exp_p.saturating_sub((frac_str.len() as i64).saturating_mul(4));
        Some(Self::round_dyadic(neg, &mag, exp2, p, false))
    }
}

impl fmt::Display for BigFloat {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.to_hex_string())
    }
}
