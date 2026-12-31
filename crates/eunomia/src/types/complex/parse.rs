//! Text parsing (`FromStr`) for [`Complex<T>`], paired with its `Display` impl.

use core::fmt;
use core::str::FromStr;

use super::Complex;

/// Error returned when parsing a [`Complex<T>`] from text fails.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParseComplexError {
    message: &'static str,
}

impl ParseComplexError {
    const fn new(message: &'static str) -> Self {
        Self { message }
    }
}

impl fmt::Display for ParseComplexError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.message)
    }
}

impl core::error::Error for ParseComplexError {}

fn parse_part<T: FromStr>(s: &str) -> Result<T, ParseComplexError> {
    if s.is_empty() {
        return Err(ParseComplexError::new("empty complex component"));
    }
    T::from_str(s).map_err(|_| ParseComplexError::new("invalid complex component"))
}

/// Find the byte index of the binary `+` or `-` separating real and imaginary
/// parts, skipping a leading sign and any exponent sign after `e`/`E`.
fn find_separator(s: &str) -> Option<usize> {
    let bytes = s.as_bytes();
    let mut prev = 0u8;
    for (i, &b) in bytes.iter().enumerate() {
        if i > 0 && (b == b'+' || b == b'-') && prev != b'e' && prev != b'E' {
            return Some(i);
        }
        prev = b;
    }
    None
}

fn parse_imag_coeff<T: FromStr>(s: &str) -> Result<T, ParseComplexError> {
    match s {
        "" | "+" => parse_part("1"),
        "-" => parse_part("-1"),
        other => parse_part(other),
    }
}

impl<T: FromStr> FromStr for Complex<T> {
    type Err = ParseComplexError;

    fn from_str(raw: &str) -> Result<Self, Self::Err> {
        let s = raw.trim();
        if s.is_empty() {
            return Err(ParseComplexError::new("empty complex literal"));
        }

        if let Some(sep) = find_separator(s) {
            let re_str = s[..sep].trim();
            let rest = s[sep..].trim();
            let sign = &rest[..1];
            let after_sign = rest[1..].trim();
            let Some(imag_body) = after_sign
                .strip_suffix('i')
                .or_else(|| after_sign.strip_suffix('j'))
            else {
                return Err(ParseComplexError::new(
                    "imaginary part must end with 'i' or 'j'",
                ));
            };
            let imag_body = imag_body.trim();
            if imag_body.starts_with('+') || imag_body.starts_with('-') {
                return Err(ParseComplexError::new(
                    "unexpected duplicate sign in imaginary part",
                ));
            }
            let re = parse_part(re_str)?;
            let im = match (sign, imag_body) {
                ("+", "") => parse_part("1")?,
                ("-", "") => parse_part("-1")?,
                ("+", body) => parse_part(body)?,
                ("-", body) => {
                    // Preserve sign cleanly for `-0`, `-inf`, `-1.5`, etc. via `FromStr`.
                    let mut buf = alloc::string::String::with_capacity(body.len() + 1);
                    buf.push('-');
                    buf.push_str(body);
                    parse_part(&buf)?
                }
                _ => return Err(ParseComplexError::new("invalid imaginary separator")),
            };
            return Ok(Self::new(re, im));
        }

        if let Some(imag_body) = s.strip_suffix('i').or_else(|| s.strip_suffix('j')) {
            let re = parse_part("0")?;
            let im = parse_imag_coeff(imag_body.trim())?;
            return Ok(Self::new(re, im));
        }

        let re = parse_part(s)?;
        let im = parse_part("0")?;
        Ok(Self::new(re, im))
    }
}
