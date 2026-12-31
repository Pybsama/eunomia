//! Exact arbitrary-precision integer ([`BigInt`]) and canonical rational
//! ([`Rational`]) arithmetic.
//!
//! Pure `#![no_std]` + `alloc` implementation with zero external dependencies.
//! Serves as Atlas's exact verification oracle and backs `aequitas-runtime`'s
//! rational dimension exponents.

pub(crate) mod bigint;
mod rational;

pub use bigint::BigInt;
pub use rational::Rational;
