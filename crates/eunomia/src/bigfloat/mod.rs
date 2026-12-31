//! Arbitrary-precision binary floating-point scalar ([`BigFloat`]) and its
//! correctly rounded [`Complex<BigFloat>`](crate::Complex) arithmetic layer.
//!
//! Pure `#![no_std]` + `alloc` implementation with zero external dependencies.
//! Every [`BigFloat`] carries a runtime significand precision `p >= 2` (in bits)
//! and follows IEEE 754 / GNU MPFR round-to-nearest-even semantics with signed
//! zeros, signed infinities, quiet NaN, and a wide `i64` exponent range.
//!
//! Complex arithmetic over [`Complex<BigFloat>`](crate::Complex) implements the
//! GNU MPC / C99 Annex G contract: shared runtime precision, correctly rounded
//! field operations and elementary functions, and Annex G branch cuts and
//! signed-zero conventions.

mod arith;
mod complex_core;
mod complex_exp_ln;
mod complex_inv_hyp;
mod complex_inv_trig;
pub(crate) mod complex_ops;
mod complex_pow;
mod complex_pow_exact;
mod complex_sqrt;
mod complex_trig;
mod consts;
mod exp_ln;
mod hex;
mod hyperbolic;
pub(crate) mod limbs;
mod order;
mod scalar;
mod trig;

pub use scalar::BigFloat;
pub(crate) use scalar::Kind;
