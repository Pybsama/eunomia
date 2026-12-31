#![cfg_attr(not(feature = "std"), no_std)]
#![deny(missing_docs)]

//! Foundational numeric types, traits, and mixed-precision helpers for the Atlas ecosystem.
//! Single Source of Truth (SSOT) for all numeric representations.

extern crate alloc;

pub mod bigfloat;
pub mod convert;
pub mod exact;
mod impls;
pub mod interval;
pub mod layout;
mod ops;
mod packed;
pub mod relative_eq;
mod traits;
mod types;

// Re-export exact arbitrary-precision types
pub use bigfloat::BigFloat;
pub use exact::{BigInt, Rational};

// Re-export certified interval arithmetic types
pub use interval::{Interval, Uncertified};

// Native scalar operations and error-free transformations.
pub use impls::native_j::{cylindrical_j0, cylindrical_j1};
pub use ops::eft::{
    self, fast_two_sum, fast_two_sum_scalar, two_prod, two_prod_scalar, two_sum, two_sum_scalar,
    DoubleWord, EftScalar,
};
pub use ops::{
    carried_power_product, positive_scaled_product_ratio, scaled_exp, CarriedFinite, CarriedProduct,
};

// Re-export core traits
pub use traits::{
    CompensatedDot, ComplexField, CountRangeError, Field, FloatElement, NumericElement,
    OrderedField, RealElement, RealField, TryFromCount, UnitScalar,
};

// Re-export the derives beside the marker traits, matching the standard
// `serde::{Serialize, Deserialize}` consumer shape without a second import.
#[cfg(feature = "derive")]
pub use eunomia_derive::{Pod, Zeroable};

// Re-export the relative-equality trait at the crate root so the macro can
// resolve `eunomia::RelativeEq` and users can opt into the trait if needed.
pub use relative_eq::{
    AbsoluteTolerance, CloseComparable, CloseMismatch, CloseTolerance, RelativeEq, Tol,
};

// Re-export byte-layout markers (the reinterpretation fns live under `layout`)
pub use layout::{Pod, Zeroable};

// Re-export wrapper types
pub use types::{
    Bf16, Bf4, Bf8, Complex, Complex32, Complex64, ParseComplexError, F16, F32, F4, F64, F8, I16,
    I32, I8,
};

// Re-export packed layout structures and functions
pub use packed::{
    unpack_bf4_to_bf16, unpack_bf4_to_bf16_packed, unpack_bf8_to_bf16, unpack_f4_to_f32,
    unpack_f4_to_f32_packed, unpack_f8_to_f32, Packable4, Packed4Cow, Packed4Iter, Packed4Slice,
    Packed4SliceMut, Packed4Vec, PackedBf4Cow, PackedBf4Slice, PackedBf4SliceMut, PackedBf4Vec,
    PackedF4Cow, PackedF4Slice, PackedF4SliceMut, PackedF4Vec,
};

#[cfg(feature = "rkyv")]
pub use packed::{ArchivedPacked4Cow, ArchivedPacked4Vec, Packed4CowResolver, Packed4VecResolver};

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
pub use packed::unsafe_intrinsics;
