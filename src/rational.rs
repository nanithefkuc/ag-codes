//! Genus-0 projective-line algebraic geometry codes adapting `grs-codec`.
//!
//! [`RationalCode`] wraps [`grs_codec::code::GrsCode`] for `1 <= k <= n` while
//! preserving ordered projective points and nonzero column multipliers across
//! the zero-dimension endpoint (`k == 0`) and exact odd-characteristic duality.
//! Under feature `curve`, `RationalBridge` records the explicit multiplier
//! scaling and invertible message-basis conversion between a [`RationalCode`]
//! and a `funcfield::field::RationalField` `EvaluationCode`.

#[cfg(feature = "curve")]
mod bridge;
mod code;

#[cfg(feature = "curve")]
pub use bridge::RationalBridge;
pub use code::{RationalCode, RationalWorkspace};
