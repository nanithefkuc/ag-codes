//! Bounded-distance unique decoding reports and (under `curve`) explicit
//! prepared `EcpDecoder` and `FengRaoDecoder` engines.
//!
//! Genus-0 bounded-distance decoding is implemented directly via
//! `linear_code::decode::UniqueDecoder` on [`crate::rational::RationalCode`].

#[cfg(feature = "curve")]
mod ecp;
#[cfg(feature = "curve")]
mod fengrao;

#[cfg(feature = "curve")]
pub use ecp::{EcpCertificate, EcpDecoder, EcpWorkspace};
#[cfg(feature = "curve")]
pub use fengrao::{FengRaoDecoder, FengRaoWorkspace};

/// Summary returned by bounded-distance unique decoding.
///
/// Explicitly separates corrected unflagged errors (strictly outside the
/// erased coordinate set) from the count of erased coordinates.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct DecodeReport {
    unflagged_errors: usize,
    erasures: usize,
}

impl DecodeReport {
    #[inline]
    pub(crate) const fn new(unflagged_errors: usize, erasures: usize) -> Self {
        Self {
            unflagged_errors,
            erasures,
        }
    }

    /// Number of strictly nonzero error corrections outside the erased support.
    #[inline]
    #[must_use]
    pub const fn unflagged_errors(&self) -> usize {
        self.unflagged_errors
    }

    /// Number of explicitly erased coordinates processed.
    #[inline]
    #[must_use]
    pub const fn erasures(&self) -> usize {
        self.erasures
    }
}
