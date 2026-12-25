//! Canonical basis, one-point Apéry (`curve`), and ordered systematic encoders
//! implementing [`linear_code::code::Encoder`].

#[cfg(feature = "curve")]
mod curve;
#[cfg(feature = "curve")]
mod hermitian_fft;
mod rational;

use alloc::boxed::Box;
use alloc::vec::Vec;
use core::fmt;

use fgf::{Elem, FieldBuffer};
use linear_code::code::{Code, Dimension};

#[cfg(feature = "curve")]
use crate::code::{DifferentialCode, EvaluationCode};
#[cfg(feature = "curve")]
use crate::error::Error;

#[cfg(feature = "curve")]
pub use curve::AperyEncoder;

/// Reusable workspace for [`BasisEncoder`], [`SystematicEncoder`], and
/// (under `curve`) `AperyEncoder`.
#[derive(Debug)]
pub struct EncodeWorkspace<F: FieldBuffer> {
    pub(crate) length: usize,
    pub(crate) dimension: usize,
    pub(crate) rational: Option<grs_codec::encode::Workspace<F>>,
    #[cfg(feature = "curve")]
    pub(crate) funcfield_eval: Option<funcfield::space::EvaluationWorkspace<F>>,
    #[cfg(feature = "curve")]
    pub(crate) packed_buf: Vec<u8>,
    #[cfg(feature = "curve")]
    pub(crate) fft_scratch: Option<hermitian_fft::HermitianFftScratch>,
    pub(crate) _marker: core::marker::PhantomData<fn() -> F>,
}

impl<F: FieldBuffer> EncodeWorkspace<F> {
    /// Code length this workspace was prepared for.
    #[must_use]
    pub const fn length(&self) -> usize {
        self.length
    }

    /// Code dimension this workspace was prepared for.
    #[must_use]
    pub const fn dimension(&self) -> usize {
        self.dimension
    }
}

pub(crate) enum BasisEncoderInner<'a, F: FieldBuffer> {
    Rational,
    #[cfg(feature = "curve")]
    Evaluation(curve::EvaluationBasisInner<'a, F>),
    #[cfg(feature = "curve")]
    Differential(curve::DifferentialBasisInner<'a, F>),
    #[cfg(not(feature = "curve"))]
    #[allow(dead_code)]
    _Unused(core::marker::PhantomData<&'a F>),
}

/// Prepared canonical-basis encoder bound to an immutable code `C`.
///
/// - For [`crate::rational::RationalCode`], messages are low-degree-first polynomial coefficients
///   of length `dimension()`.
/// - Under `curve`, for `EvaluationCode`, messages are canonical
///   `RiemannRochSpace` coordinates (restricted to the lexicographically smallest
///   independent basis rows when evaluation is non-injective).
/// - Under `curve`, for `DifferentialCode`, messages are coordinates in the
///   unique Reduced Row Echelon Form (RREF) generator basis on the code's
///   lexicographically smallest information set.
pub struct BasisEncoder<'a, C: Code>
where
    C::Field: FieldBuffer,
{
    pub(crate) code: &'a C,
    #[cfg_attr(not(feature = "curve"), allow(dead_code))]
    pub(crate) inner: BasisEncoderInner<'a, C::Field>,
}

impl<C: Code> fmt::Debug for BasisEncoder<'_, C>
where
    C::Field: FieldBuffer,
    C: Dimension,
{
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("BasisEncoder")
            .field("length", &self.code.length())
            .field("dimension", &self.code.dimension())
            .finish_non_exhaustive()
    }
}

pub(crate) enum SystematicEncoderInner<'a, F: FieldBuffer> {
    Rational {
        info: Vec<usize>,
        grs: Option<Box<grs_codec::encode::SystematicEncoder<'a, F>>>,
    },
    #[cfg(feature = "curve")]
    Dense {
        info: Vec<usize>,
        packed_rows: Vec<Vec<u8>>,
    },
}

/// Prepared ordered systematic encoder bound to an immutable code `C`.
///
/// Encoded codewords satisfy `out[information_set()[j]] == message[j]` for every
/// `0 <= j < dimension()`.
pub struct SystematicEncoder<'a, C: Code>
where
    C::Field: FieldBuffer,
{
    pub(crate) code: &'a C,
    pub(crate) inner: SystematicEncoderInner<'a, C::Field>,
}

impl<C: Code> fmt::Debug for SystematicEncoder<'_, C>
where
    C::Field: FieldBuffer,
    C: Dimension,
{
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SystematicEncoder")
            .field("length", &self.code.length())
            .field("dimension", &self.code.dimension())
            .field("information_set", &self.information_set())
            .finish_non_exhaustive()
    }
}

impl<C: Code> SystematicEncoder<'_, C>
where
    C::Field: FieldBuffer,
{
    /// Ordered information coordinates where codeword symbols equal message symbols.
    #[must_use]
    pub fn information_set(&self) -> &[usize] {
        match &self.inner {
            SystematicEncoderInner::Rational { info, .. } => info,
            #[cfg(feature = "curve")]
            SystematicEncoderInner::Dense { info, .. } => info,
        }
    }

    /// Gather systematic message symbols from `word` without verifying membership.
    ///
    /// # Panics
    ///
    /// Panics if `word.len() != self.code.length()` or
    /// `out.len() != self.information_set().len()` (`E3`).
    #[track_caller]
    pub fn extract_into(&self, word: &[Elem<C::Field>], out: &mut [Elem<C::Field>]) {
        let info = self.information_set();
        assert_eq!(
            word.len(),
            self.code.length(),
            "SystematicEncoder::extract_into: word length {} does not match code length {}",
            word.len(),
            self.code.length()
        );
        assert_eq!(
            out.len(),
            info.len(),
            "SystematicEncoder::extract_into: message length {} does not match dimension {}",
            out.len(),
            info.len()
        );
        for (dst, &coord) in out.iter_mut().zip(info) {
            *dst = word[coord];
        }
    }
}

#[cfg(feature = "curve")]
impl<'a, F: FieldBuffer> BasisEncoder<'a, EvaluationCode<F>> {
    pub(crate) fn for_evaluation(code: &'a EvaluationCode<F>) -> Result<Self, Error> {
        curve::basis_for_evaluation(code)
    }

    pub(crate) fn for_evaluation_binary(code: &'a EvaluationCode<F>) -> Result<Self, Error>
    where
        F: fgf::binary::BinaryField,
    {
        curve::basis_for_evaluation_binary(code)
    }
}

#[cfg(feature = "curve")]
impl<'a, F: FieldBuffer> BasisEncoder<'a, DifferentialCode<F>> {
    pub(crate) fn for_differential(code: &'a DifferentialCode<F>) -> Result<Self, Error> {
        curve::basis_for_differential(code)
    }
}

#[cfg(feature = "curve")]
impl<'a, F: FieldBuffer> SystematicEncoder<'a, EvaluationCode<F>> {
    #[track_caller]
    pub(crate) fn for_evaluation(
        code: &'a EvaluationCode<F>,
        information: &[usize],
    ) -> Result<Self, Error> {
        curve::systematic_for_evaluation(code, information)
    }
}

#[cfg(feature = "curve")]
impl<'a, F: FieldBuffer> SystematicEncoder<'a, DifferentialCode<F>> {
    #[track_caller]
    pub(crate) fn for_differential(
        code: &'a DifferentialCode<F>,
        information: &[usize],
    ) -> Result<Self, Error> {
        curve::systematic_for_differential(code, information)
    }
}
