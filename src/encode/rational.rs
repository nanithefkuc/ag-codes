//! Genus-0 [`BasisEncoder`] and [`SystematicEncoder`] implementations delegating to `grs-codec`.

use alloc::boxed::Box;
use core::marker::PhantomData;

use fgf::{Elem, FieldBuffer, FieldElem};
use linear_code::code::{Code, Dimension, Encoder};

use crate::encode::{
    BasisEncoder, BasisEncoderInner, EncodeWorkspace, SystematicEncoder, SystematicEncoderInner,
};
use crate::error::{Error, map_grs_error};
use crate::geometry::validate_distinct_indices;
use crate::rational::RationalCode;

impl<F: FieldBuffer> EncodeWorkspace<F> {
    pub(crate) fn for_rational(code: &RationalCode<F>) -> Result<Self, Error> {
        let rational = match code.as_grs() {
            Some(grs) => Some(grs.workspace().map_err(map_grs_error)?),
            None => None,
        };
        Ok(Self {
            length: code.length(),
            dimension: code.dimension(),
            rational,
            #[cfg(feature = "curve")]
            funcfield_eval: None,
            #[cfg(feature = "curve")]
            packed_buf: alloc::vec::Vec::new(),
            #[cfg(feature = "curve")]
            fft_scratch: None,
            _marker: PhantomData,
        })
    }

    #[track_caller]
    pub(crate) fn check_rational(&self, op: &'static str, code: &RationalCode<F>) {
        assert!(
            self.length == code.length() && self.dimension == code.dimension(),
            "{op}: workspace geometry ({}, {}) does not match code geometry ({}, {})",
            self.length,
            self.dimension,
            code.length(),
            code.dimension()
        );
        if code.as_grs().is_some() {
            assert!(
                self.rational.is_some(),
                "{op}: workspace was not prepared for RationalCode"
            );
        }
    }
}

impl<'a, F: FieldBuffer> BasisEncoder<'a, RationalCode<F>> {
    pub(crate) fn for_rational(code: &'a RationalCode<F>) -> Self {
        Self {
            code,
            inner: BasisEncoderInner::Rational,
        }
    }

    /// Verify codeword membership and extract its `dimension()` polynomial
    /// coefficients into `out`. Output is unchanged on error.
    ///
    /// # Errors
    ///
    /// Returns [`Error::NotCodeword`] or [`Error::ReserveFailed`].
    ///
    /// # Panics
    ///
    /// Panics on mismatched lengths or incompatible workspace (`E3`).
    #[track_caller]
    pub fn extract_into(
        &self,
        word: &[Elem<F>],
        out: &mut [Elem<F>],
        workspace: &mut EncodeWorkspace<F>,
    ) -> Result<(), Error> {
        assert_eq!(
            word.len(),
            self.code.length(),
            "BasisEncoder::extract_into: word length {} does not match code length {}",
            word.len(),
            self.code.length()
        );
        assert_eq!(
            out.len(),
            self.code.dimension(),
            "BasisEncoder::extract_into: message length {} does not match dimension {}",
            out.len(),
            self.code.dimension()
        );
        workspace.check_rational("BasisEncoder::extract_into", self.code);
        if let (Some(grs), Some(ws)) = (self.code.as_grs(), &mut workspace.rational) {
            grs.extract_coefficients_into(word, out, ws)
                .map_err(map_grs_error)
        } else if word.iter().all(|x| x.is_zero()) {
            Ok(())
        } else {
            Err(Error::NotCodeword)
        }
    }
}

impl<F: FieldBuffer> Encoder for BasisEncoder<'_, RationalCode<F>> {
    type Code = RationalCode<F>;
    type Workspace = EncodeWorkspace<F>;
    type Error = Error;

    fn code(&self) -> &Self::Code {
        self.code
    }

    fn encoder_workspace(&self) -> Result<Self::Workspace, Self::Error> {
        EncodeWorkspace::for_rational(self.code)
    }

    #[track_caller]
    fn encode_into(
        &self,
        message: &[Elem<F>],
        out: &mut [Elem<F>],
        workspace: &mut Self::Workspace,
    ) -> Result<(), Self::Error> {
        assert_eq!(
            message.len(),
            self.code.dimension(),
            "BasisEncoder::encode_into: message length {} does not match dimension {}",
            message.len(),
            self.code.dimension()
        );
        assert_eq!(
            out.len(),
            self.code.length(),
            "BasisEncoder::encode_into: output length {} does not match code length {}",
            out.len(),
            self.code.length()
        );
        workspace.check_rational("BasisEncoder::encode_into", self.code);
        if let (Some(grs), Some(ws)) = (self.code.as_grs(), &mut workspace.rational) {
            grs.coefficient_encoder()
                .encode_into(message, out, ws)
                .map_err(map_grs_error)
        } else {
            out.fill(Elem::<F>::ZERO);
            Ok(())
        }
    }
}

impl<'a, F: FieldBuffer> SystematicEncoder<'a, RationalCode<F>> {
    #[track_caller]
    pub(crate) fn for_rational(
        code: &'a RationalCode<F>,
        information: &[usize],
    ) -> Result<Self, Error> {
        assert_eq!(
            information.len(),
            code.dimension(),
            "SystematicEncoder::new: information length {} does not match dimension {}",
            information.len(),
            code.dimension()
        );
        let _ = validate_distinct_indices("SystematicEncoder::new", information, code.length());
        let grs = match code.as_grs() {
            Some(g) => Some(Box::new(g.systematic(information).map_err(map_grs_error)?)),
            None => None,
        };
        Ok(Self {
            code,
            inner: SystematicEncoderInner::Rational {
                info: information.to_vec(),
                grs,
            },
        })
    }

    /// Verify codeword membership and gather systematic message symbols into `out`.
    /// Output is unchanged on error.
    ///
    /// # Errors
    ///
    /// Returns [`Error::NotCodeword`] or [`Error::ReserveFailed`].
    ///
    /// # Panics
    ///
    /// Panics on mismatched lengths or incompatible workspace (`E3`).
    #[track_caller]
    pub fn verify_and_extract_into(
        &self,
        word: &[Elem<F>],
        out: &mut [Elem<F>],
        workspace: &mut EncodeWorkspace<F>,
    ) -> Result<(), Error> {
        assert_eq!(
            word.len(),
            self.code.length(),
            "SystematicEncoder::verify_and_extract_into: word length {} does not match code length {}",
            word.len(),
            self.code.length()
        );
        assert_eq!(
            out.len(),
            self.code.dimension(),
            "SystematicEncoder::verify_and_extract_into: message length {} does not match dimension {}",
            out.len(),
            self.code.dimension()
        );
        workspace.check_rational("SystematicEncoder::verify_and_extract_into", self.code);
        match (&self.inner, &mut workspace.rational) {
            (SystematicEncoderInner::Rational { grs: Some(sys), .. }, Some(ws)) => sys
                .verify_and_extract_into(word, out, ws)
                .map_err(map_grs_error),
            (SystematicEncoderInner::Rational { grs: None, .. }, _) => {
                if word.iter().all(|x| x.is_zero()) {
                    Ok(())
                } else {
                    Err(Error::NotCodeword)
                }
            }
            _ => unreachable!("RationalCode systematic encoder always uses Rational inner"),
        }
    }
}

impl<F: FieldBuffer> Encoder for SystematicEncoder<'_, RationalCode<F>> {
    type Code = RationalCode<F>;
    type Workspace = EncodeWorkspace<F>;
    type Error = Error;

    fn code(&self) -> &Self::Code {
        self.code
    }

    fn encoder_workspace(&self) -> Result<Self::Workspace, Self::Error> {
        EncodeWorkspace::for_rational(self.code)
    }

    #[track_caller]
    fn encode_into(
        &self,
        message: &[Elem<F>],
        out: &mut [Elem<F>],
        workspace: &mut Self::Workspace,
    ) -> Result<(), Self::Error> {
        assert_eq!(
            message.len(),
            self.code.dimension(),
            "SystematicEncoder::encode_into: message length {} does not match dimension {}",
            message.len(),
            self.code.dimension()
        );
        assert_eq!(
            out.len(),
            self.code.length(),
            "SystematicEncoder::encode_into: output length {} does not match code length {}",
            out.len(),
            self.code.length()
        );
        workspace.check_rational("SystematicEncoder::encode_into", self.code);
        match (&self.inner, &mut workspace.rational) {
            (SystematicEncoderInner::Rational { grs: Some(sys), .. }, Some(ws)) => {
                sys.encode_into(message, out, ws).map_err(map_grs_error)
            }
            (SystematicEncoderInner::Rational { grs: None, .. }, _) => {
                out.fill(Elem::<F>::ZERO);
                Ok(())
            }
            _ => unreachable!("RationalCode systematic encoder always uses Rational inner"),
        }
    }
}
