//! Checked erasure recovery plans up to full surviving generator rank.

#[cfg(feature = "curve")]
mod curve;
mod rational;

use alloc::boxed::Box;
use alloc::vec::Vec;
use core::fmt;

#[cfg(feature = "curve")]
use fgf::Elem;
use fgf::FieldBuffer;
use linear_code::code::{Code, Dimension};

#[cfg(feature = "curve")]
use crate::code::{DifferentialCode, EvaluationCode};
#[cfg(feature = "curve")]
use crate::error::Error;

/// Summary returned by a completed erasure recovery operation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct RecoveryReport {
    filled: usize,
}

impl RecoveryReport {
    #[inline]
    pub(crate) const fn new(filled: usize) -> Self {
        Self { filled }
    }

    /// Number of explicitly erased coordinates reconstructed.
    #[inline]
    #[must_use]
    pub const fn filled(&self) -> usize {
        self.filled
    }
}

/// Reusable scratch buffer for [`RecoveryPlan::recover_into`].
#[derive(Debug)]
pub struct RecoveryWorkspace<F: FieldBuffer> {
    pub(crate) length: usize,
    pub(crate) dimension: usize,
    pub(crate) rational: Option<grs_codec::encode::Workspace<F>>,
    #[cfg(feature = "curve")]
    pub(crate) info_msg: Vec<Elem<F>>,
    #[cfg(feature = "curve")]
    pub(crate) candidate: Vec<Elem<F>>,
    #[cfg(feature = "curve")]
    pub(crate) packed_out: Vec<u8>,
    pub(crate) _marker: core::marker::PhantomData<fn() -> F>,
}

impl<F: FieldBuffer> RecoveryWorkspace<F> {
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

pub(crate) enum RecoveryPlanInner<'a, F: FieldBuffer> {
    Rational {
        grs: Option<Box<grs_codec::recover::RecoveryPlan<'a, F>>>,
        info: Vec<usize>,
        erased_mask: Vec<bool>,
        filled: usize,
        check_surplus: bool,
    },
    #[cfg(feature = "curve")]
    Curve {
        info: Vec<usize>,
        erased_mask: Vec<bool>,
        filled: usize,
        check_surplus: bool,
        packed_rows: Vec<Vec<u8>>,
    },
}

/// Prepared erasure recovery plan for a fixed erasure support bound to an
/// immutable code `C`.
///
/// For genus-0 [`crate::rational::RationalCode`], delegates directly to
/// `grs_codec::recover::RecoveryPlan`. Under feature `curve`, verifies that
/// the surviving columns of the generator have full rank `dimension()` and
/// precomputes the systematic reconstruction matrix so steady-state
/// [`Self::recover_into`] calls allocate zero heap bytes (`A4`).
pub struct RecoveryPlan<'a, C: Code>
where
    C::Field: FieldBuffer,
{
    pub(crate) code: &'a C,
    pub(crate) inner: RecoveryPlanInner<'a, C::Field>,
}

impl<C: Code> fmt::Debug for RecoveryPlan<'_, C>
where
    C::Field: FieldBuffer,
    C: Dimension,
{
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RecoveryPlan")
            .field("length", &self.code.length())
            .field("dimension", &self.code.dimension())
            .field("filled", &self.filled())
            .field("check_surplus", &self.check_surplus())
            .finish_non_exhaustive()
    }
}

impl<C: Code> RecoveryPlan<'_, C>
where
    C::Field: FieldBuffer,
{
    /// The code this plan recovers for.
    #[must_use]
    pub const fn code(&self) -> &C {
        self.code
    }

    /// Deterministic surviving information coordinates used for reconstruction.
    #[must_use]
    pub fn information_set(&self) -> &[usize] {
        match &self.inner {
            RecoveryPlanInner::Rational { info, .. } => info,
            #[cfg(feature = "curve")]
            RecoveryPlanInner::Curve { info, .. } => info,
        }
    }

    /// Number of erased coordinates filled by this plan.
    #[must_use]
    pub const fn filled(&self) -> usize {
        match &self.inner {
            RecoveryPlanInner::Rational { filled, .. } => *filled,
            #[cfg(feature = "curve")]
            RecoveryPlanInner::Curve { filled, .. } => *filled,
        }
    }

    /// Whether surplus surviving coordinates are verified before committing output.
    #[must_use]
    pub const fn check_surplus(&self) -> bool {
        match &self.inner {
            RecoveryPlanInner::Rational { check_surplus, .. } => *check_surplus,
            #[cfg(feature = "curve")]
            RecoveryPlanInner::Curve { check_surplus, .. } => *check_surplus,
        }
    }
}

#[cfg(feature = "curve")]
impl<'a, F: FieldBuffer> RecoveryPlan<'a, EvaluationCode<F>> {
    #[track_caller]
    pub(crate) fn for_evaluation(
        code: &'a EvaluationCode<F>,
        erased: &[usize],
        check_surplus: bool,
    ) -> Result<Self, Error> {
        curve::plan_for_evaluation(code, erased, check_surplus)
    }

    /// Allocate a compatible reusable [`RecoveryWorkspace`].
    ///
    /// # Errors
    ///
    /// Returns [`Error::GeometryOverflow`] or [`Error::ReserveFailed`].
    pub fn workspace(&self) -> Result<RecoveryWorkspace<F>, Error> {
        curve::workspace_for_curve(self.code.length(), self.code.dimension())
    }

    /// Recover the full codeword into `out`, leaving `out` untouched on error.
    ///
    /// # Errors
    ///
    /// Returns [`Error::NotCodeword`] when `check_surplus()` is enabled and a
    /// surviving observation disagrees with the reconstructed codeword.
    ///
    /// # Panics
    ///
    /// Panics on mismatched lengths or incompatible workspace (`E3`).
    #[track_caller]
    pub fn recover_into(
        &self,
        received: &[Elem<F>],
        out: &mut [Elem<F>],
        workspace: &mut RecoveryWorkspace<F>,
    ) -> Result<RecoveryReport, Error> {
        curve::recover_curve_into(self, received, out, workspace)
    }
}

#[cfg(feature = "curve")]
impl<'a, F: FieldBuffer> RecoveryPlan<'a, DifferentialCode<F>> {
    #[track_caller]
    pub(crate) fn for_differential(
        code: &'a DifferentialCode<F>,
        erased: &[usize],
        check_surplus: bool,
    ) -> Result<Self, Error> {
        curve::plan_for_differential(code, erased, check_surplus)
    }

    /// Allocate a compatible reusable [`RecoveryWorkspace`].
    ///
    /// # Errors
    ///
    /// Returns [`Error::GeometryOverflow`] or [`Error::ReserveFailed`].
    pub fn workspace(&self) -> Result<RecoveryWorkspace<F>, Error> {
        curve::workspace_for_curve(self.code.length(), self.code.dimension())
    }

    /// Recover the full codeword into `out`, leaving `out` untouched on error.
    ///
    /// # Errors
    ///
    /// Returns [`Error::NotCodeword`] when `check_surplus()` is enabled and a
    /// surviving observation disagrees with the reconstructed codeword.
    ///
    /// # Panics
    ///
    /// Panics on mismatched lengths or incompatible workspace (`E3`).
    #[track_caller]
    pub fn recover_into(
        &self,
        received: &[Elem<F>],
        out: &mut [Elem<F>],
        workspace: &mut RecoveryWorkspace<F>,
    ) -> Result<RecoveryReport, Error> {
        curve::recover_curve_into(self, received, out, workspace)
    }
}
