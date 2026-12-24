//! Genus-0 [`RecoveryPlan`] delegation over `grs-codec`.

use alloc::boxed::Box;
use alloc::vec::Vec;
use core::marker::PhantomData;

use fgf::{Elem, FieldBuffer, FieldElem};
use linear_code::code::{Code, Dimension};

use crate::error::{Error, map_grs_error};
use crate::geometry::{assert_len, assert_workspace_geometry, validate_distinct_indices};
use crate::rational::RationalCode;
use crate::recover::{RecoveryPlan, RecoveryPlanInner, RecoveryReport, RecoveryWorkspace};

impl<'a, F: FieldBuffer> RecoveryPlan<'a, RationalCode<F>> {
    #[track_caller]
    pub(crate) fn for_rational(
        code: &'a RationalCode<F>,
        erased: &[usize],
        check_surplus: bool,
    ) -> Result<Self, Error> {
        let erased_mask = validate_distinct_indices("RecoveryPlan::new", erased, code.length());
        let filled = erased.len();
        if let Some(grs) = code.as_grs() {
            let plan = grs
                .recovery_plan(erased, check_surplus)
                .map_err(map_grs_error)?;
            let info = plan.information_set().to_vec();
            Ok(Self {
                code,
                inner: RecoveryPlanInner::Rational {
                    grs: Some(Box::new(plan)),
                    info,
                    erased_mask,
                    filled,
                    check_surplus,
                },
            })
        } else {
            Ok(Self {
                code,
                inner: RecoveryPlanInner::Rational {
                    grs: None,
                    info: Vec::new(),
                    erased_mask,
                    filled,
                    check_surplus,
                },
            })
        }
    }

    /// Allocate a compatible reusable [`RecoveryWorkspace`].
    ///
    /// # Errors
    ///
    /// Returns [`Error::ReserveFailed`] if workspace allocation fails.
    pub fn workspace(&self) -> Result<RecoveryWorkspace<F>, Error> {
        let rational = match self.code.as_grs() {
            Some(grs) => Some(grs.workspace().map_err(map_grs_error)?),
            None => None,
        };
        Ok(RecoveryWorkspace {
            length: self.code.length(),
            dimension: self.code.dimension(),
            rational,
            #[cfg(feature = "curve")]
            info_msg: Vec::new(),
            #[cfg(feature = "curve")]
            candidate: Vec::new(),
            #[cfg(feature = "curve")]
            packed_out: Vec::new(),
            _marker: PhantomData,
        })
    }

    /// Recover the full codeword into `out`, leaving `out` unchanged on error.
    ///
    /// # Errors
    ///
    /// Returns [`Error::NotCodeword`] when `check_surplus()` is true and any
    /// surviving observation disagrees with the reconstructed codeword, or
    /// [`Error::ReserveFailed`] on allocation failure.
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
        assert_len(
            "RecoveryPlan::recover_into",
            "input length",
            received.len(),
            self.code.length(),
        );
        assert_len(
            "RecoveryPlan::recover_into",
            "output length",
            out.len(),
            self.code.length(),
        );
        assert_workspace_geometry(
            "RecoveryPlan::recover_into",
            workspace.length,
            workspace.dimension,
            self.code.length(),
            self.code.dimension(),
        );
        match &self.inner {
            RecoveryPlanInner::Rational {
                grs: Some(plan), ..
            } => {
                let ws = workspace
                    .rational
                    .as_mut()
                    .expect("RecoveryPlan::recover_into: workspace not prepared for RationalCode");
                let report = plan
                    .recover_into(received, out, ws)
                    .map_err(map_grs_error)?;
                Ok(RecoveryReport::new(report.filled))
            }
            RecoveryPlanInner::Rational {
                grs: None,
                erased_mask,
                filled,
                check_surplus,
                ..
            } => {
                if *check_surplus {
                    for (idx, &sym) in received.iter().enumerate() {
                        if !erased_mask[idx] && !sym.is_zero() {
                            return Err(Error::NotCodeword);
                        }
                    }
                }
                out.fill(Elem::<F>::ZERO);
                Ok(RecoveryReport::new(*filled))
            }
            #[cfg(feature = "curve")]
            RecoveryPlanInner::Curve { .. } => {
                unreachable!("RationalCode recovery plan always uses Rational inner")
            }
        }
    }
}
