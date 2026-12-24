//! Explicit [`ResidueRepresentation`] witnesses and the strictly guarded
//! two-tier one-point primal divisor-class certificate.

use alloc::vec::Vec;
use core::fmt;

use fgf::{Elem, FieldBuffer};
use funcfield::differential::SimplePoleDifferential;
use funcfield::divisor::Divisor;
use funcfield::field::FunctionField;
use funcfield::place::{Place, RationalPlace};

use crate::code::EvaluationCode;
use crate::error::{Error, map_funcfield_error};
use crate::params::Limits;

/// Explicit residue-twist monomial isomorphism
/// `C_Ω(D, G) = diag(scales) · C_L(D, (η) + D - G)` certified by a
/// [`SimplePoleDifferential`] `η`.
///
/// Every codeword `c ∈ C_Ω(D, G)` has the form `c_i = scales[i] * f(P_i)` for
/// a function `f ∈ L((η) + D - G)`, where `scales[i] = res_{P_i}(η) ∈ Fq^×`.
#[derive(Clone)]
pub struct ResidueRepresentation<F: FieldBuffer> {
    differential: SimplePoleDifferential<F>,
    primal: EvaluationCode<F>,
    scales: Vec<Elem<F>>,
}

impl<F: FieldBuffer> fmt::Debug for ResidueRepresentation<F> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ResidueRepresentation")
            .field("length", &self.scales.len())
            .field(
                "primal_dimension",
                &linear_code::code::Dimension::dimension(&self.primal),
            )
            .finish_non_exhaustive()
    }
}

impl<F: FieldBuffer> ResidueRepresentation<F> {
    pub(crate) fn from_witness(
        field: &FunctionField<F>,
        places: &[RationalPlace<F>],
        divisor: &Divisor<F>,
        eta: SimplePoleDifferential<F>,
        limits: Limits,
    ) -> Result<Self, Error> {
        // Validate exact ordered support matches `places` (E3 on foreign field, E4 on place mismatch).
        assert!(
            field.same_field(&eta.differential().field()),
            "ResidueRepresentation: SimplePoleDifferential belongs to a different function field"
        );
        if eta.places() != places {
            return Err(Error::DifferentialUnavailable {
                reason: "supplied SimplePoleDifferential places do not match code support order",
            });
        }
        let d_div = support_divisor(field, places)?;
        let eta_plus_d = eta.divisor().add(&d_div).map_err(map_funcfield_error)?;
        let dual_div = eta_plus_d.sub(divisor).map_err(map_funcfield_error)?;
        let primal = EvaluationCode::new(field, places.to_vec(), dual_div, limits)?;
        let scales = eta.residues().to_vec();
        Ok(Self {
            differential: eta,
            primal,
            scales,
        })
    }

    /// Underlying verified [`SimplePoleDifferential`] `η`.
    #[inline]
    #[must_use]
    pub const fn differential(&self) -> &SimplePoleDifferential<F> {
        &self.differential
    }

    /// Equivalent primal evaluation code `C_L(D, (η) + D - G)`.
    #[inline]
    #[must_use]
    pub const fn primal(&self) -> &EvaluationCode<F> {
        &self.primal
    }

    /// Nonzero local residues `[res_{P_0}(η), ..., res_{P_{n-1}}(η)]` in `Fq^×`.
    #[inline]
    #[must_use]
    pub fn scales(&self) -> &[Elem<F>] {
        &self.scales
    }
}

pub(crate) fn support_divisor<F: FieldBuffer>(
    field: &FunctionField<F>,
    places: &[RationalPlace<F>],
) -> Result<Divisor<F>, Error> {
    let terms: Vec<(Place<F>, i64)> = places.iter().map(|p| (p.as_place().clone(), 1)).collect();
    Divisor::from_terms(field, terms).map_err(map_funcfield_error)
}

/// Strictly guarded two-tier exact divisor-class certificate:
/// tests whether `K + D ~ (n + 2g - 2) * P` and, if and only if so, returns a
/// verified [`SimplePoleDifferential`] `η` with exact divisor `(η) = (n + 2g - 2)P - D`.
///
/// - **Tier 1 (fast sufficient path, strictly guarded):** Only invoked when
///   every place in `D` is finite with `ramification_index() == 1` and
///   `different_exponent() == 0` (guaranteeing `from_rational_places` takes its
///   closed-form `dx / prod(x - alpha)` path and never its greedy fallback).
///   Checks whether `(η) + D == (n + 2g - 2) P` directly, avoiding the large
///   `n`-place Hess divisor ideal while still validating all `n` places and
///   residues.
/// - **Tier 2 (exact necessary-and-sufficient certificate):** Computes
///   `field.differential_space(&((n + 2g - 2)P - D), limits)`. Since
///   `deg A = 2g - 2`, `dim Omega(A) == 0` proves non-equivalence (`Ok(None)`),
///   while any nonzero `η ∈ Omega(A)` provably satisfies `(η) = A` identically.
pub(crate) fn certify_one_point_differential<F: FieldBuffer>(
    field: &FunctionField<F>,
    places: &[RationalPlace<F>],
    pole: &RationalPlace<F>,
    limits: Limits,
) -> Result<Option<SimplePoleDifferential<F>>, Error> {
    let n = i64::try_from(places.len()).map_err(|_| Error::GeometryOverflow {
        resource: "code length i64",
    })?;
    let g = i64::try_from(field.genus()).map_err(|_| Error::GeometryOverflow {
        resource: "genus i64",
    })?;
    let target_order = n
        .checked_add(
            2_i64
                .checked_mul(g)
                .ok_or(Error::GeometryOverflow { resource: "2g" })?,
        )
        .and_then(|v| v.checked_sub(2))
        .ok_or(Error::GeometryOverflow {
            resource: "n + 2g - 2",
        })?;
    let d_div = support_divisor(field, places)?;
    let target_pole_div = Divisor::from_place(pole.as_place().clone(), target_order);
    let ff_limits = limits.to_funcfield_limits();

    // Tier 1: strictly guarded closed-form finite unramified fast path.
    let fast_eligible = places
        .iter()
        .all(|p| p.is_finite() && p.ramification_index() == 1 && p.different_exponent() == 0);
    if fast_eligible
        && let Ok(eta) =
            SimplePoleDifferential::from_rational_places(field, places.to_vec(), ff_limits)
    {
        let eta_plus_d = eta.divisor().add(&d_div).map_err(map_funcfield_error)?;
        if eta_plus_d == target_pole_div {
            return Ok(Some(eta));
        }
    }

    // Tier 2: exact necessary-and-sufficient differential space Omega((n + 2g - 2) P - D).
    let a_div = target_pole_div.sub(&d_div).map_err(map_funcfield_error)?;
    let omega = field
        .differential_space(&a_div, ff_limits)
        .map_err(map_funcfield_error)?;
    if omega.dimension() == 0 {
        return Ok(None);
    }
    let eta = omega.basis()[0].clone();
    let spd = SimplePoleDifferential::new(eta, places.to_vec(), ff_limits)
        .map_err(map_funcfield_error)?;
    Ok(Some(spd))
}

/// Automatic simple-pole differential discovery for [`crate::code::DifferentialCode::residue_representation`].
///
/// Prefers the deterministic two-tier one-point certificate when the code is
/// one-point and the class relation holds; otherwise falls back to
/// `SimplePoleDifferential::from_rational_places`, mapping failures cleanly to
/// [`Error::DifferentialUnavailable`].
pub(crate) fn automatic_simple_pole_witness<F: FieldBuffer>(
    field: &FunctionField<F>,
    places: &[RationalPlace<F>],
    one_point_pole: Option<&RationalPlace<F>>,
    limits: Limits,
) -> Result<SimplePoleDifferential<F>, Error> {
    if let Some(pole) = one_point_pole
        && let Some(spd) = certify_one_point_differential(field, places, pole, limits)?
    {
        return Ok(spd);
    }
    let ff_limits = limits.to_funcfield_limits();
    SimplePoleDifferential::from_rational_places(field, places.to_vec(), ff_limits).map_err(|err| {
        match err {
            funcfield::error::Error::ResourceLimit {
                resource,
                required,
                limit,
            } => Error::ResourceLimit {
                resource,
                required,
                limit,
            },
            funcfield::error::Error::GeometryOverflow { resource } => {
                Error::GeometryOverflow { resource }
            }
            funcfield::error::Error::ReserveFailed { bytes } => Error::ReserveFailed { bytes },
            _ => Error::DifferentialUnavailable {
                reason: "automatic SimplePoleDifferential construction did not find a witness",
            },
        }
    })
}
