//! Dual algebraic geometry differential code `C_Ω(D, G) = C_L(D, G)^⊥`.

use alloc::sync::Arc;
use alloc::vec::Vec;
use core::fmt;

use fgf::{Elem, FieldBuffer};
use funcfield::differential::SimplePoleDifferential;
use funcfield::divisor::Divisor;
use funcfield::field::FunctionField;
use funcfield::place::{Place, PlaceValue, RationalPlace};
use funcfield::space::{EvaluationPlan, OnePointBasis, RiemannRochSpace};
use gfm::dense::Matrix;
use linear_code::code::{Closure, Code, Dimension, FullCode, Membership, Syndrome, ZeroCode};
use linear_code::decode::ErasureDecoder;
use linear_code::matrix::DenseCode;
use linear_code::operations::CoordinateMap;
use order_domain::eval::EvaluationTable;
use order_domain::semigroup::{NumericalSemigroup, SemigroupAlgebra};

use crate::code::EvaluationCode;
use crate::code::evaluation::{infer_one_point_pole, validate_support_and_divisor};
use crate::code::residue::{ResidueRepresentation, automatic_simple_pole_witness};
use crate::encode::{BasisEncoder, SystematicEncoder};
use crate::error::{Error, map_funcfield_error, map_linear_code_error, map_order_domain_error};
use crate::geometry::{
    checked_mul, try_reserve_vec, try_vec_elem, validate_distinct_indices, validate_permutation,
};
use crate::matrix_util::{
    check_membership_packed, compute_syndromes_packed_into, count_nongaps_up_to,
    differential_kernel_rref, eval_table_to_matrix, pack_matrix_rows,
    semigroup_generators_from_apery,
};
use crate::params::Limits;
use crate::recover::{RecoveryPlan, RecoveryReport};

pub(crate) struct OnePointCached<F: FieldBuffer> {
    pub(crate) algebra: SemigroupAlgebra<F>,
    pub(crate) eval_table: EvaluationTable<F>,
}

pub(crate) struct DiffInner<F: FieldBuffer> {
    pub(crate) field: FunctionField<F>,
    pub(crate) places: Vec<RationalPlace<F>>,
    pub(crate) divisor: Divisor<F>,
    pub(crate) divisor_degree: i64,
    pub(crate) check_space: Option<RiemannRochSpace<F>>,
    pub(crate) check_eval_plan: Option<EvaluationPlan<F>>,
    pub(crate) check_matrix: Matrix<F>,
    pub(crate) packed_checks: Vec<Vec<u8>>,
    pub(crate) default_info_set: Vec<usize>,
    pub(crate) rref_generator: Matrix<F>,
    pub(crate) one_point_pole: Option<(RationalPlace<F>, usize)>,
    pub(crate) one_point_cached: Option<OnePointCached<F>>,
}

/// Dual algebraic geometry differential code `C_Ω(D, G) = C_L(D, G)^⊥`.
///
/// Defined authoritatively as the orthogonal complement of `ev_D(L(G))` without
/// requiring a [`SimplePoleDifferential`] witness for construction, encoding,
/// membership, syndromes, erasure recovery, ECP decoding, or Feng–Rao decoding.
///
/// - **Canonical message basis:** the mathematically unique Reduced Row Echelon
///   Form (RREF) generator matrix of `C_Ω(D, G)` on its lexicographically
///   smallest information set `default_information_set()`.
/// - **Lazy one-point preparation:** [`Self::one_point`] discovers the
///   Weierstrass semigroup and Apéry relations once via a small `OnePointBasis`
///   and expands the check table via `EvaluationTable::from_apery_values`,
///   avoiding eager materialization of a giant target Riemann–Roch space `L(m P)`.
#[derive(Clone)]
pub struct DifferentialCode<F: FieldBuffer> {
    pub(crate) inner: Arc<DiffInner<F>>,
}

impl<F: FieldBuffer> fmt::Debug for DifferentialCode<F> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("DifferentialCode")
            .field("length", &self.inner.places.len())
            .field("dimension", &self.inner.default_info_set.len())
            .field("check_count", &self.inner.packed_checks.len())
            .field("divisor_degree", &self.inner.divisor_degree)
            .field("genus", &self.inner.field.genus())
            .finish_non_exhaustive()
    }
}

impl<F: FieldBuffer> Code for DifferentialCode<F> {
    type Field = F;

    #[inline]
    fn length(&self) -> usize {
        self.inner.places.len()
    }
}

impl<F: FieldBuffer> Dimension for DifferentialCode<F> {
    #[inline]
    fn dimension(&self) -> usize {
        self.inner.default_info_set.len()
    }
}

/// Reusable workspace for [`DifferentialCode`] membership, syndrome, and
/// unprepared erasure-recovery trait methods.
#[derive(Debug)]
pub struct DifferentialWorkspace<F: FieldBuffer> {
    pub(crate) length: usize,
    pub(crate) check_count: usize,
    pub(crate) packed_word: Vec<u8>,
    pub(crate) _marker: core::marker::PhantomData<fn() -> F>,
}

impl<F: FieldBuffer> DifferentialWorkspace<F> {
    pub(crate) fn new(length: usize, check_count: usize) -> Result<Self, Error> {
        let bytes = checked_mul(length, F::BYTES, "differential workspace packed word")?;
        Ok(Self {
            length,
            check_count,
            packed_word: try_vec_elem(0u8, bytes, "differential workspace packed word")?,
            _marker: core::marker::PhantomData,
        })
    }

    #[track_caller]
    fn check(&self, op: &'static str, code: &DifferentialCode<F>) {
        assert!(
            self.length == code.length() && self.check_count == code.check_count(),
            "{op}: workspace geometry ({}, {}) does not match code geometry ({}, {})",
            self.length,
            self.check_count,
            code.length(),
            code.check_count()
        );
    }
}

/// Build `(SemigroupAlgebra, EvaluationTable)` for one-point `m * pole` via
/// a small discovery `OnePointBasis` and `EvaluationTable::from_apery_values`,
/// avoiding giant target `L(m P)` Riemann–Roch computations.
pub(crate) fn build_one_point_apery_table<F: FieldBuffer>(
    field: &FunctionField<F>,
    places: &[RationalPlace<F>],
    pole: &RationalPlace<F>,
    degree: usize,
    limits: Limits,
) -> Result<(SemigroupAlgebra<F>, EvaluationTable<F>), Error> {
    let ff_limits = limits.to_funcfield_limits();
    let discovery = field
        .one_point_basis(pole.clone(), 0, ff_limits)
        .map_err(map_funcfield_error)?;
    let sg_disc = discovery.semigroup();
    let m1 = sg_disc.multiplicity();
    let apery_set = sg_disc.apery_set();
    let ell_m = count_nongaps_up_to(m1, apery_set, degree);
    debug_assert!(ell_m >= 1);
    limits.check_horizon(ell_m)?;

    let table_bytes = checked_mul(
        checked_mul(ell_m, places.len(), "apery evaluation table cells")?,
        F::BYTES,
        "apery evaluation table bytes",
    )?;
    limits.check_workspace_bytes(table_bytes)?;

    let od_limits = limits
        .to_order_domain_limits()
        .with_max_horizon(ell_m.max(limits.max_horizon()));
    let gens = semigroup_generators_from_apery(m1, apery_set);
    let sg = NumericalSemigroup::new(&gens, ell_m, od_limits).map_err(map_order_domain_error)?;
    let algebra = SemigroupAlgebra::from_apery(sg, discovery.apery_relations().clone(), od_limits)
        .map_err(map_order_domain_error)?;

    // Evaluate only the `m1` geometric generators (`module_variable` and `apery_generator(1..m1)`).
    let eval_fn_at_places =
        |func: &funcfield::function::Function<F>| -> Result<Vec<Elem<F>>, Error> {
            let mut row = try_reserve_vec(places.len(), "apery generator evaluations")?;
            for (idx, p) in places.iter().enumerate() {
                match func.evaluate_rational(p).map_err(map_funcfield_error)? {
                    PlaceValue::Finite(v) => row.push(v),
                    PlaceValue::Pole => return Err(Error::SupportOverlap { index: idx }),
                }
            }
            Ok(row)
        };

    let x_vals = eval_fn_at_places(discovery.module_variable())?;
    let mut psi_vecs: Vec<Vec<Elem<F>>> =
        try_reserve_vec(m1.saturating_sub(1), "apery generator eval rows")?;
    for r in 1..m1 {
        psi_vecs.push(eval_fn_at_places(discovery.apery_generator(r))?);
    }
    let psi_slices: Vec<&[Elem<F>]> = psi_vecs.iter().map(Vec::as_slice).collect();
    let eval_table = EvaluationTable::from_apery_values(&algebra, &x_vals, &psi_slices, od_limits)
        .map_err(map_order_domain_error)?;

    Ok((algebra, eval_table))
}

impl<F: FieldBuffer> DifferentialCode<F> {
    /// Construct the dual differential code `C_Ω(D, G) = C_L(D, G)^⊥` for
    /// ordered support `places` and disjoint divisor `divisor`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::EmptySupport`], [`Error::DuplicatePlace`],
    /// [`Error::SupportOverlap`], [`Error::ResourceLimit`],
    /// [`Error::GeometryOverflow`], or [`Error::ReserveFailed`].
    ///
    /// # Panics
    ///
    /// Panics if any place or `divisor` belongs to a different [`FunctionField`] (`E3`).
    #[track_caller]
    pub fn new(
        field: &FunctionField<F>,
        places: Vec<RationalPlace<F>>,
        divisor: Divisor<F>,
        limits: Limits,
    ) -> Result<Self, Error> {
        validate_support_and_divisor("DifferentialCode::new", field, &places, &divisor, limits)?;
        let ff_limits = limits.to_funcfield_limits();
        let space = field
            .riemann_roch_space(&divisor, ff_limits)
            .map_err(map_funcfield_error)?;
        let eval_plan = space
            .evaluation_plan(places.clone(), ff_limits)
            .map_err(map_funcfield_error)?;
        let inferred = infer_one_point_pole(&divisor);
        Self::from_primal_parts(field, places, divisor, space, eval_plan, inferred, limits)
    }

    /// Construct the one-point dual differential code `C_Ω(D, degree * pole)`
    /// lazily without materializing the target Riemann–Roch space `L(degree * pole)`.
    ///
    /// Uses a small discovery `OnePointBasis` and `EvaluationTable::from_apery_values`
    /// to assemble the check matrix and exact canonical RREF generator, caching
    /// the resulting semigroup algebra and evaluation table for `FengRaoDecoder`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::EmptySupport`], [`Error::DuplicatePlace`],
    /// [`Error::PoleInSupport`], [`Error::ResourceLimit`],
    /// [`Error::GeometryOverflow`], or [`Error::ReserveFailed`].
    ///
    /// # Panics
    ///
    /// Panics if `pole` or any place belongs to a different [`FunctionField`] (`E3`).
    #[track_caller]
    pub fn one_point(
        field: &FunctionField<F>,
        places: Vec<RationalPlace<F>>,
        pole: RationalPlace<F>,
        degree: usize,
        limits: Limits,
    ) -> Result<Self, Error> {
        assert!(
            field.owns_place(pole.as_place()),
            "DifferentialCode::one_point: pole belongs to a different function field"
        );
        for (idx, p) in places.iter().enumerate() {
            assert!(
                field.owns_place(p.as_place()),
                "DifferentialCode::one_point: evaluation place {idx} belongs to a different function field"
            );
            if p.key() == pole.key() {
                return Err(Error::PoleInSupport { index: idx });
            }
        }
        let coeff = i64::try_from(degree).map_err(|_| Error::GeometryOverflow {
            resource: "one-point pole order",
        })?;
        let divisor = Divisor::from_place(pole.as_place().clone(), coeff);
        validate_support_and_divisor(
            "DifferentialCode::one_point",
            field,
            &places,
            &divisor,
            limits,
        )?;
        let n = places.len();
        let (algebra, eval_table) =
            build_one_point_apery_table(field, &places, &pole, degree, limits)?;
        let check_matrix = eval_table_to_matrix(&eval_table)?;
        let (_, default_info_set, rref_generator) = differential_kernel_rref(&check_matrix, n)?;
        limits.check_dimension(default_info_set.len())?;
        let packed_checks = pack_matrix_rows(&check_matrix)?;
        let divisor_degree = divisor.degree().map_err(map_funcfield_error)?;
        Ok(Self {
            inner: Arc::new(DiffInner {
                field: field.clone(),
                places,
                divisor,
                divisor_degree,
                check_space: None,
                check_eval_plan: None,
                check_matrix,
                packed_checks,
                default_info_set,
                rref_generator,
                one_point_pole: Some((pole, degree)),
                one_point_cached: Some(OnePointCached {
                    algebra,
                    eval_table,
                }),
            }),
        })
    }

    pub(crate) fn from_primal_parts(
        field: &FunctionField<F>,
        places: Vec<RationalPlace<F>>,
        divisor: Divisor<F>,
        space: RiemannRochSpace<F>,
        eval_plan: EvaluationPlan<F>,
        one_point_pole: Option<(RationalPlace<F>, usize)>,
        limits: Limits,
    ) -> Result<Self, Error> {
        let n = places.len();
        let divisor_degree = divisor.degree().map_err(map_funcfield_error)?;
        let check_matrix = eval_plan.to_matrix().map_err(map_funcfield_error)?;
        let (_, default_info_set, rref_generator) = differential_kernel_rref(&check_matrix, n)?;
        limits.check_dimension(default_info_set.len())?;
        let packed_checks = pack_matrix_rows(&check_matrix)?;
        Ok(Self {
            inner: Arc::new(DiffInner {
                field: field.clone(),
                places,
                divisor,
                divisor_degree,
                check_space: Some(space),
                check_eval_plan: Some(eval_plan),
                check_matrix,
                packed_checks,
                default_info_set,
                rref_generator,
                one_point_pole,
                one_point_cached: None,
            }),
        })
    }

    /// Underlying algebraic function field.
    #[inline]
    #[must_use]
    pub fn field(&self) -> &FunctionField<F> {
        &self.inner.field
    }

    /// Ordered rational evaluation places `D = [P_0, ..., P_{n-1}]`.
    #[inline]
    #[must_use]
    pub fn places(&self) -> &[RationalPlace<F>] {
        &self.inner.places
    }

    /// Defining divisor `G` of `C_Ω(D, G) = C_L(D, G)^⊥`.
    #[inline]
    #[must_use]
    pub fn divisor(&self) -> &Divisor<F> {
        &self.inner.divisor
    }

    /// Exact degree `deg(G)`.
    #[inline]
    #[must_use]
    pub fn divisor_degree(&self) -> i64 {
        self.inner.divisor_degree
    }

    /// Defining primal check Riemann–Roch space `L(G)` (materialized lazily if
    /// this code was constructed via [`Self::one_point`]).
    ///
    /// Note that `L(G)` is the *parity-check* space of `C_Ω(D, G)`, not its
    /// message space.
    ///
    /// # Errors
    ///
    /// Returns [`Error::ResourceLimit`], [`Error::GeometryOverflow`], or
    /// [`Error::ReserveFailed`] if lazy materialization exceeds `limits`.
    pub fn check_space(&self, limits: Limits) -> Result<RiemannRochSpace<F>, Error> {
        if let Some(space) = &self.inner.check_space {
            return Ok(space.clone());
        }
        self.inner
            .field
            .riemann_roch_space(&self.inner.divisor, limits.to_funcfield_limits())
            .map_err(map_funcfield_error)
    }

    /// Evaluation plan for the defining primal check space `L(G)` (materialized
    /// lazily if this code was constructed via [`Self::one_point`]).
    ///
    /// # Errors
    ///
    /// Returns [`Error::ResourceLimit`], [`Error::GeometryOverflow`], or
    /// [`Error::ReserveFailed`].
    pub fn evaluation_plan(&self, limits: Limits) -> Result<EvaluationPlan<F>, Error> {
        if let Some(plan) = &self.inner.check_eval_plan {
            return Ok(plan.clone());
        }
        let space = self.check_space(limits)?;
        space
            .evaluation_plan(self.inner.places.clone(), limits.to_funcfield_limits())
            .map_err(map_funcfield_error)
    }

    /// Goppa designed minimum distance `max(0, deg(G) - (2g - 2))` clamped to
    /// `0..=length()`.
    #[must_use]
    pub fn designed_distance(&self) -> usize {
        let n = self.inner.places.len();
        let g = i64::try_from(self.inner.field.genus()).unwrap_or(i64::MAX / 4);
        let bound = self.inner.divisor_degree.saturating_sub(2 * g - 2);
        if bound <= 0 {
            0
        } else {
            usize::try_from(bound).unwrap_or(usize::MAX).min(n)
        }
    }

    /// One-point pole and nonnegative degree `(P, m)` when `G = m * P`.
    #[must_use]
    pub fn one_point_pole(&self) -> Option<(&RationalPlace<F>, usize)> {
        self.inner.one_point_pole.as_ref().map(|(p, m)| (p, *m))
    }

    /// Construct the [`OnePointBasis`] at `one_point_pole()` up to `m`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::NotOnePoint`] if not a nonnegative one-point code, or
    /// resource errors from `funcfield`.
    pub fn one_point_basis(&self, limits: Limits) -> Result<OnePointBasis<F>, Error> {
        let Some((pole, degree)) = self.one_point_pole() else {
            return Err(Error::NotOnePoint);
        };
        self.inner
            .field
            .one_point_basis(pole.clone(), degree, limits.to_funcfield_limits())
            .map_err(map_funcfield_error)
    }

    /// Lexicographically smallest information set of `C_Ω(D, G)` itself
    /// (the pivot columns of its unique RREF generator matrix).
    #[inline]
    #[must_use]
    pub fn default_information_set(&self) -> Vec<usize> {
        self.inner.default_info_set.clone()
    }

    /// Materialize this code as a [`DenseCode`] (check presentation retaining
    /// all check rows in order).
    ///
    /// # Errors
    ///
    /// Returns [`Error::GeometryOverflow`] if matrix capacity is exceeded.
    pub fn to_dense(&self) -> Result<DenseCode<F>, Error> {
        DenseCode::from_parity_check(self.inner.check_matrix.clone()).map_err(map_linear_code_error)
    }

    /// Exact orthogonal dual `C_L(D, G) = C_Ω(D, G)^⊥` (differential-free).
    ///
    /// # Errors
    ///
    /// Returns [`Error::ResourceLimit`], [`Error::GeometryOverflow`], or
    /// [`Error::ReserveFailed`].
    pub fn dual(&self, limits: Limits) -> Result<EvaluationCode<F>, Error> {
        if let Some((pole, degree)) = self.one_point_pole() {
            EvaluationCode::one_point(
                &self.inner.field,
                self.inner.places.clone(),
                pole.clone(),
                degree,
                limits,
            )
        } else {
            EvaluationCode::new(
                &self.inner.field,
                self.inner.places.clone(),
                self.inner.divisor.clone(),
                limits,
            )
        }
    }

    /// Construct an explicit residue-twist isomorphism
    /// `C_Ω(D, G) = diag(res(η)) · C_L(D, (η) + D - G)` using automatic
    /// simple-pole differential discovery.
    ///
    /// Prefers the deterministic two-tier one-point certificate when applicable.
    /// Returning [`Error::DifferentialUnavailable`] indicates only that automatic
    /// discovery did not find a witness; callers may supply one directly via
    /// [`Self::residue_representation_with`].
    ///
    /// # Errors
    ///
    /// Returns [`Error::DifferentialUnavailable`], [`Error::ResourceLimit`],
    /// [`Error::GeometryOverflow`], or [`Error::ReserveFailed`].
    pub fn residue_representation(
        &self,
        limits: Limits,
    ) -> Result<ResidueRepresentation<F>, Error> {
        let pole = self.one_point_pole().map(|(p, _)| p);
        let eta =
            automatic_simple_pole_witness(&self.inner.field, &self.inner.places, pole, limits)?;
        self.residue_representation_with(eta, limits)
    }

    /// Construct an explicit residue-twist isomorphism using a caller-supplied
    /// [`SimplePoleDifferential`].
    ///
    /// # Errors
    ///
    /// Returns [`Error::DifferentialUnavailable`] if `eta.places()` does not
    /// match `self.places()` in exact order, or resource errors under `limits`.
    ///
    /// # Panics
    ///
    /// Panics if `eta` belongs to a different [`FunctionField`] (`E3`).
    #[track_caller]
    pub fn residue_representation_with(
        &self,
        eta: SimplePoleDifferential<F>,
        limits: Limits,
    ) -> Result<ResidueRepresentation<F>, Error> {
        ResidueRepresentation::from_witness(
            &self.inner.field,
            &self.inner.places,
            &self.inner.divisor,
            eta,
            limits,
        )
    }

    /// Puncture at ordered surviving coordinates `keep`: yields `C_Ω(D', G - S)`
    /// where `S` is the divisor of removed places (`puncture(C_L^⊥) = shorten(C_L)^⊥`).
    ///
    /// # Errors
    ///
    /// Returns [`Error::ResourceLimit`], [`Error::GeometryOverflow`], or
    /// [`Error::ReserveFailed`].
    ///
    /// # Panics
    ///
    /// Panics if any index in `keep` is out of range or repeated (`E3`).
    #[track_caller]
    pub fn puncture(
        &self,
        keep: &[usize],
        limits: Limits,
    ) -> Result<(Closure<Self>, CoordinateMap), Error> {
        let n = self.inner.places.len();
        let kept_mask = validate_distinct_indices("DifferentialCode::puncture", keep, n);
        let map = CoordinateMap::new(n, keep.to_vec());
        if keep.is_empty() {
            return Ok((Closure::Zero(ZeroCode::new(0)), map));
        }
        let s_terms: Vec<(Place<F>, i64)> = (0..n)
            .filter(|&i| !kept_mask[i])
            .map(|i| (self.inner.places[i].as_place().clone(), 1))
            .collect();
        let s_div = Divisor::from_terms(&self.inner.field, s_terms).map_err(map_funcfield_error)?;
        let new_div = self
            .inner
            .divisor
            .sub(&s_div)
            .map_err(map_funcfield_error)?;
        let retained: Vec<RationalPlace<F>> =
            keep.iter().map(|&i| self.inner.places[i].clone()).collect();
        let code = Self::new(&self.inner.field, retained, new_div, limits)?;
        Ok((closure_for_diff(code), map))
    }

    /// Shorten by imposing zero at `remove` and deleting those coordinates:
    /// yields `C_Ω(D', G)` (`shorten(C_L^⊥) = puncture(C_L)^⊥`).
    ///
    /// # Errors
    ///
    /// Returns [`Error::ResourceLimit`], [`Error::GeometryOverflow`], or
    /// [`Error::ReserveFailed`].
    ///
    /// # Panics
    ///
    /// Panics if any index in `remove` is out of range or repeated (`E3`).
    #[track_caller]
    pub fn shorten(
        &self,
        remove: &[usize],
        limits: Limits,
    ) -> Result<(Closure<Self>, CoordinateMap), Error> {
        let n = self.inner.places.len();
        let removed_mask = validate_distinct_indices("DifferentialCode::shorten", remove, n);
        let keep: Vec<usize> = (0..n).filter(|&i| !removed_mask[i]).collect();
        let map = CoordinateMap::new(n, keep.clone());
        if keep.is_empty() {
            return Ok((Closure::Zero(ZeroCode::new(0)), map));
        }
        let retained: Vec<RationalPlace<F>> =
            keep.iter().map(|&i| self.inner.places[i].clone()).collect();
        let code = if let Some((pole, degree)) = self.one_point_pole() {
            Self::one_point(&self.inner.field, retained, pole.clone(), degree, limits)?
        } else {
            Self::new(
                &self.inner.field,
                retained,
                self.inner.divisor.clone(),
                limits,
            )?
        };
        Ok((closure_for_diff(code), map))
    }

    /// Reorder coordinates according to permutation `new_to_old`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::ResourceLimit`], [`Error::GeometryOverflow`], or
    /// [`Error::ReserveFailed`].
    ///
    /// # Panics
    ///
    /// Panics if `new_to_old` is not a permutation of `0..self.length()` (`E3`).
    #[track_caller]
    pub fn permute(
        &self,
        new_to_old: &[usize],
        limits: Limits,
    ) -> Result<(Self, CoordinateMap), Error> {
        let n = self.inner.places.len();
        validate_permutation("DifferentialCode::permute", new_to_old, n);
        let map = CoordinateMap::new(n, new_to_old.to_vec());
        let permuted: Vec<RationalPlace<F>> = new_to_old
            .iter()
            .map(|&i| self.inner.places[i].clone())
            .collect();
        let code = if let Some((pole, degree)) = self.one_point_pole() {
            Self::one_point(&self.inner.field, permuted, pole.clone(), degree, limits)?
        } else {
            Self::new(
                &self.inner.field,
                permuted,
                self.inner.divisor.clone(),
                limits,
            )?
        };
        Ok((code, map))
    }

    /// Prepare the canonical RREF basis encoder for `C_Ω(D, G)`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::GeometryOverflow`] or [`Error::ReserveFailed`].
    pub fn basis_encoder(&self) -> Result<BasisEncoder<'_, Self>, Error> {
        BasisEncoder::for_differential(self)
    }

    /// Prepare an ordered systematic encoder for `information`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::NotInformationSet`] if `information` restricts to a
    /// singular generator submatrix, or resource errors.
    ///
    /// # Panics
    ///
    /// Panics if `information.len() != self.dimension()`, or if any coordinate
    /// is out of range or repeated (`E3`).
    #[track_caller]
    pub fn systematic(&self, information: &[usize]) -> Result<SystematicEncoder<'_, Self>, Error> {
        SystematicEncoder::for_differential(self, information)
    }

    /// Prepare a rank-verified erasure recovery plan for fixed `erased` coordinates.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InsufficientRank`] if surviving generator columns have
    /// rank below `self.dimension()`, or resource errors.
    ///
    /// # Panics
    ///
    /// Panics if any coordinate in `erased` is out of range or repeated (`E3`).
    #[track_caller]
    pub fn recovery_plan(
        &self,
        erased: &[usize],
        check_surplus: bool,
    ) -> Result<RecoveryPlan<'_, Self>, Error> {
        RecoveryPlan::for_differential(self, erased, check_surplus)
    }

    pub(crate) fn rref_generator_matrix(&self) -> &Matrix<F> {
        &self.inner.rref_generator
    }

    pub(crate) fn one_point_cached(&self) -> Option<&OnePointCached<F>> {
        self.inner.one_point_cached.as_ref()
    }
}

fn closure_for_diff<F: FieldBuffer>(code: DifferentialCode<F>) -> Closure<DifferentialCode<F>> {
    let n = code.length();
    let k = code.dimension();
    if k == 0 {
        Closure::Zero(ZeroCode::new(n))
    } else if k == n {
        Closure::Full(FullCode::new(n))
    } else {
        Closure::Family(code)
    }
}

impl<F: FieldBuffer> Membership for DifferentialCode<F> {
    type Workspace = DifferentialWorkspace<F>;
    type Error = Error;

    fn membership_workspace(&self) -> Result<Self::Workspace, Self::Error> {
        DifferentialWorkspace::new(self.length(), self.check_count())
    }

    #[track_caller]
    fn contains(
        &self,
        word: &[Elem<F>],
        workspace: &mut Self::Workspace,
    ) -> Result<bool, Self::Error> {
        assert_eq!(
            word.len(),
            self.length(),
            "DifferentialCode::contains: word length {} does not match code length {}",
            word.len(),
            self.length()
        );
        workspace.check("DifferentialCode::contains", self);
        Ok(check_membership_packed(
            &self.inner.packed_checks,
            word,
            &mut workspace.packed_word,
        ))
    }
}

impl<F: FieldBuffer> Syndrome for DifferentialCode<F> {
    type Workspace = DifferentialWorkspace<F>;
    type Error = Error;

    fn check_count(&self) -> usize {
        self.inner.packed_checks.len()
    }

    fn syndrome_workspace(&self) -> Result<Self::Workspace, Self::Error> {
        DifferentialWorkspace::new(self.length(), self.check_count())
    }

    #[track_caller]
    fn syndrome_into(
        &self,
        word: &[Elem<F>],
        out: &mut [Elem<F>],
        workspace: &mut Self::Workspace,
    ) -> Result<(), Self::Error> {
        assert_eq!(
            word.len(),
            self.length(),
            "DifferentialCode::syndrome_into: word length {} does not match code length {}",
            word.len(),
            self.length()
        );
        assert_eq!(
            out.len(),
            self.check_count(),
            "DifferentialCode::syndrome_into: output length {} does not match check count {}",
            out.len(),
            self.check_count()
        );
        workspace.check("DifferentialCode::syndrome_into", self);
        compute_syndromes_packed_into(
            &self.inner.packed_checks,
            word,
            &mut workspace.packed_word,
            out,
        );
        Ok(())
    }
}

impl<F: FieldBuffer> ErasureDecoder for DifferentialCode<F> {
    type Code = Self;
    type Workspace = DifferentialWorkspace<F>;
    type Error = Error;
    type Report = RecoveryReport;

    fn code(&self) -> &Self::Code {
        self
    }

    fn erasure_workspace(&self) -> Result<Self::Workspace, Self::Error> {
        DifferentialWorkspace::new(self.length(), self.check_count())
    }

    /// Unprepared erasure recovery (allocates a per-call [`RecoveryPlan`] and
    /// verifies surplus surviving symbols). For zero-allocation steady-state
    /// recovery, prepare [`Self::recovery_plan`].
    #[track_caller]
    fn recover_into(
        &self,
        received: &[Elem<F>],
        erased: &[usize],
        out: &mut [Elem<F>],
        workspace: &mut Self::Workspace,
    ) -> Result<Self::Report, Self::Error> {
        assert_eq!(
            received.len(),
            self.length(),
            "DifferentialCode::recover_into: input length {} does not match code length {}",
            received.len(),
            self.length()
        );
        assert_eq!(
            out.len(),
            self.length(),
            "DifferentialCode::recover_into: output length {} does not match code length {}",
            out.len(),
            self.length()
        );
        workspace.check("DifferentialCode::recover_into", self);
        let plan = self.recovery_plan(erased, true)?;
        let mut plan_ws = plan.workspace()?;
        plan.recover_into(received, out, &mut plan_ws)
    }
}
