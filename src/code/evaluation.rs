//! Primal algebraic geometry evaluation code `C_L(D, G) = im(ev_D: L(G) -> Fq^n)`.

use alloc::sync::Arc;
use alloc::vec::Vec;
use core::fmt;

use fgf::{Elem, FieldBuffer};
use funcfield::divisor::Divisor;
use funcfield::field::FunctionField;
use funcfield::place::{Place, PlaceKey, RationalPlace};
use funcfield::space::{
    Coordinates, EvaluationPlan, EvaluationWorkspace as FfEvalWorkspace, OnePointBasis,
    RiemannRochSpace,
};
use gfm::dense::Matrix;
use linear_code::code::{Closure, Code, Dimension, FullCode, Membership, Syndrome, ZeroCode};
use linear_code::decode::ErasureDecoder;
use linear_code::matrix::DenseCode;
use linear_code::operations::CoordinateMap;

use crate::code::DifferentialCode;
use crate::encode::{AperyEncoder, BasisEncoder, SystematicEncoder};
use crate::error::{Error, map_funcfield_error, map_linear_code_error};
use crate::geometry::{checked_mul, try_vec_elem, validate_distinct_indices, validate_permutation};
use crate::matrix_util::{
    canonical_check_from_generator, check_membership_packed, compute_syndromes_packed_into,
    lex_independent_rows, pack_matrix_rows, restrict_rows,
};
use crate::params::Limits;
use crate::rational::RationalBridge;
use crate::recover::{RecoveryPlan, RecoveryReport};

pub(crate) struct EvalInner<F: FieldBuffer> {
    pub(crate) field: FunctionField<F>,
    pub(crate) places: Vec<RationalPlace<F>>,
    pub(crate) divisor: Divisor<F>,
    pub(crate) divisor_degree: i64,
    pub(crate) space: RiemannRochSpace<F>,
    pub(crate) eval_plan: EvaluationPlan<F>,
    pub(crate) independent_rows: Vec<usize>,
    pub(crate) generator: Matrix<F>,
    pub(crate) packed_checks: Vec<Vec<u8>>,
    pub(crate) one_point_pole: Option<(RationalPlace<F>, usize)>,
}

/// Primal algebraic geometry evaluation code `C_L(D, G) = im(ev_D: L(G) -> Fq^n)`.
///
/// Supports arbitrary multipoint divisors, non-injective evaluation (`deg(G) >= n`),
/// zero and full endpoints (`k == 0`, `k == n`), and all three `funcfield`
/// presentations (`RationalField`, `SimpleExtension`, `RecursiveTower`).
#[derive(Clone)]
pub struct EvaluationCode<F: FieldBuffer> {
    pub(crate) inner: Arc<EvalInner<F>>,
}

impl<F: FieldBuffer> fmt::Debug for EvaluationCode<F> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("EvaluationCode")
            .field("length", &self.inner.places.len())
            .field("dimension", &self.inner.independent_rows.len())
            .field("space_dimension", &self.inner.space.dimension())
            .field("divisor_degree", &self.inner.divisor_degree)
            .field("genus", &self.inner.field.genus())
            .finish_non_exhaustive()
    }
}

impl<F: FieldBuffer> Code for EvaluationCode<F> {
    type Field = F;

    #[inline]
    fn length(&self) -> usize {
        self.inner.places.len()
    }
}

impl<F: FieldBuffer> Dimension for EvaluationCode<F> {
    #[inline]
    fn dimension(&self) -> usize {
        self.inner.independent_rows.len()
    }
}

/// Reusable workspace for [`EvaluationCode`] membership, syndrome, and
/// unprepared erasure-recovery trait methods.
#[derive(Debug)]
pub struct EvaluationWorkspace<F: FieldBuffer> {
    pub(crate) length: usize,
    pub(crate) check_count: usize,
    pub(crate) packed_word: Vec<u8>,
    pub(crate) _marker: core::marker::PhantomData<fn() -> F>,
}

impl<F: FieldBuffer> EvaluationWorkspace<F> {
    pub(crate) fn new(length: usize, check_count: usize) -> Result<Self, Error> {
        let bytes = checked_mul(length, F::BYTES, "evaluation workspace packed word")?;
        Ok(Self {
            length,
            check_count,
            packed_word: try_vec_elem(0u8, bytes, "evaluation workspace packed word")?,
            _marker: core::marker::PhantomData,
        })
    }

    #[track_caller]
    fn check(&self, op: &'static str, code: &EvaluationCode<F>) {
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

pub(crate) fn validate_support_and_divisor<F: FieldBuffer>(
    op: &'static str,
    field: &FunctionField<F>,
    places: &[RationalPlace<F>],
    divisor: &Divisor<F>,
    limits: Limits,
) -> Result<(), Error> {
    assert!(
        field.owns_divisor(divisor),
        "{op}: divisor belongs to a different function field"
    );
    for (idx, p) in places.iter().enumerate() {
        assert!(
            field.owns_place(p.as_place()),
            "{op}: evaluation place {idx} belongs to a different function field"
        );
    }
    if places.is_empty() {
        return Err(Error::EmptySupport);
    }
    limits.check_code_length(places.len())?;

    let mut keyed: Vec<(&PlaceKey, usize)> = places
        .iter()
        .enumerate()
        .map(|(i, p)| (p.key(), i))
        .collect();
    keyed.sort_unstable_by(|a, b| a.0.cmp(b.0).then_with(|| a.1.cmp(&b.1)));
    for pair in keyed.windows(2) {
        if pair[0].0 == pair[1].0 {
            let first = pair[0].1.min(pair[1].1);
            let second = pair[0].1.max(pair[1].1);
            return Err(Error::DuplicatePlace { first, second });
        }
    }
    for (index, p) in places.iter().enumerate() {
        if divisor.coefficient(p.as_place()) != 0 {
            return Err(Error::SupportOverlap { index });
        }
    }
    Ok(())
}

pub(crate) fn infer_one_point_pole<F: FieldBuffer>(
    divisor: &Divisor<F>,
) -> Option<(RationalPlace<F>, usize)> {
    let terms = divisor.terms();
    if terms.len() != 1 {
        return None;
    }
    let (place, coeff) = &terms[0];
    if *coeff < 0 {
        return None;
    }
    let deg = usize::try_from(*coeff).ok()?;
    let rp = place.as_rational()?;
    Some((rp, deg))
}

impl<F: FieldBuffer> EvaluationCode<F> {
    /// Construct the primal evaluation code `C_L(D, G)` for ordered support
    /// `places` and disjoint divisor `divisor`.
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
        let inferred = infer_one_point_pole(&divisor);
        Self::build_with_pole_hint(field, places, divisor, inferred, limits)
    }

    /// Construct the one-point primal evaluation code `C_L(D, degree * pole)`.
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
            "EvaluationCode::one_point: pole belongs to a different function field"
        );
        for (idx, p) in places.iter().enumerate() {
            assert!(
                field.owns_place(p.as_place()),
                "EvaluationCode::one_point: evaluation place {idx} belongs to a different function field"
            );
            if p.key() == pole.key() {
                return Err(Error::PoleInSupport { index: idx });
            }
        }
        let coeff = i64::try_from(degree).map_err(|_| Error::GeometryOverflow {
            resource: "one-point pole order",
        })?;
        let divisor = Divisor::from_place(pole.as_place().clone(), coeff);
        Self::build_with_pole_hint(field, places, divisor, Some((pole, degree)), limits)
    }

    #[track_caller]
    fn build_with_pole_hint(
        field: &FunctionField<F>,
        places: Vec<RationalPlace<F>>,
        divisor: Divisor<F>,
        one_point_pole: Option<(RationalPlace<F>, usize)>,
        limits: Limits,
    ) -> Result<Self, Error> {
        validate_support_and_divisor("EvaluationCode::new", field, &places, &divisor, limits)?;
        let n = places.len();
        let divisor_degree = divisor.degree().map_err(map_funcfield_error)?;
        let ff_limits = limits.to_funcfield_limits();
        let space = field
            .riemann_roch_space(&divisor, ff_limits)
            .map_err(map_funcfield_error)?;
        let eval_plan = space
            .evaluation_plan(places.clone(), ff_limits)
            .map_err(map_funcfield_error)?;

        let full_eval = eval_plan.to_matrix().map_err(map_funcfield_error)?;
        let (independent_rows, generator) = if space.dimension() == 0 {
            (Vec::new(), full_eval)
        } else if divisor_degree < i64::try_from(n).unwrap_or(i64::MAX) {
            // deg(G) < n => deg(G - D) < 0 => ker(ev_D) = L(G - D) = {0} (injective!).
            ((0..space.dimension()).collect(), full_eval)
        } else {
            let rows = lex_independent_rows(&full_eval)?;
            let generator = if rows.len() == full_eval.rows() {
                full_eval
            } else {
                restrict_rows(&full_eval, &rows)?
            };
            (rows, generator)
        };
        limits.check_dimension(independent_rows.len())?;

        let check_matrix = canonical_check_from_generator(&generator, n)?;
        let packed_checks = pack_matrix_rows(&check_matrix)?;

        Ok(Self {
            inner: Arc::new(EvalInner {
                field: field.clone(),
                places,
                divisor,
                divisor_degree,
                space,
                eval_plan,
                independent_rows,
                generator,
                packed_checks,
                one_point_pole,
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

    /// Code divisor `G`.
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

    /// Underlying Riemann–Roch space `L(G)`.
    #[inline]
    #[must_use]
    pub fn space(&self) -> &RiemannRochSpace<F> {
        &self.inner.space
    }

    /// Precomputed evaluation plan `ev_D: L(G) -> Fq^n`.
    #[inline]
    #[must_use]
    pub fn evaluation_plan(&self) -> &EvaluationPlan<F> {
        &self.inner.eval_plan
    }

    /// Whether `ev_D: L(G) -> Fq^n` is injective (`dimension() == space().dimension()`).
    #[inline]
    #[must_use]
    pub fn is_evaluation_injective(&self) -> bool {
        self.inner.independent_rows.len() == self.inner.space.dimension()
    }

    /// Lexicographically smallest indices into `space().basis()` forming the
    /// canonical message basis of `C_L(D, G)`.
    #[inline]
    #[must_use]
    pub fn independent_basis_indices(&self) -> &[usize] {
        &self.inner.independent_rows
    }

    /// Goppa designed minimum distance (`n` if `deg(G) < 0`, `n - deg(G)` if
    /// `0 <= deg(G) < n`, `0` if `deg(G) >= n`).
    #[must_use]
    pub fn designed_distance(&self) -> usize {
        let n = self.inner.places.len();
        if self.inner.divisor_degree < 0 {
            n
        } else {
            let deg = usize::try_from(self.inner.divisor_degree).unwrap_or(usize::MAX);
            n.saturating_sub(deg)
        }
    }

    /// One-point pole and nonnegative degree `(P, m)` when `G = m * P` with
    /// `P` rational and `m >= 0`.
    #[must_use]
    pub fn one_point_pole(&self) -> Option<(&RationalPlace<F>, usize)> {
        self.inner.one_point_pole.as_ref().map(|(p, m)| (p, *m))
    }

    /// Construct the [`OnePointBasis`] at `one_point_pole()` up to `m`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::NotOnePoint`] if this is not a nonnegative one-point code,
    /// or resource errors from `funcfield`.
    pub fn one_point_basis(&self, limits: Limits) -> Result<OnePointBasis<F>, Error> {
        let Some((pole, degree)) = self.one_point_pole() else {
            return Err(Error::NotOnePoint);
        };
        self.inner
            .field
            .one_point_basis(pole.clone(), degree, limits.to_funcfield_limits())
            .map_err(map_funcfield_error)
    }

    /// Lexicographically smallest information set of this code (`C_L(D, G)`).
    ///
    /// # Errors
    ///
    /// Returns [`Error::GeometryOverflow`] if matrix construction overflows.
    pub fn default_information_set(&self) -> Result<Vec<usize>, Error> {
        let dense = self.to_dense()?;
        Ok(dense.default_information_set())
    }

    /// Materialize this code as a [`DenseCode`].
    ///
    /// # Errors
    ///
    /// Returns [`Error::GeometryOverflow`] if matrix capacity is exceeded.
    pub fn to_dense(&self) -> Result<DenseCode<F>, Error> {
        DenseCode::from_generator(self.inner.generator.clone()).map_err(map_linear_code_error)
    }

    /// Evaluate an arbitrary `coords` in `L(G)` into `out` (even when `ev_D` is
    /// non-injective), reusing a `funcfield` evaluation workspace with zero
    /// steady-state allocations.
    ///
    /// # Errors
    ///
    /// Returns [`Error::ReserveFailed`] or [`Error::GeometryOverflow`] if `ws`
    /// must grow.
    ///
    /// # Panics
    ///
    /// Panics if `coords` belongs to a different space or `out.len() != self.length()` (`E3`).
    #[track_caller]
    pub fn evaluate_function_into(
        &self,
        coords: &Coordinates<F>,
        ws: &mut FfEvalWorkspace<F>,
        out: &mut [Elem<F>],
    ) -> Result<(), Error> {
        self.inner
            .eval_plan
            .evaluate_into(coords, ws, out)
            .map_err(map_funcfield_error)
    }

    /// Exact orthogonal dual `C_Ω(D, G) = C_L(D, G)^⊥` (differential-free,
    /// sharing the same field, ordered places, and divisor).
    ///
    /// # Errors
    ///
    /// Returns [`Error::ResourceLimit`], [`Error::GeometryOverflow`], or
    /// [`Error::ReserveFailed`].
    pub fn dual(&self, limits: Limits) -> Result<DifferentialCode<F>, Error> {
        DifferentialCode::from_primal_parts(
            &self.inner.field,
            self.inner.places.clone(),
            self.inner.divisor.clone(),
            self.inner.space.clone(),
            self.inner.eval_plan.clone(),
            self.inner.one_point_pole.clone(),
            limits,
        )
    }

    /// Explicit conversion bridge to genus-0 [`crate::rational::RationalCode`]
    /// when `field()` is a `RationalField`, preserving exact multipliers and
    /// invertible message-basis change matrices.
    ///
    /// # Errors
    ///
    /// Returns [`Error::UnsupportedGeometry`] if `field()` is not a
    /// `RationalField`, or resource errors under `limits`.
    pub fn to_rational_code(&self, limits: Limits) -> Result<RationalBridge<F>, Error> {
        RationalBridge::from_evaluation(self, limits)
    }

    /// Puncture at ordered surviving coordinates `keep`: yields `C_L(D', G)`
    /// where `D'` consists of the retained places.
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
        let _ = validate_distinct_indices("EvaluationCode::puncture", keep, n);
        let map = CoordinateMap::new(n, keep.to_vec());
        if keep.is_empty() {
            return Ok((Closure::Zero(ZeroCode::new(0)), map));
        }
        let retained: Vec<RationalPlace<F>> =
            keep.iter().map(|&i| self.inner.places[i].clone()).collect();
        let code = Self::build_with_pole_hint(
            &self.inner.field,
            retained,
            self.inner.divisor.clone(),
            self.inner.one_point_pole.clone(),
            limits,
        )?;
        Ok((closure_for_eval(code), map))
    }

    /// Shorten by imposing zero at `remove` and deleting those coordinates:
    /// yields `C_L(D', G - S)` where `S` is the sum of removed places.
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
        let removed_mask = validate_distinct_indices("EvaluationCode::shorten", remove, n);
        let keep: Vec<usize> = (0..n).filter(|&i| !removed_mask[i]).collect();
        let map = CoordinateMap::new(n, keep.clone());
        if keep.is_empty() {
            return Ok((Closure::Zero(ZeroCode::new(0)), map));
        }
        let s_terms: Vec<(Place<F>, i64)> = remove
            .iter()
            .map(|&i| (self.inner.places[i].as_place().clone(), 1))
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
        Ok((closure_for_eval(code), map))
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
        validate_permutation("EvaluationCode::permute", new_to_old, n);
        let map = CoordinateMap::new(n, new_to_old.to_vec());
        let permuted: Vec<RationalPlace<F>> = new_to_old
            .iter()
            .map(|&i| self.inner.places[i].clone())
            .collect();
        let code = Self::build_with_pole_hint(
            &self.inner.field,
            permuted,
            self.inner.divisor.clone(),
            self.inner.one_point_pole.clone(),
            limits,
        )?;
        Ok((code, map))
    }

    /// Prepare the canonical basis encoder for this code.
    ///
    /// # Errors
    ///
    /// Returns [`Error::GeometryOverflow`] or [`Error::ReserveFailed`].
    pub fn basis_encoder(&self) -> Result<BasisEncoder<'_, Self>, Error> {
        BasisEncoder::for_evaluation(self)
    }

    /// Prepare a canonical basis encoder that uses a fibre-wise additive FFT
    /// (`butterfly-fft`) for eligible binary Hermitian codes.
    ///
    /// Produces bit-for-bit identical codewords to [`Self::basis_encoder`] and
    /// falls back transparently to dense packed-row encoding for non-Hermitian
    /// binary curves or parameters below the FFT crossover.
    ///
    /// # Errors
    ///
    /// Returns [`Error::GeometryOverflow`] or [`Error::ReserveFailed`].
    pub fn basis_encoder_binary(&self) -> Result<BasisEncoder<'_, Self>, Error>
    where
        F: fgf::binary::BinaryField,
    {
        BasisEncoder::for_evaluation_binary(self)
    }

    /// Prepare the multiplicative one-point Apéry encoder for this code.
    ///
    /// # Errors
    ///
    /// Returns [`Error::NotOnePoint`] if not a nonnegative one-point code, or
    /// resource errors under `limits`.
    pub fn apery_encoder(&self, limits: Limits) -> Result<AperyEncoder<'_, F>, Error> {
        AperyEncoder::new(self, limits)
    }

    /// Prepare a multiplicative one-point Apéry encoder that uses a fibre-wise
    /// additive FFT (`butterfly-fft`) for eligible binary Hermitian codes.
    ///
    /// Produces bit-for-bit identical codewords to [`Self::apery_encoder`] and
    /// falls back transparently to dense packed-row encoding for non-Hermitian
    /// binary curves or parameters below the FFT crossover.
    ///
    /// # Errors
    ///
    /// Returns [`Error::NotOnePoint`] if not a nonnegative one-point code, or
    /// resource errors under `limits`.
    pub fn apery_encoder_binary(&self, limits: Limits) -> Result<AperyEncoder<'_, F>, Error>
    where
        F: fgf::binary::BinaryField,
    {
        AperyEncoder::new_binary(self, limits)
    }

    /// Prepare an ordered systematic encoder for `information`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::NotInformationSet`] if the selected coordinates restrict
    /// to a singular generator submatrix, or resource errors.
    ///
    /// # Panics
    ///
    /// Panics if `information.len() != self.dimension()`, or if any coordinate
    /// is out of range or repeated (`E3`).
    #[track_caller]
    pub fn systematic(&self, information: &[usize]) -> Result<SystematicEncoder<'_, Self>, Error> {
        SystematicEncoder::for_evaluation(self, information)
    }

    /// Prepare a rank-verified erasure recovery plan for fixed `erased` coordinates.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InsufficientRank`] if the surviving generator columns
    /// have rank strictly below `self.dimension()`, or resource errors.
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
        RecoveryPlan::for_evaluation(self, erased, check_surplus)
    }

    pub(crate) fn generator_matrix(&self) -> &Matrix<F> {
        &self.inner.generator
    }
}

fn closure_for_eval<F: FieldBuffer>(code: EvaluationCode<F>) -> Closure<EvaluationCode<F>> {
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

impl<F: FieldBuffer> Membership for EvaluationCode<F> {
    type Workspace = EvaluationWorkspace<F>;
    type Error = Error;

    fn membership_workspace(&self) -> Result<Self::Workspace, Self::Error> {
        EvaluationWorkspace::new(self.length(), self.check_count())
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
            "EvaluationCode::contains: word length {} does not match code length {}",
            word.len(),
            self.length()
        );
        workspace.check("EvaluationCode::contains", self);
        Ok(check_membership_packed(
            &self.inner.packed_checks,
            word,
            &mut workspace.packed_word,
        ))
    }
}

impl<F: FieldBuffer> Syndrome for EvaluationCode<F> {
    type Workspace = EvaluationWorkspace<F>;
    type Error = Error;

    fn check_count(&self) -> usize {
        self.inner.packed_checks.len()
    }

    fn syndrome_workspace(&self) -> Result<Self::Workspace, Self::Error> {
        EvaluationWorkspace::new(self.length(), self.check_count())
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
            "EvaluationCode::syndrome_into: word length {} does not match code length {}",
            word.len(),
            self.length()
        );
        assert_eq!(
            out.len(),
            self.check_count(),
            "EvaluationCode::syndrome_into: output length {} does not match check count {}",
            out.len(),
            self.check_count()
        );
        workspace.check("EvaluationCode::syndrome_into", self);
        compute_syndromes_packed_into(
            &self.inner.packed_checks,
            word,
            &mut workspace.packed_word,
            out,
        );
        Ok(())
    }
}

impl<F: FieldBuffer> ErasureDecoder for EvaluationCode<F> {
    type Code = Self;
    type Workspace = EvaluationWorkspace<F>;
    type Error = Error;
    type Report = RecoveryReport;

    fn code(&self) -> &Self::Code {
        self
    }

    fn erasure_workspace(&self) -> Result<Self::Workspace, Self::Error> {
        EvaluationWorkspace::new(self.length(), self.check_count())
    }

    /// Unprepared erasure recovery (allocates a per-call [`RecoveryPlan`] and
    /// checks surplus surviving symbols). For zero-allocation steady-state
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
            "EvaluationCode::recover_into: input length {} does not match code length {}",
            received.len(),
            self.length()
        );
        assert_eq!(
            out.len(),
            self.length(),
            "EvaluationCode::recover_into: output length {} does not match code length {}",
            out.len(),
            self.length()
        );
        workspace.check("EvaluationCode::recover_into", self);
        let plan = self.recovery_plan(erased, true)?;
        let mut plan_ws = plan.workspace()?;
        plan.recover_into(received, out, &mut plan_ws)
    }
}
