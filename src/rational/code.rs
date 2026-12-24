//! [`RationalCode`] implementation wrapping `grs-codec` with `k == 0` endpoint support.

use alloc::vec;
use alloc::vec::Vec;
use core::fmt;

use fgf::{Elem, Field, FieldBuffer, FieldElem};
use grs_codec::code::{GrsCode, ProjectivePoint};
use linear_code::code::{Closure, Code, Dimension, FullCode, Membership, ZeroCode};
use linear_code::decode::{ErasureDecoder, UniqueDecoder};
use linear_code::operations::CoordinateMap;

use crate::decode::DecodeReport;
use crate::encode::{BasisEncoder, SystematicEncoder};
use crate::error::{Error, map_grs_error};
use crate::geometry::{validate_distinct_indices, validate_permutation};
use crate::recover::{RecoveryPlan, RecoveryReport};

/// Ordered genus-0 projective-line AG code adapting [`GrsCode`].
///
/// Retains ordered projective support points and nonzero column multipliers
/// for every dimension `0 <= k <= n` (with `n >= 1`), handling the `k == 0`
/// zero-code endpoint without triggering `GrsCode::new`'s `dimension >= 1`
/// assertion.
///
/// `RationalCode` implements [`Code`], [`Dimension`], [`Membership`],
/// [`ErasureDecoder`], and [`UniqueDecoder`], and intentionally omits
/// `linear_code::code::Syndrome` uniformly across all feature sets (callers
/// needing genus-0 syndromes can convert via `RationalCode::to_dense` under feature
/// `matrix`).
#[derive(Clone)]
pub struct RationalCode<F: Field> {
    points: Vec<ProjectivePoint<F>>,
    multipliers: Vec<Elem<F>>,
    dimension: usize,
    grs: Option<GrsCode<F>>,
}

impl<F: Field> fmt::Debug for RationalCode<F> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RationalCode")
            .field("length", &self.points.len())
            .field("dimension", &self.dimension)
            .field("has_infinity", &self.infinity().is_some())
            .finish_non_exhaustive()
    }
}

impl<F: Field> Code for RationalCode<F> {
    type Field = F;

    #[inline]
    fn length(&self) -> usize {
        self.points.len()
    }
}

impl<F: Field> Dimension for RationalCode<F> {
    #[inline]
    fn dimension(&self) -> usize {
        self.dimension
    }
}

impl<F: Field> RationalCode<F> {
    /// Wrap an existing validated [`GrsCode`].
    #[must_use]
    pub fn from_grs(grs: GrsCode<F>) -> Self {
        let points = grs.points().to_vec();
        let multipliers = grs.multipliers().to_vec();
        let dimension = grs.dimension();
        Self {
            points,
            multipliers,
            dimension,
            grs: Some(grs),
        }
    }

    /// Construct a genus-0 projective-line code from ordered projective points,
    /// nonzero column multipliers, and dimension `0 <= dimension <= points.len()`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::EmptySupport`] if `points` is empty,
    /// [`Error::DuplicatePlace`] if two points coincide, or
    /// [`Error::ZeroMultiplier`] if any multiplier is zero.
    ///
    /// # Panics
    ///
    /// Panics if `multipliers.len() != points.len()`, `dimension > points.len()`,
    /// or the number of finite points exceeds `F::ORDER` (`E3`).
    #[track_caller]
    pub fn new(
        points: Vec<ProjectivePoint<F>>,
        multipliers: Vec<Elem<F>>,
        dimension: usize,
    ) -> Result<Self, Error> {
        let n = points.len();
        assert_eq!(
            multipliers.len(),
            n,
            "RationalCode::new: multiplier count {} does not match point count {n}",
            multipliers.len()
        );
        assert!(
            dimension <= n,
            "RationalCode::new: dimension {dimension} exceeds length {n}"
        );
        if n == 0 {
            return Err(Error::EmptySupport);
        }
        let has_infinity = points.contains(&ProjectivePoint::Infinity);
        let finite_bound = n - usize::from(has_infinity);
        assert!(
            (finite_bound as u128) <= F::ORDER,
            "RationalCode::new: finite point count {finite_bound} exceeds field order {}",
            F::ORDER
        );
        if dimension == 0 {
            // Validate duplicate points and nonzero multipliers through GrsCode::new
            // at dimension 1 (never duplicating GrsCode's validation logic).
            let _ = GrsCode::new(points.clone(), multipliers.clone(), 1).map_err(map_grs_error)?;
            return Ok(Self {
                points,
                multipliers,
                dimension: 0,
                grs: None,
            });
        }
        let grs = GrsCode::new(points, multipliers, dimension).map_err(map_grs_error)?;
        Ok(Self::from_grs(grs))
    }

    /// Ordinary Reed–Solomon code with unit multipliers at `points`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::EmptySupport`] or [`Error::DuplicatePlace`].
    ///
    /// # Panics
    ///
    /// Panics if `dimension > points.len()` or finite points exceed `F::ORDER` (`E3`).
    #[track_caller]
    pub fn ordinary(points: Vec<ProjectivePoint<F>>, dimension: usize) -> Result<Self, Error> {
        let multipliers = vec![Elem::<F>::ONE; points.len()];
        Self::new(points, multipliers, dimension)
    }

    /// Prefix of canonical field-element indices `0..`, optionally appending
    /// `ProjectivePoint::Infinity` as the last coordinate.
    ///
    /// # Errors
    ///
    /// Returns [`Error::EmptySupport`] if `length == 0`.
    ///
    /// # Panics
    ///
    /// Panics if `dimension > length` or finite points exceed `F::ORDER` (`E3`).
    #[track_caller]
    pub fn indexed(length: usize, dimension: usize, extended: bool) -> Result<Self, Error> {
        assert!(
            dimension <= length,
            "RationalCode::indexed: dimension {dimension} exceeds length {length}"
        );
        if length == 0 {
            return Err(Error::EmptySupport);
        }
        let finite = length - usize::from(extended);
        assert!(
            (finite as u128) <= F::ORDER,
            "RationalCode::indexed: finite point count {finite} exceeds field order {}",
            F::ORDER
        );
        if dimension == 0 {
            let mut points = Vec::with_capacity(length);
            for i in 0..finite {
                points.push(ProjectivePoint::Finite(
                    Elem::<F>::from_index(i as u128).expect("validated finite index"),
                ));
            }
            if extended {
                points.push(ProjectivePoint::Infinity);
            }
            return Self::ordinary(points, 0);
        }
        Ok(Self::from_grs(GrsCode::indexed(
            length, dimension, extended,
        )))
    }

    /// Extended indexed Reed–Solomon code (`indexed(length, dimension, true)`).
    ///
    /// # Errors
    ///
    /// Returns [`Error::EmptySupport`] if `length == 0`.
    ///
    /// # Panics
    ///
    /// Panics if `dimension > length` or `length - 1 > F::ORDER` (`E3`).
    #[track_caller]
    pub fn extended(length: usize, dimension: usize) -> Result<Self, Error> {
        Self::indexed(length, dimension, true)
    }

    /// Full cyclic Reed–Solomon code in ascending polynomial-coordinate order
    /// with roots `root^(first_root + j)`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::EmptySupport`] if `length == 0`, or [`Error::RootOrder`]
    /// if `root` does not have exact multiplicative order `length`.
    ///
    /// # Panics
    ///
    /// Panics if `dimension > length` or `length >= F::ORDER` (`E3`).
    #[track_caller]
    pub fn cyclic(
        length: usize,
        dimension: usize,
        root: Elem<F>,
        first_root: u128,
    ) -> Result<Self, Error> {
        assert!(
            dimension <= length,
            "RationalCode::cyclic: dimension {dimension} exceeds length {length}"
        );
        if length == 0 {
            return Err(Error::EmptySupport);
        }
        assert!(
            (length as u128) < F::ORDER,
            "RationalCode::cyclic: length {length} must be strictly less than field order {}",
            F::ORDER
        );
        if dimension == 0 {
            let grs1 = GrsCode::cyclic(length, 1, root, first_root).map_err(map_grs_error)?;
            return Self::new(grs1.points().to_vec(), grs1.multipliers().to_vec(), 0);
        }
        let grs = GrsCode::cyclic(length, dimension, root, first_root).map_err(map_grs_error)?;
        Ok(Self::from_grs(grs))
    }

    /// Ordered projective support points.
    #[must_use]
    pub fn points(&self) -> &[ProjectivePoint<F>] {
        &self.points
    }

    /// Nonzero column multipliers in code-coordinate order.
    #[must_use]
    pub fn multipliers(&self) -> &[Elem<F>] {
        &self.multipliers
    }

    /// Index of [`ProjectivePoint::Infinity`], if present in the support.
    #[must_use]
    pub fn infinity(&self) -> Option<usize> {
        self.points
            .iter()
            .position(|p| matches!(p, ProjectivePoint::Infinity))
    }

    /// Borrow the underlying [`GrsCode`] when `dimension() >= 1`, or `None` for
    /// the zero-code endpoint (`dimension() == 0`).
    ///
    /// Callers needing genus-0 independent-column shard batching should obtain
    /// `&GrsCode<F>` here and compose `grs_codec::batch`.
    #[must_use]
    pub const fn as_grs(&self) -> Option<&GrsCode<F>> {
        self.grs.as_ref()
    }

    /// Exact MDS minimum distance (`n - k + 1` for `1 <= k <= n`; `n` at `k == 0`).
    #[must_use]
    pub fn designed_distance(&self) -> usize {
        let n = self.points.len();
        if self.dimension == 0 {
            n
        } else {
            n - self.dimension + 1
        }
    }

    /// Lexicographically smallest information set of this code (`0..dimension()`).
    #[must_use]
    pub fn default_information_set(&self) -> Vec<usize> {
        (0..self.dimension).collect()
    }

    /// Exact orthogonal dual `C^⊥`, preserving projective points and exact
    /// residue-normalized dual multipliers (including `-1 / v_∞` at infinity).
    ///
    /// Calling `dual().dual()` recovers the exact original points, multipliers,
    /// and dimension for every `0 <= k <= n`.
    #[must_use]
    #[allow(clippy::missing_panics_doc)]
    pub fn dual(&self) -> Self {
        let n = self.points.len();
        if n == 1 {
            let dual_scale = match self.points[0] {
                ProjectivePoint::Infinity => (-self.multipliers[0]).inv(),
                ProjectivePoint::Finite(_) => self.multipliers[0].inv(),
            };
            let dual_dim = 1 - self.dimension;
            return Self::new(self.points.clone(), vec![dual_scale], dual_dim)
                .expect("single-point dual preserves valid projective support");
        }
        // `GrsCode::dual()` computes dual multipliers purely from `(points, scales)`.
        // Using a witness at dimension 1 (when k == 0 or k == n) delegates the exact
        // odd-characteristic residue formula to `grs-codec` without duplicating it.
        let dual_scales = if let Some(grs) = self.grs.as_ref().filter(|g| g.dimension() < n) {
            match grs.dual() {
                Closure::Family(dual_grs) => return Self::from_grs(dual_grs),
                _ => unreachable!("1 <= k < n yields a Closure::Family GRS dual"),
            }
        } else {
            let witness = GrsCode::new(self.points.clone(), self.multipliers.clone(), 1)
                .expect("validated points and nonzero multipliers");
            match witness.dual() {
                Closure::Family(dual_grs) => dual_grs.multipliers().to_vec(),
                _ => unreachable!("n >= 2 and k = 1 yields a Closure::Family GRS dual"),
            }
        };
        let dual_dim = n - self.dimension;
        Self::new(self.points.clone(), dual_scales, dual_dim)
            .expect("dual multipliers are nonzero on validated support")
    }

    /// Puncture at the ordered surviving coordinates `keep`.
    ///
    /// # Panics
    ///
    /// Panics if any index in `keep` is out of range or repeated (`E3`).
    #[track_caller]
    #[must_use]
    pub fn puncture(&self, keep: &[usize]) -> (Closure<Self>, CoordinateMap) {
        let n = self.points.len();
        let _ = validate_distinct_indices("RationalCode::puncture", keep, n);
        let map = CoordinateMap::new(n, keep.to_vec());
        if keep.is_empty() {
            return (Closure::Zero(ZeroCode::new(0)), map);
        }
        let points: Vec<_> = keep.iter().map(|&i| self.points[i]).collect();
        let scales: Vec<_> = keep.iter().map(|&i| self.multipliers[i]).collect();
        let new_dim = self.dimension.min(keep.len());
        let code = Self::new(points, scales, new_dim).expect("subset of distinct points");
        if new_dim == 0 {
            (Closure::Zero(ZeroCode::new(keep.len())), map)
        } else if new_dim == keep.len() {
            (Closure::Full(FullCode::new(keep.len())), map)
        } else {
            (Closure::Family(code), map)
        }
    }

    /// Shorten by imposing zero at `remove` and deleting those coordinates.
    ///
    /// # Panics
    ///
    /// Panics if any index in `remove` is out of range or repeated (`E3`).
    #[track_caller]
    #[must_use]
    pub fn shorten(&self, remove: &[usize]) -> (Closure<Self>, CoordinateMap) {
        let n = self.points.len();
        let removed_mask = validate_distinct_indices("RationalCode::shorten", remove, n);
        let keep: Vec<usize> = (0..n).filter(|&i| !removed_mask[i]).collect();
        let map = CoordinateMap::new(n, keep.clone());
        if keep.is_empty() {
            return (Closure::Zero(ZeroCode::new(0)), map);
        }
        if let Some(grs) = &self.grs {
            let (closure, grs_map) = grs.shorten(remove);
            let mapped = match closure {
                Closure::Zero(z) => Closure::Zero(z),
                Closure::Full(f) => Closure::Full(f),
                Closure::Family(g) => Closure::Family(Self::from_grs(g)),
            };
            return (mapped, grs_map);
        }
        // Zero code shortened stays the zero code on the retained coordinates.
        (Closure::Zero(ZeroCode::new(keep.len())), map)
    }

    /// Reorder coordinates according to `new_to_old`.
    ///
    /// # Panics
    ///
    /// Panics if `new_to_old` is not a permutation of `0..self.length()` (`E3`).
    #[track_caller]
    #[must_use]
    pub fn permute(&self, new_to_old: &[usize]) -> (Self, CoordinateMap) {
        let n = self.points.len();
        validate_permutation("RationalCode::permute", new_to_old, n);
        let map = CoordinateMap::new(n, new_to_old.to_vec());
        let points: Vec<_> = new_to_old.iter().map(|&i| self.points[i]).collect();
        let scales: Vec<_> = new_to_old.iter().map(|&i| self.multipliers[i]).collect();
        let code =
            Self::new(points, scales, self.dimension).expect("permutation of validated support");
        (code, map)
    }
}

impl<F: FieldBuffer> RationalCode<F> {
    /// Prepare the canonical polynomial-coefficient encoder for this code.
    #[must_use]
    pub fn basis_encoder(&self) -> BasisEncoder<'_, Self> {
        BasisEncoder::for_rational(self)
    }

    /// Prepare a systematic encoder for the ordered `information` coordinates.
    ///
    /// # Errors
    ///
    /// Returns [`Error::ReserveFailed`] if internal scratch allocation fails.
    ///
    /// # Panics
    ///
    /// Panics if `information.len() != self.dimension()`, or if any coordinate
    /// is out of range or repeated (`E3`).
    #[track_caller]
    pub fn systematic(&self, information: &[usize]) -> Result<SystematicEncoder<'_, Self>, Error> {
        SystematicEncoder::for_rational(self, information)
    }

    /// Prepare an erasure recovery plan for a fixed `erased` coordinate set.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InsufficientRank`] if fewer than `dimension()`
    /// coordinates survive, or [`Error::ReserveFailed`] on allocation failure.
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
        RecoveryPlan::for_rational(self, erased, check_surplus)
    }

    /// Materialize this genus-0 code as a [`linear_code::matrix::DenseCode`].
    ///
    /// # Errors
    ///
    /// Returns [`Error::GeometryOverflow`] or [`Error::ReserveFailed`] if the
    /// dense matrix cannot be allocated.
    #[cfg(feature = "matrix")]
    #[cfg_attr(docsrs, doc(cfg(feature = "matrix")))]
    pub fn to_dense(&self) -> Result<linear_code::matrix::DenseCode<F>, Error> {
        if let Some(grs) = &self.grs {
            grs.to_dense().map_err(map_grs_error)
        } else {
            let zero = gfm::dense::Matrix::zeros(0, self.points.len()).map_err(|_| {
                Error::GeometryOverflow {
                    resource: "dense zero generator",
                }
            })?;
            linear_code::matrix::DenseCode::from_generator(zero)
                .map_err(crate::error::map_linear_code_error)
        }
    }
}

/// Reusable workspace for [`RationalCode`] membership, erasure recovery, and
/// bounded-distance unique decoding.
#[derive(Debug)]
pub struct RationalWorkspace<F: FieldBuffer> {
    pub(crate) length: usize,
    pub(crate) dimension: usize,
    pub(crate) grs: Option<grs_codec::encode::Workspace<F>>,
    pub(crate) erased_mask: Vec<bool>,
}

impl<F: FieldBuffer> RationalWorkspace<F> {
    pub(crate) fn new(code: &RationalCode<F>) -> Result<Self, Error> {
        let grs = match &code.grs {
            Some(g) => Some(grs_codec::encode::Workspace::new(g).map_err(map_grs_error)?),
            None => None,
        };
        let erased_mask =
            crate::geometry::try_vec_elem(false, code.length(), "rational erasure mask")?;
        Ok(Self {
            length: code.length(),
            dimension: code.dimension(),
            grs,
            erased_mask,
        })
    }

    #[track_caller]
    pub(crate) fn check(&self, op: &'static str, code: &RationalCode<F>) {
        assert!(
            self.length == code.length() && self.dimension == code.dimension(),
            "{op}: workspace geometry ({}, {}) does not match code geometry ({}, {})",
            self.length,
            self.dimension,
            code.length(),
            code.dimension()
        );
    }
}

impl<F: FieldBuffer> Membership for RationalCode<F> {
    type Workspace = RationalWorkspace<F>;
    type Error = Error;

    fn membership_workspace(&self) -> Result<Self::Workspace, Self::Error> {
        RationalWorkspace::new(self)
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
            "RationalCode::contains: word length {} does not match code length {}",
            word.len(),
            self.length()
        );
        workspace.check("RationalCode::contains", self);
        if let (Some(grs), Some(grs_ws)) = (&self.grs, &mut workspace.grs) {
            grs.contains(word, grs_ws).map_err(map_grs_error)
        } else {
            Ok(word.iter().all(|x| x.is_zero()))
        }
    }
}

impl<F: FieldBuffer> ErasureDecoder for RationalCode<F> {
    type Code = Self;
    type Workspace = RationalWorkspace<F>;
    type Error = Error;
    type Report = RecoveryReport;

    fn code(&self) -> &Self::Code {
        self
    }

    fn erasure_workspace(&self) -> Result<Self::Workspace, Self::Error> {
        RationalWorkspace::new(self)
    }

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
            "RationalCode::recover_into: input length {} does not match code length {}",
            received.len(),
            self.length()
        );
        assert_eq!(
            out.len(),
            self.length(),
            "RationalCode::recover_into: output length {} does not match code length {}",
            out.len(),
            self.length()
        );
        workspace.check("RationalCode::recover_into", self);
        if let (Some(grs), Some(grs_ws)) = (&self.grs, &mut workspace.grs) {
            let report = grs
                .recover_into(received, erased, out, grs_ws)
                .map_err(map_grs_error)?;
            Ok(RecoveryReport::new(report.filled))
        } else {
            crate::geometry::mark_distinct_indices(
                "RationalCode::recover_into",
                erased,
                self.length(),
                &mut workspace.erased_mask,
            );
            for (idx, &sym) in received.iter().enumerate() {
                if !workspace.erased_mask[idx] && !sym.is_zero() {
                    return Err(Error::NotCodeword);
                }
            }
            out.fill(Elem::<F>::ZERO);
            Ok(RecoveryReport::new(erased.len()))
        }
    }
}

impl<F: FieldBuffer> UniqueDecoder for RationalCode<F> {
    type Code = Self;
    type Workspace = RationalWorkspace<F>;
    type Error = Error;
    type Report = DecodeReport;

    fn code(&self) -> &Self::Code {
        self
    }

    fn decode_workspace(&self) -> Result<Self::Workspace, Self::Error> {
        RationalWorkspace::new(self)
    }

    #[track_caller]
    fn decode_into(
        &self,
        received: &[Elem<F>],
        erased: &[usize],
        out: &mut [Elem<F>],
        workspace: &mut Self::Workspace,
    ) -> Result<Self::Report, Self::Error> {
        assert_eq!(
            received.len(),
            self.length(),
            "RationalCode::decode_into: input length {} does not match code length {}",
            received.len(),
            self.length()
        );
        assert_eq!(
            out.len(),
            self.length(),
            "RationalCode::decode_into: output length {} does not match code length {}",
            out.len(),
            self.length()
        );
        workspace.check("RationalCode::decode_into", self);
        if let (Some(grs), Some(grs_ws)) = (&self.grs, &mut workspace.grs) {
            let report = grs
                .decode_into(received, erased, out, grs_ws)
                .map_err(map_grs_error)?;
            Ok(DecodeReport::new(report.errors, report.erasures))
        } else {
            crate::geometry::mark_distinct_indices(
                "RationalCode::decode_into",
                erased,
                self.length(),
                &mut workspace.erased_mask,
            );
            let errors = received
                .iter()
                .enumerate()
                .filter(|&(i, x)| !workspace.erased_mask[i] && !x.is_zero())
                .count();
            let radius = (self.length() - erased.len()) / 2;
            if errors > radius {
                return Err(Error::DecodingFailed);
            }
            out.fill(Elem::<F>::ZERO);
            Ok(DecodeReport::new(errors, erased.len()))
        }
    }
}
