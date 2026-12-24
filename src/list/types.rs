//! Shared list-decoding types: [`Selection`], [`CandidateOrder`], [`ExactScore`],
//! [`CandidateMetrics`], [`Candidate`], [`CandidateList`], [`ListReport`],
//! [`KvConfig`], [`GsDecoder`], [`KvDecoder`], and workspaces.

#[cfg(feature = "curve")]
use alloc::boxed::Box;
use alloc::vec::Vec;
use core::cmp::Ordering;
use core::fmt;
use core::marker::PhantomData;

use fgf::{Elem, FieldBuffer, FieldElem};
use linear_code::code::{Code, Dimension};

use crate::error::Error;
use crate::geometry::{checked_mul, try_reserve_vec, try_vec_elem};

/// Candidate acceptance filter after bivariate root extraction.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum Selection {
    /// Emit only verified codewords whose active Hamming distance is within the
    /// active guaranteed radius.
    #[default]
    WithinRadius,
    /// Emit every verified `Y`-root of the interpolant(s) (for two-branch
    /// full-projective genus-0 GS, the deduplicated union of verified roots
    /// from the executed branch interpolants).
    AllRoots,
}

impl Selection {
    pub(crate) const fn to_gs(self) -> gs_engine::gs::Selection {
        match self {
            Self::WithinRadius => gs_engine::gs::Selection::WithinRadius,
            Self::AllRoots => gs_engine::gs::Selection::AllRoots,
        }
    }
}

/// Deterministic ordering applied to emitted candidates in [`CandidateList`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum CandidateOrder {
    /// Canonical ascending order by message coordinates (`Elem::to_index()`).
    #[default]
    Canonical,
    /// Best-scoring candidate first (smallest Hamming distance for hard GS;
    /// highest exact log-likelihood, then multiplicity score, then smallest
    /// Hamming distance for soft KV), breaking ties canonically.
    BestFirst,
}

impl CandidateOrder {
    pub(crate) const fn to_gs_hard(self) -> gs_engine::gs::CandidateOrder {
        match self {
            Self::Canonical => gs_engine::gs::CandidateOrder::Canonical,
            Self::BestFirst => gs_engine::gs::CandidateOrder::Distance,
        }
    }
}

/// Exact 384-bit nonpositive log-likelihood score supporting total comparison
/// without floating-point rounding collapse.
///
/// Greater values represent higher log-likelihood (better candidates).
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Ord, PartialOrd)]
pub struct ExactScore(gs_engine::list::ExactScore);

impl ExactScore {
    #[inline]
    pub(crate) const fn from_gs(score: gs_engine::list::ExactScore) -> Self {
        Self(score)
    }

    /// Approximate signed nonpositive log-likelihood value for inspection.
    #[inline]
    #[must_use]
    pub fn as_f64(&self) -> f64 {
        self.0.as_f64()
    }
}

/// Verification and scoring metrics attached to a decoded [`Candidate`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum CandidateMetrics {
    /// Hard-decision Guruswami–Sudan metric.
    Hard {
        /// Hamming distance from the received word over non-erased active coordinates.
        distance: usize,
    },
    /// Soft-decision Kötter–Vardy metric.
    Soft {
        /// Hamming distance against argmax hard decisions on informative coordinates.
        distance: usize,
        /// Exact weighted multiplicity score `S_M(c)` on the active multiplicity matrix.
        multiplicity_score: usize,
        /// Exact coordinate log-likelihood sum.
        likelihood: ExactScore,
        /// Whether `multiplicity_score > weighted_degree` certifies list membership.
        certified: bool,
    },
}

impl CandidateMetrics {
    pub(crate) fn from_gs(metrics: gs_engine::list::Metrics) -> Self {
        match metrics {
            gs_engine::list::Metrics::Hard { distance } => Self::Hard { distance },
            gs_engine::list::Metrics::Soft {
                distance,
                multiplicity_score,
                likelihood,
                certified,
            } => Self::Soft {
                distance,
                multiplicity_score,
                likelihood: ExactScore::from_gs(likelihood),
                certified,
            },
            _ => unreachable!("handled all gs_engine::list::Metrics variants"),
        }
    }

    pub(crate) fn cmp_best_first(&self, other: &Self) -> Ordering {
        match (self, other) {
            (Self::Hard { distance: a }, Self::Hard { distance: b }) => a.cmp(b),
            (
                Self::Soft {
                    distance: da,
                    multiplicity_score: sa,
                    likelihood: la,
                    ..
                },
                Self::Soft {
                    distance: db,
                    multiplicity_score: sb,
                    likelihood: lb,
                    ..
                },
            ) => lb.cmp(la).then_with(|| sb.cmp(sa)).then_with(|| da.cmp(db)),
            (Self::Hard { .. }, Self::Soft { .. }) => Ordering::Less,
            (Self::Soft { .. }, Self::Hard { .. }) => Ordering::Greater,
        }
    }
}

/// One borrowed decoded list candidate: canonical message coordinates, full
/// codeword in code-coordinate order, and verification metrics.
#[derive(Clone, Copy, Debug)]
pub struct Candidate<'a, F: FieldBuffer> {
    coordinates: &'a [Elem<F>],
    codeword: &'a [Elem<F>],
    metrics: CandidateMetrics,
}

impl<'a, F: FieldBuffer> Candidate<'a, F> {
    /// Canonical message coordinates in the code's canonical message basis.
    #[inline]
    #[must_use]
    pub const fn coordinates(&self) -> &'a [Elem<F>] {
        self.coordinates
    }

    /// Full decoded codeword in code-coordinate order.
    #[inline]
    #[must_use]
    pub const fn codeword(&self) -> &'a [Elem<F>] {
        self.codeword
    }

    /// Verification and scoring metrics recorded for this candidate.
    #[inline]
    #[must_use]
    pub const fn metrics(&self) -> CandidateMetrics {
        self.metrics
    }
}

/// Caller-owned reusable container of verified list-decoding candidates.
///
/// Failed decode calls leave an existing [`CandidateList`] completely unchanged.
#[derive(Clone, Debug)]
pub struct CandidateList<F: FieldBuffer> {
    dimension: usize,
    code_length: usize,
    coords_buf: Vec<Elem<F>>,
    codewords_buf: Vec<Elem<F>>,
    metrics: Vec<CandidateMetrics>,
    order: Vec<usize>,
    len: usize,
    slot_capacity: usize,
}

impl<F: FieldBuffer> CandidateList<F> {
    /// Preallocate capacity for up to `candidates` decoded codewords of
    /// dimension `dimension` and length `code_length`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::GeometryOverflow`] or [`Error::ReserveFailed`].
    pub fn with_capacity(
        candidates: usize,
        dimension: usize,
        code_length: usize,
    ) -> Result<Self, Error> {
        let coord_elems = checked_mul(candidates, dimension, "candidate list coordinates")?;
        let cw_elems = checked_mul(candidates, code_length, "candidate list codewords")?;
        let coords_buf = try_vec_elem(Elem::<F>::ZERO, coord_elems, "candidate list coordinates")?;
        let codewords_buf = try_vec_elem(Elem::<F>::ZERO, cw_elems, "candidate list codewords")?;
        let metrics = try_reserve_vec(candidates, "candidate list metrics")?;
        let order = try_reserve_vec(candidates, "candidate list order")?;
        Ok(Self {
            dimension,
            code_length,
            coords_buf,
            codewords_buf,
            metrics,
            order,
            len: 0,
            slot_capacity: candidates,
        })
    }

    /// Code dimension `k` each candidate slot stores.
    #[inline]
    #[must_use]
    pub const fn dimension(&self) -> usize {
        self.dimension
    }

    /// Code length `n` each candidate slot stores.
    #[inline]
    #[must_use]
    pub const fn code_length(&self) -> usize {
        self.code_length
    }

    /// Maximum preallocated candidate count before growth is needed.
    #[inline]
    #[must_use]
    pub const fn capacity(&self) -> usize {
        self.slot_capacity
    }

    /// Number of verified candidates currently stored.
    #[inline]
    #[must_use]
    pub const fn len(&self) -> usize {
        self.len
    }

    /// Whether zero candidates are stored.
    #[inline]
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Remove all stored candidates without releasing backing buffers.
    #[inline]
    pub fn clear(&mut self) {
        self.len = 0;
        self.metrics.clear();
        self.order.clear();
    }

    /// Borrow candidate at position `index`, or `None` if out of bounds.
    #[must_use]
    pub fn get(&self, index: usize) -> Option<Candidate<'_, F>> {
        let &slot = self.order.get(index)?;
        let c_start = slot * self.dimension;
        let w_start = slot * self.code_length;
        Some(Candidate {
            coordinates: &self.coords_buf[c_start..c_start + self.dimension],
            codeword: &self.codewords_buf[w_start..w_start + self.code_length],
            metrics: self.metrics[slot],
        })
    }

    /// Iterate over stored candidates in deterministic output order.
    pub fn iter(&self) -> impl ExactSizeIterator<Item = Candidate<'_, F>> + '_ {
        self.order.iter().map(|&slot| {
            let c_start = slot * self.dimension;
            let w_start = slot * self.code_length;
            Candidate {
                coordinates: &self.coords_buf[c_start..c_start + self.dimension],
                codeword: &self.codewords_buf[w_start..w_start + self.code_length],
                metrics: self.metrics[slot],
            }
        })
    }

    #[track_caller]
    pub(crate) fn assert_geometry(&self, op: &'static str, dimension: usize, code_length: usize) {
        assert!(
            self.dimension == dimension && self.code_length == code_length,
            "{op}: CandidateList geometry ({}, {}) does not match code geometry ({dimension}, {code_length})",
            self.dimension,
            self.code_length
        );
    }

    pub(crate) fn ensure_slots(&mut self, required: usize) -> Result<(), Error> {
        if required <= self.slot_capacity {
            return Ok(());
        }
        let coord_elems = checked_mul(required, self.dimension, "candidate list coordinates")?;
        let cw_elems = checked_mul(required, self.code_length, "candidate list codewords")?;
        if self.coords_buf.capacity() < coord_elems {
            let extra = coord_elems - self.coords_buf.len();
            let bytes = checked_mul(
                coord_elems,
                core::mem::size_of::<Elem<F>>(),
                "candidate list coordinates",
            )?;
            self.coords_buf
                .try_reserve(extra)
                .map_err(|_| Error::ReserveFailed { bytes })?;
        }
        self.coords_buf.resize(coord_elems, Elem::<F>::ZERO);

        if self.codewords_buf.capacity() < cw_elems {
            let extra = cw_elems - self.codewords_buf.len();
            let bytes = checked_mul(
                cw_elems,
                core::mem::size_of::<Elem<F>>(),
                "candidate list codewords",
            )?;
            self.codewords_buf
                .try_reserve(extra)
                .map_err(|_| Error::ReserveFailed { bytes })?;
        }
        self.codewords_buf.resize(cw_elems, Elem::<F>::ZERO);

        if self.metrics.capacity() < required {
            let bytes = checked_mul(
                required,
                core::mem::size_of::<CandidateMetrics>(),
                "candidate list metrics",
            )?;
            self.metrics
                .try_reserve(required - self.metrics.len())
                .map_err(|_| Error::ReserveFailed { bytes })?;
        }
        if self.order.capacity() < required {
            let bytes = checked_mul(
                required,
                core::mem::size_of::<usize>(),
                "candidate list order",
            )?;
            self.order
                .try_reserve(required - self.order.len())
                .map_err(|_| Error::ReserveFailed { bytes })?;
        }
        self.slot_capacity = required;
        Ok(())
    }

    pub(crate) fn push_unchecked(
        &mut self,
        coords: &[Elem<F>],
        codeword: &[Elem<F>],
        metric: CandidateMetrics,
    ) -> Result<(), Error> {
        debug_assert_eq!(coords.len(), self.dimension);
        debug_assert_eq!(codeword.len(), self.code_length);
        let slot = self.len;
        self.ensure_slots(slot + 1)?;
        let c_start = slot * self.dimension;
        self.coords_buf[c_start..c_start + self.dimension].copy_from_slice(coords);
        let w_start = slot * self.code_length;
        self.codewords_buf[w_start..w_start + self.code_length].copy_from_slice(codeword);
        self.metrics.push(metric);
        self.order.push(slot);
        self.len += 1;
        Ok(())
    }

    /// Deduplicate by codeword and sort deterministically according to `sort_order`.
    pub(crate) fn finalize(&mut self, sort_order: CandidateOrder) {
        if self.len <= 1 {
            return;
        }
        let dim = self.dimension;
        let n = self.code_length;
        // First sort canonically by codeword (or coordinates) to deduplicate cleanly.
        self.order.sort_unstable_by(|&a, &b| {
            let wa = &self.codewords_buf[a * n..(a + 1) * n];
            let wb = &self.codewords_buf[b * n..(b + 1) * n];
            cmp_elem_slice(wa, wb).then_with(|| {
                let ca = &self.coords_buf[a * dim..(a + 1) * dim];
                let cb = &self.coords_buf[b * dim..(b + 1) * dim];
                cmp_elem_slice(ca, cb)
            })
        });
        let mut write = 0usize;
        for read in 0..self.order.len() {
            let cur = self.order[read];
            if write > 0 {
                let prev = self.order[write - 1];
                let w_prev = &self.codewords_buf[prev * n..(prev + 1) * n];
                let w_cur = &self.codewords_buf[cur * n..(cur + 1) * n];
                if w_prev == w_cur {
                    // Keep the stronger metric if identical codeword appeared in both branches.
                    if self.metrics[cur].cmp_best_first(&self.metrics[prev]) == Ordering::Less {
                        self.order[write - 1] = cur;
                    }
                    continue;
                }
            }
            self.order[write] = cur;
            write += 1;
        }
        self.order.truncate(write);
        self.len = write;

        match sort_order {
            CandidateOrder::Canonical => {
                self.order.sort_unstable_by(|&a, &b| {
                    let ca = &self.coords_buf[a * dim..(a + 1) * dim];
                    let cb = &self.coords_buf[b * dim..(b + 1) * dim];
                    cmp_elem_slice(ca, cb).then_with(|| {
                        let wa = &self.codewords_buf[a * n..(a + 1) * n];
                        let wb = &self.codewords_buf[b * n..(b + 1) * n];
                        cmp_elem_slice(wa, wb)
                    })
                });
            }
            CandidateOrder::BestFirst => {
                self.order.sort_unstable_by(|&a, &b| {
                    self.metrics[a]
                        .cmp_best_first(&self.metrics[b])
                        .then_with(|| {
                            let ca = &self.coords_buf[a * dim..(a + 1) * dim];
                            let cb = &self.coords_buf[b * dim..(b + 1) * dim];
                            cmp_elem_slice(ca, cb)
                        })
                });
            }
        }
    }

    pub(crate) fn copy_from_staged(&mut self, staged: &Self) -> Result<(), Error> {
        self.ensure_slots(staged.len)?;
        self.clear();
        for &slot in &staged.order {
            let c_start = slot * self.dimension;
            let w_start = slot * self.code_length;
            let coords = &staged.coords_buf[c_start..c_start + self.dimension];
            let cw = &staged.codewords_buf[w_start..w_start + self.code_length];
            let metric = staged.metrics[slot];
            self.push_unchecked(coords, cw, metric)?;
        }
        Ok(())
    }
}

pub(crate) fn cmp_elem_slice<F: FieldBuffer>(a: &[Elem<F>], b: &[Elem<F>]) -> Ordering {
    for (x, y) in a.iter().zip(b.iter()) {
        match x.to_index().cmp(&y.to_index()) {
            Ordering::Equal => {}
            ord => return ord,
        }
    }
    a.len().cmp(&b.len())
}

/// Telemetry returned by one hard-decision GS or soft-decision KV decode call.
///
/// Explicitly separates the caller's requested radius from the actual
/// guaranteed active-coordinate radius (which may tighten when coordinates are
/// erased on a prepared curve filtration).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ListReport {
    active: usize,
    erasures: usize,
    requested_radius: Option<usize>,
    active_radius: Option<usize>,
    candidates: usize,
    certified_candidates: usize,
    multiplicity: usize,
    y_degree: usize,
    weighted_degree: usize,
}

impl ListReport {
    pub(crate) const fn new(
        active: usize,
        erasures: usize,
        requested_radius: Option<usize>,
        active_radius: Option<usize>,
        candidates: usize,
        certified_candidates: usize,
        multiplicity: usize,
        y_degree: usize,
        weighted_degree: usize,
    ) -> Self {
        Self {
            active,
            erasures,
            requested_radius,
            active_radius,
            candidates,
            certified_candidates,
            multiplicity,
            y_degree,
            weighted_degree,
        }
    }

    /// Count of non-erased active coordinates.
    #[inline]
    #[must_use]
    pub const fn active(&self) -> usize {
        self.active
    }

    /// Count of explicitly erased coordinates (`0` for KV calls).
    #[inline]
    #[must_use]
    pub const fn erasures(&self) -> usize {
        self.erasures
    }

    /// Requested Hamming decoding radius (for hard GS), or `None` for soft KV.
    #[inline]
    #[must_use]
    pub const fn requested_radius(&self) -> Option<usize> {
        self.requested_radius
    }

    /// Actual guaranteed active-coordinate Hamming radius (for hard GS), or
    /// `None` for soft KV.
    #[inline]
    #[must_use]
    pub const fn active_radius(&self) -> Option<usize> {
        self.active_radius
    }

    /// Number of verified candidates written into [`CandidateList`].
    #[inline]
    #[must_use]
    pub const fn candidates(&self) -> usize {
        self.candidates
    }

    /// Number of candidates strictly certified by the agreement / score theorem.
    #[inline]
    #[must_use]
    pub const fn certified_candidates(&self) -> usize {
        self.certified_candidates
    }

    /// Uniform interpolation multiplicity (`0` for soft KV).
    #[inline]
    #[must_use]
    pub const fn multiplicity(&self) -> usize {
        self.multiplicity
    }

    /// `Y`-degree bound or actual `Y`-degree of the interpolant(s).
    #[inline]
    #[must_use]
    pub const fn y_degree(&self) -> usize {
        self.y_degree
    }

    /// Effective weighted / filtered degree of the interpolant(s).
    #[inline]
    #[must_use]
    pub const fn weighted_degree(&self) -> usize {
        self.weighted_degree
    }
}

/// Stopping rule governing total Kötter–Vardy interpolation budget.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum KvBudget {
    /// Total Hasse linear constraint budget `sum m*(m+1)/2 <= cost`.
    Cost(usize),
    /// Total sum of multiplicities `sum m <= sum`.
    Sum(usize),
}

impl KvBudget {
    pub(crate) const fn to_gs(self) -> gs_engine::kv::Budget {
        match self {
            Self::Cost(c) => gs_engine::kv::Budget::Cost(c),
            Self::Sum(s) => gs_engine::kv::Budget::Sum(s),
        }
    }
}

/// Kötter–Vardy multiplicity assignment algorithm.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum KvAssignment {
    /// Exact greedy unit-marginal utility heap assignment.
    Greedy,
    /// Bounded proportional multiplicity scaling.
    Proportional,
    /// Proportional scaling topped up greedily to exhaust remaining budget.
    ProportionalFill,
}

impl KvAssignment {
    pub(crate) const fn to_gs(self) -> gs_engine::kv::Assignment {
        match self {
            Self::Greedy => gs_engine::kv::Assignment::Greedy,
            Self::Proportional => gs_engine::kv::Assignment::Proportional,
            Self::ProportionalFill => gs_engine::kv::Assignment::ProportionalFill,
        }
    }
}

/// Handling of completely uninformative uniform coordinate rows during KV assignment.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum UniformRowPolicy {
    /// Treat uniform rows as erasures (assign zero multiplicity).
    #[default]
    Erase,
    /// Include uniform rows with uniform symbol mass in assignment.
    Assign,
}

impl UniformRowPolicy {
    pub(crate) const fn to_gs(self) -> gs_engine::kv::UniformRowPolicy {
        match self {
            Self::Erase => gs_engine::kv::UniformRowPolicy::Erase,
            Self::Assign => gs_engine::kv::UniformRowPolicy::Assign,
        }
    }
}

/// Kötter–Vardy soft-decision assignment and decoding configuration.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KvConfig {
    budget: KvBudget,
    assignment: KvAssignment,
    uniform_rows: UniformRowPolicy,
    retained_symbols: Option<usize>,
}

impl KvConfig {
    /// Create a KV configuration with `budget` and `assignment`.
    #[must_use]
    pub const fn new(budget: KvBudget, assignment: KvAssignment) -> Self {
        Self {
            budget,
            assignment,
            uniform_rows: UniformRowPolicy::Erase,
            retained_symbols: None,
        }
    }

    /// Set handling of uniform (uninformative) coordinate rows.
    #[must_use]
    pub const fn with_uniform_rows(mut self, policy: UniformRowPolicy) -> Self {
        self.uniform_rows = policy;
        self
    }

    /// Cap per-coordinate assignment support to the `count` strongest symbols.
    ///
    /// # Panics
    ///
    /// Panics if `count == 0` (`E3`).
    #[track_caller]
    #[must_use]
    pub const fn with_retained_symbols(mut self, count: usize) -> Self {
        assert!(
            count != 0,
            "KvConfig::with_retained_symbols: retained symbol count must be positive"
        );
        self.retained_symbols = Some(count);
        self
    }

    /// Configured interpolation budget.
    #[inline]
    #[must_use]
    pub const fn budget(&self) -> KvBudget {
        self.budget
    }

    /// Configured multiplicity assignment strategy.
    #[inline]
    #[must_use]
    pub const fn assignment(&self) -> KvAssignment {
        self.assignment
    }

    /// Configured handling of uniform rows.
    #[inline]
    #[must_use]
    pub const fn uniform_rows(&self) -> UniformRowPolicy {
        self.uniform_rows
    }

    /// Optional per-coordinate retained symbol cap.
    #[inline]
    #[must_use]
    pub const fn retained_symbols(&self) -> Option<usize> {
        self.retained_symbols
    }

    pub(crate) fn to_gs_config(self, dimension: usize) -> gs_engine::kv::Config {
        let mut cfg =
            gs_engine::kv::Config::new(dimension, self.budget.to_gs(), self.assignment.to_gs())
                .with_uniform_rows(self.uniform_rows.to_gs());
        if let Some(cap) = self.retained_symbols {
            cfg = cfg.with_retained_symbols(cap);
        }
        cfg
    }
}

/// Reusable workspace for [`GsDecoder`].
pub struct GsWorkspace<F: FieldBuffer> {
    pub(crate) length: usize,
    pub(crate) dimension: usize,
    pub(crate) rational: Option<crate::list::rational::RationalGsWorkspaceInner<F>>,
    #[cfg(feature = "curve")]
    pub(crate) curve: Option<crate::list::curve::CurveGsWorkspaceInner<F>>,
    pub(crate) staged: CandidateList<F>,
    pub(crate) _marker: PhantomData<fn() -> F>,
}

impl<F: FieldBuffer> fmt::Debug for GsWorkspace<F> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("GsWorkspace")
            .field("length", &self.length)
            .field("dimension", &self.dimension)
            .finish_non_exhaustive()
    }
}

/// Reusable workspace for [`KvDecoder`].
pub struct KvWorkspace<F: FieldBuffer> {
    pub(crate) length: usize,
    pub(crate) dimension: usize,
    pub(crate) rational: Option<crate::list::rational::RationalKvWorkspaceInner<F>>,
    #[cfg(feature = "curve")]
    pub(crate) curve: Option<crate::list::curve::CurveKvWorkspaceInner<F>>,
    pub(crate) staged: CandidateList<F>,
    pub(crate) _marker: PhantomData<fn() -> F>,
}

impl<F: FieldBuffer> fmt::Debug for KvWorkspace<F> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("KvWorkspace")
            .field("length", &self.length)
            .field("dimension", &self.dimension)
            .finish_non_exhaustive()
    }
}

pub(crate) enum GsDecoderInner<F: FieldBuffer> {
    Rational(crate::list::rational::RationalGsInner<F>),
    #[cfg(feature = "curve")]
    Curve(Box<crate::list::curve::CurveGsInner<F>>),
}

/// Prepared hard-decision Guruswami–Sudan algebraic list decoder for code `C`.
pub struct GsDecoder<C: Code>
where
    C::Field: FieldBuffer,
{
    pub(crate) code: C,
    pub(crate) inner: GsDecoderInner<C::Field>,
    pub(crate) selection: Selection,
    pub(crate) order: CandidateOrder,
}

impl<C: Code> fmt::Debug for GsDecoder<C>
where
    C::Field: FieldBuffer,
    C: Dimension,
{
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("GsDecoder")
            .field("length", &self.code.length())
            .field("dimension", &self.code.dimension())
            .field("selection", &self.selection)
            .field("order", &self.order)
            .finish_non_exhaustive()
    }
}

impl<C: Code> GsDecoder<C>
where
    C::Field: FieldBuffer,
{
    /// Borrow the code this list decoder decodes for.
    #[inline]
    #[must_use]
    pub const fn code(&self) -> &C {
        &self.code
    }

    /// Configured candidate acceptance filter.
    #[inline]
    #[must_use]
    pub const fn selection(&self) -> Selection {
        self.selection
    }

    /// Configured deterministic output ordering.
    #[inline]
    #[must_use]
    pub const fn order(&self) -> CandidateOrder {
        self.order
    }
}

pub(crate) enum KvDecoderInner<F: FieldBuffer> {
    Rational(crate::list::rational::RationalKvInner<F>),
    #[cfg(feature = "curve")]
    Curve(Box<crate::list::curve::CurveKvInner<F>>),
}

/// Prepared soft-decision Kötter–Vardy algebraic list decoder for code `C`.
pub struct KvDecoder<C: Code>
where
    C::Field: FieldBuffer,
{
    pub(crate) code: C,
    pub(crate) inner: KvDecoderInner<C::Field>,
    pub(crate) config: KvConfig,
    pub(crate) order: CandidateOrder,
}

impl<C: Code> fmt::Debug for KvDecoder<C>
where
    C::Field: FieldBuffer,
    C: Dimension,
{
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("KvDecoder")
            .field("length", &self.code.length())
            .field("dimension", &self.code.dimension())
            .field("config", &self.config)
            .field("order", &self.order)
            .finish_non_exhaustive()
    }
}

impl<C: Code> KvDecoder<C>
where
    C::Field: FieldBuffer,
{
    /// Borrow the code this soft-decision list decoder decodes for.
    #[inline]
    #[must_use]
    pub const fn code(&self) -> &C {
        &self.code
    }

    /// Configured KV assignment and budget parameters.
    #[inline]
    #[must_use]
    pub const fn config(&self) -> KvConfig {
        self.config
    }

    /// Configured deterministic output ordering.
    #[inline]
    #[must_use]
    pub const fn order(&self) -> CandidateOrder {
        self.order
    }
}

#[cfg(test)]
mod tests {
    use fgf::{Elem, FieldElem, FiniteField, prime::Residue};

    use super::*;

    type F5 = FiniteField<5, 1, Residue>;

    #[test]
    fn candidate_list_growth_dedup_sorting_and_config_conversions() {
        let mut list = CandidateList::<F5>::with_capacity(0, 2, 3).unwrap();
        assert!(list.is_empty());
        assert_eq!(list.len(), 0);
        assert!(list.get(0).is_none());

        let e = |v: u128| Elem::<F5>::from_index(v).unwrap();
        let c1 = [e(1), e(0)];
        let w1 = [e(1), e(1), e(1)];
        let c2 = [e(0), e(1)];
        let w2 = [e(0), e(1), e(2)];

        // Grow from 0 -> 3 slots, exercising every `ensure_slots` growth path.
        list.push_unchecked(&c1, &w1, CandidateMetrics::Hard { distance: 2 })
            .unwrap();
        // Duplicate codeword with stronger metric replaces previous in `finalize`.
        list.push_unchecked(&c1, &w1, CandidateMetrics::Hard { distance: 1 })
            .unwrap();
        list.push_unchecked(&c2, &w2, CandidateMetrics::Hard { distance: 0 })
            .unwrap();
        list.finalize(CandidateOrder::BestFirst);
        assert_eq!(list.len(), 2);
        assert_eq!(list.get(0).unwrap().codeword(), &w2);
        assert_eq!(
            list.get(1).unwrap().metrics(),
            CandidateMetrics::Hard { distance: 1 }
        );

        // Soft vs Hard / Soft vs Soft metric ordering.
        let s_hi = CandidateMetrics::Soft {
            distance: 1,
            multiplicity_score: 10,
            likelihood: ExactScore::default(),
            certified: true,
        };
        let s_lo = CandidateMetrics::Soft {
            distance: 2,
            multiplicity_score: 5,
            likelihood: ExactScore::default(),
            certified: false,
        };
        let h = CandidateMetrics::Hard { distance: 0 };
        assert_eq!(h.cmp_best_first(&s_hi), Ordering::Less);
        assert_eq!(s_hi.cmp_best_first(&h), Ordering::Greater);
        assert_eq!(s_hi.cmp_best_first(&s_lo), Ordering::Less);
        assert!(ExactScore::default().as_f64() <= 0.0);

        // Duplicate tiebreak preserving `Canonical` order as well.
        list.clear();
        list.push_unchecked(&c1, &w1, s_lo).unwrap();
        list.push_unchecked(&c2, &w2, s_hi).unwrap();
        list.finalize(CandidateOrder::Canonical);
        assert_eq!(list.get(0).unwrap().coordinates(), &c2);

        // KvConfig enum mappings for Sum, Greedy, Proportional, Assign, retained_symbols.
        let cfg1 = KvConfig::new(KvBudget::Sum(12), KvAssignment::Greedy)
            .with_uniform_rows(UniformRowPolicy::Assign)
            .with_retained_symbols(3);
        assert_eq!(cfg1.budget(), KvBudget::Sum(12));
        assert_eq!(cfg1.assignment(), KvAssignment::Greedy);
        assert_eq!(cfg1.uniform_rows(), UniformRowPolicy::Assign);
        assert_eq!(cfg1.retained_symbols(), Some(3));
        let _ = cfg1.to_gs_config(2);

        let cfg2 = KvConfig::new(KvBudget::Cost(16), KvAssignment::Proportional);
        let _ = cfg2.to_gs_config(2);
    }
}
