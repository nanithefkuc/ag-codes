//! Genus-0 GS and KV list decoding for [`RationalCode`]:
//! - affine multiplier untwist / soft-likelihood permutation and sparse relabeling,
//! - exact canonical Möbius chart `t = (x - beta)^{-1}` for projective `n <= |F|`,
//! - exact two-branch union for full-projective `n == |F| + 1` hard GS,
//! - support-disjoint `RationalField` realization (`curve`) for full-projective KV.

use alloc::boxed::Box;
use alloc::vec::Vec;
use core::marker::PhantomData;

use fgf::binary::BinaryField;
use fgf::{Elem, FieldBuffer, FieldElem};
use grs_codec::code::ProjectivePoint;
use gs_engine::kv::{Omitted, SparseSymbol, SparseView};
use gs_engine::params::GsParams;
use linear_code::code::{Code, Dimension};
use poly_ring::eval::EvaluationDomain;
use poly_ring::poly::Polynomial;
#[cfg(feature = "parallel")]
use rayon::prelude::*;
use softmetric::qary::QaryView;

use crate::error::{Error, map_domain_error, map_grs_error, map_gs_error, map_softmetric_error};
use crate::geometry::{
    assert_len, assert_workspace_geometry, checked_mul, ensure_vec_len, mark_distinct_indices,
    try_reserve_vec, try_vec_elem,
};
use crate::list::types::{
    CandidateList, CandidateMetrics, CandidateOrder, GsDecoder, GsDecoderInner, GsWorkspace,
    KvConfig, KvDecoder, KvDecoderInner, KvWorkspace, ListReport, Selection,
};
use crate::params::Limits;
use crate::rational::RationalCode;

pub(crate) struct FullProjectiveTwoBranchData<F: FieldBuffer> {
    pub(crate) inf_index: usize,
    pub(crate) finite_indices: Vec<usize>,
    pub(crate) finite_top_powers: Vec<Elem<F>>,
    pub(crate) branch_a: gs_engine::gs::Decoder<F>,
    pub(crate) branch_b: Option<gs_engine::gs::Decoder<F>>,
    pub(crate) erased_inf: Option<gs_engine::gs::Decoder<F>>,
    pub(crate) multiplicity: usize,
    pub(crate) y_degree: usize,
}

pub(crate) enum RationalGsMode<F: FieldBuffer> {
    /// Affine support (`infinity().is_none()`) or Möbius-transformed projective (`n <= q`).
    Single {
        decoder: Box<gs_engine::gs::Decoder<F>>,
        effective_multipliers: Vec<Elem<F>>,
        mobius_beta: Option<Elem<F>>,
        radius: usize,
        y_degree: usize,
    },
    /// Full projective (`n == q + 1`), dimension `k == 1` (weighted repetition).
    FullProjectiveRepetition { radius: usize },
    /// Full projective (`n == q + 1`), dimension `k == n` (only `radius == 0`).
    FullProjectiveFullSpace,
    /// Full projective (`n == q + 1`), `2 <= k < n`: exact two-branch union.
    FullProjectiveTwoBranch {
        radius: usize,
        data: Box<FullProjectiveTwoBranchData<F>>,
    },
}

pub(crate) struct RationalGsInner<F: FieldBuffer> {
    pub(crate) mode: RationalGsMode<F>,
    pub(crate) limits: Limits,
}

pub(crate) struct RationalGsWorkspaceInner<F: FieldBuffer> {
    pub(crate) unweighted: Vec<Elem<F>>,
    pub(crate) erased_mask: Vec<bool>,
    pub(crate) finite_erasures: Vec<usize>,
    pub(crate) gs_a: Option<gs_engine::gs::Workspace<F>>,
    pub(crate) gs_b: Option<gs_engine::gs::Workspace<F>>,
    pub(crate) gs_erased_inf: Option<gs_engine::gs::Workspace<F>>,
    pub(crate) grs_ws: Option<grs_codec::encode::Workspace<F>>,
    pub(crate) raw_list_a: Option<gs_engine::list::CandidateList<F>>,
    pub(crate) raw_list_b: Option<gs_engine::list::CandidateList<F>>,
    pub(crate) coords_tmp: Vec<Elem<F>>,
    pub(crate) cw_tmp: Vec<Elem<F>>,
}

pub(crate) enum RationalKvMode<F: FieldBuffer> {
    /// Affine support or Möbius-transformed projective (`n <= q`).
    Single {
        decoder: Box<gs_engine::kv::Decoder<F>>,
        effective_multipliers: Vec<Elem<F>>,
        mobius_beta: Option<Elem<F>>,
    },
    /// Full projective (`n == q + 1`) under feature `curve`: support-disjoint `RationalField` KV.
    #[cfg(feature = "curve")]
    FullProjectiveCurve(Box<crate::list::curve::FullProjectiveKv<F>>),
}

pub(crate) struct RationalKvInner<F: FieldBuffer> {
    pub(crate) mode: RationalKvMode<F>,
    pub(crate) limits: Limits,
}

pub(crate) struct RationalKvWorkspaceInner<F: FieldBuffer> {
    pub(crate) kv_ws: Option<gs_engine::kv::Workspace<F>>,
    pub(crate) raw_list: Option<gs_engine::list::CandidateList<F>>,
    pub(crate) permuted_dense: Vec<f32>,
    pub(crate) sparse_offsets: Vec<usize>,
    pub(crate) sparse_entries: Vec<SparseSymbol<F>>,
    pub(crate) sparse_omitted: Vec<Omitted>,
    pub(crate) coords_tmp: Vec<Elem<F>>,
    pub(crate) cw_tmp: Vec<Elem<F>>,
    #[cfg(feature = "curve")]
    pub(crate) full_proj_ws: Option<crate::list::curve::FullProjectiveKvWorkspace<F>>,
}

fn find_spare_beta<F: FieldBuffer>(points: &[ProjectivePoint<F>]) -> Option<Elem<F>> {
    let finite_count = points
        .iter()
        .filter(|p| matches!(p, ProjectivePoint::Finite(_)))
        .count();
    if (finite_count as u128) >= F::ORDER {
        return None;
    }
    let mut used: Vec<u128> = points
        .iter()
        .filter_map(|p| match p {
            ProjectivePoint::Finite(x) => Some(x.to_index()),
            ProjectivePoint::Infinity => None,
        })
        .collect();
    used.sort_unstable();
    let mut candidate = 0u128;
    for idx in used {
        if candidate < idx {
            break;
        }
        candidate = idx + 1;
    }
    Elem::<F>::from_index(candidate).ok()
}

/// Compute Möbius chart `(t_i, v'_i)` for `t = (x - beta)^{-1}`.
fn mobius_chart<F: FieldBuffer>(
    points: &[ProjectivePoint<F>],
    multipliers: &[Elem<F>],
    dimension: usize,
    beta: Elem<F>,
) -> (Vec<Elem<F>>, Vec<Elem<F>>) {
    let deg = (dimension - 1) as u128;
    let mut t_points = Vec::with_capacity(points.len());
    let mut eff_scales = Vec::with_capacity(points.len());
    for (&pt, &v) in points.iter().zip(multipliers) {
        match pt {
            ProjectivePoint::Finite(alpha) => {
                let diff = alpha - beta;
                t_points.push(diff.inv());
                eff_scales.push(v * diff.pow(deg));
            }
            ProjectivePoint::Infinity => {
                t_points.push(Elem::<F>::ZERO);
                eff_scales.push(v);
            }
        }
    }
    (t_points, eff_scales)
}

/// Convert `g(t) = t^{k-1} f(beta + t^{-1})` coefficients back to `f(x)` coefficients:
/// `f(x) = sum_{j=0}^{k-1} g_j (x - beta)^{k - 1 - j}` via Horner in `(x - beta)`.
fn unmobius_poly_into<F: FieldBuffer>(
    g: &Polynomial<F>,
    beta: Elem<F>,
    k: usize,
    out: &mut [Elem<F>],
) {
    debug_assert_eq!(out.len(), k);
    out.fill(Elem::<F>::ZERO);
    let neg_beta = -beta;
    for j in 0..k {
        // Multiply current polynomial in `out[0..=j]` by `(x - beta)` and add `g_j`.
        for d in (1..=j).rev() {
            out[d] = out[d - 1] + out[d] * neg_beta;
        }
        out[0] = out[0] * neg_beta + g.coefficient(j);
    }
}

pub(crate) fn evaluate_rational_codeword<F: FieldBuffer>(
    code: &RationalCode<F>,
    coeffs: &[Elem<F>],
    out: &mut [Elem<F>],
) {
    let k = code.dimension();
    debug_assert_eq!(coeffs.len(), k);
    debug_assert_eq!(out.len(), code.length());
    for ((dst, &pt), &v) in out.iter_mut().zip(code.points()).zip(code.multipliers()) {
        let val = match pt {
            ProjectivePoint::Finite(alpha) => {
                let mut acc = Elem::<F>::ZERO;
                for &c in coeffs.iter().rev() {
                    acc = acc * alpha + c;
                }
                acc
            }
            ProjectivePoint::Infinity => {
                if k == 0 {
                    Elem::<F>::ZERO
                } else {
                    coeffs[k - 1]
                }
            }
        };
        *dst = v * val;
    }
}

fn active_hamming_distance<F: FieldBuffer>(
    received: &[Elem<F>],
    candidate: &[Elem<F>],
    erased_mask: &[bool],
) -> usize {
    received
        .iter()
        .zip(candidate.iter())
        .zip(erased_mask.iter())
        .filter(|&((a, b), &erased)| !erased && a != b)
        .count()
}

fn build_gs_decoder_generic_or_binary<F: FieldBuffer>(
    domain: EvaluationDomain<F>,
    params: GsParams,
    limits: gs_engine::params::Limits,
    selection: Selection,
    order: CandidateOrder,
) -> Result<gs_engine::gs::Decoder<F>, Error> {
    let dec = gs_engine::gs::Decoder::new(domain, params, limits)
        .map_err(map_gs_error)?
        .with_selection(selection.to_gs())
        .with_candidate_order(order.to_gs_hard());
    Ok(dec)
}

fn build_gs_decoder_binary<F: BinaryField + FieldBuffer>(
    domain: EvaluationDomain<F>,
    params: GsParams,
    limits: gs_engine::params::Limits,
    selection: Selection,
    order: CandidateOrder,
) -> Result<gs_engine::gs::Decoder<F>, Error> {
    let dec = gs_engine::gs::Decoder::new_binary(domain, params, limits)
        .map_err(map_gs_error)?
        .with_selection(selection.to_gs())
        .with_candidate_order(order.to_gs_hard());
    Ok(dec)
}

impl<F: FieldBuffer> GsDecoder<RationalCode<F>> {
    /// Construct a hard-decision Guruswami–Sudan list decoder for `code` at
    /// Hamming radius `radius` within `limits`.
    ///
    /// Supports affine supports, projective supports with `n <= |F|` (exact
    /// canonical Möbius chart), and full-projective supports `n == |F| + 1`
    /// (verified exact two-branch union).
    ///
    /// # Errors
    ///
    /// Returns [`Error::NoDecodingRadius`] if `code.dimension() == 0`,
    /// [`Error::NoFeasibleParameters`] if `radius` is outside the Johnson bound,
    /// or [`Error::ResourceLimit`] / [`Error::ReserveFailed`] /
    /// [`Error::GeometryOverflow`].
    pub fn for_rational(
        code: RationalCode<F>,
        radius: usize,
        limits: Limits,
    ) -> Result<Self, Error> {
        Self::build_rational(code, radius, limits, false)
    }

    /// Construct a binary-field-accelerated hard-decision GS list decoder for
    /// `code` at Hamming radius `radius` within `limits`.
    ///
    /// # Errors
    ///
    /// Same as [`Self::for_rational`].
    pub fn for_rational_binary(
        code: RationalCode<F>,
        radius: usize,
        limits: Limits,
    ) -> Result<Self, Error>
    where
        F: BinaryField,
    {
        Self::build_rational_binary(code, radius, limits)
    }

    fn build_rational(
        code: RationalCode<F>,
        radius: usize,
        limits: Limits,
        _binary: bool,
    ) -> Result<Self, Error> {
        Self::build_rational_with(code, radius, limits, build_gs_decoder_generic_or_binary)
    }

    fn build_rational_binary(
        code: RationalCode<F>,
        radius: usize,
        limits: Limits,
    ) -> Result<Self, Error>
    where
        F: BinaryField,
    {
        Self::build_rational_with(code, radius, limits, build_gs_decoder_binary)
    }

    fn build_rational_with<B>(
        code: RationalCode<F>,
        radius: usize,
        limits: Limits,
        build_decoder: B,
    ) -> Result<Self, Error>
    where
        B: Fn(
            EvaluationDomain<F>,
            GsParams,
            gs_engine::params::Limits,
            Selection,
            CandidateOrder,
        ) -> Result<gs_engine::gs::Decoder<F>, Error>,
    {
        let n = code.length();
        let k = code.dimension();
        limits.check_code_length(n)?;
        limits.check_dimension(k)?;
        if k == 0 {
            return Err(Error::NoDecodingRadius);
        }
        let gs_limits = limits.to_gs_limits();
        let selection = Selection::WithinRadius;
        let order = CandidateOrder::Canonical;

        let mode = if code.infinity().is_none() {
            let alphas: Vec<Elem<F>> = code
                .points()
                .iter()
                .map(|p| match *p {
                    ProjectivePoint::Finite(a) => a,
                    ProjectivePoint::Infinity => unreachable!(),
                })
                .collect();
            let domain = EvaluationDomain::arbitrary(alphas).map_err(map_domain_error)?;
            let params = GsParams::search(n, k, radius, gs_limits).map_err(map_gs_error)?;
            let y_degree = params.y_degree();
            let decoder = build_decoder(domain, params, gs_limits, selection, order)?;
            RationalGsMode::Single {
                decoder: Box::new(decoder),
                effective_multipliers: code.multipliers().to_vec(),
                mobius_beta: None,
                radius,
                y_degree,
            }
        } else if let Some(beta) = find_spare_beta(code.points()) {
            let (t_points, eff_scales) = mobius_chart(code.points(), code.multipliers(), k, beta);
            let domain = EvaluationDomain::arbitrary(t_points).map_err(map_domain_error)?;
            let params = GsParams::search(n, k, radius, gs_limits).map_err(map_gs_error)?;
            let y_degree = params.y_degree();
            let decoder = build_decoder(domain, params, gs_limits, selection, order)?;
            RationalGsMode::Single {
                decoder: Box::new(decoder),
                effective_multipliers: eff_scales,
                mobius_beta: Some(beta),
                radius,
                y_degree,
            }
        } else {
            build_full_projective_mode(&code, radius, gs_limits, selection, order, &build_decoder)?
        };

        Ok(Self {
            code,
            inner: GsDecoderInner::Rational(RationalGsInner { mode, limits }),
            selection,
            order,
        })
    }

    /// Configure the candidate acceptance filter.
    #[must_use]
    pub fn with_selection(mut self, selection: Selection) -> Self {
        self.selection = selection;
        let inner = self.rational_inner_mut();
        match &mut inner.mode {
            RationalGsMode::Single { decoder, .. } => {
                **decoder = (**decoder).clone().with_selection(selection.to_gs());
            }
            RationalGsMode::FullProjectiveTwoBranch { data, .. } => {
                data.branch_a = data.branch_a.clone().with_selection(selection.to_gs());
                if let Some(b) = &mut data.branch_b {
                    *b = b.clone().with_selection(selection.to_gs());
                }
                if let Some(e) = &mut data.erased_inf {
                    *e = e.clone().with_selection(selection.to_gs());
                }
            }
            RationalGsMode::FullProjectiveRepetition { .. }
            | RationalGsMode::FullProjectiveFullSpace => {}
        }
        self
    }

    /// Configure the deterministic candidate output order.
    #[must_use]
    pub fn with_order(mut self, order: CandidateOrder) -> Self {
        self.order = order;
        let inner = self.rational_inner_mut();
        match &mut inner.mode {
            RationalGsMode::Single { decoder, .. } => {
                **decoder = (**decoder).clone().with_candidate_order(order.to_gs_hard());
            }
            RationalGsMode::FullProjectiveTwoBranch { data, .. } => {
                data.branch_a = data
                    .branch_a
                    .clone()
                    .with_candidate_order(order.to_gs_hard());
                if let Some(b) = &mut data.branch_b {
                    *b = b.clone().with_candidate_order(order.to_gs_hard());
                }
                if let Some(e) = &mut data.erased_inf {
                    *e = e.clone().with_candidate_order(order.to_gs_hard());
                }
            }
            RationalGsMode::FullProjectiveRepetition { .. }
            | RationalGsMode::FullProjectiveFullSpace => {}
        }
        self
    }

    fn rational_inner(&self) -> &RationalGsInner<F> {
        match &self.inner {
            GsDecoderInner::Rational(inner) => inner,
            #[cfg(feature = "curve")]
            GsDecoderInner::Curve(_) => unreachable!("RationalCode GS decoder uses Rational inner"),
        }
    }

    fn rational_inner_mut(&mut self) -> &mut RationalGsInner<F> {
        match &mut self.inner {
            GsDecoderInner::Rational(inner) => inner,
            #[cfg(feature = "curve")]
            GsDecoderInner::Curve(_) => unreachable!("RationalCode GS decoder uses Rational inner"),
        }
    }

    /// Requested Hamming decoding radius.
    #[must_use]
    pub const fn radius(&self) -> usize {
        match &self.inner {
            GsDecoderInner::Rational(r) => match &r.mode {
                RationalGsMode::Single { radius, .. }
                | RationalGsMode::FullProjectiveRepetition { radius }
                | RationalGsMode::FullProjectiveTwoBranch { radius, .. } => *radius,
                RationalGsMode::FullProjectiveFullSpace => 0,
            },
            #[cfg(feature = "curve")]
            GsDecoderInner::Curve(_) => unreachable!(),
        }
    }

    /// Allocate a compatible reusable [`GsWorkspace`].
    ///
    /// # Errors
    ///
    /// Returns [`Error::GeometryOverflow`] or [`Error::ReserveFailed`].
    #[allow(clippy::missing_panics_doc)]
    pub fn workspace(&self) -> Result<GsWorkspace<F>, Error> {
        let n = self.code.length();
        let k = self.code.dimension();
        let inner = self.rational_inner();
        let (gs_a, gs_b, gs_erased_inf, grs_ws, raw_list_a, raw_list_b, cap) = match &inner.mode {
            RationalGsMode::Single {
                decoder, y_degree, ..
            } => {
                let ws = decoder.workspace().map_err(map_gs_error)?;
                let list = decoder.candidate_list().map_err(map_gs_error)?;
                (
                    Some(ws),
                    None,
                    None,
                    None,
                    Some(list),
                    None,
                    (*y_degree).max(1),
                )
            }
            RationalGsMode::FullProjectiveRepetition { .. } => (
                None,
                None,
                None,
                None,
                None,
                None,
                n.min(inner.limits.max_list_size()).max(1),
            ),
            RationalGsMode::FullProjectiveFullSpace => {
                let ws = self
                    .code
                    .as_grs()
                    .expect("k == n >= 1 has GrsCode")
                    .workspace()
                    .map_err(map_grs_error)?;
                (None, None, None, Some(ws), None, None, 1)
            }
            RationalGsMode::FullProjectiveTwoBranch { data, .. } => {
                let wa = data.branch_a.workspace().map_err(map_gs_error)?;
                let la = data.branch_a.candidate_list().map_err(map_gs_error)?;
                let (wb, lb) = match &data.branch_b {
                    Some(b) => (
                        Some(b.workspace().map_err(map_gs_error)?),
                        Some(b.candidate_list().map_err(map_gs_error)?),
                    ),
                    None => (None, None),
                };
                let we = match &data.erased_inf {
                    Some(e) => Some(e.workspace().map_err(map_gs_error)?),
                    None => None,
                };
                (
                    Some(wa),
                    wb,
                    we,
                    None,
                    Some(la),
                    lb,
                    (data.y_degree.saturating_mul(2)).max(2),
                )
            }
        };
        let staged = CandidateList::with_capacity(cap, k, n)?;
        Ok(GsWorkspace {
            length: n,
            dimension: k,
            rational: Some(RationalGsWorkspaceInner {
                unweighted: try_vec_elem(Elem::<F>::ZERO, n, "rational gs unweighted")?,
                erased_mask: try_vec_elem(false, n, "rational gs erased mask")?,
                finite_erasures: try_reserve_vec(n, "rational gs finite erasures")?,
                gs_a,
                gs_b,
                gs_erased_inf,
                grs_ws,
                raw_list_a,
                raw_list_b,
                coords_tmp: try_vec_elem(Elem::<F>::ZERO, k, "rational gs coords")?,
                cw_tmp: try_vec_elem(Elem::<F>::ZERO, n, "rational gs codeword")?,
            }),
            #[cfg(feature = "curve")]
            curve: None,
            staged,
            _marker: PhantomData,
        })
    }

    /// Allocate a compatible reusable [`CandidateList`].
    ///
    /// # Errors
    ///
    /// Returns [`Error::GeometryOverflow`] or [`Error::ReserveFailed`].
    pub fn candidate_list(&self) -> Result<CandidateList<F>, Error> {
        let cap = match &self.inner {
            GsDecoderInner::Rational(r) => match &r.mode {
                RationalGsMode::Single { y_degree, .. } => (*y_degree).max(1),
                RationalGsMode::FullProjectiveRepetition { .. } => {
                    self.code.length().min(r.limits.max_list_size()).max(1)
                }
                RationalGsMode::FullProjectiveFullSpace => 1,
                RationalGsMode::FullProjectiveTwoBranch { data, .. } => {
                    (data.y_degree.saturating_mul(2)).max(2)
                }
            },
            #[cfg(feature = "curve")]
            GsDecoderInner::Curve(_) => unreachable!(),
        };
        CandidateList::with_capacity(cap, self.code.dimension(), self.code.length())
    }

    /// Hard-decision GS list decode `received` into `output`.
    /// Leaves `output` unchanged on error.
    ///
    /// # Errors
    ///
    /// Returns [`Error::NoFeasibleParameters`], [`Error::ResourceLimit`],
    /// [`Error::ReserveFailed`], or [`Error::GeometryOverflow`].
    ///
    /// # Panics
    ///
    /// Panics on mismatched lengths or incompatible workspace/output (`E3`).
    #[track_caller]
    pub fn decode_into(
        &self,
        received: &[Elem<F>],
        workspace: &mut GsWorkspace<F>,
        output: &mut CandidateList<F>,
    ) -> Result<ListReport, Error> {
        self.decode_erasures_into(received, &[], workspace, output)
    }

    /// Hard-decision GS list decode `received` with `erasures` into `output`.
    /// Leaves `output` unchanged on error.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InsufficientRank`], [`Error::NoFeasibleParameters`],
    /// [`Error::ResourceLimit`], [`Error::ReserveFailed`], or
    /// [`Error::GeometryOverflow`].
    ///
    /// # Panics
    ///
    /// Panics on mismatched lengths, out-of-range/duplicate erasures, or
    /// incompatible workspace/output (`E3`).
    #[track_caller]
    #[allow(clippy::too_many_lines)]
    pub fn decode_erasures_into(
        &self,
        received: &[Elem<F>],
        erasures: &[usize],
        workspace: &mut GsWorkspace<F>,
        output: &mut CandidateList<F>,
    ) -> Result<ListReport, Error> {
        let n = self.code.length();
        let k = self.code.dimension();
        assert_len(
            "GsDecoder::decode_erasures_into",
            "received length",
            received.len(),
            n,
        );
        assert_workspace_geometry(
            "GsDecoder::decode_erasures_into",
            workspace.length,
            workspace.dimension,
            n,
            k,
        );
        output.assert_geometry("GsDecoder::decode_erasures_into", k, n);

        let rws = workspace
            .rational
            .as_mut()
            .expect("GsDecoder::decode_erasures_into: workspace not prepared for RationalCode");
        mark_distinct_indices(
            "GsDecoder::decode_erasures_into",
            erasures,
            n,
            &mut rws.erased_mask,
        );
        let active = n - erasures.len();
        if active < k {
            return Err(Error::InsufficientRank {
                rank: active,
                required: k,
            });
        }

        let inner = self.rational_inner();

        workspace.staged.clear();

        let report = match &inner.mode {
            RationalGsMode::Single {
                decoder,
                effective_multipliers,
                mobius_beta,
                radius,
                ..
            } => {
                for i in 0..n {
                    rws.unweighted[i] = received[i] / effective_multipliers[i];
                }
                let gs_ws = rws.gs_a.as_mut().expect("single GS workspace");
                let raw = rws.raw_list_a.as_mut().expect("single GS raw list");
                let rep = if erasures.is_empty() {
                    decoder
                        .decode_into(&rws.unweighted, gs_ws, raw)
                        .map_err(map_gs_error)?
                } else {
                    decoder
                        .decode_erasures_into(&rws.unweighted, erasures, gs_ws, raw)
                        .map_err(map_gs_error)?
                };
                for cand in raw.iter() {
                    if let Some(beta) = *mobius_beta {
                        unmobius_poly_into(cand.polynomial(), beta, k, &mut rws.coords_tmp);
                    } else {
                        for (j, dst) in rws.coords_tmp.iter_mut().enumerate() {
                            *dst = cand.polynomial().coefficient(j);
                        }
                    }
                    evaluate_rational_codeword(&self.code, &rws.coords_tmp, &mut rws.cw_tmp);
                    let dist = active_hamming_distance(received, &rws.cw_tmp, &rws.erased_mask);
                    workspace.staged.push_unchecked(
                        &rws.coords_tmp,
                        &rws.cw_tmp,
                        CandidateMetrics::Hard { distance: dist },
                    )?;
                }
                workspace.staged.finalize(self.order);
                let eff_radius = rep.params().radius();
                let certified = workspace
                    .staged
                    .iter()
                    .filter(|c| matches!(c.metrics(), CandidateMetrics::Hard { distance } if distance <= eff_radius))
                    .count();
                ListReport::new(
                    active,
                    erasures.len(),
                    Some(*radius),
                    Some(eff_radius),
                    workspace.staged.len(),
                    certified,
                    rep.params().multiplicity(),
                    rep.params().y_degree(),
                    rep.weighted_degree(),
                )
            }
            RationalGsMode::FullProjectiveRepetition { radius } => {
                let eff_radius = (*radius).min(active.saturating_sub(1));
                let mut seen: Vec<Elem<F>> = Vec::new();
                for i in 0..n {
                    if rws.erased_mask[i] {
                        continue;
                    }
                    let val = received[i] / self.code.multipliers()[i];
                    if !seen.contains(&val) {
                        seen.push(val);
                    }
                }
                let mut certified = 0usize;
                for c in seen {
                    rws.coords_tmp[0] = c;
                    evaluate_rational_codeword(&self.code, &rws.coords_tmp, &mut rws.cw_tmp);
                    let dist = active_hamming_distance(received, &rws.cw_tmp, &rws.erased_mask);
                    if dist <= eff_radius {
                        certified += 1;
                    }
                    if self.selection == Selection::AllRoots || dist <= eff_radius {
                        workspace.staged.push_unchecked(
                            &rws.coords_tmp,
                            &rws.cw_tmp,
                            CandidateMetrics::Hard { distance: dist },
                        )?;
                    }
                }
                workspace.staged.finalize(self.order);
                ListReport::new(
                    active,
                    erasures.len(),
                    Some(*radius),
                    Some(eff_radius),
                    workspace.staged.len(),
                    certified,
                    1,
                    1,
                    0,
                )
            }
            RationalGsMode::FullProjectiveFullSpace => {
                debug_assert_eq!(erasures, []);
                let grs = self.code.as_grs().expect("k == n >= 1 has GrsCode");
                let grs_ws = rws.grs_ws.as_mut().expect("full-space GRS workspace");
                grs.extract_coefficients_into(received, &mut rws.coords_tmp, grs_ws)
                    .map_err(map_grs_error)?;
                evaluate_rational_codeword(&self.code, &rws.coords_tmp, &mut rws.cw_tmp);
                workspace.staged.push_unchecked(
                    &rws.coords_tmp,
                    &rws.cw_tmp,
                    CandidateMetrics::Hard { distance: 0 },
                )?;
                ListReport::new(active, 0, Some(0), Some(0), 1, 1, 1, 1, 0)
            }
            RationalGsMode::FullProjectiveTwoBranch { radius, data } => {
                let FullProjectiveTwoBranchData {
                    inf_index,
                    finite_indices,
                    finite_top_powers,
                    branch_a,
                    branch_b,
                    erased_inf,
                    multiplicity,
                    y_degree,
                } = data.as_ref();
                // Collect mapped finite erasures (indices into 0..q).
                rws.finite_erasures.clear();
                let mut inf_erased = false;
                for &er in erasures {
                    if er == *inf_index {
                        inf_erased = true;
                    } else {
                        let mapped = finite_indices
                            .iter()
                            .position(|&orig| orig == er)
                            .expect("non-infinity index is in finite_indices");
                        rws.finite_erasures.push(mapped);
                    }
                }
                let q = finite_indices.len();

                if inf_erased {
                    // Infinity is erased: decode the active finite points directly at `(q, k, radius)`.
                    let dec = erased_inf.as_ref().ok_or(Error::NoFeasibleParameters)?;
                    for (j, &orig) in finite_indices.iter().enumerate() {
                        rws.unweighted[j] = received[orig] / self.code.multipliers()[orig];
                    }
                    let gs_ws = rws
                        .gs_erased_inf
                        .as_mut()
                        .expect("erased-infinity GS workspace");
                    let raw = rws.raw_list_a.as_mut().expect("raw list");
                    let rep = if rws.finite_erasures.is_empty() {
                        dec.decode_into(&rws.unweighted[..q], gs_ws, raw)
                            .map_err(map_gs_error)?
                    } else {
                        dec.decode_erasures_into(
                            &rws.unweighted[..q],
                            &rws.finite_erasures,
                            gs_ws,
                            raw,
                        )
                        .map_err(map_gs_error)?
                    };
                    for cand in raw.iter() {
                        for (j, dst) in rws.coords_tmp.iter_mut().enumerate() {
                            *dst = cand.polynomial().coefficient(j);
                        }
                        evaluate_rational_codeword(&self.code, &rws.coords_tmp, &mut rws.cw_tmp);
                        let dist = active_hamming_distance(received, &rws.cw_tmp, &rws.erased_mask);
                        workspace.staged.push_unchecked(
                            &rws.coords_tmp,
                            &rws.cw_tmp,
                            CandidateMetrics::Hard { distance: dist },
                        )?;
                    }
                    workspace.staged.finalize(self.order);
                    let eff_radius = rep.params().radius();
                    let certified = workspace
                        .staged
                        .iter()
                        .filter(|c| matches!(c.metrics(), CandidateMetrics::Hard { distance } if distance <= eff_radius))
                        .count();
                    ListReport::new(
                        active,
                        erasures.len(),
                        Some(*radius),
                        Some(eff_radius),
                        workspace.staged.len(),
                        certified,
                        rep.params().multiplicity(),
                        rep.params().y_degree(),
                        rep.weighted_degree(),
                    )
                } else {
                    // Check overall active Johnson feasibility on `[active, k]` at `radius`.
                    let active_overall =
                        GsParams::search(active, k, *radius, inner.limits.to_gs_limits())
                            .map_err(map_gs_error)?;
                    let eff_radius = active_overall.radius();

                    // Branch A: assume infinity is correct -> fix top coeff `c = y_inf / v_inf`.
                    let c_top = received[*inf_index] / self.code.multipliers()[*inf_index];
                    for (j, (&orig, &alpha_pow)) in finite_indices
                        .iter()
                        .zip(finite_top_powers.iter())
                        .enumerate()
                    {
                        rws.unweighted[j] =
                            received[orig] / self.code.multipliers()[orig] - c_top * alpha_pow;
                    }
                    let ws_a = rws.gs_a.as_mut().expect("branch A GS workspace");
                    let raw_a = rws.raw_list_a.as_mut().expect("branch A raw list");
                    let rep_a = if rws.finite_erasures.is_empty() {
                        branch_a
                            .decode_into(&rws.unweighted[..q], ws_a, raw_a)
                            .map_err(map_gs_error)?
                    } else {
                        branch_a
                            .decode_erasures_into(
                                &rws.unweighted[..q],
                                &rws.finite_erasures,
                                ws_a,
                                raw_a,
                            )
                            .map_err(map_gs_error)?
                    };
                    for cand in raw_a.iter() {
                        for (j, dst) in rws.coords_tmp.iter_mut().enumerate().take(k - 1) {
                            *dst = cand.polynomial().coefficient(j);
                        }
                        rws.coords_tmp[k - 1] = c_top;
                        evaluate_rational_codeword(&self.code, &rws.coords_tmp, &mut rws.cw_tmp);
                        let dist = active_hamming_distance(received, &rws.cw_tmp, &rws.erased_mask);
                        if self.selection == Selection::AllRoots || dist <= eff_radius {
                            workspace.staged.push_unchecked(
                                &rws.coords_tmp,
                                &rws.cw_tmp,
                                CandidateMetrics::Hard { distance: dist },
                            )?;
                        }
                    }

                    // Branch B: assume infinity is erroneous -> decode `[q, k]` at `radius - 1`.
                    let mut max_wdeg = rep_a.weighted_degree();
                    if let Some(dec_b) = branch_b {
                        for (j, &orig) in finite_indices.iter().enumerate() {
                            rws.unweighted[j] = received[orig] / self.code.multipliers()[orig];
                        }
                        let ws_b = rws.gs_b.as_mut().expect("branch B GS workspace");
                        let raw_b = rws.raw_list_b.as_mut().expect("branch B raw list");
                        let rep_b = if rws.finite_erasures.is_empty() {
                            dec_b
                                .decode_into(&rws.unweighted[..q], ws_b, raw_b)
                                .map_err(map_gs_error)?
                        } else {
                            dec_b
                                .decode_erasures_into(
                                    &rws.unweighted[..q],
                                    &rws.finite_erasures,
                                    ws_b,
                                    raw_b,
                                )
                                .map_err(map_gs_error)?
                        };
                        max_wdeg = max_wdeg.max(rep_b.weighted_degree());
                        for cand in raw_b.iter() {
                            for (j, dst) in rws.coords_tmp.iter_mut().enumerate() {
                                *dst = cand.polynomial().coefficient(j);
                            }
                            evaluate_rational_codeword(
                                &self.code,
                                &rws.coords_tmp,
                                &mut rws.cw_tmp,
                            );
                            let dist =
                                active_hamming_distance(received, &rws.cw_tmp, &rws.erased_mask);
                            if self.selection == Selection::AllRoots || dist <= eff_radius {
                                workspace.staged.push_unchecked(
                                    &rws.coords_tmp,
                                    &rws.cw_tmp,
                                    CandidateMetrics::Hard { distance: dist },
                                )?;
                            }
                        }
                    }

                    workspace.staged.finalize(self.order);
                    let certified = workspace
                        .staged
                        .iter()
                        .filter(|c| matches!(c.metrics(), CandidateMetrics::Hard { distance } if distance <= eff_radius))
                        .count();
                    ListReport::new(
                        active,
                        erasures.len(),
                        Some(*radius),
                        Some(eff_radius),
                        workspace.staged.len(),
                        certified,
                        *multiplicity,
                        *y_degree,
                        max_wdeg,
                    )
                }
            }
        };

        // Commit transactionally into caller's output only after full success.
        output.copy_from_staged(&workspace.staged)?;
        Ok(report)
    }

    /// Sequentially list-decode a batch of received words reusing `workspace`.
    ///
    /// Validates all batch slice lengths and output geometries before mutating
    /// any output buffer.
    ///
    /// # Panics
    ///
    /// Panics on mismatched slice lengths or incompatible geometries (`E3`).
    #[track_caller]
    pub fn decode_batch_into(
        &self,
        received: &[&[Elem<F>]],
        workspace: &mut GsWorkspace<F>,
        outputs: &mut [CandidateList<F>],
    ) -> Vec<Result<ListReport, Error>> {
        let n = self.code.length();
        let k = self.code.dimension();
        assert_len(
            "GsDecoder::decode_batch_into",
            "batch output count",
            outputs.len(),
            received.len(),
        );
        for w in received {
            assert_len("GsDecoder::decode_batch_into", "frame length", w.len(), n);
        }
        for out in outputs.iter() {
            out.assert_geometry("GsDecoder::decode_batch_into", k, n);
        }
        received
            .iter()
            .zip(outputs.iter_mut())
            .map(|(w, out)| self.decode_into(w, workspace, out))
            .collect()
    }

    /// Parallel batch list-decoding over `received` with one workspace per frame.
    ///
    /// Validates all batch lengths and geometries before mutating any output.
    ///
    /// # Panics
    ///
    /// Panics on mismatched slice lengths or incompatible geometries (`E3`).
    #[cfg(feature = "parallel")]
    #[cfg_attr(docsrs, doc(cfg(feature = "parallel")))]
    #[track_caller]
    pub fn decode_batch_par_into(
        &self,
        received: &[&[Elem<F>]],
        workspaces: &mut [GsWorkspace<F>],
        outputs: &mut [CandidateList<F>],
    ) -> Vec<Result<ListReport, Error>>
    where
        F: Send + Sync,
    {
        let n = self.code.length();
        let k = self.code.dimension();
        assert_len(
            "GsDecoder::decode_batch_par_into",
            "batch output count",
            outputs.len(),
            received.len(),
        );
        assert_len(
            "GsDecoder::decode_batch_par_into",
            "batch workspace count",
            workspaces.len(),
            received.len(),
        );
        for w in received {
            assert_len(
                "GsDecoder::decode_batch_par_into",
                "frame length",
                w.len(),
                n,
            );
        }
        for out in outputs.iter() {
            out.assert_geometry("GsDecoder::decode_batch_par_into", k, n);
        }
        for ws in workspaces.iter() {
            assert_workspace_geometry(
                "GsDecoder::decode_batch_par_into",
                ws.length,
                ws.dimension,
                n,
                k,
            );
        }
        received
            .par_iter()
            .zip(workspaces.par_iter_mut())
            .zip(outputs.par_iter_mut())
            .map(|((w, ws), out)| self.decode_into(w, ws, out))
            .collect()
    }
}

impl<F: FieldBuffer> KvDecoder<RationalCode<F>> {
    /// Construct a soft-decision Kötter–Vardy list decoder for `code` with
    /// `config` within `limits`.
    ///
    /// Supports affine supports and projective supports with `n <= |F|`
    /// unconditionally. Full-projective supports (`n == |F| + 1`) are supported
    /// under feature `curve` via a support-disjoint `RationalField` realization
    /// and return [`Error::UnsupportedGeometry`] without `curve`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::NoDecodingRadius`] if `code.dimension() == 0`,
    /// [`Error::UnsupportedGeometry`] on full-projective support without
    /// `curve`, or [`Error::ResourceLimit`] / [`Error::ReserveFailed`].
    pub fn for_rational(
        code: RationalCode<F>,
        config: KvConfig,
        limits: Limits,
    ) -> Result<Self, Error> {
        Self::build_rational(code, config, limits)
    }

    /// Construct a binary-field-accelerated soft-decision KV list decoder for
    /// `code` with `config` within `limits`.
    ///
    /// # Errors
    ///
    /// Same as [`Self::for_rational`].
    pub fn for_rational_binary(
        code: RationalCode<F>,
        config: KvConfig,
        limits: Limits,
    ) -> Result<Self, Error>
    where
        F: BinaryField,
    {
        Self::build_rational_binary(code, config, limits)
    }

    fn build_rational(
        code: RationalCode<F>,
        config: KvConfig,
        limits: Limits,
    ) -> Result<Self, Error> {
        let n = code.length();
        let k = code.dimension();
        limits.check_code_length(n)?;
        limits.check_dimension(k)?;
        if k == 0 {
            return Err(Error::NoDecodingRadius);
        }
        let gs_limits = limits.to_gs_limits();
        let gs_cfg = config.to_gs_config(k);

        let mode = if code.infinity().is_none() {
            let alphas: Vec<Elem<F>> = code
                .points()
                .iter()
                .map(|p| match *p {
                    ProjectivePoint::Finite(a) => a,
                    ProjectivePoint::Infinity => unreachable!(),
                })
                .collect();
            let domain = EvaluationDomain::arbitrary(alphas).map_err(map_domain_error)?;
            let decoder =
                gs_engine::kv::Decoder::new(domain, gs_cfg, gs_limits).map_err(map_gs_error)?;
            RationalKvMode::Single {
                decoder: Box::new(decoder),
                effective_multipliers: code.multipliers().to_vec(),
                mobius_beta: None,
            }
        } else if let Some(beta) = find_spare_beta(code.points()) {
            let (t_points, eff_scales) = mobius_chart(code.points(), code.multipliers(), k, beta);
            let domain = EvaluationDomain::arbitrary(t_points).map_err(map_domain_error)?;
            let decoder =
                gs_engine::kv::Decoder::new(domain, gs_cfg, gs_limits).map_err(map_gs_error)?;
            RationalKvMode::Single {
                decoder: Box::new(decoder),
                effective_multipliers: eff_scales,
                mobius_beta: Some(beta),
            }
        } else {
            #[cfg(feature = "curve")]
            {
                let full_proj =
                    crate::list::curve::FullProjectiveKv::new(&code, config, limits, false)?;
                RationalKvMode::FullProjectiveCurve(Box::new(full_proj))
            }
            #[cfg(not(feature = "curve"))]
            {
                return Err(Error::UnsupportedGeometry {
                    reason: "full-projective KV decoding (n == |F| + 1) requires feature `curve`",
                });
            }
        };

        Ok(Self {
            code,
            inner: KvDecoderInner::Rational(RationalKvInner { mode, limits }),
            config,
            order: CandidateOrder::BestFirst,
        })
    }

    fn build_rational_binary(
        code: RationalCode<F>,
        config: KvConfig,
        limits: Limits,
    ) -> Result<Self, Error>
    where
        F: BinaryField,
    {
        let n = code.length();
        let k = code.dimension();
        limits.check_code_length(n)?;
        limits.check_dimension(k)?;
        if k == 0 {
            return Err(Error::NoDecodingRadius);
        }
        let gs_limits = limits.to_gs_limits();
        let gs_cfg = config.to_gs_config(k);

        let mode = if code.infinity().is_none() {
            let alphas: Vec<Elem<F>> = code
                .points()
                .iter()
                .map(|p| match *p {
                    ProjectivePoint::Finite(a) => a,
                    ProjectivePoint::Infinity => unreachable!(),
                })
                .collect();
            let domain = EvaluationDomain::arbitrary(alphas).map_err(map_domain_error)?;
            let decoder = gs_engine::kv::Decoder::new_binary(domain, gs_cfg, gs_limits)
                .map_err(map_gs_error)?;
            RationalKvMode::Single {
                decoder: Box::new(decoder),
                effective_multipliers: code.multipliers().to_vec(),
                mobius_beta: None,
            }
        } else if let Some(beta) = find_spare_beta(code.points()) {
            let (t_points, eff_scales) = mobius_chart(code.points(), code.multipliers(), k, beta);
            let domain = EvaluationDomain::arbitrary(t_points).map_err(map_domain_error)?;
            let decoder = gs_engine::kv::Decoder::new_binary(domain, gs_cfg, gs_limits)
                .map_err(map_gs_error)?;
            RationalKvMode::Single {
                decoder: Box::new(decoder),
                effective_multipliers: eff_scales,
                mobius_beta: Some(beta),
            }
        } else {
            #[cfg(feature = "curve")]
            {
                let full_proj =
                    crate::list::curve::FullProjectiveKv::new_binary(&code, config, limits)?;
                RationalKvMode::FullProjectiveCurve(Box::new(full_proj))
            }
            #[cfg(not(feature = "curve"))]
            {
                return Err(Error::UnsupportedGeometry {
                    reason: "full-projective KV decoding (n == |F| + 1) requires feature `curve`",
                });
            }
        };

        Ok(Self {
            code,
            inner: KvDecoderInner::Rational(RationalKvInner { mode, limits }),
            config,
            order: CandidateOrder::BestFirst,
        })
    }

    fn rational_inner(&self) -> &RationalKvInner<F> {
        match &self.inner {
            KvDecoderInner::Rational(inner) => inner,
            #[cfg(feature = "curve")]
            KvDecoderInner::Curve(_) => unreachable!("RationalCode KV decoder uses Rational inner"),
        }
    }

    /// Configure the deterministic candidate output order.
    #[must_use]
    pub const fn with_order(mut self, order: CandidateOrder) -> Self {
        self.order = order;
        self
    }

    /// Allocate a compatible reusable [`KvWorkspace`].
    ///
    /// # Errors
    ///
    /// Returns [`Error::GeometryOverflow`] or [`Error::ReserveFailed`].
    pub fn workspace(&self) -> Result<KvWorkspace<F>, Error> {
        let n = self.code.length();
        let k = self.code.dimension();
        let inner = self.rational_inner();
        let cap = inner.limits.max_list_size().max(1);
        match &inner.mode {
            RationalKvMode::Single { decoder, .. } => {
                let kv_ws = decoder.workspace().map_err(map_gs_error)?;
                let raw_list = decoder.candidate_list().map_err(map_gs_error)?;
                let staged = CandidateList::with_capacity(cap, k, n)?;
                Ok(KvWorkspace {
                    length: n,
                    dimension: k,
                    rational: Some(RationalKvWorkspaceInner {
                        kv_ws: Some(kv_ws),
                        raw_list: Some(raw_list),
                        permuted_dense: Vec::new(),
                        sparse_offsets: try_vec_elem(0usize, n + 1, "rational kv sparse offsets")?,
                        sparse_entries: Vec::new(),
                        sparse_omitted: try_vec_elem(
                            Omitted::Impossible,
                            n,
                            "rational kv sparse omitted",
                        )?,
                        coords_tmp: try_vec_elem(Elem::<F>::ZERO, k, "rational kv coords")?,
                        cw_tmp: try_vec_elem(Elem::<F>::ZERO, n, "rational kv codeword")?,
                        #[cfg(feature = "curve")]
                        full_proj_ws: None,
                    }),
                    #[cfg(feature = "curve")]
                    curve: None,
                    staged,
                    _marker: PhantomData,
                })
            }
            #[cfg(feature = "curve")]
            RationalKvMode::FullProjectiveCurve(fp) => {
                let fp_ws = fp.workspace()?;
                let staged = CandidateList::with_capacity(cap, k, n)?;
                Ok(KvWorkspace {
                    length: n,
                    dimension: k,
                    rational: Some(RationalKvWorkspaceInner {
                        kv_ws: None,
                        raw_list: None,
                        permuted_dense: Vec::new(),
                        sparse_offsets: try_vec_elem(0usize, n + 1, "rational kv sparse offsets")?,
                        sparse_entries: Vec::new(),
                        sparse_omitted: try_vec_elem(
                            Omitted::Impossible,
                            n,
                            "rational kv sparse omitted",
                        )?,
                        coords_tmp: try_vec_elem(Elem::<F>::ZERO, k, "rational kv coords")?,
                        cw_tmp: try_vec_elem(Elem::<F>::ZERO, n, "rational kv codeword")?,
                        full_proj_ws: Some(fp_ws),
                    }),
                    curve: None,
                    staged,
                    _marker: PhantomData,
                })
            }
        }
    }

    /// Allocate a compatible reusable [`CandidateList`].
    ///
    /// # Errors
    ///
    /// Returns [`Error::GeometryOverflow`] or [`Error::ReserveFailed`].
    pub fn candidate_list(&self) -> Result<CandidateList<F>, Error> {
        let inner = self.rational_inner();
        let cap = inner.limits.max_list_size().max(1);
        CandidateList::with_capacity(cap, self.code.dimension(), self.code.length())
    }

    /// Soft-decision KV list decode from dense normalized log-likelihoods
    /// [`QaryView`]. Leaves `output` unchanged on error.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidReliability`], [`Error::NoFeasibleParameters`],
    /// [`Error::ResourceLimit`], [`Error::ReserveFailed`], or
    /// [`Error::GeometryOverflow`].
    ///
    /// # Panics
    ///
    /// Panics if `input.rows() != self.code().length()` or workspace/output
    /// geometries do not match (`E3`).
    #[track_caller]
    pub fn decode_into(
        &self,
        input: QaryView<'_, F>,
        workspace: &mut KvWorkspace<F>,
        output: &mut CandidateList<F>,
    ) -> Result<ListReport, Error> {
        let n = self.code.length();
        let k = self.code.dimension();
        assert_len("KvDecoder::decode_into", "row count", input.rows(), n);
        assert_workspace_geometry(
            "KvDecoder::decode_into",
            workspace.length,
            workspace.dimension,
            n,
            k,
        );
        output.assert_geometry("KvDecoder::decode_into", k, n);

        let inner = self.rational_inner();
        let rws = workspace
            .rational
            .as_mut()
            .expect("KvDecoder::decode_into: workspace not prepared for RationalCode");

        workspace.staged.clear();

        let report = match &inner.mode {
            RationalKvMode::Single {
                decoder,
                effective_multipliers,
                mobius_beta,
            } => {
                let q = input.order();
                let total = checked_mul(n, q, "kv dense permuted likelihoods")?;
                ensure_vec_len(
                    &mut rws.permuted_dense,
                    total,
                    0.0f32,
                    "kv dense permuted likelihoods",
                )?;
                let src = input.as_slice();
                for (i, &scale) in effective_multipliers.iter().enumerate() {
                    let src_row = &src[i * q..(i + 1) * q];
                    let dst_row = &mut rws.permuted_dense[i * q..(i + 1) * q];
                    for (sym_idx, dst) in dst_row.iter_mut().enumerate() {
                        let a = Elem::<F>::from_index(sym_idx as u128).expect("sym_idx < q");
                        let mapped = (scale * a).to_index() as usize;
                        *dst = src_row[mapped];
                    }
                }
                let perm_view = QaryView::<F>::from_normalized(&rws.permuted_dense)
                    .map_err(map_softmetric_error)?;
                let kv_ws = rws.kv_ws.as_mut().expect("single KV workspace");
                let raw = rws.raw_list.as_mut().expect("single KV raw list");
                let rep = decoder
                    .decode_into(perm_view, kv_ws, raw)
                    .map_err(map_gs_error)?;

                for cand in raw.iter() {
                    if let Some(beta) = *mobius_beta {
                        unmobius_poly_into(cand.polynomial(), beta, k, &mut rws.coords_tmp);
                    } else {
                        for (j, dst) in rws.coords_tmp.iter_mut().enumerate() {
                            *dst = cand.polynomial().coefficient(j);
                        }
                    }
                    evaluate_rational_codeword(&self.code, &rws.coords_tmp, &mut rws.cw_tmp);
                    workspace.staged.push_unchecked(
                        &rws.coords_tmp,
                        &rws.cw_tmp,
                        CandidateMetrics::from_gs(cand.metrics()),
                    )?;
                }
                workspace.staged.finalize(self.order);
                ListReport::new(
                    n,
                    0,
                    None,
                    None,
                    workspace.staged.len(),
                    rep.certified_candidates(),
                    0,
                    rep.bounds().y_degree(),
                    rep.weighted_degree(),
                )
            }
            #[cfg(feature = "curve")]
            RationalKvMode::FullProjectiveCurve(fp) => {
                let fp_ws = rws
                    .full_proj_ws
                    .as_mut()
                    .expect("full-projective KV workspace");
                fp.decode_dense_into(&self.code, input, fp_ws, &mut workspace.staged, self.order)?
            }
        };

        output.copy_from_staged(&workspace.staged)?;
        Ok(report)
    }

    /// Soft-decision KV list decode from sparse normalized log-likelihoods
    /// [`SparseView`] without densifying rows. Leaves `output` unchanged on error.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidReliability`], [`Error::NoFeasibleParameters`],
    /// [`Error::ResourceLimit`], [`Error::ReserveFailed`], or
    /// [`Error::GeometryOverflow`].
    ///
    /// # Panics
    ///
    /// Panics if `input.rows() != self.code().length()` or workspace/output
    /// geometries do not match (`E3`).
    #[track_caller]
    pub fn decode_sparse_into(
        &self,
        input: SparseView<'_, F>,
        workspace: &mut KvWorkspace<F>,
        output: &mut CandidateList<F>,
    ) -> Result<ListReport, Error> {
        let n = self.code.length();
        let k = self.code.dimension();
        assert_len(
            "KvDecoder::decode_sparse_into",
            "row count",
            input.rows(),
            n,
        );
        assert_workspace_geometry(
            "KvDecoder::decode_sparse_into",
            workspace.length,
            workspace.dimension,
            n,
            k,
        );
        output.assert_geometry("KvDecoder::decode_sparse_into", k, n);

        let inner = self.rational_inner();
        let rws = workspace
            .rational
            .as_mut()
            .expect("KvDecoder::decode_sparse_into: workspace not prepared for RationalCode");

        workspace.staged.clear();

        let report = match &inner.mode {
            RationalKvMode::Single {
                decoder,
                effective_multipliers,
                mobius_beta,
            } => decode_sparse_single_into(
                &self.code,
                decoder,
                effective_multipliers,
                *mobius_beta,
                input,
                rws,
                &mut workspace.staged,
                self.order,
            )?,
            #[cfg(feature = "curve")]
            RationalKvMode::FullProjectiveCurve(fp) => {
                let fp_ws = rws
                    .full_proj_ws
                    .as_mut()
                    .expect("full-projective KV workspace");
                fp.decode_sparse_into(&self.code, input, fp_ws, &mut workspace.staged, self.order)?
            }
        };

        output.copy_from_staged(&workspace.staged)?;
        Ok(report)
    }

    /// Sequentially KV list-decode a batch of dense [`QaryView`] frames.
    ///
    /// # Panics
    ///
    /// Panics on mismatched batch counts or geometries (`E3`).
    #[track_caller]
    pub fn decode_batch_into(
        &self,
        inputs: &[QaryView<'_, F>],
        workspace: &mut KvWorkspace<F>,
        outputs: &mut [CandidateList<F>],
    ) -> Vec<Result<ListReport, Error>> {
        let n = self.code.length();
        let k = self.code.dimension();
        assert_len(
            "KvDecoder::decode_batch_into",
            "output count",
            outputs.len(),
            inputs.len(),
        );
        for v in inputs {
            assert_len(
                "KvDecoder::decode_batch_into",
                "frame row count",
                v.rows(),
                n,
            );
        }
        for out in outputs.iter() {
            out.assert_geometry("KvDecoder::decode_batch_into", k, n);
        }
        inputs
            .iter()
            .zip(outputs.iter_mut())
            .map(|(&view, out)| self.decode_into(view, workspace, out))
            .collect()
    }

    /// Parallel KV batch decoding over dense [`QaryView`] frames with one workspace per frame.
    ///
    /// # Panics
    ///
    /// Panics on mismatched batch counts or geometries (`E3`).
    #[cfg(feature = "parallel")]
    #[cfg_attr(docsrs, doc(cfg(feature = "parallel")))]
    #[track_caller]
    pub fn decode_batch_par_into(
        &self,
        inputs: &[QaryView<'_, F>],
        workspaces: &mut [KvWorkspace<F>],
        outputs: &mut [CandidateList<F>],
    ) -> Vec<Result<ListReport, Error>>
    where
        F: Send + Sync,
    {
        let n = self.code.length();
        let k = self.code.dimension();
        assert_len(
            "KvDecoder::decode_batch_par_into",
            "output count",
            outputs.len(),
            inputs.len(),
        );
        assert_len(
            "KvDecoder::decode_batch_par_into",
            "workspace count",
            workspaces.len(),
            inputs.len(),
        );
        for v in inputs {
            assert_len(
                "KvDecoder::decode_batch_par_into",
                "frame row count",
                v.rows(),
                n,
            );
        }
        for out in outputs.iter() {
            out.assert_geometry("KvDecoder::decode_batch_par_into", k, n);
        }
        for ws in workspaces.iter() {
            assert_workspace_geometry(
                "KvDecoder::decode_batch_par_into",
                ws.length,
                ws.dimension,
                n,
                k,
            );
        }
        inputs
            .par_iter()
            .zip(workspaces.par_iter_mut())
            .zip(outputs.par_iter_mut())
            .map(|((&view, ws), out)| self.decode_into(view, ws, out))
            .collect()
    }
}

fn build_full_projective_mode<F, B>(
    code: &RationalCode<F>,
    radius: usize,
    gs_limits: gs_engine::params::Limits,
    selection: Selection,
    order: CandidateOrder,
    build_decoder: &B,
) -> Result<RationalGsMode<F>, Error>
where
    F: FieldBuffer,
    B: Fn(
        EvaluationDomain<F>,
        GsParams,
        gs_engine::params::Limits,
        Selection,
        CandidateOrder,
    ) -> Result<gs_engine::gs::Decoder<F>, Error>,
{
    let n = code.length();
    let k = code.dimension();
    let overall = GsParams::search(n, k, radius, gs_limits).map_err(map_gs_error)?;
    if k == 1 {
        return Ok(RationalGsMode::FullProjectiveRepetition { radius });
    }
    if k == n {
        if radius > 0 {
            return Err(Error::NoFeasibleParameters);
        }
        return Ok(RationalGsMode::FullProjectiveFullSpace);
    }
    let inf_index = code.infinity().expect("full projective contains infinity");
    let mut finite_indices = Vec::with_capacity(n - 1);
    let mut finite_points = Vec::with_capacity(n - 1);
    let mut finite_top_powers = Vec::with_capacity(n - 1);
    let top_exp = (k - 1) as u128;
    for (i, &pt) in code.points().iter().enumerate() {
        if let ProjectivePoint::Finite(alpha) = pt {
            finite_indices.push(i);
            finite_points.push(alpha);
            finite_top_powers.push(alpha.pow(top_exp));
        }
    }
    let q = finite_points.len();
    let dom_a = EvaluationDomain::arbitrary(finite_points.clone()).map_err(map_domain_error)?;
    let params_a = GsParams::search(q, k - 1, radius, gs_limits).map_err(map_gs_error)?;
    let branch_a = build_decoder(dom_a, params_a, gs_limits, selection, order)?;
    let branch_b = if radius > 0 {
        let dom_b = EvaluationDomain::arbitrary(finite_points.clone()).map_err(map_domain_error)?;
        let params_b = GsParams::search(q, k, radius - 1, gs_limits).map_err(map_gs_error)?;
        Some(build_decoder(dom_b, params_b, gs_limits, selection, order)?)
    } else {
        None
    };
    let erased_inf = match GsParams::search(q, k, radius, gs_limits) {
        Ok(params_e) => {
            let dom_e = EvaluationDomain::arbitrary(finite_points).map_err(map_domain_error)?;
            Some(build_decoder(dom_e, params_e, gs_limits, selection, order)?)
        }
        Err(_) => None,
    };
    Ok(RationalGsMode::FullProjectiveTwoBranch {
        radius,
        data: Box::new(FullProjectiveTwoBranchData {
            inf_index,
            finite_indices,
            finite_top_powers,
            branch_a,
            branch_b,
            erased_inf,
            multiplicity: overall.multiplicity(),
            y_degree: overall.y_degree(),
        }),
    })
}

#[allow(clippy::too_many_arguments)]
fn decode_sparse_single_into<F: FieldBuffer>(
    code: &RationalCode<F>,
    decoder: &gs_engine::kv::Decoder<F>,
    effective_multipliers: &[Elem<F>],
    mobius_beta: Option<Elem<F>>,
    input: SparseView<'_, F>,
    rws: &mut RationalKvWorkspaceInner<F>,
    staged: &mut CandidateList<F>,
    order: CandidateOrder,
) -> Result<ListReport, Error> {
    let n = code.length();
    let k = code.dimension();
    let mut total_entries = 0usize;
    for i in 0..n {
        total_entries = total_entries
            .checked_add(input.row(i).expect("row index < n").len())
            .ok_or(Error::GeometryOverflow {
                resource: "kv sparse relabeled entries",
            })?;
    }
    let zero_sym = SparseSymbol {
        symbol: Elem::<F>::ZERO,
        log_likelihood: 0.0,
    };
    ensure_vec_len(
        &mut rws.sparse_offsets,
        n + 1,
        0usize,
        "kv sparse relabeled offsets",
    )?;
    ensure_vec_len(
        &mut rws.sparse_entries,
        total_entries,
        zero_sym,
        "kv sparse relabeled entries",
    )?;
    ensure_vec_len(
        &mut rws.sparse_omitted,
        n,
        Omitted::Impossible,
        "kv sparse relabeled omitted",
    )?;
    let mut cursor = 0usize;
    rws.sparse_offsets[0] = 0;
    for (i, &scale) in effective_multipliers.iter().enumerate() {
        let inv_scale = scale.inv();
        let row = input.row(i).expect("row index < n");
        rws.sparse_omitted[i] = input.omitted(i).expect("omitted index < n");
        for &s in row {
            rws.sparse_entries[cursor] = SparseSymbol {
                symbol: s.symbol * inv_scale,
                log_likelihood: s.log_likelihood,
            };
            cursor += 1;
        }
        rws.sparse_offsets[i + 1] = cursor;
    }
    let relabeled = SparseView::new(
        &rws.sparse_offsets,
        &rws.sparse_entries,
        &rws.sparse_omitted,
    )
    .map_err(map_gs_error)?;
    let kv_ws = rws.kv_ws.as_mut().expect("single KV workspace");
    let raw = rws.raw_list.as_mut().expect("single KV raw list");
    let rep = decoder
        .decode_sparse_into(relabeled, kv_ws, raw)
        .map_err(map_gs_error)?;

    for cand in raw.iter() {
        if let Some(beta) = mobius_beta {
            unmobius_poly_into(cand.polynomial(), beta, k, &mut rws.coords_tmp);
        } else {
            for (j, dst) in rws.coords_tmp.iter_mut().enumerate() {
                *dst = cand.polynomial().coefficient(j);
            }
        }
        evaluate_rational_codeword(code, &rws.coords_tmp, &mut rws.cw_tmp);
        staged.push_unchecked(
            &rws.coords_tmp,
            &rws.cw_tmp,
            CandidateMetrics::from_gs(cand.metrics()),
        )?;
    }
    staged.finalize(order);
    Ok(ListReport::new(
        n,
        0,
        None,
        None,
        staged.len(),
        rep.certified_candidates(),
        0,
        rep.bounds().y_degree(),
        rep.weighted_degree(),
    ))
}
