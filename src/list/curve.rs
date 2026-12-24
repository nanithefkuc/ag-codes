//! Positive-genus and general function-field GS and KV list decoding (`curve`),
//! plus the support-disjoint `RationalField` KV realization for full-projective
//! `RationalCode` (`n == |F| + 1`).

use alloc::boxed::Box;
use alloc::vec::Vec;
use core::marker::PhantomData;

use fgf::binary::BinaryField;
use fgf::{Elem, FieldBuffer, FieldElem};
use funcfield::differential::SimplePoleDifferential;
use funcfield::divisor::Divisor;
use gs_engine::curve as gsc;
use gs_engine::kv::{Omitted, SparseSymbol, SparseView};
use linear_code::code::{Code, Dimension};
#[cfg(feature = "parallel")]
use rayon::prelude::*;
use softmetric::qary::QaryView;

use crate::code::{DifferentialCode, EvaluationCode, ResidueRepresentation};
use crate::error::{Error, map_gs_error, map_softmetric_error};
use crate::geometry::{checked_mul, ensure_vec_len, try_vec_elem};
use crate::list::types::{
    CandidateList, CandidateMetrics, CandidateOrder, GsDecoder, GsDecoderInner, GsWorkspace,
    KvConfig, KvDecoder, KvDecoderInner, KvWorkspace, ListReport, Selection,
};
use crate::params::Limits;
use crate::rational::{RationalBridge, RationalCode};

/// Explicit hard-decision curve Guruswami–Sudan interpolation parameters
/// `(multiplicity, y_degree, degree_bound, radius)` for custom target divisors.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HardParams {
    multiplicity: usize,
    y_degree: usize,
    degree_bound: usize,
    radius: usize,
}

impl HardParams {
    /// Construct explicit curve GS parameters.
    #[must_use]
    pub const fn new(
        multiplicity: usize,
        y_degree: usize,
        degree_bound: usize,
        radius: usize,
    ) -> Self {
        Self {
            multiplicity,
            y_degree,
            degree_bound,
            radius,
        }
    }

    /// Search for minimal feasible curve GS parameters achieving `radius` on
    /// primal `EvaluationCode` within `limits`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::NoDecodingRadius`], [`Error::NonInjectiveEvaluation`],
    /// [`Error::NoFeasibleParameters`], or resource errors under `limits`.
    pub fn search_evaluation<F: FieldBuffer>(
        code: &EvaluationCode<F>,
        radius: usize,
        limits: Limits,
    ) -> Result<Self, Error> {
        let geom = build_curve_geometry(code, limits)?;
        let hp =
            gsc::HardParams::search(&geom, radius, limits.to_gs_limits()).map_err(map_gs_error)?;
        Ok(Self {
            multiplicity: hp.multiplicity(),
            y_degree: hp.y_degree(),
            degree_bound: hp.degree_bound(),
            radius: hp.radius(),
        })
    }

    /// Uniform interpolation multiplicity `s`.
    #[inline]
    #[must_use]
    pub const fn multiplicity(&self) -> usize {
        self.multiplicity
    }

    /// Maximum `Y`-degree `l`.
    #[inline]
    #[must_use]
    pub const fn y_degree(&self) -> usize {
        self.y_degree
    }

    /// Target interpolation divisor degree bound `b = deg(B)`.
    #[inline]
    #[must_use]
    pub const fn degree_bound(&self) -> usize {
        self.degree_bound
    }

    /// Target Hamming decoding radius.
    #[inline]
    #[must_use]
    pub const fn radius(&self) -> usize {
        self.radius
    }

    fn to_gs<F: FieldBuffer>(
        self,
        geom: &gsc::Geometry<F>,
        limits: Limits,
    ) -> Result<gsc::HardParams, Error> {
        gsc::HardParams::new(
            geom,
            self.radius,
            self.multiplicity,
            self.y_degree,
            self.degree_bound,
            limits.to_gs_limits(),
        )
        .map_err(map_gs_error)
    }
}

fn build_curve_geometry<F: FieldBuffer>(
    code: &EvaluationCode<F>,
    limits: Limits,
) -> Result<gsc::Geometry<F>, Error> {
    if code.dimension() == 0 {
        return Err(Error::NoDecodingRadius);
    }
    if !code.is_evaluation_injective() {
        return Err(Error::NonInjectiveEvaluation {
            space_dimension: code.space().dimension(),
            rank: code.dimension(),
        });
    }
    gsc::Geometry::new(
        code.space().clone(),
        code.places().to_vec(),
        limits.to_funcfield_limits(),
    )
    .map_err(map_gs_error)
}

pub(crate) struct CurveTwist<F: FieldBuffer> {
    pub(crate) scales: Vec<Elem<F>>,
    pub(crate) inv_scales: Vec<Elem<F>>,
    pub(crate) diff_info_set: Vec<usize>,
}

pub(crate) struct CurveGsInner<F: FieldBuffer> {
    pub(crate) decoder: gsc::GsDecoder<F>,
    pub(crate) twist: Option<CurveTwist<F>>,
    pub(crate) requested_radius: usize,
}

pub(crate) struct CurveGsWorkspaceInner<F: FieldBuffer> {
    pub(crate) gs_ws: gsc::Workspace<F>,
    pub(crate) raw_list: gsc::CandidateList<F>,
    pub(crate) untwisted: Vec<Elem<F>>,
    pub(crate) coords_tmp: Vec<Elem<F>>,
    pub(crate) cw_tmp: Vec<Elem<F>>,
}

pub(crate) struct CurveKvInner<F: FieldBuffer> {
    pub(crate) decoder: gsc::KvDecoder<F>,
    pub(crate) twist: Option<CurveTwist<F>>,
    pub(crate) limits: Limits,
}

pub(crate) struct CurveKvWorkspaceInner<F: FieldBuffer> {
    pub(crate) kv_ws: gsc::Workspace<F>,
    pub(crate) raw_list: gsc::CandidateList<F>,
    pub(crate) permuted_dense: Vec<f32>,
    pub(crate) sparse_offsets: Vec<usize>,
    pub(crate) sparse_entries: Vec<SparseSymbol<F>>,
    pub(crate) sparse_omitted: Vec<Omitted>,
    pub(crate) coords_tmp: Vec<Elem<F>>,
    pub(crate) cw_tmp: Vec<Elem<F>>,
}

/// Full-projective `RationalCode` KV support (`n == |F| + 1`) realized via
/// [`RationalBridge`] and the support-disjoint divisor `G' = d P_inf - (h)`.
pub(crate) struct FullProjectiveKv<F: FieldBuffer> {
    bridge: RationalBridge<F>,
    decoder: gsc::KvDecoder<F>,
    scales: Vec<Elem<F>>,
    inv_scales: Vec<Elem<F>>,
}

pub(crate) struct FullProjectiveKvWorkspace<F: FieldBuffer> {
    kv_ws: gsc::Workspace<F>,
    raw_list: gsc::CandidateList<F>,
    permuted_dense: Vec<f32>,
    sparse_offsets: Vec<usize>,
    sparse_entries: Vec<SparseSymbol<F>>,
    sparse_omitted: Vec<Omitted>,
    coords_tmp: Vec<Elem<F>>,
    cw_tmp: Vec<Elem<F>>,
}

impl<F: FieldBuffer> FullProjectiveKv<F> {
    pub(crate) fn new(
        code: &RationalCode<F>,
        config: KvConfig,
        limits: Limits,
        _binary: bool,
    ) -> Result<Self, Error> {
        let bridge = code.to_evaluation_code(limits)?;
        let geom = build_curve_geometry(bridge.evaluation_code(), limits)?;
        let gs_cfg = config.to_gs_config(code.dimension());
        let decoder = gsc::KvDecoder::new(
            geom,
            gs_cfg,
            limits.to_gs_limits(),
            limits.to_funcfield_limits(),
        )
        .map_err(map_gs_error)?;
        let scales = bridge.multipliers().to_vec();
        let inv_scales = scales.iter().map(|v| v.inv()).collect();
        Ok(Self {
            bridge,
            decoder,
            scales,
            inv_scales,
        })
    }

    pub(crate) fn new_binary(
        code: &RationalCode<F>,
        config: KvConfig,
        limits: Limits,
    ) -> Result<Self, Error>
    where
        F: BinaryField,
    {
        let bridge = code.to_evaluation_code(limits)?;
        let geom = build_curve_geometry(bridge.evaluation_code(), limits)?;
        let gs_cfg = config.to_gs_config(code.dimension());
        let decoder = gsc::KvDecoder::new_binary(
            geom,
            gs_cfg,
            limits.to_gs_limits(),
            limits.to_funcfield_limits(),
        )
        .map_err(map_gs_error)?;
        let scales = bridge.multipliers().to_vec();
        let inv_scales = scales.iter().map(|v| v.inv()).collect();
        Ok(Self {
            bridge,
            decoder,
            scales,
            inv_scales,
        })
    }

    pub(crate) fn workspace(&self) -> Result<FullProjectiveKvWorkspace<F>, Error> {
        let n = self.scales.len();
        let k = self.bridge.rational_code().dimension();
        let kv_ws = self.decoder.workspace().map_err(map_gs_error)?;
        let raw_list = self.decoder.candidate_list().map_err(map_gs_error)?;
        Ok(FullProjectiveKvWorkspace {
            kv_ws,
            raw_list,
            permuted_dense: Vec::new(),
            sparse_offsets: try_vec_elem(0usize, n + 1, "full-proj kv sparse offsets")?,
            sparse_entries: Vec::new(),
            sparse_omitted: try_vec_elem(Omitted::Impossible, n, "full-proj kv sparse omitted")?,
            coords_tmp: try_vec_elem(Elem::<F>::ZERO, k, "full-proj kv coords")?,
            cw_tmp: try_vec_elem(Elem::<F>::ZERO, n, "full-proj kv codeword")?,
        })
    }

    pub(crate) fn decode_dense_into(
        &self,
        _code: &RationalCode<F>,
        input: QaryView<'_, F>,
        ws: &mut FullProjectiveKvWorkspace<F>,
        staged: &mut CandidateList<F>,
        order: CandidateOrder,
    ) -> Result<ListReport, Error> {
        let n = self.scales.len();
        let q = input.order();
        let total = checked_mul(n, q, "full-proj kv dense permuted")?;
        ensure_vec_len(
            &mut ws.permuted_dense,
            total,
            0.0f32,
            "full-proj kv dense permuted",
        )?;
        permute_dense_likelihoods(input, &self.scales, &mut ws.permuted_dense);
        let perm_view =
            QaryView::<F>::from_normalized(&ws.permuted_dense).map_err(map_softmetric_error)?;
        let rep = self
            .decoder
            .decode_into(perm_view, &mut ws.kv_ws, &mut ws.raw_list)
            .map_err(map_gs_error)?;
        self.commit_candidates(
            &ws.raw_list,
            &mut ws.coords_tmp,
            &mut ws.cw_tmp,
            staged,
            order,
        )?;
        Ok(ListReport::new(
            n,
            0,
            None,
            None,
            staged.len(),
            rep.certified_candidates(),
            0,
            rep.y_degree(),
            rep.effective_degree(),
        ))
    }

    pub(crate) fn decode_sparse_into(
        &self,
        _code: &RationalCode<F>,
        input: SparseView<'_, F>,
        ws: &mut FullProjectiveKvWorkspace<F>,
        staged: &mut CandidateList<F>,
        order: CandidateOrder,
    ) -> Result<ListReport, Error> {
        let n = self.scales.len();
        relabel_sparse_view(
            input,
            &self.inv_scales,
            &mut ws.sparse_offsets,
            &mut ws.sparse_entries,
            &mut ws.sparse_omitted,
        )?;
        let relabeled = SparseView::new(&ws.sparse_offsets, &ws.sparse_entries, &ws.sparse_omitted)
            .map_err(map_gs_error)?;
        let rep = self
            .decoder
            .decode_sparse_into(relabeled, &mut ws.kv_ws, &mut ws.raw_list)
            .map_err(map_gs_error)?;
        self.commit_candidates(
            &ws.raw_list,
            &mut ws.coords_tmp,
            &mut ws.cw_tmp,
            staged,
            order,
        )?;
        Ok(ListReport::new(
            n,
            0,
            None,
            None,
            staged.len(),
            rep.certified_candidates(),
            0,
            rep.y_degree(),
            rep.effective_degree(),
        ))
    }

    fn commit_candidates(
        &self,
        raw: &gsc::CandidateList<F>,
        coords_tmp: &mut [Elem<F>],
        cw_tmp: &mut [Elem<F>],
        staged: &mut CandidateList<F>,
        order: CandidateOrder,
    ) -> Result<(), Error> {
        staged.clear();
        for cand in raw.iter() {
            self.bridge
                .map_eval_message_into(cand.coordinates(), coords_tmp);
            for ((dst, &val), &s) in cw_tmp
                .iter_mut()
                .zip(cand.codeword().iter())
                .zip(self.scales.iter())
            {
                *dst = s * val;
            }
            staged.push_unchecked(
                coords_tmp,
                cw_tmp,
                CandidateMetrics::from_gs(cand.metrics()),
            )?;
        }
        staged.finalize(order);
        Ok(())
    }
}

fn permute_dense_likelihoods<F: FieldBuffer>(
    input: QaryView<'_, F>,
    scales: &[Elem<F>],
    out: &mut [f32],
) {
    let q = input.order();
    let src = input.as_slice();
    for (i, &scale) in scales.iter().enumerate() {
        let src_row = &src[i * q..(i + 1) * q];
        let dst_row = &mut out[i * q..(i + 1) * q];
        for (sym_idx, dst) in dst_row.iter_mut().enumerate().take(q) {
            let a = Elem::<F>::from_index(sym_idx as u128).expect("sym_idx < q");
            let mapped = (scale * a).to_index() as usize;
            *dst = src_row[mapped];
        }
    }
}

fn relabel_sparse_view<F: FieldBuffer>(
    input: SparseView<'_, F>,
    inv_scales: &[Elem<F>],
    offsets: &mut Vec<usize>,
    entries: &mut Vec<SparseSymbol<F>>,
    omitted: &mut Vec<Omitted>,
) -> Result<(), Error> {
    let n = inv_scales.len();
    let mut total_entries = 0usize;
    for i in 0..n {
        total_entries = total_entries
            .checked_add(input.row(i).expect("row index < n").len())
            .ok_or(Error::GeometryOverflow {
                resource: "curve kv sparse entries",
            })?;
    }
    let zero_sym = SparseSymbol {
        symbol: Elem::<F>::ZERO,
        log_likelihood: 0.0,
    };
    ensure_vec_len(offsets, n + 1, 0usize, "curve kv sparse offsets")?;
    ensure_vec_len(entries, total_entries, zero_sym, "curve kv sparse entries")?;
    ensure_vec_len(omitted, n, Omitted::Impossible, "curve kv sparse omitted")?;
    let mut cursor = 0usize;
    offsets[0] = 0;
    for (i, &inv_scale) in inv_scales.iter().enumerate() {
        let row = input.row(i).expect("row index < n");
        omitted[i] = input.omitted(i).expect("omitted index < n");
        for &s in row {
            entries[cursor] = SparseSymbol {
                symbol: s.symbol * inv_scale,
                log_likelihood: s.log_likelihood,
            };
            cursor += 1;
        }
        offsets[i + 1] = cursor;
    }
    Ok(())
}

fn curve_gs_inner<C: Code>(dec: &GsDecoder<C>) -> &CurveGsInner<C::Field>
where
    C::Field: FieldBuffer,
{
    match &dec.inner {
        GsDecoderInner::Curve(c) => c,
        GsDecoderInner::Rational(_) => unreachable!("curve GsDecoder always uses Curve inner"),
    }
}

fn curve_gs_inner_mut<C: Code>(dec: &mut GsDecoder<C>) -> &mut CurveGsInner<C::Field>
where
    C::Field: FieldBuffer,
{
    match &mut dec.inner {
        GsDecoderInner::Curve(c) => c,
        GsDecoderInner::Rational(_) => unreachable!("curve GsDecoder always uses Curve inner"),
    }
}

fn curve_kv_inner<C: Code>(dec: &KvDecoder<C>) -> &CurveKvInner<C::Field>
where
    C::Field: FieldBuffer,
{
    match &dec.inner {
        KvDecoderInner::Curve(c) => c,
        KvDecoderInner::Rational(_) => unreachable!("curve KvDecoder always uses Curve inner"),
    }
}

fn build_curve_gs_workspace<C: Code + Dimension>(
    dec: &GsDecoder<C>,
) -> Result<GsWorkspace<C::Field>, Error>
where
    C::Field: FieldBuffer,
{
    let n = dec.code.length();
    let k = dec.code.dimension();
    let inner = curve_gs_inner(dec);
    let gs_ws = inner.decoder.workspace().map_err(map_gs_error)?;
    let raw_list = inner.decoder.candidate_list().map_err(map_gs_error)?;
    let cap = inner.decoder.params().y_degree().max(1);
    let staged = CandidateList::with_capacity(cap, k, n)?;
    Ok(GsWorkspace {
        length: n,
        dimension: k,
        rational: None,
        curve: Some(CurveGsWorkspaceInner {
            gs_ws,
            raw_list,
            untwisted: try_vec_elem(Elem::<C::Field>::ZERO, n, "curve gs untwisted")?,
            coords_tmp: try_vec_elem(Elem::<C::Field>::ZERO, k, "curve gs coords")?,
            cw_tmp: try_vec_elem(Elem::<C::Field>::ZERO, n, "curve gs codeword")?,
        }),
        staged,
        _marker: PhantomData,
    })
}

fn build_curve_kv_workspace<C: Code + Dimension>(
    dec: &KvDecoder<C>,
) -> Result<KvWorkspace<C::Field>, Error>
where
    C::Field: FieldBuffer,
{
    let n = dec.code.length();
    let k = dec.code.dimension();
    let inner = curve_kv_inner(dec);
    let kv_ws = inner.decoder.workspace().map_err(map_gs_error)?;
    let raw_list = inner.decoder.candidate_list().map_err(map_gs_error)?;
    let cap = inner.limits.max_list_size().max(1);
    let staged = CandidateList::with_capacity(cap, k, n)?;
    // Pre-size dense permutation buffer for small fields when twist is present so
    // warmed differential KV runs with zero steady-state heap allocations!
    let permuted_dense = if inner.twist.is_some()
        && let Ok(q) = usize::try_from(<C::Field as fgf::Field>::ORDER)
        && q <= 4096
        && let Ok(total) = checked_mul(n, q, "curve kv dense permuted")
        && total * 4 <= inner.limits.max_workspace_bytes()
    {
        try_vec_elem(0.0f32, total, "curve kv dense permuted")?
    } else {
        Vec::new()
    };
    Ok(KvWorkspace {
        length: n,
        dimension: k,
        rational: None,
        curve: Some(CurveKvWorkspaceInner {
            kv_ws,
            raw_list,
            permuted_dense,
            sparse_offsets: try_vec_elem(0usize, n + 1, "curve kv sparse offsets")?,
            sparse_entries: Vec::new(),
            sparse_omitted: try_vec_elem(Omitted::Impossible, n, "curve kv sparse omitted")?,
            coords_tmp: try_vec_elem(Elem::<C::Field>::ZERO, k, "curve kv coords")?,
            cw_tmp: try_vec_elem(Elem::<C::Field>::ZERO, n, "curve kv codeword")?,
        }),
        staged,
        _marker: PhantomData,
    })
}

#[track_caller]
fn decode_curve_gs_into<C: Code + Dimension>(
    dec: &GsDecoder<C>,
    received: &[Elem<C::Field>],
    erasures: &[usize],
    workspace: &mut GsWorkspace<C::Field>,
    output: &mut CandidateList<C::Field>,
) -> Result<ListReport, Error>
where
    C::Field: FieldBuffer,
{
    let n = dec.code.length();
    let k = dec.code.dimension();
    assert_eq!(
        received.len(),
        n,
        "GsDecoder::decode_erasures_into: received length {} != code length {n}",
        received.len()
    );
    assert!(
        workspace.length == n && workspace.dimension == k,
        "GsDecoder::decode_erasures_into: workspace geometry ({}, {}) != ({n}, {k})",
        workspace.length,
        workspace.dimension
    );
    output.assert_geometry("GsDecoder::decode_erasures_into", k, n);

    let inner = curve_gs_inner(dec);
    let cws = workspace
        .curve
        .as_mut()
        .expect("GsDecoder::decode_erasures_into: workspace not prepared for curve code");

    let input_slice: &[Elem<C::Field>] = if let Some(twist) = &inner.twist {
        for ((dst, &y), &inv_r) in cws
            .untwisted
            .iter_mut()
            .zip(received.iter())
            .zip(twist.inv_scales.iter())
        {
            *dst = y * inv_r;
        }
        &cws.untwisted
    } else {
        received
    };

    let rep = if erasures.is_empty() {
        inner
            .decoder
            .decode_into(input_slice, &mut cws.gs_ws, &mut cws.raw_list)
            .map_err(map_gs_error)?
    } else {
        inner
            .decoder
            .decode_erasures_into(input_slice, erasures, &mut cws.gs_ws, &mut cws.raw_list)
            .map_err(map_gs_error)?
    };

    workspace.staged.clear();
    if let Some(twist) = &inner.twist {
        for cand in cws.raw_list.iter() {
            for ((dst, &val), &r) in cws
                .cw_tmp
                .iter_mut()
                .zip(cand.codeword().iter())
                .zip(twist.scales.iter())
            {
                *dst = r * val;
            }
            // Unique RREF coordinates on `I_lex` equal `cw[I_lex[j]]`!
            for (dst, &coord) in cws.coords_tmp.iter_mut().zip(twist.diff_info_set.iter()) {
                *dst = cws.cw_tmp[coord];
            }
            workspace.staged.push_unchecked(
                &cws.coords_tmp,
                &cws.cw_tmp,
                CandidateMetrics::from_gs(cand.metrics()),
            )?;
        }
    } else {
        for cand in cws.raw_list.iter() {
            workspace.staged.push_unchecked(
                cand.coordinates(),
                cand.codeword(),
                CandidateMetrics::from_gs(cand.metrics()),
            )?;
        }
    }
    workspace.staged.finalize(dec.order);
    output.copy_from_staged(&workspace.staged)?;

    let s = inner.decoder.params().multiplicity();
    let eff_radius = if erasures.is_empty() {
        inner.requested_radius
    } else {
        rep.active()
            .saturating_sub(rep.bounds().degree_bound() / s + 1)
            .min(inner.requested_radius)
    };
    Ok(ListReport::new(
        rep.active(),
        rep.erasures(),
        Some(inner.requested_radius),
        Some(eff_radius),
        output.len(),
        rep.certified_candidates(),
        s,
        rep.y_degree(),
        rep.effective_degree(),
    ))
}

#[track_caller]
fn decode_curve_kv_dense_into<C: Code + Dimension>(
    dec: &KvDecoder<C>,
    input: QaryView<'_, C::Field>,
    workspace: &mut KvWorkspace<C::Field>,
    output: &mut CandidateList<C::Field>,
) -> Result<ListReport, Error>
where
    C::Field: FieldBuffer,
{
    let n = dec.code.length();
    let k = dec.code.dimension();
    assert_eq!(
        input.rows(),
        n,
        "KvDecoder::decode_into: row count {} != code length {n}",
        input.rows()
    );
    assert!(
        workspace.length == n && workspace.dimension == k,
        "KvDecoder::decode_into: workspace geometry ({}, {}) != ({n}, {k})",
        workspace.length,
        workspace.dimension
    );
    output.assert_geometry("KvDecoder::decode_into", k, n);

    let inner = curve_kv_inner(dec);
    let cws = workspace
        .curve
        .as_mut()
        .expect("KvDecoder::decode_into: workspace not prepared for curve code");

    let rep = if let Some(twist) = &inner.twist {
        let q = input.order();
        let total = checked_mul(n, q, "curve kv dense permuted")?;
        ensure_vec_len(
            &mut cws.permuted_dense,
            total,
            0.0f32,
            "curve kv dense permuted",
        )?;
        permute_dense_likelihoods(input, &twist.scales, &mut cws.permuted_dense);
        let perm_view = QaryView::<C::Field>::from_normalized(&cws.permuted_dense)
            .map_err(map_softmetric_error)?;
        inner
            .decoder
            .decode_into(perm_view, &mut cws.kv_ws, &mut cws.raw_list)
            .map_err(map_gs_error)?
    } else {
        inner
            .decoder
            .decode_into(input, &mut cws.kv_ws, &mut cws.raw_list)
            .map_err(map_gs_error)?
    };

    workspace.staged.clear();
    if let Some(twist) = &inner.twist {
        for cand in cws.raw_list.iter() {
            for ((dst, &val), &r) in cws
                .cw_tmp
                .iter_mut()
                .zip(cand.codeword().iter())
                .zip(twist.scales.iter())
            {
                *dst = r * val;
            }
            for (dst, &coord) in cws.coords_tmp.iter_mut().zip(twist.diff_info_set.iter()) {
                *dst = cws.cw_tmp[coord];
            }
            workspace.staged.push_unchecked(
                &cws.coords_tmp,
                &cws.cw_tmp,
                CandidateMetrics::from_gs(cand.metrics()),
            )?;
        }
    } else {
        for cand in cws.raw_list.iter() {
            workspace.staged.push_unchecked(
                cand.coordinates(),
                cand.codeword(),
                CandidateMetrics::from_gs(cand.metrics()),
            )?;
        }
    }
    workspace.staged.finalize(dec.order);
    output.copy_from_staged(&workspace.staged)?;
    Ok(ListReport::new(
        rep.active(),
        rep.erasures(),
        None,
        None,
        output.len(),
        rep.certified_candidates(),
        0,
        rep.y_degree(),
        rep.effective_degree(),
    ))
}

#[track_caller]
fn decode_curve_kv_sparse_into<C: Code + Dimension>(
    dec: &KvDecoder<C>,
    input: SparseView<'_, C::Field>,
    workspace: &mut KvWorkspace<C::Field>,
    output: &mut CandidateList<C::Field>,
) -> Result<ListReport, Error>
where
    C::Field: FieldBuffer,
{
    let n = dec.code.length();
    let k = dec.code.dimension();
    assert_eq!(
        input.rows(),
        n,
        "KvDecoder::decode_sparse_into: row count {} != code length {n}",
        input.rows()
    );
    assert!(
        workspace.length == n && workspace.dimension == k,
        "KvDecoder::decode_sparse_into: workspace geometry ({}, {}) != ({n}, {k})",
        workspace.length,
        workspace.dimension
    );
    output.assert_geometry("KvDecoder::decode_sparse_into", k, n);

    let inner = curve_kv_inner(dec);
    let cws = workspace
        .curve
        .as_mut()
        .expect("KvDecoder::decode_sparse_into: workspace not prepared for curve code");

    let rep = if let Some(twist) = &inner.twist {
        relabel_sparse_view(
            input,
            &twist.inv_scales,
            &mut cws.sparse_offsets,
            &mut cws.sparse_entries,
            &mut cws.sparse_omitted,
        )?;
        let relabeled = SparseView::new(
            &cws.sparse_offsets,
            &cws.sparse_entries,
            &cws.sparse_omitted,
        )
        .map_err(map_gs_error)?;
        inner
            .decoder
            .decode_sparse_into(relabeled, &mut cws.kv_ws, &mut cws.raw_list)
            .map_err(map_gs_error)?
    } else {
        inner
            .decoder
            .decode_sparse_into(input, &mut cws.kv_ws, &mut cws.raw_list)
            .map_err(map_gs_error)?
    };

    workspace.staged.clear();
    if let Some(twist) = &inner.twist {
        for cand in cws.raw_list.iter() {
            for ((dst, &val), &r) in cws
                .cw_tmp
                .iter_mut()
                .zip(cand.codeword().iter())
                .zip(twist.scales.iter())
            {
                *dst = r * val;
            }
            for (dst, &coord) in cws.coords_tmp.iter_mut().zip(twist.diff_info_set.iter()) {
                *dst = cws.cw_tmp[coord];
            }
            workspace.staged.push_unchecked(
                &cws.coords_tmp,
                &cws.cw_tmp,
                CandidateMetrics::from_gs(cand.metrics()),
            )?;
        }
    } else {
        for cand in cws.raw_list.iter() {
            workspace.staged.push_unchecked(
                cand.coordinates(),
                cand.codeword(),
                CandidateMetrics::from_gs(cand.metrics()),
            )?;
        }
    }
    workspace.staged.finalize(dec.order);
    output.copy_from_staged(&workspace.staged)?;
    Ok(ListReport::new(
        rep.active(),
        rep.erasures(),
        None,
        None,
        output.len(),
        rep.certified_candidates(),
        0,
        rep.y_degree(),
        rep.effective_degree(),
    ))
}

fn build_diff_twist<F: FieldBuffer>(
    code: &DifferentialCode<F>,
    rep: &ResidueRepresentation<F>,
) -> CurveTwist<F> {
    let scales = rep.scales().to_vec();
    let inv_scales = scales.iter().map(|r| r.inv()).collect();
    CurveTwist {
        scales,
        inv_scales,
        diff_info_set: code.default_information_set(),
    }
}

// ── GsDecoder<EvaluationCode<F>> ────────────────────────────────────────────

impl<F: FieldBuffer> GsDecoder<EvaluationCode<F>> {
    /// Construct a curve Guruswami–Sudan list decoder for primal `EvaluationCode`
    /// at Hamming radius `radius`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::NoDecodingRadius`], [`Error::NonInjectiveEvaluation`],
    /// [`Error::NoFeasibleParameters`], or resource errors under `limits`.
    pub fn for_evaluation(
        code: EvaluationCode<F>,
        radius: usize,
        limits: Limits,
    ) -> Result<Self, Error> {
        let geom = build_curve_geometry(&code, limits)?;
        let params =
            gsc::HardParams::search(&geom, radius, limits.to_gs_limits()).map_err(map_gs_error)?;
        let decoder = gsc::GsDecoder::new(
            geom,
            params,
            limits.to_gs_limits(),
            limits.to_funcfield_limits(),
        )
        .map_err(map_gs_error)?;
        Ok(Self {
            code,
            inner: GsDecoderInner::Curve(Box::new(CurveGsInner {
                decoder,
                twist: None,
                requested_radius: radius,
            })),
            selection: Selection::WithinRadius,
            order: CandidateOrder::Canonical,
        })
    }

    /// Construct a binary-field-accelerated curve GS list decoder for `EvaluationCode`.
    ///
    /// # Errors
    ///
    /// Same as [`Self::for_evaluation`].
    pub fn for_evaluation_binary(
        code: EvaluationCode<F>,
        radius: usize,
        limits: Limits,
    ) -> Result<Self, Error>
    where
        F: BinaryField,
    {
        let geom = build_curve_geometry(&code, limits)?;
        let params =
            gsc::HardParams::search(&geom, radius, limits.to_gs_limits()).map_err(map_gs_error)?;
        let decoder = gsc::GsDecoder::new_binary(
            geom,
            params,
            limits.to_gs_limits(),
            limits.to_funcfield_limits(),
        )
        .map_err(map_gs_error)?;
        Ok(Self {
            code,
            inner: GsDecoderInner::Curve(Box::new(CurveGsInner {
                decoder,
                twist: None,
                requested_radius: radius,
            })),
            selection: Selection::WithinRadius,
            order: CandidateOrder::Canonical,
        })
    }

    /// Construct a curve GS list decoder for `EvaluationCode` with an explicit
    /// interpolation divisor `target_divisor` and [`HardParams`].
    ///
    /// # Errors
    ///
    /// Returns [`Error::NoDecodingRadius`], [`Error::NonInjectiveEvaluation`],
    /// [`Error::UnsupportedGeometry`], [`Error::NoFeasibleParameters`], or
    /// resource errors under `limits`.
    ///
    /// # Panics
    ///
    /// Panics if `target_divisor` belongs to a different function field (`E3`).
    #[track_caller]
    pub fn for_evaluation_with_divisor(
        code: EvaluationCode<F>,
        target_divisor: Divisor<F>,
        params: HardParams,
        limits: Limits,
    ) -> Result<Self, Error> {
        assert!(
            code.field().owns_divisor(&target_divisor),
            "GsDecoder::for_evaluation_with_divisor: target_divisor belongs to a different function field"
        );
        let geom = build_curve_geometry(&code, limits)?;
        let hp = params.to_gs(&geom, limits)?;
        let decoder = gsc::GsDecoder::with_divisor(
            geom,
            target_divisor,
            hp,
            limits.to_gs_limits(),
            limits.to_funcfield_limits(),
        )
        .map_err(map_gs_error)?;
        Ok(Self {
            code,
            inner: GsDecoderInner::Curve(Box::new(CurveGsInner {
                decoder,
                twist: None,
                requested_radius: params.radius(),
            })),
            selection: Selection::WithinRadius,
            order: CandidateOrder::Canonical,
        })
    }

    /// Binary-field-accelerated variant of [`Self::for_evaluation_with_divisor`].
    ///
    /// # Errors
    ///
    /// Same as [`Self::for_evaluation_with_divisor`].
    ///
    /// # Panics
    ///
    /// Panics if `target_divisor` belongs to a different function field (`E3`).
    #[track_caller]
    pub fn for_evaluation_with_divisor_binary(
        code: EvaluationCode<F>,
        target_divisor: Divisor<F>,
        params: HardParams,
        limits: Limits,
    ) -> Result<Self, Error>
    where
        F: BinaryField,
    {
        assert!(
            code.field().owns_divisor(&target_divisor),
            "GsDecoder::for_evaluation_with_divisor_binary: target_divisor belongs to a different function field"
        );
        let geom = build_curve_geometry(&code, limits)?;
        let hp = params.to_gs(&geom, limits)?;
        let decoder = gsc::GsDecoder::with_divisor_binary(
            geom,
            target_divisor,
            hp,
            limits.to_gs_limits(),
            limits.to_funcfield_limits(),
        )
        .map_err(map_gs_error)?;
        Ok(Self {
            code,
            inner: GsDecoderInner::Curve(Box::new(CurveGsInner {
                decoder,
                twist: None,
                requested_radius: params.radius(),
            })),
            selection: Selection::WithinRadius,
            order: CandidateOrder::Canonical,
        })
    }

    /// Configure candidate acceptance filter.
    #[must_use]
    pub fn with_selection(mut self, selection: Selection) -> Self {
        self.selection = selection;
        let inner = curve_gs_inner_mut(&mut self);
        inner.decoder = inner.decoder.clone().with_selection(selection.to_gs());
        self
    }

    /// Configure deterministic output ordering.
    #[must_use]
    pub fn with_order(mut self, order: CandidateOrder) -> Self {
        self.order = order;
        let inner = curve_gs_inner_mut(&mut self);
        inner.decoder = inner
            .decoder
            .clone()
            .with_candidate_order(order.to_gs_hard());
        self
    }

    /// Requested Hamming decoding radius.
    #[must_use]
    pub fn radius(&self) -> usize {
        curve_gs_inner(self).requested_radius
    }

    /// Allocate a pre-warmed reusable [`GsWorkspace`].
    ///
    /// # Errors
    ///
    /// Returns [`Error::GeometryOverflow`] or [`Error::ReserveFailed`].
    pub fn workspace(&self) -> Result<GsWorkspace<F>, Error> {
        build_curve_gs_workspace(self)
    }

    /// Allocate a compatible reusable [`CandidateList`].
    ///
    /// # Errors
    ///
    /// Returns [`Error::GeometryOverflow`] or [`Error::ReserveFailed`].
    pub fn candidate_list(&self) -> Result<CandidateList<F>, Error> {
        let cap = curve_gs_inner(self).decoder.params().y_degree().max(1);
        CandidateList::with_capacity(cap, self.code.dimension(), self.code.length())
    }

    /// Hard-decision GS list decode `received` into `output`.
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
        decode_curve_gs_into(self, received, &[], workspace, output)
    }

    /// Hard-decision GS list decode `received` with `erasures` into `output`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InsufficientRank`], [`Error::NoFeasibleParameters`],
    /// [`Error::ResourceLimit`], [`Error::ReserveFailed`], or
    /// [`Error::GeometryOverflow`].
    ///
    /// # Panics
    ///
    /// Panics on mismatched lengths, invalid erasures, or incompatible
    /// workspace/output (`E3`).
    #[track_caller]
    pub fn decode_erasures_into(
        &self,
        received: &[Elem<F>],
        erasures: &[usize],
        workspace: &mut GsWorkspace<F>,
        output: &mut CandidateList<F>,
    ) -> Result<ListReport, Error> {
        decode_curve_gs_into(self, received, erasures, workspace, output)
    }

    /// Sequentially list-decode a batch of received words reusing `workspace`.
    ///
    /// # Panics
    ///
    /// Panics on mismatched batch counts or geometries (`E3`).
    #[track_caller]
    pub fn decode_batch_into(
        &self,
        received: &[&[Elem<F>]],
        workspace: &mut GsWorkspace<F>,
        outputs: &mut [CandidateList<F>],
    ) -> Vec<Result<ListReport, Error>> {
        validate_gs_batch_preflight(
            "GsDecoder::decode_batch_into",
            &self.code,
            received,
            outputs,
        );
        received
            .iter()
            .zip(outputs.iter_mut())
            .map(|(w, out)| self.decode_into(w, workspace, out))
            .collect()
    }

    /// Parallel Rayon batch list-decoding with one workspace per frame.
    ///
    /// # Panics
    ///
    /// Panics on mismatched batch counts or geometries (`E3`).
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
        validate_gs_batch_par_preflight(
            "GsDecoder::decode_batch_par_into",
            &self.code,
            received,
            workspaces,
            outputs,
        );
        received
            .par_iter()
            .zip(workspaces.par_iter_mut())
            .zip(outputs.par_iter_mut())
            .map(|((w, ws), out)| self.decode_into(w, ws, out))
            .collect()
    }
}

// ── GsDecoder<DifferentialCode<F>> ──────────────────────────────────────────

impl<F: FieldBuffer> GsDecoder<DifferentialCode<F>> {
    /// Construct a curve GS list decoder for dual `DifferentialCode` `C_Ω(D, G)`
    /// via automatic [`ResidueRepresentation`] preparation.
    ///
    /// # Errors
    ///
    /// Returns [`Error::NoDecodingRadius`], [`Error::DifferentialUnavailable`],
    /// [`Error::NonInjectiveEvaluation`], [`Error::NoFeasibleParameters`], or
    /// resource errors under `limits`.
    pub fn for_differential(
        code: DifferentialCode<F>,
        radius: usize,
        limits: Limits,
    ) -> Result<Self, Error> {
        let rep = code.residue_representation(limits)?;
        Self::from_residue_rep(code, &rep, radius, limits)
    }

    /// Binary-field-accelerated variant of [`Self::for_differential`].
    ///
    /// # Errors
    ///
    /// Same as [`Self::for_differential`].
    pub fn for_differential_binary(
        code: DifferentialCode<F>,
        radius: usize,
        limits: Limits,
    ) -> Result<Self, Error>
    where
        F: BinaryField,
    {
        let rep = code.residue_representation(limits)?;
        Self::from_residue_rep_binary(code, &rep, radius, limits)
    }

    /// Construct a curve GS list decoder for `C_Ω(D, G)` using a caller-supplied
    /// [`SimplePoleDifferential`] witness.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DifferentialUnavailable`], [`Error::NoDecodingRadius`],
    /// [`Error::NonInjectiveEvaluation`], [`Error::NoFeasibleParameters`], or
    /// resource errors under `limits`.
    ///
    /// # Panics
    ///
    /// Panics if `witness` belongs to a different function field (`E3`).
    #[track_caller]
    pub fn for_differential_with_witness(
        code: DifferentialCode<F>,
        witness: SimplePoleDifferential<F>,
        radius: usize,
        limits: Limits,
    ) -> Result<Self, Error> {
        let rep = code.residue_representation_with(witness, limits)?;
        Self::from_residue_rep(code, &rep, radius, limits)
    }

    /// Binary-field-accelerated variant of [`Self::for_differential_with_witness`].
    ///
    /// # Errors
    ///
    /// Same as [`Self::for_differential_with_witness`].
    ///
    /// # Panics
    ///
    /// Panics if `witness` belongs to a different function field (`E3`).
    #[track_caller]
    pub fn for_differential_with_witness_binary(
        code: DifferentialCode<F>,
        witness: SimplePoleDifferential<F>,
        radius: usize,
        limits: Limits,
    ) -> Result<Self, Error>
    where
        F: BinaryField,
    {
        let rep = code.residue_representation_with(witness, limits)?;
        Self::from_residue_rep_binary(code, &rep, radius, limits)
    }

    fn from_residue_rep(
        code: DifferentialCode<F>,
        rep: &ResidueRepresentation<F>,
        radius: usize,
        limits: Limits,
    ) -> Result<Self, Error> {
        let geom = build_curve_geometry(rep.primal(), limits)?;
        let params =
            gsc::HardParams::search(&geom, radius, limits.to_gs_limits()).map_err(map_gs_error)?;
        let decoder = gsc::GsDecoder::new(
            geom,
            params,
            limits.to_gs_limits(),
            limits.to_funcfield_limits(),
        )
        .map_err(map_gs_error)?;
        let twist = build_diff_twist(&code, rep);
        Ok(Self {
            code,
            inner: GsDecoderInner::Curve(Box::new(CurveGsInner {
                decoder,
                twist: Some(twist),
                requested_radius: radius,
            })),
            selection: Selection::WithinRadius,
            order: CandidateOrder::Canonical,
        })
    }

    fn from_residue_rep_binary(
        code: DifferentialCode<F>,
        rep: &ResidueRepresentation<F>,
        radius: usize,
        limits: Limits,
    ) -> Result<Self, Error>
    where
        F: BinaryField,
    {
        let geom = build_curve_geometry(rep.primal(), limits)?;
        let params =
            gsc::HardParams::search(&geom, radius, limits.to_gs_limits()).map_err(map_gs_error)?;
        let decoder = gsc::GsDecoder::new_binary(
            geom,
            params,
            limits.to_gs_limits(),
            limits.to_funcfield_limits(),
        )
        .map_err(map_gs_error)?;
        let twist = build_diff_twist(&code, rep);
        Ok(Self {
            code,
            inner: GsDecoderInner::Curve(Box::new(CurveGsInner {
                decoder,
                twist: Some(twist),
                requested_radius: radius,
            })),
            selection: Selection::WithinRadius,
            order: CandidateOrder::Canonical,
        })
    }

    /// Configure candidate acceptance filter.
    #[must_use]
    pub fn with_selection(mut self, selection: Selection) -> Self {
        self.selection = selection;
        let inner = curve_gs_inner_mut(&mut self);
        inner.decoder = inner.decoder.clone().with_selection(selection.to_gs());
        self
    }

    /// Configure deterministic output ordering.
    #[must_use]
    pub fn with_order(mut self, order: CandidateOrder) -> Self {
        self.order = order;
        let inner = curve_gs_inner_mut(&mut self);
        inner.decoder = inner
            .decoder
            .clone()
            .with_candidate_order(order.to_gs_hard());
        self
    }

    /// Requested Hamming decoding radius.
    #[must_use]
    pub fn radius(&self) -> usize {
        curve_gs_inner(self).requested_radius
    }

    /// Allocate a pre-warmed reusable [`GsWorkspace`].
    ///
    /// # Errors
    ///
    /// Returns [`Error::GeometryOverflow`] or [`Error::ReserveFailed`].
    pub fn workspace(&self) -> Result<GsWorkspace<F>, Error> {
        build_curve_gs_workspace(self)
    }

    /// Allocate a compatible reusable [`CandidateList`].
    ///
    /// # Errors
    ///
    /// Returns [`Error::GeometryOverflow`] or [`Error::ReserveFailed`].
    pub fn candidate_list(&self) -> Result<CandidateList<F>, Error> {
        let cap = curve_gs_inner(self).decoder.params().y_degree().max(1);
        CandidateList::with_capacity(cap, self.code.dimension(), self.code.length())
    }

    /// Hard-decision GS list decode `received` into `output`.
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
        decode_curve_gs_into(self, received, &[], workspace, output)
    }

    /// Hard-decision GS list decode `received` with `erasures` into `output`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InsufficientRank`], [`Error::NoFeasibleParameters`],
    /// [`Error::ResourceLimit`], [`Error::ReserveFailed`], or
    /// [`Error::GeometryOverflow`].
    ///
    /// # Panics
    ///
    /// Panics on mismatched lengths, invalid erasures, or incompatible
    /// workspace/output (`E3`).
    #[track_caller]
    pub fn decode_erasures_into(
        &self,
        received: &[Elem<F>],
        erasures: &[usize],
        workspace: &mut GsWorkspace<F>,
        output: &mut CandidateList<F>,
    ) -> Result<ListReport, Error> {
        decode_curve_gs_into(self, received, erasures, workspace, output)
    }

    /// Sequentially list-decode a batch of received words reusing `workspace`.
    ///
    /// # Panics
    ///
    /// Panics on mismatched batch counts or geometries (`E3`).
    #[track_caller]
    pub fn decode_batch_into(
        &self,
        received: &[&[Elem<F>]],
        workspace: &mut GsWorkspace<F>,
        outputs: &mut [CandidateList<F>],
    ) -> Vec<Result<ListReport, Error>> {
        validate_gs_batch_preflight(
            "GsDecoder::decode_batch_into",
            &self.code,
            received,
            outputs,
        );
        received
            .iter()
            .zip(outputs.iter_mut())
            .map(|(w, out)| self.decode_into(w, workspace, out))
            .collect()
    }

    /// Parallel Rayon batch list-decoding with one workspace per frame.
    ///
    /// # Panics
    ///
    /// Panics on mismatched batch counts or geometries (`E3`).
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
        validate_gs_batch_par_preflight(
            "GsDecoder::decode_batch_par_into",
            &self.code,
            received,
            workspaces,
            outputs,
        );
        received
            .par_iter()
            .zip(workspaces.par_iter_mut())
            .zip(outputs.par_iter_mut())
            .map(|((w, ws), out)| self.decode_into(w, ws, out))
            .collect()
    }
}

// ── KvDecoder<EvaluationCode<F>> ────────────────────────────────────────────

impl<F: FieldBuffer> KvDecoder<EvaluationCode<F>> {
    /// Construct a curve Kötter–Vardy soft list decoder for primal `EvaluationCode`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::NoDecodingRadius`], [`Error::NonInjectiveEvaluation`],
    /// [`Error::ResourceLimit`], [`Error::ReserveFailed`], or
    /// [`Error::GeometryOverflow`].
    pub fn for_evaluation(
        code: EvaluationCode<F>,
        config: KvConfig,
        limits: Limits,
    ) -> Result<Self, Error> {
        let geom = build_curve_geometry(&code, limits)?;
        let gs_cfg = config.to_gs_config(code.dimension());
        let decoder = gsc::KvDecoder::new(
            geom,
            gs_cfg,
            limits.to_gs_limits(),
            limits.to_funcfield_limits(),
        )
        .map_err(map_gs_error)?;
        Ok(Self {
            code,
            inner: KvDecoderInner::Curve(Box::new(CurveKvInner {
                decoder,
                twist: None,
                limits,
            })),
            config,
            order: CandidateOrder::BestFirst,
        })
    }

    /// Binary-field-accelerated variant of [`Self::for_evaluation`].
    ///
    /// # Errors
    ///
    /// Same as [`Self::for_evaluation`].
    pub fn for_evaluation_binary(
        code: EvaluationCode<F>,
        config: KvConfig,
        limits: Limits,
    ) -> Result<Self, Error>
    where
        F: BinaryField,
    {
        let geom = build_curve_geometry(&code, limits)?;
        let gs_cfg = config.to_gs_config(code.dimension());
        let decoder = gsc::KvDecoder::new_binary(
            geom,
            gs_cfg,
            limits.to_gs_limits(),
            limits.to_funcfield_limits(),
        )
        .map_err(map_gs_error)?;
        Ok(Self {
            code,
            inner: KvDecoderInner::Curve(Box::new(CurveKvInner {
                decoder,
                twist: None,
                limits,
            })),
            config,
            order: CandidateOrder::BestFirst,
        })
    }

    /// Configure deterministic output ordering.
    #[must_use]
    pub const fn with_order(mut self, order: CandidateOrder) -> Self {
        self.order = order;
        self
    }

    /// Allocate a pre-warmed reusable [`KvWorkspace`].
    ///
    /// # Errors
    ///
    /// Returns [`Error::GeometryOverflow`] or [`Error::ReserveFailed`].
    pub fn workspace(&self) -> Result<KvWorkspace<F>, Error> {
        build_curve_kv_workspace(self)
    }

    /// Allocate a compatible reusable [`CandidateList`].
    ///
    /// # Errors
    ///
    /// Returns [`Error::GeometryOverflow`] or [`Error::ReserveFailed`].
    pub fn candidate_list(&self) -> Result<CandidateList<F>, Error> {
        let cap = curve_kv_inner(self).limits.max_list_size().max(1);
        CandidateList::with_capacity(cap, self.code.dimension(), self.code.length())
    }

    /// Soft-decision KV list decode from dense [`QaryView`].
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidReliability`], [`Error::NoFeasibleParameters`],
    /// [`Error::ResourceLimit`], [`Error::ReserveFailed`], or
    /// [`Error::GeometryOverflow`].
    ///
    /// # Panics
    ///
    /// Panics on mismatched row count or workspace/output geometry (`E3`).
    #[track_caller]
    pub fn decode_into(
        &self,
        input: QaryView<'_, F>,
        workspace: &mut KvWorkspace<F>,
        output: &mut CandidateList<F>,
    ) -> Result<ListReport, Error> {
        decode_curve_kv_dense_into(self, input, workspace, output)
    }

    /// Soft-decision KV list decode from sparse [`SparseView`] without densification.
    ///
    /// # Errors
    ///
    /// Same as [`Self::decode_into`].
    ///
    /// # Panics
    ///
    /// Panics on mismatched row count or workspace/output geometry (`E3`).
    #[track_caller]
    pub fn decode_sparse_into(
        &self,
        input: SparseView<'_, F>,
        workspace: &mut KvWorkspace<F>,
        output: &mut CandidateList<F>,
    ) -> Result<ListReport, Error> {
        decode_curve_kv_sparse_into(self, input, workspace, output)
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
        validate_kv_batch_preflight("KvDecoder::decode_batch_into", &self.code, inputs, outputs);
        inputs
            .iter()
            .zip(outputs.iter_mut())
            .map(|(&v, out)| self.decode_into(v, workspace, out))
            .collect()
    }

    /// Parallel Rayon batch KV decoding over dense [`QaryView`] frames.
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
        validate_kv_batch_par_preflight(
            "KvDecoder::decode_batch_par_into",
            &self.code,
            inputs,
            workspaces,
            outputs,
        );
        inputs
            .par_iter()
            .zip(workspaces.par_iter_mut())
            .zip(outputs.par_iter_mut())
            .map(|((&v, ws), out)| self.decode_into(v, ws, out))
            .collect()
    }
}

// ── KvDecoder<DifferentialCode<F>> ──────────────────────────────────────────

impl<F: FieldBuffer> KvDecoder<DifferentialCode<F>> {
    /// Construct a curve Kötter–Vardy soft list decoder for dual
    /// `DifferentialCode` `C_Ω(D, G)` via automatic [`ResidueRepresentation`].
    ///
    /// # Errors
    ///
    /// Returns [`Error::DifferentialUnavailable`], [`Error::NoDecodingRadius`],
    /// [`Error::NonInjectiveEvaluation`], or resource errors under `limits`.
    pub fn for_differential(
        code: DifferentialCode<F>,
        config: KvConfig,
        limits: Limits,
    ) -> Result<Self, Error> {
        let rep = code.residue_representation(limits)?;
        Self::from_residue_rep(code, &rep, config, limits)
    }

    /// Binary-field-accelerated variant of [`Self::for_differential`].
    ///
    /// # Errors
    ///
    /// Same as [`Self::for_differential`].
    pub fn for_differential_binary(
        code: DifferentialCode<F>,
        config: KvConfig,
        limits: Limits,
    ) -> Result<Self, Error>
    where
        F: BinaryField,
    {
        let rep = code.residue_representation(limits)?;
        Self::from_residue_rep_binary(code, &rep, config, limits)
    }

    /// Construct a curve KV soft list decoder for `C_Ω(D, G)` using a
    /// caller-supplied [`SimplePoleDifferential`] witness.
    ///
    /// # Errors
    ///
    /// Same as [`Self::for_differential`].
    ///
    /// # Panics
    ///
    /// Panics if `witness` belongs to a different function field (`E3`).
    #[track_caller]
    pub fn for_differential_with_witness(
        code: DifferentialCode<F>,
        witness: SimplePoleDifferential<F>,
        config: KvConfig,
        limits: Limits,
    ) -> Result<Self, Error> {
        let rep = code.residue_representation_with(witness, limits)?;
        Self::from_residue_rep(code, &rep, config, limits)
    }

    /// Binary-field-accelerated variant of [`Self::for_differential_with_witness`].
    ///
    /// # Errors
    ///
    /// Same as [`Self::for_differential_with_witness`].
    ///
    /// # Panics
    ///
    /// Panics if `witness` belongs to a different function field (`E3`).
    #[track_caller]
    pub fn for_differential_with_witness_binary(
        code: DifferentialCode<F>,
        witness: SimplePoleDifferential<F>,
        config: KvConfig,
        limits: Limits,
    ) -> Result<Self, Error>
    where
        F: BinaryField,
    {
        let rep = code.residue_representation_with(witness, limits)?;
        Self::from_residue_rep_binary(code, &rep, config, limits)
    }

    fn from_residue_rep(
        code: DifferentialCode<F>,
        rep: &ResidueRepresentation<F>,
        config: KvConfig,
        limits: Limits,
    ) -> Result<Self, Error> {
        let geom = build_curve_geometry(rep.primal(), limits)?;
        let gs_cfg = config.to_gs_config(code.dimension());
        let decoder = gsc::KvDecoder::new(
            geom,
            gs_cfg,
            limits.to_gs_limits(),
            limits.to_funcfield_limits(),
        )
        .map_err(map_gs_error)?;
        let twist = build_diff_twist(&code, rep);
        Ok(Self {
            code,
            inner: KvDecoderInner::Curve(Box::new(CurveKvInner {
                decoder,
                twist: Some(twist),
                limits,
            })),
            config,
            order: CandidateOrder::BestFirst,
        })
    }

    fn from_residue_rep_binary(
        code: DifferentialCode<F>,
        rep: &ResidueRepresentation<F>,
        config: KvConfig,
        limits: Limits,
    ) -> Result<Self, Error>
    where
        F: BinaryField,
    {
        let geom = build_curve_geometry(rep.primal(), limits)?;
        let gs_cfg = config.to_gs_config(code.dimension());
        let decoder = gsc::KvDecoder::new_binary(
            geom,
            gs_cfg,
            limits.to_gs_limits(),
            limits.to_funcfield_limits(),
        )
        .map_err(map_gs_error)?;
        let twist = build_diff_twist(&code, rep);
        Ok(Self {
            code,
            inner: KvDecoderInner::Curve(Box::new(CurveKvInner {
                decoder,
                twist: Some(twist),
                limits,
            })),
            config,
            order: CandidateOrder::BestFirst,
        })
    }

    /// Configure deterministic output ordering.
    #[must_use]
    pub const fn with_order(mut self, order: CandidateOrder) -> Self {
        self.order = order;
        self
    }

    /// Allocate a pre-warmed reusable [`KvWorkspace`].
    ///
    /// # Errors
    ///
    /// Returns [`Error::GeometryOverflow`] or [`Error::ReserveFailed`].
    pub fn workspace(&self) -> Result<KvWorkspace<F>, Error> {
        build_curve_kv_workspace(self)
    }

    /// Allocate a compatible reusable [`CandidateList`].
    ///
    /// # Errors
    ///
    /// Returns [`Error::GeometryOverflow`] or [`Error::ReserveFailed`].
    pub fn candidate_list(&self) -> Result<CandidateList<F>, Error> {
        let cap = curve_kv_inner(self).limits.max_list_size().max(1);
        CandidateList::with_capacity(cap, self.code.dimension(), self.code.length())
    }

    /// Soft-decision KV list decode from dense [`QaryView`].
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidReliability`], [`Error::NoFeasibleParameters`],
    /// [`Error::ResourceLimit`], [`Error::ReserveFailed`], or
    /// [`Error::GeometryOverflow`].
    ///
    /// # Panics
    ///
    /// Panics on mismatched row count or workspace/output geometry (`E3`).
    #[track_caller]
    pub fn decode_into(
        &self,
        input: QaryView<'_, F>,
        workspace: &mut KvWorkspace<F>,
        output: &mut CandidateList<F>,
    ) -> Result<ListReport, Error> {
        decode_curve_kv_dense_into(self, input, workspace, output)
    }

    /// Soft-decision KV list decode from sparse [`SparseView`] without densification.
    ///
    /// # Errors
    ///
    /// Same as [`Self::decode_into`].
    ///
    /// # Panics
    ///
    /// Panics on mismatched row count or workspace/output geometry (`E3`).
    #[track_caller]
    pub fn decode_sparse_into(
        &self,
        input: SparseView<'_, F>,
        workspace: &mut KvWorkspace<F>,
        output: &mut CandidateList<F>,
    ) -> Result<ListReport, Error> {
        decode_curve_kv_sparse_into(self, input, workspace, output)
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
        validate_kv_batch_preflight("KvDecoder::decode_batch_into", &self.code, inputs, outputs);
        inputs
            .iter()
            .zip(outputs.iter_mut())
            .map(|(&v, out)| self.decode_into(v, workspace, out))
            .collect()
    }

    /// Parallel Rayon batch KV decoding over dense [`QaryView`] frames.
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
        validate_kv_batch_par_preflight(
            "KvDecoder::decode_batch_par_into",
            &self.code,
            inputs,
            workspaces,
            outputs,
        );
        inputs
            .par_iter()
            .zip(workspaces.par_iter_mut())
            .zip(outputs.par_iter_mut())
            .map(|((&v, ws), out)| self.decode_into(v, ws, out))
            .collect()
    }
}

#[track_caller]
fn validate_gs_batch_preflight<C: Code + Dimension>(
    op: &'static str,
    code: &C,
    received: &[&[Elem<C::Field>]],
    outputs: &[CandidateList<C::Field>],
) where
    C::Field: FieldBuffer,
{
    let n = code.length();
    let k = code.dimension();
    assert_eq!(
        received.len(),
        outputs.len(),
        "{op}: received count {} != outputs count {}",
        received.len(),
        outputs.len()
    );
    for (i, w) in received.iter().enumerate() {
        assert_eq!(
            w.len(),
            n,
            "{op}: frame {i} length {} != code length {n}",
            w.len()
        );
    }
    for out in outputs {
        out.assert_geometry(op, k, n);
    }
}

#[cfg(feature = "parallel")]
#[track_caller]
fn validate_gs_batch_par_preflight<C: Code + Dimension>(
    op: &'static str,
    code: &C,
    received: &[&[Elem<C::Field>]],
    workspaces: &[GsWorkspace<C::Field>],
    outputs: &[CandidateList<C::Field>],
) where
    C::Field: FieldBuffer,
{
    validate_gs_batch_preflight(op, code, received, outputs);
    let n = code.length();
    let k = code.dimension();
    assert_eq!(
        received.len(),
        workspaces.len(),
        "{op}: received count {} != workspaces count {}",
        received.len(),
        workspaces.len()
    );
    for ws in workspaces {
        assert!(
            ws.length == n && ws.dimension == k,
            "{op}: workspace geometry ({}, {}) != ({n}, {k})",
            ws.length,
            ws.dimension
        );
    }
}

#[track_caller]
fn validate_kv_batch_preflight<C: Code + Dimension>(
    op: &'static str,
    code: &C,
    inputs: &[QaryView<'_, C::Field>],
    outputs: &[CandidateList<C::Field>],
) where
    C::Field: FieldBuffer,
{
    let n = code.length();
    let k = code.dimension();
    assert_eq!(
        inputs.len(),
        outputs.len(),
        "{op}: input count {} != output count {}",
        inputs.len(),
        outputs.len()
    );
    for (i, v) in inputs.iter().enumerate() {
        assert_eq!(
            v.rows(),
            n,
            "{op}: frame {i} row count {} != code length {n}",
            v.rows()
        );
    }
    for out in outputs {
        out.assert_geometry(op, k, n);
    }
}

#[cfg(feature = "parallel")]
#[track_caller]
fn validate_kv_batch_par_preflight<C: Code + Dimension>(
    op: &'static str,
    code: &C,
    inputs: &[QaryView<'_, C::Field>],
    workspaces: &[KvWorkspace<C::Field>],
    outputs: &[CandidateList<C::Field>],
) where
    C::Field: FieldBuffer,
{
    validate_kv_batch_preflight(op, code, inputs, outputs);
    let n = code.length();
    let k = code.dimension();
    assert_eq!(
        inputs.len(),
        workspaces.len(),
        "{op}: input count {} != workspaces count {}",
        inputs.len(),
        workspaces.len()
    );
    for ws in workspaces {
        assert!(
            ws.length == n && ws.dimension == k,
            "{op}: workspace geometry ({}, {}) != ({n}, {k})",
            ws.length,
            ws.dimension
        );
    }
}
