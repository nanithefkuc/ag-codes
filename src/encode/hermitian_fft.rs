//! Fibre-wise additive FFT encoding for canonical binary Hermitian evaluation
//! codes (`curve`, `butterfly-fft`).
//!
//! On the Hermitian curve `y^q + y = x^{q+1}` over `F_{q^2}` (`q = 2^m`),
//! every finite fibre over `x = alpha` has exact size `q` and its `y`-values
//! form an affine coset `beta_c + F_q` determined solely by the subfield norm
//! `c = alpha^{q+1} in F_q`. Consequently the `q^2` fibres collapse onto at
//! most `q` coset plans of size `q`.
//!
//! Because `butterfly-fft`'s monomial-to-novel conversion depends only on the
//! subspace basis (not on the coset shift) and is upper-triangular in degree,
//! encoding runs in three L1-resident passes with zero steady-state heap
//! allocations (`A4`):
//! 1. Hoisted `y`-monomial to `y`-novel conversion on the active `M_y x D_x`
//!    grid.
//! 2. Batched `x`-novel conversion and truncated forward FFT over `F_{q^2}`.
//! 3. Per-coset batched truncated forward FFT over `beta_c + F_q`, decoding
//!    into canonical `PlaceKey` order (or general scatter order for punctured
//!    and permuted supports).

use alloc::boxed::Box;
use alloc::vec;
use alloc::vec::Vec;
use core::panic::{AssertUnwindSafe, RefUnwindSafe, UnwindSafe};

use butterfly_fft::basis::{conversion_scratch_elements, monomial_to_novel_bytes_scratch};
use butterfly_fft::transform::TransformPlan;
use fgf::binary::BinaryField;
use fgf::{Elem, FieldBuffer, FieldElem};
use funcfield::function::Function;
use funcfield::place::{PlaceValue, RationalPlace};
use linear_code::code::Dimension;

use crate::code::EvaluationCode;
use crate::geometry::checked_mul;

/// Minimum subfield size `q` for enabling the fibre-wise additive FFT route.
const MIN_HERMITIAN_Q: usize = 4;

/// Byte-only reusable scratch buffers kept inside [`crate::encode::EncodeWorkspace`]
/// so the workspace retains all existing auto-traits without holding a
/// [`TransformPlan`].
#[derive(Debug)]
pub(crate) struct HermitianFftScratch {
    pub(crate) y_pre: Vec<u8>,
    pub(crate) x_buf: Vec<u8>,
    pub(crate) y_buf: Vec<u8>,
    pub(crate) conv: Vec<u8>,
}

/// Exact byte lengths required for each buffer in [`HermitianFftScratch`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct HermitianScratchSizes {
    pub(crate) y_pre: usize,
    pub(crate) x_buf: usize,
    pub(crate) y_buf: usize,
    pub(crate) conv: usize,
}

/// Type-erased fibre-wise additive FFT driver so [`crate::encode::BasisEncoder`]
/// and [`crate::encode::AperyEncoder`] remain parameterized solely by
/// `F: FieldBuffer` while preserving `Send + Sync + Freeze + Unpin + UnwindSafe + RefUnwindSafe`.
pub(crate) trait HermitianFftDriver<F: FieldBuffer>:
    Send + Sync + UnwindSafe + RefUnwindSafe
{
    fn scratch_sizes(&self) -> HermitianScratchSizes;
    fn encode_into(
        &self,
        message: &[Elem<F>],
        out: &mut [Elem<F>],
        scratch: &mut HermitianFftScratch,
    );
}

#[derive(Debug)]
struct BasisTerm<F: FieldBuffer> {
    y_pre_offset: usize,
    scale: Option<AssertUnwindSafe<Elem<F>>>,
}

struct CanonicalCoset<F: BinaryField + FieldBuffer> {
    alphas: Vec<usize>,
    y_perm: Vec<usize>,
    plan: AssertUnwindSafe<TransformPlan<F>>,
}

struct ScatterCoset<F: BinaryField + FieldBuffer> {
    alphas: Vec<usize>,
    t_offsets: Vec<usize>,
    targets: Vec<(usize, usize)>,
    plan: AssertUnwindSafe<TransformPlan<F>>,
}

enum CosetSchedule<F: BinaryField + FieldBuffer> {
    Canonical {
        q: usize,
        cosets: Vec<CanonicalCoset<F>>,
    },
    Scatter {
        q: usize,
        cosets: Vec<ScatterCoset<F>>,
    },
}

pub(crate) struct HermitianFftEncoder<F: BinaryField + FieldBuffer> {
    terms: Vec<BasisTerm<F>>,
    j_bound: usize,
    d_x: usize,
    m_y: usize,
    m_x: usize,
    q_sq: usize,
    scratch: HermitianScratchSizes,
    y_conv_plan: Option<AssertUnwindSafe<TransformPlan<F>>>,
    x_conv_plan: Option<AssertUnwindSafe<TransformPlan<F>>>,
    x_plan: AssertUnwindSafe<TransformPlan<F>>,
    schedule: CosetSchedule<F>,
}

/// Square `v` `m` times in characteristic 2 to compute the `q`-Frobenius `v^{2^m}`.
#[inline]
fn frob_q<F: BinaryField + FieldBuffer>(mut v: Elem<F>, m: usize) -> Elem<F> {
    for _ in 0..m {
        v = v.mul(v);
    }
    v
}

/// Compute `Tr_{F_{q^2}/F_q}(v) = v^q + v` in characteristic 2.
#[inline]
fn trace_q<F: BinaryField + FieldBuffer>(v: Elem<F>, m: usize) -> Elem<F> {
    frob_q(v, m).add(v)
}

/// Map a subfield element `c in F_q` to its coordinate index in `0..q` under
/// the echelonized GF(2) pivot table produced by [`build_fq_basis`].
fn fq_cid<F: BinaryField + FieldBuffer>(c: Elem<F>, pivots: &[FqPivot]) -> Option<usize> {
    let mut v = c.to_index();
    let mut coords = 0usize;
    while v != 0 {
        let pb = v.trailing_zeros() as usize;
        let (pv, pc) = (*pivots.get(pb)?)?;
        v ^= pv;
        coords ^= pc;
    }
    Some(coords)
}

/// Echelonized GF(2) pivot entry `(reduced_vec, basis_coords)`.
type FqPivot = Option<(u128, usize)>;
/// GF(2)-basis of `F_q` paired with its ascending-pivot lookup table.
type FqBasis<F> = (Vec<Elem<F>>, Vec<FqPivot>);

/// Build an `m`-element GF(2)-basis of `F_q = im(trace_q)` together with its
/// ascending-pivot elimination table for `O(m)` coordinate lookup.
fn build_fq_basis<F: BinaryField + FieldBuffer>(m: usize) -> Option<FqBasis<F>> {
    let degree = 2 * m;
    let mut fq_basis = Vec::with_capacity(m);
    let mut pivots: Vec<FqPivot> = vec![None; degree];

    let mut try_insert = |cand: Elem<F>| {
        if fq_basis.len() == m {
            return;
        }
        let orig = cand.to_index();
        let mut v = orig;
        let mut coords = 1usize << fq_basis.len();
        while v != 0 {
            let pb = v.trailing_zeros() as usize;
            if let Some((pv, pc)) = pivots[pb] {
                v ^= pv;
                coords ^= pc;
            } else {
                pivots[pb] = Some((v, coords));
                fq_basis.push(cand);
                return;
            }
        }
    };

    try_insert(Elem::<F>::ONE);
    for bit in 0..degree {
        let basis_elem = Elem::<F>::from_index(1u128 << bit).ok()?;
        try_insert(trace_q(basis_elem, m));
    }

    (fq_basis.len() == m).then_some((fq_basis, pivots))
}

/// Verify that `code.field()` is a binary Hermitian curve `y^q + y = x^{q+1}`
/// (up to a nonzero constant scalar multiple) and return `(m, q, q^2, y_func)`.
fn verify_hermitian_curve<F: BinaryField + FieldBuffer>(
    code: &EvaluationCode<F>,
) -> Option<(usize, usize, usize, Function<F>)> {
    let degree = usize::try_from(F::DEGREE).ok()?;
    if code.dimension() == 0 || !degree.is_multiple_of(2) || degree == 0 {
        return None;
    }
    if degree > TransformPlan::<F>::MAX_LOG_SIZE {
        return None;
    }
    let m = degree / 2;
    let m_u32 = u32::try_from(m).ok()?;
    let q = 1usize.checked_shl(m_u32)?;
    if q < MIN_HERMITIAN_Q {
        return None;
    }
    let q_sq = q.checked_mul(q)?;

    let simple = code.field().as_simple()?;
    if simple.degree() != q || simple.genus() != q * (q - 1) / 2 {
        return None;
    }

    let eq = simple.equation();
    if eq.y_degree() != Some(q) || eq.y_coefficient_count() <= q {
        return None;
    }
    let lead_poly = eq.y_coefficient(q)?;
    if lead_poly.degree() != Some(0) {
        return None;
    }
    let scale = lead_poly.coefficient(0);
    if scale.is_zero() {
        return None;
    }
    let lin_poly = eq.y_coefficient(1)?;
    if lin_poly.degree() != Some(0) || lin_poly.coefficient(0) != scale {
        return None;
    }
    for j in 2..q {
        if eq.y_coefficient(j).is_some_and(|p| !p.is_zero()) {
            return None;
        }
    }
    for j in (q + 1)..eq.y_coefficient_count() {
        if eq.y_coefficient(j).is_some_and(|p| !p.is_zero()) {
            return None;
        }
    }
    let r0 = eq.y_coefficient(0)?;
    if r0.degree() != Some(q + 1) || r0.coefficient(q + 1) != scale {
        return None;
    }
    for d in 0..=q {
        if !r0.coefficient(d).is_zero() {
            return None;
        }
    }

    let y_func = simple.y().ok()?;
    Some((m, q, q_sq, y_func))
}

/// Extract a pure monomial `c * x^i * y^j` with `i` reduced modulo `x^{q^2} + x`
/// (`i >= q^2` maps to `1 + ((i - 1) % (q^2 - 1))`, exact at every `alpha in F_{q^2}`).
fn extract_monomial<F: BinaryField + FieldBuffer>(
    func: &Function<F>,
    q: usize,
    q_sq: usize,
) -> Option<(usize, usize, Option<Elem<F>>)> {
    let simple = func.as_simple()?;
    let coeffs = simple.coefficients();
    if coeffs.len() != q {
        return None;
    }
    let mut found = None;
    for (j, rj) in coeffs.iter().enumerate() {
        if rj.is_zero() {
            continue;
        }
        if found.is_some() || !rj.denominator().is_one() {
            return None;
        }
        let num = rj.numerator();
        let deg = num.degree()?;
        for d in 0..deg {
            if !num.coefficient(d).is_zero() {
                return None;
            }
        }
        let coeff = num.coefficient(deg);
        if coeff.is_zero() {
            return None;
        }
        let i = if deg >= q_sq {
            1 + (deg - 1) % (q_sq - 1)
        } else {
            deg
        };
        let scale = (!coeff.is_one()).then_some(coeff);
        found = Some((i, j, scale));
    }
    found
}

/// Check whether `places` is the exact canonical full-affine Hermitian support
/// in `PlaceKey` ascending order (`q^3` places grouped by `alpha.to_index()`
/// and sorted by `beta.to_index()` within each fibre).
fn is_canonical_full_affine<F: BinaryField + FieldBuffer>(
    places: &[RationalPlace<F>],
    m: usize,
    q: usize,
    q_sq: usize,
    y_func: &Function<F>,
    pivots: &[FqPivot],
    sorted_ys_by_cid: &[Vec<Elem<F>>],
) -> Option<bool> {
    let total = q_sq.checked_mul(q)?;
    if places.len() != total {
        return Some(false);
    }
    for a in 0..q_sq {
        let alpha = Elem::<F>::from_index(a as u128).ok()?;
        let cid = fq_cid(frob_q(alpha, m).mul(alpha), pivots)?;
        let expected_ys = &sorted_ys_by_cid[cid];
        let base = a * q;
        for (pos, &expected_y) in expected_ys.iter().enumerate() {
            let place = &places[base + pos];
            if !place.is_finite() || place.x_coordinate() != Some(alpha) {
                return Some(false);
            }
            let PlaceValue::Finite(beta) = y_func.evaluate_rational(place).ok()? else {
                return None;
            };
            if beta != expected_y {
                return Some(false);
            }
        }
    }
    Some(true)
}

/// Force `butterfly-fft`'s conversion-factor `OnceLock` initialization during
/// encoder construction so steady-state `encode_into` allocates zero bytes (`A4`).
fn warm_conversion_plan<F: BinaryField + FieldBuffer>(plan: &TransformPlan<F>) {
    if plan.log_size() == 0 {
        return;
    }
    let bytes = F::BYTES;
    let mut dummy = vec![0u8; plan.size() * bytes];
    let mut scratch = vec![0u8; conversion_scratch_elements(plan.size()) * bytes];
    monomial_to_novel_bytes_scratch(&mut dummy, bytes, plan, &mut scratch);
}

#[allow(clippy::too_many_arguments)]
fn build_scatter_schedule<F: BinaryField + FieldBuffer>(
    places: &[RationalPlace<F>],
    sub_deg: usize,
    q: usize,
    q_sq: usize,
    y_func: &Function<F>,
    pivots: &[FqPivot],
    beta_to_t: &[usize],
    plans: Vec<TransformPlan<F>>,
) -> Option<(CosetSchedule<F>, usize)> {
    let mut alphas_by_cid: Vec<Vec<usize>> = vec![Vec::new(); q];
    let mut lane_by_a: Vec<Option<usize>> = vec![None; q_sq];
    let mut targets_by_cid_t: Vec<Vec<Vec<(usize, usize)>>> = vec![vec![Vec::new(); q]; q];

    for (out_coord, place) in places.iter().enumerate() {
        if !place.is_finite() {
            return None;
        }
        let alpha = place.x_coordinate()?;
        let PlaceValue::Finite(beta) = y_func.evaluate_rational(place).ok()? else {
            return None;
        };
        let norm = frob_q(alpha, sub_deg).mul(alpha);
        if trace_q(beta, sub_deg) != norm {
            return None;
        }
        let alpha_idx = usize::try_from(alpha.to_index()).ok()?;
        let beta_idx = usize::try_from(beta.to_index()).ok()?;
        if alpha_idx >= q_sq || beta_idx >= q_sq {
            return None;
        }
        let cid = fq_cid(norm, pivots)?;
        let lane = if let Some(existing) = lane_by_a[alpha_idx] {
            existing
        } else {
            let next = alphas_by_cid[cid].len();
            alphas_by_cid[cid].push(alpha_idx);
            lane_by_a[alpha_idx] = Some(next);
            next
        };
        let fft_idx = beta_to_t[beta_idx];
        targets_by_cid_t[cid][fft_idx].push((lane, out_coord));
    }

    let max_lanes = alphas_by_cid.iter().map(Vec::len).max().unwrap_or(0);
    let cosets = plans
        .into_iter()
        .zip(alphas_by_cid)
        .zip(targets_by_cid_t)
        .filter_map(|((plan, alphas), per_t)| {
            if alphas.is_empty() {
                return None;
            }
            let mut t_offsets = Vec::with_capacity(q + 1);
            let mut targets = Vec::new();
            t_offsets.push(0);
            for bucket in per_t {
                targets.extend(bucket);
                t_offsets.push(targets.len());
            }
            Some(ScatterCoset {
                alphas,
                t_offsets,
                targets,
                plan: AssertUnwindSafe(plan),
            })
        })
        .collect();
    Some((CosetSchedule::Scatter { q, cosets }, max_lanes))
}

#[allow(clippy::too_many_arguments)]
fn build_schedule<F: BinaryField + FieldBuffer>(
    places: &[RationalPlace<F>],
    sub_deg: usize,
    q: usize,
    q_sq: usize,
    y_func: &Function<F>,
    fq_basis: &[Elem<F>],
    pivots: &[FqPivot],
) -> Option<(CosetSchedule<F>, usize)> {
    // Select minimum-index shift beta_c for each coset cid in 0..q.
    let mut shifts: Vec<Option<Elem<F>>> = vec![None; q];
    for beta_idx in 0..q_sq {
        let beta = Elem::<F>::from_index(beta_idx as u128).ok()?;
        let cid = fq_cid(trace_q(beta, sub_deg), pivots)?;
        if shifts[cid].is_none() {
            shifts[cid] = Some(beta);
        }
    }
    let mut plans = Vec::with_capacity(q);
    let mut sorted_ys_by_cid = Vec::with_capacity(q);
    let mut y_perms_by_cid = Vec::with_capacity(q);
    let mut beta_to_t = vec![0usize; q_sq];
    for shift_opt in shifts {
        let shift = shift_opt?;
        let plan = TransformPlan::<F>::with_basis_and_shift(q, fq_basis, shift).ok()?;
        let mut pairs: Vec<(u128, usize)> = (0..q)
            .map(|fft_idx| (plan.point_element(fft_idx).to_index(), fft_idx))
            .collect();
        pairs.sort_unstable_by_key(|&(idx, _)| idx);
        let mut y_perm = vec![0usize; q];
        let mut sorted_ys = Vec::with_capacity(q);
        for (pos, &(idx, fft_idx)) in pairs.iter().enumerate() {
            let idx_usize = usize::try_from(idx).ok()?;
            y_perm[fft_idx] = pos;
            sorted_ys.push(Elem::<F>::from_index(idx).ok()?);
            beta_to_t[idx_usize] = fft_idx;
        }
        plans.push(plan);
        sorted_ys_by_cid.push(sorted_ys);
        y_perms_by_cid.push(y_perm);
    }

    if is_canonical_full_affine(places, sub_deg, q, q_sq, y_func, pivots, &sorted_ys_by_cid)? {
        let mut alphas_by_cid: Vec<Vec<usize>> = vec![Vec::new(); q];
        for alpha_idx in 0..q_sq {
            let alpha = Elem::<F>::from_index(alpha_idx as u128).ok()?;
            let cid = fq_cid(frob_q(alpha, sub_deg).mul(alpha), pivots)?;
            alphas_by_cid[cid].push(alpha_idx);
        }
        let max_lanes = alphas_by_cid.iter().map(Vec::len).max().unwrap_or(0);
        let cosets = plans
            .into_iter()
            .zip(y_perms_by_cid)
            .zip(alphas_by_cid)
            .filter_map(|((plan, y_perm), alphas)| {
                (!alphas.is_empty()).then_some(CanonicalCoset {
                    alphas,
                    y_perm,
                    plan: AssertUnwindSafe(plan),
                })
            })
            .collect();
        return Some((CosetSchedule::Canonical { q, cosets }, max_lanes));
    }

    build_scatter_schedule(places, sub_deg, q, q_sq, y_func, pivots, &beta_to_t, plans)
}

fn compute_scratch_sizes(
    j_bound: usize,
    d_x: usize,
    m_y: usize,
    m_x: usize,
    q: usize,
    q_sq: usize,
    max_lanes: usize,
    bytes: usize,
) -> Option<HermitianScratchSizes> {
    let row_len_y_pre = checked_mul(d_x, bytes, "hermitian fft y_pre row").ok()?;
    let row_len_x = checked_mul(j_bound, bytes, "hermitian fft x row").ok()?;
    let y_pre_bytes = checked_mul(m_y, row_len_y_pre, "hermitian fft y_pre").ok()?;
    let x_buf_bytes = checked_mul(q_sq, row_len_x, "hermitian fft x_buf").ok()?;
    let y_buf_bytes = checked_mul(
        q,
        checked_mul(max_lanes, bytes, "hermitian fft y row").ok()?,
        "hermitian fft y_buf",
    )
    .ok()?;
    let conv_y = if m_y > 1 {
        checked_mul(
            conversion_scratch_elements(m_y),
            row_len_y_pre,
            "hermitian fft y conv",
        )
        .ok()?
    } else {
        0
    };
    let conv_x = if m_x > 1 {
        checked_mul(
            conversion_scratch_elements(m_x),
            row_len_x,
            "hermitian fft x conv",
        )
        .ok()?
    } else {
        0
    };
    Some(HermitianScratchSizes {
        y_pre: y_pre_bytes,
        x_buf: x_buf_bytes,
        y_buf: y_buf_bytes,
        conv: conv_y.max(conv_x),
    })
}

fn gather_coset_lanes<F: BinaryField + FieldBuffer>(
    x_buf: &[u8],
    coset_buf: &mut [u8],
    alphas: &[usize],
    j_bound: usize,
    row_len_x: usize,
    row_len_y: usize,
) {
    let bytes = F::BYTES;
    for (lane, &alpha_idx) in alphas.iter().enumerate() {
        let src_row = &x_buf[alpha_idx * row_len_x..(alpha_idx + 1) * row_len_x];
        let dst_col = lane * bytes;
        for j in 0..j_bound {
            let s = j * bytes;
            let d = j * row_len_y + dst_col;
            coset_buf[d..d + bytes].copy_from_slice(&src_row[s..s + bytes]);
        }
    }
}

impl<F: BinaryField + FieldBuffer> HermitianFftEncoder<F> {
    /// Attempt to build a fibre-wise additive FFT driver for `code` over the
    /// ordered active basis functions `basis_funcs`. Returns `None` when
    /// `code` is ineligible or falls below the crossover threshold, allowing
    /// transparent fallback to dense packed-row encoding.
    pub(crate) fn try_new<'a>(
        code: &EvaluationCode<F>,
        basis_funcs: impl Iterator<Item = &'a Function<F>>,
    ) -> Option<Box<dyn HermitianFftDriver<F>>> {
        let (m, q, q_sq, y_func) = verify_hermitian_curve(code)?;
        let places = code.places();
        if places.is_empty() {
            return None;
        }

        let mut raw_terms = Vec::with_capacity(code.dimension());
        let mut max_i = 0usize;
        let mut max_j = 0usize;
        let mut seen = vec![false; q_sq * q];
        for func in basis_funcs {
            let (i, j, scale) = extract_monomial(func, q, q_sq)?;
            let slot = i * q + j;
            if seen[slot] {
                return None;
            }
            seen[slot] = true;
            max_i = max_i.max(i);
            max_j = max_j.max(j);
            raw_terms.push((i, j, scale));
        }
        if raw_terms.len() != code.dimension() || raw_terms.is_empty() {
            return None;
        }

        let j_bound = max_j + 1;
        let d_x = max_i + 1;
        let m_y = j_bound.next_power_of_two();
        let m_x = d_x.next_power_of_two();
        let bytes = F::BYTES;

        let terms = raw_terms
            .into_iter()
            .map(|(i, j, scale)| {
                let idx = j.checked_mul(d_x)?.checked_add(i)?;
                let y_pre_offset = idx.checked_mul(bytes)?;
                Some(BasisTerm {
                    y_pre_offset,
                    scale: scale.map(AssertUnwindSafe),
                })
            })
            .collect::<Option<Vec<_>>>()?;

        let (fq_basis, pivots) = build_fq_basis::<F>(m)?;
        let (schedule, max_lanes) =
            build_schedule(places, m, q, q_sq, &y_func, &fq_basis, &pivots)?;

        let scratch = compute_scratch_sizes(j_bound, d_x, m_y, m_x, q, q_sq, max_lanes, bytes)?;

        let y_conv_plan = if m_y > 1 {
            let log_my = m_y.trailing_zeros() as usize;
            let plan = TransformPlan::<F>::with_basis(m_y, &fq_basis[..log_my]).ok()?;
            warm_conversion_plan(&plan);
            Some(AssertUnwindSafe(plan))
        } else {
            None
        };
        let x_conv_plan = if m_x > 1 {
            let plan = TransformPlan::<F>::new(m_x);
            warm_conversion_plan(&plan);
            Some(AssertUnwindSafe(plan))
        } else {
            None
        };
        let x_plan = AssertUnwindSafe(TransformPlan::<F>::new(q_sq));

        Some(Box::new(Self {
            terms,
            j_bound,
            d_x,
            m_y,
            m_x,
            q_sq,
            scratch,
            y_conv_plan,
            x_conv_plan,
            x_plan,
            schedule,
        }))
    }
}

fn run_coset_stage<F: BinaryField + FieldBuffer>(
    schedule: &CosetSchedule<F>,
    x_buf: &[u8],
    y_buf: &mut [u8],
    j_bound: usize,
    row_len_x: usize,
    out: &mut [Elem<F>],
) {
    let bytes = F::BYTES;
    match schedule {
        CosetSchedule::Canonical { q, cosets } => {
            for coset in cosets {
                let row_len_y = coset.alphas.len() * bytes;
                let coset_buf = &mut y_buf[..(*q) * row_len_y];
                gather_coset_lanes::<F>(
                    x_buf,
                    coset_buf,
                    &coset.alphas,
                    j_bound,
                    row_len_x,
                    row_len_y,
                );
                coset
                    .plan
                    .0
                    .forward_bytes_truncated_range(coset_buf, row_len_y, j_bound, 0..*q);
                for (t, &y_pos) in coset.y_perm.iter().enumerate() {
                    let row = &coset_buf[t * row_len_y..(t + 1) * row_len_y];
                    for (lane, &a) in coset.alphas.iter().enumerate() {
                        let off = lane * bytes;
                        out[a * (*q) + y_pos] = F::decode(&row[off..off + bytes]);
                    }
                }
            }
        }
        CosetSchedule::Scatter { q, cosets } => {
            for coset in cosets {
                let row_len_y = coset.alphas.len() * bytes;
                let coset_buf = &mut y_buf[..(*q) * row_len_y];
                gather_coset_lanes::<F>(
                    x_buf,
                    coset_buf,
                    &coset.alphas,
                    j_bound,
                    row_len_x,
                    row_len_y,
                );
                coset
                    .plan
                    .0
                    .forward_bytes_truncated_range(coset_buf, row_len_y, j_bound, 0..*q);
                for t in 0..*q {
                    let start = coset.t_offsets[t];
                    let end = coset.t_offsets[t + 1];
                    if start == end {
                        continue;
                    }
                    let row = &coset_buf[t * row_len_y..(t + 1) * row_len_y];
                    for &(lane, out_coord) in &coset.targets[start..end] {
                        let off = lane * bytes;
                        out[out_coord] = F::decode(&row[off..off + bytes]);
                    }
                }
            }
        }
    }
}

impl<F: BinaryField + FieldBuffer> HermitianFftDriver<F> for HermitianFftEncoder<F> {
    fn scratch_sizes(&self) -> HermitianScratchSizes {
        self.scratch
    }

    fn encode_into(
        &self,
        message: &[Elem<F>],
        out: &mut [Elem<F>],
        scratch: &mut HermitianFftScratch,
    ) {
        let bytes = F::BYTES;
        let row_len_y_pre = self.d_x * bytes;
        let row_len_x = self.j_bound * bytes;

        // Pass 1: scatter message monomials into (j, i) and hoist y monomial -> novel.
        scratch.y_pre.fill(0);
        for (term, &coeff) in self.terms.iter().zip(message.iter()) {
            let val = if let Some(ref scale) = term.scale {
                coeff.mul(scale.0)
            } else {
                coeff
            };
            F::encode(
                &mut scratch.y_pre[term.y_pre_offset..term.y_pre_offset + bytes],
                val,
            );
        }
        if let Some(y_conv) = &self.y_conv_plan {
            let conv_bytes = conversion_scratch_elements(self.m_y) * row_len_y_pre;
            monomial_to_novel_bytes_scratch(
                &mut scratch.y_pre,
                row_len_y_pre,
                &y_conv.0,
                &mut scratch.conv[..conv_bytes],
            );
        }

        // Pass 2: transpose y_pre[0..J, 0..D_x] -> x_buf[0..D_x, 0..J],
        // convert x monomial -> novel, and run truncated forward FFT over F_{q^2}.
        for j in 0..self.j_bound {
            let src_row = &scratch.y_pre[j * row_len_y_pre..(j + 1) * row_len_y_pre];
            let dst_col = j * bytes;
            for i in 0..self.d_x {
                let s = i * bytes;
                let d = i * row_len_x + dst_col;
                scratch.x_buf[d..d + bytes].copy_from_slice(&src_row[s..s + bytes]);
            }
        }
        if self.m_x > self.d_x {
            scratch.x_buf[self.d_x * row_len_x..self.m_x * row_len_x].fill(0);
        }
        if let Some(x_conv) = &self.x_conv_plan {
            let conv_bytes = conversion_scratch_elements(self.m_x) * row_len_x;
            monomial_to_novel_bytes_scratch(
                &mut scratch.x_buf[..self.m_x * row_len_x],
                row_len_x,
                &x_conv.0,
                &mut scratch.conv[..conv_bytes],
            );
        }
        self.x_plan.0.forward_bytes_truncated_range(
            &mut scratch.x_buf,
            row_len_x,
            self.d_x,
            0..self.q_sq,
        );

        // Pass 3: per-coset batched truncated y-FFT and PlaceKey decoding.
        run_coset_stage(
            &self.schedule,
            &scratch.x_buf,
            &mut scratch.y_buf,
            self.j_bound,
            row_len_x,
            out,
        );
    }
}
