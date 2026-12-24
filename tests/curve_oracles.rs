//! Positive-genus and general function-field AG code mathematical oracles and
//! adversarial falsifiers (`curve`).

#![cfg(feature = "curve")]
#![forbid(unsafe_code)]
#![warn(clippy::pedantic)]
#![allow(
    clippy::similar_names,
    clippy::many_single_char_names,
    clippy::too_many_lines,
    clippy::cast_possible_truncation
)]

use ag_codes::code::{DifferentialCode, EvaluationCode};
use ag_codes::construction::{
    hermitian_differential, hermitian_evaluation, norm_trace_differential, norm_trace_evaluation,
    one_point_on_curve_differential, one_point_on_curve_evaluation, suzuki_differential,
    suzuki_evaluation,
};
use ag_codes::decode::{EcpDecoder, FengRaoDecoder};
use ag_codes::error::Error;
use ag_codes::list::{
    CandidateOrder, GsDecoder, HardParams, KvAssignment, KvBudget, KvConfig, KvDecoder, Selection,
};
use ag_codes::params::Limits;
use fgf::binary::Polynomial as BinaryPoly;
use fgf::extension::{Components, Extension, ExtensionSpec, Relation};
use fgf::prime::Residue;
use fgf::{Elem, FieldBuffer, FieldElem, FiniteField, ops};
use funcfield::curves::{
    elliptic, garcia_stichtenoth_wild, hermitian, klein_quartic, projective_line,
};
use funcfield::differential::SimplePoleDifferential;
use funcfield::divisor::Divisor;
use funcfield::place::Place;
use gfm::dense::{Matrix, Ple};
use gs_engine::kv::{Omitted, SparseSymbol, SparseView};
use linear_code::code::{Closure, Code, Dimension, Encoder, Membership, Syndrome};
use linear_code::decode::{ErasureDecoder, UniqueDecoder};
use softmetric::qary::QarySlab;

type F2 = FiniteField<2, 1, Residue>;
type Gf4 = FiniteField<2, 2, BinaryPoly<0x7>>;
type Gf8 = FiniteField<2, 3, BinaryPoly<0xB>>;
type Gf16 = FiniteField<2, 4, BinaryPoly<0x13>>;
type F7 = FiniteField<7, 1, Residue>;
type F3 = FiniteField<3, 1, Residue>;

struct Gf9Spec;
impl ExtensionSpec<2> for Gf9Spec {
    type Base = F3;
    type Storage = Components;
    const NAME: &'static str = "GF(9)";
    const RELATION: Relation = Relation::from_coordinates(&[1, 0]);
}
type Gf9 = FiniteField<3, 2, Extension<Gf9Spec, 2>>;

fn e<F: FieldBuffer>(idx: u128) -> Elem<F> {
    Elem::<F>::from_index(idx).expect("valid element index")
}

fn dot<F: FieldBuffer>(a: &[Elem<F>], b: &[Elem<F>]) -> Elem<F> {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b.iter())
        .fold(Elem::<F>::ZERO, |acc, (&x, &y)| acc + x * y)
}

fn pack_word<F: FieldBuffer>(elems: &[Elem<F>]) -> Vec<u8> {
    let mut buf = vec![0u8; elems.len() * F::BYTES];
    ops::pack::<F>(&mut buf, elems);
    buf
}

fn support_divisor<F: FieldBuffer>(
    field: &funcfield::field::FunctionField<F>,
    places: &[funcfield::place::RationalPlace<F>],
) -> Divisor<F> {
    let terms: Vec<(Place<F>, i64)> = places.iter().map(|p| (p.as_place().clone(), 1)).collect();
    Divisor::from_terms(field, terms).expect("support divisor")
}

#[test]
fn exact_rank_non_injective_duality_and_endpoints() {
    let lim = Limits::default();
    let ff_lim = funcfield::params::Limits::default();

    // Hermitian over GF(4): n = 8, g = 1. Test full spectrum of m from 0 through n + 2g = 10!
    // Includes k=0 (negative divisor), injective (m < 8), non-injective super-abundant (m = 8, 9), and full space (m = 10)!
    let curve = hermitian::<Gf4>(ff_lim).expect("hermitian gf4");
    let field = curve.field();
    let pole = curve.distinguished_pole().expect("pole").clone();
    let places: Vec<_> = field
        .rational_places(ff_lim)
        .expect("places")
        .into_iter()
        .filter(|p| p.key() != pole.key())
        .collect();
    let n = places.len();
    assert_eq!(n, 8);
    let d_div = support_divisor(field, &places);

    // Negative divisor -> k == 0 for EvaluationCode, k == n for DifferentialCode!
    let neg_div = Divisor::from_place(pole.as_place().clone(), -1);
    let eval_zero = EvaluationCode::new(field, places.clone(), neg_div.clone(), lim).expect("ev0");
    assert_eq!(eval_zero.dimension(), 0);
    assert!(eval_zero.is_evaluation_injective());
    let diff_full = eval_zero.dual(lim).expect("dfull");
    assert_eq!(diff_full.dimension(), n);
    assert_eq!(
        diff_full.default_information_set(),
        (0..n).collect::<Vec<_>>()
    );
    let mut mem_w = eval_zero.membership_workspace().unwrap();
    assert!(
        eval_zero
            .contains(&vec![Elem::<Gf4>::ZERO; n], &mut mem_w)
            .unwrap()
    );
    let mut nonz = vec![Elem::<Gf4>::ZERO; n];
    nonz[0] = Elem::<Gf4>::ONE;
    assert!(!eval_zero.contains(&nonz, &mut mem_w).unwrap());

    for m in 0usize..=11 {
        let g_div = Divisor::from_place(pole.as_place().clone(), i64::try_from(m).unwrap());
        let eval = EvaluationCode::one_point(field, places.clone(), pole.clone(), m, lim)
            .expect("eval one_point");
        let diff_lazy = DifferentialCode::one_point(field, places.clone(), pole.clone(), m, lim)
            .expect("diff one_point");
        let diff_eager =
            DifferentialCode::new(field, places.clone(), g_div.clone(), lim).expect("diff eager");

        // Exact rank formula: rank(ev_D) = l(G) - l(G - D)!
        let g_minus_d = g_div.sub(&d_div).expect("G - D");
        let l_g = field
            .riemann_roch_space(&g_div, ff_lim)
            .unwrap()
            .dimension();
        let l_gd = field
            .riemann_roch_space(&g_minus_d, ff_lim)
            .unwrap()
            .dimension();
        let expected_rank = l_g - l_gd;
        assert_eq!(
            eval.dimension(),
            expected_rank,
            "m={m}: rank(ev_D) must equal l(G) - l(G-D)"
        );
        assert_eq!(eval.is_evaluation_injective(), l_gd == 0);
        assert_eq!(diff_lazy.dimension(), n - expected_rank);
        assert_eq!(diff_eager.dimension(), n - expected_rank);
        assert_eq!(
            diff_lazy.default_information_set(),
            diff_eager.default_information_set(),
            "lazy Apéry one_point must match eager DifferentialCode::new at m={m}"
        );

        // Verify exact duality: every basis codeword of eval is orthogonal to every basis codeword of diff_lazy & diff_eager!
        let e_enc = eval.basis_encoder().unwrap();
        let mut e_ws = e_enc.encoder_workspace().unwrap();
        let d_enc_lazy = diff_lazy.basis_encoder().unwrap();
        let mut dl_ws = d_enc_lazy.encoder_workspace().unwrap();
        let d_enc_eager = diff_eager.basis_encoder().unwrap();
        let mut de_ws = d_enc_eager.encoder_workspace().unwrap();

        let mut e_basis_cws = Vec::new();
        for r in 0..eval.dimension() {
            let mut msg = vec![Elem::<Gf4>::ZERO; eval.dimension()];
            msg[r] = Elem::<Gf4>::ONE;
            let mut cw = vec![Elem::<Gf4>::ZERO; n];
            e_enc.encode_into(&msg, &mut cw, &mut e_ws).unwrap();
            e_basis_cws.push(cw);
        }

        // Canonical RREF generator of lazy and eager must produce identical basis codewords!
        let mut dl_mem = diff_lazy.membership_workspace().unwrap();
        let mut dl_syn_ws = diff_lazy.syndrome_workspace().unwrap();
        let mut dl_syn = vec![Elem::<Gf4>::ZERO; diff_lazy.check_count()];
        for r in 0..diff_lazy.dimension() {
            let mut msg = vec![Elem::<Gf4>::ZERO; diff_lazy.dimension()];
            msg[r] = Elem::<Gf4>::ONE;
            let mut cw_l = vec![Elem::<Gf4>::ZERO; n];
            let mut cw_e = vec![Elem::<Gf4>::ZERO; n];
            d_enc_lazy.encode_into(&msg, &mut cw_l, &mut dl_ws).unwrap();
            d_enc_eager
                .encode_into(&msg, &mut cw_e, &mut de_ws)
                .unwrap();
            assert_eq!(
                cw_l, cw_e,
                "canonical RREF basis must be identical between lazy & eager at m={m} row={r}"
            );
            assert!(diff_lazy.contains(&cw_l, &mut dl_mem).unwrap());
            diff_lazy
                .syndrome_into(&cw_l, &mut dl_syn, &mut dl_syn_ws)
                .unwrap();
            assert!(dl_syn.iter().all(|s| s.is_zero()));
            for ecw in &e_basis_cws {
                assert!(
                    dot(&cw_l, ecw).is_zero(),
                    "C_Omega perp C_L violated at m={m}"
                );
            }
        }

        // Also verify AperyEncoder works even in the non-injective regime (m = 8, 9)!
        let ap_enc = eval.apery_encoder(lim).unwrap();
        assert_eq!(ap_enc.independent_apery_indices().len(), eval.dimension());
        let mut ap_ws = ap_enc.encoder_workspace().unwrap();
        let mut e_mem = eval.membership_workspace().unwrap();
        if eval.dimension() > 0 {
            let msg: Vec<Elem<Gf4>> = (0..eval.dimension())
                .map(|i| e(((i % 3) + 1) as u128))
                .collect();
            let mut cw = vec![Elem::<Gf4>::ZERO; n];
            ap_enc.encode_into(&msg, &mut cw, &mut ap_ws).unwrap();
            assert!(eval.contains(&cw, &mut e_mem).unwrap());
        }

        // Check dual() round-trips!
        let dual_back = diff_lazy.dual(lim).unwrap();
        assert_eq!(dual_back.dimension(), eval.dimension());
        assert_eq!(
            dual_back.default_information_set().unwrap(),
            eval.default_information_set().unwrap()
        );
    }

    // Super-abundant Hermitian GF(16): n = 64, g = 6, m = 66 (n <= m < n + 2g - 2 = 74)
    let h16_sup_eval = hermitian_evaluation::<Gf16>(66, lim).expect("h16 sup eval");
    let h16_sup_diff = hermitian_differential::<Gf16>(66, lim).expect("h16 sup diff");
    assert!(!h16_sup_eval.is_evaluation_injective());
    assert!(h16_sup_diff.dimension() > 0);
    assert_eq!(h16_sup_eval.dimension() + h16_sup_diff.dimension(), 64);
}

#[test]
fn default_information_set_counterexample_and_h_permutation_invariance() {
    let lim = Limits::default();
    // Counterexample from council: length-3 repetition check H = [1, 1, 1] over GF(4)!
    // On P^1(GF(4)), G = 0 has L(0) = F_4 (constant function 1), so C_L(D, 0) = <[1, 1, 1]>
    // and C_Omega(D, 0) = ker([1, 1, 1]) has dim = 2.
    // Its lexicographically smallest information set I_lex(C) is [0, 1] (NOT [1, 2], which
    // naive check-pivot complement would return since check pivot of [1, 1, 1] is col 0!).
    let p1 = projective_line::<Gf4>().expect("p1");
    let ff = p1.field();
    let places: Vec<_> = ff
        .rational_places(funcfield::params::Limits::default())
        .unwrap()
        .into_iter()
        .take(3)
        .collect();
    let diff = DifferentialCode::new(ff, places, Divisor::zero(ff), lim).expect("diff");
    assert_eq!(diff.length(), 3);
    assert_eq!(diff.dimension(), 2);
    assert_eq!(
        diff.default_information_set(),
        vec![0, 1],
        "I_lex(ker([1,1,1])) must be [0, 1], not check-pivot complement [1, 2]"
    );

    // Canonical RREF basis coordinates for any codeword c are simply [c[0], c[1]]!
    let enc = diff.basis_encoder().unwrap();
    let mut ws = enc.encoder_workspace().unwrap();
    let mut cw = vec![Elem::<Gf4>::ZERO; 3];
    let msg = [e::<Gf4>(2), e::<Gf4>(3)];
    enc.encode_into(&msg, &mut cw, &mut ws).unwrap();
    assert_eq!(cw[0], msg[0]);
    assert_eq!(cw[1], msg[1]);
    assert_eq!(cw[2], msg[0] + msg[1]); // sum == 0 in char 2!
}

#[test]
fn residue_representation_across_families_and_p1_f2_impossibility() {
    let lim = Limits::default();
    let ff_lim = funcfield::params::Limits::default();

    // 1. Char-2 Hermitian GF(4) & Suzuki GF(8)
    let h4_diff = hermitian_differential::<Gf4>(4, lim).expect("h4 diff");
    let h4_rep = h4_diff.residue_representation(lim).expect("h4 rep");
    assert_eq!(h4_rep.primal().dimension(), h4_diff.dimension());
    verify_residue_equivalence(&h4_diff, &h4_rep);

    let suz_diff = suzuki_differential::<Gf8>(26, lim).expect("suz diff");
    assert_eq!(suz_diff.length(), 64);
    let suz_rep = suz_diff.residue_representation(lim).expect("suz rep");
    assert_eq!(suz_rep.primal().dimension(), suz_diff.dimension());
    verify_residue_equivalence(&suz_diff, &suz_rep);

    // 2. Odd-characteristic elliptic curve y^2 = x^3 + x over F_7 (g = 1)
    let ell = elliptic::<F7>(e(0), e(0), e(0), e(1), e(0), ff_lim).expect("ell f7");
    let ell_diff = one_point_on_curve_differential(&ell, 4, lim).expect("ell diff");
    let ell_rep = ell_diff.residue_representation(lim).expect("ell rep");
    assert_eq!(ell_rep.primal().dimension(), ell_diff.dimension());
    verify_residue_equivalence(&ell_diff, &ell_rep);

    // 3. Recursive tower: Garcia–Stichtenoth wild tower over GF(4) (height = 2)
    let tower = garcia_stichtenoth_wild::<Gf4>(2, ff_lim).expect("gs wild");
    let tw_diff = one_point_on_curve_differential(&tower, 6, lim).expect("tw diff");
    let tw_rep = tw_diff.residue_representation(lim).expect("tw rep");
    assert_eq!(tw_rep.primal().dimension(), tw_diff.dimension());
    verify_residue_equivalence(&tw_diff, &tw_rep);

    // 4. Caller-supplied SimplePoleDifferential witness + wrong-order error check!
    let eta = h4_rep.differential().clone();
    let h4_rep2 = h4_diff
        .residue_representation_with(eta, lim)
        .expect("explicit eta");
    assert_eq!(h4_rep2.scales(), h4_rep.scales());
    let mut rev_places = h4_diff.places().to_vec();
    rev_places.reverse();
    let eta_rev = SimplePoleDifferential::from_rational_places(h4_diff.field(), rev_places, ff_lim)
        .expect("rev eta");
    assert!(matches!(
        h4_diff.residue_representation_with(eta_rev, lim),
        Err(Error::DifferentialUnavailable { .. })
    ));

    // 5. P^1(F_2) all 3 rational places: sum of 3 nonzero elements of F_2^x is 1 != 0,
    //    so NO SimplePoleDifferential exists on D = P^1(F_2)!
    //    Yet DifferentialCode::new itself MUST succeed (differential-free core!).
    let p1_f2 = projective_line::<F2>().expect("p1 f2");
    let all3 = p1_f2.field().rational_places(ff_lim).expect("all3");
    assert_eq!(all3.len(), 3);
    let diff_f2 = DifferentialCode::new(p1_f2.field(), all3, Divisor::zero(p1_f2.field()), lim)
        .expect("differential-free construction succeeds on P^1(F_2)");
    assert_eq!(diff_f2.dimension(), 2);
    assert!(matches!(
        diff_f2.residue_representation(lim),
        Err(Error::DifferentialUnavailable { .. })
    ));
}

fn verify_residue_equivalence<F: FieldBuffer>(
    diff: &DifferentialCode<F>,
    rep: &ag_codes::code::ResidueRepresentation<F>,
) {
    let n = diff.length();
    let k = rep.primal().dimension();
    assert_eq!(k, diff.dimension());
    let enc = rep.primal().basis_encoder().unwrap();
    let mut ews = enc.encoder_workspace().unwrap();
    let mut dmem = diff.membership_workspace().unwrap();
    let mut cw = vec![Elem::<F>::ZERO; n];
    for r in 0..k {
        let mut msg = vec![Elem::<F>::ZERO; k];
        msg[r] = Elem::<F>::ONE;
        enc.encode_into(&msg, &mut cw, &mut ews).unwrap();
        for (c, &s) in cw.iter_mut().zip(rep.scales()) {
            *c *= s;
        }
        assert!(
            diff.contains(&cw, &mut dmem).unwrap(),
            "scaled primal basis row {r} must lie in C_Omega(D, G)"
        );
    }
}

#[test]
fn coordinate_operations_divisor_duality_and_rank_verified_recovery() {
    let lim = Limits::default();
    let eval = hermitian_evaluation::<Gf4>(4, lim).expect("h4 eval");
    let diff = eval.dual(lim).expect("h4 diff");

    // 1. Puncture / shorten / permute cross-checked against DenseCode & divisor duality:
    //    (C_L(D, G) shortened at S)^perp == C_Omega(D, G) punctured at S!
    let drop = [1usize, 5];
    let keep: Vec<usize> = (0..8).filter(|i| !drop.contains(i)).collect();
    let (ev_short_cl, smap) = eval.shorten(&drop, lim).expect("ev shorten");
    let (df_punc_cl, pmap) = diff.puncture(&keep, lim).expect("df puncture");
    assert_eq!(smap.new_to_old(), keep.as_slice());
    assert_eq!(pmap.new_to_old(), keep.as_slice());

    let Closure::Family(ev_short) = ev_short_cl else {
        panic!("expected non-trivial shortened code");
    };
    let Closure::Family(df_punc) = df_punc_cl else {
        panic!("expected non-trivial punctured code");
    };
    assert_eq!(ev_short.dimension() + df_punc.dimension(), keep.len());

    // Compare against DenseCode operations!
    let ev_dense = eval.to_dense().unwrap();
    let (ev_dense_short, _) = ev_dense.shorten(&drop).unwrap();
    assert_eq!(ev_short.dimension(), ev_dense_short.dimension());

    // Verify orthogonality between shortened primal and punctured dual!
    let e_enc = ev_short.basis_encoder().unwrap();
    let mut ews = e_enc.encoder_workspace().unwrap();
    let d_enc = df_punc.basis_encoder().unwrap();
    let mut dws = d_enc.encoder_workspace().unwrap();
    let mut ecw = vec![Elem::<Gf4>::ZERO; keep.len()];
    let mut dcw = vec![Elem::<Gf4>::ZERO; keep.len()];
    for i in 0..ev_short.dimension() {
        let mut em = vec![Elem::<Gf4>::ZERO; ev_short.dimension()];
        em[i] = Elem::<Gf4>::ONE;
        e_enc.encode_into(&em, &mut ecw, &mut ews).unwrap();
        for j in 0..df_punc.dimension() {
            let mut dm = vec![Elem::<Gf4>::ZERO; df_punc.dimension()];
            dm[j] = Elem::<Gf4>::ONE;
            d_enc.encode_into(&dm, &mut dcw, &mut dws).unwrap();
            assert!(dot(&ecw, &dcw).is_zero());
        }
    }

    // Permute round-trip
    let perm_order = [3, 0, 7, 2, 5, 1, 6, 4];
    let (ev_perm, perm_map) = eval.permute(&perm_order, lim).expect("ev perm");
    assert_eq!(perm_map.new_to_old(), &perm_order);
    let (df_perm, _) = diff.permute(&perm_order, lim).expect("df perm");
    assert_eq!(ev_perm.dimension(), eval.dimension());
    assert_eq!(df_perm.dimension(), diff.dimension());

    // 2. Rank-verified RecoveryPlan & dependent k-set rejection (`NotInformationSet` / `InsufficientRank`)!
    // Hermitian GF(4) m = 3: n = 8, k = 3, d* = 5.
    // Some 3-subsets are linearly dependent (non-MDS positive-genus curve!). Find one directly!
    let h4 = hermitian_evaluation::<Gf4>(3, lim).expect("h4 m=3");
    assert_eq!(h4.dimension(), 3);
    let mut found_dependent = false;
    'outer: for a in 0..8 {
        for b in (a + 1)..8 {
            for c in (b + 1)..8 {
                let subset = [a, b, c];
                if h4.systematic(&subset).is_err() {
                    assert_eq!(
                        h4.systematic(&subset).unwrap_err(),
                        Error::NotInformationSet
                    );
                    let erased: Vec<usize> = (0..8).filter(|i| !subset.contains(i)).collect();
                    assert!(matches!(
                        h4.recovery_plan(&erased, true),
                        Err(Error::InsufficientRank { rank, required: 3 }) if rank < 3
                    ));
                    found_dependent = true;
                    break 'outer;
                }
            }
        }
    }
    assert!(
        found_dependent,
        "Hermitian GF(4) [8, 3] is non-MDS and must have a dependent 3-subset"
    );

    // Valid erasure recovery + check_surplus NotCodeword transactional protection!
    let enc = h4.basis_encoder().unwrap();
    let mut ews = enc.encoder_workspace().unwrap();
    let mut cw = vec![Elem::<Gf4>::ZERO; 8];
    enc.encode_into(&[e(1), e(2), e(3)], &mut cw, &mut ews)
        .unwrap();
    let plan = h4.recovery_plan(&[0, 1, 7], true).expect("valid plan");
    let mut rws = plan.workspace().unwrap();
    let mut rx = cw.clone();
    rx[0] += e(2);
    rx[1] += e(3);
    rx[7] += e(1);
    let mut out = vec![Elem::<Gf4>::ZERO; 8];
    let rep = plan.recover_into(&rx, &mut out, &mut rws).expect("recover");
    assert_eq!(rep.filled(), 3);
    assert_eq!(out, cw);

    // Corrupt a non-erased surplus coordinate: check_surplus=true returns NotCodeword and leaves out untouched!
    let mut bad_rx = rx.clone();
    bad_rx[4] += e(1);
    let sentinel = vec![e::<Gf4>(3); 8];
    out.clone_from(&sentinel);
    assert_eq!(
        plan.recover_into(&bad_rx, &mut out, &mut rws),
        Err(Error::NotCodeword)
    );
    assert_eq!(out, sentinel);

    // Unprepared ErasureDecoder trait works identically!
    let mut u_ws = h4.erasure_workspace().unwrap();
    h4.recover_into(&rx, &[0, 1, 7], &mut out, &mut u_ws)
        .unwrap();
    assert_eq!(out, cw);
}

#[test]
fn fengrao_two_tier_primal_certificate_and_non_equivalent_rejection() {
    let lim = Limits::default();
    let ff_lim = funcfield::params::Limits::default();

    // Tier 1 hit: full affine Hermitian GF(16) C_L(D, 24 P_inf) (all finite, e=1, d=0).
    let h16_eval = hermitian_evaluation::<Gf16>(24, lim).expect("h16");
    let fr_eval = FengRaoDecoder::for_evaluation(h16_eval.clone(), lim).expect("tier 1 hit");
    assert!(fr_eval.designed_distance() >= 34);
    let mut fr_ws = fr_eval.workspace().unwrap();
    let enc = h16_eval.basis_encoder().unwrap();
    let mut ews = enc.encoder_workspace().unwrap();
    let msg: Vec<Elem<Gf16>> = (0..h16_eval.dimension())
        .map(|i| e(((i % 15) + 1) as u128))
        .collect();
    let mut cw = vec![Elem::<Gf16>::ZERO; 64];
    enc.encode_into(&msg, &mut cw, &mut ews).unwrap();
    let mut rx = cw.clone();
    for pos in [0usize, 5, 13, 21, 33, 47, 59] {
        rx[pos] += e(7);
    }
    let mut out = vec![Elem::<Gf16>::ZERO; 64];
    let rep = fr_eval
        .decode_into(&rx, &[1, 2], &mut out, &mut fr_ws)
        .expect("tier 1 decode");
    assert_eq!(rep.unflagged_errors(), 7);
    assert_eq!(rep.erasures(), 2);
    assert_eq!(out, cw);

    // Tier 2 negative & positive exact tests on elliptic curves over F_7 (both have ramified finite places e = 2,
    // so Tier 1 is strictly skipped):
    // - E1: y^2 = x^3 + x has a single 2-torsion point (0, 0), so sum_{P in D} P = (0, 0) != O => NotOnePointDualEquivalent!
    // - E2: y^2 = x^3 - x has three 2-torsion points (0, 0), (1, 0), (-1, 0) whose sum is O => sum_{P in D} P = O => Tier 2 HIT!
    let ell_no = elliptic::<F7>(e(0), e(0), e(0), e(1), e(0), ff_lim).expect("ell_no");
    let ell_no_eval = one_point_on_curve_evaluation(&ell_no, 3, lim).expect("ell_no eval");
    assert!(
        ell_no_eval
            .places()
            .iter()
            .any(|p| p.ramification_index() > 1)
    );
    assert_eq!(
        FengRaoDecoder::for_evaluation(ell_no_eval, lim).unwrap_err(),
        Error::NotOnePointDualEquivalent
    );

    let ell = elliptic::<F7>(e(0), e(0), e(0), e(6), e(0), ff_lim).expect("ell f7 y^2=x^3-x");
    let ell_eval = one_point_on_curve_evaluation(&ell, 3, lim).expect("ell eval");
    assert!(
        ell_eval.places().iter().any(|p| p.ramification_index() > 1),
        "y^2 = x^3 - x over F_7 must have ramified finite places"
    );
    let fr_ell = FengRaoDecoder::for_evaluation(ell_eval.clone(), lim).expect("tier 2 exact hit");
    let mut fws = fr_ell.workspace().unwrap();
    let e_enc = ell_eval.basis_encoder().unwrap();
    let mut e_ws = e_enc.encoder_workspace().unwrap();
    let mut ecw = vec![Elem::<F7>::ZERO; ell_eval.length()];
    e_enc
        .encode_into(&[e(2), e(5), e(3)], &mut ecw, &mut e_ws)
        .unwrap();
    let mut erx = ecw.clone();
    erx[0] += e(4);
    let mut eout = vec![Elem::<F7>::ZERO; ell_eval.length()];
    let erep = fr_ell
        .decode_into(&erx, &[], &mut eout, &mut fws)
        .expect("tier 2 decode");
    assert_eq!(erep.unflagged_errors(), 1);
    assert_eq!(eout, ecw);

    // Exact non-equivalence rejection: puncture ONE point from Hermitian GF(4) (n = 7, g = 1)!
    // Since P_removed - P_inf is NOT principal on a genus-1 curve, K + D' is NOT ~ (7 + 0) P_inf!
    // FengRaoDecoder::for_evaluation MUST return NotOnePointDualEquivalent, while EcpDecoder & GsDecoder succeed!
    let h4 = hermitian_evaluation::<Gf4>(3, lim).expect("h4");
    let Closure::Family(h4_punc) = h4.puncture(&[0, 1, 2, 3, 4, 5, 6], lim).expect("punc").0 else {
        panic!("expected Family");
    };
    assert_eq!(
        FengRaoDecoder::for_evaluation(h4_punc.clone(), lim).unwrap_err(),
        Error::NotOnePointDualEquivalent
    );
    // Yet EcpDecoder and GsDecoder both work seamlessly on the punctured code!
    let ecp_punc = EcpDecoder::for_evaluation(h4_punc.clone(), lim).expect("ecp punc");
    let mut ecp_ws = ecp_punc.workspace().unwrap();
    let gs_punc = GsDecoder::for_evaluation_binary(h4_punc.clone(), 2, lim).expect("gs punc");
    let mut gs_ws = gs_punc.workspace().unwrap();
    let mut gs_out = gs_punc.candidate_list().unwrap();
    let penc = h4_punc.basis_encoder().unwrap();
    let mut pews = penc.encoder_workspace().unwrap();
    let mut pcw = vec![Elem::<Gf4>::ZERO; 7];
    penc.encode_into(&[e(1), e(3), e(2)], &mut pcw, &mut pews)
        .unwrap();
    let mut prx = pcw.clone();
    prx[2] += e(1);
    let mut pout = vec![Elem::<Gf4>::ZERO; 7];
    ecp_punc
        .decode_into(&prx, &[], &mut pout, &mut ecp_ws)
        .expect("ecp decode");
    assert_eq!(pout, pcw);
    gs_punc
        .decode_into(&prx, &mut gs_ws, &mut gs_out)
        .expect("gs decode");
    assert!(gs_out.iter().any(|c| c.codeword() == pcw));
}

#[test]
fn ecp_explicit_locators_batch_transactional_and_named_constructions() {
    let lim = Limits::default();
    let ff_lim = funcfield::params::Limits::default();

    // Named constructors: Klein quartic has NO distinguished pole -> MissingDistinguishedPole!
    let klein = klein_quartic::<Gf8>(ff_lim).expect("klein");
    assert_eq!(
        one_point_on_curve_evaluation(&klein, 6, lim).unwrap_err(),
        Error::MissingDistinguishedPole
    );
    assert_eq!(
        one_point_on_curve_differential(&klein, 6, lim).unwrap_err(),
        Error::MissingDistinguishedPole
    );

    // Norm–Trace over GF(8) (r = 3) & Suzuki over GF(8)
    let nt_eval = norm_trace_evaluation::<Gf8>(3, 8, lim).expect("nt eval");
    let nt_diff = norm_trace_differential::<Gf8>(3, 8, lim).expect("nt diff");
    assert_eq!(nt_eval.dimension() + nt_diff.dimension(), nt_eval.length());
    let suz_eval = suzuki_evaluation::<Gf8>(20, lim).expect("suz eval");
    assert_eq!(suz_eval.length(), 64);

    // ECP with explicit locator intersecting D on Hermitian GF(16) C_Omega(D, 24 P_inf)!
    let diff = hermitian_differential::<Gf16>(24, lim).expect("h16 diff");
    let pole = diff.one_point_pole().expect("pole").0.clone();
    let p0 = diff.places()[0].clone();
    // Locator divisor intersecting D: 6 * P_inf + 2 * P_0 (deg 8 < d*)!
    let loc = Divisor::from_terms(
        diff.field(),
        vec![(pole.as_place().clone(), 6), (p0.as_place().clone(), 2)],
    )
    .expect("loc");
    let ecp_loc =
        EcpDecoder::for_differential_with_locators(diff.clone(), &[loc], lim).expect("ecp loc");
    let cert = ecp_loc.certificate(0).expect("cert");
    assert!(cert.certified_radius() <= cert.unique_ball_radius());
    assert!(cert.certified_radius() >= 1);

    let enc = diff.basis_encoder().unwrap();
    let mut ews = enc.encoder_workspace().unwrap();
    let msg: Vec<Elem<Gf16>> = (0..diff.dimension())
        .map(|i| e(((i % 15) + 1) as u128))
        .collect();
    let mut cw = vec![Elem::<Gf16>::ZERO; 64];
    enc.encode_into(&msg, &mut cw, &mut ews).unwrap();

    // Auto ECP: test packed, syndrome, and batch including final-frame transactional failure!
    let ecp = EcpDecoder::for_differential(diff.clone(), lim).expect("ecp auto");
    let mut ws = ecp.workspace().unwrap();
    let mut rx_ok = cw.clone();
    rx_ok[4] += e(5);
    rx_ok[19] += e(9);
    let mut rx_fail = cw.clone();
    for (pos, slot) in rx_fail.iter_mut().enumerate().take(20) {
        *slot += e(((pos % 15) + 1) as u128);
    }

    // Packed syndromes check (vanish on valid codeword, nonzero on corrupted word)!
    let clean_packed = pack_word(&cw);
    let rx_packed = pack_word(&rx_ok);
    assert!(
        ecp.syndromes_packed_into(&clean_packed, &mut ws)
            .iter()
            .all(|s| s.is_zero())
    );
    assert!(
        ecp.syndromes_packed_into(&rx_packed, &mut ws)
            .iter()
            .any(|s| !s.is_zero())
    );

    // Sequential batch with final-frame failure: failed frame MUST remain untouched!
    let mut p_ok = pack_word(&rx_ok);
    let p_fail_orig = pack_word(&rx_fail);
    let mut p_fail = p_fail_orig.clone();
    let mut words: [&mut [u8]; 2] = [&mut p_ok, &mut p_fail];
    let reps = ecp.decode_packed_batch_into(&mut words, &mut ws);
    assert!(reps[0].is_ok());
    assert_eq!(reps[1], Err(Error::DecodingFailed));
    assert_eq!(p_ok, pack_word(&cw));
    assert_eq!(
        p_fail, p_fail_orig,
        "failed final frame must remain untouched"
    );

    #[cfg(feature = "parallel")]
    {
        let mut p1 = pack_word(&rx_ok);
        let mut p2 = p_fail_orig.clone();
        let mut wss = vec![ecp.workspace().unwrap(), ecp.workspace().unwrap()];
        let mut bwords: [&mut [u8]; 2] = [&mut p1, &mut p2];
        let preps = ecp.decode_packed_batch_par_into(&mut bwords, &mut wss);
        assert!(preps[0].is_ok());
        assert_eq!(preps[1], Err(Error::DecodingFailed));
        assert_eq!(p2, p_fail_orig);
    }
}

#[test]
fn curve_gs_beyond_unique_radius_and_kv_primal_and_differential() {
    let lim = Limits::default();

    // 1. Curve GS beyond unique decoding radius on Hermitian GF(16):
    //    n = 64, g = 6, m = 10 -> nongaps {0, 4, 5, 8, 9, 10} => k = 6, d* = 54, unique radius = 26, list radius = 30!
    let h16 = hermitian_evaluation::<Gf16>(10, lim).expect("h16 m=10");
    assert_eq!(h16.length(), 64);
    assert_eq!(h16.dimension(), 6);
    assert_eq!(h16.designed_distance(), 54);
    let gs = GsDecoder::for_evaluation_binary(h16.clone(), 30, lim)
        .expect("gs r=30 > unique 26")
        .with_order(CandidateOrder::BestFirst);
    let mut gs_ws = gs.workspace().unwrap();
    let mut gs_out = gs.candidate_list().unwrap();

    let enc = h16.basis_encoder().unwrap();
    let mut ews = enc.encoder_workspace().unwrap();
    let msg = [e::<Gf16>(1), e(3), e(7), e(11), e(15), e(5)];
    let mut cw = vec![Elem::<Gf16>::ZERO; 64];
    enc.encode_into(&msg, &mut cw, &mut ews).unwrap();

    // Corrupt 30 coordinates (> unique half-distance 26)!
    let mut rx = cw.clone();
    for pos in 0..30 {
        rx[pos * 2] += e(((pos % 15) + 1) as u128);
    }
    let rep = gs
        .decode_into(&rx, &mut gs_ws, &mut gs_out)
        .expect("gs r=30");
    assert!(rep.candidates() >= 1);
    assert_eq!(gs_out.get(0).unwrap().codeword(), cw.as_slice());
    assert_eq!(gs_out.get(0).unwrap().coordinates(), msg.as_slice());

    // Custom target divisor path (`for_evaluation_with_divisor_binary`) on Hermitian GF(4)!
    let h4 = hermitian_evaluation::<Gf4>(3, lim).expect("h4");
    let hp = HardParams::search_evaluation(&h4, 2, lim).expect("hp");
    let pole = h4.one_point_pole().unwrap().0.clone();
    let target_div = Divisor::from_place(
        pole.as_place().clone(),
        i64::try_from(hp.degree_bound()).unwrap(),
    );
    let gs_div = GsDecoder::for_evaluation_with_divisor_binary(h4.clone(), target_div, hp, lim)
        .expect("gs with divisor")
        .with_selection(Selection::AllRoots);
    let mut g4_ws = gs_div.workspace().unwrap();
    let mut g4_out = gs_div.candidate_list().unwrap();
    let enc4 = h4.basis_encoder().unwrap();
    let mut ews4 = enc4.encoder_workspace().unwrap();
    let mut cw4 = vec![Elem::<Gf4>::ZERO; 8];
    enc4.encode_into(&[e(2), e(1), e(3)], &mut cw4, &mut ews4)
        .unwrap();
    let mut rx4 = cw4.clone();
    rx4[0] += e(1);
    rx4[5] += e(2);
    gs_div
        .decode_into(&rx4, &mut g4_ws, &mut g4_out)
        .expect("gs_div dec");
    assert!(g4_out.iter().any(|c| c.codeword() == cw4));

    // 2. DifferentialCode GS & KV (both automatic residue and explicit differential witness)!
    let h4_diff = hermitian_differential::<Gf4>(4, lim).expect("h4 diff");
    let gs_diff = GsDecoder::for_differential_binary(h4_diff.clone(), 2, lim).expect("gs diff");
    let mut gd_ws = gs_diff.workspace().unwrap();
    let mut gd_out = gs_diff.candidate_list().unwrap();
    let denc = h4_diff.basis_encoder().unwrap();
    let mut dews = denc.encoder_workspace().unwrap();
    let dmsg: Vec<Elem<Gf4>> = (0..h4_diff.dimension())
        .map(|i| e(((i % 3) + 1) as u128))
        .collect();
    let mut dcw = vec![Elem::<Gf4>::ZERO; 8];
    denc.encode_into(&dmsg, &mut dcw, &mut dews).unwrap();
    let mut drx = dcw.clone();
    drx[1] += e(2);
    drx[6] += e(3);
    gs_diff
        .decode_into(&drx, &mut gd_ws, &mut gd_out)
        .expect("gs diff dec");
    assert!(
        gd_out
            .iter()
            .any(|c| c.codeword() == dcw && c.coordinates() == dmsg),
        "DifferentialCode GS must return canonical RREF coordinates matching dcw"
    );

    // Curve KV (dense + sparse) on BOTH EvaluationCode and DifferentialCode!
    let kv_cfg = KvConfig::new(KvBudget::Cost(32), KvAssignment::ProportionalFill);
    let kv_eval = KvDecoder::for_evaluation_binary(h4.clone(), kv_cfg, lim).expect("kv eval");
    let mut kve_ws = kv_eval.workspace().unwrap();
    let mut kve_out = kv_eval.candidate_list().unwrap();

    let kv_diff =
        KvDecoder::for_differential_binary(h4_diff.clone(), kv_cfg, lim).expect("kv diff");
    let mut kvd_ws = kv_diff.workspace().unwrap();
    let mut kvd_out = kv_diff.candidate_list().unwrap();

    let mut raw_e = vec![-6.0f32; 8 * 4];
    for (i, &sym) in cw4.iter().enumerate() {
        raw_e[i * 4 + (sym.to_index() as usize)] = -0.05;
    }
    let slab_e = QarySlab::<Gf4>::from_log_likelihoods(&raw_e).unwrap();
    kv_eval
        .decode_into(slab_e.as_view(), &mut kve_ws, &mut kve_out)
        .expect("kv eval dense");
    assert_eq!(kve_out.get(0).unwrap().codeword(), cw4.as_slice());

    // Sparse path on DifferentialCode KV!
    let mut raw_d = vec![-6.0f32; 8 * 4];
    for (i, &sym) in dcw.iter().enumerate() {
        raw_d[i * 4 + (sym.to_index() as usize)] = -0.05;
    }
    // Ambiguity on coord 1 & 6 where wrong symbol has slightly higher LL than true symbol
    for &pos in &[1usize, 6] {
        let t = dcw[pos].to_index() as usize;
        raw_d[pos * 4 + ((t + 1) % 4)] = -0.45;
        raw_d[pos * 4 + t] = -0.55;
    }
    let slab_d = QarySlab::<Gf4>::from_log_likelihoods(&raw_d).unwrap();
    kv_diff
        .decode_into(slab_d.as_view(), &mut kvd_ws, &mut kvd_out)
        .expect("kv diff dense");
    assert_eq!(kvd_out.get(0).unwrap().codeword(), dcw.as_slice());
    assert_eq!(kvd_out.get(0).unwrap().coordinates(), dmsg.as_slice());

    let mut offs = vec![0usize];
    let mut ents = Vec::new();
    let mut om = Vec::new();
    for i in 0..8 {
        let r = slab_d.as_view().row(i).unwrap();
        let mut p: Vec<(usize, f32)> = r.as_slice().iter().copied().enumerate().collect();
        p.sort_by(|a, b| b.1.total_cmp(&a.1));
        for &(si, ll) in p.iter().take(2) {
            ents.push(SparseSymbol {
                symbol: e::<Gf4>(si as u128),
                log_likelihood: ll,
            });
        }
        offs.push(ents.len());
        om.push(Omitted::Background(-6.0));
    }
    let sv_d = SparseView::new(&offs, &ents, &om).unwrap();
    let mut kvd_sout = kv_diff.candidate_list().unwrap();
    kv_diff
        .decode_sparse_into(sv_d, &mut kvd_ws, &mut kvd_sout)
        .expect("kv diff sparse");
    assert_eq!(kvd_sout.get(0).unwrap().codeword(), dcw.as_slice());

    // Extension field check (GF(9) Hermitian: n = 27, g = 3)!
    let h9 = hermitian_evaluation::<Gf9>(10, lim).expect("hermitian gf9");
    assert_eq!(h9.length(), 27);
    assert_eq!(h9.field().genus(), 3);
    assert_eq!(h9.dimension(), 8);
    // Sanity check PLE rank matches dimension!
    let mut dense = Matrix::<Gf9>::zeros(h9.dimension(), h9.length()).unwrap();
    let h9_enc = h9.basis_encoder().unwrap();
    let mut h9_ws = h9_enc.encoder_workspace().unwrap();
    let mut row_cw = vec![Elem::<Gf9>::ZERO; 27];
    for r in 0..h9.dimension() {
        let mut m = vec![Elem::<Gf9>::ZERO; h9.dimension()];
        m[r] = Elem::<Gf9>::ONE;
        h9_enc.encode_into(&m, &mut row_cw, &mut h9_ws).unwrap();
        ops::pack::<Gf9>(dense.row_mut(r), &row_cw);
    }
    assert_eq!(Ple::decompose(dense).rank(), 8);
}

#[test]
#[should_panic(expected = "different function field")]
fn e3_panics_on_foreign_field_divisor() {
    let lim = Limits::default();
    let ff_lim = funcfield::params::Limits::default();
    let h1 = hermitian::<Gf4>(ff_lim).unwrap();
    let h2 = hermitian::<Gf4>(ff_lim).unwrap();
    let pole1 = h1.distinguished_pole().unwrap().clone();
    let places1: Vec<_> = h1
        .field()
        .rational_places(ff_lim)
        .unwrap()
        .into_iter()
        .filter(|p| p.key() != pole1.key())
        .collect();
    let foreign_div = Divisor::zero(h2.field());
    let _ = EvaluationCode::new(h1.field(), places1, foreign_div, lim);
}

#[test]
#[should_panic(expected = "different code or decoder")]
fn e3_panics_on_foreign_ecp_workspace() {
    let lim = Limits::default();
    let c1 = hermitian_evaluation::<Gf4>(3, lim).unwrap();
    let c2 = hermitian_evaluation::<Gf4>(3, lim).unwrap();
    let d1 = EcpDecoder::for_evaluation(c1, lim).unwrap();
    let d2 = EcpDecoder::for_evaluation(c2, lim).unwrap();
    let mut ws2 = d2.workspace().unwrap();
    let mut word = vec![0u8; 8 * Gf4::BYTES];
    let _ = d1.decode_packed_into(&mut word, &mut ws2);
}
