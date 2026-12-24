//! Comprehensive public-surface coverage across `Limits`, `Debug` impls,
//! `CandidateList`/`ListReport`/`ExactScore`/`KvConfig`/`HardParams`,
//! non-binary curve GS/KV, explicit differential GS/KV, sequential and
//! Rayon parallel batch decoders, and boundary/error branches.

#![forbid(unsafe_code)]
#![warn(clippy::pedantic)]
#![allow(
    clippy::similar_names,
    clippy::many_single_char_names,
    clippy::too_many_lines,
    clippy::cast_possible_truncation,
    clippy::assert_is_empty
)]

use ag_codes::error::Error;
use ag_codes::list::{
    CandidateList, CandidateMetrics, CandidateOrder, ExactScore, GsDecoder, KvAssignment, KvBudget,
    KvConfig, KvDecoder, Selection, UniformRowPolicy,
};
use ag_codes::params::Limits;
use ag_codes::rational::RationalCode;
use fgf::binary::Polynomial as BinaryPoly;
use fgf::prime::Residue;
use fgf::{Elem, FieldBuffer, FieldElem, FiniteField};
use grs_codec::code::ProjectivePoint;
use gs_engine::kv::{Omitted, SparseSymbol, SparseView};
use linear_code::code::{Closure, Code, Dimension, Encoder, Membership};
use linear_code::decode::{ErasureDecoder, UniqueDecoder};
use softmetric::qary::QarySlab;

type Gf4 = FiniteField<2, 2, BinaryPoly<0x7>>;
type F5 = FiniteField<5, 1, Residue>;
type F7 = FiniteField<7, 1, Residue>;

fn e<F: FieldBuffer>(i: u128) -> Elem<F> {
    Elem::<F>::from_index(i).expect("idx")
}

#[test]
fn limits_builders_getters_and_debug_format() {
    let lim = Limits::default()
        .with_max_code_length(1024)
        .with_max_dimension(512)
        .with_max_workspace_bytes(4 * 1024 * 1024)
        .with_max_list_size(16)
        .with_max_multiplicity(8)
        .with_max_constraints(4096)
        .with_max_horizon(256)
        .with_max_divisor_degree(2048)
        .with_max_extension_degree(16)
        .with_max_genus(64);
    assert_eq!(lim.max_code_length(), 1024);
    assert_eq!(lim.max_dimension(), 512);
    assert_eq!(lim.max_workspace_bytes(), 4 * 1024 * 1024);
    assert_eq!(lim.max_list_size(), 16);
    assert_eq!(lim.max_multiplicity(), 8);
    assert_eq!(lim.max_constraints(), 4096);
    assert_eq!(lim.max_horizon(), 256);
    assert_eq!(lim.max_divisor_degree(), 2048);
    assert_eq!(lim.max_extension_degree(), 16);
    assert_eq!(lim.max_genus(), 64);
    assert!(!format!("{lim:?}").is_empty());

    // Trigger ResourceLimit ceilings on GS/KV builders.
    let c = RationalCode::<F7>::indexed(6, 3, false).unwrap();
    let tiny_len = Limits::default().with_max_code_length(2);
    assert!(matches!(
        GsDecoder::for_rational(c.clone(), 1, tiny_len),
        Err(Error::ResourceLimit { .. })
    ));
    let tiny_dim = Limits::default().with_max_dimension(1);
    assert!(matches!(
        GsDecoder::for_rational(c.clone(), 1, tiny_dim),
        Err(Error::ResourceLimit { .. })
    ));
    assert!(matches!(
        KvDecoder::for_rational(
            c,
            KvConfig::new(KvBudget::Cost(16), KvAssignment::Proportional),
            tiny_len
        ),
        Err(Error::ResourceLimit { .. })
    ));
}

#[test]
fn rational_surface_debug_endpoints_and_list_batches() {
    let lim = Limits::default();

    // k = 0 code operations, Debug, RecoveryPlan check_surplus = false, ErasureDecoder, UniqueDecoder!
    let c0 = RationalCode::<F5>::indexed(5, 0, false).unwrap();
    assert!(!format!("{c0:?}").is_empty());
    let mut rws0 = c0.membership_workspace().unwrap();
    assert!(!format!("{rws0:?}").is_empty());
    let (p0, _) = c0.puncture(&[0, 2, 4]);
    assert!(matches!(p0, Closure::Zero(z) if z.length() == 3));
    let (s0, _) = c0.shorten(&[1, 3]);
    assert!(matches!(s0, Closure::Zero(z) if z.length() == 3));
    let (perm0, _) = c0.permute(&[4, 3, 2, 1, 0]);
    assert_eq!(perm0.dimension(), 0);

    // k == 0 ErasureDecoder & UniqueDecoder (including decoding failure & surplus non-zero)
    let mut out0 = vec![e::<F5>(1); 5];
    let zeros5 = vec![Elem::<F5>::ZERO; 5];
    assert_eq!(UniqueDecoder::code(&c0).length(), 5);
    assert_eq!(ErasureDecoder::code(&c0).length(), 5);
    let rep_er0 = c0
        .recover_into(&zeros5, &[0, 1], &mut out0, &mut rws0)
        .unwrap();
    assert_eq!(rep_er0.filled(), 2);
    assert!(!format!("{rep_er0:?}").is_empty());
    let mut bad0 = zeros5.clone();
    bad0[3] = Elem::<F5>::ONE;
    assert_eq!(
        c0.recover_into(&bad0, &[0, 1], &mut out0, &mut rws0),
        Err(Error::NotCodeword)
    );
    // RecoveryPlan with check_surplus = false ignores bad surplus!
    let rp0_nosurp = c0.recovery_plan(&[0, 1], false).unwrap();
    assert!(!rp0_nosurp.check_surplus());
    assert!(!format!("{rp0_nosurp:?}").is_empty());
    let mut rp0_ws = rp0_nosurp.workspace().unwrap();
    assert_eq!(rp0_ws.length(), 5);
    assert_eq!(rp0_ws.dimension(), 0);
    assert!(!format!("{rp0_ws:?}").is_empty());
    rp0_nosurp
        .recover_into(&bad0, &mut out0, &mut rp0_ws)
        .unwrap();
    assert!(out0.iter().all(|x| x.is_zero()));

    // k == 0 UniqueDecoder fails when errors > (n - s)/2!
    let mut too_many = vec![e::<F5>(1); 5];
    too_many[0] = Elem::<F5>::ZERO;
    assert_eq!(
        c0.decode_into(&too_many, &[0], &mut out0, &mut rws0),
        Err(Error::DecodingFailed)
    );

    // k == 0 GS and KV return NoDecodingRadius!
    assert_eq!(
        GsDecoder::for_rational(c0.clone(), 1, lim).unwrap_err(),
        Error::NoDecodingRadius
    );
    assert_eq!(
        KvDecoder::for_rational(
            c0,
            KvConfig::new(KvBudget::Cost(16), KvAssignment::Proportional),
            lim
        )
        .unwrap_err(),
        Error::NoDecodingRadius
    );

    // ExactScore default/f64 + CandidateList growth/clear/getters + KvConfig getters + Debug!
    let sc_z = ExactScore::default();
    assert!(sc_z.as_f64() <= 0.0);
    assert!(!format!("{sc_z:?}").is_empty());

    let mut cl = CandidateList::<F5>::with_capacity(1, 2, 5).unwrap();
    assert_eq!(cl.dimension(), 2);
    assert_eq!(cl.code_length(), 5);
    assert_eq!(cl.capacity(), 1);
    assert!(cl.is_empty());
    cl.clear();
    assert!(!format!("{cl:?}").is_empty());

    let kv_cfg = KvConfig::new(KvBudget::Sum(16), KvAssignment::Greedy)
        .with_uniform_rows(UniformRowPolicy::Assign)
        .with_retained_symbols(3);
    assert_eq!(kv_cfg.budget(), KvBudget::Sum(16));
    assert_eq!(kv_cfg.assignment(), KvAssignment::Greedy);
    assert_eq!(kv_cfg.uniform_rows(), UniformRowPolicy::Assign);
    assert_eq!(kv_cfg.retained_symbols(), Some(3));
    assert!(!format!("{kv_cfg:?}").is_empty());
    let kv_prop = KvConfig::new(KvBudget::Cost(16), KvAssignment::Proportional);
    assert_eq!(kv_prop.assignment(), KvAssignment::Proportional);

    // RationalCode encoders, Debug, GsDecoder & KvDecoder batch + getters + erasures!
    let code = RationalCode::<F7>::indexed(6, 2, false).unwrap();
    let enc = code.basis_encoder();
    assert_eq!(enc.code().length(), 6);
    let mut ews = enc.encoder_workspace().unwrap();
    assert_eq!(ews.length(), 6);
    assert_eq!(ews.dimension(), 2);
    assert!(!format!("{enc:?} {ews:?}").is_empty());
    let sys = code.systematic(&[0, 1]).unwrap();
    assert_eq!(sys.code().dimension(), 2);
    assert!(!format!("{sys:?}").is_empty());

    let mut cw = vec![Elem::<F7>::ZERO; 6];
    enc.encode_into(&[e(2), e(5)], &mut cw, &mut ews).unwrap();
    let mut rx = cw.clone();
    rx[0] += e(3);
    rx[3] += e(1);

    // GS decoder getters, Debug, AllRoots, BestFirst, erasures, small CandidateList growth!
    let gs = GsDecoder::for_rational(code.clone(), 2, lim)
        .unwrap()
        .with_selection(Selection::AllRoots)
        .with_order(CandidateOrder::BestFirst);
    assert_eq!(gs.code().length(), 6);
    assert_eq!(gs.selection(), Selection::AllRoots);
    assert_eq!(gs.order(), CandidateOrder::BestFirst);
    assert_eq!(gs.radius(), 2);
    assert!(!format!("{gs:?}").is_empty());
    let mut gws = gs.workspace().unwrap();
    assert!(!format!("{gws:?}").is_empty());
    let mut gout = CandidateList::<F7>::with_capacity(1, 2, 6).unwrap();
    let rep = gs
        .decode_erasures_into(&rx, &[0], &mut gws, &mut gout)
        .unwrap();
    assert_eq!(rep.active(), 5);
    assert_eq!(rep.erasures(), 1);
    assert_eq!(rep.requested_radius(), Some(2));
    assert!(rep.active_radius().is_some());
    assert_eq!(rep.candidates(), gout.len());
    assert!(rep.certified_candidates() >= 1);
    assert!(rep.multiplicity() >= 1);
    assert!(rep.y_degree() >= 1);
    assert!(rep.weighted_degree() <= 100);
    assert!(!format!("{rep:?}").is_empty());
    let cand0 = gout.get(0).unwrap();
    assert!(!format!("{cand0:?}").is_empty());
    assert!(matches!(cand0.metrics(), CandidateMetrics::Hard { .. }));

    // Full-projective repetition erasures + AllRoots/Canonical coverage!
    let fp_rep = RationalCode::<F5>::extended(6, 1).unwrap();
    let gs_rep = GsDecoder::for_rational(fp_rep.clone(), 3, lim)
        .unwrap()
        .with_selection(Selection::WithinRadius)
        .with_order(CandidateOrder::Canonical);
    assert_eq!(gs_rep.radius(), 3);
    let mut gws_r = gs_rep.workspace().unwrap();
    let mut gout_r = gs_rep.candidate_list().unwrap();
    let cw_r = vec![e::<F5>(2); 6];
    let mut rx_r = cw_r.clone();
    rx_r[0] = e(4);
    rx_r[2] = e(1);
    gs_rep
        .decode_erasures_into(&rx_r, &[0], &mut gws_r, &mut gout_r)
        .unwrap();
    assert!(gout_r.iter().any(|c| c.codeword() == cw_r));

    // Full-projective full-space erasures -> TooManyErasures / NoFeasibleParameters
    let fp_full = RationalCode::<F5>::extended(6, 6).unwrap();
    let gs_full = GsDecoder::for_rational(fp_full, 0, lim).unwrap();
    assert_eq!(gs_full.radius(), 0);
    let mut gws_f = gs_full.workspace().unwrap();
    let mut gout_f = gs_full.candidate_list().unwrap();
    assert!(
        gs_full
            .decode_erasures_into(&cw_r, &[0], &mut gws_f, &mut gout_f)
            .is_err()
    );

    // KV decoder getters, Debug, batch (sequential + parallel), and soft CandidateMetrics!
    let kv = KvDecoder::for_rational(
        code,
        KvConfig::new(KvBudget::Cost(24), KvAssignment::ProportionalFill),
        lim,
    )
    .unwrap()
    .with_order(CandidateOrder::BestFirst);
    assert_eq!(kv.code().length(), 6);
    assert_eq!(kv.order(), CandidateOrder::BestFirst);
    assert_eq!(kv.config().budget(), KvBudget::Cost(24));
    assert!(!format!("{kv:?}").is_empty());
    let mut kws = kv.workspace().unwrap();
    assert!(!format!("{kws:?}").is_empty());

    let mut raw = vec![-6.0f32; 6 * 7];
    for (i, &sym) in cw.iter().enumerate() {
        raw[i * 7 + (sym.to_index() as usize)] = -0.05;
    }
    let slab = QarySlab::<F7>::from_log_likelihoods(&raw).unwrap();
    let views = [slab.as_view(), slab.as_view()];
    let mut kouts = [kv.candidate_list().unwrap(), kv.candidate_list().unwrap()];
    let kreps = kv.decode_batch_into(&views, &mut kws, &mut kouts);
    assert!(kreps[0].is_ok() && kreps[1].is_ok());
    let sm = kouts[0].get(0).unwrap().metrics();
    assert!(matches!(
        sm,
        CandidateMetrics::Soft {
            likelihood,
            certified: true,
            ..
        } if likelihood.as_f64() <= 0.0
    ));

    #[cfg(feature = "parallel")]
    {
        let mut kwss = vec![kv.workspace().unwrap(), kv.workspace().unwrap()];
        let pk = kv.decode_batch_par_into(&views, &mut kwss, &mut kouts);
        assert!(pk[0].is_ok() && pk[1].is_ok());
    }

    // Also test RationalCode::shorten on full/family & projective full-space edge
    let ext_small = RationalCode::<Gf4>::new(
        vec![
            ProjectivePoint::Finite(e(0)),
            ProjectivePoint::Finite(e(1)),
            ProjectivePoint::Infinity,
        ],
        vec![e(1), e(2), e(3)],
        2,
    )
    .unwrap();
    assert_eq!(ext_small.infinity(), Some(2));
    let (sh, _) = ext_small.shorten(&[2]);
    assert!(matches!(sh, Closure::Family(ref c) if c.dimension() == 1));
}

#[cfg(feature = "curve")]
#[test]
fn curve_full_surface_non_binary_batch_accessors_and_errors() {
    use ag_codes::code::{DifferentialCode, EvaluationCode};
    use ag_codes::construction::{hermitian_differential, hermitian_evaluation};
    use ag_codes::decode::{EcpDecoder, FengRaoDecoder};
    use ag_codes::list::HardParams;
    use fgf::ops;
    use funcfield::curves::{elliptic, hermitian, projective_line};
    use funcfield::divisor::Divisor;

    let lim = Limits::default();
    let ff_lim = funcfield::params::Limits::default();

    // 1. EvaluationCode & DifferentialCode accessors, Debug, evaluate_function_into,
    //    check_space, evaluation_plan, one_point_basis, to_dense, shorten/puncture closures,
    //    RecoveryPlan k=0, ErasureDecoder on DifferentialCode, and SupportOverlap / PoleInSupport!
    let curve = hermitian::<Gf4>(ff_lim).unwrap();
    let field = curve.field();
    let pole = curve.distinguished_pole().unwrap().clone();
    let places: Vec<_> = field
        .rational_places(ff_lim)
        .unwrap()
        .into_iter()
        .filter(|p| p.key() != pole.key())
        .collect();

    // Error paths: empty support, duplicate place, PoleInSupport, SupportOverlap, NotOnePoint!
    assert_eq!(
        EvaluationCode::new(field, vec![], Divisor::zero(field), lim).unwrap_err(),
        Error::EmptySupport
    );
    assert!(matches!(
        EvaluationCode::new(
            field,
            vec![places[0].clone(), places[0].clone()],
            Divisor::zero(field),
            lim
        ),
        Err(Error::DuplicatePlace {
            first: 0,
            second: 1
        })
    ));
    assert!(matches!(
        EvaluationCode::one_point(field, places.clone(), places[0].clone(), 2, lim),
        Err(Error::PoleInSupport { index: 0 })
    ));
    let overlap_div = Divisor::from_place(places[1].as_place().clone(), 2);
    assert!(matches!(
        EvaluationCode::new(field, places.clone(), overlap_div, lim),
        Err(Error::SupportOverlap { index: 1 })
    ));

    // Multipoint divisor => NotOnePoint for apery_encoder, one_point_basis, FengRaoDecoder!
    let mp_div = Divisor::from_place(pole.as_place().clone(), 3)
        .add(&Divisor::from_place(places[7].as_place().clone(), 1))
        .unwrap();
    let mp_eval = EvaluationCode::new(field, places[..7].to_vec(), mp_div.clone(), lim).unwrap();
    assert_eq!(mp_eval.apery_encoder(lim).unwrap_err(), Error::NotOnePoint);
    assert_eq!(
        mp_eval.one_point_basis(lim).unwrap_err(),
        Error::NotOnePoint
    );
    assert_eq!(
        FengRaoDecoder::for_evaluation(mp_eval.clone(), lim).unwrap_err(),
        Error::NotOnePoint
    );
    let mp_diff = DifferentialCode::new(field, places[..7].to_vec(), mp_div, lim).unwrap();
    assert_eq!(
        mp_diff.one_point_basis(lim).unwrap_err(),
        Error::NotOnePoint
    );
    assert_eq!(
        FengRaoDecoder::for_differential(mp_diff.clone(), lim).unwrap_err(),
        Error::NotOnePoint
    );
    // Multipoint DifferentialCode::shorten & permute!
    let (mp_sh, _) = mp_diff.shorten(&[0], lim).unwrap();
    assert!(matches!(mp_sh, Closure::Family(_)));
    let _ = mp_diff.permute(&[6, 5, 4, 3, 2, 1, 0], lim).unwrap();
    let (mp_empty, _) = mp_diff.shorten(&[0, 1, 2, 3, 4, 5, 6], lim).unwrap();
    assert!(matches!(mp_empty, Closure::Zero(z) if z.length() == 0));

    // Accessors + Debug on one-point EvaluationCode & DifferentialCode!
    let h4 = hermitian_evaluation::<Gf4>(3, lim).unwrap();
    let h4d = hermitian_differential::<Gf4>(3, lim).unwrap();
    assert!(!format!("{h4:?} {h4d:?}").is_empty());
    assert_eq!(h4.divisor_degree(), 3);
    assert_eq!(h4d.divisor_degree(), 3);
    assert_eq!(h4.divisor().degree().unwrap(), 3);
    assert_eq!(h4d.divisor().degree().unwrap(), 3);
    assert_eq!(h4.independent_basis_indices(), &[0, 1, 2]);
    assert!(h4.one_point_basis(lim).is_ok());
    assert!(h4d.one_point_basis(lim).is_ok());
    assert!(h4d.check_space(lim).is_ok());
    assert!(h4d.evaluation_plan(lim).is_ok());
    assert!(h4d.to_dense().is_ok());
    assert!(h4d.designed_distance() >= 1);
    assert!(!format!("{:?}", h4d.residue_representation(lim).unwrap()).is_empty());

    // EvaluationCode::evaluate_function_into
    let coords = h4.space().coordinates(&[e::<Gf4>(1), e(2), e(3)]);
    let mut fws = funcfield::space::EvaluationWorkspace::<Gf4>::with_capacity(8).unwrap();
    let mut eval_out = vec![Elem::<Gf4>::ZERO; 8];
    h4.evaluate_function_into(&coords, &mut fws, &mut eval_out)
        .unwrap();
    let mut mem_ws = h4.membership_workspace().unwrap();
    assert!(!format!("{mem_ws:?}").is_empty());
    assert!(h4.contains(&eval_out, &mut mem_ws).unwrap());
    assert_eq!(ErasureDecoder::code(&h4).length(), 8);

    // DifferentialCode::shorten, ErasureDecoder::recover_into, SystematicEncoder::extract_into, Debug!
    let (h4d_sh, _) = h4d.shorten(&[0], lim).unwrap();
    assert!(matches!(h4d_sh, Closure::Family(_)));
    let (h4_punc_full, _) = h4.puncture(&[0, 1, 2], lim).unwrap();
    assert!(matches!(h4_punc_full, Closure::Full(_)));
    let (h4_punc_empty, _) = h4.puncture(&[], lim).unwrap();
    assert!(matches!(h4_punc_empty, Closure::Zero(_)));
    let (h4_sh_empty, _) = h4.shorten(&[0, 1, 2, 3, 4, 5, 6, 7], lim).unwrap();
    assert!(matches!(h4_sh_empty, Closure::Zero(_)));
    let (h4d_punc_empty, _) = h4d.puncture(&[], lim).unwrap();
    assert!(matches!(h4d_punc_empty, Closure::Zero(_)));

    let d_info = h4d.default_information_set();
    let d_sys = h4d.systematic(&d_info).unwrap();
    assert_eq!(d_sys.code().dimension(), h4d.dimension());
    let mut d_sws = d_sys.encoder_workspace().unwrap();
    let d_msg: Vec<Elem<Gf4>> = (0..h4d.dimension())
        .map(|i| e(((i % 3) + 1) as u128))
        .collect();
    let mut d_cw = vec![Elem::<Gf4>::ZERO; 8];
    d_sys.encode_into(&d_msg, &mut d_cw, &mut d_sws).unwrap();
    let mut d_ext = vec![Elem::<Gf4>::ZERO; h4d.dimension()];
    d_sys.extract_into(&d_cw, &mut d_ext);
    assert_eq!(d_ext, d_msg);

    let mut d_er_ws = h4d.erasure_workspace().unwrap();
    assert!(!format!("{d_er_ws:?}").is_empty());
    assert_eq!(ErasureDecoder::code(&h4d).length(), 8);
    let mut d_rec = vec![Elem::<Gf4>::ZERO; 8];
    let mut d_rx = d_cw.clone();
    d_rx[7] += e(2);
    h4d.recover_into(&d_rx, &[7], &mut d_rec, &mut d_er_ws)
        .unwrap();
    assert_eq!(d_rec, d_cw);
    // RecoveryPlan with check_surplus = false + k == 0 curve RecoveryPlan + BasisEncoder/AperyEncoder/SystematicEncoder k == 0!
    let d_rp = h4d.recovery_plan(&[7], false).unwrap();
    assert!(!d_rp.check_surplus());
    assert!(!format!("{d_rp:?}").is_empty());
    let mut d_rp_ws = d_rp.workspace().unwrap();
    d_rp.recover_into(&d_rx, &mut d_rec, &mut d_rp_ws).unwrap();
    assert_eq!(d_rec, d_cw);

    let eval_zero = EvaluationCode::new(
        field,
        places.clone(),
        Divisor::from_place(pole.as_place().clone(), -1),
        lim,
    )
    .unwrap();
    let eb0 = eval_zero.basis_encoder().unwrap();
    assert_eq!(eb0.code().dimension(), 0);
    let mut eb0_ws = eb0.encoder_workspace().unwrap();
    eb0.encode_into(&[], &mut d_rec, &mut eb0_ws).unwrap();
    assert!(d_rec.iter().all(|x| x.is_zero()));
    let es0 = eval_zero.systematic(&[]).unwrap();
    assert_eq!(es0.code().dimension(), 0);
    let mut es0_ws = es0.encoder_workspace().unwrap();
    es0.encode_into(&[], &mut d_rec, &mut es0_ws).unwrap();
    let erp0 = eval_zero.recovery_plan(&[0, 1], true).unwrap();
    let mut erp0_ws = erp0.workspace().unwrap();
    erp0.recover_into(&[Elem::<Gf4>::ZERO; 8], &mut d_rec, &mut erp0_ws)
        .unwrap();
    assert_eq!(
        erp0.recover_into(&[e(1); 8], &mut d_rec, &mut erp0_ws),
        Err(Error::NotCodeword)
    );
    let erp0_ns = eval_zero.recovery_plan(&[0, 1], false).unwrap();
    erp0_ns
        .recover_into(&[e(1); 8], &mut d_rec, &mut erp0_ws)
        .unwrap();
    assert!(d_rec.iter().all(|x| x.is_zero()));

    // AperyEncoder k == 0 & Debug & code()!
    let eval_m10 = hermitian_evaluation::<Gf4>(10, lim).unwrap();
    let ap10 = eval_m10.apery_encoder(lim).unwrap();
    assert_eq!(ap10.code().length(), 8);
    assert!(!format!("{ap10:?}").is_empty());
    let diff_zero = hermitian_differential::<Gf4>(10, lim).unwrap();
    assert_eq!(diff_zero.dimension(), 0);
    let db0 = diff_zero.basis_encoder().unwrap();
    assert_eq!(db0.code().dimension(), 0);
    let mut db0_ws = db0.encoder_workspace().unwrap();
    db0.encode_into(&[], &mut d_rec, &mut db0_ws).unwrap();

    // 2. EcpDecoder & FengRaoDecoder full surface: getters, Debug, with_locators on eval,
    //    packed erasures, sequential & parallel batches with erasures, error paths!
    let ecp_e = EcpDecoder::for_evaluation(h4.clone(), lim).unwrap();
    assert_eq!(ecp_e.code().length(), 8);
    assert_eq!(ecp_e.designed_distance(), 5);
    assert!(ecp_e.max_erasures() >= 1);
    assert!(ecp_e.check_count() >= 1);
    assert!(ecp_e.certified_radius(0).is_some());
    assert!(ecp_e.unique_ball_radius(0).is_some());
    let cert = ecp_e.certificate(0).unwrap();
    assert_eq!(cert.designed_distance(), 5);
    assert_eq!(cert.erasures(), 0);
    assert!(cert.certified_radius() <= cert.unique_ball_radius());
    let _ = (cert.locator_degree(), cert.locator_dimension());
    assert!(!format!("{ecp_e:?} {cert:?}").is_empty());
    let mut ecp_ws = ecp_e.workspace().unwrap();
    assert!(!format!("{ecp_ws:?}").is_empty());
    assert_eq!(UniqueDecoder::code(&ecp_e).length(), 8);
    let _ = ecp_e.decode_workspace().unwrap();

    // Explicit locators on EvaluationCode!
    let h4_pole = h4.one_point_pole().unwrap().0.clone();
    let loc_e = Divisor::from_place(h4_pole.as_place().clone(), 2);
    let ecp_eloc = EcpDecoder::for_evaluation_with_locators(h4.clone(), &[loc_e], lim).unwrap();
    assert_eq!(ecp_eloc.designed_distance(), 5);

    // Packed batch with erasures (sequential & parallel) on EcpDecoder & FengRaoDecoder!
    let mut p1 = vec![0u8; 8 * Gf4::BYTES];
    ops::pack::<Gf4>(&mut p1, &eval_out);
    let mut p2 = p1.clone();
    p1[0] ^= 1;
    p2[1] ^= 2;
    let er_list: [&[usize]; 2] = [&[0], &[1]];
    {
        let mut ws_arr: [&mut [u8]; 2] = [&mut p1, &mut p2];
        let reps = ecp_e.decode_packed_batch_with_erasures_into(&mut ws_arr, &er_list, &mut ecp_ws);
        assert!(reps[0].is_ok() && reps[1].is_ok());
    }
    #[cfg(feature = "parallel")]
    {
        p1[0] ^= 1;
        p2[1] ^= 2;
        let mut wss = vec![ecp_e.workspace().unwrap(), ecp_e.workspace().unwrap()];
        let mut ws_arr: [&mut [u8]; 2] = [&mut p1, &mut p2];
        let reps =
            ecp_e.decode_packed_batch_with_erasures_par_into(&mut ws_arr, &er_list, &mut wss);
        assert!(reps[0].is_ok() && reps[1].is_ok());
    }

    let fr_d = FengRaoDecoder::for_differential(h4d.clone(), lim).unwrap();
    assert_eq!(fr_d.code().length(), 8);
    assert!(fr_d.designed_distance() >= 2);
    assert!(fr_d.max_erasures() >= 1);
    assert!(fr_d.max_errors() <= 4);
    assert!(fr_d.max_errors_for_erasures(1).is_some());
    assert!(!format!("{fr_d:?}").is_empty());
    let mut fr_ws = fr_d.workspace().unwrap();
    assert!(!format!("{fr_ws:?}").is_empty());
    assert_eq!(UniqueDecoder::code(&fr_d).length(), 8);
    let _ = fr_d.decode_workspace().unwrap();

    let mut dp1 = vec![0u8; 8 * Gf4::BYTES];
    ops::pack::<Gf4>(&mut dp1, &d_cw);
    let mut dp2 = dp1.clone();
    dp1[0] ^= 1;
    dp2[2] ^= 2;
    {
        let mut dw: [&mut [u8]; 2] = [&mut dp1, &mut dp2];
        let r1 = fr_d.decode_packed_batch_into(&mut dw, &mut fr_ws);
        assert!(r1[0].is_ok() && r1[1].is_ok());
    }
    dp1[0] ^= 1;
    dp2[1] ^= 2;
    {
        let mut dw: [&mut [u8]; 2] = [&mut dp1, &mut dp2];
        let r2 = fr_d.decode_packed_batch_with_erasures_into(&mut dw, &er_list, &mut fr_ws);
        assert!(r2[0].is_ok() && r2[1].is_ok());
    }
    #[cfg(feature = "parallel")]
    {
        dp1[0] ^= 1;
        dp2[2] ^= 2;
        let mut fwss = vec![fr_d.workspace().unwrap(), fr_d.workspace().unwrap()];
        {
            let mut dw: [&mut [u8]; 2] = [&mut dp1, &mut dp2];
            let r3 = fr_d.decode_packed_batch_par_into(&mut dw, &mut fwss);
            assert!(r3[0].is_ok() && r3[1].is_ok());
        }
        dp1[0] ^= 1;
        dp2[1] ^= 2;
        let mut dw: [&mut [u8]; 2] = [&mut dp1, &mut dp2];
        let r4 = fr_d.decode_packed_batch_with_erasures_par_into(&mut dw, &er_list, &mut fwss);
        assert!(r4[0].is_ok() && r4[1].is_ok());
    }

    // ECP & GS error branches (zero-dim & non-injective evaluation)!
    assert_eq!(
        EcpDecoder::for_evaluation(eval_zero.clone(), lim).unwrap_err(),
        Error::NoDecodingRadius
    );
    assert_eq!(
        EcpDecoder::for_differential(diff_zero, lim).unwrap_err(),
        Error::NoDecodingRadius
    );
    assert!(matches!(
        EcpDecoder::for_evaluation(eval_m10.clone(), lim),
        Err(Error::NoDecodingRadius | Error::NonInjectiveEvaluation { .. })
    ));
    let eval_noninj = hermitian_evaluation::<Gf4>(8, lim).unwrap();
    assert!(!eval_noninj.is_evaluation_injective());
    assert!(matches!(
        EcpDecoder::for_evaluation(eval_noninj.clone(), lim),
        Err(Error::NonInjectiveEvaluation { .. } | Error::NoDecodingRadius)
    ));
    assert!(matches!(
        GsDecoder::for_evaluation(eval_noninj, 1, lim),
        Err(Error::NonInjectiveEvaluation { .. })
    ));
    assert_eq!(
        GsDecoder::for_evaluation(eval_zero, 1, lim).unwrap_err(),
        Error::NoDecodingRadius
    );

    // 3. Non-binary (prime field F_7 elliptic) curve GS & KV + explicit differential & divisor + batching!
    let ell = elliptic::<F7>(e(0), e(0), e(0), e(6), e(0), ff_lim).unwrap();
    let e_eval = ag_codes::construction::one_point_on_curve_evaluation(&ell, 3, lim).unwrap();
    let e_diff = ag_codes::construction::one_point_on_curve_differential(&ell, 3, lim).unwrap();
    let en = e_eval.length();
    let ek = e_eval.dimension();
    let edk = e_diff.dimension();

    // HardParams::new, HardParams::search_differential, getters!
    let hp_e = HardParams::search_evaluation(&e_eval, 2, lim).unwrap();
    let hp_explicit = HardParams::new(
        hp_e.multiplicity(),
        hp_e.y_degree(),
        hp_e.degree_bound(),
        hp_e.radius(),
    );
    assert_eq!(hp_explicit.multiplicity(), hp_e.multiplicity());
    assert_eq!(hp_explicit.y_degree(), hp_e.y_degree());
    assert_eq!(hp_explicit.degree_bound(), hp_e.degree_bound());
    assert_eq!(hp_explicit.radius(), hp_e.radius());

    // Non-binary GsDecoder::for_evaluation, for_evaluation_with_divisor, for_differential,
    // for_differential_with_differential (and binary for_differential_with_differential_binary)!
    let gs_e = GsDecoder::for_evaluation(e_eval.clone(), 2, lim)
        .unwrap()
        .with_selection(Selection::WithinRadius)
        .with_order(CandidateOrder::BestFirst);
    assert_eq!(gs_e.radius(), 2);
    let ell_pole = e_eval.one_point_pole().unwrap().0.clone();
    let tdiv = Divisor::from_place(
        ell_pole.as_place().clone(),
        i64::try_from(hp_e.degree_bound()).unwrap(),
    );
    let gs_ediv = GsDecoder::for_evaluation_with_divisor(e_eval.clone(), tdiv, hp_e, lim).unwrap();
    assert_eq!(gs_ediv.radius(), 2);

    let rep_d = e_diff.residue_representation(lim).unwrap();
    let gs_d = GsDecoder::for_differential(e_diff.clone(), 1, lim)
        .unwrap()
        .with_selection(Selection::AllRoots)
        .with_order(CandidateOrder::Canonical);
    assert_eq!(gs_d.radius(), 1);
    let gs_dw = GsDecoder::for_differential_with_witness(
        e_diff.clone(),
        rep_d.differential().clone(),
        1,
        lim,
    )
    .unwrap();
    assert_eq!(gs_dw.radius(), 1);

    let h4_rep = h4d.residue_representation(lim).unwrap();
    let _gs_h4w = GsDecoder::for_differential_with_witness_binary(
        h4d.clone(),
        h4_rep.differential().clone(),
        1,
        lim,
    )
    .unwrap();
    let _kv_h4w = KvDecoder::for_differential_with_witness_binary(
        h4d.clone(),
        h4_rep.differential().clone(),
        KvConfig::new(KvBudget::Cost(24), KvAssignment::ProportionalFill),
        lim,
    )
    .unwrap();

    // Encode elliptic primal & dual codewords, run GS & KV batches (sequential + parallel)!
    let e_enc = e_eval.basis_encoder().unwrap();
    let mut e_ews = e_enc.encoder_workspace().unwrap();
    let emsg: Vec<Elem<F7>> = (0..ek).map(|i| e(((i % 6) + 1) as u128)).collect();
    let mut ecw = vec![Elem::<F7>::ZERO; en];
    e_enc.encode_into(&emsg, &mut ecw, &mut e_ews).unwrap();
    let mut erx = ecw.clone();
    erx[0] += e(2);
    erx[1] += e(4);

    let mut ge_ws = gs_e.workspace().unwrap();
    let mut ge_outs = [
        gs_e.candidate_list().unwrap(),
        gs_e.candidate_list().unwrap(),
    ];
    let e_frames: [&[Elem<F7>]; 2] = [&erx, &ecw];
    let ge_reps = gs_e.decode_batch_into(&e_frames, &mut ge_ws, &mut ge_outs);
    assert!(ge_reps[0].is_ok() && ge_reps[1].is_ok());
    assert!(ge_outs[0].iter().any(|c| c.codeword() == ecw));
    #[cfg(feature = "parallel")]
    {
        let mut ge_wss = vec![gs_e.workspace().unwrap(), gs_e.workspace().unwrap()];
        let ge_preps = gs_e.decode_batch_par_into(&e_frames, &mut ge_wss, &mut ge_outs);
        assert!(ge_preps[0].is_ok() && ge_preps[1].is_ok());
    }

    let d_enc = e_diff.basis_encoder().unwrap();
    let mut d_ews = d_enc.encoder_workspace().unwrap();
    let dmsg: Vec<Elem<F7>> = (0..edk).map(|i| e(((i % 6) + 1) as u128)).collect();
    let mut dcw = vec![Elem::<F7>::ZERO; en];
    d_enc.encode_into(&dmsg, &mut dcw, &mut d_ews).unwrap();
    let mut drx = dcw.clone();
    drx[0] += e(3);
    let mut gd_ws = gs_d.workspace().unwrap();
    let mut gd_outs = [
        gs_d.candidate_list().unwrap(),
        gs_d.candidate_list().unwrap(),
    ];
    let d_frames: [&[Elem<F7>]; 2] = [&drx, &dcw];
    let gd_reps = gs_d.decode_batch_into(&d_frames, &mut gd_ws, &mut gd_outs);
    assert!(gd_reps[0].is_ok() && gd_reps[1].is_ok());
    assert!(gd_outs[0].iter().any(|c| c.codeword() == dcw));
    gs_d.decode_erasures_into(&drx, &[0], &mut gd_ws, &mut gd_outs[0])
        .unwrap();
    #[cfg(feature = "parallel")]
    {
        let mut gd_wss = vec![gs_d.workspace().unwrap(), gs_d.workspace().unwrap()];
        let gd_preps = gs_d.decode_batch_par_into(&d_frames, &mut gd_wss, &mut gd_outs);
        assert!(gd_preps[0].is_ok() && gd_preps[1].is_ok());
    }

    // Non-binary KV on EvaluationCode & DifferentialCode (including explicit differential, sparse, batch)!
    let kv_cfg = KvConfig::new(KvBudget::Cost(24), KvAssignment::ProportionalFill);
    let kv_e = KvDecoder::for_evaluation(e_eval, kv_cfg, lim)
        .unwrap()
        .with_order(CandidateOrder::BestFirst);
    let kv_d = KvDecoder::for_differential(e_diff.clone(), kv_cfg, lim)
        .unwrap()
        .with_order(CandidateOrder::Canonical);
    let _kv_dw =
        KvDecoder::for_differential_with_witness(e_diff, rep_d.differential().clone(), kv_cfg, lim)
            .unwrap();

    let mut raw_e = vec![-6.0f32; en * 7];
    for (i, &sym) in ecw.iter().enumerate() {
        raw_e[i * 7 + (sym.to_index() as usize)] = -0.05;
    }
    let sl_e = QarySlab::<F7>::from_log_likelihoods(&raw_e).unwrap();
    let mut kve_ws = kv_e.workspace().unwrap();
    let mut kve_outs = [
        kv_e.candidate_list().unwrap(),
        kv_e.candidate_list().unwrap(),
    ];
    let sl_ev = [sl_e.as_view(), sl_e.as_view()];
    let ke_reps = kv_e.decode_batch_into(&sl_ev, &mut kve_ws, &mut kve_outs);
    assert!(ke_reps[0].is_ok() && ke_reps[1].is_ok());
    assert_eq!(kve_outs[0].get(0).unwrap().codeword(), ecw.as_slice());

    // Sparse EvaluationCode KV!
    let mut offs_e = vec![0usize];
    let mut ents_e = Vec::new();
    let mut om_e = Vec::new();
    for &sym in &ecw {
        ents_e.push(SparseSymbol {
            symbol: sym,
            log_likelihood: 0.0,
        });
        offs_e.push(ents_e.len());
        om_e.push(Omitted::Background(-6.0));
    }
    let sv_e = SparseView::new(&offs_e, &ents_e, &om_e).unwrap();
    kv_e.decode_sparse_into(sv_e, &mut kve_ws, &mut kve_outs[0])
        .unwrap();
    assert_eq!(kve_outs[0].get(0).unwrap().codeword(), ecw.as_slice());

    #[cfg(feature = "parallel")]
    {
        let mut kve_wss = vec![kv_e.workspace().unwrap(), kv_e.workspace().unwrap()];
        let ke_preps = kv_e.decode_batch_par_into(&sl_ev, &mut kve_wss, &mut kve_outs);
        assert!(ke_preps[0].is_ok() && ke_preps[1].is_ok());
    }

    let mut raw_d = vec![-6.0f32; en * 7];
    for (i, &sym) in dcw.iter().enumerate() {
        raw_d[i * 7 + (sym.to_index() as usize)] = -0.05;
    }
    let sl_d = QarySlab::<F7>::from_log_likelihoods(&raw_d).unwrap();
    let mut kvd_ws = kv_d.workspace().unwrap();
    let mut kvd_outs = [
        kv_d.candidate_list().unwrap(),
        kv_d.candidate_list().unwrap(),
    ];
    let sl_dv = [sl_d.as_view(), sl_d.as_view()];
    let kd_reps = kv_d.decode_batch_into(&sl_dv, &mut kvd_ws, &mut kvd_outs);
    assert!(kd_reps[0].is_ok() && kd_reps[1].is_ok());
    assert!(kvd_outs[0].iter().any(|c| c.codeword() == dcw));
    #[cfg(feature = "parallel")]
    {
        let mut kvd_wss = vec![kv_d.workspace().unwrap(), kv_d.workspace().unwrap()];
        let kd_preps = kv_d.decode_batch_par_into(&sl_dv, &mut kvd_wss, &mut kvd_outs);
        assert!(kd_preps[0].is_ok() && kd_preps[1].is_ok());
    }

    // 4. RationalBridge accessors, Debug, k==n, k==0, and non-rational rejection!
    assert!(matches!(
        h4.to_rational_code(lim),
        Err(Error::UnsupportedGeometry { .. })
    ));
    let p1 = projective_line::<F5>().unwrap();
    let p1_places = p1.field().rational_places(ff_lim).unwrap();
    let p1_inf = p1.distinguished_pole().unwrap().clone();
    let p1_fin: Vec<_> = p1_places
        .iter()
        .filter(|p| p.key() != p1_inf.key())
        .cloned()
        .collect();
    let p1_full =
        EvaluationCode::one_point(p1.field(), p1_fin.clone(), p1_inf.clone(), 6, lim).unwrap();
    let br_full = p1_full.to_rational_code(lim).unwrap();
    assert_eq!(br_full.rational_code().dimension(), 5);
    let p1_zero = EvaluationCode::new(
        p1.field(),
        p1_fin,
        Divisor::from_place(p1_inf.as_place().clone(), -1),
        lim,
    )
    .unwrap();
    let br_zero = p1_zero.to_rational_code(lim).unwrap();
    assert_eq!(br_zero.rational_code().dimension(), 0);
    let rat5 = RationalCode::<F5>::indexed(4, 2, false).unwrap();
    let br = rat5.to_evaluation_code(lim).unwrap();
    assert!(!format!("{br:?}").is_empty());
    assert_eq!(br.eval_to_rational_basis().rows(), 2);
    assert_eq!(br.rational_to_eval_basis().rows(), 2);
    let mut rm = [Elem::<F5>::ZERO; 2];
    let mut em = [Elem::<F5>::ZERO; 2];
    let m_in = [Elem::<F5>::ONE, Elem::<F5>::from_index(2).unwrap()];
    br.map_eval_message_into(&m_in, &mut rm);
    br.map_rational_message_into(&rm, &mut em);
    assert_eq!(em, m_in);
    let rat5_mob = RationalCode::<F5>::indexed(5, 2, true).unwrap();
    let br_mob = rat5_mob.to_evaluation_code(lim).unwrap();
    assert_eq!(br_mob.evaluation_code().dimension(), 2);

    // Bridge from EvaluationCode that INCLUDES P_inf (0 < k < n)!
    let p1_with_inf = vec![
        p1_inf.clone(),
        p1_places[0].clone(),
        p1_places[1].clone(),
        p1_places[2].clone(),
    ];
    let p1_other = p1_places[3].clone();
    let p1_eval_inf = EvaluationCode::one_point(p1.field(), p1_with_inf, p1_other, 1, lim).unwrap();
    let br_inf = p1_eval_inf.to_rational_code(lim).unwrap();
    assert_eq!(br_inf.rational_code().dimension(), 2);
    assert!(br_inf.rational_code().infinity().is_some());

    // Bridge from full-projective RationalCode at k == 1 (d == 0) and k == 0 (`disjoint_negative_divisor`)!
    let rat_fp_k1 = RationalCode::<F5>::indexed(6, 1, true).unwrap();
    let br_fp_k1 = rat_fp_k1.to_evaluation_code(lim).unwrap();
    assert_eq!(br_fp_k1.evaluation_code().dimension(), 1);
    let rat_fp_k0 = RationalCode::<F5>::indexed(6, 0, true).unwrap();
    let br_fp_k0 = rat_fp_k0.to_evaluation_code(lim).unwrap();
    assert_eq!(br_fp_k0.evaluation_code().dimension(), 0);
    // Tight divisor degree limit hits `ResourceLimit` in `full_projective_disjoint_divisor`.
    let rat_fp_k2 = RationalCode::<F5>::indexed(6, 2, true).unwrap();
    assert!(matches!(
        rat_fp_k2.to_evaluation_code(Limits::new().with_max_divisor_degree(4)),
        Err(Error::ResourceLimit { .. })
    ));

    // Curve k == 0 RecoveryPlan (check_surplus true/false + NotCodeword) and InsufficientRank!
    let eval_k0 = EvaluationCode::new(
        h4.field(),
        h4.places().to_vec(),
        Divisor::from_place(h4.one_point_pole().unwrap().0.as_place().clone(), -1),
        lim,
    )
    .unwrap();
    let rp_k0 = eval_k0.recovery_plan(&[0], true).unwrap();
    assert_eq!(rp_k0.code().dimension(), 0);
    assert!(!format!("{rp_k0:?}").is_empty());
    let mut rws_k0 = rp_k0.workspace().unwrap();
    let mut rout_k0 = vec![Elem::<Gf4>::ZERO; 8];
    let z8 = vec![Elem::<Gf4>::ZERO; 8];
    assert_eq!(
        rp_k0
            .recover_into(&z8, &mut rout_k0, &mut rws_k0)
            .unwrap()
            .filled(),
        1
    );
    let mut bad_z8 = z8.clone();
    bad_z8[1] = Elem::<Gf4>::ONE;
    assert_eq!(
        rp_k0
            .recover_into(&bad_z8, &mut rout_k0, &mut rws_k0)
            .unwrap_err(),
        Error::NotCodeword
    );
    let rp_k0_nc = eval_k0.recovery_plan(&[0], false).unwrap();
    assert_eq!(
        rp_k0_nc
            .recover_into(&bad_z8, &mut rout_k0, &mut rws_k0)
            .unwrap()
            .filled(),
        1
    );
    assert!(matches!(
        h4.recovery_plan(&[0, 1, 2, 3, 4, 5, 6], true),
        Err(Error::InsufficientRank { .. })
    ));
    // Same-field (Gf4) non-zero-dimension curve recovery plan!
    let rp_h4 = h4.recovery_plan(&[0], true).unwrap();
    let mut rws_h4 = rp_h4.workspace().unwrap();
    let mut rout_h4 = vec![Elem::<Gf4>::ZERO; 8];
    let mut er_eval = eval_out.clone();
    er_eval[0] += Elem::<Gf4>::ONE;
    assert_eq!(
        rp_h4
            .recover_into(&er_eval, &mut rout_h4, &mut rws_h4)
            .unwrap()
            .filled(),
        1
    );
    assert_eq!(rout_h4, eval_out);

    // DifferentialCode SupportOverlap, PoleInSupport, non-one-point dual, and Zero/Full closures!
    let _ = h4d.dual(lim).unwrap();
    let _ = h4d.to_dense().unwrap();
    let bad_pole_place = h4.places()[0].clone();
    assert_eq!(
        DifferentialCode::one_point(
            h4.field(),
            h4.places().to_vec(),
            bad_pole_place.clone(),
            2,
            lim
        )
        .unwrap_err(),
        Error::PoleInSupport { index: 0 }
    );
    let overlap_div = Divisor::from_place(bad_pole_place.as_place().clone(), 1);
    assert_eq!(
        DifferentialCode::new(h4.field(), h4.places().to_vec(), overlap_div, lim).unwrap_err(),
        Error::SupportOverlap { index: 0 }
    );
    let non_one_pt_div = Divisor::from_place(h4.one_point_pole().unwrap().0.as_place().clone(), 3);
    let h4d_gen =
        DifferentialCode::new(h4.field(), h4.places().to_vec(), non_one_pt_div, lim).unwrap();
    let _ = h4d_gen.dual(lim).unwrap();
    assert!(matches!(
        h4d.puncture(&[], lim).unwrap().0,
        Closure::Zero(_)
    ));
    assert!(matches!(
        h4d.puncture(&[0, 1], lim).unwrap().0,
        Closure::Full(_)
    ));
}

#[test]
fn rational_full_projective_edges_binary_kv_and_recovery() {
    let e5 = |v: u128| Elem::<F5>::from_index(v).unwrap();
    let e4 = |v: u128| Elem::<Gf4>::from_index(v).unwrap();
    let lim = Limits::new();

    // 1. RationalCode single-point dual (Finite & Infinity), cyclic(0,0), cyclic(4,0), puncture/shorten/to_dense edges!
    let c1_fin =
        RationalCode::<F5>::new(vec![ProjectivePoint::Finite(e5(1))], vec![e5(2)], 0).unwrap();
    let c1_fin_d = c1_fin.dual();
    assert_eq!(c1_fin_d.dimension(), 1);
    assert_eq!(c1_fin_d.dual().multipliers(), c1_fin.multipliers());
    let c1_inf = RationalCode::<F5>::new(vec![ProjectivePoint::Infinity], vec![e5(3)], 1).unwrap();
    let c1_inf_d = c1_inf.dual();
    assert_eq!(c1_inf_d.dimension(), 0);
    assert_eq!(c1_inf_d.dual().multipliers(), c1_inf.multipliers());

    assert_eq!(
        RationalCode::<F5>::new(vec![], vec![], 0).unwrap_err(),
        Error::EmptySupport
    );
    assert_eq!(
        RationalCode::<F5>::cyclic(0, 0, e5(2), 0).unwrap_err(),
        Error::EmptySupport
    );
    let cyc0 = RationalCode::<F5>::cyclic(4, 0, e5(2), 0).unwrap();
    assert_eq!(cyc0.dimension(), 0);
    assert_eq!(cyc0.designed_distance(), 4);
    assert!(cyc0.default_information_set().is_empty());
    assert!(matches!(cyc0.puncture(&[]).0, Closure::Zero(_)));
    assert!(matches!(cyc0.puncture(&[0, 1]).0, Closure::Zero(_)));
    assert!(matches!(cyc0.shorten(&[0, 1, 2, 3]).0, Closure::Zero(_)));
    assert!(matches!(cyc0.shorten(&[0]).0, Closure::Zero(_)));
    #[cfg(feature = "matrix")]
    assert_eq!(cyc0.to_dense().unwrap().dimension(), 0);

    let r5_3 = RationalCode::<F5>::indexed(5, 3, false).unwrap();
    assert_eq!(r5_3.designed_distance(), 3);
    assert_eq!(r5_3.default_information_set(), vec![0, 1, 2]);
    let r5_5 = RationalCode::<F5>::indexed(5, 5, false).unwrap();
    assert!(matches!(
        r5_5.shorten(&[0]).0,
        Closure::Full(_) | Closure::Family(_)
    ));
    assert!(matches!(r5_3.puncture(&[0, 1, 2]).0, Closure::Full(_)));
    assert!(matches!(r5_3.shorten(&[0, 1, 2, 3]).0, Closure::Zero(_)));

    // 2. Rational k == 0 RecoveryPlan (check_surplus true/false + NotCodeword) & InsufficientRank!
    let rp0 = cyc0.recovery_plan(&[0], true).unwrap();
    assert_eq!(rp0.code().dimension(), 0);
    assert!(!format!("{rp0:?}").is_empty());
    let mut rws0 = rp0.workspace().unwrap();
    let mut out0 = [Elem::<F5>::ZERO; 4];
    let z4 = [Elem::<F5>::ZERO; 4];
    assert_eq!(
        rp0.recover_into(&z4, &mut out0, &mut rws0)
            .unwrap()
            .filled(),
        1
    );
    let bad4 = [e5(0), e5(1), e5(0), e5(0)];
    assert_eq!(
        rp0.recover_into(&bad4, &mut out0, &mut rws0).unwrap_err(),
        ag_codes::error::Error::NotCodeword
    );
    let rp0_nc = cyc0.recovery_plan(&[0], false).unwrap();
    assert_eq!(
        rp0_nc
            .recover_into(&bad4, &mut out0, &mut rws0)
            .unwrap()
            .filled(),
        1
    );
    assert!(matches!(
        r5_3.recovery_plan(&[0, 1, 2], true),
        Err(ag_codes::error::Error::InsufficientRank { .. })
    ));
    // Same-field (F5) non-zero-dimension rational recovery plan!
    let rp5 = r5_3.recovery_plan(&[0], true).unwrap();
    let mut rws5 = rp5.workspace().unwrap();
    let enc5 = r5_3.basis_encoder();
    let mut ews5 = enc5.encoder_workspace().unwrap();
    let mut cw5 = [Elem::<F5>::ZERO; 5];
    enc5.encode_into(&[e5(1), e5(2), e5(3)], &mut cw5, &mut ews5)
        .unwrap();
    let mut rx5 = cw5;
    rx5[0] += e5(2);
    let mut rec5 = [Elem::<F5>::ZERO; 5];
    assert_eq!(
        rp5.recover_into(&rx5, &mut rec5, &mut rws5)
            .unwrap()
            .filled(),
        1
    );
    assert_eq!(rec5, cw5);

    // Same-field (F5) Single (affine + Mobius) GS so one F5 instantiation hits all 4 RationalGsMode variants!
    let gs_aff5 = GsDecoder::for_rational(r5_3.clone(), 1, lim)
        .unwrap()
        .with_selection(Selection::WithinRadius)
        .with_order(CandidateOrder::BestFirst);
    assert_eq!(gs_aff5.radius(), 1);
    let mut ws_aff5 = gs_aff5.workspace().unwrap();
    let mut out_aff5 = gs_aff5.candidate_list().unwrap();
    gs_aff5
        .decode_into(&rx5, &mut ws_aff5, &mut out_aff5)
        .unwrap();
    assert!(out_aff5.iter().any(|c| c.codeword() == cw5));
    let r5_mob = RationalCode::<F5>::indexed(5, 2, true).unwrap();
    let gs_mob5 = GsDecoder::for_rational(r5_mob.clone(), 1, lim).unwrap();
    let mut ws_mob5 = gs_mob5.workspace().unwrap();
    let mut out_mob5 = gs_mob5.candidate_list().unwrap();
    let enc_m5 = r5_mob.basis_encoder();
    let mut ews_m5 = enc_m5.encoder_workspace().unwrap();
    let mut cw_m5 = [Elem::<F5>::ZERO; 5];
    enc_m5
        .encode_into(&[e5(2), e5(4)], &mut cw_m5, &mut ews_m5)
        .unwrap();
    let mut rx_m5 = cw_m5;
    rx_m5[0] += e5(1);
    gs_mob5
        .decode_into(&rx_m5, &mut ws_mob5, &mut out_mob5)
        .unwrap();
    assert!(out_mob5.iter().any(|c| c.codeword() == cw_m5));
    gs_mob5
        .decode_erasures_into(&rx_m5, &[0], &mut ws_mob5, &mut out_mob5)
        .unwrap();
    assert!(out_mob5.iter().any(|c| c.codeword() == cw_m5));

    // 3. GS k == 0 rejection, FullProjectiveFullSpace (k == n, r == 0), FullProjectiveRepetition (k == 1),
    //    FullProjectiveTwoBranch (r == 0, r == 2 with finite erasures & combined [inf, 0] erasures),
    //    and binary full-projective GS!
    assert_eq!(
        GsDecoder::for_rational(cyc0.clone(), 0, lim).unwrap_err(),
        ag_codes::error::Error::NoDecodingRadius
    );
    assert_eq!(
        KvDecoder::for_rational(
            cyc0,
            KvConfig::new(KvBudget::Cost(16), KvAssignment::ProportionalFill),
            lim
        )
        .unwrap_err(),
        ag_codes::error::Error::NoDecodingRadius
    );

    let fp_full = RationalCode::<F5>::indexed(6, 6, true).unwrap();
    let gs_full = GsDecoder::for_rational(fp_full.clone(), 0, lim)
        .unwrap()
        .with_selection(Selection::AllRoots)
        .with_order(CandidateOrder::Canonical);
    assert_eq!(gs_full.radius(), 0);
    let mut ws_full = gs_full.workspace().unwrap();
    let mut out_full = gs_full.candidate_list().unwrap();
    let rx_full = [e5(1), e5(2), e5(3), e5(4), e5(0), e5(1)];
    let rep_full = gs_full
        .decode_into(&rx_full, &mut ws_full, &mut out_full)
        .unwrap();
    assert_eq!(rep_full.candidates(), 1);
    assert!(matches!(
        gs_full.decode_erasures_into(&rx_full, &[0], &mut ws_full, &mut out_full),
        Err(ag_codes::error::Error::InsufficientRank { .. })
    ));

    let fp_rep = RationalCode::<F5>::indexed(6, 1, true).unwrap();
    let gs_rep = GsDecoder::for_rational(fp_rep, 2, lim)
        .unwrap()
        .with_selection(Selection::WithinRadius)
        .with_order(CandidateOrder::BestFirst);
    assert_eq!(gs_rep.radius(), 2);
    let mut ws_rep = gs_rep.workspace().unwrap();
    let mut out_rep = gs_rep.candidate_list().unwrap();
    let cw_rep = [e5(2); 6];
    let rep_r = gs_rep
        .decode_into(&cw_rep, &mut ws_rep, &mut out_rep)
        .unwrap();
    assert!(rep_r.candidates() >= 1);

    let fp_tb = RationalCode::<F5>::indexed(6, 2, true).unwrap();
    let inf_idx = fp_tb.infinity().unwrap();
    let gs_tb0 = GsDecoder::for_rational(fp_tb.clone(), 0, lim)
        .unwrap()
        .with_selection(Selection::AllRoots)
        .with_order(CandidateOrder::BestFirst);
    let mut ws_tb0 = gs_tb0.workspace().unwrap();
    let mut out_tb0 = gs_tb0.candidate_list().unwrap();
    let enc_tb = fp_tb.basis_encoder();
    let mut ews_tb = enc_tb.encoder_workspace().unwrap();
    let mut cw_tb = [Elem::<F5>::ZERO; 6];
    enc_tb
        .encode_into(&[e5(3), e5(4)], &mut cw_tb, &mut ews_tb)
        .unwrap();
    assert_eq!(
        gs_tb0
            .decode_into(&cw_tb, &mut ws_tb0, &mut out_tb0)
            .unwrap()
            .candidates(),
        1
    );

    let gs_tb2 = GsDecoder::for_rational(fp_tb.clone(), 2, lim)
        .unwrap()
        .with_selection(Selection::WithinRadius)
        .with_order(CandidateOrder::Canonical);
    let mut ws_tb2 = gs_tb2.workspace().unwrap();
    let mut out_tb2 = gs_tb2.candidate_list().unwrap();
    let mut rx_tb = cw_tb;
    rx_tb[0] += e5(1);
    let fin_er = usize::from(inf_idx == 0);
    // Finite-only erasure exercises branch A + branch B `decode_erasures_into`!
    gs_tb2
        .decode_erasures_into(&rx_tb, &[fin_er], &mut ws_tb2, &mut out_tb2)
        .unwrap();
    assert!(out_tb2.iter().any(|c| c.codeword() == cw_tb));
    // Combined [inf_idx, fin_er] erasure at radius 1 exercises `inf_erased` with non-empty `finite_erasures`!
    let gs_tb1 = GsDecoder::for_rational(fp_tb, 1, lim).unwrap();
    let mut ws_tb1 = gs_tb1.workspace().unwrap();
    let mut out_tb1 = gs_tb1.candidate_list().unwrap();
    gs_tb1
        .decode_erasures_into(&rx_tb, &[inf_idx, fin_er], &mut ws_tb1, &mut out_tb1)
        .unwrap();
    assert!(out_tb1.iter().any(|c| c.codeword() == cw_tb));

    // 4. Binary Rational GS & KV (affine, Mobius, and full-projective) + Sparse KV!
    let r4_mob = RationalCode::<Gf4>::indexed(4, 2, true).unwrap();
    let r4_fp = RationalCode::<Gf4>::indexed(5, 2, true).unwrap();
    let gs_b = GsDecoder::for_rational_binary(r4_fp.clone(), 1, lim).unwrap();
    let mut ws_b = gs_b.workspace().unwrap();
    let mut out_b = gs_b.candidate_list().unwrap();
    let enc_b = r4_fp.basis_encoder();
    let mut ews_b = enc_b.encoder_workspace().unwrap();
    let mut cw_b = [Elem::<Gf4>::ZERO; 5];
    enc_b
        .encode_into(&[e4(1), e4(2)], &mut cw_b, &mut ews_b)
        .unwrap();
    gs_b.decode_into(&cw_b, &mut ws_b, &mut out_b).unwrap();
    assert!(out_b.iter().any(|c| c.codeword() == cw_b));

    let kv_cfg_b = KvConfig::new(KvBudget::Cost(20), KvAssignment::ProportionalFill)
        .with_uniform_rows(UniformRowPolicy::Erase)
        .with_retained_symbols(4);
    let r4_k0 = RationalCode::<Gf4>::indexed(4, 0, false).unwrap();
    assert_eq!(
        KvDecoder::for_rational_binary(r4_k0, kv_cfg_b, lim).unwrap_err(),
        Error::NoDecodingRadius
    );
    let r4_aff = RationalCode::<Gf4>::indexed(4, 2, false).unwrap();
    let kv_aff_b = KvDecoder::for_rational_binary(r4_aff.clone(), kv_cfg_b, lim).unwrap();
    let mut ws_ab = kv_aff_b.workspace().unwrap();
    let mut out_ab = kv_aff_b.candidate_list().unwrap();
    let enc_ab = r4_aff.basis_encoder();
    let mut ews_ab = enc_ab.encoder_workspace().unwrap();
    let mut cw_ab = [Elem::<Gf4>::ZERO; 4];
    enc_ab
        .encode_into(&[e4(1), e4(2)], &mut cw_ab, &mut ews_ab)
        .unwrap();
    let mut raw_ab = vec![-6.0f32; 4 * 4];
    for (i, &sym) in cw_ab.iter().enumerate() {
        raw_ab[i * 4 + (sym.to_index() as usize)] = -0.05;
    }
    let sl_ab = QarySlab::<Gf4>::from_log_likelihoods(&raw_ab).unwrap();
    kv_aff_b
        .decode_into(sl_ab.as_view(), &mut ws_ab, &mut out_ab)
        .unwrap();
    assert!(out_ab.iter().any(|c| c.codeword() == cw_ab));
    let mut offs_ab = vec![0usize];
    let mut ents_ab = Vec::new();
    let mut om_ab = Vec::new();
    for &sym in &cw_ab {
        ents_ab.push(SparseSymbol {
            symbol: sym,
            log_likelihood: 0.0,
        });
        offs_ab.push(ents_ab.len());
        om_ab.push(Omitted::Background(-6.0));
    }
    let sv_ab = SparseView::new(&offs_ab, &ents_ab, &om_ab).unwrap();
    kv_aff_b
        .decode_sparse_into(sv_ab, &mut ws_ab, &mut out_ab)
        .unwrap();
    assert!(out_ab.iter().any(|c| c.codeword() == cw_ab));

    let kv_mob_b = KvDecoder::for_rational_binary(r4_mob.clone(), kv_cfg_b, lim).unwrap();
    let mut ws_mb = kv_mob_b.workspace().unwrap();
    let mut out_mb = kv_mob_b.candidate_list().unwrap();
    let enc_mb = r4_mob.basis_encoder();
    let mut ews_mb = enc_mb.encoder_workspace().unwrap();
    let mut cw_mb = [Elem::<Gf4>::ZERO; 4];
    enc_mb
        .encode_into(&[e4(1), e4(3)], &mut cw_mb, &mut ews_mb)
        .unwrap();
    let mut raw_mb = vec![-6.0f32; 4 * 4];
    for (i, &sym) in cw_mb.iter().enumerate() {
        raw_mb[i * 4 + (sym.to_index() as usize)] = -0.05;
    }
    let sl_mb = QarySlab::<Gf4>::from_log_likelihoods(&raw_mb).unwrap();
    kv_mob_b
        .decode_into(sl_mb.as_view(), &mut ws_mb, &mut out_mb)
        .unwrap();
    assert!(out_mb.iter().any(|c| c.codeword() == cw_mb));

    // Sparse KV on Mobius binary rational code!
    let mut offs_mb = vec![0usize];
    let mut ents_mb = Vec::new();
    let mut om_mb = Vec::new();
    for &sym in &cw_mb {
        ents_mb.push(SparseSymbol {
            symbol: sym,
            log_likelihood: 0.0,
        });
        offs_mb.push(ents_mb.len());
        om_mb.push(Omitted::Background(-6.0));
    }
    let sv_mb = SparseView::new(&offs_mb, &ents_mb, &om_mb).unwrap();
    kv_mob_b
        .decode_sparse_into(sv_mb, &mut ws_mb, &mut out_mb)
        .unwrap();
    assert!(out_mb.iter().any(|c| c.codeword() == cw_mb));

    #[cfg(feature = "curve")]
    {
        let kv_fp_b = KvDecoder::for_rational_binary(r4_fp, kv_cfg_b, lim).unwrap();
        let mut ws_fpb = kv_fp_b.workspace().unwrap();
        let mut out_fpb = kv_fp_b.candidate_list().unwrap();
        let mut raw_fpb = vec![-6.0f32; 5 * 4];
        for (i, &sym) in cw_b.iter().enumerate() {
            raw_fpb[i * 4 + (sym.to_index() as usize)] = -0.05;
        }
        let sl_fpb = QarySlab::<Gf4>::from_log_likelihoods(&raw_fpb).unwrap();
        kv_fp_b
            .decode_into(sl_fpb.as_view(), &mut ws_fpb, &mut out_fpb)
            .unwrap();
        assert!(out_fpb.iter().any(|c| c.codeword() == cw_b));

        // Sparse KV on full-projective rational code!
        let mut offs_fp = vec![0usize];
        let mut ents_fp = Vec::new();
        let mut om_fp = Vec::new();
        for &sym in &cw_b {
            ents_fp.push(SparseSymbol {
                symbol: sym,
                log_likelihood: 0.0,
            });
            offs_fp.push(ents_fp.len());
            om_fp.push(Omitted::Background(-6.0));
        }
        let sv_fp = SparseView::new(&offs_fp, &ents_fp, &om_fp).unwrap();
        kv_fp_b
            .decode_sparse_into(sv_fp, &mut ws_fpb, &mut out_fpb)
            .unwrap();
        assert!(out_fpb.iter().any(|c| c.codeword() == cw_b));
    }
}
