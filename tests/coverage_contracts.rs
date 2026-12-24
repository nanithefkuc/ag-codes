//! Focused functional edge-case and `E3` panic-contract integration tests.

#![forbid(unsafe_code)]
#![warn(clippy::pedantic)]
#![allow(
    clippy::similar_names,
    clippy::many_single_char_names,
    clippy::too_many_lines,
    clippy::cast_possible_truncation
)]

use ag_codes::error::Error;
use ag_codes::list::{CandidateOrder, GsDecoder, Selection};
use ag_codes::params::Limits;
use ag_codes::rational::RationalCode;
use fgf::prime::Residue;
use fgf::{Elem, FieldBuffer, FieldElem, FiniteField};
use grs_codec::code::ProjectivePoint;
use linear_code::code::{Closure, Code, Dimension, Encoder, Membership};
use linear_code::decode::{ErasureDecoder, UniqueDecoder};

type F5 = FiniteField<5, 1, Residue>;
type F7 = FiniteField<7, 1, Residue>;

fn e<F: FieldBuffer>(idx: u128) -> Elem<F> {
    Elem::<F>::from_index(idx).expect("valid field element index")
}

#[test]
fn rational_empty_indexed_shorten_full_and_gs_tie_break() {
    assert_eq!(
        RationalCode::<F5>::indexed(0, 0, false).unwrap_err(),
        Error::EmptySupport
    );

    let full = RationalCode::<F7>::indexed(4, 4, false).unwrap();
    // `grs-codec::GrsCode::shorten` keeps `k == n` codes as `Closure::Family` rather than collapsing to `Closure::Full`.
    let (shortened, _) = full.shorten(&[0]);
    assert!(matches!(shortened, Closure::Family(c) if c.length() == 3 && c.dimension() == 3));

    // Repetition code over F5 (n = 4, k = 1): received = (0, 0, 1, 1) is equidistant
    // (distance 2) from both (0, 0, 0, 0) and (1, 1, 1, 1), exercising exact slice tie-breaking.
    let rep = RationalCode::<F5>::indexed(4, 1, false).unwrap();
    let lim = Limits::default();
    let rx = [e::<F5>(0), e(0), e(1), e(1)];
    for order in [CandidateOrder::Canonical, CandidateOrder::BestFirst] {
        let gs = GsDecoder::for_rational(rep.clone(), 2, lim)
            .unwrap()
            .with_selection(Selection::AllRoots)
            .with_order(order);
        let mut ws = gs.workspace().unwrap();
        let mut out = gs.candidate_list().unwrap();
        gs.decode_into(&rx, &mut ws, &mut out).unwrap();
        let c0 = [e::<F5>(0); 4];
        let c1 = [e::<F5>(1); 4];
        assert!(out.len() >= 2);
        assert!(out.iter().any(|c| c.codeword() == c0));
        assert!(out.iter().any(|c| c.codeword() == c1));
    }
}

#[test]
#[should_panic(expected = "workspace geometry")]
fn e3_rational_basis_encode_workspace_mismatch() {
    let c1 = RationalCode::<F5>::indexed(4, 2, false).unwrap();
    let c2 = RationalCode::<F5>::indexed(5, 2, false).unwrap();
    let enc = c1.basis_encoder();
    let mut ws = c2.basis_encoder().encoder_workspace().unwrap();
    let mut out = [Elem::<F5>::ZERO; 4];
    let _ = enc.encode_into(&[e(1), e(2)], &mut out, &mut ws);
}

#[test]
#[should_panic(expected = "BasisEncoder::extract_into: word length")]
fn e3_rational_basis_extract_wrong_word_len() {
    let c = RationalCode::<F5>::indexed(4, 2, false).unwrap();
    let enc = c.basis_encoder();
    let mut ws = enc.encoder_workspace().unwrap();
    let mut out = [Elem::<F5>::ZERO; 2];
    let _ = enc.extract_into(&[Elem::<F5>::ZERO; 3], &mut out, &mut ws);
}

#[test]
#[should_panic(expected = "BasisEncoder::extract_into: message length")]
fn e3_rational_basis_extract_wrong_out_len() {
    let c = RationalCode::<F5>::indexed(4, 2, false).unwrap();
    let enc = c.basis_encoder();
    let mut ws = enc.encoder_workspace().unwrap();
    let mut out = [Elem::<F5>::ZERO; 1];
    let _ = enc.extract_into(&[Elem::<F5>::ZERO; 4], &mut out, &mut ws);
}

#[test]
#[should_panic(expected = "BasisEncoder::encode_into: output length")]
fn e3_rational_basis_encode_wrong_out_len() {
    let c = RationalCode::<F5>::indexed(4, 2, false).unwrap();
    let enc = c.basis_encoder();
    let mut ws = enc.encoder_workspace().unwrap();
    let mut out = [Elem::<F5>::ZERO; 3];
    let _ = enc.encode_into(&[e(1), e(2)], &mut out, &mut ws);
}

#[test]
#[should_panic(expected = "SystematicEncoder::new: information length")]
fn e3_rational_systematic_wrong_info_len() {
    let c = RationalCode::<F5>::indexed(4, 2, false).unwrap();
    let _ = c.systematic(&[0]);
}

#[test]
#[should_panic(expected = "SystematicEncoder::verify_and_extract_into: word length")]
fn e3_rational_systematic_verify_wrong_word_len() {
    let c = RationalCode::<F5>::indexed(4, 2, false).unwrap();
    let sys = c.systematic(&[0, 1]).unwrap();
    let mut ws = sys.encoder_workspace().unwrap();
    let mut out = [Elem::<F5>::ZERO; 2];
    let _ = sys.verify_and_extract_into(&[Elem::<F5>::ZERO; 3], &mut out, &mut ws);
}

#[test]
#[should_panic(expected = "SystematicEncoder::verify_and_extract_into: message length")]
fn e3_rational_systematic_verify_wrong_out_len() {
    let c = RationalCode::<F5>::indexed(4, 2, false).unwrap();
    let sys = c.systematic(&[0, 1]).unwrap();
    let mut ws = sys.encoder_workspace().unwrap();
    let mut out = [Elem::<F5>::ZERO; 1];
    let _ = sys.verify_and_extract_into(&[Elem::<F5>::ZERO; 4], &mut out, &mut ws);
}

#[test]
#[should_panic(expected = "SystematicEncoder::encode_into: message length")]
fn e3_rational_systematic_encode_wrong_msg_len() {
    let c = RationalCode::<F5>::indexed(4, 2, false).unwrap();
    let sys = c.systematic(&[0, 1]).unwrap();
    let mut ws = sys.encoder_workspace().unwrap();
    let mut out = [Elem::<F5>::ZERO; 4];
    let _ = sys.encode_into(&[e(1)], &mut out, &mut ws);
}

#[test]
#[should_panic(expected = "SystematicEncoder::encode_into: output length")]
fn e3_rational_systematic_encode_wrong_out_len() {
    let c = RationalCode::<F5>::indexed(4, 2, false).unwrap();
    let sys = c.systematic(&[0, 1]).unwrap();
    let mut ws = sys.encoder_workspace().unwrap();
    let mut out = [Elem::<F5>::ZERO; 3];
    let _ = sys.encode_into(&[e(1), e(2)], &mut out, &mut ws);
}

#[test]
#[should_panic(expected = "SystematicEncoder::extract_into: word length")]
fn e3_systematic_extract_wrong_word_len() {
    let c = RationalCode::<F5>::indexed(4, 2, false).unwrap();
    let sys = c.systematic(&[0, 1]).unwrap();
    let mut out = [Elem::<F5>::ZERO; 2];
    sys.extract_into(&[Elem::<F5>::ZERO; 3], &mut out);
}

#[test]
#[should_panic(expected = "SystematicEncoder::extract_into: message length")]
fn e3_systematic_extract_wrong_out_len() {
    let c = RationalCode::<F5>::indexed(4, 2, false).unwrap();
    let sys = c.systematic(&[0, 1]).unwrap();
    let mut out = [Elem::<F5>::ZERO; 1];
    sys.extract_into(&[Elem::<F5>::ZERO; 4], &mut out);
}

#[test]
#[should_panic(expected = "workspace geometry")]
fn e3_rational_contains_workspace_mismatch() {
    let c1 = RationalCode::<F5>::indexed(4, 2, false).unwrap();
    let c2 = RationalCode::<F5>::indexed(5, 2, false).unwrap();
    let mut ws = c2.membership_workspace().unwrap();
    let _ = c1.contains(&[Elem::<F5>::ZERO; 4], &mut ws);
}

#[test]
#[should_panic(expected = "RationalCode::contains: word length")]
fn e3_rational_contains_wrong_word_len() {
    let c = RationalCode::<F5>::indexed(4, 2, false).unwrap();
    let mut ws = c.membership_workspace().unwrap();
    let _ = c.contains(&[Elem::<F5>::ZERO; 3], &mut ws);
}

#[test]
#[should_panic(expected = "RationalCode::recover_into: input length")]
fn e3_rational_recover_wrong_received_len() {
    let c = RationalCode::<F5>::indexed(4, 2, false).unwrap();
    let mut ws = c.erasure_workspace().unwrap();
    let mut out = [Elem::<F5>::ZERO; 4];
    let _ = c.recover_into(&[Elem::<F5>::ZERO; 3], &[0], &mut out, &mut ws);
}

#[test]
#[should_panic(expected = "RationalCode::recover_into: output length")]
fn e3_rational_recover_wrong_out_len() {
    let c = RationalCode::<F5>::indexed(4, 2, false).unwrap();
    let mut ws = c.erasure_workspace().unwrap();
    let mut out = [Elem::<F5>::ZERO; 3];
    let _ = c.recover_into(&[Elem::<F5>::ZERO; 4], &[0], &mut out, &mut ws);
}

#[test]
#[should_panic(expected = "RationalCode::decode_into: input length")]
fn e3_rational_decode_wrong_received_len() {
    let c = RationalCode::<F5>::indexed(4, 2, false).unwrap();
    let mut ws = c.decode_workspace().unwrap();
    let mut out = [Elem::<F5>::ZERO; 4];
    let _ = c.decode_into(&[Elem::<F5>::ZERO; 3], &[], &mut out, &mut ws);
}

#[test]
#[should_panic(expected = "RationalCode::decode_into: output length")]
fn e3_rational_decode_wrong_out_len() {
    let c = RationalCode::<F5>::indexed(4, 2, false).unwrap();
    let mut ws = c.decode_workspace().unwrap();
    let mut out = [Elem::<F5>::ZERO; 3];
    let _ = c.decode_into(&[Elem::<F5>::ZERO; 4], &[], &mut out, &mut ws);
}

#[test]
#[should_panic(expected = "RationalCode::permute: permutation length")]
fn e3_rational_permute_wrong_len() {
    let c = RationalCode::<F5>::indexed(4, 2, false).unwrap();
    let _ = c.permute(&[0, 1, 2]);
}

#[test]
fn rational_sparse_infinity_points_construct() {
    let c = RationalCode::<F5>::new(
        vec![
            ProjectivePoint::Finite(e(1)),
            ProjectivePoint::Finite(e(2)),
            ProjectivePoint::Infinity,
        ],
        vec![e(1); 3],
        0,
    )
    .unwrap();
    assert_eq!(c.infinity(), Some(2));
}

#[test]
fn rational_encoder_happy_and_k0_paths_in_same_monomorphization() {
    let c = RationalCode::<F5>::indexed(4, 2, false).unwrap();
    let enc = c.basis_encoder();
    let mut ws = enc.encoder_workspace().unwrap();
    let mut cw = [Elem::<F5>::ZERO; 4];
    enc.encode_into(&[e(1), e(2)], &mut cw, &mut ws).unwrap();
    let mut msg = [Elem::<F5>::ZERO; 2];
    enc.extract_into(&cw, &mut msg, &mut ws).unwrap();
    assert_eq!(msg, [e(1), e(2)]);

    let sys = c.systematic(&[0, 1]).unwrap();
    let mut sys_ws = sys.encoder_workspace().unwrap();
    let mut scw = [Elem::<F5>::ZERO; 4];
    sys.encode_into(&[e(3), e(4)], &mut scw, &mut sys_ws)
        .unwrap();
    let mut smsg = [Elem::<F5>::ZERO; 2];
    sys.verify_and_extract_into(&scw, &mut smsg, &mut sys_ws)
        .unwrap();
    assert_eq!(smsg, [e(3), e(4)]);
    sys.extract_into(&scw, &mut smsg);
    assert_eq!(smsg, [e(3), e(4)]);

    let c0 = RationalCode::<F5>::indexed(4, 0, false).unwrap();
    let enc0 = c0.basis_encoder();
    let mut ws0 = enc0.encoder_workspace().unwrap();
    let mut z = [e::<F5>(1); 4];
    enc0.encode_into(&[], &mut z, &mut ws0).unwrap();
    assert!(z.iter().all(|x| x.is_zero()));
    enc0.extract_into(&z, &mut [], &mut ws0).unwrap();
    let mut nz = z;
    nz[0] = e(1);
    assert_eq!(
        enc0.extract_into(&nz, &mut [], &mut ws0),
        Err(Error::NotCodeword)
    );

    let sys0 = c0.systematic(&[]).unwrap();
    let mut sys_ws0 = sys0.encoder_workspace().unwrap();
    let mut z2 = [e::<F5>(1); 4];
    sys0.encode_into(&[], &mut z2, &mut sys_ws0).unwrap();
    sys0.verify_and_extract_into(&z2, &mut [], &mut sys_ws0)
        .unwrap();
    assert_eq!(
        sys0.verify_and_extract_into(&nz, &mut [], &mut sys_ws0),
        Err(Error::NotCodeword)
    );

    // Also hit RationalCode trait happy paths on F5 (both k > 0 and k == 0) in this binary.
    let mut rws = c.membership_workspace().unwrap();
    assert!(c.contains(&cw, &mut rws).unwrap());
    let mut bad_cw = cw;
    bad_cw[0] += e(1);
    assert!(!c.contains(&bad_cw, &mut rws).unwrap());
    let mut rec = [Elem::<F5>::ZERO; 4];
    c.recover_into(&cw, &[0], &mut rec, &mut rws).unwrap();
    assert_eq!(rec, cw);
    let mut dec = [Elem::<F5>::ZERO; 4];
    c.decode_into(&cw, &[], &mut dec, &mut rws).unwrap();
    assert_eq!(dec, cw);

    let mut rws0 = c0.membership_workspace().unwrap();
    assert!(c0.contains(&z, &mut rws0).unwrap());
    assert!(!c0.contains(&nz, &mut rws0).unwrap());
    let mut rec0 = [e::<F5>(1); 4];
    c0.recover_into(&z, &[0], &mut rec0, &mut rws0).unwrap();
    assert!(rec0.iter().all(|x| x.is_zero()));
    assert_eq!(
        c0.recover_into(&nz, &[1], &mut rec0, &mut rws0),
        Err(Error::NotCodeword)
    );
    let mut dec0 = [e::<F5>(1); 4];
    c0.decode_into(&z, &[], &mut dec0, &mut rws0).unwrap();
    assert_eq!(
        c0.decode_into(&[e(1); 4], &[], &mut dec0, &mut rws0),
        Err(Error::DecodingFailed)
    );
}

#[test]
#[should_panic(expected = "BasisEncoder::encode_into: message length")]
fn e3_rational_basis_encode_wrong_msg_len() {
    let c = RationalCode::<F5>::indexed(4, 2, false).unwrap();
    let enc = c.basis_encoder();
    let mut ws = enc.encoder_workspace().unwrap();
    let mut out = [Elem::<F5>::ZERO; 4];
    let _ = enc.encode_into(&[e(1)], &mut out, &mut ws);
}

#[cfg(feature = "curve")]
mod curve_contracts {
    use super::*;
    use ag_codes::code::{DifferentialCode, EvaluationCode};
    use ag_codes::decode::{EcpDecoder, FengRaoDecoder};
    use ag_codes::list::{KvAssignment, KvBudget, KvConfig, KvDecoder};
    use fgf::binary::Polynomial as BinaryPoly;
    use funcfield::curves::hermitian;
    use funcfield::divisor::Divisor;
    use funcfield::place::Place;
    use gs_engine::kv::SparseView;
    use linear_code::code::Syndrome;
    use softmetric::qary::QarySlab;

    type Gf4 = FiniteField<2, 2, BinaryPoly<0x7>>;

    fn herm_gf4() -> (
        funcfield::field::FunctionField<Gf4>,
        Vec<funcfield::place::RationalPlace<Gf4>>,
        funcfield::place::RationalPlace<Gf4>,
    ) {
        let ff_lim = funcfield::params::Limits::default();
        let curve = hermitian::<Gf4>(ff_lim).expect("hermitian gf4");
        let field = curve.field().clone();
        let pole = curve.distinguished_pole().expect("pole").clone();
        let places = field
            .rational_places(ff_lim)
            .expect("places")
            .into_iter()
            .filter(|p| p.key() != pole.key())
            .collect();
        (field, places, pole)
    }

    #[test]
    fn bridge_zero_dim_affine_and_sparse_infinity() {
        let lim = Limits::default();

        let aff0 = RationalCode::<F5>::indexed(3, 0, false).unwrap();
        let b_aff = aff0.to_evaluation_code(lim).unwrap();
        assert_eq!(b_aff.evaluation_code().dimension(), 0);
        assert_eq!(b_aff.evaluation_code().divisor_degree(), -1);

        // Omit finite point 0 so find_spare_beta_for_bridge takes its early-break branch.
        let inf0 = RationalCode::<F5>::new(
            vec![
                ProjectivePoint::Finite(e(1)),
                ProjectivePoint::Finite(e(2)),
                ProjectivePoint::Infinity,
            ],
            vec![e(1); 3],
            0,
        )
        .unwrap();
        let b_inf = inf0.to_evaluation_code(lim).unwrap();
        assert_eq!(b_inf.evaluation_code().dimension(), 0);
        assert_eq!(b_inf.evaluation_code().divisor_degree(), -1);
    }

    #[test]
    fn curve_negative_non_one_point_fengrao_uncached_and_residue_limits() {
        let lim = Limits::default();
        let (field, places, pole) = herm_gf4();

        // Negative divisor evaluation code: designed_distance() == n, puncture -> Closure::Zero,
        // and EcpDecoder::for_evaluation_with_locators rejects with NoDecodingRadius.
        let neg_div = Divisor::from_place(pole.as_place().clone(), -1);
        let eval_neg = EvaluationCode::new(&field, places.clone(), neg_div, lim).unwrap();
        assert_eq!(eval_neg.designed_distance(), places.len());
        let (p_zero, _) = eval_neg.puncture(&[0, 1, 2], lim).unwrap();
        assert!(matches!(p_zero, Closure::Zero(z) if z.length() == 3));
        assert_eq!(
            EcpDecoder::for_evaluation_with_locators(eval_neg, &[], lim).unwrap_err(),
            Error::NoDecodingRadius
        );

        // Non-one-point DifferentialCode::new: exercises cached check_space(), evaluation_plan(),
        // designed_distance() == 0 when deg(G) <= 2g - 2, non-one-point dual(), and
        // EcpDecoder::for_differential_with_locators NoDecodingRadius.
        let support = places[..6].to_vec();
        let non_op_div = Divisor::from_terms(
            &field,
            vec![
                (Place::from(places[6].clone()), 1),
                (Place::from(places[7].clone()), -1),
            ],
        )
        .unwrap();
        let diff_np = DifferentialCode::new(&field, support, non_op_div, lim).unwrap();
        assert_eq!(diff_np.designed_distance(), 0);
        assert_eq!(diff_np.check_space(lim).unwrap().dimension(), 0);
        assert_eq!(diff_np.evaluation_plan(lim).unwrap().point_count(), 6);
        let dual_eval = diff_np.dual(lim).unwrap();
        assert_eq!(dual_eval.dimension(), 6 - diff_np.dimension());
        assert_eq!(
            EcpDecoder::for_differential_with_locators(diff_np.clone(), &[], lim).unwrap_err(),
            Error::NoDecodingRadius
        );

        // Tight max_divisor_degree forces ResourceLimit inside automatic_simple_pole_witness.
        let tiny_div = Limits::default().with_max_divisor_degree(1);
        assert!(matches!(
            diff_np.residue_representation(tiny_div),
            Err(Error::ResourceLimit { .. })
        ));

        // Shortening a zero-dimension DifferentialCode produces Closure::Zero.
        let diff_zero =
            DifferentialCode::one_point(&field, places.clone(), pole.clone(), 9, lim).unwrap();
        assert_eq!(diff_zero.dimension(), 0);
        let (dz_short, _) = diff_zero.shorten(&[0, 1], lim).unwrap();
        assert!(matches!(dz_short, Closure::Zero(z) if z.length() == 6));

        // FengRaoDecoder::for_evaluation rejects m > n + 2g - 2 (m' < 0).
        let eval_over =
            EvaluationCode::one_point(&field, places.clone(), pole.clone(), 9, lim).unwrap();
        assert_eq!(
            FengRaoDecoder::for_evaluation(eval_over, lim).unwrap_err(),
            Error::NotOnePointDualEquivalent
        );

        // FengRaoDecoder::for_differential on a one-point DifferentialCode built via dual()
        // (no cached Apéry table) exercises the uncached build_one_point_apery_table path.
        let primal5 = EvaluationCode::one_point(&field, places, pole, 5, lim).unwrap();
        let diff5_uncached = primal5.dual(lim).unwrap();
        let fr = FengRaoDecoder::for_differential(diff5_uncached.clone(), lim).unwrap();
        let mut fr_ws = fr.workspace().unwrap();
        let mut rx = vec![Elem::<Gf4>::ZERO; diff5_uncached.length()];
        rx[0] = Elem::<Gf4>::ONE;
        let mut out = vec![Elem::<Gf4>::ZERO; diff5_uncached.length()];
        let rep = fr.decode_into(&rx, &[], &mut out, &mut fr_ws).unwrap();
        assert_eq!(rep.unflagged_errors(), 1);
        assert!(out.iter().all(|x| x.is_zero()));
    }

    #[test]
    fn curve_happy_paths_in_same_monomorphization() {
        let lim = Limits::default();
        let (field, places, pole) = herm_gf4();

        // RationalBridge<F5> happy round-trip.
        let rat = RationalCode::<F5>::indexed(4, 2, false).unwrap();
        let bridge = rat.to_evaluation_code(lim).unwrap();
        let mut rmsg = [Elem::<F5>::ZERO; 2];
        let mut emsg = [Elem::<F5>::ZERO; 2];
        bridge.map_eval_message_into(&[e(1), e(2)], &mut rmsg);
        bridge.map_rational_message_into(&rmsg, &mut emsg);
        assert_eq!(emsg, [e(1), e(2)]);

        // EvaluationCode<Gf4> m = 3: encoders, traits, ECP, GS, KV.
        let eval_c =
            EvaluationCode::one_point(&field, places.clone(), pole.clone(), 3, lim).unwrap();
        let k_e = eval_c.dimension();
        let b_enc = eval_c.basis_encoder().unwrap();
        let mut b_ws = b_enc.encoder_workspace().unwrap();
        let mut ecw = [Elem::<Gf4>::ZERO; 8];
        let em = vec![Elem::<Gf4>::ONE; k_e];
        b_enc.encode_into(&em, &mut ecw, &mut b_ws).unwrap();

        let ap_enc = eval_c.apery_encoder(lim).unwrap();
        let mut ap_ws = ap_enc.encoder_workspace().unwrap();
        let mut acw = [Elem::<Gf4>::ZERO; 8];
        ap_enc.encode_into(&em, &mut acw, &mut ap_ws).unwrap();

        let info = eval_c.default_information_set().unwrap();
        let sys = eval_c.systematic(&info).unwrap();
        let mut sys_ws = sys.encoder_workspace().unwrap();
        let mut scw = [Elem::<Gf4>::ZERO; 8];
        sys.encode_into(&em, &mut scw, &mut sys_ws).unwrap();

        let mut ews = eval_c.membership_workspace().unwrap();
        assert!(eval_c.contains(&ecw, &mut ews).unwrap());
        let mut bad_ecw = ecw;
        bad_ecw[0] += Elem::<Gf4>::ONE;
        assert!(!eval_c.contains(&bad_ecw, &mut ews).unwrap());
        let mut esyn = vec![Elem::<Gf4>::ZERO; eval_c.check_count()];
        eval_c.syndrome_into(&ecw, &mut esyn, &mut ews).unwrap();
        assert!(esyn.iter().all(|x| x.is_zero()));
        let mut erec = [Elem::<Gf4>::ZERO; 8];
        eval_c
            .recover_into(&ecw, &[0], &mut erec, &mut ews)
            .unwrap();
        assert_eq!(erec, ecw);

        let fr_eval = FengRaoDecoder::for_evaluation(eval_c.clone(), lim).unwrap();
        let mut fre_ws = fr_eval.workspace().unwrap();
        let mut fre_out = [Elem::<Gf4>::ZERO; 8];
        let mut fre_rx = ecw;
        fre_rx[1] += Elem::<Gf4>::ONE;
        let fre_rep = fr_eval
            .decode_into(&fre_rx, &[], &mut fre_out, &mut fre_ws)
            .unwrap();
        assert_eq!(fre_rep.unflagged_errors(), 1);
        assert_eq!(fre_out, ecw);

        let ecp = EcpDecoder::for_evaluation(eval_c.clone(), lim).unwrap();
        let mut ecp_ws = ecp.workspace().unwrap();
        let mut ecp_out = [Elem::<Gf4>::ZERO; 8];
        ecp.decode_into(&ecw, &[], &mut ecp_out, &mut ecp_ws)
            .unwrap();
        assert_eq!(ecp_out, ecw);
        let mut ecp_p = vec![0u8; 8 * Gf4::BYTES];
        fgf::ops::pack::<Gf4>(&mut ecp_p, &ecw);
        assert!(ecp.decode_packed_batch_into(&mut [ecp_p.as_mut_slice()], &mut ecp_ws)[0].is_ok());
        assert!(
            ecp.decode_packed_batch_with_erasures_into(
                &mut [ecp_p.as_mut_slice()],
                &[&[0]],
                &mut ecp_ws,
            )[0]
            .is_ok()
        );

        let gs = GsDecoder::for_evaluation(eval_c.clone(), 2, lim).unwrap();
        let mut gs_ws = gs.workspace().unwrap();
        let mut gs_out = gs.candidate_list().unwrap();
        gs.decode_erasures_into(&ecw, &[], &mut gs_ws, &mut gs_out)
            .unwrap();
        assert!(gs_out.iter().any(|c| c.codeword() == ecw));
        let mut gs_outs = [gs.candidate_list().unwrap()];
        assert!(gs.decode_batch_into(&[ecw.as_slice()], &mut gs_ws, &mut gs_outs)[0].is_ok());

        let kv = KvDecoder::for_evaluation(
            eval_c,
            KvConfig::new(KvBudget::Cost(16), KvAssignment::Proportional),
            lim,
        )
        .unwrap();
        let mut kv_ws = kv.workspace().unwrap();
        let mut kv_out = kv.candidate_list().unwrap();
        let slab = QarySlab::<Gf4>::certain(&ecw).unwrap();
        kv.decode_into(slab.as_view(), &mut kv_ws, &mut kv_out)
            .unwrap();
        assert!(kv_out.iter().any(|c| c.codeword() == ecw));
        let mut kv_outs = [kv.candidate_list().unwrap()];
        assert!(kv.decode_batch_into(&[slab.as_view()], &mut kv_ws, &mut kv_outs)[0].is_ok());
        let offs = [0usize, 1, 2, 3, 4, 5, 6, 7, 8];
        let ents: Vec<_> = ecw
            .iter()
            .map(|&sym| gs_engine::kv::SparseSymbol {
                symbol: sym,
                log_likelihood: 0.0,
            })
            .collect();
        let oms = [gs_engine::kv::Omitted::Background(-6.0); 8];
        let sview = SparseView::<Gf4>::new(&offs, &ents, &oms).unwrap();
        kv.decode_sparse_into(sview, &mut kv_ws, &mut kv_out)
            .unwrap();
        assert!(kv_out.iter().any(|c| c.codeword() == ecw));

        // DifferentialCode<Gf4> m = 4 (traits, basis encoder) and m = 5 (FengRaoDecoder).
        let diff4 =
            DifferentialCode::one_point(&field, places.clone(), pole.clone(), 4, lim).unwrap();
        let d_enc = diff4.basis_encoder().unwrap();
        let mut d_ews = d_enc.encoder_workspace().unwrap();
        let mut dcw = [Elem::<Gf4>::ZERO; 8];
        let dm = vec![Elem::<Gf4>::ONE; diff4.dimension()];
        d_enc.encode_into(&dm, &mut dcw, &mut d_ews).unwrap();
        let mut dws = diff4.membership_workspace().unwrap();
        assert!(diff4.contains(&dcw, &mut dws).unwrap());
        let mut bad_dcw = dcw;
        bad_dcw[0] += Elem::<Gf4>::ONE;
        assert!(!diff4.contains(&bad_dcw, &mut dws).unwrap());
        assert!(diff4.check_space(lim).unwrap().dimension() >= 1);
        assert_eq!(diff4.evaluation_plan(lim).unwrap().point_count(), 8);
        assert_eq!(diff4.dual(lim).unwrap().dimension(), 8 - diff4.dimension());
        let mut dsyn = vec![Elem::<Gf4>::ZERO; diff4.check_count()];
        diff4.syndrome_into(&dcw, &mut dsyn, &mut dws).unwrap();
        assert!(dsyn.iter().all(|x| x.is_zero()));
        let mut drec = [Elem::<Gf4>::ZERO; 8];
        diff4.recover_into(&dcw, &[0], &mut drec, &mut dws).unwrap();
        assert_eq!(drec, dcw);

        let diff5 = DifferentialCode::one_point(&field, places, pole, 5, lim).unwrap();
        let fr = FengRaoDecoder::for_differential(diff5, lim).unwrap();
        let mut fr_ws = fr.workspace().unwrap();
        let mut fr_out = [Elem::<Gf4>::ZERO; 8];
        fr.decode_into(&[Elem::<Gf4>::ZERO; 8], &[], &mut fr_out, &mut fr_ws)
            .unwrap();
        let mut fr_p = vec![0u8; 8 * Gf4::BYTES];
        assert!(
            fr.decode_packed_with_erasures_into(&mut fr_p, &[0], &mut fr_ws)
                .is_ok()
        );
        assert!(fr.decode_packed_batch_into(&mut [fr_p.as_mut_slice()], &mut fr_ws)[0].is_ok());
        assert!(
            fr.decode_packed_batch_with_erasures_into(
                &mut [fr_p.as_mut_slice()],
                &[&[0]],
                &mut fr_ws,
            )[0]
            .is_ok()
        );

        #[cfg(feature = "parallel")]
        {
            let mut ecp_pws = [ecp.workspace().unwrap()];
            assert!(
                ecp.decode_packed_batch_par_into(&mut [ecp_p.as_mut_slice()], &mut ecp_pws)[0]
                    .is_ok()
            );
            assert!(
                ecp.decode_packed_batch_with_erasures_par_into(
                    &mut [ecp_p.as_mut_slice()],
                    &[&[0]],
                    &mut ecp_pws,
                )[0]
                .is_ok()
            );
            let mut fr_pws = [fr.workspace().unwrap()];
            assert!(
                fr.decode_packed_batch_par_into(&mut [fr_p.as_mut_slice()], &mut fr_pws)[0].is_ok()
            );
            assert!(
                fr.decode_packed_batch_with_erasures_par_into(
                    &mut [fr_p.as_mut_slice()],
                    &[&[0]],
                    &mut fr_pws,
                )[0]
                .is_ok()
            );
            let mut gs_pws = vec![gs.workspace().unwrap()];
            assert!(
                gs.decode_batch_par_into(&[ecw.as_slice()], &mut gs_pws, &mut gs_outs)[0].is_ok()
            );
            let mut kv_pws = [kv.workspace().unwrap()];
            assert!(
                kv.decode_batch_par_into(&[slab.as_view()], &mut kv_pws, &mut kv_outs)[0].is_ok()
            );
        }
    }

    #[test]
    #[should_panic(expected = "RationalBridge::map_eval_message_into: input length")]
    fn e3_bridge_map_eval_wrong_in_len() {
        let lim = Limits::default();
        let c = RationalCode::<F5>::indexed(4, 2, false).unwrap();
        let b = c.to_evaluation_code(lim).unwrap();
        let mut out = [Elem::<F5>::ZERO; 2];
        b.map_eval_message_into(&[Elem::<F5>::ZERO; 1], &mut out);
    }

    #[test]
    #[should_panic(expected = "RationalBridge::map_eval_message_into: output length")]
    fn e3_bridge_map_eval_wrong_out_len() {
        let lim = Limits::default();
        let c = RationalCode::<F5>::indexed(4, 2, false).unwrap();
        let b = c.to_evaluation_code(lim).unwrap();
        let mut out = [Elem::<F5>::ZERO; 1];
        b.map_eval_message_into(&[Elem::<F5>::ZERO; 2], &mut out);
    }

    #[test]
    #[should_panic(expected = "RationalBridge::map_rational_message_into: input length")]
    fn e3_bridge_map_rational_wrong_in_len() {
        let lim = Limits::default();
        let c = RationalCode::<F5>::indexed(4, 2, false).unwrap();
        let b = c.to_evaluation_code(lim).unwrap();
        let mut out = [Elem::<F5>::ZERO; 2];
        b.map_rational_message_into(&[Elem::<F5>::ZERO; 1], &mut out);
    }

    #[test]
    #[should_panic(expected = "RationalBridge::map_rational_message_into: output length")]
    fn e3_bridge_map_rational_wrong_out_len() {
        let lim = Limits::default();
        let c = RationalCode::<F5>::indexed(4, 2, false).unwrap();
        let b = c.to_evaluation_code(lim).unwrap();
        let mut out = [Elem::<F5>::ZERO; 1];
        b.map_rational_message_into(&[Elem::<F5>::ZERO; 2], &mut out);
    }

    #[test]
    #[should_panic(expected = "workspace geometry")]
    fn e3_eval_workspace_mismatch() {
        let lim = Limits::default();
        let (field, places, pole) = herm_gf4();
        let c1 = EvaluationCode::one_point(&field, places.clone(), pole.clone(), 3, lim).unwrap();
        let c2 = EvaluationCode::one_point(&field, places, pole, 4, lim).unwrap();
        let mut ws = c2.membership_workspace().unwrap();
        let _ = c1.contains(&[Elem::<Gf4>::ZERO; 8], &mut ws);
    }

    #[test]
    #[should_panic(expected = "EvaluationCode::contains: word length")]
    fn e3_eval_contains_wrong_word_len() {
        let lim = Limits::default();
        let (field, places, pole) = herm_gf4();
        let c = EvaluationCode::one_point(&field, places, pole, 3, lim).unwrap();
        let mut ws = c.membership_workspace().unwrap();
        let _ = c.contains(&[Elem::<Gf4>::ZERO; 7], &mut ws);
    }

    #[test]
    #[should_panic(expected = "EvaluationCode::syndrome_into: word length")]
    fn e3_eval_syndrome_wrong_word_len() {
        let lim = Limits::default();
        let (field, places, pole) = herm_gf4();
        let c = EvaluationCode::one_point(&field, places, pole, 3, lim).unwrap();
        let mut ws = c.syndrome_workspace().unwrap();
        let mut out = vec![Elem::<Gf4>::ZERO; c.check_count()];
        let _ = c.syndrome_into(&[Elem::<Gf4>::ZERO; 7], &mut out, &mut ws);
    }

    #[test]
    #[should_panic(expected = "EvaluationCode::syndrome_into: output length")]
    fn e3_eval_syndrome_wrong_out_len() {
        let lim = Limits::default();
        let (field, places, pole) = herm_gf4();
        let c = EvaluationCode::one_point(&field, places, pole, 3, lim).unwrap();
        let mut ws = c.syndrome_workspace().unwrap();
        let mut out = vec![Elem::<Gf4>::ZERO; c.check_count() - 1];
        let _ = c.syndrome_into(&[Elem::<Gf4>::ZERO; 8], &mut out, &mut ws);
    }

    #[test]
    #[should_panic(expected = "EvaluationCode::recover_into: input length")]
    fn e3_eval_recover_wrong_received_len() {
        let lim = Limits::default();
        let (field, places, pole) = herm_gf4();
        let c = EvaluationCode::one_point(&field, places, pole, 3, lim).unwrap();
        let mut ws = c.erasure_workspace().unwrap();
        let mut out = [Elem::<Gf4>::ZERO; 8];
        let _ = c.recover_into(&[Elem::<Gf4>::ZERO; 7], &[0], &mut out, &mut ws);
    }

    #[test]
    #[should_panic(expected = "EvaluationCode::recover_into: output length")]
    fn e3_eval_recover_wrong_out_len() {
        let lim = Limits::default();
        let (field, places, pole) = herm_gf4();
        let c = EvaluationCode::one_point(&field, places, pole, 3, lim).unwrap();
        let mut ws = c.erasure_workspace().unwrap();
        let mut out = [Elem::<Gf4>::ZERO; 7];
        let _ = c.recover_into(&[Elem::<Gf4>::ZERO; 8], &[0], &mut out, &mut ws);
    }

    #[test]
    #[should_panic(expected = "workspace geometry")]
    fn e3_diff_workspace_mismatch() {
        let lim = Limits::default();
        let (field, places, pole) = herm_gf4();
        let c1 = DifferentialCode::one_point(&field, places.clone(), pole.clone(), 4, lim).unwrap();
        let c2 = DifferentialCode::one_point(&field, places, pole, 5, lim).unwrap();
        let mut ws = c2.membership_workspace().unwrap();
        let _ = c1.contains(&[Elem::<Gf4>::ZERO; 8], &mut ws);
    }

    #[test]
    #[should_panic(expected = "DifferentialCode::contains: word length")]
    fn e3_diff_contains_wrong_word_len() {
        let lim = Limits::default();
        let (field, places, pole) = herm_gf4();
        let c = DifferentialCode::one_point(&field, places, pole, 4, lim).unwrap();
        let mut ws = c.membership_workspace().unwrap();
        let _ = c.contains(&[Elem::<Gf4>::ZERO; 7], &mut ws);
    }

    #[test]
    #[should_panic(expected = "DifferentialCode::syndrome_into: word length")]
    fn e3_diff_syndrome_wrong_word_len() {
        let lim = Limits::default();
        let (field, places, pole) = herm_gf4();
        let c = DifferentialCode::one_point(&field, places, pole, 4, lim).unwrap();
        let mut ws = c.syndrome_workspace().unwrap();
        let mut out = vec![Elem::<Gf4>::ZERO; c.check_count()];
        let _ = c.syndrome_into(&[Elem::<Gf4>::ZERO; 7], &mut out, &mut ws);
    }

    #[test]
    #[should_panic(expected = "DifferentialCode::syndrome_into: output length")]
    fn e3_diff_syndrome_wrong_out_len() {
        let lim = Limits::default();
        let (field, places, pole) = herm_gf4();
        let c = DifferentialCode::one_point(&field, places, pole, 4, lim).unwrap();
        let mut ws = c.syndrome_workspace().unwrap();
        let mut out = vec![Elem::<Gf4>::ZERO; c.check_count() - 1];
        let _ = c.syndrome_into(&[Elem::<Gf4>::ZERO; 8], &mut out, &mut ws);
    }

    #[test]
    #[should_panic(expected = "DifferentialCode::recover_into: input length")]
    fn e3_diff_recover_wrong_received_len() {
        let lim = Limits::default();
        let (field, places, pole) = herm_gf4();
        let c = DifferentialCode::one_point(&field, places, pole, 4, lim).unwrap();
        let mut ws = c.erasure_workspace().unwrap();
        let mut out = [Elem::<Gf4>::ZERO; 8];
        let _ = c.recover_into(&[Elem::<Gf4>::ZERO; 7], &[0], &mut out, &mut ws);
    }

    #[test]
    #[should_panic(expected = "DifferentialCode::recover_into: output length")]
    fn e3_diff_recover_wrong_out_len() {
        let lim = Limits::default();
        let (field, places, pole) = herm_gf4();
        let c = DifferentialCode::one_point(&field, places, pole, 4, lim).unwrap();
        let mut ws = c.erasure_workspace().unwrap();
        let mut out = [Elem::<Gf4>::ZERO; 7];
        let _ = c.recover_into(&[Elem::<Gf4>::ZERO; 8], &[0], &mut out, &mut ws);
    }

    #[test]
    #[should_panic(expected = "BasisEncoder::encode_into: message length")]
    fn e3_eval_basis_wrong_msg_len() {
        let lim = Limits::default();
        let (field, places, pole) = herm_gf4();
        let c = EvaluationCode::one_point(&field, places, pole, 3, lim).unwrap();
        let enc = c.basis_encoder().unwrap();
        let mut ws = enc.encoder_workspace().unwrap();
        let mut out = [Elem::<Gf4>::ZERO; 8];
        let _ = enc.encode_into(
            &vec![Elem::<Gf4>::ZERO; c.dimension() - 1],
            &mut out,
            &mut ws,
        );
    }

    #[test]
    #[should_panic(expected = "BasisEncoder::encode_into: output length")]
    fn e3_eval_basis_wrong_out_len() {
        let lim = Limits::default();
        let (field, places, pole) = herm_gf4();
        let c = EvaluationCode::one_point(&field, places, pole, 3, lim).unwrap();
        let enc = c.basis_encoder().unwrap();
        let mut ws = enc.encoder_workspace().unwrap();
        let mut out = [Elem::<Gf4>::ZERO; 7];
        let _ = enc.encode_into(&vec![Elem::<Gf4>::ZERO; c.dimension()], &mut out, &mut ws);
    }

    #[test]
    #[should_panic(expected = "BasisEncoder::encode_into: message length")]
    fn e3_diff_basis_wrong_msg_len() {
        let lim = Limits::default();
        let (field, places, pole) = herm_gf4();
        let c = DifferentialCode::one_point(&field, places, pole, 4, lim).unwrap();
        let enc = c.basis_encoder().unwrap();
        let mut ws = enc.encoder_workspace().unwrap();
        let mut out = [Elem::<Gf4>::ZERO; 8];
        let _ = enc.encode_into(
            &vec![Elem::<Gf4>::ZERO; c.dimension() - 1],
            &mut out,
            &mut ws,
        );
    }

    #[test]
    #[should_panic(expected = "BasisEncoder::encode_into: output length")]
    fn e3_diff_basis_wrong_out_len() {
        let lim = Limits::default();
        let (field, places, pole) = herm_gf4();
        let c = DifferentialCode::one_point(&field, places, pole, 4, lim).unwrap();
        let enc = c.basis_encoder().unwrap();
        let mut ws = enc.encoder_workspace().unwrap();
        let mut out = [Elem::<Gf4>::ZERO; 7];
        let _ = enc.encode_into(&vec![Elem::<Gf4>::ZERO; c.dimension()], &mut out, &mut ws);
    }

    #[test]
    #[should_panic(expected = "AperyEncoder::encode_into: message length")]
    fn e3_apery_wrong_msg_len() {
        let lim = Limits::default();
        let (field, places, pole) = herm_gf4();
        let c = EvaluationCode::one_point(&field, places, pole, 3, lim).unwrap();
        let enc = c.apery_encoder(lim).unwrap();
        let mut ws = enc.encoder_workspace().unwrap();
        let mut out = [Elem::<Gf4>::ZERO; 8];
        let _ = enc.encode_into(
            &vec![Elem::<Gf4>::ZERO; c.dimension() - 1],
            &mut out,
            &mut ws,
        );
    }

    #[test]
    #[should_panic(expected = "AperyEncoder::encode_into: output length")]
    fn e3_apery_wrong_out_len() {
        let lim = Limits::default();
        let (field, places, pole) = herm_gf4();
        let c = EvaluationCode::one_point(&field, places, pole, 3, lim).unwrap();
        let enc = c.apery_encoder(lim).unwrap();
        let mut ws = enc.encoder_workspace().unwrap();
        let mut out = [Elem::<Gf4>::ZERO; 7];
        let _ = enc.encode_into(&vec![Elem::<Gf4>::ZERO; c.dimension()], &mut out, &mut ws);
    }

    #[test]
    #[should_panic(expected = "SystematicEncoder::new: information length")]
    fn e3_curve_systematic_wrong_info_len() {
        let lim = Limits::default();
        let (field, places, pole) = herm_gf4();
        let c = EvaluationCode::one_point(&field, places, pole, 3, lim).unwrap();
        let _ = c.systematic(&[0]);
    }

    #[test]
    #[should_panic(expected = "SystematicEncoder::encode_into: message length")]
    fn e3_curve_systematic_wrong_msg_len() {
        let lim = Limits::default();
        let (field, places, pole) = herm_gf4();
        let c = EvaluationCode::one_point(&field, places, pole, 3, lim).unwrap();
        let info = c.default_information_set().unwrap();
        let sys = c.systematic(&info).unwrap();
        let mut ws = sys.encoder_workspace().unwrap();
        let mut out = [Elem::<Gf4>::ZERO; 8];
        let _ = sys.encode_into(
            &vec![Elem::<Gf4>::ZERO; c.dimension() - 1],
            &mut out,
            &mut ws,
        );
    }

    #[test]
    #[should_panic(expected = "SystematicEncoder::encode_into: output length")]
    fn e3_curve_systematic_wrong_out_len() {
        let lim = Limits::default();
        let (field, places, pole) = herm_gf4();
        let c = EvaluationCode::one_point(&field, places, pole, 3, lim).unwrap();
        let info = c.default_information_set().unwrap();
        let sys = c.systematic(&info).unwrap();
        let mut ws = sys.encoder_workspace().unwrap();
        let mut out = [Elem::<Gf4>::ZERO; 7];
        let _ = sys.encode_into(&vec![Elem::<Gf4>::ZERO; c.dimension()], &mut out, &mut ws);
    }

    #[test]
    #[should_panic(expected = "decode_packed_batch_into: frame 0 byte length")]
    fn e3_ecp_batch_wrong_frame_len() {
        let lim = Limits::default();
        let (field, places, pole) = herm_gf4();
        let c = EvaluationCode::one_point(&field, places, pole, 3, lim).unwrap();
        let dec = EcpDecoder::for_evaluation(c, lim).unwrap();
        let mut ws = dec.workspace().unwrap();
        let mut bad = vec![0u8; 7 * Gf4::BYTES];
        let _ = dec.decode_packed_batch_into(&mut [bad.as_mut_slice()], &mut ws);
    }

    #[test]
    #[should_panic(expected = "word count 1 != erasure count 0")]
    fn e3_ecp_batch_erasures_wrong_count() {
        let lim = Limits::default();
        let (field, places, pole) = herm_gf4();
        let c = EvaluationCode::one_point(&field, places, pole, 3, lim).unwrap();
        let dec = EcpDecoder::for_evaluation(c, lim).unwrap();
        let mut ws = dec.workspace().unwrap();
        let mut w = vec![0u8; 8 * Gf4::BYTES];
        let _ = dec.decode_packed_batch_with_erasures_into(&mut [w.as_mut_slice()], &[], &mut ws);
    }

    #[test]
    #[should_panic(expected = "decode_packed_batch_with_erasures_into: frame 0 byte length")]
    fn e3_ecp_batch_erasures_wrong_frame_len() {
        let lim = Limits::default();
        let (field, places, pole) = herm_gf4();
        let c = EvaluationCode::one_point(&field, places, pole, 3, lim).unwrap();
        let dec = EcpDecoder::for_evaluation(c, lim).unwrap();
        let mut ws = dec.workspace().unwrap();
        let mut bad = vec![0u8; 7 * Gf4::BYTES];
        let _ =
            dec.decode_packed_batch_with_erasures_into(&mut [bad.as_mut_slice()], &[&[]], &mut ws);
    }

    #[test]
    #[should_panic(expected = "EcpDecoder::decode_into: received length")]
    fn e3_ecp_decode_wrong_received_len() {
        let lim = Limits::default();
        let (field, places, pole) = herm_gf4();
        let c = EvaluationCode::one_point(&field, places, pole, 3, lim).unwrap();
        let dec = EcpDecoder::for_evaluation(c, lim).unwrap();
        let mut ws = dec.workspace().unwrap();
        let mut out = [Elem::<Gf4>::ZERO; 8];
        let _ = dec.decode_into(&[Elem::<Gf4>::ZERO; 7], &[], &mut out, &mut ws);
    }

    #[test]
    #[should_panic(expected = "EcpDecoder::decode_into: output length")]
    fn e3_ecp_decode_wrong_out_len() {
        let lim = Limits::default();
        let (field, places, pole) = herm_gf4();
        let c = EvaluationCode::one_point(&field, places, pole, 3, lim).unwrap();
        let dec = EcpDecoder::for_evaluation(c, lim).unwrap();
        let mut ws = dec.workspace().unwrap();
        let mut out = [Elem::<Gf4>::ZERO; 7];
        let _ = dec.decode_into(&[Elem::<Gf4>::ZERO; 8], &[], &mut out, &mut ws);
    }

    #[test]
    #[should_panic(expected = "word byte length")]
    fn e3_fengrao_packed_wrong_len() {
        let lim = Limits::default();
        let (field, places, pole) = herm_gf4();
        let c = DifferentialCode::one_point(&field, places, pole, 5, lim).unwrap();
        let dec = FengRaoDecoder::for_differential(c, lim).unwrap();
        let mut ws = dec.workspace().unwrap();
        let mut bad = vec![0u8; 7 * Gf4::BYTES];
        let _ = dec.decode_packed_with_erasures_into(&mut bad, &[], &mut ws);
    }

    #[test]
    #[should_panic(expected = "decode_packed_batch_into: frame 0 byte length")]
    fn e3_fengrao_batch_wrong_frame_len() {
        let lim = Limits::default();
        let (field, places, pole) = herm_gf4();
        let c = DifferentialCode::one_point(&field, places, pole, 5, lim).unwrap();
        let dec = FengRaoDecoder::for_differential(c, lim).unwrap();
        let mut ws = dec.workspace().unwrap();
        let mut bad = vec![0u8; 7 * Gf4::BYTES];
        let _ = dec.decode_packed_batch_into(&mut [bad.as_mut_slice()], &mut ws);
    }

    #[test]
    #[should_panic(expected = "word count 1 != erasure count 0")]
    fn e3_fengrao_batch_erasures_wrong_count() {
        let lim = Limits::default();
        let (field, places, pole) = herm_gf4();
        let c = DifferentialCode::one_point(&field, places, pole, 5, lim).unwrap();
        let dec = FengRaoDecoder::for_differential(c, lim).unwrap();
        let mut ws = dec.workspace().unwrap();
        let mut w = vec![0u8; 8 * Gf4::BYTES];
        let _ = dec.decode_packed_batch_with_erasures_into(&mut [w.as_mut_slice()], &[], &mut ws);
    }

    #[test]
    #[should_panic(expected = "decode_packed_batch_with_erasures_into: frame 0 byte length")]
    fn e3_fengrao_batch_erasures_wrong_frame_len() {
        let lim = Limits::default();
        let (field, places, pole) = herm_gf4();
        let c = DifferentialCode::one_point(&field, places, pole, 5, lim).unwrap();
        let dec = FengRaoDecoder::for_differential(c, lim).unwrap();
        let mut ws = dec.workspace().unwrap();
        let mut bad = vec![0u8; 7 * Gf4::BYTES];
        let _ =
            dec.decode_packed_batch_with_erasures_into(&mut [bad.as_mut_slice()], &[&[]], &mut ws);
    }

    #[test]
    #[should_panic(expected = "FengRaoDecoder::decode_into: received length")]
    fn e3_fengrao_decode_wrong_received_len() {
        let lim = Limits::default();
        let (field, places, pole) = herm_gf4();
        let c = DifferentialCode::one_point(&field, places, pole, 5, lim).unwrap();
        let dec = FengRaoDecoder::for_differential(c, lim).unwrap();
        let mut ws = dec.workspace().unwrap();
        let mut out = [Elem::<Gf4>::ZERO; 8];
        let _ = dec.decode_into(&[Elem::<Gf4>::ZERO; 7], &[], &mut out, &mut ws);
    }

    #[test]
    #[should_panic(expected = "FengRaoDecoder::decode_into: output length")]
    fn e3_fengrao_decode_wrong_out_len() {
        let lim = Limits::default();
        let (field, places, pole) = herm_gf4();
        let c = DifferentialCode::one_point(&field, places, pole, 5, lim).unwrap();
        let dec = FengRaoDecoder::for_differential(c, lim).unwrap();
        let mut ws = dec.workspace().unwrap();
        let mut out = [Elem::<Gf4>::ZERO; 7];
        let _ = dec.decode_into(&[Elem::<Gf4>::ZERO; 8], &[], &mut out, &mut ws);
    }

    #[test]
    #[should_panic(expected = "GsDecoder::decode_erasures_into: received length")]
    fn e3_curve_gs_wrong_received_len() {
        let lim = Limits::default();
        let (field, places, pole) = herm_gf4();
        let c = EvaluationCode::one_point(&field, places, pole, 3, lim).unwrap();
        let gs = GsDecoder::for_evaluation(c, 2, lim).unwrap();
        let mut ws = gs.workspace().unwrap();
        let mut out = gs.candidate_list().unwrap();
        let _ = gs.decode_erasures_into(&[Elem::<Gf4>::ZERO; 7], &[], &mut ws, &mut out);
    }

    #[test]
    #[should_panic(expected = "received count 1 != outputs count 0")]
    fn e3_curve_gs_batch_wrong_output_count() {
        let lim = Limits::default();
        let (field, places, pole) = herm_gf4();
        let c = EvaluationCode::one_point(&field, places, pole, 3, lim).unwrap();
        let gs = GsDecoder::for_evaluation(c, 2, lim).unwrap();
        let mut ws = gs.workspace().unwrap();
        let w = [Elem::<Gf4>::ZERO; 8];
        let _ = gs.decode_batch_into(&[w.as_slice()], &mut ws, &mut []);
    }

    #[test]
    #[should_panic(expected = "frame 0 length 7 != code length 8")]
    fn e3_curve_gs_batch_wrong_frame_len() {
        let lim = Limits::default();
        let (field, places, pole) = herm_gf4();
        let c = EvaluationCode::one_point(&field, places, pole, 3, lim).unwrap();
        let gs = GsDecoder::for_evaluation(c, 2, lim).unwrap();
        let mut ws = gs.workspace().unwrap();
        let mut out = [gs.candidate_list().unwrap()];
        let w = [Elem::<Gf4>::ZERO; 7];
        let _ = gs.decode_batch_into(&[w.as_slice()], &mut ws, &mut out);
    }

    #[test]
    #[should_panic(expected = "KvDecoder::decode_into: row count")]
    fn e3_curve_kv_wrong_rows() {
        let lim = Limits::default();
        let (field, places, pole) = herm_gf4();
        let c = EvaluationCode::one_point(&field, places, pole, 3, lim).unwrap();
        let kv = KvDecoder::for_evaluation(
            c,
            KvConfig::new(KvBudget::Cost(16), KvAssignment::Proportional),
            lim,
        )
        .unwrap();
        let mut ws = kv.workspace().unwrap();
        let mut out = kv.candidate_list().unwrap();
        let slab = QarySlab::<Gf4>::uniform(7).unwrap();
        let _ = kv.decode_into(slab.as_view(), &mut ws, &mut out);
    }

    #[test]
    #[should_panic(expected = "KvDecoder::decode_sparse_into: row count")]
    fn e3_curve_kv_sparse_wrong_rows() {
        let lim = Limits::default();
        let (field, places, pole) = herm_gf4();
        let c = EvaluationCode::one_point(&field, places, pole, 3, lim).unwrap();
        let kv = KvDecoder::for_evaluation(
            c,
            KvConfig::new(KvBudget::Cost(16), KvAssignment::Proportional),
            lim,
        )
        .unwrap();
        let mut ws = kv.workspace().unwrap();
        let mut out = kv.candidate_list().unwrap();
        let offsets = [0usize, 1, 2, 3, 4, 5, 6, 7];
        let entries = [gs_engine::kv::SparseSymbol {
            symbol: Elem::<Gf4>::ZERO,
            log_likelihood: 0.0,
        }; 7];
        let omitted = [gs_engine::kv::Omitted::Background(-6.0); 7];
        let view = SparseView::<Gf4>::new(&offsets, &entries, &omitted).unwrap();
        let _ = kv.decode_sparse_into(view, &mut ws, &mut out);
    }

    #[test]
    #[should_panic(expected = "input count 1 != output count 0")]
    fn e3_curve_kv_batch_wrong_output_count() {
        let lim = Limits::default();
        let (field, places, pole) = herm_gf4();
        let c = EvaluationCode::one_point(&field, places, pole, 3, lim).unwrap();
        let kv = KvDecoder::for_evaluation(
            c,
            KvConfig::new(KvBudget::Cost(16), KvAssignment::Proportional),
            lim,
        )
        .unwrap();
        let mut ws = kv.workspace().unwrap();
        let slab = QarySlab::<Gf4>::uniform(8).unwrap();
        let _ = kv.decode_batch_into(&[slab.as_view()], &mut ws, &mut []);
    }

    #[test]
    #[should_panic(expected = "frame 0 row count 7 != code length 8")]
    fn e3_curve_kv_batch_wrong_frame_rows() {
        let lim = Limits::default();
        let (field, places, pole) = herm_gf4();
        let c = EvaluationCode::one_point(&field, places, pole, 3, lim).unwrap();
        let kv = KvDecoder::for_evaluation(
            c,
            KvConfig::new(KvBudget::Cost(16), KvAssignment::Proportional),
            lim,
        )
        .unwrap();
        let mut ws = kv.workspace().unwrap();
        let mut out = [kv.candidate_list().unwrap()];
        let slab = QarySlab::<Gf4>::uniform(7).unwrap();
        let _ = kv.decode_batch_into(&[slab.as_view()], &mut ws, &mut out);
    }

    #[cfg(feature = "parallel")]
    mod par_contracts {
        use super::*;

        #[test]
        #[should_panic(expected = "word count 1 != workspace count 0")]
        fn e3_ecp_par_wrong_ws_count() {
            let lim = Limits::default();
            let (field, places, pole) = herm_gf4();
            let c = EvaluationCode::one_point(&field, places, pole, 3, lim).unwrap();
            let dec = EcpDecoder::for_evaluation(c, lim).unwrap();
            let mut w = vec![0u8; 8 * Gf4::BYTES];
            let _ = dec.decode_packed_batch_par_into(&mut [w.as_mut_slice()], &mut []);
        }

        #[test]
        #[should_panic(expected = "decode_packed_batch_par_into: frame 0 byte length")]
        fn e3_ecp_par_wrong_frame_len() {
            let lim = Limits::default();
            let (field, places, pole) = herm_gf4();
            let c = EvaluationCode::one_point(&field, places, pole, 3, lim).unwrap();
            let dec = EcpDecoder::for_evaluation(c, lim).unwrap();
            let mut ws = [dec.workspace().unwrap()];
            let mut bad = vec![0u8; 7 * Gf4::BYTES];
            let _ = dec.decode_packed_batch_par_into(&mut [bad.as_mut_slice()], &mut ws);
        }

        #[test]
        #[should_panic(expected = "word count 1 != erasure count 0")]
        fn e3_ecp_par_erasures_wrong_erasure_count() {
            let lim = Limits::default();
            let (field, places, pole) = herm_gf4();
            let c = EvaluationCode::one_point(&field, places, pole, 3, lim).unwrap();
            let dec = EcpDecoder::for_evaluation(c, lim).unwrap();
            let mut ws = [dec.workspace().unwrap()];
            let mut w = vec![0u8; 8 * Gf4::BYTES];
            let _ = dec.decode_packed_batch_with_erasures_par_into(
                &mut [w.as_mut_slice()],
                &[],
                &mut ws,
            );
        }

        #[test]
        #[should_panic(expected = "word count 1 != workspace count 0")]
        fn e3_ecp_par_erasures_wrong_ws_count() {
            let lim = Limits::default();
            let (field, places, pole) = herm_gf4();
            let c = EvaluationCode::one_point(&field, places, pole, 3, lim).unwrap();
            let dec = EcpDecoder::for_evaluation(c, lim).unwrap();
            let mut w = vec![0u8; 8 * Gf4::BYTES];
            let _ = dec.decode_packed_batch_with_erasures_par_into(
                &mut [w.as_mut_slice()],
                &[&[]],
                &mut [],
            );
        }

        #[test]
        #[should_panic(
            expected = "decode_packed_batch_with_erasures_par_into: frame 0 byte length"
        )]
        fn e3_ecp_par_erasures_wrong_frame_len() {
            let lim = Limits::default();
            let (field, places, pole) = herm_gf4();
            let c = EvaluationCode::one_point(&field, places, pole, 3, lim).unwrap();
            let dec = EcpDecoder::for_evaluation(c, lim).unwrap();
            let mut ws = [dec.workspace().unwrap()];
            let mut bad = vec![0u8; 7 * Gf4::BYTES];
            let _ = dec.decode_packed_batch_with_erasures_par_into(
                &mut [bad.as_mut_slice()],
                &[&[]],
                &mut ws,
            );
        }

        #[test]
        #[should_panic(expected = "word count 1 != workspace count 0")]
        fn e3_fengrao_par_wrong_ws_count() {
            let lim = Limits::default();
            let (field, places, pole) = herm_gf4();
            let c = DifferentialCode::one_point(&field, places, pole, 5, lim).unwrap();
            let dec = FengRaoDecoder::for_differential(c, lim).unwrap();
            let mut w = vec![0u8; 8 * Gf4::BYTES];
            let _ = dec.decode_packed_batch_par_into(&mut [w.as_mut_slice()], &mut []);
        }

        #[test]
        #[should_panic(expected = "decode_packed_batch_par_into: frame 0 byte length")]
        fn e3_fengrao_par_wrong_frame_len() {
            let lim = Limits::default();
            let (field, places, pole) = herm_gf4();
            let c = DifferentialCode::one_point(&field, places, pole, 5, lim).unwrap();
            let dec = FengRaoDecoder::for_differential(c, lim).unwrap();
            let mut ws = [dec.workspace().unwrap()];
            let mut bad = vec![0u8; 7 * Gf4::BYTES];
            let _ = dec.decode_packed_batch_par_into(&mut [bad.as_mut_slice()], &mut ws);
        }

        #[test]
        #[should_panic(expected = "word count 1 != erasure count 0")]
        fn e3_fengrao_par_erasures_wrong_erasure_count() {
            let lim = Limits::default();
            let (field, places, pole) = herm_gf4();
            let c = DifferentialCode::one_point(&field, places, pole, 5, lim).unwrap();
            let dec = FengRaoDecoder::for_differential(c, lim).unwrap();
            let mut ws = [dec.workspace().unwrap()];
            let mut w = vec![0u8; 8 * Gf4::BYTES];
            let _ = dec.decode_packed_batch_with_erasures_par_into(
                &mut [w.as_mut_slice()],
                &[],
                &mut ws,
            );
        }

        #[test]
        #[should_panic(expected = "word count 1 != workspace count 0")]
        fn e3_fengrao_par_erasures_wrong_ws_count() {
            let lim = Limits::default();
            let (field, places, pole) = herm_gf4();
            let c = DifferentialCode::one_point(&field, places, pole, 5, lim).unwrap();
            let dec = FengRaoDecoder::for_differential(c, lim).unwrap();
            let mut w = vec![0u8; 8 * Gf4::BYTES];
            let _ = dec.decode_packed_batch_with_erasures_par_into(
                &mut [w.as_mut_slice()],
                &[&[]],
                &mut [],
            );
        }

        #[test]
        #[should_panic(
            expected = "decode_packed_batch_with_erasures_par_into: frame 0 byte length"
        )]
        fn e3_fengrao_par_erasures_wrong_frame_len() {
            let lim = Limits::default();
            let (field, places, pole) = herm_gf4();
            let c = DifferentialCode::one_point(&field, places, pole, 5, lim).unwrap();
            let dec = FengRaoDecoder::for_differential(c, lim).unwrap();
            let mut ws = [dec.workspace().unwrap()];
            let mut bad = vec![0u8; 7 * Gf4::BYTES];
            let _ = dec.decode_packed_batch_with_erasures_par_into(
                &mut [bad.as_mut_slice()],
                &[&[]],
                &mut ws,
            );
        }

        #[test]
        #[should_panic(expected = "received count 1 != workspaces count 0")]
        fn e3_curve_gs_par_wrong_ws_count() {
            let lim = Limits::default();
            let (field, places, pole) = herm_gf4();
            let c = EvaluationCode::one_point(&field, places, pole, 3, lim).unwrap();
            let gs = GsDecoder::for_evaluation(c, 2, lim).unwrap();
            let mut out = [gs.candidate_list().unwrap()];
            let w = [Elem::<Gf4>::ZERO; 8];
            let _ = gs.decode_batch_par_into(&[w.as_slice()], &mut [], &mut out);
        }

        #[test]
        #[should_panic(expected = "input count 1 != workspaces count 0")]
        fn e3_curve_kv_par_wrong_ws_count() {
            let lim = Limits::default();
            let (field, places, pole) = herm_gf4();
            let c = EvaluationCode::one_point(&field, places, pole, 3, lim).unwrap();
            let kv = KvDecoder::for_evaluation(
                c,
                KvConfig::new(KvBudget::Cost(16), KvAssignment::Proportional),
                lim,
            )
            .unwrap();
            let mut out = [kv.candidate_list().unwrap()];
            let slab = QarySlab::<Gf4>::uniform(8).unwrap();
            let _ = kv.decode_batch_par_into(&[slab.as_view()], &mut [], &mut out);
        }
    }
}
