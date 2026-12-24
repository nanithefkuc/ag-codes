//! Exhaustive genus-0 [`RationalCode`] oracle, duality, encoder, recovery,
//! unique decoding, GS/KV list decoding (including Möbius chart and full-projective
//! two-branch brute-force oracle), and `RationalBridge` tests.

#![forbid(unsafe_code)]
#![warn(clippy::pedantic)]
#![allow(
    clippy::similar_names,
    clippy::many_single_char_names,
    clippy::too_many_lines,
    clippy::cast_possible_truncation
)]

use ag_codes::error::Error;
use ag_codes::list::{
    CandidateOrder, GsDecoder, KvAssignment, KvBudget, KvConfig, KvDecoder, Selection,
    UniformRowPolicy,
};
use ag_codes::params::Limits;
use ag_codes::rational::RationalCode;
use fgf::binary::{AES, Polynomial as BinaryPoly};
use fgf::prime::{Goldilocks, Residue};
use fgf::{Elem, FieldBuffer, FieldElem, FiniteField};
use grs_codec::code::{GrsCode, ProjectivePoint};
use gs_engine::kv::{Omitted, SparseSymbol, SparseView};
use linear_code::code::{Closure, Code, Dimension, Encoder, Membership};
use linear_code::decode::{ErasureDecoder, UniqueDecoder};
use softmetric::qary::QarySlab;

type Gf4 = FiniteField<2, 2, BinaryPoly<0x7>>;
type Gf8 = FiniteField<2, 3, BinaryPoly<0xB>>;
type Gf16 = FiniteField<2, 4, BinaryPoly<0x13>>;
type Gf256 = FiniteField<2, 8, BinaryPoly<AES>>;
type F5 = FiniteField<5, 1, Residue>;
type F7 = FiniteField<7, 1, Residue>;

fn e<F: FieldBuffer>(idx: u128) -> Elem<F> {
    Elem::<F>::from_index(idx).expect("valid field element index")
}

fn eval_rational_oracle<F: FieldBuffer>(
    code: &RationalCode<F>,
    coeffs: &[Elem<F>],
) -> Vec<Elem<F>> {
    let k = code.dimension();
    assert_eq!(coeffs.len(), k);
    let mut out = vec![Elem::<F>::ZERO; code.length()];
    if k == 0 {
        return out;
    }
    for (i, (&pt, &v)) in code.points().iter().zip(code.multipliers()).enumerate() {
        let val = match pt {
            ProjectivePoint::Finite(alpha) => {
                let mut acc = Elem::<F>::ZERO;
                for &c in coeffs.iter().rev() {
                    acc = acc * alpha + c;
                }
                acc
            }
            ProjectivePoint::Infinity => coeffs[k - 1],
        };
        out[i] = v * val;
    }
    out
}

type OracleBall<F> = Vec<(Vec<Elem<F>>, Vec<Elem<F>>, usize)>;

fn brute_force_ball<F: FieldBuffer>(
    code: &RationalCode<F>,
    received: &[Elem<F>],
    erasures: &[usize],
    radius: usize,
) -> OracleBall<F> {
    let n = code.length();
    let k = code.dimension();
    let q = usize::try_from(F::ORDER).expect("small finite field");
    let mut erased_mask = vec![false; n];
    for &idx in erasures {
        erased_mask[idx] = true;
    }
    let total = q
        .checked_pow(u32::try_from(k).expect("small k"))
        .expect("small");
    let mut hits = Vec::new();
    for state in 0..total {
        let mut x = state;
        let mut msg = Vec::with_capacity(k);
        for _ in 0..k {
            msg.push(e::<F>((x % q) as u128));
            x /= q;
        }
        let cw = eval_rational_oracle(code, &msg);
        let dist = received
            .iter()
            .zip(cw.iter())
            .enumerate()
            .filter(|&(i, (&r, &c))| !erased_mask[i] && r != c)
            .count();
        if dist <= radius {
            hits.push((msg, cw, dist));
        }
    }
    hits.sort_by(|a, b| a.1.cmp(&b.1));
    hits
}

#[test]
fn rational_constructors_duality_endpoints_and_operations() {
    // 1. Odd-characteristic projective dual().dual() round-trip across ALL 0 <= k <= n (including n = 1).
    let pts_f7: Vec<ProjectivePoint<F7>> = vec![
        ProjectivePoint::Finite(e(0)),
        ProjectivePoint::Finite(e(2)),
        ProjectivePoint::Infinity,
        ProjectivePoint::Finite(e(5)),
        ProjectivePoint::Finite(e(6)),
    ];
    let scales_f7: Vec<Elem<F7>> = vec![e(3), e(2), e(5), e(4), e(6)];
    for k in 0..=pts_f7.len() {
        let code = RationalCode::new(pts_f7.clone(), scales_f7.clone(), k).expect("code");
        assert_eq!(code.length(), 5);
        assert_eq!(code.dimension(), k);
        assert_eq!(code.infinity(), Some(2));
        assert_eq!(code.as_grs().is_some(), k > 0);
        if k > 0 {
            let wrapped = RationalCode::from_grs(
                GrsCode::new(pts_f7.clone(), scales_f7.clone(), k).expect("grs"),
            );
            assert_eq!(wrapped.points(), code.points());
            assert_eq!(wrapped.multipliers(), code.multipliers());
        }

        let dual = code.dual();
        assert_eq!(dual.dimension(), 5 - k);
        assert_eq!(dual.points(), code.points());
        let dd = dual.dual();
        assert_eq!(dd.dimension(), code.dimension());
        assert_eq!(dd.points(), code.points());
        assert_eq!(dd.multipliers(), code.multipliers());

        // Verify orthogonality <c, d> == 0 for every basis vector of code and dual.
        let enc_c = code.basis_encoder();
        let mut ws_c = enc_c.encoder_workspace().expect("ws_c");
        let enc_d = dual.basis_encoder();
        let mut ws_d = enc_d.encoder_workspace().expect("ws_d");
        let mut cw_c = vec![Elem::<F7>::ZERO; 5];
        let mut cw_d = vec![Elem::<F7>::ZERO; 5];
        let mut mem_ws = code.membership_workspace().expect("mem_ws");
        for i in 0..k {
            let mut m = vec![Elem::<F7>::ZERO; k];
            m[i] = Elem::<F7>::ONE;
            enc_c.encode_into(&m, &mut cw_c, &mut ws_c).expect("enc_c");
            assert!(code.contains(&cw_c, &mut mem_ws).expect("contains"));
            let mut extracted = vec![Elem::<F7>::ZERO; k];
            enc_c
                .extract_into(&cw_c, &mut extracted, &mut ws_c)
                .expect("extract");
            assert_eq!(extracted, m);
            for j in 0..(5 - k) {
                let mut md = vec![Elem::<F7>::ZERO; 5 - k];
                md[j] = Elem::<F7>::ONE;
                enc_d.encode_into(&md, &mut cw_d, &mut ws_d).expect("enc_d");
                let dot = cw_c
                    .iter()
                    .zip(cw_d.iter())
                    .fold(Elem::<F7>::ZERO, |acc, (&a, &b)| acc + a * b);
                assert!(dot.is_zero(), "G * H^T must vanish at k={k} ({i}, {j})");
            }
        }
    }

    // 2. Single-point n = 1 endpoints (both finite and infinity, odd char!).
    for pt in [
        ProjectivePoint::Finite(e::<F7>(4)),
        ProjectivePoint::Infinity,
    ] {
        for k in 0..=1 {
            let c = RationalCode::new(vec![pt], vec![e(3)], k).expect("n=1");
            let d = c.dual();
            assert_eq!(d.dimension(), 1 - k);
            let dd = d.dual();
            assert_eq!(dd.multipliers(), c.multipliers());
            assert_eq!(dd.dimension(), c.dimension());
            // Odd-char infinity scale: -1/3 mod 7 = -5 = 2; dual of dual recovers 3!
            if pt == ProjectivePoint::Infinity {
                assert_eq!(d.multipliers()[0], (-e::<F7>(3)).inv());
            }
        }
    }

    // 3. Indexed, extended, cyclic, ordinary, and k == 0 membership/extraction/recovery/decode.
    let ext0 = RationalCode::<Gf16>::extended(17, 0).expect("ext0");
    assert_eq!(ext0.infinity(), Some(16));
    let mut mem0 = ext0.membership_workspace().expect("m0");
    assert!(
        ext0.contains(&[Elem::<Gf16>::ZERO; 17], &mut mem0)
            .expect("zero in k=0")
    );
    let mut non_zero = vec![Elem::<Gf16>::ZERO; 17];
    non_zero[0] = Elem::<Gf16>::ONE;
    assert!(!ext0.contains(&non_zero, &mut mem0).expect("nz not in k=0"));

    // k == 0 BasisEncoder, SystematicEncoder, RecoveryPlan, UniqueDecoder
    let b0 = ext0.basis_encoder();
    let mut b0_ws = b0.encoder_workspace().expect("b0_ws");
    let mut out0 = vec![e::<Gf16>(5); 17];
    b0.encode_into(&[], &mut out0, &mut b0_ws).expect("enc0");
    assert!(out0.iter().all(|x| x.is_zero()));
    assert_eq!(
        b0.extract_into(&non_zero, &mut [], &mut b0_ws),
        Err(Error::NotCodeword)
    );
    b0.extract_into(&out0, &mut [], &mut b0_ws).expect("ext0");

    let s0 = ext0.systematic(&[]).expect("s0");
    let mut s0_ws = s0.encoder_workspace().expect("s0_ws");
    s0.encode_into(&[], &mut out0, &mut s0_ws).expect("s0 enc");
    assert_eq!(
        s0.verify_and_extract_into(&non_zero, &mut [], &mut s0_ws),
        Err(Error::NotCodeword)
    );
    s0.verify_and_extract_into(&out0, &mut [], &mut s0_ws)
        .expect("s0 ver");

    let rp0 = ext0.recovery_plan(&[0, 1, 16], true).expect("rp0");
    let mut rp0_ws = rp0.workspace().expect("rp0_ws");
    let mut rec0 = vec![e::<Gf16>(9); 17];
    assert_eq!(
        rp0.recover_into(&non_zero, &mut rec0, &mut rp0_ws)
            .map(|_| ()),
        Ok(())
    );
    assert!(rec0.iter().all(|x| x.is_zero()));
    let mut bad_surplus = vec![Elem::<Gf16>::ZERO; 17];
    bad_surplus[5] = Elem::<Gf16>::ONE;
    let sentinel = vec![e::<Gf16>(7); 17];
    rec0.clone_from(&sentinel);
    assert_eq!(
        rp0.recover_into(&bad_surplus, &mut rec0, &mut rp0_ws),
        Err(Error::NotCodeword)
    );
    assert_eq!(rec0, sentinel, "output must stay untouched on error");

    let mut dec0_ws = ext0.decode_workspace().expect("d0");
    let mut err_word = vec![Elem::<Gf16>::ZERO; 17];
    err_word[2] = e(3);
    err_word[4] = e(7);
    let rep0 = ext0
        .decode_into(&err_word, &[0, 1], &mut rec0, &mut dec0_ws)
        .expect("dec0");
    assert_eq!(rep0.unflagged_errors(), 2);
    assert_eq!(rep0.erasures(), 2);
    assert!(rec0.iter().all(|x| x.is_zero()));

    // Cyclic RS over GF(256) (n = 15, primitive 15th root of unity = GENERATOR^17).
    let root15 = Elem::<Gf256>::GENERATOR.pow(17);
    let cyc = RationalCode::<Gf256>::cyclic(15, 9, root15, 1).expect("cyc");
    assert_eq!(cyc.length(), 15);
    assert_eq!(cyc.dimension(), 9);
    let cyc0 = RationalCode::<Gf256>::cyclic(15, 0, root15, 1).expect("cyc0");
    assert_eq!(cyc0.dimension(), 0);
    assert!(matches!(
        RationalCode::<Gf256>::cyclic(15, 9, Elem::<Gf256>::ONE, 1),
        Err(Error::RootOrder)
    ));

    // Puncture, shorten, permute closures!
    let base = RationalCode::<F7>::new(pts_f7.clone(), scales_f7.clone(), 3).expect("base");
    let (punc, pmap) = base.puncture(&[4, 2, 0]);
    assert_eq!(pmap.new_to_old(), &[4, 2, 0]);
    assert!(matches!(punc, Closure::Full(f) if f.length() == 3));
    let (punc4, _) = base.puncture(&[0, 1, 2, 4]);
    assert!(matches!(punc4, Closure::Family(ref c) if c.length() == 4 && c.dimension() == 3));
    let (short_zero, smap) = base.shorten(&[0, 1, 2]);
    assert_eq!(smap.new_to_old(), &[3, 4]);
    assert!(matches!(short_zero, Closure::Zero(z) if z.length() == 2));
    let (short1, _) = base.shorten(&[1]);
    assert!(matches!(short1, Closure::Family(ref c) if c.length() == 4 && c.dimension() == 2));
    let (perm, perm_map) = base.permute(&[2, 4, 0, 3, 1]);
    assert_eq!(perm_map.new_to_old(), &[2, 4, 0, 3, 1]);
    assert_eq!(perm.infinity(), Some(0));

    // Goldilocks prime field check!
    let g_pts = vec![
        ProjectivePoint::Finite(e::<Goldilocks>(1)),
        ProjectivePoint::Finite(e::<Goldilocks>(2)),
        ProjectivePoint::Finite(e::<Goldilocks>(3)),
        ProjectivePoint::Infinity,
    ];
    let g_code = RationalCode::ordinary(g_pts, 2).expect("goldilocks");
    let g_sys = g_code.systematic(&[3, 1]).expect("sys");
    let mut g_ws = g_sys.encoder_workspace().expect("ws");
    let mut g_cw = vec![Elem::<Goldilocks>::ZERO; 4];
    let msg = [e::<Goldilocks>(12345), e::<Goldilocks>(67890)];
    g_sys.encode_into(&msg, &mut g_cw, &mut g_ws).expect("enc");
    assert_eq!(g_cw[3], msg[0]);
    assert_eq!(g_cw[1], msg[1]);
    let mut ext_msg = [Elem::<Goldilocks>::ZERO; 2];
    g_sys.extract_into(&g_cw, &mut ext_msg);
    assert_eq!(ext_msg, msg);
    g_sys
        .verify_and_extract_into(&g_cw, &mut ext_msg, &mut g_ws)
        .expect("ver");
    assert_eq!(ext_msg, msg);

    // Unique decoding & erasure decoding + transactional failure on ordinary [15, 9] GF(256).
    let mut dec_ws = cyc.decode_workspace().expect("dws");
    let enc = cyc.basis_encoder();
    let mut ews = enc.encoder_workspace().expect("ews");
    let msg9: Vec<Elem<Gf256>> = (1..=9u128).map(e).collect();
    let mut cw15 = vec![Elem::<Gf256>::ZERO; 15];
    enc.encode_into(&msg9, &mut cw15, &mut ews).expect("enc");
    let mut rx15 = cw15.clone();
    rx15[1] += e(11);
    rx15[7] += e(29);
    rx15[14] += e(99);
    let mut out15 = vec![Elem::<Gf256>::ZERO; 15];
    let rep = cyc
        .decode_into(&rx15, &[], &mut out15, &mut dec_ws)
        .expect("t=3");
    assert_eq!(rep.unflagged_errors(), 3);
    assert_eq!(out15, cw15);

    // Transactional failure at t = 4 (> 3): out15 keeps sentinel!
    rx15[3] += e(55);
    let sent15 = vec![e::<Gf256>(0xAA); 15];
    out15.clone_from(&sent15);
    assert_eq!(
        cyc.decode_into(&rx15, &[], &mut out15, &mut dec_ws),
        Err(Error::DecodingFailed)
    );
    assert_eq!(out15, sent15);

    // ErasureDecoder unprepared path + RecoveryPlan
    let mut er_ws = cyc.erasure_workspace().expect("er_ws");
    let er_rep = cyc
        .recover_into(&rx15, &[1, 3, 7, 14], &mut out15, &mut er_ws)
        .expect("er");
    assert_eq!(er_rep.filled(), 4);
    assert_eq!(out15, cw15);

    let rp = cyc.recovery_plan(&[1, 3, 7, 14], true).expect("rp");
    assert!(rp.check_surplus());
    assert_eq!(rp.information_set().len(), 9);
    let mut rp_ws = rp.workspace().expect("rp_ws");
    rp.recover_into(&rx15, &mut out15, &mut rp_ws)
        .expect("rp rec");
    assert_eq!(out15, cw15);

    // Error paths: empty, duplicate, zero multiplier.
    assert_eq!(
        RationalCode::<F7>::ordinary(vec![], 0).unwrap_err(),
        Error::EmptySupport
    );
    assert!(matches!(
        RationalCode::<F7>::ordinary(
            vec![ProjectivePoint::Finite(e(1)), ProjectivePoint::Finite(e(1))],
            1
        ),
        Err(Error::DuplicatePlace {
            first: 0,
            second: 1
        })
    ));
    assert!(matches!(
        RationalCode::<F7>::new(
            vec![ProjectivePoint::Finite(e(1))],
            vec![Elem::<F7>::ZERO],
            1
        ),
        Err(Error::ZeroMultiplier { index: 0 })
    ));
}

#[cfg(feature = "matrix")]
#[test]
fn rational_to_dense_and_coordinate_operations_match_dense_code() {
    use linear_code::code::Syndrome;

    let pts = vec![
        ProjectivePoint::Finite(e::<F7>(0)),
        ProjectivePoint::Finite(e::<F7>(3)),
        ProjectivePoint::Infinity,
        ProjectivePoint::Finite(e::<F7>(5)),
        ProjectivePoint::Finite(e::<F7>(2)),
    ];
    let scales = vec![e::<F7>(2), e::<F7>(4), e::<F7>(5), e::<F7>(1), e::<F7>(6)];
    let code = RationalCode::new(pts, scales, 3).expect("code");
    let dense = code.to_dense().expect("dense");
    assert_eq!(dense.length(), 5);
    assert_eq!(dense.dimension(), 3);

    let mut d_ws = dense.syndrome_workspace().expect("sws");
    let enc = code.basis_encoder();
    let mut ews = enc.encoder_workspace().expect("ews");
    let mut cw = vec![Elem::<F7>::ZERO; 5];
    let mut syn = vec![Elem::<F7>::ZERO; dense.check_count()];
    enc.encode_into(&[e(2), e(5), e(3)], &mut cw, &mut ews)
        .expect("enc");
    dense.syndrome_into(&cw, &mut syn, &mut d_ws).expect("syn");
    assert!(syn.iter().all(|s| s.is_zero()));

    // k == 0 to_dense works too!
    let code0 = RationalCode::<F7>::indexed(5, 0, true).expect("c0");
    let dense0 = code0.to_dense().expect("d0");
    assert_eq!(dense0.dimension(), 0);
}

#[test]
fn rational_gs_affine_mobius_and_full_projective_match_brute_force_oracle() {
    let lim = Limits::default();

    // 1. Affine with arbitrary multipliers over GF(8) (`n = 7, k = 3`, unique t=2, list t=3? Check Johnson: 7 - sqrt(7*2) = 7 - 3.74 = 3!).
    let pts_aff: Vec<_> = (1..=7u128)
        .map(|i| ProjectivePoint::Finite(e::<Gf8>(i)))
        .collect();
    let scales_aff: Vec<_> = (1..=7u128).map(e::<Gf8>).collect();
    let code_aff = RationalCode::new(pts_aff, scales_aff, 3).expect("aff");
    let dec_aff = GsDecoder::for_rational_binary(code_aff.clone(), 3, lim)
        .expect("gs aff")
        .with_selection(Selection::WithinRadius)
        .with_order(CandidateOrder::BestFirst);
    let mut ws = dec_aff.workspace().expect("ws");
    let mut out = dec_aff.candidate_list().expect("out");
    let msg = [e::<Gf8>(3), e::<Gf8>(5), e::<Gf8>(7)];
    let cw = eval_rational_oracle(&code_aff, &msg);
    let mut rx = cw.clone();
    rx[0] += e(1);
    rx[2] += e(4);
    rx[5] += e(6);
    let rep = dec_aff
        .decode_into(&rx, &mut ws, &mut out)
        .expect("dec aff");
    let oracle = brute_force_ball(&code_aff, &rx, &[], 3);
    assert_eq!(rep.candidates(), oracle.len());
    assert!(
        out.iter()
            .any(|c| c.coordinates() == msg && c.codeword() == cw)
    );
    let mut got_cws: Vec<Vec<Elem<Gf8>>> = out.iter().map(|c| c.codeword().to_vec()).collect();
    got_cws.sort();
    let exp_cws: Vec<Vec<Elem<Gf8>>> = oracle.iter().map(|(_, c, _)| c.clone()).collect();
    assert_eq!(got_cws, exp_cws);

    // 2. Projective n <= q (Möbius chart!) over odd-characteristic F7 (`n = 7, k = 3`, infinity in middle, spare beta exists!).
    let pts_mob = vec![
        ProjectivePoint::Finite(e::<F7>(0)),
        ProjectivePoint::Finite(e::<F7>(1)),
        ProjectivePoint::Infinity,
        ProjectivePoint::Finite(e::<F7>(3)),
        ProjectivePoint::Finite(e::<F7>(4)),
        ProjectivePoint::Finite(e::<F7>(5)),
        ProjectivePoint::Finite(e::<F7>(6)),
    ]; // spare beta = 2
    let scales_mob: Vec<Elem<F7>> = vec![e(2), e(5), e(3), e(6), e(1), e(4), e(2)];
    let code_mob = RationalCode::new(pts_mob, scales_mob, 3).expect("mob");
    let dec_mob = GsDecoder::for_rational(code_mob.clone(), 3, lim).expect("gs mob");
    let mut ws_m = dec_mob.workspace().expect("ws_m");
    let mut out_m = dec_mob.candidate_list().expect("out_m");
    let msg_m = [e::<F7>(4), e::<F7>(2), e::<F7>(6)];
    let cw_m = eval_rational_oracle(&code_mob, &msg_m);
    let mut rx_m = cw_m.clone();
    rx_m[0] += e(3);
    rx_m[2] += e(5); // corrupt infinity too!
    rx_m[5] += e(1);
    let _rep_m = dec_mob
        .decode_into(&rx_m, &mut ws_m, &mut out_m)
        .expect("dec mob");
    let oracle_m = brute_force_ball(&code_mob, &rx_m, &[], 3);
    let mut got_m: Vec<Vec<Elem<F7>>> = out_m.iter().map(|c| c.codeword().to_vec()).collect();
    got_m.sort();
    let exp_m: Vec<Vec<Elem<F7>>> = oracle_m.iter().map(|(_, c, _)| c.clone()).collect();
    assert_eq!(
        got_m, exp_m,
        "Möbius projective GS must match brute-force oracle"
    );

    // 3. Full-projective n == |F| + 1 exact two-branch oracle across F5 (n=6) and GF(4) (n=5)!
    // Test k = 1, 2, 3, n, tau = 0, tau beyond unique, corrupted infinity, erased infinity, finite erasures!
    let pts_f5: Vec<ProjectivePoint<F5>> = vec![
        ProjectivePoint::Finite(e(0)),
        ProjectivePoint::Finite(e(1)),
        ProjectivePoint::Infinity,
        ProjectivePoint::Finite(e(2)),
        ProjectivePoint::Finite(e(3)),
        ProjectivePoint::Finite(e(4)),
    ];
    let scales_f5: Vec<Elem<F5>> = vec![e(2), e(3), e(4), e(1), e(2), e(3)];

    // k = 1 (weighted repetition, radius = 3!)
    let fp1 = RationalCode::new(pts_f5.clone(), scales_f5.clone(), 1).expect("fp1");
    let dec1 = GsDecoder::for_rational(fp1.clone(), 3, lim).expect("dec1");
    let mut ws1 = dec1.workspace().expect("ws1");
    let mut out1 = dec1.candidate_list().expect("out1");
    let cw1 = eval_rational_oracle(&fp1, &[e(4)]);
    let mut rx1 = cw1.clone();
    rx1[0] = e(1);
    rx1[2] = e(2);
    rx1[4] = e(3);
    dec1.decode_into(&rx1, &mut ws1, &mut out1)
        .expect("fp1 dec");
    let oracle1 = brute_force_ball(&fp1, &rx1, &[], 3);
    let mut got1: Vec<Vec<Elem<F5>>> = out1.iter().map(|c| c.codeword().to_vec()).collect();
    got1.sort();
    assert_eq!(
        got1,
        oracle1
            .iter()
            .map(|(_, c, _)| c.clone())
            .collect::<Vec<_>>()
    );

    // k = 2 (n = 6, Johnson radius = 6 - floor(sqrt(6)) - 1 = 3!)
    let fp2 = RationalCode::new(pts_f5.clone(), scales_f5.clone(), 2).expect("fp2");
    for tau in [0usize, 1, 2, 3] {
        let dec2 = GsDecoder::for_rational(fp2.clone(), tau, lim).expect("dec2");
        let mut ws2 = dec2.workspace().expect("ws2");
        let mut out2 = dec2.candidate_list().expect("out2");
        // Test both clean infinity and corrupted infinity!
        for corrupt_inf in [false, true] {
            let cw2 = eval_rational_oracle(&fp2, &[e(3), e(4)]);
            let mut rx2 = cw2.clone();
            let mut errs = 0usize;
            if corrupt_inf && tau > 0 {
                rx2[2] += e(2); // infinity index is 2
                errs += 1;
            }
            for &pos in &[0usize, 3, 5] {
                if errs < tau {
                    rx2[pos] += e(1);
                    errs += 1;
                }
            }
            dec2.decode_into(&rx2, &mut ws2, &mut out2)
                .expect("fp2 dec");
            let oracle2 = brute_force_ball(&fp2, &rx2, &[], tau);
            let mut got2: Vec<Vec<Elem<F5>>> = out2.iter().map(|c| c.codeword().to_vec()).collect();
            got2.sort();
            let exp2: Vec<Vec<Elem<F5>>> = oracle2.iter().map(|(_, c, _)| c.clone()).collect();
            assert_eq!(
                got2, exp2,
                "full-projective F5 [6,2] tau={tau} corrupt_inf={corrupt_inf} mismatch"
            );
        }
    }

    // Erased infinity & finite erasures on full-projective F5 [6, 2] at radius = 2!
    let dec2_r2 = GsDecoder::for_rational(fp2.clone(), 2, lim).expect("dec2_r2");
    let mut ws2 = dec2_r2.workspace().expect("ws2");
    let mut out2 = dec2_r2.candidate_list().expect("out2");
    let cw2 = eval_rational_oracle(&fp2, &[e(2), e(1)]);
    let mut rx_er = cw2.clone();
    rx_er[2] += e(3); // erased infinity
    rx_er[0] += e(4); // 1 finite error
    dec2_r2
        .decode_erasures_into(&rx_er, &[2], &mut ws2, &mut out2)
        .expect("erased inf");
    let oracle_ei = brute_force_ball(&fp2, &rx_er, &[2], 1);
    let mut got_ei: Vec<Vec<Elem<F5>>> = out2.iter().map(|c| c.codeword().to_vec()).collect();
    got_ei.sort();
    assert_eq!(
        got_ei,
        oracle_ei
            .iter()
            .map(|(_, c, _)| c.clone())
            .collect::<Vec<_>>()
    );

    // Finite erasure with corrupted infinity: active radius shrinks to 1!
    let mut rx_fe = cw2.clone();
    rx_fe[0] += e(2); // erased finite
    rx_fe[2] += e(1); // 1 error at infinity
    dec2_r2
        .decode_erasures_into(&rx_fe, &[0], &mut ws2, &mut out2)
        .expect("finite erasure");
    assert!(out2.iter().any(|c| c.codeword() == cw2));

    // k = n full-projective at radius 0 (and radius 1 must reject!)
    let fp_full = RationalCode::new(pts_f5.clone(), scales_f5.clone(), 6).expect("fp_full");
    assert_eq!(
        GsDecoder::for_rational(fp_full.clone(), 1, lim).unwrap_err(),
        Error::NoFeasibleParameters
    );
    let dec_full = GsDecoder::for_rational(fp_full.clone(), 0, lim).expect("dec_full");
    let mut ws_f = dec_full.workspace().expect("ws_f");
    let mut out_f = dec_full.candidate_list().expect("out_f");
    let cw_f = eval_rational_oracle(&fp_full, &[e(1), e(2), e(3), e(4), e(0), e(2)]);
    dec_full
        .decode_into(&cw_f, &mut ws_f, &mut out_f)
        .expect("full dec");
    assert_eq!(out_f.len(), 1);
    assert_eq!(out_f.get(0).unwrap().codeword(), cw_f.as_slice());

    // Binary full-projective GF(4) [5, 2] at radius 2 with AllRoots vs WithinRadius & batch!
    let fp_gf4 = RationalCode::<Gf4>::extended(5, 2).expect("gf4 fp");
    let dec_gf4 = GsDecoder::for_rational_binary(fp_gf4.clone(), 2, lim)
        .expect("gf4 gs")
        .with_selection(Selection::AllRoots)
        .with_order(CandidateOrder::Canonical);
    let mut ws4 = dec_gf4.workspace().expect("ws4");
    let mut out4 = dec_gf4.candidate_list().expect("out4");
    let cw4 = eval_rational_oracle(&fp_gf4, &[e(2), e(3)]);
    let mut rx4 = cw4.clone();
    rx4[4] += e(1); // infinity error
    rx4[1] += e(2);
    dec_gf4
        .decode_into(&rx4, &mut ws4, &mut out4)
        .expect("gf4 dec");
    assert!(out4.iter().any(|c| c.codeword() == cw4));

    // Batch sequential (and parallel under `parallel`)
    let mut outs4 = [
        dec_gf4.candidate_list().expect("o0"),
        dec_gf4.candidate_list().expect("o1"),
    ];
    let inputs: [&[Elem<Gf4>]; 2] = [&rx4, &cw4];
    let reps = dec_gf4.decode_batch_into(&inputs, &mut ws4, &mut outs4);
    assert!(reps[0].is_ok() && reps[1].is_ok());
    assert!(outs4[0].iter().any(|c| c.codeword() == cw4));
    assert!(outs4[1].iter().any(|c| c.codeword() == cw4));

    #[cfg(feature = "parallel")]
    {
        let mut wss4 = vec![
            dec_gf4.workspace().expect("w0"),
            dec_gf4.workspace().expect("w1"),
        ];
        let preps = dec_gf4.decode_batch_par_into(&inputs, &mut wss4, &mut outs4);
        assert!(preps[0].is_ok() && preps[1].is_ok());
    }

    // Tight multiplicity limit rejects branch cleanly with ResourceLimit / NoFeasibleParameters!
    let tight = Limits::default().with_max_multiplicity(1);
    assert!(matches!(
        GsDecoder::for_rational(fp2, 3, tight),
        Err(Error::NoFeasibleParameters | Error::ResourceLimit { .. })
    ));
}

#[test]
fn rational_kv_dense_sparse_mobius_and_full_projective() {
    let lim = Limits::default();
    let cfg = KvConfig::new(KvBudget::Cost(32), KvAssignment::ProportionalFill)
        .with_uniform_rows(UniformRowPolicy::Erase);

    // 1. Projective n <= q (Möbius chart) with non-unit multipliers over F5 (n=5, k=2, spare beta=4).
    let pts = vec![
        ProjectivePoint::Finite(e::<F5>(0)),
        ProjectivePoint::Finite(e::<F5>(1)),
        ProjectivePoint::Infinity,
        ProjectivePoint::Finite(e::<F5>(2)),
        ProjectivePoint::Finite(e::<F5>(3)),
    ];
    let scales = vec![e::<F5>(2), e::<F5>(4), e::<F5>(3), e::<F5>(1), e::<F5>(2)];
    let code = RationalCode::new(pts, scales, 2).expect("code");
    let kv = KvDecoder::for_rational(code.clone(), cfg, lim).expect("kv");
    let mut ws = kv.workspace().expect("ws");
    let mut out_dense = kv.candidate_list().expect("od");
    let mut out_sparse = kv.candidate_list().expect("os");

    let msg = [e::<F5>(3), e::<F5>(2)];
    let cw = eval_rational_oracle(&code, &msg);

    // Construct sharp soft log-likelihoods with 1 hard error (2nd-best is true symbol!)
    let mut raw_ll = vec![-6.0f32; 5 * 5];
    for (i, &sym) in cw.iter().enumerate() {
        let idx = sym.to_index() as usize;
        if i == 2 {
            // Ambiguous infinity coordinate: wrong symbol slightly preferred, true close second!
            let wrong = (idx + 1) % 5;
            raw_ll[i * 5 + wrong] = -0.5;
            raw_ll[i * 5 + idx] = -0.7;
        } else {
            raw_ll[i * 5 + idx] = -0.05;
        }
    }
    let slab = QarySlab::<F5>::from_log_likelihoods(&raw_ll).expect("slab");
    kv.decode_into(slab.as_view(), &mut ws, &mut out_dense)
        .expect("kv dense");
    assert_eq!(out_dense.get(0).expect("best").codeword(), cw.as_slice());

    // SparseView equivalent (top-2 symbols per row)
    let mut offsets = vec![0usize];
    let mut entries = Vec::new();
    let mut omitted = Vec::new();
    for i in 0..5 {
        let row = slab.as_view().row(i).expect("row");
        let mut pairs: Vec<(usize, f32)> = row.as_slice().iter().copied().enumerate().collect();
        pairs.sort_by(|a, b| b.1.total_cmp(&a.1));
        for &(s_idx, ll) in pairs.iter().take(2) {
            entries.push(SparseSymbol {
                symbol: e::<F5>(s_idx as u128),
                log_likelihood: ll,
            });
        }
        offsets.push(entries.len());
        omitted.push(Omitted::Background(-6.0));
    }
    let sview = SparseView::new(&offsets, &entries, &omitted).expect("sview");
    kv.decode_sparse_into(sview, &mut ws, &mut out_sparse)
        .expect("kv sparse");
    assert_eq!(out_sparse.get(0).expect("best").codeword(), cw.as_slice());

    // 2. Full-projective n == |F| + 1 KV:
    //    - Under `curve`: succeeds via the support-disjoint divisor `h(x) = (1 + z)/(1 + x^d z)`
    //      on both char-2 GF(4) (n=5, k=1,2,3) and odd-char F5 (n=6, k=2,3)!
    //    - Without `curve`: returns `Err(Error::UnsupportedGeometry { .. })`!
    #[cfg(not(feature = "curve"))]
    {
        let fp_gf4 = RationalCode::<Gf4>::extended(5, 2).expect("fp gf4");
        let fp_res = KvDecoder::for_rational_binary(fp_gf4, cfg, lim);
        assert!(matches!(fp_res, Err(Error::UnsupportedGeometry { .. })));
    }

    #[cfg(feature = "curve")]
    {
        for k in [1usize, 2, 3] {
            let fp_c = RationalCode::<Gf4>::extended(5, k).expect("fp gf4 k");
            let dec = KvDecoder::for_rational_binary(fp_c.clone(), cfg, lim).expect("fp kv gf4");
            let mut fws = dec.workspace().expect("fws");
            let mut fout = dec.candidate_list().expect("fout");
            let msg_k: Vec<Elem<Gf4>> = (0..k).map(|i| e(((i + 1) % 3 + 1) as u128)).collect();
            let cw_k = eval_rational_oracle(&fp_c, &msg_k);
            let mut raw = vec![-5.0f32; 5 * 4];
            for (i, &sym) in cw_k.iter().enumerate() {
                raw[i * 4 + (sym.to_index() as usize)] = -0.05;
            }
            let sl = QarySlab::<Gf4>::from_log_likelihoods(&raw).expect("sl");
            dec.decode_into(sl.as_view(), &mut fws, &mut fout)
                .expect("fp kv dec");
            assert_eq!(
                fout.get(0).expect("top").codeword(),
                cw_k.as_slice(),
                "full-projective KV GF(4) k={k} must recover exact codeword"
            );
            assert_eq!(fout.get(0).unwrap().coordinates(), msg_k.as_slice());
        }

        // Odd-characteristic full-projective F5 [6, 2] with non-unit multipliers!
        let pts_f5: Vec<ProjectivePoint<F5>> = vec![
            ProjectivePoint::Finite(e(0)),
            ProjectivePoint::Finite(e(1)),
            ProjectivePoint::Infinity,
            ProjectivePoint::Finite(e(2)),
            ProjectivePoint::Finite(e(3)),
            ProjectivePoint::Finite(e(4)),
        ];
        let scales_f5: Vec<Elem<F5>> = vec![e(2), e(3), e(4), e(1), e(2), e(3)];
        let fp_f5 = RationalCode::new(pts_f5, scales_f5, 2).expect("fp f5");
        let dec_f5 = KvDecoder::for_rational(fp_f5.clone(), cfg, lim).expect("fp kv f5");
        let mut fws5 = dec_f5.workspace().expect("fws5");
        let mut fout5 = dec_f5.candidate_list().expect("fout5");
        let msg5 = [e::<F5>(4), e::<F5>(2)];
        let cw5 = eval_rational_oracle(&fp_f5, &msg5);
        let mut raw5 = vec![-6.0f32; 6 * 5];
        for (i, &sym) in cw5.iter().enumerate() {
            raw5[i * 5 + (sym.to_index() as usize)] = -0.05;
        }
        // Corrupt infinity slightly to test soft decision at infinity too!
        let inf_true = cw5[2].to_index() as usize;
        raw5[2 * 5 + ((inf_true + 1) % 5)] = -0.4;
        raw5[2 * 5 + inf_true] = -0.6;
        let sl5 = QarySlab::<F5>::from_log_likelihoods(&raw5).expect("sl5");
        dec_f5
            .decode_into(sl5.as_view(), &mut fws5, &mut fout5)
            .expect("f5 dec");
        assert_eq!(fout5.get(0).expect("top").codeword(), cw5.as_slice());
        assert_eq!(fout5.get(0).unwrap().coordinates(), msg5.as_slice());

        // Sparse path on full-projective F5 too!
        let mut offs = vec![0usize];
        let mut ents = Vec::new();
        let mut om = Vec::new();
        for i in 0..6 {
            let r = sl5.as_view().row(i).unwrap();
            let mut p: Vec<(usize, f32)> = r.as_slice().iter().copied().enumerate().collect();
            p.sort_by(|a, b| b.1.total_cmp(&a.1));
            for &(si, ll) in p.iter().take(2) {
                ents.push(SparseSymbol {
                    symbol: e::<F5>(si as u128),
                    log_likelihood: ll,
                });
            }
            offs.push(ents.len());
            om.push(Omitted::Background(-6.0));
        }
        let sv5 = SparseView::new(&offs, &ents, &om).expect("sv5");
        let mut sout5 = dec_f5.candidate_list().expect("sout5");
        dec_f5
            .decode_sparse_into(sv5, &mut fws5, &mut sout5)
            .expect("f5 sparse");
        assert_eq!(sout5.get(0).expect("top").codeword(), cw5.as_slice());
    }
}

#[cfg(feature = "curve")]
#[test]
fn rational_bridge_round_trips_all_regimes_and_rejects_positive_genus() {
    use ag_codes::construction::hermitian_evaluation;

    let lim = Limits::default();
    let pts_f5: Vec<ProjectivePoint<F5>> = vec![
        ProjectivePoint::Finite(e(0)),
        ProjectivePoint::Finite(e(1)),
        ProjectivePoint::Infinity,
        ProjectivePoint::Finite(e(2)),
        ProjectivePoint::Finite(e(3)),
        ProjectivePoint::Finite(e(4)),
    ];
    let scales_f5: Vec<Elem<F5>> = vec![e(2), e(3), e(4), e(1), e(2), e(3)];

    // Test affine, projective n <= q, full-projective n == q + 1, and k = 0, 1, 3, n!
    let cases = vec![
        RationalCode::<F5>::new(pts_f5[..4].to_vec(), scales_f5[..4].to_vec(), 2).unwrap(),
        RationalCode::<F5>::new(pts_f5[..5].to_vec(), scales_f5[..5].to_vec(), 3).unwrap(),
        RationalCode::<F5>::new(pts_f5.clone(), scales_f5.clone(), 0).unwrap(),
        RationalCode::<F5>::new(pts_f5.clone(), scales_f5.clone(), 1).unwrap(),
        RationalCode::<F5>::new(pts_f5.clone(), scales_f5.clone(), 3).unwrap(),
        RationalCode::<F5>::new(pts_f5.clone(), scales_f5.clone(), 6).unwrap(),
    ];
    for rat in cases {
        let k = rat.dimension();
        let n = rat.length();
        let bridge = rat.to_evaluation_code(lim).expect("to_eval");
        assert_eq!(bridge.rational_code().dimension(), k);
        assert_eq!(bridge.evaluation_code().dimension(), k);
        assert_eq!(bridge.multipliers().len(), n);

        // Verify basis conversions round-trip AND produce scaled-identical codewords!
        let r_enc = bridge.rational_code().basis_encoder();
        let mut r_ws = r_enc.encoder_workspace().unwrap();
        let e_enc = bridge.evaluation_code().basis_encoder().unwrap();
        let mut e_ws = e_enc.encoder_workspace().unwrap();

        let msg_r: Vec<Elem<F5>> = (0..k).map(|i| e(((i * 2 + 1) % 5) as u128)).collect();
        let mut msg_e = vec![Elem::<F5>::ZERO; k];
        let mut msg_r_back = vec![Elem::<F5>::ZERO; k];
        bridge.map_rational_message_into(&msg_r, &mut msg_e);
        bridge.map_eval_message_into(&msg_e, &mut msg_r_back);
        assert_eq!(msg_r_back, msg_r);

        let mut cw_r = vec![Elem::<F5>::ZERO; n];
        let mut cw_e = vec![Elem::<F5>::ZERO; n];
        r_enc.encode_into(&msg_r, &mut cw_r, &mut r_ws).unwrap();
        e_enc.encode_into(&msg_e, &mut cw_e, &mut e_ws).unwrap();
        for i in 0..n {
            assert_eq!(cw_r[i], cw_e[i] * bridge.multipliers()[i]);
        }

        // Reverse direction: EvaluationCode -> RationalBridge (works for injective eval)
        let back = bridge
            .evaluation_code()
            .to_rational_code(lim)
            .expect("to_rat");
        assert_eq!(back.rational_code().dimension(), k);
    }

    // Positive-genus Hermitian must fail with UnsupportedGeometry!
    let herm = hermitian_evaluation::<Gf4>(3, lim).expect("herm");
    assert!(matches!(
        herm.to_rational_code(lim),
        Err(Error::UnsupportedGeometry { .. })
    ));
}

#[test]
#[should_panic(expected = "RationalCode::new")]
fn e3_panics_on_mismatched_multiplier_len() {
    let _ = RationalCode::<F7>::new(vec![ProjectivePoint::Finite(e(0))], vec![], 0);
}

#[test]
#[should_panic(expected = "BasisEncoder::encode_into")]
fn e3_panics_on_wrong_message_len() {
    let c = RationalCode::<F7>::indexed(5, 2, false).unwrap();
    let enc = c.basis_encoder();
    let mut ws = enc.encoder_workspace().unwrap();
    let mut out = vec![Elem::<F7>::ZERO; 5];
    let _ = enc.encode_into(&[e(1)], &mut out, &mut ws);
}
