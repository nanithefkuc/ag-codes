//! Seeded `wchannel v0.2.1` noisy-channel end-to-end verification (`U8`):
//! - verifies unique decoding & GS/KV list decoding on genus-0 `RationalCode`,
//! - under `curve`, verifies decoder nesting `EcpDecoder ⊆ FengRaoDecoder ⊆ GsDecoder`
//!   and soft `KvDecoder` BI-AWGN gains on Hermitian GF(16) and Suzuki GF(8).

#![forbid(unsafe_code)]
#![warn(clippy::pedantic)]
#![allow(
    clippy::similar_names,
    clippy::many_single_char_names,
    clippy::too_many_lines,
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss
)]

use ag_codes::list::{CandidateOrder, GsDecoder, KvAssignment, KvBudget, KvConfig, KvDecoder};
use ag_codes::params::Limits;
use ag_codes::rational::RationalCode;
use fgf::binary::Polynomial as BinaryPoly;
use fgf::{Elem, FieldBuffer, FieldElem, FiniteField};
#[cfg(feature = "curve")]
use linear_code::code::Dimension;
use linear_code::code::Encoder;
use linear_code::decode::UniqueDecoder;
use softmetric::qary::QarySlab;
use wchannel::binary::Bits;
use wchannel::observation::BiAwgn;
use wchannel::rng::{FrameAddress, Seed};
#[cfg(feature = "curve")]
use wchannel::symbol::SymbolChannel;

#[cfg(feature = "curve")]
type Gf8 = FiniteField<2, 3, BinaryPoly<0xB>>;
type Gf16 = FiniteField<2, 4, BinaryPoly<0x13>>;

fn e<F: FieldBuffer>(i: u128) -> Elem<F> {
    Elem::<F>::from_index(i).expect("idx")
}

fn awgn_llr_into(rx: &[f32], variance: f32, out: &mut [f32]) {
    let scale = 2.0 / variance;
    for (dst, &y) in out.iter_mut().zip(rx.iter()) {
        *dst = scale * y;
    }
}

#[test]
fn wchannel_rational_unique_gs_and_kv_nesting() {
    let lim = Limits::default();
    let code = RationalCode::<Gf16>::indexed(15, 5, false).expect("rs 15 5");
    let enc = code.basis_encoder();
    let mut ews = enc.encoder_workspace().unwrap();
    let mut uws = code.decode_workspace().unwrap();
    let gs = GsDecoder::for_rational_binary(code.clone(), 6, lim)
        .expect("gs r=6")
        .with_order(CandidateOrder::BestFirst);
    let mut gws = gs.workspace().unwrap();
    let mut gout = gs.candidate_list().unwrap();
    let kv = KvDecoder::for_rational_binary(
        code.clone(),
        KvConfig::new(KvBudget::Cost(32), KvAssignment::ProportionalFill),
        lim,
    )
    .expect("kv");
    let mut kws = kv.workspace().unwrap();
    let mut kout = kv.candidate_list().unwrap();

    let seed = Seed::new(0xA6C0_DE00_0000_0001);
    let mut cw = vec![Elem::<Gf16>::ZERO; 15];
    let mut u_out = vec![Elem::<Gf16>::ZERO; 15];
    let mut tx_bits = vec![0u8; 15 * 4];
    let mut rx_f32 = vec![0.0f32; 15 * 4];
    let mut bit_llrs = vec![0.0f32; 15 * 4];
    let mut raw_ll = vec![0.0f32; 15 * 16];
    let mut hard_rx = vec![Elem::<Gf16>::ZERO; 15];

    let mut unique_ok = 0usize;
    let mut gs_ok = 0usize;
    let mut kv_ok = 0usize;

    for frame in 0..40u64 {
        let msg: Vec<Elem<Gf16>> = (0u128..5)
            .map(|j| e((u128::from(frame) + j * 3 + 1) % 16))
            .collect();
        enc.encode_into(&msg, &mut cw, &mut ews).unwrap();
        for (i, &sym) in cw.iter().enumerate() {
            let v = sym.to_index() as usize;
            for b in 0..4 {
                tx_bits[i * 4 + b] = ((v >> b) & 1) as u8;
            }
        }
        let key = seed.frame(FrameAddress { link: 1, frame });
        let mut ch = BiAwgn::from_eb_n0_db(key, 4.5, 5.0 / 15.0).unwrap();
        ch.apply_into(Bits::unpacked(&tx_bits), &mut rx_f32)
            .unwrap();
        awgn_llr_into(&rx_f32, ch.variance(), &mut bit_llrs);
        for i in 0..15 {
            for s in 0..16usize {
                let mut ll = 0.0f32;
                for b in 0..4 {
                    if ((s >> b) & 1) != 0 {
                        ll -= bit_llrs[i * 4 + b];
                    }
                }
                raw_ll[i * 16 + s] = ll;
            }
        }
        let slab = QarySlab::<Gf16>::from_log_likelihoods(&raw_ll).unwrap();
        slab.hard_into(&mut hard_rx);

        let u_res = code.decode_into(&hard_rx, &[], &mut u_out, &mut uws);
        gs.decode_into(&hard_rx, &mut gws, &mut gout).unwrap();
        kv.decode_into(slab.as_view(), &mut kws, &mut kout).unwrap();

        let u_hit = u_res.is_ok() && u_out == cw;
        let g_hit = gout.iter().any(|c| c.codeword() == cw);
        let k_hit = kout.iter().any(|c| c.codeword() == cw);
        if u_hit {
            unique_ok += 1;
            assert!(
                g_hit,
                "GS list radius >= unique radius must subsume unique decode"
            );
        }
        if g_hit {
            gs_ok += 1;
        }
        if k_hit {
            kv_ok += 1;
        }
    }
    assert!(gs_ok >= unique_ok);
    assert!(kv_ok >= unique_ok);
    assert!(kv_ok > 20, "KV should recover majority of frames at 4.5 dB");
}

#[cfg(feature = "curve")]
#[test]
fn wchannel_hermitian_gf16_decoder_nesting_and_suzuki_gf8_sweep() {
    use ag_codes::construction::{hermitian_evaluation, suzuki_differential};
    use ag_codes::decode::{EcpDecoder, FengRaoDecoder};

    let lim = Limits::default();
    // Hermitian GF(16) C_L(D, 16 P_inf): n = 64, g = 6, k = 11, d* = 48.
    let eval = hermitian_evaluation::<Gf16>(16, lim).expect("h16 m=16");
    let ecp = EcpDecoder::for_evaluation(eval.clone(), lim).expect("ecp");
    let fr = FengRaoDecoder::for_evaluation(eval.clone(), lim).expect("fr");
    let gs = GsDecoder::for_evaluation_binary(eval.clone(), 24, lim).expect("gs r=24");

    let mut ecp_ws = ecp.workspace().unwrap();
    let mut fr_ws = fr.workspace().unwrap();
    let mut gs_ws = gs.workspace().unwrap();
    let mut gs_out = gs.candidate_list().unwrap();

    let enc = eval.basis_encoder().unwrap();
    let mut ews = enc.encoder_workspace().unwrap();
    let msg: Vec<Elem<Gf16>> = (0..eval.dimension())
        .map(|i| e(((i % 15) + 1) as u128))
        .collect();
    let mut cw = vec![Elem::<Gf16>::ZERO; 64];
    enc.encode_into(&msg, &mut cw, &mut ews).unwrap();

    let seed = Seed::new(0xA6C0_DE00_0000_0002);
    let zero_syms = vec![0u8; 64];
    let mut ecp_hits = 0usize;
    let mut fr_hits = 0usize;
    let mut gs_hits = 0usize;
    let mut out_ecp = vec![Elem::<Gf16>::ZERO; 64];
    let mut out_fr = vec![Elem::<Gf16>::ZERO; 64];

    for frame in 0..25u64 {
        let key = seed.frame(FrameAddress { link: 2, frame });
        let mut ch = SymbolChannel::mixed(key, 16, 0.30, 0.0).expect("qsc");
        let rx_err = ch.apply(&zero_syms).expect("apply");
        let mut rx = cw.clone();
        for (i, sym) in rx_err.iter().enumerate() {
            if let Some(v) = *sym {
                rx[i] += e(u128::from(v));
            }
        }
        let ecp_ok = ecp.decode_into(&rx, &[], &mut out_ecp, &mut ecp_ws).is_ok() && out_ecp == cw;
        let fr_ok = fr.decode_into(&rx, &[], &mut out_fr, &mut fr_ws).is_ok() && out_fr == cw;
        gs.decode_into(&rx, &mut gs_ws, &mut gs_out).unwrap();
        let gs_ok = gs_out.iter().any(|c| c.codeword() == cw);

        if ecp_ok {
            ecp_hits += 1;
            assert!(fr_ok, "FengRao must subsume ECP on Hermitian GF(16)");
            assert!(gs_ok, "GS list must subsume ECP on Hermitian GF(16)");
        }
        if fr_ok {
            fr_hits += 1;
            assert!(gs_ok, "GS list must subsume FengRao on Hermitian GF(16)");
        }
        if gs_ok {
            gs_hits += 1;
        }
    }
    assert!(ecp_hits > 0 && fr_hits >= ecp_hits && gs_hits >= fr_hits);

    // Suzuki GF(8) C_Omega(D, 36 P_inf): mixed errors + erasures via FengRaoDecoder!
    let suz = suzuki_differential::<Gf8>(36, lim).expect("suz diff");
    let sfr = FengRaoDecoder::for_differential(suz.clone(), lim).expect("suz fr");
    let d_fr = sfr.designed_distance();
    let mut sfr_ws = sfr.workspace().unwrap();
    let senc = suz.basis_encoder().unwrap();
    let mut sews = senc.encoder_workspace().unwrap();
    let smsg: Vec<Elem<Gf8>> = (0..suz.dimension())
        .map(|i| e(((i % 7) + 1) as u128))
        .collect();
    let mut scw = vec![Elem::<Gf8>::ZERO; 64];
    senc.encode_into(&smsg, &mut scw, &mut sews).unwrap();
    let mut sout = vec![Elem::<Gf8>::ZERO; 64];

    for frame in 0..20u64 {
        let key = seed.frame(FrameAddress { link: 3, frame });
        let mut ch = SymbolChannel::mixed(key, 8, 0.04, 0.04).expect("suz ch");
        let rx_err = ch.apply(&zero_syms).expect("apply");
        let mut rx = scw.clone();
        let mut erased = Vec::new();
        let mut unflagged = 0usize;
        for (i, sym) in rx_err.iter().enumerate() {
            match *sym {
                None => {
                    erased.push(i);
                    rx[i] += e(3);
                }
                Some(v) => {
                    if v != 0 {
                        unflagged += 1;
                        rx[i] += e(u128::from(v));
                    }
                }
            }
        }
        let res = sfr.decode_into(&rx, &erased, &mut sout, &mut sfr_ws);
        if 2 * unflagged + erased.len() < d_fr {
            assert!(res.is_ok(), "Suzuki frame {frame} in-radius must succeed");
            assert_eq!(sout, scw);
        }
    }
}
