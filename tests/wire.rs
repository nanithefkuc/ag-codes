//! Frozen cross-architecture byte-serialization determinism fixtures (`X7`).
//!
//! Serializes canonical field elements, codewords, dual multipliers, syndromes,
//! unique decodes, and list-decoding candidates into explicit little-endian byte
//! streams and asserts exact FNV-1a 64-bit digests across all SIMD tiers.

#![forbid(unsafe_code)]
#![warn(clippy::pedantic)]
#![allow(
    clippy::similar_names,
    clippy::many_single_char_names,
    clippy::too_many_lines,
    clippy::cast_possible_truncation
)]

use ag_codes::list::{CandidateOrder, GsDecoder, KvAssignment, KvBudget, KvConfig, KvDecoder};
use ag_codes::params::Limits;
use ag_codes::rational::RationalCode;
use fgf::binary::{AES, Polynomial as BinaryPoly};
use fgf::prime::Residue;
use fgf::{Elem, FieldBuffer, FieldElem, FiniteField, ops};
use grs_codec::code::ProjectivePoint;
#[cfg(feature = "curve")]
use linear_code::code::Dimension;
use linear_code::code::Encoder;
use linear_code::decode::UniqueDecoder;
use softmetric::qary::QarySlab;

#[cfg(feature = "curve")]
type Gf4 = FiniteField<2, 2, BinaryPoly<0x7>>;
#[cfg(feature = "curve")]
type Gf8 = FiniteField<2, 3, BinaryPoly<0xB>>;
#[cfg(feature = "curve")]
type Gf16 = FiniteField<2, 4, BinaryPoly<0x13>>;
type Gf256 = FiniteField<2, 8, BinaryPoly<AES>>;
type F7 = FiniteField<7, 1, Residue>;

struct Fnv64(u64);

impl Fnv64 {
    const fn new() -> Self {
        Self(0xcbf2_9ce4_8422_2325)
    }

    fn write_bytes(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 ^= u64::from(b);
            self.0 = self.0.wrapping_mul(0x0100_0000_01b3);
        }
    }

    fn write_u64(&mut self, v: u64) {
        self.write_bytes(&v.to_le_bytes());
    }

    fn write_elems<F: FieldBuffer>(&mut self, elems: &[Elem<F>]) {
        self.write_u64(elems.len() as u64);
        let mut buf = vec![0u8; elems.len() * F::BYTES];
        ops::pack::<F>(&mut buf, elems);
        self.write_bytes(&buf);
    }

    const fn finish(&self) -> u64 {
        self.0
    }
}

fn e<F: FieldBuffer>(i: u128) -> Elem<F> {
    Elem::<F>::from_index(i).expect("idx")
}

#[test]
fn wire_determinism_rational_digest() {
    let mut h = Fnv64::new();
    let lim = Limits::default();

    // GF(256) RS [31, 15] encode + unique decode
    let rs = RationalCode::<Gf256>::indexed(31, 15, true).unwrap();
    h.write_elems(rs.multipliers());
    h.write_elems(rs.dual().multipliers());
    let enc = rs.basis_encoder();
    let mut ews = enc.encoder_workspace().unwrap();
    let msg: Vec<Elem<Gf256>> = (1..=15u128).map(e).collect();
    let mut cw = vec![Elem::<Gf256>::ZERO; 31];
    enc.encode_into(&msg, &mut cw, &mut ews).unwrap();
    h.write_elems(&cw);

    let mut rx = cw.clone();
    for pos in [0usize, 7, 15, 22, 30] {
        rx[pos] += e((pos as u128) + 11);
    }
    let mut uws = rs.decode_workspace().unwrap();
    let mut out = vec![Elem::<Gf256>::ZERO; 31];
    let rep = rs.decode_into(&rx, &[3, 11], &mut out, &mut uws).unwrap();
    h.write_u64(rep.unflagged_errors() as u64);
    h.write_u64(rep.erasures() as u64);
    h.write_elems(&out);

    // Odd-char projective F7 [7, 3] Möbius GS & KV
    let pts = vec![
        ProjectivePoint::Finite(e::<F7>(0)),
        ProjectivePoint::Finite(e::<F7>(1)),
        ProjectivePoint::Infinity,
        ProjectivePoint::Finite(e::<F7>(3)),
        ProjectivePoint::Finite(e::<F7>(4)),
        ProjectivePoint::Finite(e::<F7>(5)),
        ProjectivePoint::Finite(e::<F7>(6)),
    ];
    let scales = vec![e::<F7>(2), e(5), e(3), e(6), e(1), e(4), e(2)];
    let mob = RationalCode::new(pts, scales, 3).unwrap();
    h.write_elems(mob.dual().multipliers());
    let gs = GsDecoder::for_rational(mob.clone(), 3, lim)
        .unwrap()
        .with_order(CandidateOrder::Canonical);
    let mut gws = gs.workspace().unwrap();
    let mut gout = gs.candidate_list().unwrap();
    let menc = mob.basis_encoder();
    let mut mews = menc.encoder_workspace().unwrap();
    let mut mcw = vec![Elem::<F7>::ZERO; 7];
    menc.encode_into(&[e(4), e(2), e(6)], &mut mcw, &mut mews)
        .unwrap();
    let mut mrx = mcw.clone();
    mrx[0] += e(3);
    mrx[2] += e(5);
    mrx[5] += e(1);
    gs.decode_into(&mrx, &mut gws, &mut gout).unwrap();
    h.write_u64(gout.len() as u64);
    for c in gout.iter() {
        h.write_elems(c.coordinates());
        h.write_elems(c.codeword());
    }

    let kv = KvDecoder::for_rational(
        mob,
        KvConfig::new(KvBudget::Cost(24), KvAssignment::ProportionalFill),
        lim,
    )
    .unwrap()
    .with_order(CandidateOrder::Canonical);
    let mut kws = kv.workspace().unwrap();
    let mut kout = kv.candidate_list().unwrap();
    let mut raw = vec![-6.0f32; 7 * 7];
    for (i, &sym) in mcw.iter().enumerate() {
        raw[i * 7 + (sym.to_index() as usize)] = -0.05;
    }
    let slab = QarySlab::<F7>::from_log_likelihoods(&raw).unwrap();
    kv.decode_into(slab.as_view(), &mut kws, &mut kout).unwrap();
    h.write_u64(kout.len() as u64);
    for c in kout.iter() {
        h.write_elems(c.coordinates());
        h.write_elems(c.codeword());
    }

    let digest = h.finish();
    assert_eq!(
        digest, 0x7d72_a905_7326_1e05,
        "rational X7 wire digest drifted"
    );
}

#[cfg(feature = "curve")]
#[test]
fn wire_determinism_curve_digest() {
    use ag_codes::construction::{
        hermitian_differential, hermitian_evaluation, one_point_on_curve_differential,
        suzuki_differential,
    };
    use ag_codes::decode::{EcpDecoder, FengRaoDecoder};
    use funcfield::curves::{elliptic, garcia_stichtenoth_wild};
    use linear_code::code::Syndrome;

    let mut h = Fnv64::new();
    let lim = Limits::default();
    let ff_lim = funcfield::params::Limits::default();

    // 1. Hermitian GF(16) C_L(D, 24 P_inf) & C_Omega(D, 24 P_inf)
    let eval = hermitian_evaluation::<Gf16>(24, lim).unwrap();
    let diff = hermitian_differential::<Gf16>(24, lim).unwrap();
    for &idx in &eval.default_information_set().unwrap() {
        h.write_u64(idx as u64);
    }
    for &idx in &diff.default_information_set() {
        h.write_u64(idx as u64);
    }
    let e_enc = eval.basis_encoder().unwrap();
    let mut ews = e_enc.encoder_workspace().unwrap();
    let emsg: Vec<Elem<Gf16>> = (0..eval.dimension())
        .map(|i| e(((i % 15) + 1) as u128))
        .collect();
    let mut ecw = vec![Elem::<Gf16>::ZERO; 64];
    e_enc.encode_into(&emsg, &mut ecw, &mut ews).unwrap();
    h.write_elems(&ecw);

    let d_enc = diff.basis_encoder().unwrap();
    let mut dws = d_enc.encoder_workspace().unwrap();
    let dmsg: Vec<Elem<Gf16>> = (0..diff.dimension())
        .map(|i| e(((i % 15) + 1) as u128))
        .collect();
    let mut dcw = vec![Elem::<Gf16>::ZERO; 64];
    d_enc.encode_into(&dmsg, &mut dcw, &mut dws).unwrap();
    h.write_elems(&dcw);

    // Syndromes + ECP + Feng-Rao on corrupted words
    let mut rx_d = dcw.clone();
    rx_d[3] += e(5);
    rx_d[17] += e(9);
    rx_d[42] += e(14);
    let mut syn_ws = diff.syndrome_workspace().unwrap();
    let mut syn = vec![Elem::<Gf16>::ZERO; diff.check_count()];
    diff.syndrome_into(&rx_d, &mut syn, &mut syn_ws).unwrap();
    h.write_elems(&syn);

    let ecp = EcpDecoder::for_differential(diff.clone(), lim).unwrap();
    let mut ecp_ws = ecp.workspace().unwrap();
    let mut ecp_out = vec![Elem::<Gf16>::ZERO; 64];
    ecp.decode_into(&rx_d, &[], &mut ecp_out, &mut ecp_ws)
        .unwrap();
    h.write_elems(&ecp_out);

    let fr = FengRaoDecoder::for_differential(diff, lim).unwrap();
    let mut fr_ws = fr.workspace().unwrap();
    let mut fr_out = vec![Elem::<Gf16>::ZERO; 64];
    fr.decode_into(&rx_d, &[], &mut fr_out, &mut fr_ws).unwrap();
    h.write_elems(&fr_out);

    // 2. Suzuki GF(8) C_Omega(D, 26 P_inf)
    let suz = suzuki_differential::<Gf8>(26, lim).unwrap();
    for &idx in &suz.default_information_set() {
        h.write_u64(idx as u64);
    }
    let suz_rep = suz.residue_representation(lim).unwrap();
    h.write_elems(suz_rep.scales());

    // 3. Elliptic F7 & GS wild tower GF(4)
    let ell = elliptic::<F7>(e(0), e(0), e(0), e(1), e(0), ff_lim).unwrap();
    let ell_diff = one_point_on_curve_differential(&ell, 4, lim).unwrap();
    let ell_rep = ell_diff.residue_representation(lim).unwrap();
    h.write_elems(ell_rep.scales());

    let tower = garcia_stichtenoth_wild::<Gf4>(2, ff_lim).unwrap();
    let tw_diff = one_point_on_curve_differential(&tower, 6, lim).unwrap();
    for &idx in &tw_diff.default_information_set() {
        h.write_u64(idx as u64);
    }
    let tw_rep = tw_diff.residue_representation(lim).unwrap();
    h.write_elems(tw_rep.scales());

    let digest = h.finish();
    assert_eq!(
        digest, 0x284a_6bfd_d2f3_77d4,
        "curve X7 wire digest drifted"
    );
}
