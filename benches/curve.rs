//! Criterion benchmarks for positive-genus AG codes (`curve`):
//! Hermitian GF(16) (n = 64, g = 6) and Suzuki GF(8) (n = 64, g = 14)
//! encoding, erasure recovery, ECP, Feng–Rao, GS, and KV decoding.

#![forbid(unsafe_code)]

use std::hint::black_box;

use ag_codes::construction::{hermitian_differential, hermitian_evaluation, suzuki_differential};
use ag_codes::decode::{EcpDecoder, FengRaoDecoder};
use ag_codes::list::{GsDecoder, KvAssignment, KvBudget, KvConfig, KvDecoder};
use ag_codes::params::Limits;
use criterion::{Criterion, criterion_group, criterion_main};
use fgf::binary::{AES, Polynomial as BinaryPoly};
use fgf::{Elem, FieldBuffer, FieldElem, FiniteField, ops};
use linear_code::code::{Code, Dimension, Encoder};
use linear_code::decode::UniqueDecoder;
use softmetric::qary::QarySlab;

type Gf4 = FiniteField<2, 2, BinaryPoly<0x7>>;
type Gf8 = FiniteField<2, 3, BinaryPoly<0xB>>;
type Gf16 = FiniteField<2, 4, BinaryPoly<0x13>>;
type Gf64 = FiniteField<2, 6, BinaryPoly<0x43>>;
type Gf256 = FiniteField<2, 8, BinaryPoly<AES>>;

fn e<F: FieldBuffer>(i: u128) -> Elem<F> {
    Elem::<F>::from_index(i).expect("idx")
}

fn bench_hermitian_gf4(c: &mut Criterion) {
    let lim = Limits::default();
    let eval = hermitian_evaluation::<Gf4>(5, lim).unwrap();
    let diff = hermitian_differential::<Gf4>(5, lim).unwrap();
    let n = eval.length();

    let e_basis = eval.basis_encoder().unwrap();
    let mut eb_ws = e_basis.encoder_workspace().unwrap();
    let d_basis = diff.basis_encoder().unwrap();
    let mut db_ws = d_basis.encoder_workspace().unwrap();
    let e_ecp = EcpDecoder::for_evaluation(eval.clone(), lim).unwrap();
    let mut e_ecp_ws = e_ecp.workspace().unwrap();
    let d_ecp = EcpDecoder::for_differential(diff.clone(), lim).unwrap();
    let mut d_ecp_ws = d_ecp.workspace().unwrap();

    let msg_e: Vec<Elem<Gf4>> = (0..eval.dimension())
        .map(|i| e(((i % 3) + 1) as u128))
        .collect();
    let msg_d: Vec<Elem<Gf4>> = (0..diff.dimension())
        .map(|i| e(((i % 3) + 1) as u128))
        .collect();
    let mut cw_e = vec![Elem::<Gf4>::ZERO; n];
    let mut cw_d = vec![Elem::<Gf4>::ZERO; n];
    let mut out = vec![Elem::<Gf4>::ZERO; n];
    e_basis.encode_into(&msg_e, &mut cw_e, &mut eb_ws).unwrap();
    d_basis.encode_into(&msg_d, &mut cw_d, &mut db_ws).unwrap();

    let mut rx_e = cw_e.clone();
    rx_e[2] += e(1);
    let mut rx_d = cw_d.clone();
    rx_d[3] += e(2);
    let mut packed_e_orig = vec![0u8; n * Gf4::BYTES];
    ops::pack::<Gf4>(&mut packed_e_orig, &rx_e);
    let mut packed_e = packed_e_orig.clone();
    let mut packed_d_orig = vec![0u8; n * Gf4::BYTES];
    ops::pack::<Gf4>(&mut packed_d_orig, &rx_d);
    let mut packed_d = packed_d_orig.clone();

    e_ecp
        .decode_into(&rx_e, &[], &mut out, &mut e_ecp_ws)
        .unwrap();
    assert_eq!(out, cw_e);
    d_ecp
        .decode_into(&rx_d, &[], &mut out, &mut d_ecp_ws)
        .unwrap();
    assert_eq!(out, cw_d);

    let mut group = c.benchmark_group("hermitian_gf4_n8_m5");
    group.bench_function("eval_basis_encode", |b| {
        b.iter(|| {
            e_basis
                .encode_into(black_box(&msg_e), &mut out, &mut eb_ws)
                .unwrap();
            black_box(&out);
        });
    });
    group.bench_function("diff_basis_encode", |b| {
        b.iter(|| {
            d_basis
                .encode_into(black_box(&msg_d), &mut out, &mut db_ws)
                .unwrap();
            black_box(&out);
        });
    });
    group.bench_function("eval_ecp_packed_1err", |b| {
        b.iter(|| {
            packed_e.copy_from_slice(black_box(&packed_e_orig));
            e_ecp
                .decode_packed_into(&mut packed_e, &mut e_ecp_ws)
                .unwrap();
            black_box(&packed_e);
        });
    });
    group.bench_function("diff_ecp_packed_1err", |b| {
        b.iter(|| {
            packed_d.copy_from_slice(black_box(&packed_d_orig));
            d_ecp
                .decode_packed_into(&mut packed_d, &mut d_ecp_ws)
                .unwrap();
            black_box(&packed_d);
        });
    });
    group.finish();
}

fn bench_hermitian_gf16(c: &mut Criterion) {
    eprintln!(
        "ag-codes curve bench: host_backend={} gf16={} gf8={} gf64={} gf256={}",
        fgf::backend().name(),
        fgf::backend_for::<Gf16>().name(),
        fgf::backend_for::<Gf8>().name(),
        fgf::backend_for::<Gf64>().name(),
        fgf::backend_for::<Gf256>().name(),
    );
    let lim = Limits::default();
    let eval = hermitian_evaluation::<Gf16>(24, lim).unwrap();
    let diff = hermitian_differential::<Gf16>(24, lim).unwrap();
    let n = eval.length();
    let k_e = eval.dimension();
    let k_d = diff.dimension();

    let e_basis = eval.basis_encoder().unwrap();
    let mut eb_ws = e_basis.encoder_workspace().unwrap();
    let e_basis_bin = eval.basis_encoder_binary().unwrap();
    let mut ebb_ws = e_basis_bin.encoder_workspace().unwrap();
    let e_apery = eval.apery_encoder(lim).unwrap();
    let mut ea_ws = e_apery.encoder_workspace().unwrap();
    let e_apery_bin = eval.apery_encoder_binary(lim).unwrap();
    let mut eab_ws = e_apery_bin.encoder_workspace().unwrap();
    let e_info = eval.default_information_set().unwrap();
    let e_sys = eval.systematic(&e_info).unwrap();
    let mut es_ws = e_sys.encoder_workspace().unwrap();
    let e_plan = eval
        .recovery_plan(&[0, 1, 2, 3, 4, 5, 6, 7], false)
        .unwrap();
    let mut ep_ws = e_plan.workspace().unwrap();

    let d_basis = diff.basis_encoder().unwrap();
    let mut db_ws = d_basis.encoder_workspace().unwrap();

    let msg_e: Vec<Elem<Gf16>> = (0..k_e).map(|i| e(((i % 15) + 1) as u128)).collect();
    let msg_d: Vec<Elem<Gf16>> = (0..k_d).map(|i| e(((i % 15) + 1) as u128)).collect();
    let mut cw_e = vec![Elem::<Gf16>::ZERO; n];
    let mut cw_d = vec![Elem::<Gf16>::ZERO; n];
    let mut out = vec![Elem::<Gf16>::ZERO; n];
    e_basis.encode_into(&msg_e, &mut cw_e, &mut eb_ws).unwrap();
    e_basis_bin
        .encode_into(&msg_e, &mut out, &mut ebb_ws)
        .unwrap();
    assert_eq!(out, cw_e);
    e_apery.encode_into(&msg_e, &mut out, &mut ea_ws).unwrap();
    let mut cw_a = out.clone();
    e_apery_bin
        .encode_into(&msg_e, &mut cw_a, &mut eab_ws)
        .unwrap();
    assert_eq!(cw_a, out);
    d_basis.encode_into(&msg_d, &mut cw_d, &mut db_ws).unwrap();

    // Deterministic 3-error (within ECP radius) and 5-error (within Feng-Rao radius)
    // words on dual C_Omega(D, 24 P_inf) (d* = 14, t_ECP = 3, t_FR = 6).
    let mut rx_d3 = cw_d.clone();
    for pos in [1usize, 23, 57] {
        rx_d3[pos] += e(((pos % 15) + 1) as u128);
    }
    let mut rx_d5 = cw_d.clone();
    for pos in [1usize, 11, 23, 39, 57] {
        rx_d5[pos] += e(((pos % 15) + 1) as u128);
    }
    let mut rx_e = cw_e.clone();
    for pos in [2usize, 10, 19, 28, 37, 46, 55, 62] {
        rx_e[pos] += e(((pos % 15) + 1) as u128);
    }

    let mut packed_d3_orig = vec![0u8; n * Gf16::BYTES];
    ops::pack::<Gf16>(&mut packed_d3_orig, &rx_d3);
    let mut packed_d3 = packed_d3_orig.clone();
    let mut packed_d5_orig = vec![0u8; n * Gf16::BYTES];
    ops::pack::<Gf16>(&mut packed_d5_orig, &rx_d5);
    let mut packed_d5 = packed_d5_orig.clone();
    let mut packed_e_orig = vec![0u8; n * Gf16::BYTES];
    ops::pack::<Gf16>(&mut packed_e_orig, &rx_e);
    let mut packed_e = packed_e_orig.clone();

    let d_ecp = EcpDecoder::for_differential(diff.clone(), lim).unwrap();
    let mut d_ecp_ws = d_ecp.workspace().unwrap();
    let d_fr = FengRaoDecoder::for_differential(diff.clone(), lim).unwrap();
    let mut d_fr_ws = d_fr.workspace().unwrap();
    let e_ecp = EcpDecoder::for_evaluation(eval.clone(), lim).unwrap();
    let mut e_ecp_ws = e_ecp.workspace().unwrap();
    let e_fr = FengRaoDecoder::for_evaluation(eval.clone(), lim).unwrap();
    let mut e_fr_ws = e_fr.workspace().unwrap();

    // Verify all routes before timing!
    d_ecp
        .decode_into(&rx_d3, &[], &mut out, &mut d_ecp_ws)
        .unwrap();
    assert_eq!(out, cw_d);
    d_fr.decode_into(&rx_d5, &[], &mut out, &mut d_fr_ws)
        .unwrap();
    assert_eq!(out, cw_d);
    e_ecp
        .decode_into(&rx_e, &[], &mut out, &mut e_ecp_ws)
        .unwrap();
    assert_eq!(out, cw_e);
    e_fr.decode_into(&rx_e, &[], &mut out, &mut e_fr_ws)
        .unwrap();
    assert_eq!(out, cw_e);

    let mut group = c.benchmark_group("hermitian_gf16_n64_m24");
    group.bench_function("eval_basis_encode", |b| {
        b.iter(|| {
            e_basis
                .encode_into(black_box(&msg_e), &mut out, &mut eb_ws)
                .unwrap();
            black_box(&out);
        });
    });
    group.bench_function("eval_basis_encode_binary", |b| {
        b.iter(|| {
            e_basis_bin
                .encode_into(black_box(&msg_e), &mut out, &mut ebb_ws)
                .unwrap();
            black_box(&out);
        });
    });
    group.bench_function("eval_apery_encode", |b| {
        b.iter(|| {
            e_apery
                .encode_into(black_box(&msg_e), &mut out, &mut ea_ws)
                .unwrap();
            black_box(&out);
        });
    });
    group.bench_function("eval_apery_encode_binary", |b| {
        b.iter(|| {
            e_apery_bin
                .encode_into(black_box(&msg_e), &mut out, &mut eab_ws)
                .unwrap();
            black_box(&out);
        });
    });
    group.bench_function("eval_systematic_encode", |b| {
        b.iter(|| {
            e_sys
                .encode_into(black_box(&msg_e), &mut out, &mut es_ws)
                .unwrap();
            black_box(&out);
        });
    });
    group.bench_function("eval_recovery_8_erasures", |b| {
        b.iter(|| {
            e_plan
                .recover_into(black_box(&cw_e), &mut out, &mut ep_ws)
                .unwrap();
            black_box(&out);
        });
    });
    group.bench_function("diff_ecp_packed_3err", |b| {
        b.iter(|| {
            packed_d3.copy_from_slice(black_box(&packed_d3_orig));
            d_ecp
                .decode_packed_into(&mut packed_d3, &mut d_ecp_ws)
                .unwrap();
            black_box(&packed_d3);
        });
    });
    group.bench_function("diff_fengrao_packed_5err", |b| {
        b.iter(|| {
            packed_d5.copy_from_slice(black_box(&packed_d5_orig));
            d_fr.decode_packed_into(&mut packed_d5, &mut d_fr_ws)
                .unwrap();
            black_box(&packed_d5);
        });
    });
    group.bench_function("eval_ecp_packed_8err", |b| {
        b.iter(|| {
            packed_e.copy_from_slice(black_box(&packed_e_orig));
            e_ecp
                .decode_packed_into(&mut packed_e, &mut e_ecp_ws)
                .unwrap();
            black_box(&packed_e);
        });
    });
    group.bench_function("eval_fengrao_packed_8err", |b| {
        b.iter(|| {
            packed_e.copy_from_slice(black_box(&packed_e_orig));
            e_fr.decode_packed_into(&mut packed_e, &mut e_fr_ws)
                .unwrap();
            black_box(&packed_e);
        });
    });
    group.finish();
}

fn bench_hermitian_list_and_suzuki(c: &mut Criterion) {
    let lim = Limits::default();
    // Low-rate Hermitian GF(16) m=10 (n=64, k=6, d*=54): GS list radius 28 & KV cost 32.
    let eval10 = hermitian_evaluation::<Gf16>(10, lim).unwrap();
    let enc = eval10.basis_encoder().unwrap();
    let mut ews = enc.encoder_workspace().unwrap();
    let msg: Vec<Elem<Gf16>> = (0..eval10.dimension())
        .map(|i| e(((i * 3 + 1) % 15) as u128))
        .collect();
    let mut cw = vec![Elem::<Gf16>::ZERO; 64];
    enc.encode_into(&msg, &mut cw, &mut ews).unwrap();
    let mut rx28 = cw.clone();
    for pos in 0..28 {
        rx28[pos * 2] += e(((pos % 15) + 1) as u128);
    }

    let gs = GsDecoder::for_evaluation_binary(eval10.clone(), 28, lim).unwrap();
    let mut gws = gs.workspace().unwrap();
    let mut gout = gs.candidate_list().unwrap();
    gs.decode_into(&rx28, &mut gws, &mut gout).unwrap();
    assert!(gout.iter().any(|cand| cand.codeword() == cw));

    let kv = KvDecoder::for_evaluation_binary(
        eval10,
        KvConfig::new(KvBudget::Cost(32), KvAssignment::ProportionalFill),
        lim,
    )
    .unwrap();
    let mut kws = kv.workspace().unwrap();
    let mut kout = kv.candidate_list().unwrap();
    let mut raw = vec![-6.0f32; 64 * 16];
    for (i, &sym) in cw.iter().enumerate() {
        raw[i * 16 + (sym.to_index() as usize)] = -0.05;
    }
    let slab = QarySlab::<Gf16>::from_log_likelihoods(&raw).unwrap();
    kv.decode_into(slab.as_view(), &mut kws, &mut kout).unwrap();
    assert_eq!(kout.get(0).unwrap().codeword(), cw.as_slice());

    // Suzuki GF(8) C_Omega(D, 36 P_inf) (n=64, g=14): Feng-Rao 4-error decode.
    let suz = suzuki_differential::<Gf8>(36, lim).unwrap();
    let sfr = FengRaoDecoder::for_differential(suz.clone(), lim).unwrap();
    let mut sws = sfr.workspace().unwrap();
    let senc = suz.basis_encoder().unwrap();
    let mut sews = senc.encoder_workspace().unwrap();
    let smsg: Vec<Elem<Gf8>> = (0..suz.dimension())
        .map(|i| e(((i % 7) + 1) as u128))
        .collect();
    let mut scw = vec![Elem::<Gf8>::ZERO; 64];
    senc.encode_into(&smsg, &mut scw, &mut sews).unwrap();
    let mut srx = scw.clone();
    for pos in [0usize, 17, 33, 52] {
        srx[pos] += e(((pos % 7) + 1) as u128);
    }
    let mut spacked_orig = vec![0u8; 64 * Gf8::BYTES];
    ops::pack::<Gf8>(&mut spacked_orig, &srx);
    let mut spacked_clean = vec![0u8; 64 * Gf8::BYTES];
    ops::pack::<Gf8>(&mut spacked_clean, &scw);
    let mut spacked = spacked_orig.clone();
    sfr.decode_packed_into(&mut spacked, &mut sws).unwrap();
    assert_eq!(spacked, spacked_clean);

    let mut group = c.benchmark_group("curve_list_and_suzuki");
    group.bench_function("hermitian_gf16_m10_gs_r28", |b| {
        b.iter(|| {
            gs.decode_into(black_box(&rx28), &mut gws, &mut gout)
                .unwrap();
            black_box(gout.len());
        });
    });
    group.bench_function("hermitian_gf16_m10_kv_cost32", |b| {
        b.iter(|| {
            kv.decode_into(black_box(slab.as_view()), &mut kws, &mut kout)
                .unwrap();
            black_box(kout.len());
        });
    });
    group.bench_function("suzuki_gf8_m36_fengrao_4err", |b| {
        b.iter(|| {
            spacked.copy_from_slice(black_box(&spacked_orig));
            sfr.decode_packed_into(&mut spacked, &mut sws).unwrap();
            black_box(&spacked);
        });
    });
    group.finish();
}

fn bench_hermitian_large_encoders<F: fgf::binary::BinaryField + FieldBuffer>(
    c: &mut Criterion,
    group_name: &str,
    degree: usize,
    modulus_minus_one: usize,
) {
    let lim = Limits::default();
    let eval = hermitian_evaluation::<F>(degree, lim).unwrap();
    let n = eval.length();
    let k = eval.dimension();

    let e_basis = eval.basis_encoder().unwrap();
    let mut eb_ws = e_basis.encoder_workspace().unwrap();
    let e_basis_bin = eval.basis_encoder_binary().unwrap();
    let mut ebb_ws = e_basis_bin.encoder_workspace().unwrap();
    let e_apery = eval.apery_encoder(lim).unwrap();
    let mut ea_ws = e_apery.encoder_workspace().unwrap();
    let e_apery_bin = eval.apery_encoder_binary(lim).unwrap();
    let mut eab_ws = e_apery_bin.encoder_workspace().unwrap();

    let msg: Vec<Elem<F>> = (0..k)
        .map(|i| e(((i % modulus_minus_one) + 1) as u128))
        .collect();
    let mut ref_b = vec![Elem::<F>::ZERO; n];
    let mut ref_a = vec![Elem::<F>::ZERO; n];
    let mut out = vec![Elem::<F>::ZERO; n];
    e_basis.encode_into(&msg, &mut ref_b, &mut eb_ws).unwrap();
    e_basis_bin
        .encode_into(&msg, &mut out, &mut ebb_ws)
        .unwrap();
    assert_eq!(out, ref_b);
    e_apery.encode_into(&msg, &mut ref_a, &mut ea_ws).unwrap();
    e_apery_bin
        .encode_into(&msg, &mut out, &mut eab_ws)
        .unwrap();
    assert_eq!(out, ref_a);

    let mut group = c.benchmark_group(group_name);
    group.bench_function("eval_basis_encode", |b| {
        b.iter(|| {
            e_basis
                .encode_into(black_box(&msg), &mut out, &mut eb_ws)
                .unwrap();
            black_box(&out);
        });
    });
    group.bench_function("eval_basis_encode_binary", |b| {
        b.iter(|| {
            e_basis_bin
                .encode_into(black_box(&msg), &mut out, &mut ebb_ws)
                .unwrap();
            black_box(&out);
        });
    });
    group.bench_function("eval_apery_encode", |b| {
        b.iter(|| {
            e_apery
                .encode_into(black_box(&msg), &mut out, &mut ea_ws)
                .unwrap();
            black_box(&out);
        });
    });
    group.bench_function("eval_apery_encode_binary", |b| {
        b.iter(|| {
            e_apery_bin
                .encode_into(black_box(&msg), &mut out, &mut eab_ws)
                .unwrap();
            black_box(&out);
        });
    });
    group.finish();
}

fn bench_hermitian_gf64(c: &mut Criterion) {
    bench_hermitian_large_encoders::<Gf64>(c, "hermitian_gf64_n512_m256", 256, 63);
}

fn bench_hermitian_gf256(c: &mut Criterion) {
    bench_hermitian_large_encoders::<Gf256>(c, "hermitian_gf256_n4096_m1024", 1024, 255);
}

criterion_group!(
    benches,
    bench_hermitian_gf4,
    bench_hermitian_gf16,
    bench_hermitian_gf64,
    bench_hermitian_gf256,
    bench_hermitian_list_and_suzuki
);
criterion_main!(benches);
