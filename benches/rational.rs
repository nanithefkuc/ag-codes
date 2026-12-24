//! Criterion benchmarks for genus-0 [`RationalCode`] encoding, erasure recovery,
//! unique decoding, and GS/KV list decoding.

#![forbid(unsafe_code)]

use std::hint::black_box;

use ag_codes::list::{CandidateOrder, GsDecoder, KvAssignment, KvBudget, KvConfig, KvDecoder};
use ag_codes::params::Limits;
use ag_codes::rational::RationalCode;
use criterion::{Criterion, criterion_group, criterion_main};
use fgf::binary::{Polynomial as BinaryPoly, RS};
use fgf::{Elem, FieldBuffer, FieldElem, FiniteField};
use linear_code::code::Encoder;
use linear_code::decode::UniqueDecoder;
use softmetric::qary::QarySlab;

type Gf16 = FiniteField<2, 4, BinaryPoly<0x13>>;
type Gf256 = FiniteField<2, 8, BinaryPoly<RS>>;

fn e<F: FieldBuffer>(i: u128) -> Elem<F> {
    Elem::<F>::from_index(i).expect("idx")
}

fn bench_rational_rs255_223(c: &mut Criterion) {
    eprintln!(
        "ag-codes rational bench: host_backend={} gf256={} gf16={}",
        fgf::backend().name(),
        fgf::backend_for::<Gf256>().name(),
        fgf::backend_for::<Gf16>().name(),
    );
    let (n, k) = (255usize, 223usize);
    let code = RationalCode::<Gf256>::indexed(n, k, false).unwrap();
    let basis = code.basis_encoder();
    let mut b_ws = basis.encoder_workspace().unwrap();
    let info: Vec<usize> = (0..k).collect();
    let sys = code.systematic(&info).unwrap();
    let mut s_ws = sys.encoder_workspace().unwrap();
    let erased: Vec<usize> = (0..32).collect();
    let plan = code.recovery_plan(&erased, false).unwrap();
    let mut r_ws = plan.workspace().unwrap();
    let mut u_ws = code.decode_workspace().unwrap();

    let msg: Vec<Elem<Gf256>> = (0..k).map(|i| e(((i * 7 + 3) & 0xFF) as u128)).collect();
    let mut cw = vec![Elem::<Gf256>::ZERO; n];
    sys.encode_into(&msg, &mut cw, &mut s_ws).unwrap();
    let mut out = vec![Elem::<Gf256>::ZERO; n];

    let mut rx8 = cw.clone();
    for &p in &[0usize, 17, 53, 99, 141, 180, 220, 254] {
        rx8[p] += e(0x5A);
    }
    let mut rx16 = cw.clone();
    for i in 0..16 {
        rx16[i * 15] += e((i as u128) + 1);
    }

    let mut rx_er = cw.clone();
    for &p in &erased {
        rx_er[p] = Elem::<Gf256>::ZERO;
    }

    // Verify before timing.
    plan.recover_into(&rx_er, &mut out, &mut r_ws).unwrap();
    assert_eq!(out, cw);
    code.decode_into(&rx8, &[], &mut out, &mut u_ws).unwrap();
    assert_eq!(out, cw);
    code.decode_into(&rx16, &[], &mut out, &mut u_ws).unwrap();
    assert_eq!(out, cw);

    let mut group = c.benchmark_group("rational_gf256_rs255_223");
    group.bench_function("basis_encode", |b| {
        b.iter(|| {
            basis
                .encode_into(black_box(&msg), &mut out, &mut b_ws)
                .unwrap();
            black_box(&out);
        });
    });
    group.bench_function("systematic_encode", |b| {
        b.iter(|| {
            sys.encode_into(black_box(&msg), &mut out, &mut s_ws)
                .unwrap();
            black_box(&out);
        });
    });
    group.bench_function("recovery_32_erasures", |b| {
        b.iter(|| {
            plan.recover_into(black_box(&rx_er), &mut out, &mut r_ws)
                .unwrap();
            black_box(&out);
        });
    });
    group.bench_function("unique_decode_8err", |b| {
        b.iter(|| {
            code.decode_into(black_box(&rx8), &[], &mut out, &mut u_ws)
                .unwrap();
            black_box(&out);
        });
    });
    group.bench_function("unique_decode_16err", |b| {
        b.iter(|| {
            code.decode_into(black_box(&rx16), &[], &mut out, &mut u_ws)
                .unwrap();
            black_box(&out);
        });
    });
    group.finish();
}

fn bench_rational_list_gf16(c: &mut Criterion) {
    let lim = Limits::default();
    let code = RationalCode::<Gf16>::indexed(15, 5, false).unwrap();
    let enc = code.basis_encoder();
    let mut ews = enc.encoder_workspace().unwrap();
    let msg: Vec<Elem<Gf16>> = (1..=5u128).map(e).collect();
    let mut cw = vec![Elem::<Gf16>::ZERO; 15];
    enc.encode_into(&msg, &mut cw, &mut ews).unwrap();

    // Deterministic 6-error word (> unique radius 5).
    let mut rx6 = cw.clone();
    for pos in [0usize, 2, 5, 8, 11, 14] {
        rx6[pos] += e(((pos % 15) + 1) as u128);
    }

    let gs = GsDecoder::for_rational_binary(code.clone(), 6, lim)
        .unwrap()
        .with_order(CandidateOrder::BestFirst);
    let mut gws = gs.workspace().unwrap();
    let mut gout = gs.candidate_list().unwrap();
    gs.decode_into(&rx6, &mut gws, &mut gout).unwrap();
    assert!(gout.iter().any(|cand| cand.codeword() == cw));

    let kv = KvDecoder::for_rational_binary(
        code,
        KvConfig::new(KvBudget::Cost(32), KvAssignment::ProportionalFill),
        lim,
    )
    .unwrap();
    let mut kws = kv.workspace().unwrap();
    let mut kout = kv.candidate_list().unwrap();
    let mut raw = vec![-6.0f32; 15 * 16];
    for (i, &sym) in cw.iter().enumerate() {
        raw[i * 16 + (sym.to_index() as usize)] = -0.05;
    }
    let slab = QarySlab::<Gf16>::from_log_likelihoods(&raw).unwrap();
    kv.decode_into(slab.as_view(), &mut kws, &mut kout).unwrap();
    assert_eq!(kout.get(0).unwrap().codeword(), cw.as_slice());

    let mut group = c.benchmark_group("rational_gf16_15_5_list");
    group.bench_function("gs_radius_6", |b| {
        b.iter(|| {
            gs.decode_into(black_box(&rx6), &mut gws, &mut gout)
                .unwrap();
            black_box(gout.len());
        });
    });
    group.bench_function("kv_cost_32", |b| {
        b.iter(|| {
            kv.decode_into(black_box(slab.as_view()), &mut kws, &mut kout)
                .unwrap();
            black_box(kout.len());
        });
    });
    group.finish();
}

criterion_group!(benches, bench_rational_rs255_223, bench_rational_list_gf16);
criterion_main!(benches);
