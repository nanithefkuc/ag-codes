//! In-process competitor benchmarks (`B4`) for `ag-codes`:
//! - Genus-0 `RS(255, 223)` unique error correction over `GF(2^8)`:
//!   `ag-codes::rational::RationalCode` vs `grs-codec` (in-ecosystem baseline),
//!   `reed-solomon` (MIT), and `gf256::rs::rs255w223` (BSD-3-Clause).
//! - Genus-0 matched-geometry shard erasure coding via `RationalCode::as_grs()`:
//!   - `GF(2^8)` (`20/16 × 1 KiB`, `40/32 × 4 KiB`): vs `reed-solomon-turbo`
//!     (MIT OR Apache-2.0) and `reed-solomon-erasure::galois_8` (MIT, `simd-accel`).
//!   - `GF(2^16)` (`20/16 × 1 KiB`): vs `reed-solomon-simd` (MIT, Leopard-RS)
//!     and `reed-solomon-erasure::galois_16` (MIT, `simd-accel`).

#![forbid(unsafe_code)]

use std::hint::black_box;

use ag_codes::rational::RationalCode;
use criterion::{Criterion, criterion_group, criterion_main};
use fgf::binary::{Polynomial as BinaryPoly, RS, Rijndael16};
use fgf::extension::Extension;
use fgf::{Elem, FieldBuffer, FiniteField};
use grs_codec::batch::{BatchWorkspace, ShardEncoder};
use grs_codec::code::GrsCode;
use linear_code::code::Encoder;
use linear_code::decode::UniqueDecoder;
use wchannel::rng::{FrameAddress, Seed};
use wchannel::symbol::SymbolChannel;

type Gf256 = FiniteField<2, 8, BinaryPoly<RS>>;
type Gf16 = FiniteField<2, 16, Extension<Rijndael16, 2>>;

fn sample_error_pattern(
    seed: u64,
    link: u64,
    frame: u64,
    n: usize,
    target: usize,
) -> Vec<(usize, u8)> {
    let key = Seed::new(seed).frame(FrameAddress { link, frame });
    let mut ch = SymbolChannel::mixed(key, 256, 0.25, 0.0).unwrap();
    let zeros = vec![0u8; n];
    let rx = ch.apply(&zeros).unwrap();
    let mut errs: Vec<(usize, u8)> = rx
        .into_iter()
        .enumerate()
        .filter_map(|(i, s)| s.filter(|&v| v != 0).map(|v| (i, v)))
        .collect();
    if errs.len() > target {
        errs.truncate(target);
    }
    assert_eq!(
        errs.len(),
        target,
        "wchannel did not produce exact target error count"
    );
    errs
}

fn bench_rs255_223_competitors(c: &mut Criterion) {
    eprintln!(
        "ag-codes competitors bench: host_backend={} gf256={} gf16={}",
        fgf::backend().name(),
        fgf::backend_for::<Gf256>().name(),
        fgf::backend_for::<Gf16>().name(),
    );
    let (n, k, ecc) = (255usize, 223usize, 32usize);
    let msg_bytes: Vec<u8> = (0..k).map(|i| ((i * 7 + 3) & 0xFF) as u8).collect();
    let msg_elems: Vec<Elem<Gf256>> = msg_bytes
        .iter()
        .map(|&b| Gf256::decode(core::slice::from_ref(&b)))
        .collect();

    // Common-random-number error patterns generated via wchannel (U8).
    let errs8 = sample_error_pattern(0xA6C0_E800_0000_0001, 1, 0, n, 8);
    let errs16 = sample_error_pattern(0xA6C0_E160_0000_0002, 2, 0, n, 16);

    // 1. ag-codes RationalCode
    let ag = RationalCode::<Gf256>::indexed(n, k, false).unwrap();
    let ag_enc = ag.basis_encoder();
    let mut ag_ews = ag_enc.encoder_workspace().unwrap();
    let mut ag_uws = ag.decode_workspace().unwrap();
    let mut ag_cw = vec![Elem::<Gf256>::ZERO; n];
    ag_enc
        .encode_into(&msg_elems, &mut ag_cw, &mut ag_ews)
        .unwrap();
    let mut ag_out = vec![Elem::<Gf256>::ZERO; n];

    let apply_elems = |cw: &[Elem<Gf256>], errs: &[(usize, u8)]| -> Vec<Elem<Gf256>> {
        let mut rx = cw.to_vec();
        for &(p, v) in errs {
            rx[p] += Elem::<Gf256>::from_raw(v);
        }
        rx
    };
    let apply_bytes = |cw: &[u8], errs: &[(usize, u8)]| -> Vec<u8> {
        let mut rx = cw.to_vec();
        for &(p, v) in errs {
            rx[p] ^= v;
        }
        rx
    };

    let ag_8 = apply_elems(&ag_cw, &errs8);
    let ag_16 = apply_elems(&ag_cw, &errs16);

    // 2. Direct grs-codec baseline
    let grs = GrsCode::<Gf256>::indexed(n, k, false);
    let mut grs_ws = grs.workspace().unwrap();
    let mut grs_cw = vec![Elem::<Gf256>::ZERO; n];
    grs.coefficient_encoder()
        .encode_into(&msg_elems, &mut grs_cw, &mut grs_ws)
        .unwrap();
    assert_eq!(grs_cw, ag_cw);
    let mut grs_out = vec![Elem::<Gf256>::ZERO; n];

    // 3. gf256::rs::rs255w223 (BSD-3-Clause)
    let mut gf256_cw = msg_bytes.clone();
    gf256_cw.resize(n, 0);
    gf256::rs::rs255w223::encode(&mut gf256_cw);
    let gf256_8 = apply_bytes(&gf256_cw, &errs8);
    let gf256_16 = apply_bytes(&gf256_cw, &errs16);

    // 4. reed-solomon 0.2.1 (MIT)
    let rs_enc = reed_solomon::Encoder::new(ecc);
    let rs_dec = reed_solomon::Decoder::new(ecc);
    let rs_cw = rs_enc.encode(&msg_bytes);
    let rs_8 = apply_bytes(&rs_cw[..], &errs8);
    let rs_16 = apply_bytes(&rs_cw[..], &errs16);

    // Verify correctness before timing.
    for rx in [&ag_8, &ag_16] {
        ag.decode_into(rx, &[], &mut ag_out, &mut ag_uws).unwrap();
        assert_eq!(ag_out, ag_cw);
        grs.decode_into(rx, &[], &mut grs_out, &mut grs_ws).unwrap();
        assert_eq!(grs_out, grs_cw);
    }
    for rx in [&gf256_8, &gf256_16] {
        let mut buf = rx.clone();
        gf256::rs::rs255w223::correct_errors(&mut buf).unwrap();
        assert_eq!(buf, gf256_cw);
    }
    for rx in [&rs_8, &rs_16] {
        assert_eq!(&rs_dec.correct(rx, None).unwrap()[..], &rs_cw[..]);
    }

    let mut work = vec![0u8; n];
    for (label, ag_rx, gf_rx, rs_rx) in [
        ("8err", &ag_8, &gf256_8, &rs_8),
        ("16err", &ag_16, &gf256_16, &rs_16),
    ] {
        let mut group = c.benchmark_group(format!("competitors_rs255_223_{label}"));
        group.bench_function("ag_codes_rational", |b| {
            b.iter(|| {
                ag.decode_into(black_box(ag_rx), &[], &mut ag_out, &mut ag_uws)
                    .unwrap();
                black_box(&ag_out);
            });
        });
        group.bench_function("grs_codec_direct", |b| {
            b.iter(|| {
                grs.decode_into(black_box(ag_rx), &[], &mut grs_out, &mut grs_ws)
                    .unwrap();
                black_box(&grs_out);
            });
        });
        group.bench_function("reed_solomon", |b| {
            b.iter(|| {
                black_box(rs_dec.correct(black_box(rs_rx), None).unwrap());
            });
        });
        group.bench_function("gf256_rs255w223", |b| {
            b.iter(|| {
                work.copy_from_slice(black_box(gf_rx));
                gf256::rs::rs255w223::correct_errors(&mut work).unwrap();
                black_box(&work);
            });
        });
        group.finish();
    }
}

fn bench_shards_gf256_case(c: &mut Criterion, label: &str, k: usize, m: usize, shard_bytes: usize) {
    let n = k + m;
    let sources: Vec<Vec<u8>> = (0..k)
        .map(|r| {
            (0..shard_bytes)
                .map(|col| ((r * 31 + col * 17 + 1) & 0xFF) as u8)
                .collect()
        })
        .collect();
    let source_refs: Vec<&[u8]> = sources.iter().map(Vec::as_slice).collect();

    let ag = RationalCode::<Gf256>::indexed(n, k, false).unwrap();
    let grs = ag.as_grs().expect("k > 0 exposes grs-codec");
    let info: Vec<usize> = (0..k).collect();
    let sys = grs.systematic(&info).unwrap();
    let shard_enc = ShardEncoder::new_binary(&sys).unwrap();
    let mut ag_encoded: Vec<Vec<u8>> = (0..n).map(|_| vec![0u8; shard_bytes]).collect();
    {
        let mut refs: Vec<&mut [u8]> = ag_encoded.iter_mut().map(Vec::as_mut_slice).collect();
        shard_enc.encode_into(&source_refs, &mut refs);
    }
    let erased: Vec<usize> = (0..m).collect();
    let plan = grs.recovery_plan(&erased, false).unwrap();
    let mut ws = BatchWorkspace::new_binary(grs).unwrap();
    let recv_refs: Vec<&[u8]> = ag_encoded.iter().map(Vec::as_slice).collect();
    let mut parity_slab = vec![0u8; m * shard_bytes];
    let mut missing_slab = vec![0u8; m * shard_bytes];
    shard_enc.encode_parity_contiguous_into(&source_refs, &mut parity_slab);
    plan.recover_missing_contiguous_into(&recv_refs, &mut missing_slab, &mut ws)
        .unwrap();
    assert_eq!(missing_slab, sources[..m].concat());

    // reed-solomon-turbo (MIT OR Apache-2.0)
    let rst = reed_solomon_turbo::ReedSolomon::new(k, m).unwrap();
    let mut rst_shards: Vec<Vec<u8>> = sources.clone();
    rst_shards.extend((0..m).map(|_| vec![0u8; shard_bytes]));
    rst.encode(&mut rst_shards).unwrap();
    let mut rst_rec: Vec<(Vec<u8>, bool)> = rst_shards.iter().cloned().map(|s| (s, true)).collect();
    for item in rst_rec.iter_mut().take(m) {
        item.0.fill(0);
        item.1 = false;
    }
    rst.reconstruct(&mut rst_rec).unwrap();
    for idx in 0..m {
        assert_eq!(rst_rec[idx].0, sources[idx]);
    }

    // reed-solomon-erasure::galois_8 (MIT, simd-accel)
    let rse = reed_solomon_erasure::galois_8::ReedSolomon::new(k, m).unwrap();
    let mut rse_shards: Vec<Vec<u8>> = sources.clone();
    rse_shards.extend((0..m).map(|_| vec![0u8; shard_bytes]));
    rse.encode(&mut rse_shards).unwrap();
    let mut rse_opt: Vec<Option<Vec<u8>>> = rse_shards.iter().cloned().map(Some).collect();
    for slot in rse_opt.iter_mut().take(m) {
        *slot = None;
    }
    rse.reconstruct(&mut rse_opt).unwrap();
    for idx in 0..m {
        assert_eq!(rse_opt[idx].as_deref(), Some(sources[idx].as_slice()));
    }

    let mut enc = c.benchmark_group(format!("competitors_gf256_shard_encode_{label}"));
    enc.bench_function("ag_codes_as_grs_parity", |b| {
        b.iter(|| {
            shard_enc.encode_parity_contiguous_into(black_box(&source_refs), &mut parity_slab);
            black_box(&parity_slab);
        });
    });
    enc.bench_function("reed_solomon_turbo", |b| {
        b.iter(|| {
            rst.encode(black_box(&mut rst_shards)).unwrap();
            black_box(&rst_shards);
        });
    });
    enc.bench_function("reed_solomon_erasure_g8", |b| {
        b.iter(|| {
            rse.encode(black_box(&mut rse_shards)).unwrap();
            black_box(&rse_shards);
        });
    });
    enc.finish();

    let mut rec = c.benchmark_group(format!("competitors_gf256_shard_recover_{label}"));
    rec.bench_function("ag_codes_as_grs_missing", |b| {
        b.iter(|| {
            plan.recover_missing_contiguous_into(black_box(&recv_refs), &mut missing_slab, &mut ws)
                .unwrap();
            black_box(&missing_slab);
        });
    });
    rec.bench_function("reed_solomon_turbo", |b| {
        b.iter(|| {
            for item in rst_rec.iter_mut().take(m) {
                item.1 = false;
            }
            rst.reconstruct(black_box(&mut rst_rec)).unwrap();
            black_box(&rst_rec);
        });
    });
    rec.bench_function("reed_solomon_erasure_g8", |b| {
        b.iter(|| {
            for slot in rse_opt.iter_mut().take(m) {
                *slot = None;
            }
            rse.reconstruct(&mut rse_opt).unwrap();
            black_box(&rse_opt);
        });
    });
    rec.finish();
}

fn bench_shards_gf16_case(c: &mut Criterion, label: &str, k: usize, m: usize, shard_bytes: usize) {
    assert_eq!(shard_bytes % 2, 0);
    let n = k + m;
    let sources: Vec<Vec<u8>> = (0..k)
        .map(|r| {
            (0..shard_bytes)
                .map(|col| ((r * 31 + col * 17 + 1) & 0xFF) as u8)
                .collect()
        })
        .collect();
    let source_refs: Vec<&[u8]> = sources.iter().map(Vec::as_slice).collect();

    let ag = RationalCode::<Gf16>::indexed(n, k, false).unwrap();
    let grs = ag.as_grs().expect("k > 0 exposes grs-codec");
    let info: Vec<usize> = (0..k).collect();
    let sys = grs.systematic(&info).unwrap();
    let shard_enc = ShardEncoder::new_binary(&sys).unwrap();
    let mut ag_encoded: Vec<Vec<u8>> = (0..n).map(|_| vec![0u8; shard_bytes]).collect();
    {
        let mut refs: Vec<&mut [u8]> = ag_encoded.iter_mut().map(Vec::as_mut_slice).collect();
        shard_enc.encode_into(&source_refs, &mut refs);
    }
    let erased: Vec<usize> = (0..m).collect();
    let plan = grs.recovery_plan(&erased, false).unwrap();
    let mut ws = BatchWorkspace::new_binary(grs).unwrap();
    let recv_refs: Vec<&[u8]> = ag_encoded.iter().map(Vec::as_slice).collect();
    let mut parity_slab = vec![0u8; m * shard_bytes];
    let mut missing_slab = vec![0u8; m * shard_bytes];
    shard_enc.encode_parity_contiguous_into(&source_refs, &mut parity_slab);
    plan.recover_missing_contiguous_into(&recv_refs, &mut missing_slab, &mut ws)
        .unwrap();
    assert_eq!(missing_slab, sources[..m].concat());

    // reed-solomon-simd (MIT, Leopard GF(2^16))
    let mut rss_enc = reed_solomon_simd::ReedSolomonEncoder::new(k, m, shard_bytes).unwrap();
    let mut rss_dec = reed_solomon_simd::ReedSolomonDecoder::new(k, m, shard_bytes).unwrap();
    for s in &sources {
        rss_enc.add_original_shard(s).unwrap();
    }
    let rss_parity: Vec<Vec<u8>> = rss_enc
        .encode()
        .unwrap()
        .recovery_iter()
        .map(|s| s.to_vec())
        .collect();
    for (idx, source) in sources.iter().enumerate().take(k).skip(m) {
        rss_dec.add_original_shard(idx, source).unwrap();
    }
    for (idx, parity) in rss_parity.iter().enumerate().take(m) {
        rss_dec.add_recovery_shard(idx, parity).unwrap();
    }
    {
        let rss_check = rss_dec.decode().unwrap();
        for (idx, source) in sources.iter().enumerate().take(m) {
            assert_eq!(rss_check.restored_original(idx), Some(source.as_slice()));
        }
    }

    // reed-solomon-erasure::galois_16 (MIT, simd-accel)
    let rse = reed_solomon_erasure::galois_16::ReedSolomon::new(k, m).unwrap();
    let mut rse_shards: Vec<Vec<[u8; 2]>> = sources
        .iter()
        .map(|s| s.as_chunks::<2>().0.to_vec())
        .collect();
    rse_shards.extend((0..m).map(|_| vec![[0u8; 2]; shard_bytes / 2]));
    rse.encode(&mut rse_shards).unwrap();
    let mut rse_opt: Vec<Option<Vec<[u8; 2]>>> = rse_shards.iter().cloned().map(Some).collect();
    for slot in rse_opt.iter_mut().take(m) {
        *slot = None;
    }
    rse.reconstruct(&mut rse_opt).unwrap();
    for idx in 0..m {
        assert_eq!(rse_opt[idx].as_deref(), Some(rse_shards[idx].as_slice()));
    }

    let mut enc = c.benchmark_group(format!("competitors_gf16_shard_encode_{label}"));
    enc.bench_function("ag_codes_as_grs_parity", |b| {
        b.iter(|| {
            shard_enc.encode_parity_contiguous_into(black_box(&source_refs), &mut parity_slab);
            black_box(&parity_slab);
        });
    });
    enc.bench_function("reed_solomon_simd_leopard", |b| {
        b.iter(|| {
            for s in black_box(&sources) {
                rss_enc.add_original_shard(s).unwrap();
            }
            let res = rss_enc.encode().unwrap();
            black_box(res.recovery_iter().count());
        });
    });
    enc.bench_function("reed_solomon_erasure_g16", |b| {
        b.iter(|| {
            rse.encode(black_box(&mut rse_shards)).unwrap();
            black_box(&rse_shards);
        });
    });
    enc.finish();

    let mut rec = c.benchmark_group(format!("competitors_gf16_shard_recover_{label}"));
    rec.bench_function("ag_codes_as_grs_missing", |b| {
        b.iter(|| {
            plan.recover_missing_contiguous_into(black_box(&recv_refs), &mut missing_slab, &mut ws)
                .unwrap();
            black_box(&missing_slab);
        });
    });
    rec.bench_function("reed_solomon_simd_leopard", |b| {
        b.iter(|| {
            for (idx, source) in sources.iter().enumerate().take(k).skip(m) {
                rss_dec.add_original_shard(idx, black_box(source)).unwrap();
            }
            for (idx, parity) in rss_parity.iter().enumerate().take(m) {
                rss_dec.add_recovery_shard(idx, black_box(parity)).unwrap();
            }
            let res = rss_dec.decode().unwrap();
            black_box(res.restored_original_iter().count());
        });
    });
    rec.bench_function("reed_solomon_erasure_g16", |b| {
        b.iter(|| {
            for slot in rse_opt.iter_mut().take(m) {
                *slot = None;
            }
            rse.reconstruct(&mut rse_opt).unwrap();
            black_box(&rse_opt);
        });
    });
    rec.finish();
}

fn bench_erasure_competitors(c: &mut Criterion) {
    bench_shards_gf256_case(c, "20_16_1024B", 16, 4, 1024);
    bench_shards_gf256_case(c, "40_32_4096B", 32, 8, 4096);
    bench_shards_gf16_case(c, "20_16_1024B", 16, 4, 1024);
}

criterion_group!(
    benches,
    bench_rs255_223_competitors,
    bench_erasure_competitors
);
criterion_main!(benches);
