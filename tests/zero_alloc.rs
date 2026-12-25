//! Zero steady-state heap allocation verification (`A4`) across genus-0 and
//! positive-genus curve encoding, membership, syndromes, erasure recovery,
//! ECP decoding, Feng–Rao decoding, GS list decoding, and KV list decoding.
//!
//! Uses a global atomic counting allocator serialized via `TEST_GUARD`.

#![warn(clippy::pedantic)]
#![allow(
    clippy::similar_names,
    clippy::many_single_char_names,
    clippy::too_many_lines,
    clippy::cast_possible_truncation
)]

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Mutex, MutexGuard};

use ag_codes::list::{GsDecoder, KvAssignment, KvBudget, KvConfig, KvDecoder};
use ag_codes::params::Limits;
use ag_codes::rational::RationalCode;
use fgf::binary::{AES, Polynomial as BinaryPoly};
use fgf::{Elem, FieldBuffer, FieldElem, FiniteField, ops};
use gs_engine::kv::{Omitted, SparseSymbol, SparseView};
#[cfg(feature = "curve")]
use linear_code::code::{Code, Dimension};
use linear_code::code::{Encoder, Membership};
use linear_code::decode::UniqueDecoder;
use softmetric::qary::QarySlab;

#[cfg(feature = "curve")]
type Gf4 = FiniteField<2, 2, BinaryPoly<0x7>>;
type Gf16 = FiniteField<2, 4, BinaryPoly<0x13>>;
#[cfg(feature = "curve")]
type Gf64 = FiniteField<2, 6, BinaryPoly<0x43>>;
type Gf256 = FiniteField<2, 8, BinaryPoly<AES>>;

struct CountingAllocator;

static TRACKING: AtomicBool = AtomicBool::new(false);
static ALLOC_COUNT: AtomicUsize = AtomicUsize::new(0);
static TEST_GUARD: Mutex<()> = Mutex::new(());

#[allow(unsafe_code)]
unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        // SAFETY:
        // MEMORY VALIDITY
        // SINCE: `GlobalAlloc::alloc` guarantees `layout` has nonzero size and callers
        //        treat a null return as allocation failure.
        // THUS: Forwarding `layout` unchanged to `std::alloc::System::alloc` is sound.
        //
        // ALIGNMENT
        // SINCE: `Layout` guarantees power-of-two alignment satisfying `GlobalAlloc`.
        // THUS: `System::alloc(layout)` satisfies the allocator alignment precondition.
        let ptr = unsafe { System.alloc(layout) };
        if !ptr.is_null() && TRACKING.load(Ordering::Relaxed) {
            ALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
        }
        ptr
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY:
        // MEMORY VALIDITY
        // SINCE: `GlobalAlloc::dealloc` requires `ptr` to have been allocated by
        //        `Self::alloc` (which delegates directly to `System.alloc`) with `layout`.
        // THUS: Forwarding `(ptr, layout)` unchanged to `std::alloc::System::dealloc` is sound.
        //
        // ALIGNMENT
        // SINCE: `layout` matches the `Layout` used to allocate `ptr` via `System::alloc`.
        // THUS: Deallocation alignment preconditions are satisfied.
        unsafe { System.dealloc(ptr, layout) };
    }
}

#[global_allocator]
static GLOBAL: CountingAllocator = CountingAllocator;

fn count_global_allocs(_guard: &MutexGuard<'_, ()>, mut f: impl FnMut()) -> usize {
    ALLOC_COUNT.store(0, Ordering::SeqCst);
    TRACKING.store(true, Ordering::SeqCst);
    f();
    TRACKING.store(false, Ordering::SeqCst);
    ALLOC_COUNT.load(Ordering::SeqCst)
}

fn warm_field<F: FieldBuffer>() {
    let _ = std::hint::black_box(fgf::backend_for::<F>());
    let mut dst = [0u8; 32];
    let a = [0u8; 32];
    let b = [0u8; 32];
    let c = [Elem::<F>::ONE];
    let offs = [0u32];
    let rows: [&[u8]; 1] = [&a[..F::BYTES]];
    let mut elems = [Elem::<F>::ZERO];
    let _ = std::hint::black_box(ops::dot_product::<F>(&a[..F::BYTES], &b[..F::BYTES]));
    ops::mul_into_gather::<F>(&mut dst[..F::BYTES], &c, &rows);
    ops::mul_add_gather::<F>(&mut dst[..F::BYTES], &c, &rows);
    ops::mul_into_gather_offsets::<F>(&mut dst[..F::BYTES], &c, &offs, &a[..F::BYTES]);
    ops::mul_add_gather_offsets::<F>(&mut dst[..F::BYTES], &c, &offs, &a[..F::BYTES]);
    ops::mul_elementwise_into::<F>(&mut dst[..F::BYTES], &a[..F::BYTES], &b[..F::BYTES]);
    ops::mul_add::<F>(&mut dst[..F::BYTES], Elem::<F>::ONE, &a[..F::BYTES]);
    ops::mul_assign::<F>(&mut dst[..F::BYTES], Elem::<F>::ONE);
    ops::pack::<F>(&mut dst[..F::BYTES], &elems);
    ops::unpack::<F>(&mut elems, &a[..F::BYTES]);
    let _ = std::hint::black_box(ops::is_equal::<F>(&a[..F::BYTES], &b[..F::BYTES]));
}

fn e<F: FieldBuffer>(i: u128) -> Elem<F> {
    Elem::<F>::from_index(i).expect("idx")
}

#[test]
fn rational_steady_state_zero_alloc() {
    let guard = TEST_GUARD
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    warm_field::<Gf16>();
    warm_field::<Gf256>();

    let code = RationalCode::<Gf16>::indexed(15, 7, false).expect("rs");
    let basis = code.basis_encoder();
    let mut b_ws = basis.encoder_workspace().expect("bws");
    let sys = code.systematic(&[0, 2, 4, 6, 8, 10, 12]).expect("sys");
    let mut s_ws = sys.encoder_workspace().expect("sws");
    let mut mem_ws = code.membership_workspace().expect("mws");
    let plan = code.recovery_plan(&[1, 3, 5, 7], true).expect("plan");
    let mut rp_ws = plan.workspace().expect("rpws");
    let mut u_ws = code.decode_workspace().expect("uws");

    let msg: Vec<Elem<Gf16>> = (1..=7u128).map(e).collect();
    let mut cw = vec![Elem::<Gf16>::ZERO; 15];
    let mut ext = vec![Elem::<Gf16>::ZERO; 7];
    let mut rec = vec![Elem::<Gf16>::ZERO; 15];
    basis
        .encode_into(&msg, &mut cw, &mut b_ws)
        .expect("warm b enc");
    basis
        .extract_into(&cw, &mut ext, &mut b_ws)
        .expect("warm b ext");
    sys.encode_into(&msg, &mut cw, &mut s_ws)
        .expect("warm s enc");
    sys.verify_and_extract_into(&cw, &mut ext, &mut s_ws)
        .expect("warm s ver");
    assert!(code.contains(&cw, &mut mem_ws).expect("warm mem"));
    plan.recover_into(&cw, &mut rec, &mut rp_ws)
        .expect("warm rec");
    let mut rx = cw.clone();
    rx[0] += e(3);
    rx[5] += e(7);
    code.decode_into(&rx, &[], &mut rec, &mut u_ws)
        .expect("warm udec");

    // Warm GS and KV decoders for 2 rounds so internal ping-pong buffers settle.
    let gs = GsDecoder::for_rational_binary(code.clone(), 5, Limits::default()).expect("gs");
    let mut gs_ws = gs.workspace().expect("gsws");
    let mut gs_out = gs.candidate_list().expect("gsout");
    for _ in 0..2 {
        gs.decode_into(&rx, &mut gs_ws, &mut gs_out)
            .expect("warm gs");
    }

    let kv = KvDecoder::for_rational_binary(
        code.clone(),
        KvConfig::new(KvBudget::Cost(32), KvAssignment::ProportionalFill),
        Limits::default(),
    )
    .expect("kv");
    let mut kv_ws = kv.workspace().expect("kvws");
    let mut kv_out = kv.candidate_list().expect("kvout");
    let mut raw_ll = vec![-6.0f32; 15 * 16];
    for (i, &sym) in cw.iter().enumerate() {
        raw_ll[i * 16 + (sym.to_index() as usize)] = -0.05;
    }
    let slab = QarySlab::<Gf16>::from_log_likelihoods(&raw_ll).expect("slab");
    for _ in 0..2 {
        kv.decode_into(slab.as_view(), &mut kv_ws, &mut kv_out)
            .expect("warm kv dense");
    }

    let mut offsets = vec![0usize];
    let mut entries = Vec::new();
    let mut omitted = Vec::new();
    for (i, &sym) in cw.iter().enumerate() {
        entries.push(SparseSymbol {
            symbol: sym,
            log_likelihood: 0.0,
        });
        let alt = if sym == e::<Gf16>(((i as u128) + 1) % 16) {
            e::<Gf16>(((i as u128) + 2) % 16)
        } else {
            e::<Gf16>(((i as u128) + 1) % 16)
        };
        entries.push(SparseSymbol {
            symbol: alt,
            log_likelihood: -5.0,
        });
        offsets.push(entries.len());
        omitted.push(Omitted::Background(-6.0));
    }
    let sview = SparseView::new(&offsets, &entries, &omitted).expect("sv");
    for _ in 0..2 {
        kv.decode_sparse_into(sview, &mut kv_ws, &mut kv_out)
            .expect("warm kv sparse");
    }

    assert_eq!(
        count_global_allocs(&guard, || {
            code.decode_into(&rx, &[], &mut rec, &mut u_ws)
                .expect("udec");
        }),
        0,
        "RationalCode::decode_into allocated"
    );
    assert_eq!(
        count_global_allocs(&guard, || {
            gs.decode_into(&rx, &mut gs_ws, &mut gs_out).expect("gs");
        }),
        0,
        "RationalCode GS decode allocated"
    );
    assert_eq!(
        count_global_allocs(&guard, || {
            kv.decode_into(slab.as_view(), &mut kv_ws, &mut kv_out)
                .expect("kv");
        }),
        0,
        "RationalCode KV dense decode allocated"
    );
    assert_eq!(
        count_global_allocs(&guard, || {
            kv.decode_sparse_into(sview, &mut kv_ws, &mut kv_out)
                .expect("kvs");
        }),
        0,
        "RationalCode KV sparse decode allocated"
    );
}

#[cfg(feature = "curve")]
#[test]
fn curve_steady_state_zero_alloc() {
    use ag_codes::construction::{hermitian_differential, hermitian_evaluation};
    use ag_codes::decode::{EcpDecoder, FengRaoDecoder};
    use linear_code::code::Syndrome;

    let guard = TEST_GUARD
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    warm_field::<Gf4>();
    warm_field::<Gf16>();

    let lim = Limits::default();
    // Hermitian over GF(16): n = 64, g = 6.
    // Primal C_L(D, 24 P_inf) (k = 19, d* = 40) and dual C_Omega(D, 24 P_inf) (k = 45, d_FR >= 14).
    let eval = hermitian_evaluation::<Gf16>(24, lim).expect("herm eval");
    let diff = hermitian_differential::<Gf16>(24, lim).expect("herm diff");
    let n = eval.length();
    let k_e = eval.dimension();
    let k_d = diff.dimension();

    // Encoders & workspaces
    let e_basis = eval.basis_encoder().expect("eb");
    let mut eb_ws = e_basis.encoder_workspace().expect("ebws");
    let e_basis_bin = eval.basis_encoder_binary().expect("ebb");
    let mut ebb_ws = e_basis_bin.encoder_workspace().expect("ebbws");
    let e_apery = eval.apery_encoder(lim).expect("ea");
    let mut ea_ws = e_apery.encoder_workspace().expect("eaws");
    let e_apery_bin = eval.apery_encoder_binary(lim).expect("eab");
    let mut eab_ws = e_apery_bin.encoder_workspace().expect("eabws");
    let e_info = eval.default_information_set().expect("einfo");
    let e_sys = eval.systematic(&e_info).expect("es");
    let mut es_ws = e_sys.encoder_workspace().expect("esws");

    let d_basis = diff.basis_encoder().expect("db");
    let mut db_ws = d_basis.encoder_workspace().expect("dbws");
    let d_sys = diff
        .systematic(&diff.default_information_set())
        .expect("ds");
    let mut ds_ws = d_sys.encoder_workspace().expect("dsws");

    // Membership & syndrome
    let mut e_mem_ws = eval.membership_workspace().expect("emw");
    let mut e_syn_ws = eval.syndrome_workspace().expect("esw");
    let mut d_mem_ws = diff.membership_workspace().expect("dmw");
    let mut d_syn_ws = diff.syndrome_workspace().expect("dsw");
    let mut e_syn = vec![Elem::<Gf16>::ZERO; eval.check_count()];
    let mut d_syn = vec![Elem::<Gf16>::ZERO; diff.check_count()];

    // Erasure recovery plans (with surplus check!)
    let e_plan = eval.recovery_plan(&[0, 1, 2, 3, 4], true).expect("ep");
    let mut ep_ws = e_plan.workspace().expect("epws");
    let d_plan = diff.recovery_plan(&[0, 1, 2, 3, 4], true).expect("dp");
    let mut dp_ws = d_plan.workspace().expect("dpws");

    // ECP decoders (primal & dual)
    let e_ecp = EcpDecoder::for_evaluation(eval.clone(), lim).expect("eecp");
    let mut e_ecp_ws = e_ecp.workspace().expect("eecpws");
    let d_ecp = EcpDecoder::for_differential(diff.clone(), lim).expect("decp");
    let mut d_ecp_ws = d_ecp.workspace().expect("decpws");

    // Feng–Rao decoders (dual direct + primal two-tier!)
    let d_fr = FengRaoDecoder::for_differential(diff.clone(), lim).expect("dfr");
    let mut d_fr_ws = d_fr.workspace().expect("dfrws");
    let e_fr = FengRaoDecoder::for_evaluation(eval.clone(), lim).expect("efr");
    let mut e_fr_ws = e_fr.workspace().expect("efrws");

    // Build messages, codewords, corrupted words, and warm every decoder once!
    let msg_e: Vec<Elem<Gf16>> = (0..k_e).map(|i| e(((i % 15) + 1) as u128)).collect();
    let msg_d: Vec<Elem<Gf16>> = (0..k_d).map(|i| e(((i % 15) + 1) as u128)).collect();
    let mut cw_e = vec![Elem::<Gf16>::ZERO; n];
    let mut cw_d = vec![Elem::<Gf16>::ZERO; n];
    let mut out_e = vec![Elem::<Gf16>::ZERO; n];
    let mut out_d = vec![Elem::<Gf16>::ZERO; n];
    e_basis
        .encode_into(&msg_e, &mut cw_e, &mut eb_ws)
        .expect("warm e");
    e_basis_bin
        .encode_into(&msg_e, &mut out_e, &mut ebb_ws)
        .expect("warm eb");
    e_apery_bin
        .encode_into(&msg_e, &mut out_e, &mut eab_ws)
        .expect("warm ea");
    d_basis
        .encode_into(&msg_d, &mut cw_d, &mut db_ws)
        .expect("warm d");

    let mut rx_e = cw_e.clone();
    rx_e[1] += e(5);
    rx_e[10] += e(9);
    let mut rx_d = cw_d.clone();
    rx_d[2] += e(3);
    rx_d[11] += e(7);

    let mut packed_e = vec![0u8; n * Gf16::BYTES];
    let mut packed_d = vec![0u8; n * Gf16::BYTES];
    ops::pack::<Gf16>(&mut packed_e, &rx_e);
    ops::pack::<Gf16>(&mut packed_d, &rx_d);
    let packed_e_orig = packed_e.clone();
    let packed_d_orig = packed_d.clone();

    // Warm all curve paths (including erasures + 2 rounds of GS/KV ping-pong buffers).
    e_ecp
        .decode_packed_into(&mut packed_e, &mut e_ecp_ws)
        .expect("warm eecp");
    d_ecp
        .decode_packed_into(&mut packed_d, &mut d_ecp_ws)
        .expect("warm decp");
    e_ecp
        .decode_into(&rx_e, &[0], &mut out_e, &mut e_ecp_ws)
        .expect("warm eecp t");
    d_ecp
        .decode_into(&rx_d, &[0], &mut out_d, &mut d_ecp_ws)
        .expect("warm decp t");
    packed_e.copy_from_slice(&packed_e_orig);
    packed_d.copy_from_slice(&packed_d_orig);
    e_fr.decode_packed_into(&mut packed_e, &mut e_fr_ws)
        .expect("warm efr");
    d_fr.decode_packed_into(&mut packed_d, &mut d_fr_ws)
        .expect("warm dfr");
    e_fr.decode_into(&rx_e, &[0], &mut out_e, &mut e_fr_ws)
        .expect("warm efr t");
    d_fr.decode_into(&rx_d, &[0], &mut out_d, &mut d_fr_ws)
        .expect("warm dfr t");

    // Warm curve GS & KV on Hermitian GF(4) (n = 8, g = 1, m = 3 -> k = 3, d* = 5)
    let h4 = hermitian_evaluation::<Gf4>(3, lim).expect("h4");
    let gs4 = GsDecoder::for_evaluation_binary(h4.clone(), 2, lim).expect("gs4");
    let mut gs4_ws = gs4.workspace().expect("gs4ws");
    let mut gs4_out = gs4.candidate_list().expect("gs4out");
    let kv4 = KvDecoder::for_evaluation_binary(
        h4.clone(),
        KvConfig::new(KvBudget::Cost(24), KvAssignment::ProportionalFill),
        lim,
    )
    .expect("kv4");
    let mut kv4_ws = kv4.workspace().expect("kv4ws");
    let mut kv4_out = kv4.candidate_list().expect("kv4out");
    let h4_enc = h4.basis_encoder().expect("h4enc");
    let mut h4_ews = h4_enc.encoder_workspace().expect("h4ews");
    let mut cw4 = vec![Elem::<Gf4>::ZERO; 8];
    h4_enc
        .encode_into(&[e(1), e(2), e(3)], &mut cw4, &mut h4_ews)
        .expect("cw4");
    let mut rx4_a = cw4.clone();
    rx4_a[0] += e(1);
    rx4_a[3] += e(2);
    let mut rx4_b = cw4.clone();
    rx4_b[1] += e(2);
    rx4_b[6] += e(3);
    // Warm multiple diverse frames so poly-ring root-finding scratch hits its high-water mark.
    for _ in 0..4 {
        gs4.decode_into(&rx4_a, &mut gs4_ws, &mut gs4_out)
            .expect("warm gs4 a");
        gs4.decode_into(&rx4_b, &mut gs4_ws, &mut gs4_out)
            .expect("warm gs4 b");
        gs4.decode_erasures_into(&rx4_a, &[0], &mut gs4_ws, &mut gs4_out)
            .expect("warm gs4 er");
    }
    let mut raw4 = vec![-5.0f32; 8 * 4];
    for (i, &sym) in cw4.iter().enumerate() {
        raw4[i * 4 + (sym.to_index() as usize)] = -0.05;
    }
    let sl4 = QarySlab::<Gf4>::from_log_likelihoods(&raw4).expect("sl4");
    for _ in 0..4 {
        kv4.decode_into(sl4.as_view(), &mut kv4_ws, &mut kv4_out)
            .expect("warm kv4");
    }

    let mut offsets4 = vec![0usize];
    let mut entries4 = Vec::new();
    let mut omitted4 = Vec::new();
    for (i, &sym) in cw4.iter().enumerate() {
        entries4.push(SparseSymbol {
            symbol: sym,
            log_likelihood: 0.0,
        });
        let alt = if sym == e::<Gf4>(((i as u128) + 1) % 4) {
            e::<Gf4>(((i as u128) + 2) % 4)
        } else {
            e::<Gf4>(((i as u128) + 1) % 4)
        };
        entries4.push(SparseSymbol {
            symbol: alt,
            log_likelihood: -5.0,
        });
        offsets4.push(entries4.len());
        omitted4.push(Omitted::Background(-6.0));
    }
    let sv4 = SparseView::new(&offsets4, &entries4, &omitted4).expect("sv4");
    for _ in 0..4 {
        kv4.decode_sparse_into(sv4, &mut kv4_ws, &mut kv4_out)
            .expect("warm kv4 sparse");
    }

    // Warm binary FFT encoders on Hermitian over GF(64) (n = 512, m = 256).
    warm_field::<Gf64>();
    let eval64 = hermitian_evaluation::<Gf64>(256, lim).expect("herm64");
    let e64_basis_bin = eval64.basis_encoder_binary().expect("e64bb");
    let mut e64bb_ws = e64_basis_bin.encoder_workspace().expect("e64bbws");
    let e64_apery_bin = eval64.apery_encoder_binary(lim).expect("e64ab");
    let mut e64ab_ws = e64_apery_bin.encoder_workspace().expect("e64abws");
    let msg64: Vec<Elem<Gf64>> = (0..eval64.dimension())
        .map(|i| e(((i % 63) + 1) as u128))
        .collect();
    let mut out64 = vec![Elem::<Gf64>::ZERO; eval64.length()];
    e64_basis_bin
        .encode_into(&msg64, &mut out64, &mut e64bb_ws)
        .expect("warm e64bb");
    e64_apery_bin
        .encode_into(&msg64, &mut out64, &mut e64ab_ws)
        .expect("warm e64ab");

    assert_eq!(
        count_global_allocs(&guard, || {
            e_basis
                .encode_into(&msg_e, &mut cw_e, &mut eb_ws)
                .expect("eb");
            e_basis_bin
                .encode_into(&msg_e, &mut out_e, &mut ebb_ws)
                .expect("ebb");
            e_apery
                .encode_into(&msg_e, &mut out_e, &mut ea_ws)
                .expect("ea");
            e_apery_bin
                .encode_into(&msg_e, &mut out_e, &mut eab_ws)
                .expect("eab");
            e64_basis_bin
                .encode_into(&msg64, &mut out64, &mut e64bb_ws)
                .expect("e64bb");
            e64_apery_bin
                .encode_into(&msg64, &mut out64, &mut e64ab_ws)
                .expect("e64ab");
            e_sys
                .encode_into(&msg_e, &mut out_e, &mut es_ws)
                .expect("es");
            d_basis
                .encode_into(&msg_d, &mut cw_d, &mut db_ws)
                .expect("db");
            d_sys
                .encode_into(&msg_d, &mut out_d, &mut ds_ws)
                .expect("ds");

            assert!(eval.contains(&cw_e, &mut e_mem_ws).expect("emem"));
            eval.syndrome_into(&cw_e, &mut e_syn, &mut e_syn_ws)
                .expect("esyn");
            assert!(diff.contains(&cw_d, &mut d_mem_ws).expect("dmem"));
            diff.syndrome_into(&cw_d, &mut d_syn, &mut d_syn_ws)
                .expect("dsyn");

            e_plan
                .recover_into(&cw_e, &mut out_e, &mut ep_ws)
                .expect("ep");
            d_plan
                .recover_into(&cw_d, &mut out_d, &mut dp_ws)
                .expect("dp");
        }),
        0,
        "Curve encode/membership/syndrome/recovery allocated"
    );
    assert_eq!(
        count_global_allocs(&guard, || {
            packed_e.copy_from_slice(&packed_e_orig);
            packed_d.copy_from_slice(&packed_d_orig);
            e_ecp
                .decode_packed_into(&mut packed_e, &mut e_ecp_ws)
                .expect("eecp");
            d_ecp
                .decode_packed_into(&mut packed_d, &mut d_ecp_ws)
                .expect("decp");
            e_ecp
                .decode_into(&rx_e, &[0], &mut out_e, &mut e_ecp_ws)
                .expect("eecp t");
            d_ecp
                .decode_into(&rx_d, &[0], &mut out_d, &mut d_ecp_ws)
                .expect("decp t");
        }),
        0,
        "Curve ECP decode allocated"
    );
    assert_eq!(
        count_global_allocs(&guard, || {
            packed_e.copy_from_slice(&packed_e_orig);
            packed_d.copy_from_slice(&packed_d_orig);
            e_fr.decode_packed_into(&mut packed_e, &mut e_fr_ws)
                .expect("efr");
            d_fr.decode_packed_into(&mut packed_d, &mut d_fr_ws)
                .expect("dfr");
            e_fr.decode_into(&rx_e, &[0], &mut out_e, &mut e_fr_ws)
                .expect("efr t");
            d_fr.decode_into(&rx_d, &[0], &mut out_d, &mut d_fr_ws)
                .expect("dfr t");
        }),
        0,
        "Curve Feng-Rao decode allocated"
    );
    assert_eq!(
        count_global_allocs(&guard, || {
            gs4.decode_into(&rx4_a, &mut gs4_ws, &mut gs4_out)
                .expect("gs4");
            gs4.decode_erasures_into(&rx4_a, &[0], &mut gs4_ws, &mut gs4_out)
                .expect("gs4 er");
        }),
        0,
        "Curve GS decode allocated"
    );
    assert_eq!(
        count_global_allocs(&guard, || {
            kv4.decode_into(sl4.as_view(), &mut kv4_ws, &mut kv4_out)
                .expect("kv4");
            kv4.decode_sparse_into(sv4, &mut kv4_ws, &mut kv4_out)
                .expect("kv4 sparse");
        }),
        0,
        "Curve KV dense/sparse decode allocated"
    );
}
