//! Differential bit-exactness (`X7`), fallback, and `E3` contract tests for
//! binary Hermitian fibre-wise additive FFT encoding (`curve`).

#![cfg(feature = "curve")]
#![forbid(unsafe_code)]
#![warn(clippy::pedantic)]
#![allow(
    clippy::similar_names,
    clippy::many_single_char_names,
    clippy::too_many_lines,
    clippy::cast_possible_truncation
)]

use std::panic::{AssertUnwindSafe, RefUnwindSafe, UnwindSafe, catch_unwind};

use ag_codes::code::EvaluationCode;
use ag_codes::construction::{hermitian_evaluation, norm_trace_evaluation, suzuki_evaluation};
use ag_codes::encode::{AperyEncoder, BasisEncoder, EncodeWorkspace};
use ag_codes::error::Error;
use ag_codes::params::Limits;
use fgf::binary::{AES, Polynomial as BinaryPoly};
use fgf::{Elem, Field, FieldBuffer, FieldElem, FiniteField};
use funcfield::divisor::Divisor;
use funcfield::field::{FunctionField, SimpleExtension};
use linear_code::code::{Closure, Code, Dimension, Encoder};
use poly_ring::poly::{BivariatePolynomial, Polynomial};

type Gf4 = FiniteField<2, 2, BinaryPoly<0x7>>;
type Gf8 = FiniteField<2, 3, BinaryPoly<0xB>>;
type Gf16 = FiniteField<2, 4, BinaryPoly<0x13>>;
type Gf64 = FiniteField<2, 6, BinaryPoly<0x43>>;
type Gf256 = FiniteField<2, 8, BinaryPoly<AES>>;

fn e<F: FieldBuffer>(idx: u128) -> Elem<F> {
    Elem::<F>::from_index(idx).expect("valid field index")
}

fn sample_message<F: FieldBuffer>(k: usize, seed: usize) -> Vec<Elem<F>> {
    let order = <F as Field>::ORDER;
    (0..k)
        .map(|i| {
            let v = ((i * 37 + seed * 13 + 5) as u128) % (order - 1) + 1;
            if i % 7 == 3 { Elem::<F>::ZERO } else { e(v) }
        })
        .collect()
}

fn assert_basis_and_apery_match<F: fgf::binary::BinaryField + FieldBuffer>(
    eval: &EvaluationCode<F>,
    lim: Limits,
    check_apery: bool,
) {
    let n = eval.length();
    let k = eval.dimension();

    let dense_b = eval.basis_encoder().expect("dense basis encoder");
    let mut dense_b_ws = dense_b.encoder_workspace().expect("dense basis ws");
    let bin_b = eval.basis_encoder_binary().expect("binary basis encoder");
    let mut bin_b_ws = bin_b.encoder_workspace().expect("binary basis ws");

    let mut cw_dense = vec![Elem::<F>::ZERO; n];
    let mut cw_bin = vec![Elem::<F>::ZERO; n];
    for seed in 0..3 {
        let msg = sample_message::<F>(k, seed);
        dense_b
            .encode_into(&msg, &mut cw_dense, &mut dense_b_ws)
            .expect("dense encode");
        bin_b
            .encode_into(&msg, &mut cw_bin, &mut bin_b_ws)
            .expect("binary encode");
        assert_eq!(
            cw_bin, cw_dense,
            "basis mismatch for n={n} k={k} seed={seed}"
        );
    }

    // Zero message always encodes to zero codeword.
    let zero_msg = vec![Elem::<F>::ZERO; k];
    bin_b
        .encode_into(&zero_msg, &mut cw_bin, &mut bin_b_ws)
        .expect("binary zero encode");
    assert!(cw_bin.iter().all(|&x| x.is_zero()));

    if check_apery {
        let dense_a = eval.apery_encoder(lim).expect("dense apery encoder");
        let mut dense_a_ws = dense_a.encoder_workspace().expect("dense apery ws");
        let bin_a = eval
            .apery_encoder_binary(lim)
            .expect("binary apery encoder");
        let mut bin_a_ws = bin_a.encoder_workspace().expect("binary apery ws");
        assert_eq!(
            bin_a.independent_apery_indices(),
            dense_a.independent_apery_indices()
        );
        for seed in 0..3 {
            let msg = sample_message::<F>(k, seed + 10);
            dense_a
                .encode_into(&msg, &mut cw_dense, &mut dense_a_ws)
                .expect("dense apery encode");
            bin_a
                .encode_into(&msg, &mut cw_bin, &mut bin_a_ws)
                .expect("binary apery encode");
            assert_eq!(
                cw_bin, cw_dense,
                "apery mismatch for n={n} k={k} seed={seed}"
            );
        }
    }
}

#[test]
fn encoder_and_workspace_preserve_auto_traits() {
    fn check<T: Send + Sync + Unpin + UnwindSafe + RefUnwindSafe>() {}
    check::<BasisEncoder<'_, EvaluationCode<Gf16>>>();
    check::<AperyEncoder<'_, Gf16>>();
    check::<EncodeWorkspace<Gf16>>();
    check::<BasisEncoder<'_, EvaluationCode<Gf256>>>();
    check::<AperyEncoder<'_, Gf256>>();
    check::<EncodeWorkspace<Gf256>>();
}

#[test]
fn hermitian_gf4_sub_crossover_fallback() {
    let lim = Limits::default();
    for m in [0, 3, 5, 8, 10] {
        let eval = hermitian_evaluation::<Gf4>(m, lim).expect("herm gf4");
        assert_basis_and_apery_match(&eval, lim, true);
    }
}

#[test]
fn hermitian_gf16_full_spectrum_and_reduction() {
    let lim = Limits::default();
    // Covers:
    // - m = 0 (D_x = 1, J = 1)
    // - m = 4 (J = 1, D_x = 2)
    // - m = 5 (J = 2, D_x = 2)
    // - m = 10 (J = 3, D_x = 3)
    // - m = 24 (k = 19)
    // - m = 63 (injective boundary)
    // - m = 64, 70, 80 (non-injective r >= q^3, i_r >= q^2 reduction)
    for m in [0, 4, 5, 10, 24, 63, 64, 70, 80] {
        let eval = hermitian_evaluation::<Gf16>(m, lim).expect("herm gf16");
        assert_basis_and_apery_match(&eval, lim, true);
    }

    // k == 0 negative divisor fallback
    let h16 = hermitian_evaluation::<Gf16>(24, lim).expect("h16");
    let pole = h16.one_point_pole().expect("pole").0.clone();
    let neg_div = Divisor::from_place(pole.as_place().clone(), -1);
    let eval_zero =
        EvaluationCode::new(h16.field(), h16.places().to_vec(), neg_div, lim).expect("ev0");
    assert_eq!(eval_zero.dimension(), 0);
    assert_basis_and_apery_match(&eval_zero, lim, false);
    assert_eq!(
        eval_zero.apery_encoder_binary(lim).unwrap_err(),
        Error::NotOnePoint
    );
}

#[test]
fn hermitian_gf16_punctured_permuted_and_scaled_equation() {
    let lim = Limits::default();
    let eval = hermitian_evaluation::<Gf16>(24, lim).expect("herm gf16");

    // Punctured support skipping index 0..4 (drops coset c = 0 completely) and partial fibres.
    let keep: Vec<usize> = (4..64).filter(|&i| i % 5 != 2).collect();
    let (Closure::Family(punc), _) = eval.puncture(&keep, lim).expect("puncture") else {
        panic!("expected non-trivial punctured code");
    };
    assert_basis_and_apery_match(&punc, lim, true);

    // Permuted full support (non-canonical PlaceKey order).
    let perm: Vec<usize> = (0..64).map(|i| (i * 19 + 7) % 64).collect();
    let (permed, _) = eval.permute(&perm, lim).expect("permute");
    assert_basis_and_apery_match(&permed, lim, true);

    // Non-injective punctured code (Closure::Family: deg(G) = 45 >= n' = 43, k <= 40 < 43).
    let eval_ni = hermitian_evaluation::<Gf16>(45, lim).expect("herm gf16 ni");
    let keep_ni: Vec<usize> = (0..64).filter(|&i| i % 3 != 1).collect();
    let (Closure::Family(punc_ni), _) = eval_ni.puncture(&keep_ni, lim).expect("punc ni") else {
        panic!("expected non-trivial punctured non-injective code");
    };
    assert_basis_and_apery_match(&punc_ni, lim, true);

    // Non-injective punctured code with i_r >= q^2 reduction (m = 70 on n' = 43).
    let places_ni: Vec<_> = keep_ni.iter().map(|&i| eval.places()[i].clone()).collect();
    let pole = eval.one_point_pole().expect("pole").0.clone();
    let punc_ni_red =
        EvaluationCode::one_point(eval.field(), places_ni, pole, 70, lim).expect("punc ni red");
    assert_basis_and_apery_match(&punc_ni_red, lim, true);

    // Scaled Hermitian equation s * (y^4 + y + x^5) with s != 1.
    let s = e::<Gf16>(7);
    let mut x5 = vec![Elem::<Gf16>::ZERO; 6];
    x5[5] = s;
    let mut rows = vec![Polynomial::zero(); 5];
    rows[0] = Polynomial::from_coefficients(&x5).expect("x5");
    rows[1] = Polynomial::constant(s).expect("s1");
    rows[4] = Polynomial::constant(s).expect("s4");
    let eq = BivariatePolynomial::from_y_coefficients(rows);
    let ff_lim = funcfield::params::Limits::default();
    let ff = FunctionField::from(SimpleExtension::new(eq, ff_lim).expect("ext"));
    let pole = ff.infinite_places()[0].as_rational().expect("pole");
    let places: Vec<_> = ff
        .rational_places(ff_lim)
        .expect("places")
        .into_iter()
        .filter(|p| p.key() != pole.key())
        .collect();
    let scaled_eval = EvaluationCode::one_point(&ff, places, pole, 24, lim).expect("scaled");
    assert_basis_and_apery_match(&scaled_eval, lim, true);
}

#[test]
fn non_hermitian_binary_curves_fall_back_cleanly() {
    let lim = Limits::default();
    // Suzuki over GF(2^3) (odd degree, non-Hermitian).
    let suz = suzuki_evaluation::<Gf8>(36, lim).expect("suzuki");
    assert_basis_and_apery_match(&suz, lim, true);

    // Norm-Trace over GF(2^4) with r = 4 (even degree, different equation).
    let nt = norm_trace_evaluation::<Gf16>(4, 24, lim).expect("norm-trace");
    assert_basis_and_apery_match(&nt, lim, true);

    // Non-Hermitian degree-4 simple extension over GF(2^4) with equation y^4 + y + x^5 + x.
    let mut x5x = vec![Elem::<Gf16>::ZERO; 6];
    x5x[1] = Elem::<Gf16>::ONE;
    x5x[5] = Elem::<Gf16>::ONE;
    let mut rows = vec![Polynomial::zero(); 5];
    rows[0] = Polynomial::from_coefficients(&x5x).expect("x5+x");
    rows[1] = Polynomial::one().expect("1");
    rows[4] = Polynomial::one().expect("1");
    let eq = BivariatePolynomial::from_y_coefficients(rows);
    let ff_lim = funcfield::params::Limits::default();
    let ff = FunctionField::from(SimpleExtension::new(eq, ff_lim).expect("ext"));
    let pole = ff.infinite_places()[0].as_rational().expect("pole");
    let places: Vec<_> = ff
        .rational_places(ff_lim)
        .expect("places")
        .into_iter()
        .filter(|p| p.key() != pole.key())
        .collect();
    if !places.is_empty() {
        let other = EvaluationCode::one_point(&ff, places, pole, 12, lim).expect("other");
        assert_basis_and_apery_match(&other, lim, true);
    }
}

#[test]
fn mismatched_workspaces_and_lengths_panic_without_mutating_out() {
    let lim = Limits::default();
    let eval24 = hermitian_evaluation::<Gf16>(24, lim).expect("eval24");
    let eval10 = hermitian_evaluation::<Gf16>(10, lim).expect("eval10");
    let n = eval24.length();
    let k = eval24.dimension();

    let dense_b = eval24.basis_encoder().expect("dense b");
    let mut dense_b_ws = dense_b.encoder_workspace().expect("dense b ws");
    let bin_b = eval24.basis_encoder_binary().expect("bin b");
    let mut bin_b_ws = bin_b.encoder_workspace().expect("bin b ws");
    let bin_b10 = eval10.basis_encoder_binary().expect("bin b10");
    let mut bin_b10_ws = bin_b10.encoder_workspace().expect("bin b10 ws");

    let dense_a = eval24.apery_encoder(lim).expect("dense a");
    let mut dense_a_ws = dense_a.encoder_workspace().expect("dense a ws");
    let bin_a = eval24.apery_encoder_binary(lim).expect("bin a");
    let mut bin_a_ws = bin_a.encoder_workspace().expect("bin a ws");

    let msg = sample_message::<Gf16>(k, 1);
    let sentinel = vec![e::<Gf16>(13); n];

    // Dense ws passed to binary FFT basis encoder.
    let mut out = sentinel.clone();
    let res = catch_unwind(AssertUnwindSafe(|| {
        let _ = bin_b.encode_into(&msg, &mut out, &mut dense_b_ws);
    }));
    assert!(res.is_err());
    assert_eq!(out, sentinel);

    // Binary FFT ws passed to dense basis encoder.
    let mut out = sentinel.clone();
    let res = catch_unwind(AssertUnwindSafe(|| {
        let _ = dense_b.encode_into(&msg, &mut out, &mut bin_b_ws);
    }));
    assert!(res.is_err());
    assert_eq!(out, sentinel);

    // Binary FFT ws from different degree passed to binary FFT basis encoder.
    let mut out = sentinel.clone();
    let res = catch_unwind(AssertUnwindSafe(|| {
        let _ = bin_b.encode_into(&msg, &mut out, &mut bin_b10_ws);
    }));
    assert!(res.is_err());
    assert_eq!(out, sentinel);

    // Dense ws passed to binary FFT apery encoder.
    let mut out = sentinel.clone();
    let res = catch_unwind(AssertUnwindSafe(|| {
        let _ = bin_a.encode_into(&msg, &mut out, &mut dense_a_ws);
    }));
    assert!(res.is_err());
    assert_eq!(out, sentinel);

    // Binary FFT ws passed to dense apery encoder.
    let mut out = sentinel.clone();
    let res = catch_unwind(AssertUnwindSafe(|| {
        let _ = dense_a.encode_into(&msg, &mut out, &mut bin_a_ws);
    }));
    assert!(res.is_err());
    assert_eq!(out, sentinel);

    // Wrong message length and wrong out length.
    let mut out = sentinel.clone();
    let res = catch_unwind(AssertUnwindSafe(|| {
        let _ = bin_b.encode_into(&msg[..k - 1], &mut out, &mut bin_b_ws);
    }));
    assert!(res.is_err());
    assert_eq!(out, sentinel);

    let mut short_out = vec![e::<Gf16>(13); n - 1];
    let res = catch_unwind(AssertUnwindSafe(|| {
        let _ = bin_b.encode_into(&msg, &mut short_out, &mut bin_b_ws);
    }));
    assert!(res.is_err());
    assert_eq!(short_out, vec![e::<Gf16>(13); n - 1]);
}

#[test]
fn hermitian_gf64_and_gf256_match_dense() {
    let lim = Limits::default();
    let h64 = hermitian_evaluation::<Gf64>(256, lim).expect("herm gf64");
    assert_eq!(h64.length(), 512);
    assert_basis_and_apery_match(&h64, lim, true);

    let h256 = hermitian_evaluation::<Gf256>(1024, lim).expect("herm gf256");
    assert_eq!(h256.length(), 4096);
    assert_basis_and_apery_match(&h256, lim, true);
}
