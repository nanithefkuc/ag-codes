//! Algebraic geometry (AG) codes `C_L(D, G)` and `C_Ω(D, G)` over finite fields.
//!
//! `ag-codes` is the Layer 4 algebraic-geometry codec of the `etale` ecosystem
//! (`#![no_std]` + `alloc`, `#![forbid(unsafe_code)]`, Edition 2024, MSRV 1.93,
//! generic over every [`fgf::FieldBuffer`] finite field):
//!
//! - [`rational`] — genus-0 projective-line adaptation [`rational::RationalCode`]
//!   built over `grs-codec` with zero-dimension endpoint support, exact
//!   odd-characteristic duality, coordinate operations, and explicit bridges to
//!   `funcfield::field::RationalField` under feature `curve`.
//! - `code` *(feature `curve`)* — positive-genus and general function-field
//!   codes `code::EvaluationCode` (`C_L(D, G)`), `code::DifferentialCode`
//!   (`C_Ω(D, G) = C_L(D, G)^⊥`), and explicit `code::ResidueRepresentation`
//!   witnesses.
//! - `construction` *(feature `curve`)* — generic one-point curve constructors
//!   and flagship `hermitian`, `norm_trace`, and `suzuki` forwarders with
//!   canonical `X7` place ordering.
//! - [`encode`] — canonical basis, one-point Apéry (`curve`), and ordered
//!   systematic encoders implementing `linear_code::code::Encoder`.
//! - [`recover`] — checked erasure recovery plans up to full surviving rank.
//! - [`decode`] — bounded-distance unique decoding (`RationalCode` delegates to
//!   `grs-codec`; under `curve`, explicit `decode::EcpDecoder` and
//!   `decode::FengRaoDecoder` with typed, packed, sequential, and optional
//!   `parallel` batch APIs).
//! - [`list`] — hard-decision Guruswami–Sudan ([`list::GsDecoder`]) and
//!   soft-decision Kötter–Vardy ([`list::KvDecoder`]) list decoding across both
//!   genus 0 and positive-genus curves.
//! - [`params`] and [`error`] — resource ceiling configuration and typed error
//!   classification (`A3`).
//!
//! Every stable item has one canonical module path; there are no root
//! re-exports (`A1`).
//!
//! # Example
//!
//! ```
//! use ag_codes::rational::RationalCode;
//! use fgf::binary::{AES, Polynomial as BinaryPoly};
//! use fgf::{Elem, FieldElem, FiniteField};
//! use linear_code::code::Encoder;
//! use linear_code::decode::UniqueDecoder;
//!
//! type Gf256 = FiniteField<2, 8, BinaryPoly<AES>>;
//!
//! let code = RationalCode::<Gf256>::indexed(15, 7, true)?;
//! let enc = code.basis_encoder();
//! let mut ews = enc.encoder_workspace()?;
//! let msg: Vec<Elem<Gf256>> = (1..=7u128)
//!     .map(|i| Elem::<Gf256>::from_index(i).unwrap())
//!     .collect();
//! let mut cw = vec![Elem::<Gf256>::ZERO; 15];
//! enc.encode_into(&msg, &mut cw, &mut ews)?;
//!
//! let mut rx = cw.clone();
//! rx[0] += Elem::<Gf256>::ONE;
//! rx[7] += Elem::<Gf256>::from_index(5).unwrap();
//! let mut uws = code.decode_workspace()?;
//! let mut out = vec![Elem::<Gf256>::ZERO; 15];
//! let rep = code.decode_into(&rx, &[], &mut out, &mut uws)?;
//! assert_eq!(rep.unflagged_errors(), 2);
//! assert_eq!(out, cw);
//! # Ok::<(), ag_codes::error::Error>(())
//! ```

#![cfg_attr(not(feature = "std"), no_std)]
#![forbid(unsafe_code)]
#![warn(missing_docs, missing_debug_implementations)]
#![warn(clippy::pedantic)]
#![allow(
    clippy::cast_possible_truncation,
    clippy::module_name_repetitions,
    clippy::similar_names,
    clippy::too_many_arguments
)]
#![cfg_attr(docsrs, feature(doc_cfg))]

extern crate alloc;
#[cfg(feature = "std")]
extern crate std;

mod geometry;
#[cfg(feature = "curve")]
mod matrix_util;

#[cfg(feature = "curve")]
#[cfg_attr(docsrs, doc(cfg(feature = "curve")))]
pub mod code;
#[cfg(feature = "curve")]
#[cfg_attr(docsrs, doc(cfg(feature = "curve")))]
pub mod construction;
pub mod decode;
pub mod encode;
pub mod error;
pub mod list;
pub mod params;
pub mod rational;
pub mod recover;
