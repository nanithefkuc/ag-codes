//! Named one-point algebraic geometry code constructors (`curve`).
//!
//! Provides generic one-point constructors over any [`funcfield::curves::Curve`]
//! carrying a canonical distinguished rational pole, plus pure-forwarder
//! flagship constructors for Hermitian, Norm–Trace, and Suzuki codes.
//!
//! Canonical `X7` one-point support consists of every rational place returned by
//! `curve.field().rational_places(limits)` strictly distinct from the
//! distinguished pole, in `funcfield`'s canonical `PlaceKey` ascending order.

use alloc::vec::Vec;

use fgf::FieldBuffer;
use funcfield::curves::{Curve, hermitian, norm_trace, suzuki};
use funcfield::place::RationalPlace;

use crate::code::{DifferentialCode, EvaluationCode};
use crate::error::{Error, map_funcfield_error};
use crate::params::Limits;

fn canonical_one_point_places<F: FieldBuffer>(
    curve: &Curve<F>,
    limits: Limits,
) -> Result<(Vec<RationalPlace<F>>, RationalPlace<F>), Error> {
    let pole = curve
        .distinguished_pole()
        .ok_or(Error::MissingDistinguishedPole)?
        .clone();
    let ff_limits = limits.to_funcfield_limits();
    let all = curve
        .field()
        .rational_places(ff_limits)
        .map_err(map_funcfield_error)?;
    let support: Vec<RationalPlace<F>> =
        all.into_iter().filter(|p| p.key() != pole.key()).collect();
    Ok((support, pole))
}

/// Construct the canonical one-point primal evaluation code
/// `C_L(D, degree * P_inf)` on `curve`.
///
/// # Errors
///
/// Returns [`Error::MissingDistinguishedPole`] if `curve.distinguished_pole()`
/// is `None`, or resource / support errors under `limits`.
pub fn one_point_on_curve_evaluation<F: FieldBuffer>(
    curve: &Curve<F>,
    degree: usize,
    limits: Limits,
) -> Result<EvaluationCode<F>, Error> {
    let (places, pole) = canonical_one_point_places(curve, limits)?;
    EvaluationCode::one_point(curve.field(), places, pole, degree, limits)
}

/// Construct the canonical one-point dual differential code
/// `C_Ω(D, degree * P_inf)` on `curve` (lazy Apéry construction).
///
/// # Errors
///
/// Returns [`Error::MissingDistinguishedPole`] if `curve.distinguished_pole()`
/// is `None`, or resource / support errors under `limits`.
pub fn one_point_on_curve_differential<F: FieldBuffer>(
    curve: &Curve<F>,
    degree: usize,
    limits: Limits,
) -> Result<DifferentialCode<F>, Error> {
    let (places, pole) = canonical_one_point_places(curve, limits)?;
    DifferentialCode::one_point(curve.field(), places, pole, degree, limits)
}

/// Construct the canonical one-point Hermitian evaluation code
/// `C_L(D, degree * P_inf)` over `F_{q^2}` (`n = q^3`, `g = q(q - 1) / 2`).
///
/// # Errors
///
/// Returns [`Error::UnsupportedGeometry`] if `F::DEGREE` is odd, or resource
/// errors under `limits`.
pub fn hermitian_evaluation<F: FieldBuffer>(
    degree: usize,
    limits: Limits,
) -> Result<EvaluationCode<F>, Error> {
    let curve = hermitian::<F>(limits.to_funcfield_limits()).map_err(map_funcfield_error)?;
    one_point_on_curve_evaluation(&curve, degree, limits)
}

/// Construct the canonical one-point Hermitian differential code
/// `C_Ω(D, degree * P_inf)` over `F_{q^2}` (`n = q^3`, `g = q(q - 1) / 2`).
///
/// # Errors
///
/// Returns [`Error::UnsupportedGeometry`] if `F::DEGREE` is odd, or resource
/// errors under `limits`.
pub fn hermitian_differential<F: FieldBuffer>(
    degree: usize,
    limits: Limits,
) -> Result<DifferentialCode<F>, Error> {
    let curve = hermitian::<F>(limits.to_funcfield_limits()).map_err(map_funcfield_error)?;
    one_point_on_curve_differential(&curve, degree, limits)
}

/// Construct the canonical one-point Norm–Trace evaluation code
/// `C_L(D, degree * P_inf)` over `F_{q^r}` (`r >= 2`, `r | F::DEGREE`).
///
/// # Errors
///
/// Returns [`Error::UnsupportedGeometry`] if `r` is invalid for `F`, or
/// resource errors under `limits`.
pub fn norm_trace_evaluation<F: FieldBuffer>(
    r: usize,
    degree: usize,
    limits: Limits,
) -> Result<EvaluationCode<F>, Error> {
    let curve = norm_trace::<F>(r, limits.to_funcfield_limits()).map_err(map_funcfield_error)?;
    one_point_on_curve_evaluation(&curve, degree, limits)
}

/// Construct the canonical one-point Norm–Trace differential code
/// `C_Ω(D, degree * P_inf)` over `F_{q^r}` (`r >= 2`, `r | F::DEGREE`).
///
/// # Errors
///
/// Returns [`Error::UnsupportedGeometry`] if `r` is invalid for `F`, or
/// resource errors under `limits`.
pub fn norm_trace_differential<F: FieldBuffer>(
    r: usize,
    degree: usize,
    limits: Limits,
) -> Result<DifferentialCode<F>, Error> {
    let curve = norm_trace::<F>(r, limits.to_funcfield_limits()).map_err(map_funcfield_error)?;
    one_point_on_curve_differential(&curve, degree, limits)
}

/// Construct the canonical one-point Suzuki evaluation code
/// `C_L(D, degree * P_inf)` over `F_{2^{2m+1}}` (`m >= 1`).
///
/// # Errors
///
/// Returns [`Error::UnsupportedGeometry`] if `F` is not a binary field of odd
/// degree `>= 3`, or resource errors under `limits`.
pub fn suzuki_evaluation<F: FieldBuffer>(
    degree: usize,
    limits: Limits,
) -> Result<EvaluationCode<F>, Error> {
    let curve = suzuki::<F>(limits.to_funcfield_limits()).map_err(map_funcfield_error)?;
    one_point_on_curve_evaluation(&curve, degree, limits)
}

/// Construct the canonical one-point Suzuki differential code
/// `C_Ω(D, degree * P_inf)` over `F_{2^{2m+1}}` (`m >= 1`).
///
/// # Errors
///
/// Returns [`Error::UnsupportedGeometry`] if `F` is not a binary field of odd
/// degree `>= 3`, or resource errors under `limits`.
pub fn suzuki_differential<F: FieldBuffer>(
    degree: usize,
    limits: Limits,
) -> Result<DifferentialCode<F>, Error> {
    let curve = suzuki::<F>(limits.to_funcfield_limits()).map_err(map_funcfield_error)?;
    one_point_on_curve_differential(&curve, degree, limits)
}
