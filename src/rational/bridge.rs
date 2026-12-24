//! Explicit conversion bridge [`RationalBridge`] between genus-0
//! [`RationalCode`] and `funcfield::field::RationalField` [`EvaluationCode`]
//! preserving column multipliers and invertible message-basis conversions.

use alloc::vec;
use alloc::vec::Vec;
use core::fmt;

use fgf::{Elem, FieldBuffer, FieldElem, ops};
use funcfield::divisor::Divisor;
use funcfield::field::RationalField;
use funcfield::function::RationalFunction;
use funcfield::place::PlaceValue;
use gfm::dense::Matrix;
use grs_codec::code::ProjectivePoint;
use linear_code::code::{Code, Dimension};
use poly_ring::poly::Polynomial;

use crate::code::EvaluationCode;
use crate::error::{Error, map_funcfield_error, map_poly_alloc_error};
use crate::matrix_util::{
    invert_square, multiply_matrices, restrict_cols, row_vec_mul_matrix_into, zeros_matrix,
};
use crate::params::Limits;
use crate::rational::RationalCode;

/// Explicit isomorphism between a genus-0 [`RationalCode`] and a
/// `funcfield::field::RationalField` [`EvaluationCode`].
///
/// Records both:
/// - nonzero column multipliers `multipliers()` such that every codeword pair
///   satisfies `c_rational[i] == multipliers()[i] * c_eval[i]`, and
/// - invertible `k × k` change-of-basis matrices between the canonical
///   `EvaluationCode` basis and the `RationalCode` polynomial-coefficient basis
///   (`m_rational = m_eval * eval_to_rational_basis`,
///   `m_eval = m_rational * rational_to_eval_basis`).
#[derive(Clone)]
pub struct RationalBridge<F: FieldBuffer> {
    rational: RationalCode<F>,
    evaluation: EvaluationCode<F>,
    multipliers: Vec<Elem<F>>,
    eval_to_rational: Matrix<F>,
    rational_to_eval: Matrix<F>,
}

impl<F: FieldBuffer> fmt::Debug for RationalBridge<F> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RationalBridge")
            .field("length", &self.rational.length())
            .field("dimension", &self.rational.dimension())
            .finish_non_exhaustive()
    }
}

impl<F: FieldBuffer> RationalBridge<F> {
    /// Genus-0 [`RationalCode`] side of this bridge.
    #[inline]
    #[must_use]
    pub const fn rational_code(&self) -> &RationalCode<F> {
        &self.rational
    }

    /// `RationalField` [`EvaluationCode`] side of this bridge.
    #[inline]
    #[must_use]
    pub const fn evaluation_code(&self) -> &EvaluationCode<F> {
        &self.evaluation
    }

    /// Column multipliers `s_i ∈ Fq^×` satisfying
    /// `c_rational[i] == s_i * c_eval[i]` for corresponding messages.
    #[inline]
    #[must_use]
    pub fn multipliers(&self) -> &[Elem<F>] {
        &self.multipliers
    }

    /// `k × k` invertible matrix mapping canonical `EvaluationCode` messages
    /// (row vectors) to `RationalCode` polynomial-coefficient messages.
    #[inline]
    #[must_use]
    pub const fn eval_to_rational_basis(&self) -> &Matrix<F> {
        &self.eval_to_rational
    }

    /// `k × k` invertible matrix mapping `RationalCode` polynomial-coefficient
    /// messages (row vectors) to canonical `EvaluationCode` messages.
    #[inline]
    #[must_use]
    pub const fn rational_to_eval_basis(&self) -> &Matrix<F> {
        &self.rational_to_eval
    }

    /// Map a canonical `EvaluationCode` message into the corresponding
    /// `RationalCode` polynomial-coefficient message.
    ///
    /// # Panics
    ///
    /// Panics if either slice length disagrees with `dimension()` (`E3`).
    #[track_caller]
    pub fn map_eval_message_into(&self, eval_msg: &[Elem<F>], out_rational_msg: &mut [Elem<F>]) {
        let k = self.rational.dimension();
        assert_eq!(
            eval_msg.len(),
            k,
            "RationalBridge::map_eval_message_into: input length {} != dimension {k}",
            eval_msg.len()
        );
        assert_eq!(
            out_rational_msg.len(),
            k,
            "RationalBridge::map_eval_message_into: output length {} != dimension {k}",
            out_rational_msg.len()
        );
        row_vec_mul_matrix_into(eval_msg, &self.eval_to_rational, out_rational_msg);
    }

    /// Map a `RationalCode` polynomial-coefficient message into the
    /// corresponding canonical `EvaluationCode` message.
    ///
    /// # Panics
    ///
    /// Panics if either slice length disagrees with `dimension()` (`E3`).
    #[track_caller]
    pub fn map_rational_message_into(
        &self,
        rational_msg: &[Elem<F>],
        out_eval_msg: &mut [Elem<F>],
    ) {
        let k = self.rational.dimension();
        assert_eq!(
            rational_msg.len(),
            k,
            "RationalBridge::map_rational_message_into: input length {} != dimension {k}",
            rational_msg.len()
        );
        assert_eq!(
            out_eval_msg.len(),
            k,
            "RationalBridge::map_rational_message_into: output length {} != dimension {k}",
            out_eval_msg.len()
        );
        row_vec_mul_matrix_into(rational_msg, &self.rational_to_eval, out_eval_msg);
    }

    /// Build the exact `RationalBridge` from a `RationalField` [`EvaluationCode`].
    pub(crate) fn from_evaluation(
        eval_code: &EvaluationCode<F>,
        limits: Limits,
    ) -> Result<Self, Error> {
        let Some(rf) = eval_code.field().as_rational() else {
            return Err(Error::UnsupportedGeometry {
                reason: "to_rational_code requires a funcfield::field::RationalField",
            });
        };
        let n = eval_code.length();
        let k = eval_code.dimension();
        let ff_limits = limits.to_funcfield_limits();

        let mut points = Vec::with_capacity(n);
        for p in eval_code.places() {
            if let Some(alpha) = p.x_coordinate() {
                points.push(ProjectivePoint::Finite(alpha));
            } else {
                points.push(ProjectivePoint::Infinity);
            }
        }

        if k == 0 {
            let rat = RationalCode::ordinary(points, 0)?;
            let id = zeros_matrix(0, 0, "empty bridge basis")?;
            return Ok(Self {
                rational: rat,
                evaluation: eval_code.clone(),
                multipliers: vec![Elem::<F>::ONE; n],
                eval_to_rational: id.clone(),
                rational_to_eval: id,
            });
        }

        // Compute the rational scaling function `h ∈ L(G - deg(G) * P_inf)` (degree 0 => dim 1)
        // when `0 <= deg(G) < n`, or unit multipliers when `k == n` (full space).
        let deg_g = eval_code.divisor_degree();
        let rat_multipliers = if k == n {
            vec![Elem::<F>::ONE; n]
        } else {
            let p_inf = rf.infinite_place();
            let shift_div = eval_code
                .divisor()
                .sub(&Divisor::from_place(p_inf.as_place().clone(), deg_g))
                .map_err(map_funcfield_error)?;
            let h_space = eval_code
                .field()
                .riemann_roch_space(&shift_div, ff_limits)
                .map_err(map_funcfield_error)?;
            let h_fn = h_space.basis_function(0);
            let h_rat = h_fn.as_rational().ok_or(Error::UpstreamFailure {
                reason: "RationalField element lacked RationalFunction representation",
            })?;
            let deg_u = usize::try_from(deg_g).map_err(|_| Error::GeometryOverflow {
                resource: "genus-0 divisor degree",
            })?;
            let mut mults = Vec::with_capacity(n);
            for p in eval_code.places() {
                if p.is_finite() {
                    match h_fn.evaluate_rational(p).map_err(map_funcfield_error)? {
                        PlaceValue::Finite(v) if !v.is_zero() => mults.push(v),
                        _ => {
                            return Err(Error::UpstreamFailure {
                                reason: "rational weight vanished or had pole at support place",
                            });
                        }
                    }
                } else {
                    // At infinity, v_inf = lim_{x -> inf} h(x) * x^{deg(G)}.
                    let num = h_rat.numerator();
                    let den = h_rat.denominator();
                    let num_deg = num.degree().unwrap_or(0);
                    let den_deg = den.degree().unwrap_or(0);
                    debug_assert_eq!(num_deg + deg_u, den_deg);
                    let lead_num = num.coefficient(num_deg);
                    let lead_den = den.coefficient(den_deg);
                    mults.push(lead_num / lead_den);
                }
            }
            mults
        };

        let rat = RationalCode::new(points, rat_multipliers, k)?;
        let scales = vec![Elem::<F>::ONE; n];
        let (eval_to_rational, rational_to_eval) =
            compute_bridge_basis_change(&rat, eval_code, &scales)?;

        Ok(Self {
            rational: rat,
            evaluation: eval_code.clone(),
            multipliers: scales,
            eval_to_rational,
            rational_to_eval,
        })
    }

    /// Build the exact `RationalBridge` from a [`RationalCode`] into a
    /// `RationalField` [`EvaluationCode`].
    pub(crate) fn from_rational(rat: &RationalCode<F>, limits: Limits) -> Result<Self, Error> {
        let n = rat.length();
        let k = rat.dimension();
        limits.check_code_length(n)?;
        limits.check_dimension(k)?;
        let rf = RationalField::<F>::new().map_err(map_funcfield_error)?;
        let ff = rf.as_function_field();

        let mut places = Vec::with_capacity(n);
        for &pt in rat.points() {
            match pt {
                ProjectivePoint::Finite(alpha) => {
                    places.push(rf.finite_place(alpha).map_err(map_funcfield_error)?);
                }
                ProjectivePoint::Infinity => {
                    places.push(rf.infinite_place());
                }
            }
        }

        if k == 0 {
            let p_inf = rf.infinite_place();
            let div = if rat.infinity().is_some() {
                // Pick a disjoint negative-degree divisor: if a spare finite point `beta`
                // exists, `-P_beta` suffices; otherwise negate the degree-q divisor of
                // `1 + x^q - x`, which is disjoint from every rational point of P^1(Fq).
                if let Some(beta) = find_spare_beta_for_bridge(rat.points()) {
                    let p_beta = rf.finite_place(beta).map_err(map_funcfield_error)?;
                    Divisor::from_place(p_beta.as_place().clone(), -1)
                } else {
                    disjoint_negative_divisor(&rf, limits)?
                }
            } else {
                Divisor::from_place(p_inf.as_place().clone(), -1)
            };
            let eval_code = EvaluationCode::new(&ff, places, div, limits)?;
            let id = zeros_matrix(0, 0, "empty bridge basis")?;
            return Ok(Self {
                rational: rat.clone(),
                evaluation: eval_code,
                multipliers: rat.multipliers().to_vec(),
                eval_to_rational: id.clone(),
                rational_to_eval: id,
            });
        }

        let (divisor, scales) = if rat.infinity().is_none() {
            let p_inf = rf.infinite_place();
            let deg = i64::try_from(k - 1).map_err(|_| Error::GeometryOverflow {
                resource: "bridge divisor degree",
            })?;
            (
                Divisor::from_place(p_inf.as_place().clone(), deg),
                rat.multipliers().to_vec(),
            )
        } else if let Some(beta) = find_spare_beta_for_bridge(rat.points()) {
            // Place P_beta is disjoint from D; G = (k-1)*P_beta has L(G) = (x-beta)^{-(k-1)} * F[x]_{<k}.
            // At finite alpha_i: eval = (alpha_i - beta)^{-(k-1)} f(alpha_i) => scale = v_i * (alpha_i - beta)^{k-1}.
            // At infinity: eval = [x^{k-1}] f => scale = v_inf.
            let p_beta = rf.finite_place(beta).map_err(map_funcfield_error)?;
            let deg_i64 = i64::try_from(k - 1).map_err(|_| Error::GeometryOverflow {
                resource: "bridge divisor degree",
            })?;
            let deg_u128 = (k - 1) as u128;
            let mut scales = Vec::with_capacity(n);
            for (&pt, &v) in rat.points().iter().zip(rat.multipliers()) {
                match pt {
                    ProjectivePoint::Finite(alpha) => {
                        scales.push(v * (alpha - beta).pow(deg_u128));
                    }
                    ProjectivePoint::Infinity => scales.push(v),
                }
            }
            (
                Divisor::from_place(p_beta.as_place().clone(), deg_i64),
                scales,
            )
        } else {
            // Full projective support `n == |F| + 1`: support-disjoint principal-shift divisor
            // `h(x) = (1 + z)/(1 + x^d z)` (`z = x^q - x`, `d = k - 1`), `G' = d P_inf - (h)`.
            let div = full_projective_disjoint_divisor(&rf, k, limits)?;
            (div, rat.multipliers().to_vec())
        };

        let eval_code = EvaluationCode::new(&ff, places, divisor, limits)?;
        let (eval_to_rational, rational_to_eval) =
            compute_bridge_basis_change(rat, &eval_code, &scales)?;

        Ok(Self {
            rational: rat.clone(),
            evaluation: eval_code,
            multipliers: scales,
            eval_to_rational,
            rational_to_eval,
        })
    }
}

impl<F: FieldBuffer> RationalCode<F> {
    /// Explicit conversion bridge to a `funcfield::field::RationalField`
    /// [`EvaluationCode`] preserving multipliers and message-basis conversion.
    ///
    /// # Errors
    ///
    /// Returns [`Error::ResourceLimit`], [`Error::GeometryOverflow`], or
    /// [`Error::ReserveFailed`] under `limits`.
    pub fn to_evaluation_code(&self, limits: Limits) -> Result<RationalBridge<F>, Error> {
        RationalBridge::from_rational(self, limits)
    }
}

/// Construct the exact support-disjoint divisor `G' = d * P_inf - (h)` on
/// `RationalField<F>` for full-projective `n == |F| + 1` and `k >= 1` (`d = k - 1`):
///
/// `h(x) = (1 + z) / (1 + x^d z)` where `z = x^q - x`.
///
/// - For every finite `alpha in Fq`, `z(alpha) = 0 => h(alpha) = 1`.
/// - At infinity, `v_inf(h) = d` with leading coefficient `1`.
/// - Therefore `supp(G')` is disjoint from ALL `q + 1` rational points of `P^1(Fq)`,
///   and `L(G') = h * L(d P_inf)` reproduces finite evaluations `f(alpha)` and
///   infinity evaluation `[x^d] f` verbatim!
pub(crate) fn full_projective_disjoint_divisor<F: FieldBuffer>(
    rf: &RationalField<F>,
    dimension: usize,
    limits: Limits,
) -> Result<Divisor<F>, Error> {
    debug_assert!(dimension >= 1);
    let d = dimension - 1;
    let ff = rf.as_function_field();
    if d == 0 {
        return Ok(Divisor::zero(&ff));
    }
    let q = usize::try_from(F::ORDER).map_err(|_| Error::ResourceLimit {
        resource: "full-projective field order",
        required: usize::MAX,
        limit: limits.max_divisor_degree(),
    })?;
    let total_deg = q.checked_add(d).ok_or(Error::GeometryOverflow {
        resource: "full-projective divisor degree",
    })?;
    if total_deg > limits.max_divisor_degree() {
        return Err(Error::ResourceLimit {
            resource: "divisor degree",
            required: total_deg,
            limit: limits.max_divisor_degree(),
        });
    }
    let ff_limits = limits.to_funcfield_limits();

    // num = 1 + (x^q - x) = 1 - x + x^q
    let mut num_coeffs = vec![Elem::<F>::ZERO; q + 1];
    num_coeffs[0] = Elem::<F>::ONE;
    num_coeffs[1] = -Elem::<F>::ONE;
    num_coeffs[q] = Elem::<F>::ONE;
    let num = Polynomial::from_coefficients(&num_coeffs).map_err(map_poly_alloc_error)?;

    // den = 1 + x^d (x^q - x) = 1 - x^{d+1} + x^{d+q}
    let mut den_coeffs = vec![Elem::<F>::ZERO; total_deg + 1];
    den_coeffs[0] = Elem::<F>::ONE;
    den_coeffs[d + 1] = -Elem::<F>::ONE;
    den_coeffs[total_deg] = Elem::<F>::ONE;
    let den = Polynomial::from_coefficients(&den_coeffs).map_err(map_poly_alloc_error)?;

    let h_rat = RationalFunction::new(num, den).map_err(map_funcfield_error)?;
    let h_fn = ff
        .from_rational_function(h_rat)
        .map_err(map_funcfield_error)?;
    let h_div = h_fn
        .principal_divisor(ff_limits)
        .map_err(map_funcfield_error)?;
    let p_inf = rf.infinite_place();
    let d_inf = Divisor::from_place(
        p_inf.as_place().clone(),
        i64::try_from(d).map_err(|_| Error::GeometryOverflow {
            resource: "d * P_inf",
        })?,
    );
    d_inf.sub(&h_div).map_err(map_funcfield_error)
}

fn disjoint_negative_divisor<F: FieldBuffer>(
    rf: &RationalField<F>,
    limits: Limits,
) -> Result<Divisor<F>, Error> {
    let q = usize::try_from(F::ORDER).map_err(|_| Error::ResourceLimit {
        resource: "full-projective field order",
        required: usize::MAX,
        limit: limits.max_divisor_degree(),
    })?;
    let ff = rf.as_function_field();
    let ff_limits = limits.to_funcfield_limits();
    // Polynomial `1 + x^q - x` has NO roots in Fq (evaluates to 1 at every alpha in Fq),
    // so its finite zero divisor `Z` has deg(Z) = q >= 2 and is disjoint from all of P^1(Fq)!
    // Thus `-Z` has degree `-q < 0` and is disjoint from all rational places!
    let mut coeffs = vec![Elem::<F>::ZERO; q + 1];
    coeffs[0] = Elem::<F>::ONE;
    coeffs[1] = -Elem::<F>::ONE;
    coeffs[q] = Elem::<F>::ONE;
    let poly = Polynomial::from_coefficients(&coeffs).map_err(map_poly_alloc_error)?;
    let f_rat = RationalFunction::new(poly, Polynomial::one().map_err(map_poly_alloc_error)?)
        .map_err(map_funcfield_error)?;
    let f_fn = ff
        .from_rational_function(f_rat)
        .map_err(map_funcfield_error)?;
    let div = f_fn
        .principal_divisor(ff_limits)
        .map_err(map_funcfield_error)?;
    let p_inf = rf.infinite_place();
    let q_inf = Divisor::from_place(
        p_inf.as_place().clone(),
        i64::try_from(q).map_err(|_| Error::GeometryOverflow {
            resource: "q * P_inf",
        })?,
    );
    // `div = Z - q * P_inf`, so `-(div + q * P_inf) = -Z` has deg `-q < 0` and zero coeff at P_inf!
    let z = div.add(&q_inf).map_err(map_funcfield_error)?;
    z.neg().map_err(map_funcfield_error)
}

fn find_spare_beta_for_bridge<F: FieldBuffer>(points: &[ProjectivePoint<F>]) -> Option<Elem<F>> {
    let finite_count = points
        .iter()
        .filter(|p| matches!(p, ProjectivePoint::Finite(_)))
        .count();
    if (finite_count as u128) >= F::ORDER {
        return None;
    }
    let mut used: Vec<u128> = points
        .iter()
        .filter_map(|p| match p {
            ProjectivePoint::Finite(x) => Some(x.to_index()),
            ProjectivePoint::Infinity => None,
        })
        .collect();
    used.sort_unstable();
    let mut candidate = 0u128;
    for idx in used {
        if candidate < idx {
            break;
        }
        candidate = idx + 1;
    }
    Elem::<F>::from_index(candidate).ok()
}

/// Given `rat` (generator `G_rat` of size `k × n`) and `eval` (generator `G_eval` of size `k × n`)
/// satisfying `rowspace(G_eval * diag(scales)) == rowspace(G_rat)`, solve for the unique
/// invertible `k × k` change-of-basis matrices `M` (`G_eval * diag(scales) = M * G_rat`)
/// and `M^{-1}` (`G_rat = M^{-1} * G_eval * diag(scales)`).
pub(crate) fn compute_bridge_basis_change<F: FieldBuffer>(
    rat: &RationalCode<F>,
    eval_code: &EvaluationCode<F>,
    scales: &[Elem<F>],
) -> Result<(Matrix<F>, Matrix<F>), Error> {
    let n = rat.length();
    let k = rat.dimension();
    debug_assert_eq!(eval_code.length(), n);
    debug_assert_eq!(eval_code.dimension(), k);
    if k == 0 {
        let empty = zeros_matrix(0, 0, "empty bridge basis")?;
        return Ok((empty.clone(), empty));
    }

    // Build `G_rat` (`k × n`) where row `j` evaluates `x^j` with `rat.multipliers()`.
    let mut g_rat = zeros_matrix(k, n, "rational generator matrix")?;
    let mut unit_msg = vec![Elem::<F>::ZERO; k];
    let mut row_elems = vec![Elem::<F>::ZERO; n];
    for r in 0..k {
        unit_msg[r] = Elem::<F>::ONE;
        crate::list::rational::evaluate_rational_codeword(rat, &unit_msg, &mut row_elems);
        ops::pack::<F>(g_rat.row_mut(r), &row_elems);
        unit_msg[r] = Elem::<F>::ZERO;
    }

    // Build `G_scaled = G_eval * diag(scales)` (`k × n`).
    let g_eval = eval_code.generator_matrix();
    let mut g_scaled = zeros_matrix(k, n, "scaled eval generator matrix")?;
    for r in 0..k {
        for (c, &scale) in scales.iter().enumerate() {
            g_scaled.set(r, c, g_eval.get(r, c) * scale);
        }
    }

    // Because `rat` is MDS, columns `0..k` of `G_rat` are always invertible!
    let info: Vec<usize> = (0..k).collect();
    let g_rat_i = restrict_cols(&g_rat, &info)?;
    let g_scaled_i = restrict_cols(&g_scaled, &info)?;
    let g_rat_i_inv = invert_square(g_rat_i)?;
    // G_scaled = M * G_rat  =>  M = G_scaled_I * G_rat_I^{-1}
    let eval_to_rational = multiply_matrices(&g_scaled_i, &g_rat_i_inv)?;
    let rational_to_eval = invert_square(eval_to_rational.clone())?;
    Ok((eval_to_rational, rational_to_eval))
}
