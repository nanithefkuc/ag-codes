//! Recoverable mathematical, geometric, decoding, and resource errors (`A3`).

use core::fmt;

/// Typed fallible outcome returned by `ag-codes` constructors, planners,
/// encoders, recovery plans, and decoders (`E4`).
///
/// Structural misuse (wrong slice lengths, duplicate/out-of-range indices,
/// cross-field provenance mismatches, and incompatible workspaces) panics
/// with operation context before mutating caller outputs (`E3`).
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum Error {
    /// Evaluation support must contain at least one place or point.
    EmptySupport,
    /// Two evaluation points or places coincide.
    DuplicatePlace {
        /// Earlier coordinate index.
        first: usize,
        /// Later coordinate index.
        second: usize,
    },
    /// A column multiplier is zero.
    ZeroMultiplier {
        /// Coordinate index of the zero multiplier.
        index: usize,
    },
    /// Supplied evaluation root does not have the requested multiplicative order.
    RootOrder,
    /// Code divisor support intersects an evaluation place (`v_{P_i}(G) != 0`).
    SupportOverlap {
        /// Coordinate index where `G` has nonzero valuation.
        index: usize,
    },
    /// One-point pole belongs to the evaluation support.
    PoleInSupport {
        /// Coordinate index coinciding with the one-point pole.
        index: usize,
    },
    /// Curve bundle has no canonical distinguished rational pole.
    MissingDistinguishedPole,
    /// Operation requires a one-point divisor `G = m * P` with `P` rational and `m >= 0`.
    NotOnePoint,
    /// One-point primal code `C_L(D, m P)` is not monomially equivalent to any
    /// one-point dual code `C_Ω(D, m' P)` (`K + D` is not linearly equivalent
    /// to `(n + 2g - 2) P`, or `m' < 0`).
    NotOnePointDualEquivalent,
    /// Operation requires injective evaluation `L(G) -> F^n`.
    NonInjectiveEvaluation {
        /// Dimension of the Riemann–Roch space `L(G)`.
        space_dimension: usize,
        /// Actual image rank `dim C_L(D, G)`.
        rank: usize,
    },
    /// Code has no positive designed decoding radius or zero dimension for the
    /// requested decoder.
    NoDecodingRadius,
    /// Automatic construction of a simple-pole differential witness did not
    /// succeed; this does not assert nonexistence of a witness.
    DifferentialUnavailable {
        /// Diagnostic summary of why witness preparation failed.
        reason: &'static str,
    },
    /// Code geometry is outside the scope of the requested plan or feature set.
    UnsupportedGeometry {
        /// Diagnostic summary of the unsupported geometry.
        reason: &'static str,
    },
    /// Candidate information coordinates restrict to a singular generator submatrix.
    NotInformationSet,
    /// Surviving coordinates have insufficient rank to recover the codeword.
    InsufficientRank {
        /// Rank of the surviving generator restriction.
        rank: usize,
        /// Code dimension required for unique recovery.
        required: usize,
    },
    /// Supplied word is not a codeword, or surplus surviving symbols disagree.
    NotCodeword,
    /// Erasure count exceeds the decoder's supported erasure bound.
    TooManyErasures {
        /// Erasures supplied by the caller.
        erasures: usize,
        /// Maximum erasures supported by this decoder.
        max: usize,
    },
    /// No verified codeword was recovered within the decoder's guarantee.
    DecodingFailed,
    /// No interpolation parameters satisfy the list-decoding bounds within limits.
    NoFeasibleParameters,
    /// Soft log-likelihood input is malformed, unnormalized, duplicate, or impossible.
    InvalidReliability {
        /// Offending coordinate index (when coordinate-scoped; `0` otherwise).
        coordinate: usize,
    },
    /// Demand exceeded a caller-configured [`crate::params::Limits`] ceiling.
    ResourceLimit {
        /// Resource that exceeded its ceiling.
        resource: &'static str,
        /// Required count or byte size.
        required: usize,
        /// Configured ceiling.
        limit: usize,
    },
    /// Size, index, or degree arithmetic overflowed `usize` or `i64`.
    GeometryOverflow {
        /// Operation or buffer name.
        resource: &'static str,
    },
    /// Fallible heap reservation failed.
    ReserveFailed {
        /// Requested byte count (0 if unknown from an upstream allocator error).
        bytes: usize,
    },
    /// Upstream algebraic engine returned a non-resource error.
    UpstreamFailure {
        /// Static context naming the failed upstream stage.
        reason: &'static str,
    },
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptySupport => f.write_str("evaluation support must be nonempty"),
            Self::DuplicatePlace { first, second } => {
                write!(f, "evaluation places {first} and {second} coincide")
            }
            Self::ZeroMultiplier { index } => write!(f, "column multiplier {index} is zero"),
            Self::RootOrder => f.write_str("evaluation root has the wrong multiplicative order"),
            Self::SupportOverlap { index } => {
                write!(f, "divisor support overlaps evaluation place {index}")
            }
            Self::PoleInSupport { index } => {
                write!(f, "one-point pole coincides with evaluation place {index}")
            }
            Self::MissingDistinguishedPole => {
                f.write_str("curve has no canonical distinguished rational pole")
            }
            Self::NotOnePoint => f.write_str("code divisor is not a nonnegative one-point divisor"),
            Self::NotOnePointDualEquivalent => {
                f.write_str("one-point primal code has no one-point dual monomial equivalence")
            }
            Self::NonInjectiveEvaluation {
                space_dimension,
                rank,
            } => write!(
                f,
                "evaluation map is not injective (space dimension {space_dimension}, rank {rank})"
            ),
            Self::NoDecodingRadius => {
                f.write_str("code has zero dimension or nonpositive designed distance")
            }
            Self::DifferentialUnavailable { reason } => {
                write!(f, "simple-pole differential unavailable: {reason}")
            }
            Self::UnsupportedGeometry { reason } => {
                write!(f, "unsupported geometry: {reason}")
            }
            Self::NotInformationSet => {
                f.write_str("selected coordinates do not form an information set")
            }
            Self::InsufficientRank { rank, required } => write!(
                f,
                "surviving coordinates have rank {rank}, insufficient for dimension {required}"
            ),
            Self::NotCodeword => {
                f.write_str("observations do not belong to the code or surplus survivors disagree")
            }
            Self::TooManyErasures { erasures, max } => {
                write!(f, "{erasures} erasures exceed decoder bound {max}")
            }
            Self::DecodingFailed => f.write_str("no verified codeword recovered"),
            Self::NoFeasibleParameters => {
                f.write_str("no feasible list-decoding parameters within limits")
            }
            Self::InvalidReliability { coordinate } => {
                write!(
                    f,
                    "invalid soft reliability data at coordinate {coordinate}"
                )
            }
            Self::ResourceLimit {
                resource,
                required,
                limit,
            } => write!(
                f,
                "resource limit exceeded for {resource}: required {required}, limit {limit}"
            ),
            Self::GeometryOverflow { resource } => {
                write!(f, "geometry overflow while sizing {resource}")
            }
            Self::ReserveFailed { bytes } => {
                write!(f, "failed to reserve {bytes} bytes")
            }
            Self::UpstreamFailure { reason } => write!(f, "upstream algebraic failure: {reason}"),
        }
    }
}

impl core::error::Error for Error {}

pub(crate) fn map_grs_error(err: grs_codec::error::Error) -> Error {
    match err {
        grs_codec::error::Error::DuplicatePoint { first, second } => {
            Error::DuplicatePlace { first, second }
        }
        grs_codec::error::Error::ZeroMultiplier { index } => Error::ZeroMultiplier { index },
        grs_codec::error::Error::RootOrder => Error::RootOrder,
        grs_codec::error::Error::InsufficientObservations {
            available,
            required,
        } => Error::InsufficientRank {
            rank: available,
            required,
        },
        grs_codec::error::Error::NotCodeword => Error::NotCodeword,
        grs_codec::error::Error::Undecodable => Error::DecodingFailed,
        grs_codec::error::Error::Allocation { .. } => Error::ReserveFailed { bytes: 0 },
        grs_codec::error::Error::MatrixCapacity => Error::GeometryOverflow {
            resource: "matrix capacity",
        },
        _ => Error::UpstreamFailure {
            reason: "grs-codec operation failed",
        },
    }
}

#[cfg(any(feature = "matrix", feature = "curve"))]
#[allow(clippy::needless_pass_by_value)]
pub(crate) fn map_linear_code_error(err: linear_code::error::CodeError) -> Error {
    match err {
        linear_code::error::CodeError::NotInformationSet => Error::NotInformationSet,
        linear_code::error::CodeError::Capacity { .. } => Error::GeometryOverflow {
            resource: "linear-code matrix capacity",
        },
        _ => Error::UpstreamFailure {
            reason: "linear-code operation failed",
        },
    }
}

#[cfg(feature = "curve")]
#[allow(clippy::needless_pass_by_value)]
pub(crate) fn map_poly_alloc_error(_: poly_ring::AllocationError) -> Error {
    Error::ReserveFailed { bytes: 0 }
}

#[allow(clippy::needless_pass_by_value)]
pub(crate) fn map_domain_error(err: poly_ring::ArbitraryDomainError) -> Error {
    match err {
        poly_ring::ArbitraryDomainError::DuplicatePoint(dup) => Error::DuplicatePlace {
            first: dup.first,
            second: dup.second,
        },
        poly_ring::ArbitraryDomainError::Allocation(_) => Error::ReserveFailed { bytes: 0 },
        _ => Error::UpstreamFailure {
            reason: "poly-ring evaluation domain construction failed",
        },
    }
}

#[allow(clippy::needless_pass_by_value)]
pub(crate) fn map_softmetric_error(err: softmetric::MetricError) -> Error {
    match err {
        softmetric::MetricError::InvalidReliability { row, .. }
        | softmetric::MetricError::ImpossibleRow { row }
        | softmetric::MetricError::UnnormalizedRow { row } => {
            Error::InvalidReliability { coordinate: row }
        }
        softmetric::MetricError::OrderTooLarge { .. } => Error::UnsupportedGeometry {
            reason: "field order exceeds dense softmetric table capacity",
        },
        _ => Error::InvalidReliability { coordinate: 0 },
    }
}

#[allow(clippy::needless_pass_by_value)]
pub(crate) fn map_gs_error(err: gs_engine::error::Error) -> Error {
    match err {
        gs_engine::error::Error::GeometryOverflow { resource } => {
            Error::GeometryOverflow { resource }
        }
        gs_engine::error::Error::ReserveFailed { bytes } => Error::ReserveFailed { bytes },
        gs_engine::error::Error::ResourceLimit {
            resource,
            required,
            limit,
        } => Error::ResourceLimit {
            resource,
            required,
            limit,
        },
        gs_engine::error::Error::NoFeasibleParameters { .. }
        | gs_engine::error::Error::InsufficientInterpolationSpace { .. }
        | gs_engine::error::Error::InsufficientAgreement { .. }
        | gs_engine::error::Error::UnsatisfiedAssignmentBudget { .. } => {
            Error::NoFeasibleParameters
        }
        gs_engine::error::Error::InsufficientSupport { active, dimension } => {
            Error::InsufficientRank {
                rank: active,
                required: dimension,
            }
        }
        gs_engine::error::Error::DuplicateSymbol { coordinate }
        | gs_engine::error::Error::InvalidReliability { coordinate }
        | gs_engine::error::Error::ImpossibleRow { coordinate } => {
            Error::InvalidReliability { coordinate }
        }
        gs_engine::error::Error::NoInformation => Error::InvalidReliability { coordinate: 0 },
        gs_engine::error::Error::InvalidCurveGeometry { reason } => {
            Error::UnsupportedGeometry { reason }
        }
        gs_engine::error::Error::CurveComputationFailed { reason } => {
            Error::UpstreamFailure { reason }
        }
        _ => Error::UpstreamFailure {
            reason: "gs-engine operation failed",
        },
    }
}

#[cfg(feature = "curve")]
#[allow(clippy::needless_pass_by_value)]
pub(crate) fn map_funcfield_error(err: funcfield::error::Error) -> Error {
    match err {
        funcfield::error::Error::GeometryOverflow { resource } => {
            Error::GeometryOverflow { resource }
        }
        funcfield::error::Error::ReserveFailed { bytes } => Error::ReserveFailed { bytes },
        funcfield::error::Error::ResourceLimit {
            resource,
            required,
            limit,
        } => Error::ResourceLimit {
            resource,
            required,
            limit,
        },
        funcfield::error::Error::UnsupportedField { reason, .. }
        | funcfield::error::Error::InvalidCurveParameters { reason } => {
            Error::UnsupportedGeometry { reason }
        }
        _ => Error::UpstreamFailure {
            reason: "funcfield operation failed",
        },
    }
}

#[cfg(feature = "curve")]
#[allow(clippy::needless_pass_by_value)]
pub(crate) fn map_order_domain_error(err: order_domain::error::Error) -> Error {
    match err {
        order_domain::error::Error::GeometryOverflow { resource } => {
            Error::GeometryOverflow { resource }
        }
        order_domain::error::Error::ReserveFailed { bytes } => Error::ReserveFailed { bytes },
        order_domain::error::Error::ResourceLimit {
            resource,
            required,
            limit,
        } => Error::ResourceLimit {
            resource,
            required,
            limit,
        },
        _ => Error::UpstreamFailure {
            reason: "order-domain operation failed",
        },
    }
}

#[cfg(feature = "curve")]
#[allow(clippy::needless_pass_by_value)]
pub(crate) fn map_kee_curve_error(err: key_equation_engine::curve::Error) -> Error {
    match err {
        key_equation_engine::curve::Error::GeometryOverflow { resource } => {
            Error::GeometryOverflow { resource }
        }
        key_equation_engine::curve::Error::ReserveFailed { bytes } => {
            Error::ReserveFailed { bytes }
        }
        key_equation_engine::curve::Error::ResourceLimit {
            resource,
            required,
            limit,
        } => Error::ResourceLimit {
            resource,
            required,
            limit,
        },
        key_equation_engine::curve::Error::InvalidCurveGeometry { reason } => {
            Error::UnsupportedGeometry { reason }
        }
        key_equation_engine::curve::Error::TooManyErasures {
            count,
            max_erasures,
        } => Error::TooManyErasures {
            erasures: count,
            max: max_erasures,
        },
        key_equation_engine::curve::Error::DecodingFailed => Error::DecodingFailed,
        _ => Error::UpstreamFailure {
            reason: "key-equation-engine curve operation failed",
        },
    }
}

#[cfg(feature = "curve")]
#[allow(clippy::needless_pass_by_value)]
pub(crate) fn map_fengrao_error(err: fengrao_engine::error::Error) -> Error {
    match err {
        fengrao_engine::error::Error::GeometryOverflow { resource } => {
            Error::GeometryOverflow { resource }
        }
        fengrao_engine::error::Error::ReserveFailed { bytes } => Error::ReserveFailed { bytes },
        fengrao_engine::error::Error::ResourceLimit {
            resource,
            required,
            limit,
        } => Error::ResourceLimit {
            resource,
            required,
            limit,
        },
        fengrao_engine::error::Error::TooManyErasures {
            count,
            max_erasures,
        } => Error::TooManyErasures {
            erasures: count,
            max: max_erasures,
        },
        fengrao_engine::error::Error::DecodingFailed => Error::DecodingFailed,
        _ => Error::UpstreamFailure {
            reason: "fengrao-engine operation failed",
        },
    }
}

#[cfg(test)]
mod tests {
    use alloc::format;

    use super::*;

    #[test]
    fn display_all_error_variants() {
        let variants = [
            Error::EmptySupport,
            Error::DuplicatePlace {
                first: 0,
                second: 1,
            },
            Error::ZeroMultiplier { index: 2 },
            Error::RootOrder,
            Error::SupportOverlap { index: 3 },
            Error::PoleInSupport { index: 4 },
            Error::MissingDistinguishedPole,
            Error::NotOnePoint,
            Error::NotOnePointDualEquivalent,
            Error::NonInjectiveEvaluation {
                space_dimension: 5,
                rank: 4,
            },
            Error::NoDecodingRadius,
            Error::DifferentialUnavailable { reason: "test" },
            Error::UnsupportedGeometry { reason: "test" },
            Error::NotInformationSet,
            Error::InsufficientRank {
                rank: 2,
                required: 3,
            },
            Error::NotCodeword,
            Error::TooManyErasures {
                erasures: 5,
                max: 4,
            },
            Error::DecodingFailed,
            Error::NoFeasibleParameters,
            Error::InvalidReliability { coordinate: 1 },
            Error::ResourceLimit {
                resource: "test",
                required: 10,
                limit: 5,
            },
            Error::GeometryOverflow { resource: "test" },
            Error::ReserveFailed { bytes: 128 },
            Error::UpstreamFailure { reason: "test" },
        ];
        for err in variants {
            assert_ne!(format!("{err}"), "");
        }
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn map_upstream_error_variants() {
        // grs-codec mappings
        assert_eq!(
            map_grs_error(grs_codec::error::Error::DuplicatePoint {
                first: 1,
                second: 2
            }),
            Error::DuplicatePlace {
                first: 1,
                second: 2
            }
        );
        assert_eq!(
            map_grs_error(grs_codec::error::Error::ZeroMultiplier { index: 0 }),
            Error::ZeroMultiplier { index: 0 }
        );
        assert_eq!(
            map_grs_error(grs_codec::error::Error::RootOrder),
            Error::RootOrder
        );
        assert_eq!(
            map_grs_error(grs_codec::error::Error::MatrixCapacity),
            Error::GeometryOverflow {
                resource: "matrix capacity"
            }
        );
        assert_eq!(
            map_grs_error(grs_codec::error::Error::NotCodeword),
            Error::NotCodeword
        );
        assert_eq!(
            map_grs_error(grs_codec::error::Error::Undecodable),
            Error::DecodingFailed
        );
        assert!(matches!(
            map_grs_error(grs_codec::error::Error::InsufficientObservations {
                available: 2,
                required: 4
            }),
            Error::InsufficientRank {
                rank: 2,
                required: 4
            }
        ));
        assert!(matches!(
            map_grs_error(grs_codec::error::Error::Allocation { context: "test" }),
            Error::ReserveFailed { bytes: 0 }
        ));

        // poly-ring & softmetric mappings
        {
            type F5 = fgf::FiniteField<5, 1, fgf::prime::Residue>;
            let dup = poly_ring::eval::EvaluationDomain::<F5>::arbitrary(alloc::vec![
                <fgf::Elem<F5> as fgf::FieldElem>::ZERO,
                <fgf::Elem<F5> as fgf::FieldElem>::ZERO,
            ])
            .unwrap_err();
            assert_eq!(
                map_domain_error(dup),
                Error::DuplicatePlace {
                    first: 0,
                    second: 1
                }
            );
        }
        assert_eq!(
            map_softmetric_error(softmetric::MetricError::ImpossibleRow { row: 2 }),
            Error::InvalidReliability { coordinate: 2 }
        );
        assert_eq!(
            map_softmetric_error(softmetric::MetricError::UnnormalizedRow { row: 1 }),
            Error::InvalidReliability { coordinate: 1 }
        );
        assert!(matches!(
            map_softmetric_error(softmetric::MetricError::OrderTooLarge { order: 1 << 20 }),
            Error::UnsupportedGeometry { .. }
        ));

        // gs-engine mappings
        assert_eq!(
            map_gs_error(gs_engine::error::Error::GeometryOverflow { resource: "x" }),
            Error::GeometryOverflow { resource: "x" }
        );
        assert_eq!(
            map_gs_error(gs_engine::error::Error::ReserveFailed { bytes: 32 }),
            Error::ReserveFailed { bytes: 32 }
        );
        assert_eq!(
            map_gs_error(gs_engine::error::Error::ResourceLimit {
                resource: "m",
                required: 5,
                limit: 2
            }),
            Error::ResourceLimit {
                resource: "m",
                required: 5,
                limit: 2
            }
        );
        assert_eq!(
            map_gs_error(gs_engine::error::Error::InsufficientSupport {
                active: 1,
                dimension: 3
            }),
            Error::InsufficientRank {
                rank: 1,
                required: 3
            }
        );
        assert_eq!(
            map_gs_error(gs_engine::error::Error::DuplicateSymbol { coordinate: 4 }),
            Error::InvalidReliability { coordinate: 4 }
        );
        assert_eq!(
            map_gs_error(gs_engine::error::Error::NoInformation),
            Error::InvalidReliability { coordinate: 0 }
        );
        assert!(matches!(
            map_gs_error(gs_engine::error::Error::InvalidCurveGeometry { reason: "r" }),
            Error::UnsupportedGeometry { reason: "r" }
        ));
        assert!(matches!(
            map_gs_error(gs_engine::error::Error::CurveComputationFailed { reason: "c" }),
            Error::UpstreamFailure { reason: "c" }
        ));

        #[cfg(any(feature = "matrix", feature = "curve"))]
        {
            assert_eq!(
                map_linear_code_error(linear_code::error::CodeError::NotInformationSet),
                Error::NotInformationSet
            );
            assert!(matches!(
                map_linear_code_error(linear_code::error::CodeError::Capacity { rows: 1, cols: 1 }),
                Error::GeometryOverflow { .. }
            ));
        }

        #[cfg(feature = "curve")]
        {
            assert_eq!(
                map_funcfield_error(funcfield::error::Error::GeometryOverflow { resource: "f" }),
                Error::GeometryOverflow { resource: "f" }
            );
            assert_eq!(
                map_funcfield_error(funcfield::error::Error::ReserveFailed { bytes: 8 }),
                Error::ReserveFailed { bytes: 8 }
            );
            assert_eq!(
                map_funcfield_error(funcfield::error::Error::ResourceLimit {
                    resource: "d",
                    required: 9,
                    limit: 4
                }),
                Error::ResourceLimit {
                    resource: "d",
                    required: 9,
                    limit: 4
                }
            );
            assert!(matches!(
                map_funcfield_error(funcfield::error::Error::InvalidCurveParameters {
                    reason: "p"
                }),
                Error::UnsupportedGeometry { reason: "p" }
            ));
            assert!(matches!(
                map_funcfield_error(funcfield::error::Error::Reducible),
                Error::UpstreamFailure { .. }
            ));

            assert_eq!(
                map_order_domain_error(order_domain::error::Error::GeometryOverflow {
                    resource: "o"
                }),
                Error::GeometryOverflow { resource: "o" }
            );
            assert_eq!(
                map_order_domain_error(order_domain::error::Error::ReserveFailed { bytes: 4 }),
                Error::ReserveFailed { bytes: 4 }
            );
            assert_eq!(
                map_order_domain_error(order_domain::error::Error::ResourceLimit {
                    resource: "h",
                    required: 9,
                    limit: 3
                }),
                Error::ResourceLimit {
                    resource: "h",
                    required: 9,
                    limit: 3
                }
            );
            assert!(matches!(
                map_order_domain_error(order_domain::error::Error::NotZeroDimensional),
                Error::UpstreamFailure { .. }
            ));

            assert_eq!(
                map_kee_curve_error(key_equation_engine::curve::Error::GeometryOverflow {
                    resource: "k"
                }),
                Error::GeometryOverflow { resource: "k" }
            );
            assert_eq!(
                map_kee_curve_error(key_equation_engine::curve::Error::ReserveFailed { bytes: 16 }),
                Error::ReserveFailed { bytes: 16 }
            );
            assert_eq!(
                map_kee_curve_error(key_equation_engine::curve::Error::ResourceLimit {
                    resource: "l",
                    required: 9,
                    limit: 1
                }),
                Error::ResourceLimit {
                    resource: "l",
                    required: 9,
                    limit: 1
                }
            );
            assert!(matches!(
                map_kee_curve_error(key_equation_engine::curve::Error::InvalidCurveGeometry {
                    reason: "g"
                }),
                Error::UnsupportedGeometry { reason: "g" }
            ));
            assert_eq!(
                map_kee_curve_error(key_equation_engine::curve::Error::TooManyErasures {
                    count: 5,
                    max_erasures: 3
                }),
                Error::TooManyErasures {
                    erasures: 5,
                    max: 3
                }
            );
            assert_eq!(
                map_kee_curve_error(key_equation_engine::curve::Error::DecodingFailed),
                Error::DecodingFailed
            );

            assert_eq!(
                map_fengrao_error(fengrao_engine::error::Error::GeometryOverflow { resource: "r" }),
                Error::GeometryOverflow { resource: "r" }
            );
            assert_eq!(
                map_fengrao_error(fengrao_engine::error::Error::ReserveFailed { bytes: 12 }),
                Error::ReserveFailed { bytes: 12 }
            );
            assert_eq!(
                map_fengrao_error(fengrao_engine::error::Error::ResourceLimit {
                    resource: "h",
                    required: 9,
                    limit: 2
                }),
                Error::ResourceLimit {
                    resource: "h",
                    required: 9,
                    limit: 2
                }
            );
            assert_eq!(
                map_fengrao_error(fengrao_engine::error::Error::TooManyErasures {
                    count: 6,
                    max_erasures: 4
                }),
                Error::TooManyErasures {
                    erasures: 6,
                    max: 4
                }
            );
            assert_eq!(
                map_fengrao_error(fengrao_engine::error::Error::DecodingFailed),
                Error::DecodingFailed
            );
            assert!(matches!(
                map_fengrao_error(fengrao_engine::error::Error::InsufficientHorizon {
                    required: 5,
                    available: 2
                }),
                Error::UpstreamFailure { .. }
            ));
        }
    }
}
