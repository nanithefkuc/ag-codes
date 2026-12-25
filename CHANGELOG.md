# Changelog

All notable changes to `ag-codes` are documented in this file.

The format follows [Keep a Changelog 1.1.0](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/).

## [Unreleased]

## [0.1.1] - 2026-12-25

### Added

- Optional `butterfly-fft` dependency behind feature `curve` and additive
  `EvaluationCode::basis_encoder_binary` /
  `EvaluationCode::apery_encoder_binary` constructors for fibre-wise additive
  FFT encoding of binary Hermitian codes.
  [#2](https://github.com/nanithefkuc/ag-codes/issues/2).

## [0.1.0] - 2026-12-24

### Added

- Genus-0 projective-line adaptation `rational::RationalCode<F>` over `grs-codec` with zero-dimension endpoint support, exact odd-characteristic duality, coordinate operations, affine/Möbius/two-branch hard Guruswami–Sudan list decoding, and affine/Möbius/support-disjoint (`curve`) Kötter–Vardy soft list decoding.
- Positive-genus algebraic geometry codes `code::EvaluationCode<F>` ($C_L(D, G)$) and `code::DifferentialCode<F>` ($C_\Omega(D, G) = C_L(D, G)^\perp$) behind opt-in feature `curve`, supporting `RationalField`, `SimpleExtension`, and `RecursiveTower` presentations, exact image dimension for non-injective $\deg(G) \ge n$, zero/full endpoints, differential-free duality, and explicit `ResidueRepresentation<F>` witnesses.
- Canonical deterministic message bases and universal lexicographically smallest `default_information_set()` (`X7`), explicit `BasisEncoder`, `AperyEncoder`, and `SystematicEncoder`, and rank-verified `recover::RecoveryPlan` erasure recovery.
- Explicit prepared decoders `decode::EcpDecoder<C>`, `decode::FengRaoDecoder<C>` (small-discovery Apéry table construction and exact two-tier primal divisor-class certification), `list::GsDecoder<C>`, and `list::KvDecoder<C>` with sequential and optional `parallel` (Rayon) batch decoding.
- Named curve constructors in `construction` (`one_point_on_curve_*` plus flagship `hermitian_*`, `norm_trace_*`, and `suzuki_*`) and `rational::RationalBridge<F>` bridges between `RationalCode` and `RationalField` codes.
