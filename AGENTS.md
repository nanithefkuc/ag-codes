# AGENTS.md — `ag-codes`

Crate-local operating guide for `ag-codes` (shared ecosystem rules live in root
`AGENTS.md`, `RULES.md`, and `CONTRIBUTING.md`).

- **Unsafe residue ledger:** `UNSAFE.md`
- **Public measurements:** `BENCHMARKS.md`
- **Tooling scripts & constants:** `scripts/common.sh` (`scripts/{api,bench,checks,coverage}.sh`)

## Scope & Tooling Quick Start

`ag-codes` is the Layer 4 algebraic geometry coding-theory library of the
`etale` ecosystem (`#![no_std]` + `alloc`, `#![forbid(unsafe_code)]`, Edition
2024, MSRV `1.93`, generic over every `fgf::FieldBuffer` finite field). It
unifies genus-0 projective-line codes (`RationalCode` adapting `grs-codec`)
with optional positive-genus and general function-field AG codes
(`EvaluationCode` $C_L(D, G)$ and `DifferentialCode` $C_\Omega(D, G)$ over
`funcfield`, `order-domain`, `key-equation-engine`, `fengrao-engine`, and
`gs-engine`) behind reusable zero-allocation workspaces.

Run all build, test, and benchmark commands on a remote compute node (`U1`):

- `just doctor` — verify required tools and MSRV (`1.93`, edition 2024).
- `just test [ARGS]` / `just test tiers` / `just test tiers-strict` — host
  tests, `TIERS` sweep, or fail-closed strict sweep (`AG_CODES_REQUIRE_TIER`).
- `just validate` / `just validate <check>` — full PR gate or single check.
- `just api-update` — regenerate committed `api/` inventory (authorized API changes only).
- `just bench save [name]` / `just bench compare [name]` — run Criterion benches under `etale-bench` pinned to `ETALE_CORE`.
- `just release-preflight <X.Y.Z> [BASE]` — advisory audit of `release:*` Issues/PRs (`U9`).

## Closed Public Module Surface (`A1`, `A2`)

Zero root re-exports; flat `src/<mod>.rs` parent files (no `mod.rs`); one
canonical path per public item; no `internals` feature in `0.1.0`.

| Module | Gate | Canonical Public Surface |
| --- | --- | --- |
| `error` | always | `Error` (`#[non_exhaustive]`, 24 variants) |
| `params` | always | `Limits` and `DEFAULT_MAX_*` ceilings |
| `rational` | always | `RationalCode<F>`, `RationalWorkspace<F>`, `RationalBridge<F>` (`curve`) |
| `code` | `curve` | `EvaluationCode<F>`, `EvaluationWorkspace<F>`, `DifferentialCode<F>`, `DifferentialWorkspace<F>`, `ResidueRepresentation<F>` |
| `construction` | `curve` | `one_point_on_curve_{evaluation,differential}`, `hermitian_{evaluation,differential}`, `norm_trace_{evaluation,differential}`, `suzuki_{evaluation,differential}` |
| `encode` | always | `EncodeWorkspace<F>`, `BasisEncoder<'a, C>`, `SystematicEncoder<'a, C>`, `AperyEncoder<'a, F>` (`curve`) |
| `recover` | always | `RecoveryReport`, `RecoveryWorkspace<F>`, `RecoveryPlan<'a, C>` |
| `decode` | always | `DecodeReport`, `EcpCertificate`, `EcpWorkspace<F>`, `EcpDecoder<C>`, `FengRaoWorkspace<F>`, `FengRaoDecoder<C>` (`curve`) |
| `list` | always | `Selection`, `CandidateOrder`, `ExactScore`, `CandidateMetrics`, `Candidate<'a, F>`, `CandidateList<F>`, `ListReport`, `KvBudget`, `KvAssignment`, `UniformRowPolicy`, `KvConfig`, `GsWorkspace<F>`, `GsDecoder<C>`, `KvWorkspace<F>`, `KvDecoder<C>`, `HardParams` (`curve`) |

## Error Classification (`A3`)

- **`E1`:** `F: Field` / `FieldBuffer` / `BinaryField`, typed code parameters
  `C: Code`, `Send + Sync` on Rayon `*_par_into` methods, `curve`/`matrix`
  feature gating.
- **`E2`:** None.
- **`E3` (contextual `#[track_caller]` panic before mutating caller output):**
  length mismatches (`multipliers`, `message`, `word`, `out`, `received`,
  `syndrome`, `information`, batch slice counts), out-of-range or duplicate
  indices (`puncture`, `shorten`, `permute`, `systematic`, `erased`),
  `dimension > length` or finite points exceeding `F::ORDER`, foreign
  `FunctionField` places/divisors/locators/differentials, foreign workspace or
  mismatched workspace/output geometry.
- **`E4` (`Result<_, error::Error>`):** `EmptySupport`, `DuplicatePlace`,
  `ZeroMultiplier`, `RootOrder`, `SupportOverlap`, `PoleInSupport`,
  `MissingDistinguishedPole`, `NotOnePoint`, `NotOnePointDualEquivalent`,
  `NonInjectiveEvaluation`, `NoDecodingRadius`, `DifferentialUnavailable`,
  `UnsupportedGeometry`, `NotInformationSet`, `InsufficientRank`,
  `NotCodeword`, `TooManyErasures`, `DecodingFailed`, `NoFeasibleParameters`,
  `InvalidReliability`, `ResourceLimit`, `GeometryOverflow`, `ReserveFailed`,
  `UpstreamFailure`.
- **Normal outcomes:** `k == 0` and `k == n` endpoints, zero-error decodes,
  empty candidate lists in list decoding, `Closure::{Zero, Full}` from
  `puncture`/`shorten`.

## Feature Matrix & Domain Invariants

All crates.io dependencies use three-component SemVer caret floors with zero
`=` pins (`U4`); dev-dependency `wchannel` (`v0.2.1`) uses a released git tag;
zero runtime `rand` (`U5`); zero copyleft code/APIs/binaries (`U5`, `B4`).

- **Features:** `default = ["std", "simd"]`, `std`, `simd`, `simd512`,
  `matrix`, `curve` (opt-in; implies `matrix`), `parallel` (implies `std`
  only, never `curve`). `--no-default-features` and
  `--no-default-features --features curve` must compile `#![no_std]` + `alloc`.
- **`RationalCode`:** Wraps `Option<GrsCode<F>>` (`None` at `k == 0`), omits
  `Syndrome` uniformly across all features, preserves `dual().dual() == self`
  for every `0 <= k <= n` (including odd-characteristic infinity `-1/v_∞`),
  and handles projective GS via exact Möbius chart (`n <= q`) and two-branch
  union (`n == q + 1`) and full-projective KV via support-disjoint
  `RationalField` realization (`h(x) = (1 + z)/(1 + x^d z)`, under `curve`).
- **Positive-genus `EvaluationCode` & `DifferentialCode`:**
  - Exact rank `l(G) - l(G - D)` supporting non-injective `deg(G) >= n`
    (`Ple::decompose(E^T).col_rank_profile()`, never `pivot_rows()`).
  - `DifferentialCode` is differential-free ($C_\Omega(D, G) = C_L(D, G)^\perp$);
    `DifferentialCode::one_point` uses small-discovery `OnePointBasis` +
    `EvaluationTable::from_apery_values`.
  - `default_information_set()` is universally the lexicographically smallest
    information set $I_{\mathrm{lex}}$ of $C$ itself; canonical
    `DifferentialCode` basis is the unique RREF generator on $I_{\mathrm{lex}}$.
  - Primal one-point `FengRaoDecoder::for_evaluation` uses the strictly guarded
    two-tier exact divisor-class certificate `K + D ~ (n + 2g - 2) P`.
- **Transactional & zero-alloc (`A4`):** Failed decodes and recoveries never
  modify caller output buffers. Warmed curve encoders, membership/syndrome
  queries, recovery plans, `EcpDecoder`, `FengRaoDecoder`, `GsDecoder`,
  `KvDecoder`, and `RationalCode` unique/list decoders allocate zero
  steady-state heap bytes (proven in `tests/zero_alloc.rs`).
- **Safety & coverage (`K1`, `U7`):** `#![forbid(unsafe_code)]` everywhere
  except `CountingAllocator` in `tests/zero_alloc.rs`; `TIERS="v3_gfni_crypto v3 v2 scalar"`,
  `COV_MIN=95`, `COV_IGNORE=""`.
