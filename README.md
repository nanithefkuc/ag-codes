> [!WARNING]
> This library was made with the help of AI. Audit the code yourself, or with
> your own agent before using.

# `ag-codes` — Algebraic Geometry Codes $C_L(D, G)$ and $C_\Omega(D, G)$

`ag-codes` is the Layer 4 algebraic geometry coding-theory library of the
`etale` ecosystem: `#![no_std]` + `alloc`, `#![forbid(unsafe_code)]`, Edition
2024, MSRV `1.93`, MIT-licensed, generic over every `fgf::FieldBuffer` finite
field (binary fields, prime fields, and extensions).

## Scope

- **Genus-0 projective line (`rational`, always on):**
  `RationalCode<F>` adapts `grs-codec` across every dimension `0 <= k <= n`
  (including `k == 0`, `k == n`, and `n == 1`) with exact residue-normalized
  odd-characteristic duality (`dual().dual() == self`), coordinate operations
  (`puncture`, `shorten`, `permute`), canonical/systematic encoding, erasure
  recovery, unique decoding, and hard-decision GS / soft-decision KV list
  decoding over affine, projective (`n <= |F|`, Möbius chart), and
  full-projective (`n == |F| + 1`) supports.
- **Positive-genus and general function fields (`curve`, opt-in):**
  - `code`: primal `EvaluationCode<F>` ($C_L(D, G) = \operatorname{im}(\operatorname{ev}_D)$)
    and differential-free dual `DifferentialCode<F>` ($C_\Omega(D, G) = C_L(D, G)^\perp$)
    with exact rank $\ell(G) - \ell(G - D)$ (including non-injective $\deg G \ge n$),
    lazy Apéry one-point check construction, canonical RREF message bases on
    the lexicographically smallest information set $I_{\mathrm{lex}}$, and
    explicit `ResidueRepresentation<F>` witnesses.
  - `construction`: canonical one-point constructors over any
    `funcfield::curves::Curve` with a distinguished pole, plus flagship
    Hermitian, Norm–Trace, and Suzuki constructors.
  - `decode`: bounded-distance Error-Correcting Pair / Skorobogatov–Vlăduţ
    (`EcpDecoder`) and one-point order-domain Sakata BMS / Feng–Rao
    (`FengRaoDecoder`, with an exact two-tier primal divisor-class certificate).
  - `list`: hard-decision Guruswami–Sudan (`GsDecoder`) and soft-decision
    Kötter–Vardy (`KvDecoder`, dense `QaryView` and sparse `SparseView`) list
    decoders over both primal and dual AG codes, plus `RationalBridge<F>` for
    full-projective genus-0 KV decoding.
- **Encoders, recovery & zero-allocation steady state:**
  Warmed curve `BasisEncoder`, `AperyEncoder`, `SystematicEncoder`,
  `RecoveryPlan`, membership/syndrome queries, `EcpDecoder`, `FengRaoDecoder`,
  `GsDecoder`, `KvDecoder`, and `RationalCode` unique/list decoders execute
  steady-state operations over pre-allocated workspaces with zero heap
  allocations. For measured throughput and latency, see
  [BENCHMARKS.md](BENCHMARKS.md).

## Quick Example

```rust
use ag_codes::list::{CandidateOrder, GsDecoder};
use ag_codes::params::Limits;
use ag_codes::rational::RationalCode;
use fgf::binary::{AES, Polynomial as BinaryPoly};
use fgf::{Elem, FieldElem, FiniteField};
use linear_code::code::Encoder;
use linear_code::decode::UniqueDecoder;

type Gf256 = FiniteField<2, 8, BinaryPoly<AES>>;

let code = RationalCode::<Gf256>::indexed(31, 15, true)?;
let enc = code.basis_encoder();
let mut ews = enc.encoder_workspace()?;
let msg: Vec<Elem<Gf256>> = (1..=15u128)
    .map(|i| Elem::<Gf256>::from_index(i).unwrap())
    .collect();
let mut cw = vec![Elem::<Gf256>::ZERO; 31];
enc.encode_into(&msg, &mut cw, &mut ews)?;

// Corrupt 5 coordinates and uniquely recover the codeword.
let mut rx = cw.clone();
for pos in [0usize, 7, 15, 22, 30] {
    rx[pos] += Elem::<Gf256>::from_index((pos as u128) + 1).unwrap();
}
let mut uws = code.decode_workspace()?;
let mut out = vec![Elem::<Gf256>::ZERO; 31];
let report = code.decode_into(&rx, &[], &mut out, &mut uws)?;
assert_eq!(report.unflagged_errors(), 5);
assert_eq!(out, cw);

// List-decode beyond the unique half-distance bound.
let gs = GsDecoder::for_rational_binary(code, 9, Limits::default())?
    .with_order(CandidateOrder::BestFirst);
let mut gws = gs.workspace()?;
let mut list = gs.candidate_list()?;
let _ = gs.decode_into(&rx, &mut gws, &mut list)?;
assert_eq!(list.get(0).unwrap().codeword(), cw.as_slice());
# Ok::<(), ag_codes::error::Error>(())
```

## Features

| Feature | Effect |
| --- | --- |
| `default` | Enables `std` and `simd` |
| `std` | Forwards `*/std` to active dependencies; without defaults, `#![no_std]` + `alloc` |
| `simd` | Implies `std`; forwards `*/simd` to active dependencies |
| `simd512` | Implies `simd`; forwards `*/simd512` to active dependencies |
| `matrix` | Enables `gfm` and `linear-code/matrix` for `RationalCode::to_dense` |
| `curve` | Implies `matrix`; enables positive-genus `code`, `construction`, `RationalBridge`, `AperyEncoder`, `EcpDecoder`, `FengRaoDecoder`, curve GS/KV, and full-projective genus-0 KV |
| `parallel` | Implies `std` (not `curve`); enables Rayon-backed `*_par_into` batch decoding |

## License

MIT — see [LICENSE](LICENSE).
