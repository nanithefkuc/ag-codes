# Benchmarks

## How to Read These Results

- Host order in every numeric cell: **Willow Cove / Golden Cove** (`-` means not measured or unsupported).
- Main tables report each host's native best tier: `v4x` on Willow Cove (`--all-features`, enabling `simd512`) and `v3_gfni_crypto` on Golden Cove (`--all-features`). Field-specific resolved backends reported by `fgf`: `GF(2^8)` runs on `v4x` / `v3_gfni_crypto`; small sub-byte fields `GF(2^4)` and `GF(2^3)` use scalar lookup tables (`scalar`). Competitor libraries select their own SIMD paths at runtime.
- Direction: lower latency is better. Units appear in column headers only.
- Rust timings are Criterion medians (`median.point_estimate`) from exclusive `precision` sessions (`100` samples, `1 s` warmup, `3 s` measurement window, `RAYON_NUM_THREADS=1`, ASLR disabled via `setarch -R`).
- Out-of-tree SageMath (`passagemath-modules 10.8.17`, GPL-3.0) timings report medians of 5 timed rounds (except single-round Hermitian `GF(2^16)` construction) executed strictly outside this repository and its Cargo dependency graph.

## Hosts & Provenance

| Microarchitecture | CPU Model | Native Tier | OS | Rust | Revision |
| --- | --- | --- | --- | --- | --- |
| Tiger Lake (Willow Cove) | Intel Core i5-1135G7 | `v4x` | Linux 7.2.7 | 1.100.1 | `0.1.0` (working tree) |
| Alder Lake P-core (Golden Cove) | Intel Core i7-12700K | `v3_gfni_crypto` | Linux 7.2.6 | 1.100.1 | `0.1.0` (working tree) |
| ARMv9-A (aarch64) | - | - | - | - | - |

| Setting | Value |
| --- | --- |
| Execution | One pinned isolated core per host, exclusive benchmark lock (`precision`), `RAYON_NUM_THREADS=1`, ASLR disabled (`setarch -R`) |
| Profile | `[profile.bench]`: thin LTO, one codegen unit |
| Tier evidence | `tests/backend.rs` passes with `AG_CODES_REQUIRE_TIER=v4x` (Willow Cove), `AG_CODES_REQUIRE_TIER=v3_gfni_crypto` (Golden Cove), and `just test tiers-strict` |
| Workspace dependencies | `fgf` 4.5.1, `gfm` 2.3.0, `poly-ring` 2.5.0, `funcfield` 0.1.1, `order-domain` 0.1.1, `linear-code` 0.2.1, `softmetric` 0.1.1, `key-equation-engine` 0.1.1, `gs-engine` 0.2.1, `fengrao-engine` 0.1.1, `grs-codec` 0.1.0 |
| Rust competitors (`benches/competitors.rs`) | `grs-codec` 0.1.0 (in-ecosystem direct baseline), `reed-solomon` 0.2.1 (MIT OR Apache-2.0), `gf256` 0.3.1 (BSD-3-Clause), `reed-solomon-turbo` 0.1.1 (Apache-2.0 OR MIT), `reed-solomon-erasure` 6.0.0 (MIT, `simd-accel`), `reed-solomon-simd` 3.1.0 (MIT) |
| External copyleft reference (out-of-tree only) | `passagemath-modules` 10.8.17 (SageMath coding theory module, GPL-3.0); never linked, vendored, or included in this repository |

## Genus-0 Competitor Matrix

### Unique Error Correction: `RS(255, 223)` over `GF(2^8)`

Decode one 255-symbol codeword carrying the stated number of symbol errors (no erasures).

| Errors | `ag-codes` `RationalCode` (`ns/op`) | `grs-codec` direct (`ns/op`) | `reed-solomon` (`ns/op`) | `gf256` `rs255w223` (`ns/op`) |
| ---: | ---: | ---: | ---: | ---: |
| 8 | 2,591.0 / 1,364.2 | 2,596.2 / 1,369.1 | 70,447 / 42,163 | 85,247 / 52,403 |
| 16 | 5,106.3 / 2,597.5 | 5,138.2 / 2,592.3 | 79,027 / 47,032 | 95,122 / 58,099 |

### Matched-Geometry Shard Erasure Coding over `GF(2^8)`

`ag-codes` delegates multi-word shard batching to `grs-codec` via `RationalCode::as_grs()` (parity-only on encode, missing-only on recovery). Recovery erases the first `n - k` shards and reconstructs them from the remaining `k`.

| Operation | Geometry | `ag-codes` (`as_grs()`) (`ns/op`) | `reed-solomon-turbo` (`ns/op`) | `reed-solomon-erasure` (`ns/op`) |
| --- | --- | ---: | ---: | ---: |
| Encode | 20/16 × 1,024 B | 431.84 / 357.67 | 477.32 / 389.72 | 2,222.6 / 1,388.3 |
| Recover | 20/16 × 1,024 B | 475.06 / 374.86 | 547.33 / 426.41 | 2,479.3 / 1,575.5 |
| Encode | 40/32 × 4,096 B | 6,121.5 / 5,497.5 | 7,440.9 / 6,555.6 | 36,483 / 22,159 |
| Recover | 40/32 × 4,096 B | 6,182.7 / 5,602.7 | 7,433.5 / 6,623.2 | 34,364 / 21,898 |

### Matched-Geometry Shard Erasure Coding over `GF(2^16)`

| Operation | Geometry | `ag-codes` (`as_grs()`) (`ns/op`) | `reed-solomon-simd` Leopard (`ns/op`) | `reed-solomon-erasure` `galois_16` (`ns/op`) |
| --- | --- | ---: | ---: | ---: |
| Encode | 20/16 × 1,024 B | 996.69 / 741.92 | 1,705.7 / 999.70 | 44,716 / 21,378 |
| Recover | 20/16 × 1,024 B | 1,055.8 / 759.59 | 244,390 / 132,720 | 43,293 / 21,604 |

## Genus-0 Panel (`benches/rational.rs`)

| Code | Field (Backend) | Operation | Latency (`ns/op`) |
| --- | --- | --- | ---: |
| `RS(255, 223)` | `GF(2^8)` (`v4x` / `v3_gfni_crypto`) | `BasisEncoder::encode_into` | 2,247.1 / 1,353.5 |
| `RS(255, 223)` | `GF(2^8)` (`v4x` / `v3_gfni_crypto`) | `SystematicEncoder::encode_into` | 40,269 / 20,320 |
| `RS(255, 223)` | `GF(2^8)` (`v4x` / `v3_gfni_crypto`) | `RecoveryPlan::recover_into` (32 erasures) | 41,016 / 21,272 |
| `RS(255, 223)` | `GF(2^8)` (`v4x` / `v3_gfni_crypto`) | `UniqueDecoder::decode_into` (8 errors) | 2,419.3 / 1,259.9 |
| `RS(255, 223)` | `GF(2^8)` (`v4x` / `v3_gfni_crypto`) | `UniqueDecoder::decode_into` (16 errors) | 5,126.9 / 2,598.7 |
| `RS(15, 5)` | `GF(2^4)` (`scalar`) | `GsDecoder::decode_into` (radius 6) | 243,350 / 114,980 |
| `RS(15, 5)` | `GF(2^4)` (`scalar`) | `KvDecoder::decode_into` (cost 32, `ProportionalFill`) | 322,000 / 135,030 |

## Positive-Genus AG Curve Panel (`benches/curve.rs`, feature `curve`)

| Curve & Code | Parameters | Field (Backend) | Operation | Latency (`ns/op`) |
| --- | --- | --- | --- | ---: |
| Hermitian `C_L(D, 5 P_∞)` | `n = 8, k = 5, g = 1` | `GF(2^2)` (`scalar`) | `BasisEncoder::encode_into` | 337.22 / 157.78 |
| Hermitian `C_Ω(D, 5 P_∞)` | `n = 8, k = 3, g = 1` | `GF(2^2)` (`scalar`) | `BasisEncoder::encode_into` | 220.44 / 104.56 |
| Hermitian `C_L(D, 5 P_∞)` | `n = 8, k = 5, g = 1` | `GF(2^2)` (`scalar`) | `EcpDecoder::decode_packed_into` (1 error) | 859.83 / 411.85 |
| Hermitian `C_Ω(D, 5 P_∞)` | `n = 8, k = 3, g = 1` | `GF(2^2)` (`scalar`) | `EcpDecoder::decode_packed_into` (1 error) | 1,587.6 / 771.82 |
| Hermitian `C_L(D, 24 P_∞)` | `n = 64, k = 19, g = 6` | `GF(2^4)` (`scalar`) | `BasisEncoder::encode_into` | 23,266 / 10,791 |
| Hermitian `C_L(D, 24 P_∞)` | `n = 64, k = 19, g = 6` | `GF(2^4)` (`scalar`) | `AperyEncoder::encode_into` | 23,938 / 10,774 |
| Hermitian `C_L(D, 24 P_∞)` | `n = 64, k = 19, g = 6` | `GF(2^4)` (`scalar`) | `SystematicEncoder::encode_into` | 23,976 / 10,773 |
| Hermitian `C_L(D, 24 P_∞)` | `n = 64, k = 19, g = 6` | `GF(2^4)` (`scalar`) | `RecoveryPlan::recover_into` (8 erasures) | 22,248 / 10,152 |
| Hermitian `C_Ω(D, 24 P_∞)` | `n = 64, k = 45, g = 6` | `GF(2^4)` (`scalar`) | `EcpDecoder::decode_packed_into` (3 errors) | 41,869 / 20,155 |
| Hermitian `C_Ω(D, 24 P_∞)` | `n = 64, k = 45, g = 6` | `GF(2^4)` (`scalar`) | `FengRaoDecoder::decode_packed_into` (5 errors) | 60,705 / 27,985 |
| Hermitian `C_L(D, 24 P_∞)` | `n = 64, k = 19, g = 6` | `GF(2^4)` (`scalar`) | `EcpDecoder::decode_packed_into` (8 errors) | 241,910 / 114,390 |
| Hermitian `C_L(D, 24 P_∞)` | `n = 64, k = 19, g = 6` | `GF(2^4)` (`scalar`) | `FengRaoDecoder::decode_packed_into` (8 errors) | 158,860 / 72,930 |
| Hermitian `C_L(D, 10 P_∞)` | `n = 64, k = 6, g = 6` | `GF(2^4)` (`scalar`) | `GsDecoder::decode_into` (radius 28) | 75,810,000 / 35,362,000 |
| Hermitian `C_L(D, 10 P_∞)` | `n = 64, k = 6, g = 6` | `GF(2^4)` (`scalar`) | `KvDecoder::decode_into` (cost 32, `ProportionalFill`) | 1,447,200 / 603,440 |
| Suzuki `C_Ω(D, 36 P_∞)` | `n = 64, k = 41, g = 14` | `GF(2^3)` (`scalar`) | `FengRaoDecoder::decode_packed_into` (4 errors) | 39,994 / 19,527 |

## Out-of-Tree Positive-Genus Reference: SageMath (`passagemath-modules 10.8.17`)

No direct non-copyleft competitor was found for positive-genus algebraic geometry codes. SageMath (`passagemath-modules 10.8.17`, GPL-3.0) is included strictly as an out-of-tree external reference, measured in a separate Python process using its polynomial-time algebraic AG decoder (not brute-force syndrome lookup). No copyleft source code, APIs, bindings, or binaries exist in this repository.

| Curve & Code | Operation | `ag-codes` (`µs/op`) | SageMath (`µs/op`) |
| --- | --- | ---: | ---: |
| Hermitian `GF(4)`, `m = 5` (`[8, 5]` / `[8, 3]`) | Construct both `C_L` & `C_Ω` | - | 721,889 / 334,723 |
| Hermitian `GF(4)`, `m = 5`, `C_L(D, 5 P_∞)` | Encode | 0.337 / 0.158 | 13.95 / 6.97 |
| Hermitian `GF(4)`, `m = 5`, `C_Ω(D, 5 P_∞)` | Encode | 0.220 / 0.105 | 10.39 / 5.06 |
| Hermitian `GF(4)`, `m = 5`, `C_L(D, 5 P_∞)` | Decode (1 error; `EcpDecoder` vs algebraic AG decoder, radius 1) | 0.860 / 0.412 | 1,158 / 521 |
| Hermitian `GF(4)`, `m = 5`, `C_Ω(D, 5 P_∞)` | Decode (1 error; `EcpDecoder` vs algebraic AG decoder, radius 2) | 1.588 / 0.772 | 982 / 442 |
| Hermitian `GF(16)`, `m = 24` (`[64, 19]` / `[64, 45]`) | Construct both `C_L` & `C_Ω` (1 round) | - | 70,589,563 / 32,793,213 |
| Hermitian `GF(16)`, `m = 24`, `C_L(D, 24 P_∞)` | Encode | 23.27 / 10.79 | 80.7 / 40.5 |
| Hermitian `GF(16)`, `m = 24`, `C_L(D, 24 P_∞)` | Decode (8 errors; `EcpDecoder` vs algebraic AG decoder, radius 19) | 241.9 / 114.4 | 15,248 / 7,963 |
| Hermitian `GF(16)`, `m = 24`, `C_Ω(D, 24 P_∞)` | Decode (3 errors; `EcpDecoder` vs algebraic AG decoder, radius 6) | 41.87 / 20.16 | 14,193 / 7,381 |

## Unstable Cells

None. All Rust Criterion cases had tight 100-sample confidence intervals, and all SageMath 5-round timings stayed within tight bounds under exclusive pinning (`hermitian_gf16_m24` construction is single-round).

## Caveats & Measurement Details

- Every Rust benchmark constructs codes, encoders, recovery plans, decoders, workspaces, and output buffers outside the timed loop; correctness assertions run before timing begins.
- `reed-solomon-erasure`, `reed-solomon-turbo`, and `reed-solomon-simd` operate on the same shard geometries (`20/16 × 1,024 B`, `40/32 × 4,096 B`) as `RationalCode::as_grs()`; full multi-geometry shard comparisons including native C/Go libraries live in `grs-codec/BENCHMARKS.md`.
- For Hermitian `GF(16)`, `m = 24`, `C_L` on 8 errors, `ag-codes` also provides a faster one-point `FengRaoDecoder` path (see the positive-genus curve panel above).
- Out-of-tree genus-0 Guruswami–Sudan list decoding was omitted because the packaged `passagemath-modules 10.8.17` build lacked the symbolic-ring dependency required by its list decoder.
- `ARMv9-A (aarch64)` (`NEON` / `SVE2`) was unreachable during measurement and is listed as unverified (`-`).
