# Unsafe Residue Ledger — `ag-codes`

`ag-codes` enforces `#![forbid(unsafe_code)]` across the entire library
(`src/`), benchmark suite (`benches/`), and every integration test except
`tests/zero_alloc.rs`. All finite-field SIMD kernels live in `fgf` (`X2`),
dense linear algebra (`Ple`) in `gfm`, polynomial arithmetic in `poly-ring`,
order domains in `order-domain`, function fields in `funcfield`, and decoding
engines in `key-equation-engine`, `gs-engine`, and `fengrao-engine`.

## Test-Only Residue

| File | Item | Purpose & Safety Proof |
| --- | --- | --- |
| `tests/zero_alloc.rs` | `CountingAllocator` (`#[allow(unsafe_code)]`) | Global `GlobalAlloc` wrapper forwarding `alloc`/`dealloc` directly to `std::alloc::System` with unchanged `(ptr, layout)` while incrementing a global atomic counter for steady-state zero-allocation verification (`A4`). |
