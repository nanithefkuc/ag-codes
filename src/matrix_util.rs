//! Internal dense linear-algebra helpers over `gfm` and `linear-code` (`curve`).

use alloc::vec;
use alloc::vec::Vec;

use fgf::{Elem, FieldBuffer, FieldElem, ops};
use gfm::dense::{Matrix, Ple, mul_into};

use crate::error::Error;
use crate::geometry::{checked_mul, try_reserve_vec, try_vec_elem};

pub(crate) fn zeros_matrix<F: FieldBuffer>(
    rows: usize,
    cols: usize,
    resource: &'static str,
) -> Result<Matrix<F>, Error> {
    Matrix::zeros(rows, cols).map_err(|_| Error::GeometryOverflow { resource })
}

pub(crate) fn transpose<F: FieldBuffer>(m: &Matrix<F>) -> Result<Matrix<F>, Error> {
    let rows = m.rows();
    let cols = m.cols();
    let mut out = zeros_matrix(cols, rows, "transposed matrix")?;
    for r in 0..rows {
        for c in 0..cols {
            out.set(c, r, m.get(r, c));
        }
    }
    Ok(out)
}

/// Lexicographically smallest independent row indices of `m` via
/// `Ple::decompose(m^T).col_rank_profile()` (never `Ple::pivot_rows()`).
pub(crate) fn lex_independent_rows<F: FieldBuffer>(m: &Matrix<F>) -> Result<Vec<usize>, Error> {
    if m.rows() == 0 || m.cols() == 0 {
        return Ok(Vec::new());
    }
    let mt = transpose(m)?;
    let ple = Ple::decompose(mt);
    Ok(ple.col_rank_profile().to_vec())
}

/// Extract the selected rows of `m` in the exact order given by `rows`.
pub(crate) fn restrict_rows<F: FieldBuffer>(
    m: &Matrix<F>,
    rows: &[usize],
) -> Result<Matrix<F>, Error> {
    let cols = m.cols();
    let mut out = zeros_matrix(rows.len(), cols, "row-restricted matrix")?;
    for (dst_r, &src_r) in rows.iter().enumerate() {
        out.row_mut(dst_r).copy_from_slice(m.row(src_r));
    }
    Ok(out)
}

/// Extract the selected columns of `m` in the exact order given by `cols`.
pub(crate) fn restrict_cols<F: FieldBuffer>(
    m: &Matrix<F>,
    cols: &[usize],
) -> Result<Matrix<F>, Error> {
    let rows = m.rows();
    let bytes = F::BYTES;
    let mut out = zeros_matrix(rows, cols.len(), "column-restricted matrix")?;
    for r in 0..rows {
        let src = m.row(r);
        let dst = out.row_mut(r);
        for (dst_c, &src_c) in cols.iter().enumerate() {
            let s0 = src_c * bytes;
            let d0 = dst_c * bytes;
            dst[d0..d0 + bytes].copy_from_slice(&src[s0..s0 + bytes]);
        }
    }
    Ok(out)
}

/// Invert a square `k x k` matrix, returning [`Error::NotInformationSet`] if singular.
pub(crate) fn invert_square<F: FieldBuffer>(m: Matrix<F>) -> Result<Matrix<F>, Error> {
    let k = m.rows();
    debug_assert_eq!(k, m.cols());
    if k == 0 {
        return zeros_matrix(0, 0, "empty inverse");
    }
    let ple = Ple::decompose(m);
    if ple.rank() != k {
        return Err(Error::NotInformationSet);
    }
    let mut inv = zeros_matrix(k, k, "square matrix inverse")?;
    ple.inverse_into(&mut inv)
        .map_err(|_| Error::NotInformationSet)?;
    Ok(inv)
}

pub(crate) fn multiply_matrices<F: FieldBuffer>(
    a: &Matrix<F>,
    b: &Matrix<F>,
) -> Result<Matrix<F>, Error> {
    debug_assert_eq!(a.cols(), b.rows());
    let mut out = zeros_matrix(a.rows(), b.cols(), "matrix product")?;
    if a.rows() > 0 && b.cols() > 0 && a.cols() > 0 {
        mul_into(&mut out, a, b);
    }
    Ok(out)
}

/// Compute the systematic generator matrix `G_sys = G_I^{-1} * G` for an
/// independent `k x n` generator matrix `generator` and ordered information set `info`.
pub(crate) fn systematic_transform<F: FieldBuffer>(
    generator: &Matrix<F>,
    info: &[usize],
) -> Result<Matrix<F>, Error> {
    let k = generator.rows();
    let n = generator.cols();
    debug_assert_eq!(info.len(), k);
    if k == 0 {
        return zeros_matrix(0, n, "empty systematic transform");
    }
    let restricted = restrict_cols(generator, info)?;
    let inv = invert_square(restricted)?;
    multiply_matrices(&inv, generator)
}

/// Given any spanning generator matrix `generator` (`r x n`) of a code `C`, return
/// `(i_lex, g_rref)` where:
/// - `i_lex` is the lexicographically smallest information set of `C`, and
/// - `g_rref` is the mathematically unique Reduced Row Echelon Form (RREF)
///   generator matrix of `C` (`g_rref[:, i_lex] == I_k`).
pub(crate) fn canonical_rref_from_generator<F: FieldBuffer>(
    generator: &Matrix<F>,
) -> Result<(Vec<usize>, Matrix<F>), Error> {
    let n = generator.cols();
    if generator.rows() == 0 || n == 0 {
        return Ok((Vec::new(), zeros_matrix(0, n, "empty rref generator")?));
    }
    let ple = Ple::decompose(generator.clone());
    let rank = ple.rank();
    if rank == 0 {
        return Ok((Vec::new(), zeros_matrix(0, n, "zero rref generator")?));
    }
    let i_lex = ple.col_rank_profile().to_vec();
    if rank == n {
        let id = Matrix::identity(n).map_err(|_| Error::GeometryOverflow {
            resource: "identity generator",
        })?;
        return Ok((i_lex, id));
    }
    // Extract `rank` independent rows of `generator` (row span is identical regardless of which
    // independent rows we pick, and `G_I^{-1} * G_indep` is mathematically unique!).
    let indep = if rank == generator.rows() {
        generator.clone()
    } else {
        restrict_rows(generator, ple.pivot_rows())?
    };
    let g_rref = systematic_transform(&indep, &i_lex)?;
    Ok((i_lex, g_rref))
}

/// Given a check matrix `h` (`m x n`) defining `C = ker(H)`, compute:
/// - `h_rank`: exact rank of `H` (`m_rank`),
/// - `i_lex`: lexicographically smallest information set of `C` (size `n - m_rank`),
/// - `g_rref`: unique RREF generator matrix of `C` (`(n - m_rank) x n`),
///   independent of `H`'s row ordering and `Ple::right_kernel_into` permutations.
pub(crate) fn differential_kernel_rref<F: FieldBuffer>(
    h: &Matrix<F>,
    n: usize,
) -> Result<(usize, Vec<usize>, Matrix<F>), Error> {
    if n == 0 {
        return Ok((0, Vec::new(), zeros_matrix(0, 0, "empty kernel")?));
    }
    if h.rows() == 0 {
        let id = Matrix::identity(n).map_err(|_| Error::GeometryOverflow {
            resource: "full-space generator",
        })?;
        return Ok((0, (0..n).collect(), id));
    }
    let ple = Ple::decompose(h.clone());
    let h_rank = ple.rank();
    if h_rank == 0 {
        let id = Matrix::identity(n).map_err(|_| Error::GeometryOverflow {
            resource: "full-space generator",
        })?;
        return Ok((0, (0..n).collect(), id));
    }
    let k = n - h_rank;
    if k == 0 {
        return Ok((h_rank, Vec::new(), zeros_matrix(0, n, "zero kernel")?));
    }
    let mut kernel_cols = zeros_matrix(n, k, "right kernel")?;
    ple.right_kernel_into(&mut kernel_cols);
    let kernel_rows = transpose(&kernel_cols)?;
    let (i_lex, g_rref) = canonical_rref_from_generator(&kernel_rows)?;
    debug_assert_eq!(i_lex.len(), k);
    Ok((h_rank, i_lex, g_rref))
}

/// Compute a canonical full-row-rank parity-check matrix `H` (`(n - k) x n`)
/// for a generator matrix `generator` (`k x n`, rank `k`), orthogonal to `generator`.
pub(crate) fn canonical_check_from_generator<F: FieldBuffer>(
    generator: &Matrix<F>,
    n: usize,
) -> Result<Matrix<F>, Error> {
    if generator.rows() == 0 {
        return Matrix::identity(n).map_err(|_| Error::GeometryOverflow {
            resource: "zero-code check matrix",
        });
    }
    let ple = Ple::decompose(generator.clone());
    let k = ple.rank();
    if k == 0 {
        return Matrix::identity(n).map_err(|_| Error::GeometryOverflow {
            resource: "zero-code check matrix",
        });
    }
    let m = n - k;
    if m == 0 {
        return zeros_matrix(0, n, "full-space check matrix");
    }
    let mut kernel_cols = zeros_matrix(n, m, "generator right kernel")?;
    ple.right_kernel_into(&mut kernel_cols);
    let kernel_rows = transpose(&kernel_cols)?;
    let (_, h_rref) = canonical_rref_from_generator(&kernel_rows)?;
    Ok(h_rref)
}

/// Pack each row of an `r x n` matrix into canonical `fgf::ops::pack` byte slices.
pub(crate) fn pack_matrix_rows<F: FieldBuffer>(m: &Matrix<F>) -> Result<Vec<Vec<u8>>, Error> {
    let rows = m.rows();
    let cols = m.cols();
    let row_bytes = checked_mul(cols, F::BYTES, "packed matrix row bytes")?;
    let mut packed = try_reserve_vec(rows, "packed matrix rows")?;
    for r in 0..rows {
        let mut buf = try_vec_elem(0u8, row_bytes, "packed matrix row")?;
        buf.copy_from_slice(m.row(r));
        packed.push(buf);
    }
    Ok(packed)
}

/// Zero-allocation SIMD linear combination `out = sum_i coeffs[i] * packed_rows[i]`
/// using `fgf::ops::mul_add` and `fgf::ops::unpack`.
pub(crate) fn eval_packed_rows_into<F: FieldBuffer>(
    packed_rows: &[Vec<u8>],
    coeffs: &[Elem<F>],
    packed_out: &mut [u8],
    out: &mut [Elem<F>],
) {
    debug_assert_eq!(packed_rows.len(), coeffs.len());
    debug_assert_eq!(packed_out.len(), out.len() * F::BYTES);
    packed_out.fill(0);
    for (row, &c) in packed_rows.iter().zip(coeffs.iter()) {
        if !c.is_zero() {
            ops::mul_add::<F>(packed_out, c, row);
        }
    }
    ops::unpack::<F>(out, packed_out);
}

/// Zero-allocation SIMD syndrome computation `out[r] = <packed_checks[r], packed_word>`.
pub(crate) fn compute_syndromes_packed_into<F: FieldBuffer>(
    packed_checks: &[Vec<u8>],
    word: &[Elem<F>],
    packed_word: &mut [u8],
    out: &mut [Elem<F>],
) {
    debug_assert_eq!(packed_checks.len(), out.len());
    debug_assert_eq!(packed_word.len(), word.len() * F::BYTES);
    ops::pack::<F>(packed_word, word);
    for (dst, check_row) in out.iter_mut().zip(packed_checks.iter()) {
        *dst = ops::dot_product::<F>(check_row, packed_word);
    }
}

/// Zero-allocation membership test: returns `true` iff every check dot product is zero.
pub(crate) fn check_membership_packed<F: FieldBuffer>(
    packed_checks: &[Vec<u8>],
    word: &[Elem<F>],
    packed_word: &mut [u8],
) -> bool {
    debug_assert_eq!(packed_word.len(), word.len() * F::BYTES);
    ops::pack::<F>(packed_word, word);
    packed_checks
        .iter()
        .all(|row| ops::dot_product::<F>(row, packed_word).is_zero())
}

/// Build a `Matrix<F>` (`k x n`) from `order_domain::eval::EvaluationTable<F>`.
pub(crate) fn eval_table_to_matrix<F: FieldBuffer>(
    table: &order_domain::eval::EvaluationTable<F>,
) -> Result<Matrix<F>, Error> {
    let rows = table.basis_count();
    let cols = table.point_count();
    let live_bytes = checked_mul(cols, F::BYTES, "eval table packed bytes")?;
    let mut mat = zeros_matrix(rows, cols, "eval table matrix")?;
    for r in 0..rows {
        mat.row_mut(r)
            .copy_from_slice(&table.basis_row(r)[..live_bytes]);
    }
    Ok(mat)
}

/// Multiply a row vector `v` (`1 x a`) by a matrix `m` (`a x b`) into `out` (`b`), zero-alloc.
pub(crate) fn row_vec_mul_matrix_into<F: FieldBuffer>(
    v: &[Elem<F>],
    m: &Matrix<F>,
    out: &mut [Elem<F>],
) {
    debug_assert_eq!(v.len(), m.rows());
    debug_assert_eq!(out.len(), m.cols());
    out.fill(Elem::<F>::ZERO);
    for (r, &coeff) in v.iter().enumerate() {
        if coeff.is_zero() {
            continue;
        }
        for (c, dst) in out.iter_mut().enumerate() {
            *dst += coeff * m.get(r, c);
        }
    }
}

/// Count exact nongaps `<= max_order` in a numerical semigroup given its
/// multiplicity `m1` and Apéry set `apery_set`.
pub(crate) fn count_nongaps_up_to(m1: usize, apery_set: &[usize], max_order: usize) -> usize {
    debug_assert_eq!(apery_set.len(), m1);
    let mut count = 0usize;
    for &a_r in apery_set {
        if a_r <= max_order {
            count += 1 + (max_order - a_r) / m1;
        }
    }
    count
}

/// Minimal generating set from `(m1, apery_set)` suitable for `NumericalSemigroup::new`.
pub(crate) fn semigroup_generators_from_apery(m1: usize, apery_set: &[usize]) -> Vec<usize> {
    let mut gens = vec![m1];
    for &a_r in apery_set.iter().skip(1) {
        gens.push(a_r);
    }
    gens.sort_unstable();
    gens.dedup();
    gens
}

#[cfg(test)]
mod tests {
    use fgf::prime::Residue;
    use fgf::{Elem, FiniteField};

    use super::*;

    type F5 = FiniteField<5, 1, Residue>;

    #[test]
    fn empty_zero_and_full_rank_matrix_edges() {
        let m00 = zeros_matrix::<F5>(0, 0, "m00").unwrap();
        assert_eq!(lex_independent_rows(&m00).unwrap(), Vec::<usize>::new());
        assert_eq!(invert_square(m00.clone()).unwrap().rows(), 0);
        assert_eq!(systematic_transform(&m00, &[]).unwrap().rows(), 0);
        let (il, gr) = canonical_rref_from_generator(&m00).unwrap();
        assert!(il.is_empty() && gr.rows() == 0);
        let (hr, il2, gr2) = differential_kernel_rref(&m00, 0).unwrap();
        assert_eq!(hr, 0);
        assert!(il2.is_empty() && gr2.rows() == 0);

        // Zero matrix of nonzero shape
        let z23 = zeros_matrix::<F5>(2, 3, "z23").unwrap();
        let (il_z, gr_z) = canonical_rref_from_generator(&z23).unwrap();
        assert!(il_z.is_empty() && gr_z.rows() == 0);
        let (hr_z, il_dz, gr_dz) = differential_kernel_rref(&z23, 3).unwrap();
        assert_eq!(hr_z, 0);
        assert_eq!(il_dz, [0, 1, 2]);
        assert_eq!(gr_dz.rows(), 3);
        let chk_z = canonical_check_from_generator(&z23, 3).unwrap();
        assert_eq!(chk_z.rows(), 3);

        // Full-rank square matrix & redundant rows
        let mut red = zeros_matrix::<F5>(2, 2, "red").unwrap();
        red.set(0, 0, Elem::<F5>::ONE);
        red.set(1, 0, Elem::<F5>::ONE);
        assert_eq!(
            invert_square(red.clone()).unwrap_err(),
            Error::NotInformationSet
        );
        let (il_r, gr_r) = canonical_rref_from_generator(&red).unwrap();
        assert_eq!(il_r, [0]);
        assert_eq!(gr_r.rows(), 1);

        let id = Matrix::<F5>::identity(3).unwrap();
        let (il_f, gr_f) = canonical_rref_from_generator(&id).unwrap();
        assert_eq!(il_f, [0, 1, 2]);
        assert_eq!(gr_f.rows(), 3);
        let chk_f = canonical_check_from_generator(&id, 3).unwrap();
        assert_eq!(chk_f.rows(), 0);

        // 0-row check matrix
        let h0 = zeros_matrix::<F5>(0, 3, "h0").unwrap();
        let (hr0, il0, _) = differential_kernel_rref(&h0, 3).unwrap();
        assert_eq!(hr0, 0);
        assert_eq!(il0, [0, 1, 2]);

        // Zero-row generator check matrix
        let chk0 = canonical_check_from_generator(&h0, 3).unwrap();
        assert_eq!(chk0.rows(), 3);
    }
}
