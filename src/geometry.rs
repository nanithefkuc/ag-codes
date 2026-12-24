//! Internal geometry checks, checked allocation helpers, and provenance tokens.

#[cfg(feature = "curve")]
use alloc::sync::Arc;
use alloc::vec::Vec;
use core::mem::size_of;

use crate::error::Error;

/// Opaque reference-counted provenance identity token for codes and plans.
#[cfg(feature = "curve")]
#[derive(Clone, Debug)]
pub(crate) struct IdentityToken(Arc<()>);

#[cfg(feature = "curve")]
impl IdentityToken {
    #[inline]
    pub(crate) fn new() -> Self {
        Self(Arc::new(()))
    }

    #[inline]
    pub(crate) fn same(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }
}

#[inline]
pub(crate) fn checked_mul(a: usize, b: usize, resource: &'static str) -> Result<usize, Error> {
    a.checked_mul(b).ok_or(Error::GeometryOverflow { resource })
}

pub(crate) fn try_reserve_vec<T>(len: usize, resource: &'static str) -> Result<Vec<T>, Error> {
    let bytes = checked_mul(len, size_of::<T>(), resource)?;
    let mut vec = Vec::new();
    vec.try_reserve_exact(len)
        .map_err(|_| Error::ReserveFailed { bytes })?;
    Ok(vec)
}

pub(crate) fn try_vec_elem<T: Clone>(
    elem: T,
    len: usize,
    resource: &'static str,
) -> Result<Vec<T>, Error> {
    let mut vec = try_reserve_vec(len, resource)?;
    vec.resize(len, elem);
    Ok(vec)
}

pub(crate) fn ensure_vec_len<T: Clone>(
    vec: &mut Vec<T>,
    len: usize,
    fill: T,
    resource: &'static str,
) -> Result<(), Error> {
    let bytes = checked_mul(len, size_of::<T>(), resource)?;
    if vec.capacity() < len {
        vec.try_reserve(len - vec.len())
            .map_err(|_| Error::ReserveFailed { bytes })?;
    }
    vec.clear();
    vec.resize(len, fill);
    Ok(())
}

/// Validate an unordered slice of distinct coordinate indices in `0..length`,
/// populating `mask` (`mask.len() == length`).
#[track_caller]
pub(crate) fn mark_distinct_indices(
    op: &'static str,
    indices: &[usize],
    length: usize,
    mask: &mut [bool],
) {
    debug_assert_eq!(mask.len(), length);
    mask.fill(false);
    for &idx in indices {
        assert!(
            idx < length,
            "{op}: coordinate index {idx} out of bounds for length {length}"
        );
        assert!(!mask[idx], "{op}: duplicate coordinate index {idx}");
        mask[idx] = true;
    }
}

/// Validate distinct coordinate indices in `0..length` and return a boolean mask.
#[track_caller]
pub(crate) fn validate_distinct_indices(
    op: &'static str,
    indices: &[usize],
    length: usize,
) -> Vec<bool> {
    let mut mask = alloc::vec![false; length];
    mark_distinct_indices(op, indices, length, &mut mask);
    mask
}

/// Validate a permutation `new_to_old` of `0..length`.
#[track_caller]
pub(crate) fn validate_permutation(op: &'static str, new_to_old: &[usize], length: usize) {
    assert_eq!(
        new_to_old.len(),
        length,
        "{op}: permutation length {} does not match code length {length}",
        new_to_old.len()
    );
    let _ = validate_distinct_indices(op, new_to_old, length);
}

/// Assert that an actual slice/input length equals `expected` (`E3`).
#[track_caller]
#[inline]
pub(crate) fn assert_len(op: &'static str, kind: &'static str, actual: usize, expected: usize) {
    assert_eq!(
        actual, expected,
        "{op}: {kind} {actual} does not match expected {expected}"
    );
}

/// Assert that a workspace's `(length, dimension)` matches the code geometry (`E3`).
#[track_caller]
#[inline]
pub(crate) fn assert_workspace_geometry(
    op: &'static str,
    ws_length: usize,
    ws_dimension: usize,
    length: usize,
    dimension: usize,
) {
    assert!(
        ws_length == length && ws_dimension == dimension,
        "{op}: workspace geometry ({ws_length}, {ws_dimension}) does not match code geometry ({length}, {dimension})"
    );
}

#[cfg(feature = "curve")]
#[track_caller]
pub(crate) fn assert_same_token(
    op: &'static str,
    expected: &IdentityToken,
    actual: &IdentityToken,
) {
    assert!(
        expected.same(actual),
        "{op}: workspace or plan belongs to a different code or decoder instance"
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn geometry_helpers_happy_paths() {
        assert_len("test", "len", 4, 4);
        assert_workspace_geometry("test", 8, 3, 8, 3);
        let mask = validate_distinct_indices("test", &[2, 0], 4);
        assert_eq!(mask, alloc::vec![true, false, true, false]);
        validate_permutation("test", &[1, 2, 0], 3);
    }

    #[test]
    #[should_panic(expected = "test: len 3 does not match expected 4")]
    fn assert_len_panics_on_mismatch() {
        assert_len("test", "len", 3, 4);
    }

    #[test]
    #[should_panic(expected = "workspace geometry (8, 2) does not match code geometry (8, 3)")]
    fn assert_workspace_geometry_panics_on_mismatch() {
        assert_workspace_geometry("test", 8, 2, 8, 3);
    }
}
