//! One-point order-domain Sakata BMS + Feng–Rao majority-voting bounded-distance
//! decoding (`fengrao-engine::semigroup`) for one-point [`DifferentialCode`]
//! and divisor-class-certified primal one-point [`EvaluationCode`].

use alloc::vec::Vec;
use core::fmt;

use fengrao_engine::semigroup as fr;
use fgf::{Elem, FieldBuffer, FieldElem, ops};
use linear_code::code::{Code, Dimension};
use linear_code::decode::UniqueDecoder;
use order_domain::bounds::CheckMask;
#[cfg(feature = "parallel")]
use rayon::prelude::*;

use crate::code::differential::build_one_point_apery_table;
use crate::code::residue::certify_one_point_differential;
use crate::code::{DifferentialCode, EvaluationCode};
use crate::decode::DecodeReport;
use crate::error::{Error, map_fengrao_error, map_order_domain_error};
use crate::geometry::{IdentityToken, assert_same_token, checked_mul, try_vec_elem};
use crate::params::Limits;

/// Pre-allocated fixed-shape workspace for [`FengRaoDecoder`].
///
/// Reusing a warmed [`FengRaoWorkspace`] executes typed, packed, and sequential
/// batch decoding with zero steady-state heap allocations (`A4`).
pub struct FengRaoWorkspace<F: FieldBuffer> {
    token: IdentityToken,
    inner: fr::Workspace<F>,
    packed_staging: Vec<u8>,
    packed_twisted: Vec<u8>,
}

impl<F: FieldBuffer> fmt::Debug for FengRaoWorkspace<F> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("FengRaoWorkspace")
            .field("packed_bytes", &self.packed_staging.len())
            .finish_non_exhaustive()
    }
}

/// Optional packed residue twist `(r, r^{-1})` for primal one-point codes
/// `C_L(D, m P) = diag(r)^{-1} · C_Ω(D, m' P)`.
#[derive(Clone)]
struct PackedTwist {
    packed_scale: Vec<u8>,
    packed_inv_scale: Vec<u8>,
}

/// Prepared one-point Feng–Rao / Sakata BMS bounded-distance decoder up to
/// `⌊(d_FR - 1) / 2⌋` unflagged errors (`2e + s < d_FR`).
///
/// - For one-point [`DifferentialCode`] `C_Ω(D, m P)`, builds directly from the
///   small-discovery Apéry algebra and `EvaluationTable::from_apery_values`
///   (reusing the table cached by [`DifferentialCode::one_point`]).
/// - For one-point [`EvaluationCode`] `C_L(D, m P)`, runs the strictly guarded
///   two-tier exact divisor-class certificate (`K + D ~ (n + 2g - 2) P`) and
///   returns [`Error::NotOnePointDualEquivalent`] when no one-point dual
///   reduction exists.
#[derive(Clone)]
pub struct FengRaoDecoder<C: Code>
where
    C::Field: FieldBuffer,
{
    code: C,
    decoder: fr::Decoder<C::Field>,
    twist: Option<PackedTwist>,
    token: IdentityToken,
}

impl<C: Code> fmt::Debug for FengRaoDecoder<C>
where
    C::Field: FieldBuffer,
    C: Dimension,
{
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("FengRaoDecoder")
            .field("length", &self.code.length())
            .field("dimension", &self.code.dimension())
            .field("designed_distance", &self.decoder.designed_distance())
            .finish_non_exhaustive()
    }
}

impl<F: FieldBuffer> FengRaoDecoder<DifferentialCode<F>> {
    /// Prepare a Feng–Rao semigroup decoder for one-point `C_Ω(D, m P)`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::NotOnePoint`] if `code` is not a nonnegative one-point
    /// code, or resource / engine errors under `limits`.
    pub fn for_differential(code: DifferentialCode<F>, limits: Limits) -> Result<Self, Error> {
        let Some((pole, degree)) = code.one_point_pole() else {
            return Err(Error::NotOnePoint);
        };
        let (algebra, eval_table) = if let Some(cached) = code.one_point_cached() {
            (cached.algebra.clone(), cached.eval_table.clone())
        } else {
            build_one_point_apery_table(code.field(), code.places(), pole, degree, limits)?
        };
        let ell_m = algebra.horizon_count();
        limits.check_horizon(ell_m)?;
        let checks = CheckMask::contiguous(ell_m).map_err(map_order_domain_error)?;
        let fr_limits = limits.to_fengrao_limits();
        let decoder =
            fr::Decoder::new(algebra, checks, eval_table, fr_limits).map_err(map_fengrao_error)?;
        Ok(Self {
            code,
            decoder,
            twist: None,
            token: IdentityToken::new(),
        })
    }
}

impl<F: FieldBuffer> FengRaoDecoder<EvaluationCode<F>> {
    /// Prepare a Feng–Rao semigroup decoder for one-point primal `C_L(D, m P)`
    /// via the exact two-tier divisor-class certificate `K + D ~ (n + 2g - 2) P`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::NotOnePoint`] if `code` is not a nonnegative one-point
    /// code, [`Error::NotOnePointDualEquivalent`] if `m' = n + 2g - 2 - m < 0`
    /// or `K + D` is not linearly equivalent to `(n + 2g - 2) P`, or resource
    /// errors under `limits`.
    pub fn for_evaluation(code: EvaluationCode<F>, limits: Limits) -> Result<Self, Error> {
        let Some((pole, m)) = code.one_point_pole() else {
            return Err(Error::NotOnePoint);
        };
        let n = code.length();
        let g = code.field().genus();
        let target = i64::try_from(n)
            .ok()
            .and_then(|nv| nv.checked_add(2_i64.checked_mul(i64::try_from(g).ok()?)?))
            .and_then(|v| v.checked_sub(2))
            .ok_or(Error::GeometryOverflow {
                resource: "n + 2g - 2",
            })?;
        let m_i64 = i64::try_from(m).map_err(|_| Error::GeometryOverflow {
            resource: "one-point degree",
        })?;
        let m_prime_i64 = target - m_i64;
        let Ok(m_prime) = usize::try_from(m_prime_i64) else {
            return Err(Error::NotOnePointDualEquivalent);
        };

        let Some(spd) = certify_one_point_differential(code.field(), code.places(), pole, limits)?
        else {
            return Err(Error::NotOnePointDualEquivalent);
        };

        let (algebra, eval_table) =
            build_one_point_apery_table(code.field(), code.places(), pole, m_prime, limits)?;
        let ell_mp = algebra.horizon_count();
        let checks = CheckMask::contiguous(ell_mp).map_err(map_order_domain_error)?;
        let fr_limits = limits
            .to_fengrao_limits()
            .with_max_horizon(ell_mp.max(limits.max_horizon()));
        let decoder =
            fr::Decoder::new(algebra, checks, eval_table, fr_limits).map_err(map_fengrao_error)?;

        let residues = spd.residues();
        let inv_residues: Vec<Elem<F>> = residues.iter().map(|r| r.inv()).collect();
        let bytes = checked_mul(n, F::BYTES, "fengrao twist scale bytes")?;
        let mut packed_scale = try_vec_elem(0u8, bytes, "fengrao twist scale")?;
        let mut packed_inv_scale = try_vec_elem(0u8, bytes, "fengrao twist inv scale")?;
        ops::pack::<F>(&mut packed_scale, residues);
        ops::pack::<F>(&mut packed_inv_scale, &inv_residues);

        Ok(Self {
            code,
            decoder,
            twist: Some(PackedTwist {
                packed_scale,
                packed_inv_scale,
            }),
            token: IdentityToken::new(),
        })
    }
}

impl<C: Code> FengRaoDecoder<C>
where
    C::Field: FieldBuffer,
{
    /// Borrow the underlying one-point AG code.
    #[inline]
    #[must_use]
    pub const fn code(&self) -> &C {
        &self.code
    }

    /// Feng–Rao order-bound designed distance `d_FR >= 1`.
    #[inline]
    #[must_use]
    pub fn designed_distance(&self) -> usize {
        self.decoder.designed_distance()
    }

    /// Maximum guaranteed unflagged errors with zero erasures,
    /// `min(n, ⌊(d_FR - 1) / 2⌋)`.
    #[inline]
    #[must_use]
    pub fn max_errors(&self) -> usize {
        self.decoder.max_errors()
    }

    /// Maximum supported erasure count `min(n, d_FR - 1)`.
    #[inline]
    #[must_use]
    pub fn max_erasures(&self) -> usize {
        self.decoder.max_erasures()
    }

    /// Maximum guaranteed unflagged errors given `erasures` erased coordinates,
    /// or `None` when `erasures > max_erasures()`.
    #[inline]
    #[must_use]
    pub fn max_errors_for_erasures(&self, erasures: usize) -> Option<usize> {
        self.decoder.max_errors_for_erasures(erasures)
    }

    /// Pre-allocate a fixed-shape zero-steady-state-allocation [`FengRaoWorkspace`].
    ///
    /// # Errors
    ///
    /// Returns [`Error::ResourceLimit`], [`Error::GeometryOverflow`], or
    /// [`Error::ReserveFailed`].
    pub fn workspace(&self) -> Result<FengRaoWorkspace<C::Field>, Error> {
        let inner = self.decoder.workspace().map_err(map_fengrao_error)?;
        let bytes = checked_mul(
            self.code.length(),
            <C::Field as FieldBuffer>::BYTES,
            "fengrao packed staging",
        )?;
        Ok(FengRaoWorkspace {
            token: self.token.clone(),
            inner,
            packed_staging: try_vec_elem(0u8, bytes, "fengrao packed staging")?,
            packed_twisted: try_vec_elem(0u8, bytes, "fengrao packed twisted")?,
        })
    }

    /// Decode a packed received word in place (zero erasures), leaving `word`
    /// byte-for-byte untouched on error.
    ///
    /// # Errors
    ///
    /// Returns [`Error::DecodingFailed`].
    ///
    /// # Panics
    ///
    /// Panics on mismatched word length or foreign workspace (`E3`).
    #[track_caller]
    pub fn decode_packed_into(
        &self,
        word: &mut [u8],
        workspace: &mut FengRaoWorkspace<C::Field>,
    ) -> Result<DecodeReport, Error> {
        self.decode_packed_with_erasures_into(word, &[], workspace)
    }

    /// Decode a packed received word in place with erased coordinates, leaving
    /// `word` byte-for-byte untouched on error.
    ///
    /// # Errors
    ///
    /// Returns [`Error::TooManyErasures`] or [`Error::DecodingFailed`].
    ///
    /// # Panics
    ///
    /// Panics before mutating `word` on mismatched length, out-of-range or
    /// duplicate erasures, or foreign workspace (`E3`).
    #[track_caller]
    pub fn decode_packed_with_erasures_into(
        &self,
        word: &mut [u8],
        erased: &[usize],
        workspace: &mut FengRaoWorkspace<C::Field>,
    ) -> Result<DecodeReport, Error> {
        assert_same_token(
            "FengRaoDecoder::decode_packed_with_erasures_into",
            &self.token,
            &workspace.token,
        );
        let expected = self.code.length() * <C::Field as FieldBuffer>::BYTES;
        assert_eq!(
            word.len(),
            expected,
            "FengRaoDecoder::decode_packed_with_erasures_into: word byte length {} != {expected}",
            word.len()
        );
        self.decode_packed_raw(
            word,
            erased,
            &mut workspace.inner,
            &mut workspace.packed_twisted,
        )
    }

    fn decode_packed_raw(
        &self,
        word: &mut [u8],
        erased: &[usize],
        inner: &mut fr::Workspace<C::Field>,
        packed_twisted: &mut [u8],
    ) -> Result<DecodeReport, Error> {
        if let Some(twist) = &self.twist {
            // Stage twisted word `y * r` into `packed_twisted` so `word` stays untouched on `Err`.
            ops::mul_elementwise_into::<C::Field>(packed_twisted, word, &twist.packed_scale);
            let outcome = self
                .decoder
                .decode_with_erasures_into(packed_twisted, erased, inner)
                .map_err(map_fengrao_error)?;
            // Untwist corrected codeword back into `word` (`c = c_dual * r^{-1}`).
            ops::mul_elementwise_into::<C::Field>(word, packed_twisted, &twist.packed_inv_scale);
            Ok(DecodeReport::new(
                outcome.unflagged_errors(),
                outcome.erasures(),
            ))
        } else {
            let outcome = self
                .decoder
                .decode_with_erasures_into(word, erased, inner)
                .map_err(map_fengrao_error)?;
            Ok(DecodeReport::new(
                outcome.unflagged_errors(),
                outcome.erasures(),
            ))
        }
    }

    /// Sequentially decode a batch of packed words in place reusing `workspace`.
    /// Validates all lengths before mutating any buffer.
    ///
    /// # Panics
    ///
    /// Panics on mismatched lengths or foreign workspace (`E3`).
    #[track_caller]
    pub fn decode_packed_batch_into(
        &self,
        words: &mut [&mut [u8]],
        workspace: &mut FengRaoWorkspace<C::Field>,
    ) -> Vec<Result<DecodeReport, Error>> {
        assert_same_token(
            "FengRaoDecoder::decode_packed_batch_into",
            &self.token,
            &workspace.token,
        );
        let expected = self.code.length() * <C::Field as FieldBuffer>::BYTES;
        for (i, w) in words.iter().enumerate() {
            assert_eq!(
                w.len(),
                expected,
                "FengRaoDecoder::decode_packed_batch_into: frame {i} byte length {} != {expected}",
                w.len()
            );
        }
        words
            .iter_mut()
            .map(|w| self.decode_packed_into(w, workspace))
            .collect()
    }

    /// Sequentially decode a batch of packed words with per-frame erasures.
    /// Validates all counts, lengths, and erasure indices before mutating any buffer.
    ///
    /// # Panics
    ///
    /// Panics on mismatched counts/lengths, invalid erasures, or foreign workspace (`E3`).
    #[track_caller]
    pub fn decode_packed_batch_with_erasures_into(
        &self,
        words: &mut [&mut [u8]],
        erasures: &[&[usize]],
        workspace: &mut FengRaoWorkspace<C::Field>,
    ) -> Vec<Result<DecodeReport, Error>> {
        assert_same_token(
            "FengRaoDecoder::decode_packed_batch_with_erasures_into",
            &self.token,
            &workspace.token,
        );
        assert_eq!(
            words.len(),
            erasures.len(),
            "FengRaoDecoder::decode_packed_batch_with_erasures_into: word count {} != erasure count {}",
            words.len(),
            erasures.len()
        );
        let n = self.code.length();
        let expected = n * <C::Field as FieldBuffer>::BYTES;
        let mut mask = alloc::vec![false; n];
        for (i, (w, er)) in words.iter().zip(erasures.iter()).enumerate() {
            assert_eq!(
                w.len(),
                expected,
                "FengRaoDecoder::decode_packed_batch_with_erasures_into: frame {i} byte length {} != {expected}",
                w.len()
            );
            crate::geometry::mark_distinct_indices(
                "FengRaoDecoder::decode_packed_batch_with_erasures_into",
                er,
                n,
                &mut mask,
            );
        }
        words
            .iter_mut()
            .zip(erasures.iter())
            .map(|(w, er)| self.decode_packed_with_erasures_into(w, er, workspace))
            .collect()
    }

    /// Parallel Rayon batch decoding over packed words with one workspace per frame.
    ///
    /// # Panics
    ///
    /// Panics on mismatched counts/lengths or foreign workspaces (`E3`).
    #[cfg(feature = "parallel")]
    #[cfg_attr(docsrs, doc(cfg(feature = "parallel")))]
    #[track_caller]
    pub fn decode_packed_batch_par_into(
        &self,
        words: &mut [&mut [u8]],
        workspaces: &mut [FengRaoWorkspace<C::Field>],
    ) -> Vec<Result<DecodeReport, Error>>
    where
        C: Sync,
        C::Field: Send + Sync,
    {
        assert_eq!(
            words.len(),
            workspaces.len(),
            "FengRaoDecoder::decode_packed_batch_par_into: word count {} != workspace count {}",
            words.len(),
            workspaces.len()
        );
        let expected = self.code.length() * <C::Field as FieldBuffer>::BYTES;
        for (i, (w, ws)) in words.iter().zip(workspaces.iter()).enumerate() {
            assert_eq!(
                w.len(),
                expected,
                "FengRaoDecoder::decode_packed_batch_par_into: frame {i} byte length {} != {expected}",
                w.len()
            );
            assert_same_token(
                "FengRaoDecoder::decode_packed_batch_par_into",
                &self.token,
                &ws.token,
            );
        }
        words
            .par_iter_mut()
            .zip(workspaces.par_iter_mut())
            .map(|(w, ws)| self.decode_packed_into(w, ws))
            .collect()
    }

    /// Parallel Rayon batch decoding over packed words with per-frame erasures.
    ///
    /// # Panics
    ///
    /// Panics on mismatched counts/lengths, invalid erasures, or foreign workspaces (`E3`).
    #[cfg(feature = "parallel")]
    #[cfg_attr(docsrs, doc(cfg(feature = "parallel")))]
    #[track_caller]
    pub fn decode_packed_batch_with_erasures_par_into(
        &self,
        words: &mut [&mut [u8]],
        erasures: &[&[usize]],
        workspaces: &mut [FengRaoWorkspace<C::Field>],
    ) -> Vec<Result<DecodeReport, Error>>
    where
        C: Sync,
        C::Field: Send + Sync,
    {
        assert_eq!(
            words.len(),
            erasures.len(),
            "FengRaoDecoder::decode_packed_batch_with_erasures_par_into: word count {} != erasure count {}",
            words.len(),
            erasures.len()
        );
        assert_eq!(
            words.len(),
            workspaces.len(),
            "FengRaoDecoder::decode_packed_batch_with_erasures_par_into: word count {} != workspace count {}",
            words.len(),
            workspaces.len()
        );
        let n = self.code.length();
        let expected = n * <C::Field as FieldBuffer>::BYTES;
        let mut mask = alloc::vec![false; n];
        for (i, ((w, er), ws)) in words
            .iter()
            .zip(erasures.iter())
            .zip(workspaces.iter())
            .enumerate()
        {
            assert_eq!(
                w.len(),
                expected,
                "FengRaoDecoder::decode_packed_batch_with_erasures_par_into: frame {i} byte length {} != {expected}",
                w.len()
            );
            assert_same_token(
                "FengRaoDecoder::decode_packed_batch_with_erasures_par_into",
                &self.token,
                &ws.token,
            );
            crate::geometry::mark_distinct_indices(
                "FengRaoDecoder::decode_packed_batch_with_erasures_par_into",
                er,
                n,
                &mut mask,
            );
        }
        words
            .par_iter_mut()
            .zip(erasures.par_iter())
            .zip(workspaces.par_iter_mut())
            .map(|((w, er), ws)| self.decode_packed_with_erasures_into(w, er, ws))
            .collect()
    }
}

impl<C: Code> UniqueDecoder for FengRaoDecoder<C>
where
    C::Field: FieldBuffer,
{
    type Code = C;
    type Workspace = FengRaoWorkspace<C::Field>;
    type Error = Error;
    type Report = DecodeReport;

    fn code(&self) -> &Self::Code {
        &self.code
    }

    fn decode_workspace(&self) -> Result<Self::Workspace, Self::Error> {
        self.workspace()
    }

    #[track_caller]
    fn decode_into(
        &self,
        received: &[Elem<C::Field>],
        erased: &[usize],
        out: &mut [Elem<C::Field>],
        workspace: &mut Self::Workspace,
    ) -> Result<Self::Report, Self::Error> {
        let n = self.code.length();
        assert_eq!(
            received.len(),
            n,
            "FengRaoDecoder::decode_into: received length {} != code length {n}",
            received.len()
        );
        assert_eq!(
            out.len(),
            n,
            "FengRaoDecoder::decode_into: output length {} != code length {n}",
            out.len()
        );
        assert_same_token("FengRaoDecoder::decode_into", &self.token, &workspace.token);

        ops::pack::<C::Field>(&mut workspace.packed_staging, received);
        let report = self.decode_packed_raw(
            &mut workspace.packed_staging,
            erased,
            &mut workspace.inner,
            &mut workspace.packed_twisted,
        )?;
        ops::unpack::<C::Field>(out, &workspace.packed_staging);
        Ok(report)
    }
}
