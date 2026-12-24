//! Bounded-distance algebraic-geometry curve decoding via Error-Correcting
//! Pairs (ECP) and Skorobogatov–Vlăduţ filtration (`key-equation-engine::curve`).

use alloc::vec::Vec;
use core::fmt;

use fgf::{Elem, FieldBuffer, ops};
use funcfield::divisor::Divisor;
use key_equation_engine::curve as kee;
use linear_code::code::{Code, Dimension};
use linear_code::decode::UniqueDecoder;
#[cfg(feature = "parallel")]
use rayon::prelude::*;

use crate::code::{DifferentialCode, EvaluationCode};
use crate::decode::DecodeReport;
use crate::error::{Error, map_kee_curve_error};
use crate::geometry::{IdentityToken, assert_same_token, checked_mul, try_vec_elem};
use crate::params::Limits;

/// Certified ECP / Skorobogatov–Vlăduţ decoding guarantee for a specific
/// erasure count.
///
/// Explicitly separates [`Self::certified_radius`] (100% guaranteed unflagged
/// error correction by the optimal prepared ECP level) from
/// [`Self::unique_ball_radius`] (the larger verified Goppa-ball bound
/// `⌊(d* - 1 - ρ) / 2⌋`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct EcpCertificate {
    inner: kee::Certificate,
}

impl EcpCertificate {
    #[inline]
    const fn from_kee(inner: kee::Certificate) -> Self {
        Self { inner }
    }

    /// Designed minimum distance `d*`.
    #[inline]
    #[must_use]
    pub const fn designed_distance(&self) -> usize {
        self.inner.designed_distance()
    }

    /// Erasure count `ρ` for which this certificate applies.
    #[inline]
    #[must_use]
    pub const fn erasures(&self) -> usize {
        self.inner.erasures()
    }

    /// Guaranteed unflagged error radius `t_cert(ρ)` certified by the optimal
    /// prepared ECP level.
    #[inline]
    #[must_use]
    pub const fn certified_radius(&self) -> usize {
        self.inner.certified_radius()
    }

    /// Unique Goppa-sphere radius `⌊(d* - 1 - ρ) / 2⌋`.
    #[inline]
    #[must_use]
    pub const fn unique_ball_radius(&self) -> usize {
        self.inner.unique_ball_radius()
    }

    /// Degree `deg(A)` of the optimal certifying locator divisor, if any.
    #[inline]
    #[must_use]
    pub const fn locator_degree(&self) -> Option<usize> {
        self.inner.locator_degree()
    }

    /// Dimension `dim(U)` of the optimal certifying locator space, if any.
    #[inline]
    #[must_use]
    pub const fn locator_dimension(&self) -> Option<usize> {
        self.inner.locator_dimension()
    }
}

/// Pre-allocated fixed-shape workspace for [`EcpDecoder`].
///
/// Reusing one warmed [`EcpWorkspace`] across frames executes typed, packed,
/// syndrome, and sequential batch decodes with zero steady-state heap
/// allocations (`A4`).
pub struct EcpWorkspace<F: FieldBuffer> {
    token: IdentityToken,
    inner: kee::Workspace<F>,
    packed_staging: Vec<u8>,
}

impl<F: FieldBuffer> fmt::Debug for EcpWorkspace<F> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("EcpWorkspace")
            .field("packed_bytes", &self.packed_staging.len())
            .finish_non_exhaustive()
    }
}

/// Prepared Error-Correcting Pair (ECP) / Skorobogatov–Vlăduţ bounded-distance
/// decoder for an [`EvaluationCode`] or [`DifferentialCode`].
///
/// Implements [`UniqueDecoder`] over typed `&[Elem<F>]` words while also
/// exposing inherent in-place packed `&mut [u8]`, syndrome, sequential batch,
/// and (under `parallel`) Rayon batch methods.
#[derive(Clone)]
pub struct EcpDecoder<C: Code>
where
    C::Field: FieldBuffer,
{
    code: C,
    decoder: kee::Decoder<C::Field>,
    token: IdentityToken,
}

impl<C: Code> fmt::Debug for EcpDecoder<C>
where
    C::Field: FieldBuffer,
    C: Dimension,
{
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("EcpDecoder")
            .field("length", &self.code.length())
            .field("dimension", &self.code.dimension())
            .field("designed_distance", &self.decoder.designed_distance())
            .finish_non_exhaustive()
    }
}

impl<F: FieldBuffer> EcpDecoder<EvaluationCode<F>> {
    /// Prepare an automatic Skorobogatov–Vlăduţ ECP decoder for primal
    /// `EvaluationCode` `C_L(D, G)`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::NoDecodingRadius`] if `code.dimension() == 0` or
    /// `code.designed_distance() == 0`, [`Error::NonInjectiveEvaluation`] if
    /// evaluation is not injective, or resource errors under `limits`.
    pub fn for_evaluation(code: EvaluationCode<F>, limits: Limits) -> Result<Self, Error> {
        if code.dimension() == 0 || code.designed_distance() == 0 {
            return Err(Error::NoDecodingRadius);
        }
        if !code.is_evaluation_injective() {
            return Err(Error::NonInjectiveEvaluation {
                space_dimension: code.space().dimension(),
                rank: code.dimension(),
            });
        }
        let decoder = kee::Decoder::evaluation(
            code.field(),
            code.places(),
            code.divisor(),
            limits.to_kee_limits(),
        )
        .map_err(map_kee_curve_error)?;
        Ok(Self {
            code,
            decoder,
            token: IdentityToken::new(),
        })
    }

    /// Prepare an ECP decoder for `C_L(D, G)` using caller-supplied locator
    /// divisors `locators` (`0 <= deg(A) < d*`; `A` may intersect `D`).
    ///
    /// # Errors
    ///
    /// Returns [`Error::NoDecodingRadius`], [`Error::NonInjectiveEvaluation`],
    /// [`Error::UnsupportedGeometry`], or resource errors under `limits`.
    ///
    /// # Panics
    ///
    /// Panics if any locator divisor belongs to a different function field (`E3`).
    #[track_caller]
    pub fn for_evaluation_with_locators(
        code: EvaluationCode<F>,
        locators: &[Divisor<F>],
        limits: Limits,
    ) -> Result<Self, Error> {
        for (idx, loc) in locators.iter().enumerate() {
            assert!(
                code.field().owns_divisor(loc),
                "EcpDecoder::for_evaluation_with_locators: locator {idx} belongs to a different function field"
            );
        }
        if code.dimension() == 0 || code.designed_distance() == 0 {
            return Err(Error::NoDecodingRadius);
        }
        if !code.is_evaluation_injective() {
            return Err(Error::NonInjectiveEvaluation {
                space_dimension: code.space().dimension(),
                rank: code.dimension(),
            });
        }
        let decoder = kee::Decoder::evaluation_with_locators(
            code.field(),
            code.places(),
            code.divisor(),
            locators,
            limits.to_kee_limits(),
        )
        .map_err(map_kee_curve_error)?;
        Ok(Self {
            code,
            decoder,
            token: IdentityToken::new(),
        })
    }
}

impl<F: FieldBuffer> EcpDecoder<DifferentialCode<F>> {
    /// Prepare an automatic Skorobogatov–Vlăduţ ECP decoder for dual
    /// `DifferentialCode` `C_Ω(D, G)` (differential-free, supports non-injective
    /// check evaluations `deg(G) >= n`).
    ///
    /// # Errors
    ///
    /// Returns [`Error::NoDecodingRadius`] if `code.dimension() == 0` or
    /// `code.designed_distance() == 0`, or resource errors under `limits`.
    pub fn for_differential(code: DifferentialCode<F>, limits: Limits) -> Result<Self, Error> {
        if code.dimension() == 0 || code.designed_distance() == 0 {
            return Err(Error::NoDecodingRadius);
        }
        let decoder = kee::Decoder::differential(
            code.field(),
            code.places(),
            code.divisor(),
            limits.to_kee_limits(),
        )
        .map_err(map_kee_curve_error)?;
        Ok(Self {
            code,
            decoder,
            token: IdentityToken::new(),
        })
    }

    /// Prepare an ECP decoder for `C_Ω(D, G)` using caller-supplied locator
    /// divisors `locators`.
    ///
    /// # Errors
    ///
    /// Returns [`Error::NoDecodingRadius`], [`Error::UnsupportedGeometry`], or
    /// resource errors under `limits`.
    ///
    /// # Panics
    ///
    /// Panics if any locator divisor belongs to a different function field (`E3`).
    #[track_caller]
    pub fn for_differential_with_locators(
        code: DifferentialCode<F>,
        locators: &[Divisor<F>],
        limits: Limits,
    ) -> Result<Self, Error> {
        for (idx, loc) in locators.iter().enumerate() {
            assert!(
                code.field().owns_divisor(loc),
                "EcpDecoder::for_differential_with_locators: locator {idx} belongs to a different function field"
            );
        }
        if code.dimension() == 0 || code.designed_distance() == 0 {
            return Err(Error::NoDecodingRadius);
        }
        let decoder = kee::Decoder::differential_with_locators(
            code.field(),
            code.places(),
            code.divisor(),
            locators,
            limits.to_kee_limits(),
        )
        .map_err(map_kee_curve_error)?;
        Ok(Self {
            code,
            decoder,
            token: IdentityToken::new(),
        })
    }
}

impl<C: Code> EcpDecoder<C>
where
    C::Field: FieldBuffer,
{
    /// Borrow the underlying AG code.
    #[inline]
    #[must_use]
    pub const fn code(&self) -> &C {
        &self.code
    }

    /// Goppa designed minimum distance `d* >= 1`.
    #[inline]
    #[must_use]
    pub fn designed_distance(&self) -> usize {
        self.decoder.designed_distance()
    }

    /// Maximum supported erasure count `d* - 1`.
    #[inline]
    #[must_use]
    pub fn max_erasures(&self) -> usize {
        self.decoder.max_erasures()
    }

    /// Number of check rows used internally for syndrome computation.
    #[inline]
    #[must_use]
    pub fn check_count(&self) -> usize {
        self.decoder.check_count()
    }

    /// Guaranteed unflagged error radius `t_cert(erasures)`, or `None` when
    /// `erasures >= designed_distance()`.
    #[inline]
    #[must_use]
    pub fn certified_radius(&self, erasures: usize) -> Option<usize> {
        self.decoder.certified_radius(erasures)
    }

    /// Full ECP decoding certificate for `erasures` erased coordinates.
    #[inline]
    #[must_use]
    pub fn certificate(&self, erasures: usize) -> Option<EcpCertificate> {
        self.decoder
            .certificate(erasures)
            .map(EcpCertificate::from_kee)
    }

    /// Unique Goppa-sphere radius `⌊(d* - 1 - erasures) / 2⌋`, or `None` when
    /// `erasures >= designed_distance()`.
    #[inline]
    #[must_use]
    pub fn unique_ball_radius(&self, erasures: usize) -> Option<usize> {
        self.decoder
            .certificate(erasures)
            .map(|c| c.unique_ball_radius())
    }

    /// Pre-allocate a fixed-shape zero-steady-state-allocation [`EcpWorkspace`].
    ///
    /// # Errors
    ///
    /// Returns [`Error::ResourceLimit`], [`Error::GeometryOverflow`], or
    /// [`Error::ReserveFailed`].
    pub fn workspace(&self) -> Result<EcpWorkspace<C::Field>, Error> {
        let inner = self.decoder.workspace().map_err(map_kee_curve_error)?;
        let bytes = checked_mul(
            self.code.length(),
            <C::Field as FieldBuffer>::BYTES,
            "ecp packed staging",
        )?;
        Ok(EcpWorkspace {
            token: self.token.clone(),
            inner,
            packed_staging: try_vec_elem(0u8, bytes, "ecp packed staging")?,
        })
    }

    /// Compute the `check_count()` syndromes of a packed word in place with zero
    /// allocations.
    ///
    /// # Panics
    ///
    /// Panics if `word.len() != self.code().length() * F::BYTES` or `workspace`
    /// belongs to another decoder (`E3`).
    #[track_caller]
    pub fn syndromes_packed_into<'w>(
        &self,
        word: &[u8],
        workspace: &'w mut EcpWorkspace<C::Field>,
    ) -> &'w [Elem<C::Field>] {
        assert_same_token(
            "EcpDecoder::syndromes_packed_into",
            &self.token,
            &workspace.token,
        );
        self.decoder.syndromes_into(word, &mut workspace.inner)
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
        workspace: &mut EcpWorkspace<C::Field>,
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
        workspace: &mut EcpWorkspace<C::Field>,
    ) -> Result<DecodeReport, Error> {
        assert_same_token(
            "EcpDecoder::decode_packed_with_erasures_into",
            &self.token,
            &workspace.token,
        );
        let outcome = self
            .decoder
            .decode_with_erasures_into(word, erased, &mut workspace.inner)
            .map_err(map_kee_curve_error)?;
        Ok(DecodeReport::new(
            outcome.unflagged_errors(),
            outcome.erasures(),
        ))
    }

    /// Sequentially decode a batch of packed words in place reusing `workspace`.
    /// Validates every frame length before mutating any buffer.
    ///
    /// # Panics
    ///
    /// Panics on mismatched lengths or foreign workspace (`E3`).
    #[track_caller]
    pub fn decode_packed_batch_into(
        &self,
        words: &mut [&mut [u8]],
        workspace: &mut EcpWorkspace<C::Field>,
    ) -> Vec<Result<DecodeReport, Error>> {
        assert_same_token(
            "EcpDecoder::decode_packed_batch_into",
            &self.token,
            &workspace.token,
        );
        let expected = self.code.length() * <C::Field as FieldBuffer>::BYTES;
        for (i, w) in words.iter().enumerate() {
            assert_eq!(
                w.len(),
                expected,
                "EcpDecoder::decode_packed_batch_into: frame {i} byte length {} != {expected}",
                w.len()
            );
        }
        words
            .iter_mut()
            .map(|w| self.decode_packed_into(w, workspace))
            .collect()
    }

    /// Sequentially decode a batch of packed words with per-frame erasures.
    /// Validates every frame length and erasure slice before mutating any buffer.
    ///
    /// # Panics
    ///
    /// Panics on mismatched counts/lengths, invalid erasures, or foreign workspace (`E3`).
    #[track_caller]
    pub fn decode_packed_batch_with_erasures_into(
        &self,
        words: &mut [&mut [u8]],
        erasures: &[&[usize]],
        workspace: &mut EcpWorkspace<C::Field>,
    ) -> Vec<Result<DecodeReport, Error>> {
        assert_same_token(
            "EcpDecoder::decode_packed_batch_with_erasures_into",
            &self.token,
            &workspace.token,
        );
        assert_eq!(
            words.len(),
            erasures.len(),
            "EcpDecoder::decode_packed_batch_with_erasures_into: word count {} != erasure count {}",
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
                "EcpDecoder::decode_packed_batch_with_erasures_into: frame {i} byte length {} != {expected}",
                w.len()
            );
            crate::geometry::mark_distinct_indices(
                "EcpDecoder::decode_packed_batch_with_erasures_into",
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
    /// Validates all lengths and workspace tokens before mutating any buffer.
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
        workspaces: &mut [EcpWorkspace<C::Field>],
    ) -> Vec<Result<DecodeReport, Error>>
    where
        C: Sync,
        C::Field: Send + Sync,
    {
        assert_eq!(
            words.len(),
            workspaces.len(),
            "EcpDecoder::decode_packed_batch_par_into: word count {} != workspace count {}",
            words.len(),
            workspaces.len()
        );
        let expected = self.code.length() * <C::Field as FieldBuffer>::BYTES;
        for (i, (w, ws)) in words.iter().zip(workspaces.iter()).enumerate() {
            assert_eq!(
                w.len(),
                expected,
                "EcpDecoder::decode_packed_batch_par_into: frame {i} byte length {} != {expected}",
                w.len()
            );
            assert_same_token(
                "EcpDecoder::decode_packed_batch_par_into",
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
    /// Validates all counts, lengths, erasures, and workspaces before mutating any buffer.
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
        workspaces: &mut [EcpWorkspace<C::Field>],
    ) -> Vec<Result<DecodeReport, Error>>
    where
        C: Sync,
        C::Field: Send + Sync,
    {
        assert_eq!(
            words.len(),
            erasures.len(),
            "EcpDecoder::decode_packed_batch_with_erasures_par_into: word count {} != erasure count {}",
            words.len(),
            erasures.len()
        );
        assert_eq!(
            words.len(),
            workspaces.len(),
            "EcpDecoder::decode_packed_batch_with_erasures_par_into: word count {} != workspace count {}",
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
                "EcpDecoder::decode_packed_batch_with_erasures_par_into: frame {i} byte length {} != {expected}",
                w.len()
            );
            assert_same_token(
                "EcpDecoder::decode_packed_batch_with_erasures_par_into",
                &self.token,
                &ws.token,
            );
            crate::geometry::mark_distinct_indices(
                "EcpDecoder::decode_packed_batch_with_erasures_par_into",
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

impl<C: Code> UniqueDecoder for EcpDecoder<C>
where
    C::Field: FieldBuffer,
{
    type Code = C;
    type Workspace = EcpWorkspace<C::Field>;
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
            "EcpDecoder::decode_into: received length {} != code length {n}",
            received.len()
        );
        assert_eq!(
            out.len(),
            n,
            "EcpDecoder::decode_into: output length {} != code length {n}",
            out.len()
        );
        assert_same_token("EcpDecoder::decode_into", &self.token, &workspace.token);

        ops::pack::<C::Field>(&mut workspace.packed_staging, received);
        let outcome = self
            .decoder
            .decode_with_erasures_into(&mut workspace.packed_staging, erased, &mut workspace.inner)
            .map_err(map_kee_curve_error)?;
        ops::unpack::<C::Field>(out, &workspace.packed_staging);
        Ok(DecodeReport::new(
            outcome.unflagged_errors(),
            outcome.erasures(),
        ))
    }
}
