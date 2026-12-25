//! Curve [`BasisEncoder`], [`AperyEncoder`], and [`SystematicEncoder`]
//! implementations (`curve`) with proven zero-allocation steady-state execution (`A4`).

use alloc::boxed::Box;
use alloc::vec::Vec;
use core::fmt;
use core::marker::PhantomData;

use fgf::binary::BinaryField;
use fgf::{Elem, FieldBuffer};
use funcfield::space::EvaluationWorkspace as FfEvalWorkspace;
use linear_code::code::{Code, Dimension, Encoder};

use crate::code::{DifferentialCode, EvaluationCode};
use crate::encode::hermitian_fft::{
    HermitianFftDriver, HermitianFftEncoder, HermitianFftScratch, HermitianScratchSizes,
};
use crate::encode::{
    BasisEncoder, BasisEncoderInner, EncodeWorkspace, SystematicEncoder, SystematicEncoderInner,
};
use crate::error::{Error, map_funcfield_error};
use crate::geometry::{checked_mul, try_vec_elem, validate_distinct_indices};
use crate::matrix_util::{
    eval_packed_rows_into, lex_independent_rows, pack_matrix_rows, restrict_rows,
    systematic_transform,
};
use crate::params::Limits;

pub(crate) struct EvaluationBasisInner<'a, F: FieldBuffer> {
    pub(crate) code: &'a EvaluationCode<F>,
    pub(crate) packed_rows: Vec<Vec<u8>>,
    pub(crate) fft: Option<Box<dyn HermitianFftDriver<F>>>,
}

pub(crate) struct DifferentialBasisInner<'a, F: FieldBuffer> {
    pub(crate) packed_rows: Vec<Vec<u8>>,
    pub(crate) _marker: PhantomData<&'a F>,
}

fn curve_workspace<F: FieldBuffer>(
    length: usize,
    dimension: usize,
    with_ff_eval: bool,
) -> Result<EncodeWorkspace<F>, Error> {
    let packed_bytes = checked_mul(length, F::BYTES, "encode workspace packed buffer")?;
    let funcfield_eval = if with_ff_eval {
        Some(FfEvalWorkspace::with_capacity(length).map_err(map_funcfield_error)?)
    } else {
        None
    };
    Ok(EncodeWorkspace {
        length,
        dimension,
        rational: None,
        funcfield_eval,
        packed_buf: try_vec_elem(0u8, packed_bytes, "encode workspace packed buffer")?,
        fft_scratch: None,
        _marker: PhantomData,
    })
}

fn fft_workspace<F: FieldBuffer>(
    length: usize,
    dimension: usize,
    sizes: HermitianScratchSizes,
) -> Result<EncodeWorkspace<F>, Error> {
    Ok(EncodeWorkspace {
        length,
        dimension,
        rational: None,
        funcfield_eval: None,
        packed_buf: Vec::new(),
        fft_scratch: Some(HermitianFftScratch {
            y_pre: try_vec_elem(0u8, sizes.y_pre, "hermitian fft y_pre scratch")?,
            x_buf: try_vec_elem(0u8, sizes.x_buf, "hermitian fft x_buf scratch")?,
            y_buf: try_vec_elem(0u8, sizes.y_buf, "hermitian fft y_buf scratch")?,
            conv: try_vec_elem(0u8, sizes.conv, "hermitian fft conv scratch")?,
        }),
        _marker: PhantomData,
    })
}

#[track_caller]
fn check_fft_workspace<'a, F: FieldBuffer>(
    op: &'static str,
    ws: &'a mut EncodeWorkspace<F>,
    length: usize,
    dimension: usize,
    sizes: HermitianScratchSizes,
) -> &'a mut HermitianFftScratch {
    assert!(
        ws.length == length && ws.dimension == dimension,
        "{op}: workspace geometry ({}, {}) does not match code geometry ({length}, {dimension})",
        ws.length,
        ws.dimension
    );
    let scratch = ws
        .fft_scratch
        .as_mut()
        .unwrap_or_else(|| panic!("{op}: workspace was not prepared for binary FFT encoding"));
    assert!(
        scratch.y_pre.len() == sizes.y_pre
            && scratch.x_buf.len() == sizes.x_buf
            && scratch.y_buf.len() == sizes.y_buf
            && scratch.conv.len() == sizes.conv,
        "{op}: binary FFT workspace scratch sizes do not match encoder"
    );
    scratch
}

#[track_caller]
fn check_curve_workspace<F: FieldBuffer>(
    op: &'static str,
    ws: &EncodeWorkspace<F>,
    length: usize,
    dimension: usize,
) {
    assert!(
        ws.length == length && ws.dimension == dimension,
        "{op}: workspace geometry ({}, {}) does not match code geometry ({length}, {dimension})",
        ws.length,
        ws.dimension
    );
    assert_eq!(
        ws.packed_buf.len(),
        length * F::BYTES,
        "{op}: workspace was not prepared for curve encoding"
    );
}

pub(crate) fn basis_for_evaluation<F: FieldBuffer>(
    code: &EvaluationCode<F>,
) -> Result<BasisEncoder<'_, EvaluationCode<F>>, Error> {
    let packed_rows = if code.is_evaluation_injective() {
        Vec::new()
    } else {
        pack_matrix_rows(code.generator_matrix())?
    };
    Ok(BasisEncoder {
        code,
        inner: BasisEncoderInner::Evaluation(EvaluationBasisInner {
            code,
            packed_rows,
            fft: None,
        }),
    })
}

pub(crate) fn basis_for_evaluation_binary<F: BinaryField + FieldBuffer>(
    code: &EvaluationCode<F>,
) -> Result<BasisEncoder<'_, EvaluationCode<F>>, Error> {
    let basis = code.space().basis();
    if let Some(fft) = HermitianFftEncoder::try_new(
        code,
        code.independent_basis_indices()
            .iter()
            .map(|&idx| &basis[idx]),
    ) {
        return Ok(BasisEncoder {
            code,
            inner: BasisEncoderInner::Evaluation(EvaluationBasisInner {
                code,
                packed_rows: Vec::new(),
                fft: Some(fft),
            }),
        });
    }
    basis_for_evaluation(code)
}

pub(crate) fn basis_for_differential<F: FieldBuffer>(
    code: &DifferentialCode<F>,
) -> Result<BasisEncoder<'_, DifferentialCode<F>>, Error> {
    let packed_rows = pack_matrix_rows(code.rref_generator_matrix())?;
    Ok(BasisEncoder {
        code,
        inner: BasisEncoderInner::Differential(DifferentialBasisInner {
            packed_rows,
            _marker: PhantomData,
        }),
    })
}

impl<F: FieldBuffer> Encoder for BasisEncoder<'_, EvaluationCode<F>> {
    type Code = EvaluationCode<F>;
    type Workspace = EncodeWorkspace<F>;
    type Error = Error;

    fn code(&self) -> &Self::Code {
        self.code
    }

    fn encoder_workspace(&self) -> Result<Self::Workspace, Self::Error> {
        let BasisEncoderInner::Evaluation(inner) = &self.inner else {
            unreachable!("EvaluationCode BasisEncoder uses Evaluation inner");
        };
        if let Some(fft) = &inner.fft {
            return fft_workspace(
                self.code.length(),
                self.code.dimension(),
                fft.scratch_sizes(),
            );
        }
        curve_workspace(
            self.code.length(),
            self.code.dimension(),
            self.code.is_evaluation_injective(),
        )
    }

    #[track_caller]
    fn encode_into(
        &self,
        message: &[Elem<F>],
        out: &mut [Elem<F>],
        workspace: &mut Self::Workspace,
    ) -> Result<(), Self::Error> {
        let n = self.code.length();
        let k = self.code.dimension();
        assert_eq!(
            message.len(),
            k,
            "BasisEncoder::encode_into: message length {} does not match dimension {k}",
            message.len()
        );
        assert_eq!(
            out.len(),
            n,
            "BasisEncoder::encode_into: output length {} does not match code length {n}",
            out.len()
        );
        let BasisEncoderInner::Evaluation(inner) = &self.inner else {
            unreachable!("EvaluationCode BasisEncoder uses Evaluation inner");
        };
        if let Some(fft) = &inner.fft {
            let scratch = check_fft_workspace(
                "BasisEncoder::encode_into",
                workspace,
                n,
                k,
                fft.scratch_sizes(),
            );
            fft.encode_into(message, out, scratch);
            return Ok(());
        }
        check_curve_workspace("BasisEncoder::encode_into", workspace, n, k);
        if k == 0 {
            out.fill(Elem::<F>::ZERO);
            return Ok(());
        }
        if inner.code.is_evaluation_injective() {
            let ff_ws = workspace
                .funcfield_eval
                .as_mut()
                .expect("BasisEncoder::encode_into: workspace missing EvaluationWorkspace");
            inner
                .code
                .evaluation_plan()
                .evaluate_slice_into(message, ff_ws, out)
                .map_err(map_funcfield_error)?;
        } else {
            eval_packed_rows_into(&inner.packed_rows, message, &mut workspace.packed_buf, out);
        }
        Ok(())
    }
}

impl<F: FieldBuffer> Encoder for BasisEncoder<'_, DifferentialCode<F>> {
    type Code = DifferentialCode<F>;
    type Workspace = EncodeWorkspace<F>;
    type Error = Error;

    fn code(&self) -> &Self::Code {
        self.code
    }

    fn encoder_workspace(&self) -> Result<Self::Workspace, Self::Error> {
        curve_workspace(self.code.length(), self.code.dimension(), false)
    }

    #[track_caller]
    fn encode_into(
        &self,
        message: &[Elem<F>],
        out: &mut [Elem<F>],
        workspace: &mut Self::Workspace,
    ) -> Result<(), Self::Error> {
        let n = self.code.length();
        let k = self.code.dimension();
        assert_eq!(
            message.len(),
            k,
            "BasisEncoder::encode_into: message length {} does not match dimension {k}",
            message.len()
        );
        assert_eq!(
            out.len(),
            n,
            "BasisEncoder::encode_into: output length {} does not match code length {n}",
            out.len()
        );
        check_curve_workspace("BasisEncoder::encode_into", workspace, n, k);
        if k == 0 {
            out.fill(Elem::<F>::ZERO);
            return Ok(());
        }
        let BasisEncoderInner::Differential(inner) = &self.inner else {
            unreachable!("DifferentialCode BasisEncoder uses Differential inner");
        };
        eval_packed_rows_into(&inner.packed_rows, message, &mut workspace.packed_buf, out);
        Ok(())
    }
}

/// Prepared multiplicative one-point Apéry basis encoder for a one-point
/// [`EvaluationCode`] (`curve`).
///
/// When evaluation is injective, messages are full Apéry coordinates
/// `[phi_0, ..., phi_{k-1}]`; when non-injective, messages correspond to the
/// lexicographically smallest independent Apéry rows (`independent_apery_indices()`),
/// preserving the `linear_code::code::Encoder` rule `message.len() == code.dimension()`.
pub struct AperyEncoder<'a, F: FieldBuffer> {
    code: &'a EvaluationCode<F>,
    independent_indices: Vec<usize>,
    packed_rows: Vec<Vec<u8>>,
    fft: Option<Box<dyn HermitianFftDriver<F>>>,
}

impl<F: FieldBuffer> fmt::Debug for AperyEncoder<'_, F> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AperyEncoder")
            .field("length", &self.code.length())
            .field("dimension", &self.code.dimension())
            .finish_non_exhaustive()
    }
}

impl<'a, F: FieldBuffer> AperyEncoder<'a, F> {
    pub(crate) fn new(code: &'a EvaluationCode<F>, limits: Limits) -> Result<Self, Error> {
        let op = code.one_point_basis(limits)?;
        let table = op
            .to_evaluation_table(code.places(), limits.to_funcfield_limits())
            .map_err(map_funcfield_error)?;
        let full_apery = crate::matrix_util::eval_table_to_matrix(&table)?;
        let (independent_indices, generator) = if code.dimension() == 0 {
            (Vec::new(), full_apery)
        } else if code.is_evaluation_injective() {
            ((0..full_apery.rows()).collect(), full_apery)
        } else {
            let rows = lex_independent_rows(&full_apery)?;
            let restricted = restrict_rows(&full_apery, &rows)?;
            (rows, restricted)
        };
        debug_assert_eq!(independent_indices.len(), code.dimension());
        let packed_rows = pack_matrix_rows(&generator)?;
        Ok(Self {
            code,
            independent_indices,
            packed_rows,
            fft: None,
        })
    }

    pub(crate) fn new_binary(code: &'a EvaluationCode<F>, limits: Limits) -> Result<Self, Error>
    where
        F: BinaryField,
    {
        let op = code.one_point_basis(limits)?;
        let apery_basis = op.apery_basis();
        if code.dimension() > 0
            && code.is_evaluation_injective()
            && let Some(fft) = HermitianFftEncoder::try_new(code, apery_basis.iter())
        {
            debug_assert_eq!(apery_basis.len(), code.dimension());
            return Ok(Self {
                code,
                independent_indices: (0..apery_basis.len()).collect(),
                packed_rows: Vec::new(),
                fft: Some(fft),
            });
        }
        let table = op
            .to_evaluation_table(code.places(), limits.to_funcfield_limits())
            .map_err(map_funcfield_error)?;
        let full_apery = crate::matrix_util::eval_table_to_matrix(&table)?;
        let (independent_indices, generator) = if code.dimension() == 0 {
            (Vec::new(), full_apery)
        } else if code.is_evaluation_injective() {
            ((0..full_apery.rows()).collect(), full_apery)
        } else {
            let rows = lex_independent_rows(&full_apery)?;
            let restricted = restrict_rows(&full_apery, &rows)?;
            (rows, restricted)
        };
        debug_assert_eq!(independent_indices.len(), code.dimension());
        if let Some(fft) = HermitianFftEncoder::try_new(
            code,
            independent_indices.iter().map(|&idx| &apery_basis[idx]),
        ) {
            return Ok(Self {
                code,
                independent_indices,
                packed_rows: Vec::new(),
                fft: Some(fft),
            });
        }
        let packed_rows = pack_matrix_rows(&generator)?;
        Ok(Self {
            code,
            independent_indices,
            packed_rows,
            fft: None,
        })
    }

    /// Indices into `OnePointBasis::apery_basis()` corresponding to message coordinates.
    #[inline]
    #[must_use]
    pub fn independent_apery_indices(&self) -> &[usize] {
        &self.independent_indices
    }
}

impl<F: FieldBuffer> Encoder for AperyEncoder<'_, F> {
    type Code = EvaluationCode<F>;
    type Workspace = EncodeWorkspace<F>;
    type Error = Error;

    fn code(&self) -> &Self::Code {
        self.code
    }

    fn encoder_workspace(&self) -> Result<Self::Workspace, Self::Error> {
        if let Some(fft) = &self.fft {
            return fft_workspace(
                self.code.length(),
                self.code.dimension(),
                fft.scratch_sizes(),
            );
        }
        curve_workspace(self.code.length(), self.code.dimension(), false)
    }

    #[track_caller]
    fn encode_into(
        &self,
        message: &[Elem<F>],
        out: &mut [Elem<F>],
        workspace: &mut Self::Workspace,
    ) -> Result<(), Self::Error> {
        let n = self.code.length();
        let k = self.code.dimension();
        assert_eq!(
            message.len(),
            k,
            "AperyEncoder::encode_into: message length {} does not match dimension {k}",
            message.len()
        );
        assert_eq!(
            out.len(),
            n,
            "AperyEncoder::encode_into: output length {} does not match code length {n}",
            out.len()
        );
        if let Some(fft) = &self.fft {
            let scratch = check_fft_workspace(
                "AperyEncoder::encode_into",
                workspace,
                n,
                k,
                fft.scratch_sizes(),
            );
            fft.encode_into(message, out, scratch);
            return Ok(());
        }
        check_curve_workspace("AperyEncoder::encode_into", workspace, n, k);
        if k == 0 {
            out.fill(Elem::<F>::ZERO);
            return Ok(());
        }
        eval_packed_rows_into(&self.packed_rows, message, &mut workspace.packed_buf, out);
        Ok(())
    }
}

#[track_caller]
fn build_systematic_from_gen<'a, C, F>(
    code: &'a C,
    generator: &gfm::dense::Matrix<F>,
    information: &[usize],
) -> Result<SystematicEncoder<'a, C>, Error>
where
    C: Code<Field = F> + Dimension,
    F: FieldBuffer,
{
    let n = code.length();
    let k = code.dimension();
    assert_eq!(
        information.len(),
        k,
        "SystematicEncoder::new: information length {} does not match dimension {k}",
        information.len()
    );
    let _ = validate_distinct_indices("SystematicEncoder::new", information, n);
    let transform = systematic_transform(generator, information)?;
    let packed_rows = pack_matrix_rows(&transform)?;
    Ok(SystematicEncoder {
        code,
        inner: SystematicEncoderInner::Dense {
            info: information.to_vec(),
            packed_rows,
        },
    })
}

#[track_caller]
pub(crate) fn systematic_for_evaluation<'a, F: FieldBuffer>(
    code: &'a EvaluationCode<F>,
    information: &[usize],
) -> Result<SystematicEncoder<'a, EvaluationCode<F>>, Error> {
    build_systematic_from_gen(code, code.generator_matrix(), information)
}

#[track_caller]
pub(crate) fn systematic_for_differential<'a, F: FieldBuffer>(
    code: &'a DifferentialCode<F>,
    information: &[usize],
) -> Result<SystematicEncoder<'a, DifferentialCode<F>>, Error> {
    build_systematic_from_gen(code, code.rref_generator_matrix(), information)
}

impl<F: FieldBuffer> Encoder for SystematicEncoder<'_, EvaluationCode<F>> {
    type Code = EvaluationCode<F>;
    type Workspace = EncodeWorkspace<F>;
    type Error = Error;

    fn code(&self) -> &Self::Code {
        self.code
    }

    fn encoder_workspace(&self) -> Result<Self::Workspace, Self::Error> {
        curve_workspace(self.code.length(), self.code.dimension(), false)
    }

    #[track_caller]
    fn encode_into(
        &self,
        message: &[Elem<F>],
        out: &mut [Elem<F>],
        workspace: &mut Self::Workspace,
    ) -> Result<(), Self::Error> {
        encode_systematic_curve(self, message, out, workspace);
        Ok(())
    }
}

impl<F: FieldBuffer> Encoder for SystematicEncoder<'_, DifferentialCode<F>> {
    type Code = DifferentialCode<F>;
    type Workspace = EncodeWorkspace<F>;
    type Error = Error;

    fn code(&self) -> &Self::Code {
        self.code
    }

    fn encoder_workspace(&self) -> Result<Self::Workspace, Self::Error> {
        curve_workspace(self.code.length(), self.code.dimension(), false)
    }

    #[track_caller]
    fn encode_into(
        &self,
        message: &[Elem<F>],
        out: &mut [Elem<F>],
        workspace: &mut Self::Workspace,
    ) -> Result<(), Self::Error> {
        encode_systematic_curve(self, message, out, workspace);
        Ok(())
    }
}

#[track_caller]
fn encode_systematic_curve<C, F>(
    enc: &SystematicEncoder<'_, C>,
    message: &[Elem<F>],
    out: &mut [Elem<F>],
    workspace: &mut EncodeWorkspace<F>,
) where
    C: Code<Field = F> + Dimension,
    F: FieldBuffer,
{
    let n = enc.code.length();
    let k = enc.code.dimension();
    assert_eq!(
        message.len(),
        k,
        "SystematicEncoder::encode_into: message length {} does not match dimension {k}",
        message.len()
    );
    assert_eq!(
        out.len(),
        n,
        "SystematicEncoder::encode_into: output length {} does not match code length {n}",
        out.len()
    );
    check_curve_workspace("SystematicEncoder::encode_into", workspace, n, k);
    if k == 0 {
        out.fill(Elem::<F>::ZERO);
        return;
    }
    let SystematicEncoderInner::Dense { packed_rows, .. } = &enc.inner else {
        unreachable!("curve SystematicEncoder uses Dense inner");
    };
    eval_packed_rows_into(packed_rows, message, &mut workspace.packed_buf, out);
}
