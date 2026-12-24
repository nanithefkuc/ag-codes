//! Rank-verified curve erasure recovery plans (`curve`) composing
//! `linear_code::matrix::DenseCode::{puncture, default_information_set}` with
//! proven zero-allocation steady-state execution (`A4`).

use alloc::vec::Vec;
use core::marker::PhantomData;

use fgf::{Elem, FieldBuffer, FieldElem};
use gfm::dense::Matrix;
use linear_code::code::{Code, Dimension};
use linear_code::matrix::DenseCode;

use crate::code::{DifferentialCode, EvaluationCode};
use crate::error::{Error, map_linear_code_error};
use crate::geometry::{
    assert_len, assert_workspace_geometry, checked_mul, try_vec_elem, validate_distinct_indices,
};
use crate::matrix_util::{eval_packed_rows_into, pack_matrix_rows, systematic_transform};
use crate::recover::{RecoveryPlan, RecoveryPlanInner, RecoveryReport, RecoveryWorkspace};

#[track_caller]
fn build_curve_recovery_plan<'a, C, F>(
    code: &'a C,
    generator: &Matrix<F>,
    erased: &[usize],
    check_surplus: bool,
) -> Result<RecoveryPlan<'a, C>, Error>
where
    C: Code<Field = F> + Dimension,
    F: FieldBuffer,
{
    let n = code.length();
    let k = code.dimension();
    let erased_mask = validate_distinct_indices("RecoveryPlan::new", erased, n);
    let filled = erased.len();

    if k == 0 {
        return Ok(RecoveryPlan {
            code,
            inner: RecoveryPlanInner::Curve {
                info: Vec::new(),
                erased_mask,
                filled,
                check_surplus,
                packed_rows: Vec::new(),
            },
        });
    }

    let survivors: Vec<usize> = (0..n).filter(|&i| !erased_mask[i]).collect();
    if survivors.len() < k {
        return Err(Error::InsufficientRank {
            rank: survivors.len(),
            required: k,
        });
    }

    // Compose `DenseCode::puncture` + `default_information_set` to verify exact
    // surviving rank and pick the lexicographically smallest surviving info set!
    let dense = DenseCode::from_generator(generator.clone()).map_err(map_linear_code_error)?;
    let (punctured, coord_map) = dense.puncture(&survivors).map_err(map_linear_code_error)?;
    let rank = punctured.dimension();
    if rank < k {
        return Err(Error::InsufficientRank { rank, required: k });
    }
    let local_info = punctured.default_information_set();
    let info: Vec<usize> = local_info
        .into_iter()
        .map(|local_idx| coord_map.new_to_old()[local_idx])
        .collect();
    debug_assert_eq!(info.len(), k);

    let transform = systematic_transform(generator, &info)?;
    let packed_rows = pack_matrix_rows(&transform)?;

    Ok(RecoveryPlan {
        code,
        inner: RecoveryPlanInner::Curve {
            info,
            erased_mask,
            filled,
            check_surplus,
            packed_rows,
        },
    })
}

#[track_caller]
pub(crate) fn plan_for_evaluation<'a, F: FieldBuffer>(
    code: &'a EvaluationCode<F>,
    erased: &[usize],
    check_surplus: bool,
) -> Result<RecoveryPlan<'a, EvaluationCode<F>>, Error> {
    build_curve_recovery_plan(code, code.generator_matrix(), erased, check_surplus)
}

#[track_caller]
pub(crate) fn plan_for_differential<'a, F: FieldBuffer>(
    code: &'a DifferentialCode<F>,
    erased: &[usize],
    check_surplus: bool,
) -> Result<RecoveryPlan<'a, DifferentialCode<F>>, Error> {
    build_curve_recovery_plan(code, code.rref_generator_matrix(), erased, check_surplus)
}

pub(crate) fn workspace_for_curve<F: FieldBuffer>(
    length: usize,
    dimension: usize,
) -> Result<RecoveryWorkspace<F>, Error> {
    let packed_bytes = checked_mul(length, F::BYTES, "recovery workspace packed buffer")?;
    Ok(RecoveryWorkspace {
        length,
        dimension,
        rational: None,
        info_msg: try_vec_elem(Elem::<F>::ZERO, dimension, "recovery workspace info msg")?,
        candidate: try_vec_elem(Elem::<F>::ZERO, length, "recovery workspace candidate")?,
        packed_out: try_vec_elem(0u8, packed_bytes, "recovery workspace packed out")?,
        _marker: PhantomData,
    })
}

#[track_caller]
pub(crate) fn recover_curve_into<C, F>(
    plan: &RecoveryPlan<'_, C>,
    received: &[Elem<F>],
    out: &mut [Elem<F>],
    workspace: &mut RecoveryWorkspace<F>,
) -> Result<RecoveryReport, Error>
where
    C: Code<Field = F> + Dimension,
    F: FieldBuffer,
{
    let n = plan.code.length();
    let k = plan.code.dimension();
    assert_len(
        "RecoveryPlan::recover_into",
        "input length",
        received.len(),
        n,
    );
    assert_len("RecoveryPlan::recover_into", "output length", out.len(), n);
    assert_workspace_geometry(
        "RecoveryPlan::recover_into",
        workspace.length,
        workspace.dimension,
        n,
        k,
    );
    assert_len(
        "RecoveryPlan::recover_into",
        "curve recovery workspace packed bytes",
        workspace.packed_out.len(),
        n * F::BYTES,
    );

    let RecoveryPlanInner::Curve {
        info,
        erased_mask,
        filled,
        check_surplus,
        packed_rows,
    } = &plan.inner
    else {
        unreachable!("curve RecoveryPlan always uses Curve inner");
    };

    if k == 0 {
        if *check_surplus {
            for (idx, &sym) in received.iter().enumerate() {
                if !erased_mask[idx] && !sym.is_zero() {
                    return Err(Error::NotCodeword);
                }
            }
        }
        out.fill(Elem::<F>::ZERO);
        return Ok(RecoveryReport::new(*filled));
    }

    for (dst, &coord) in workspace.info_msg.iter_mut().zip(info.iter()) {
        *dst = received[coord];
    }
    eval_packed_rows_into(
        packed_rows,
        &workspace.info_msg,
        &mut workspace.packed_out,
        &mut workspace.candidate,
    );

    if *check_surplus {
        for i in 0..n {
            if !erased_mask[i] && workspace.candidate[i] != received[i] {
                return Err(Error::NotCodeword);
            }
        }
    }

    out.copy_from_slice(&workspace.candidate);
    Ok(RecoveryReport::new(*filled))
}
