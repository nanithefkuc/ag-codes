//! Positive-genus and general function-field AG codes: primal
//! [`EvaluationCode`] (`C_L(D, G)`), dual [`DifferentialCode`]
//! (`C_Ω(D, G) = C_L(D, G)^⊥`), and explicit [`ResidueRepresentation`]
//! witnesses.

pub(crate) mod differential;
mod evaluation;
pub(crate) mod residue;

pub use differential::{DifferentialCode, DifferentialWorkspace};
pub use evaluation::{EvaluationCode, EvaluationWorkspace};
pub use residue::ResidueRepresentation;
