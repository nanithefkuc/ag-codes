//! Hard-decision Guruswami–Sudan ([`GsDecoder`]) and soft-decision
//! Kötter–Vardy ([`KvDecoder`]) algebraic list decoding across genus 0 and
//! (`curve`) positive-genus AG codes.

#[cfg(feature = "curve")]
mod curve;
pub(crate) mod rational;
mod types;

#[cfg(feature = "curve")]
pub use curve::HardParams;
pub use types::{
    Candidate, CandidateList, CandidateMetrics, CandidateOrder, ExactScore, GsDecoder, GsWorkspace,
    KvAssignment, KvBudget, KvConfig, KvDecoder, KvWorkspace, ListReport, Selection,
    UniformRowPolicy,
};
