//! Underground stope coordinate frameworks, true-thickness and dilution-skin
//! evaluation, and section dynamic programming candidate generation.

pub mod dilution;
pub mod framework;
pub mod rules;
pub mod section_dp;

pub use dilution::{SectionEvaluator, true_thickness};
pub use framework::{FrameworkKind, GridSpec, StopeFramework};
pub use rules::{ObjectiveMode, RejectReason, StopeRules};
pub use section_dp::{StopeCandidate, StopeCandidatePool, generate_stope_candidates};
