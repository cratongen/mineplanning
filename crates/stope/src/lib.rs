//! Underground stope coordinate frameworks, true-thickness and dilution-skin
//! evaluation, section dynamic programming candidate generation, pillar conflict graphs,
//! exact stope selection, and exact block-fraction reserves.

pub mod conflict;
pub mod dilution;
pub mod framework;
pub mod reserves;
pub mod rules;
pub mod section_dp;
pub mod select;
pub mod solid;

pub use conflict::{ConflictGraph, PillarMode, PillarRules, build_pillar_conflicts};
pub use dilution::{SectionEvaluator, true_thickness};
pub use framework::{FrameworkKind, GridSpec, StopeFramework};
pub use reserves::{
    BlockAttributes, BlockFractions, CvarOptions, PrecomputedFractions, Realisations, Recourse,
    StopeSelectionResult, cvar_frontier_and_evaluate, exact_block_fractions,
    exact_subblock_fractions, select_and_evaluate, select_and_evaluate_cvar,
    select_and_evaluate_subblocked,
};
pub use rules::{ObjectiveMode, RejectReason, StopeRules};
pub use section_dp::{
    StopeCandidate, StopeCandidatePool, generate_stope_candidates, union_stope_pools,
};
pub use select::{
    CvarMethod, CvarProblem, CvarSelection, MAX_FRONTIER_POINTS, Selection, cvar_frontier,
    lower_tail_cvar, select_stopes, solve_cvar_selection,
};
pub use solid::TriMesh;
