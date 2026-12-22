//! Open-pit precedence, ultimate pit, warm-started nested shells, and pushbacks
//! with minimum mining width and pit reserve tables.

pub mod morphology;
pub mod precedence;
pub mod pushbacks;
pub mod reserves;
pub mod risk;
pub mod shells;
pub mod upit;

pub use precedence::{PrecedenceBuild, build_slope_precedence};
pub use pushbacks::{
    ClusteringMethod, PhaseOrdering, PushbackResult, PushbackRules, WidthMethod, cluster_phases_dp,
    evaluate_phase_reserves, select_pushbacks,
};
pub use reserves::{PitReserves, evaluate_pit_reserves, evaluate_pit_reserves_slices};
pub use risk::{
    DEFAULT_TAIL, DownsideRisk, FrontierOptions, FrontierPit, PitRiskFrontier, RealisationPits,
    SetRiskProfile, default_risk_aversions, downside_risk, evaluate_set_risk,
    evaluate_set_risk_with, pit_risk_frontier, solve_realisation_pits,
};
pub use shells::{
    DEFAULT_REVENUE_FACTORS, NestedShellsResult, default_revenue_factors, solve_nested_shells,
    solve_nested_shells_expected, solve_nested_shells_slices,
};
pub use upit::{
    PitResult, pit_result_from_valuation, solve_ultimate_pit, solve_ultimate_pit_expected,
    solve_ultimate_pit_slices,
};
