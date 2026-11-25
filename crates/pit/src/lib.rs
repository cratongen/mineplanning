//! Open-pit precedence, ultimate pit, and warm-started nested shells.

pub mod precedence;
pub mod shells;
pub mod upit;

pub use precedence::{PrecedenceBuild, build_slope_precedence};
pub use shells::{
    DEFAULT_REVENUE_FACTORS, NestedShellsResult, default_revenue_factors, solve_nested_shells,
};
pub use upit::{PitResult, pit_result_from_valuation, solve_ultimate_pit};
