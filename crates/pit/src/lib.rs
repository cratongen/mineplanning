//! Open-pit precedence. Ultimate pit, nested shells, and pushbacks come later.

pub mod precedence;

pub use precedence::{PrecedenceBuild, build_slope_precedence};
