//! 2D limit-equilibrium slope checks (Morgenstern-Price, Spencer, Bishop
//! simplified, Janbu simplified) on vertical sections cut from designed pits.
//!
//! Section coordinates: `x` runs along the section and `y` is elevation. A
//! section is solved mirrored, when needed, so the face descends toward `+x`
//! and the sliding mass moves toward `+x`.

pub mod gle;
pub mod montecarlo;
pub mod search;
pub mod section;
pub mod strength;

pub use gle::{
    EvalParams, Method, Reject, Section, SectionGrid, Slices, Slip, SurfaceResult, evaluate_surface,
};
pub use montecarlo::{McResult, StrengthUncertainty, run_monte_carlo};
pub use search::{
    SearchMode, SectionSlopeResult, SliceTable, SlopeAcceptance, SlopeCheckParams,
    SlopeCheckResult, Window, check_pit_slopes, check_section, search_section,
    validate_slope_inputs,
};
pub use section::{SectionCut, block_section_grid, cut_slope_sections, project_surface};
pub use strength::{DomainStrength, GAMMA_W, HoekBrown, StrengthModel};
