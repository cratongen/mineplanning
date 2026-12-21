//! Graded Dubins paths and underground development layout.

pub mod access;
pub mod cdt;
pub mod dubins;
pub mod dump_design;
pub mod geom2d;
pub mod pit_design;
pub mod ramp_volume;
pub mod surface;
pub mod topo;
pub mod underground;
mod util;

pub use access::{
    AccessJunction, AccessPoint, JunctionCase, JunctionInputs, ShaftCandidate, ShaftCostRates,
    ShaftLocation, StarSolution, StarTunnel, locate_shaft_and_orepass, npv_access_junction,
    weber_with_line,
};
pub use dubins::{
    AltitudeCase, Centreline, DubinsPath3, GradeOptions, PlanarWord, Segment, State, Turn, Word,
    dubins_3d, planar_words, shortest_planar,
};
pub use underground::{
    DevSegment, DevelopmentLayout, DevelopmentRules, Heading, LevelDevelopment,
    design_underground_development, sweep_profile,
};
