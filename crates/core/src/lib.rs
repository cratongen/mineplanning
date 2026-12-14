//! Shared types for `mineplanning` and, later, `minescheduling`.
//!
//! Grid indexing follows the `__minetypes__` rule: `origin` is the minimum
//! corner of cell `(0, 0, 0)`, the linear index runs x fastest, and a 3D view
//! has shape `(nz, ny, nx)`.

pub mod economics;
pub mod error;
pub mod grid;
pub mod memory;
pub mod rng;
pub mod slope_table;
pub mod table;

pub use economics::{
    BlockValuation, Destination, DestinationKind, EconomicModel, ScenarioAttributes,
    evaluate_economics, evaluate_expected_economics, evaluate_subblock_economics,
};
pub use error::{MineplanningError, Severity, ValidationFinding, ValidationReport};
pub use grid::{BlockGrid, Layout, SubBlocks};
pub use memory::{MemoryBudget, NeumaierSum};
pub use slope_table::{AzimuthInterp, SlopeSectorRow, SlopeSectorTable};
pub use table::{Column, ColumnValues, Table};
