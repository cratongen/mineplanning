//! Solvers shared with `minescheduling` at the Rust crate level.
//!
//! M1 ships the precedence graph. Pseudoflow, simplex, and branch-and-bound
//! arrive with the milestones that use them.

pub mod graph;

pub use graph::PrecedenceGraph;
