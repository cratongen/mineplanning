//! Exact block-fraction reserves of selected stopes and the selection result handed to
//! scheduling.

use std::collections::{BTreeMap, BTreeSet, HashMap, VecDeque};

use mineplanning_core::{
    BlockGrid, Column, DestinationKind, EconomicModel, MineplanningError, SubBlocks, Table,
    ValidationReport, from_json_str, to_json_string,
};
use mineplanning_solver::MipSettings;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::conflict::{ConflictGraph, DesignPool, PillarMode, graph_candidates};
use crate::dilution::DomainFilter;
use crate::framework::{FrameworkKind, GridSpec, StopeFramework};
use crate::rules::{ObjectiveMode, StopeRules};
use crate::section_dp::{
    EconParams, StopeCandidate, StopeCandidatePool, check_rock_block, extract_econ_params,
};
use crate::select::{
    CvarMethod, CvarProblem, CvarSelection, DesignAlternatives, NO_WINNER, Selection,
    SelectionProblem, cvar_frontier, lower_tail_cvar, select_stopes, solve_cvar_selection,
    solve_selection,
};
use crate::solid::{
    Part, TriMesh, lattice_jacobian, stope_block_volumes, stope_parts, stope_subblock_volumes,
    to_world, to_world_from_jac, union_mesh,
};

/// Per-block attributes of the block model the framework grid describes.
#[derive(Clone, Copy)]
pub struct BlockAttributes<'a> {
    pub density: &'a [f64],
    pub grade: &'a [f64],
    pub domain: Option<&'a [i32]>,
}

/// Sparse fractions of block volume inside a stope's core and diluted solids.
#[derive(Clone, Debug, PartialEq)]
pub struct BlockFractions {
    /// Block nodes, ascending.
    pub nodes: Vec<usize>,
    pub core: Vec<f64>,
    pub diluted: Vec<f64>,
}

/// Exact fractions of each block inside a candidate's core and diluted solids, reusing an
/// already-constructed [`BlockGrid`].
pub(crate) fn exact_block_fractions_with_grid(
    framework: &StopeFramework,
    grid: &BlockGrid,
    rules: &StopeRules,
    candidate: &StopeCandidate,
) -> Result<BlockFractions, MineplanningError> {
    let cell = grid.cell_volume();
    let (vols, _, _) = stope_block_volumes(framework, grid, rules, candidate)?;
    Ok(BlockFractions {
        nodes: vols.iter().map(|v| v.0).collect(),
        core: vols.iter().map(|v| v.1 / cell).collect(),
        diluted: vols.iter().map(|v| v.2 / cell).collect(),
    })
}

/// Exact fractions of each block inside a candidate's core and diluted solids.
pub fn exact_block_fractions(
    framework: &StopeFramework,
    rules: &StopeRules,
    candidate: &StopeCandidate,
) -> Result<BlockFractions, MineplanningError> {
    let grid = framework.grid.to_block_grid()?;
    exact_block_fractions_with_grid(framework, &grid, rules, candidate)
}

fn exact_subblock_fractions_with_grid(
    framework: &StopeFramework,
    grid: &BlockGrid,
    rules: &StopeRules,
    candidate: &StopeCandidate,
    subs: &SubBlocks,
) -> Result<BlockFractions, MineplanningError> {
    let (vols, _, _) = stope_subblock_volumes(framework, grid, subs, rules, candidate)?;
    Ok(BlockFractions {
        nodes: vols.iter().map(|v| v.0).collect(),
        core: vols.iter().map(|v| v.1 / subs.volume(grid, v.0)).collect(),
        diluted: vols.iter().map(|v| v.2 / subs.volume(grid, v.0)).collect(),
    })
}

/// Exact fractions of each sub-block's own volume inside a candidate's core and diluted
/// solids; `nodes` holds rows of `subs`, sub-blocks of the framework's parent grid.
pub fn exact_subblock_fractions(
    framework: &StopeFramework,
    rules: &StopeRules,
    candidate: &StopeCandidate,
    subs: &SubBlocks,
) -> Result<BlockFractions, MineplanningError> {
    let grid = framework.grid.to_block_grid()?;
    exact_subblock_fractions_with_grid(framework, &grid, rules, candidate, subs)
}

/// Tonnes, metal, and value of one selected stope.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct StopeReserve {
    pub stope_id: u32,
    pub level: i32,
    pub u_start: f64,
    pub u_end: f64,
    pub centroid: [f64; 3],
    pub designed_tonnes: f64,
    pub skin_tonnes: f64,
    pub diluted_tonnes: f64,
    pub designed_metal: f64,
    pub skin_metal: f64,
    pub diluted_metal: f64,
    pub designed_grade: f64,
    pub diluted_grade: f64,
    pub value: f64,
    pub backfill_volume_m3: f64,
    pub cure_lag_days: f64,
    pub is_primary: bool,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct LevelReserve {
    pub level: i32,
    pub n_stopes: u32,
    pub designed_tonnes: f64,
    pub skin_tonnes: f64,
    pub diluted_tonnes: f64,
    pub designed_metal: f64,
    pub skin_metal: f64,
    pub diluted_metal: f64,
    pub diluted_grade: f64,
    pub value: f64,
    pub opening_cost: f64,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct DomainReserve {
    /// Block domain code, -1 when the model has no domain column.
    pub domain: i32,
    pub designed_tonnes: f64,
    pub diluted_tonnes: f64,
    pub designed_metal: f64,
    pub diluted_metal: f64,
    pub diluted_grade: f64,
}

/// Selected stopes with reserves, solids, and the touching and vertical relations a
/// scheduler needs.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct StopeSelectionResult {
    pub framework: StopeFramework,
    pub rules: StopeRules,
    pub mode: PillarMode,
    pub selection: Selection,
    /// The selected candidates, by id.
    pub selected: Vec<StopeCandidate>,
    pub by_stope: Vec<StopeReserve>,
    pub by_level: Vec<LevelReserve>,
    pub by_domain: Vec<DomainReserve>,
    /// Selected pairs whose envelopes touch, `"fill"` mode only.
    pub shared_faces: Vec<(u32, u32)>,
    /// `(upper, lower)` selected pairs on adjacent levels whose strike spans overlap.
    pub vertical_arcs: Vec<(u32, u32)>,
    /// True when tonnes come from caller-supplied fractions.
    pub precomputed_fractions: bool,
    /// Mean net value of the selection over the realisations (CVaR selection), or its
    /// objective from candidate values net of level opening costs (deterministic).
    #[serde(default)]
    pub expected_value: f64,
    /// Lower-tail CVaR of the selection's net value at `alpha`; None for a deterministic
    /// selection.
    #[serde(default)]
    pub cvar: Option<f64>,
    #[serde(default)]
    pub alpha: Option<f64>,
    /// Net value of the selection in each realisation; empty for a deterministic selection.
    #[serde(default)]
    pub scenario_values: Vec<f64>,
    /// Candidates rejected with `ProbabilityTargetFailed`, ascending.
    #[serde(default)]
    pub probability_failed: Vec<u32>,
    /// How each realisation routed a blasted stope (CVaR selection). A deterministic
    /// selection mills every stope.
    #[serde(default, skip_serializing_if = "Recourse::is_always_mill")]
    pub recourse: Recourse,
    /// Diluted tonnes of the selection milled in each realisation; empty for a deterministic
    /// selection. With `scenario_waste_tonnes` it adds up to the tonnes blasted.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub scenario_milled_tonnes: Vec<f64>,
    /// Diluted tonnes of the selection sent to waste in each realisation.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub scenario_waste_tonnes: Vec<f64>,
    /// Diluted metal of the stopes milled in each realisation.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub scenario_milled_metal: Vec<f64>,
    /// Findings on the result. An odd cycle of touching `"fill"` stopes, which no
    /// alternating primary and secondary pattern can colour, is an error finding.
    #[serde(default)]
    pub validation: ValidationReport,
}

/// Dense per-block fractions `(core, diluted)` by stope id, from an external solid
/// engine such as a mesh block-fraction routine.
pub type PrecomputedFractions = BTreeMap<u32, (Vec<f64>, Vec<f64>)>;

fn sparse_from_dense(
    id: u32,
    core: &[f64],
    diluted: &[f64],
    n: usize,
) -> Result<BlockFractions, MineplanningError> {
    if core.len() != n || diluted.len() != n {
        return Err(MineplanningError::InvalidInput(format!(
            "fractions of stope {id} must have one entry per block ({n})"
        )));
    }
    let mut out = BlockFractions {
        nodes: Vec::new(),
        core: Vec::new(),
        diluted: Vec::new(),
    };
    for b in 0..n {
        let (c, d) = (core[b], diluted[b]);
        if !(c.is_finite() && d.is_finite() && c >= 0.0 && d <= 1.0 + 1e-9 && c <= d + 1e-9) {
            return Err(MineplanningError::InvalidInput(format!(
                "fractions of stope {id} at block {b} must satisfy 0 <= core <= diluted <= 1; got ({c}, {d})"
            )));
        }
        if d > 0.0 {
            out.nodes.push(b);
            out.core.push(c);
            out.diluted.push(d);
        }
    }
    Ok(out)
}

fn validate_blocks(blocks: &BlockAttributes<'_>, n: usize) -> Result<(), MineplanningError> {
    if blocks.density.len() != n || blocks.grade.len() != n {
        return Err(MineplanningError::InvalidInput(format!(
            "density and grade must have one entry per block ({n})"
        )));
    }
    if let Some(d) = blocks.domain
        && d.len() != n
    {
        return Err(MineplanningError::InvalidInput(format!(
            "domain must have one entry per block ({n})"
        )));
    }
    for b in 0..n {
        check_rock_block(
            blocks.density[b],
            blocks.grade[b],
            format_args!("block {b}"),
        )?;
    }
    Ok(())
}

/// Selects stopes on the conflict graph, then evaluates exact reserves of the selection.
pub fn select_and_evaluate(
    framework: &StopeFramework,
    rules: &StopeRules,
    pool: &StopeCandidatePool,
    graph: &ConflictGraph,
    econ: &EconomicModel,
    blocks: &BlockAttributes<'_>,
    level_opening_costs: &BTreeMap<i32, f64>,
    settings: &MipSettings,
    fractions: Option<&PrecomputedFractions>,
    cure_lag_days: f64,
) -> Result<StopeSelectionResult, MineplanningError> {
    select_and_evaluate_on(
        framework,
        rules,
        pool,
        graph,
        econ,
        blocks,
        None,
        level_opening_costs,
        settings,
        fractions,
        cure_lag_days,
    )
}

/// As [`select_and_evaluate`], with reserves read from the sub-blocks `subs` of the
/// framework's parent grid: `blocks` holds one density, grade and domain per sub-block, and
/// each sub-block counts with the exact volume of each stope solid inside it.
pub fn select_and_evaluate_subblocked(
    framework: &StopeFramework,
    rules: &StopeRules,
    pool: &StopeCandidatePool,
    graph: &ConflictGraph,
    econ: &EconomicModel,
    blocks: &BlockAttributes<'_>,
    subs: &SubBlocks,
    level_opening_costs: &BTreeMap<i32, f64>,
    settings: &MipSettings,
    cure_lag_days: f64,
) -> Result<StopeSelectionResult, MineplanningError> {
    select_and_evaluate_on(
        framework,
        rules,
        pool,
        graph,
        econ,
        blocks,
        Some(subs),
        level_opening_costs,
        settings,
        None,
        cure_lag_days,
    )
}

/// Internal variant of [`select_and_evaluate`] that reuses a pre-built [`BlockGrid`] and
/// returns the exact per-stope [`BlockFractions`] computed during evaluation so callers such
/// as [`crate::risk::solve_realisation_stopes`] do not recompute them.
#[allow(clippy::too_many_arguments)]
pub(crate) fn select_and_evaluate_with_fractions(
    framework: &StopeFramework,
    grid: &BlockGrid,
    rules: &StopeRules,
    pool: &StopeCandidatePool,
    graph: &ConflictGraph,
    econ: &EconomicModel,
    blocks: &BlockAttributes<'_>,
    level_opening_costs: &BTreeMap<i32, f64>,
    settings: &MipSettings,
    cure_lag_days: f64,
) -> Result<(StopeSelectionResult, BTreeMap<u32, BlockFractions>), MineplanningError> {
    select_and_evaluate_on_grid(
        framework,
        grid,
        rules,
        pool,
        graph,
        econ,
        blocks,
        None,
        level_opening_costs,
        settings,
        None,
        cure_lag_days,
    )
}

#[allow(clippy::too_many_arguments)]
fn select_and_evaluate_on(
    framework: &StopeFramework,
    rules: &StopeRules,
    pool: &StopeCandidatePool,
    graph: &ConflictGraph,
    econ: &EconomicModel,
    blocks: &BlockAttributes<'_>,
    subs: Option<&SubBlocks>,
    level_opening_costs: &BTreeMap<i32, f64>,
    settings: &MipSettings,
    fractions: Option<&PrecomputedFractions>,
    cure_lag_days: f64,
) -> Result<StopeSelectionResult, MineplanningError> {
    check_cure_lag(cure_lag_days)?;
    let grid = framework.grid.to_block_grid()?;
    select_and_evaluate_on_grid(
        framework,
        &grid,
        rules,
        pool,
        graph,
        econ,
        blocks,
        subs,
        level_opening_costs,
        settings,
        fractions,
        cure_lag_days,
    )
    .map(|(res, _)| res)
}

#[allow(clippy::too_many_arguments)]
fn select_and_evaluate_on_grid(
    framework: &StopeFramework,
    grid: &BlockGrid,
    rules: &StopeRules,
    pool: &StopeCandidatePool,
    graph: &ConflictGraph,
    econ: &EconomicModel,
    blocks: &BlockAttributes<'_>,
    subs: Option<&SubBlocks>,
    level_opening_costs: &BTreeMap<i32, f64>,
    settings: &MipSettings,
    fractions: Option<&PrecomputedFractions>,
    cure_lag_days: f64,
) -> Result<(StopeSelectionResult, BTreeMap<u32, BlockFractions>), MineplanningError> {
    check_cure_lag(cure_lag_days)?;
    let n = match subs {
        Some(s) => {
            let cells = grid.count.iter().map(|&c| u64::from(c)).product::<u64>();
            if s.parent().last().is_some_and(|&p| p >= cells) {
                return Err(MineplanningError::InvalidInput(format!(
                    "sub-block parents must be cells of the framework grid ({cells} cells)"
                )));
            }
            s.len()
        }
        None => grid.n_blocks(),
    };
    validate_blocks(blocks, n)?;
    let econ_params = extract_econ_params(econ, &rules.grade_attr)?;
    let selection = select_stopes(pool, graph, level_opening_costs, settings)?;
    let by_id: HashMap<u32, &StopeCandidate> = pool.candidates.iter().map(|c| (c.id, c)).collect();
    let fracs: BTreeMap<u32, BlockFractions> = selection
        .selected_ids
        .par_iter()
        .map(|id| {
            match subs {
                Some(s) => exact_subblock_fractions_with_grid(framework, grid, rules, by_id[id], s),
                None => {
                    candidate_fractions_with_grid(framework, grid, rules, by_id[id], fractions, n)
                }
            }
            .map(|f| (*id, f))
        })
        .collect::<Result<_, _>>()?;
    let volumes: Option<Vec<f64>> = subs.map(|s| (0..s.len()).map(|i| s.volume(grid, i)).collect());
    let risk = Risk {
        expected_value: selection.report.incumbent.unwrap_or(0.0),
        ..Risk::default()
    };
    let res = evaluate(
        framework,
        grid,
        rules,
        pool,
        graph,
        &econ_params,
        blocks,
        level_opening_costs,
        selection,
        &fracs,
        fractions.is_some(),
        cure_lag_days,
        risk,
        None,
        volumes.as_deref(),
    )?;
    Ok((res, fracs))
}

fn check_cure_lag(cure_lag_days: f64) -> Result<(), MineplanningError> {
    if !(cure_lag_days.is_finite() && cure_lag_days >= 0.0) {
        return Err(MineplanningError::InvalidInput(format!(
            "cure_lag_days must be finite and >= 0; got {cure_lag_days}"
        )));
    }
    Ok(())
}

fn candidate_fractions_with_grid(
    framework: &StopeFramework,
    grid: &BlockGrid,
    rules: &StopeRules,
    c: &StopeCandidate,
    fractions: Option<&PrecomputedFractions>,
    n: usize,
) -> Result<BlockFractions, MineplanningError> {
    match fractions {
        Some(map) => {
            let (core, dil) = map.get(&c.id).ok_or_else(|| {
                MineplanningError::InvalidInput(format!(
                    "fractions has no entry for stope {}",
                    c.id
                ))
            })?;
            sparse_from_dense(c.id, core, dil, n)
        }
        None => exact_block_fractions_with_grid(framework, grid, rules, c),
    }
}

#[derive(Default)]
struct Risk {
    expected_value: f64,
    cvar: Option<f64>,
    alpha: Option<f64>,
    scenario_values: Vec<f64>,
    probability_failed: Vec<u32>,
    recourse: Recourse,
    /// Mean value of each selected stope over the realisations, for a recourse that routes
    /// stopes per realisation. None values each stope at the mean grade.
    stope_values: Option<HashMap<u32, f64>>,
    scenario_milled_tonnes: Vec<f64>,
    scenario_waste_tonnes: Vec<f64>,
    scenario_milled_metal: Vec<f64>,
}

/// Realisations of a CVaR selection, block-major: `grades[b * n_scenarios + s]` is the
/// grade of block `b` in realisation `s`. `density` and `domain` hold either one value
/// per block, the same in every realisation, or `N * n_scenarios` block-major values.
/// With `test_domains`, a realisation in which a shape's rock blocks hold a code of -1, a
/// code outside `rules.allowed_domains`, or (without allowed domains) two codes counts as
/// failed for the probability target; otherwise `domain` only splits the reserves.
#[derive(Clone, Copy)]
pub struct Realisations<'a> {
    pub density: &'a [f64],
    pub grades: &'a [f64],
    pub n_scenarios: usize,
    pub domain: Option<&'a [i32]>,
    pub test_domains: bool,
}

impl Realisations<'_> {
    pub(crate) fn validate_lengths(&self, n: usize) -> Result<(), MineplanningError> {
        let s = self.n_scenarios;
        if s == 0 {
            return Err(MineplanningError::InvalidInput(
                "grade realisations need at least one realisation".into(),
            ));
        }
        if self.grades.len() != n * s {
            return Err(MineplanningError::InvalidInput(format!(
                "the grade realisations need {n} x {s} entries; got {}",
                self.grades.len()
            )));
        }
        for (what, len) in [
            ("density", Some(self.density.len())),
            ("domain", self.domain.map(<[i32]>::len)),
        ] {
            if let Some(len) = len
                && len != n
                && len != n * s
            {
                return Err(MineplanningError::InvalidInput(format!(
                    "{what} must have one entry per block ({n}) or one per block and realisation ({}); got {len}",
                    n * s
                )));
            }
        }
        Ok(())
    }
}

/// Value of block `b` in realisation `k` from an array of `n` or `n * s` block-major values.
pub(crate) fn pick<T: Copy>(v: &[T], n: usize, s: usize, b: usize, k: usize) -> T {
    if v.len() == n { v[b] } else { v[b * s + k] }
}

/// Where a blasted stope goes in each realisation of a CVaR selection. `CutoffWaste` and
/// `BestDestination` decide on the stope's realised grade, as if grade control knew it at
/// the blast, so their values are an upper bound on what grade control can deliver. Both
/// need `ObjectiveMode::TotalSubjectToCutoff`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Recourse {
    /// Every stope is milled in every realisation.
    #[default]
    AlwaysMill,
    /// A stope is milled when its realised diluted grade meets `rules.cutoff_grade`, and
    /// otherwise goes to waste for its mining cost alone.
    CutoffWaste,
    /// A stope is milled when milling is worth at least the waste route, which switches at
    /// the marginal cut-off of the mill.
    BestDestination,
}

impl Recourse {
    pub fn parse(s: &str) -> Result<Self, MineplanningError> {
        match s {
            "always_mill" => Ok(Self::AlwaysMill),
            "cutoff_waste" => Ok(Self::CutoffWaste),
            "best_destination" => Ok(Self::BestDestination),
            _ => Err(MineplanningError::InvalidInput(format!(
                "recourse must be 'always_mill', 'cutoff_waste' or 'best_destination'; got {s:?}"
            ))),
        }
    }

    fn is_always_mill(&self) -> bool {
        *self == Self::AlwaysMill
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::AlwaysMill => "always_mill",
            Self::CutoffWaste => "cutoff_waste",
            Self::BestDestination => "best_destination",
        }
    }

    /// Whether a stope of `tonnes` and `metal` in one realisation is milled, and its value
    /// on that route before the development cost.
    pub(crate) fn route(
        self,
        tonnes: f64,
        metal: f64,
        cutoff_grade: f64,
        econ: &EconParams,
    ) -> (bool, f64) {
        let mill = metal * econ.p_net - tonnes * econ.c_stope;
        let waste = -tonnes * econ.c_waste;
        let milled = match self {
            Self::AlwaysMill => true,
            Self::CutoffWaste => tonnes > 0.0 && metal / tonnes >= cutoff_grade - 1e-12,
            Self::BestDestination => mill >= waste,
        };
        (milled, if milled { mill } else { waste })
    }
}

#[inline]
fn axpy_f64_scalar(dst: &mut [f64], src: &[f64], scale: f64) {
    for (d, &s) in dst.iter_mut().zip(src.iter()) {
        *d += scale * s;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn axpy_f64_avx2_fma(dst: &mut [f64], src: &[f64], scale: f64) {
    use std::arch::x86_64::{_mm256_fmadd_pd, _mm256_loadu_pd, _mm256_set1_pd, _mm256_storeu_pd};
    let n = dst.len().min(src.len());
    let vs = _mm256_set1_pd(scale);
    let mut i = 0usize;
    let d_ptr = dst.as_mut_ptr();
    let s_ptr = src.as_ptr();
    while i + 8 <= n {
        // SAFETY: i + 8 <= n <= dst.len().min(src.len()), unaligned loads/stores are valid.
        unsafe {
            let d0 = _mm256_loadu_pd(d_ptr.add(i));
            let s0 = _mm256_loadu_pd(s_ptr.add(i));
            let d1 = _mm256_loadu_pd(d_ptr.add(i + 4));
            let s1 = _mm256_loadu_pd(s_ptr.add(i + 4));
            _mm256_storeu_pd(d_ptr.add(i), _mm256_fmadd_pd(vs, s0, d0));
            _mm256_storeu_pd(d_ptr.add(i + 4), _mm256_fmadd_pd(vs, s1, d1));
        }
        i += 8;
    }
    while i + 4 <= n {
        // SAFETY: i + 4 <= n <= dst.len().min(src.len()).
        unsafe {
            let d0 = _mm256_loadu_pd(d_ptr.add(i));
            let s0 = _mm256_loadu_pd(s_ptr.add(i));
            _mm256_storeu_pd(d_ptr.add(i), _mm256_fmadd_pd(vs, s0, d0));
        }
        i += 4;
    }
    while i < n {
        // SAFETY: i < n <= dst.len().min(src.len()).
        unsafe {
            *d_ptr.add(i) += scale * *s_ptr.add(i);
        }
        i += 1;
    }
}

#[inline]
fn axpy_f64(dst: &mut [f64], src: &[f64], scale: f64) {
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            // SAFETY: AVX2 and FMA support verified at runtime.
            unsafe { axpy_f64_avx2_fma(dst, src, scale) };
            return;
        }
    }
    axpy_f64_scalar(dst, src, scale);
}

/// Risk settings of [`select_and_evaluate_cvar`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CvarOptions {
    /// Weight of the expected value; `1 - lambda_ev` weighs the CVaR.
    pub lambda_ev: f64,
    /// Tail fraction of the lower-tail CVaR.
    pub alpha: f64,
    /// Candidates whose value is positive in fewer than this fraction of the realisations
    /// are rejected with `ProbabilityTargetFailed`.
    pub probability_target: f64,
    /// Coupled MIP or Benders scenario cuts; both solve the same exact problem.
    pub method: CvarMethod,
    /// Destination of a blasted stope in each realisation.
    pub recourse: Recourse,
}

impl Default for CvarOptions {
    fn default() -> Self {
        Self {
            lambda_ev: 0.5,
            alpha: 0.10,
            probability_target: 0.0,
            method: CvarMethod::Coupled,
            recourse: Recourse::AlwaysMill,
        }
    }
}

pub(crate) struct ScenarioInputs {
    pub(crate) ids: Vec<u32>,
    pub(crate) levels: Vec<i32>,
    /// Candidate-major scenario values of the candidates that pass the probability target.
    pub(crate) values: Vec<f64>,
    /// Candidate-major diluted tonnes per scenario (`M * S`), retained so `cvar_result` and
    /// `stope_risk_profile` never re-accumulate block fractions.
    pub(crate) tonnes: Vec<f64>,
    /// Candidate-major diluted metal per scenario (`M * S`).
    pub(crate) metal: Vec<f64>,
    pub(crate) fracs: BTreeMap<u32, BlockFractions>,
    failed: Vec<u32>,
    /// Mean density over the realisations, air counted as 0.
    mean_density: Vec<f64>,
    /// Tonnage-weighted mean grade, so mean density times mean grade is the mean metal.
    mean_grade: Vec<f64>,
    pub(crate) econ_params: EconParams,
    recourse: Recourse,
    grid: BlockGrid,
}

impl ScenarioInputs {
    fn cvar_problem<'a>(
        &'a self,
        n_scenarios: usize,
        graph: &'a ConflictGraph,
        level_opening_costs: &'a BTreeMap<i32, f64>,
    ) -> CvarProblem<'a> {
        CvarProblem {
            ids: &self.ids,
            levels: &self.levels,
            values: &self.values,
            n_scenarios,
            edges: &graph.edges,
            cliques: &graph.cliques,
            level_opening_costs,
            designs: None,
        }
    }
}

/// Scenario values `V = Phi G`: one pass over each candidate's sparse diluted fractions,
/// reading the `S` contiguous realisations of every block it touches. `recourse` then routes
/// each candidate to the mill or to waste per realisation.
#[allow(clippy::too_many_arguments)]
pub(crate) fn scenario_inputs(
    framework: &StopeFramework,
    rules: &StopeRules,
    cands: &[&StopeCandidate],
    econ: &EconomicModel,
    real: &Realisations<'_>,
    probability_target: f64,
    recourse: Recourse,
    fractions: Option<&PrecomputedFractions>,
) -> Result<ScenarioInputs, MineplanningError> {
    if recourse != Recourse::AlwaysMill {
        if rules.objective != ObjectiveMode::TotalSubjectToCutoff {
            return Err(MineplanningError::InvalidInput(format!(
                "recourse {:?} needs objective \"total_subject_to_cutoff\"; \"net_above_cutoff\" \
                 holds no mining or processing cost to price the waste route",
                recourse.as_str()
            )));
        }
        if let Some(w) = econ
            .destinations()
            .iter()
            .find(|d| d.kind == DestinationKind::Waste && d.has_value_attrs())
        {
            return Err(MineplanningError::InvalidInput(format!(
                "recourse {:?} takes a constant waste mining cost; destination {} reads its \
                 cost from a block attribute",
                recourse.as_str(),
                w.name
            )));
        }
        // A waste destination defaults to a mining cost of 0, which would blast a stope for
        // free and overstate every realisation that wastes it.
        if let Some(w) = econ
            .destinations()
            .iter()
            .filter(|d| d.kind == DestinationKind::Waste)
            .min_by(|a, b| {
                (a.mining_cost_per_t + a.processing_cost_per_t)
                    .total_cmp(&(b.mining_cost_per_t + b.processing_cost_per_t))
            })
            && !(w.mining_cost_per_t + w.processing_cost_per_t > 0.0)
        {
            return Err(MineplanningError::InvalidInput(format!(
                "recourse {:?} charges a wasted stope the mining_cost_per_t of destination {}, \
                 which is {}; declare the cost of mining a stope sent to waste",
                recourse.as_str(),
                w.name,
                w.mining_cost_per_t + w.processing_cost_per_t
            )));
        }
    }
    if !(0.0..=1.0).contains(&probability_target) {
        return Err(MineplanningError::InvalidInput(format!(
            "probability_target must be in [0, 1]; got {probability_target}"
        )));
    }
    let grid = framework.grid.to_block_grid()?;
    let n = grid.n_blocks();
    let s = real.n_scenarios;
    real.validate_lengths(n)?;
    let per_density = real.density.len() != n;
    let mut mean_density = if per_density {
        vec![0.0; n]
    } else {
        real.density.to_vec()
    };
    let mut mean_grade = vec![0.0; n];
    // Validate every (rho, g) pair and compute mean density and tonnage-weighted mean grade
    // in one pass (no redundant second validate_blocks pass).
    if per_density {
        for b in 0..n {
            let row = &real.grades[b * s..(b + 1) * s];
            let drow = &real.density[b * s..(b + 1) * s];
            let (mut rho_sum, mut metal_sum) = (0.0, 0.0);
            for k in 0..s {
                let rho = drow[k];
                let g = row[k];
                if !check_rock_block(rho, g, format_args!("block {b} in realisation {k}"))? {
                    continue;
                }
                rho_sum += rho;
                metal_sum += rho * g;
            }
            mean_density[b] = rho_sum / s as f64;
            if rho_sum > 0.0 {
                mean_grade[b] = metal_sum / rho_sum;
            }
        }
    } else {
        let inv_s = 1.0 / s as f64;
        for b in 0..n {
            let rho = real.density[b];
            if rho < 0.0 || rho.is_infinite() {
                return Err(MineplanningError::InvalidInput(format!(
                    "density at block {b} in realisation 0 must be finite and >= 0 (NaN marks air)"
                )));
            }
            if !(rho > 0.0) {
                continue;
            }
            let row = &real.grades[b * s..(b + 1) * s];
            let mut g_sum = 0.0;
            for (k, &g) in row.iter().enumerate() {
                if !(g.is_finite() && g >= 0.0) {
                    return Err(MineplanningError::InvalidInput(format!(
                        "grade at rock block {b} in realisation {k} must be finite and >= 0"
                    )));
                }
                g_sum += g;
            }
            mean_grade[b] = g_sum * inv_s;
        }
    }

    let econ_params = extract_econ_params(econ, &rules.grade_attr)?;
    let cell = grid.cell_volume();
    let track_waste = rules.max_waste_fraction.is_some();
    let test_doms = real.domain.filter(|_| real.test_domains);
    let domain_filter = DomainFilter::from_rules(rules.allowed_domains.as_deref());
    let single_domain = rules.allowed_domains.is_none();

    let evaluated: Vec<(BlockFractions, Vec<f64>, Vec<f64>, Vec<f64>, usize)> = cands
        .par_iter()
        .map(|c| {
            let f = candidate_fractions_with_grid(framework, &grid, rules, c, fractions, n)?;
            let mut tonnes = vec![0.0; s];
            let mut metal = vec![0.0; s];
            let mut waste = if track_waste {
                vec![0.0; s]
            } else {
                Vec::new()
            };
            let mut bad_domain = vec![false; s];

            if !per_density {
                // Fast contiguous path: constant density across realisations.
                let mut total_tonnes = 0.0;
                let mut block_first_dom: Option<i32> = None;
                let mut block_bad_dom = false;
                let per_real_dom = test_doms.is_some_and(|d| d.len() != n);
                let mut first_domain: Vec<Option<i32>> = if per_real_dom && single_domain {
                    vec![None; s]
                } else {
                    Vec::new()
                };

                for k in 0..f.nodes.len() {
                    let b = f.nodes[k];
                    let rho = real.density[b];
                    if !(rho > 0.0) {
                        continue;
                    }
                    let t = f.diluted[k] * cell * rho;
                    total_tonnes += t;
                    let row = &real.grades[b * s..(b + 1) * s];
                    axpy_f64(&mut metal, row, t);
                    if track_waste {
                        for j in 0..s {
                            if row[j] < rules.cutoff_grade {
                                waste[j] += t;
                            }
                        }
                    }
                    if let Some(doms) = test_doms {
                        if per_real_dom {
                            let drow = &doms[b * s..(b + 1) * s];
                            if single_domain {
                                for j in 0..s {
                                    let d = drow[j];
                                    bad_domain[j] |=
                                        d < 0 || first_domain[j].is_some_and(|p| p != d);
                                    first_domain[j].get_or_insert(d);
                                }
                            } else {
                                for j in 0..s {
                                    let d = drow[j];
                                    bad_domain[j] |= d < 0 || !domain_filter.is_allowed(d);
                                }
                            }
                        } else {
                            let d = doms[b];
                            if single_domain {
                                block_bad_dom |= d < 0 || block_first_dom.is_some_and(|p| p != d);
                                block_first_dom.get_or_insert(d);
                            } else {
                                block_bad_dom |= d < 0 || !domain_filter.is_allowed(d);
                            }
                        }
                    }
                }
                tonnes.fill(total_tonnes);
                if block_bad_dom {
                    bad_domain.fill(true);
                }
            } else {
                let mut first_domain: Vec<Option<i32>> = if test_doms.is_some() && single_domain {
                    vec![None; s]
                } else {
                    Vec::new()
                };
                for k in 0..f.nodes.len() {
                    let b = f.nodes[k];
                    let row = &real.grades[b * s..(b + 1) * s];
                    let drow = &real.density[b * s..(b + 1) * s];
                    let dil_cell = f.diluted[k] * cell;
                    for j in 0..s {
                        let rho = drow[j];
                        if !(rho > 0.0) {
                            continue;
                        }
                        let t = dil_cell * rho;
                        tonnes[j] += t;
                        metal[j] += t * row[j];
                        if track_waste && row[j] < rules.cutoff_grade {
                            waste[j] += t;
                        }
                        if let Some(doms) = test_doms {
                            let d = pick(doms, n, s, b, j);
                            if single_domain {
                                bad_domain[j] |= d < 0 || first_domain[j].is_some_and(|p| p != d);
                                first_domain[j].get_or_insert(d);
                            } else {
                                bad_domain[j] |= d < 0 || !domain_filter.is_allowed(d);
                            }
                        }
                    }
                }
            }
            // A selected stope pays its development cost in every realisation.
            let values: Vec<f64> = (0..s)
                .map(|j| {
                    let gross = match rules.objective {
                        ObjectiveMode::TotalSubjectToCutoff => {
                            recourse
                                .route(tonnes[j], metal[j], rules.cutoff_grade, &econ_params)
                                .1
                        }
                        ObjectiveMode::NetAboveCutoff => {
                            econ_params.gross_value(rules, tonnes[j], metal[j])
                        }
                    };
                    gross - rules.stope_development_cost
                })
                .collect();
            let mut passed = 0usize;
            for j in 0..s {
                let t = tonnes[j];
                let value_ok = values[j] > 0.0;
                let cutoff_ok = t > 0.0 && metal[j] / t >= rules.cutoff_grade - 1e-12;
                let waste_ok = rules
                    .max_waste_fraction
                    .is_none_or(|mw| t > 0.0 && waste[j] / t <= mw + 1e-12);
                if value_ok && cutoff_ok && waste_ok && !bad_domain[j] {
                    passed += 1;
                }
            }
            Ok((f, values, tonnes, metal, passed))
        })
        .collect::<Result<_, MineplanningError>>()?;
    let mut out = ScenarioInputs {
        ids: Vec::with_capacity(cands.len()),
        levels: Vec::with_capacity(cands.len()),
        values: Vec::with_capacity(cands.len() * s),
        tonnes: Vec::with_capacity(cands.len() * s),
        metal: Vec::with_capacity(cands.len() * s),
        fracs: BTreeMap::new(),
        failed: Vec::new(),
        mean_density,
        mean_grade,
        econ_params,
        recourse,
        grid,
    };
    for (c, (f, v, t, m, passed)) in cands.iter().zip(evaluated) {
        let pass = passed as f64 / s as f64;
        if pass < probability_target {
            out.failed.push(c.id);
            continue;
        }
        out.ids.push(c.id);
        out.levels.push(c.level);
        out.values.extend(v);
        out.tonnes.extend(t);
        out.metal.extend(m);
        out.fracs.insert(c.id, f);
    }
    out.failed.sort_unstable();
    Ok(out)
}

fn cvar_result(
    framework: &StopeFramework,
    rules: &StopeRules,
    pool: &StopeCandidatePool,
    graph: &ConflictGraph,
    inputs: &ScenarioInputs,
    real: &Realisations<'_>,
    level_opening_costs: &BTreeMap<i32, f64>,
    point: CvarSelection,
    alpha: f64,
    precomputed: bool,
    cure_lag_days: f64,
) -> Result<StopeSelectionResult, MineplanningError> {
    let n = inputs.mean_grade.len();
    let blocks = BlockAttributes {
        density: &inputs.mean_density,
        grade: &inputs.mean_grade,
        domain: real.domain.filter(|d| d.len() == n),
    };
    // Domain codes that change between realisations split the reserves per realisation.
    let split = real.domain.is_some_and(|d| d.len() != n).then_some(real);
    let s = real.n_scenarios;
    let rows: HashMap<u32, usize> = inputs
        .ids
        .iter()
        .enumerate()
        .map(|(i, &id)| (id, i))
        .collect();
    let (mut milled_t, mut waste_t, mut milled_m) = (vec![0.0; s], vec![0.0; s], vec![0.0; s]);
    let mut stope_values = HashMap::new();
    for id in &point.selection.selected_ids {
        let row_idx = rows[id];
        let base = row_idx * s;
        let t_row = &inputs.tonnes[base..base + s];
        let m_row = &inputs.metal[base..base + s];
        for j in 0..s {
            let (milled, _) =
                inputs
                    .recourse
                    .route(t_row[j], m_row[j], rules.cutoff_grade, &inputs.econ_params);
            if milled {
                milled_t[j] += t_row[j];
                milled_m[j] += m_row[j];
            } else {
                waste_t[j] += t_row[j];
            }
        }
        let v_row = &inputs.values[base..base + s];
        stope_values.insert(*id, v_row.iter().sum::<f64>() / s as f64);
    }
    let risk = Risk {
        expected_value: point.expected_value,
        cvar: Some(point.cvar),
        alpha: Some(alpha),
        scenario_values: point.scenario_values,
        probability_failed: inputs.failed.clone(),
        recourse: inputs.recourse,
        // Milling every stope is linear in grade, so the mean grade gives the mean value.
        stope_values: (inputs.recourse != Recourse::AlwaysMill).then_some(stope_values),
        scenario_milled_tonnes: milled_t,
        scenario_waste_tonnes: waste_t,
        scenario_milled_metal: milled_m,
    };
    evaluate(
        framework,
        &inputs.grid,
        rules,
        pool,
        graph,
        &inputs.econ_params,
        &blocks,
        level_opening_costs,
        point.selection,
        &inputs.fracs,
        precomputed,
        cure_lag_days,
        risk,
        split,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
fn prepare_cvar_eval(
    framework: &StopeFramework,
    rules: &StopeRules,
    pool: &StopeCandidatePool,
    graph: &ConflictGraph,
    econ: &EconomicModel,
    real: &Realisations<'_>,
    probability_target: f64,
    recourse: Recourse,
    fractions: Option<&PrecomputedFractions>,
    cure_lag_days: f64,
) -> Result<ScenarioInputs, MineplanningError> {
    check_cure_lag(cure_lag_days)?;
    let cands = graph_candidates(pool, graph)?;
    scenario_inputs(
        framework,
        rules,
        &cands,
        econ,
        real,
        probability_target,
        recourse,
        fractions,
    )
}

/// Risk-aware selection over grade realisations (Rockafellar-Uryasev CVaR MIP), then exact
/// reserves of the selection at the mean grade of the realisations. Under a recourse other
/// than [`Recourse::AlwaysMill`] the value of each stope is its mean over the realisations.
pub fn select_and_evaluate_cvar(
    framework: &StopeFramework,
    rules: &StopeRules,
    pool: &StopeCandidatePool,
    graph: &ConflictGraph,
    econ: &EconomicModel,
    real: &Realisations<'_>,
    level_opening_costs: &BTreeMap<i32, f64>,
    options: &CvarOptions,
    settings: &MipSettings,
    fractions: Option<&PrecomputedFractions>,
    cure_lag_days: f64,
) -> Result<StopeSelectionResult, MineplanningError> {
    let inputs = prepare_cvar_eval(
        framework,
        rules,
        pool,
        graph,
        econ,
        real,
        options.probability_target,
        options.recourse,
        fractions,
        cure_lag_days,
    )?;
    let problem = inputs.cvar_problem(real.n_scenarios, graph, level_opening_costs);
    let point = solve_cvar_selection(
        &problem,
        options.lambda_ev,
        options.alpha,
        None,
        options.method,
        settings,
    )?
    .ok_or_else(|| MineplanningError::InvalidInput("set packing is always feasible".into()))?;
    cvar_result(
        framework,
        rules,
        pool,
        graph,
        &inputs,
        real,
        level_opening_costs,
        point,
        options.alpha,
        fractions.is_some(),
        cure_lag_days,
    )
}

/// Epsilon-constraint expected value versus CVaR frontier ([`cvar_frontier`]), each point
/// with exact reserves at the mean grade, by ascending CVaR.
pub fn cvar_frontier_and_evaluate(
    framework: &StopeFramework,
    rules: &StopeRules,
    pool: &StopeCandidatePool,
    graph: &ConflictGraph,
    econ: &EconomicModel,
    real: &Realisations<'_>,
    level_opening_costs: &BTreeMap<i32, f64>,
    alpha: f64,
    probability_target: f64,
    max_points: usize,
    method: CvarMethod,
    recourse: Recourse,
    settings: &MipSettings,
    fractions: Option<&PrecomputedFractions>,
    cure_lag_days: f64,
) -> Result<Vec<StopeSelectionResult>, MineplanningError> {
    let inputs = prepare_cvar_eval(
        framework,
        rules,
        pool,
        graph,
        econ,
        real,
        probability_target,
        recourse,
        fractions,
        cure_lag_days,
    )?;
    let problem = inputs.cvar_problem(real.n_scenarios, graph, level_opening_costs);
    cvar_frontier(&problem, alpha, max_points, method, settings)?
        .into_iter()
        .map(|point| {
            cvar_result(
                framework,
                rules,
                pool,
                graph,
                &inputs,
                real,
                level_opening_costs,
                point,
                alpha,
                fractions.is_some(),
                cure_lag_days,
            )
        })
        .collect()
}

/// A joint selection over the frameworks of a [`DesignPool`]: the selected stopes and design
/// alternatives under one MIP report, and the exact reserves of each framework's share.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DesignSelectionResult {
    pub designs: DesignAlternatives,
    /// The joint selection in merged ids, with the selected designs.
    pub selection: Selection,
    /// One result per part of the pool, in merged ids: the part's selected stopes with their
    /// reserves and solids. Its `expected_value`, `cvar`, and `scenario_values` count the
    /// part's stopes alone, before design costs, and its `selection` repeats the joint
    /// report without components, levels, or designs.
    pub parts: Vec<StopeSelectionResult>,
    /// Selected pairs whose envelopes touch, within and across frameworks (`"fill"` mode).
    pub shared_faces: Vec<(u32, u32)>,
    /// Objective of a deterministic selection, or the mean net value over the realisations.
    pub expected_value: f64,
    pub cvar: Option<f64>,
    pub alpha: Option<f64>,
    /// Net value of the joint selection in each realisation, design costs subtracted; empty
    /// for a deterministic selection.
    pub scenario_values: Vec<f64>,
    /// An odd cycle of touching `"fill"` stopes over the whole pool is an error finding.
    pub validation: ValidationReport,
}

/// The share of a joint selection whose merged ids lie in `[lo, hi)`.
fn part_selection(joint: &Selection, (lo, hi): (u32, u32)) -> Selection {
    let own = |id: u32| id >= lo && id < hi;
    Selection {
        selected_ids: joint
            .selected_ids
            .iter()
            .copied()
            .filter(|&id| own(id))
            .collect(),
        opened_levels: Vec::new(),
        selected_designs: Vec::new(),
        report: joint.report,
        components: Vec::new(),
        lost: joint
            .lost
            .iter()
            .copied()
            .filter(|&(id, _)| own(id))
            .collect(),
    }
}

/// Computes `shared_faces`, primary stopes, and odd-cycle validation findings for
/// selected stopes in `"fill"` or `"pillar"` mode.
fn colour_touching_stopes(
    selected_ids: &[u32],
    touching: &[(u32, u32)],
    mode: PillarMode,
    scope: &str,
) -> (Vec<(u32, u32)>, BTreeSet<u32>, ValidationReport) {
    let sel_set: BTreeSet<u32> = selected_ids.iter().copied().collect();
    let shared_faces: Vec<(u32, u32)> = touching
        .iter()
        .filter(|(a, b)| sel_set.contains(a) && sel_set.contains(b))
        .copied()
        .collect();
    let (primary, odd_cycles) = primary_colouring(selected_ids, &shared_faces, mode);
    let mut validation = ValidationReport::default();
    for cycle in &odd_cycles {
        validation.push_error(format!(
            "fill-mode stopes {cycle:?}{scope} touch in an odd cycle, so no alternating primary and secondary pattern exists and is_primary marks two touching stopes alike; set the primary stopes by hand"
        ));
    }
    (shared_faces, primary, validation)
}

/// Assembles the joint result; primary and secondary stopes alternate over the touching
/// pairs of the whole pool, so the colouring of each part is redone here.
fn design_result(
    pool: &DesignPool,
    selection: Selection,
    mut parts: Vec<StopeSelectionResult>,
    risk: (f64, Option<f64>, Option<f64>, Vec<f64>),
) -> DesignSelectionResult {
    let (shared_faces, primary, validation) = colour_touching_stopes(
        &selection.selected_ids,
        &pool.graph.touching,
        pool.graph.pillars.mode,
        " of the design pool",
    );
    for part in &mut parts {
        for s in &mut part.by_stope {
            s.is_primary = primary.contains(&s.stope_id);
        }
    }
    let (expected_value, cvar, alpha, scenario_values) = risk;
    DesignSelectionResult {
        designs: pool.designs.clone(),
        selection,
        parts,
        shared_faces,
        expected_value,
        cvar,
        alpha,
        scenario_values,
        validation,
    }
}

fn no_parts() -> MineplanningError {
    MineplanningError::InvalidInput("the design pool has no parts".into())
}

/// Selects stopes and design alternatives over a [`DesignPool`] in one exact selection
/// ([`solve_selection`] with the pool's designs), then evaluates the exact reserves of each
/// part's stopes on its own framework. The joint objective is the value of the selected
/// candidates less the opening cost of the selected designs.
pub fn select_and_evaluate_designs(
    pool: &DesignPool,
    econ: &EconomicModel,
    blocks: &BlockAttributes<'_>,
    settings: &MipSettings,
    cure_lag_days: f64,
) -> Result<DesignSelectionResult, MineplanningError> {
    check_cure_lag(cure_lag_days)?;
    let first = pool.parts.first().ok_or_else(no_parts)?;
    let grid = first.framework.grid.to_block_grid()?;
    validate_blocks(blocks, grid.n_blocks())?;
    let by_id: HashMap<u32, &StopeCandidate> = pool
        .parts
        .iter()
        .flat_map(|p| &p.pool.candidates)
        .filter(|c| c.is_viable())
        .map(|c| (c.id, c))
        .collect();
    let ids = &pool.graph.candidate_ids;
    let mut values = Vec::with_capacity(ids.len());
    let mut levels = Vec::with_capacity(ids.len());
    for id in ids {
        let c = by_id.get(id).ok_or_else(|| {
            MineplanningError::InvalidInput(format!(
                "conflict graph candidate {id} is not a viable candidate of the design pool"
            ))
        })?;
        values.push(c.value);
        levels.push(c.level);
    }
    let none = BTreeMap::new();
    let selection = solve_selection(
        &SelectionProblem {
            ids,
            values: &values,
            levels: &levels,
            edges: &pool.graph.edges,
            cliques: &pool.graph.cliques,
            level_opening_costs: &none,
            designs: Some(&pool.designs),
        },
        settings,
    )?;
    let parts = pool
        .parts
        .iter()
        .enumerate()
        .map(|(k, part)| {
            let own = part_selection(&selection, pool.id_range(k));
            let econ_params = extract_econ_params(econ, &part.rules.grade_attr)?;
            let fracs: BTreeMap<u32, BlockFractions> = own
                .selected_ids
                .par_iter()
                .map(|id| {
                    exact_block_fractions_with_grid(&part.framework, &grid, &part.rules, by_id[id])
                        .map(|f| (*id, f))
                })
                .collect::<Result<_, _>>()?;
            let risk = Risk {
                expected_value: own.selected_ids.iter().map(|id| by_id[id].value).sum(),
                ..Risk::default()
            };
            evaluate(
                &part.framework,
                &grid,
                &part.rules,
                &part.pool,
                &pool.graph,
                &econ_params,
                blocks,
                &none,
                own,
                &fracs,
                false,
                cure_lag_days,
                risk,
                None,
                None,
            )
        })
        .collect::<Result<Vec<_>, MineplanningError>>()?;
    let objective = selection.report.incumbent.unwrap_or(0.0);
    Ok(design_result(
        pool,
        selection,
        parts,
        (objective, None, None, Vec::new()),
    ))
}

/// Risk-aware selection of stopes and design alternatives over a [`DesignPool`]: one CVaR
/// MIP ([`solve_cvar_selection`] with the pool's designs) over the scenario values of every
/// part's candidates, then the reserves of each part at the mean grade. A selected design
/// pays its opening cost in every realisation.
pub fn select_and_evaluate_designs_cvar(
    pool: &DesignPool,
    econ: &EconomicModel,
    real: &Realisations<'_>,
    options: &CvarOptions,
    settings: &MipSettings,
    cure_lag_days: f64,
) -> Result<DesignSelectionResult, MineplanningError> {
    check_cure_lag(cure_lag_days)?;
    if pool.parts.is_empty() {
        return Err(no_parts());
    }
    let s = real.n_scenarios;
    let inputs: Vec<ScenarioInputs> = pool
        .parts
        .iter()
        .map(|part| {
            let mut cands = part.pool.viable_candidates();
            cands.sort_by_key(|c| c.id);
            scenario_inputs(
                &part.framework,
                &part.rules,
                &cands,
                econ,
                real,
                options.probability_target,
                options.recourse,
                None,
            )
        })
        .collect::<Result<_, _>>()?;
    let ids: Vec<u32> = inputs.iter().flat_map(|i| &i.ids).copied().collect();
    let levels: Vec<i32> = inputs.iter().flat_map(|i| &i.levels).copied().collect();
    let values: Vec<f64> = inputs.iter().flat_map(|i| &i.values).copied().collect();
    let none = BTreeMap::new();
    let problem = CvarProblem {
        ids: &ids,
        levels: &levels,
        values: &values,
        n_scenarios: s,
        edges: &pool.graph.edges,
        cliques: &pool.graph.cliques,
        level_opening_costs: &none,
        designs: Some(&pool.designs),
    };
    let point = solve_cvar_selection(
        &problem,
        options.lambda_ev,
        options.alpha,
        None,
        options.method,
        settings,
    )?
    .ok_or_else(|| MineplanningError::InvalidInput("set packing is always feasible".into()))?;
    let parts = pool
        .parts
        .iter()
        .zip(&inputs)
        .enumerate()
        .map(|(k, (part, input))| {
            let own = part_selection(&point.selection, pool.id_range(k));
            let rows: HashMap<u32, usize> = input
                .ids
                .iter()
                .enumerate()
                .map(|(i, &id)| (id, i))
                .collect();
            let mut scenario_values = vec![0.0; s];
            for id in &own.selected_ids {
                let row = &input.values[rows[id] * s..(rows[id] + 1) * s];
                for (total, v) in scenario_values.iter_mut().zip(row) {
                    *total += v;
                }
            }
            let own_point = CvarSelection {
                selection: own,
                expected_value: scenario_values.iter().sum::<f64>() / s as f64,
                cvar: lower_tail_cvar(&scenario_values, options.alpha)?,
                scenario_values,
            };
            cvar_result(
                &part.framework,
                &part.rules,
                &part.pool,
                &pool.graph,
                input,
                real,
                &none,
                own_point,
                options.alpha,
                false,
                cure_lag_days,
            )
        })
        .collect::<Result<Vec<_>, MineplanningError>>()?;
    Ok(design_result(
        pool,
        point.selection,
        parts,
        (
            point.expected_value,
            Some(point.cvar),
            Some(options.alpha),
            point.scenario_values,
        ),
    ))
}

impl DesignSelectionResult {
    /// One row per design alternative, in the order of the design ids: its parent (-1 for
    /// none), its opening cost, whether it is selected, and the number and the summed value
    /// of the selected stopes tagged with it.
    pub fn by_design_table(&self) -> Table {
        let d = &self.designs;
        let of: HashMap<u32, u32> = d.candidates.iter().copied().collect();
        let parent: HashMap<u32, u32> = d.parents.iter().copied().collect();
        let mut stopes: HashMap<u32, (i32, f64)> = HashMap::new();
        for s in self.parts.iter().flat_map(|p| &p.by_stope) {
            if let Some(design) = of.get(&s.stope_id) {
                let e = stopes.entry(*design).or_default();
                e.0 += 1;
                e.1 += s.value;
            }
        }
        let on = |id: &u32| self.selection.selected_designs.contains(id);
        let stope = |id: &u32| stopes.get(id).copied().unwrap_or_default();
        grid_table(
            self.parts.first().map(|p| &p.framework.grid),
            vec![
                Column::i32("design", d.ids.iter().map(|&id| id as i32).collect()),
                Column::i32(
                    "parent",
                    d.ids
                        .iter()
                        .map(|id| parent.get(id).map_or(-1, |&p| p as i32))
                        .collect(),
                ),
                Column::f64("opening_cost", Some("currency"), d.costs.clone()),
                Column::bool("selected", d.ids.iter().map(on).collect()),
                Column::i32("n_stopes", d.ids.iter().map(|id| stope(id).0).collect()),
                Column::f64(
                    "value",
                    Some("currency"),
                    d.ids.iter().map(|id| stope(id).1).collect(),
                ),
            ],
        )
    }

    pub fn to_json(&self) -> Result<String, MineplanningError> {
        to_json_string(self)
    }

    pub fn from_json(text: &str) -> Result<Self, MineplanningError> {
        from_json_str(text, "DesignSelectionResult")
    }
}

/// Computes `(upper_id, lower_id)` pairs on adjacent levels whose strike spans
/// `[u_start_idx, u_end_idx)` overlap, in `O(N log N + |arcs|)` time via sweep-line.
fn compute_vertical_arcs(selected: &[StopeCandidate]) -> Vec<(u32, u32)> {
    let mut by_level: BTreeMap<i32, Vec<(u32, u32, u32)>> = BTreeMap::new();
    for c in selected {
        by_level
            .entry(c.level)
            .or_default()
            .push((c.u_start_idx, c.u_end_idx, c.id));
    }
    let mut arcs = Vec::new();
    for (&lvl, lowers) in &by_level {
        let Some(uppers) = by_level.get(&(lvl + 1)) else {
            continue;
        };
        // Event kind: 0 = lower end, 1 = upper end, 2 = lower start, 3 = upper start.
        // Ends precede starts at the same u index so touching spans do not emit an arc.
        let mut events: Vec<(u32, u8, u32)> = Vec::with_capacity(2 * (lowers.len() + uppers.len()));
        for &(s, e, id) in lowers {
            events.push((s, 2, id));
            events.push((e, 0, id));
        }
        for &(s, e, id) in uppers {
            events.push((s, 3, id));
            events.push((e, 1, id));
        }
        events.sort_unstable();
        let mut active_lowers: Vec<u32> = Vec::new();
        let mut active_uppers: Vec<u32> = Vec::new();
        for (_, kind, id) in events {
            match kind {
                0 => {
                    if let Some(p) = active_lowers.iter().position(|&x| x == id) {
                        active_lowers.swap_remove(p);
                    }
                }
                1 => {
                    if let Some(p) = active_uppers.iter().position(|&x| x == id) {
                        active_uppers.swap_remove(p);
                    }
                }
                2 => {
                    for &upper_id in &active_uppers {
                        arcs.push((upper_id, id));
                    }
                    active_lowers.push(id);
                }
                _ => {
                    for &lower_id in &active_lowers {
                        arcs.push((id, lower_id));
                    }
                    active_uppers.push(id);
                }
            }
        }
    }
    arcs.sort_unstable();
    arcs
}

#[allow(clippy::too_many_arguments)]
fn evaluate(
    framework: &StopeFramework,
    grid: &BlockGrid,
    rules: &StopeRules,
    pool: &StopeCandidatePool,
    graph: &ConflictGraph,
    econ_params: &EconParams,
    blocks: &BlockAttributes<'_>,
    level_opening_costs: &BTreeMap<i32, f64>,
    selection: Selection,
    fracs: &BTreeMap<u32, BlockFractions>,
    precomputed_fractions: bool,
    cure_lag_days: f64,
    risk: Risk,
    split: Option<&Realisations<'_>>,
    volumes: Option<&[f64]>,
) -> Result<StopeSelectionResult, MineplanningError> {
    let n = grid.n_blocks();
    let by_id: HashMap<u32, &StopeCandidate> = pool.candidates.iter().map(|c| (c.id, c)).collect();
    let selected: Vec<StopeCandidate> = selection
        .selected_ids
        .iter()
        .map(|id| by_id[id].clone())
        .collect();

    let (shared_faces, primary, validation) = colour_touching_stopes(
        &selection.selected_ids,
        &graph.touching,
        graph.pillars.mode,
        "",
    );
    let vertical_arcs = compute_vertical_arcs(&selected);

    let cell = grid.cell_volume();
    let fracs: Vec<&BlockFractions> = selected
        .iter()
        .map(|c| {
            fracs.get(&c.id).ok_or_else(|| {
                MineplanningError::InvalidInput(format!(
                    "fractions has no entry for selected stope {}",
                    c.id
                ))
            })
        })
        .collect::<Result<_, _>>()?;

    let planar_jac = if matches!(framework.kind, FrameworkKind::Planar { .. }) {
        Some(lattice_jacobian(framework, 0, 0)?)
    } else {
        None
    };
    let du = framework.section_spacing_m;
    let gs = econ_params.grade_scale;
    let per_stope: Vec<(StopeReserve, BTreeMap<i32, [f64; 4]>, f64)> = selected
        .par_iter()
        .zip(fracs.par_iter())
        .map(|(c, &f)| {
            let (mut td, mut tc, mut md, mut mc) = (0.0, 0.0, 0.0, 0.0);
            let mut local_domains: BTreeMap<i32, [f64; 4]> = BTreeMap::new();
            for k in 0..f.nodes.len() {
                let b = f.nodes[k];
                let rho = blocks.density[b];
                if !(rho > 0.0) {
                    continue;
                }
                let g = blocks.grade[b];
                let vol = volumes.map_or(cell, |v| v[b]);
                let (t_core, t_dil) = (f.core[k] * vol * rho, f.diluted[k] * vol * rho);
                tc += t_core;
                td += t_dil;
                mc += t_core * g;
                md += t_dil * g;
                let mut add = |dom: i32, t_core: f64, t_dil: f64, g: f64| {
                    let e = local_domains.entry(dom).or_insert([0.0; 4]);
                    e[0] += t_core;
                    e[1] += t_dil;
                    e[2] += t_core * g;
                    e[3] += t_dil * g;
                };
                match split {
                    None => add(blocks.domain.map_or(-1, |d| d[b]), t_core, t_dil, g),
                    Some(real) => {
                        let s = real.n_scenarios;
                        let doms = real.domain.expect("split needs domains");
                        for j in 0..s {
                            let rho_j = pick(real.density, n, s, b, j);
                            if !(rho_j > 0.0) {
                                continue;
                            }
                            let w = vol * rho_j / s as f64;
                            add(
                                pick(doms, n, s, b, j),
                                f.core[k] * w,
                                f.diluted[k] * w,
                                real.grades[b * s + j],
                            );
                        }
                    }
                }
            }
            let at_mean_grade = econ_params.stope_value(rules, td, md);
            let value = risk
                .stope_values
                .as_ref()
                .map_or(at_mean_grade, |values| values[&c.id]);
            let (centroid, volume) = solid_centroid(framework, planar_jac, rules, c)?;
            let sr = StopeReserve {
                stope_id: c.id,
                level: c.level,
                u_start: f64::from(c.u_start_idx) * du,
                u_end: f64::from(c.u_end_idx) * du,
                centroid,
                designed_tonnes: tc,
                skin_tonnes: td - tc,
                diluted_tonnes: td,
                designed_metal: mc * gs,
                skin_metal: (md - mc) * gs,
                diluted_metal: md * gs,
                designed_grade: if tc > 0.0 { mc / tc } else { 0.0 },
                diluted_grade: if td > 0.0 { md / td } else { 0.0 },
                value,
                backfill_volume_m3: volume,
                cure_lag_days,
                is_primary: primary.contains(&c.id),
            };
            Ok((sr, local_domains, md))
        })
        .collect::<Result<_, MineplanningError>>()?;

    let mut by_stope = Vec::with_capacity(selected.len());
    let mut domains: BTreeMap<i32, DomainReserve> = BTreeMap::new();
    let mut domain_raw_md: BTreeMap<i32, f64> = BTreeMap::new();
    let mut level_raw_md: BTreeMap<i32, f64> = BTreeMap::new();
    for (sr, local_domains, md_raw) in per_stope {
        *level_raw_md.entry(sr.level).or_insert(0.0) += md_raw;
        by_stope.push(sr);
        for (dom, vals) in local_domains {
            let e = domains.entry(dom).or_insert_with(|| DomainReserve {
                domain: dom,
                ..Default::default()
            });
            e.designed_tonnes += vals[0];
            e.diluted_tonnes += vals[1];
            e.designed_metal += vals[2] * gs;
            e.diluted_metal += vals[3] * gs;
            *domain_raw_md.entry(dom).or_insert(0.0) += vals[3];
        }
    }
    let mut levels: BTreeMap<i32, LevelReserve> = BTreeMap::new();
    for l in &selection.opened_levels {
        levels.insert(
            *l,
            LevelReserve {
                level: *l,
                ..Default::default()
            },
        );
    }
    for s in &by_stope {
        let e = levels.entry(s.level).or_insert_with(|| LevelReserve {
            level: s.level,
            ..Default::default()
        });
        e.n_stopes += 1;
        e.designed_tonnes += s.designed_tonnes;
        e.skin_tonnes += s.skin_tonnes;
        e.diluted_tonnes += s.diluted_tonnes;
        e.designed_metal += s.designed_metal;
        e.skin_metal += s.skin_metal;
        e.diluted_metal += s.diluted_metal;
        e.value += s.value;
    }
    for e in levels.values_mut() {
        let raw_md = level_raw_md.get(&e.level).copied().unwrap_or(0.0);
        e.diluted_grade = if e.diluted_tonnes > 0.0 {
            raw_md / e.diluted_tonnes
        } else {
            0.0
        };
        if selection.opened_levels.contains(&e.level) {
            e.opening_cost = level_opening_costs.get(&e.level).copied().unwrap_or(0.0);
        }
    }
    for e in domains.values_mut() {
        let raw_md = domain_raw_md.get(&e.domain).copied().unwrap_or(0.0);
        e.diluted_grade = if e.diluted_tonnes > 0.0 {
            raw_md / e.diluted_tonnes
        } else {
            0.0
        };
    }
    Ok(StopeSelectionResult {
        framework: framework.clone(),
        rules: rules.clone(),
        mode: graph.pillars.mode,
        selection,
        selected,
        by_stope,
        by_level: levels.into_values().collect(),
        by_domain: domains.into_values().collect(),
        shared_faces,
        vertical_arcs,
        precomputed_fractions,
        expected_value: risk.expected_value,
        cvar: risk.cvar,
        alpha: risk.alpha,
        scenario_values: risk.scenario_values,
        probability_failed: risk.probability_failed,
        recourse: risk.recourse,
        scenario_milled_tonnes: risk.scenario_milled_tonnes,
        scenario_waste_tonnes: risk.scenario_waste_tonnes,
        scenario_milled_metal: risk.scenario_milled_metal,
        validation,
    })
}

/// Volume-weighted centroid and exact world volume of the diluted solid.
fn solid_centroid(
    framework: &StopeFramework,
    planar_jac: Option<([f64; 3], [[f64; 3]; 3])>,
    rules: &StopeRules,
    c: &StopeCandidate,
) -> Result<([f64; 3], f64), MineplanningError> {
    let mut acc = [0.0; 3];
    let mut vol = 0.0;
    for (_, b) in stope_parts(framework, rules, c)? {
        let pp = match planar_jac {
            Some((o, j)) => to_world_from_jac(o, &j, &b),
            None => to_world(framework, &b)?,
        };
        let v = pp.volume();
        let ct = pp.centroid();
        for k in 0..3 {
            acc[k] += v * ct[k];
        }
        vol += v;
    }
    if vol > 0.0 {
        for a in &mut acc {
            *a /= vol;
        }
    }
    Ok((acc, vol))
}

/// Primary stopes: all of them in `"pillar"` mode; in `"fill"` mode a breadth-first
/// two-colouring of the touching graph from the smallest id of each component. Also returns
/// one odd cycle, in walking order, for each component the colouring cannot make
/// alternate.
fn primary_colouring(
    ids: &[u32],
    faces: &[(u32, u32)],
    mode: PillarMode,
) -> (BTreeSet<u32>, Vec<Vec<u32>>) {
    if mode == PillarMode::Pillar {
        return (ids.iter().copied().collect(), Vec::new());
    }
    let mut adj: BTreeMap<u32, Vec<u32>> = ids.iter().map(|&i| (i, Vec::new())).collect();
    for &(a, b) in faces {
        adj.get_mut(&a).expect("selected").push(b);
        adj.get_mut(&b).expect("selected").push(a);
    }
    for ns in adj.values_mut() {
        ns.sort_unstable();
    }
    let mut colour: BTreeMap<u32, bool> = BTreeMap::new();
    let mut parent: BTreeMap<u32, u32> = BTreeMap::new();
    let mut cycles = Vec::new();
    for &s in ids {
        if colour.contains_key(&s) {
            continue;
        }
        colour.insert(s, true);
        let mut clash: Option<(u32, u32)> = None;
        let mut q = VecDeque::from([s]);
        while let Some(x) = q.pop_front() {
            let cx = colour[&x];
            for &y in &adj[&x] {
                match colour.get(&y) {
                    None => {
                        colour.insert(y, !cx);
                        parent.insert(y, x);
                        q.push_back(y);
                    }
                    Some(&cy) if cy == cx && clash.is_none() => clash = Some((x, y)),
                    _ => {}
                }
            }
        }
        // Breadth-first depths of two touching stopes of one colour are equal, so their
        // tree paths up to the common ancestor have equal length and close an odd cycle.
        if let Some((x, y)) = clash {
            let up = |mut v: u32| {
                let mut path = vec![v];
                while let Some(&p) = parent.get(&v) {
                    path.push(p);
                    v = p;
                }
                path
            };
            let (px, py) = (up(x), up(y));
            let on_y: BTreeSet<u32> = py.iter().copied().collect();
            let lca = *px.iter().find(|v| on_y.contains(v)).expect("one tree");
            let mut cycle: Vec<u32> = px.iter().copied().take_while(|&v| v != lca).collect();
            cycle.push(lca);
            let back: Vec<u32> = py.iter().copied().take_while(|&v| v != lca).collect();
            cycle.extend(back.into_iter().rev());
            let first = (0..cycle.len())
                .min_by_key(|&k| cycle[k])
                .expect("non-empty");
            cycle.rotate_left(first);
            cycles.push(cycle);
        }
    }
    let primary = colour
        .into_iter()
        .filter(|&(_, c)| c)
        .map(|(i, _)| i)
        .collect();
    (primary, cycles)
}

fn grid_table(grid: Option<&GridSpec>, columns: Vec<Column>) -> Table {
    let mut table = Table::new(columns);
    if let Some(g) = grid {
        table.crs = g.crs.clone();
        table.length_unit = g.length_unit.clone();
    }
    table
}

impl StopeSelectionResult {
    fn table(&self, columns: Vec<Column>) -> Table {
        grid_table(Some(&self.framework.grid), columns)
    }

    pub fn by_stope_table(&self) -> Table {
        let s = &self.by_stope;
        let f = |g: fn(&StopeReserve) -> f64| s.iter().map(g).collect::<Vec<f64>>();
        self.table(vec![
            Column::i32("stope_id", s.iter().map(|r| r.stope_id as i32).collect()),
            Column::i32("level", s.iter().map(|r| r.level).collect()),
            Column::f64("u_start", Some("m"), f(|r| r.u_start)),
            Column::f64("u_end", Some("m"), f(|r| r.u_end)),
            Column::f64("centroid_x", Some("m"), f(|r| r.centroid[0])),
            Column::f64("centroid_y", Some("m"), f(|r| r.centroid[1])),
            Column::f64("centroid_z", Some("m"), f(|r| r.centroid[2])),
            Column::f64("designed_tonnes", Some("t"), f(|r| r.designed_tonnes)),
            Column::f64("skin_tonnes", Some("t"), f(|r| r.skin_tonnes)),
            Column::f64("diluted_tonnes", Some("t"), f(|r| r.diluted_tonnes)),
            Column::f64("designed_grade", None, f(|r| r.designed_grade)),
            Column::f64("diluted_grade", None, f(|r| r.diluted_grade)),
            Column::f64("designed_metal", None, f(|r| r.designed_metal)),
            Column::f64("skin_metal", None, f(|r| r.skin_metal)),
            Column::f64("diluted_metal", None, f(|r| r.diluted_metal)),
            Column::f64("value", Some("currency"), f(|r| r.value)),
            Column::f64(
                "backfill_volume_m3",
                Some("m3"),
                f(|r| r.backfill_volume_m3),
            ),
            Column::f64("cure_lag_days", Some("d"), f(|r| r.cure_lag_days)),
            Column::bool("is_primary", s.iter().map(|r| r.is_primary).collect()),
        ])
    }

    pub fn by_level_table(&self) -> Table {
        let s = &self.by_level;
        let f = |g: fn(&LevelReserve) -> f64| s.iter().map(g).collect::<Vec<f64>>();
        self.table(vec![
            Column::i32("level", s.iter().map(|r| r.level).collect()),
            Column::i32("n_stopes", s.iter().map(|r| r.n_stopes as i32).collect()),
            Column::f64("designed_tonnes", Some("t"), f(|r| r.designed_tonnes)),
            Column::f64("skin_tonnes", Some("t"), f(|r| r.skin_tonnes)),
            Column::f64("diluted_tonnes", Some("t"), f(|r| r.diluted_tonnes)),
            Column::f64("designed_metal", None, f(|r| r.designed_metal)),
            Column::f64("skin_metal", None, f(|r| r.skin_metal)),
            Column::f64("diluted_metal", None, f(|r| r.diluted_metal)),
            Column::f64("diluted_grade", None, f(|r| r.diluted_grade)),
            Column::f64("value", Some("currency"), f(|r| r.value)),
            Column::f64("opening_cost", Some("currency"), f(|r| r.opening_cost)),
        ])
    }

    pub fn by_domain_table(&self) -> Table {
        let s = &self.by_domain;
        let f = |g: fn(&DomainReserve) -> f64| s.iter().map(g).collect::<Vec<f64>>();
        self.table(vec![
            Column::i32("domain", s.iter().map(|r| r.domain).collect()),
            Column::f64("designed_tonnes", Some("t"), f(|r| r.designed_tonnes)),
            Column::f64("diluted_tonnes", Some("t"), f(|r| r.diluted_tonnes)),
            Column::f64("designed_metal", None, f(|r| r.designed_metal)),
            Column::f64("diluted_metal", None, f(|r| r.diluted_metal)),
            Column::f64("diluted_grade", None, f(|r| r.diluted_grade)),
        ])
    }

    /// Viable candidates left out, with the selected neighbour that displaced them (-1
    /// when a level opening cost did).
    pub fn rejections_table(&self) -> Table {
        let mut l: Vec<(u32, u32, bool)> = self
            .selection
            .lost
            .iter()
            .map(|&(a, b)| (a, b, false))
            .collect();
        l.extend(
            self.probability_failed
                .iter()
                .map(|&a| (a, NO_WINNER, true)),
        );
        l.sort_unstable();
        self.table(vec![
            Column::i32("stope_id", l.iter().map(|r| r.0 as i32).collect()),
            Column::i64(
                "winner",
                l.iter()
                    .map(|r| if r.1 == NO_WINNER { -1 } else { i64::from(r.1) })
                    .collect(),
            ),
            Column::bool("probability_target_failed", l.iter().map(|r| r.2).collect()),
        ])
    }

    /// Closed meshes of the selected stopes, by id: the core when `diluted` is false,
    /// else core plus skins.
    pub fn solids(&self, diluted: bool) -> Result<Vec<(u32, TriMesh)>, MineplanningError> {
        self.selected
            .par_iter()
            .map(|c| {
                let boxes: Vec<_> = stope_parts(&self.framework, &self.rules, c)?
                    .into_iter()
                    .filter(|(p, _)| diluted || *p == Part::Core)
                    .map(|(_, b)| b)
                    .collect();
                Ok((c.id, union_mesh(&self.framework, &boxes)?))
            })
            .collect()
    }

    pub fn to_json(&self) -> Result<String, MineplanningError> {
        to_json_string(self)
    }

    pub fn from_json(text: &str) -> Result<Self, MineplanningError> {
        from_json_str(text, "StopeSelectionResult")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::conflict::tests::{cand, framework, rules};
    use crate::conflict::{PillarRules, build_pillar_conflicts};
    use mineplanning_core::{Destination, DestinationKind};

    fn econ() -> EconomicModel {
        let process = Destination::new(
            "mill".into(),
            DestinationKind::Process,
            Some("au".into()),
            50.0,
            0.0,
            0.9,
            1.0,
            5.0,
            10.0,
            0.0,
            None,
        );
        EconomicModel::new(vec![process.unwrap()]).unwrap()
    }

    #[test]
    fn dipping_stope_fractions_hold_the_exact_solid_volume_and_balance() {
        let fw = framework(65.0, 12, 3, 20);
        let r = rules((0.5, 0.75, 1.0, 0.5));
        let grid = fw.grid.to_block_grid().unwrap();
        let n = grid.n_blocks();
        let density: Vec<f64> = (0..n).map(|b| 2.5 + 0.001 * (b % 97) as f64).collect();
        let grade: Vec<f64> = (0..n).map(|b| (b % 13) as f64 * 0.3).collect();
        let domain: Vec<i32> = (0..n).map(|b| (b % 3) as i32).collect();
        // Walls far enough from the grid edges that the solids stay inside.
        let pool = StopeCandidatePool {
            candidates: vec![
                cand(0, 1, 1, 4, 30.0, 34.0, 5.0),
                cand(1, 1, 6, 10, 30.0, 33.0, 4.0),
                cand(2, 1, 3, 7, 30.0, 34.0, 6.0),
            ],
        };
        let p = PillarRules::new(PillarMode::Pillar, 3.0, 3.0, 0.0).unwrap();
        let g = build_pillar_conflicts(&fw, &r, &pool, &p).unwrap();
        let blocks = BlockAttributes {
            density: &density,
            grade: &grade,
            domain: Some(&domain),
        };
        let res = select_and_evaluate(
            &fw,
            &r,
            &pool,
            &g,
            &econ(),
            &blocks,
            &BTreeMap::new(),
            &MipSettings::default(),
            None,
            0.0,
        )
        .unwrap();
        assert_eq!(res.selection.selected_ids, vec![0, 1]);
        assert_eq!(res.selection.lost, vec![(2, 0)]);
        let cell = grid.cell_volume();
        let mut phi = vec![0.0; n];
        for c in &res.selected {
            let f = exact_block_fractions(&fw, &r, c).unwrap();
            let total: f64 = f.diluted.iter().sum::<f64>() * cell;
            let (_, vol) = solid_centroid(&fw, None, &r, c).unwrap();
            // Core volume per section: du * level height * wall width (unit determinant).
            let core_exact = 4.0 * 20.0 * (c.walls[0].1 - c.walls[0].0) * c.walls.len() as f64;
            let core: f64 = f.core.iter().sum::<f64>() * cell;
            assert!(
                (core - core_exact).abs() < 1e-9 * core_exact,
                "{core} vs {core_exact}"
            );
            assert!((total - vol).abs() < 1e-9 * vol, "{total} vs {vol}");
            for (k, &b) in f.nodes.iter().enumerate() {
                phi[b] += f.diluted[k];
            }
            // The mesh encloses the same volume.
            let mesh = res
                .solids(true)
                .unwrap()
                .into_iter()
                .find(|m| m.0 == c.id)
                .unwrap()
                .1;
            assert!((mesh.signed_volume() - vol).abs() < 1e-9 * vol);
        }
        assert!(phi.iter().all(|&x| x <= 1.0 + 1e-12));
        let tonnes: f64 = (0..n).map(|b| phi[b] * cell * density[b]).sum();
        let metal: f64 = (0..n).map(|b| phi[b] * cell * density[b] * grade[b]).sum();
        for (t, m) in [
            (
                res.by_stope.iter().map(|s| s.diluted_tonnes).sum::<f64>(),
                res.by_stope.iter().map(|s| s.diluted_metal).sum::<f64>(),
            ),
            (
                res.by_level.iter().map(|s| s.diluted_tonnes).sum(),
                res.by_level.iter().map(|s| s.diluted_metal).sum(),
            ),
            (
                res.by_domain.iter().map(|s| s.diluted_tonnes).sum(),
                res.by_domain.iter().map(|s| s.diluted_metal).sum(),
            ),
        ] {
            assert!((t - tonnes).abs() < 1e-11 * tonnes);
            assert!((m - metal).abs() < 1e-11 * metal);
        }
        for s in &res.by_stope {
            assert!((s.designed_tonnes + s.skin_tonnes - s.diluted_tonnes).abs() < 1e-9);
        }
        let back = StopeSelectionResult::from_json(&res.to_json().unwrap()).unwrap();
        assert_eq!(back, res);
    }

    #[test]
    fn sub_block_fractions_match_a_refined_grid_and_reserves_match_the_parents() {
        let fw = framework(65.0, 12, 3, 20);
        let r = rules((0.5, 0.75, 1.0, 0.5));
        let grid = fw.grid.to_block_grid().unwrap();
        let n = grid.n_blocks();
        // Every parent cell cut into 2 x 2 x 2 sub-blocks, row = 8 parent + x + 2 y + 4 z.
        let (mut parent, mut lo, mut hi) = (Vec::new(), Vec::new(), Vec::new());
        for p in 0..n as u64 {
            for c in 0..8u32 {
                let o = [c & 1, (c >> 1) & 1, (c >> 2) & 1].map(|v| f64::from(v) * 0.5);
                parent.push(p);
                lo.push(o);
                hi.push(o.map(|v| v + 0.5));
            }
        }
        let subs = SubBlocks::new(&grid, parent, lo, hi).unwrap();
        let fine = mineplanning_core::BlockGrid::regular(
            grid.origin,
            grid.size.map(|s| s / 2.0),
            grid.count.map(|c| c * 2),
            grid.rotation,
            None,
            None,
        )
        .unwrap();
        let fine_fw = StopeFramework {
            grid: crate::framework::GridSpec::from_block_grid(&fine, None),
            ..fw.clone()
        };
        let c = cand(0, 1, 1, 4, 30.0, 34.0, 5.0);
        let f = exact_subblock_fractions(&fw, &r, &c, &subs).unwrap();
        let g = exact_block_fractions(&fine_fw, &r, &c).unwrap();
        let mut by_row = BTreeMap::new();
        for (k, &b) in g.nodes.iter().enumerate() {
            let (x, y, z) = fine.ijk_of_node(b);
            let p = grid.parent_linear(x / 2, y / 2, z / 2) as usize;
            by_row.insert(8 * p + (x % 2 + 2 * (y % 2) + 4 * (z % 2)) as usize, k);
        }
        assert_eq!(f.nodes, by_row.keys().copied().collect::<Vec<_>>());
        for (k, row) in f.nodes.iter().enumerate() {
            let j = by_row[row];
            assert!((f.core[k] - g.core[j]).abs() < 1e-9, "{row}");
            assert!((f.diluted[k] - g.diluted[j]).abs() < 1e-9, "{row}");
        }

        // Sub-blocks that carry their parent's attributes give the parents' reserves.
        let density: Vec<f64> = (0..n).map(|b| 2.5 + 0.001 * (b % 97) as f64).collect();
        let grade: Vec<f64> = (0..n).map(|b| (b % 13) as f64 * 0.3).collect();
        let domain: Vec<i32> = (0..n).map(|b| (b % 3) as i32).collect();
        let spread = |v: &[f64]| v.iter().flat_map(|&x| [x; 8]).collect::<Vec<_>>();
        let (sub_rho, sub_g) = (spread(&density), spread(&grade));
        let sub_dom: Vec<i32> = domain.iter().flat_map(|&d| [d; 8]).collect();
        let pool = StopeCandidatePool {
            candidates: vec![c, cand(1, 1, 6, 10, 30.0, 33.0, 4.0)],
        };
        let p = PillarRules::new(PillarMode::Pillar, 3.0, 3.0, 0.0).unwrap();
        let graph = build_pillar_conflicts(&fw, &r, &pool, &p).unwrap();
        let attrs = |rho, g, d| BlockAttributes {
            density: rho,
            grade: g,
            domain: Some(d),
        };
        let costs = BTreeMap::new();
        let settings = MipSettings::default();
        let whole = select_and_evaluate(
            &fw,
            &r,
            &pool,
            &graph,
            &econ(),
            &attrs(&density, &grade, &domain),
            &costs,
            &settings,
            None,
            0.0,
        )
        .unwrap();
        let split = select_and_evaluate_subblocked(
            &fw,
            &r,
            &pool,
            &graph,
            &econ(),
            &attrs(&sub_rho, &sub_g, &sub_dom),
            &subs,
            &costs,
            &settings,
            0.0,
        )
        .unwrap();
        assert_eq!(split.selection.selected_ids, whole.selection.selected_ids);
        let close = |a: f64, b: f64| (a - b).abs() <= 1e-9 * b.abs().max(1.0);
        for (a, b) in split.by_stope.iter().zip(&whole.by_stope) {
            assert!(close(a.designed_tonnes, b.designed_tonnes));
            assert!(close(a.diluted_tonnes, b.diluted_tonnes));
            assert!(close(a.diluted_metal, b.diluted_metal));
            assert!(close(a.value, b.value));
        }
        for (a, b) in split.by_domain.iter().zip(&whole.by_domain) {
            assert!(close(a.diluted_tonnes, b.diluted_tonnes));
            assert!(close(a.diluted_metal, b.diluted_metal));
        }
    }

    fn assert_odd_cycle(cycle: &[u32], faces: &[(u32, u32)]) {
        assert_eq!(cycle.len() % 2, 1, "{cycle:?}");
        let edge = |a: u32, b: u32| faces.contains(&(a, b)) || faces.contains(&(b, a));
        for k in 0..cycle.len() {
            assert!(edge(cycle[k], cycle[(k + 1) % cycle.len()]), "{cycle:?}");
        }
    }

    #[test]
    fn primary_colouring_names_odd_cycles_and_alternates_otherwise() {
        let tri = [(1, 2), (2, 3), (1, 3)];
        let (_, cycles) = primary_colouring(&[1, 2, 3, 7], &tri, PillarMode::Fill);
        assert_eq!(cycles.len(), 1);
        assert_odd_cycle(&cycles[0], &tri);
        let (primary, cycles) = primary_colouring(&[1, 2, 3, 7], &tri, PillarMode::Pillar);
        assert!(cycles.is_empty() && primary.len() == 4);

        // A five-cycle with a chord-free tail, and a separate square.
        let faces = [
            (0, 1),
            (1, 2),
            (2, 3),
            (3, 4),
            (0, 4),
            (4, 5),
            (10, 11),
            (11, 12),
            (12, 13),
            (10, 13),
        ];
        let ids = [0, 1, 2, 3, 4, 5, 10, 11, 12, 13];
        let (primary, cycles) = primary_colouring(&ids, &faces, PillarMode::Fill);
        assert_eq!(cycles.len(), 1);
        assert_eq!(cycles[0].len(), 5);
        assert_odd_cycle(&cycles[0], &faces);
        for &(a, b) in &faces[6..] {
            assert_ne!(primary.contains(&a), primary.contains(&b));
        }
    }

    #[test]
    fn touching_fill_stopes_in_a_triangle_raise_a_validation_finding() {
        // Two stopes side by side on level 0 and one on level 1 above both: every pair
        // shares a face, so the touching graph is a triangle.
        let fw = framework(90.0, 12, 2, 20);
        let r = rules((0.0, 0.0, 0.0, 0.0));
        let pool = StopeCandidatePool {
            candidates: vec![
                cand(0, 0, 0, 3, 4.0, 8.0, 5.0),
                cand(1, 0, 3, 6, 4.0, 8.0, 5.0),
                cand(2, 1, 1, 5, 4.0, 8.0, 5.0),
            ],
        };
        let p = PillarRules::new(PillarMode::Fill, 0.0, 0.0, 0.0).unwrap();
        let g = build_pillar_conflicts(&fw, &r, &pool, &p).unwrap();
        assert_eq!(g.touching, vec![(0, 1), (0, 2), (1, 2)]);
        let n = fw.grid.to_block_grid().unwrap().n_blocks();
        let (density, grade) = (vec![2.5; n], vec![2.0; n]);
        let blocks = BlockAttributes {
            density: &density,
            grade: &grade,
            domain: None,
        };
        let res = select_and_evaluate(
            &fw,
            &r,
            &pool,
            &g,
            &econ(),
            &blocks,
            &BTreeMap::new(),
            &MipSettings::default(),
            None,
            0.0,
        )
        .unwrap();
        assert_eq!(res.selection.selected_ids, vec![0, 1, 2]);
        assert_eq!(res.validation.error_count(), 1);
        let msg = &res.validation.findings[0].message;
        assert!(
            msg.contains("odd cycle") && msg.contains("stopes [0, "),
            "{msg}"
        );
        assert_odd_cycle(&[0, 1, 2], &g.touching);
        // Without the third stope the pair alternates and nothing is reported.
        let two = StopeCandidatePool {
            candidates: pool.candidates[..2].to_vec(),
        };
        let g2 = build_pillar_conflicts(&fw, &r, &two, &p).unwrap();
        let res2 = select_and_evaluate(
            &fw,
            &r,
            &two,
            &g2,
            &econ(),
            &blocks,
            &BTreeMap::new(),
            &MipSettings::default(),
            None,
            0.0,
        )
        .unwrap();
        assert!(res2.validation.findings.is_empty());
        assert_ne!(res2.by_stope[0].is_primary, res2.by_stope[1].is_primary);
    }

    #[test]
    fn per_realisation_density_and_domains_count_in_the_probability_target_and_balance() {
        let fw = framework(90.0, 12, 1, 20);
        let r = rules((0.0, 0.0, 0.0, 0.0));
        let pool = StopeCandidatePool {
            candidates: vec![
                cand(0, 0, 1, 3, 4.0, 8.0, 1.0),
                cand(1, 0, 6, 9, 4.0, 8.0, 1.0),
            ],
        };
        let p = PillarRules::new(PillarMode::Pillar, 4.0, 3.0, 0.0).unwrap();
        let g = build_pillar_conflicts(&fw, &r, &pool, &p).unwrap();
        let grid = fw.grid.to_block_grid().unwrap();
        let (n, s, cell) = (grid.n_blocks(), 4usize, grid.cell_volume());
        let density: Vec<f64> = (0..n * s)
            .map(|i| 2.5 + 0.1 * (i % s) as f64 + 0.001 * (i / s % 7) as f64)
            .collect();
        let grades: Vec<f64> = (0..n * s).map(|i| 2.0 + 0.05 * (i % 5) as f64).collect();
        let mut domain = vec![0i32; n * s];
        let f0 = exact_block_fractions(&fw, &r, &pool.candidates[0]).unwrap();
        let odd = f0.nodes[0];
        for k in [0, 1] {
            domain[odd * s + k] = 1;
        }
        let real = Realisations {
            density: &density,
            grades: &grades,
            n_scenarios: s,
            domain: Some(&domain),
            test_domains: true,
        };
        let run = |target: f64, real: &Realisations<'_>| {
            let options = CvarOptions {
                lambda_ev: 1.0,
                alpha: 0.5,
                probability_target: target,
                ..CvarOptions::default()
            };
            select_and_evaluate_cvar(
                &fw,
                &r,
                &pool,
                &g,
                &econ(),
                real,
                &BTreeMap::new(),
                &options,
                &MipSettings::default(),
                None,
                0.0,
            )
            .unwrap()
        };
        // Stope 0 spans two domains in realisations 0 and 1: it passes in half of them.
        let strict = run(0.6, &real);
        assert_eq!(strict.probability_failed, vec![0]);
        assert_eq!(strict.selection.selected_ids, vec![1]);
        let loose = run(0.5, &real);
        assert!(loose.probability_failed.is_empty());
        assert_eq!(loose.selection.selected_ids, vec![0, 1]);
        // Without the domain test the same codes only split the reserves.
        let untested = run(
            0.6,
            &Realisations {
                test_domains: false,
                ..real
            },
        );
        assert!(untested.probability_failed.is_empty());

        // Reserves are the realisation means of the exact tonnes and metal.
        let (mut tonnes, mut metal, mut dom1) = (0.0, 0.0, 0.0);
        for c in &pool.candidates {
            let f = exact_block_fractions(&fw, &r, c).unwrap();
            for (k, &b) in f.nodes.iter().enumerate() {
                for j in 0..s {
                    let t = f.diluted[k] * cell * density[b * s + j] / s as f64;
                    tonnes += t;
                    metal += t * grades[b * s + j];
                    if domain[b * s + j] == 1 {
                        dom1 += t;
                    }
                }
            }
        }
        for (t, m) in [
            (
                loose.by_stope.iter().map(|x| x.diluted_tonnes).sum::<f64>(),
                loose.by_stope.iter().map(|x| x.diluted_metal).sum::<f64>(),
            ),
            (
                loose.by_domain.iter().map(|x| x.diluted_tonnes).sum(),
                loose.by_domain.iter().map(|x| x.diluted_metal).sum(),
            ),
        ] {
            assert!((t - tonnes).abs() < 1e-11 * tonnes, "{t} vs {tonnes}");
            assert!((m - metal).abs() < 1e-11 * metal, "{m} vs {metal}");
        }
        let d1 = loose.by_domain.iter().find(|d| d.domain == 1).unwrap();
        assert!((d1.diluted_tonnes - dom1).abs() < 1e-11 * dom1);
        // The reported value is the mean scenario value.
        let value: f64 = loose.by_stope.iter().map(|x| x.value).sum();
        assert!((value - loose.expected_value).abs() < 1e-9 * value.abs());
        let mean: f64 = loose.scenario_values.iter().sum::<f64>() / s as f64;
        assert!((mean - loose.expected_value).abs() < 1e-9 * mean.abs());
    }

    #[test]
    fn stope_development_cost_is_paid_once_per_stope_and_in_every_realisation() {
        use crate::rules::RejectReason;
        use crate::section_dp::generate_stope_candidates;

        // Uniform grade on two sections: candidate 1 spans both, candidates 0 and 2 one each,
        // and in fill mode with no pillar the two short stopes are compatible.
        let fw = framework(90.0, 2, 1, 10);
        let n = fw.grid.to_block_grid().unwrap().n_blocks();
        let (density, s) = (vec![2.5; n], 3usize);
        let grades = BTreeMap::from([("au".to_string(), vec![4.0; n])]);
        let sims: Vec<f64> = (0..n * s)
            .map(|i| 3.0 + (i % s) as f64 + 0.01 * (i / s % 5) as f64)
            .collect();
        let p = PillarRules::new(PillarMode::Fill, 0.0, 0.0, 0.0).unwrap();
        let run = |cost: f64| {
            let r = rules((0.0, 0.0, 0.0, 0.0))
                .with_stope_development_cost(cost)
                .unwrap();
            let pool =
                generate_stope_candidates(&fw, &r, &econ(), &density, &grades, None, None).unwrap();
            let g = build_pillar_conflicts(&fw, &r, &pool, &p).unwrap();
            let blocks = BlockAttributes {
                density: &density,
                grade: &grades["au"],
                domain: None,
            };
            let exact = MipSettings {
                rel_gap: 0.0,
                abs_gap: 0.0,
                ..MipSettings::default()
            };
            let det = select_and_evaluate(
                &fw,
                &r,
                &pool,
                &g,
                &econ(),
                &blocks,
                &BTreeMap::new(),
                &exact,
                None,
                0.0,
            )
            .unwrap();
            let real = Realisations {
                density: &density,
                grades: &sims,
                n_scenarios: s,
                domain: None,
                test_domains: false,
            };
            let options = CvarOptions {
                lambda_ev: 1.0,
                ..CvarOptions::default()
            };
            let risk = select_and_evaluate_cvar(
                &fw,
                &r,
                &pool,
                &g,
                &econ(),
                &real,
                &BTreeMap::new(),
                &options,
                &exact,
                None,
                0.0,
            )
            .unwrap();
            (pool, det, risk)
        };
        let (free, det_free, risk_free) = run(0.0);
        let gross = free.candidates[1].value;
        let tol = 1e-9 * gross;
        assert!(gross > 0.0);
        assert!((free.candidates[0].value + free.candidates[2].value - gross).abs() <= tol);
        let total = |r: &StopeSelectionResult| r.by_stope.iter().map(|x| x.value).sum::<f64>();
        assert!((total(&det_free) - gross).abs() <= tol);

        // A cost every candidate can pay: the single stope pays it once and wins.
        let cost = 0.1 * gross;
        let (pool, det, risk) = run(cost);
        for (c, c0) in pool.candidates.iter().zip(&free.candidates) {
            assert!(c.is_viable());
            assert!((c.value - (c0.value - cost)).abs() <= tol);
            assert_eq!(
                (c.diluted_tonnes, c.diluted_metal),
                (c0.diluted_tonnes, c0.diluted_metal)
            );
        }
        for r in [&det, &risk] {
            assert_eq!(r.selection.selected_ids, vec![1]);
        }
        let split = pool.candidates[0].value + pool.candidates[2].value;
        assert!((total(&det) - split - cost).abs() <= tol);
        assert!((det.expected_value - (gross - cost)).abs() <= tol);
        let st = &det.by_stope[0];
        assert_eq!(
            (st.diluted_tonnes, st.diluted_metal),
            (
                det_free.by_stope.iter().map(|x| x.diluted_tonnes).sum(),
                det_free.by_stope.iter().map(|x| x.diluted_metal).sum()
            )
        );
        assert_eq!(risk.scenario_values.len(), s);
        for (v, v0) in risk.scenario_values.iter().zip(&risk_free.scenario_values) {
            assert!((v - (v0 - cost)).abs() <= tol, "{v} vs {v0}");
        }

        // A cost between the value of a short stope and of the long one rejects the short ones.
        let (pool, det, _) = run(0.75 * gross);
        for k in [0, 2] {
            let c = &pool.candidates[k];
            assert_eq!(c.reject_reasons, vec![RejectReason::NonPositiveValue]);
            assert_eq!(c.diluted_tonnes, free.candidates[k].diluted_tonnes);
        }
        assert_eq!(det.selection.selected_ids, vec![1]);
        assert!((total(&det) - 0.25 * gross).abs() <= tol);
    }

    #[test]
    fn recourse_routes_each_realisation_and_tonnes_and_values_balance() {
        // No waste destination: a wasted tonne pays the mill's mining cost of 5. The net price
        // is 45 and milling costs 15, so the marginal grade is 10 / 45 and the cut-off 0.3 sits
        // above it. Realisation 1 falls between the two and realisation 2 below both.
        let fw = framework(90.0, 12, 1, 20);
        let mut r = rules((0.0, 0.0, 0.0, 0.0));
        r.cutoff_grade = 0.3;
        let pool = StopeCandidatePool {
            candidates: vec![
                cand(0, 0, 1, 3, 4.0, 8.0, 1.0),
                cand(1, 0, 6, 9, 4.0, 8.0, 1.0),
            ],
        };
        let p = PillarRules::new(PillarMode::Pillar, 4.0, 3.0, 0.0).unwrap();
        let g = build_pillar_conflicts(&fw, &r, &pool, &p).unwrap();
        let grid = fw.grid.to_block_grid().unwrap();
        let (n, s, cell) = (grid.n_blocks(), 4usize, grid.cell_volume());
        let density = vec![2.5; n];
        let level = [1.0, 0.25, 0.1, 0.5];
        let grades: Vec<f64> = (0..n * s)
            .map(|i| level[i % s] * (1.0 + 0.01 * (i / s % 3) as f64))
            .collect();
        let real = Realisations {
            density: &density,
            grades: &grades,
            n_scenarios: s,
            domain: None,
            test_domains: false,
        };
        let (p_net, c_mill, c_waste, dev) = (45.0, 15.0, 5.0, 100.0);
        let costed = r.clone().with_stope_development_cost(dev).unwrap();
        let mass: Vec<(Vec<f64>, Vec<f64>)> = pool
            .candidates
            .iter()
            .map(|c| {
                let f = exact_block_fractions(&fw, &costed, c).unwrap();
                let (mut t, mut m) = (vec![0.0; s], vec![0.0; s]);
                for (k, &b) in f.nodes.iter().enumerate() {
                    for j in 0..s {
                        t[j] += f.diluted[k] * cell * density[b];
                        m[j] += f.diluted[k] * cell * density[b] * grades[b * s + j];
                    }
                }
                (t, m)
            })
            .collect();
        let run = |recourse: Recourse| {
            let options = CvarOptions {
                lambda_ev: 1.0,
                recourse,
                ..CvarOptions::default()
            };
            select_and_evaluate_cvar(
                &fw,
                &costed,
                &pool,
                &g,
                &econ(),
                &real,
                &BTreeMap::new(),
                &options,
                &MipSettings::default(),
                None,
                0.0,
            )
            .unwrap()
        };
        for (recourse, milled) in [
            (Recourse::AlwaysMill, [true, true, true, true]),
            (Recourse::CutoffWaste, [true, false, false, true]),
            (Recourse::BestDestination, [true, true, false, true]),
        ] {
            let res = run(recourse);
            assert_eq!(res.recourse, recourse);
            assert_eq!(res.selection.selected_ids, vec![0, 1]);
            for j in 0..s {
                let (mut value, mut blasted) = (0.0, 0.0);
                for (t, m) in &mass {
                    value += if milled[j] {
                        m[j] * p_net - t[j] * c_mill
                    } else {
                        -t[j] * c_waste
                    } - dev;
                    blasted += t[j];
                }
                let tol = 1e-9 * blasted;
                assert!(
                    (res.scenario_values[j] - value).abs() < tol,
                    "{recourse:?} {j}"
                );
                let (mt, wt) = (res.scenario_milled_tonnes[j], res.scenario_waste_tonnes[j]);
                assert!((mt + wt - blasted).abs() < 1e-12 * blasted);
                assert_eq!(if milled[j] { wt } else { mt }, 0.0);
                let balance =
                    res.scenario_milled_metal[j] * p_net - mt * c_mill - wt * c_waste - 2.0 * dev;
                assert!((res.scenario_values[j] - balance).abs() < tol);
            }
            let by_stope: f64 = res.by_stope.iter().map(|x| x.value).sum();
            assert!((by_stope - res.expected_value).abs() < 1e-9 * by_stope.abs());
            let tonnes: f64 = res.by_stope.iter().map(|x| x.diluted_tonnes).sum();
            let routed: f64 = (0..s)
                .map(|j| res.scenario_milled_tonnes[j] + res.scenario_waste_tonnes[j])
                .sum::<f64>()
                / s as f64;
            assert!((tonnes - routed).abs() < 1e-11 * tonnes);
            let back = StopeSelectionResult::from_json(&res.to_json().unwrap()).unwrap();
            assert_eq!(back, res);
        }
        // The excess-metal objective holds no cost to price a waste route.
        let mut excess = costed.clone();
        excess.objective = ObjectiveMode::NetAboveCutoff;
        let options = CvarOptions {
            recourse: Recourse::CutoffWaste,
            ..CvarOptions::default()
        };
        assert!(
            select_and_evaluate_cvar(
                &fw,
                &excess,
                &pool,
                &g,
                &econ(),
                &real,
                &BTreeMap::new(),
                &options,
                &MipSettings::default(),
                None,
                0.0,
            )
            .is_err()
        );
    }

    #[test]
    fn axpy_f64_avx2_matches_scalar() {
        for &len in &[0usize, 1, 3, 4, 5, 7, 8, 9, 15, 16, 33, 100, 1025] {
            let src: Vec<f64> = (0..len).map(|i| 0.37 * (i as f64) - 11.25).collect();
            let base: Vec<f64> = (0..len).map(|i| 1.13 * (i as f64) + 0.5).collect();
            let scale = std::f64::consts::E;
            let mut got = base.clone();
            let mut expect = base;
            axpy_f64(&mut got, &src, scale);
            axpy_f64_scalar(&mut expect, &src, scale);
            for (k, (&a, &b)) in got.iter().zip(&expect).enumerate() {
                let tol = 1e-13 * b.abs().max(1.0);
                assert!((a - b).abs() <= tol, "len={len} k={k}: {a} vs {b}");
            }
        }
    }
}
