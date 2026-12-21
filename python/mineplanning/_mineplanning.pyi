from collections.abc import Iterable, Mapping, Sequence
from typing import Any, Literal, TypeAlias

import numpy as np
from numpy.typing import NDArray

from mineplanning._access import AccessJunction, ShaftLocation
from mineplanning._pit_design import DesignedPit, RampVolume
from mineplanning._protocol import DevelopmentFeedback, Mesh, Polylines, StopeRiskProfile, Table

__version__: str

class Destination:
    def __init__(
        self,
        name: str,
        *,
        kind: Literal["process", "waste"] = "process",
        grade_attr: str | None = None,
        price: float = 0.0,
        selling_cost: float = 0.0,
        recovery: float = 1.0,
        grade_scale: float = 1.0,
        mining_cost_per_t: float = 0.0,
        processing_cost_per_t: float = 0.0,
        depth_cost_per_t_m: float = 0.0,
        reference_z: float | None = None,
        revenue_per_t_attr: str | None = None,
        cost_per_t_attr: str | None = None,
    ) -> None: ...
    @property
    def name(self) -> str: ...
    @property
    def kind(self) -> Literal["process", "waste"]: ...
    @property
    def grade_attr(self) -> str | None: ...
    @property
    def price(self) -> float: ...
    @property
    def selling_cost(self) -> float: ...
    @property
    def recovery(self) -> float: ...
    @property
    def grade_scale(self) -> float: ...
    @property
    def mining_cost_per_t(self) -> float: ...
    @property
    def processing_cost_per_t(self) -> float: ...
    @property
    def depth_cost_per_t_m(self) -> float: ...
    @property
    def reference_z(self) -> float | None: ...
    @property
    def revenue_per_t_attr(self) -> str | None: ...
    @property
    def cost_per_t_attr(self) -> str | None: ...
    @property
    def breakeven_cutoff(self) -> float | None: ...
    @property
    def marginal_cutoff(self) -> float | None: ...
    def to_json(self) -> str: ...
    @staticmethod
    def from_json(json_str: str) -> Destination: ...

class BlockValuation:
    @property
    def value(self) -> NDArray[np.float64]: ...
    @property
    def destination_idx(self) -> NDArray[np.int32]: ...
    @property
    def destination_names(self) -> tuple[str, ...]: ...
    @property
    def tonnes(self) -> NDArray[np.float64]: ...
    @property
    def ore_tonnes(self) -> NDArray[np.float64]: ...
    @property
    def contained_metal(self) -> NDArray[np.float64]: ...
    @property
    def recovered_metal(self) -> NDArray[np.float64]: ...
    def __len__(self) -> int: ...
    def to_table(self) -> Table: ...

class EconomicModel:
    def __init__(self, destinations: Sequence[Destination]) -> None: ...
    @property
    def destinations(self) -> tuple[Destination, ...]: ...
    @property
    def revenue_factor(self) -> float: ...
    def with_revenue_factor(self, revenue_factor: float) -> EconomicModel: ...
    def marginal_cutoff(self, name: str, *, revenue_factor: float | None = None) -> float | None: ...
    def breakeven_cutoff(self, name: str, *, revenue_factor: float | None = None) -> float | None: ...
    def evaluate(
        self,
        model: Any,
        density: NDArray[np.float64] | str | None = None,
        grades: Mapping[str, NDArray[np.float64]] | None = None,
        *,
        revenue_factor: float | None = None,
        probabilities: NDArray[np.float64] | Sequence[float] | None = None,
    ) -> BlockValuation: ...
    def to_json(self) -> str: ...
    @staticmethod
    def from_json(json_str: str) -> EconomicModel: ...

class SlopeSectorRow:
    def __init__(
        self,
        domain: int,
        azimuth_deg: float,
        face_angle_deg: float,
        bench_height_m: float,
        berm_width_m: float,
        min_berm_width_m: float,
        inter_ramp_deg: float | None = None,
        *,
        ramp_allowance_deg: float | None = None,
    ) -> None: ...
    @property
    def domain(self) -> int: ...
    @property
    def azimuth_deg(self) -> float: ...
    @property
    def face_angle_deg(self) -> float: ...
    @property
    def bench_height_m(self) -> float: ...
    @property
    def berm_width_m(self) -> float: ...
    @property
    def min_berm_width_m(self) -> float: ...
    @property
    def inter_ramp_deg(self) -> float: ...
    @property
    def ramp_allowance_deg(self) -> float | None: ...
    def to_json(self) -> str: ...
    @staticmethod
    def from_json(json_str: str) -> SlopeSectorRow: ...

class SlopeSectorTable:
    def __init__(
        self,
        rows: Sequence[SlopeSectorRow],
        *,
        interp: Literal["cosine", "linear", "none"] = "cosine",
    ) -> None: ...
    @property
    def interp(self) -> Literal["cosine", "linear", "none"]: ...
    @property
    def rows(self) -> tuple[SlopeSectorRow, ...]: ...
    def inter_ramp_angle(
        self, domain: int, wall_azimuth_deg: float, *, use_ramp_allowance: bool = True
    ) -> float: ...
    def face_parameters(self, domain: int, wall_azimuth_deg: float) -> tuple[float, float, float, bool]: ...
    def to_json(self) -> str: ...
    @staticmethod
    def from_json(json_str: str) -> SlopeSectorTable: ...

class PrecedenceGraph:
    def __init__(self, n_nodes: int, arcs: NDArray[np.integer] | Sequence[Sequence[int]]) -> None: ...
    @property
    def n_nodes(self) -> int: ...
    @property
    def n_arcs(self) -> int: ...
    @property
    def arcs(self) -> NDArray[np.uint32]: ...
    @property
    def covered(self) -> NDArray[np.bool_]: ...
    def predecessors_of(self, node: int) -> NDArray[np.uint32]: ...
    def successors_of(self, node: int) -> NDArray[np.uint32]: ...
    def is_closed(self, mask: NDArray[np.bool_]) -> bool: ...
    def closure_of(self, mask: NDArray[np.bool_]) -> NDArray[np.bool_]: ...
    def to_json(self) -> str: ...
    @staticmethod
    def from_json(json_str: str) -> PrecedenceGraph: ...

class StopeFramework:
    @staticmethod
    def planar(
        model: Any,
        *,
        origin: tuple[float, float, float],
        strike_deg: float,
        dip_deg: float,
        section_spacing_m: float,
        level_interval_m: float,
        cell_m: float,
        u_count: int,
        v_count: int,
        w_count: int,
    ) -> StopeFramework: ...
    @staticmethod
    def model_derived(
        model: Any,
        *,
        mid_surface_coords: NDArray[np.float64],
        mid_surface_normals: NDArray[np.float64],
        section_spacing_m: float,
        level_interval_m: float,
        cell_m: float,
        u_count: int,
        v_count: int,
        w_count: int,
        fault_block_id: int = 0,
    ) -> StopeFramework: ...
    @property
    def kind(self) -> Literal["planar", "model_derived"]: ...
    @property
    def section_spacing_m(self) -> float: ...
    @property
    def level_interval_m(self) -> float: ...
    @property
    def cell_m(self) -> float: ...
    @property
    def dims(self) -> tuple[int, int, int]: ...
    def to_json(self) -> str: ...
    @staticmethod
    def from_json(json_str: str) -> StopeFramework: ...

class StopeRules:
    def __init__(
        self,
        *,
        length_m: tuple[float, float],
        true_width_m: tuple[float, float],
        skins_m: tuple[float, float, float, float],
        cutoff_grade: float,
        grade_attr: str,
        wall_step_cells: int = 1,
        objective: Literal["total_subject_to_cutoff", "net_above_cutoff"] = "total_subject_to_cutoff",
        max_waste_fraction: float | None = None,
        allowed_domains: Sequence[int] | None = None,
        max_dip_change_deg: float | None = None,
        max_strike_change_deg: float | None = None,
        max_exclusion_fraction: float | None = None,
        stope_development_cost: float = 0.0,
    ) -> None: ...
    @property
    def length_m(self) -> tuple[float, float]: ...
    @property
    def true_width_m(self) -> tuple[float, float]: ...
    @property
    def skins_m(self) -> tuple[float, float, float, float]: ...
    @property
    def cutoff_grade(self) -> float: ...
    @property
    def grade_attr(self) -> str: ...
    @property
    def wall_step_cells(self) -> int: ...
    @property
    def objective(self) -> str: ...
    @property
    def max_waste_fraction(self) -> float | None: ...
    @property
    def allowed_domains(self) -> tuple[int, ...] | None: ...
    @property
    def max_dip_change_deg(self) -> float | None: ...
    @property
    def max_strike_change_deg(self) -> float | None: ...
    @property
    def max_exclusion_fraction(self) -> float | None: ...
    @property
    def stope_development_cost(self) -> float: ...
    def to_json(self) -> str: ...
    @staticmethod
    def from_json(json_str: str) -> StopeRules: ...

class StopeCandidate:
    @property
    def id(self) -> int: ...
    @property
    def level(self) -> int: ...
    @property
    def u_start_idx(self) -> int: ...
    @property
    def u_end_idx(self) -> int: ...
    @property
    def walls(self) -> NDArray[np.float64]: ...
    @property
    def true_widths(self) -> NDArray[np.float64]: ...
    @property
    def designed_tonnes(self) -> float: ...
    @property
    def skin_tonnes(self) -> float: ...
    @property
    def diluted_tonnes(self) -> float: ...
    @property
    def designed_metal(self) -> float: ...
    @property
    def skin_metal(self) -> float: ...
    @property
    def diluted_metal(self) -> float: ...
    @property
    def diluted_grade(self) -> float: ...
    @property
    def value(self) -> float: ...
    @property
    def lattice_bound_loss(self) -> float: ...
    @property
    def reject_reasons(self) -> tuple[str, ...]: ...
    @property
    def is_viable(self) -> bool: ...
    def to_json(self) -> str: ...
    @staticmethod
    def from_json(json_str: str) -> StopeCandidate: ...

class StopeCandidatePool:
    @property
    def candidates(self) -> tuple[StopeCandidate, ...]: ...
    @property
    def viable_candidates(self) -> tuple[StopeCandidate, ...]: ...
    def to_table(self, *, include_rejected: bool = False) -> Table: ...
    def rejection_summary(self) -> Table: ...
    def to_json(self) -> str: ...
    @staticmethod
    def from_json(json_str: str) -> StopeCandidatePool: ...
    def __len__(self) -> int: ...

def union_stope_pools(pools: Sequence[StopeCandidatePool]) -> StopeCandidatePool: ...

class SolveRecord:
    @property
    def variant_used(self) -> Literal["lowest_label", "highest_label"]: ...
    @property
    def solve_time_s(self) -> float: ...
    @property
    def warm_started(self) -> bool: ...
    @property
    def mergers(self) -> int: ...
    def to_json(self) -> str: ...
    @staticmethod
    def from_json(json_str: str) -> SolveRecord: ...

class PitResult:
    @property
    def revenue_factor(self) -> float: ...
    @property
    def mask(self) -> NDArray[np.bool_]: ...
    @property
    def total_tonnes(self) -> float: ...
    @property
    def ore_tonnes(self) -> float: ...
    @property
    def waste_tonnes(self) -> float: ...
    @property
    def strip_ratio(self) -> float: ...
    @property
    def total_value(self) -> float: ...
    @property
    def destination_idx(self) -> NDArray[np.int32]: ...
    @property
    def record(self) -> SolveRecord: ...
    def to_table(self) -> Table: ...
    def to_json(self) -> str: ...
    @staticmethod
    def from_json(json_str: str) -> PitResult: ...

class NestedShellsResult:
    @property
    def revenue_factors(self) -> NDArray[np.float64]: ...
    @property
    def shells(self) -> tuple[PitResult, ...]: ...
    @property
    def shell_of_block(self) -> NDArray[np.int32]: ...
    def to_table(self) -> Table: ...
    def to_json(self) -> str: ...
    @staticmethod
    def from_json(json_str: str) -> NestedShellsResult: ...

class RealisationPits:
    @property
    def probabilities(self) -> NDArray[np.float64]: ...
    @property
    def pits(self) -> tuple[PitResult, ...]: ...
    @property
    def mining_probability(self) -> NDArray[np.float64]: ...
    def probability_shells(self, q: Sequence[float] | NDArray[np.float64]) -> NDArray[np.bool_]: ...
    def to_table(self) -> Table: ...
    def to_json(self) -> str: ...
    @staticmethod
    def from_json(json_str: str) -> RealisationPits: ...

class PitRiskFrontier:
    @property
    def probabilities(self) -> NDArray[np.float64]: ...
    @property
    def target(self) -> float | None: ...
    @property
    def alpha(self) -> float: ...
    @property
    def solves(self) -> int: ...
    @property
    def pits(self) -> tuple[PitResult, ...]: ...
    @property
    def masks(self) -> NDArray[np.bool_]: ...
    @property
    def realisation_values(self) -> NDArray[np.float64]: ...
    @property
    def scenario_weights(self) -> NDArray[np.float64]: ...
    def __len__(self) -> int: ...
    def to_table(self) -> Table: ...
    def to_json(self) -> str: ...
    @staticmethod
    def from_json(json_str: str) -> PitRiskFrontier: ...

def pseudoflow_max_closure(
    graph: PrecedenceGraph,
    weights: NDArray[np.float64],
    *,
    rule: Literal["race", "highest_label", "lowest_label"] = "race",
) -> tuple[NDArray[np.bool_], float, SolveRecord]: ...
def solve_ultimate_pit(
    model: Any,
    graph: PrecedenceGraph,
    econ: EconomicModel,
    density: NDArray[np.float64] | str = "density",
    grades: Mapping[str, NDArray[np.float64]] | None = None,
    *,
    revenue_factor: float = 1.0,
    rule: Literal["race", "highest_label", "lowest_label"] = "race",
    probabilities: NDArray[np.float64] | Sequence[float] | None = None,
) -> PitResult: ...
def solve_nested_shells(
    model: Any,
    graph: PrecedenceGraph,
    econ: EconomicModel,
    density: NDArray[np.float64] | str = "density",
    grades: Mapping[str, NDArray[np.float64]] | None = None,
    *,
    revenue_factors: Sequence[float] | NDArray[np.float64] | None = None,
    warm_start: bool = True,
    rule: Literal["race", "highest_label", "lowest_label"] = "race",
    probabilities: NDArray[np.float64] | Sequence[float] | None = None,
) -> NestedShellsResult: ...
def solve_realisation_pits(
    model: Any,
    graph: PrecedenceGraph,
    econ: EconomicModel,
    density: NDArray[np.float64] | str = "density",
    grades: Mapping[str, NDArray[np.float64]] | None = None,
    *,
    revenue_factor: float = 1.0,
    rule: Literal["race", "highest_label", "lowest_label"] = "race",
    probabilities: NDArray[np.float64] | Sequence[float] | None = None,
) -> RealisationPits: ...
def shell_risk_profile(
    model: Any,
    econ: EconomicModel,
    sets: NestedShellsResult | NDArray[np.bool_],
    *,
    density: NDArray[np.float64] | str = "density",
    grades: Mapping[str, NDArray[np.float64]] | None = None,
    revenue_factor: float = 1.0,
    probabilities: NDArray[np.float64] | Sequence[float] | None = None,
    quantiles: Sequence[float] | NDArray[np.float64] = (0.1, 0.5, 0.9),
    target: float | None = None,
    alpha: float = 0.1,
) -> tuple[Table, Table]: ...
def pit_risk_frontier(
    model: Any,
    graph: PrecedenceGraph,
    econ: EconomicModel,
    density: NDArray[np.float64] | str = "density",
    grades: Mapping[str, NDArray[np.float64]] | None = None,
    *,
    target: float | None = None,
    alpha: float = 0.1,
    risk_aversions: Sequence[float] | NDArray[np.float64] | None = None,
    max_iterations: int = 20,
    warm_start: bool = True,
    revenue_factor: float = 1.0,
    rule: Literal["race", "highest_label", "lowest_label"] = "race",
    probabilities: NDArray[np.float64] | Sequence[float] | None = None,
) -> PitRiskFrontier: ...
def _evaluate_economics(
    grid_args: tuple[Any, ...],
    econ: EconomicModel,
    density: NDArray[np.float64],
    grades: Mapping[str, NDArray[np.float64]],
    revenue_factor: float | None = None,
    n_scenarios: int | None = None,
    probabilities: NDArray[np.float64] | None = None,
) -> BlockValuation: ...
def _evaluate_subblock_economics(
    grid_args: tuple[Any, ...],
    econ: EconomicModel,
    sub_args: tuple[NDArray[np.uint64], NDArray[np.float64], NDArray[np.float64]],
    density: NDArray[np.float64],
    grades: Mapping[str, NDArray[np.float64]],
    revenue_factor: float | None = None,
) -> BlockValuation: ...
def _build_slope_precedence(
    grid_args: tuple[Any, ...],
    slopes: SlopeSectorTable,
    domain: NDArray[np.int32],
    density: NDArray[np.float64] | None,
    seeds: NDArray[np.bool_] | None,
    max_bench_span: int,
    use_ramp_allowance: bool,
    reduce: bool,
    memory_budget_bytes: int | None,
) -> PrecedenceGraph: ...
def _generate_stope_candidates(
    framework: StopeFramework,
    rules: StopeRules,
    econ: EconomicModel,
    density: NDArray[np.float64],
    grades: Mapping[str, NDArray[np.float64]],
    domain: NDArray[np.int32] | None = None,
    exclusion: NDArray[np.float64] | None = None,
) -> StopeCandidatePool: ...
def generate_stope_candidates(
    framework: StopeFramework,
    rules: StopeRules,
    econ: EconomicModel,
    model_or_density: Any,
    grades: Mapping[str, NDArray[np.float64]] | None = None,
    *,
    domain: NDArray[np.int32] | NDArray[np.uint32] | str | None = None,
    exclusion: NDArray[np.float64] | NDArray[np.bool_] | str | None = None,
) -> StopeCandidatePool: ...
def _pseudoflow_max_closure(
    graph: PrecedenceGraph,
    weights: NDArray[np.float64],
    *,
    rule: Literal["race", "highest_label", "lowest_label"] = "race",
) -> tuple[NDArray[np.bool_], float, SolveRecord]: ...
def _solve_ultimate_pit(
    grid_args: tuple[Any, ...],
    graph: PrecedenceGraph,
    econ: EconomicModel,
    density: NDArray[np.float64],
    grades: Mapping[str, NDArray[np.float64]],
    revenue_factor: float = 1.0,
    rule: Literal["race", "highest_label", "lowest_label"] = "race",
    n_scenarios: int | None = None,
    probabilities: NDArray[np.float64] | None = None,
) -> PitResult: ...
def _solve_nested_shells(
    grid_args: tuple[Any, ...],
    graph: PrecedenceGraph,
    econ: EconomicModel,
    density: NDArray[np.float64],
    grades: Mapping[str, NDArray[np.float64]],
    revenue_factors: NDArray[np.float64] | None = None,
    warm_start: bool = True,
    rule: Literal["race", "highest_label", "lowest_label"] = "race",
    n_scenarios: int | None = None,
    probabilities: NDArray[np.float64] | None = None,
) -> NestedShellsResult: ...
def _solve_realisation_pits(
    grid_args: tuple[Any, ...],
    graph: PrecedenceGraph,
    econ: EconomicModel,
    density: NDArray[np.float64],
    grades: Mapping[str, NDArray[np.float64]],
    n_scenarios: int,
    revenue_factor: float = 1.0,
    rule: Literal["race", "highest_label", "lowest_label"] = "race",
    probabilities: NDArray[np.float64] | None = None,
) -> RealisationPits: ...
def _shell_risk_profile(
    grid_args: tuple[Any, ...],
    econ: EconomicModel,
    density: NDArray[np.float64],
    grades: Mapping[str, NDArray[np.float64]],
    sets: NDArray[np.bool_],
    n_scenarios: int,
    quantiles: NDArray[np.float64],
    revenue_factor: float = 1.0,
    probabilities: NDArray[np.float64] | None = None,
    target: float | None = None,
    alpha: float = 0.1,
) -> tuple[Table, Table]: ...
def _pit_risk_frontier(
    grid_args: tuple[Any, ...],
    graph: PrecedenceGraph,
    econ: EconomicModel,
    density: NDArray[np.float64],
    grades: Mapping[str, NDArray[np.float64]],
    n_scenarios: int,
    target: float | None = None,
    alpha: float = 0.1,
    risk_aversions: Sequence[float] | None = None,
    max_iterations: int = 20,
    warm_start: bool = True,
    revenue_factor: float = 1.0,
    rule: Literal["race", "highest_label", "lowest_label"] = "race",
    probabilities: NDArray[np.float64] | None = None,
) -> PitRiskFrontier: ...

class PushbackRules:
    def __init__(
        self,
        *,
        num_phases: int,
        min_mining_width_m: float,
        min_pushback_width_m: float,
        tonnage_bounds_ratio: tuple[float, float] = (0.5, 2.0),
        split_components: bool = False,
        width_method: Literal["morphology", "mip"] = "morphology",
        mip: MipSettings | None = None,
    ) -> None: ...
    @property
    def num_phases(self) -> int: ...
    @property
    def min_mining_width_m(self) -> float: ...
    @property
    def min_pushback_width_m(self) -> float: ...
    @property
    def tonnage_bounds_ratio(self) -> tuple[float, float]: ...
    @property
    def split_components(self) -> bool: ...
    @property
    def width_method(self) -> Literal["morphology", "mip"]: ...
    @property
    def mip(self) -> MipSettings: ...
    def to_json(self) -> str: ...
    @staticmethod
    def from_json(json_str: str) -> PushbackRules: ...

class PushbackResult:
    @property
    def num_phases(self) -> int: ...
    @property
    def phase_of_block(self) -> NDArray[np.int32]: ...
    @property
    def thresholds(self) -> NDArray[np.float64]: ...
    @property
    def clustering(self) -> Literal["dp", "shell_matching"]: ...
    @property
    def cluster_objective(self) -> float: ...
    @property
    def width_loss_tonnes(self) -> float: ...
    @property
    def width_loss_value(self) -> float: ...
    @property
    def dropped_empty_phases(self) -> int: ...
    @property
    def component_tonnes_per_phase(self) -> tuple[NDArray[np.float64], ...]: ...
    @property
    def phase_parent(self) -> NDArray[np.int32]: ...
    @property
    def by_phase(self) -> Table: ...
    @property
    def by_bench(self) -> Table: ...
    @property
    def by_panel(self) -> Table: ...
    def phase_mask(self, phase: int, *, cumulative: bool = False) -> NDArray[np.bool_]: ...
    def to_json(self) -> str: ...
    @staticmethod
    def from_json(json_str: str) -> PushbackResult: ...

def select_pushbacks(
    model: Any,
    graph: PrecedenceGraph,
    econ: EconomicModel,
    rules: PushbackRules,
    *,
    density: NDArray[np.float64] | str = "density",
    grades: Mapping[str, NDArray[np.float64]] | None = None,
    shells: NestedShellsResult | None = None,
    extraction_time: NDArray[np.float64] | str | None = None,
    periods: int | None = None,
    revenue_factor: float = 1.0,
) -> PushbackResult: ...
def evaluate_pit_reserves(
    model: Any,
    econ: EconomicModel,
    phase_of_block: NDArray[np.int32] | str,
    *,
    density: NDArray[np.float64] | str = "density",
    grades: Mapping[str, NDArray[np.float64]] | None = None,
    revenue_factor: float = 1.0,
) -> tuple[Table, Table, Table]: ...
def _select_pushbacks(
    grid_args: tuple[Any, ...],
    graph: PrecedenceGraph,
    econ: EconomicModel,
    rules: PushbackRules,
    density: NDArray[np.float64],
    grades: Mapping[str, NDArray[np.float64]],
    shells: NestedShellsResult | None = None,
    extraction_time: NDArray[np.float64] | None = None,
    periods: int | None = None,
    revenue_factor: float = 1.0,
) -> PushbackResult: ...
def _evaluate_pit_reserves(
    grid_args: tuple[Any, ...],
    econ: EconomicModel,
    density: NDArray[np.float64],
    grades: Mapping[str, NDArray[np.float64]],
    phase_of_block: NDArray[np.int32],
    revenue_factor: float = 1.0,
) -> tuple[Table, Table, Table]: ...

class PillarRules:
    def __init__(
        self,
        *,
        mode: Literal["pillar", "fill"] = "pillar",
        rib_pillar_m: float,
        sill_pillar_m: float,
        substope_pillar_m: float = 0.0,
    ) -> None: ...
    @property
    def mode(self) -> Literal["pillar", "fill"]: ...
    @property
    def rib_pillar_m(self) -> float: ...
    @property
    def sill_pillar_m(self) -> float: ...
    @property
    def substope_pillar_m(self) -> float: ...
    def to_json(self) -> str: ...
    @staticmethod
    def from_json(json_str: str) -> PillarRules: ...

class MipSettings:
    def __init__(
        self,
        *,
        rel_gap: float = 1e-4,
        abs_gap: float = 1e-6,
        time_limit_s: float = 600.0,
        node_limit: int | None = None,
        threads: int = 0,
        seed: int = 0,
    ) -> None: ...
    @property
    def rel_gap(self) -> float: ...
    @property
    def abs_gap(self) -> float: ...
    @property
    def time_limit_s(self) -> float: ...
    @property
    def node_limit(self) -> int | None: ...
    @property
    def threads(self) -> int: ...
    @property
    def seed(self) -> int: ...
    def to_json(self) -> str: ...
    @staticmethod
    def from_json(json_str: str) -> MipSettings: ...

class MipReport:
    @property
    def status(self) -> Literal["optimal", "time_limit", "node_limit", "infeasible", "unbounded"]: ...
    @property
    def incumbent(self) -> float | None: ...
    @property
    def bound(self) -> float: ...
    @property
    def gap_abs(self) -> float: ...
    @property
    def gap_rel(self) -> float: ...
    @property
    def nodes_explored(self) -> int: ...
    @property
    def nodes_failed(self) -> int: ...
    @property
    def lp_iterations(self) -> int: ...
    @property
    def solve_time_s(self) -> float: ...
    def to_json(self) -> str: ...
    @staticmethod
    def from_json(json_str: str) -> MipReport: ...

class LpResult:
    @property
    def status(self) -> Literal["optimal", "infeasible", "unbounded", "iteration_limit"]: ...
    @property
    def objective(self) -> float: ...
    @property
    def x(self) -> NDArray[np.float64]: ...
    @property
    def row_activity(self) -> NDArray[np.float64]: ...
    @property
    def row_duals(self) -> NDArray[np.float64]: ...
    @property
    def reduced_costs(self) -> NDArray[np.float64]: ...
    @property
    def iterations(self) -> int: ...
    def to_json(self) -> str: ...
    @staticmethod
    def from_json(json_str: str) -> LpResult: ...

class ConflictGraph:
    @property
    def pillars(self) -> PillarRules: ...
    @property
    def candidate_ids(self) -> NDArray[np.uint32]: ...
    @property
    def edges(self) -> NDArray[np.uint32]: ...
    @property
    def touching(self) -> NDArray[np.uint32]: ...
    @property
    def cliques(self) -> tuple[NDArray[np.uint32], ...]: ...
    @property
    def n_components(self) -> int: ...
    def to_json(self) -> str: ...
    @staticmethod
    def from_json(json_str: str) -> ConflictGraph: ...

class StopeSelectionResult:
    @property
    def selected_ids(self) -> NDArray[np.uint32]: ...
    @property
    def opened_levels(self) -> NDArray[np.int32]: ...
    @property
    def report(self) -> MipReport: ...
    @property
    def component_reports(self) -> tuple[MipReport, ...]: ...
    @property
    def components(self) -> tuple[NDArray[np.uint32], ...]: ...
    @property
    def by_stope(self) -> Table: ...
    @property
    def by_level(self) -> Table: ...
    @property
    def by_domain(self) -> Table: ...
    @property
    def rejections(self) -> Table: ...
    @property
    def shared_faces(self) -> NDArray[np.uint32]: ...
    @property
    def vertical_arcs(self) -> NDArray[np.uint32]: ...
    @property
    def expected_value(self) -> float: ...
    @property
    def cvar(self) -> float | None: ...
    @property
    def alpha(self) -> float | None: ...
    @property
    def scenario_values(self) -> NDArray[np.float64]: ...
    @property
    def recourse(self) -> Literal["always_mill", "cutoff_waste", "best_destination"]: ...
    @property
    def scenario_milled_tonnes(self) -> NDArray[np.float64]: ...
    @property
    def scenario_waste_tonnes(self) -> NDArray[np.float64]: ...
    @property
    def scenario_milled_metal(self) -> NDArray[np.float64]: ...
    @property
    def precomputed_fractions(self) -> bool: ...
    @property
    def findings(self) -> list[tuple[str, str]]: ...
    @property
    def rules(self) -> StopeRules: ...
    @property
    def selected(self) -> tuple[StopeCandidate, ...]: ...
    def to_solids(self, *, part: Literal["core", "diluted"] = "diluted") -> tuple[Mesh, ...]: ...
    def to_json(self) -> str: ...
    @staticmethod
    def from_json(json_str: str) -> StopeSelectionResult: ...

class RealisationStopes:
    @property
    def results(self) -> tuple[StopeSelectionResult, ...]: ...
    @property
    def inclusion_probability(self) -> NDArray[np.float64]: ...
    @property
    def quantiles(self) -> NDArray[np.float64]: ...
    @property
    def summary(self) -> Table: ...
    @property
    def by_realisation(self) -> Table: ...
    @property
    def level_summary(self) -> Table: ...
    @property
    def level_by_realisation(self) -> Table: ...
    def to_json(self) -> str: ...
    @staticmethod
    def from_json(json_str: str) -> RealisationStopes: ...

class StopeDesignPool:
    @property
    def frameworks(self) -> tuple[StopeFramework, ...]: ...
    @property
    def rules(self) -> tuple[StopeRules, ...]: ...
    @property
    def pools(self) -> tuple[StopeCandidatePool, ...]: ...
    @property
    def offsets(self) -> NDArray[np.uint32]: ...
    @property
    def level_designs(self) -> list[dict[int, int]]: ...
    @property
    def design_ids(self) -> NDArray[np.uint32]: ...
    @property
    def design_costs(self) -> NDArray[np.float64]: ...
    @property
    def design_parents(self) -> dict[int, int]: ...
    @property
    def design_conflicts(self) -> tuple[NDArray[np.uint32], ...]: ...
    @property
    def candidate_designs(self) -> NDArray[np.uint32]: ...
    @property
    def conflicts(self) -> ConflictGraph: ...
    def to_json(self) -> str: ...
    @staticmethod
    def from_json(json_str: str) -> StopeDesignPool: ...

class StopeDesignSelection:
    @property
    def selected_ids(self) -> NDArray[np.uint32]: ...
    @property
    def selected_designs(self) -> NDArray[np.uint32]: ...
    @property
    def report(self) -> MipReport: ...
    @property
    def component_reports(self) -> tuple[MipReport, ...]: ...
    @property
    def components(self) -> tuple[NDArray[np.uint32], ...]: ...
    @property
    def parts(self) -> tuple[StopeSelectionResult, ...]: ...
    @property
    def by_design(self) -> Table: ...
    @property
    def shared_faces(self) -> NDArray[np.uint32]: ...
    @property
    def expected_value(self) -> float: ...
    @property
    def cvar(self) -> float | None: ...
    @property
    def alpha(self) -> float | None: ...
    @property
    def scenario_values(self) -> NDArray[np.float64]: ...
    @property
    def findings(self) -> list[tuple[str, str]]: ...
    def to_json(self) -> str: ...
    @staticmethod
    def from_json(json_str: str) -> StopeDesignSelection: ...

def build_pillar_conflicts(
    framework: StopeFramework, rules: StopeRules, pool: StopeCandidatePool, pillars: PillarRules
) -> ConflictGraph: ...
def merge_stope_pools(
    parts: Sequence[tuple[StopeFramework, StopeRules, StopeCandidatePool, Mapping[int, int]]],
    pillars: PillarRules,
    *,
    design_costs: Mapping[int, float],
    design_parents: Mapping[int, int] | None = None,
    design_conflicts: Iterable[Iterable[int]] = (),
) -> StopeDesignPool: ...
def select_stope_designs(
    design_pool: StopeDesignPool,
    econ: EconomicModel,
    model_or_density: Any,
    grades: Mapping[str, NDArray[np.float64]] | None = None,
    *,
    domain: NDArray[np.int32] | str | None = None,
    mip: MipSettings | None = None,
    cure_lag_days: float = 0.0,
) -> StopeDesignSelection: ...
def select_stope_designs_cvar(
    design_pool: StopeDesignPool,
    econ: EconomicModel,
    model_or_density: Any,
    grade_realisations: Mapping[str, NDArray[np.float64]],
    *,
    lambda_ev: float = 0.5,
    alpha: float = 0.10,
    probability_target: float = 0.0,
    domain: NDArray[np.int32] | str | None = None,
    mip: MipSettings | None = None,
    method: Literal["coupled", "benders"] = "coupled",
    recourse: Literal["always_mill", "cutoff_waste", "best_destination"] = "always_mill",
    cure_lag_days: float = 0.0,
) -> StopeDesignSelection: ...
def select_stopes(
    framework: StopeFramework,
    rules: StopeRules,
    pool: StopeCandidatePool,
    conflicts: ConflictGraph,
    econ: EconomicModel,
    model_or_density: Any,
    grades: Mapping[str, NDArray[np.float64]] | None = None,
    *,
    domain: NDArray[np.int32] | str | None = None,
    level_opening_costs: Mapping[int, float] | None = None,
    mip: MipSettings | None = None,
    fractions: Mapping[int, tuple[NDArray[np.float64], NDArray[np.float64]]] | None = None,
    cure_lag_days: float = 0.0,
) -> StopeSelectionResult: ...
def select_stopes_cvar(
    framework: StopeFramework,
    rules: StopeRules,
    pool: StopeCandidatePool,
    conflicts: ConflictGraph,
    econ: EconomicModel,
    model_or_density: Any,
    grade_realisations: Mapping[str, NDArray[np.float64]],
    *,
    lambda_ev: float = 0.5,
    alpha: float = 0.10,
    probability_target: float = 0.0,
    domain: NDArray[np.int32] | str | None = None,
    level_opening_costs: Mapping[int, float] | None = None,
    mip: MipSettings | None = None,
    fractions: Mapping[int, tuple[NDArray[np.float64], NDArray[np.float64]]] | None = None,
    cure_lag_days: float = 0.0,
    method: Literal["coupled", "benders"] = "coupled",
    recourse: Literal["always_mill", "cutoff_waste", "best_destination"] = "always_mill",
) -> StopeSelectionResult: ...
def stope_cvar_frontier(
    framework: StopeFramework,
    rules: StopeRules,
    pool: StopeCandidatePool,
    conflicts: ConflictGraph,
    econ: EconomicModel,
    model_or_density: Any,
    grade_realisations: Mapping[str, NDArray[np.float64]],
    *,
    alpha: float = 0.10,
    probability_target: float = 0.0,
    max_points: int = 25,
    domain: NDArray[np.int32] | str | None = None,
    level_opening_costs: Mapping[int, float] | None = None,
    mip: MipSettings | None = None,
    fractions: Mapping[int, tuple[NDArray[np.float64], NDArray[np.float64]]] | None = None,
    cure_lag_days: float = 0.0,
    method: Literal["coupled", "benders"] = "coupled",
    recourse: Literal["always_mill", "cutoff_waste", "best_destination"] = "always_mill",
) -> tuple[StopeSelectionResult, ...]: ...
def solve_realisation_stopes(
    framework: StopeFramework,
    rules: StopeRules,
    pillars: PillarRules,
    econ: EconomicModel,
    model_or_density: Any,
    grade_realisations: Mapping[str, NDArray[np.float64]],
    *,
    domain: NDArray[np.int32] | str | None = None,
    exclusion: NDArray[np.float64] | NDArray[np.bool_] | str | None = None,
    level_opening_costs: Mapping[int, float] | None = None,
    mip: MipSettings | None = None,
    cure_lag_days: float = 0.0,
    quantiles: Sequence[float] | NDArray[np.float64] = (0.1, 0.5, 0.9),
) -> RealisationStopes: ...
def stope_risk_profile(
    layouts: StopeSelectionResult | Sequence[StopeSelectionResult] | RealisationStopes,
    econ: EconomicModel,
    model_or_density: Any,
    grade_realisations: Mapping[str, NDArray[np.float64]],
    *,
    recourse: Literal["always_mill", "cutoff_waste", "best_destination"] = "always_mill",
    quantiles: Sequence[float] | NDArray[np.float64] = (0.1, 0.5, 0.9),
) -> StopeRiskProfile: ...
def stope_block_fractions(
    framework: StopeFramework, rules: StopeRules, candidate: StopeCandidate
) -> tuple[NDArray[np.uint64], NDArray[np.float64], NDArray[np.float64]]: ...
def solve_lp(
    c: NDArray[np.float64],
    a: NDArray[np.float64],
    row_lower: NDArray[np.float64],
    row_upper: NDArray[np.float64],
    col_lower: NDArray[np.float64],
    col_upper: NDArray[np.float64],
    *,
    sense: Literal["minimize", "maximize"] = "minimize",
) -> LpResult: ...
def solve_mip(
    c: NDArray[np.float64],
    a: NDArray[np.float64],
    row_lower: NDArray[np.float64],
    row_upper: NDArray[np.float64],
    col_lower: NDArray[np.float64],
    col_upper: NDArray[np.float64],
    integer: NDArray[np.bool_],
    *,
    sense: Literal["minimize", "maximize"] = "minimize",
    mip: MipSettings | None = None,
) -> tuple[MipReport, NDArray[np.float64] | None]: ...
def _build_pillar_conflicts(
    framework: StopeFramework, rules: StopeRules, pool: StopeCandidatePool, pillars: PillarRules
) -> ConflictGraph: ...
def _merge_stope_pools(
    parts: Sequence[tuple[StopeFramework, StopeRules, StopeCandidatePool, Mapping[int, int]]],
    pillars: PillarRules,
    design_ids: Sequence[int],
    design_costs: Sequence[float],
    design_parents: Sequence[tuple[int, int]],
    design_conflicts: Sequence[Sequence[int]],
) -> StopeDesignPool: ...
def _select_stope_designs(
    design_pool: StopeDesignPool,
    econ: EconomicModel,
    density: NDArray[np.float64],
    grade: NDArray[np.float64],
    domain: NDArray[np.int32] | None,
    mip: MipSettings | None,
    cure_lag_days: float,
) -> StopeDesignSelection: ...
def _select_stope_designs_cvar(
    design_pool: StopeDesignPool,
    econ: EconomicModel,
    density: NDArray[np.float64],
    realisations: NDArray[np.float64],
    domain: NDArray[np.int32] | None,
    mip: MipSettings | None,
    cure_lag_days: float,
    lambda_ev: float,
    alpha: float,
    probability_target: float,
    test_domains: bool = False,
    method: Literal["coupled", "benders"] = "coupled",
    recourse: Literal["always_mill", "cutoff_waste", "best_destination"] = "always_mill",
) -> StopeDesignSelection: ...
def _select_stopes(
    framework: StopeFramework,
    rules: StopeRules,
    pool: StopeCandidatePool,
    conflicts: ConflictGraph,
    econ: EconomicModel,
    density: NDArray[np.float64],
    grade: NDArray[np.float64],
    domain: NDArray[np.int32] | None,
    level_opening_costs: Mapping[int, float],
    mip: MipSettings | None,
    fractions: Mapping[int, tuple[NDArray[np.float64], NDArray[np.float64]]] | None,
    cure_lag_days: float,
    subblocks: tuple[tuple[Any, ...], tuple[NDArray[np.uint64], NDArray[np.float64], NDArray[np.float64]]]
    | None = None,
) -> StopeSelectionResult: ...
def _select_stopes_cvar(
    framework: StopeFramework,
    rules: StopeRules,
    pool: StopeCandidatePool,
    conflicts: ConflictGraph,
    econ: EconomicModel,
    density: NDArray[np.float64],
    realisations: NDArray[np.float64],
    domain: NDArray[np.int32] | None,
    level_opening_costs: Mapping[int, float],
    mip: MipSettings | None,
    fractions: Mapping[int, tuple[NDArray[np.float64], NDArray[np.float64]]] | None,
    cure_lag_days: float,
    lambda_ev: float,
    alpha: float,
    probability_target: float,
    test_domains: bool = False,
    method: Literal["coupled", "benders"] = "coupled",
    recourse: Literal["always_mill", "cutoff_waste", "best_destination"] = "always_mill",
) -> StopeSelectionResult: ...
def _solve_realisation_stopes(
    framework: StopeFramework,
    rules: StopeRules,
    pillars: PillarRules,
    econ: EconomicModel,
    density: NDArray[np.float64],
    realisations: NDArray[np.float64],
    domain: NDArray[np.int32] | None,
    exclusion: NDArray[np.float64] | None,
    level_opening_costs: Mapping[int, float],
    mip: MipSettings | None,
    cure_lag_days: float,
    quantiles: NDArray[np.float64],
    test_domains: bool,
) -> RealisationStopes: ...
def _stope_risk_profile(
    layouts: Sequence[StopeSelectionResult],
    econ: EconomicModel,
    density: NDArray[np.float64],
    realisations: NDArray[np.float64],
    recourse: Literal["always_mill", "cutoff_waste", "best_destination"],
    quantiles: NDArray[np.float64],
) -> tuple[Table, Table, Table, Table, Table, Table]: ...
def _stope_cvar_frontier(
    framework: StopeFramework,
    rules: StopeRules,
    pool: StopeCandidatePool,
    conflicts: ConflictGraph,
    econ: EconomicModel,
    density: NDArray[np.float64],
    realisations: NDArray[np.float64],
    domain: NDArray[np.int32] | None,
    level_opening_costs: Mapping[int, float],
    mip: MipSettings | None,
    fractions: Mapping[int, tuple[NDArray[np.float64], NDArray[np.float64]]] | None,
    cure_lag_days: float,
    alpha: float,
    probability_target: float,
    max_points: int,
    test_domains: bool = False,
    method: Literal["coupled", "benders"] = "coupled",
    recourse: Literal["always_mill", "cutoff_waste", "best_destination"] = "always_mill",
) -> tuple[StopeSelectionResult, ...]: ...

class DubinsPath3D:
    @property
    def word(self) -> Literal["LSL", "LSR", "RSL", "RSR", "RLR", "LRL"]: ...
    @property
    def altitude_case(self) -> Literal["low", "medium", "high", "fallback_loop"]: ...
    @property
    def planar_length_m(self) -> float: ...
    @property
    def shortest_planar_length_m(self) -> float: ...
    @property
    def total_3d_length_m(self) -> float: ...
    @property
    def turn_radius_m(self) -> float: ...
    @property
    def loop_count(self) -> int: ...
    @property
    def loop_radius_m(self) -> float | None: ...
    @property
    def turning_angle_rad(self) -> float: ...
    @property
    def max_centreline_gradient(self) -> float: ...
    @property
    def max_inside_gradient(self) -> float: ...
    @property
    def min_radius_m(self) -> float: ...
    @property
    def max_gradient(self) -> float: ...
    @property
    def tunnel_width_m(self) -> float: ...
    @property
    def start_pose(self) -> tuple[float, float, float, float]: ...
    @property
    def end_pose(self) -> tuple[float, float, float, float]: ...
    @property
    def segments(self) -> tuple[tuple[Literal["L", "S", "R"], float, float, float], ...]: ...
    @property
    def points(self) -> NDArray[np.float64]: ...
    @property
    def sample_step_m(self) -> float: ...
    def to_json(self) -> str: ...
    @staticmethod
    def from_json(json_str: str) -> DubinsPath3D: ...

def dubins_path_3d(
    start_pose: tuple[float, float, float, float],
    end_pose: tuple[float, float, float, float],
    *,
    min_radius_m: float = 25.0,
    max_gradient: float = 1.0 / 7.0,
    tunnel_width_m: float = 0.0,
    sample_step_m: float = 3.0,
    loop_turn: Literal["L", "R"] | None = None,
    loops_at: Literal["start", "end"] = "start",
) -> DubinsPath3D: ...
def dubins_path_2d(
    start_pose: tuple[float, float, float],
    end_pose: tuple[float, float, float],
    *,
    min_radius_m: float = 25.0,
    sample_step_m: float = 3.0,
) -> DubinsPath3D: ...

class DevelopmentRules:
    def __init__(
        self,
        *,
        portal_pose: tuple[float, float, float, float],
        min_radius_m: float = 25.0,
        max_gradient: float = 1.0 / 7.0,
        stope_standoff_m: float,
        footwall_drive_offset_m: float,
        decline_profile_m: tuple[float, float] = (5.5, 5.5),
        access_profile_m: tuple[float, float] = (5.0, 5.0),
        drive_profile_m: tuple[float, float] = (4.5, 4.5),
        decline_cost_per_m: float = 6500.0,
        access_cost_per_m: float = 5500.0,
        drive_cost_per_m: float = 4800.0,
        sample_step_m: float = 3.0,
    ) -> None: ...
    @property
    def portal_pose(self) -> tuple[float, float, float, float]: ...
    @property
    def min_radius_m(self) -> float: ...
    @property
    def max_gradient(self) -> float: ...
    @property
    def stope_standoff_m(self) -> float: ...
    @property
    def footwall_drive_offset_m(self) -> float: ...
    @property
    def decline_profile_m(self) -> tuple[float, float]: ...
    @property
    def access_profile_m(self) -> tuple[float, float]: ...
    @property
    def drive_profile_m(self) -> tuple[float, float]: ...
    @property
    def decline_cost_per_m(self) -> float: ...
    @property
    def access_cost_per_m(self) -> float: ...
    @property
    def drive_cost_per_m(self) -> float: ...
    @property
    def sample_step_m(self) -> float: ...
    def to_json(self) -> str: ...
    @staticmethod
    def from_json(json_str: str) -> DevelopmentRules: ...

class DevelopmentLayout:
    @property
    def segments(self) -> Table: ...
    @property
    def by_level(self) -> Table: ...
    @property
    def level_opening_costs(self) -> dict[int, float]: ...
    @property
    def stope_ids(self) -> NDArray[np.uint32]: ...
    @property
    def precedence_arcs(self) -> NDArray[np.uint32]: ...
    @property
    def dev_precedence_arcs(self) -> NDArray[np.uint32]: ...
    @property
    def dev_to_stope_arcs(self) -> NDArray[np.uint32]: ...
    @property
    def n_segments(self) -> int: ...
    @property
    def min_stope_clearance_m(self) -> float: ...
    @property
    def decline_xy(self) -> tuple[float, float]: ...
    @property
    def strike_azimuth_deg(self) -> float: ...
    @property
    def footwall_azimuth_deg(self) -> float: ...
    @property
    def rules(self) -> DevelopmentRules: ...
    def segment_geometry(
        self, i: int
    ) -> tuple[
        tuple[float, float, float, float], tuple[tuple[Literal["L", "S", "R"], float, float, float], ...]
    ]: ...
    def to_polylines(self) -> Polylines: ...
    def to_tunnel_mesh(self) -> Mesh: ...
    def to_json(self) -> str: ...
    @staticmethod
    def from_json(json_str: str) -> DevelopmentLayout: ...

def design_underground_development(
    framework: StopeFramework,
    selection: StopeSelectionResult,
    dev_rules: DevelopmentRules,
) -> DevelopmentLayout: ...
def optimize_stopes_with_development(
    framework: StopeFramework,
    stope_rules: StopeRules,
    pool: StopeCandidatePool,
    conflicts: ConflictGraph,
    dev_rules: DevelopmentRules,
    econ: EconomicModel,
    model_or_density: Any,
    grades: Mapping[str, NDArray[np.float64]] | None = None,
    *,
    domain: NDArray[np.int32] | str | None = None,
    max_iterations: int = 5,
    mip: MipSettings | None = None,
    fractions: Mapping[int, tuple[NDArray[np.float64], NDArray[np.float64]]] | None = None,
    cure_lag_days: float = 0.0,
) -> DevelopmentFeedback: ...
def _design_underground_development(
    framework: StopeFramework, selection: StopeSelectionResult, rules: DevelopmentRules
) -> DevelopmentLayout: ...

# Shaft and orepass location and the NPV access junction (L13)

def locate_shaft_and_orepass(
    access_xy: Any,
    access_rl: Any,
    tonnes: Any,
    *,
    standoff_line: tuple[tuple[float, float], tuple[float, float]],
    surface_rl: float,
    shaft_cost_per_m: float,
    orepass_cost_per_m: float,
    drive_cost_per_m: float,
    drive_haul_cost_per_tkm: float,
    decline_up_cost_per_tkm: float,
    decline_down_cost_per_tkm: float,
    decline: Any = None,
    decline_gradient: float | Sequence[float] = 1.0 / 7.0,
    shaft_sump_m: float = 0.0,
    orepass_fixed_cost: float = 0.0,
) -> ShaftLocation: ...
def npv_access_junction(
    portal: Sequence[float],
    drawpoint_1: Sequence[float],
    drawpoint_2: Sequence[float],
    *,
    value_1: float,
    value_2: float,
    cost_per_m: float,
    advance_m_per_year: float,
    discount_rate: float,
) -> AccessJunction: ...
def _locate_shaft_and_orepass(
    xy: NDArray[np.float64],
    rl: NDArray[np.float64],
    tonnes: NDArray[np.float64],
    decline: NDArray[np.uint32],
    decline_gradient: NDArray[np.float64],
    standoff_line: tuple[tuple[float, float], tuple[float, float]],
    rates: Sequence[float],
) -> tuple[dict[str, NDArray[Any]], int, dict[str, NDArray[Any]]]: ...
def _npv_access_junction(
    portal: tuple[float, float, float],
    drawpoint_1: tuple[float, float, float],
    drawpoint_2: tuple[float, float, float],
    values: tuple[float, float],
    cost_per_m: float,
    advance_m_per_year: float,
    discount_rate: float,
) -> tuple[str, NDArray[np.float64], tuple[float, float, float], float, int]: ...

# Parametric pit and dump design (M7)

Rings: TypeAlias = tuple[NDArray[np.float64], ...]

def offset_polygon(
    coords: NDArray[np.float64],
    distance: float | NDArray[np.float64],
    *,
    join: Literal["mitre", "round", "square"] = "mitre",
    arc_step_deg: float = 5.0,
) -> Rings: ...
def offset_polyline(coords: NDArray[np.float64], distance: float) -> NDArray[np.float64]: ...
def polygon_boolean(
    a: Sequence[NDArray[np.float64]],
    b: Sequence[NDArray[np.float64]],
    op: Literal["union", "intersection", "difference", "xor"],
    *,
    fill: Literal["nonzero", "positive"] = "nonzero",
) -> Rings: ...
def simplify_polyline(
    coords: NDArray[np.float64], tolerance: float, *, closed: bool = False
) -> NDArray[np.float64]: ...
def clean_string(
    coords: NDArray[np.float64],
    *,
    closed: bool = False,
    merge_m: float | None = None,
    min_segment_m: float = 1.0,
    min_angle_deg: float = 15.0,
    tolerance_m: float = 0.1,
    smooth: Literal["bspline", "chaikin"] | None = None,
    smooth_steps: int = 4,
) -> NDArray[np.float64]: ...
def clip_polyline(
    coords: NDArray[np.float64], ring: NDArray[np.float64], *, keep_inside: bool = True
) -> Rings: ...
def snap_bench(z: float, z0: float, bench_height_m: float) -> int: ...
def ramp_volume_straight(w_eff_m: float, depth_m: float, gradient: float) -> float: ...
def ramp_volume_constant_radius(
    w_eff_m: float, depth_m: float, gradient: float, radius_m: float
) -> float: ...
def ramp_volume_pappus(
    chainage_m: Any,
    wall_height_m: Any,
    curvature: Any,
    *,
    w_eff_m: Any,
    wall_angle_deg: Any = 90.0,
    switchback: Any = None,
    bench: Any = None,
    bench_slice_m3: Any = None,
) -> RampVolume: ...
def _ramp_volume_pappus(
    chainage: NDArray[np.float64],
    wall_height: NDArray[np.float64],
    curvature: NDArray[np.float64],
    w_eff: NDArray[np.float64],
    wall_angle_deg: NDArray[np.float64],
    switchback: NDArray[np.bool_],
    bench: NDArray[np.uint32] | None = None,
    bench_slice_m3: NDArray[np.float64] | None = None,
) -> tuple[float, float, float, NDArray[np.bool_], NDArray[np.uint32]]: ...

class RampRule:
    def __init__(
        self,
        *,
        exit_point: tuple[float, float, float],
        exit_azimuth_deg: float,
        width_m: float,
        max_gradient: float = 0.10,
        clockwise: bool = True,
        single_lane_width_m: float | None = None,
        single_lane_benches: int = 0,
        min_turn_radius_m: float = 25.0,
        switchback_radius_m: float = 25.0,
        switchback_graded: bool = False,
        switchback_azimuths_deg: Sequence[float] = (),
    ) -> None: ...
    @property
    def exit_point(self) -> tuple[float, float, float]: ...
    @property
    def exit_azimuth_deg(self) -> float: ...
    @property
    def width_m(self) -> float: ...
    @property
    def max_gradient(self) -> float: ...
    @property
    def clockwise(self) -> bool: ...
    @property
    def single_lane_width_m(self) -> float | None: ...
    @property
    def single_lane_benches(self) -> int: ...
    @property
    def min_turn_radius_m(self) -> float: ...
    @property
    def switchback_radius_m(self) -> float: ...
    @property
    def switchback_graded(self) -> bool: ...
    @property
    def switchback_azimuths_deg(self) -> list[float]: ...
    def to_json(self) -> str: ...
    @staticmethod
    def from_json(json_str: str) -> RampRule: ...

class BenchString:
    @property
    def bench(self) -> int: ...
    @property
    def elevation_m(self) -> float: ...
    @property
    def kind(self) -> Literal["toe", "crest"]: ...
    @property
    def ring(self) -> int: ...
    @property
    def coords(self) -> NDArray[np.float64]: ...
    @property
    def domain(self) -> NDArray[np.int32]: ...
    @property
    def azimuth_deg(self) -> NDArray[np.float64]: ...
    @property
    def offset_m(self) -> NDArray[np.float64]: ...
    @property
    def pinned(self) -> NDArray[np.bool_]: ...

class DesignRecipe:
    @property
    def steps(self) -> list[str]: ...
    @property
    def ramp_anchor_rad(self) -> float | None: ...
    @property
    def ramp_anchors_rad(self) -> list[float]: ...
    @property
    def has_topography(self) -> bool: ...
    @property
    def n_pins(self) -> int: ...
    @property
    def n_overrides(self) -> int: ...
    def to_json(self) -> str: ...
    @staticmethod
    def from_json(json_str: str) -> DesignRecipe: ...

class _PitDesignCore:
    floor_layer: int
    bench_height: float
    floor_elevation: float
    n_benches: int
    ramp_passes: int
    strings: list[BenchString]
    clipped_strings: list[BenchString]
    recipe: DesignRecipe
    fractions: NDArray[np.float64]
    fractions_no_ramp: NDArray[np.float64]
    bench_of_block: NDArray[np.int32]
    findings: list[tuple[str, str]]
    sections: list[Rings]
    ramp_columns: dict[str, NDArray[Any]]
    def bench_shares(
        self,
        grid_args: tuple[Any, ...],
        sub_args: tuple[NDArray[np.uint64], NDArray[np.float64], NDArray[np.float64]] | None = None,
    ) -> tuple[
        NDArray[np.int64], NDArray[np.int64], NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]
    ]: ...
    def ramp_slice_volumes(self) -> NDArray[np.float64]: ...
    def surface(self) -> tuple[NDArray[np.float64], NDArray[np.uint32]]: ...
    def void(self) -> tuple[NDArray[np.float64], NDArray[np.uint32], list[NDArray[np.float64]]]: ...
    def to_json(self) -> str: ...
    @staticmethod
    def from_json(json_str: str) -> _PitDesignCore: ...

class DesignedDump:
    @property
    def strings(self) -> list[BenchString]: ...
    @property
    def volume_m3(self) -> float: ...
    @property
    def lift_count(self) -> int: ...
    @property
    def stop_reason(
        self,
    ) -> Literal["apex", "setback_closes", "max_lifts", "target_elevation", "target_volume"]: ...
    @property
    def draped(self) -> bool: ...
    @property
    def toe_elevations(self) -> NDArray[np.float64]: ...
    @property
    def lift_columns(self) -> dict[str, NDArray[Any]]: ...
    def to_surface(self) -> Mesh: ...
    def to_json(self) -> str: ...
    @staticmethod
    def from_json(json_str: str) -> DesignedDump: ...

def design_pit(
    model: Any,
    shell: Any,
    slopes: SlopeSectorTable,
    *,
    domain: Any = "domain",
    ramps: Sequence[RampRule] = (),
    min_floor_width_m: float = 20.0,
    smoothing_radius_m: float = 0.0,
    arc_step_deg: float = 5.0,
    topography: Any = None,
) -> DesignedPit: ...
def replay_pit_design(
    recipe: DesignRecipe, model: Any, slopes: SlopeSectorTable, *, domain: Any = "domain"
) -> DesignedPit: ...
def design_dump(
    toe: Any,
    *,
    repose_angle_deg: float | Sequence[float],
    lift_height_m: float,
    berm_setback_m: float = 0.0,
    max_lifts: int | None = None,
    target_elevation_m: float | None = None,
    target_volume_m3: float | None = None,
    arc_step_deg: float = 5.0,
    topography: Any = None,
) -> DesignedDump: ...
def pit_panels(
    designs: Sequence[DesignedPit],
    model: Any,
    econ: EconomicModel,
    *,
    density: Any = "density",
    grades: Mapping[str, Any] | None = None,
    revenue_factor: float | None = None,
) -> Table: ...
def _design_pit(
    grid_args: tuple[Any, ...],
    domain: NDArray[np.int32],
    shell: NDArray[np.bool_],
    slopes: SlopeSectorTable,
    *,
    min_floor_width_m: float,
    smoothing_radius_m: float,
    arc_step_deg: float,
    ramps: Sequence[RampRule],
    pins: Sequence[tuple[int, str, Sequence[int], Sequence[tuple[float, float]]]],
    overrides: Sequence[tuple[int, int, float | None, float | None]],
    anchors: Sequence[float] | None = None,
    topography: tuple[NDArray[np.float64], NDArray[np.int64]] | None = None,
) -> _PitDesignCore: ...
def _replay_pit_design(
    recipe: DesignRecipe, grid_args: tuple[Any, ...], domain: NDArray[np.int32], slopes: SlopeSectorTable
) -> _PitDesignCore: ...
def _design_dump(
    toe: NDArray[np.float64],
    repose_angle_deg: Sequence[float],
    lift_height_m: float,
    berm_setback_m: float,
    max_lifts: int | None,
    target_elevation_m: float | None,
    target_volume_m3: float | None,
    arc_step_deg: float,
    topography: tuple[NDArray[np.float64], NDArray[np.int64]] | None = None,
) -> DesignedDump: ...

class DomainStrength:
    @staticmethod
    def mohr_coulomb(
        domain: int,
        *,
        unit_weight_kn_m3: float,
        cohesion_kpa: float,
        friction_deg: float,
        ru: float = 0.0,
        piezometric_xy: NDArray[np.float64] | None = None,
    ) -> DomainStrength: ...
    @staticmethod
    def hoek_brown(
        domain: int,
        *,
        unit_weight_kn_m3: float,
        sigma_ci_kpa: float,
        gsi: float,
        mi: float,
        disturbance: float = 0.0,
        ru: float = 0.0,
        piezometric_xy: NDArray[np.float64] | None = None,
    ) -> DomainStrength: ...
    @staticmethod
    def bedding_anisotropic(
        domain: int,
        *,
        unit_weight_kn_m3: float,
        dip_deg: float,
        dip_dir_deg: float,
        knots_delta_c_phi: Sequence[tuple[float, float, float]],
        ru: float = 0.0,
        piezometric_xy: NDArray[np.float64] | None = None,
    ) -> DomainStrength: ...
    @property
    def domain(self) -> int: ...
    @property
    def unit_weight_kn_m3(self) -> float: ...
    @property
    def model(self) -> Literal["mohr_coulomb", "hoek_brown", "bedding_anisotropic"]: ...
    @property
    def ru(self) -> float: ...
    def tangent(self, sigma_n_kpa: float, *, delta_deg: float = 0.0) -> tuple[float, float]: ...
    def to_json(self) -> str: ...
    @staticmethod
    def from_json(json_str: str) -> DomainStrength: ...

class StrengthUncertainty:
    def __init__(
        self,
        domain: int,
        *,
        cohesion_mean: float,
        cohesion_sd: float,
        friction_mean_deg: float,
        friction_sd_deg: float,
        cohesion_dist: Literal["normal", "lognormal"] = "normal",
        friction_dist: Literal["normal", "lognormal"] = "normal",
        rho_c_phi: float = 0.0,
    ) -> None: ...
    @property
    def domain(self) -> int: ...
    @property
    def rho_c_phi(self) -> float: ...
    def to_json(self) -> str: ...
    @staticmethod
    def from_json(json_str: str) -> StrengthUncertainty: ...

class SlopeAcceptance:
    def __init__(
        self, *, scale: Literal["overall", "inter_ramp"], fos_min: float, pof_max: float, source: str
    ) -> None: ...
    @property
    def scale(self) -> Literal["overall", "inter_ramp"]: ...
    @property
    def fos_min(self) -> float: ...
    @property
    def pof_max(self) -> float: ...
    @property
    def source(self) -> str: ...
    def to_json(self) -> str: ...
    @staticmethod
    def from_json(json_str: str) -> SlopeAcceptance: ...

class SlopeCheckParams:
    def __init__(
        self,
        *,
        n_slices: int = 50,
        section_spacing_m: float = 100.0,
        search_mode: Literal["entry_exit", "grid_radius"] = "entry_exit",
        search_counts: tuple[int, int, int] = (20, 20, 10),
        non_circular: bool = True,
        m_alpha_min: float = 0.2,
        fos_tol: float = 1e-4,
        lambda_max: float = 3.0,
        tension_crack_depth_m: float | None = None,
        tension_crack_water_m: float = 0.0,
        mc_n0: int = 2000,
        mc_n_max: int = 100000,
        mc_cov_target: float = 0.10,
        seed: int = 42,
        research: bool = False,
    ) -> None: ...
    @property
    def n_slices(self) -> int: ...
    @property
    def section_spacing_m(self) -> float: ...
    @property
    def search_mode(self) -> Literal["entry_exit", "grid_radius"]: ...
    @property
    def search_counts(self) -> tuple[int, int, int]: ...
    @property
    def non_circular(self) -> bool: ...
    @property
    def m_alpha_min(self) -> float: ...
    @property
    def fos_tol(self) -> float: ...
    @property
    def lambda_max(self) -> float: ...
    @property
    def tension_crack_depth_m(self) -> float | None: ...
    @property
    def tension_crack_water_m(self) -> float: ...
    @property
    def mc_n0(self) -> int: ...
    @property
    def mc_n_max(self) -> int: ...
    @property
    def mc_cov_target(self) -> float: ...
    @property
    def seed(self) -> int: ...
    @property
    def research(self) -> bool: ...
    def to_json(self) -> str: ...
    @staticmethod
    def from_json(json_str: str) -> SlopeCheckParams: ...

class SectionSlopeResult:
    @property
    def section(self) -> int: ...
    @property
    def sector(self) -> int: ...
    @property
    def domain(self) -> int: ...
    @property
    def scale(self) -> Literal["overall", "inter_ramp"]: ...
    @property
    def azimuth_deg(self) -> float | None: ...
    @property
    def mirrored(self) -> bool: ...
    @property
    def x_flip(self) -> float: ...
    @property
    def profile_xy(self) -> NDArray[np.float64]: ...
    @property
    def critical_slip_xy(self) -> NDArray[np.float64]: ...
    @property
    def circle(self) -> tuple[float, float, float] | None: ...
    @property
    def moment_point(self) -> tuple[float, float]: ...
    @property
    def fos_morgenstern_price(self) -> float: ...
    @property
    def lambda_morgenstern_price(self) -> float: ...
    @property
    def fos_spencer(self) -> float: ...
    @property
    def lambda_spencer(self) -> float: ...
    @property
    def fos_bishop(self) -> float | None: ...
    @property
    def fos_bishop_surface(self) -> float | None: ...
    @property
    def fos_janbu_uncorrected(self) -> float: ...
    @property
    def fos_janbu_corrected(self) -> float: ...
    @property
    def janbu_f0(self) -> float: ...
    @property
    def min_m_alpha(self) -> float: ...
    @property
    def tension_crack_x(self) -> float | None: ...
    @property
    def water_thrust_kn(self) -> float: ...
    @property
    def slice_table(self) -> Table: ...
    @property
    def rejected_counts(self) -> dict[str, int]: ...
    @property
    def pof(self) -> float | None: ...
    @property
    def pof_is_upper_bound(self) -> bool: ...
    @property
    def reliability_index(self) -> float | None: ...
    @property
    def mc_samples(self) -> int: ...
    @property
    def validation(self) -> list[tuple[str, str]]: ...
    def to_json(self) -> str: ...
    @staticmethod
    def from_json(json_str: str) -> SectionSlopeResult: ...

class SlopeCheckResult:
    @property
    def sections(self) -> tuple[SectionSlopeResult, ...]: ...
    @property
    def by_sector(self) -> Table: ...
    @property
    def validation(self) -> list[tuple[str, str]]: ...
    def to_json(self) -> str: ...
    @staticmethod
    def from_json(json_str: str) -> SlopeCheckResult: ...

class SlopeSection:
    @property
    def sector(self) -> int: ...
    @property
    def domain(self) -> int: ...
    @property
    def wall_azimuth_deg(self) -> float: ...
    @property
    def origin_xy(self) -> tuple[float, float]: ...
    @property
    def direction_xy(self) -> tuple[float, float]: ...
    @property
    def back_offset_m(self) -> float: ...
    @property
    def wall_height_m(self) -> float: ...
    @property
    def profile_xy(self) -> NDArray[np.float64]: ...
    @property
    def windows(self) -> list[tuple[Literal["overall", "inter_ramp"], float, float, float, float]]: ...
    def plan_xy(self, x: Sequence[float]) -> NDArray[np.float64]: ...
    def to_json(self) -> str: ...
    @staticmethod
    def from_json(json_str: str) -> SlopeSection: ...

def check_section_2d(
    profile_xy: NDArray[np.float64],
    strengths: Sequence[DomainStrength],
    *,
    layer_boundaries_xy: Sequence[NDArray[np.float64]] = (),
    bottom_y: float | None = None,
    section_azimuth_deg: float = 90.0,
    params: SlopeCheckParams | None = None,
    uncertainty: Sequence[StrengthUncertainty] = (),
    acceptance: Sequence[SlopeAcceptance] = (),
) -> SectionSlopeResult: ...
def solve_gle_surface(
    profile_xy: NDArray[np.float64],
    strengths: Sequence[DomainStrength],
    *,
    slip_xy: NDArray[np.float64] | None = None,
    circle: tuple[float, float, float] | None = None,
    layer_boundaries_xy: Sequence[NDArray[np.float64]] = (),
    bottom_y: float | None = None,
    section_azimuth_deg: float = 90.0,
    moment_point: tuple[float, float] | None = None,
    params: SlopeCheckParams | None = None,
    uncertainty: Sequence[StrengthUncertainty] = (),
) -> SectionSlopeResult: ...
def _cut_slope_sections(
    strings: Sequence[BenchString],
    slopes: SlopeSectorTable,
    *,
    section_spacing_m: float = 100.0,
    recipe: DesignRecipe | None = None,
) -> tuple[list[SlopeSection], list[str]]: ...
def _check_pit_slopes(
    strings: Sequence[BenchString],
    grid_args: tuple[Any, ...],
    domain: NDArray[np.int32],
    slopes: SlopeSectorTable,
    strengths: Sequence[DomainStrength],
    *,
    params: SlopeCheckParams | None = None,
    uncertainty: Sequence[StrengthUncertainty] = (),
    acceptance: Sequence[SlopeAcceptance] = (),
    recipe: DesignRecipe | None = None,
    phreatic: tuple[NDArray[np.float64], NDArray[np.int64]] | None = None,
) -> SlopeCheckResult: ...
def validate_slope_inputs(
    strengths: Sequence[DomainStrength | dict[str, Any]],
    *,
    slopes: SlopeSectorTable | None = None,
    uncertainty: Sequence[StrengthUncertainty | dict[str, Any]] = (),
    acceptance: Sequence[SlopeAcceptance | dict[str, Any]] = (),
) -> list[tuple[str, str]]: ...
