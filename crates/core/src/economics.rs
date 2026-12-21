use std::collections::BTreeMap;

use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::error::{MineplanningError, from_json_str, to_json_string};
use crate::grid::{BlockGrid, SubBlocks};
use crate::table::{Column, Table};

/// Fixed chunk length. Parallel fills split on this size, not on the thread count.
const CHUNK: usize = 4096;

/// A destination replaces the incumbent only when it clears this relative gap.
const TIE_EPS: f64 = 1e-12;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum DestinationKind {
    Process,
    Waste,
}

/// One routing option. Cut-off properties on a standalone destination use
/// revenue factor 1 and, for the marginal cut-off, `mining_cost` as the waste cost.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Destination {
    pub name: String,
    pub kind: DestinationKind,
    pub grade_attr: Option<String>,
    pub price: f64,
    pub selling_cost: f64,
    pub recovery: f64,
    pub grade_scale: f64,
    pub mining_cost_per_t: f64,
    pub processing_cost_per_t: f64,
    pub depth_cost_per_t_m: f64,
    pub reference_z: Option<f64>,
    /// Block attribute in currency per tonne added to the revenue, so the revenue factor
    /// scales it. Process destinations only.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub revenue_per_t_attr: Option<String>,
    /// Block attribute in currency per tonne added to the cost.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cost_per_t_attr: Option<String>,
}

impl Destination {
    pub fn new(
        name: String,
        kind: DestinationKind,
        grade_attr: Option<String>,
        price: f64,
        selling_cost: f64,
        recovery: f64,
        grade_scale: f64,
        mining_cost_per_t: f64,
        processing_cost_per_t: f64,
        depth_cost_per_t_m: f64,
        reference_z: Option<f64>,
    ) -> Result<Self, MineplanningError> {
        let dest = Self {
            name,
            kind,
            grade_attr,
            price,
            selling_cost,
            recovery,
            grade_scale,
            mining_cost_per_t,
            processing_cost_per_t,
            depth_cost_per_t_m,
            reference_z,
            revenue_per_t_attr: None,
            cost_per_t_attr: None,
        };
        dest.validate()?;
        Ok(dest)
    }

    pub fn validate(&self) -> Result<(), MineplanningError> {
        let name = &self.name;
        if name.is_empty() {
            return Err(MineplanningError::InvalidInput(
                "destination name is empty".into(),
            ));
        }
        for (label, value) in [
            ("price", self.price),
            ("selling_cost", self.selling_cost),
            ("mining_cost_per_t", self.mining_cost_per_t),
            ("processing_cost_per_t", self.processing_cost_per_t),
            ("depth_cost_per_t_m", self.depth_cost_per_t_m),
        ] {
            if !value.is_finite() {
                return Err(MineplanningError::InvalidInput(format!(
                    "destination {name} {label} is not finite"
                )));
            }
        }
        if let Some(z) = self.reference_z
            && !z.is_finite()
        {
            return Err(MineplanningError::InvalidInput(format!(
                "destination {name} reference_z is not finite"
            )));
        }
        match self.kind {
            DestinationKind::Waste => {
                if self.grade_attr.is_some() {
                    return Err(MineplanningError::InvalidInput(format!(
                        "waste destination {name} does not take a grade attribute"
                    )));
                }
            }
            DestinationKind::Process => {
                let attr = self.grade_attr.as_deref().unwrap_or("");
                if attr.is_empty() {
                    return Err(MineplanningError::InvalidInput(format!(
                        "process destination {name} needs grade_attr"
                    )));
                }
                if !(self.recovery > 0.0 && self.recovery <= 1.0) {
                    return Err(MineplanningError::InvalidInput(format!(
                        "destination {name} recovery must be in (0, 1]"
                    )));
                }
                if !(self.grade_scale.is_finite() && self.grade_scale > 0.0) {
                    return Err(MineplanningError::InvalidInput(format!(
                        "destination {name} grade_scale must be finite and > 0"
                    )));
                }
            }
        }
        self.check_value_attrs()?;
        Ok(())
    }

    /// The destination with revenue and cost read from block attributes, on top of its
    /// constant terms.
    pub fn with_value_attrs(
        self,
        revenue_per_t_attr: Option<String>,
        cost_per_t_attr: Option<String>,
    ) -> Result<Self, MineplanningError> {
        let dest = Self {
            revenue_per_t_attr,
            cost_per_t_attr,
            ..self
        };
        dest.check_value_attrs()?;
        Ok(dest)
    }

    fn check_value_attrs(&self) -> Result<(), MineplanningError> {
        let name = &self.name;
        for attr in [&self.revenue_per_t_attr, &self.cost_per_t_attr] {
            if attr.as_deref() == Some("") {
                return Err(MineplanningError::InvalidInput(format!(
                    "destination {name} has an empty revenue or cost attribute name"
                )));
            }
        }
        if self.kind == DestinationKind::Waste && self.revenue_per_t_attr.is_some() {
            return Err(MineplanningError::InvalidInput(format!(
                "waste destination {name} does not take a revenue attribute"
            )));
        }
        Ok(())
    }

    /// Whether revenue or cost differs from block to block beyond the grade, which leaves no
    /// single cut-off grade.
    pub fn has_value_attrs(&self) -> bool {
        self.revenue_per_t_attr.is_some() || self.cost_per_t_attr.is_some()
    }

    /// Break-even grade at revenue factor 1. `None` for waste, or when the
    /// net price, scale, or recovery does not define a positive denominator.
    pub fn breakeven_cutoff(&self) -> Option<f64> {
        self.cutoff(1.0, self.mining_cost_per_t + self.processing_cost_per_t)
    }

    /// Marginal grade at revenue factor 1, taking this destination's own mining
    /// cost as the waste mining cost. `None` for waste.
    pub fn marginal_cutoff(&self) -> Option<f64> {
        self.cutoff(1.0, self.processing_cost_per_t)
    }

    fn cutoff(&self, revenue_factor: f64, numerator: f64) -> Option<f64> {
        if self.kind != DestinationKind::Process || self.has_value_attrs() {
            return None;
        }
        let denom =
            revenue_factor * self.grade_scale * self.recovery * (self.price - self.selling_cost);
        if !(denom > 0.0) || !numerator.is_finite() {
            return None;
        }
        Some(numerator / denom)
    }

    fn unit_cost(&self) -> f64 {
        self.mining_cost_per_t + self.processing_cost_per_t
    }
}

/// Destinations plus the revenue factor applied when a call does not pass one.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct EconomicModel {
    destinations: Vec<Destination>,
    revenue_factor: f64,
}

impl EconomicModel {
    pub fn new(destinations: Vec<Destination>) -> Result<Self, MineplanningError> {
        if destinations.is_empty() {
            return Err(MineplanningError::InvalidInput(
                "an economic model needs at least one destination".into(),
            ));
        }
        let mut seen = BTreeMap::<String, usize>::new();
        for (i, dest) in destinations.iter().enumerate() {
            dest.validate()?;
            if let Some(prev) = seen.insert(dest.name.clone(), i) {
                return Err(MineplanningError::InvalidInput(format!(
                    "destination name {} is repeated (first at index {prev})",
                    dest.name
                )));
            }
        }
        Ok(Self {
            destinations,
            revenue_factor: 1.0,
        })
    }

    pub fn destinations(&self) -> &[Destination] {
        &self.destinations
    }

    pub fn revenue_factor(&self) -> f64 {
        self.revenue_factor
    }

    pub fn with_revenue_factor(&self, revenue_factor: f64) -> Result<Self, MineplanningError> {
        if !(revenue_factor.is_finite() && revenue_factor > 0.0) {
            return Err(MineplanningError::InvalidInput(
                "revenue_factor must be finite and > 0".into(),
            ));
        }
        let mut cloned = self.clone();
        cloned.revenue_factor = revenue_factor;
        Ok(cloned)
    }

    pub fn to_json(&self) -> Result<String, MineplanningError> {
        to_json_string(self)
    }

    pub fn from_json(text: &str) -> Result<Self, MineplanningError> {
        let model: Self = from_json_str(text, "EconomicModel")?;
        // Re-run construction checks. Deserialization bypasses `new`.
        let mut checked = Self::new(model.destinations)?;
        checked.revenue_factor = model.revenue_factor;
        if !(checked.revenue_factor.is_finite() && checked.revenue_factor > 0.0) {
            return Err(MineplanningError::InvalidInput(
                "revenue_factor must be finite and > 0".into(),
            ));
        }
        Ok(checked)
    }

    /// Whether `name` is read only as a revenue or cost attribute, so it is not a grade.
    pub fn is_value_attr(&self, name: &str) -> bool {
        let reads = |attr: &Option<String>| attr.as_deref() == Some(name);
        self.destinations
            .iter()
            .any(|d| reads(&d.revenue_per_t_attr) || reads(&d.cost_per_t_attr))
            && !self.destinations.iter().any(|d| reads(&d.grade_attr))
    }

    /// Marginal cut-off of a process destination against this model's first
    /// waste destination. `revenue_factor` `None` uses the factor stored on the model.
    /// `None` when either of the two reads revenue or cost from block attributes.
    pub fn marginal_cutoff(
        &self,
        name: &str,
        revenue_factor: Option<f64>,
    ) -> Result<Option<f64>, MineplanningError> {
        let waste = self.waste()?;
        let dest = self.destination(name)?;
        let lambda = self.lambda(revenue_factor)?;
        if waste.has_value_attrs() {
            return Ok(None);
        }
        Ok(dest.cutoff(
            lambda,
            (dest.mining_cost_per_t - waste.mining_cost_per_t) + dest.processing_cost_per_t,
        ))
    }

    pub fn breakeven_cutoff(
        &self,
        name: &str,
        revenue_factor: Option<f64>,
    ) -> Result<Option<f64>, MineplanningError> {
        let dest = self.destination(name)?;
        let lambda = self.lambda(revenue_factor)?;
        Ok(dest.cutoff(lambda, dest.mining_cost_per_t + dest.processing_cost_per_t))
    }

    fn destination(&self, name: &str) -> Result<&Destination, MineplanningError> {
        self.destinations
            .iter()
            .find(|d| d.name == name)
            .ok_or_else(|| MineplanningError::InvalidInput(format!("no destination named {name}")))
    }

    fn waste(&self) -> Result<&Destination, MineplanningError> {
        self.destinations
            .iter()
            .find(|d| d.kind == DestinationKind::Waste)
            .ok_or_else(|| {
                MineplanningError::InvalidInput(
                    "marginal cut-off needs a waste destination on the economic model".into(),
                )
            })
    }

    fn lambda(&self, revenue_factor: Option<f64>) -> Result<f64, MineplanningError> {
        let lambda = revenue_factor.unwrap_or(self.revenue_factor);
        if !(lambda.is_finite() && lambda > 0.0) {
            return Err(MineplanningError::InvalidInput(
                "revenue_factor must be finite and > 0".into(),
            ));
        }
        Ok(lambda)
    }
}

/// Per-block routing at one revenue factor. Arrays follow node order.
#[derive(Clone, Debug, PartialEq)]
pub struct BlockValuation {
    pub value: Vec<f64>,
    pub destination_idx: Vec<i32>,
    pub tonnes: Vec<f64>,
    pub ore_tonnes: Vec<f64>,
    pub contained_metal: Vec<f64>,
    pub recovered_metal: Vec<f64>,
}

impl BlockValuation {
    pub fn to_table(&self) -> Table {
        let n = self.value.len();
        Table::new(vec![
            Column::f64("value", Some("currency"), self.value.clone()),
            Column::i32("destination_idx", self.destination_idx.clone()),
            Column::f64("tonnes", Some("t"), self.tonnes.clone()),
            Column::f64("ore_tonnes", Some("t"), self.ore_tonnes.clone()),
            Column::f64("contained_metal", Some("t"), self.contained_metal.clone()),
            Column::f64("recovered_metal", Some("t"), self.recovered_metal.clone()),
        ])
        .with_row_check(n)
    }
}

impl Table {
    fn with_row_check(self, n: usize) -> Self {
        debug_assert!(self.columns.iter().all(|c| c.values.len() == n));
        self
    }
}

#[derive(Clone, Copy)]
struct EvalDest {
    index: usize,
    kind: DestinationKind,
    unit_cost: f64,
    mining: f64,
    processing: f64,
    depth: f64,
    reference_z: Option<f64>,
    price: f64,
    selling: f64,
    recovery: f64,
    scale: f64,
    /// Indices into the attribute list. `None` for waste.
    grade_slot: Option<usize>,
    revenue_slot: Option<usize>,
    cost_slot: Option<usize>,
}

/// A block attribute the routing reads.
struct Attribute {
    name: String,
    /// A grade or a revenue must not be negative; a cost may be a credit.
    signed: bool,
}

impl Attribute {
    fn check(&self, value: f64, i: usize) -> Result<(), MineplanningError> {
        if value.is_finite() && (self.signed || value >= 0.0) {
            return Ok(());
        }
        let floor = if self.signed { "" } else { " and >= 0" };
        Err(MineplanningError::InvalidInput(format!(
            "attribute {} at block {i} must be finite{floor} on a rock block",
            self.name
        )))
    }
}

#[derive(Clone, Copy, Default)]
struct Row {
    value: f64,
    destination_idx: i32,
    tonnes: f64,
    ore_tonnes: f64,
    contained_metal: f64,
    recovered_metal: f64,
}

/// Value every block. `grades` is keyed by attribute name. `revenue_factor`
/// `None` uses the factor stored on `econ`.
pub fn evaluate_economics(
    grid: &BlockGrid,
    econ: &EconomicModel,
    density: &[f64],
    grades: &BTreeMap<String, Vec<f64>>,
    revenue_factor: Option<f64>,
) -> Result<BlockValuation, MineplanningError> {
    let volume = grid.cell_volume();
    value_blocks(
        grid,
        econ,
        grid.n_blocks(),
        density,
        grades,
        revenue_factor,
        |i| (volume, grid.centroid_z(grid.ijk_of_node(i).2)),
    )
}

/// Value the sub-blocks of `grid`, one density and grade per sub-block. Each sub-block is
/// routed as a block of its own volume at its own centroid elevation; depth costs of a
/// destination without `reference_z` measure from the top layer centroid of `grid`, as in
/// [`evaluate_economics`].
pub fn evaluate_subblock_economics(
    grid: &BlockGrid,
    subs: &SubBlocks,
    econ: &EconomicModel,
    density: &[f64],
    grades: &BTreeMap<String, Vec<f64>>,
    revenue_factor: Option<f64>,
) -> Result<BlockValuation, MineplanningError> {
    value_blocks(
        grid,
        econ,
        subs.len(),
        density,
        grades,
        revenue_factor,
        |i| (subs.volume(grid, i), subs.centroid_z(grid, i)),
    )
}

/// Routes `n` blocks; `place(i)` is the volume and centroid elevation of block `i`.
fn value_blocks(
    grid: &BlockGrid,
    econ: &EconomicModel,
    n: usize,
    density: &[f64],
    grades: &BTreeMap<String, Vec<f64>>,
    revenue_factor: Option<f64>,
    place: impl Fn(usize) -> (f64, f64) + Sync,
) -> Result<BlockValuation, MineplanningError> {
    if density.len() != n {
        return Err(MineplanningError::InvalidInput(format!(
            "density length {} does not match the block count {n}",
            density.len()
        )));
    }
    for (name, values) in grades {
        if values.len() != n {
            return Err(MineplanningError::InvalidInput(format!(
                "grade {name} length {} does not match the block count {n}",
                values.len()
            )));
        }
    }
    let lambda = econ.lambda(revenue_factor)?;
    let (eval_dests, attributes) = routing(grid, econ, |name| grades.contains_key(name))?;
    let default_z = grid.top_centroid_z();

    let grade_cols: Vec<&[f64]> = attributes
        .iter()
        .map(|a| grades[&a.name].as_slice())
        .collect();

    for i in 0..n {
        if is_air_density(check_density(density[i], i)?) {
            continue;
        }
        for (slot, col) in grade_cols.iter().enumerate() {
            attributes[slot].check(col[i], i)?;
        }
    }

    let mut rows = vec![Row::default(); n];
    rows.par_chunks_mut(CHUNK)
        .enumerate()
        .for_each(|(chunk, part)| {
            let base = chunk * CHUNK;
            for (k, row) in part.iter_mut().enumerate() {
                let i = base + k;
                let (volume, z) = place(i);
                *row = route(
                    density[i],
                    |slot| grade_cols[slot][i],
                    &eval_dests,
                    lambda,
                    volume,
                    z,
                    default_z,
                );
            }
        });
    Ok(collect_rows(rows))
}

/// Block attributes over `n_scenarios` realisations. `density` and each grade array hold
/// either `N` values, the same in every realisation, or `N * n_scenarios` block-major
/// values, `[i * n_scenarios + s]`. `probabilities` weighs the realisations; None gives
/// each `1 / n_scenarios`.
#[derive(Clone, Copy)]
pub struct ScenarioAttributes<'a> {
    pub density: &'a [f64],
    pub grades: &'a BTreeMap<String, Vec<f64>>,
    pub n_scenarios: usize,
    pub probabilities: Option<&'a [f64]>,
}

/// Checks that `p` is non-empty, finite, non-negative, and sums to 1 within 1e-9.
pub fn check_probabilities(p: &[f64]) -> Result<(), MineplanningError> {
    if p.is_empty() {
        return Err(MineplanningError::InvalidInput(
            "probabilities must not be empty".into(),
        ));
    }
    if let Some(k) = p.iter().position(|v| !(v.is_finite() && *v >= 0.0)) {
        return Err(MineplanningError::InvalidInput(format!(
            "probabilities[{k}] must be finite and >= 0"
        )));
    }
    let total: f64 = p.iter().sum();
    if (total - 1.0).abs() > 1e-9 {
        return Err(MineplanningError::InvalidInput(format!(
            "probabilities must sum to 1; they sum to {total}"
        )));
    }
    Ok(())
}

impl ScenarioAttributes<'_> {
    /// Checks `n_scenarios`, `probabilities`, and every density/grade array length, returning
    /// the resolved probability vector of length `n_scenarios`.
    pub fn validate_probabilities(&self, n_blocks: usize) -> Result<Vec<f64>, MineplanningError> {
        let s = self.n_scenarios;
        if s == 0 {
            return Err(MineplanningError::InvalidInput(
                "n_scenarios must be at least 1".into(),
            ));
        }
        scenario_stride(self.density.len(), n_blocks, s, "density")?;
        for (name, values) in self.grades {
            scenario_stride(values.len(), n_blocks, s, &format!("grade {name}"))?;
        }
        match self.probabilities {
            Some(p) => {
                if p.len() != s {
                    return Err(MineplanningError::InvalidInput(format!(
                        "probabilities has {} values for {s} realisations",
                        p.len()
                    )));
                }
                check_probabilities(p)?;
                Ok(p.to_vec())
            }
            None => Ok(vec![1.0 / s as f64; s]),
        }
    }
}

fn scenario_stride(len: usize, n: usize, s: usize, what: &str) -> Result<usize, MineplanningError> {
    if len == n * s {
        Ok(s)
    } else if len == n {
        Ok(0)
    } else {
        Err(MineplanningError::InvalidInput(format!(
            "{what} has {len} values; pass N = {n} or N * S = {} block-major values",
            n * s
        )))
    }
}

#[inline]
fn scenario_at(stride: usize, i: usize, k: usize) -> usize {
    if stride == 0 { i } else { i * stride + k }
}

struct ScenarioPlan<'a> {
    rho_stride: usize,
    lambda: f64,
    eval_dests: Vec<EvalDest>,
    attributes: Vec<Attribute>,
    grade_cols: Vec<(&'a [f64], usize)>,
}

impl<'a> ScenarioPlan<'a> {
    fn build(
        grid: &BlockGrid,
        econ: &EconomicModel,
        attrs: &ScenarioAttributes<'a>,
        revenue_factor: Option<f64>,
    ) -> Result<Self, MineplanningError> {
        let (n, s) = (grid.n_blocks(), attrs.n_scenarios);
        let rho_stride = scenario_stride(attrs.density.len(), n, s, "density")?;
        let lambda = econ.lambda(revenue_factor)?;
        let (eval_dests, attributes) = routing(grid, econ, |name| attrs.grades.contains_key(name))?;
        let mut grade_cols = Vec::with_capacity(attributes.len());
        for Attribute { name, .. } in &attributes {
            let col = attrs.grades[name].as_slice();
            grade_cols.push((
                col,
                scenario_stride(col.len(), n, s, &format!("grade {name}"))?,
            ));
        }
        Ok(Self {
            rho_stride,
            lambda,
            eval_dests,
            attributes,
            grade_cols,
        })
    }

    fn check_block_scenario(
        &self,
        density: &[f64],
        i: usize,
        k: usize,
    ) -> Result<(), MineplanningError> {
        if is_air_density(check_density(
            density[scenario_at(self.rho_stride, i, k)],
            i,
        )?) {
            return Ok(());
        }
        for (slot, &(col, st)) in self.grade_cols.iter().enumerate() {
            self.attributes[slot].check(col[scenario_at(st, i, k)], i)?;
        }
        Ok(())
    }

    fn route_at(
        &self,
        density: &[f64],
        i: usize,
        k: usize,
        volume: f64,
        z: f64,
        default_z: f64,
    ) -> Row {
        route(
            density[scenario_at(self.rho_stride, i, k)],
            |slot| {
                let (col, st) = self.grade_cols[slot];
                col[scenario_at(st, i, k)]
            },
            &self.eval_dests,
            self.lambda,
            volume,
            z,
            default_z,
        )
    }
}

/// Evaluate one realisation `k` directly from `ScenarioAttributes` without copying block arrays.
pub fn evaluate_realisation_economics(
    grid: &BlockGrid,
    econ: &EconomicModel,
    attrs: &ScenarioAttributes<'_>,
    k: usize,
    revenue_factor: Option<f64>,
) -> Result<BlockValuation, MineplanningError> {
    let (n, s) = (grid.n_blocks(), attrs.n_scenarios);
    if k >= s {
        return Err(MineplanningError::InvalidInput(format!(
            "realisation {k} is out of range for {s} realisations"
        )));
    }
    let plan = ScenarioPlan::build(grid, econ, attrs, revenue_factor)?;
    for i in 0..n {
        plan.check_block_scenario(attrs.density, i, k)?;
    }
    let (volume, default_z) = (grid.cell_volume(), grid.top_centroid_z());
    let mut rows = vec![Row::default(); n];
    rows.par_chunks_mut(CHUNK)
        .enumerate()
        .for_each(|(chunk, part)| {
            let base = chunk * CHUNK;
            for (j, row) in part.iter_mut().enumerate() {
                let i = base + j;
                let z = grid.centroid_z(grid.ijk_of_node(i).2);
                *row = plan.route_at(attrs.density, i, k, volume, z, default_z);
            }
        });
    Ok(collect_rows(rows))
}

/// Expected-value valuation over realisations: `value[i] = sum_s p_s max_d f_d(a_{i,s})`,
/// each realisation routed to its own best destination, in one block-major pass. Tonnes and
/// metal are expectations. `destination_idx` is the destination with the largest
/// probability (the cheaper one on a tie, waste first), or -1 when the block is air in
/// every realisation.
pub fn evaluate_expected_economics(
    grid: &BlockGrid,
    econ: &EconomicModel,
    attrs: &ScenarioAttributes<'_>,
    revenue_factor: Option<f64>,
) -> Result<BlockValuation, MineplanningError> {
    let (n, s) = (grid.n_blocks(), attrs.n_scenarios);
    let probs = attrs.validate_probabilities(n)?;
    let plan = ScenarioPlan::build(grid, econ, attrs, revenue_factor)?;
    for i in 0..n {
        for k in 0..s {
            plan.check_block_scenario(attrs.density, i, k)?;
        }
    }
    let (volume, default_z, n_dest) = (
        grid.cell_volume(),
        grid.top_centroid_z(),
        econ.destinations.len(),
    );
    let mut rows = vec![Row::default(); n];
    rows.par_chunks_mut(CHUNK)
        .enumerate()
        .for_each(|(chunk, part)| {
            let base = chunk * CHUNK;
            let mut mass = vec![0.0; n_dest];
            for (j, out) in part.iter_mut().enumerate() {
                let i = base + j;
                let z = grid.centroid_z(grid.ijk_of_node(i).2);
                mass.fill(0.0);
                let mut acc = Row::default();
                for (k, &p) in probs.iter().enumerate() {
                    let row = plan.route_at(attrs.density, i, k, volume, z, default_z);
                    acc.value += p * row.value;
                    acc.tonnes += p * row.tonnes;
                    acc.ore_tonnes += p * row.ore_tonnes;
                    acc.contained_metal += p * row.contained_metal;
                    acc.recovered_metal += p * row.recovered_metal;
                    if row.destination_idx >= 0 {
                        mass[row.destination_idx as usize] += p;
                    }
                }
                acc.destination_idx = -1;
                let mut best = 0.0;
                for d in &plan.eval_dests {
                    if mass[d.index] > best {
                        best = mass[d.index];
                        acc.destination_idx = d.index as i32;
                    }
                }
                *out = acc;
            }
        });
    Ok(collect_rows(rows))
}

pub fn check_density(rho: f64, i: usize) -> Result<f64, MineplanningError> {
    if !rho.is_finite() && !rho.is_nan() {
        return Err(MineplanningError::InvalidInput(format!(
            "density[{i}] is not finite"
        )));
    }
    if rho < 0.0 {
        return Err(MineplanningError::InvalidInput(format!(
            "density[{i}] is negative"
        )));
    }
    Ok(rho)
}

pub fn is_air_density(rho: f64) -> bool {
    rho == 0.0 || rho.is_nan()
}

fn collect_rows(rows: Vec<Row>) -> BlockValuation {
    let n = rows.len();
    let mut value = Vec::with_capacity(n);
    let mut destination_idx = Vec::with_capacity(n);
    let mut tonnes = Vec::with_capacity(n);
    let mut ore_tonnes = Vec::with_capacity(n);
    let mut contained_metal = Vec::with_capacity(n);
    let mut recovered_metal = Vec::with_capacity(n);
    for row in rows {
        value.push(row.value);
        destination_idx.push(row.destination_idx);
        tonnes.push(row.tonnes);
        ore_tonnes.push(row.ore_tonnes);
        contained_metal.push(row.contained_metal);
        recovered_metal.push(row.recovered_metal);
    }
    BlockValuation {
        value,
        destination_idx,
        tonnes,
        ore_tonnes,
        contained_metal,
        recovered_metal,
    }
}

/// Destinations in routing order (waste first, then ascending constant mining plus processing
/// cost, then the caller's order) and the block attributes they read.
fn routing(
    grid: &BlockGrid,
    econ: &EconomicModel,
    has_grade: impl Fn(&str) -> bool,
) -> Result<(Vec<EvalDest>, Vec<Attribute>), MineplanningError> {
    grid.check_level_benches("depth costs")?;
    let mut attributes: Vec<Attribute> = Vec::new();
    let mut slot_of = |name: &String, signed: bool| {
        if !has_grade(name) {
            return Err(MineplanningError::InvalidInput(format!(
                "attribute {name} is not on the block model"
            )));
        }
        if let Some(slot) = attributes.iter().position(|a| &a.name == name) {
            attributes[slot].signed &= signed;
            return Ok(slot);
        }
        attributes.push(Attribute {
            name: name.clone(),
            signed,
        });
        Ok(attributes.len() - 1)
    };
    let mut eval_dests = Vec::with_capacity(econ.destinations.len());
    for (index, dest) in econ.destinations.iter().enumerate() {
        let grade_slot = match dest.kind {
            DestinationKind::Waste => None,
            DestinationKind::Process => {
                let name = dest.grade_attr.as_ref().ok_or_else(|| {
                    MineplanningError::InvalidInput(format!(
                        "process destination {} needs grade_attr",
                        dest.name
                    ))
                })?;
                Some(slot_of(name, false)?)
            }
        };
        let revenue_slot = match &dest.revenue_per_t_attr {
            Some(name) => Some(slot_of(name, false)?),
            None => None,
        };
        let cost_slot = match &dest.cost_per_t_attr {
            Some(name) => Some(slot_of(name, true)?),
            None => None,
        };
        eval_dests.push(EvalDest {
            index,
            kind: dest.kind,
            unit_cost: dest.unit_cost(),
            mining: dest.mining_cost_per_t,
            processing: dest.processing_cost_per_t,
            depth: dest.depth_cost_per_t_m,
            reference_z: dest.reference_z,
            price: dest.price,
            selling: dest.selling_cost,
            recovery: dest.recovery,
            scale: dest.grade_scale,
            grade_slot,
            revenue_slot,
            cost_slot,
        });
    }
    // Waste first, then ascending mining + processing cost, then the caller's order.
    eval_dests.sort_by(|a, b| {
        let rank = |k: DestinationKind| match k {
            DestinationKind::Waste => 0,
            DestinationKind::Process => 1,
        };
        rank(a.kind)
            .cmp(&rank(b.kind))
            .then(a.unit_cost.total_cmp(&b.unit_cost))
            .then(a.index.cmp(&b.index))
    });
    Ok((eval_dests, attributes))
}

/// Route a block of density `rho` and `volume` at centroid elevation `z` whose attribute in
/// slot `k` is `attribute(k)`.
fn route(
    rho: f64,
    attribute: impl Fn(usize) -> f64,
    dests: &[EvalDest],
    lambda: f64,
    volume: f64,
    z: f64,
    default_z: f64,
) -> Row {
    if is_air_density(rho) {
        return Row {
            destination_idx: -1,
            ..Row::default()
        };
    }
    let tonnes = rho * volume;
    let mut best_f = f64::NEG_INFINITY;
    let mut best: Option<&EvalDest> = None;
    let mut best_grade = 0.0;
    for dest in dests {
        let z_ref = dest.reference_z.unwrap_or(default_z);
        let mining = dest.mining
            + dest.depth * (z_ref - z).max(0.0)
            + dest.cost_slot.map_or(0.0, &attribute);
        let (f, grade) = match dest.kind {
            DestinationKind::Waste => (-tonnes * mining, 0.0),
            DestinationKind::Process => {
                let grade = attribute(dest.grade_slot.expect("process dest has a grade"));
                let revenue =
                    tonnes * (grade * dest.scale) * dest.recovery * (dest.price - dest.selling)
                        + tonnes * dest.revenue_slot.map_or(0.0, &attribute);
                let cost = tonnes * (mining + dest.processing);
                (lambda * revenue - cost, grade)
            }
        };
        let replace = match best {
            None => true,
            Some(_) => f > best_f + TIE_EPS * 1.0_f64.max(best_f.abs()),
        };
        if replace {
            best_f = f;
            best = Some(dest);
            best_grade = grade;
        }
    }
    let dest = best.expect("the model has a destination");
    let ore = dest.kind == DestinationKind::Process;
    let contained = if ore {
        tonnes * best_grade * dest.scale
    } else {
        0.0
    };
    Row {
        value: best_f,
        destination_idx: dest.index as i32,
        tonnes,
        ore_tonnes: if ore { tonnes } else { 0.0 },
        contained_metal: contained,
        recovered_metal: if ore { dest.recovery * contained } else { 0.0 },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dest(
        kind: DestinationKind,
        name: &str,
        grade: Option<&str>,
        mining: f64,
        processing: f64,
    ) -> Destination {
        Destination::new(
            name.into(),
            kind,
            grade.map(str::to_string),
            256.0,
            0.0,
            0.5,
            0.0625,
            mining,
            processing,
            0.0,
            None,
        )
        .unwrap()
    }

    #[test]
    fn sub_blocks_route_at_their_own_volume_and_elevation() {
        let grid = BlockGrid::regular(
            [0.0, 0.0, 0.0],
            [10.0, 10.0, 10.0],
            [1, 1, 2],
            [0.0, 0.0, 0.0],
            None,
            None,
        )
        .unwrap();
        let mut deep = dest(DestinationKind::Process, "mill", Some("cu"), 4.0, 4.0);
        deep.depth_cost_per_t_m = 0.1;
        let econ = EconomicModel::new(vec![
            dest(DestinationKind::Waste, "waste", None, 4.0, 0.0),
            deep,
        ])
        .unwrap();
        // Cell 0 split into a lower and an upper half; cell 1 whole.
        let subs = SubBlocks::new(
            &grid,
            vec![0, 0, 1],
            vec![[0.0, 0.0, 0.0], [0.0, 0.0, 0.5], [0.0; 3]],
            vec![[1.0, 1.0, 0.5], [1.0, 1.0, 1.0], [1.0; 3]],
        )
        .unwrap();
        let mut grades = BTreeMap::new();
        grades.insert("cu".into(), vec![3.0, 3.0, 3.0]);
        let sub =
            evaluate_subblock_economics(&grid, &subs, &econ, &[2.0; 3], &grades, None).unwrap();
        grades.insert("cu".into(), vec![3.0, 3.0]);
        let whole = evaluate_economics(&grid, &econ, &[2.0; 2], &grades, None).unwrap();
        assert_eq!(sub.tonnes, vec![1000.0, 1000.0, 2000.0]);
        // Depth cost is linear in elevation, so the halves add up to the whole cell.
        assert!((sub.value[0] + sub.value[1] - whole.value[0]).abs() < 1e-9);
        assert!((sub.value[1] - sub.value[0] - 1000.0 * 0.1 * 5.0).abs() < 1e-9);
        assert_eq!(sub.value[2], whole.value[1]);
        assert_eq!(
            sub.contained_metal[0] + sub.contained_metal[1],
            whole.contained_metal[0]
        );
    }

    #[test]
    fn breakeven_block_is_zero_and_marginal_ties_waste() {
        let grid = BlockGrid::regular(
            [0.0, 0.0, 0.0],
            [10.0, 10.0, 10.0],
            [1, 1, 2],
            [0.0, 0.0, 0.0],
            None,
            None,
        )
        .unwrap();
        let econ = EconomicModel::new(vec![
            dest(DestinationKind::Waste, "waste", None, 4.0, 0.0),
            dest(DestinationKind::Process, "mill", Some("cu"), 4.0, 4.0),
        ])
        .unwrap();
        // m = 2 * 1000 = 2000. denom = 0.0625 * 0.5 * 256 = 8.
        // g_be = 8/8 = 1, g_marginal = 4/8 = 0.5.
        let density = vec![2.0, 2.0];
        let mut grades = BTreeMap::new();
        grades.insert("cu".into(), vec![1.0, 0.5]);
        let val = evaluate_economics(&grid, &econ, &density, &grades, Some(1.0)).unwrap();
        assert!(val.value[0].abs() < 1e-11, "{}", val.value[0]);
        assert_eq!(val.destination_idx[0], 1);
        assert!((val.value[1] + 8000.0).abs() < 1e-11, "{}", val.value[1]);
        assert_eq!(val.destination_idx[1], 0);
        assert_eq!(val.tonnes[0], 2000.0);
        assert_eq!(val.ore_tonnes[0], 2000.0);
        assert_eq!(val.contained_metal[0], 2000.0 * 1.0 * 0.0625);
        assert_eq!(val.recovered_metal[0], 0.5 * val.contained_metal[0]);
        assert_eq!(val.ore_tonnes[1], 0.0);
    }

    #[test]
    fn expected_weights_match_per_scenario_best_destination_averages() {
        let grid = BlockGrid::regular(
            [0.0, 0.0, 0.0],
            [10.0, 10.0, 5.0],
            [5, 4, 3],
            [0.0, 0.0, 0.0],
            None,
            None,
        )
        .unwrap();
        let n = grid.n_blocks();
        let mut leach = dest(DestinationKind::Process, "leach", Some("cu"), 4.0, 1.0);
        leach.recovery = 0.3;
        let econ = EconomicModel::new(vec![
            dest(DestinationKind::Waste, "waste", None, 4.0, 0.0),
            dest(DestinationKind::Process, "mill", Some("cu"), 4.0, 6.0),
            leach,
        ])
        .unwrap();
        let s = 7;
        let mut state = 0x9e37_79b9_7f4a_7c15_u64;
        let mut unif = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 11) as f64 / (1u64 << 53) as f64
        };
        let cu: Vec<f64> = (0..n * s).map(|_| 3.0 * unif() * unif()).collect();
        let mut rho: Vec<f64> = (0..n * s).map(|_| 2.2 + 0.6 * unif()).collect();
        rho[5 * s + 2] = 0.0; // air in one realisation only
        let raw: Vec<f64> = (0..s).map(|_| 0.5 + unif()).collect();
        let total: f64 = raw.iter().sum();
        let p: Vec<f64> = raw.iter().map(|w| w / total).collect();
        let mut grades = BTreeMap::new();
        grades.insert("cu".to_string(), cu.clone());
        let attrs = ScenarioAttributes {
            density: &rho,
            grades: &grades,
            n_scenarios: s,
            probabilities: Some(&p),
        };
        for lambda in [0.6, 1.0, 1.4] {
            let ev = evaluate_expected_economics(&grid, &econ, &attrs, Some(lambda)).unwrap();
            let mut direct = vec![0.0; n];
            let mut tonnes = vec![0.0; n];
            let mut metal = vec![0.0; n];
            for k in 0..s {
                let mut g = BTreeMap::new();
                g.insert("cu".to_string(), (0..n).map(|i| cu[i * s + k]).collect());
                let d: Vec<f64> = (0..n).map(|i| rho[i * s + k]).collect();
                let one = evaluate_economics(&grid, &econ, &d, &g, Some(lambda)).unwrap();
                for i in 0..n {
                    direct[i] += p[k] * one.value[i];
                    tonnes[i] += p[k] * one.tonnes[i];
                    metal[i] += p[k] * one.contained_metal[i];
                }
            }
            for i in 0..n {
                let tol = 1e-12 * direct[i].abs().max(1.0);
                assert!(
                    (ev.value[i] - direct[i]).abs() <= tol,
                    "{i}: {} vs {}",
                    ev.value[i],
                    direct[i]
                );
                assert!((ev.tonnes[i] - tonnes[i]).abs() <= 1e-12 * tonnes[i]);
                assert!((ev.contained_metal[i] - metal[i]).abs() <= 1e-12 * metal[i].max(1.0));
            }
            // Recourse is worth at least routing every realisation to one destination:
            // the mean-grade valuation is a lower bound when density is fixed.
            let mean: Vec<f64> = (0..n)
                .map(|i| (0..s).map(|k| p[k] * cu[i * s + k]).sum())
                .collect();
            let fixed = vec![2.5; n];
            let mut gm = BTreeMap::new();
            gm.insert("cu".to_string(), mean);
            let at_mean = evaluate_economics(&grid, &econ, &fixed, &gm, Some(lambda)).unwrap();
            let fixed_attrs = ScenarioAttributes {
                density: &fixed,
                ..attrs
            };
            let ev_fixed =
                evaluate_expected_economics(&grid, &econ, &fixed_attrs, Some(lambda)).unwrap();
            let mut strict = 0;
            for i in 0..n {
                assert!(ev_fixed.value[i] >= at_mean.value[i] - 1e-9);
                strict += usize::from(ev_fixed.value[i] > at_mean.value[i] + 1e-6);
            }
            assert!(strict > 0, "destination switching never happened");
        }
        let bad = [0.5; 7];
        let wrong = ScenarioAttributes {
            probabilities: Some(&bad),
            ..attrs
        };
        assert!(evaluate_expected_economics(&grid, &econ, &wrong, None).is_err());
    }
}
