use std::collections::BTreeMap;

use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::error::MineplanningError;
use crate::grid::BlockGrid;
use crate::table::{Column, ColumnValues, Table};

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
        if name.is_empty() {
            return Err(MineplanningError::InvalidInput(
                "destination name is empty".into(),
            ));
        }
        for (label, value) in [
            ("price", price),
            ("selling_cost", selling_cost),
            ("mining_cost_per_t", mining_cost_per_t),
            ("processing_cost_per_t", processing_cost_per_t),
            ("depth_cost_per_t_m", depth_cost_per_t_m),
        ] {
            if !value.is_finite() {
                return Err(MineplanningError::InvalidInput(format!(
                    "destination {name} {label} is not finite"
                )));
            }
        }
        if let Some(z) = reference_z
            && !z.is_finite()
        {
            return Err(MineplanningError::InvalidInput(format!(
                "destination {name} reference_z is not finite"
            )));
        }
        match kind {
            DestinationKind::Waste => {
                if grade_attr.is_some() {
                    return Err(MineplanningError::InvalidInput(format!(
                        "waste destination {name} does not take a grade attribute"
                    )));
                }
            }
            DestinationKind::Process => {
                let attr = grade_attr.as_deref().unwrap_or("");
                if attr.is_empty() {
                    return Err(MineplanningError::InvalidInput(format!(
                        "process destination {name} needs grade_attr"
                    )));
                }
                if !(recovery > 0.0 && recovery <= 1.0) {
                    return Err(MineplanningError::InvalidInput(format!(
                        "destination {name} recovery must be in (0, 1]"
                    )));
                }
                if !(grade_scale.is_finite() && grade_scale > 0.0) {
                    return Err(MineplanningError::InvalidInput(format!(
                        "destination {name} grade_scale must be finite and > 0"
                    )));
                }
            }
        }
        Ok(Self {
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
        })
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
        if self.kind != DestinationKind::Process {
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
        serde_json::to_string(self).map_err(|e| MineplanningError::InvalidInput(e.to_string()))
    }

    pub fn from_json(text: &str) -> Result<Self, MineplanningError> {
        let model: Self = serde_json::from_str(text).map_err(|e| {
            MineplanningError::InvalidInput(format!("not an EconomicModel JSON: {e}"))
        })?;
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

    /// Marginal cut-off of a process destination against this model's first
    /// waste destination. `revenue_factor` `None` uses the factor stored on the model.
    pub fn marginal_cutoff(
        &self,
        name: &str,
        revenue_factor: Option<f64>,
    ) -> Result<Option<f64>, MineplanningError> {
        let waste = self.waste_mining_cost()?;
        let dest = self.destination(name)?;
        let lambda = self.lambda(revenue_factor)?;
        Ok(dest.cutoff(
            lambda,
            (dest.mining_cost_per_t - waste) + dest.processing_cost_per_t,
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

    fn waste_mining_cost(&self) -> Result<f64, MineplanningError> {
        self.destinations
            .iter()
            .find(|d| d.kind == DestinationKind::Waste)
            .map(|d| d.mining_cost_per_t)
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
        let unit = |name: &str, values: &[f64], unit: &str| Column {
            name: name.to_string(),
            unit: Some(unit.to_string()),
            values: ColumnValues::F64(values.to_vec()),
        };
        Table {
            columns: vec![
                unit("value", &self.value, "currency"),
                Column {
                    name: "destination_idx".into(),
                    unit: None,
                    values: ColumnValues::I32(self.destination_idx.clone()),
                },
                unit("tonnes", &self.tonnes, "t"),
                unit("ore_tonnes", &self.ore_tonnes, "t"),
                unit("contained_metal", &self.contained_metal, "t"),
                unit("recovered_metal", &self.recovered_metal, "t"),
            ],
            crs: None,
            length_unit: None,
        }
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
    /// Index into the grade-array list. `None` for waste.
    grade_slot: Option<usize>,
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
    let n = grid.n_blocks();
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
    if grid.rotation[1] != 0.0 || grid.rotation[2] != 0.0 {
        return Err(MineplanningError::InvalidInput(format!(
            "depth costs need level benches; the grid rotation has dip {} and rake {}",
            grid.rotation[1], grid.rotation[2]
        )));
    }
    let volume = grid.cell_volume();
    let default_z = grid.top_centroid_z();

    let mut grade_names: Vec<String> = Vec::new();
    let mut eval_dests = Vec::with_capacity(econ.destinations.len());
    for (index, dest) in econ.destinations.iter().enumerate() {
        let grade_slot = match dest.kind {
            DestinationKind::Waste => None,
            DestinationKind::Process => {
                let name = dest.grade_attr.clone().ok_or_else(|| {
                    MineplanningError::InvalidInput(format!(
                        "process destination {} needs grade_attr",
                        dest.name
                    ))
                })?;
                if !grades.contains_key(&name) {
                    return Err(MineplanningError::InvalidInput(format!(
                        "grade attribute {name} is not on the block model"
                    )));
                }
                if let Some(pos) = grade_names.iter().position(|n| n == &name) {
                    Some(pos)
                } else {
                    grade_names.push(name);
                    Some(grade_names.len() - 1)
                }
            }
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

    let grade_cols: Vec<&[f64]> = grade_names
        .iter()
        .map(|name| grades[name].as_slice())
        .collect();

    for i in 0..n {
        let rho = density[i];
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
        if rho == 0.0 || rho.is_nan() {
            continue;
        }
        for (slot, col) in grade_cols.iter().enumerate() {
            let g = col[i];
            if !g.is_finite() || g < 0.0 {
                return Err(MineplanningError::InvalidInput(format!(
                    "grade {} at block {i} must be finite and >= 0 on a rock block",
                    grade_names[slot]
                )));
            }
        }
    }

    let mut rows = vec![Row::default(); n];
    rows.par_chunks_mut(CHUNK)
        .enumerate()
        .for_each(|(chunk, part)| {
            let base = chunk * CHUNK;
            for (k, row) in part.iter_mut().enumerate() {
                *row = value_block(
                    grid,
                    base + k,
                    density,
                    &grade_cols,
                    &eval_dests,
                    lambda,
                    volume,
                    default_z,
                );
            }
        });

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
    Ok(BlockValuation {
        value,
        destination_idx,
        tonnes,
        ore_tonnes,
        contained_metal,
        recovered_metal,
    })
}

fn value_block(
    grid: &BlockGrid,
    i: usize,
    density: &[f64],
    grades: &[&[f64]],
    dests: &[EvalDest],
    lambda: f64,
    volume: f64,
    default_z: f64,
) -> Row {
    let rho = density[i];
    if rho == 0.0 || rho.is_nan() {
        return Row {
            destination_idx: -1,
            ..Row::default()
        };
    }
    let tonnes = rho * volume;
    let (_ix, _iy, iz) = grid.ijk_of_node(i);
    let z = grid.centroid_z(iz);
    let mut best_f = f64::NEG_INFINITY;
    let mut best: Option<&EvalDest> = None;
    let mut best_grade = 0.0;
    for dest in dests {
        let z_ref = dest.reference_z.unwrap_or(default_z);
        let mining = dest.mining + dest.depth * (z_ref - z).max(0.0);
        let (f, grade) = match dest.kind {
            DestinationKind::Waste => (-tonnes * mining, 0.0),
            DestinationKind::Process => {
                let grade = grades[dest.grade_slot.expect("process dest has a grade")][i];
                let revenue =
                    tonnes * (grade * dest.scale) * dest.recovery * (dest.price - dest.selling);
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
}
