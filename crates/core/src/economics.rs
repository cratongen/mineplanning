use std::collections::BTreeMap;

use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::error::{MineplanningError, from_json_str, to_json_string};
use crate::grid::{BlockGrid, Layout, SubBlocks};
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

    /// Marginal cut-off of a process destination against this model's cheapest
    /// waste destination. `revenue_factor` `None` uses the factor stored on the model.
    /// `None` when the destination or any waste destination reads revenue or cost
    /// from block attributes.
    pub fn marginal_cutoff(
        &self,
        name: &str,
        revenue_factor: Option<f64>,
    ) -> Result<Option<f64>, MineplanningError> {
        let waste = self.waste()?;
        let dest = self.destination(name)?;
        let lambda = self.lambda(revenue_factor)?;
        if self
            .destinations
            .iter()
            .any(|d| d.kind == DestinationKind::Waste && d.has_value_attrs())
        {
            return Ok(None);
        }
        Ok(dest.cutoff(lambda, dest.unit_cost() - waste.unit_cost()))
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
            .filter(|d| d.kind == DestinationKind::Waste)
            .min_by(|a, b| a.unit_cost().total_cmp(&b.unit_cost()))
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
            Column::f64("contained_metal", None, self.contained_metal.clone()),
            Column::f64("recovered_metal", None, self.recovered_metal.clone()),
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
    /// Constant mining + processing cost per tonne.
    unit_cost: f64,
    depth: f64,
    /// Resolved reference elevation (`dest.reference_z.unwrap_or(default_z)`).
    z_ref: f64,
    /// Precomputed `scale * recovery * (price - selling)`.
    scale_rec_net: f64,
    /// Precomputed `lambda * scale * recovery * (price - selling)`.
    rev_coeff: f64,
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
    #[inline]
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

#[inline]
fn alloc_valuation(n: usize) -> BlockValuation {
    // Zero-initialized Vecs defer physical page commit until each rayon worker
    // writes its own CHUNK slice (parallel OS first-touch on Windows and Linux).
    BlockValuation {
        value: vec![0.0; n],
        destination_idx: vec![0; n],
        tonnes: vec![0.0; n],
        ore_tonnes: vec![0.0; n],
        contained_metal: vec![0.0; n],
        recovered_metal: vec![0.0; n],
    }
}

#[inline]
fn min_indexed_err<K: Ord>(
    a: Option<(K, MineplanningError)>,
    b: Option<(K, MineplanningError)>,
) -> Option<(K, MineplanningError)> {
    match (a, b) {
        (None, x) | (x, None) => x,
        (Some(ea), Some(eb)) => Some(if ea.0 <= eb.0 { ea } else { eb }),
    }
}

#[inline]
fn use_avx2_fma() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

#[inline]
fn find_grade<'a>(grades: &[(&str, &'a [f64])], name: &str) -> Option<&'a [f64]> {
    grades
        .iter()
        .find(|&&(k, _)| k == name)
        .map(|&(_, col)| col)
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
    let grade_slices: Vec<(&str, &[f64])> = grades
        .iter()
        .map(|(k, v)| (k.as_str(), v.as_slice()))
        .collect();
    evaluate_economics_slices(grid, econ, density, &grade_slices, revenue_factor)
}

/// Zero-copy slice version of [`evaluate_economics`].
pub fn evaluate_economics_slices(
    grid: &BlockGrid,
    econ: &EconomicModel,
    density: &[f64],
    grades: &[(&str, &[f64])],
    revenue_factor: Option<f64>,
) -> Result<BlockValuation, MineplanningError> {
    let n = grid.n_blocks();
    if density.len() != n {
        return Err(MineplanningError::InvalidInput(format!(
            "density length {} does not match the block count {n}",
            density.len()
        )));
    }
    for &(name, values) in grades {
        if values.len() != n {
            return Err(MineplanningError::InvalidInput(format!(
                "grade {name} length {} does not match the block count {n}",
                values.len()
            )));
        }
    }
    let lambda = econ.lambda(revenue_factor)?;
    let default_z = grid.top_centroid_z();
    let (eval_dests, attributes) = routing(grid, econ, lambda, default_z, |name| {
        find_grade(grades, name).is_some()
    })?;
    let grade_cols: Vec<&[f64]> = attributes
        .iter()
        .map(|a| find_grade(grades, &a.name).expect("attribute checked in routing"))
        .collect();

    let volume = grid.cell_volume();
    let any_depth_cost = eval_dests.iter().any(|d| d.depth != 0.0);
    let has_value_attrs = eval_dests
        .iter()
        .any(|d| d.revenue_slot.is_some() || d.cost_slot.is_some());

    let mut out = alloc_valuation(n);

    if !any_depth_cost && !has_value_attrs {
        let avx2 = use_avx2_fma();
        let first_err = out
            .value
            .par_chunks_mut(CHUNK)
            .zip(out.destination_idx.par_chunks_mut(CHUNK))
            .zip(out.tonnes.par_chunks_mut(CHUNK))
            .zip(out.ore_tonnes.par_chunks_mut(CHUNK))
            .zip(out.contained_metal.par_chunks_mut(CHUNK))
            .zip(out.recovered_metal.par_chunks_mut(CHUNK))
            .enumerate()
            .map(
                |(chunk, (((((val_c, dest_c), ton_c), ore_c), cont_c), rec_c))| {
                    let base = chunk * CHUNK;
                    #[cfg(target_arch = "x86_64")]
                    if avx2 {
                        // SAFETY: guarded by runtime AVX2 + FMA feature detection.
                        return unsafe {
                            eval_chunk_avx2_fma(
                                base,
                                density,
                                &grade_cols,
                                &attributes,
                                &eval_dests,
                                volume,
                                val_c,
                                dest_c,
                                ton_c,
                                ore_c,
                                cont_c,
                                rec_c,
                            )
                        };
                    }
                    let _ = avx2;
                    eval_chunk_fast_scalar(
                        base,
                        density,
                        &grade_cols,
                        &attributes,
                        &eval_dests,
                        volume,
                        val_c,
                        dest_c,
                        ton_c,
                        ore_c,
                        cont_c,
                        rec_c,
                    )
                },
            )
            .reduce(|| None, min_indexed_err);
        if let Some((_, err)) = first_err {
            return Err(err);
        }
        return Ok(out);
    }

    let is_regular = grid.layout == Layout::Regular;
    let slice_len = (grid.nx() as usize) * (grid.ny() as usize);

    let first_err = out
        .value
        .par_chunks_mut(CHUNK)
        .zip(out.destination_idx.par_chunks_mut(CHUNK))
        .zip(out.tonnes.par_chunks_mut(CHUNK))
        .zip(out.ore_tonnes.par_chunks_mut(CHUNK))
        .zip(out.contained_metal.par_chunks_mut(CHUNK))
        .zip(out.recovered_metal.par_chunks_mut(CHUNK))
        .enumerate()
        .map(
            |(chunk, (((((val_c, dest_c), ton_c), ore_c), cont_c), rec_c))| {
                let base = chunk * CHUNK;
                let len = val_c.len();
                if !any_depth_cost {
                    for k in 0..len {
                        let i = base + k;
                        let rho = match check_density(density[i], i) {
                            Ok(r) => r,
                            Err(e) => return Some((i, e)),
                        };
                        if is_air_density(rho) {
                            dest_c[k] = -1;
                            continue;
                        }
                        for (slot, col) in grade_cols.iter().enumerate() {
                            if let Err(e) = attributes[slot].check(col[i], i) {
                                return Some((i, e));
                            }
                        }
                        let tonnes = rho * volume;
                        let (v, d_idx, ore, cont, rec) = route_general(
                            tonnes,
                            |slot| grade_cols[slot][i],
                            &eval_dests,
                            lambda,
                            0.0,
                            false,
                        );
                        val_c[k] = v;
                        dest_c[k] = d_idx;
                        ton_c[k] = tonnes;
                        ore_c[k] = ore;
                        cont_c[k] = cont;
                        rec_c[k] = rec;
                    }
                } else if is_regular {
                    let mut iz = (base / slice_len) as u32;
                    let mut rem = slice_len - (base % slice_len);
                    let mut z = grid.centroid_z(iz);
                    for k in 0..len {
                        let i = base + k;
                        let cur_z = z;
                        rem -= 1;
                        if rem == 0 {
                            iz += 1;
                            rem = slice_len;
                            z = grid.centroid_z(iz);
                        }
                        let rho = match check_density(density[i], i) {
                            Ok(r) => r,
                            Err(e) => return Some((i, e)),
                        };
                        if is_air_density(rho) {
                            dest_c[k] = -1;
                            continue;
                        }
                        for (slot, col) in grade_cols.iter().enumerate() {
                            if let Err(e) = attributes[slot].check(col[i], i) {
                                return Some((i, e));
                            }
                        }
                        let tonnes = rho * volume;
                        let (v, d_idx, ore, cont, rec) = route_general(
                            tonnes,
                            |slot| grade_cols[slot][i],
                            &eval_dests,
                            lambda,
                            cur_z,
                            true,
                        );
                        val_c[k] = v;
                        dest_c[k] = d_idx;
                        ton_c[k] = tonnes;
                        ore_c[k] = ore;
                        cont_c[k] = cont;
                        rec_c[k] = rec;
                    }
                } else {
                    for k in 0..len {
                        let i = base + k;
                        let rho = match check_density(density[i], i) {
                            Ok(r) => r,
                            Err(e) => return Some((i, e)),
                        };
                        if is_air_density(rho) {
                            dest_c[k] = -1;
                            continue;
                        }
                        for (slot, col) in grade_cols.iter().enumerate() {
                            if let Err(e) = attributes[slot].check(col[i], i) {
                                return Some((i, e));
                            }
                        }
                        let tonnes = rho * volume;
                        let cur_z = grid.centroid_z(grid.ijk_of_node(i).2);
                        let (v, d_idx, ore, cont, rec) = route_general(
                            tonnes,
                            |slot| grade_cols[slot][i],
                            &eval_dests,
                            lambda,
                            cur_z,
                            true,
                        );
                        val_c[k] = v;
                        dest_c[k] = d_idx;
                        ton_c[k] = tonnes;
                        ore_c[k] = ore;
                        cont_c[k] = cont;
                        rec_c[k] = rec;
                    }
                }
                None
            },
        )
        .reduce(|| None, min_indexed_err);

    if let Some((_, err)) = first_err {
        return Err(err);
    }
    Ok(out)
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
    let grade_slices: Vec<(&str, &[f64])> = grades
        .iter()
        .map(|(k, v)| (k.as_str(), v.as_slice()))
        .collect();
    evaluate_subblock_economics_slices(grid, subs, econ, density, &grade_slices, revenue_factor)
}

/// Zero-copy slice version of [`evaluate_subblock_economics`].
pub fn evaluate_subblock_economics_slices(
    grid: &BlockGrid,
    subs: &SubBlocks,
    econ: &EconomicModel,
    density: &[f64],
    grades: &[(&str, &[f64])],
    revenue_factor: Option<f64>,
) -> Result<BlockValuation, MineplanningError> {
    let n = subs.len();
    if density.len() != n {
        return Err(MineplanningError::InvalidInput(format!(
            "density length {} does not match the block count {n}",
            density.len()
        )));
    }
    for &(name, values) in grades {
        if values.len() != n {
            return Err(MineplanningError::InvalidInput(format!(
                "grade {name} length {} does not match the block count {n}",
                values.len()
            )));
        }
    }
    let lambda = econ.lambda(revenue_factor)?;
    let default_z = grid.top_centroid_z();
    let (eval_dests, attributes) = routing(grid, econ, lambda, default_z, |name| {
        find_grade(grades, name).is_some()
    })?;
    let grade_cols: Vec<&[f64]> = attributes
        .iter()
        .map(|a| find_grade(grades, &a.name).expect("attribute checked in routing"))
        .collect();

    let any_depth_cost = eval_dests.iter().any(|d| d.depth != 0.0);
    let has_value_attrs = eval_dests
        .iter()
        .any(|d| d.revenue_slot.is_some() || d.cost_slot.is_some());
    let avx2 = !any_depth_cost && !has_value_attrs && use_avx2_fma();

    let mut out = alloc_valuation(n);
    let first_err = out
        .value
        .par_chunks_mut(CHUNK)
        .zip(out.destination_idx.par_chunks_mut(CHUNK))
        .zip(out.tonnes.par_chunks_mut(CHUNK))
        .zip(out.ore_tonnes.par_chunks_mut(CHUNK))
        .zip(out.contained_metal.par_chunks_mut(CHUNK))
        .zip(out.recovered_metal.par_chunks_mut(CHUNK))
        .enumerate()
        .map(
            |(chunk, (((((val_c, dest_c), ton_c), ore_c), cont_c), rec_c))| {
                let base = chunk * CHUNK;
                let len = val_c.len();
                #[cfg(target_arch = "x86_64")]
                if avx2 {
                    // SAFETY: guarded by runtime AVX2 + FMA feature detection.
                    return unsafe {
                        eval_subblock_chunk_fast_fma(
                            grid,
                            subs,
                            base,
                            density,
                            &grade_cols,
                            &attributes,
                            &eval_dests,
                            val_c,
                            dest_c,
                            ton_c,
                            ore_c,
                            cont_c,
                            rec_c,
                        )
                    };
                }
                let _ = avx2;
                for k in 0..len {
                    let i = base + k;
                    let rho = match check_density(density[i], i) {
                        Ok(r) => r,
                        Err(e) => return Some((i, e)),
                    };
                    if is_air_density(rho) {
                        dest_c[k] = -1;
                        continue;
                    }
                    for (slot, col) in grade_cols.iter().enumerate() {
                        if let Err(e) = attributes[slot].check(col[i], i) {
                            return Some((i, e));
                        }
                    }
                    let tonnes = rho * subs.volume(grid, i);
                    let (v, d_idx, ore, cont, rec) = if !any_depth_cost && !has_value_attrs {
                        route_fast_scalar(tonnes, |slot| grade_cols[slot][i], &eval_dests)
                    } else {
                        let z = if any_depth_cost {
                            subs.centroid_z(grid, i)
                        } else {
                            0.0
                        };
                        route_general(
                            tonnes,
                            |slot| grade_cols[slot][i],
                            &eval_dests,
                            lambda,
                            z,
                            any_depth_cost,
                        )
                    };
                    val_c[k] = v;
                    dest_c[k] = d_idx;
                    ton_c[k] = tonnes;
                    ore_c[k] = ore;
                    cont_c[k] = cont;
                    rec_c[k] = rec;
                }
                None
            },
        )
        .reduce(|| None, min_indexed_err);

    if let Some((_, err)) = first_err {
        return Err(err);
    }
    Ok(out)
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
        let grade_slices: Vec<(&str, &[f64])> = self
            .grades
            .iter()
            .map(|(k, v)| (k.as_str(), v.as_slice()))
            .collect();
        validate_scenario_probabilities(
            self.density,
            &grade_slices,
            self.n_scenarios,
            self.probabilities,
            n_blocks,
        )
    }
}

fn validate_scenario_probabilities(
    density: &[f64],
    grades: &[(&str, &[f64])],
    n_scenarios: usize,
    probabilities: Option<&[f64]>,
    n_blocks: usize,
) -> Result<Vec<f64>, MineplanningError> {
    let s = n_scenarios;
    if s == 0 {
        return Err(MineplanningError::InvalidInput(
            "n_scenarios must be at least 1".into(),
        ));
    }
    scenario_stride(density.len(), n_blocks, s, "density")?;
    for &(name, values) in grades {
        scenario_stride(values.len(), n_blocks, s, &format!("grade {name}"))?;
    }
    match probabilities {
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

fn scenario_stride(len: usize, n: usize, s: usize, what: &str) -> Result<usize, MineplanningError> {
    if len == n {
        Ok(0)
    } else if len == n * s {
        Ok(s)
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
    any_depth_cost: bool,
    has_value_attrs: bool,
}

impl<'a> ScenarioPlan<'a> {
    fn build(
        grid: &BlockGrid,
        econ: &EconomicModel,
        density: &[f64],
        grades: &[(&str, &'a [f64])],
        n_scenarios: usize,
        revenue_factor: Option<f64>,
    ) -> Result<Self, MineplanningError> {
        let (n, s) = (grid.n_blocks(), n_scenarios);
        let rho_stride = scenario_stride(density.len(), n, s, "density")?;
        let lambda = econ.lambda(revenue_factor)?;
        let default_z = grid.top_centroid_z();
        let (eval_dests, attributes) = routing(grid, econ, lambda, default_z, |name| {
            find_grade(grades, name).is_some()
        })?;
        let mut grade_cols = Vec::with_capacity(attributes.len());
        for Attribute { name, .. } in &attributes {
            let col = find_grade(grades, name).expect("attribute checked in routing");
            grade_cols.push((
                col,
                scenario_stride(col.len(), n, s, &format!("grade {name}"))?,
            ));
        }
        let any_depth_cost = eval_dests.iter().any(|d| d.depth != 0.0);
        let has_value_attrs = eval_dests
            .iter()
            .any(|d| d.revenue_slot.is_some() || d.cost_slot.is_some());
        Ok(Self {
            rho_stride,
            lambda,
            eval_dests,
            attributes,
            grade_cols,
            any_depth_cost,
            has_value_attrs,
        })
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
    let grade_slices: Vec<(&str, &[f64])> = attrs
        .grades
        .iter()
        .map(|(name, values)| (name.as_str(), values.as_slice()))
        .collect();
    evaluate_realisation_economics_slices(
        grid,
        econ,
        attrs.density,
        &grade_slices,
        attrs.n_scenarios,
        k,
        revenue_factor,
    )
}

/// Zero-copy slice version of [`evaluate_realisation_economics`].
pub fn evaluate_realisation_economics_slices(
    grid: &BlockGrid,
    econ: &EconomicModel,
    density: &[f64],
    grades: &[(&str, &[f64])],
    n_scenarios: usize,
    k: usize,
    revenue_factor: Option<f64>,
) -> Result<BlockValuation, MineplanningError> {
    let (n, s) = (grid.n_blocks(), n_scenarios);
    if k >= s {
        return Err(MineplanningError::InvalidInput(format!(
            "realisation {k} is out of range for {s} realisations"
        )));
    }
    let plan = ScenarioPlan::build(grid, econ, density, grades, n_scenarios, revenue_factor)?;
    let volume = grid.cell_volume();
    let is_regular = grid.layout == Layout::Regular;
    let slice_len = (grid.nx() as usize) * (grid.ny() as usize);
    let fast_path = !plan.any_depth_cost && !plan.has_value_attrs;
    let avx2 = fast_path && use_avx2_fma();

    let mut out = alloc_valuation(n);
    let first_err = out
        .value
        .par_chunks_mut(CHUNK)
        .zip(out.destination_idx.par_chunks_mut(CHUNK))
        .zip(out.tonnes.par_chunks_mut(CHUNK))
        .zip(out.ore_tonnes.par_chunks_mut(CHUNK))
        .zip(out.contained_metal.par_chunks_mut(CHUNK))
        .zip(out.recovered_metal.par_chunks_mut(CHUNK))
        .enumerate()
        .map(
            |(chunk, (((((val_c, dest_c), ton_c), ore_c), cont_c), rec_c))| {
                let base = chunk * CHUNK;
                let len = val_c.len();
                if fast_path {
                    #[cfg(target_arch = "x86_64")]
                    if avx2 {
                        // SAFETY: guarded by runtime AVX2 + FMA feature detection.
                        return unsafe {
                            eval_realisation_chunk_fast_fma(
                                base, density, &plan, k, volume, val_c, dest_c, ton_c, ore_c,
                                cont_c, rec_c,
                            )
                        };
                    }
                    let _ = avx2;
                    for j in 0..len {
                        let i = base + j;
                        let rho =
                            match check_density(density[scenario_at(plan.rho_stride, i, k)], i) {
                                Ok(r) => r,
                                Err(e) => return Some((i, e)),
                            };
                        if is_air_density(rho) {
                            dest_c[j] = -1;
                            continue;
                        }
                        for (slot, &(col, st)) in plan.grade_cols.iter().enumerate() {
                            if let Err(e) =
                                plan.attributes[slot].check(col[scenario_at(st, i, k)], i)
                            {
                                return Some((i, e));
                            }
                        }
                        let tonnes = rho * volume;
                        let (v, d_idx, ore, cont, rec) = route_fast_scalar(
                            tonnes,
                            |slot| {
                                let (col, st) = plan.grade_cols[slot];
                                col[scenario_at(st, i, k)]
                            },
                            &plan.eval_dests,
                        );
                        val_c[j] = v;
                        dest_c[j] = d_idx;
                        ton_c[j] = tonnes;
                        ore_c[j] = ore;
                        cont_c[j] = cont;
                        rec_c[j] = rec;
                    }
                    return None;
                }

                let mut iz = if plan.any_depth_cost && is_regular {
                    (base / slice_len) as u32
                } else {
                    0
                };
                let mut rem = if plan.any_depth_cost && is_regular {
                    slice_len - (base % slice_len)
                } else {
                    0
                };
                let mut z = if plan.any_depth_cost && is_regular {
                    grid.centroid_z(iz)
                } else {
                    0.0
                };

                for j in 0..len {
                    let i = base + j;
                    let cur_z = if !plan.any_depth_cost {
                        0.0
                    } else if is_regular {
                        let cz = z;
                        rem -= 1;
                        if rem == 0 {
                            iz += 1;
                            rem = slice_len;
                            z = grid.centroid_z(iz);
                        }
                        cz
                    } else {
                        grid.centroid_z(grid.ijk_of_node(i).2)
                    };
                    let rho = match check_density(density[scenario_at(plan.rho_stride, i, k)], i) {
                        Ok(r) => r,
                        Err(e) => return Some((i, e)),
                    };
                    if is_air_density(rho) {
                        dest_c[j] = -1;
                        continue;
                    }
                    for (slot, &(col, st)) in plan.grade_cols.iter().enumerate() {
                        if let Err(e) = plan.attributes[slot].check(col[scenario_at(st, i, k)], i) {
                            return Some((i, e));
                        }
                    }
                    let tonnes = rho * volume;
                    let (v, d_idx, ore, cont, rec) = route_general(
                        tonnes,
                        |slot| {
                            let (col, st) = plan.grade_cols[slot];
                            col[scenario_at(st, i, k)]
                        },
                        &plan.eval_dests,
                        plan.lambda,
                        cur_z,
                        plan.any_depth_cost,
                    );
                    val_c[j] = v;
                    dest_c[j] = d_idx;
                    ton_c[j] = tonnes;
                    ore_c[j] = ore;
                    cont_c[j] = cont;
                    rec_c[j] = rec;
                }
                None
            },
        )
        .reduce(|| None, min_indexed_err);

    if let Some((_, err)) = first_err {
        return Err(err);
    }
    Ok(out)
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
    let grade_slices: Vec<(&str, &[f64])> = attrs
        .grades
        .iter()
        .map(|(name, values)| (name.as_str(), values.as_slice()))
        .collect();
    evaluate_expected_economics_slices(
        grid,
        econ,
        attrs.density,
        &grade_slices,
        attrs.n_scenarios,
        attrs.probabilities,
        revenue_factor,
    )
}

/// Zero-copy slice version of [`evaluate_expected_economics`].
pub fn evaluate_expected_economics_slices(
    grid: &BlockGrid,
    econ: &EconomicModel,
    density: &[f64],
    grades: &[(&str, &[f64])],
    n_scenarios: usize,
    probabilities: Option<&[f64]>,
    revenue_factor: Option<f64>,
) -> Result<BlockValuation, MineplanningError> {
    let n = grid.n_blocks();
    let probs = validate_scenario_probabilities(density, grades, n_scenarios, probabilities, n)?;
    let plan = ScenarioPlan::build(grid, econ, density, grades, n_scenarios, revenue_factor)?;
    let volume = grid.cell_volume();
    let n_dest = econ.destinations.len();
    let prob_sum: f64 = probs.iter().sum();
    let is_regular = grid.layout == Layout::Regular;
    let slice_len = (grid.nx() as usize) * (grid.ny() as usize);
    let fast_no_depth = !plan.any_depth_cost && !plan.has_value_attrs;

    let mut out = alloc_valuation(n);
    let first_err = out
        .value
        .par_chunks_mut(CHUNK)
        .zip(out.destination_idx.par_chunks_mut(CHUNK))
        .zip(out.tonnes.par_chunks_mut(CHUNK))
        .zip(out.ore_tonnes.par_chunks_mut(CHUNK))
        .zip(out.contained_metal.par_chunks_mut(CHUNK))
        .zip(out.recovered_metal.par_chunks_mut(CHUNK))
        .enumerate()
        .map(
            |(chunk, (((((val_c, dest_c), ton_c), ore_c), cont_c), rec_c))| -> Option<((usize, usize), MineplanningError)> {
                let base = chunk * CHUNK;
                let len = val_c.len();
                let mut stack_mass = [0.0_f64; 16];
                let mut heap_mass = if n_dest > 16 {
                    vec![0.0_f64; n_dest]
                } else {
                    Vec::new()
                };
                let mass: &mut [f64] = if n_dest <= 16 {
                    &mut stack_mass[..n_dest]
                } else {
                    &mut heap_mass
                };

                let mut stack_depth = [0.0_f64; 16];
                let mut heap_depth = if plan.any_depth_cost && n_dest > 16 {
                    vec![0.0_f64; n_dest]
                } else {
                    Vec::new()
                };
                let depth_adj: &mut [f64] = if !plan.any_depth_cost {
                    &mut []
                } else if n_dest <= 16 {
                    &mut stack_depth[..n_dest]
                } else {
                    &mut heap_depth
                };

                let mut iz = if plan.any_depth_cost && is_regular {
                    (base / slice_len) as u32
                } else {
                    0
                };
                let mut rem = if plan.any_depth_cost && is_regular {
                    slice_len - (base % slice_len)
                } else {
                    0
                };
                let mut z = if plan.any_depth_cost && is_regular {
                    grid.centroid_z(iz)
                } else {
                    0.0
                };

                if plan.rho_stride == 0 {
                    for j in 0..len {
                        let i = base + j;
                        let cur_z = if !plan.any_depth_cost {
                            0.0
                        } else if is_regular {
                            let cz = z;
                            rem -= 1;
                            if rem == 0 {
                                iz += 1;
                                rem = slice_len;
                                z = grid.centroid_z(iz);
                            }
                            cz
                        } else {
                            grid.centroid_z(grid.ijk_of_node(i).2)
                        };
                        let rho = match check_density(density[i], i) {
                            Ok(r) => r,
                            Err(e) => return Some(((i, 0), e)),
                        };
                        if is_air_density(rho) {
                            dest_c[j] = -1;
                            continue;
                        }
                        let tonnes = rho * volume;
                        if plan.any_depth_cost {
                            for (d_pos, d) in plan.eval_dests.iter().enumerate() {
                                depth_adj[d_pos] = if d.depth != 0.0 {
                                    d.depth * (d.z_ref - cur_z).max(0.0)
                                } else {
                                    0.0
                                };
                            }
                        }
                        mass.fill(0.0);
                        let mut acc_val = 0.0;
                        let mut acc_ore = 0.0;
                        let mut acc_cont = 0.0;
                        let mut acc_rec = 0.0;
                        for (k, &p) in probs.iter().enumerate() {
                            for (slot, &(col, st)) in plan.grade_cols.iter().enumerate() {
                                if let Err(e) =
                                    plan.attributes[slot].check(col[scenario_at(st, i, k)], i)
                                {
                                    return Some(((i, k), e));
                                }
                            }
                            let (v, d_idx, ore, cont, rec) = if fast_no_depth {
                                route_fast_scalar(
                                    tonnes,
                                    |slot| {
                                        let (col, st) = plan.grade_cols[slot];
                                        col[scenario_at(st, i, k)]
                                    },
                                    &plan.eval_dests,
                                )
                            } else {
                                route_general_precomputed_depth(
                                    tonnes,
                                    |slot| {
                                        let (col, st) = plan.grade_cols[slot];
                                        col[scenario_at(st, i, k)]
                                    },
                                    &plan.eval_dests,
                                    plan.lambda,
                                    depth_adj,
                                )
                            };
                            acc_val += p * v;
                            acc_ore += p * ore;
                            acc_cont += p * cont;
                            acc_rec += p * rec;
                            mass[d_idx as usize] += p;
                        }
                        let mut modal = -1i32;
                        let mut best = 0.0;
                        for d in &plan.eval_dests {
                            if mass[d.index] > best {
                                best = mass[d.index];
                                modal = d.index as i32;
                            }
                        }
                        val_c[j] = acc_val;
                        dest_c[j] = modal;
                        ton_c[j] = prob_sum * tonnes;
                        ore_c[j] = acc_ore;
                        cont_c[j] = acc_cont;
                        rec_c[j] = acc_rec;
                    }
                } else {
                    for j in 0..len {
                        let i = base + j;
                        let cur_z = if !plan.any_depth_cost {
                            0.0
                        } else if is_regular {
                            let cz = z;
                            rem -= 1;
                            if rem == 0 {
                                iz += 1;
                                rem = slice_len;
                                z = grid.centroid_z(iz);
                            }
                            cz
                        } else {
                            grid.centroid_z(grid.ijk_of_node(i).2)
                        };
                        if plan.any_depth_cost {
                            for (d_pos, d) in plan.eval_dests.iter().enumerate() {
                                depth_adj[d_pos] = if d.depth != 0.0 {
                                    d.depth * (d.z_ref - cur_z).max(0.0)
                                } else {
                                    0.0
                                };
                            }
                        }
                        mass.fill(0.0);
                        let mut acc_val = 0.0;
                        let mut acc_ton = 0.0;
                        let mut acc_ore = 0.0;
                        let mut acc_cont = 0.0;
                        let mut acc_rec = 0.0;
                        let rho_row = i * plan.rho_stride;
                        for (k, &p) in probs.iter().enumerate() {
                            let rho = match check_density(density[rho_row + k], i) {
                                Ok(r) => r,
                                Err(e) => return Some(((i, k), e)),
                            };
                            if is_air_density(rho) {
                                continue;
                            }
                            for (slot, &(col, st)) in plan.grade_cols.iter().enumerate() {
                                if let Err(e) =
                                    plan.attributes[slot].check(col[scenario_at(st, i, k)], i)
                                {
                                    return Some(((i, k), e));
                                }
                            }
                            let tonnes = rho * volume;
                            let (v, d_idx, ore, cont, rec) = if fast_no_depth {
                                route_fast_scalar(
                                    tonnes,
                                    |slot| {
                                        let (col, st) = plan.grade_cols[slot];
                                        col[scenario_at(st, i, k)]
                                    },
                                    &plan.eval_dests,
                                )
                            } else {
                                route_general_precomputed_depth(
                                    tonnes,
                                    |slot| {
                                        let (col, st) = plan.grade_cols[slot];
                                        col[scenario_at(st, i, k)]
                                    },
                                    &plan.eval_dests,
                                    plan.lambda,
                                    depth_adj,
                                )
                            };
                            acc_val += p * v;
                            acc_ton += p * tonnes;
                            acc_ore += p * ore;
                            acc_cont += p * cont;
                            acc_rec += p * rec;
                            mass[d_idx as usize] += p;
                        }
                        let mut modal = -1i32;
                        let mut best = 0.0;
                        for d in &plan.eval_dests {
                            if mass[d.index] > best {
                                best = mass[d.index];
                                modal = d.index as i32;
                            }
                        }
                        val_c[j] = acc_val;
                        dest_c[j] = modal;
                        ton_c[j] = acc_ton;
                        ore_c[j] = acc_ore;
                        cont_c[j] = acc_cont;
                        rec_c[j] = acc_rec;
                    }
                }
                None
            },
        )
        .reduce(|| None, min_indexed_err);

    if let Some((_, err)) = first_err {
        return Err(err);
    }
    Ok(out)
}

#[inline]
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

#[inline]
pub fn is_air_density(rho: f64) -> bool {
    rho == 0.0 || rho.is_nan()
}

/// Destinations in routing order (waste first, then ascending constant mining plus processing
/// cost, then the caller's order) and the block attributes they read.
fn routing(
    grid: &BlockGrid,
    econ: &EconomicModel,
    lambda: f64,
    default_z: f64,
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
        let scale_rec_net = dest.grade_scale * dest.recovery * (dest.price - dest.selling_cost);
        eval_dests.push(EvalDest {
            index,
            kind: dest.kind,
            unit_cost: dest.unit_cost(),
            depth: dest.depth_cost_per_t_m,
            z_ref: dest.reference_z.unwrap_or(default_z),
            scale_rec_net,
            rev_coeff: lambda * scale_rec_net,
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

#[inline]
fn route_fast_scalar(
    tonnes: f64,
    attribute: impl Fn(usize) -> f64,
    dests: &[EvalDest],
) -> (f64, i32, f64, f64, f64) {
    let mut best_f = f64::NEG_INFINITY;
    let mut best_pos = 0usize;
    let mut best_grade = 0.0;
    let mut has_best = false;
    for (pos, dest) in dests.iter().enumerate() {
        let (f, grade) = match dest.kind {
            DestinationKind::Waste => (tonnes * (-dest.unit_cost), 0.0),
            DestinationKind::Process => {
                let grade = attribute(dest.grade_slot.expect("process dest has a grade"));
                (tonnes * (grade * dest.rev_coeff - dest.unit_cost), grade)
            }
        };
        let replace = !has_best || f > best_f + TIE_EPS * 1.0_f64.max(best_f.abs());
        if replace {
            best_f = f;
            best_pos = pos;
            best_grade = grade;
            has_best = true;
        }
    }
    let dest = &dests[best_pos];
    if dest.kind == DestinationKind::Process {
        let contained = (tonnes * best_grade) * dest.scale;
        (
            best_f,
            dest.index as i32,
            tonnes,
            contained,
            dest.recovery * contained,
        )
    } else {
        (best_f, dest.index as i32, 0.0, 0.0, 0.0)
    }
}

#[inline]
fn route_general(
    tonnes: f64,
    attribute: impl Fn(usize) -> f64,
    dests: &[EvalDest],
    lambda: f64,
    z: f64,
    any_depth_cost: bool,
) -> (f64, i32, f64, f64, f64) {
    let mut best_f = f64::NEG_INFINITY;
    let mut best_pos = 0usize;
    let mut best_grade = 0.0;
    let mut has_best = false;
    for (pos, dest) in dests.iter().enumerate() {
        let depth_adj = if any_depth_cost && dest.depth != 0.0 {
            dest.depth * (dest.z_ref - z).max(0.0)
        } else {
            0.0
        };
        let cost_extra = dest.cost_slot.map_or(0.0, &attribute);
        let (f, grade) = match dest.kind {
            DestinationKind::Waste => {
                let cost = dest.unit_cost + depth_adj + cost_extra;
                (-tonnes * cost, 0.0)
            }
            DestinationKind::Process => {
                let grade = attribute(dest.grade_slot.expect("process dest has a grade"));
                let rev_extra = dest.revenue_slot.map_or(0.0, &attribute);
                let revenue = tonnes * (grade * dest.scale_rec_net) + tonnes * rev_extra;
                let cost = tonnes * (dest.unit_cost + depth_adj + cost_extra);
                (lambda * revenue - cost, grade)
            }
        };
        let replace = !has_best || f > best_f + TIE_EPS * 1.0_f64.max(best_f.abs());
        if replace {
            best_f = f;
            best_pos = pos;
            best_grade = grade;
            has_best = true;
        }
    }
    let dest = &dests[best_pos];
    if dest.kind == DestinationKind::Process {
        let contained = (tonnes * best_grade) * dest.scale;
        (
            best_f,
            dest.index as i32,
            tonnes,
            contained,
            dest.recovery * contained,
        )
    } else {
        (best_f, dest.index as i32, 0.0, 0.0, 0.0)
    }
}

#[inline]
fn route_general_precomputed_depth(
    tonnes: f64,
    attribute: impl Fn(usize) -> f64,
    dests: &[EvalDest],
    lambda: f64,
    depth_adj: &[f64],
) -> (f64, i32, f64, f64, f64) {
    let mut best_f = f64::NEG_INFINITY;
    let mut best_pos = 0usize;
    let mut best_grade = 0.0;
    let mut has_best = false;
    let use_depth = !depth_adj.is_empty();
    for (pos, dest) in dests.iter().enumerate() {
        let d_adj = if use_depth { depth_adj[pos] } else { 0.0 };
        let cost_extra = dest.cost_slot.map_or(0.0, &attribute);
        let (f, grade) = match dest.kind {
            DestinationKind::Waste => {
                let cost = dest.unit_cost + d_adj + cost_extra;
                (-tonnes * cost, 0.0)
            }
            DestinationKind::Process => {
                let grade = attribute(dest.grade_slot.expect("process dest has a grade"));
                let rev_extra = dest.revenue_slot.map_or(0.0, &attribute);
                let revenue = tonnes * (grade * dest.scale_rec_net) + tonnes * rev_extra;
                let cost = tonnes * (dest.unit_cost + d_adj + cost_extra);
                (lambda * revenue - cost, grade)
            }
        };
        let replace = !has_best || f > best_f + TIE_EPS * 1.0_f64.max(best_f.abs());
        if replace {
            best_f = f;
            best_pos = pos;
            best_grade = grade;
            has_best = true;
        }
    }
    let dest = &dests[best_pos];
    if dest.kind == DestinationKind::Process {
        let contained = (tonnes * best_grade) * dest.scale;
        (
            best_f,
            dest.index as i32,
            tonnes,
            contained,
            dest.recovery * contained,
        )
    } else {
        (best_f, dest.index as i32, 0.0, 0.0, 0.0)
    }
}

fn eval_chunk_fast_scalar(
    base: usize,
    density: &[f64],
    grade_cols: &[&[f64]],
    attributes: &[Attribute],
    eval_dests: &[EvalDest],
    volume: f64,
    val_c: &mut [f64],
    dest_c: &mut [i32],
    ton_c: &mut [f64],
    ore_c: &mut [f64],
    cont_c: &mut [f64],
    rec_c: &mut [f64],
) -> Option<(usize, MineplanningError)> {
    let len = val_c.len();
    for k in 0..len {
        let i = base + k;
        let rho = match check_density(density[i], i) {
            Ok(r) => r,
            Err(e) => return Some((i, e)),
        };
        if is_air_density(rho) {
            dest_c[k] = -1;
            continue;
        }
        for (slot, col) in grade_cols.iter().enumerate() {
            if let Err(e) = attributes[slot].check(col[i], i) {
                return Some((i, e));
            }
        }
        let tonnes = rho * volume;
        let (v, d_idx, ore, cont, rec) =
            route_fast_scalar(tonnes, |slot| grade_cols[slot][i], eval_dests);
        val_c[k] = v;
        dest_c[k] = d_idx;
        ton_c[k] = tonnes;
        ore_c[k] = ore;
        cont_c[k] = cont;
        rec_c[k] = rec;
    }
    None
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn route_fast_fma(
    tonnes: f64,
    attribute: impl Fn(usize) -> f64,
    dests: &[EvalDest],
) -> (f64, i32, f64, f64, f64) {
    let mut best_f = f64::NEG_INFINITY;
    let mut best_pos = 0usize;
    let mut best_grade = 0.0;
    let mut has_best = false;
    for (pos, dest) in dests.iter().enumerate() {
        let (f, grade) = match dest.kind {
            DestinationKind::Waste => (tonnes * (-dest.unit_cost), 0.0),
            DestinationKind::Process => {
                let grade = attribute(dest.grade_slot.expect("process dest has a grade"));
                (
                    tonnes * grade.mul_add(dest.rev_coeff, -dest.unit_cost),
                    grade,
                )
            }
        };
        let replace = !has_best || f > TIE_EPS.mul_add(1.0_f64.max(best_f.abs()), best_f);
        if replace {
            best_f = f;
            best_pos = pos;
            best_grade = grade;
            has_best = true;
        }
    }
    let dest = &dests[best_pos];
    if dest.kind == DestinationKind::Process {
        let contained = (tonnes * best_grade) * dest.scale;
        (
            best_f,
            dest.index as i32,
            tonnes,
            contained,
            dest.recovery * contained,
        )
    } else {
        (best_f, dest.index as i32, 0.0, 0.0, 0.0)
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn eval_range_fast_fma(
    base: usize,
    start_k: usize,
    end_k: usize,
    density: &[f64],
    grade_cols: &[&[f64]],
    attributes: &[Attribute],
    eval_dests: &[EvalDest],
    volume: f64,
    val_c: &mut [f64],
    dest_c: &mut [i32],
    ton_c: &mut [f64],
    ore_c: &mut [f64],
    cont_c: &mut [f64],
    rec_c: &mut [f64],
) -> Option<(usize, MineplanningError)> {
    for k in start_k..end_k {
        let i = base + k;
        let rho = match check_density(density[i], i) {
            Ok(r) => r,
            Err(e) => return Some((i, e)),
        };
        if is_air_density(rho) {
            val_c[k] = 0.0;
            dest_c[k] = -1;
            ton_c[k] = 0.0;
            ore_c[k] = 0.0;
            cont_c[k] = 0.0;
            rec_c[k] = 0.0;
            continue;
        }
        for (slot, col) in grade_cols.iter().enumerate() {
            if let Err(e) = attributes[slot].check(col[i], i) {
                return Some((i, e));
            }
        }
        let tonnes = rho * volume;
        // SAFETY: caller has AVX2 + FMA enabled.
        let (v, d_idx, ore, cont, rec) =
            unsafe { route_fast_fma(tonnes, |slot| grade_cols[slot][i], eval_dests) };
        val_c[k] = v;
        dest_c[k] = d_idx;
        ton_c[k] = tonnes;
        ore_c[k] = ore;
        cont_c[k] = cont;
        rec_c[k] = rec;
    }
    None
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn eval_subblock_chunk_fast_fma(
    grid: &BlockGrid,
    subs: &SubBlocks,
    base: usize,
    density: &[f64],
    grade_cols: &[&[f64]],
    attributes: &[Attribute],
    eval_dests: &[EvalDest],
    val_c: &mut [f64],
    dest_c: &mut [i32],
    ton_c: &mut [f64],
    ore_c: &mut [f64],
    cont_c: &mut [f64],
    rec_c: &mut [f64],
) -> Option<(usize, MineplanningError)> {
    let len = val_c.len();
    for k in 0..len {
        let i = base + k;
        let rho = match check_density(density[i], i) {
            Ok(r) => r,
            Err(e) => return Some((i, e)),
        };
        if is_air_density(rho) {
            dest_c[k] = -1;
            continue;
        }
        for (slot, col) in grade_cols.iter().enumerate() {
            if let Err(e) = attributes[slot].check(col[i], i) {
                return Some((i, e));
            }
        }
        let tonnes = rho * subs.volume(grid, i);
        // SAFETY: caller has AVX2 + FMA enabled.
        let (v, d_idx, ore, cont, rec) =
            unsafe { route_fast_fma(tonnes, |slot| grade_cols[slot][i], eval_dests) };
        val_c[k] = v;
        dest_c[k] = d_idx;
        ton_c[k] = tonnes;
        ore_c[k] = ore;
        cont_c[k] = cont;
        rec_c[k] = rec;
    }
    None
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn eval_realisation_chunk_fast_fma(
    base: usize,
    density: &[f64],
    plan: &ScenarioPlan<'_>,
    k: usize,
    volume: f64,
    val_c: &mut [f64],
    dest_c: &mut [i32],
    ton_c: &mut [f64],
    ore_c: &mut [f64],
    cont_c: &mut [f64],
    rec_c: &mut [f64],
) -> Option<(usize, MineplanningError)> {
    let len = val_c.len();
    for j in 0..len {
        let i = base + j;
        let rho = match check_density(density[scenario_at(plan.rho_stride, i, k)], i) {
            Ok(r) => r,
            Err(e) => return Some((i, e)),
        };
        if is_air_density(rho) {
            dest_c[j] = -1;
            continue;
        }
        for (slot, &(col, st)) in plan.grade_cols.iter().enumerate() {
            if let Err(e) = plan.attributes[slot].check(col[scenario_at(st, i, k)], i) {
                return Some((i, e));
            }
        }
        let tonnes = rho * volume;
        // SAFETY: caller has AVX2 + FMA enabled.
        let (v, d_idx, ore, cont, rec) = unsafe {
            route_fast_fma(
                tonnes,
                |slot| {
                    let (col, st) = plan.grade_cols[slot];
                    col[scenario_at(st, i, k)]
                },
                &plan.eval_dests,
            )
        };
        val_c[j] = v;
        dest_c[j] = d_idx;
        ton_c[j] = tonnes;
        ore_c[j] = ore;
        cont_c[j] = cont;
        rec_c[j] = rec;
    }
    None
}

/// 4-wide branchless AVX2+FMA kernel for `!has_value_attrs && !any_depth_cost`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn eval_chunk_avx2_fma(
    base: usize,
    density: &[f64],
    grade_cols: &[&[f64]],
    attributes: &[Attribute],
    eval_dests: &[EvalDest],
    volume: f64,
    val_c: &mut [f64],
    dest_c: &mut [i32],
    ton_c: &mut [f64],
    ore_c: &mut [f64],
    cont_c: &mut [f64],
    rec_c: &mut [f64],
) -> Option<(usize, MineplanningError)> {
    use std::arch::x86_64::*;

    let len = val_c.len();
    debug_assert_eq!(dest_c.len(), len);
    debug_assert_eq!(ton_c.len(), len);
    debug_assert_eq!(ore_c.len(), len);
    debug_assert_eq!(cont_c.len(), len);
    debug_assert_eq!(rec_c.len(), len);
    debug_assert!(base + len <= density.len());

    let zero = _mm256_setzero_pd();
    let one = _mm256_set1_pd(1.0);
    let inf = _mm256_set1_pd(f64::INFINITY);
    let vol_v = _mm256_set1_pd(volume);
    let tie_eps = _mm256_set1_pd(TIE_EPS);
    let sign_mask = _mm256_set1_pd(-0.0);
    let neg_one_bits = _mm256_set1_pd(f64::from_bits(u64::MAX));
    let all_ones = _mm256_castsi256_pd(_mm256_set1_epi64x(-1));
    let single_grade = grade_cols.len() == 1;

    let mut k = 0usize;
    while k + 4 <= len {
        let idx = base + k;
        // SAFETY: idx + 4 <= base + len <= density.len() and all output chunks have length len.
        let rho_v = unsafe { _mm256_loadu_pd(density.as_ptr().add(idx)) };

        // Rock: finite and > 0. Air: == 0 or NaN. Anything else (< 0 or +-inf) is invalid.
        let is_rock = _mm256_and_pd(
            _mm256_cmp_pd::<_CMP_GT_OQ>(rho_v, zero),
            _mm256_cmp_pd::<_CMP_LT_OQ>(rho_v, inf),
        );
        let is_air = _mm256_or_pd(
            _mm256_cmp_pd::<_CMP_EQ_OQ>(rho_v, zero),
            _mm256_cmp_pd::<_CMP_UNORD_Q>(rho_v, rho_v),
        );
        let valid_mask = _mm256_movemask_pd(_mm256_or_pd(is_rock, is_air));
        if valid_mask != 0b1111 {
            return unsafe {
                eval_range_fast_fma(
                    base,
                    k,
                    k + 4,
                    density,
                    grade_cols,
                    attributes,
                    eval_dests,
                    volume,
                    val_c,
                    dest_c,
                    ton_c,
                    ore_c,
                    cont_c,
                    rec_c,
                )
            };
        }

        let rock_mask = _mm256_movemask_pd(is_rock);
        if rock_mask == 0 {
            dest_c[k] = -1;
            dest_c[k + 1] = -1;
            dest_c[k + 2] = -1;
            dest_c[k + 3] = -1;
            k += 4;
            continue;
        }

        // Validate grades on rock lanes only (all attributes have signed == false when !has_value_attrs).
        let g0_v = if single_grade {
            let gv = unsafe { _mm256_loadu_pd(grade_cols[0].as_ptr().add(idx)) };
            let g_ok = _mm256_and_pd(
                _mm256_cmp_pd::<_CMP_GE_OQ>(gv, zero),
                _mm256_cmp_pd::<_CMP_LT_OQ>(gv, inf),
            );
            if (rock_mask & !_mm256_movemask_pd(g_ok)) != 0 {
                return unsafe {
                    eval_range_fast_fma(
                        base,
                        k,
                        k + 4,
                        density,
                        grade_cols,
                        attributes,
                        eval_dests,
                        volume,
                        val_c,
                        dest_c,
                        ton_c,
                        ore_c,
                        cont_c,
                        rec_c,
                    )
                };
            }
            gv
        } else {
            for col in grade_cols {
                let gv = unsafe { _mm256_loadu_pd(col.as_ptr().add(idx)) };
                let g_ok = _mm256_and_pd(
                    _mm256_cmp_pd::<_CMP_GE_OQ>(gv, zero),
                    _mm256_cmp_pd::<_CMP_LT_OQ>(gv, inf),
                );
                if (rock_mask & !_mm256_movemask_pd(g_ok)) != 0 {
                    return unsafe {
                        eval_range_fast_fma(
                            base,
                            k,
                            k + 4,
                            density,
                            grade_cols,
                            attributes,
                            eval_dests,
                            volume,
                            val_c,
                            dest_c,
                            ton_c,
                            ore_c,
                            cont_c,
                            rec_c,
                        )
                    };
                }
            }
            zero
        };

        let tonnes_v = _mm256_and_pd(is_rock, _mm256_mul_pd(rho_v, vol_v));

        // First destination initializes the best state.
        let d0 = &eval_dests[0];
        let mut best_idx_bits = _mm256_set1_pd(f64::from_bits(d0.index as u32 as u64));
        let (mut best_f, mut best_is_ore, mut best_grade, mut best_scale, mut best_rec) =
            match d0.kind {
                DestinationKind::Waste => (
                    _mm256_mul_pd(tonnes_v, _mm256_set1_pd(-d0.unit_cost)),
                    zero,
                    zero,
                    zero,
                    zero,
                ),
                DestinationKind::Process => {
                    let gv = if single_grade {
                        g0_v
                    } else {
                        let slot = d0.grade_slot.expect("process dest has a grade");
                        unsafe { _mm256_loadu_pd(grade_cols[slot].as_ptr().add(idx)) }
                    };
                    let unit_v = _mm256_fmsub_pd(
                        gv,
                        _mm256_set1_pd(d0.rev_coeff),
                        _mm256_set1_pd(d0.unit_cost),
                    );
                    (
                        _mm256_mul_pd(tonnes_v, unit_v),
                        all_ones,
                        gv,
                        _mm256_set1_pd(d0.scale),
                        _mm256_set1_pd(d0.recovery),
                    )
                }
            };

        for d in &eval_dests[1..] {
            let d_idx_bits = _mm256_set1_pd(f64::from_bits(d.index as u32 as u64));
            let abs_best = _mm256_andnot_pd(sign_mask, best_f);
            let scale_tie = _mm256_max_pd(one, abs_best);
            let thresh = _mm256_fmadd_pd(tie_eps, scale_tie, best_f);
            match d.kind {
                DestinationKind::Waste => {
                    let f = _mm256_mul_pd(tonnes_v, _mm256_set1_pd(-d.unit_cost));
                    let replace = _mm256_cmp_pd::<_CMP_GT_OQ>(f, thresh);
                    best_f = _mm256_blendv_pd(best_f, f, replace);
                    best_idx_bits = _mm256_blendv_pd(best_idx_bits, d_idx_bits, replace);
                    best_is_ore = _mm256_andnot_pd(replace, best_is_ore);
                }
                DestinationKind::Process => {
                    let gv = if single_grade {
                        g0_v
                    } else {
                        let slot = d.grade_slot.expect("process dest has a grade");
                        unsafe { _mm256_loadu_pd(grade_cols[slot].as_ptr().add(idx)) }
                    };
                    let unit_v = _mm256_fmsub_pd(
                        gv,
                        _mm256_set1_pd(d.rev_coeff),
                        _mm256_set1_pd(d.unit_cost),
                    );
                    let f = _mm256_mul_pd(tonnes_v, unit_v);
                    let replace = _mm256_cmp_pd::<_CMP_GT_OQ>(f, thresh);
                    best_f = _mm256_blendv_pd(best_f, f, replace);
                    best_idx_bits = _mm256_blendv_pd(best_idx_bits, d_idx_bits, replace);
                    best_is_ore = _mm256_or_pd(best_is_ore, replace);
                    if !single_grade {
                        best_grade = _mm256_blendv_pd(best_grade, gv, replace);
                    }
                    best_scale = _mm256_blendv_pd(best_scale, _mm256_set1_pd(d.scale), replace);
                    best_rec = _mm256_blendv_pd(best_rec, _mm256_set1_pd(d.recovery), replace);
                }
            }
        }

        let ore_mask = _mm256_and_pd(is_rock, best_is_ore);
        let out_val = _mm256_and_pd(is_rock, best_f);
        let out_ore = _mm256_and_pd(ore_mask, tonnes_v);
        let grade_final = if single_grade { g0_v } else { best_grade };
        let cont_raw = _mm256_mul_pd(_mm256_mul_pd(tonnes_v, grade_final), best_scale);
        let out_cont = _mm256_and_pd(ore_mask, cont_raw);
        let out_rec = _mm256_and_pd(ore_mask, _mm256_mul_pd(best_rec, out_cont));
        let out_idx_bits = _mm256_blendv_pd(neg_one_bits, best_idx_bits, is_rock);

        unsafe {
            _mm256_storeu_pd(val_c.as_mut_ptr().add(k), out_val);
            _mm256_storeu_pd(ton_c.as_mut_ptr().add(k), tonnes_v);
            _mm256_storeu_pd(ore_c.as_mut_ptr().add(k), out_ore);
            _mm256_storeu_pd(cont_c.as_mut_ptr().add(k), out_cont);
            _mm256_storeu_pd(rec_c.as_mut_ptr().add(k), out_rec);

            let ps = _mm256_castpd_ps(out_idx_bits);
            let lo = _mm256_castps256_ps128(ps);
            let hi = _mm256_extractf128_ps::<1>(ps);
            let packed = _mm_shuffle_ps::<0x88>(lo, hi);
            _mm_storeu_si128(dest_c.as_mut_ptr().add(k).cast(), _mm_castps_si128(packed));
        }

        k += 4;
    }

    if k < len {
        return unsafe {
            eval_range_fast_fma(
                base, k, len, density, grade_cols, attributes, eval_dests, volume, val_c, dest_c,
                ton_c, ore_c, cont_c, rec_c,
            )
        };
    }
    None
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

    #[test]
    fn avx2_fma_matches_scalar_fallback_for_single_and_multi_grade_and_air() {
        let grid = BlockGrid::regular(
            [0.0, 0.0, 0.0],
            [10.0, 10.0, 10.0],
            [17, 7, 3], // 357 blocks (not a multiple of 4)
            [0.0, 0.0, 0.0],
            None,
            None,
        )
        .unwrap();
        let n = grid.n_blocks();

        let mut state = 0x1234_5678_9ABC_DEF0_u64;
        let mut unif = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 11) as f64 / (1u64 << 53) as f64
        };

        let mut density = Vec::with_capacity(n);
        let mut cu = Vec::with_capacity(n);
        let mut au = Vec::with_capacity(n);
        for i in 0..n {
            if i % 13 == 0 {
                density.push(0.0);
                // Air blocks must ignore NaN and negative grades.
                cu.push(f64::NAN);
                au.push(-5.0);
            } else if i % 19 == 0 {
                density.push(f64::NAN);
                cu.push(f64::INFINITY);
                au.push(f64::NAN);
            } else {
                density.push(1.8 + 1.5 * unif());
                cu.push(3.5 * unif());
                au.push(2.0 * unif());
            }
        }

        // Single-grade model (Waste + 2 Process destinations sharing "cu").
        let mut leach = dest(DestinationKind::Process, "leach", Some("cu"), 4.0, 1.0);
        leach.recovery = 0.3;
        let single_econ = EconomicModel::new(vec![
            dest(DestinationKind::Waste, "waste", None, 4.0, 0.0),
            dest(DestinationKind::Process, "mill", Some("cu"), 4.0, 4.0),
            leach,
        ])
        .unwrap();

        // Multi-grade model ("cu" and "au").
        let multi_econ = EconomicModel::new(vec![
            dest(DestinationKind::Waste, "waste", None, 4.0, 0.0),
            dest(DestinationKind::Process, "cu_mill", Some("cu"), 4.0, 4.0),
            dest(DestinationKind::Process, "au_mill", Some("au"), 4.0, 5.0),
        ])
        .unwrap();

        for (econ, cols) in [
            (&single_econ, vec![("cu", cu.as_slice())]),
            (
                &multi_econ,
                vec![("cu", cu.as_slice()), ("au", au.as_slice())],
            ),
        ] {
            let lambda = 1.15;
            let default_z = grid.top_centroid_z();
            let (eval_dests, attributes) = routing(&grid, econ, lambda, default_z, |name| {
                find_grade(&cols, name).is_some()
            })
            .unwrap();
            let grade_cols: Vec<&[f64]> = attributes
                .iter()
                .map(|a| find_grade(&cols, &a.name).unwrap())
                .collect();

            let mut scalar = alloc_valuation(n);
            let scalar_err = eval_chunk_fast_scalar(
                0,
                &density,
                &grade_cols,
                &attributes,
                &eval_dests,
                grid.cell_volume(),
                &mut scalar.value,
                &mut scalar.destination_idx,
                &mut scalar.tonnes,
                &mut scalar.ore_tonnes,
                &mut scalar.contained_metal,
                &mut scalar.recovered_metal,
            );
            assert!(scalar_err.is_none());

            let via_slices =
                evaluate_economics_slices(&grid, econ, &density, &cols, Some(lambda)).unwrap();

            for i in 0..n {
                assert_eq!(via_slices.destination_idx[i], scalar.destination_idx[i]);
                let tol = 1e-12 * scalar.value[i].abs().max(1.0);
                assert!(
                    (via_slices.value[i] - scalar.value[i]).abs() <= tol,
                    "block {i}: {} vs {}",
                    via_slices.value[i],
                    scalar.value[i]
                );
                assert_eq!(via_slices.tonnes[i], scalar.tonnes[i]);
                assert_eq!(via_slices.ore_tonnes[i], scalar.ore_tonnes[i]);
                assert_eq!(via_slices.contained_metal[i], scalar.contained_metal[i]);
                assert_eq!(via_slices.recovered_metal[i], scalar.recovered_metal[i]);
            }

            #[cfg(target_arch = "x86_64")]
            if std::arch::is_x86_feature_detected!("avx2")
                && std::arch::is_x86_feature_detected!("fma")
            {
                let mut avx = alloc_valuation(n);
                let avx_err = unsafe {
                    eval_chunk_avx2_fma(
                        0,
                        &density,
                        &grade_cols,
                        &attributes,
                        &eval_dests,
                        grid.cell_volume(),
                        &mut avx.value,
                        &mut avx.destination_idx,
                        &mut avx.tonnes,
                        &mut avx.ore_tonnes,
                        &mut avx.contained_metal,
                        &mut avx.recovered_metal,
                    )
                };
                assert!(avx_err.is_none());
                assert_eq!(avx, via_slices);
            }
        }
    }

    #[test]
    fn parallel_validation_returns_deterministic_first_error_across_chunks() {
        // Span multiple CHUNK=4096 chunks so multiple rayon tasks hit errors simultaneously.
        let grid = BlockGrid::regular(
            [0.0, 0.0, 0.0],
            [10.0, 10.0, 10.0],
            [32, 32, 10], // 10,240 blocks (> 2 chunks)
            [0.0, 0.0, 0.0],
            None,
            None,
        )
        .unwrap();
        let n = grid.n_blocks();
        let econ = EconomicModel::new(vec![
            dest(DestinationKind::Waste, "waste", None, 4.0, 0.0),
            dest(DestinationKind::Process, "mill", Some("cu"), 4.0, 4.0),
        ])
        .unwrap();

        let mut density = vec![2.5; n];
        let mut cu = vec![1.0; n];
        // Put errors in chunk 0, chunk 1, and chunk 2; earliest is block 500.
        density[500] = -1.0;
        density[4500] = f64::INFINITY;
        cu[9000] = -0.1;
        let err = evaluate_economics_slices(&grid, &econ, &density, &[("cu", &cu)], Some(1.0))
            .unwrap_err();
        assert_eq!(err.to_string(), "invalid input: density[500] is negative");

        // Fix block 500 -> earliest is now block 4500 (+inf).
        density[500] = 2.5;
        let err = evaluate_economics_slices(&grid, &econ, &density, &[("cu", &cu)], Some(1.0))
            .unwrap_err();
        assert_eq!(
            err.to_string(),
            "invalid input: density[4500] is not finite"
        );

        // Fix block 4500 -> earliest is now block 9000 (negative grade).
        density[4500] = 0.0;
        cu[4500] = f64::NAN; // Air block: must not trigger grade error!
        let err = evaluate_economics_slices(&grid, &econ, &density, &[("cu", &cu)], Some(1.0))
            .unwrap_err();
        assert_eq!(
            err.to_string(),
            "invalid input: attribute cu at block 9000 must be finite and >= 0 on a rock block"
        );

        // Expected economics returns earliest (i, k) across chunks.
        let s = 3;
        let density_2d = vec![2.5; n * s];
        let mut cu_2d = vec![1.0; n * s];
        cu_2d[8200 * s] = -1.0;
        cu_2d[1234 * s + 2] = f64::NAN;
        cu_2d[1234 * s + 1] = -0.5;
        let err = evaluate_expected_economics_slices(
            &grid,
            &econ,
            &density_2d,
            &[("cu", &cu_2d)],
            s,
            None,
            Some(1.0),
        )
        .unwrap_err();
        assert_eq!(
            err.to_string(),
            "invalid input: attribute cu at block 1234 must be finite and >= 0 on a rock block"
        );
    }

    #[test]
    fn expected_economics_handles_more_than_16_destinations() {
        let grid = BlockGrid::regular(
            [0.0, 0.0, 0.0],
            [10.0, 10.0, 10.0],
            [2, 2, 2],
            [0.0, 0.0, 0.0],
            None,
            None,
        )
        .unwrap();
        let n = grid.n_blocks();
        let mut dests = vec![dest(DestinationKind::Waste, "waste", None, 4.0, 0.0)];
        for k in 0..18 {
            let mut d = dest(
                DestinationKind::Process,
                &format!("mill_{k}"),
                Some("cu"),
                4.0,
                1.0 + k as f64 * 0.5,
            );
            d.depth_cost_per_t_m = 0.01 * (k as f64);
            d.recovery = 0.25 + 0.03 * (k as f64);
            dests.push(d);
        }
        let econ = EconomicModel::new(dests).unwrap();
        let s = 4;
        let density = vec![2.5; n];
        let cu: Vec<f64> = (0..n * s).map(|i| (i % 7) as f64 * 0.5).collect();
        let val = evaluate_expected_economics_slices(
            &grid,
            &econ,
            &density,
            &[("cu", &cu)],
            s,
            None,
            Some(1.0),
        )
        .unwrap();
        assert_eq!(val.value.len(), n);
        assert!(
            val.destination_idx
                .iter()
                .all(|&idx| (0..19).contains(&idx))
        );
    }

    #[test]
    fn waste_processing_cost_is_charged_and_marginal_cutoff_uses_cheapest_waste() {
        let grid = BlockGrid::regular(
            [0.0, 0.0, 0.0],
            [10.0, 10.0, 10.0],
            [4, 1, 1],
            [0.0, 0.0, 0.0],
            None,
            None,
        )
        .unwrap();
        // Waste with ARD processing cost ($2.5 mining + $3.0 treatment = $5.5/t).
        let waste_ard = Destination::new(
            "waste_ard".into(),
            DestinationKind::Waste,
            None,
            0.0,
            0.0,
            0.0,
            1.0,
            2.5,
            3.0,
            0.0,
            None,
        )
        .unwrap();
        let econ_ard = EconomicModel::new(vec![waste_ard]).unwrap();
        let val_ard =
            evaluate_economics_slices(&grid, &econ_ard, &[1.0, 1.0, 1.0, 1.0], &[], Some(1.0))
                .unwrap();
        for &v in &val_ard.value {
            assert!((v - (-5500.0)).abs() < 1e-9, "got {v}");
        }

        // Expensive waste listed before cheaper waste: marginal_cutoff must reference waste_near.
        let waste_far = dest(DestinationKind::Waste, "waste_far", None, 6.0, 0.0);
        let waste_near = dest(DestinationKind::Waste, "waste_near", None, 2.0, 0.0);
        let mill = Destination::new(
            "mill".into(),
            DestinationKind::Process,
            Some("cu".into()),
            8000.0,
            0.0,
            1.0,
            0.01,
            3.0,
            10.0,
            0.0,
            None,
        )
        .unwrap();
        let econ = EconomicModel::new(vec![waste_far, waste_near, mill]).unwrap();
        let gc = econ.marginal_cutoff("mill", Some(1.0)).unwrap().unwrap();
        let expected_gc = ((3.0 + 10.0) - 2.0) / (0.01 * 1.0 * 8000.0);
        assert!(
            (gc - expected_gc).abs() < 1e-12,
            "got {gc} vs {expected_gc}"
        );

        let val = evaluate_economics_slices(
            &grid,
            &econ,
            &[1.0, 1.0, 1.0, 1.0],
            &[("cu", &[0.10, gc, gc + 1e-4, 0.50])],
            Some(1.0),
        )
        .unwrap();
        // Below and at marginal cut-off -> waste_near (index 1); above -> mill (index 2).
        assert_eq!(val.destination_idx, vec![1, 1, 2, 2]);
        assert!((val.value[0] - (-2000.0)).abs() < 1e-9);
        // Metal table columns omit hardcoded "t" unit because grade_scale sets price units.
        let tbl = val.to_table();
        for col in &tbl.columns {
            if col.name == "contained_metal" || col.name == "recovered_metal" {
                assert_eq!(col.unit, None);
            }
        }
    }
}
