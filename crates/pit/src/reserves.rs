//! Pit and phase reserve tables by phase, by bench, and by bench-phase-destination panel.

use std::collections::BTreeMap;

use mineplanning_core::{
    BlockGrid, BlockValuation, Column, ColumnValues, MineplanningError, NeumaierSum, Table,
};
use serde::{Deserialize, Serialize};

/// Reserve tables of a phase assignment.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PitReserves {
    /// One row per phase: `phase` and the totals.
    pub by_phase: Table,
    /// One row per bench, top bench first: `bench` (grid layer), `elevation`, totals.
    pub by_bench: Table,
    /// One row per `(phase, bench, destination)` panel holding blocks.
    pub by_panel: Table,
}

#[derive(Clone, Default)]
struct Acc {
    blocks: i64,
    rock: NeumaierSum,
    ore: NeumaierSum,
    waste: NeumaierSum,
    metal: NeumaierSum,
    recovered: NeumaierSum,
    value: NeumaierSum,
    grade_tonnes: Vec<NeumaierSum>,
}

impl Acc {
    fn add(&mut self, val: &BlockValuation, grades: &[&[f64]], i: usize) {
        if self.grade_tonnes.len() != grades.len() {
            self.grade_tonnes = vec![NeumaierSum::new(); grades.len()];
        }
        let t = val.tonnes[i];
        let o = val.ore_tonnes[i];
        self.blocks += 1;
        self.rock.add(t);
        self.ore.add(o);
        self.waste.add(t - o);
        self.metal.add(val.contained_metal[i]);
        self.recovered.add(val.recovered_metal[i]);
        self.value.add(val.value[i]);
        for (k, g) in grades.iter().enumerate() {
            if o > 0.0 {
                self.grade_tonnes[k].add(o * g[i]);
            }
        }
    }
}

fn f64_col(name: &str, unit: Option<&str>, values: Vec<f64>) -> Column {
    Column {
        name: name.into(),
        unit: unit.map(Into::into),
        values: ColumnValues::F64(values),
    }
}

fn i32_col(name: &str, values: Vec<i32>) -> Column {
    Column {
        name: name.into(),
        unit: None,
        values: ColumnValues::I32(values),
    }
}

fn totals(accs: &[&Acc], grade_names: &[String]) -> Vec<Column> {
    let mut blocks = Vec::new();
    let (mut rock, mut ore, mut waste, mut sr) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    let (mut metal, mut recovered, mut value) = (Vec::new(), Vec::new(), Vec::new());
    let mut grade: Vec<Vec<f64>> = vec![Vec::new(); grade_names.len()];
    for a in accs {
        let o = a.ore.total();
        let w = a.waste.total();
        blocks.push(a.blocks);
        rock.push(a.rock.total());
        ore.push(o);
        waste.push(w);
        sr.push(if o > 0.0 { w / o } else { 0.0 });
        metal.push(a.metal.total());
        recovered.push(a.recovered.total());
        value.push(a.value.total());
        for (k, g) in grade.iter_mut().enumerate() {
            let gt = a.grade_tonnes.get(k).map_or(0.0, |s| s.total());
            g.push(if o > 0.0 { gt / o } else { 0.0 });
        }
    }
    let mut cols = vec![
        Column {
            name: "blocks".into(),
            unit: None,
            values: ColumnValues::I64(blocks),
        },
        f64_col("rock_tonnes", Some("t"), rock),
        f64_col("ore_tonnes", Some("t"), ore),
        f64_col("waste_tonnes", Some("t"), waste),
        f64_col("strip_ratio", None, sr),
    ];
    for (name, g) in grade_names.iter().zip(grade) {
        cols.push(f64_col(&format!("grade_{name}"), None, g));
    }
    cols.push(f64_col("contained_metal", Some("t"), metal));
    cols.push(f64_col("recovered_metal", Some("t"), recovered));
    cols.push(f64_col("value", Some("currency"), value));
    cols
}

fn table(mut keys: Vec<Column>, accs: &[&Acc], grade_names: &[String]) -> Table {
    keys.extend(totals(accs, grade_names));
    Table {
        columns: keys,
        crs: None,
        length_unit: None,
    }
}

/// Aggregate rock, ore, and waste tonnes, stripping ratio, ore-weighted grades,
/// contained and recovered metal, and value over the blocks with
/// `phase_of_block >= 0`. `grades` names the grade columns reported as
/// `grade_<name>` (ore-tonne weighted, 0 where a row has no ore).
pub fn evaluate_pit_reserves(
    grid: &BlockGrid,
    val: &BlockValuation,
    grades: &[(&str, &[f64])],
    phase_of_block: &[i32],
) -> Result<PitReserves, MineplanningError> {
    let n = grid.n_blocks();
    if phase_of_block.len() != n || val.tonnes.len() != n {
        return Err(MineplanningError::InvalidInput(format!(
            "phase_of_block has {} entries and the valuation {}; the block model has {n} blocks",
            phase_of_block.len(),
            val.tonnes.len()
        )));
    }
    let grade_names: Vec<String> = grades.iter().map(|(name, _)| (*name).into()).collect();
    let grade_cols: Vec<&[f64]> = grades.iter().map(|(_, g)| *g).collect();
    for (name, g) in grades {
        if g.len() != n {
            return Err(MineplanningError::InvalidInput(format!(
                "grade {name} length {} does not match the block count {n}",
                g.len()
            )));
        }
    }
    let mut by_phase: BTreeMap<i32, Acc> = BTreeMap::new();
    // Benches are keyed by descending layer so the top bench comes first.
    let mut by_bench: BTreeMap<std::cmp::Reverse<u32>, Acc> = BTreeMap::new();
    let mut by_panel: BTreeMap<(i32, std::cmp::Reverse<u32>, i32), Acc> = BTreeMap::new();
    for (i, &p) in phase_of_block.iter().enumerate() {
        if p < 0 {
            continue;
        }
        let (_, _, iz) = grid.ijk_of_node(i);
        let bench = std::cmp::Reverse(iz);
        let dest = val.destination_idx[i];
        by_phase.entry(p).or_default().add(val, &grade_cols, i);
        by_bench.entry(bench).or_default().add(val, &grade_cols, i);
        by_panel
            .entry((p, bench, dest))
            .or_default()
            .add(val, &grade_cols, i);
    }

    let phase_keys = vec![i32_col("phase", by_phase.keys().copied().collect())];
    let accs: Vec<&Acc> = by_phase.values().collect();
    let by_phase_t = table(phase_keys, &accs, &grade_names);

    let bench_keys = vec![
        i32_col("bench", by_bench.keys().map(|b| b.0 as i32).collect()),
        f64_col(
            "elevation",
            Some("m"),
            by_bench.keys().map(|b| grid.centroid_z(b.0)).collect(),
        ),
    ];
    let accs: Vec<&Acc> = by_bench.values().collect();
    let by_bench_t = table(bench_keys, &accs, &grade_names);

    let panel_keys = vec![
        i32_col("phase", by_panel.keys().map(|k| k.0).collect()),
        i32_col("bench", by_panel.keys().map(|k| k.1.0 as i32).collect()),
        f64_col(
            "elevation",
            Some("m"),
            by_panel.keys().map(|k| grid.centroid_z(k.1.0)).collect(),
        ),
        i32_col("destination_idx", by_panel.keys().map(|k| k.2).collect()),
    ];
    let accs: Vec<&Acc> = by_panel.values().collect();
    let by_panel_t = table(panel_keys, &accs, &grade_names);

    Ok(PitReserves {
        by_phase: by_phase_t,
        by_bench: by_bench_t,
        by_panel: by_panel_t,
    })
}
