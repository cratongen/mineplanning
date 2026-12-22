//! Pit and phase reserve tables by phase, by bench, and by bench-phase-destination panel.

use std::collections::BTreeMap;

use mineplanning_core::{BlockGrid, BlockValuation, Column, MineplanningError, NeumaierSum, Table};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

/// Dense stack-indexed fast path bounds for bench-local accumulators:
/// phases `0..FAST_PHASES` and destinations `-1..(FAST_DESTS - 1)`.
const FAST_PHASES: usize = 32;
const FAST_DESTS: usize = 16;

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
    #[inline]
    fn with_grades(n_grades: usize) -> Self {
        Self {
            grade_tonnes: vec![NeumaierSum::new(); n_grades],
            ..Self::default()
        }
    }

    #[inline]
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
        if o > 0.0 {
            for (k, g) in grades.iter().enumerate() {
                self.grade_tonnes[k].add(o * g[i]);
            }
        }
    }

    #[inline]
    fn merge(&mut self, other: &Acc) {
        if self.grade_tonnes.len() != other.grade_tonnes.len() {
            self.grade_tonnes = vec![NeumaierSum::new(); other.grade_tonnes.len()];
        }
        self.blocks += other.blocks;
        self.rock.add(other.rock.total());
        self.ore.add(other.ore.total());
        self.waste.add(other.waste.total());
        self.metal.add(other.metal.total());
        self.recovered.add(other.recovered.total());
        self.value.add(other.value.total());
        for (dst, src) in self.grade_tonnes.iter_mut().zip(&other.grade_tonnes) {
            dst.add(src.total());
        }
    }
}

struct BenchAccum {
    iz: u32,
    bench_acc: Acc,
    phases: Vec<(i32, Acc)>,
    /// Sorted by `(phase, dest)`.
    panels: Vec<(i32, i32, Acc)>,
}

fn accumulate_bench(
    iz: u32,
    range: std::ops::Range<usize>,
    val: &BlockValuation,
    grade_cols: &[&[f64]],
    phase_of_block: &[i32],
) -> BenchAccum {
    let n_grades = grade_cols.len();
    let mut bench_acc = Acc::with_grades(n_grades);
    let mut phase_slot = [u16::MAX; FAST_PHASES];
    let mut phases: Vec<(i32, Acc)> = Vec::new();
    let mut overflow_phases: BTreeMap<i32, Acc> = BTreeMap::new();

    let mut panel_slot = [u16::MAX; FAST_PHASES * FAST_DESTS];
    let mut panels: Vec<(i32, i32, Acc)> = Vec::new();
    let mut overflow_panels: BTreeMap<(i32, i32), Acc> = BTreeMap::new();

    for i in range {
        let p = phase_of_block[i];
        if p < 0 {
            continue;
        }
        let dest = val.destination_idx[i];
        bench_acc.add(val, grade_cols, i);

        let pu = p as usize;
        if pu < FAST_PHASES {
            let slot = phase_slot[pu];
            if slot == u16::MAX {
                let idx = phases.len();
                phase_slot[pu] = idx as u16;
                let mut acc = Acc::with_grades(n_grades);
                acc.add(val, grade_cols, i);
                phases.push((p, acc));
            } else {
                phases[slot as usize].1.add(val, grade_cols, i);
            }

            let du = (dest as i64 + 1) as u64;
            if du < FAST_DESTS as u64 {
                let flat = pu * FAST_DESTS + du as usize;
                let pslot = panel_slot[flat];
                if pslot == u16::MAX {
                    let idx = panels.len();
                    panel_slot[flat] = idx as u16;
                    let mut acc = Acc::with_grades(n_grades);
                    acc.add(val, grade_cols, i);
                    panels.push((p, dest, acc));
                } else {
                    panels[pslot as usize].2.add(val, grade_cols, i);
                }
            } else {
                overflow_panels
                    .entry((p, dest))
                    .or_insert_with(|| Acc::with_grades(n_grades))
                    .add(val, grade_cols, i);
            }
        } else {
            overflow_phases
                .entry(p)
                .or_insert_with(|| Acc::with_grades(n_grades))
                .add(val, grade_cols, i);
            overflow_panels
                .entry((p, dest))
                .or_insert_with(|| Acc::with_grades(n_grades))
                .add(val, grade_cols, i);
        }
    }

    if !overflow_phases.is_empty() {
        phases.extend(overflow_phases);
    }
    if !overflow_panels.is_empty() {
        panels.extend(overflow_panels.into_iter().map(|((p, d), acc)| (p, d, acc)));
    }
    phases.sort_unstable_by_key(|(p, _)| *p);
    panels.sort_unstable_by_key(|(p, d, _)| (*p, *d));

    BenchAccum {
        iz,
        bench_acc,
        phases,
        panels,
    }
}

fn totals(accs: &[&Acc], grade_names: &[String]) -> Vec<Column> {
    let mut blocks = Vec::with_capacity(accs.len());
    let mut rock = Vec::with_capacity(accs.len());
    let mut ore = Vec::with_capacity(accs.len());
    let mut waste = Vec::with_capacity(accs.len());
    let mut sr = Vec::with_capacity(accs.len());
    let mut metal = Vec::with_capacity(accs.len());
    let mut recovered = Vec::with_capacity(accs.len());
    let mut value = Vec::with_capacity(accs.len());
    let mut grade: Vec<Vec<f64>> = (0..grade_names.len())
        .map(|_| Vec::with_capacity(accs.len()))
        .collect();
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
        Column::i64("blocks", blocks),
        Column::f64("rock_tonnes", Some("t"), rock),
        Column::f64("ore_tonnes", Some("t"), ore),
        Column::f64("waste_tonnes", Some("t"), waste),
        Column::f64("strip_ratio", None, sr),
    ];
    for (name, g) in grade_names.iter().zip(grade) {
        cols.push(Column::f64(format!("grade_{name}"), None, g));
    }
    cols.push(Column::f64("contained_metal", Some("t"), metal));
    cols.push(Column::f64("recovered_metal", Some("t"), recovered));
    cols.push(Column::f64("value", Some("currency"), value));
    cols
}

fn table(mut keys: Vec<Column>, accs: &[&Acc], grade_names: &[String]) -> Table {
    keys.extend(totals(accs, grade_names));
    Table::new(keys)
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

    let nz = grid.nz();
    let bench_results: Vec<BenchAccum> = if n >= 4096 && nz >= 2 {
        (0..nz)
            .into_par_iter()
            .map(|iz| {
                accumulate_bench(
                    iz,
                    grid.bench_node_range(iz),
                    val,
                    &grade_cols,
                    phase_of_block,
                )
            })
            .collect()
    } else {
        (0..nz)
            .map(|iz| {
                accumulate_bench(
                    iz,
                    grid.bench_node_range(iz),
                    val,
                    &grade_cols,
                    phase_of_block,
                )
            })
            .collect()
    };

    // Merge bench phase totals in strict ascending `iz` order for thread-count-independent determinism.
    let mut by_phase: BTreeMap<i32, Acc> = BTreeMap::new();
    for b in &bench_results {
        for (p, acc) in &b.phases {
            by_phase
                .entry(*p)
                .or_insert_with(|| Acc::with_grades(grade_cols.len()))
                .merge(acc);
        }
    }

    let phase_keys = vec![Column::i32("phase", by_phase.keys().copied().collect())];
    let phase_accs: Vec<&Acc> = by_phase.values().collect();
    let by_phase_t = table(phase_keys, &phase_accs, &grade_names);

    // Benches are reported top bench first (descending `iz`).
    let mut bench_ids = Vec::new();
    let mut bench_elevs = Vec::new();
    let mut bench_accs: Vec<&Acc> = Vec::new();
    for b in bench_results.iter().rev() {
        if b.bench_acc.blocks > 0 {
            bench_ids.push(b.iz as i32);
            bench_elevs.push(grid.centroid_z(b.iz));
            bench_accs.push(&b.bench_acc);
        }
    }
    let bench_keys = vec![
        Column::i32("bench", bench_ids),
        Column::f64("elevation", Some("m"), bench_elevs),
    ];
    let by_bench_t = table(bench_keys, &bench_accs, &grade_names);

    // Panels sorted by `(phase asc, Reverse(iz), dest asc)`.
    let total_panels: usize = bench_results.iter().map(|b| b.panels.len()).sum();
    let mut panel_entries: Vec<(i32, std::cmp::Reverse<u32>, i32, &Acc)> =
        Vec::with_capacity(total_panels);
    for b in bench_results.iter().rev() {
        for (p, d, acc) in &b.panels {
            panel_entries.push((*p, std::cmp::Reverse(b.iz), *d, acc));
        }
    }
    panel_entries.sort_unstable_by_key(|&(p, rev_iz, d, _)| (p, rev_iz, d));
    let panel_keys = vec![
        Column::i32("phase", panel_entries.iter().map(|k| k.0).collect()),
        Column::i32(
            "bench",
            panel_entries.iter().map(|k| k.1.0 as i32).collect(),
        ),
        Column::f64(
            "elevation",
            Some("m"),
            panel_entries
                .iter()
                .map(|k| grid.centroid_z(k.1.0))
                .collect(),
        ),
        Column::i32(
            "destination_idx",
            panel_entries.iter().map(|k| k.2).collect(),
        ),
    ];
    let panel_accs: Vec<&Acc> = panel_entries.iter().map(|k| k.3).collect();
    let by_panel_t = table(panel_keys, &panel_accs, &grade_names);

    Ok(PitReserves {
        by_phase: by_phase_t,
        by_bench: by_bench_t,
        by_panel: by_panel_t,
    })
}

/// Zero-copy slice entrypoint alias for [`evaluate_pit_reserves`].
pub fn evaluate_pit_reserves_slices(
    grid: &BlockGrid,
    val: &BlockValuation,
    grades: &[(&str, &[f64])],
    phase_of_block: &[i32],
) -> Result<PitReserves, MineplanningError> {
    evaluate_pit_reserves(grid, val, grades, phase_of_block)
}

#[cfg(test)]
mod tests {
    use super::*;
    use mineplanning_core::ColumnValues;

    fn reference_reserves(
        grid: &BlockGrid,
        val: &BlockValuation,
        grades: &[(&str, &[f64])],
        phase_of_block: &[i32],
    ) -> PitReserves {
        let grade_names: Vec<String> = grades.iter().map(|(n, _)| (*n).into()).collect();
        let grade_cols: Vec<&[f64]> = grades.iter().map(|(_, g)| *g).collect();
        let mut by_phase: BTreeMap<i32, Acc> = BTreeMap::new();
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
        let by_phase_t = table(
            vec![Column::i32("phase", by_phase.keys().copied().collect())],
            &by_phase.values().collect::<Vec<_>>(),
            &grade_names,
        );
        let by_bench_t = table(
            vec![
                Column::i32("bench", by_bench.keys().map(|b| b.0 as i32).collect()),
                Column::f64(
                    "elevation",
                    Some("m"),
                    by_bench.keys().map(|b| grid.centroid_z(b.0)).collect(),
                ),
            ],
            &by_bench.values().collect::<Vec<_>>(),
            &grade_names,
        );
        let by_panel_t = table(
            vec![
                Column::i32("phase", by_panel.keys().map(|k| k.0).collect()),
                Column::i32("bench", by_panel.keys().map(|k| k.1.0 as i32).collect()),
                Column::f64(
                    "elevation",
                    Some("m"),
                    by_panel.keys().map(|k| grid.centroid_z(k.1.0)).collect(),
                ),
                Column::i32("destination_idx", by_panel.keys().map(|k| k.2).collect()),
            ],
            &by_panel.values().collect::<Vec<_>>(),
            &grade_names,
        );
        PitReserves {
            by_phase: by_phase_t,
            by_bench: by_bench_t,
            by_panel: by_panel_t,
        }
    }

    #[test]
    fn parallel_bench_reserves_match_reference_regular_and_masked() {
        let grid = BlockGrid::regular(
            [0.0, 0.0, 100.0],
            [10.0, 10.0, 10.0],
            [20, 20, 12],
            [0.0, 0.0, 0.0],
            None,
            Some("m".into()),
        )
        .unwrap();
        let n = grid.n_blocks();
        let val = BlockValuation {
            value: (0..n).map(|i| ((i % 19) as f64 - 6.0) * 123.45).collect(),
            destination_idx: (0..n)
                .map(|i| match i % 5 {
                    0 => -1,
                    1 => 0,
                    2 => 1,
                    3 => 2,
                    _ => 20, // Exercises overflow destination path.
                })
                .collect(),
            tonnes: (0..n).map(|i| 2500.0 + (i % 11) as f64 * 17.5).collect(),
            ore_tonnes: (0..n)
                .map(|i| {
                    if i % 3 == 0 {
                        2500.0 + (i % 11) as f64 * 17.5
                    } else {
                        0.0
                    }
                })
                .collect(),
            contained_metal: (0..n).map(|i| (i % 7) as f64 * 3.25).collect(),
            recovered_metal: (0..n).map(|i| (i % 7) as f64 * 2.85).collect(),
        };
        let cu: Vec<f64> = (0..n).map(|i| (i % 13) as f64 * 0.25).collect();
        let phases: Vec<i32> = (0..n)
            .map(|i| match i % 7 {
                0 => -1,
                6 => 40, // Exercises overflow phase path.
                r => (r - 1) as i32,
            })
            .collect();
        let got = evaluate_pit_reserves_slices(&grid, &val, &[("cu", &cu)], &phases).unwrap();
        let want = reference_reserves(&grid, &val, &[("cu", &cu)], &phases);

        assert_eq!(got.by_bench, want.by_bench);
        assert_eq!(got.by_panel, want.by_panel);
        assert_eq!(got.by_phase.columns.len(), want.by_phase.columns.len());
        for (gc, wc) in got.by_phase.columns.iter().zip(&want.by_phase.columns) {
            assert_eq!(gc.name, wc.name);
            match (&gc.values, &wc.values) {
                (ColumnValues::I32(a), ColumnValues::I32(b)) => assert_eq!(a, b),
                (ColumnValues::I64(a), ColumnValues::I64(b)) => assert_eq!(a, b),
                (ColumnValues::F64(a), ColumnValues::F64(b)) => {
                    assert_eq!(a.len(), b.len());
                    for (&x, &y) in a.iter().zip(b) {
                        assert!((x - y).abs() <= 1e-12 * y.abs().max(1.0), "{x} vs {y}");
                    }
                }
                _ => panic!("mismatched column types"),
            }
        }
    }
}
