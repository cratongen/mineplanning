use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::ops::Range;
use std::sync::atomic::{AtomicBool, Ordering};

use mineplanning_core::{BlockGrid, MemoryBudget, MineplanningError, SlopeSectorTable};
use mineplanning_solver::PrecedenceGraph;
use rayon::prelude::*;

/// Fixed chunk length. Parallel sweeps split on this size, not on the thread count.
const CHUNK: usize = 1024;

/// Cone slot of an air block.
const AIR: u32 = u32::MAX;

/// Knobs for [`build_slope_precedence`]. `memory_budget_bytes` `None` uses 70% of available RAM.
#[derive(Clone, Debug)]
pub struct PrecedenceBuild {
    pub max_bench_span: u32,
    pub use_ramp_allowance: bool,
    pub reduce: bool,
    pub memory_budget_bytes: Option<u64>,
}

#[derive(Clone, Copy)]
struct Offset {
    dix: i32,
    diy: i32,
    diz: i32,
    r: f64,
    r2: f64,
    theta: f64,
}

struct DomainCone {
    code: i32,
    full: Vec<Offset>,
    reduced: Vec<Offset>,
    /// Whether the cone holds each offset of the pool.
    member: Vec<bool>,
}

struct Reach {
    set: HashSet<(i32, i32, i32)>,
    order: Vec<(i32, i32, i32)>,
    allowed: HashSet<(i32, i32, i32)>,
    mx: i32,
    my: i32,
    k: i32,
}

impl Reach {
    fn new(mx: i32, my: i32, k: i32, allowed: HashSet<(i32, i32, i32)>) -> Self {
        let mut set = HashSet::new();
        set.insert((0, 0, 0));
        Self {
            set,
            order: vec![(0, 0, 0)],
            allowed,
            mx,
            my,
            k,
        }
    }

    fn mark(&mut self, x: i32, y: i32, z: i32) -> bool {
        if z < 0 || z > self.k || x.abs() > self.mx || y.abs() > self.my {
            return false;
        }
        if (x, y, z) != (0, 0, 0) && !self.allowed.contains(&(x, y, z)) {
            return false;
        }
        if self.set.insert((x, y, z)) {
            self.order.push((x, y, z));
            true
        } else {
            false
        }
    }

    fn contains(&self, x: i32, y: i32, z: i32) -> bool {
        self.set.contains(&(x, y, z))
    }
}

/// Bench-by-bench slope-cone precedence.
///
/// Arcs point from a block to the blocks above it. `reduce` drops an arc when
/// the upper block is already reachable through other arcs whose intermediate
/// blocks are inside the grid and are not air. A cone that sits entirely on
/// rock of the same domain uses the lattice template; every other block
/// reduces its own cone against the already-built upper benches so a missing,
/// air, or cross-domain intermediate cannot delete a needed direct arc.
///
/// `seeds` marks the blocks a pit may be dug for, the ones with a positive value. Only the seeds
/// and the blocks above them in their cones then get arcs, and the graph covers no other rock
/// (see [`PrecedenceGraph::covers`]). A minimal maximum closure lies inside that set, so the
/// pit is the one of the whole graph.
pub fn build_slope_precedence(
    grid: &BlockGrid,
    domain: &[i32],
    density: Option<&[f64]>,
    slopes: &SlopeSectorTable,
    seeds: Option<&[bool]>,
    build: &PrecedenceBuild,
) -> Result<PrecedenceGraph, MineplanningError> {
    let n = grid.n_blocks();
    if let Some(seeds) = seeds
        && seeds.len() != n
    {
        return Err(MineplanningError::InvalidInput(format!(
            "seeds length {} does not match the block count {n}",
            seeds.len()
        )));
    }
    if domain.len() != n {
        return Err(MineplanningError::InvalidInput(format!(
            "domain length {} does not match the block count {n}",
            domain.len()
        )));
    }
    if let Some(rho) = density {
        if rho.len() != n {
            return Err(MineplanningError::InvalidInput(format!(
                "density length {} does not match the block count {n}",
                rho.len()
            )));
        }
        for (i, &value) in rho.iter().enumerate() {
            if value.is_infinite() || value < 0.0 {
                return Err(MineplanningError::InvalidInput(format!(
                    "density[{i}] must be finite and >= 0, or NaN for air"
                )));
            }
        }
    }
    if build.max_bench_span < 1 || build.max_bench_span > i32::MAX as u32 {
        return Err(MineplanningError::InvalidInput(
            "max_bench_span must be in 1..=2147483647".into(),
        ));
    }
    let k = build.max_bench_span as i32;
    let azimuth0 = level_azimuth(grid)?;
    let mut used = BTreeSet::new();
    for i in 0..n {
        if is_air(density, i) {
            continue;
        }
        let code = domain[i];
        if code < 0 {
            return Err(MineplanningError::InvalidInput(format!(
                "domain[{i}] is {code}; a rock block cannot use the missing code -1"
            )));
        }
        if !slopes.has_domain(code) {
            return Err(MineplanningError::InvalidInput(format!(
                "domain {code} is on a rock block and is not in the slope table"
            )));
        }
        used.insert(code);
    }

    let beta_min = slopes.min_angle_deg(build.use_ramp_allowance);
    let pool = enumerate_offsets(
        grid.size[0],
        grid.size[1],
        grid.size[2],
        k,
        beta_min,
        azimuth0,
    )?;
    let mut cones: Vec<DomainCone> = Vec::with_capacity(used.len());
    for code in used {
        check_span(grid, slopes, code, build, azimuth0)?;
        let mut member = Vec::with_capacity(pool.len());
        for o in &pool {
            let beta = slopes.inter_ramp_angle(code, o.theta, build.use_ramp_allowance)?;
            member.push(in_cone(o, beta, grid.size[2]));
        }
        let full: Vec<Offset> = pool
            .iter()
            .zip(&member)
            .filter_map(|(o, &inside)| inside.then_some(*o))
            .collect();
        let reduced = reduce_template(&full, k);
        cones.push(DomainCone {
            code,
            full,
            reduced,
            member,
        });
    }
    let per_block = cones
        .iter()
        .map(|c| {
            if build.reduce {
                c.reduced.len()
            } else {
                c.full.len()
            }
        })
        .max()
        .unwrap_or(0) as u64;
    let slot_of: BTreeMap<i32, u32> = (0..).zip(&cones).map(|(s, c)| (c.code, s)).collect();
    let slot: Vec<u32> = (0..n)
        .into_par_iter()
        .map(|i| {
            if is_air(density, i) {
                AIR
            } else {
                slot_of[&domain[i]]
            }
        })
        .collect();
    let sweep = Sweep {
        grid,
        slot,
        pool,
        cones,
        reduce: build.reduce,
        k,
    };

    let covered = seeds.map(|seeds| sweep.coverage(seeds));
    let sources = match &covered {
        None => n,
        Some(c) => c.par_iter().filter(|&&on| on).count(),
    } as u64;
    let bytes = (n as u64)
        .saturating_mul(8)
        .saturating_add(sources.saturating_mul(per_block).saturating_mul(8));
    MemoryBudget::resolve(build.memory_budget_bytes).ensure(
        bytes,
        "the slope cone is wider than the memory budget; pass seeds, lower max_bench_span or pass a larger memory_budget_bytes",
    )?;

    let mut benches: Vec<Bench> = Vec::with_capacity(grid.nz() as usize);
    for iz in (0..grid.nz()).rev() {
        let bench = sweep.bench_arcs(iz, &benches, covered.as_deref());
        benches.push(bench);
    }
    let lists = benches
        .into_iter()
        .rev()
        .map(|b| (b.lengths, b.targets))
        .collect();
    // Air blocks have no arcs by definition, so the graph covers them.
    let covered = covered.map(|mut c| {
        for (on, &slot) in c.iter_mut().zip(&sweep.slot) {
            *on |= slot == AIR;
        }
        c
    });
    PrecedenceGraph::from_ascending_lists(n as u32, lists, covered)
}

/// The arcs of one bench. Node ids rise with the bench, so a bench is one run of ids.
struct Bench {
    first: usize,
    lengths: Vec<u32>,
    offsets: Vec<usize>,
    targets: Vec<u32>,
}

impl Bench {
    fn predecessors(&self, node: u32) -> &[u32] {
        let i = node as usize - self.first;
        &self.targets[self.offsets[i]..self.offsets[i + 1]]
    }
}

/// Visit marks over the box of the flattest cone. No chain of arcs inside `max_bench_span`
/// benches leaves that box, because each arc keeps to the flattest angle.
struct Window {
    stamp: Vec<u32>,
    token: u32,
    stack: Vec<u32>,
    half: [i32; 2],
}

impl Window {
    fn new(pool: &[Offset], k: i32) -> Self {
        let mx = pool.iter().map(|o| o.dix.abs()).max().unwrap_or(0);
        let my = pool.iter().map(|o| o.diy.abs()).max().unwrap_or(0);
        Self {
            stamp: vec![0; (2 * mx + 1) as usize * (2 * my + 1) as usize * k as usize],
            token: 0,
            stack: Vec::new(),
            half: [mx, my],
        }
    }

    fn clear(&mut self) {
        self.token = self.token.wrapping_add(1);
        if self.token == 0 {
            self.stamp.fill(0);
            self.token = 1;
        }
    }

    /// Mark the cell at offset `(x, y, z)`, `z >= 1`; false when it was marked before.
    fn mark(&mut self, x: i32, y: i32, z: i32) -> bool {
        let [mx, my] = self.half;
        debug_assert!(x.abs() <= mx && y.abs() <= my && z >= 1);
        let (w, h) = ((2 * mx + 1) as usize, (2 * my + 1) as usize);
        let at = (x + mx) as usize + w * ((y + my) as usize + h * (z - 1) as usize);
        let fresh = self.stamp[at] != self.token;
        self.stamp[at] = self.token;
        fresh
    }
}

struct Sweep<'a> {
    grid: &'a BlockGrid,
    /// Index of each block's cone in `cones`, or [`AIR`].
    slot: Vec<u32>,
    /// Offsets of the flattest cone, in `offset_ord` order.
    pool: Vec<Offset>,
    cones: Vec<DomainCone>,
    reduce: bool,
    k: i32,
}

impl Sweep<'_> {
    fn ijk(&self, node: usize) -> [i32; 3] {
        let (ix, iy, iz) = self.grid.ijk_of_node(node);
        [ix as i32, iy as i32, iz as i32]
    }

    /// The rock block at `at + (dx, dy, dz)` and its cone slot.
    fn rock(&self, at: [i32; 3], d: [i32; 3]) -> Option<(u32, u32)> {
        let to = self
            .grid
            .node_at(at[0] + d[0], at[1] + d[1], at[2] + d[2])?;
        let slot = self.slot[to as usize];
        (slot != AIR).then_some((to, slot))
    }

    fn bench_nodes(&self, iz: u32) -> Range<usize> {
        let n = self.grid.n_blocks();
        let first = |iz: u32| {
            let (mut lo, mut hi) = (0, n);
            while lo < hi {
                let mid = lo + (hi - lo) / 2;
                if self.grid.ijk_of_node(mid).2 < iz {
                    lo = mid + 1;
                } else {
                    hi = mid;
                }
            }
            lo
        };
        first(iz)..first(iz + 1)
    }

    /// Whether the cone of a block sits on rock of its own domain with no contact beside it.
    fn cone_is_clear(&self, at: [i32; 3], slot: u32) -> bool {
        // The far end of the cone is the likeliest to leave the domain or the grid.
        self.cones[slot as usize].full.iter().rev().all(|o| {
            self.rock(at, [o.dix, o.diy, o.diz])
                .is_some_and(|(_, s)| s == slot)
        }) && ring().all(|d| self.rock(at, d).is_none_or(|(_, s)| s == slot))
    }

    /// Put the blocks above `node` into `out`, nearest bench first. Returns whether the list is
    /// already reduced: a clear cone takes its lattice template.
    fn candidates(&self, node: usize, use_template: bool, out: &mut Vec<u32>) -> bool {
        out.clear();
        let slot = self.slot[node];
        let at = self.ijk(node);
        let cone = &self.cones[slot as usize];
        if use_template && self.cone_is_clear(at, slot) {
            out.extend(
                cone.reduced
                    .iter()
                    .filter_map(|o| Some(self.rock(at, [o.dix, o.diy, o.diz])?.0)),
            );
            return true;
        }
        let mut touching: Vec<u32> = Vec::new();
        for d in cone
            .full
            .iter()
            .map(|o| [o.dix, o.diy, o.diz])
            .chain(ring())
        {
            if let Some((_, s)) = self.rock(at, d)
                && s != slot
                && !touching.contains(&s)
            {
                touching.push(s);
            }
        }
        // An arc across a contact takes the flatter of the two angles, and the flatter cone
        // holds the steeper one, so the pair's cone is the union of both.
        for (p, o) in self.pool.iter().enumerate() {
            let own = cone.member[p];
            if !own && !touching.iter().any(|&s| self.cones[s as usize].member[p]) {
                continue;
            }
            if let Some((to, s)) = self.rock(at, [o.dix, o.diy, o.diz])
                && (own || self.cones[s as usize].member[p])
            {
                out.push(to);
            }
        }
        false
    }

    /// The seeds that are rock and every block above them.
    fn coverage(&self, seeds: &[bool]) -> Vec<bool> {
        let covered: Vec<AtomicBool> = seeds
            .par_iter()
            .zip(&self.slot)
            .map(|(&on, &slot)| AtomicBool::new(on && slot != AIR))
            .collect();
        for iz in 0..self.grid.nz() {
            // Arcs climb, so this bench is final once the benches below it are done.
            self.bench_nodes(iz)
                .into_par_iter()
                .with_min_len(CHUNK)
                .for_each_init(Vec::new, |out, node| {
                    if covered[node].load(Ordering::Relaxed) {
                        self.candidates(node, true, out);
                        for &to in out.iter() {
                            covered[to as usize].store(true, Ordering::Relaxed);
                        }
                    }
                });
        }
        covered.into_iter().map(AtomicBool::into_inner).collect()
    }

    /// Arcs of bench `iz`. `above` holds the benches over it, top bench first.
    fn bench_arcs(&self, iz: u32, above: &[Bench], covered: Option<&[bool]>) -> Bench {
        let nodes = self.bench_nodes(iz);
        let first = nodes.start;
        let parts: Vec<(Vec<u32>, Vec<u32>)> = nodes
            .clone()
            .into_par_iter()
            .step_by(CHUNK)
            .map_init(
                || (Window::new(&self.pool, self.k), Vec::new()),
                |(window, cands), start| {
                    let (mut lengths, mut targets) = (Vec::with_capacity(CHUNK), Vec::new());
                    for node in start..(start + CHUNK).min(nodes.end) {
                        let from = targets.len();
                        if self.slot[node] != AIR && covered.is_none_or(|c| c[node]) {
                            let reduced = self.candidates(node, self.reduce, cands);
                            if self.reduce && !reduced {
                                self.drop_implied(node, cands, above, window);
                            }
                            targets.extend_from_slice(cands);
                            targets[from..].sort_unstable();
                        }
                        lengths.push((targets.len() - from) as u32);
                    }
                    (lengths, targets)
                },
            )
            .collect();
        let mut bench = Bench {
            first,
            lengths: Vec::with_capacity(nodes.len()),
            offsets: Vec::with_capacity(nodes.len() + 1),
            targets: Vec::with_capacity(parts.iter().map(|p| p.1.len()).sum()),
        };
        bench.offsets.push(0);
        for (lengths, targets) in parts {
            for &len in &lengths {
                bench
                    .offsets
                    .push(bench.offsets[bench.offsets.len() - 1] + len as usize);
            }
            bench.lengths.extend(lengths);
            bench.targets.extend(targets);
        }
        bench
    }

    /// Drop each candidate that an earlier one already reaches through the benches above.
    fn drop_implied(
        &self,
        node: usize,
        cands: &mut Vec<u32>,
        above: &[Bench],
        window: &mut Window,
    ) {
        window.clear();
        let at = self.ijk(node);
        let top = self.grid.nz() as i32 - 1;
        let offset = |to: u32| {
            let [x, y, z] = self.ijk(to as usize);
            [x - at[0], y - at[1], z - at[2]]
        };
        cands.retain(|&to| {
            let [x, y, z] = offset(to);
            if !window.mark(x, y, z) {
                return false;
            }
            window.stack.push(to);
            while let Some(curr) = window.stack.pop() {
                let z = self.ijk(curr as usize)[2];
                for &next in above[(top - z) as usize].predecessors(curr) {
                    let [x, y, z] = offset(next);
                    // Predecessors are sorted, so the rest lie on this bench or higher.
                    if z > self.k {
                        break;
                    }
                    if window.mark(x, y, z) {
                        window.stack.push(next);
                    }
                }
            }
            true
        });
    }
}

fn is_air(density: Option<&[f64]>, node: usize) -> bool {
    match density {
        None => false,
        Some(rho) => {
            let value = rho[node];
            value == 0.0 || value.is_nan()
        }
    }
}

/// The 8 neighbours one bench up. They only detect a nearby domain contact, which a steep cone
/// can miss; whether an arc exists is decided by [`in_cone`] alone.
fn ring() -> impl Iterator<Item = [i32; 3]> {
    (-1..=1)
        .flat_map(|dx| (-1..=1).map(move |dy| [dx, dy, 1]))
        .filter(|&d| d != [0, 0, 1])
}

/// Grid azimuth in degrees. Wall azimuths are world azimuths, so a grid turned
/// about the vertical adds its azimuth to every offset. Dip and rake tilt the
/// benches, which M1 does not model.
fn level_azimuth(grid: &BlockGrid) -> Result<f64, MineplanningError> {
    let [azimuth, dip, rake] = grid.rotation;
    if dip != 0.0 || rake != 0.0 {
        return Err(MineplanningError::InvalidInput(format!(
            "slope precedence needs level benches; the grid rotation has dip {dip} and rake {rake}"
        )));
    }
    Ok(azimuth)
}

fn enumerate_offsets(
    dx: f64,
    dy: f64,
    dz: f64,
    k: i32,
    beta_min_deg: f64,
    azimuth0: f64,
) -> Result<Vec<Offset>, MineplanningError> {
    let beta = beta_min_deg.to_radians();
    if !(beta > 0.0 && beta < std::f64::consts::FRAC_PI_2) {
        return Err(MineplanningError::InvalidInput(
            "the slope table has no usable inter-ramp angle".into(),
        ));
    }
    let pad = dx.max(dy);
    let mut out = Vec::new();
    for diz in 1..=k {
        let r_lim = f64::from(diz) * dz / beta.tan() + pad;
        let max_x = index_bound(r_lim / dx)?;
        let max_y = index_bound(r_lim / dy)?;
        for dix in -max_x..=max_x {
            for diy in -max_y..=max_y {
                let vertical = dix == 0 && diy == 0 && diz == 1;
                let x = f64::from(dix) * dx;
                let y = f64::from(diy) * dy;
                let r = x.hypot(y);
                if dix == 0 && diy == 0 && diz != 1 {
                    continue;
                }
                if !(vertical || r <= r_lim + 1e-9) {
                    continue;
                }
                let theta = if r == 0.0 {
                    0.0
                } else {
                    (x.atan2(y).to_degrees() + azimuth0).rem_euclid(360.0)
                };
                out.push(Offset {
                    dix,
                    diy,
                    diz,
                    r,
                    r2: r * r,
                    theta,
                });
            }
        }
    }
    out.sort_by(offset_ord);
    out.dedup_by(|a, b| a.dix == b.dix && a.diy == b.diy && a.diz == b.diz);
    Ok(out)
}

fn index_bound(v: f64) -> Result<i32, MineplanningError> {
    if !v.is_finite() || v < 0.0 || v > f64::from(i32::MAX) {
        return Err(MineplanningError::InvalidInput(
            "slope cone is wider than the indexer can enumerate; increase the inter-ramp angle or lower max_bench_span".into(),
        ));
    }
    Ok(v.ceil() as i32)
}

fn in_cone(o: &Offset, beta_deg: f64, dz: f64) -> bool {
    if o.dix == 0 && o.diy == 0 {
        return o.diz == 1;
    }
    let beta = beta_deg.to_radians();
    if !(beta > 0.0 && beta < std::f64::consts::FRAC_PI_2) {
        return false;
    }
    let run = f64::from(o.diz) * dz / beta.tan();
    o.r <= run + 1e-9
}

/// A cone that never reaches the next block sideways would let a wall stand vertical, so each
/// horizontal grid direction needs a span of at least `block * tan(beta) / dz` benches.
fn check_span(
    grid: &BlockGrid,
    slopes: &SlopeSectorTable,
    code: i32,
    build: &PrecedenceBuild,
    azimuth0: f64,
) -> Result<(), MineplanningError> {
    for (axis, theta) in [(0, 90.0), (0, 270.0), (1, 0.0), (1, 180.0)] {
        if grid.count[axis] < 2 {
            continue;
        }
        let azimuth = (theta + azimuth0).rem_euclid(360.0);
        let beta = slopes.inter_ramp_angle(code, azimuth, build.use_ramp_allowance)?;
        let need = (grid.size[axis] * beta.to_radians().tan() / grid.size[2] - 1e-9).ceil();
        if f64::from(build.max_bench_span) < need {
            return Err(MineplanningError::InvalidInput(format!(
                "max_bench_span {} is too short for domain {code}: at {beta:.1} degrees the cone \
                 reaches the next block only after {need} benches; pass max_bench_span >= {need}",
                build.max_bench_span
            )));
        }
    }
    Ok(())
}

fn offset_ord(a: &Offset, b: &Offset) -> std::cmp::Ordering {
    a.diz
        .cmp(&b.diz)
        .then(a.r2.total_cmp(&b.r2))
        .then(a.dix.cmp(&b.dix))
        .then(a.diy.cmp(&b.diy))
}

fn reduce_template(full: &[Offset], k: i32) -> Vec<Offset> {
    if full.is_empty() {
        return Vec::new();
    }
    let mx = full.iter().map(|o| o.dix.abs()).max().unwrap_or(0);
    let my = full.iter().map(|o| o.diy.abs()).max().unwrap_or(0);
    let allowed = full.iter().map(|o| (o.dix, o.diy, o.diz)).collect();
    let mut reachable = Reach::new(mx, my, k, allowed);
    let mut reduced: Vec<Offset> = Vec::new();
    let mut by_level: Vec<Vec<Offset>> = vec![Vec::new(); k as usize + 1];
    for o in full {
        if o.diz >= 1 && (o.diz as usize) < by_level.len() {
            by_level[o.diz as usize].push(*o);
        }
    }
    for level in &mut by_level {
        level.sort_by(offset_ord);
    }
    for diz in 1..=k {
        let reach_snap = reachable.order.clone();
        let red_snap = reduced.clone();
        for &(ux, uy, uz) in &reach_snap {
            for v in &red_snap {
                if uz + v.diz == diz {
                    reachable.mark(ux + v.dix, uy + v.diy, diz);
                }
            }
        }
        for o in &by_level[diz as usize] {
            if reachable.contains(o.dix, o.diy, o.diz) {
                continue;
            }
            reduced.push(*o);
            let n_bases = reachable.order.len();
            for b in 0..n_bases {
                let (ux, uy, uz) = reachable.order[b];
                let wz = uz + o.diz;
                if wz <= k {
                    reachable.mark(ux + o.dix, uy + o.diy, wz);
                }
            }
        }
    }
    reduced
}

#[cfg(test)]
mod tests {
    use super::*;
    use mineplanning_core::{AzimuthInterp, SlopeSectorRow};

    fn row(domain: i32, azimuth: f64, face: f64, beta: f64) -> SlopeSectorRow {
        let berm = 10.0 * (1.0 / beta.to_radians().tan() - 1.0 / face.to_radians().tan());
        SlopeSectorRow {
            domain,
            azimuth_deg: azimuth,
            face_angle_deg: face,
            bench_height_m: 10.0,
            berm_width_m: berm,
            min_berm_width_m: 0.5,
            inter_ramp_deg: Some(beta),
            ramp_allowance_deg: None,
        }
    }

    fn grid(nx: u32, ny: u32, nz: u32) -> BlockGrid {
        BlockGrid::regular(
            [0.0, 0.0, 0.0],
            [10.0, 10.0, 10.0],
            [nx, ny, nz],
            [0.0, 0.0, 0.0],
            None,
            Some("m".into()),
        )
        .unwrap()
    }

    fn closures_match(dense: &PrecedenceGraph, red: &PrecedenceGraph) {
        let n = dense.n_nodes() as usize;
        assert!(red.n_arcs() < dense.n_arcs());
        for i in 0..n {
            let mut mask = vec![false; n];
            mask[i] = true;
            assert_eq!(red.closure_of(&mask), dense.closure_of(&mask), "block {i}");
        }
    }

    #[test]
    fn constant_slope_reduction_preserves_closure() {
        let grid = grid(6, 6, 4);
        let slopes =
            SlopeSectorTable::new(vec![row(1, 0.0, 60.0, 45.0)], AzimuthInterp::Cosine).unwrap();
        let domain = vec![1; grid.n_blocks()];
        let density = vec![2.5; grid.n_blocks()];
        let mut build = PrecedenceBuild {
            max_bench_span: 3,
            use_ramp_allowance: true,
            reduce: false,
            memory_budget_bytes: None,
        };
        let dense =
            build_slope_precedence(&grid, &domain, Some(&density), &slopes, None, &build).unwrap();
        build.reduce = true;
        let red =
            build_slope_precedence(&grid, &domain, Some(&density), &slopes, None, &build).unwrap();
        closures_match(&dense, &red);
    }

    #[test]
    fn two_domains_keep_the_same_closure() {
        let grid = grid(8, 4, 4);
        let slopes = SlopeSectorTable::new(
            vec![
                row(1, 0.0, 60.0, 45.0),
                row(2, 0.0, 60.0, 38.0),
                row(2, 180.0, 70.0, 50.0),
            ],
            AzimuthInterp::Cosine,
        )
        .unwrap();
        let mut domain = vec![1; grid.n_blocks()];
        for i in 0..grid.n_blocks() {
            let (ix, _, _) = grid.ijk_of_node(i);
            if ix >= 4 {
                domain[i] = 2;
            }
        }
        let density = vec![2.5; grid.n_blocks()];
        let mut build = PrecedenceBuild {
            max_bench_span: 3,
            use_ramp_allowance: true,
            reduce: false,
            memory_budget_bytes: None,
        };
        let dense =
            build_slope_precedence(&grid, &domain, Some(&density), &slopes, None, &build).unwrap();
        build.reduce = true;
        let red =
            build_slope_precedence(&grid, &domain, Some(&density), &slopes, None, &build).unwrap();
        closures_match(&dense, &red);
    }

    #[test]
    fn azimuth_of_the_cardinal_offsets() {
        let east = enumerate_offsets(10.0, 10.0, 10.0, 1, 45.0, 0.0)
            .unwrap()
            .into_iter()
            .find(|o| o.dix == 1 && o.diy == 0)
            .unwrap();
        assert!((east.theta - 90.0).abs() < 1e-9);
        let north = enumerate_offsets(10.0, 10.0, 10.0, 1, 45.0, 0.0)
            .unwrap()
            .into_iter()
            .find(|o| o.dix == 0 && o.diy == 1)
            .unwrap();
        assert!(north.theta.abs() < 1e-9 || (north.theta - 360.0).abs() < 1e-9);
    }

    #[test]
    fn tiny_budget_is_rejected() {
        let grid = grid(4, 4, 3);
        let slopes =
            SlopeSectorTable::new(vec![row(1, 0.0, 60.0, 45.0)], AzimuthInterp::Cosine).unwrap();
        let domain = vec![1; grid.n_blocks()];
        let err = build_slope_precedence(
            &grid,
            &domain,
            None,
            &slopes,
            None,
            &PrecedenceBuild {
                max_bench_span: 2,
                use_ramp_allowance: true,
                reduce: true,
                memory_budget_bytes: Some(1),
            },
        )
        .unwrap_err();
        assert!(matches!(err, MineplanningError::MemoryLimitExceeded { .. }));
    }
}
