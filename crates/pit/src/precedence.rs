use std::collections::{BTreeMap, BTreeSet, HashSet};

use mineplanning_core::{BlockGrid, MemoryBudget, MineplanningError, SlopeSectorTable};
use mineplanning_solver::PrecedenceGraph;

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
    full: Vec<Offset>,
    reduced: Vec<Offset>,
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
pub fn build_slope_precedence(
    grid: &BlockGrid,
    domain: &[i32],
    density: Option<&[f64]>,
    slopes: &SlopeSectorTable,
    build: &PrecedenceBuild,
) -> Result<PrecedenceGraph, MineplanningError> {
    let n = grid.n_blocks();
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
    let mut cones: BTreeMap<i32, DomainCone> = BTreeMap::new();
    for code in used {
        check_span(grid, slopes, code, build, azimuth0)?;
        let full: Vec<Offset> = pool
            .iter()
            .copied()
            .filter(|o| {
                let beta = slopes
                    .inter_ramp_angle(code, o.theta, build.use_ramp_allowance)
                    .expect("domain was checked");
                in_cone(o, beta, grid.size[2])
            })
            .collect();
        let reduced = reduce_template(&full, k);
        cones.insert(code, DomainCone { full, reduced });
    }

    let budget = MemoryBudget::resolve(build.memory_budget_bytes);
    let n_u = n as u64;
    let per_block = cones
        .values()
        .map(|c| {
            if build.reduce {
                c.reduced.len()
            } else {
                c.full.len()
            }
        })
        .max()
        .unwrap_or(0) as u64;
    let arcs_est = n_u.saturating_mul(per_block);
    let bytes = n_u
        .saturating_mul(8)
        .saturating_add(arcs_est.saturating_mul(8));
    budget.ensure(
        bytes,
        "the slope cone is wider than the memory budget; lower max_bench_span or pass a larger memory_budget_bytes",
    )?;

    let mut by_bench: Vec<Vec<usize>> = vec![Vec::new(); grid.nz() as usize];
    for node in 0..n {
        if !is_air(density, node) {
            let (_, _, iz) = grid.ijk_of_node(node);
            by_bench[iz as usize].push(node);
        }
    }

    let mut out_adj: Vec<Vec<u32>> = vec![Vec::new(); n];
    let mut stamp: Vec<u32> = vec![0; n];
    let mut token: u32 = 0;
    let mut dfs_stack: Vec<u32> = Vec::new();

    for iz_idx in (0..grid.nz() as usize).rev() {
        for &node in &by_bench[iz_idx] {
            let code = domain[node];
            let (ix, iy, iz) = grid.ijk_of_node(node);
            let cone = &cones[&code];
            if cone_is_clear(grid, domain, density, ix, iy, iz, code, &cone.full) {
                let src = if build.reduce {
                    &cone.reduced
                } else {
                    &cone.full
                };
                let mut targets = Vec::with_capacity(src.len());
                for o in src {
                    if let Some(to) =
                        grid.node_at(ix as i32 + o.dix, iy as i32 + o.diy, iz as i32 + o.diz)
                        && !is_air(density, to as usize)
                    {
                        targets.push(to);
                    }
                }
                out_adj[node] = targets;
            } else {
                let cands = contact_candidates(
                    grid,
                    domain,
                    density,
                    slopes,
                    &cones,
                    ix,
                    iy,
                    iz,
                    code,
                    build.use_ramp_allowance,
                )?;
                if build.reduce {
                    token = token.wrapping_add(1);
                    if token == 0 {
                        stamp.fill(0);
                        token = 1;
                    }
                    let iz_max = iz.saturating_add(build.max_bench_span);
                    let mut targets = Vec::new();
                    for o in &cands {
                        let Some(to) =
                            grid.node_at(ix as i32 + o.dix, iy as i32 + o.diy, iz as i32 + o.diz)
                        else {
                            continue;
                        };
                        if is_air(density, to as usize) || stamp[to as usize] == token {
                            continue;
                        }
                        targets.push(to);
                        stamp[to as usize] = token;
                        dfs_stack.push(to);
                        while let Some(curr) = dfs_stack.pop() {
                            for &next in &out_adj[curr as usize] {
                                let (_, _, next_iz) = grid.ijk_of_node(next as usize);
                                if next_iz <= iz_max && stamp[next as usize] != token {
                                    stamp[next as usize] = token;
                                    dfs_stack.push(next);
                                }
                            }
                        }
                    }
                    out_adj[node] = targets;
                } else {
                    let mut targets = Vec::with_capacity(cands.len());
                    for o in &cands {
                        if let Some(to) =
                            grid.node_at(ix as i32 + o.dix, iy as i32 + o.diy, iz as i32 + o.diz)
                            && !is_air(density, to as usize)
                        {
                            targets.push(to);
                        }
                    }
                    out_adj[node] = targets;
                }
            }
        }
    }

    let total_arcs: usize = out_adj.iter().map(Vec::len).sum();
    let mut arcs: Vec<(u32, u32)> = Vec::with_capacity(total_arcs);
    for (from, targets) in out_adj.into_iter().enumerate() {
        for to in targets {
            arcs.push((from as u32, to));
        }
    }
    PrecedenceGraph::from_arcs(n as u32, arcs)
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
fn ring(ix: u32, iy: u32, iz: u32) -> impl Iterator<Item = (i32, i32, i32)> {
    (-1..=1)
        .flat_map(|dx| (-1..=1).map(move |dy| (dx, dy)))
        .filter(|&d| d != (0, 0))
        .map(move |(dx, dy)| (ix as i32 + dx, iy as i32 + dy, iz as i32 + 1))
}

fn cone_is_clear(
    grid: &BlockGrid,
    domain: &[i32],
    density: Option<&[f64]>,
    ix: u32,
    iy: u32,
    iz: u32,
    code: i32,
    full: &[Offset],
) -> bool {
    for o in full {
        let Some(to) = grid.node_at(ix as i32 + o.dix, iy as i32 + o.diy, iz as i32 + o.diz) else {
            return false;
        };
        if is_air(density, to as usize) || domain[to as usize] != code {
            return false;
        }
    }
    ring(ix, iy, iz).all(|(x, y, z)| {
        grid.node_at(x, y, z)
            .is_none_or(|to| is_air(density, to as usize) || domain[to as usize] == code)
    })
}

fn contact_candidates(
    grid: &BlockGrid,
    domain: &[i32],
    density: Option<&[f64]>,
    slopes: &SlopeSectorTable,
    cones: &BTreeMap<i32, DomainCone>,
    ix: u32,
    iy: u32,
    iz: u32,
    code: i32,
    use_ramp: bool,
) -> Result<Vec<Offset>, MineplanningError> {
    let dz = grid.size[2];
    let mut touching = BTreeSet::new();
    let own = cones[&code]
        .full
        .iter()
        .map(|o| (ix as i32 + o.dix, iy as i32 + o.diy, iz as i32 + o.diz));
    for (x, y, z) in own.chain(ring(ix, iy, iz)) {
        let Some(to) = grid.node_at(x, y, z) else {
            continue;
        };
        if is_air(density, to as usize) {
            continue;
        }
        let other = domain[to as usize];
        if other != code {
            touching.insert(other);
        }
    }
    if touching.is_empty() {
        let mut cands = Vec::new();
        for o in &cones[&code].full {
            if grid
                .node_at(ix as i32 + o.dix, iy as i32 + o.diy, iz as i32 + o.diz)
                .is_some_and(|to| !is_air(density, to as usize))
            {
                cands.push(*o);
            }
        }
        return Ok(cands);
    }

    let mut seen = BTreeSet::new();
    let mut cands = Vec::new();
    for dom in std::iter::once(code).chain(touching) {
        for o in &cones[&dom].full {
            if !seen.insert((o.dix, o.diy, o.diz)) {
                continue;
            }
            let Some(to) = grid.node_at(ix as i32 + o.dix, iy as i32 + o.diy, iz as i32 + o.diz)
            else {
                continue;
            };
            if is_air(density, to as usize) {
                continue;
            }
            let other = domain[to as usize];
            let beta_i = slopes.inter_ramp_angle(code, o.theta, use_ramp)?;
            let beta_j = slopes.inter_ramp_angle(other, o.theta, use_ramp)?;
            if in_cone(o, beta_i.min(beta_j), dz) {
                cands.push(*o);
            }
        }
    }
    cands.sort_by(offset_ord);
    Ok(cands)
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
            build_slope_precedence(&grid, &domain, Some(&density), &slopes, &build).unwrap();
        build.reduce = true;
        let red = build_slope_precedence(&grid, &domain, Some(&density), &slopes, &build).unwrap();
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
            build_slope_precedence(&grid, &domain, Some(&density), &slopes, &build).unwrap();
        build.reduce = true;
        let red = build_slope_precedence(&grid, &domain, Some(&density), &slopes, &build).unwrap();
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
