use std::sync::atomic::{AtomicBool, Ordering};

use mineplanning_core::{
    BlockGrid, Layout, MemoryBudget, MineplanningError, SlopeSectorTable, check_density,
    is_air_density,
};
use mineplanning_solver::PrecedenceGraph;
use rayon::prelude::*;

/// Fixed chunk length. Parallel sweeps split on this size, not on the thread count.
const CHUNK: usize = 256;

/// Validation chunk length for parallel density and domain checks.
const VALIDATE_CHUNK: usize = 4096;

/// Cone slot of an air block.
const AIR: u32 = u32::MAX;

/// Max domain code using a flat direct lookup table instead of binary search.
const MAX_DENSE_DOMAIN_CODE: i32 = 4096;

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
    full_by_node_ord: Vec<Offset>,
    reduced: Vec<Offset>,
    reduced_by_node_ord: Vec<Offset>,
    /// Linear index strides `dix + nx * (diy + ny * diz)` in ascending node order (Regular layout).
    full_linear_strides: Vec<isize>,
    reduced_linear_strides: Vec<isize>,
    /// Whether the cone holds each offset of the pool.
    member: Vec<bool>,
    /// Horizontal run per bench `dz / tan(beta(domain, theta))` for each offset in `pool`.
    run_per_bench: Vec<f64>,
}

struct Reach {
    set: Vec<bool>,
    order: Vec<(i32, i32, i32)>,
    allowed: Vec<bool>,
    mx: i32,
    my: i32,
    k: i32,
    w: usize,
    h: usize,
}

impl Reach {
    fn new(mx: i32, my: i32, k: i32, full: &[Offset]) -> Self {
        let w = (2 * mx + 1) as usize;
        let h = (2 * my + 1) as usize;
        let total = w * h * (k as usize + 1);
        let mut allowed = vec![false; total];
        for o in full {
            if o.diz >= 0 && o.diz <= k && o.dix.abs() <= mx && o.diy.abs() <= my {
                let idx = (o.dix + mx) as usize + w * ((o.diy + my) as usize + h * o.diz as usize);
                allowed[idx] = true;
            }
        }
        let mut set = vec![false; total];
        let origin = mx as usize + w * my as usize;
        set[origin] = true;
        Self {
            set,
            order: vec![(0, 0, 0)],
            allowed,
            mx,
            my,
            k,
            w,
            h,
        }
    }

    #[inline]
    fn idx(&self, x: i32, y: i32, z: i32) -> usize {
        (x + self.mx) as usize + self.w * ((y + self.my) as usize + self.h * z as usize)
    }

    #[inline]
    fn mark(&mut self, x: i32, y: i32, z: i32) -> bool {
        if z < 0 || z > self.k || x.abs() > self.mx || y.abs() > self.my {
            return false;
        }
        let at = self.idx(x, y, z);
        if (x != 0 || y != 0 || z != 0) && !self.allowed[at] {
            return false;
        }
        if !self.set[at] {
            self.set[at] = true;
            self.order.push((x, y, z));
            true
        } else {
            false
        }
    }

    #[inline]
    fn contains(&self, x: i32, y: i32, z: i32) -> bool {
        self.set[self.idx(x, y, z)]
    }
}

#[inline]
fn min_indexed_err(
    a: Option<(usize, MineplanningError)>,
    b: Option<(usize, MineplanningError)>,
) -> Option<(usize, MineplanningError)> {
    match (a, b) {
        (None, x) | (x, None) => x,
        (Some(ea), Some(eb)) => Some(if ea.0 <= eb.0 { ea } else { eb }),
    }
}

#[inline]
fn node_offset_ord(a: &Offset, b: &Offset) -> std::cmp::Ordering {
    a.diz
        .cmp(&b.diz)
        .then(a.diy.cmp(&b.diy))
        .then(a.dix.cmp(&b.dix))
}

/// Compute a conservative `definitely_clear[node]` map in O(N) via 3-pass separable dilation.
/// Whenever `definitely_clear[node]` is true, every cell in the bounding box
/// `[ix - rx ..= ix + rx] x [iy - ry ..= iy + ry] x [iz ..= iz + k]` lies inside the grid,
/// is non-air rock, and belongs to the same domain as `node`, so `cone_is_clear` is guaranteed
/// true without scanning the cone.
fn compute_definitely_clear(
    grid: &BlockGrid,
    slot: &[u32],
    cones: &[DomainCone],
    k: i32,
) -> Option<Vec<bool>> {
    if cones.is_empty() {
        return None;
    }
    let nx = grid.nx() as usize;
    let ny = grid.ny() as usize;
    let nz = grid.nz() as usize;
    let rx = cones
        .iter()
        .flat_map(|c| c.full.iter())
        .map(|o| o.dix.abs())
        .max()
        .unwrap_or(0)
        .max(1) as usize;
    let ry = cones
        .iter()
        .flat_map(|c| c.full.iter())
        .map(|o| o.diy.abs())
        .max()
        .unwrap_or(0)
        .max(1) as usize;
    let rz = k as usize;
    if 2 * rx >= nx || 2 * ry >= ny || rz >= nz {
        return None;
    }
    let plane = nx.checked_mul(ny)?;
    let parent_n = plane.checked_mul(nz)?;
    let n = grid.n_blocks();
    if grid.layout == Layout::Masked && parent_n > 4usize.saturating_mul(n.max(1)) {
        return None;
    }

    let masked_parent_slot: Vec<u32>;
    let cell_slot: &[u32] = match grid.layout {
        Layout::Regular => slot,
        Layout::Masked => {
            masked_parent_slot = {
                let mut v = vec![AIR; parent_n];
                for (node, &s) in slot.iter().enumerate() {
                    let (ix, iy, iz) = grid.ijk_of_node(node);
                    v[grid.parent_linear(ix, iy, iz) as usize] = s;
                }
                v
            };
            &masked_parent_slot
        }
    };

    let single_domain = cones.len() == 1;
    let mut dirty = vec![0u8; parent_n];
    dirty
        .par_chunks_mut(plane)
        .enumerate()
        .for_each(|(z, out_plane)| {
            let z_base = z * plane;
            if single_domain {
                let src = &cell_slot[z_base..z_base + plane];
                for (dst, &s) in out_plane.iter_mut().zip(src) {
                    *dst = u8::from(s == AIR);
                }
            } else {
                let has_z_next = z + 1 < nz;
                for y in 0..ny {
                    let y_off = y * nx;
                    let has_y_next = y + 1 < ny;
                    for x in 0..nx {
                        let idx = z_base + y_off + x;
                        let s = cell_slot[idx];
                        let is_dirty = s == AIR
                            || (x + 1 < nx && cell_slot[idx + 1] != s)
                            || (has_y_next && cell_slot[idx + nx] != s)
                            || (has_z_next && cell_slot[idx + plane] != s);
                        out_plane[y_off + x] = u8::from(is_dirty);
                    }
                }
            }
        });

    // Pass 1: 1D dilation along X by `rx` (also marking border `x < rx || x + rx >= nx`).
    let mut buf_x = vec![0u8; parent_n];
    buf_x
        .par_chunks_mut(plane)
        .zip(dirty.par_chunks(plane))
        .for_each(|(out_plane, in_plane)| {
            for y in 0..ny {
                let row_in = &in_plane[y * nx..(y + 1) * nx];
                let row_out = &mut out_plane[y * nx..(y + 1) * nx];
                let mut dist = rx + 1;
                for x in 0..nx {
                    if row_in[x] != 0 {
                        dist = 0;
                    } else if dist <= rx {
                        dist += 1;
                    }
                    row_out[x] = u8::from(dist <= rx || x < rx || x + rx >= nx);
                }
                let mut dist = rx + 1;
                for x in (0..nx).rev() {
                    if row_in[x] != 0 {
                        dist = 0;
                    } else if dist <= rx {
                        dist += 1;
                    }
                    if dist <= rx {
                        row_out[x] = 1;
                    }
                }
            }
        });

    // Pass 2: 1D dilation along Y by `ry` (also marking border `y < ry || y + ry >= ny`).
    // Reuse `dirty` as the output buffer.
    let buf_xy = &mut dirty;
    buf_xy
        .par_chunks_mut(plane)
        .zip(buf_x.par_chunks(plane))
        .for_each_init(
            || vec![0usize; nx],
            |dist_y, (out_plane, in_plane)| {
                dist_y.fill(ry + 1);
                for y in 0..ny {
                    let row_in = &in_plane[y * nx..(y + 1) * nx];
                    let row_out = &mut out_plane[y * nx..(y + 1) * nx];
                    let y_border = y < ry || y + ry >= ny;
                    for x in 0..nx {
                        if row_in[x] != 0 {
                            dist_y[x] = 0;
                        } else if dist_y[x] <= ry {
                            dist_y[x] += 1;
                        }
                        row_out[x] = u8::from(y_border || dist_y[x] <= ry);
                    }
                }
                dist_y.fill(ry + 1);
                for y in (0..ny).rev() {
                    let row_in = &in_plane[y * nx..(y + 1) * nx];
                    let row_out = &mut out_plane[y * nx..(y + 1) * nx];
                    for x in 0..nx {
                        if row_in[x] != 0 {
                            dist_y[x] = 0;
                        } else if dist_y[x] <= ry {
                            dist_y[x] += 1;
                        }
                        if dist_y[x] <= ry {
                            row_out[x] = 1;
                        }
                    }
                }
            },
        );
    drop(buf_x);

    // Pass 3: upward 1D dilation along Z by `rz` (backward sweep `z = nz - 1 ..= 0`).
    let mut clear_parent = vec![false; parent_n];
    let mut next_dirty_z = vec![nz; plane];
    for z in (0..nz).rev() {
        let in_plane = &buf_xy[z * plane..(z + 1) * plane];
        let out_plane = &mut clear_parent[z * plane..(z + 1) * plane];
        let limit = z + rz;
        if plane >= 4096 {
            out_plane
                .par_chunks_mut(4096)
                .zip(in_plane.par_chunks(4096))
                .zip(next_dirty_z.par_chunks_mut(4096))
                .for_each(|((out_c, in_c), next_c)| {
                    for i in 0..out_c.len() {
                        if in_c[i] != 0 {
                            next_c[i] = z;
                        }
                        out_c[i] = next_c[i] > limit;
                    }
                });
        } else {
            for i in 0..plane {
                if in_plane[i] != 0 {
                    next_dirty_z[i] = z;
                }
                out_plane[i] = next_dirty_z[i] > limit;
            }
        }
    }

    match grid.layout {
        Layout::Regular => Some(clear_parent),
        Layout::Masked => {
            let clear: Vec<bool> = (0..n)
                .into_par_iter()
                .map(|node| {
                    let (ix, iy, iz) = grid.ijk_of_node(node);
                    clear_parent[grid.parent_linear(ix, iy, iz) as usize]
                })
                .collect();
            Some(clear)
        }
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
        let first_err = rho
            .par_chunks(VALIDATE_CHUNK)
            .enumerate()
            .map(|(chunk, slice)| {
                let base = chunk * VALIDATE_CHUNK;
                for (j, &value) in slice.iter().enumerate() {
                    if let Err(e) = check_density(value, base + j) {
                        return Some((base + j, e));
                    }
                }
                None
            })
            .reduce(|| None, min_indexed_err);
        if let Some((_, err)) = first_err {
            return Err(err);
        }
    }
    if build.max_bench_span < 1 || build.max_bench_span > i32::MAX as u32 {
        return Err(MineplanningError::InvalidInput(
            "max_bench_span must be in 1..=2147483647".into(),
        ));
    }
    let k = build.max_bench_span as i32;
    let azimuth0 = grid.check_level_benches("slope precedence")?;

    // Parallel domain validation + unique used domain collection with deterministic first-error reporting.
    let (first_dom_err, small_mask, mut large_codes) = domain
        .par_chunks(VALIDATE_CHUNK)
        .enumerate()
        .map(|(chunk, dom_slice)| {
            let base = chunk * VALIDATE_CHUNK;
            let mut mask = 0u64;
            let mut extra: Vec<i32> = Vec::new();
            for (j, &code) in dom_slice.iter().enumerate() {
                let i = base + j;
                if is_air(density, i) {
                    continue;
                }
                if code < 0 {
                    return (
                        Some((
                            i,
                            MineplanningError::InvalidInput(format!(
                                "domain[{i}] is {code}; a rock block cannot use the missing code -1"
                            )),
                        )),
                        0u64,
                        Vec::new(),
                    );
                }
                if !slopes.has_domain(code) {
                    return (
                        Some((
                            i,
                            MineplanningError::InvalidInput(format!(
                                "domain {code} is on a rock block and is not in the slope table"
                            )),
                        )),
                        0u64,
                        Vec::new(),
                    );
                }
                if code < 64 {
                    mask |= 1u64 << (code as u32);
                } else if !extra.contains(&code) {
                    extra.push(code);
                }
            }
            (None, mask, extra)
        })
        .reduce(
            || (None, 0u64, Vec::new()),
            |(ea, ma, mut xa), (eb, mb, xb)| {
                let err = min_indexed_err(ea, eb);
                if err.is_some() {
                    return (err, 0, Vec::new());
                }
                for c in xb {
                    if !xa.contains(&c) {
                        xa.push(c);
                    }
                }
                (None, ma | mb, xa)
            },
        );
    if let Some((_, err)) = first_dom_err {
        return Err(err);
    }
    let mut used: Vec<i32> = Vec::new();
    let mut rem = small_mask;
    while rem != 0 {
        let bit = rem.trailing_zeros() as i32;
        used.push(bit);
        rem &= rem - 1;
    }
    if !large_codes.is_empty() {
        large_codes.sort_unstable();
        large_codes.dedup();
        used.extend(large_codes);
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
    let is_regular = grid.layout == Layout::Regular;
    let nx_i = grid.nx() as isize;
    let ny_i = grid.ny() as isize;
    let mut cones: Vec<DomainCone> = Vec::with_capacity(used.len());
    for code in used {
        check_span(grid, slopes, code, build, azimuth0)?;
        let mut member = Vec::with_capacity(pool.len());
        let mut run_per_bench = Vec::with_capacity(pool.len());
        for o in &pool {
            let beta = slopes.inter_ramp_angle(code, o.theta, build.use_ramp_allowance)?;
            member.push(in_cone(o, beta, grid.size[2]));
            run_per_bench.push(grid.size[2] / beta.to_radians().tan());
        }
        let full: Vec<Offset> = pool
            .iter()
            .zip(&member)
            .filter_map(|(o, &inside)| inside.then_some(*o))
            .collect();
        let mut full_by_node_ord = full.clone();
        full_by_node_ord.sort_unstable_by(node_offset_ord);
        let reduced = reduce_template(&full, k);
        let mut reduced_by_node_ord = reduced.clone();
        reduced_by_node_ord.sort_unstable_by(node_offset_ord);
        let full_linear_strides = if is_regular {
            full_by_node_ord
                .iter()
                .map(|o| o.dix as isize + nx_i * (o.diy as isize + ny_i * o.diz as isize))
                .collect()
        } else {
            Vec::new()
        };
        let reduced_linear_strides = if is_regular {
            reduced_by_node_ord
                .iter()
                .map(|o| o.dix as isize + nx_i * (o.diy as isize + ny_i * o.diz as isize))
                .collect()
        } else {
            Vec::new()
        };
        cones.push(DomainCone {
            code,
            full,
            full_by_node_ord,
            reduced,
            reduced_by_node_ord,
            full_linear_strides,
            reduced_linear_strides,
            member,
            run_per_bench,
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

    // Dense table lookup for small domain codes, binary search over sorted cone codes otherwise.
    let slot: Vec<u32> = if cones.is_empty() {
        vec![AIR; n]
    } else if cones.last().unwrap().code <= MAX_DENSE_DOMAIN_CODE {
        let max_code = cones.last().unwrap().code as usize;
        let mut code_to_slot = vec![AIR; max_code + 1];
        for (s, c) in cones.iter().enumerate() {
            code_to_slot[c.code as usize] = s as u32;
        }
        (0..n)
            .into_par_iter()
            .map(|i| {
                if is_air(density, i) {
                    AIR
                } else {
                    code_to_slot[domain[i] as usize]
                }
            })
            .collect()
    } else {
        let codes: Vec<i32> = cones.iter().map(|c| c.code).collect();
        (0..n)
            .into_par_iter()
            .map(|i| {
                if is_air(density, i) {
                    AIR
                } else {
                    codes
                        .binary_search(&domain[i])
                        .expect("validated domain code") as u32
                }
            })
            .collect()
    };

    let union_indices: Vec<usize> = (0..pool.len())
        .filter(|&p| cones.iter().any(|c| c.member[p]))
        .collect();

    let box_rx = cones
        .iter()
        .flat_map(|c| c.full.iter())
        .map(|o| o.dix.abs())
        .max()
        .unwrap_or(0)
        .max(1);
    let box_ry = cones
        .iter()
        .flat_map(|c| c.full.iter())
        .map(|o| o.diy.abs())
        .max()
        .unwrap_or(0)
        .max(1);

    let definitely_clear = compute_definitely_clear(grid, &slot, &cones, k);

    let sweep = Sweep {
        grid,
        slot,
        pool,
        union_indices,
        cones,
        definitely_clear,
        is_regular,
        reduce: build.reduce,
        k,
        box_rx,
        box_ry,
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
    let k_usize = k as usize;
    for iz in (0..grid.nz()).rev() {
        let bench = sweep.bench_arcs(iz, &benches, covered.as_deref());
        benches.push(bench);
        if benches.len() > k_usize {
            let drop_idx = benches.len() - 1 - k_usize;
            benches[drop_idx].offsets = Vec::new();
        }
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
    offsets: Vec<u32>,
    targets: Vec<u32>,
}

impl Bench {
    #[inline]
    fn predecessors(&self, node: u32) -> &[u32] {
        let i = node as usize - self.first;
        &self.targets[self.offsets[i] as usize..self.offsets[i + 1] as usize]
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
    #[inline]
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
    /// Indices into `pool` that belong to at least one domain cone, in `offset_ord` order.
    union_indices: Vec<usize>,
    cones: Vec<DomainCone>,
    /// Conservative O(1) clear-cone flag per node (no false positives).
    definitely_clear: Option<Vec<bool>>,
    is_regular: bool,
    reduce: bool,
    k: i32,
    box_rx: i32,
    box_ry: i32,
}

impl Sweep<'_> {
    #[inline]
    fn ijk(&self, node: usize) -> [i32; 3] {
        let (ix, iy, iz) = self.grid.ijk_of_node(node);
        [ix as i32, iy as i32, iz as i32]
    }

    /// The rock block at `at + (dx, dy, dz)` and its cone slot.
    #[inline]
    fn rock(&self, at: [i32; 3], d: [i32; 3]) -> Option<(u32, u32)> {
        let to = self
            .grid
            .node_at(at[0] + d[0], at[1] + d[1], at[2] + d[2])?;
        let slot = self.slot[to as usize];
        (slot != AIR).then_some((to, slot))
    }

    /// Whether the cone of a block sits on rock of its own domain with no contact beside it.
    ///
    /// For single-domain models this checks `cone.full`. For multi-domain models it checks the
    /// full bounding box `[-rx..=rx] x [-ry..=ry] x [0..=k]` so no intermediate ray cell can
    /// touch another domain or air.
    fn cone_is_clear(&self, at: [i32; 3], slot: u32) -> bool {
        if self.cones.len() == 1 {
            return self.cones[slot as usize].full.iter().rev().all(|o| {
                self.rock(at, [o.dix, o.diy, o.diz])
                    .is_some_and(|(_, s)| s == slot)
            });
        }
        for dz in 0..=self.k {
            for dy in -self.box_ry..=self.box_ry {
                for dx in -self.box_rx..=self.box_rx {
                    if !self.rock(at, [dx, dy, dz]).is_some_and(|(_, s)| s == slot) {
                        return false;
                    }
                }
            }
        }
        true
    }

    /// Emit targets of a clear block directly in strictly ascending node order into `out`.
    #[inline]
    fn emit_clear_sorted(&self, node: usize, slot: u32, use_reduced: bool, out: &mut Vec<u32>) {
        let cone = &self.cones[slot as usize];
        if self.is_regular {
            let strides = if use_reduced {
                &cone.reduced_linear_strides
            } else {
                &cone.full_linear_strides
            };
            let base = node as isize;
            out.reserve(strides.len());
            for &stride in strides {
                out.push((base + stride) as u32);
            }
        } else {
            let at = self.ijk(node);
            let offsets = if use_reduced {
                &cone.reduced_by_node_ord
            } else {
                &cone.full_by_node_ord
            };
            out.reserve(offsets.len());
            for o in offsets {
                if let Some(to) = self
                    .grid
                    .node_at(at[0] + o.dix, at[1] + o.diy, at[2] + o.diz)
                {
                    out.push(to);
                }
            }
        }
    }

    /// Put the non-clear candidates above `node` into `out`, nearest bench first (`offset_ord`).
    ///
    /// Across domain contacts, each candidate ray accumulates horizontal run per traversed bench
    /// (`0.5 * run(A) + sum_{m=1..diz-1} run(mid_m) + 0.5 * run(B)`) so slope angles bend at
    /// contacts rather than projecting an upper domain's flat angle retroactively to the base.
    fn non_clear_candidates(&self, at: [i32; 3], slot: u32, out: &mut Vec<u32>) {
        out.clear();
        let cone = &self.cones[slot as usize];
        if self.cones.len() == 1 {
            for o in &cone.full {
                if let Some((to, _)) = self.rock(at, [o.dix, o.diy, o.diz]) {
                    out.push(to);
                }
            }
            return;
        }
        for &p in &self.union_indices {
            let o = self.pool[p];
            let Some((to, s_to)) = self.rock(at, [o.dix, o.diy, o.diz]) else {
                continue;
            };
            if o.dix == 0 && o.diy == 0 && o.diz == 1 {
                out.push(to);
                continue;
            }
            if s_to == slot && o.diz == 1 {
                if cone.member[p] {
                    out.push(to);
                }
                continue;
            }
            let c_a = cone.run_per_bench[p];
            let c_b = self.cones[s_to as usize].run_per_bench[p];
            let mut allow = 0.5 * (c_a + c_b);
            if o.diz > 1 {
                let inv_diz = 1.0 / f64::from(o.diz);
                for m in 1..o.diz {
                    let t = f64::from(m) * inv_diz;
                    let mx = (f64::from(o.dix) * t).round() as i32;
                    let my = (f64::from(o.diy) * t).round() as i32;
                    let c_m = match self.rock(at, [mx, my, m]) {
                        Some((_, sm)) => self.cones[sm as usize].run_per_bench[p],
                        None => c_a.max(c_b),
                    };
                    allow += c_m;
                }
            }
            if o.r <= allow + 1e-9 {
                out.push(to);
            }
        }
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
            self.grid
                .bench_node_range(iz)
                .into_par_iter()
                .with_min_len(CHUNK)
                .for_each_init(Vec::new, |out, node| {
                    if covered[node].load(Ordering::Relaxed) {
                        let slot = self.slot[node];
                        out.clear();
                        let fast_clear = self.definitely_clear.as_ref().is_some_and(|c| c[node]);
                        if fast_clear {
                            debug_assert!(self.cone_is_clear(self.ijk(node), slot));
                            self.emit_clear_sorted(node, slot, true, out);
                        } else {
                            let at = self.ijk(node);
                            if self.cones.len() == 1 && self.cone_is_clear(at, slot) {
                                self.emit_clear_sorted(node, slot, true, out);
                            } else {
                                self.non_clear_candidates(at, slot, out);
                            }
                        }
                        for &to in out.iter() {
                            let t = to as usize;
                            if !covered[t].load(Ordering::Relaxed) {
                                covered[t].store(true, Ordering::Relaxed);
                            }
                        }
                    }
                });
        }
        covered.into_iter().map(AtomicBool::into_inner).collect()
    }

    /// Arcs of bench `iz`. `above` holds the benches over it, top bench first.
    fn bench_arcs(&self, iz: u32, above: &[Bench], covered: Option<&[bool]>) -> Bench {
        let nodes = self.grid.bench_node_range(iz);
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
                        let slot = self.slot[node];
                        if slot != AIR && covered.is_none_or(|c| c[node]) {
                            let fast_clear =
                                self.definitely_clear.as_ref().is_some_and(|c| c[node]);
                            if fast_clear {
                                debug_assert!(self.cone_is_clear(self.ijk(node), slot));
                                self.emit_clear_sorted(node, slot, self.reduce, &mut targets);
                            } else {
                                let at = self.ijk(node);
                                if self.cones.len() == 1 && self.cone_is_clear(at, slot) {
                                    self.emit_clear_sorted(node, slot, self.reduce, &mut targets);
                                } else {
                                    self.non_clear_candidates(at, slot, cands);
                                    if self.reduce {
                                        self.drop_implied(node, cands, above, window);
                                    }
                                    targets.extend_from_slice(cands);
                                    targets[from..].sort_unstable();
                                }
                            }
                        }
                        lengths.push((targets.len() - from) as u32);
                    }
                    (lengths, targets)
                },
            )
            .collect();
        let total_targets: usize = parts.iter().map(|p| p.1.len()).sum();
        let mut bench = Bench {
            first,
            lengths: Vec::with_capacity(nodes.len()),
            offsets: Vec::with_capacity(nodes.len() + 1),
            targets: Vec::with_capacity(total_targets),
        };
        bench.offsets.push(0);
        let mut acc = 0u32;
        for (lengths, targets) in parts {
            for &len in &lengths {
                acc += len;
                bench.offsets.push(acc);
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

#[inline]
fn is_air(density: Option<&[f64]>, node: usize) -> bool {
    density.is_some_and(|rho| is_air_density(rho[node]))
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
    let mut reachable = Reach::new(mx, my, k, full);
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

    #[test]
    fn clear_cone_dilation_fast_path_preserves_exact_closures_on_multi_domain_and_masked() {
        let g = grid(14, 14, 7);
        let slopes = SlopeSectorTable::new(
            vec![row(1, 0.0, 60.0, 45.0), row(2, 0.0, 65.0, 38.0)],
            AzimuthInterp::Cosine,
        )
        .unwrap();
        let n = g.n_blocks();
        let mut domain = vec![1; n];
        let mut density = vec![2.5; n];
        for i in 0..n {
            let (ix, iy, iz) = g.ijk_of_node(i);
            if ix >= 7 {
                domain[i] = 2;
            }
            if iz == 6 && ix == 3 && iy == 4 {
                density[i] = 0.0;
            }
            if iz == 4 && ix == 9 && iy == 8 {
                density[i] = 0.0;
            }
        }
        let mut build = PrecedenceBuild {
            max_bench_span: 3,
            use_ramp_allowance: false,
            reduce: false,
            memory_budget_bytes: None,
        };
        let dense =
            build_slope_precedence(&g, &domain, Some(&density), &slopes, None, &build).unwrap();
        build.reduce = true;
        let red =
            build_slope_precedence(&g, &domain, Some(&density), &slopes, None, &build).unwrap();
        assert!(red.n_arcs() < dense.n_arcs());
        for sample in (0..n).step_by(17) {
            let mut mask = vec![false; n];
            mask[sample] = true;
            assert_eq!(
                red.closure_of(&mask),
                dense.closure_of(&mask),
                "regular block {sample}"
            );
        }

        // Also exercise masked layout + seeds coverage.
        let keep_indices: Vec<u64> = (0..n as u64).filter(|&p| p % 19 != 0).collect();
        let masked = BlockGrid::masked(
            [0.0, 0.0, 0.0],
            [10.0, 10.0, 10.0],
            [14, 14, 7],
            [0.0, 0.0, 0.0],
            keep_indices.clone(),
            None,
            Some("m".into()),
        )
        .unwrap();
        let m_dom: Vec<i32> = keep_indices.iter().map(|&p| domain[p as usize]).collect();
        let m_den: Vec<f64> = keep_indices.iter().map(|&p| density[p as usize]).collect();
        let mut seeds = vec![false; masked.n_blocks()];
        seeds[masked.n_blocks() / 3] = true;
        build.reduce = false;
        let m_dense =
            build_slope_precedence(&masked, &m_dom, Some(&m_den), &slopes, Some(&seeds), &build)
                .unwrap();
        build.reduce = true;
        let m_red =
            build_slope_precedence(&masked, &m_dom, Some(&m_den), &slopes, Some(&seeds), &build)
                .unwrap();
        assert_eq!(m_red.closure_of(&seeds), m_dense.closure_of(&seeds));
    }

    #[test]
    fn horizontal_domain_contact_bends_at_contact_without_retroactive_shelf() {
        // 60 deg fresh rock on z=0..=2 beneath 30 deg weathered overburden on z=3..=5.
        let g = grid(21, 11, 6);
        let n = g.n_blocks();
        let slopes = SlopeSectorTable::new(
            vec![row(1, 0.0, 75.0, 60.0), row(2, 0.0, 50.0, 30.0)],
            AzimuthInterp::Cosine,
        )
        .unwrap();
        let mut domain = vec![1; n];
        for i in 0..n {
            let (_, _, iz) = g.ijk_of_node(i);
            if iz >= 3 {
                domain[i] = 2;
            }
        }
        let build_red = PrecedenceBuild {
            max_bench_span: 4,
            use_ramp_allowance: false,
            reduce: true,
            memory_budget_bytes: None,
        };
        let build_dense = PrecedenceBuild {
            reduce: false,
            ..build_red.clone()
        };
        let red = build_slope_precedence(&g, &domain, None, &slopes, None, &build_red).unwrap();
        let dense = build_slope_precedence(&g, &domain, None, &slopes, None, &build_dense).unwrap();

        let seed_node = g.node_at(10, 5, 0).unwrap() as usize;
        let mut seed = vec![false; n];
        seed[seed_node] = true;
        let closed = red.closure_of(&seed);
        assert_eq!(closed, dense.closure_of(&seed));

        let max_dx = |iz: u32| -> i32 {
            (0..n)
                .filter(|&i| closed[i] && g.ijk_of_node(i).2 == iz)
                .map(|i| (g.ijk_of_node(i).0 as i32 - 10).abs())
                .max()
                .unwrap_or(0)
        };
        // Analytical cumulative run from z=0 centre (5 m) to bench z centre:
        // z=2 (25 m): 20*cot(60) = 11.55 m -> max_dx = 1 (10 m)
        // z=3 (35 m): 25*cot(60) + 5*cot(30) = 23.09 m -> max_dx = 2 (20 m, NOT 50 m shelf!)
        // z=5 (55 m): 25*cot(60) + 25*cot(30) = 57.74 m -> max_dx = 5 (50 m, NOT 80 m!)
        assert_eq!(max_dx(2), 1);
        assert_eq!(max_dx(3), 2);
        assert!(
            max_dx(5) <= 6,
            "top bench over-flattened: max_dx={}",
            max_dx(5)
        );
    }
}
