//! Pillar conflict graph between stope candidates, its clique cover, and components.

use std::collections::{BTreeMap, BTreeSet, HashMap};

use mineplanning_core::{MineplanningError, from_json_str, to_json_string};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::framework::{FrameworkKind, StopeFramework};
use crate::rules::StopeRules;
use crate::section_dp::{StopeCandidate, StopeCandidatePool};
use crate::select::DesignAlternatives;
use crate::solid::{
    LatticeBox, Parallelepiped, aabb_distance, frame_of, interiors_overlap, lattice_distance,
    lattice_jacobian, parallelepiped_distance, parallelepiped_penetration, stope_envelope,
    to_world,
};

/// How touching stopes are treated.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PillarMode {
    /// Open stoping: every pair keeps a full pillar, so touching stopes conflict.
    Pillar,
    /// Backfilled primary and secondary stopes: touching stopes are compatible, thin rock
    /// slivers are not.
    Fill,
}

impl PillarMode {
    pub fn parse(text: &str) -> Result<Self, MineplanningError> {
        match text {
            "pillar" => Ok(Self::Pillar),
            "fill" => Ok(Self::Fill),
            other => Err(MineplanningError::InvalidInput(format!(
                "mode {other:?} is not \"pillar\" or \"fill\""
            ))),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Pillar => "pillar",
            Self::Fill => "fill",
        }
    }
}

/// Minimum rock widths between mined envelopes (core plus skins).
///
/// Candidates on different levels with the same strike window `[u_start_idx, u_end_idx)`
/// are substopes of one stope column and keep `substope_pillar_m` between them; other
/// candidates on different levels keep `sill_pillar_m`, and candidates on one level keep
/// `rib_pillar_m`.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct PillarRules {
    pub mode: PillarMode,
    /// Between stopes on one level.
    pub rib_pillar_m: f64,
    /// Between stopes on different levels (sill and crown pillars).
    pub sill_pillar_m: f64,
    /// Between substopes of one stope column (same strike window, different levels).
    /// Absent from JSON written before it existed, which loads as 0.
    #[serde(default)]
    pub substope_pillar_m: f64,
}

impl PillarRules {
    pub fn new(
        mode: PillarMode,
        rib_pillar_m: f64,
        sill_pillar_m: f64,
        substope_pillar_m: f64,
    ) -> Result<Self, MineplanningError> {
        if !(substope_pillar_m.is_finite() && substope_pillar_m >= 0.0) {
            return Err(MineplanningError::InvalidInput(format!(
                "substope_pillar_m must be finite and >= 0; got {substope_pillar_m}"
            )));
        }
        for (name, v) in [
            ("rib_pillar_m", rib_pillar_m),
            ("sill_pillar_m", sill_pillar_m),
        ] {
            let ok = v.is_finite()
                && match mode {
                    PillarMode::Pillar => v > 0.0,
                    PillarMode::Fill => v >= 0.0,
                };
            if !ok {
                return Err(MineplanningError::InvalidInput(format!(
                    "{name} must be finite and {} in {} mode; got {v}",
                    if mode == PillarMode::Pillar {
                        "> 0"
                    } else {
                        ">= 0"
                    },
                    mode.as_str()
                )));
            }
        }
        Ok(Self {
            mode,
            rib_pillar_m,
            sill_pillar_m,
            substope_pillar_m,
        })
    }

    /// Pillar width between two candidates given as `(level, u_start_idx, u_end_idx)`.
    pub fn width(&self, a: (i32, u32, u32), b: (i32, u32, u32)) -> f64 {
        if a.0 == b.0 {
            self.rib_pillar_m
        } else if (a.1, a.2) == (b.1, b.2) {
            self.substope_pillar_m
        } else {
            self.sill_pillar_m
        }
    }

    fn max_width(&self) -> f64 {
        self.rib_pillar_m
            .max(self.sill_pillar_m)
            .max(self.substope_pillar_m)
    }

    pub fn to_json(&self) -> Result<String, MineplanningError> {
        to_json_string(self)
    }

    pub fn from_json(text: &str) -> Result<Self, MineplanningError> {
        let p: Self = from_json_str(text, "PillarRules")?;
        Self::new(p.mode, p.rib_pillar_m, p.sill_pillar_m, p.substope_pillar_m)
    }
}

/// Conflicts between the viable candidates of a pool.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ConflictGraph {
    pub pillars: PillarRules,
    /// Viable candidate ids, ascending.
    pub candidate_ids: Vec<u32>,
    /// Conflicting id pairs `(a, b)` with `a < b`, sorted.
    pub edges: Vec<(u32, u32)>,
    /// Compatible pairs whose envelopes touch (distance 0), `"fill"` mode only.
    pub touching: Vec<(u32, u32)>,
    /// Clique cover of `edges`: every edge lies in one clique, no clique is inside another.
    pub cliques: Vec<Vec<u32>>,
    pub n_components: usize,
}

impl ConflictGraph {
    pub fn to_json(&self) -> Result<String, MineplanningError> {
        to_json_string(self)
    }

    pub fn from_json(text: &str) -> Result<Self, MineplanningError> {
        from_json_str(text, "ConflictGraph")
    }
}

/// The viable candidates of a pool in conflict-graph order, after checking the graph was
/// built from this pool.
pub(crate) fn graph_candidates<'p>(
    pool: &'p StopeCandidatePool,
    graph: &ConflictGraph,
) -> Result<Vec<&'p StopeCandidate>, MineplanningError> {
    let by_id: HashMap<u32, &StopeCandidate> = pool
        .candidates
        .iter()
        .filter(|c| c.is_viable())
        .map(|c| (c.id, c))
        .collect();
    let out: Vec<&StopeCandidate> = graph
        .candidate_ids
        .iter()
        .map(|id| {
            by_id.get(id).copied().ok_or_else(|| {
                MineplanningError::InvalidInput(format!(
                    "conflict graph candidate {id} is not a viable candidate of the pool; build the graph from this pool"
                ))
            })
        })
        .collect::<Result<_, _>>()?;
    if out.len() != by_id.len() {
        return Err(MineplanningError::InvalidInput(
            "the pool has viable candidates the conflict graph does not list; build the graph from this pool".into(),
        ));
    }
    Ok(out)
}

/// Relation between two envelopes for one pillar width.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Relation {
    Overlap,
    Touch,
    Near(f64),
    Clear,
}

struct Piece {
    frame: (u32, u32),
    lbox: LatticeBox,
    world: Parallelepiped,
    aabb: ([f64; 3], [f64; 3]),
}

struct Envelope {
    id: u32,
    /// `(level, u_start_idx, u_end_idx)`.
    column: (i32, u32, u32),
    pieces: Vec<Piece>,
    aabb: ([f64; 3], [f64; 3]),
    /// Bounds of the pieces in lattice metres.
    lattice: ([f64; 3], [f64; 3]),
}

fn envelope(
    framework: &StopeFramework,
    rules: &StopeRules,
    c: &StopeCandidate,
) -> Result<Envelope, MineplanningError> {
    let mut pieces = Vec::new();
    let mut lo = [f64::INFINITY; 3];
    let mut hi = [f64::NEG_INFINITY; 3];
    let mut llo = [f64::INFINITY; 3];
    let mut lhi = [f64::NEG_INFINITY; 3];
    for b in stope_envelope(framework, rules, c)? {
        let world = to_world(framework, &b)?;
        let aabb = world.aabb();
        for k in 0..3 {
            lo[k] = lo[k].min(aabb.0[k]);
            hi[k] = hi[k].max(aabb.1[k]);
            llo[k] = llo[k].min(b.lo[k]);
            lhi[k] = lhi[k].max(b.hi[k]);
        }
        pieces.push(Piece {
            frame: frame_of(framework, &b),
            lbox: b,
            world,
            aabb,
        });
    }
    Ok(Envelope {
        id: c.id,
        column: (c.level, c.u_start_idx, c.u_end_idx),
        pieces,
        aabb: (lo, hi),
        lattice: (llo, lhi),
    })
}

/// Largest per-axis separation of two lattice boxes; `<= 0` when the closed boxes meet.
fn lattice_gap(a: &([f64; 3], [f64; 3]), b: &([f64; 3], [f64; 3])) -> f64 {
    (0..3)
        .map(|k| (a.0[k] - b.1[k]).max(b.0[k] - a.1[k]))
        .fold(f64::NEG_INFINITY, f64::max)
}

/// Classifies two envelopes against `width` and tolerance `eps`. With `Some(jac)` both
/// envelopes belong to one framework (same-frame pairs use `lattice_distance`; cross-frame
/// pairs in a model-derived framework use lattice touch/overlap plus world overlap). With
/// `None` the envelopes belong to different frameworks and are judged in world space.
fn classify(
    jac: Option<&HashMap<(u32, u32), [[f64; 3]; 3]>>,
    a: &Envelope,
    b: &Envelope,
    width: f64,
    eps: f64,
) -> Relation {
    let mut best = f64::INFINITY;
    for pa in &a.pieces {
        for pb in &b.pieces {
            let cross_frame = jac.is_some() && pa.frame != pb.frame;
            if cross_frame {
                // Pieces in different section frames meet where their lattice boxes meet:
                // overlapping boxes overlap, and boxes sharing a lattice face or edge touch
                // (d_mn = 0) even where the frame turn opens or closes a world sliver.
                if interiors_overlap(&pa.lbox, &pb.lbox, eps) {
                    return Relation::Overlap;
                }
                if lattice_gap(&(pa.lbox.lo, pa.lbox.hi), &(pb.lbox.lo, pb.lbox.hi)) <= eps {
                    best = 0.0;
                    continue;
                }
            }
            let gap = aabb_distance(&pa.aabb, &pb.aabb);
            if gap > eps && gap >= width {
                continue;
            }
            let d = match jac {
                Some(jac) if !cross_frame => {
                    if interiors_overlap(&pa.lbox, &pb.lbox, eps) {
                        return Relation::Overlap;
                    }
                    lattice_distance(&jac[&pa.frame], &pa.lbox, &pb.lbox)
                }
                Some(_) => {
                    // Separate in the lattice but meeting in world space: the frame turn made
                    // them overlap.
                    let d = parallelepiped_distance(&pa.world, &pb.world);
                    if d <= eps {
                        return Relation::Overlap;
                    }
                    d
                }
                None => {
                    let d = parallelepiped_distance(&pa.world, &pb.world);
                    if d <= eps && parallelepiped_penetration(&pa.world, &pb.world) > eps {
                        return Relation::Overlap;
                    }
                    d
                }
            };
            best = best.min(d);
        }
    }
    if best <= eps {
        Relation::Touch
    } else if best < width - eps {
        Relation::Near(best)
    } else {
        Relation::Clear
    }
}

fn envelope_eps<'a>(envs: impl IntoIterator<Item = &'a Envelope>) -> f64 {
    let extent = envs
        .into_iter()
        .flat_map(|e| (0..3).map(move |k| e.aabb.1[k] - e.aabb.0[k]))
        .fold(1.0_f64, f64::max);
    1e-9 * extent
}

/// Parallel x-axis sweep-and-prune over items sorted by `env_of(item).aabb.0[0]`.
fn sweep_aabb_pairs<T: Sync, R: Send>(
    items: &[T],
    env_of: impl Fn(&T) -> &Envelope + Sync,
    w_max: f64,
    eps: f64,
    width_of: impl Fn(&T, &T) -> Option<f64> + Sync,
    on_pair: impl Fn(usize, usize, f64) -> Option<R> + Sync,
) -> Vec<R> {
    (0..items.len())
        .into_par_iter()
        .flat_map_iter(|i| {
            let ea = env_of(&items[i]);
            let mut out = Vec::new();
            for j in (i + 1)..items.len() {
                let eb = env_of(&items[j]);
                if eb.aabb.0[0] > ea.aabb.1[0] + w_max + eps {
                    break;
                }
                let Some(w) = width_of(&items[i], &items[j]) else {
                    continue;
                };
                let gap = aabb_distance(&ea.aabb, &eb.aabb);
                if gap > eps && gap >= w {
                    continue;
                }
                if let Some(r) = on_pair(i, j, w) {
                    out.push(r);
                }
            }
            out
        })
        .collect()
}

fn finalize_conflict_graph(
    pillars: PillarRules,
    candidate_ids: Vec<u32>,
    mut edges: Vec<(u32, u32)>,
    mut touching: Vec<(u32, u32)>,
    pairs: Vec<((u32, u32), Relation)>,
    extra_cliques: impl FnOnce(&[(u32, u32)]) -> Vec<Vec<u32>>,
) -> ConflictGraph {
    for (pair, rel) in pairs {
        match rel {
            Relation::Touch if pillars.mode == PillarMode::Fill => touching.push(pair),
            Relation::Clear => {}
            _ => edges.push(pair),
        }
    }
    edges.sort_unstable();
    touching.sort_unstable();
    let extra = extra_cliques(&edges);
    let cliques = clique_cover(&candidate_ids, &edges, extra);
    let n_components = components(&candidate_ids, &edges).len();
    ConflictGraph {
        pillars,
        candidate_ids,
        edges,
        touching,
        cliques,
        n_components,
    }
}

/// Pairwise overlap and pillar checks between viable candidates, then a clique cover.
///
/// Two candidates conflict when their envelopes overlap, when they are separated by
/// less than the pillar width (rib on one level, substope within one stope column, sill
/// between other levels), or, in `"pillar"` mode, when they touch. Distances are exact
/// Euclidean distances between the world parallelepipeds of the envelope boxes. On a
/// model-derived framework, boxes of different section frames touch where they share a
/// lattice face, and overlap where they overlap in the lattice or in world space.
pub fn build_pillar_conflicts(
    framework: &StopeFramework,
    rules: &StopeRules,
    pool: &StopeCandidatePool,
    pillars: &PillarRules,
) -> Result<ConflictGraph, MineplanningError> {
    let viable: Vec<&StopeCandidate> = pool.candidates.iter().filter(|c| c.is_viable()).collect();
    let mut ids: Vec<u32> = viable.iter().map(|c| c.id).collect();
    ids.sort_unstable();
    if ids.windows(2).any(|w| w[0] == w[1]) {
        return Err(MineplanningError::InvalidInput(
            "the pool has repeated candidate ids".into(),
        ));
    }
    let mut envs: Vec<Envelope> = viable
        .iter()
        .map(|c| envelope(framework, rules, c))
        .collect::<Result<_, _>>()?;
    let mut jac = HashMap::new();
    for e in &envs {
        for p in &e.pieces {
            if let std::collections::hash_map::Entry::Vacant(v) = jac.entry(p.frame) {
                v.insert(lattice_jacobian(framework, p.lbox.i_u, p.lbox.i_v)?.1);
            }
        }
    }
    envs.sort_by(|a, b| a.aabb.0[0].total_cmp(&b.aabb.0[0]).then(a.id.cmp(&b.id)));
    let eps = envelope_eps(&envs);
    let w_max = pillars.max_width();

    // Pairs near in world space, plus, across the section frames of a model-derived
    // framework, pairs whose lattice bounds meet.
    let mut near = sweep_aabb_pairs(
        &envs,
        |e| e,
        w_max,
        eps,
        |a, b| Some(pillars.width(a.column, b.column)),
        |i, j, _| Some((i, j)),
    );
    if matches!(framework.kind, FrameworkKind::ModelDerived { .. }) {
        let mut order: Vec<usize> = (0..envs.len()).collect();
        order.sort_by(|&x, &y| {
            envs[x].lattice.0[0]
                .total_cmp(&envs[y].lattice.0[0])
                .then(x.cmp(&y))
        });
        for (k, &i) in order.iter().enumerate() {
            for &j in &order[k + 1..] {
                if envs[j].lattice.0[0] > envs[i].lattice.1[0] + eps {
                    break;
                }
                if lattice_gap(&envs[i].lattice, &envs[j].lattice) <= eps {
                    near.push((i.min(j), i.max(j)));
                }
            }
        }
        near.sort_unstable();
        near.dedup();
    }
    let pairs: Vec<((u32, u32), Relation)> = near
        .into_par_iter()
        .filter_map(|(i, j)| {
            let (a, b) = (&envs[i], &envs[j]);
            let rel = classify(Some(&jac), a, b, pillars.width(a.column, b.column), eps);
            (rel != Relation::Clear).then(|| ((a.id.min(b.id), a.id.max(b.id)), rel))
        })
        .collect();

    let by_id: HashMap<u32, &StopeCandidate> = viable.iter().map(|c| (c.id, *c)).collect();
    let mut by_level: BTreeMap<i32, Vec<u32>> = BTreeMap::new();
    for &id in &ids {
        by_level.entry(by_id[&id].level).or_default().push(id);
    }
    Ok(finalize_conflict_graph(
        *pillars,
        ids,
        Vec::new(),
        Vec::new(),
        pairs,
        |edges| {
            let mut extra = Vec::new();
            for members in by_level.values() {
                if let Some(k) = interval_cliques(framework, pillars, &by_id, members, edges) {
                    extra.extend(k);
                }
            }
            extra
        },
    ))
}

/// One framework's candidates in a [`DesignPool`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DesignPart {
    pub framework: StopeFramework,
    pub rules: StopeRules,
    /// The part's candidates under merged ids: the id in the source pool plus `offset`.
    pub pool: StopeCandidatePool,
    pub offset: u32,
    /// Design alternative of each level of this framework. A level left out has no design:
    /// its candidates need none.
    pub level_designs: BTreeMap<i32, u32>,
}

/// Candidate pools of several frameworks on one block model under one id space, each
/// candidate tagged with the design alternative of its level, and the pillar conflicts
/// within and across the frameworks. The frameworks are the alternatives a mine design
/// chooses among: level base elevations that overlap vertically, or drift layouts shifted
/// along strike on one elevation.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DesignPool {
    pub parts: Vec<DesignPart>,
    /// The design alternatives, with the `(candidate, design)` tag of every viable
    /// candidate on a level that has a design.
    pub designs: DesignAlternatives,
    /// Conflicts over the merged ids.
    pub graph: ConflictGraph,
}

impl DesignPool {
    /// `[start, end)` of the merged ids of part `k`.
    pub fn id_range(&self, k: usize) -> (u32, u32) {
        let end = self.parts.get(k + 1).map_or(u32::MAX, |p| p.offset);
        (self.parts[k].offset, end)
    }

    pub fn to_json(&self) -> Result<String, MineplanningError> {
        to_json_string(self)
    }

    pub fn from_json(text: &str) -> Result<Self, MineplanningError> {
        let pool: Self = from_json_str(text, "DesignPool")?;
        pool.designs.validate()?;
        Ok(pool)
    }
}

/// One framework handed to [`merge_stope_pools`]: the framework, the rules and the pool
/// generated on it, and the design alternative of each of its levels.
pub type DesignPartInput<'a> = (
    &'a StopeFramework,
    &'a StopeRules,
    &'a StopeCandidatePool,
    &'a BTreeMap<i32, u32>,
);

/// Elevation range of a candidate's level at the lattice mid-width.
fn elevation(
    framework: &StopeFramework,
    c: &StopeCandidate,
) -> Result<(f64, f64), MineplanningError> {
    let level = c.level as u32;
    let vf = f64::from(level) * framework.level_interval_m;
    let w = 0.5 * f64::from(framework.w_count) * framework.cell_m;
    let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
    for i_u in c.u_start_idx..c.u_end_idx {
        let u = (f64::from(i_u) + 0.5) * framework.section_spacing_m;
        for v in [vf, vf + framework.level_interval_m] {
            let p = framework.world_point(i_u, level, u, v, w).ok_or_else(|| {
                MineplanningError::InvalidInput(format!(
                    "section ({i_u}, {level}) has a vertical normal; its lattice has no world map"
                ))
            })?;
            lo = lo.min(p[2]);
            hi = hi.max(p[2]);
        }
    }
    Ok((lo, hi))
}

/// Merges the candidate pools of several frameworks into one design-tagged pool and builds
/// its conflict graph.
///
/// Ids are renumbered part by part: a candidate keeps its id plus the offset of its part,
/// the number of ids of the parts before it. Within a part the conflicts are those of
/// [`build_pillar_conflicts`]. Across parts, two candidates whose designs can both be
/// selected conflict when their envelopes overlap in world space, when they are closer
/// than the pillar width, or, in `"pillar"` mode, when they touch. The width is
/// `rib_pillar_m` when the elevation ranges of the two levels overlap (stopes side by
/// side) and `sill_pillar_m` otherwise (one above the other); `substope_pillar_m` is
/// read within a part only. Pairs whose designs exclude each other, directly or through an
/// ancestor, get no edge: the design conflict already keeps them apart.
///
/// `designs` gives the ids, costs, parents, and conflict sets; its candidate tags must be
/// empty and are filled here from the level designs of each part.
pub fn merge_stope_pools(
    parts: &[DesignPartInput<'_>],
    pillars: &PillarRules,
    designs: &DesignAlternatives,
) -> Result<DesignPool, MineplanningError> {
    let bad = MineplanningError::InvalidInput;
    let Some(&(first, first_rules, _, _)) = parts.first() else {
        return Err(bad("merge_stope_pools needs at least one part".into()));
    };
    if !designs.candidates.is_empty() {
        return Err(bad(
            "designs.candidates must be empty; the level designs of each part tag the candidates"
                .into(),
        ));
    }
    let dx = designs.index()?;
    let mut out_parts: Vec<DesignPart> = Vec::with_capacity(parts.len());
    let mut graphs = Vec::with_capacity(parts.len());
    let mut tags = Vec::new();
    let mut offset = 0u32;
    for (k, &(framework, rules, pool, level_designs)) in parts.iter().enumerate() {
        if framework.grid != first.grid {
            return Err(bad(format!(
                "part {k} reads another block grid than part 0; the parts must share one block model"
            )));
        }
        if rules.grade_attr != first_rules.grade_attr {
            return Err(bad(format!(
                "part {k} has grade_attr {:?} and part 0 {:?}; the parts must share one grade",
                rules.grade_attr, first_rules.grade_attr
            )));
        }
        for (&level, d) in level_designs {
            if level < 0 || level as u32 >= framework.v_count {
                return Err(bad(format!(
                    "part {k} has no level {level}; its framework has {} levels",
                    framework.v_count
                )));
            }
            if !dx.pos.contains_key(d) {
                return Err(bad(format!(
                    "part {k} puts level {level} on design {d}, which is not a design id"
                )));
            }
        }
        let span = pool.candidates.iter().map(|c| u64::from(c.id) + 1).max();
        let next = u32::try_from(u64::from(offset) + span.unwrap_or(0)).map_err(|_| {
            bad(format!(
                "the merged pool needs more than {} candidate ids",
                u32::MAX
            ))
        })?;
        let mut merged = pool.clone();
        for c in &mut merged.candidates {
            c.id += offset;
            if let (true, Some(&d)) = (c.is_viable(), level_designs.get(&c.level)) {
                tags.push((c.id, d));
            }
        }
        graphs.push(build_pillar_conflicts(framework, rules, &merged, pillars)?);
        out_parts.push(DesignPart {
            framework: framework.clone(),
            rules: rules.clone(),
            pool: merged,
            offset,
            level_designs: level_designs.clone(),
        });
        offset = next;
    }

    // Envelopes of every viable candidate with its part, design position, and elevation.
    struct Tagged {
        part: usize,
        design: Option<usize>,
        z: (f64, f64),
        env: Envelope,
    }
    let mut all: Vec<Tagged> = Vec::new();
    for (k, p) in out_parts.iter().enumerate() {
        let viable: Vec<&StopeCandidate> =
            p.pool.candidates.iter().filter(|c| c.is_viable()).collect();
        let part: Vec<Tagged> = viable
            .par_iter()
            .map(|c| {
                // The envelope checks that the candidate lies on the lattice.
                let env = envelope(&p.framework, &p.rules, c)?;
                Ok(Tagged {
                    part: k,
                    design: p.level_designs.get(&c.level).map(|d| dx.pos[d]),
                    z: elevation(&p.framework, c)?,
                    env,
                })
            })
            .collect::<Result<_, MineplanningError>>()?;
        all.extend(part);
    }
    all.sort_by(|a, b| {
        a.env.aabb.0[0]
            .total_cmp(&b.env.aabb.0[0])
            .then(a.env.id.cmp(&b.env.id))
    });
    let eps = envelope_eps(all.iter().map(|t| &t.env));
    let w_max = pillars.rib_pillar_m.max(pillars.sill_pillar_m);
    let n_designs = designs.ids.len();
    let chains: Vec<Vec<usize>> = (0..n_designs).map(|d| dx.chain(d)).collect();
    let banned: Vec<Vec<usize>> = (0..n_designs).map(|d| dx.banned(d)).collect();
    let compatible = |a: Option<usize>, b: Option<usize>| match (a, b) {
        (Some(a), Some(b)) => chains[b]
            .iter()
            .all(|x| banned[a].binary_search(x).is_err()),
        _ => true,
    };
    let pairs = sweep_aabb_pairs(
        &all,
        |t| &t.env,
        w_max,
        eps,
        |a, b| {
            (a.part != b.part && compatible(a.design, b.design)).then(|| {
                let side_by_side = a.z.1.min(b.z.1) - a.z.0.max(b.z.0) > eps;
                if side_by_side {
                    pillars.rib_pillar_m
                } else {
                    pillars.sill_pillar_m
                }
            })
        },
        |i, j, width| {
            let (a, b) = (&all[i].env, &all[j].env);
            let rel = classify(None, a, b, width, eps);
            (rel != Relation::Clear).then(|| ((a.id.min(b.id), a.id.max(b.id)), rel))
        },
    );

    let mut ids = Vec::new();
    let mut edges = Vec::new();
    let mut touching = Vec::new();
    let mut extra = Vec::new();
    for g in graphs {
        ids.extend(g.candidate_ids);
        edges.extend(g.edges);
        touching.extend(g.touching);
        extra.extend(g.cliques);
    }
    let graph = finalize_conflict_graph(*pillars, ids, edges, touching, pairs, |_| extra);
    Ok(DesignPool {
        parts: out_parts,
        designs: DesignAlternatives {
            candidates: tags,
            ..designs.clone()
        },
        graph,
    })
}

/// Every maximal clique of one level's conflict subgraph when, in `"pillar"` mode, it is
/// the interval graph of the strike spans widened by the rib pillar; None otherwise.
fn interval_cliques(
    framework: &StopeFramework,
    pillars: &PillarRules,
    by_id: &HashMap<u32, &StopeCandidate>,
    members: &[u32],
    edges: &[(u32, u32)],
) -> Option<Vec<Vec<u32>>> {
    if pillars.mode != PillarMode::Pillar || members.len() < 2 {
        return None;
    }
    let du = framework.section_spacing_m;
    let w = pillars.rib_pillar_m;
    let span = |id: u32| {
        let c = by_id[&id];
        (
            f64::from(c.u_start_idx) * du,
            f64::from(c.u_end_idx) * du + w,
        )
    };
    let set: BTreeSet<u32> = members.iter().copied().collect();
    let level_edges: BTreeSet<(u32, u32)> = edges
        .iter()
        .filter(|(a, b)| set.contains(a) && set.contains(b))
        .copied()
        .collect();
    let tol = 1e-9 * (du * f64::from(framework.u_count) + w);
    for (i, &a) in members.iter().enumerate() {
        let (a0, a1) = span(a);
        for &b in &members[i + 1..] {
            let (b0, b1) = span(b);
            let interval = b0 < a1 - tol && a0 < b1 - tol;
            if interval != level_edges.contains(&(a.min(b), a.max(b))) {
                return None;
            }
        }
    }
    // Sweep: an interval ending right after a start closes a maximal clique.
    let mut events: Vec<(f64, u8, u32)> = Vec::with_capacity(2 * members.len());
    for &id in members {
        let (s, e) = span(id);
        events.push((s, 1, id));
        events.push((e, 0, id));
    }
    events.sort_by(|x, y| x.0.total_cmp(&y.0).then(x.1.cmp(&y.1)).then(x.2.cmp(&y.2)));
    let mut active = BTreeSet::new();
    let mut fresh = false;
    let mut out = Vec::new();
    for (_, kind, id) in events {
        if kind == 1 {
            active.insert(id);
            fresh = true;
        } else {
            if fresh && active.len() >= 2 {
                out.push(active.iter().copied().collect());
            }
            fresh = false;
            active.remove(&id);
        }
    }
    Some(out)
}

/// Greedy deterministic maximal-clique cover of `edges`, plus `extra` cliques (the exact
/// maximal cliques of interval-graph levels), with duplicates and subsets removed.
pub fn clique_cover(ids: &[u32], edges: &[(u32, u32)], extra: Vec<Vec<u32>>) -> Vec<Vec<u32>> {
    let mut adj: BTreeMap<u32, Vec<u32>> = ids.iter().map(|&i| (i, Vec::new())).collect();
    for &(a, b) in edges {
        adj.get_mut(&a).expect("id").push(b);
        adj.get_mut(&b).expect("id").push(a);
    }
    for v in adj.values_mut() {
        v.sort_unstable();
    }
    let adjacent = |a: u32, b: u32| adj[&a].binary_search(&b).is_ok();
    let degree = |a: u32| adj[&a].len();

    let mut cliques: Vec<Vec<u32>> = Vec::new();
    let mut covered: BTreeSet<(u32, u32)> = BTreeSet::new();
    for &(u, v) in edges {
        if covered.contains(&(u, v)) {
            continue;
        }
        let mut common: Vec<u32> = adj[&u]
            .iter()
            .filter(|w| adj[&v].binary_search(w).is_ok())
            .copied()
            .collect();
        common.sort_by(|&x, &y| degree(y).cmp(&degree(x)).then(x.cmp(&y)));
        let mut k = vec![u, v];
        for w in common {
            if k.iter().all(|&m| adjacent(m, w)) {
                k.push(w);
            }
        }
        k.sort_unstable();
        for i in 0..k.len() {
            for j in i + 1..k.len() {
                covered.insert((k[i], k[j]));
            }
        }
        cliques.push(k);
    }
    cliques.extend(extra.into_iter().map(|mut k| {
        k.sort_unstable();
        k
    }));
    cliques.sort_by(|a, b| b.len().cmp(&a.len()).then_with(|| a.cmp(b)));
    cliques.dedup();
    let mut kept: Vec<Vec<u32>> = Vec::with_capacity(cliques.len());
    for k in cliques {
        let inside = kept
            .iter()
            .any(|big| big.len() > k.len() && k.iter().all(|x| big.binary_search(x).is_ok()));
        if !inside {
            kept.push(k);
        }
    }
    kept.sort();
    kept
}

/// Disjoint-set union with path halving, keeping the smallest index as root.
pub(crate) struct UnionFind(Vec<usize>);

impl UnionFind {
    pub(crate) fn new(n: usize) -> Self {
        Self((0..n).collect())
    }

    pub(crate) fn find(&mut self, mut x: usize) -> usize {
        while self.0[x] != x {
            self.0[x] = self.0[self.0[x]];
            x = self.0[x];
        }
        x
    }

    pub(crate) fn union(&mut self, a: usize, b: usize) {
        let (ra, rb) = (self.find(a), self.find(b));
        if ra != rb {
            self.0[ra.max(rb)] = ra.min(rb);
        }
    }
}

/// Connected components of the graph on `ids` with `edges`, each sorted, ordered by
/// smallest member.
pub fn components(ids: &[u32], edges: &[(u32, u32)]) -> Vec<Vec<u32>> {
    let index: HashMap<u32, usize> = ids.iter().enumerate().map(|(i, &id)| (id, i)).collect();
    let mut uf = UnionFind::new(ids.len());
    for &(a, b) in edges {
        let (Some(&ia), Some(&ib)) = (index.get(&a), index.get(&b)) else {
            continue;
        };
        uf.union(ia, ib);
    }
    let mut groups: BTreeMap<usize, Vec<u32>> = BTreeMap::new();
    for i in 0..ids.len() {
        groups.entry(uf.find(i)).or_default().push(ids[i]);
    }
    let mut out: Vec<Vec<u32>> = groups.into_values().collect();
    for g in &mut out {
        g.sort_unstable();
    }
    out.sort_by_key(|g| g[0]);
    out
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::framework::GridSpec;
    use crate::rules::ObjectiveMode;

    pub(crate) fn framework(dip: f64, u: u32, v: u32, w: u32) -> StopeFramework {
        let spec = GridSpec {
            origin: [0.0; 3],
            size: [2.0, 2.0, 2.0],
            count: [w * 2, u * 2, v * 10],
            rotation: [0.0; 3],
            index: None,
            crs: None,
            length_unit: None,
        };
        StopeFramework::planar(spec, [0.0, 0.0, 0.0], 0.0, dip, 4.0, 20.0, 1.0, u, v, w).unwrap()
    }

    pub(crate) fn rules(skins: (f64, f64, f64, f64)) -> StopeRules {
        StopeRules::new(
            (4.0, 400.0),
            (1.0, 100.0),
            skins,
            0.0,
            "au".into(),
            1,
            ObjectiveMode::TotalSubjectToCutoff,
            None,
            None,
            None,
            None,
            None,
        )
        .unwrap()
    }

    pub(crate) fn cand(
        id: u32,
        level: i32,
        u0: u32,
        u1: u32,
        f: f64,
        h: f64,
        value: f64,
    ) -> StopeCandidate {
        let k = (u1 - u0) as usize;
        StopeCandidate {
            id,
            level,
            u_start_idx: u0,
            u_end_idx: u1,
            walls: vec![(f, h); k],
            true_widths: vec![h - f; k],
            designed_tonnes: 1.0,
            skin_tonnes: 0.0,
            diluted_tonnes: 1.0,
            designed_metal: 1.0,
            skin_metal: 0.0,
            diluted_metal: 1.0,
            diluted_grade: 1.0,
            value,
            lattice_bound_loss: 0.0,
            reject_reasons: Vec::new(),
        }
    }

    fn box_gap(a: (f64, f64), b: (f64, f64)) -> f64 {
        (a.0 - b.1).max(b.0 - a.1)
    }

    #[test]
    fn merged_pools_conflict_across_frameworks_between_compatible_designs_only() {
        // Dip 90 and strike 0, so envelopes are boxes: u along +y, w along +x, v up. Part A
        // has three 20 m levels from z = 0. Part B has two from z = 10, shifted 2 m along
        // strike, so each of its levels overlaps two levels of A and excludes them by
        // design. Part C sits at the elevations of A, inside its strike extent, with no design.
        let spec = GridSpec {
            origin: [0.0; 3],
            size: [2.0; 3],
            count: [40, 130, 30],
            rotation: [0.0; 3],
            index: None,
            crs: None,
            length_unit: None,
        };
        let fw = |y0: f64, z0: f64, u: u32, v: u32| {
            StopeFramework::planar(
                spec.clone(),
                [0.0, y0, z0],
                0.0,
                90.0,
                4.0,
                20.0,
                1.0,
                u,
                v,
                20,
            )
            .unwrap()
        };
        let parts = [(0.0, 0.0, 30, 3), (2.0, 10.0, 30, 2), (60.0, 0.0, 8, 3)];
        let fws: Vec<StopeFramework> = parts.iter().map(|&(y, z, u, v)| fw(y, z, u, v)).collect();
        let r = rules((0.5, 1.0, 0.0, 0.0));
        let mut s = 987_654_321u64;
        let mut next = |m: u64| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s % m
        };
        let pools: Vec<StopeCandidatePool> = parts
            .iter()
            .map(|&(_, _, u, v)| StopeCandidatePool {
                candidates: (0..24u32)
                    .map(|id| {
                        let u0 = next(u64::from(u) - 4) as u32;
                        let f = 2.0 + next(10) as f64;
                        let level = next(u64::from(v)) as i32;
                        cand(
                            id,
                            level,
                            u0,
                            u0 + 1 + next(4) as u32,
                            f,
                            f + 1.0 + next(5) as f64,
                            1.0,
                        )
                    })
                    .collect(),
            })
            .collect();
        let designs = DesignAlternatives {
            ids: vec![10, 11, 12, 20, 21],
            costs: vec![1.0; 5],
            conflicts: vec![vec![10, 20], vec![11, 20], vec![11, 21], vec![12, 21]],
            ..DesignAlternatives::default()
        };
        let levels = [
            BTreeMap::from([(0, 10), (1, 11), (2, 12)]),
            BTreeMap::from([(0, 20), (1, 21)]),
            BTreeMap::new(),
        ];
        let input: Vec<DesignPartInput<'_>> = (0..3)
            .map(|k| (&fws[k], &r, &pools[k], &levels[k]))
            .collect();
        // (part, candidate) under merged ids, and its box in world space.
        let boxes: Vec<(usize, &StopeCandidate, [(f64, f64); 3])> = (0..3)
            .flat_map(|k| pools[k].candidates.iter().map(move |c| (k, c)))
            .map(|(k, c)| {
                let (y0, z0, _, _) = parts[k];
                let y = (
                    y0 + f64::from(c.u_start_idx) * 4.0,
                    y0 + f64::from(c.u_end_idx) * 4.0,
                );
                let z = (
                    z0 + f64::from(c.level) * 20.0,
                    z0 + f64::from(c.level + 1) * 20.0,
                );
                (k, c, [(c.walls[0].0 - 0.5, c.walls[0].1 + 1.0), y, z])
            })
            .collect();
        let excluded = |a: i32, b: i32| b == a || b + 1 == a;
        let mut seen = [0usize; 5];
        for mode in [PillarMode::Pillar, PillarMode::Fill] {
            let p = PillarRules::new(mode, 4.0, 12.0, 0.0).unwrap();
            let merged = merge_stope_pools(&input, &p, &designs).unwrap();
            let g = &merged.graph;
            assert_eq!(
                merged.parts.iter().map(|x| x.offset).collect::<Vec<_>>(),
                [0, 24, 48]
            );
            assert_eq!(g.candidate_ids, (0..72).collect::<Vec<u32>>());
            assert_eq!(merged.id_range(1), (24, 48));
            assert_eq!(merged.designs.candidates.len(), 48);
            assert!(
                merged
                    .designs
                    .candidates
                    .contains(&(24, 20 + pools[1].candidates[0].level as u32))
            );
            // Within a part the edges are those of the part alone, under merged ids.
            for k in 0..3 {
                let own = build_pillar_conflicts(&fws[k], &r, &pools[k], &p).unwrap();
                let (lo, hi) = merged.id_range(k);
                let inside = |x: &&(u32, u32)| x.0 >= lo && x.1 < hi.min(72);
                let shifted =
                    |e: &[(u32, u32)]| e.iter().map(|&(a, b)| (a + lo, b + lo)).collect::<Vec<_>>();
                assert_eq!(
                    g.edges.iter().filter(inside).copied().collect::<Vec<_>>(),
                    shifted(&own.edges)
                );
                assert_eq!(
                    g.touching
                        .iter()
                        .filter(inside)
                        .copied()
                        .collect::<Vec<_>>(),
                    shifted(&own.touching)
                );
            }
            for (i, &(ka, a, ba)) in boxes.iter().enumerate() {
                for (j, &(kb, b, bb)) in boxes.iter().enumerate().skip(i + 1) {
                    if ka == kb {
                        continue;
                    }
                    let pair = (i as u32, j as u32);
                    if (ka, kb) == (0, 1) && excluded(a.level, b.level) {
                        // Their designs exclude each other, so no edge is needed.
                        assert!(!g.edges.contains(&pair) && !g.touching.contains(&pair));
                        seen[0] += 1;
                        continue;
                    }
                    let gaps = [
                        box_gap(ba[0], bb[0]),
                        box_gap(ba[1], bb[1]),
                        box_gap(ba[2], bb[2]),
                    ];
                    let overlap = gaps.iter().all(|&x| x < 0.0);
                    let d = gaps.iter().map(|x| x.max(0.0).powi(2)).sum::<f64>().sqrt();
                    let side_by_side = gaps[2] < 0.0;
                    let w = if side_by_side { 4.0 } else { 12.0 };
                    let conflict =
                        overlap || (d > 0.0 && d < w) || (d == 0.0 && mode == PillarMode::Pillar);
                    assert_eq!(g.edges.contains(&pair), conflict, "{i} {j} d={d}");
                    let touch = !overlap && d == 0.0 && mode == PillarMode::Fill;
                    assert_eq!(g.touching.contains(&pair), touch, "{i} {j}");
                    seen[1] += usize::from(overlap);
                    seen[2] += usize::from(d > 0.0 && d < w && side_by_side);
                    seen[3] += usize::from(d > 0.0 && d < w && !side_by_side);
                    seen[4] += usize::from(!overlap && d == 0.0);
                }
            }
            for &(a, b) in &g.edges {
                assert!(g.cliques.iter().any(|k| k.contains(&a) && k.contains(&b)));
            }
            for k in &g.cliques {
                for i in 0..k.len() {
                    for j in i + 1..k.len() {
                        assert!(g.edges.contains(&(k[i], k[j])));
                    }
                }
            }
            assert_eq!(
                DesignPool::from_json(&merged.to_json().unwrap()).unwrap(),
                merged
            );
        }
        // Excluded pairs, overlaps, rib and sill pillar conflicts, and touching pairs all occur.
        assert!(seen.iter().all(|&n| n > 4), "{seen:?}");

        let p = PillarRules::new(PillarMode::Pillar, 4.0, 12.0, 0.0).unwrap();
        let err = |input: &[DesignPartInput<'_>], d: &DesignAlternatives| {
            merge_stope_pools(input, &p, d).unwrap_err().to_string()
        };
        assert!(err(&[], &designs).contains("at least one part"));
        let mut other = spec.clone();
        other.count[0] = 41;
        let far =
            StopeFramework::planar(other, [0.0; 3], 0.0, 90.0, 4.0, 20.0, 1.0, 30, 3, 20).unwrap();
        assert!(
            err(&[input[0], (&far, &r, &pools[0], &levels[2])], &designs).contains("block grid")
        );
        assert!(err(&[(&fws[1], &r, &pools[1], &levels[0])], &designs).contains("no level 2"));
        let unknown = BTreeMap::from([(0, 99)]);
        assert!(err(&[(&fws[0], &r, &pools[0], &unknown)], &designs).contains("not a design id"));
        let tagged = DesignAlternatives {
            candidates: vec![(0, 10)],
            ..designs.clone()
        };
        assert!(err(&input, &tagged).contains("must be empty"));
    }

    #[test]
    fn vertical_lattice_conflicts_match_axis_aligned_box_distances() {
        // Dip 90 and strike 0: u runs along +y, w along +x, v up, so envelopes are boxes.
        let fw = framework(90.0, 30, 3, 20);
        let r = rules((0.5, 1.0, 0.0, 0.0));
        let mut s = 12345u64;
        let mut next = |m: u64| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s % m
        };
        let mut cs = Vec::new();
        for id in 0..40u32 {
            let u0 = next(26) as u32;
            let u1 = u0 + 1 + next(4) as u32;
            let f = 2.0 + next(10) as f64;
            let h = f + 1.0 + next(5) as f64;
            cs.push(cand(id, next(3) as i32, u0, u1, f, h, 1.0));
        }
        // Substopes: the windows of the first 20 candidates again, one level up or down,
        // with fresh walls.
        for id in 40..60u32 {
            let src = cs[(id - 40) as usize].clone();
            let f = 2.0 + next(10) as f64;
            let h = f + 1.0 + next(5) as f64;
            let level = (src.level + 1 + next(2) as i32) % 3;
            cs.push(cand(id, level, src.u_start_idx, src.u_end_idx, f, h, 1.0));
        }
        let pool = StopeCandidatePool {
            candidates: cs.clone(),
        };
        let mut substope_pairs = 0;
        for (mode, w_sub) in [
            (PillarMode::Pillar, 0.0),
            (PillarMode::Fill, 0.0),
            (PillarMode::Pillar, 1.5),
            (PillarMode::Fill, 6.0),
        ] {
            let p = PillarRules::new(mode, 4.0, 3.0, w_sub).unwrap();
            let g = build_pillar_conflicts(&fw, &r, &pool, &p).unwrap();
            for a in &cs {
                for b in &cs {
                    if a.id >= b.id {
                        continue;
                    }
                    let ua = (f64::from(a.u_start_idx) * 4.0, f64::from(a.u_end_idx) * 4.0);
                    let ub = (f64::from(b.u_start_idx) * 4.0, f64::from(b.u_end_idx) * 4.0);
                    let va = (f64::from(a.level) * 20.0, f64::from(a.level + 1) * 20.0);
                    let vb = (f64::from(b.level) * 20.0, f64::from(b.level + 1) * 20.0);
                    let wa = (a.walls[0].0 - 0.5, a.walls[0].1 + 1.0);
                    let wb = (b.walls[0].0 - 0.5, b.walls[0].1 + 1.0);
                    let gaps = [box_gap(ua, ub), box_gap(va, vb), box_gap(wa, wb)];
                    let overlap = gaps.iter().all(|&x| x < 0.0);
                    let d = gaps.iter().map(|x| x.max(0.0).powi(2)).sum::<f64>().sqrt();
                    let same_window = (a.u_start_idx, a.u_end_idx) == (b.u_start_idx, b.u_end_idx);
                    let w = if a.level == b.level {
                        4.0
                    } else if same_window {
                        substope_pairs += usize::from(d > 0.0);
                        w_sub
                    } else {
                        3.0
                    };
                    let conflict =
                        overlap || (d > 0.0 && d < w) || (d == 0.0 && mode == PillarMode::Pillar);
                    assert_eq!(
                        g.edges.contains(&(a.id, b.id)),
                        conflict,
                        "{} {} d={d}",
                        a.id,
                        b.id
                    );
                    let touch = !overlap && d == 0.0 && mode == PillarMode::Fill;
                    assert_eq!(g.touching.contains(&(a.id, b.id)), touch);
                }
            }
            // Every edge is covered by a clique, and every clique is a conflict clique.
            for &(a, b) in &g.edges {
                assert!(g.cliques.iter().any(|k| k.contains(&a) && k.contains(&b)));
            }
            for k in &g.cliques {
                for i in 0..k.len() {
                    for j in i + 1..k.len() {
                        assert!(g.edges.contains(&(k[i], k[j])));
                    }
                }
            }
        }
        assert!(
            substope_pairs > 8,
            "only {substope_pairs} separated substope pairs"
        );
    }

    #[test]
    fn substope_pillars_validate_and_load_from_older_json() {
        let p = PillarRules::new(PillarMode::Pillar, 4.0, 3.0, 1.25).unwrap();
        assert_eq!(PillarRules::from_json(&p.to_json().unwrap()).unwrap(), p);
        let old = r#"{"mode":"fill","rib_pillar_m":4.0,"sill_pillar_m":3.0}"#;
        assert_eq!(PillarRules::from_json(old).unwrap().substope_pillar_m, 0.0);
        for bad in [-0.5, f64::NAN, f64::INFINITY] {
            assert!(PillarRules::new(PillarMode::Fill, 4.0, 3.0, bad).is_err());
        }
        assert_eq!(p.width((1, 2, 5), (2, 2, 5)), 1.25);
        assert_eq!(p.width((1, 2, 5), (2, 2, 6)), 3.0);
        assert_eq!(p.width((1, 2, 5), (1, 2, 5)), 4.0);
    }

    /// A model-derived framework whose mid-surface is a vertical arc of radius 40 m: each
    /// 4 m section turns 0.1 rad, so lattice-adjacent sections overlap on the inner side of
    /// the arc and open a sliver on the outer side.
    pub(crate) fn arc_framework() -> StopeFramework {
        let (nu, nv, nw) = (8u32, 2u32, 10u32);
        let spec = GridSpec {
            origin: [0.0; 3],
            size: [2.0, 2.0, 2.0],
            count: [40, 40, 20],
            rotation: [0.0; 3],
            index: None,
            crs: None,
            length_unit: None,
        };
        let mut coords = Vec::new();
        let mut normals = Vec::new();
        for i_u in 0..nu {
            for i_v in 0..nv {
                let th = 0.1 * (f64::from(i_u) + 0.5);
                coords.push([
                    40.0 * th.cos(),
                    40.0 * th.sin(),
                    20.0 * (f64::from(i_v) + 0.5),
                ]);
                normals.push([th.cos(), th.sin(), 0.0]);
            }
        }
        StopeFramework::model_derived(spec, coords, normals, 4.0, 20.0, 1.0, nu, nv, nw, 0).unwrap()
    }

    #[test]
    fn model_derived_neighbours_sharing_a_lattice_face_touch() {
        let fw = arc_framework();
        let r = rules((0.0, 0.0, 0.0, 0.0));
        let pool = StopeCandidatePool {
            candidates: vec![
                cand(0, 0, 0, 3, 3.0, 7.0, 1.0),
                // Shares the face u = 12 m with 0 across a section frame turn.
                cand(1, 0, 3, 6, 3.0, 7.0, 1.0),
                // Overlaps 0 in the lattice.
                cand(2, 0, 2, 5, 4.0, 6.0, 1.0),
                // Substope above 0: shares the face v = 20 m.
                cand(3, 1, 0, 3, 3.0, 7.0, 1.0),
                // One section clear of 0 along strike.
                cand(4, 0, 4, 7, 3.0, 7.0, 1.0),
            ],
        };
        let fill = build_pillar_conflicts(
            &fw,
            &r,
            &pool,
            &PillarRules::new(PillarMode::Fill, 2.0, 2.0, 0.0).unwrap(),
        )
        .unwrap();
        // 1 and 3, and 2 and 3, meet along a lattice edge or face across levels.
        assert_eq!(fill.touching, vec![(0, 1), (0, 3), (1, 3), (2, 3)]);
        assert_eq!(fill.edges, vec![(0, 2), (1, 2), (1, 4), (2, 4)]);
        let pillar = build_pillar_conflicts(
            &fw,
            &r,
            &pool,
            &PillarRules::new(PillarMode::Pillar, 2.0, 2.0, 0.0).unwrap(),
        )
        .unwrap();
        assert!(pillar.touching.is_empty());
        assert_eq!(
            pillar.edges,
            vec![
                (0, 1),
                (0, 2),
                (0, 3),
                (1, 2),
                (1, 3),
                (1, 4),
                (2, 3),
                (2, 4)
            ]
        );
        // 0 and 4 are one 4 m section apart along the arc: a 6 m rib pillar forbids them.
        let wide = build_pillar_conflicts(
            &fw,
            &r,
            &pool,
            &PillarRules::new(PillarMode::Fill, 6.0, 2.0, 0.0).unwrap(),
        )
        .unwrap();
        assert!(wide.edges.contains(&(0, 4)));
        assert!(!fill.edges.contains(&(0, 4)));
    }

    #[test]
    fn dipping_parallel_lenses_are_separated_by_the_true_gap() {
        // Two lenses on one level, 3 m apart across w on a 60 degree dip: the pillar is
        // 3 sin(60) = 2.598 m thick, short of a 2.7 m rib pillar and clear of 2.5 m.
        let fw = framework(60.0, 10, 2, 30);
        let r = rules((0.0, 0.0, 0.0, 0.0));
        let pool = StopeCandidatePool {
            candidates: vec![
                cand(0, 0, 0, 5, 5.0, 8.0, 1.0),
                cand(1, 0, 0, 5, 11.0, 14.0, 1.0),
            ],
        };
        let tight = PillarRules::new(PillarMode::Pillar, 2.7, 2.7, 0.0).unwrap();
        let loose = PillarRules::new(PillarMode::Pillar, 2.5, 2.5, 0.0).unwrap();
        assert_eq!(
            build_pillar_conflicts(&fw, &r, &pool, &tight)
                .unwrap()
                .edges,
            vec![(0, 1)]
        );
        assert!(
            build_pillar_conflicts(&fw, &r, &pool, &loose)
                .unwrap()
                .edges
                .is_empty()
        );
    }

    #[test]
    fn single_level_pillar_cliques_are_all_maximal_interval_cliques() {
        let fw = framework(90.0, 40, 1, 10);
        let r = rules((0.0, 0.0, 0.0, 0.0));
        let windows = [
            (0, 3),
            (2, 6),
            (4, 5),
            (7, 9),
            (8, 12),
            (10, 11),
            (13, 20),
            (14, 15),
            (30, 32),
        ];
        let pool = StopeCandidatePool {
            candidates: windows
                .iter()
                .enumerate()
                .map(|(i, &(a, b))| cand(i as u32, 0, a, b, 2.0, 5.0, 1.0))
                .collect(),
        };
        let p = PillarRules::new(PillarMode::Pillar, 4.0, 4.0, 0.0).unwrap();
        let g = build_pillar_conflicts(&fw, &r, &pool, &p).unwrap();
        // Brute force: maximal cliques of the interval graph on [4 u0, 4 u1 + 4).
        let n = windows.len();
        let adj = |a: usize, b: usize| {
            let (x, y) = (windows[a], windows[b]);
            (4 * y.0) < 4 * x.1 + 4 && (4 * x.0) < 4 * y.1 + 4
        };
        let mut maximal = Vec::new();
        for mask in 1u32..(1 << n) {
            let m: Vec<usize> = (0..n).filter(|&i| mask >> i & 1 == 1).collect();
            if m.len() < 2 || !m.iter().all(|&a| m.iter().all(|&b| a == b || adj(a, b))) {
                continue;
            }
            let extendable = (0..n).any(|c| mask >> c & 1 == 0 && m.iter().all(|&a| adj(a, c)));
            if !extendable {
                maximal.push(m.iter().map(|&i| i as u32).collect::<Vec<u32>>());
            }
        }
        maximal.sort();
        assert_eq!(g.cliques, maximal);
        assert_eq!(g.n_components, 4);
    }
}
