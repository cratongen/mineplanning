//! Exact stope selection on the pillar conflict graph with the in-house branch-and-bound
//! solver, one MIP per connected component.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::time::Instant;

use mineplanning_core::MineplanningError;
use mineplanning_solver::{
    BranchAndBoundSolver, MipModel, MipReport, MipSettings, MipStatus, Sense,
};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::conflict::{ConflictGraph, UnionFind, components, graph_candidates};
use crate::section_dp::StopeCandidatePool;

/// Winner recorded for a candidate that no selected conflict neighbour displaced (it
/// lost to a level opening cost or to the choice of design alternatives).
pub const NO_WINNER: u32 = u32::MAX;

/// One connected component of the selection problem and its MIP report.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ComponentReport {
    pub candidate_ids: Vec<u32>,
    pub levels: Vec<i32>,
    pub report: MipReport,
}

/// Selected stopes, the summed MIP report, and why the rest lost.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Selection {
    /// Selected candidate ids, ascending.
    pub selected_ids: Vec<u32>,
    /// Levels whose opening cost is paid, ascending.
    pub opened_levels: Vec<i32>,
    /// Design alternatives whose opening cost is paid, ascending. Empty without designs.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub selected_designs: Vec<u32>,
    /// Sum of the component reports: incumbents and bounds add up over components.
    pub report: MipReport,
    pub components: Vec<ComponentReport>,
    /// `(candidate id, winner id)` for viable candidates left out, by id; the winner is the
    /// highest-value selected conflict neighbour or [`NO_WINNER`].
    pub lost: Vec<(u32, u32)>,
}

/// Inputs of a selection problem: per-candidate values and levels plus the conflict
/// graph's clique cover.
pub struct SelectionProblem<'a> {
    pub ids: &'a [u32],
    pub values: &'a [f64],
    pub levels: &'a [i32],
    pub edges: &'a [(u32, u32)],
    pub cliques: &'a [Vec<u32>],
    pub level_opening_costs: &'a BTreeMap<i32, f64>,
    /// Design alternatives the candidates belong to; None selects on levels alone.
    pub designs: Option<&'a DesignAlternatives>,
}

/// Mine design alternatives a selection chooses among, such as level base elevations and
/// drift layouts. A selected design pays its opening cost once, a candidate is selected
/// only with its design, a child design only with its parent, and at most one design of
/// each conflict set is selected. They generalise `level_opening_costs`, where every level
/// is a design without parents or conflicts.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct DesignAlternatives {
    /// Design ids, in any order, without repeats.
    pub ids: Vec<u32>,
    /// Opening cost `C_d >= 0` of each design, in the order of `ids`.
    pub costs: Vec<f64>,
    /// `(child, parent)` pairs: the child is selected only with its parent
    /// (`y_child <= y_parent`), for example a drift layout on a level elevation. A design
    /// has at most one parent.
    pub parents: Vec<(u32, u32)>,
    /// Sets of mutually exclusive designs: `sum_{d in K} y_d <= 1`.
    pub conflicts: Vec<Vec<u32>>,
    /// `(candidate id, design id)`: the candidate is selected only with its design
    /// (`z_m <= y_d`). A candidate left out has no design, and a pair whose candidate the
    /// problem does not hold is ignored.
    pub candidates: Vec<(u32, u32)>,
}

/// Positions, parents, DFS intervals, and conflict sets of a validated [`DesignAlternatives`].
pub(crate) struct DesignIndex {
    pub(crate) pos: HashMap<u32, usize>,
    pub(crate) parent: Vec<Option<usize>>,
    /// Euler-tour DFS entry/exit times (`tin[a] <= tin[b] && tout[b] <= tout[a]` iff `a` is
    /// an ancestor of `b`, including `a == b`) and 1-based depth (`chain(d).len()`).
    tin: Vec<u32>,
    tout: Vec<u32>,
    depth: Vec<u32>,
    sets: Vec<Vec<usize>>,
    sets_of: Vec<Vec<usize>>,
    pub(crate) of_candidate: HashMap<u32, usize>,
}

impl DesignAlternatives {
    /// Checks ids, costs, parent links (known designs, one parent, no cycle), conflict sets
    /// (two or more known designs), and candidate tags (known design, one per candidate).
    pub fn validate(&self) -> Result<(), MineplanningError> {
        self.index().map(|_| ())
    }

    pub(crate) fn index(&self) -> Result<DesignIndex, MineplanningError> {
        let bad = MineplanningError::InvalidInput;
        let n = self.ids.len();
        if self.costs.len() != n {
            return Err(bad(format!(
                "design costs need one entry per design ({n}); got {}",
                self.costs.len()
            )));
        }
        let pos: HashMap<u32, usize> = self.ids.iter().enumerate().map(|(i, &d)| (d, i)).collect();
        if pos.len() != n {
            return Err(bad("design ids repeat".into()));
        }
        for (i, &c) in self.costs.iter().enumerate() {
            if !(c.is_finite() && c >= 0.0) {
                return Err(bad(format!(
                    "the cost of design {} must be finite and >= 0; got {c}",
                    self.ids[i]
                )));
            }
        }
        let at = |d: u32, what: &str| {
            pos.get(&d)
                .copied()
                .ok_or_else(|| bad(format!("{what} names design {d}, which is not a design id")))
        };
        let mut parent: Vec<Option<usize>> = vec![None; n];
        for &(c, p) in &self.parents {
            let (ci, pi) = (at(c, "a parent link")?, at(p, "a parent link")?);
            if parent[ci].is_some_and(|q| q != pi) {
                return Err(bad(format!("design {c} has two parents")));
            }
            parent[ci] = Some(pi);
        }
        for d in 0..n {
            let (mut x, mut steps) = (d, 0);
            while let Some(p) = parent[x] {
                x = p;
                steps += 1;
                if steps > n {
                    return Err(bad(format!(
                        "the parent links of design {} form a cycle",
                        self.ids[d]
                    )));
                }
            }
        }
        let mut sets = Vec::with_capacity(self.conflicts.len());
        let mut sets_of = vec![Vec::new(); n];
        for k in &self.conflicts {
            let mut set: Vec<usize> = k
                .iter()
                .map(|&d| at(d, "a design conflict"))
                .collect::<Result<_, _>>()?;
            set.sort_unstable();
            set.dedup();
            if set.len() < 2 {
                return Err(bad(format!(
                    "a design conflict needs two or more distinct designs; got {k:?}"
                )));
            }
            for &d in &set {
                sets_of[d].push(sets.len());
            }
            sets.push(set);
        }
        let mut of_candidate = HashMap::with_capacity(self.candidates.len());
        for &(m, d) in &self.candidates {
            let di = at(d, "a candidate")?;
            if of_candidate.insert(m, di).is_some_and(|q| q != di) {
                return Err(bad(format!("candidate {m} has two designs")));
            }
        }
        // Precompute DFS Euler-tour intervals (tin, tout) and 1-based depth for O(1)
        // ancestor queries without allocating chains.
        let mut children = vec![Vec::new(); n];
        for (d, &p) in parent.iter().enumerate() {
            if let Some(pi) = p {
                children[pi].push(d);
            }
        }
        let mut tin = vec![0u32; n];
        let mut tout = vec![0u32; n];
        let mut depth = vec![0u32; n];
        let mut timer = 0u32;
        let mut stack: Vec<(usize, bool, u32)> = Vec::with_capacity(2 * n);
        for d in 0..n {
            if parent[d].is_none() {
                stack.push((d, false, 1));
                while let Some((u, exiting, dep)) = stack.pop() {
                    if exiting {
                        tout[u] = timer;
                    } else {
                        timer += 1;
                        tin[u] = timer;
                        depth[u] = dep;
                        stack.push((u, true, dep));
                        for &ch in children[u].iter().rev() {
                            stack.push((ch, false, dep + 1));
                        }
                    }
                }
            }
        }
        Ok(DesignIndex {
            pos,
            parent,
            tin,
            tout,
            depth,
            sets,
            sets_of,
            of_candidate,
        })
    }
}

impl DesignIndex {
    /// True when `anc` is `desc` or an ancestor of `desc`, in O(1) time.
    #[inline]
    fn is_ancestor(&self, anc: usize, desc: usize) -> bool {
        self.tin[anc] <= self.tin[desc] && self.tout[desc] <= self.tout[anc]
    }

    /// `d` and its ancestors, nearest first.
    pub(crate) fn chain(&self, d: usize) -> Vec<usize> {
        let mut out = Vec::with_capacity(self.depth[d] as usize);
        let mut cur = Some(d);
        while let Some(u) = cur {
            out.push(u);
            cur = self.parent[u];
        }
        out
    }

    /// Designs that conflict with `d` or one of its ancestors, ascending.
    pub(crate) fn banned(&self, d: usize) -> Vec<usize> {
        let mut out = Vec::new();
        let mut cur = Some(d);
        while let Some(x) = cur {
            for &k in &self.sets_of[x] {
                for &y in &self.sets[k] {
                    if !self.is_ancestor(y, d) {
                        out.push(y);
                    }
                }
            }
            cur = self.parent[x];
        }
        out.sort_unstable();
        out.dedup();
        out
    }

    /// True when `d` and its ancestors can open beside the `open` designs: no conflict
    /// set then holds two open designs. Zero heap allocations.
    #[inline]
    fn can_open(&self, d: usize, open: &[bool]) -> bool {
        let mut cur = Some(d);
        while let Some(x) = cur {
            for &k in &self.sets_of[x] {
                for &y in &self.sets[k] {
                    if y != x && (open[y] || self.is_ancestor(y, d)) {
                        return false;
                    }
                }
            }
            cur = self.parent[x];
        }
        true
    }

    /// Designs in use (those of `candidates` and their ancestors) and the group of each:
    /// designs joined by a parent link or a conflict set share a group label.
    fn in_use(&self, candidates: impl Iterator<Item = u32>) -> (Vec<bool>, Vec<usize>) {
        let n = self.parent.len();
        let mut active = vec![false; n];
        for id in candidates {
            if let Some(&d) = self.of_candidate.get(&id) {
                for x in self.chain(d) {
                    active[x] = true;
                }
            }
        }
        let mut uf = UnionFind::new(n);
        for d in 0..n {
            if let (true, Some(p)) = (active[d], self.parent[d]) {
                uf.union(d, p);
            }
        }
        for k in &self.sets {
            let mut live = k.iter().copied().filter(|&d| active[d]);
            if let Some(first) = live.next() {
                for d in live {
                    uf.union(first, d);
                }
            }
        }
        let group = (0..n).map(|d| uf.find(d)).collect();
        (active, group)
    }

    /// Conflict sets among the designs `on`, each cut to its members in use, in set order.
    fn live_sets(&self, on: &[bool]) -> Vec<Vec<usize>> {
        self.sets
            .iter()
            .map(|k| k.iter().copied().filter(|&d| on[d]).collect::<Vec<_>>())
            .filter(|k| k.len() >= 2)
            .collect()
    }
}

fn validate_costs(costs: &BTreeMap<i32, f64>) -> Result<(), MineplanningError> {
    for (&l, &c) in costs {
        if !(c.is_finite() && c >= 0.0) {
            return Err(MineplanningError::InvalidInput(format!(
                "level_opening_costs[{l}] must be finite and >= 0; got {c}"
            )));
        }
    }
    Ok(())
}

#[inline]
fn shares_sorted_u32(a: &[u32], b: &[u32]) -> bool {
    let (mut i, mut j) = (0usize, 0usize);
    while i < a.len() && j < b.len() {
        match a[i].cmp(&b[j]) {
            std::cmp::Ordering::Equal => return true,
            std::cmp::Ordering::Less => i += 1,
            std::cmp::Ordering::Greater => j += 1,
        }
    }
    false
}

fn validate_clique_cover(
    cliques: &[Vec<u32>],
    edges: &[(u32, u32)],
    contains: impl Fn(u32) -> bool,
) -> Result<Vec<Vec<u32>>, MineplanningError> {
    let mut local: HashMap<u32, usize> = HashMap::new();
    let mut active_edges: Vec<(u32, u32, usize, usize)> = Vec::new();
    for &(a, b) in edges {
        if !(contains(a) && contains(b)) {
            continue;
        }
        if a == b {
            return Err(MineplanningError::InvalidInput(format!(
                "conflict edge ({a}, {b}) is a loop or lies in no clique of the cover"
            )));
        }
        let next = local.len();
        let la = *local.entry(a).or_insert(next);
        let next = local.len();
        let lb = *local.entry(b).or_insert(next);
        active_edges.push((a, b, la, lb));
    }
    let mut cliques_of: Vec<Vec<u32>> = vec![Vec::new(); local.len()];
    let mut filtered = Vec::with_capacity(cliques.len());
    for k in cliques {
        let r: Vec<u32> = k.iter().copied().filter(|&id| contains(id)).collect();
        if r.len() >= 2 {
            let ci = filtered.len() as u32;
            for &id in &r {
                if let Some(&lv) = local.get(&id) {
                    let list = &mut cliques_of[lv];
                    if list.last() != Some(&ci) {
                        list.push(ci);
                    }
                }
            }
            filtered.push(r);
        }
    }
    for &(a, b, la, lb) in &active_edges {
        if !shares_sorted_u32(&cliques_of[la], &cliques_of[lb]) {
            return Err(MineplanningError::InvalidInput(format!(
                "conflict edge ({a}, {b}) is a loop or lies in no clique of the cover"
            )));
        }
    }
    Ok(filtered)
}

fn mip_report_from_gap(
    status: MipStatus,
    incumbent: Option<f64>,
    bound: f64,
    nodes_explored: u64,
    nodes_failed: u64,
    lp_iterations: u64,
    solve_time_s: f64,
) -> MipReport {
    let gap_abs = incumbent.map_or(f64::INFINITY, |i| (bound - i).max(0.0));
    let gap_rel = if status == MipStatus::Infeasible {
        0.0
    } else if gap_abs.is_finite() && bound.is_finite() {
        gap_abs / bound.abs().max(1e-12)
    } else {
        f64::INFINITY
    };
    MipReport {
        status,
        incumbent,
        bound,
        gap_abs,
        gap_rel,
        nodes_explored,
        nodes_failed,
        lp_iterations,
        solve_time_s,
    }
}

fn compute_losers(
    ids: &[u32],
    index: &HashMap<u32, usize>,
    edges: &[(u32, u32)],
    selected_ids: &[u32],
    score: impl Fn(usize) -> f64,
) -> Vec<(u32, u32)> {
    let sel_set: BTreeSet<u32> = selected_ids.iter().copied().collect();
    let mut nbrs: HashMap<u32, Vec<u32>> = HashMap::new();
    for &(a, b) in edges {
        if index.contains_key(&a) && index.contains_key(&b) {
            nbrs.entry(a).or_default().push(b);
            nbrs.entry(b).or_default().push(a);
        }
    }
    let mut lost: Vec<(u32, u32)> = ids
        .iter()
        .filter(|id| !sel_set.contains(id))
        .map(|&id| {
            let winner = nbrs
                .get(&id)
                .into_iter()
                .flatten()
                .filter(|w| sel_set.contains(w))
                .max_by(|&&a, &&b| {
                    score(index[&a])
                        .total_cmp(&score(index[&b]))
                        .then(b.cmp(&a))
                })
                .copied()
                .unwrap_or(NO_WINNER);
            (id, winner)
        })
        .collect();
    lost.sort_unstable();
    lost
}

struct SelectionMip {
    mip: MipModel,
    /// Column index of candidate `m` (`0..members.len()`).
    z: Vec<usize>,
    /// Column index of each costed level.
    y: BTreeMap<i32, usize>,
    /// Column index of each design by design position (`usize::MAX` when unused).
    yd: Vec<usize>,
}

#[allow(clippy::too_many_arguments)]
fn build_selection_mip(
    members: &[u32],
    pos: &HashMap<u32, usize>,
    levels: impl Fn(usize) -> i32,
    cand_obj: impl Fn(usize) -> f64,
    costed_levels: &[i32],
    level_obj: impl Fn(i32) -> f64,
    cliques: &[Vec<u32>],
    dx: Option<&DesignIndex>,
    designs: &[usize],
    design_obj: impl Fn(usize) -> f64,
) -> Result<SelectionMip, MineplanningError> {
    let mut mip = MipModel::new(Sense::Maximize);
    let z: Vec<usize> = (0..members.len())
        .map(|m| mip.add_binary(cand_obj(m)))
        .collect::<Result<_, _>>()?;
    let y: BTreeMap<i32, usize> = costed_levels
        .iter()
        .map(|&l| Ok((l, mip.add_binary(level_obj(l))?)))
        .collect::<Result<_, MineplanningError>>()?;
    for k in cliques {
        let row: Vec<(usize, f64)> = k.iter().map(|id| (z[pos[id]], 1.0)).collect();
        mip.add_row(f64::NEG_INFINITY, 1.0, &row)?;
    }
    for m in 0..members.len() {
        if let Some(&yl) = y.get(&levels(m)) {
            mip.add_row(f64::NEG_INFINITY, 0.0, &[(z[m], 1.0), (yl, -1.0)])?;
        }
    }
    let n_designs = dx.map_or(0, |x| x.parent.len());
    let mut yd = vec![usize::MAX; n_designs];
    for &d in designs {
        yd[d] = mip.add_binary(design_obj(d))?;
    }
    if let Some(dx) = dx {
        for (m, &id) in members.iter().enumerate() {
            if let Some(&d) = dx.of_candidate.get(&id) {
                mip.add_row(f64::NEG_INFINITY, 0.0, &[(z[m], 1.0), (yd[d], -1.0)])?;
            }
        }
        let mut active = vec![false; n_designs];
        for &d in designs {
            if let Some(parent) = dx.parent[d] {
                mip.add_row(f64::NEG_INFINITY, 0.0, &[(yd[d], 1.0), (yd[parent], -1.0)])?;
            }
            active[d] = true;
        }
        for k in dx.live_sets(&active) {
            let row: Vec<(usize, f64)> = k.iter().map(|&d| (yd[d], 1.0)).collect();
            mip.add_row(f64::NEG_INFINITY, 1.0, &row)?;
        }
    }
    Ok(SelectionMip { mip, z, y, yd })
}

/// Greedy conflict-free candidate set by descending `score` (ties by ascending id),
/// skipping non-positive scores and stope or design conflicts, in `O(sum |K|)` time.
/// Returns `(taken, open_designs)`.
fn greedy_feasible(
    members: &[u32],
    pos: &HashMap<u32, usize>,
    score: impl Fn(usize) -> f64,
    cliques: &[Vec<u32>],
    dx: Option<&DesignIndex>,
) -> (Vec<bool>, Vec<bool>) {
    let n = members.len();
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| {
        score(b)
            .total_cmp(&score(a))
            .then(members[a].cmp(&members[b]))
    });
    let mut cliques_of_cand: Vec<Vec<usize>> = vec![Vec::new(); n];
    for (ci, k) in cliques.iter().enumerate() {
        for id in k {
            if let Some(&m) = pos.get(id) {
                cliques_of_cand[m].push(ci);
            }
        }
    }
    let mut taken_clique = vec![false; cliques.len()];
    let mut taken = vec![false; n];
    let mut open = vec![false; dx.map_or(0, |x| x.parent.len())];
    for m in order {
        if !(score(m) > 0.0) {
            continue;
        }
        if cliques_of_cand[m].iter().any(|&ci| taken_clique[ci]) {
            continue;
        }
        if let Some(dx) = dx
            && let Some(&d) = dx.of_candidate.get(&members[m])
        {
            if !dx.can_open(d, &open) {
                continue;
            }
            let mut cur = Some(d);
            while let Some(a) = cur {
                open[a] = true;
                cur = dx.parent[a];
            }
        }
        taken[m] = true;
        for &ci in &cliques_of_cand[m] {
            taken_clique[ci] = true;
        }
    }
    (taken, open)
}

/// Selects the non-conflicting candidates of a pool with the largest total value net of
/// level opening costs.
pub fn select_stopes(
    pool: &StopeCandidatePool,
    graph: &ConflictGraph,
    level_opening_costs: &BTreeMap<i32, f64>,
    settings: &MipSettings,
) -> Result<Selection, MineplanningError> {
    let cands = graph_candidates(pool, graph)?;
    let ids: Vec<u32> = cands.iter().map(|c| c.id).collect();
    let values: Vec<f64> = cands.iter().map(|c| c.value).collect();
    let levels: Vec<i32> = cands.iter().map(|c| c.level).collect();
    solve_selection(
        &SelectionProblem {
            ids: &ids,
            values: &values,
            levels: &levels,
            edges: &graph.edges,
            cliques: &graph.cliques,
            level_opening_costs,
            designs: None,
        },
        settings,
    )
}

/// Solves a selection problem given by values, levels, conflict edges, and clique rows.
/// With `designs`, a candidate also needs its design alternative: the designs in use get a
/// binary column each, and the candidates of designs joined by a parent link or a conflict
/// set share a component, so the components stay independent and their bounds add up.
pub fn solve_selection(
    p: &SelectionProblem<'_>,
    settings: &MipSettings,
) -> Result<Selection, MineplanningError> {
    settings.validate()?;
    validate_costs(p.level_opening_costs)?;
    let dx = p.designs.map(DesignAlternatives::index).transpose()?;
    let n = p.ids.len();
    if p.values.len() != n || p.levels.len() != n {
        return Err(MineplanningError::InvalidInput(
            "ids, values, and levels must have one entry per candidate".into(),
        ));
    }
    if let Some(i) = (0..n).find(|&i| !p.values[i].is_finite()) {
        return Err(MineplanningError::InvalidInput(format!(
            "candidate {} has a non-finite value",
            p.ids[i]
        )));
    }
    let index: HashMap<u32, usize> = p.ids.iter().enumerate().map(|(i, &id)| (id, i)).collect();
    if index.len() != n {
        return Err(MineplanningError::InvalidInput(
            "candidate ids repeat".into(),
        ));
    }
    for &(a, b) in p.edges {
        if !index.contains_key(&a) || !index.contains_key(&b) || a == b {
            return Err(MineplanningError::InvalidInput(format!(
                "conflict edge ({a}, {b}) names an unknown candidate or a loop"
            )));
        }
    }
    let clock = Instant::now();

    // Step 1: candidates with a non-positive value never improve a selection.
    let kept: Vec<u32> = (0..n)
        .filter(|&i| p.values[i] > 0.0)
        .map(|i| p.ids[i])
        .collect();
    let kept_set: BTreeSet<u32> = kept.iter().copied().collect();
    // Step 2: components of the conflict edges plus same-level links for costed levels.
    let mut links: Vec<(u32, u32)> = p
        .edges
        .iter()
        .filter(|(a, b)| kept_set.contains(a) && kept_set.contains(b))
        .copied()
        .collect();
    let mut first_on_level: BTreeMap<i32, u32> = BTreeMap::new();
    for &id in &kept {
        let l = p.levels[index[&id]];
        if p.level_opening_costs.contains_key(&l) {
            match first_on_level.get(&l) {
                Some(&f) => links.push((f, id)),
                None => {
                    first_on_level.insert(l, id);
                }
            }
        }
    }
    // Designs in use, their groups, and the first kept candidate of each group. A design
    // no kept candidate needs stays closed: opening it costs and frees nothing.
    let in_use = dx.as_ref().map(|dx| {
        let (active, group) = dx.in_use(kept.iter().copied());
        let mut first: HashMap<usize, u32> = HashMap::new();
        let mut design_links = Vec::new();
        for &id in &kept {
            if let Some(&d) = dx.of_candidate.get(&id) {
                match first.get(&group[d]) {
                    Some(&f) => design_links.push((f, id)),
                    None => {
                        first.insert(group[d], id);
                    }
                }
            }
        }
        (active, group, first, design_links)
    });
    let comps = match &in_use {
        Some((_, _, _, design_links)) => {
            components(&kept, &[&links[..], &design_links[..]].concat())
        }
        None => components(&kept, &links),
    };
    let mut member_of: HashMap<u32, usize> = HashMap::new();
    for (c, m) in comps.iter().enumerate() {
        for &id in m {
            member_of.insert(id, c);
        }
    }
    let mut comp_designs: Vec<Vec<usize>> = vec![Vec::new(); comps.len()];
    if let (Some((active, group, first, _)), Some(designs)) = (&in_use, p.designs) {
        let mut order: Vec<usize> = (0..active.len()).filter(|&d| active[d]).collect();
        order.sort_by_key(|&d| designs.ids[d]);
        for d in order {
            comp_designs[member_of[&first[&group[d]]]].push(d);
        }
    }
    // Every kept edge must sit in some clique row, or the MIP would miss a conflict.
    let kept_cliques = validate_clique_cover(p.cliques, p.edges, |id| kept_set.contains(&id))?;
    let mut comp_cliques: Vec<Vec<Vec<u32>>> = vec![Vec::new(); comps.len()];
    for r in kept_cliques {
        comp_cliques[member_of[&r[0]]].push(r);
    }

    // Step 3: one MIP per component, dispatched largest-first for multi-core balance and
    // reassembled in deterministic component order.
    let mut comp_order: Vec<usize> = (0..comps.len()).collect();
    comp_order.sort_unstable_by(|&a, &b| comps[b].len().cmp(&comps[a].len()).then(a.cmp(&b)));
    let mut keyed_results: Vec<(usize, Result<ComponentSolution, MineplanningError>)> = comp_order
        .par_iter()
        .map(|&ci| {
            let mut s = *settings;
            s.time_limit_s = (settings.time_limit_s - clock.elapsed().as_secs_f64()).max(1e-3);
            (
                ci,
                solve_component(
                    p,
                    &index,
                    dx.as_ref(),
                    &comps[ci],
                    &comp_cliques[ci],
                    &comp_designs[ci],
                    &s,
                ),
            )
        })
        .collect();
    keyed_results.sort_unstable_by_key(|&(ci, _)| ci);
    let results: Vec<Result<ComponentSolution, MineplanningError>> =
        keyed_results.into_iter().map(|(_, r)| r).collect();

    let mut selected = Vec::new();
    let mut opened = Vec::new();
    let mut selected_designs = Vec::new();
    let mut reports = Vec::with_capacity(results.len());
    for r in results {
        let (sel, lv, ds, rep) = r?;
        selected.extend(sel);
        opened.extend(lv);
        selected_designs.extend(ds);
        reports.push(rep);
    }
    selected.sort_unstable();
    opened.sort_unstable();
    opened.dedup();
    selected_designs.sort_unstable();

    let mut status = MipStatus::Optimal;
    let (mut inc, mut bound) = (0.0, 0.0);
    let (mut nodes, mut failed, mut iters) = (0, 0, 0);
    for r in &reports {
        let rep = &r.report;
        match rep.status {
            MipStatus::Optimal => {}
            MipStatus::TimeLimit => status = MipStatus::TimeLimit,
            MipStatus::NodeLimit if status == MipStatus::Optimal => status = MipStatus::NodeLimit,
            MipStatus::NodeLimit => {}
            other => {
                return Err(MineplanningError::InvalidInput(format!(
                    "a selection component returned status {}; set packing is always feasible and bounded",
                    other.as_str()
                )));
            }
        }
        inc += rep.incumbent.unwrap_or(0.0);
        bound += rep.bound;
        nodes += rep.nodes_explored;
        failed += rep.nodes_failed;
        iters += rep.lp_iterations;
    }
    let report = mip_report_from_gap(
        status,
        Some(inc),
        bound,
        nodes,
        failed,
        iters,
        clock.elapsed().as_secs_f64(),
    );
    let lost = compute_losers(p.ids, &index, p.edges, &selected, |i| p.values[i]);
    Ok(Selection {
        selected_ids: selected,
        opened_levels: opened,
        selected_designs,
        report,
        components: reports,
        lost,
    })
}

/// Selected candidates, opened levels, selected designs, and the report of one component.
type ComponentSolution = (Vec<u32>, Vec<i32>, Vec<u32>, ComponentReport);

/// `designs` holds the positions of the designs this component uses, by ascending id.
fn solve_component(
    p: &SelectionProblem<'_>,
    index: &HashMap<u32, usize>,
    dx: Option<&DesignIndex>,
    members: &[u32],
    cliques: &[Vec<u32>],
    designs: &[usize],
    settings: &MipSettings,
) -> Result<ComponentSolution, MineplanningError> {
    let value = |id: u32| p.values[index[&id]];
    let level = |id: u32| p.levels[index[&id]];
    let design = |id: u32| dx.and_then(|x| x.of_candidate.get(&id).copied());
    let design_cost = |d: usize| p.designs.map_or(0.0, |x| x.costs[d]);
    let mut levels: Vec<i32> = members.iter().map(|&id| level(id)).collect();
    levels.sort_unstable();
    levels.dedup();
    let costed: Vec<i32> = levels
        .iter()
        .copied()
        .filter(|l| p.level_opening_costs.contains_key(l))
        .collect();

    if members.len() == 1 && costed.is_empty() && designs.is_empty() {
        let v = value(members[0]);
        let report = mip_report_from_gap(MipStatus::Optimal, Some(v), v, 0, 0, 0, 0.0);
        return Ok((
            members.to_vec(),
            Vec::new(),
            Vec::new(),
            ComponentReport {
                candidate_ids: members.to_vec(),
                levels,
                report,
            },
        ));
    }

    let pos: HashMap<u32, usize> = members.iter().enumerate().map(|(m, &id)| (id, m)).collect();
    let sm = build_selection_mip(
        members,
        &pos,
        |m| level(members[m]),
        |m| value(members[m]),
        &costed,
        |l| -p.level_opening_costs[&l],
        cliques,
        dx,
        designs,
        |d| -design_cost(d),
    )?;

    // Greedy start: by value, skipping stope and design conflicts, then close levels and
    // designs that do not pay.
    let (mut taken, mut open) = greedy_feasible(members, &pos, |m| value(members[m]), cliques, dx);
    let mut x = vec![0.0; sm.mip.num_cols()];
    for (&l, &y) in &sm.y {
        let gain: f64 = (0..members.len())
            .filter(|&m| taken[m] && level(members[m]) == l)
            .map(|m| value(members[m]))
            .sum();
        if gain > p.level_opening_costs[&l] {
            x[y] = 1.0;
        } else {
            for m in 0..members.len() {
                if level(members[m]) == l {
                    taken[m] = false;
                }
            }
        }
    }
    if let Some(dx) = dx {
        // Deepest designs first, so a design counts the net gain of the children it keeps;
        // a design that does not pay closes with its descendants and their candidates.
        let member_design: Vec<Option<usize>> = members.iter().map(|&id| design(id)).collect();
        let mut by_depth: Vec<usize> = designs.to_vec();
        by_depth.sort_by_key(|&d| std::cmp::Reverse(dx.depth[d]));
        let mut net: HashMap<usize, f64> = HashMap::with_capacity(designs.len());
        for &d in &by_depth {
            if !open[d] {
                continue;
            }
            let direct: f64 = (0..members.len())
                .filter(|&m| taken[m] && member_design[m] == Some(d))
                .map(|m| value(members[m]))
                .sum();
            let children: f64 = designs
                .iter()
                .filter(|&&c| open[c] && dx.parent[c] == Some(d))
                .map(|c| net[c])
                .sum();
            let gain = direct + children;
            if gain > design_cost(d) {
                net.insert(d, gain - design_cost(d));
            } else {
                for m in 0..members.len() {
                    if member_design[m].is_some_and(|q| dx.is_ancestor(d, q)) {
                        taken[m] = false;
                    }
                }
                for &c in designs {
                    if dx.is_ancestor(d, c) {
                        open[c] = false;
                    }
                }
            }
        }
        for &d in designs {
            if open[d] {
                x[sm.yd[d]] = 1.0;
            }
        }
    }
    for m in 0..members.len() {
        if taken[m] {
            x[sm.z[m]] = 1.0;
        }
    }

    let sol = BranchAndBoundSolver::new(*settings).solve_with_start(&sm.mip, Some(&x))?;
    let xs = sol.x.as_deref().unwrap_or(&x);
    let mut chosen: Vec<u32> = members
        .iter()
        .enumerate()
        .filter(|&(m, _)| xs[sm.z[m]] > 0.5)
        .map(|(_, &id)| id)
        .collect();
    chosen.sort_unstable();
    let opened: Vec<i32> =
        sm.y.iter()
            .filter(|&(_, &y)| xs[y] > 0.5)
            .map(|(&l, _)| l)
            .collect();
    let selected_designs: Vec<u32> = designs
        .iter()
        .filter(|&&d| xs[sm.yd[d]] > 0.5)
        .map(|&d| p.designs.expect("designs in use").ids[d])
        .collect();
    Ok((
        chosen,
        opened,
        selected_designs,
        ComponentReport {
            candidate_ids: members.to_vec(),
            levels,
            report: sol.report,
        },
    ))
}

/// Scenario values of a CVaR selection problem and its conflict cliques.
pub struct CvarProblem<'a> {
    pub ids: &'a [u32],
    pub levels: &'a [i32],
    /// Candidate-major values: `values[m * n_scenarios + s]` is candidate `m` in scenario `s`.
    pub values: &'a [f64],
    pub n_scenarios: usize,
    pub edges: &'a [(u32, u32)],
    pub cliques: &'a [Vec<u32>],
    pub level_opening_costs: &'a BTreeMap<i32, f64>,
    /// Design alternatives the candidates belong to; None selects on levels alone.
    pub designs: Option<&'a DesignAlternatives>,
}

/// A CVaR selection: the selection, its expected value, its lower-tail CVaR, and its net
/// value in every scenario (level and design opening costs subtracted).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CvarSelection {
    pub selection: Selection,
    pub expected_value: f64,
    pub cvar: f64,
    pub scenario_values: Vec<f64>,
}

/// Lower-tail conditional value at risk: the mean of the worst `alpha` fraction of the
/// equally likely `values`, with the boundary scenario counted fractionally. It equals
/// `max_eta eta - sum_s max(0, eta - values[s]) / (alpha S)` (Rockafellar and Uryasev).
pub fn lower_tail_cvar(values: &[f64], alpha: f64) -> Result<f64, MineplanningError> {
    validate_alpha(alpha)?;
    if values.is_empty() {
        return Err(MineplanningError::InvalidInput(
            "lower_tail_cvar needs at least one value".into(),
        ));
    }
    let mut v = values.to_vec();
    v.sort_by(f64::total_cmp);
    let k = alpha * v.len() as f64;
    let j = (k.floor() as usize).min(v.len() - 1);
    let head: f64 = v[..j].iter().sum();
    Ok((head + (k - j as f64) * v[j]) / k)
}

fn validate_alpha(alpha: f64) -> Result<(), MineplanningError> {
    if !(alpha > 0.0 && alpha <= 1.0) {
        return Err(MineplanningError::InvalidInput(format!(
            "alpha must be in (0, 1]; got {alpha}"
        )));
    }
    Ok(())
}

struct CvarPrepared {
    index: HashMap<u32, usize>,
    cliques: Vec<Vec<u32>>,
    costed: Vec<i32>,
    dx: Option<DesignIndex>,
    /// Positions of the designs in use (those of a candidate and their ancestors), by
    /// ascending id.
    designs: Vec<usize>,
}

fn prepare_cvar(p: &CvarProblem<'_>) -> Result<CvarPrepared, MineplanningError> {
    validate_costs(p.level_opening_costs)?;
    let n = p.ids.len();
    let s = p.n_scenarios;
    if s == 0 {
        return Err(MineplanningError::InvalidInput(
            "a CVaR selection needs at least one scenario".into(),
        ));
    }
    if p.levels.len() != n || p.values.len() != n * s {
        return Err(MineplanningError::InvalidInput(format!(
            "levels must have one entry per candidate and values {n} x {s} entries"
        )));
    }
    if let Some(k) = p.values.iter().position(|v| !v.is_finite()) {
        return Err(MineplanningError::InvalidInput(format!(
            "candidate {} has a non-finite value in scenario {}",
            p.ids[k / s],
            k % s
        )));
    }
    let index: HashMap<u32, usize> = p.ids.iter().enumerate().map(|(i, &id)| (id, i)).collect();
    if index.len() != n {
        return Err(MineplanningError::InvalidInput(
            "candidate ids repeat".into(),
        ));
    }
    let cliques = validate_clique_cover(p.cliques, p.edges, |id| index.contains_key(&id))?;
    let mut costed: Vec<i32> = p
        .levels
        .iter()
        .copied()
        .filter(|l| p.level_opening_costs.contains_key(l))
        .collect();
    costed.sort_unstable();
    costed.dedup();
    let dx = p.designs.map(DesignAlternatives::index).transpose()?;
    let mut designs = Vec::new();
    if let (Some(dx), Some(d)) = (&dx, p.designs) {
        let (active, _) = dx.in_use(p.ids.iter().copied());
        designs = (0..active.len()).filter(|&i| active[i]).collect();
        designs.sort_by_key(|&i| d.ids[i]);
    }
    Ok(CvarPrepared {
        index,
        cliques,
        costed,
        dx,
        designs,
    })
}

/// How [`solve_cvar_selection`] carries the scenarios.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CvarMethod {
    /// One MIP with the value-at-risk column and a shortfall column and a dense row per
    /// scenario (Rockafellar and Uryasev).
    #[default]
    Coupled,
    /// L-shaped scenario cuts: a master MIP bounds the CVaR by one column and a cut per
    /// round, each round adds the cut of the tail weights at the master's selection, and
    /// the loop stops when the master's CVaR column equals the true CVaR of its selection or
    /// the gap closes.
    Benders,
}

impl CvarMethod {
    pub fn parse(s: &str) -> Result<Self, MineplanningError> {
        match s {
            "coupled" => Ok(Self::Coupled),
            "benders" => Ok(Self::Benders),
            _ => Err(MineplanningError::InvalidInput(format!(
                "method must be 'coupled' or 'benders'; got {s:?}"
            ))),
        }
    }
}

/// Rockafellar-Uryasev CVaR selection: maximize
/// `lambda_ev * mean_s V_s(z) + (1 - lambda_ev) * CVaR_alpha(V(z))` over conflict-free
/// selections, where `V_s(z)` is the selection's value in scenario `s` net of level and
/// design opening costs. With `designs`, the selection also honours the linkage, hierarchy,
/// and conflict rows of the design alternatives, in one MIP. With `min_cvar`, also require `CVaR_alpha(V(z)) >= min_cvar` (the
/// epsilon-constraint of [`cvar_frontier`]); None is returned when no selection meets it.
///
/// [`CvarMethod::Coupled`] solves one MIP with the `S` dense scenario rows.
/// [`CvarMethod::Benders`] keeps them out: its master MIP holds the clique, level, and
/// design rows,
/// one CVaR column, and the cuts `theta <= sum_s q_s V_s(z)`, each `q` the tail weights
/// of an earlier master selection. Both return the exact portfolio CVaR optimum within the
/// gap of `settings`; the Benders report sums nodes and LP iterations over the master
/// solves and its bound is the smallest master bound.
pub fn solve_cvar_selection(
    p: &CvarProblem<'_>,
    lambda_ev: f64,
    alpha: f64,
    min_cvar: Option<f64>,
    method: CvarMethod,
    settings: &MipSettings,
) -> Result<Option<CvarSelection>, MineplanningError> {
    settings.validate()?;
    validate_alpha(alpha)?;
    if !(0.0..=1.0).contains(&lambda_ev) {
        return Err(MineplanningError::InvalidInput(format!(
            "lambda_ev must be in [0, 1]; got {lambda_ev}"
        )));
    }
    if let Some(e) = min_cvar
        && !e.is_finite()
    {
        return Err(MineplanningError::InvalidInput(format!(
            "min_cvar must be finite; got {e}"
        )));
    }
    let prep = prepare_cvar(p)?;
    solve_cvar_prepared(p, &prep, lambda_ev, alpha, min_cvar, method, settings, None)
}

/// Sparse representation of a CVaR risk-envelope weight vector `q`: `(scenario_idx, weight)`
/// pairs with `weight > 0`, sorted by ascending `scenario_idx`.
type SparseCut = Vec<(usize, f64)>;

#[allow(clippy::too_many_arguments)]
fn solve_cvar_prepared(
    p: &CvarProblem<'_>,
    prep: &CvarPrepared,
    lambda_ev: f64,
    alpha: f64,
    min_cvar: Option<f64>,
    method: CvarMethod,
    settings: &MipSettings,
    mut shared_cuts: Option<&mut Vec<SparseCut>>,
) -> Result<Option<CvarSelection>, MineplanningError> {
    let clock = Instant::now();
    let (n, s) = (p.ids.len(), p.n_scenarios);
    let sf = s as f64;
    let tail = lambda_ev < 1.0 || min_cvar.is_some();

    // Pure expected value with no CVaR floor decomposes across conflict components via
    // solve_selection (exact component-wise parallelism + non-positive pruning).
    if !tail {
        let mean_unscaled: Vec<f64> = (0..n)
            .map(|m| p.values[m * s..(m + 1) * s].iter().sum::<f64>() / sf)
            .collect();
        let active_edges: Vec<(u32, u32)> = p
            .edges
            .iter()
            .copied()
            .filter(|(a, b)| prep.index.contains_key(a) && prep.index.contains_key(b))
            .collect();
        let selection = solve_selection(
            &SelectionProblem {
                ids: p.ids,
                values: &mean_unscaled,
                levels: p.levels,
                edges: &active_edges,
                cliques: &prep.cliques,
                level_opening_costs: p.level_opening_costs,
                designs: p.designs,
            },
            settings,
        )?;
        let fixed_levels: f64 = selection
            .opened_levels
            .iter()
            .map(|l| p.level_opening_costs[l])
            .sum();
        let fixed_designs: f64 = match (&prep.dx, p.designs) {
            (Some(dx), Some(d)) => selection
                .selected_designs
                .iter()
                .map(|id| d.costs[dx.pos[id]])
                .sum(),
            _ => 0.0,
        };
        let fixed = fixed_levels + fixed_designs;
        let mut scenario_values = vec![0.0; s];
        for id in &selection.selected_ids {
            let m = prep.index[id];
            let row = &p.values[m * s..(m + 1) * s];
            for k in 0..s {
                scenario_values[k] += row[k];
            }
        }
        for x in &mut scenario_values {
            *x -= fixed;
        }
        let expected_value = scenario_values.iter().sum::<f64>() / sf;
        let cvar = lower_tail_cvar(&scenario_values, alpha)?;
        return Ok(Some(CvarSelection {
            selection,
            expected_value,
            cvar,
            scenario_values,
        }));
    }

    // The MIP works in units of the largest value magnitude, so scenario coefficients sit
    // near the unit entries of eta and u; reports are scaled back.
    let unit = p
        .values
        .iter()
        .chain(p.level_opening_costs.values())
        .chain(p.designs.iter().flat_map(|d| &d.costs))
        .fold(0.0_f64, |a, &b| a.max(b.abs()));
    let unit = if unit > 0.0 { unit } else { 1.0 };

    // Full-problem mean (for loser scoring over all candidates).
    let full_mean: Vec<f64> = (0..n)
        .map(|m| p.values[m * s..(m + 1) * s].iter().sum::<f64>() / (unit * sf))
        .collect();

    // Candidates whose value is <= 0 in every scenario never improve EV or CVaR and only
    // add conflicts or fixed costs, so fixing z_m = 0 is strictly dominating.
    let kept_orig: Vec<usize> = (0..n)
        .filter(|&m| p.values[m * s..(m + 1) * s].iter().any(|&val| val > 0.0))
        .collect();
    if kept_orig.is_empty() {
        if min_cvar.is_some_and(|e| e > 0.0) {
            return Ok(None);
        }
        let mut levels: Vec<i32> = p.levels.to_vec();
        levels.sort_unstable();
        levels.dedup();
        let mut ids_sorted = p.ids.to_vec();
        ids_sorted.sort_unstable();
        let report = mip_report_from_gap(
            MipStatus::Optimal,
            Some(0.0),
            0.0,
            0,
            0,
            0,
            clock.elapsed().as_secs_f64(),
        );
        let lost = compute_losers(p.ids, &prep.index, p.edges, &[], |m| full_mean[m]);
        return Ok(Some(CvarSelection {
            selection: Selection {
                selected_ids: Vec::new(),
                opened_levels: Vec::new(),
                selected_designs: Vec::new(),
                report,
                components: vec![ComponentReport {
                    candidate_ids: ids_sorted,
                    levels,
                    report,
                }],
                lost,
            },
            expected_value: 0.0,
            cvar: 0.0,
            scenario_values: vec![0.0; s],
        }));
    }

    let nk = kept_orig.len();
    let kept_ids: Vec<u32> = kept_orig.iter().map(|&m| p.ids[m]).collect();
    let kept_levels: Vec<i32> = kept_orig.iter().map(|&m| p.levels[m]).collect();
    let kept_pos: HashMap<u32, usize> = kept_ids
        .iter()
        .enumerate()
        .map(|(i, &id)| (id, i))
        .collect();
    let kept_cliques: Vec<Vec<u32>> = if nk == n {
        prep.cliques.clone()
    } else {
        prep.cliques
            .iter()
            .filter_map(|k| {
                let r: Vec<u32> = k
                    .iter()
                    .copied()
                    .filter(|id| kept_pos.contains_key(id))
                    .collect();
                (r.len() >= 2).then_some(r)
            })
            .collect()
    };
    let kept_costed: Vec<i32> = if nk == n {
        prep.costed.clone()
    } else {
        let mut c: Vec<i32> = kept_levels
            .iter()
            .copied()
            .filter(|l| p.level_opening_costs.contains_key(l))
            .collect();
        c.sort_unstable();
        c.dedup();
        c
    };
    let kept_designs: Vec<usize> = if nk == n {
        prep.designs.clone()
    } else if let (Some(dx), Some(d)) = (&prep.dx, p.designs) {
        let (active, _) = dx.in_use(kept_ids.iter().copied());
        let mut ds: Vec<usize> = (0..active.len()).filter(|&i| active[i]).collect();
        ds.sort_by_key(|&i| d.ids[i]);
        ds
    } else {
        Vec::new()
    };

    // Precompute scaled scenario values in contiguous candidate-major layout (nk * s).
    let mut scaled_vals = Vec::with_capacity(nk * s);
    let mut mean = Vec::with_capacity(nk);
    for &orig_m in &kept_orig {
        let row = &p.values[orig_m * s..(orig_m + 1) * s];
        let mut sum = 0.0;
        for &val in row {
            let sv = val / unit;
            scaled_vals.push(sv);
            sum += sv;
        }
        mean.push(sum / sf);
    }
    let cost_of = |l: &i32| p.level_opening_costs[l] / unit;
    let design_cost = |d: &usize| p.designs.map_or(0.0, |x| x.costs[*d]) / unit;
    let cost_total = kept_costed.iter().map(cost_of).sum::<f64>()
        + kept_designs.iter().map(design_cost).sum::<f64>();

    let SelectionMip { mut mip, z, y, yd } = build_selection_mip(
        &kept_ids,
        &kept_pos,
        |m| kept_levels[m],
        |m| lambda_ev * mean[m],
        &kept_costed,
        |l| -lambda_ev * cost_of(&l),
        &kept_cliques,
        prep.dx.as_ref(),
        &kept_designs,
        |d| -lambda_ev * design_cost(&d),
    )?;
    // Greedy start by expected value, skipping stope and design conflicts; the tail columns
    // take their exact values.
    let (taken, start_designs) = greedy_feasible(
        &kept_ids,
        &kept_pos,
        |m| mean[m],
        &kept_cliques,
        prep.dx.as_ref(),
    );
    // Hoist fixed level + design costs outside the 0..s loop and accumulate contiguous rows.
    let net = |taken: &[bool], yv: &dyn Fn(i32) -> bool, dv: &dyn Fn(usize) -> bool| -> Vec<f64> {
        let levels_cost: f64 = kept_costed.iter().filter(|&&l| yv(l)).map(cost_of).sum();
        let designs_cost: f64 = kept_designs
            .iter()
            .filter(|&&d| dv(d))
            .map(design_cost)
            .sum();
        let fixed = levels_cost + designs_cost;
        let mut out = vec![0.0; s];
        for m in 0..nk {
            if taken[m] {
                let row = &scaled_vals[m * s..(m + 1) * s];
                for k in 0..s {
                    out[k] += row[k];
                }
            }
        }
        for x in &mut out {
            *x -= fixed;
        }
        out
    };
    let start_open: BTreeSet<i32> = y
        .keys()
        .copied()
        .filter(|&l| (0..nk).any(|m| taken[m] && kept_levels[m] == l))
        .collect();
    let start_vals = net(&taken, &|l| start_open.contains(&l), &|d| start_designs[d]);
    let start = |cols: usize| -> Vec<f64> {
        let mut x = vec![0.0; cols];
        for m in 0..nk {
            if taken[m] {
                x[z[m]] = 1.0;
            }
        }
        for l in &start_open {
            x[y[l]] = 1.0;
        }
        for &d in &kept_designs {
            if start_designs[d] {
                x[yd[d]] = 1.0;
            }
        }
        x
    };

    // eta is the value at risk; any optimal eta lies between the smallest and largest
    // scenario value a selection can reach, so this box never cuts an optimum. The CVaR
    // lies in the same box.
    let mut neg_sum = vec![0.0; s];
    let mut pos_sum = vec![0.0; s];
    for m in 0..nk {
        let row = &scaled_vals[m * s..(m + 1) * s];
        for k in 0..s {
            if row[k] < 0.0 {
                neg_sum[k] += row[k];
            } else {
                pos_sum[k] += row[k];
            }
        }
    }
    let mut eta_lo = f64::INFINITY;
    let mut eta_hi = f64::NEG_INFINITY;
    for k in 0..s {
        eta_lo = eta_lo.min(neg_sum[k] - cost_total);
        eta_hi = eta_hi.max(pos_sum[k]);
    }
    let w = 1.0 / (alpha * sf);
    let mut scaled = *settings;
    scaled.abs_gap = settings.abs_gap / unit;

    let (mut report, best_x) = match method {
        CvarMethod::Benders => {
            let floor = min_cvar.map_or(eta_lo, |e| eta_lo.max(e / unit));
            if floor > eta_hi {
                return Ok(None);
            }
            let need = min_cvar.map(|e| e / unit);
            let theta = mip.add_col(1.0 - lambda_ev, floor, eta_hi, false)?;
            // Sparse tail weights at scenario values, as lower_tail_cvar counts them:
            // 1 / (alpha S) on the worst floor(alpha S), the remainder on the next, ties by
            // index, stored sorted by scenario index k with only positive weights.
            let weights = |vals: &[f64]| -> SparseCut {
                let mut order: Vec<usize> = (0..s).collect();
                order.sort_by(|&a, &b| vals[a].total_cmp(&vals[b]).then(a.cmp(&b)));
                let k = alpha * sf;
                let j = (k.floor() as usize).min(s - 1);
                let mut nz = Vec::with_capacity(j + 1);
                let inv_k = 1.0 / k;
                for &i in &order[..j] {
                    nz.push((i, inv_k));
                }
                let rem = (k - j as f64) / k;
                if rem > 0.0 {
                    nz.push((order[j], rem));
                }
                nz.sort_unstable_by_key(|&(idx, _)| idx);
                nz
            };
            // Sparse cut_row: iterates only over nonzero entries of q (~10x fewer FLOPs for
            // alpha = 0.1).
            let cut_row = |nz: &[(usize, f64)]| -> Vec<(usize, f64)> {
                let mut row = Vec::with_capacity(1 + nk + y.len() + kept_designs.len());
                row.push((theta, 1.0));
                for m in 0..nk {
                    let v_row = &scaled_vals[m * s..(m + 1) * s];
                    let mut c = 0.0;
                    for &(k, qk) in nz {
                        c += qk * v_row[k];
                    }
                    if c != 0.0 {
                        row.push((z[m], -c));
                    }
                }
                let qs: f64 = nz.iter().map(|&(_, qk)| qk).sum();
                row.extend(y.iter().map(|(l, &yl)| (yl, qs * cost_of(l))));
                row.extend(kept_designs.iter().map(|d| (yd[*d], qs * design_cost(d))));
                row
            };
            let eval = |xs: &[f64]| -> Result<(Vec<f64>, f64, f64), MineplanningError> {
                let chosen: Vec<bool> = (0..nk).map(|m| xs[z[m]] > 0.5).collect();
                let vals = net(&chosen, &|l| xs[y[&l]] > 0.5, &|d| xs[yd[d]] > 0.5);
                let cv = lower_tail_cvar(&vals, alpha)?;
                let ev = vals.iter().sum::<f64>() / sf;
                Ok((vals, cv, lambda_ev * ev + (1.0 - lambda_ev) * cv))
            };
            // Cut violations and the CVaR floor are judged at this tolerance in units of
            // the largest value magnitude.
            const TOL: f64 = 1e-9;
            let uniform_cut: SparseCut = (0..s).map(|k| (k, 1.0 / sf)).collect();
            let mut cuts: Vec<SparseCut> = vec![uniform_cut, weights(&start_vals)];
            if let Some(ref pool) = shared_cuts {
                for q in pool.iter() {
                    if !cuts.contains(q) {
                        cuts.push(q.clone());
                    }
                }
            }
            // Deduplicate initial cuts while preserving insertion order.
            let mut unique_cuts: Vec<SparseCut> = Vec::with_capacity(cuts.len());
            for q in cuts {
                if !unique_cuts.contains(&q) {
                    mip.add_row(f64::NEG_INFINITY, 0.0, &cut_row(&q))?;
                    unique_cuts.push(q);
                }
            }
            let mut cuts = unique_cuts;
            let mut x0 = start(mip.num_cols());
            let (_, cv0, obj0) = eval(&x0)?;
            x0[theta] = cv0.clamp(floor, eta_hi);
            let mut best = need.is_none_or(|e| cv0 >= e).then(|| (obj0, x0.clone()));
            let mut bound = f64::INFINITY;
            let (mut nodes, mut failed, mut iters) = (0u64, 0u64, 0u64);
            let mut status = MipStatus::Optimal;
            loop {
                let left = settings.time_limit_s - clock.elapsed().as_secs_f64();
                if left <= 0.0 {
                    status = MipStatus::TimeLimit;
                    break;
                }
                let mut st = scaled;
                st.time_limit_s = left;
                let hint = best.as_ref().map_or(&x0, |b| &b.1);
                let sol = BranchAndBoundSolver::new(st).solve_with_start(&mip, Some(hint))?;
                nodes += sol.report.nodes_explored;
                failed += sol.report.nodes_failed;
                iters += sol.report.lp_iterations;
                match sol.report.status {
                    MipStatus::Infeasible if best.is_none() => {
                        status = MipStatus::Infeasible;
                        break;
                    }
                    MipStatus::Infeasible => {
                        if !bound.is_finite() {
                            if let Some((inc, _)) = &best {
                                bound = *inc;
                            } else {
                                status = MipStatus::Infeasible;
                            }
                        }
                        break;
                    }
                    MipStatus::Unbounded => {
                        return Err(MineplanningError::InvalidInput(
                            "the CVaR master MIP is unbounded; scenario values must be finite"
                                .into(),
                        ));
                    }
                    MipStatus::Optimal => bound = bound.min(sol.report.bound),
                    other => {
                        bound = bound.min(sol.report.bound);
                        status = other;
                    }
                }
                let Some(xs) = sol.x else { break };
                let (vals, cv, obj) = eval(&xs)?;
                if need.is_none_or(|e| cv >= e - TOL) && best.as_ref().is_none_or(|b| obj > b.0) {
                    let mut xb = xs.clone();
                    xb[theta] = cv.clamp(floor, eta_hi);
                    best = Some((obj, xb));
                }
                if status != MipStatus::Optimal {
                    break;
                }
                if let Some((inc, _)) = &best {
                    let gap = bound - inc;
                    if gap <= scaled.abs_gap.max(TOL)
                        || gap <= scaled.rel_gap * bound.abs().max(1e-12)
                    {
                        break;
                    }
                }
                // The master's CVaR column matches the true CVaR of its selection, so the
                // master optimum is exact; a repeated cut means the same.
                if xs[theta] - cv <= TOL {
                    break;
                }
                let q = weights(&vals);
                if cuts.contains(&q) {
                    break;
                }
                mip.add_row(f64::NEG_INFINITY, 0.0, &cut_row(&q))?;
                if let Some(ref mut pool) = shared_cuts
                    && !pool.contains(&q)
                {
                    pool.push(q.clone());
                }
                cuts.push(q);
            }
            if let Some(ref mut pool) = shared_cuts {
                for q in &cuts {
                    if !pool.contains(q) {
                        pool.push(q.clone());
                    }
                }
            }
            let inc = best.as_ref().map(|b| b.0);
            let bound = if status == MipStatus::Infeasible {
                0.0
            } else {
                inc.map_or(bound, |i| bound.max(i))
            };
            let report = mip_report_from_gap(status, inc, bound, nodes, failed, iters, 0.0);
            (report, best.map(|b| b.1))
        }
        CvarMethod::Coupled => {
            let eta = mip.add_col(1.0 - lambda_ev, eta_lo, eta_hi, false)?;
            let mut u_cols = Vec::with_capacity(s);
            let mut row = Vec::with_capacity(nk + y.len() + kept_designs.len() + 2);
            for k in 0..s {
                let u = mip.add_col(-(1.0 - lambda_ev) * w, 0.0, eta_hi - eta_lo, false)?;
                row.clear();
                for m in 0..nk {
                    let sv = scaled_vals[m * s + k];
                    if sv != 0.0 {
                        row.push((z[m], sv));
                    }
                }
                row.extend(y.iter().map(|(l, &yl)| (yl, -cost_of(l))));
                row.extend(kept_designs.iter().map(|d| (yd[*d], -design_cost(d))));
                row.push((eta, -1.0));
                row.push((u, 1.0));
                mip.add_row(0.0, f64::INFINITY, &row)?;
                u_cols.push(u);
            }
            if let Some(e) = min_cvar {
                let mut erow = Vec::with_capacity(1 + u_cols.len());
                erow.push((eta, 1.0));
                erow.extend(u_cols.iter().map(|&u| (u, -w)));
                mip.add_row(e / unit, f64::INFINITY, &erow)?;
            }
            let mut x = start(mip.num_cols());
            let var = {
                let mut sorted = start_vals.clone();
                sorted.sort_by(f64::total_cmp);
                let j = ((alpha * sf).floor() as usize).min(s - 1);
                sorted[j]
            };
            x[eta] = var.clamp(eta_lo, eta_hi);
            for k in 0..s {
                x[u_cols[k]] = (x[eta] - start_vals[k]).max(0.0);
            }
            let sol = BranchAndBoundSolver::new(scaled).solve_with_start(&mip, Some(&x))?;
            (sol.report, sol.x)
        }
    };
    report.incumbent = report.incumbent.map(|o| o * unit);
    report.bound *= unit;
    report.gap_abs *= unit;
    let xs = match (best_x, report.status) {
        (_, MipStatus::Infeasible) => return Ok(None),
        (Some(xs), _) => xs,
        (None, MipStatus::Unbounded) => {
            return Err(MineplanningError::InvalidInput(
                "the CVaR selection LP is unbounded; scenario values must be finite".into(),
            ));
        }
        (None, _) if min_cvar.is_some() => return Ok(None),
        (None, _) => start(mip.num_cols()),
    };
    let chosen: Vec<bool> = (0..nk).map(|m| xs[z[m]] > 0.5).collect();
    let opened_levels: Vec<i32> = y
        .iter()
        .filter(|&(_, &yl)| xs[yl] > 0.5)
        .map(|(&l, _)| l)
        .collect();
    let scenario_values: Vec<f64> = net(
        &chosen,
        &|l: i32| opened_levels.contains(&l),
        &|d: usize| xs[yd[d]] > 0.5,
    )
    .into_iter()
    .map(|x| x * unit)
    .collect();
    let mut selected_designs: Vec<u32> = kept_designs
        .iter()
        .filter(|&&d| xs[yd[d]] > 0.5)
        .map(|&d| p.designs.expect("designs in use").ids[d])
        .collect();
    selected_designs.sort_unstable();
    let expected_value = scenario_values.iter().sum::<f64>() / sf;
    let cvar = lower_tail_cvar(&scenario_values, alpha)?;
    if report.incumbent.is_none() {
        let obj = lambda_ev * expected_value + (1.0 - lambda_ev) * cvar;
        report.incumbent = Some(obj);
        if report.bound.is_finite() {
            report.bound = report.bound.max(obj);
            report.gap_abs = (report.bound - obj).max(0.0);
            report.gap_rel = report.gap_abs / report.bound.abs().max(1e-12);
        } else {
            report.gap_abs = f64::INFINITY;
            report.gap_rel = f64::INFINITY;
        }
    }
    if report.gap_rel.is_nan() {
        report.gap_rel = if report.status == MipStatus::Infeasible {
            0.0
        } else {
            f64::INFINITY
        };
    }

    let mut selected_ids: Vec<u32> = (0..nk)
        .filter(|&m| chosen[m])
        .map(|m| kept_ids[m])
        .collect();
    selected_ids.sort_unstable();
    let lost = compute_losers(p.ids, &prep.index, p.edges, &selected_ids, |m| full_mean[m]);
    let mut levels: Vec<i32> = p.levels.to_vec();
    levels.sort_unstable();
    levels.dedup();
    report.solve_time_s = clock.elapsed().as_secs_f64();
    let mut ids_sorted = p.ids.to_vec();
    ids_sorted.sort_unstable();
    Ok(Some(CvarSelection {
        selection: Selection {
            selected_ids,
            opened_levels,
            selected_designs,
            report,
            components: vec![ComponentReport {
                candidate_ids: ids_sorted,
                levels,
                report,
            }],
            lost,
        },
        expected_value,
        cvar,
        scenario_values,
    }))
}

/// Largest number of points [`cvar_frontier`] traces.
pub const MAX_FRONTIER_POINTS: usize = 25;

/// Expected value versus CVaR trade-off by the epsilon-constraint method: the first point
/// maximizes expected value; each next one maximizes expected value subject to
/// `CVaR >= CVaR(previous) + 1e-3 * (CVaR_max - CVaR(first))`, so non-dominated
/// selections off the convex hull (which no weighted sum finds) are recovered. Stops at
/// the largest CVaR, when no selection meets the constraint, or after `max_points`
/// (at most [`MAX_FRONTIER_POINTS`]). Dominated points are dropped; the rest come back by
/// ascending CVaR. Every point is solved with `method`.
pub fn cvar_frontier(
    p: &CvarProblem<'_>,
    alpha: f64,
    max_points: usize,
    method: CvarMethod,
    settings: &MipSettings,
) -> Result<Vec<CvarSelection>, MineplanningError> {
    if !(1..=MAX_FRONTIER_POINTS).contains(&max_points) {
        return Err(MineplanningError::InvalidInput(format!(
            "max_points must be in [1, {MAX_FRONTIER_POINTS}]; got {max_points}"
        )));
    }
    settings.validate()?;
    validate_alpha(alpha)?;
    let prep = prepare_cvar(p)?;
    let no_point = || MineplanningError::InvalidInput("set packing is always feasible".into());
    // Solve the EV-maximizing endpoint (component-decomposed) and the CVaR-maximizing
    // endpoint in parallel, harvesting universally valid Benders CVaR cuts from best_tail.
    let (first_res, (best_tail_res, mut shared_cuts)) = rayon::join(
        || solve_cvar_prepared(p, &prep, 1.0, alpha, None, method, settings, None),
        || {
            let mut cuts = Vec::new();
            let res = solve_cvar_prepared(
                p,
                &prep,
                0.0,
                alpha,
                None,
                method,
                settings,
                (method == CvarMethod::Benders).then_some(&mut cuts),
            );
            (res, cuts)
        },
    );
    let first = first_res?.ok_or_else(no_point)?;
    let best_tail = best_tail_res?.ok_or_else(no_point)?;
    let delta = best_tail.cvar - first.cvar;
    let scale = 1e-9 * (1.0 + best_tail.cvar.abs().max(first.cvar.abs()));
    let mut points = vec![first];
    if delta > scale {
        while points.len() < max_points {
            let last = points[points.len() - 1].cvar;
            if last >= best_tail.cvar - scale {
                break;
            }
            let eps = (last + 1e-3 * delta).min(best_tail.cvar);
            match solve_cvar_prepared(
                p,
                &prep,
                1.0,
                alpha,
                Some(eps),
                method,
                settings,
                (method == CvarMethod::Benders).then_some(&mut shared_cuts),
            )? {
                Some(q) if q.cvar > last + scale => points.push(q),
                _ => break,
            }
        }
    }
    let tol = |a: f64| 1e-9 * (1.0 + a.abs());
    let keep: Vec<bool> = (0..points.len())
        .map(|i| {
            let (e, c) = (points[i].expected_value, points[i].cvar);
            !points.iter().enumerate().any(|(j, q)| {
                j != i
                    && q.expected_value >= e - tol(e)
                    && q.cvar >= c - tol(c)
                    && (q.expected_value > e + tol(e) || q.cvar > c + tol(c))
            })
        })
        .collect();
    let mut out: Vec<CvarSelection> = points
        .into_iter()
        .zip(keep)
        .filter(|(_, k)| *k)
        .map(|(q, _)| q)
        .collect();
    out.sort_by(|a, b| a.cvar.total_cmp(&b.cvar));
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::conflict::clique_cover;

    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }
        fn unif(&mut self) -> f64 {
            (self.next() >> 11) as f64 / (1u64 << 53) as f64
        }
    }

    fn brute(
        values: &[f64],
        levels: &[i32],
        edges: &[(usize, usize)],
        costs: &BTreeMap<i32, f64>,
    ) -> f64 {
        let n = values.len();
        let mut best = 0.0_f64;
        for mask in 0u32..(1 << n) {
            if edges
                .iter()
                .any(|&(a, b)| mask >> a & 1 == 1 && mask >> b & 1 == 1)
            {
                continue;
            }
            let mut v = 0.0;
            let mut open = BTreeSet::new();
            for i in 0..n {
                if mask >> i & 1 == 1 {
                    v += values[i];
                    open.insert(levels[i]);
                }
            }
            for l in open {
                v -= costs.get(&l).copied().unwrap_or(0.0);
            }
            best = best.max(v);
        }
        best
    }

    #[test]
    fn component_selection_matches_brute_force_with_and_without_level_costs() {
        let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
        let exact = MipSettings {
            rel_gap: 0.0,
            abs_gap: 1e-9,
            ..MipSettings::default()
        };
        for trial in 0..60 {
            let n = 6 + (rng.next() % 9) as usize;
            let ids: Vec<u32> = (0..n as u32).map(|i| 10 + 3 * i).collect();
            let values: Vec<f64> = (0..n).map(|_| rng.unif() * 10.0 - 1.0).collect();
            let levels: Vec<i32> = (0..n).map(|_| (rng.next() % 3) as i32).collect();
            let mut e = Vec::new();
            for a in 0..n {
                for b in a + 1..n {
                    if rng.unif() < 0.25 {
                        e.push((a, b));
                    }
                }
            }
            let edges: Vec<(u32, u32)> = e.iter().map(|&(a, b)| (ids[a], ids[b])).collect();
            let cliques = clique_cover(&ids, &edges, Vec::new());
            let mut costs = BTreeMap::new();
            if trial % 2 == 1 {
                costs.insert(0, rng.unif() * 8.0);
                costs.insert(2, rng.unif() * 8.0);
            }
            let prob = SelectionProblem {
                ids: &ids,
                values: &values,
                levels: &levels,
                edges: &edges,
                cliques: &cliques,
                level_opening_costs: &costs,
                designs: None,
            };
            let sel = solve_selection(&prob, &exact).unwrap();
            let expect = brute(&values, &levels, &e, &costs);
            let got = sel.report.incumbent.unwrap();
            assert!(
                (got - expect).abs() < 1e-9,
                "trial {trial}: {got} vs {expect}"
            );
            assert_eq!(sel.report.status, MipStatus::Optimal);
            // The selection itself is feasible and worth its reported objective.
            let pos: HashMap<u32, usize> = ids.iter().enumerate().map(|(i, &id)| (id, i)).collect();
            for &(a, b) in &edges {
                assert!(!(sel.selected_ids.contains(&a) && sel.selected_ids.contains(&b)));
            }
            let mut open = BTreeSet::new();
            let mut v = 0.0;
            for id in &sel.selected_ids {
                v += values[pos[id]];
                open.insert(levels[pos[id]]);
            }
            for l in open {
                v -= costs.get(&l).copied().unwrap_or(0.0);
            }
            assert!((v - got).abs() < 1e-9);
        }
    }

    fn exact() -> MipSettings {
        MipSettings {
            rel_gap: 0.0,
            abs_gap: 1e-10,
            ..MipSettings::default()
        }
    }

    fn brute_cvar(
        values: &[f64],
        s: usize,
        levels: &[i32],
        edges: &[(usize, usize)],
        costs: &BTreeMap<i32, f64>,
        alpha: f64,
    ) -> Vec<(u32, f64, f64)> {
        let n = levels.len();
        let mut out = Vec::new();
        for mask in 0u32..(1 << n) {
            if edges
                .iter()
                .any(|&(a, b)| mask >> a & 1 == 1 && mask >> b & 1 == 1)
            {
                continue;
            }
            let open: BTreeSet<i32> = (0..n)
                .filter(|&i| mask >> i & 1 == 1)
                .map(|i| levels[i])
                .collect();
            let cost: f64 = open
                .iter()
                .map(|l| costs.get(l).copied().unwrap_or(0.0))
                .sum();
            let vals: Vec<f64> = (0..s)
                .map(|k| {
                    (0..n)
                        .filter(|&i| mask >> i & 1 == 1)
                        .map(|i| values[i * s + k])
                        .sum::<f64>()
                        - cost
                })
                .collect();
            // Rockafellar-Uryasev function maximized over eta at the scenario values.
            let ru = vals
                .iter()
                .map(|&eta| {
                    eta - vals.iter().map(|&v| (eta - v).max(0.0)).sum::<f64>() / (alpha * s as f64)
                })
                .fold(f64::NEG_INFINITY, f64::max);
            out.push((mask, vals.iter().sum::<f64>() / s as f64, ru));
        }
        out
    }

    #[test]
    fn cvar_selection_and_frontier_match_enumeration() {
        let mut rng = Rng(0x2545_f491_4f6c_dd1d);
        let mut full_checks = 0;
        for trial in 0..30 {
            let n = 4 + (rng.next() % 5) as usize;
            let s = 1 + (rng.next() % 9) as usize;
            let ids: Vec<u32> = (0..n as u32).map(|i| 5 + 2 * i).collect();
            let levels: Vec<i32> = (0..n).map(|_| (rng.next() % 2) as i32).collect();
            let values: Vec<f64> = (0..n * s).map(|_| rng.unif() * 12.0 - 3.0).collect();
            let mut e = Vec::new();
            for a in 0..n {
                for b in a + 1..n {
                    if rng.unif() < 0.3 {
                        e.push((a, b));
                    }
                }
            }
            let edges: Vec<(u32, u32)> = e.iter().map(|&(a, b)| (ids[a], ids[b])).collect();
            let cliques = clique_cover(&ids, &edges, Vec::new());
            let mut costs = BTreeMap::new();
            if trial % 3 == 1 {
                costs.insert(1, rng.unif() * 4.0);
            }
            let alpha = [0.1, 0.25, 0.5, 1.0][trial % 4];
            let p = CvarProblem {
                ids: &ids,
                levels: &levels,
                values: &values,
                n_scenarios: s,
                edges: &edges,
                cliques: &cliques,
                level_opening_costs: &costs,
                designs: None,
            };
            let all = brute_cvar(&values, s, &levels, &e, &costs, alpha);
            for method in [CvarMethod::Coupled, CvarMethod::Benders] {
                for lambda in [0.0, 0.3, 1.0] {
                    let got = solve_cvar_selection(&p, lambda, alpha, None, method, &exact())
                        .unwrap()
                        .unwrap();
                    let best = all
                        .iter()
                        .map(|&(_, ev, cv)| lambda * ev + (1.0 - lambda) * cv)
                        .fold(f64::NEG_INFINITY, f64::max);
                    let mine = lambda * got.expected_value + (1.0 - lambda) * got.cvar;
                    assert!(
                        (mine - best).abs() < 1e-8,
                        "trial {trial} {method:?} lambda {lambda}: {mine} vs {best}"
                    );
                    let inc = got.selection.report.incumbent.unwrap();
                    assert!(
                        (inc - best).abs() < 1e-7,
                        "trial {trial}: incumbent {inc} vs {best}"
                    );
                    let cv = lower_tail_cvar(&got.scenario_values, alpha).unwrap();
                    assert!((cv - got.cvar).abs() < 1e-12);
                }
                // Frontier points are non-dominated, and every non-dominated value pair whose
                // CVaR is not within the epsilon step of another is found.
                let front =
                    cvar_frontier(&p, alpha, MAX_FRONTIER_POINTS, method, &exact()).unwrap();
                let dominated = |ev: f64, cv: f64| {
                    all.iter().any(|&(_, e2, c2)| {
                        e2 >= ev - 1e-9 && c2 >= cv - 1e-9 && (e2 > ev + 1e-9 || c2 > cv + 1e-9)
                    })
                };
                for q in &front {
                    assert!(!dominated(q.expected_value, q.cvar), "trial {trial}");
                }
                let mut nd: Vec<(f64, f64)> = all
                    .iter()
                    .filter(|&&(_, ev, cv)| !dominated(ev, cv))
                    .map(|&(_, ev, cv)| (ev, cv))
                    .collect();
                nd.sort_by(|a, b| a.1.total_cmp(&b.1));
                nd.dedup_by(|a, b| (a.0 - b.0).abs() < 1e-9 && (a.1 - b.1).abs() < 1e-9);
                let delta = nd.last().unwrap().1 - nd[0].1;
                let spaced = nd.windows(2).all(|w| w[1].1 - w[0].1 > 2e-3 * delta);
                if spaced && nd.len() <= MAX_FRONTIER_POINTS {
                    full_checks += 1;
                    assert_eq!(front.len(), nd.len(), "trial {trial}: {nd:?}");
                    for (q, &(ev, cv)) in front.iter().zip(&nd) {
                        assert!((q.expected_value - ev).abs() < 1e-8 && (q.cvar - cv).abs() < 1e-8);
                    }
                }
                if s == 1 {
                    // One scenario: CVaR is the value itself, so every lambda gives the
                    // deterministic optimum.
                    let det = solve_cvar_selection(&p, 0.0, alpha, None, method, &exact())
                        .unwrap()
                        .unwrap();
                    let ev = solve_cvar_selection(&p, 1.0, alpha, None, method, &exact())
                        .unwrap()
                        .unwrap();
                    assert!((det.expected_value - ev.expected_value).abs() < 1e-9);
                }
            }
        }
        // Both methods count, so 15 trials per method.
        assert!(
            full_checks >= 30,
            "only {full_checks} trials compared the whole frontier"
        );
    }

    /// Seeded instance of `n` candidates, `s` scenarios with a shared scenario factor, a
    /// conflict density, and a costed level.
    fn random_cvar_instance(
        rng: &mut Rng,
        n: usize,
        s: usize,
    ) -> (
        Vec<u32>,
        Vec<i32>,
        Vec<f64>,
        Vec<(u32, u32)>,
        BTreeMap<i32, f64>,
    ) {
        let ids: Vec<u32> = (0..n as u32).map(|i| 100 + i).collect();
        let levels: Vec<i32> = (0..n).map(|_| (rng.next() % 3) as i32).collect();
        let shared: Vec<f64> = (0..s).map(|_| rng.unif() * 2.0 - 1.0).collect();
        let mut values = Vec::with_capacity(n * s);
        for _ in 0..n {
            let (mean, beta) = (rng.unif() * 10.0 - 2.0, rng.unif() * 6.0);
            for &f in &shared {
                values.push(mean + beta * f + 2.0 * (rng.unif() - 0.5));
            }
        }
        let mut edges = Vec::new();
        for a in 0..n {
            for b in a + 1..n {
                if rng.unif() < 4.0 / n as f64 {
                    edges.push((ids[a], ids[b]));
                }
            }
        }
        let costs = BTreeMap::from([(1, 3.0 * rng.unif())]);
        (ids, levels, values, edges, costs)
    }

    #[test]
    fn benders_matches_the_coupled_mip_and_ignores_the_thread_count() {
        let mut rng = Rng(0x5851_f42d_4c95_7f2d);
        for (trial, &(n, s)) in [(8, 5), (12, 20), (20, 40), (30, 60), (40, 100)]
            .iter()
            .enumerate()
        {
            let (ids, levels, values, edges, costs) = random_cvar_instance(&mut rng, n, s);
            let cliques = clique_cover(&ids, &edges, Vec::new());
            let p = CvarProblem {
                ids: &ids,
                levels: &levels,
                values: &values,
                n_scenarios: s,
                edges: &edges,
                cliques: &cliques,
                level_opening_costs: &costs,
                designs: None,
            };
            for (lambda, alpha) in [(0.0, 0.1), (0.5, 0.05), (0.8, 0.3)] {
                let solve = |method, threads| {
                    let settings = MipSettings { threads, ..exact() };
                    solve_cvar_selection(&p, lambda, alpha, None, method, &settings)
                        .unwrap()
                        .unwrap()
                };
                let coupled = solve(CvarMethod::Coupled, 0);
                let benders = solve(CvarMethod::Benders, 1);
                let (rc, rb) = (coupled.selection.report, benders.selection.report);
                assert_eq!(rb.status, MipStatus::Optimal, "trial {trial}");
                let tol = 1e-7 * (1.0 + rc.bound.abs());
                assert!(
                    (rc.incumbent.unwrap() - rb.incumbent.unwrap()).abs() < tol
                        && (rc.bound - rb.bound).abs() < tol,
                    "trial {trial} lambda {lambda}: coupled {rc:?} benders {rb:?}"
                );
                let mine = lambda * benders.expected_value + (1.0 - lambda) * benders.cvar;
                assert!((mine - rb.incumbent.unwrap()).abs() < tol);
                // The search is sequential over master solves whose trees do not depend
                // on the thread count.
                let mut again = solve(CvarMethod::Benders, 4);
                again.selection.report.solve_time_s = rb.solve_time_s;
                again.selection.components[0].report.solve_time_s =
                    benders.selection.components[0].report.solve_time_s;
                assert_eq!(again, benders, "trial {trial}");
            }
            // The epsilon-constraint floor: the same frontier from both methods.
            let fc = cvar_frontier(&p, 0.1, 6, CvarMethod::Coupled, &exact()).unwrap();
            let fb = cvar_frontier(&p, 0.1, 6, CvarMethod::Benders, &exact()).unwrap();
            assert_eq!(fc.len(), fb.len(), "trial {trial}");
            for (a, b) in fc.iter().zip(&fb) {
                let tol = 1e-7 * (1.0 + a.expected_value.abs());
                assert!(
                    (a.expected_value - b.expected_value).abs() < tol
                        && (a.cvar - b.cvar).abs() < tol,
                    "trial {trial}: {} {} vs {} {}",
                    a.expected_value,
                    a.cvar,
                    b.expected_value,
                    b.cvar
                );
            }
        }
    }

    #[test]
    fn lower_tail_cvar_counts_the_boundary_scenario_fractionally() {
        let v = [5.0, 1.0, 3.0, 2.0, 4.0];
        assert!((lower_tail_cvar(&v, 0.2).unwrap() - 1.0).abs() < 1e-15);
        assert!((lower_tail_cvar(&v, 0.3).unwrap() - (1.0 + 0.5 * 2.0) / 1.5).abs() < 1e-15);
        assert!((lower_tail_cvar(&v, 1.0).unwrap() - 3.0).abs() < 1e-15);
        assert!(lower_tail_cvar(&v, 0.0).is_err());
    }

    /// A seeded instance with design alternatives: a hierarchy, conflict sets, and tags.
    struct DesignCase {
        ids: Vec<u32>,
        levels: Vec<i32>,
        /// Candidate-major, `s` scenarios.
        values: Vec<f64>,
        s: usize,
        e: Vec<(usize, usize)>,
        edges: Vec<(u32, u32)>,
        cliques: Vec<Vec<u32>>,
        costs: BTreeMap<i32, f64>,
        designs: DesignAlternatives,
    }

    fn design_case(rng: &mut Rng, n: usize, s: usize) -> DesignCase {
        let ids: Vec<u32> = (0..n as u32).map(|i| 10 + 3 * i).collect();
        let levels: Vec<i32> = (0..n).map(|_| (rng.next() % 3) as i32).collect();
        let values: Vec<f64> = (0..n * s).map(|_| rng.unif() * 12.0 - 2.0).collect();
        let mut e = Vec::new();
        for a in 0..n {
            for b in a + 1..n {
                if rng.unif() < 0.2 {
                    e.push((a, b));
                }
            }
        }
        let edges: Vec<(u32, u32)> = e.iter().map(|&(a, b)| (ids[a], ids[b])).collect();
        let cliques = clique_cover(&ids, &edges, Vec::new());
        let mut costs = BTreeMap::new();
        if rng.unif() < 0.5 {
            costs.insert(0, rng.unif() * 3.0);
        }
        let nd = 3 + (rng.next() % 3) as usize;
        let dids: Vec<u32> = (0..nd as u32).map(|i| 50 + 7 * i).collect();
        let mut designs = DesignAlternatives {
            costs: (0..nd).map(|_| 0.2 + 4.0 * rng.unif()).collect(),
            ..DesignAlternatives::default()
        };
        for i in 1..nd {
            if rng.unif() < 0.4 {
                designs
                    .parents
                    .push((dids[i], dids[rng.next() as usize % i]));
            }
        }
        for a in 0..nd {
            for b in a + 1..nd {
                if rng.unif() < 0.3 {
                    designs.conflicts.push(vec![dids[a], dids[b]]);
                }
            }
        }
        if rng.unif() < 0.3 {
            designs.conflicts.push(dids[..3].to_vec());
        }
        for &id in &ids {
            if rng.unif() < 0.8 {
                designs
                    .candidates
                    .push((id, dids[rng.next() as usize % nd]));
            }
        }
        designs.ids = dids;
        DesignCase {
            ids,
            levels,
            values,
            s,
            e,
            edges,
            cliques,
            costs,
            designs,
        }
    }

    /// Every feasible selection of a case: its mask, net scenario values, and open designs.
    fn brute_designs(c: &DesignCase) -> Vec<(u32, Vec<f64>, Vec<u32>)> {
        let (n, d) = (c.ids.len(), &c.designs);
        let dpos = |id: u32| d.ids.iter().position(|&x| x == id).unwrap();
        let parent = |i: usize| {
            let link = d.parents.iter().find(|&&(child, _)| child == d.ids[i]);
            link.map(|&(_, p)| dpos(p))
        };
        let mut out = Vec::new();
        for mask in 0u32..(1 << n) {
            let on = |i: usize| mask >> i & 1 == 1;
            if c.e.iter().any(|&(a, b)| on(a) && on(b)) {
                continue;
            }
            let mut open = vec![false; d.ids.len()];
            for i in (0..n).filter(|&i| on(i)) {
                let tag = d.candidates.iter().find(|&&(m, _)| m == c.ids[i]);
                let mut at = tag.map(|&(_, design)| dpos(design));
                while let Some(k) = at {
                    open[k] = true;
                    at = parent(k);
                }
            }
            let clash = |k: &Vec<u32>| k.iter().filter(|&&id| open[dpos(id)]).count() > 1;
            if d.conflicts.iter().any(clash) {
                continue;
            }
            let levels: BTreeSet<i32> = (0..n).filter(|&i| on(i)).map(|i| c.levels[i]).collect();
            let cost: f64 = levels.iter().filter_map(|l| c.costs.get(l)).sum::<f64>()
                + (0..open.len())
                    .filter(|&k| open[k])
                    .map(|k| d.costs[k])
                    .sum::<f64>();
            let vals: Vec<f64> = (0..c.s)
                .map(|k| {
                    (0..n)
                        .filter(|&i| on(i))
                        .map(|i| c.values[i * c.s + k])
                        .sum::<f64>()
                        - cost
                })
                .collect();
            let mut ids: Vec<u32> = (0..open.len())
                .filter(|&k| open[k])
                .map(|k| d.ids[k])
                .collect();
            ids.sort_unstable();
            out.push((mask, vals, ids));
        }
        out
    }

    fn mask_of(c: &DesignCase, selected: &[u32]) -> u32 {
        selected
            .iter()
            .map(|id| 1u32 << c.ids.iter().position(|x| x == id).unwrap())
            .sum()
    }

    #[test]
    fn design_alternatives_match_brute_force_in_selection_and_designs() {
        let mut rng = Rng(0x0a1b_2c3d_4e5f_6071);
        let mut split = 0;
        for trial in 0..80 {
            let n = 6 + (rng.next() % 8) as usize;
            let c = design_case(&mut rng, n, 1);
            let prob = SelectionProblem {
                ids: &c.ids,
                values: &c.values,
                levels: &c.levels,
                edges: &c.edges,
                cliques: &c.cliques,
                level_opening_costs: &c.costs,
                designs: Some(&c.designs),
            };
            let sel = solve_selection(&prob, &exact()).unwrap();
            let all = brute_designs(&c);
            let best = all.iter().max_by(|a, b| a.1[0].total_cmp(&b.1[0])).unwrap();
            let r = &sel.report;
            assert_eq!(r.status, MipStatus::Optimal, "trial {trial}");
            assert!(
                r.gap_abs < 1e-9 && (r.bound - best.1[0]).abs() < 1e-9,
                "trial {trial}"
            );
            assert!(
                (r.incumbent.unwrap() - best.1[0]).abs() < 1e-9,
                "trial {trial}: {:?} vs {}",
                r.incumbent,
                best.1[0]
            );
            // The selection is one of the enumerated feasible ones (no stope conflict, no two
            // conflicting designs), and it pays exactly the designs its stopes need.
            let mine = all
                .iter()
                .find(|x| x.0 == mask_of(&c, &sel.selected_ids))
                .unwrap_or_else(|| panic!("trial {trial}: infeasible selection"));
            assert_eq!(sel.selected_designs, mine.2, "trial {trial}");
            assert_eq!((mine.0, &mine.2), (best.0, &best.2), "trial {trial}");
            split += usize::from(sel.components.len() > 1);
            // The component bounds add up, so each component is itself closed.
            assert!(sel.components.iter().all(|k| k.report.gap_abs < 1e-9));
        }
        assert!(split >= 10, "only {split} trials split into components");
    }

    #[test]
    fn cvar_selection_with_design_alternatives_matches_enumeration() {
        let mut rng = Rng(0x7f4a_7c15_9e37_79b9);
        for trial in 0..24 {
            let n = 5 + (rng.next() % 6) as usize;
            let c = design_case(&mut rng, n, 10);
            let p = CvarProblem {
                ids: &c.ids,
                levels: &c.levels,
                values: &c.values,
                n_scenarios: c.s,
                edges: &c.edges,
                cliques: &c.cliques,
                level_opening_costs: &c.costs,
                designs: Some(&c.designs),
            };
            let all = brute_designs(&c);
            let alpha = [0.1, 0.25, 0.5][trial % 3];
            // Rockafellar-Uryasev function maximized over eta at the scenario values.
            let ru = |vals: &[f64]| {
                let at = |eta: f64| {
                    eta - vals.iter().map(|&v| (eta - v).max(0.0)).sum::<f64>()
                        / (alpha * c.s as f64)
                };
                vals.iter()
                    .map(|&eta| at(eta))
                    .fold(f64::NEG_INFINITY, f64::max)
            };
            for method in [CvarMethod::Coupled, CvarMethod::Benders] {
                for lambda in [0.0, 0.4, 1.0] {
                    let got = solve_cvar_selection(&p, lambda, alpha, None, method, &exact())
                        .unwrap()
                        .unwrap();
                    let score = |vals: &[f64]| {
                        lambda * vals.iter().sum::<f64>() / c.s as f64 + (1.0 - lambda) * ru(vals)
                    };
                    let best = all
                        .iter()
                        .map(|x| score(&x.1))
                        .fold(f64::NEG_INFINITY, f64::max);
                    let r = &got.selection.report;
                    let what = format!("trial {trial} {method:?} lambda {lambda}");
                    assert_eq!(r.status, MipStatus::Optimal, "{what}");
                    assert!(
                        (r.incumbent.unwrap() - best).abs() < 1e-8,
                        "{what}: {r:?} vs {best}"
                    );
                    assert!(r.gap_abs < 1e-8 && (r.bound - best).abs() < 1e-8, "{what}");
                    let mine = all
                        .iter()
                        .find(|x| x.0 == mask_of(&c, &got.selection.selected_ids))
                        .unwrap_or_else(|| panic!("{what}: infeasible selection"));
                    assert_eq!(got.selection.selected_designs, mine.2, "{what}");
                    assert!((score(&mine.1) - best).abs() < 1e-8, "{what}");
                    for (a, b) in got.scenario_values.iter().zip(&mine.1) {
                        assert!((a - b).abs() < 1e-9, "{what}");
                    }
                }
            }
        }
    }

    #[test]
    fn one_design_per_costed_level_repeats_level_opening_costs_bit_for_bit() {
        let mut rng = Rng(0x1234_5678_9abc_def1);
        let same_report = |a: &MipReport, b: &MipReport, what: &str| {
            assert_eq!(a.status, b.status, "{what}");
            assert_eq!(
                a.incumbent.map(f64::to_bits),
                b.incumbent.map(f64::to_bits),
                "{what}"
            );
            assert_eq!(a.bound.to_bits(), b.bound.to_bits(), "{what}");
            assert_eq!(a.gap_abs.to_bits(), b.gap_abs.to_bits(), "{what}");
            assert_eq!(
                (a.nodes_explored, a.nodes_failed, a.lp_iterations),
                (b.nodes_explored, b.nodes_failed, b.lp_iterations),
                "{what}"
            );
        };
        for trial in 0..40 {
            let n = 8 + (rng.next() % 16) as usize;
            let s = 1 + (rng.next() % 12) as usize;
            let (ids, levels, values, edges, _) = random_cvar_instance(&mut rng, n, s);
            let cliques = clique_cover(&ids, &edges, Vec::new());
            let costs: BTreeMap<i32, f64> = (0..3)
                .filter(|l| l % 2 == trial % 2 || trial % 3 == 0)
                .map(|l| (l, 6.0 * rng.unif()))
                .collect();
            // One design per costed level, in level order, with neither parents nor conflicts.
            let designs = DesignAlternatives {
                ids: costs.keys().map(|&l| 40 + l as u32).collect(),
                costs: costs.values().copied().collect(),
                candidates: (0..n)
                    .filter(|&m| costs.contains_key(&levels[m]))
                    .map(|m| (ids[m], 40 + levels[m] as u32))
                    .collect(),
                ..DesignAlternatives::default()
            };
            let none = BTreeMap::new();
            let as_levels = |d: &[u32]| d.iter().map(|&x| x as i32 - 40).collect::<Vec<i32>>();

            let mean: Vec<f64> = (0..n)
                .map(|m| values[m * s..(m + 1) * s].iter().sum::<f64>() / s as f64)
                .collect();
            let det = |costs, designs| {
                let p = SelectionProblem {
                    ids: &ids,
                    values: &mean,
                    levels: &levels,
                    edges: &edges,
                    cliques: &cliques,
                    level_opening_costs: costs,
                    designs,
                };
                solve_selection(&p, &exact()).unwrap()
            };
            let (a, b) = (det(&costs, None), det(&none, Some(&designs)));
            let what = format!("trial {trial}");
            assert_eq!(a.selected_ids, b.selected_ids, "{what}");
            assert_eq!(a.opened_levels, as_levels(&b.selected_designs), "{what}");
            assert!(a.selected_designs.is_empty() && b.opened_levels.is_empty());
            assert_eq!(a.lost, b.lost, "{what}");
            same_report(&a.report, &b.report, &what);
            assert_eq!(a.components.len(), b.components.len(), "{what}");
            for (x, y) in a.components.iter().zip(&b.components) {
                assert_eq!((&x.candidate_ids, &x.levels), (&y.candidate_ids, &y.levels));
                same_report(&x.report, &y.report, &what);
            }

            for method in [CvarMethod::Coupled, CvarMethod::Benders] {
                let risk = |costs, designs| {
                    let p = CvarProblem {
                        ids: &ids,
                        levels: &levels,
                        values: &values,
                        n_scenarios: s,
                        edges: &edges,
                        cliques: &cliques,
                        level_opening_costs: costs,
                        designs,
                    };
                    solve_cvar_selection(&p, 0.4, 0.2, None, method, &exact())
                        .unwrap()
                        .unwrap()
                };
                let (a, b) = (risk(&costs, None), risk(&none, Some(&designs)));
                let what = format!("trial {trial} {method:?}");
                assert_eq!(a.selection.selected_ids, b.selection.selected_ids, "{what}");
                assert_eq!(
                    a.selection.opened_levels,
                    as_levels(&b.selection.selected_designs),
                    "{what}"
                );
                same_report(&a.selection.report, &b.selection.report, &what);
                let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<u64>>();
                assert_eq!(bits(&a.scenario_values), bits(&b.scenario_values), "{what}");
                assert_eq!(
                    (a.expected_value.to_bits(), a.cvar.to_bits()),
                    (b.expected_value.to_bits(), b.cvar.to_bits()),
                    "{what}"
                );
            }
        }
    }

    #[test]
    fn design_alternatives_are_validated() {
        let base = DesignAlternatives {
            ids: vec![1, 2, 3],
            costs: vec![1.0, 2.0, 3.0],
            ..DesignAlternatives::default()
        };
        assert!(base.validate().is_ok());
        let bad = |edit: fn(&mut DesignAlternatives), needle: &str| {
            let mut d = base.clone();
            edit(&mut d);
            let msg = d.validate().unwrap_err().to_string();
            assert!(msg.contains(needle), "{msg}");
        };
        bad(|d| d.ids[2] = 1, "repeat");
        bad(|d| d.costs[0] = -1.0, "finite and >= 0");
        bad(|d| d.costs.pop().map_or((), |_| ()), "one entry per design");
        bad(|d| d.parents = vec![(1, 9)], "not a design id");
        bad(|d| d.parents = vec![(1, 2), (1, 3)], "two parents");
        bad(|d| d.parents = vec![(1, 2), (2, 3), (3, 1)], "cycle");
        bad(|d| d.conflicts = vec![vec![2, 2]], "two or more");
        bad(|d| d.candidates = vec![(7, 1), (7, 2)], "two designs");
    }
}
