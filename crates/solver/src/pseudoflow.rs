use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use mineplanning_core::{MineplanningError, NeumaierSum};
use serde::{Deserialize, Serialize};

use crate::graph::PrecedenceGraph;

const NONE: u32 = u32::MAX;
// A tree edge code is a precedence-arc index; BACK_BIT marks an arc that runs from the parent
// to the child, so pushing excess toward the root lowers its flow.
const BACK_BIT: u32 = 0x8000_0000;
const ARC_MASK: u32 = 0x7FFF_FFFF;

/// Active-root label selection rule for Hochbaum's pseudoflow algorithm.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SelectionRule {
    LowestLabel,
    HighestLabel,
    Race,
}

impl SelectionRule {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::LowestLabel => "lowest_label",
            Self::HighestLabel => "highest_label",
            Self::Race => "race",
        }
    }

    pub fn parse(rule: &str) -> Result<Self, MineplanningError> {
        match rule {
            "lowest_label" => Ok(Self::LowestLabel),
            "highest_label" => Ok(Self::HighestLabel),
            "race" => Ok(Self::Race),
            other => Err(MineplanningError::InvalidInput(format!(
                "rule {other:?} is not \"race\", \"highest_label\", or \"lowest_label\""
            ))),
        }
    }
}

/// Telemetry from a single pseudoflow maximum-closure solve.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SolveRecord {
    pub variant_used: SelectionRule,
    pub solve_time_s: f64,
    pub warm_started: bool,
    pub mergers: u64,
}

/// Normalized pseudoflow forest for cold-start and warm-started solves.
///
/// Invariants: only roots carry excess; `excess[v] = weights[v] + inflow(v) - outflow(v)` for
/// every node; labels never decrease from a root toward its leaves.
#[derive(Clone, Debug)]
pub struct PseudoflowWorkspace {
    pub n_nodes: usize,
    pub weights: Vec<f64>,
    pub excess: Vec<f64>,
    pub label: Vec<u32>,
    pub parent: Vec<u32>,
    pub parent_arc: Vec<u32>,
    pub first_child: Vec<u32>,
    pub next_sibling: Vec<u32>,
    pub prev_sibling: Vec<u32>,
    pub arc_flow: Vec<f64>,
    pub tie_threshold: f64,
    label_count: Vec<u32>,
    restarts: u64,
    in_edges: Arc<[(u32, u32)]>,
    cur_arc: Vec<u32>,
    in_flow_count: Vec<u32>,
    scan: Vec<u32>,
    bucket_head: Vec<u32>,
    bucket_tail: Vec<u32>,
    bucket_next: Vec<u32>,
    bucket_prev: Vec<u32>,
    in_bucket: Vec<bool>,
    lowest_active: usize,
    highest_active: usize,
    max_bucket_label: usize,
    path_buf: Vec<u32>,
    path_arcs: Vec<u32>,
}

pub fn scaled_tie_threshold(weights: &[f64]) -> f64 {
    let max_abs = weights.iter().fold(1.0_f64, |acc, &w| acc.max(w.abs()));
    1e-9 * max_abs
}

fn validate_weights(graph: &PrecedenceGraph, weights: &[f64]) -> Result<(), MineplanningError> {
    let n_nodes = graph.n_nodes() as usize;
    if weights.len() != n_nodes {
        return Err(MineplanningError::InvalidInput(format!(
            "weights length {} does not match graph node count {n_nodes}",
            weights.len()
        )));
    }
    for (i, &w) in weights.iter().enumerate() {
        if !w.is_finite() {
            return Err(MineplanningError::InvalidInput(format!(
                "weights[{i}] is not finite ({w})"
            )));
        }
    }
    // Every node of a minimal maximum closure is a positive node or above one, so coverage of the
    // positive nodes is coverage of the answer.
    graph.check_covers(|i| weights[i] > 0.0)
}

fn build_in_edges(graph: &PrecedenceGraph) -> Arc<[(u32, u32)]> {
    let n = graph.n_nodes() as usize;
    let out_offsets = graph.out_offsets();
    let out_targets = graph.out_targets();
    let mut in_at = graph.in_offsets()[..n].to_vec();
    let mut in_edges = vec![(0u32, 0u32); graph.n_arcs()];
    for u in 0..n {
        let u32_u = u as u32;
        for e in out_offsets[u] as usize..out_offsets[u + 1] as usize {
            let v = out_targets[e] as usize;
            let pos = in_at[v] as usize;
            in_edges[pos] = (u32_u, e as u32);
            in_at[v] = (pos + 1) as u32;
        }
    }
    Arc::from(in_edges)
}

#[inline]
fn neumaier_add(sum: &mut f64, comp: &mut f64, x: f64) {
    let t = *sum + x;
    if sum.abs() >= x.abs() {
        *comp += (*sum - t) + x;
    } else {
        *comp += (x - t) + *sum;
    }
    *sum = t;
}

impl PseudoflowWorkspace {
    /// Initialize a cold-start normalized forest for `graph` and `weights`.
    pub fn new(graph: &PrecedenceGraph, weights: &[f64]) -> Result<Self, MineplanningError> {
        Self::with_tie_threshold(graph, weights, scaled_tie_threshold(weights))
    }

    /// [`Self::new`] with the excess up to which a tree counts as weak. Labels and buckets
    /// depend on it, so it is set here or in [`Self::warm_update_with`], not between solves.
    pub fn with_tie_threshold(
        graph: &PrecedenceGraph,
        weights: &[f64],
        tie_threshold: f64,
    ) -> Result<Self, MineplanningError> {
        let n = graph.n_nodes() as usize;
        validate_weights(graph, weights)?;
        if graph.n_arcs() > ARC_MASK as usize {
            return Err(MineplanningError::InvalidInput(format!(
                "pseudoflow supports at most {ARC_MASK} arcs; the graph has {}",
                graph.n_arcs()
            )));
        }
        let mut ws = Self {
            n_nodes: n,
            weights: weights.to_vec(),
            excess: weights.to_vec(),
            label: vec![0u32; n],
            parent: vec![NONE; n],
            parent_arc: vec![NONE; n],
            first_child: vec![NONE; n],
            next_sibling: vec![NONE; n],
            prev_sibling: vec![NONE; n],
            arc_flow: vec![0.0; graph.n_arcs()],
            tie_threshold,
            label_count: vec![0u32; n + 1],
            restarts: 0,
            in_edges: build_in_edges(graph),
            cur_arc: vec![0u32; n],
            in_flow_count: vec![0u32; n],
            scan: vec![NONE; n],
            bucket_head: vec![NONE; n + 1],
            bucket_tail: vec![NONE; n + 1],
            bucket_next: vec![NONE; n],
            bucket_prev: vec![NONE; n],
            in_bucket: vec![false; n],
            lowest_active: n,
            highest_active: 0,
            max_bucket_label: 0,
            path_buf: Vec::new(),
            path_arcs: Vec::new(),
        };
        // Cold start: every node is its own root, so label and bucket setup need no tree walk.
        for u in 0..n {
            if ws.excess[u] > tie_threshold {
                ws.label[u] = 1;
                ws.label_count[1] += 1;
                ws.bucket_insert(u as u32);
            } else {
                ws.label_count[0] += 1;
            }
        }
        Ok(ws)
    }

    fn detach_from_parent(&mut self, u: u32) {
        let idx = u as usize;
        let p = self.parent[idx];
        debug_assert_ne!(p, NONE);
        let prev = self.prev_sibling[idx];
        let next = self.next_sibling[idx];
        if prev != NONE {
            self.next_sibling[prev as usize] = next;
        } else {
            self.first_child[p as usize] = next;
        }
        if next != NONE {
            self.prev_sibling[next as usize] = prev;
        }
        self.prev_sibling[idx] = NONE;
        self.next_sibling[idx] = NONE;
        self.parent[idx] = NONE;
        self.parent_arc[idx] = NONE;
    }

    fn attach_to_parent(&mut self, u: u32, p: u32, arc_code: u32) {
        let idx = u as usize;
        debug_assert_eq!(self.parent[idx], NONE);
        self.parent[idx] = p;
        self.parent_arc[idx] = arc_code;
        self.prev_sibling[idx] = NONE;
        let old_first = self.first_child[p as usize];
        self.next_sibling[idx] = old_first;
        if old_first != NONE {
            self.prev_sibling[old_first as usize] = u;
        }
        self.first_child[p as usize] = u;
    }

    fn set_label(&mut self, u: u32, l: u32) {
        let idx = u as usize;
        self.label_count[self.label[idx] as usize] -= 1;
        self.label[idx] = l;
        self.label_count[l as usize] += 1;
        self.cur_arc[idx] = 0;
    }

    /// Label 1 on strong trees and 0 on weak ones, the labels of a fresh start. They are valid
    /// for any flow: a residual arc never leaves a label by more than one.
    fn reset_labels(&mut self) {
        let n = self.n_nodes;
        // 0 unknown, 1 strong, 2 weak.
        let mut state = vec![0u8; n];
        self.path_buf.clear();
        self.label_count.fill(0);
        for i in 0..n {
            let mut u = i;
            while state[u] == 0 && self.parent[u] != NONE {
                self.path_buf.push(u as u32);
                u = self.parent[u] as usize;
            }
            if state[u] == 0 {
                state[u] = if self.excess[u] > self.tie_threshold {
                    1
                } else {
                    2
                };
            }
            let s = state[u];
            for v in self.path_buf.drain(..) {
                state[v as usize] = s;
            }
            let lbl = u32::from(s == 1);
            self.label[i] = lbl;
            self.label_count[lbl as usize] += 1;
        }
        self.cur_arc.fill(0);
    }

    /// Reverse BFS in the tree-contracted residual graph from deficit trees, setting exact
    /// shortest-path labels for all reachable trees and retiring unreachable strong trees to `n`.
    /// Every node in a tree receives the same label, preserving `label[child] >= label[parent]`
    /// and distance-label validity `label[x] <= label[y] + 1` on every residual arc.
    fn global_relabel(&mut self, graph: &PrecedenceGraph) {
        let n = self.n_nodes;
        if n == 0 {
            return;
        }
        let n32 = n as u32;
        let eps = self.tie_threshold;
        let mut root_of = vec![NONE; n];
        let mut queue = Vec::with_capacity(n);
        self.label.fill(n32);
        self.path_buf.clear();

        for r in 0..n {
            if self.parent[r] != NONE {
                continue;
            }
            let r32 = r as u32;
            let is_deficit = self.excess[r] < -eps;
            self.path_buf.push(r32);
            while let Some(u) = self.path_buf.pop() {
                let ui = u as usize;
                root_of[ui] = r32;
                if is_deficit {
                    self.label[ui] = 0;
                    queue.push(u);
                }
                let mut c = self.first_child[ui];
                while c != NONE {
                    self.path_buf.push(c);
                    c = self.next_sibling[c as usize];
                }
            }
        }

        let out_off = graph.out_offsets();
        let out_targets = graph.out_targets();
        let in_off = graph.in_offsets();
        let in_edges = &self.in_edges;
        let mut head = 0usize;
        while head < queue.len() {
            let y = queue[head] as usize;
            head += 1;
            let next_d = self.label[y] + 1;
            if next_d >= n32 {
                continue;
            }
            for &(x, _) in &in_edges[in_off[y] as usize..in_off[y + 1] as usize] {
                if self.label[x as usize] == n32 {
                    let rx = root_of[x as usize];
                    self.path_buf.push(rx);
                    while let Some(z) = self.path_buf.pop() {
                        self.label[z as usize] = next_d;
                        queue.push(z);
                        let mut c = self.first_child[z as usize];
                        while c != NONE {
                            self.path_buf.push(c);
                            c = self.next_sibling[c as usize];
                        }
                    }
                }
            }
            for e in out_off[y] as usize..out_off[y + 1] as usize {
                if self.arc_flow[e] > eps {
                    let x = out_targets[e];
                    if self.label[x as usize] == n32 {
                        let rx = root_of[x as usize];
                        self.path_buf.push(rx);
                        while let Some(z) = self.path_buf.pop() {
                            self.label[z as usize] = next_d;
                            queue.push(z);
                            let mut c = self.first_child[z as usize];
                            while c != NONE {
                                self.path_buf.push(c);
                                c = self.next_sibling[c as usize];
                            }
                        }
                    }
                }
            }
        }

        self.label_count.fill(0);
        for &l in &self.label {
            self.label_count[l as usize] += 1;
        }
        self.cur_arc.fill(0);
        self.rebuild_buckets();
    }

    /// Retire T(r) at label n: a gap below its label means no residual path leaves it toward a
    /// lower label.
    fn lift_tree(&mut self, r: u32) {
        let n = self.n_nodes as u32;
        self.path_buf.clear();
        self.path_buf.push(r);
        while let Some(u) = self.path_buf.pop() {
            self.set_label(u, n);
            let mut c = self.first_child[u as usize];
            while c != NONE {
                self.path_buf.push(c);
                c = self.next_sibling[c as usize];
            }
        }
    }

    fn is_strong_root(&self, r: usize) -> bool {
        self.parent[r] == NONE
            && self.excess[r] > self.tie_threshold
            && (self.label[r] as usize) < self.n_nodes
    }

    fn bucket_insert(&mut self, r: u32) {
        let idx = r as usize;
        if self.in_bucket[idx] || !self.is_strong_root(idx) {
            return;
        }
        let d = self.label[idx] as usize;
        self.in_bucket[idx] = true;
        self.bucket_next[idx] = NONE;
        let tail = self.bucket_tail[d];
        self.bucket_prev[idx] = tail;
        if tail != NONE {
            self.bucket_next[tail as usize] = r;
        } else {
            self.bucket_head[d] = r;
        }
        self.bucket_tail[d] = r;
        self.lowest_active = self.lowest_active.min(d);
        self.highest_active = self.highest_active.max(d);
        self.max_bucket_label = self.max_bucket_label.max(d);
    }

    fn bucket_remove(&mut self, r: u32) {
        let idx = r as usize;
        if !self.in_bucket[idx] {
            return;
        }
        let d = self.label[idx] as usize;
        let prev = self.bucket_prev[idx];
        let next = self.bucket_next[idx];
        if prev != NONE {
            self.bucket_next[prev as usize] = next;
        } else {
            self.bucket_head[d] = next;
        }
        if next != NONE {
            self.bucket_prev[next as usize] = prev;
        } else {
            self.bucket_tail[d] = prev;
        }
        self.bucket_prev[idx] = NONE;
        self.bucket_next[idx] = NONE;
        self.in_bucket[idx] = false;
    }

    fn rebuild_buckets(&mut self) {
        let limit = self.max_bucket_label.min(self.n_nodes);
        for d in 0..=limit {
            let mut u = self.bucket_head[d];
            if u == NONE {
                continue;
            }
            self.bucket_head[d] = NONE;
            self.bucket_tail[d] = NONE;
            while u != NONE {
                let ui = u as usize;
                let next = self.bucket_next[ui];
                self.bucket_next[ui] = NONE;
                self.bucket_prev[ui] = NONE;
                self.in_bucket[ui] = false;
                u = next;
            }
        }
        self.lowest_active = self.n_nodes;
        self.highest_active = 0;
        self.max_bucket_label = 0;
        for r in 0..self.n_nodes {
            self.bucket_insert(r as u32);
        }
    }

    fn next_active_root(&mut self, highest: bool) -> Option<(u32, u32)> {
        while self.lowest_active <= self.highest_active {
            let d = if highest {
                self.highest_active
            } else {
                self.lowest_active
            };
            let head = self.bucket_head[d];
            if head != NONE {
                return Some((head, d as u32));
            }
            if highest {
                if d == 0 {
                    break;
                }
                self.highest_active -= 1;
            } else {
                self.lowest_active += 1;
            }
        }
        self.lowest_active = self.n_nodes;
        self.highest_active = 0;
        None
    }

    /// Re-file root `r` after its excess changed.
    fn refresh_root(&mut self, r: u32) {
        self.bucket_remove(r);
        self.bucket_insert(r);
    }

    /// Carry excess (`PULL = false`) or deficit (`PULL = true`) `delta > 0` from `start` to
    /// its root, splitting the tree at every arc whose flow runs out; each split-off subtree
    /// keeps what it could not pass.
    fn adjust_to_root<const PULL: bool>(&mut self, start: u32, delta: f64) {
        let eps = self.tie_threshold;
        let mut curr = start;
        let mut rem = delta;
        while rem > 0.0 && self.parent[curr as usize] != NONE {
            let p = self.parent[curr as usize];
            let code = self.parent_arc[curr as usize];
            let e = (code & ARC_MASK) as usize;
            let old_f = self.arc_flow[e];
            let new_f = if (code & BACK_BIT != 0) == PULL {
                let nf = old_f + rem;
                self.arc_flow[e] = nf;
                nf
            } else {
                let cap = old_f;
                if rem < cap - eps {
                    let nf = cap - rem;
                    self.arc_flow[e] = nf;
                    nf
                } else {
                    let moved = rem.min(cap.max(0.0));
                    let nf = (cap - moved).max(0.0);
                    self.arc_flow[e] = nf;
                    self.detach_from_parent(curr);
                    if PULL {
                        self.excess[curr as usize] -= rem - moved;
                    } else {
                        self.excess[curr as usize] += rem - moved;
                    }
                    self.refresh_root(curr);
                    rem = moved;
                    nf
                }
            };
            let was_pos = old_f > eps;
            let now_pos = new_f > eps;
            if was_pos != now_pos {
                let head = if code & BACK_BIT == 0 { p } else { curr } as usize;
                if now_pos {
                    self.in_flow_count[head] += 1;
                } else {
                    self.in_flow_count[head] -= 1;
                }
            }
            curr = p;
        }
        if rem > 0.0 && self.parent[curr as usize] == NONE {
            if PULL {
                self.excess[curr as usize] -= rem;
            } else {
                self.excess[curr as usize] += rem;
            }
            self.refresh_root(curr);
        }
    }

    /// Merge strong root `r` into `v`'s tree through `u` in T(r) and arc `arc_code`.
    fn merger(&mut self, r: u32, u: u32, v: u32, arc_code: u32) {
        self.bucket_remove(r);
        let delta = self.excess[r as usize];
        self.excess[r as usize] = 0.0;

        self.path_buf.clear();
        self.path_arcs.clear();
        let mut curr = u;
        while curr != r {
            self.path_buf.push(curr);
            self.path_arcs.push(self.parent_arc[curr as usize]);
            curr = self.parent[curr as usize];
        }
        self.path_buf.push(r);

        for k in 0..self.path_buf.len() - 1 {
            let node = self.path_buf[k];
            self.detach_from_parent(node);
        }
        // Re-hang the path so that r ends deepest: each old parent becomes the child.
        for k in 0..self.path_arcs.len() {
            let new_parent = self.path_buf[k];
            let new_child = self.path_buf[k + 1];
            let flipped = self.path_arcs[k] ^ BACK_BIT;
            self.attach_to_parent(new_child, new_parent, flipped);
        }
        self.attach_to_parent(u, v, arc_code);
        self.adjust_to_root::<false>(r, delta);
    }

    /// A residual arc from `u` to a node labelled `target`, resuming from `cur_arc[u]`.
    fn find_admissible(
        &mut self,
        graph: &PrecedenceGraph,
        u: u32,
        target: u32,
    ) -> Option<(u32, u32)> {
        let u_idx = u as usize;
        let out_start = graph.out_offsets()[u_idx] as usize;
        let out_end = graph.out_offsets()[u_idx + 1] as usize;
        let out_deg = out_end - out_start;
        let mut cur = self.cur_arc[u_idx] as usize;
        if cur < out_deg {
            let out_targets = graph.out_targets();
            let mut e = out_start + cur;
            while e < out_end {
                let v = out_targets[e];
                if self.label[v as usize] == target {
                    self.cur_arc[u_idx] = (e - out_start) as u32;
                    return Some((v, e as u32));
                }
                e += 1;
            }
            cur = out_deg;
        }
        let in_start = graph.in_offsets()[u_idx] as usize;
        let in_end = graph.in_offsets()[u_idx + 1] as usize;
        let in_deg = in_end - in_start;
        if self.in_flow_count[u_idx] == 0 {
            self.cur_arc[u_idx] = (out_deg + in_deg) as u32;
            return None;
        }
        let in_idx = cur - out_deg;
        if in_idx < in_deg {
            let in_edges = &self.in_edges[in_start..in_end];
            let eps = self.tie_threshold;
            let mut k = in_idx;
            while k < in_deg {
                let (v, e) = in_edges[k];
                if self.label[v as usize] == target && self.arc_flow[e as usize] > eps {
                    self.cur_arc[u_idx] = (out_deg + k) as u32;
                    return Some((v, e | BACK_BIT));
                }
                k += 1;
            }
            self.cur_arc[u_idx] = (out_deg + in_deg) as u32;
        }
        None
    }

    /// Hochbaum's processing of strong root `r` at label `l`: scan the label-`l` nodes of
    /// T(r) depth first for a residual arc to a node labelled `l - 1` and merge on the first
    /// one. Without one, each scanned node moves to `l + 1` after its children, so labels never
    /// decrease toward the leaves and T(r) holds no node labelled below `l`.
    /// Returns `(merged, relabels)`.
    fn process_root(&mut self, graph: &PrecedenceGraph, r: u32, l: u32) -> (bool, usize) {
        let mut u = r;
        let mut relabels = 0usize;
        self.scan[u as usize] = self.first_child[u as usize];
        if l > 0
            && let Some((v, code)) = self.find_admissible(graph, u, l - 1)
        {
            self.merger(r, u, v, code);
            return (true, relabels);
        }
        loop {
            let c = self.scan[u as usize];
            if c != NONE {
                self.scan[u as usize] = self.next_sibling[c as usize];
                if self.label[c as usize] == l {
                    u = c;
                    self.scan[u as usize] = self.first_child[u as usize];
                    if l > 0
                        && let Some((v, code)) = self.find_admissible(graph, u, l - 1)
                    {
                        self.merger(r, u, v, code);
                        return (true, relabels);
                    }
                }
                continue;
            }
            self.set_label(u, l + 1);
            relabels += 1;
            if u == r {
                return (false, relabels);
            }
            u = self.parent[u as usize];
        }
    }

    #[cfg(test)]
    fn check_invariants(&self, graph: &PrecedenceGraph, what: &str) {
        let n = self.n_nodes;
        let mut bal: Vec<f64> = self.weights.clone();
        let mut expected_in_flow = vec![0u32; n];
        for u in 0..n {
            for e in graph.out_offsets()[u] as usize..graph.out_offsets()[u + 1] as usize {
                let v = graph.out_targets()[e] as usize;
                let f = self.arc_flow[e];
                assert!(f >= -1e-9, "{what}: negative flow {f} on arc {u}->{v}");
                bal[u] -= f;
                bal[v] += f;
                if f > self.tie_threshold {
                    expected_in_flow[v] += 1;
                }
            }
        }
        for u in 0..n {
            assert_eq!(
                self.in_flow_count[u], expected_in_flow[u],
                "{what}: in_flow_count mismatch at {u}"
            );
            let want = if self.parent[u] == NONE {
                self.excess[u]
            } else {
                0.0
            };
            assert!(
                (bal[u] - want).abs() <= 1e-6 * (1.0 + want.abs()),
                "{what}: node {u} balance {} but excess {} (root {})",
                bal[u],
                self.excess[u],
                self.parent[u] == NONE
            );
            if self.parent[u] != NONE {
                let p = self.parent[u] as usize;
                let code = self.parent_arc[u];
                let e = (code & ARC_MASK) as usize;
                let from = graph.out_offsets().partition_point(|&o| o as usize <= e) - 1;
                let to = graph.out_targets()[e] as usize;
                if code & BACK_BIT == 0 {
                    assert!(
                        from == u && to == p,
                        "{what}: tree arc code mismatch at {u}"
                    );
                } else {
                    assert!(
                        from == p && to == u,
                        "{what}: back tree arc mismatch at {u}"
                    );
                }
                assert!(
                    self.label[u] >= self.label[p],
                    "{what}: labels decrease {p}->{u}"
                );
            }
        }
    }

    /// True when no deficit tree lies in `mask`, the residual reach of the strong trees. Then
    /// `mask` is closed in the residual graph and holds all the excess: a maximum closure.
    fn certified(&self, mask: &[bool]) -> bool {
        (0..self.n_nodes)
            .all(|u| !mask[u] || self.parent[u] != NONE || self.excess[u] >= -self.tie_threshold)
    }

    /// Run the pseudoflow loop to an optimality-certified finish, returning the solve record
    /// and the certified minimal closure mask, or `Ok(None)` once `stop` is set.
    fn solve_with_rule_inner(
        &mut self,
        graph: &PrecedenceGraph,
        rule: SelectionRule,
        warm_started: bool,
        stop: Option<&AtomicBool>,
    ) -> Result<Option<(SolveRecord, Vec<bool>)>, MineplanningError> {
        let t0 = Instant::now();
        let highest = rule == SelectionRule::HighestLabel;
        let mut mergers: u64 = 0;
        let mut restarts = 0usize;
        let mut relabels_since_global = 0usize;
        let global_threshold = (2 * self.n_nodes).max(1);
        let mask = loop {
            while let Some((r, l)) = self.next_active_root(highest) {
                self.bucket_remove(r);
                if l > 0 && self.label_count[l as usize - 1] == 0 {
                    self.lift_tree(r);
                    continue;
                }
                let (merged, relabels) = self.process_root(graph, r, l);
                relabels_since_global += relabels;
                #[cfg(test)]
                self.check_invariants(graph, "process_root");
                if merged {
                    mergers += 1;
                    if mergers & 255 == 0 && stop.is_some_and(|f| f.load(Ordering::Relaxed)) {
                        return Ok(None);
                    }
                } else {
                    self.bucket_insert(r);
                    if relabels_since_global >= global_threshold {
                        self.global_relabel(graph);
                        relabels_since_global = 0;
                        #[cfg(test)]
                        self.check_invariants(graph, "global_relabel");
                    }
                }
            }
            let mask = self.closure_mask(graph);
            if self.certified(&mask) {
                break mask;
            }
            // A tree retired at label n still has a residual arc to a weak tree. Fresh labels
            // keep the flow; the first pass after them merges along that arc, so every restart
            // adds at least one merger.
            restarts += 1;
            if restarts > self.n_nodes.max(64) {
                return Err(MineplanningError::SolverError {
                    solver: "pseudoflow",
                    message: format!("no optimality certificate after {restarts} label restarts"),
                });
            }
            self.restarts += 1;
            self.reset_labels();
            self.rebuild_buckets();
            relabels_since_global = 0;
        };
        Ok(Some((
            SolveRecord {
                variant_used: if highest {
                    SelectionRule::HighestLabel
                } else {
                    SelectionRule::LowestLabel
                },
                solve_time_s: t0.elapsed().as_secs_f64(),
                warm_started,
                mergers,
            },
            mask,
        )))
    }

    /// Run the pseudoflow loop to an optimality-certified finish, or `Ok(None)` once `stop` is set.
    pub fn solve_with_rule(
        &mut self,
        graph: &PrecedenceGraph,
        rule: SelectionRule,
        warm_started: bool,
        stop: Option<&AtomicBool>,
    ) -> Result<Option<SolveRecord>, MineplanningError> {
        Ok(self
            .solve_with_rule_inner(graph, rule, warm_started, stop)?
            .map(|(rec, _)| rec))
    }

    /// Move the forest to `new_weights`, keeping every flow and invariant.
    ///
    /// Each weight change enters at its node and travels to the node's root via
    /// [`Self::adjust_to_root`]: pushing a gain or pulling a loss. When no weight falls (a
    /// rising revenue factor) the labels stay valid and are kept; otherwise they restart at 1.
    pub fn warm_update(
        &mut self,
        graph: &PrecedenceGraph,
        new_weights: &[f64],
    ) -> Result<(), MineplanningError> {
        self.warm_update_with(graph, new_weights, scaled_tie_threshold(new_weights))
    }

    /// [`Self::warm_update`] with an explicit tie threshold.
    pub fn warm_update_with(
        &mut self,
        graph: &PrecedenceGraph,
        new_weights: &[f64],
        tie_threshold: f64,
    ) -> Result<(), MineplanningError> {
        validate_weights(graph, new_weights)?;
        let monotone_increasing = new_weights
            .iter()
            .zip(&self.weights)
            .all(|(&w_new, &w_old)| w_new >= w_old);
        if tie_threshold != self.tie_threshold {
            self.tie_threshold = tie_threshold;
            self.in_flow_count.fill(0);
            let out_targets = graph.out_targets();
            for (e, &f) in self.arc_flow.iter().enumerate() {
                if f > tie_threshold {
                    self.in_flow_count[out_targets[e] as usize] += 1;
                }
            }
        }
        for (i, &w_new) in new_weights.iter().enumerate() {
            let delta = w_new - self.weights[i];
            self.weights[i] = w_new;
            if delta > 0.0 {
                self.adjust_to_root::<false>(i as u32, delta);
            } else if delta < 0.0 {
                self.adjust_to_root::<true>(i as u32, -delta);
            }
        }
        if !monotone_increasing {
            self.reset_labels();
        } else {
            // Flow pushes during warm update may make previously empty incoming arcs residual.
            self.cur_arc.fill(0);
        }
        self.rebuild_buckets();
        Ok(())
    }

    /// The minimal maximum closure: every node a residual path reaches from a root with excess
    /// above the tie threshold. Every optimal closure is residual-closed and holds those roots, so
    /// it contains this set; the nodes of a strong tree that no residual arc reaches stay out.
    pub fn closure_mask(&self, graph: &PrecedenceGraph) -> Vec<bool> {
        let (out_off, out_targets) = (graph.out_offsets(), graph.out_targets());
        let in_off = graph.in_offsets();
        let in_edges = &self.in_edges;
        let eps = self.tie_threshold;
        let mut mask = vec![false; self.n_nodes];
        let mut stack: Vec<usize> = (0..self.n_nodes)
            .filter(|&u| self.parent[u] == NONE && self.excess[u] > eps)
            .collect();
        for &u in &stack {
            mask[u] = true;
        }
        while let Some(u) = stack.pop() {
            for &v in &out_targets[out_off[u] as usize..out_off[u + 1] as usize] {
                if !mask[v as usize] {
                    mask[v as usize] = true;
                    stack.push(v as usize);
                }
            }
            if self.in_flow_count[u] == 0 {
                continue;
            }
            for &(v, e) in &in_edges[in_off[u] as usize..in_off[u + 1] as usize] {
                let vi = v as usize;
                if !mask[vi] && self.arc_flow[e as usize] > eps {
                    mask[vi] = true;
                    stack.push(vi);
                }
            }
        }
        mask
    }

    /// Upper bound on the weight of every closure, read from the flow alone. No precedence arc
    /// leaves a closure `C`, so `w(C) = sum_{v in C} e(v) - flow into C` with
    /// `e(v) = w(v) + inflow(v) - outflow(v)`, and for any flow `>= 0` that is at most
    /// `sum_v max(0, e(v))`. It needs no forest invariant, so it stays valid for a flow that
    /// drifted over many warm starts, and it is tight at a maximum closure.
    pub fn flow_bound(&self, graph: &PrecedenceGraph) -> f64 {
        let n = self.n_nodes;
        let (out_off, out_targets) = (graph.out_offsets(), graph.out_targets());
        let mut sum = self.weights.clone();
        let mut comp = vec![0.0_f64; n];
        for u in 0..n {
            for e in out_off[u] as usize..out_off[u + 1] as usize {
                let f = self.arc_flow[e];
                if f != 0.0 {
                    neumaier_add(&mut sum[u], &mut comp[u], -f);
                    let v = out_targets[e] as usize;
                    neumaier_add(&mut sum[v], &mut comp[v], f);
                }
            }
        }
        NeumaierSum::sum((0..n).map(|u| (sum[u] + comp[u]).max(0.0)))
    }

    /// Total weight of the nodes in `mask`.
    pub fn closure_weight(&self, mask: &[bool]) -> f64 {
        NeumaierSum::sum(
            mask.iter()
                .zip(&self.weights)
                .filter_map(|(&in_closure, &w)| in_closure.then_some(w)),
        )
    }
}

/// Solve the maximum-weight closure problem on `graph` with node `weights`.
pub fn solve_max_closure(
    graph: &PrecedenceGraph,
    weights: &[f64],
    rule: SelectionRule,
) -> Result<(Vec<bool>, f64, SolveRecord), MineplanningError> {
    let mut ws = PseudoflowWorkspace::new(graph, weights)?;
    let (record, mask) = run_workspace_with_mask(graph, &mut ws, rule, false)?;
    let total = ws.closure_weight(&mask);
    Ok((mask, total, record))
}

/// Alias matching the Python entry point name `pseudoflow_max_closure`.
pub fn pseudoflow_max_closure(
    graph: &PrecedenceGraph,
    weights: &[f64],
    rule: SelectionRule,
) -> Result<(Vec<bool>, f64, SolveRecord), MineplanningError> {
    solve_max_closure(graph, weights, rule)
}

fn run_workspace_with_mask(
    graph: &PrecedenceGraph,
    ws: &mut PseudoflowWorkspace,
    rule: SelectionRule,
    warm_started: bool,
) -> Result<(SolveRecord, Vec<bool>), MineplanningError> {
    let single = |ws: &mut PseudoflowWorkspace, rule| {
        ws.solve_with_rule_inner(graph, rule, warm_started, None)
            .map(|res| res.expect("a solve without a stop flag runs to the end"))
    };
    match rule {
        SelectionRule::LowestLabel | SelectionRule::HighestLabel => single(ws, rule),
        SelectionRule::Race if ws.n_nodes <= 64 => single(ws, SelectionRule::LowestLabel),
        SelectionRule::Race => {
            let stop = AtomicBool::new(false);
            let mut ws_high = ws.clone();
            let run = |w: &mut PseudoflowWorkspace, r| {
                let rec = w.solve_with_rule_inner(graph, r, warm_started, Some(&stop));
                if !matches!(rec, Ok(None)) {
                    stop.store(true, Ordering::Relaxed);
                }
                rec
            };
            let (res_low, res_high) = std::thread::scope(|s| {
                let h_low = s.spawn(|| run(ws, SelectionRule::LowestLabel));
                let h_high = s.spawn(|| run(&mut ws_high, SelectionRule::HighestLabel));
                (
                    h_low.join().expect("lowest_label thread panicked"),
                    h_high.join().expect("highest_label thread panicked"),
                )
            });
            match (res_low?, res_high?) {
                (Some(low), _) => Ok(low),
                (None, Some(high)) => {
                    *ws = ws_high;
                    Ok(high)
                }
                (None, None) => unreachable!("the stop flag is set only by a finished thread"),
            }
        }
    }
}

/// Run `ws` to completion with `rule`. `Race` runs both label rules on two threads and keeps
/// the first to finish; both reach the same certified minimal closure.
pub fn run_workspace(
    graph: &PrecedenceGraph,
    ws: &mut PseudoflowWorkspace,
    rule: SelectionRule,
    warm_started: bool,
) -> Result<SolveRecord, MineplanningError> {
    run_workspace_with_mask(graph, ws, rule, warm_started).map(|(rec, _)| rec)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Independent Dinic max-flow oracle on Picard's s-t network with minimal source-side cut.
    fn dinic_minimal_closure(graph: &PrecedenceGraph, weights: &[f64]) -> Vec<bool> {
        let n = graph.n_nodes() as usize;
        let eps = scaled_tie_threshold(weights);
        let s = n;
        let t = n + 1;
        let total_v = n + 2;

        #[derive(Clone)]
        struct Edge {
            to: usize,
            rev: usize,
            cap: f64,
        }

        let mut adj: Vec<Vec<Edge>> = vec![Vec::new(); total_v];
        let mut add_edge = |u: usize, v: usize, cap: f64| {
            let rev_u = adj[v].len();
            let rev_v = adj[u].len();
            adj[u].push(Edge {
                to: v,
                rev: rev_u,
                cap,
            });
            adj[v].push(Edge {
                to: u,
                rev: rev_v,
                cap: 0.0,
            });
        };

        let inf = weights.iter().map(|w| w.abs()).sum::<f64>() + 1.0;
        for (i, &w) in weights.iter().enumerate() {
            if w > eps {
                add_edge(s, i, w);
            } else if w < -eps {
                add_edge(i, t, -w);
            }
        }
        for u in 0..n {
            for &v in graph.predecessors(u as u32) {
                add_edge(u, v as usize, inf);
            }
        }

        loop {
            let mut level = vec![-1i32; total_v];
            let mut queue = std::collections::VecDeque::new();
            level[s] = 0;
            queue.push_back(s);
            while let Some(u) = queue.pop_front() {
                for e in &adj[u] {
                    if e.cap > eps && level[e.to] < 0 {
                        level[e.to] = level[u] + 1;
                        queue.push_back(e.to);
                    }
                }
            }
            if level[t] < 0 {
                break;
            }
            let mut it = vec![0usize; total_v];
            loop {
                // Iterative DFS path augmentation.
                let mut path: Vec<(usize, usize)> = Vec::new();
                let mut u = s;
                while u != t {
                    let mut advanced = false;
                    while it[u] < adj[u].len() {
                        let idx = it[u];
                        let to = adj[u][idx].to;
                        let cap = adj[u][idx].cap;
                        if cap > eps && level[to] == level[u] + 1 {
                            path.push((u, idx));
                            u = to;
                            advanced = true;
                            break;
                        }
                        it[u] += 1;
                    }
                    if !advanced {
                        level[u] = -1;
                        if let Some((prev_u, _)) = path.pop() {
                            it[prev_u] += 1;
                            u = prev_u;
                        } else {
                            break;
                        }
                    }
                }
                if u != t {
                    break;
                }
                let pushed = path
                    .iter()
                    .map(|&(node, idx)| adj[node][idx].cap)
                    .fold(f64::INFINITY, f64::min);
                for &(node, idx) in &path {
                    let rev = adj[node][idx].rev;
                    let to = adj[node][idx].to;
                    adj[node][idx].cap -= pushed;
                    adj[to][rev].cap += pushed;
                }
            }
        }

        // Minimal source-side cut: nodes reachable from s via residual arcs with cap > eps.
        let mut vis = vec![false; total_v];
        let mut stack = vec![s];
        vis[s] = true;
        while let Some(u) = stack.pop() {
            for e in &adj[u] {
                if e.cap > eps && !vis[e.to] {
                    vis[e.to] = true;
                    stack.push(e.to);
                }
            }
        }
        vis[..n].to_vec()
    }

    #[test]
    fn pseudoflow_matches_dinic_and_warm_start_on_random_dags() {
        use mineplanning_core::rng::Xoshiro256PlusPlus;

        for trial in 0..40u64 {
            let mut rng = Xoshiro256PlusPlus::stream(202603, trial);
            let n = 35usize;
            let mut arcs = Vec::new();
            for u in 0..n {
                for v in (u + 1)..n {
                    if (rng.next_u64() % 100) < 18 {
                        arcs.push((u as u32, v as u32));
                    }
                }
            }
            let graph = PrecedenceGraph::from_arcs(n as u32, arcs).unwrap();
            let weights: Vec<f64> = (0..n)
                .map(|_| {
                    let r = (rng.next_u64() as i64 % 2001) - 1000;
                    r as f64 * 0.25
                })
                .collect();

            let expected = dinic_minimal_closure(&graph, &weights);
            let (m_low, _, _) =
                solve_max_closure(&graph, &weights, SelectionRule::LowestLabel).unwrap();
            let (m_high, _, _) =
                solve_max_closure(&graph, &weights, SelectionRule::HighestLabel).unwrap();
            let (m_race, _, _) = solve_max_closure(&graph, &weights, SelectionRule::Race).unwrap();

            assert!(graph.is_closed(&m_low));
            assert_eq!(m_low, expected, "trial {trial} lowest_label");
            assert_eq!(m_high, expected, "trial {trial} highest_label");
            assert_eq!(m_race, expected, "trial {trial} race");

            // Test warm_update (Path A increasing and Path B decreasing).
            let mut ws = PseudoflowWorkspace::new(&graph, &weights).unwrap();
            run_workspace(&graph, &mut ws, SelectionRule::LowestLabel, false).unwrap();
            assert_eq!(ws.closure_mask(&graph), expected);

            let up_weights: Vec<f64> = weights
                .iter()
                .map(|&w| if w > 0.0 { w * 1.4 } else { w })
                .collect();
            ws.warm_update(&graph, &up_weights).unwrap();
            run_workspace(&graph, &mut ws, SelectionRule::HighestLabel, true).unwrap();
            assert_eq!(
                ws.closure_mask(&graph),
                dinic_minimal_closure(&graph, &up_weights),
                "trial {trial} warm Path A"
            );

            let down_weights: Vec<f64> = weights
                .iter()
                .map(|&w| if w > 0.0 { w * 0.6 } else { w - 10.0 })
                .collect();
            ws.warm_update(&graph, &down_weights).unwrap();
            run_workspace(&graph, &mut ws, SelectionRule::LowestLabel, true).unwrap();
            assert_eq!(
                ws.closure_mask(&graph),
                dinic_minimal_closure(&graph, &down_weights),
                "trial {trial} warm Path B"
            );
        }
    }

    /// Lagrangian-like repricing: every weight moves at each step, both ways, under a tie
    /// threshold far below the default. The flow bound holds before and after each solve.
    #[test]
    fn warm_repricing_matches_dinic_and_the_flow_bound_is_tight() {
        use mineplanning_core::rng::Xoshiro256PlusPlus;

        for trial in 0..20u64 {
            let mut rng = Xoshiro256PlusPlus::stream(415, trial);
            let n = 40usize;
            let mut arcs = Vec::new();
            for u in 0..n {
                for v in (u + 1)..n {
                    if rng.next_u64() % 100 < 12 {
                        arcs.push((u as u32, v as u32));
                    }
                }
            }
            let graph = PrecedenceGraph::from_arcs(n as u32, arcs).unwrap();
            let mut draw = || (rng.next_u64() >> 11) as f64 / (1u64 << 53) as f64 * 2e4 - 1e4;
            let mut forest: Option<PseudoflowWorkspace> = None;
            for step in 0..20 {
                let w: Vec<f64> = (0..n).map(|_| draw()).collect();
                let tie = 1e-3 * scaled_tie_threshold(&w);
                let ws = match forest.take() {
                    Some(mut ws) => {
                        ws.warm_update_with(&graph, &w, tie).unwrap();
                        ws
                    }
                    None => PseudoflowWorkspace::with_tie_threshold(&graph, &w, tie).unwrap(),
                };
                let ws = forest.insert(ws);
                assert_eq!(ws.tie_threshold, tie);
                let unsolved = ws.flow_bound(&graph);
                run_workspace(&graph, ws, SelectionRule::LowestLabel, step > 0).unwrap();
                let mask = ws.closure_mask(&graph);
                assert_eq!(
                    mask,
                    dinic_minimal_closure(&graph, &w),
                    "trial {trial} step {step}"
                );
                let (weight, bound) = (ws.closure_weight(&mask), ws.flow_bound(&graph));
                let slack = n as f64 * tie + 1e-13 * w.iter().map(|x| x.abs()).sum::<f64>();
                assert!(
                    (bound - weight).abs() <= slack && unsolved >= weight - slack,
                    "trial {trial} step {step}: weight {weight}, bound {bound}, before the solve {unsolved}"
                );
            }
        }
    }

    /// Pit-like layered DAGs: each block needs the 3 to 9 blocks above it, as slope cones do.
    #[test]
    fn pseudoflow_matches_dinic_on_layered_dags_and_weight_sequences() {
        use mineplanning_core::rng::Xoshiro256PlusPlus;

        for trial in 0..60u64 {
            let mut rng = Xoshiro256PlusPlus::stream(77, trial);
            let (nx, nz) = (3 + (trial % 5) as usize, 3 + (trial % 4) as usize);
            let ny = 2 + (trial % 3) as usize;
            let n = nx * ny * nz;
            let id = |x: usize, y: usize, z: usize| (z * ny + y) * nx + x;
            let mut arcs = Vec::new();
            for z in 0..nz - 1 {
                for y in 0..ny {
                    for x in 0..nx {
                        for dy in -1i64..=1 {
                            for dx in -1i64..=1 {
                                let (xx, yy) = (x as i64 + dx, y as i64 + dy);
                                if xx >= 0 && yy >= 0 && (xx as usize) < nx && (yy as usize) < ny {
                                    arcs.push((
                                        id(x, y, z) as u32,
                                        id(xx as usize, yy as usize, z + 1) as u32,
                                    ));
                                }
                            }
                        }
                    }
                }
            }
            let graph = PrecedenceGraph::from_arcs(n as u32, arcs).unwrap();
            let revenue: Vec<f64> = (0..n).map(|_| (rng.next_u64() % 40) as f64 * 0.5).collect();
            let cost: Vec<f64> = (0..n).map(|_| 4.0 + (rng.next_u64() % 8) as f64).collect();
            let weights_at = |rf: f64| -> Vec<f64> {
                revenue
                    .iter()
                    .zip(&cost)
                    .map(|(r, c)| (rf * r - c).max(-c))
                    .collect()
            };
            let factors: Vec<f64> = (0..9).map(|k| 0.3 + 0.15 * k as f64).collect();
            for seq in [
                factors.clone(),
                factors.iter().rev().copied().collect::<Vec<_>>(),
            ] {
                for rule in [SelectionRule::LowestLabel, SelectionRule::HighestLabel] {
                    let mut ws = PseudoflowWorkspace::new(&graph, &weights_at(seq[0])).unwrap();
                    run_workspace(&graph, &mut ws, rule, false).unwrap();
                    for (k, &rf) in seq.iter().enumerate() {
                        let w = weights_at(rf);
                        if k > 0 {
                            ws.warm_update(&graph, &w).unwrap();
                            run_workspace(&graph, &mut ws, rule, true).unwrap();
                        }
                        let expected = dinic_minimal_closure(&graph, &w);
                        assert_eq!(
                            ws.restarts, 0,
                            "trial {trial} rf {rf} {rule:?} needed a label restart"
                        );
                        assert_eq!(
                            ws.closure_mask(&graph),
                            expected,
                            "trial {trial} rf {rf} {rule:?}"
                        );
                        let (cold, _, _) = solve_max_closure(&graph, &w, rule).unwrap();
                        assert_eq!(cold, expected, "trial {trial} rf {rf} cold {rule:?}");
                    }
                }
            }
        }
    }
}
