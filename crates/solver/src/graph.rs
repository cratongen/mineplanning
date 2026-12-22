use std::sync::atomic::{AtomicU32, Ordering};

use rayon::prelude::*;
use serde::{Deserialize, Deserializer, Serialize, Serializer};

use mineplanning_core::{MineplanningError, from_json_str, to_json_string};

const PAR_NODES_THRESHOLD: usize = 4096;
const PAR_ARCS_SORT_THRESHOLD: usize = 16384;
const PAR_ARCS_TRANSPOSE_THRESHOLD: usize = 32768;

/// Directed precedence. An arc `(from, to)` means `from` cannot be mined until
/// `to` is mined. Slope cones point `to` at the block above.
///
/// Outgoing CSR lists predecessors (blocks above). Incoming CSR lists the
/// blocks that depend on a node (blocks below).
#[derive(Clone, Debug)]
pub struct PrecedenceGraph {
    n_nodes: u32,
    out_offsets: Vec<u32>,
    out_targets: Vec<u32>,
    in_offsets: Vec<u32>,
    in_sources: Vec<u32>,
    /// Nodes whose predecessors are in the graph. `None` means every node.
    covered: Option<Vec<bool>>,
}

#[derive(Serialize, Deserialize)]
struct GraphDto {
    n_nodes: u32,
    arcs: Vec<[u32; 2]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    covered: Option<Vec<bool>>,
}

/// The CSR offsets are `u32`, so a larger arc count would wrap them.
fn check_arc_count(arcs: usize) -> Result<(), MineplanningError> {
    if u32::try_from(arcs).is_err() {
        return Err(MineplanningError::InvalidInput(format!(
            "a precedence graph holds at most {} arcs; got {arcs}",
            u32::MAX
        )));
    }
    Ok(())
}

/// Builds `(in_offsets, in_sources)` from validated CSR `(out_offsets, out_targets)`.
/// Every node's `in_sources` slice is strictly increasing.
fn build_in_csr(n: usize, out_offsets: &[u32], out_targets: &[u32]) -> (Vec<u32>, Vec<u32>) {
    let n_arcs = out_targets.len();
    let in_offsets = if n >= PAR_NODES_THRESHOLD && n_arcs >= PAR_ARCS_TRANSPOSE_THRESHOLD {
        let mut deg = Vec::with_capacity(n);
        deg.resize_with(n, || AtomicU32::new(0));
        out_targets.par_chunks(65536).for_each(|chunk| {
            for &to in chunk {
                deg[to as usize].fetch_add(1, Ordering::Relaxed);
            }
        });
        let mut offsets = Vec::with_capacity(n + 1);
        offsets.push(0u32);
        let mut acc = 0u32;
        for d in deg {
            acc += d.into_inner();
            offsets.push(acc);
        }
        offsets
    } else {
        let mut offsets = vec![0u32; n + 1];
        for &to in out_targets {
            offsets[to as usize + 1] += 1;
        }
        for i in 0..n {
            offsets[i + 1] += offsets[i];
        }
        offsets
    };
    let in_sources = scatter_in_sources(n, out_offsets, out_targets, &in_offsets);
    (in_offsets, in_sources)
}

/// Scatters `in_sources` given precomputed `in_offsets`, producing strictly increasing slices
/// per target node.
fn scatter_in_sources(
    n: usize,
    out_offsets: &[u32],
    out_targets: &[u32],
    in_offsets: &[u32],
) -> Vec<u32> {
    let n_arcs = out_targets.len();
    if n >= PAR_NODES_THRESHOLD && n_arcs >= PAR_ARCS_TRANSPOSE_THRESHOLD {
        let in_at: Vec<AtomicU32> = in_offsets[..n].iter().map(|&o| AtomicU32::new(o)).collect();
        let mut in_sources_atomic = Vec::with_capacity(n_arcs);
        in_sources_atomic.resize_with(n_arcs, || AtomicU32::new(0));

        let chunk_nodes = (n / (rayon::current_num_threads() * 4).max(1)).clamp(256, 4096);
        let n_chunks = n.div_ceil(chunk_nodes);
        (0..n_chunks).into_par_iter().for_each(|c| {
            let start = c * chunk_nodes;
            let end = (start + chunk_nodes).min(n);
            for u in start..end {
                let a = out_offsets[u] as usize;
                let b = out_offsets[u + 1] as usize;
                let u32_u = u as u32;
                for &to in &out_targets[a..b] {
                    let pos = in_at[to as usize].fetch_add(1, Ordering::Relaxed) as usize;
                    in_sources_atomic[pos].store(u32_u, Ordering::Relaxed);
                }
            }
        });

        let mut in_sources: Vec<u32> = in_sources_atomic
            .into_iter()
            .map(AtomicU32::into_inner)
            .collect();

        // Sort each target's incoming slice in parallel so `in_sources` is strictly increasing.
        let mut rem: &mut [u32] = &mut in_sources;
        let mut ranges: Vec<(usize, usize, &mut [u32])> = Vec::with_capacity(n_chunks);
        for c in 0..n_chunks {
            let start = c * chunk_nodes;
            let end = (start + chunk_nodes).min(n);
            let count = (in_offsets[end] - in_offsets[start]) as usize;
            let (head, tail) = rem.split_at_mut(count);
            rem = tail;
            ranges.push((start, end, head));
        }
        ranges.into_par_iter().for_each(|(start, end, slice)| {
            let base = in_offsets[start] as usize;
            for v in start..end {
                let a = in_offsets[v] as usize - base;
                let b = in_offsets[v + 1] as usize - base;
                if b - a > 1 {
                    slice[a..b].sort_unstable();
                }
            }
        });
        in_sources
    } else {
        let mut in_at = in_offsets[..n].to_vec();
        let mut in_sources = vec![0u32; n_arcs];
        for u in 0..n {
            let a = out_offsets[u] as usize;
            let b = out_offsets[u + 1] as usize;
            let u32_u = u as u32;
            for &to in &out_targets[a..b] {
                let q = &mut in_at[to as usize];
                in_sources[*q as usize] = u32_u;
                *q += 1;
            }
        }
        in_sources
    }
}

impl PrecedenceGraph {
    /// Build from `(from, predecessor)` arcs. Duplicate arcs are dropped.
    /// A cycle, including a self-loop, is `PrecedenceCycle`, and more than `u32::MAX`
    /// distinct arcs is `InvalidInput`.
    pub fn from_arcs(n_nodes: u32, arcs: Vec<(u32, u32)>) -> Result<Self, MineplanningError> {
        let n = n_nodes as usize;
        let mut raw_offsets = vec![0usize; n + 1];
        let mut self_loop = u32::MAX;
        for &(from, to) in &arcs {
            if from >= n_nodes || to >= n_nodes {
                return Err(MineplanningError::InvalidInput(format!(
                    "arc ({from}, {to}) is outside a graph of {n_nodes} nodes"
                )));
            }
            if from == to && from < self_loop {
                self_loop = from;
            }
            raw_offsets[from as usize + 1] += 1;
        }
        if self_loop != u32::MAX {
            return Err(MineplanningError::PrecedenceCycle {
                count: 1,
                cycle: vec![self_loop],
            });
        }
        for i in 0..n {
            raw_offsets[i + 1] += raw_offsets[i];
        }
        let raw_len = raw_offsets[n];
        let mut out_targets = vec![0u32; raw_len];
        let mut cursor = raw_offsets[..n].to_vec();
        for (from, to) in arcs {
            let p = cursor[from as usize];
            out_targets[p] = to;
            cursor[from as usize] = p + 1;
        }
        drop(cursor);

        let out_offsets = if n >= PAR_NODES_THRESHOLD && raw_len >= PAR_ARCS_SORT_THRESHOLD {
            let chunk_nodes = (n / (rayon::current_num_threads() * 4).max(1)).clamp(256, 4096);
            let n_chunks = n.div_ceil(chunk_nodes);
            let mut new_lens = vec![0usize; n];
            let mut chunks: Vec<(usize, usize, &mut [u32], &mut [usize])> =
                Vec::with_capacity(n_chunks);
            let mut rem_targets: &mut [u32] = &mut out_targets;
            let mut rem_lens: &mut [usize] = &mut new_lens;
            for c in 0..n_chunks {
                let start = c * chunk_nodes;
                let end = (start + chunk_nodes).min(n);
                let count = raw_offsets[end] - raw_offsets[start];
                let (t_head, t_tail) = rem_targets.split_at_mut(count);
                rem_targets = t_tail;
                let (l_head, l_tail) = rem_lens.split_at_mut(end - start);
                rem_lens = l_tail;
                chunks.push((start, end, t_head, l_head));
            }
            let raw_offsets_ref = &raw_offsets;
            let chunk_spans: Vec<(usize, usize)> = chunks
                .into_par_iter()
                .map(|(start, end, target_slice, len_slice)| {
                    let base = raw_offsets_ref[start];
                    let mut w = 0usize;
                    for (local, u) in (start..end).enumerate() {
                        let a = raw_offsets_ref[u] - base;
                        let b = raw_offsets_ref[u + 1] - base;
                        let len = b - a;
                        if len == 0 {
                            len_slice[local] = 0;
                            continue;
                        }
                        if len > 1 {
                            target_slice[a..b].sort_unstable();
                        }
                        let w_start = w;
                        let mut prev = target_slice[a];
                        target_slice[w] = prev;
                        w += 1;
                        for k in (a + 1)..b {
                            let v = target_slice[k];
                            if v != prev {
                                target_slice[w] = v;
                                w += 1;
                                prev = v;
                            }
                        }
                        len_slice[local] = w - w_start;
                    }
                    (base, w)
                })
                .collect();

            let total_unique: usize = chunk_spans.iter().map(|&(_, w)| w).sum();
            check_arc_count(total_unique)?;
            let mut offsets = Vec::with_capacity(n + 1);
            offsets.push(0u32);
            let mut acc = 0u32;
            for len in new_lens {
                acc += len as u32;
                offsets.push(acc);
            }
            if total_unique < raw_len {
                let mut dst = 0usize;
                for (base, w) in chunk_spans {
                    if dst != base {
                        out_targets.copy_within(base..base + w, dst);
                    }
                    dst += w;
                }
                out_targets.truncate(total_unique);
            }
            offsets
        } else {
            let mut offsets = vec![0u32; n + 1];
            let mut write = 0usize;
            for i in 0..n {
                let a = raw_offsets[i];
                let b = raw_offsets[i + 1];
                let len = b - a;
                if len == 0 {
                    offsets[i + 1] = write as u32;
                    continue;
                }
                if len > 1 {
                    out_targets[a..b].sort_unstable();
                }
                let mut prev = out_targets[a];
                out_targets[write] = prev;
                write += 1;
                for k in (a + 1)..b {
                    let v = out_targets[k];
                    if v != prev {
                        out_targets[write] = v;
                        write += 1;
                        prev = v;
                    }
                }
                offsets[i + 1] = write as u32;
            }
            check_arc_count(write)?;
            out_targets.truncate(write);
            offsets
        };
        drop(raw_offsets);

        let (in_offsets, in_sources) = build_in_csr(n, &out_offsets, &out_targets);
        let graph = Self {
            n_nodes,
            out_offsets,
            out_targets,
            in_offsets,
            in_sources,
            covered: None,
        };
        graph.reject_cycles()?;
        Ok(graph)
    }

    /// Build from the predecessor lists of nodes `0..n` in order, as blocks of
    /// `(list lengths, lists)`. Every predecessor must have a larger id than its node, which
    /// rules out cycles, and every list must be strictly increasing. `covered` marks the nodes
    /// whose lists are complete (see [`Self::covers`]); `None` means all of them.
    pub fn from_ascending_lists(
        n_nodes: u32,
        lists: Vec<(Vec<u32>, Vec<u32>)>,
        covered: Option<Vec<bool>>,
    ) -> Result<Self, MineplanningError> {
        let n = n_nodes as usize;
        let n_arcs = lists.iter().map(|(_, targets)| targets.len()).sum();
        check_arc_count(n_arcs)?;
        let bad = |what: String| Err(MineplanningError::InvalidInput(what));
        if lists.iter().map(|(len, _)| len.len()).sum::<usize>() != n {
            return bad(format!("predecessor lists do not cover {n_nodes} nodes"));
        }
        if covered.as_ref().is_some_and(|c| c.len() != n) {
            return bad(format!("covered does not have {n_nodes} entries"));
        }
        let mut out_offsets = Vec::with_capacity(n + 1);
        out_offsets.push(0u32);
        let mut out_targets: Vec<u32> = Vec::with_capacity(n_arcs);
        let mut in_offsets = vec![0u32; n + 1];
        for (lengths, targets) in lists {
            if lengths.iter().map(|&len| len as usize).sum::<usize>() != targets.len() {
                return bad("predecessor list lengths do not add up to the lists".into());
            }
            let mut at = 0;
            for len in lengths {
                let node = out_offsets.len() as u32 - 1;
                let end = at + len as usize;
                let mut last = node;
                for &to in &targets[at..end] {
                    if to <= last || to >= n_nodes {
                        return bad(format!(
                            "the predecessor list of node {node} is not increasing within \
                             {node}..{n_nodes}"
                        ));
                    }
                    in_offsets[to as usize + 1] += 1;
                    last = to;
                }
                at = end;
                out_offsets.push(out_offsets[node as usize] + len);
            }
            out_targets.extend_from_slice(&targets);
        }
        for i in 0..n {
            in_offsets[i + 1] += in_offsets[i];
        }
        let in_sources = scatter_in_sources(n, &out_offsets, &out_targets, &in_offsets);
        Ok(Self {
            n_nodes,
            out_offsets,
            out_targets,
            in_offsets,
            in_sources,
            covered,
        })
    }

    /// Whether the graph holds the predecessors of `node`. A graph built for a set of seed
    /// blocks leaves the blocks outside their closure without arcs, so such a block must not
    /// enter a pit.
    pub fn covers(&self, node: u32) -> bool {
        self.covered.as_ref().is_none_or(|c| c[node as usize])
    }

    /// Nodes whose predecessors are in the graph, or `None` when all of them are.
    pub fn covered(&self) -> Option<&[bool]> {
        self.covered.as_deref()
    }

    /// `InvalidInput` when `wanted` holds for a node outside the coverage.
    pub fn check_covers(&self, wanted: impl Fn(usize) -> bool) -> Result<(), MineplanningError> {
        let Some(covered) = &self.covered else {
            return Ok(());
        };
        match (0..covered.len()).find(|&i| !covered[i] && wanted(i)) {
            None => Ok(()),
            Some(i) => Err(MineplanningError::InvalidInput(format!(
                "block {i} is outside the closure of the seeds this graph was built for, so its \
                 predecessors are unknown; rebuild the graph with seeds that include it"
            ))),
        }
    }

    pub fn n_nodes(&self) -> u32 {
        self.n_nodes
    }

    pub fn n_arcs(&self) -> usize {
        self.out_targets.len()
    }

    pub fn out_offsets(&self) -> &[u32] {
        &self.out_offsets
    }

    pub fn out_targets(&self) -> &[u32] {
        &self.out_targets
    }

    pub fn in_offsets(&self) -> &[u32] {
        &self.in_offsets
    }

    pub fn in_sources(&self) -> &[u32] {
        &self.in_sources
    }

    /// `(from, predecessor)` rows, ordered by `from` then predecessor.
    pub fn arcs(&self) -> Vec<[u32; 2]> {
        let mut out = Vec::with_capacity(self.n_arcs());
        for node in 0..self.n_nodes {
            for &pred in self.predecessors(node) {
                out.push([node, pred]);
            }
        }
        out
    }

    pub fn predecessors(&self, node: u32) -> &[u32] {
        let i = node as usize;
        let a = self.out_offsets[i] as usize;
        let b = self.out_offsets[i + 1] as usize;
        &self.out_targets[a..b]
    }

    pub fn successors(&self, node: u32) -> &[u32] {
        let i = node as usize;
        let a = self.in_offsets[i] as usize;
        let b = self.in_offsets[i + 1] as usize;
        &self.in_sources[a..b]
    }

    pub fn is_closed(&self, mask: &[bool]) -> bool {
        debug_assert_eq!(mask.len(), self.n_nodes as usize);
        for node in 0..self.n_nodes {
            if !mask[node as usize] {
                continue;
            }
            for &pred in self.predecessors(node) {
                if !mask[pred as usize] {
                    return false;
                }
            }
        }
        true
    }

    /// Smallest set that contains `mask` and every predecessor of a member.
    pub fn closure_of(&self, mask: &[bool]) -> Vec<bool> {
        debug_assert_eq!(mask.len(), self.n_nodes as usize);
        let mut out = mask.to_vec();
        let mut stack: Vec<u32> = mask
            .iter()
            .enumerate()
            .filter(|(_, on)| **on)
            .map(|(i, _)| i as u32)
            .collect();
        while let Some(node) = stack.pop() {
            for &pred in self.predecessors(node) {
                if !out[pred as usize] {
                    out[pred as usize] = true;
                    stack.push(pred);
                }
            }
        }
        out
    }

    pub fn to_json(&self) -> Result<String, MineplanningError> {
        to_json_string(&self.dto())
    }

    pub fn from_json(text: &str) -> Result<Self, MineplanningError> {
        let dto: GraphDto = from_json_str(text, "PrecedenceGraph")?;
        Self::from_dto(dto)
    }

    fn dto(&self) -> GraphDto {
        GraphDto {
            n_nodes: self.n_nodes,
            arcs: self.arcs(),
            covered: self.covered.clone(),
        }
    }

    fn from_dto(dto: GraphDto) -> Result<Self, MineplanningError> {
        if dto
            .covered
            .as_ref()
            .is_some_and(|c| c.len() != dto.n_nodes as usize)
        {
            return Err(MineplanningError::InvalidInput(format!(
                "covered does not have {} entries",
                dto.n_nodes
            )));
        }
        let arcs = dto
            .arcs
            .into_iter()
            .map(|pair| (pair[0], pair[1]))
            .collect();
        let mut graph = Self::from_arcs(dto.n_nodes, arcs)?;
        graph.covered = dto.covered;
        Ok(graph)
    }

    fn reject_cycles(&self) -> Result<(), MineplanningError> {
        let n = self.n_nodes as usize;
        let mut in_deg = vec![0u32; n];
        let mut queue = Vec::with_capacity(n);
        for i in 0..n {
            let d = self.in_offsets[i + 1] - self.in_offsets[i];
            in_deg[i] = d;
            if d == 0 {
                queue.push(i as u32);
            }
        }
        let mut head = 0;
        while head < queue.len() {
            let u = queue[head] as usize;
            head += 1;
            let a = self.out_offsets[u] as usize;
            let b = self.out_offsets[u + 1] as usize;
            for &to in &self.out_targets[a..b] {
                let t = to as usize;
                in_deg[t] -= 1;
                if in_deg[t] == 0 {
                    queue.push(to);
                }
            }
        }
        if head == n {
            return Ok(());
        }
        self.tarjan_find_cycle()
    }

    fn tarjan_find_cycle(&self) -> Result<(), MineplanningError> {
        let n = self.n_nodes as usize;
        const UNSEEN: u32 = u32::MAX;
        let mut index = vec![UNSEEN; n];
        let mut lowlink = vec![0u32; n];
        let mut on_stack = vec![false; n];
        let mut stack: Vec<u32> = Vec::new();
        let mut next = 0u32;
        // `(node, next outgoing edge to visit)` as an absolute index into `out_targets`.
        let mut frames: Vec<(u32, usize)> = Vec::new();

        for start in 0..self.n_nodes {
            if index[start as usize] != UNSEEN {
                continue;
            }
            self.enter(
                start,
                &mut index,
                &mut lowlink,
                &mut on_stack,
                &mut stack,
                &mut next,
            );
            frames.push((start, self.out_offsets[start as usize] as usize));
            while let Some((v, edge_at)) = frames.last().copied() {
                let end = self.out_offsets[v as usize + 1] as usize;
                if edge_at < end {
                    let w = self.out_targets[edge_at];
                    frames.last_mut().unwrap().1 = edge_at + 1;
                    if index[w as usize] == UNSEEN {
                        self.enter(
                            w,
                            &mut index,
                            &mut lowlink,
                            &mut on_stack,
                            &mut stack,
                            &mut next,
                        );
                        frames.push((w, self.out_offsets[w as usize] as usize));
                    } else if on_stack[w as usize] {
                        lowlink[v as usize] = lowlink[v as usize].min(index[w as usize]);
                    }
                } else {
                    frames.pop();
                    if lowlink[v as usize] == index[v as usize] {
                        let mut comp = Vec::new();
                        while let Some(w) = stack.pop() {
                            on_stack[w as usize] = false;
                            comp.push(w);
                            if w == v {
                                break;
                            }
                        }
                        if comp.len() > 1 || self.self_loop(v) {
                            comp.sort_unstable();
                            return Err(MineplanningError::PrecedenceCycle {
                                count: comp.len(),
                                cycle: comp,
                            });
                        }
                    } else if let Some(&(parent, _)) = frames.last() {
                        let p = parent as usize;
                        lowlink[p] = lowlink[p].min(lowlink[v as usize]);
                    }
                }
            }
        }
        Ok(())
    }

    fn enter(
        &self,
        node: u32,
        index: &mut [u32],
        lowlink: &mut [u32],
        on_stack: &mut [bool],
        stack: &mut Vec<u32>,
        next: &mut u32,
    ) {
        index[node as usize] = *next;
        lowlink[node as usize] = *next;
        *next += 1;
        stack.push(node);
        on_stack[node as usize] = true;
    }

    fn self_loop(&self, node: u32) -> bool {
        self.predecessors(node).contains(&node)
    }
}

impl Serialize for PrecedenceGraph {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        self.dto().serialize(serializer)
    }
}

impl<'de> Deserialize<'de> for PrecedenceGraph {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let dto = GraphDto::deserialize(deserializer)?;
        Self::from_dto(dto).map_err(serde::de::Error::custom)
    }
}

#[cfg(test)]
mod tests {
    use super::{PrecedenceGraph, check_arc_count};
    use mineplanning_core::MineplanningError;

    #[test]
    fn a_three_node_cycle_names_its_nodes() {
        let err = PrecedenceGraph::from_arcs(100, vec![(10, 25), (25, 40), (40, 10)]).unwrap_err();
        let MineplanningError::PrecedenceCycle { count, cycle } = err else {
            panic!("expected a cycle");
        };
        assert_eq!(count, 3);
        assert_eq!(cycle, vec![10, 25, 40]);
    }

    #[test]
    #[cfg(target_pointer_width = "64")]
    fn an_arc_count_beyond_the_offsets_is_rejected() {
        assert!(check_arc_count(u32::MAX as usize).is_ok());
        assert!(matches!(
            check_arc_count(u32::MAX as usize + 1),
            Err(MineplanningError::InvalidInput(_))
        ));
    }

    #[test]
    fn ascending_lists_match_from_arcs_and_keep_their_coverage() {
        let arcs = vec![(0, 2), (0, 3), (1, 3), (2, 4)];
        let want = PrecedenceGraph::from_arcs(5, arcs).unwrap();
        let lists = vec![(vec![2, 1], vec![2, 3, 3]), (vec![1, 0, 0], vec![4])];
        let graph = PrecedenceGraph::from_ascending_lists(5, lists, None).unwrap();
        assert_eq!(graph.arcs(), want.arcs());
        for node in 0..5 {
            assert_eq!(graph.successors(node), want.successors(node));
        }
        for lists in [
            vec![(vec![1, 0], vec![0])],
            vec![(vec![1, 1], vec![1, 1])],
            vec![(vec![1, 0], vec![2])],
            vec![(vec![2, 0], vec![1])],
            vec![(vec![0, 0], vec![1])],
            vec![(vec![0], vec![])],
        ] {
            assert!(PrecedenceGraph::from_ascending_lists(2, lists, None).is_err());
        }
        let part = PrecedenceGraph::from_ascending_lists(
            3,
            vec![(vec![0, 1, 0], vec![2])],
            Some(vec![false, true, true]),
        )
        .unwrap();
        let back = PrecedenceGraph::from_json(&part.to_json().unwrap()).unwrap();
        for g in [&part, &back] {
            assert!(!g.covers(0) && g.covers(1));
            assert!(g.check_covers(|i| i == 1).is_ok());
            assert!(g.check_covers(|i| i == 0).is_err());
        }
    }

    #[test]
    fn a_chain_is_closed_only_with_its_predecessors() {
        let graph = PrecedenceGraph::from_arcs(3, vec![(0, 1), (1, 2)]).unwrap();
        assert!(graph.is_closed(&[true, true, true]));
        assert!(!graph.is_closed(&[true, false, false]));
        assert_eq!(
            graph.closure_of(&[true, false, false]),
            vec![true, true, true]
        );
        assert!(graph.is_closed(&graph.closure_of(&[true, false, false])));
    }

    #[test]
    fn parallel_from_arcs_and_ascending_lists_match_and_dedup() {
        // Exceed PAR_NODES_THRESHOLD and PAR_ARCS_TRANSPOSE_THRESHOLD to exercise parallel paths.
        let n = 5000usize;
        let mut arcs = Vec::with_capacity(n * 10);
        let mut lengths = vec![0u32; n];
        let mut targets = Vec::with_capacity(n * 8);
        for u in 0..n {
            let mut preds = Vec::new();
            for step in 1..=8 {
                let v = u + step;
                if v < n {
                    preds.push(v as u32);
                    arcs.push((u as u32, v as u32));
                }
            }
            // Add duplicates in reverse order to test parallel sort+dedup+compaction.
            for &v in preds.iter().rev().take(2) {
                arcs.push((u as u32, v));
            }
            lengths[u] = preds.len() as u32;
            targets.extend(preds);
        }
        let g1 = PrecedenceGraph::from_arcs(n as u32, arcs).unwrap();
        let g2 = PrecedenceGraph::from_ascending_lists(n as u32, vec![(lengths, targets)], None)
            .unwrap();
        assert_eq!(g1.n_arcs(), g2.n_arcs());
        assert_eq!(g1.out_offsets(), g2.out_offsets());
        assert_eq!(g1.out_targets(), g2.out_targets());
        assert_eq!(g1.in_offsets(), g2.in_offsets());
        assert_eq!(g1.in_sources(), g2.in_sources());
        for v in 0..n as u32 {
            assert!(g1.predecessors(v).windows(2).all(|w| w[0] < w[1]));
            assert!(g1.successors(v).windows(2).all(|w| w[0] < w[1]));
        }
    }
}
