use serde::{Deserialize, Deserializer, Serialize, Serializer};

use mineplanning_core::MineplanningError;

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

impl PrecedenceGraph {
    /// Build from `(from, predecessor)` arcs. Duplicate arcs are dropped.
    /// A cycle, including a self-loop, is `PrecedenceCycle`, and more than `u32::MAX`
    /// distinct arcs is `InvalidInput`.
    pub fn from_arcs(n_nodes: u32, arcs: Vec<(u32, u32)>) -> Result<Self, MineplanningError> {
        let n = n_nodes as usize;
        let mut arcs = arcs;
        arcs.sort_unstable();
        arcs.dedup();
        check_arc_count(arcs.len())?;
        let mut out_deg = vec![0u32; n];
        let mut in_deg = vec![0u32; n];
        for &(from, to) in &arcs {
            if from >= n_nodes || to >= n_nodes {
                return Err(MineplanningError::InvalidInput(format!(
                    "arc ({from}, {to}) is outside a graph of {n_nodes} nodes"
                )));
            }
            out_deg[from as usize] += 1;
            in_deg[to as usize] += 1;
        }
        let mut out_offsets = vec![0u32; n + 1];
        let mut in_offsets = vec![0u32; n + 1];
        for i in 0..n {
            out_offsets[i + 1] = out_offsets[i] + out_deg[i];
            in_offsets[i + 1] = in_offsets[i] + in_deg[i];
        }
        let mut out_targets = vec![0u32; arcs.len()];
        let mut in_sources = vec![0u32; arcs.len()];
        let mut out_at = out_offsets.clone();
        let mut in_at = in_offsets.clone();
        for (from, to) in arcs {
            let p = out_at[from as usize] as usize;
            out_targets[p] = to;
            out_at[from as usize] += 1;
            let q = in_at[to as usize] as usize;
            in_sources[q] = from;
            in_at[to as usize] += 1;
        }
        for i in 0..n {
            let a = out_offsets[i] as usize;
            let b = out_offsets[i + 1] as usize;
            out_targets[a..b].sort_unstable();
            let c = in_offsets[i] as usize;
            let d = in_offsets[i + 1] as usize;
            in_sources[c..d].sort_unstable();
        }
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
        let mut in_at = in_offsets.clone();
        let mut in_sources = vec![0u32; n_arcs];
        for node in 0..n {
            for &to in &out_targets[out_offsets[node] as usize..out_offsets[node + 1] as usize] {
                let q = &mut in_at[to as usize];
                in_sources[*q as usize] = node as u32;
                *q += 1;
            }
        }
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
        serde_json::to_string(&self.dto())
            .map_err(|e| MineplanningError::InvalidInput(e.to_string()))
    }

    pub fn from_json(text: &str) -> Result<Self, MineplanningError> {
        let dto: GraphDto = serde_json::from_str(text).map_err(|e| {
            MineplanningError::InvalidInput(format!("not a PrecedenceGraph JSON: {e}"))
        })?;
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
}
