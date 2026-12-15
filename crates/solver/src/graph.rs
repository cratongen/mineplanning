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
}

#[derive(Serialize, Deserialize)]
struct GraphDto {
    n_nodes: u32,
    arcs: Vec<[u32; 2]>,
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
        };
        graph.reject_cycles()?;
        Ok(graph)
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
        let dto = GraphDto {
            n_nodes: self.n_nodes,
            arcs: self.arcs(),
        };
        serde_json::to_string(&dto).map_err(|e| MineplanningError::InvalidInput(e.to_string()))
    }

    pub fn from_json(text: &str) -> Result<Self, MineplanningError> {
        let dto: GraphDto = serde_json::from_str(text).map_err(|e| {
            MineplanningError::InvalidInput(format!("not a PrecedenceGraph JSON: {e}"))
        })?;
        let arcs = dto
            .arcs
            .into_iter()
            .map(|pair| (pair[0], pair[1]))
            .collect();
        Self::from_arcs(dto.n_nodes, arcs)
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
        GraphDto {
            n_nodes: self.n_nodes,
            arcs: self.arcs(),
        }
        .serialize(serializer)
    }
}

impl<'de> Deserialize<'de> for PrecedenceGraph {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let dto = GraphDto::deserialize(deserializer)?;
        let arcs = dto
            .arcs
            .into_iter()
            .map(|pair| (pair[0], pair[1]))
            .collect();
        Self::from_arcs(dto.n_nodes, arcs).map_err(serde::de::Error::custom)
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
