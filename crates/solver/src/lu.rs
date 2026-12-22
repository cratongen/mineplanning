//! Sparse LU factorization of a simplex basis: singleton peeling, then a Markowitz pivot
//! order with threshold pivoting on what is left, then Forrest-Tomlin updates when a basis
//! column is replaced.
//!
//! The factorization keeps `M B = U`, where `M` applies the column etas of the
//! elimination (`L`) and then the row etas of the updates (`R`), and `U` is upper
//! triangular in a pivot order. A pivot is named by its row, so `U` maps rows to rows:
//! `diag[p]` is the pivot of row `p`, `urow` and `ucol` hold the off-diagonal entries of
//! `U` by row and by column, and `row_of[k]` is the pivot row of basis position `k`.
//!
//! Every triangular solve visits only the pivots its right-hand side reaches, in pivot
//! order, so its cost follows the non-zeros of the result (see [`SparseVec`]).

/// Threshold of the pivot choice: a pivot is at least this fraction of the largest active
/// entry of its column, which bounds the growth of the factors.
pub(crate) const U_TOL: f64 = 0.1;

/// A column whose active entries all fall to this fraction of its original largest entry is
/// dependent on the columns already pivoted.
const DEPENDENT: f64 = 1e-11;

/// Columns, and rows, the Markowitz search looks at per pivot.
const SEARCH_LIMIT: usize = 4;

const NONE: usize = usize::MAX;
const NONE_U32: u32 = u32::MAX;

/// A sparse column view accepted by [`BasisFactor::factor`] and [`BasisFactor::replace`].
pub(crate) trait SparseCol {
    fn col_len(&self) -> usize;
    fn first_entry(&self) -> (usize, f64);
    fn for_each(&self, f: impl FnMut(usize, f64));
}

/// Zero-copy column reference for [`crate::simplex::ScaledLp`]: either a structural SoA slice
/// or a row logical `(row, -1.0)`.
#[derive(Clone, Copy)]
pub(crate) enum ColRef<'a> {
    Slice(&'a [u32], &'a [f64]),
    Logical(usize),
}

impl SparseCol for ColRef<'_> {
    #[inline]
    fn col_len(&self) -> usize {
        match self {
            Self::Slice(idx, _) => idx.len(),
            Self::Logical(_) => 1,
        }
    }

    #[inline]
    fn first_entry(&self) -> (usize, f64) {
        match self {
            Self::Slice(idx, val) => (idx[0] as usize, val[0]),
            Self::Logical(row) => (*row, -1.0),
        }
    }

    #[inline]
    fn for_each(&self, mut f: impl FnMut(usize, f64)) {
        match self {
            Self::Slice(idx, val) => {
                for (&i, &v) in idx.iter().zip(val.iter()) {
                    f(i as usize, v);
                }
            }
            Self::Logical(row) => f(*row, -1.0),
        }
    }
}

impl SparseCol for [(usize, f64)] {
    #[inline]
    fn col_len(&self) -> usize {
        self.len()
    }

    #[inline]
    fn first_entry(&self) -> (usize, f64) {
        self[0]
    }

    #[inline]
    fn for_each(&self, mut f: impl FnMut(usize, f64)) {
        for &(i, v) in self {
            f(i, v);
        }
    }
}

impl SparseCol for &[(usize, f64)] {
    #[inline]
    fn col_len(&self) -> usize {
        self.len()
    }

    #[inline]
    fn first_entry(&self) -> (usize, f64) {
        self[0]
    }

    #[inline]
    fn for_each(&self, mut f: impl FnMut(usize, f64)) {
        for &(i, v) in *self {
            f(i, v);
        }
    }
}

impl SparseCol for Vec<(usize, f64)> {
    #[inline]
    fn col_len(&self) -> usize {
        self.len()
    }

    #[inline]
    fn first_entry(&self) -> (usize, f64) {
        self[0]
    }

    #[inline]
    fn for_each(&self, mut f: impl FnMut(usize, f64)) {
        for &(i, v) in self {
            f(i, v);
        }
    }
}

/// A vector of length `m` with a deduplicated list of its non-zeros.
#[derive(Clone, Debug)]
pub(crate) struct SparseVec {
    /// Zero outside `nz`.
    pub(crate) v: Vec<f64>,
    /// Unique indices that may be non-zero.
    pub(crate) nz: Vec<usize>,
    /// Presence bitset matching `nz`; zero outside `nz`.
    present: Vec<u64>,
    /// Visited bitset for Gilbert-Peierls hyper-sparse DFS; zero between solves.
    visited: Vec<u64>,
    /// Iterative DFS stack `(node, next_edge_pos)`.
    dfs_stack: Vec<(u32, u32)>,
    /// Post-order reachable nodes from DFS.
    topo: Vec<u32>,
    /// 2-level bitset for dense sweeps; zero between solves.
    pending: Vec<u64>,
    summary: Vec<u64>,
    /// Target of the permutation between rows and basis positions, zero between solves.
    spare: Vec<f64>,
}

impl SparseVec {
    pub(crate) fn new(m: usize) -> Self {
        let words = m / 64 + 1;
        Self {
            v: vec![0.0; m],
            nz: Vec::new(),
            present: vec![0; words],
            visited: vec![0; words],
            dfs_stack: Vec::new(),
            topo: Vec::new(),
            pending: Vec::new(),
            summary: Vec::new(),
            spare: vec![0.0; m],
        }
    }

    pub(crate) fn resize_zeroed(&mut self, m: usize) {
        self.clear();
        if self.v.len() != m {
            let words = m / 64 + 1;
            self.v.resize(m, 0.0);
            self.spare.resize(m, 0.0);
            self.present.resize(words, 0);
            self.visited.resize(words, 0);
        }
    }

    #[inline]
    pub(crate) fn clear(&mut self) {
        for i in self.nz.drain(..) {
            self.v[i] = 0.0;
            self.present[i >> 6] = 0;
        }
    }

    #[inline]
    pub(crate) fn add(&mut self, i: usize, v: f64) {
        self.v[i] += v;
        let w = i >> 6;
        let bit = 1u64 << (i & 63);
        if self.present[w] & bit == 0 {
            self.present[w] |= bit;
            self.nz.push(i);
        }
    }

    #[inline]
    fn drain_entries(&mut self, mut f: impl FnMut(usize, f64)) {
        for i in self.nz.drain(..) {
            let val = std::mem::take(&mut self.v[i]);
            self.present[i >> 6] = 0;
            f(i, val);
        }
    }

    /// Moves entry `i` to `to[i]`.
    fn permute(&mut self, to: &[u32]) {
        for &i in &self.nz {
            self.present[i >> 6] = 0;
        }
        for i in &mut self.nz {
            let x = std::mem::take(&mut self.v[*i]);
            let dst = to[*i] as usize;
            *i = dst;
            self.present[dst >> 6] |= 1u64 << (dst & 63);
            if x != 0.0 {
                self.spare[dst] = x;
            }
        }
        std::mem::swap(&mut self.v, &mut self.spare);
    }

    /// Visits the non-zeros in topological DAG order: Gilbert-Peierls hyper-sparse DFS when
    /// `nz.len() < m / 20`, falling back to a 2-level bitset in `order` (reversed when `REV`)
    /// when denser.
    fn sweep<'e, const REV: bool>(
        &mut self,
        order: &[u32],
        rank: &[u32],
        adj: impl Fn(usize) -> &'e [u32],
        visit: impl Fn(usize, f64) -> (f64, &'e [u32], &'e [f64]),
    ) {
        if self.nz.is_empty() || order.is_empty() {
            return;
        }
        let m = self.v.len();
        if self.nz.len() * 20 < m {
            self.topo.clear();
            self.dfs_stack.clear();
            for &i in &self.nz {
                self.present[i >> 6] = 0;
                if self.v[i] == 0.0 {
                    continue;
                }
                let w = i >> 6;
                let bit = 1u64 << (i & 63);
                if self.visited[w] & bit == 0 {
                    self.visited[w] |= bit;
                    self.dfs_stack.push((i as u32, 0));
                    while let Some(&mut (u, ref mut pos)) = self.dfs_stack.last_mut() {
                        let edges = adj(u as usize);
                        let p = *pos as usize;
                        if p < edges.len() {
                            *pos = (p + 1) as u32;
                            let t = edges[p] as usize;
                            let tw = t >> 6;
                            let tbit = 1u64 << (t & 63);
                            if self.visited[tw] & tbit == 0 {
                                self.visited[tw] |= tbit;
                                self.dfs_stack.push((t as u32, 0));
                            }
                        } else {
                            self.dfs_stack.pop();
                            self.topo.push(u);
                        }
                    }
                }
            }
            self.nz.clear();
            for &u32_i in self.topo.iter().rev() {
                let i = u32_i as usize;
                self.visited[i >> 6] &= !(1u64 << (i & 63));
                let val = self.v[i];
                if val == 0.0 {
                    continue;
                }
                let (x, idx, vals) = visit(i, val);
                self.v[i] = x;
                self.present[i >> 6] |= 1u64 << (i & 63);
                self.nz.push(i);
                for (&t, &a) in idx.iter().zip(vals.iter()) {
                    self.v[t as usize] -= a * x;
                }
            }
            return;
        }

        // Dense fallback: 2-level summary bitset over pivot order.
        let words = order.len() / 64 + 1;
        let sum_words = words / 64 + 1;
        if self.pending.len() < words {
            self.pending.resize(words, 0);
        }
        if self.summary.len() < sum_words {
            self.summary.resize(sum_words, 0);
        }
        for &i in &self.nz {
            self.present[i >> 6] = 0;
            let r = rank[i] as usize;
            let w = r >> 6;
            self.pending[w] |= 1u64 << (r & 63);
            self.summary[w >> 6] |= 1u64 << (w & 63);
        }
        self.nz.clear();
        for s_step in 0..sum_words {
            let sw = if REV { sum_words - 1 - s_step } else { s_step };
            while self.summary[sw] != 0 {
                let sbit = if REV {
                    63 - self.summary[sw].leading_zeros() as usize
                } else {
                    self.summary[sw].trailing_zeros() as usize
                };
                let w = (sw << 6) + sbit;
                while self.pending[w] != 0 {
                    let bit = if REV {
                        63 - self.pending[w].leading_zeros() as usize
                    } else {
                        self.pending[w].trailing_zeros() as usize
                    };
                    self.pending[w] &= !(1u64 << bit);
                    let i = order[(w << 6) + bit] as usize;
                    let val = self.v[i];
                    if val == 0.0 {
                        continue;
                    }
                    let (x, idx, vals) = visit(i, val);
                    self.v[i] = x;
                    self.present[i >> 6] |= 1u64 << (i & 63);
                    self.nz.push(i);
                    for (&t, &a) in idx.iter().zip(vals.iter()) {
                        let ti = t as usize;
                        self.v[ti] -= a * x;
                        let r = rank[ti] as usize;
                        let tw = r >> 6;
                        self.pending[tw] |= 1u64 << (r & 63);
                        self.summary[tw >> 6] |= 1u64 << (tw & 63);
                    }
                }
                self.summary[sw] &= !(1u64 << sbit);
            }
        }
    }
}

/// Sparse lines (rows or columns) in SoA arrays (`u32` index + `f64` value), each with room to grow.
#[derive(Clone, Debug, Default)]
struct Lines {
    /// Start, length and capacity of each line.
    span: Vec<(usize, u32, u32)>,
    idx: Vec<u32>,
    val: Vec<f64>,
}

impl Lines {
    fn empty(m: usize) -> Self {
        Self {
            span: vec![(0, 0, 0); m],
            idx: Vec::new(),
            val: Vec::new(),
        }
    }

    /// Lines of the given lengths, to be filled with [`Self::push`].
    fn with_lengths(lengths: &[u32]) -> Self {
        let mut at = 0usize;
        let span = lengths
            .iter()
            .map(|&n| {
                let s = at;
                at += n as usize;
                (s, 0u32, n)
            })
            .collect();
        Self {
            span,
            idx: vec![0u32; at],
            val: vec![0.0; at],
        }
    }

    #[inline]
    fn len(&self, i: usize) -> usize {
        self.span[i].1 as usize
    }

    #[inline]
    fn idx(&self, i: usize) -> &[u32] {
        let (start, len, _) = self.span[i];
        &self.idx[start..start + len as usize]
    }

    #[inline]
    fn val(&self, i: usize) -> &[f64] {
        let (start, len, _) = self.span[i];
        &self.val[start..start + len as usize]
    }

    fn push(&mut self, i: usize, t: u32, v: f64) {
        let (start, len, cap) = self.span[i];
        if len == cap {
            let room = 2 * len + 4;
            let to = self.idx.len();
            self.idx.extend_from_within(start..start + len as usize);
            self.idx.resize(to + room as usize, 0);
            self.val.extend_from_within(start..start + len as usize);
            self.val.resize(to + room as usize, 0.0);
            self.span[i] = (to, len, room);
        }
        let (start, len, _) = &mut self.span[i];
        let pos = *start + *len as usize;
        self.idx[pos] = t;
        self.val[pos] = v;
        *len += 1;
    }

    /// Removes the entry of line `i` with index `t`.
    fn remove(&mut self, i: usize, t: u32) {
        let (start, len, _) = &mut self.span[i];
        let l = *len as usize;
        let ids = &mut self.idx[*start..*start + l];
        if let Some(at) = ids.iter().position(|&e| e == t) {
            let last = l - 1;
            ids.swap(at, last);
            self.val.swap(*start + at, *start + last);
            *len -= 1;
        }
    }
}

#[derive(Clone, Debug)]
pub(crate) struct BasisFactor {
    /// Pivot row of each elimination step, and its inverse.
    lorder: Vec<u32>,
    lrank: Vec<u32>,
    /// `w[i] -= l_i * w[p]` for each entry `(i, l_i)` of line `p`, and the transpose.
    lcol: Lines,
    lrow: Lines,
    /// Row etas in order of application, `w[row] -= sum mu_i * w[i]`: the row, and the end of
    /// its entries `(i, mu_i)` in `r_idx`/`r_val`.
    r_heads: Vec<(u32, usize)>,
    r_idx: Vec<u32>,
    r_val: Vec<f64>,
    diag: Vec<f64>,
    inv_diag: Vec<f64>,
    urow: Lines,
    ucol: Lines,
    /// Rows in pivot order, [`NONE_U32`] where an update moved a row to the end, and the place of
    /// each row.
    order: Vec<u32>,
    rank: Vec<u32>,
    row_of: Vec<u32>,
    position_of: Vec<u32>,
    updates: usize,
    /// Non-zeros of the fresh factors, diagonal included, and how many the updates added.
    fresh: usize,
    added: isize,
    drag: usize,
}

/// Basis positions that have no pivot and rows that no position claimed.
#[derive(Clone, Debug)]
pub(crate) struct Deficiency {
    pub positions: Vec<usize>,
    pub free_rows: Vec<usize>,
}

/// Lines (rows or columns) of the active matrix in one linked list per non-zero count.
struct Buckets {
    count: Vec<usize>,
    head: Vec<usize>,
    next: Vec<usize>,
    prev: Vec<usize>,
    min_c: usize,
}

impl Buckets {
    fn new(m: usize) -> Self {
        Self {
            count: vec![NONE; m],
            head: vec![NONE; m + 1],
            next: vec![NONE; m],
            prev: vec![NONE; m],
            min_c: usize::MAX,
        }
    }

    fn unlink(&mut self, i: usize) {
        let c = std::mem::replace(&mut self.count[i], NONE);
        if c == NONE {
            return;
        }
        let (p, n) = (self.prev[i], self.next[i]);
        if p == NONE {
            self.head[c] = n;
        } else {
            self.next[p] = n;
        }
        if n != NONE {
            self.prev[n] = p;
        }
    }

    fn set(&mut self, i: usize, c: usize) {
        if self.count[i] == c {
            return;
        }
        self.unlink(i);
        let h = self.head[c];
        self.count[i] = c;
        self.prev[i] = NONE;
        self.next[i] = h;
        self.head[c] = i;
        if h != NONE {
            self.prev[h] = i;
        }
        if c >= 1 && c < self.min_c {
            self.min_c = c;
        }
    }

    fn min_nonempty(&mut self, m: usize) -> usize {
        let mut c = self.min_c.max(1);
        while c <= m && self.head[c] == NONE {
            c += 1;
        }
        self.min_c = if c <= m { c } else { usize::MAX };
        c
    }

    fn lines(&self, c: usize) -> impl Iterator<Item = usize> {
        let line = |i: usize| (i != NONE).then_some(i);
        std::iter::successors(line(self.head[c]), move |&i| line(self.next[i]))
    }
}

/// Transposes `n` sparse columns over `m` rows into SoA CSR `(row_start, row_col, row_val)`.
pub(crate) fn transpose_csc_soa<C: SparseCol>(
    m: usize,
    n: usize,
    col: impl Fn(usize) -> C,
) -> (Vec<usize>, Vec<u32>, Vec<f64>) {
    let mut start = vec![0usize; m + 1];
    for j in 0..n {
        col(j).for_each(|i, _| start[i + 1] += 1);
    }
    for i in 0..m {
        start[i + 1] += start[i];
    }
    let nnz = start[m];
    let mut at = start[..m].to_vec();
    let mut row_col = vec![0u32; nnz];
    let mut row_val = vec![0.0_f64; nnz];
    for j in 0..n {
        let j32 = j as u32;
        col(j).for_each(|i, v| {
            let p = at[i];
            row_col[p] = j32;
            row_val[p] = v;
            at[i] = p + 1;
        });
    }
    (start, row_col, row_val)
}

#[inline]
fn largest_col<C: SparseCol>(col: &C) -> f64 {
    let mut m = 0.0_f64;
    col.for_each(|_, v| m = m.max(v.abs()));
    m
}

#[inline]
fn largest_slice(col: &[(u32, f64)]) -> f64 {
    col.iter().fold(0.0_f64, |a, &(_, v)| a.max(v.abs()))
}

/// State of one factorization while it looks for pivots.
struct Elimination {
    m: usize,
    /// Row, column and value of each pivot.
    pivots: Vec<(u32, u32, f64)>,
    /// Entries `(row, multiplier)` of `L` and `(column, value)` of `U`, pivot after pivot, and
    /// where each pivot ends in them.
    l: Vec<(u32, f64)>,
    u: Vec<(u32, f64)>,
    ends: Vec<(usize, usize)>,
    /// Largest entry of each original column.
    norm: Vec<f64>,
    col_active: Vec<bool>,
    row_active: Vec<bool>,
}

impl Elimination {
    /// Records the pivot `piv` in row `p` of column `k`, whose entries of `L` and `U` are
    /// already in place.
    fn pivot(&mut self, p: usize, k: usize, piv: f64) {
        self.pivots.push((p as u32, k as u32, piv));
        self.ends.push((self.l.len(), self.u.len()));
        self.col_active[k] = false;
        self.row_active[p] = false;
    }

    /// Takes every column with a single active entry, then every row with a single active
    /// entry that passes the threshold. Neither changes the value of any other entry, so
    /// this works on the basis columns in place and its cost is linear in their non-zeros.
    fn peel<C: SparseCol>(&mut self, columns: &[C]) {
        let m = self.m;
        let (start, row_col, row_val) = transpose_csc_soa(m, m, |k| &columns[k]);
        let mut ccount: Vec<usize> = columns.iter().map(SparseCol::col_len).collect();

        let mut queue: Vec<usize> = (0..m).filter(|&k| ccount[k] == 1).collect();
        let mut next = 0;
        while next < queue.len() {
            let k = queue[next];
            next += 1;
            let mut found = None;
            columns[k].for_each(|i, v| {
                if found.is_none() && self.row_active[i] {
                    found = Some((i, v));
                }
            });
            let Some((p, piv)) = found else {
                continue;
            };
            if piv.abs() <= DEPENDENT * self.norm[k] {
                continue;
            }
            for idx in start[p]..start[p + 1] {
                let j = row_col[idx] as usize;
                if j != k && self.col_active[j] {
                    self.u.push((j as u32, row_val[idx]));
                    ccount[j] -= 1;
                    if ccount[j] == 1 {
                        queue.push(j);
                    }
                }
            }
            self.pivot(p, k, piv);
        }

        let mut rcount = vec![0usize; m];
        for (k, col) in columns.iter().enumerate() {
            if self.col_active[k] {
                col.for_each(|i, _| rcount[i] += 1);
            }
        }
        queue.clear();
        queue.extend((0..m).filter(|&i| self.row_active[i] && rcount[i] == 1));
        next = 0;
        while next < queue.len() {
            let p = queue[next];
            next += 1;
            let mut found = None;
            for idx in start[p]..start[p + 1] {
                let j = row_col[idx] as usize;
                if self.col_active[j] {
                    found = Some((j, row_val[idx]));
                    break;
                }
            }
            let Some((k, piv)) = found else {
                continue;
            };
            let mut cmax = 0.0_f64;
            columns[k].for_each(|i, v| {
                if self.row_active[i] {
                    cmax = cmax.max(v.abs());
                }
            });
            if piv.abs() < U_TOL * cmax || cmax <= DEPENDENT * self.norm[k] {
                continue;
            }
            let inv_piv = 1.0 / piv;
            columns[k].for_each(|i, v| {
                if i != p && self.row_active[i] {
                    self.l.push((i as u32, v * inv_piv));
                    rcount[i] -= 1;
                    if rcount[i] == 1 {
                        queue.push(i);
                    }
                }
            });
            self.pivot(p, k, piv);
        }
    }

    /// Markowitz elimination of the rows and columns that peeling left.
    ///
    /// The search visits the lines by increasing count and stops once no unseen entry can
    /// have a smaller Markowitz count `(r - 1)(c - 1)`, or after [`SEARCH_LIMIT`] columns
    /// and as many rows. Among the entries seen that pass the threshold it takes the
    /// smallest count; ties go to the larger relative magnitude, then the smaller column
    /// and row.
    fn eliminate<C: SparseCol>(&mut self, columns: &[C]) {
        let m = self.m;
        let mut left = self.col_active.iter().filter(|&&a| a).count();
        if left == 0 {
            return;
        }
        let mut colv: Vec<Vec<(u32, f64)>> = vec![Vec::new(); m];
        let mut cmax = vec![0.0_f64; m];
        // May name columns that left the row or the active matrix, and a column twice.
        let mut pattern: Vec<Vec<u32>> = vec![Vec::new(); m];
        let mut rcount = vec![0usize; m];
        let mut cols = Buckets::new(m);
        let mut rows = Buckets::new(m);
        for k in 0..m {
            if !self.col_active[k] {
                continue;
            }
            let mut col = Vec::with_capacity(columns[k].col_len());
            columns[k].for_each(|i, v| {
                if self.row_active[i] {
                    col.push((i as u32, v));
                }
            });
            cmax[k] = largest_slice(&col);
            if cmax[k] <= DEPENDENT * self.norm[k] {
                self.col_active[k] = false;
                left -= 1;
                continue;
            }
            let k32 = k as u32;
            for &(i, _) in &col {
                let ii = i as usize;
                pattern[ii].push(k32);
                rcount[ii] += 1;
            }
            cols.set(k, col.len());
            colv[k] = col;
        }
        for i in (0..m).filter(|&i| self.row_active[i]) {
            rows.set(i, rcount[i]);
        }
        let mut mark = vec![NONE; m];
        while left > 0 {
            // (markowitz count, relative magnitude, column, row, value)
            let mut best: Option<(usize, f64, usize, usize, f64)> = None;
            let mut offer = |cost: usize, k: usize, i: usize, v: f64| {
                let rel = v.abs() / cmax[k];
                if rel >= U_TOL
                    && best.is_none_or(|(bc, br, bk, bi, _)| {
                        cost < bc || (cost == bc && (rel > br || (rel == br && (k, i) < (bk, bi))))
                    })
                {
                    best = Some((cost, rel, k, i, v));
                }
                best.map_or(usize::MAX, |b| b.0)
            };
            let (mut seen_cols, mut seen_rows) = (0, 0);
            let mut lowest = usize::MAX;
            let start_c = cols.min_nonempty(m).min(rows.min_nonempty(m));
            'search: for c in start_c..=m {
                if lowest <= (c - 1) * (c - 1) {
                    break;
                }
                for k in cols.lines(c) {
                    for &(i, v) in &colv[k] {
                        let ii = i as usize;
                        lowest = offer((rcount[ii] - 1) * (c - 1), k, ii, v);
                    }
                    seen_cols += 1;
                    if seen_cols == SEARCH_LIMIT {
                        break 'search;
                    }
                }
                for i in rows.lines(c) {
                    if seen_rows == SEARCH_LIMIT {
                        break;
                    }
                    seen_rows += 1;
                    let i32 = i as u32;
                    for &k32 in pattern[i].iter() {
                        let k = k32 as usize;
                        if !self.col_active[k] {
                            continue;
                        }
                        if let Some(&(_, v)) = colv[k].iter().find(|e| e.0 == i32) {
                            lowest = offer((c - 1) * (colv[k].len() - 1), k, i, v);
                        }
                    }
                }
            }
            // The largest entry of any column passes the threshold, so a pivot was found.
            let Some((_, _, k, p, piv)) = best else {
                break;
            };
            let first = self.l.len();
            let p32 = p as u32;
            let inv_piv = 1.0 / piv;
            for &(i, v) in &colv[k] {
                if i != p32 {
                    self.l.push((i, v * inv_piv));
                    rcount[i as usize] -= 1;
                }
            }
            cols.unlink(k);
            rows.unlink(p);
            self.col_active[k] = false;
            left -= 1;
            let mut touched = std::mem::take(&mut pattern[p]);
            touched.sort_unstable();
            touched.dedup();
            for j32 in touched {
                let j = j32 as usize;
                if !self.col_active[j] {
                    continue;
                }
                let col = &mut colv[j];
                let Some(pos) = col.iter().position(|e| e.0 == p32) else {
                    continue;
                };
                let u = col.swap_remove(pos).1;
                self.u.push((j32, u));
                for (idx, &(i, _)) in col.iter().enumerate() {
                    mark[i as usize] = idx;
                }
                for &(i, l) in &self.l[first..] {
                    let ii = i as usize;
                    if mark[ii] != NONE {
                        col[mark[ii]].1 -= l * u;
                    } else {
                        col.push((i, -l * u));
                        pattern[ii].push(j32);
                        rcount[ii] += 1;
                    }
                }
                // Fused mark-clear, zero-drop, and max-norm pass.
                let mut write = 0;
                let mut max_v = 0.0_f64;
                for read in 0..col.len() {
                    let (i, v) = col[read];
                    mark[i as usize] = NONE;
                    if v == 0.0 {
                        rcount[i as usize] -= 1;
                    } else {
                        max_v = max_v.max(v.abs());
                        col[write] = (i, v);
                        write += 1;
                    }
                }
                col.truncate(write);
                cmax[j] = max_v;
                if max_v <= DEPENDENT * self.norm[j] {
                    self.col_active[j] = false;
                    left -= 1;
                    cols.unlink(j);
                    for &(i, _) in col.iter() {
                        let ii = i as usize;
                        rcount[ii] -= 1;
                        rows.set(ii, rcount[ii]);
                    }
                } else {
                    cols.set(j, col.len());
                }
            }
            for &(i, _) in &self.l[first..] {
                let ii = i as usize;
                rows.set(ii, rcount[ii]);
            }
            self.pivot(p, k, piv);
        }
    }
}

impl<C: SparseCol> SparseCol for &C {
    #[inline]
    fn col_len(&self) -> usize {
        (*self).col_len()
    }

    #[inline]
    fn first_entry(&self) -> (usize, f64) {
        (*self).first_entry()
    }

    #[inline]
    fn for_each(&self, f: impl FnMut(usize, f64)) {
        (*self).for_each(f);
    }
}

impl BasisFactor {
    /// Factorizes the basis whose column `k` is `columns[k]` (sparse `(row, value)`, no row
    /// twice and no zero).
    ///
    /// Columns and rows with one active entry are pivoted first, at a cost linear in the
    /// non-zeros; a Markowitz search with a bounded number of candidates orders the rest.
    /// Every pivot is at least [`U_TOL`] times the largest active entry of its column. A
    /// column whose active entries all fall to [`DEPENDENT`] times its original largest
    /// entry is dependent and reported in the [`Deficiency`].
    pub(crate) fn factor<C: SparseCol>(m: usize, columns: &[C]) -> Result<Self, Deficiency> {
        // Fast O(m) path for a pure diagonal/permutation basis (such as the all-logical start).
        if columns.iter().all(|c| c.col_len() == 1) {
            let mut row_of = vec![NONE_U32; m];
            let mut position_of = vec![NONE_U32; m];
            let mut diag = vec![0.0; m];
            let mut inv_diag = vec![0.0; m];
            let mut all_ok = true;
            for (k, col) in columns.iter().enumerate() {
                let (p, v) = col.first_entry();
                if v == 0.0 || position_of[p] != NONE_U32 {
                    all_ok = false;
                    break;
                }
                row_of[k] = p as u32;
                position_of[p] = k as u32;
                diag[p] = v;
                inv_diag[p] = 1.0 / v;
            }
            if all_ok {
                let id: Vec<u32> = (0..m as u32).collect();
                return Ok(Self {
                    order: id.clone(),
                    rank: id.clone(),
                    lorder: id.clone(),
                    lrank: id,
                    lcol: Lines::empty(m),
                    lrow: Lines::empty(m),
                    r_heads: Vec::new(),
                    r_idx: Vec::new(),
                    r_val: Vec::new(),
                    diag,
                    inv_diag,
                    urow: Lines::empty(m),
                    ucol: Lines::empty(m),
                    row_of,
                    position_of,
                    updates: 0,
                    fresh: m,
                    added: 0,
                    drag: 0,
                });
            }
        }

        let mut e = Elimination {
            m,
            pivots: Vec::with_capacity(m),
            l: Vec::new(),
            u: Vec::new(),
            ends: Vec::with_capacity(m),
            norm: columns.iter().map(largest_col).collect(),
            col_active: vec![true; m],
            row_active: vec![true; m],
        };
        e.peel(columns);
        e.eliminate(columns);
        let mut row_of = vec![NONE_U32; m];
        let mut position_of = vec![NONE_U32; m];
        let mut lrank = vec![0u32; m];
        let mut diag = vec![0.0; m];
        let mut inv_diag = vec![0.0; m];
        for (s, &(p, k, piv)) in e.pivots.iter().enumerate() {
            let pi = p as usize;
            row_of[k as usize] = p;
            position_of[pi] = k;
            lrank[pi] = s as u32;
            diag[pi] = piv;
            inv_diag[pi] = 1.0 / piv;
        }
        if e.pivots.len() < m {
            let without = |map: &[u32]| (0..m).filter(|&i| map[i] == NONE_U32).collect();
            return Err(Deficiency {
                positions: without(&row_of),
                free_rows: without(&position_of),
            });
        }
        for entry in &mut e.u {
            entry.0 = row_of[entry.0 as usize];
        }
        // Both triangles by pivot row and transposed.
        let both = |entries: &[(u32, f64)], end: &dyn Fn(usize) -> usize| {
            let mut lengths = vec![0u32; m];
            let mut across = vec![0u32; m];
            let mut at = 0;
            for (s, &(p, _, _)) in e.pivots.iter().enumerate() {
                lengths[p as usize] = (end(s) - at) as u32;
                at = end(s);
            }
            for &(i, _) in entries {
                across[i as usize] += 1;
            }
            let mut by_pivot = Lines::with_lengths(&lengths);
            let mut transposed = Lines::with_lengths(&across);
            at = 0;
            for (s, &(p, _, _)) in e.pivots.iter().enumerate() {
                let pi = p as usize;
                for &(i, v) in &entries[at..end(s)] {
                    by_pivot.push(pi, i, v);
                    transposed.push(i as usize, p, v);
                }
                at = end(s);
            }
            (by_pivot, transposed)
        };
        let (lcol, lrow) = both(&e.l, &|s| e.ends[s].0);
        let (urow, ucol) = both(&e.u, &|s| e.ends[s].1);
        let lorder: Vec<u32> = e.pivots.iter().map(|p| p.0).collect();
        Ok(Self {
            order: lorder.clone(),
            rank: lrank.clone(),
            lorder,
            lrank,
            lcol,
            lrow,
            r_heads: Vec::new(),
            r_idx: Vec::new(),
            r_val: Vec::new(),
            diag,
            inv_diag,
            urow,
            ucol,
            row_of,
            position_of,
            updates: 0,
            fresh: e.l.len() + e.u.len() + m,
            added: 0,
            drag: 0,
        })
    }

    /// Column replacements since the factorization.
    pub(crate) fn updates(&self) -> usize {
        self.updates
    }

    /// The non-zeros the updates added to the factors, summed over the updates: what one
    /// triangular solve per update has read beyond the fresh factors.
    pub(crate) fn drag(&self) -> usize {
        self.drag
    }

    /// Renumbers the basis positions: position `k` becomes what was position `old[k]`.
    pub(crate) fn reorder(&mut self, old: &[usize]) {
        self.row_of = old.iter().map(|&k| self.row_of[k]).collect();
        for (k, &p) in self.row_of.iter().enumerate() {
            self.position_of[p as usize] = k as u32;
        }
    }

    /// Non-zeros of the elimination etas, the update etas, and `U` (diagonal included).
    pub(crate) fn nnz(&self) -> usize {
        self.fresh.saturating_add_signed(self.added)
    }

    fn apply_m(&self, w: &mut SparseVec) {
        w.sweep::<false>(
            &self.lorder,
            &self.lrank,
            |p| self.lcol.idx(p),
            |p, x| (x, self.lcol.idx(p), self.lcol.val(p)),
        );
        let mut start = 0;
        for &(row, end) in &self.r_heads {
            let mut s = 0.0;
            for (&i, &mu) in self.r_idx[start..end].iter().zip(&self.r_val[start..end]) {
                s += mu * w.v[i as usize];
            }
            if s != 0.0 {
                w.add(row as usize, -s);
            }
            start = end;
        }
    }

    /// Overwrites `b` (indexed by row) with `x = B^{-1} b` (indexed by basis position).
    pub(crate) fn ftran(&self, b: &mut SparseVec) {
        self.apply_m(b);
        b.sweep::<true>(
            &self.order,
            &self.rank,
            |p| self.ucol.idx(p),
            |p, x| (x * self.inv_diag[p], self.ucol.idx(p), self.ucol.val(p)),
        );
        b.permute(&self.position_of);
    }

    /// Overwrites `c` (indexed by basis position) with `y = B^{-T} c` (indexed by row).
    pub(crate) fn btran(&self, c: &mut SparseVec) {
        c.permute(&self.row_of);
        c.sweep::<false>(
            &self.order,
            &self.rank,
            |p| self.urow.idx(p),
            |p, x| (x * self.inv_diag[p], self.urow.idx(p), self.urow.val(p)),
        );
        let mut idx = self.r_heads.len();
        while idx > 0 {
            idx -= 1;
            let (row, end) = self.r_heads[idx];
            let start = if idx == 0 { 0 } else { self.r_heads[idx - 1].1 };
            let y = c.v[row as usize];
            if y != 0.0 {
                for (&i, &mu) in self.r_idx[start..end].iter().zip(&self.r_val[start..end]) {
                    c.add(i as usize, -mu * y);
                }
            }
        }
        c.sweep::<true>(
            &self.lorder,
            &self.lrank,
            |p| self.lrow.idx(p),
            |p, x| (x, self.lrow.idx(p), self.lrow.val(p)),
        );
    }

    /// Forrest-Tomlin update: basis position `pos` now holds `column`. The spike `M a`
    /// replaces the pivot's column of `U`, the pivot moves to the end of the pivot order, and
    /// its old row is eliminated with one row eta. Returns false when the new diagonal is
    /// below `1e-11` of the spike, in which case the factorization must be rebuilt.
    pub(crate) fn replace(
        &mut self,
        pos: usize,
        column: impl SparseCol,
        w: &mut SparseVec,
    ) -> bool {
        let p32 = self.row_of[pos];
        let p = p32 as usize;
        w.clear();
        column.for_each(|i, v| w.add(i, v));
        self.apply_m(w);
        let before = self.ucol.len(p) + self.urow.len(p);
        let (ucol_start, ucol_len, _) = self.ucol.span[p];
        for idx in ucol_start..ucol_start + ucol_len as usize {
            let t = self.ucol.idx[idx] as usize;
            self.urow.remove(t, p32);
        }
        self.ucol.span[p].1 = 0;
        let mut spike_norm = 0.0_f64;
        let mut d = 0.0;
        w.drain_entries(|i, v| {
            spike_norm = spike_norm.max(v.abs());
            if i == p {
                d += v;
            } else if v != 0.0 {
                self.urow.push(i, p32, v);
                self.ucol.push(p, i as u32, v);
            }
        });
        let (urow_start, urow_len, _) = self.urow.span[p];
        for idx in urow_start..urow_start + urow_len as usize {
            let t = self.urow.idx[idx] as usize;
            let u = self.urow.val[idx];
            self.ucol.remove(t, p32);
            w.add(t, u);
        }
        self.urow.span[p].1 = 0;
        self.order[self.rank[p] as usize] = NONE_U32;
        self.rank[p] = self.order.len() as u32;
        self.order.push(p32);
        // Solves `mu U = old row` over the later pivots; `mu` feeds `p` through the spike.
        w.sweep::<false>(
            &self.order,
            &self.rank,
            |t| if t == p { &[] } else { self.urow.idx(t) },
            |t, x| {
                if t == p {
                    (x, &[], &[])
                } else {
                    (x * self.inv_diag[t], self.urow.idx(t), self.urow.val(t))
                }
            },
        );
        let r_before = self.r_idx.len();
        w.drain_entries(|t, mu| {
            if t == p {
                d += mu;
            } else if mu != 0.0 {
                self.r_idx.push(t as u32);
                self.r_val.push(mu);
            }
        });
        let eta = self.r_idx.len() - r_before;
        if eta > 0 {
            self.r_heads.push((p32, self.r_idx.len()));
        }
        self.added += (self.ucol.len(p) + eta) as isize - before as isize;
        self.drag += self.added.max(0) as usize;
        self.diag[p] = d;
        self.inv_diag[p] = if d != 0.0 { 1.0 / d } else { 0.0 };
        self.updates += 1;
        d.abs() > 1e-11 * spike_norm.max(1e-300)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::simplex::tests::Rng;

    fn dense(m: usize, cols: &[Vec<(usize, f64)>]) -> Vec<f64> {
        let mut a = vec![0.0; m * m];
        for (k, c) in cols.iter().enumerate() {
            for &(i, v) in c {
                a[i * m + k] += v;
            }
        }
        a
    }

    fn check_solves(f: &BasisFactor, m: usize, cols: &[Vec<(usize, f64)>], rng: &mut Rng) {
        let a = dense(m, cols);
        let b: Vec<f64> = (0..m).map(|_| rng.range(-2.0, 2.0)).collect();
        let load = |b: &[f64]| {
            let mut w = SparseVec::new(m);
            for (i, &v) in b.iter().enumerate() {
                w.add(i, v);
            }
            w
        };
        let mut x = load(&b);
        f.ftran(&mut x);
        let x = x.v;
        for i in 0..m {
            let ax: f64 = (0..m).map(|k| a[i * m + k] * x[k]).sum();
            assert!((ax - b[i]).abs() < 1e-9, "ftran row {i}: {ax} vs {}", b[i]);
        }
        let mut y = load(&b);
        f.btran(&mut y);
        let y = y.v;
        for k in 0..m {
            let aty: f64 = (0..m).map(|i| a[i * m + k] * y[i]).sum();
            assert!(
                (aty - b[k]).abs() < 1e-9,
                "btran col {k}: {aty} vs {}",
                b[k]
            );
        }
    }

    fn random_col(rng: &mut Rng, m: usize, k: usize) -> Vec<(usize, f64)> {
        // A strong diagonal keeps the random bases well conditioned.
        let mut col = vec![(
            k,
            rng.range(2.0, 4.0) * if rng.unif() < 0.5 { -1.0 } else { 1.0 },
        )];
        for i in 0..m {
            if i != k && rng.unif() < 0.25 {
                col.push((i, rng.range(-1.0, 1.0)));
            }
        }
        col
    }

    #[test]
    fn ftran_and_btran_invert_random_sparse_bases_through_forrest_tomlin_updates() {
        let mut rng = Rng::new(0x0005_eed1_u64);
        for trial in 0..40 {
            let m = 2 + (trial % 13);
            let mut cols: Vec<Vec<(usize, f64)>> =
                (0..m).map(|k| random_col(&mut rng, m, k)).collect();
            let mut perm: Vec<usize> = (0..m).collect();
            for i in (1..m).rev() {
                perm.swap(i, rng.int(0, i as i64) as usize);
            }
            let cols_p: Vec<Vec<(usize, f64)>> = perm.iter().map(|&k| cols[k].clone()).collect();
            cols = cols_p;
            let mut f = BasisFactor::factor(m, &cols).unwrap();
            let mut work = SparseVec::new(m);
            check_solves(&f, m, &cols, &mut rng);
            for _ in 0..30 {
                let pos = rng.int(0, m as i64 - 1) as usize;
                let new_col = random_col(&mut rng, m, perm[pos]);
                if f.replace(pos, new_col.as_slice(), &mut work) {
                    cols[pos] = new_col;
                    check_solves(&f, m, &cols, &mut rng);
                } else {
                    cols[pos] = new_col;
                    match BasisFactor::factor(m, &cols) {
                        Ok(g) => f = g,
                        Err(_) => break,
                    }
                }
            }
        }
    }

    #[test]
    fn markowitz_order_avoids_fill_on_an_arrowhead() {
        // Dense first row and column: pivoting on (0, 0) first would fill the whole matrix.
        let m = 40;
        let cols: Vec<Vec<(usize, f64)>> = (0..m)
            .map(|k| {
                if k == 0 {
                    (0..m)
                        .map(|i| (i, if i == 0 { 4.0 } else { 1.0 }))
                        .collect()
                } else {
                    vec![(0, 1.0), (k, 4.0)]
                }
            })
            .collect();
        let f = BasisFactor::factor(m, &cols).unwrap();
        assert!(f.nnz() <= 3 * m, "fill-in: {} non-zeros", f.nnz());
        let mut rng = Rng::new(3);
        check_solves(&f, m, &cols, &mut rng);
    }

    /// Basis of a scheduling LP in shape: logicals, two-entry precedence columns and a few
    /// columns that cross dense capacity rows, with the rows and columns shuffled.
    fn scheduling_basis(rng: &mut Rng, m: usize) -> Vec<Vec<(usize, f64)>> {
        let mut shuffled = || {
            let mut v: Vec<usize> = (0..m).collect();
            for i in (1..m).rev() {
                v.swap(i, rng.int(0, i as i64) as usize);
            }
            v
        };
        let (rows, order) = (shuffled(), shuffled());
        order
            .iter()
            .map(|&k| {
                let mut col = vec![(k, rng.range(0.5, 2.0))];
                for _ in 0..rng.int(0, 3) {
                    // Mostly towards later rows, so a triangular part is left to peel.
                    let i = if rng.unif() < 0.9 {
                        rng.int(k as i64, m as i64 - 1) as usize
                    } else {
                        rng.int(0, m as i64 - 1) as usize
                    };
                    col.push((i, rng.range(-2.0, 2.0)));
                }
                for dense in 0..4.min(m) {
                    if rng.unif() < 0.3 {
                        col.push((dense, rng.range(0.1, 5.0)));
                    }
                }
                col.sort_by_key(|e| e.0);
                col.dedup_by_key(|e| e.0);
                col.into_iter().map(|(i, v)| (rows[i], v)).collect()
            })
            .collect()
    }

    /// Largest residual of both solves over a random right-hand side, relative to the
    /// solution and the matrix (a backward error, so it holds on near-singular bases too).
    fn backward_error(f: &BasisFactor, cols: &[Vec<(usize, f64)>], rng: &mut Rng) -> f64 {
        let m = cols.len();
        let b: Vec<f64> = (0..m).map(|_| rng.range(-2.0, 2.0)).collect();
        let solve = |transposed: bool| {
            let mut w = SparseVec::new(m);
            for (i, &v) in b.iter().enumerate() {
                w.add(i, v);
            }
            if transposed {
                f.btran(&mut w);
            } else {
                f.ftran(&mut w);
            }
            let outside = (0..m).filter(|i| !w.nz.contains(i)).all(|i| w.v[i] == 0.0);
            assert!(outside, "a non-zero is missing from the index list");
            w.v
        };
        let (x, y) = (solve(false), solve(true));
        let mut ax = b.iter().map(|v| -v).collect::<Vec<f64>>();
        let mut worst = 0.0_f64;
        for (k, col) in cols.iter().enumerate() {
            let mut aty = -b[k];
            for &(i, v) in col {
                ax[i] += v * x[k];
                aty += v * y[i];
            }
            worst = worst.max(aty.abs() / (1.0 + y.iter().fold(0.0_f64, |a, v| a.max(v.abs()))));
        }
        let xmax = x.iter().fold(0.0_f64, |a, v| a.max(v.abs()));
        ax.iter().fold(worst, |a, v| a.max(v.abs() / (1.0 + xmax)))
    }

    #[test]
    fn residuals_stay_small_on_scheduling_bases_through_long_update_runs() {
        let mut rng = Rng::new(0x5c4e_d01e);
        let (mut factored, mut updated) = (0, 0);
        for trial in 0..60 {
            let m = 20 + 7 * trial;
            let mut cols = scheduling_basis(&mut rng, m);
            let Ok(mut f) = BasisFactor::factor(m, &cols) else {
                continue;
            };
            let mut work = SparseVec::new(m);
            factored += 1;
            let err = backward_error(&f, &cols, &mut rng);
            assert!(err < 1e-9, "trial {trial}: backward error {err}");
            for step in 0..200 {
                let pos = rng.int(0, m as i64 - 1) as usize;
                let donor = scheduling_basis(&mut rng, m);
                let before = f.clone();
                if !f.replace(pos, donor[pos].as_slice(), &mut work) {
                    f = before;
                    continue;
                }
                // The simplex refuses an unstable pivot; here the bound plays that part.
                let mut spike = SparseVec::new(m);
                donor[pos].iter().for_each(|&(i, v)| spike.add(i, v));
                before.ftran(&mut spike);
                let largest = spike.v.iter().fold(0.0_f64, |a, v| a.max(v.abs()));
                if spike.v[pos].abs() < 0.05 * largest {
                    f = before;
                    continue;
                }
                cols[pos] = donor[pos].clone();
                updated += 1;
                if step % 20 == 0 {
                    let err = backward_error(&f, &cols, &mut rng);
                    assert!(
                        err < 1e-7,
                        "trial {trial} step {step}: backward error {err}"
                    );
                }
            }
        }
        assert!(factored > 30 && updated > 1500, "{factored} {updated}");
    }

    #[test]
    fn near_singular_bases_solve_with_a_small_backward_error_or_are_reported() {
        let mut rng = Rng::new(77);
        let (mut solved, mut reported) = (0, 0);
        for trial in 0..300 {
            let m = 5 + trial % 60;
            let mut cols: Vec<Vec<(usize, f64)>> =
                (0..m).map(|k| random_col(&mut rng, m, k)).collect();
            // One column becomes another one plus a disturbance from 1e-1 down to 1e-16.
            let (a, b) = (trial % m, (trial + 1) % m);
            let shift = 10.0_f64.powi(-1 - (trial as i32 % 16));
            cols[a] = cols[b].clone();
            match cols[a].iter_mut().find(|e| e.0 == a) {
                Some(e) => e.1 += shift,
                None => cols[a].push((a, shift)),
            }
            match BasisFactor::factor(m, &cols) {
                Ok(f) => {
                    solved += 1;
                    let err = backward_error(&f, &cols, &mut rng);
                    assert!(err < 1e-9, "trial {trial}: backward error {err}");
                }
                Err(d) => {
                    reported += 1;
                    assert!(shift < 1e-9, "trial {trial}: reported at {shift}");
                    assert_eq!(d.positions.len(), d.free_rows.len());
                }
            }
        }
        assert!(solved > 100 && reported > 20, "{solved} {reported}");
    }

    #[test]
    fn logicals_of_the_free_rows_repair_a_deficient_basis() {
        let mut rng = Rng::new(5150);
        for trial in 0..100 {
            let m = 10 + trial;
            let mut cols = scheduling_basis(&mut rng, m);
            for _ in 0..1 + trial % 5 {
                let a = rng.int(0, m as i64 - 1) as usize;
                let b = rng.int(0, m as i64 - 1) as usize;
                cols[a] = if rng.unif() < 0.3 {
                    Vec::new()
                } else {
                    cols[b].iter().map(|&(i, v)| (i, 2.0 * v)).collect()
                };
            }
            let Err(d) = BasisFactor::factor(m, &cols) else {
                continue;
            };
            for (&k, &row) in d.positions.iter().zip(&d.free_rows) {
                cols[k] = vec![(row, -1.0)];
            }
            let f = BasisFactor::factor(m, &cols).expect("repaired");
            let err = backward_error(&f, &cols, &mut rng);
            assert!(err < 1e-7, "trial {trial}: backward error {err}");
        }
    }

    /// Peeling orders a triangular basis without fill at a cost linear in its non-zeros; a
    /// search over all columns at each pivot would not finish this size in a test run.
    #[test]
    fn a_large_permuted_triangular_basis_factorizes_without_fill() {
        let m = 200_000;
        let mut rng = Rng::new(11);
        let mut rows: Vec<usize> = (0..m).collect();
        for i in (1..m).rev() {
            rows.swap(i, rng.int(0, i as i64) as usize);
        }
        let cols: Vec<Vec<(usize, f64)>> = (0..m)
            .map(|k| {
                let mut col = vec![(rows[k], 1.0)];
                if k + 1 < m {
                    col.push((rows[k + 1], -0.5));
                }
                col
            })
            .collect();
        let f = BasisFactor::factor(m, &cols).unwrap();
        assert_eq!(f.nnz(), 2 * m - 1);
    }

    #[test]
    fn dependent_columns_are_reported() {
        let cols = vec![vec![(0, 1.0), (1, 1.0)], vec![(0, 2.0), (1, 2.0)]];
        let d = BasisFactor::factor(2, &cols).unwrap_err();
        assert_eq!(d.positions.len(), 1);
        assert_eq!(d.free_rows.len(), 1);
    }

    #[test]
    fn hyper_sparse_dfs_and_dense_bitset_solves_agree() {
        let mut rng = Rng::new(9001);
        let m = 200;
        let cols = scheduling_basis(&mut rng, m);
        let f = BasisFactor::factor(m, &cols).unwrap();
        // Single-entry RHS hits the Gilbert-Peierls DFS path (1 < m / 20 = 10).
        for pos in [0, 37, 113, 199] {
            let mut b = SparseVec::new(m);
            b.add(pos, 1.0);
            b.add(pos, 2.0); // duplicate add must deduplicate nz
            assert_eq!(b.nz.len(), 1);
            f.ftran(&mut b);
            // Verify B x = 3 e_pos.
            let mut ax = vec![0.0; m];
            for (k, col) in cols.iter().enumerate() {
                for &(i, v) in col {
                    ax[i] += v * b.v[k];
                }
            }
            for i in 0..m {
                let want = if i == pos { 3.0 } else { 0.0 };
                assert!((ax[i] - want).abs() < 1e-9, "row {i}: {} vs {want}", ax[i]);
            }
            let mut c = SparseVec::new(m);
            c.add(pos, 1.0);
            f.btran(&mut c);
            for (k, col) in cols.iter().enumerate() {
                let aty: f64 = col.iter().map(|&(i, v)| v * c.v[i]).sum();
                let want = if k == pos { 1.0 } else { 0.0 };
                assert!((aty - want).abs() < 1e-9, "col {k}: {aty} vs {want}");
            }
        }
    }
}
