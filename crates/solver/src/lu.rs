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

/// A vector of length `m` with a list of its non-zeros.
#[derive(Clone, Debug)]
pub(crate) struct SparseVec {
    /// Zero outside `nz`.
    pub(crate) v: Vec<f64>,
    /// Indices that may be non-zero. An index can repeat in a right-hand side, never in the
    /// result of a solve.
    pub(crate) nz: Vec<usize>,
    /// Pivots still to visit in a solve, one bit per place in the pivot order. Empty
    /// between solves.
    pending: Vec<u64>,
    /// Target of the permutation between rows and basis positions, zero between solves.
    spare: Vec<f64>,
}

impl SparseVec {
    pub(crate) fn new(m: usize) -> Self {
        Self {
            v: vec![0.0; m],
            nz: Vec::new(),
            pending: Vec::new(),
            spare: vec![0.0; m],
        }
    }

    pub(crate) fn clear(&mut self) {
        for i in self.nz.drain(..) {
            self.v[i] = 0.0;
        }
    }

    pub(crate) fn add(&mut self, i: usize, v: f64) {
        self.v[i] += v;
        self.nz.push(i);
    }

    /// Moves entry `i` to `to[i]`.
    fn permute(&mut self, to: &[usize]) {
        for i in &mut self.nz {
            let x = std::mem::take(&mut self.v[*i]);
            *i = to[*i];
            if x != 0.0 {
                self.spare[*i] = x;
            }
        }
        std::mem::swap(&mut self.v, &mut self.spare);
    }

    /// Visits the non-zeros by increasing place `rank` in `order`, or by decreasing place
    /// when `REV`. `visit(row, x)` returns the final value of the entry and the entries
    /// `(i, a)` it feeds as `v[i] -= a * value`, all of which lie further on.
    fn sweep<'e, const REV: bool>(
        &mut self,
        order: &[usize],
        rank: &[usize],
        visit: impl Fn(usize, f64) -> (f64, &'e [(usize, f64)]),
    ) {
        let words = order.len() / 64 + 1;
        if self.pending.len() < words {
            self.pending.resize(words, 0);
        }
        for &i in &self.nz {
            self.pending[rank[i] / 64] |= 1 << (rank[i] % 64);
        }
        self.nz.clear();
        for step in 0..words {
            let w = if REV { words - 1 - step } else { step };
            while self.pending[w] != 0 {
                let bit = if REV {
                    63 - self.pending[w].leading_zeros() as usize
                } else {
                    self.pending[w].trailing_zeros() as usize
                };
                self.pending[w] &= !(1 << bit);
                let i = order[w * 64 + bit];
                if self.v[i] == 0.0 {
                    continue;
                }
                let (x, feeds) = visit(i, self.v[i]);
                self.v[i] = x;
                self.nz.push(i);
                for &(t, a) in feeds {
                    self.v[t] -= a * x;
                    self.pending[rank[t] / 64] |= 1 << (rank[t] % 64);
                }
            }
        }
    }
}

/// Sparse lines (rows or columns) in one array, each with room to grow.
#[derive(Clone, Debug, Default)]
struct Lines {
    /// Start, length and capacity of each line.
    span: Vec<(usize, usize, usize)>,
    data: Vec<(usize, f64)>,
}

impl Lines {
    /// Lines of the given lengths, to be filled with [`Self::push`].
    fn with_lengths(lengths: &[usize]) -> Self {
        let mut at = 0;
        let span = lengths
            .iter()
            .map(|&n| {
                at += n;
                (at - n, 0, n)
            })
            .collect();
        Self {
            span,
            data: vec![(0, 0.0); at],
        }
    }

    fn line(&self, i: usize) -> &[(usize, f64)] {
        let (start, len, _) = self.span[i];
        &self.data[start..start + len]
    }

    fn push(&mut self, i: usize, entry: (usize, f64)) {
        let (start, len, cap) = self.span[i];
        if len == cap {
            let room = 2 * len + 4;
            let to = self.data.len();
            self.data.extend_from_within(start..start + len);
            self.data.resize(to + room, (0, 0.0));
            self.span[i] = (to, len, room);
        }
        let (start, len, _) = &mut self.span[i];
        self.data[*start + *len] = entry;
        *len += 1;
    }

    /// Removes the entry of line `i` with index `t`.
    fn remove(&mut self, i: usize, t: usize) {
        let (start, len, _) = &mut self.span[i];
        let line = &mut self.data[*start..*start + *len];
        if let Some(at) = line.iter().position(|e| e.0 == t) {
            line.swap(at, *len - 1);
            *len -= 1;
        }
    }
}

#[derive(Clone, Debug)]
pub(crate) struct BasisFactor {
    /// Pivot row of each elimination step, and its inverse.
    lorder: Vec<usize>,
    lrank: Vec<usize>,
    /// `w[i] -= l_i * w[p]` for each entry `(i, l_i)` of line `p`, and the transpose.
    lcol: Lines,
    lrow: Lines,
    /// Row etas in order of application, `w[row] -= sum mu_i * w[i]`: the row, and the end of
    /// its entries `(i, mu_i)` in `r`.
    r_heads: Vec<(usize, usize)>,
    r: Vec<(usize, f64)>,
    diag: Vec<f64>,
    urow: Lines,
    ucol: Lines,
    /// Rows in pivot order, [`NONE`] where an update moved a row to the end, and the place of
    /// each row.
    order: Vec<usize>,
    rank: Vec<usize>,
    row_of: Vec<usize>,
    position_of: Vec<usize>,
    updates: usize,
    /// Non-zeros of the fresh factors, diagonal included, and how many the updates added.
    fresh: usize,
    added: isize,
    drag: usize,
    work: SparseVec,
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
}

impl Buckets {
    fn new(m: usize) -> Self {
        Self {
            count: vec![NONE; m],
            head: vec![NONE; m + 1],
            next: vec![NONE; m],
            prev: vec![NONE; m],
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
    }

    fn lines(&self, c: usize) -> impl Iterator<Item = usize> {
        let line = |i: usize| (i != NONE).then_some(i);
        std::iter::successors(line(self.head[c]), move |&i| line(self.next[i]))
    }
}

/// Transposes `n` sparse columns over `m` rows into CSR `(row_start, by_row)`.
pub(crate) fn transpose_csc<'a>(
    m: usize,
    n: usize,
    col: impl Fn(usize) -> &'a [(usize, f64)],
) -> (Vec<usize>, Vec<(usize, f64)>) {
    let mut start = vec![0usize; m + 1];
    for j in 0..n {
        for &(i, _) in col(j) {
            start[i + 1] += 1;
        }
    }
    for i in 0..m {
        start[i + 1] += start[i];
    }
    let mut at = start.clone();
    let mut by_row = vec![(0usize, 0.0_f64); start[m]];
    for j in 0..n {
        for &(i, v) in col(j) {
            by_row[at[i]] = (j, v);
            at[i] += 1;
        }
    }
    (start, by_row)
}

fn largest(col: &[(usize, f64)]) -> f64 {
    col.iter().fold(0.0_f64, |a, &(_, v)| a.max(v.abs()))
}

/// State of one factorization while it looks for pivots.
struct Elimination {
    m: usize,
    /// Row, column and value of each pivot.
    pivots: Vec<(usize, usize, f64)>,
    /// Entries `(row, multiplier)` of `L` and `(column, value)` of `U`, pivot after pivot, and
    /// where each pivot ends in them.
    l: Vec<(usize, f64)>,
    u: Vec<(usize, f64)>,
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
        self.pivots.push((p, k, piv));
        self.ends.push((self.l.len(), self.u.len()));
        self.col_active[k] = false;
        self.row_active[p] = false;
    }

    /// Takes every column with a single active entry, then every row with a single active
    /// entry that passes the threshold. Neither changes the value of any other entry, so
    /// this works on the basis columns in place and its cost is linear in their non-zeros.
    fn peel<C: AsRef<[(usize, f64)]>>(&mut self, columns: &[C]) {
        let m = self.m;
        let (start, by_row) = transpose_csc(m, m, |k| columns[k].as_ref());
        let mut ccount: Vec<usize> = columns.iter().map(|c| c.as_ref().len()).collect();

        let mut queue: Vec<usize> = (0..m).filter(|&k| ccount[k] == 1).collect();
        let mut next = 0;
        while next < queue.len() {
            let k = queue[next];
            next += 1;
            let entry = columns[k].as_ref().iter().find(|e| self.row_active[e.0]);
            let Some(&(p, piv)) = entry else {
                continue;
            };
            if piv.abs() <= DEPENDENT * self.norm[k] {
                continue;
            }
            for &(j, u) in &by_row[start[p]..start[p + 1]] {
                if j != k && self.col_active[j] {
                    self.u.push((j, u));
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
                for &(i, _) in col.as_ref() {
                    rcount[i] += 1;
                }
            }
        }
        queue.clear();
        queue.extend((0..m).filter(|&i| self.row_active[i] && rcount[i] == 1));
        next = 0;
        while next < queue.len() {
            let p = queue[next];
            next += 1;
            let entry = by_row[start[p]..start[p + 1]]
                .iter()
                .find(|e| self.col_active[e.0]);
            let Some(&(k, piv)) = entry else {
                continue;
            };
            let col = columns[k].as_ref();
            let cmax = col
                .iter()
                .filter(|e| self.row_active[e.0])
                .fold(0.0_f64, |a, &(_, v)| a.max(v.abs()));
            if piv.abs() < U_TOL * cmax || cmax <= DEPENDENT * self.norm[k] {
                continue;
            }
            for &(i, v) in col {
                if i != p && self.row_active[i] {
                    self.l.push((i, v / piv));
                    rcount[i] -= 1;
                    if rcount[i] == 1 {
                        queue.push(i);
                    }
                }
            }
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
    fn eliminate<C: AsRef<[(usize, f64)]>>(&mut self, columns: &[C]) {
        let m = self.m;
        let mut left = self.col_active.iter().filter(|&&a| a).count();
        if left == 0 {
            return;
        }
        let mut colv: Vec<Vec<(usize, f64)>> = vec![Vec::new(); m];
        let mut cmax = vec![0.0_f64; m];
        // May name columns that left the row or the active matrix, and a column twice.
        let mut pattern: Vec<Vec<usize>> = vec![Vec::new(); m];
        let mut rcount = vec![0usize; m];
        let mut cols = Buckets::new(m);
        let mut rows = Buckets::new(m);
        for k in 0..m {
            if !self.col_active[k] {
                continue;
            }
            let active = columns[k].as_ref().iter().copied();
            let col: Vec<_> = active.filter(|e| self.row_active[e.0]).collect();
            cmax[k] = largest(&col);
            if cmax[k] <= DEPENDENT * self.norm[k] {
                self.col_active[k] = false;
                left -= 1;
                continue;
            }
            for &(i, _) in &col {
                pattern[i].push(k);
                rcount[i] += 1;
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
            'search: for c in 1..=m {
                if lowest <= (c - 1) * (c - 1) {
                    break;
                }
                for k in cols.lines(c) {
                    for &(i, v) in &colv[k] {
                        lowest = offer((rcount[i] - 1) * (c - 1), k, i, v);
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
                    for &k in pattern[i].iter().filter(|&&k| self.col_active[k]) {
                        if let Some(&(_, v)) = colv[k].iter().find(|e| e.0 == i) {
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
            for &(i, v) in &colv[k] {
                if i != p {
                    self.l.push((i, v / piv));
                    rcount[i] -= 1;
                }
            }
            cols.unlink(k);
            rows.unlink(p);
            self.col_active[k] = false;
            left -= 1;
            let mut touched = std::mem::take(&mut pattern[p]);
            touched.sort_unstable();
            touched.dedup();
            for j in touched {
                if !self.col_active[j] {
                    continue;
                }
                let col = &mut colv[j];
                let Some(pos) = col.iter().position(|e| e.0 == p) else {
                    continue;
                };
                let u = col.swap_remove(pos).1;
                self.u.push((j, u));
                for (idx, &(i, _)) in col.iter().enumerate() {
                    mark[i] = idx;
                }
                for &(i, l) in &self.l[first..] {
                    if mark[i] != NONE {
                        col[mark[i]].1 -= l * u;
                    } else {
                        col.push((i, -l * u));
                        pattern[i].push(j);
                        rcount[i] += 1;
                    }
                }
                for &(i, _) in col.iter() {
                    mark[i] = NONE;
                }
                col.retain(|&(i, v)| {
                    if v == 0.0 {
                        rcount[i] -= 1;
                    }
                    v != 0.0
                });
                cmax[j] = largest(col);
                if cmax[j] <= DEPENDENT * self.norm[j] {
                    self.col_active[j] = false;
                    left -= 1;
                    cols.unlink(j);
                    for &(i, _) in col.iter() {
                        rcount[i] -= 1;
                        rows.set(i, rcount[i]);
                    }
                } else {
                    cols.set(j, col.len());
                }
            }
            for &(i, _) in &self.l[first..] {
                rows.set(i, rcount[i]);
            }
            self.pivot(p, k, piv);
        }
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
    pub(crate) fn factor<C: AsRef<[(usize, f64)]>>(
        m: usize,
        columns: &[C],
    ) -> Result<Self, Deficiency> {
        let mut e = Elimination {
            m,
            pivots: Vec::with_capacity(m),
            l: Vec::new(),
            u: Vec::new(),
            ends: Vec::with_capacity(m),
            norm: columns.iter().map(|c| largest(c.as_ref())).collect(),
            col_active: vec![true; m],
            row_active: vec![true; m],
        };
        e.peel(columns);
        e.eliminate(columns);
        let mut row_of = vec![NONE; m];
        let mut position_of = vec![NONE; m];
        let mut lrank = vec![0; m];
        let mut diag = vec![0.0; m];
        for (s, &(p, k, piv)) in e.pivots.iter().enumerate() {
            row_of[k] = p;
            position_of[p] = k;
            lrank[p] = s;
            diag[p] = piv;
        }
        if e.pivots.len() < m {
            let without = |map: &[usize]| (0..m).filter(|&i| map[i] == NONE).collect();
            return Err(Deficiency {
                positions: without(&row_of),
                free_rows: without(&position_of),
            });
        }
        for entry in &mut e.u {
            entry.0 = row_of[entry.0];
        }
        // Both triangles by pivot row and transposed.
        let both = |entries: &[(usize, f64)], end: &dyn Fn(usize) -> usize| {
            let mut lengths = vec![0usize; m];
            let mut across = vec![0usize; m];
            let mut at = 0;
            for (s, &(p, _, _)) in e.pivots.iter().enumerate() {
                lengths[p] = end(s) - at;
                at = end(s);
            }
            for &(i, _) in entries {
                across[i] += 1;
            }
            let mut by_pivot = Lines::with_lengths(&lengths);
            let mut transposed = Lines::with_lengths(&across);
            at = 0;
            for (s, &(p, _, _)) in e.pivots.iter().enumerate() {
                for &(i, v) in &entries[at..end(s)] {
                    by_pivot.push(p, (i, v));
                    transposed.push(i, (p, v));
                }
                at = end(s);
            }
            (by_pivot, transposed)
        };
        let (lcol, lrow) = both(&e.l, &|s| e.ends[s].0);
        let (urow, ucol) = both(&e.u, &|s| e.ends[s].1);
        let lorder: Vec<usize> = e.pivots.iter().map(|p| p.0).collect();
        Ok(Self {
            order: lorder.clone(),
            rank: lrank.clone(),
            lorder,
            lrank,
            lcol,
            lrow,
            r_heads: Vec::new(),
            r: Vec::new(),
            diag,
            urow,
            ucol,
            row_of,
            position_of,
            updates: 0,
            fresh: e.l.len() + e.u.len() + m,
            added: 0,
            drag: 0,
            work: SparseVec::new(m),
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
            self.position_of[p] = k;
        }
    }

    /// Non-zeros of the elimination etas, the update etas, and `U` (diagonal included).
    pub(crate) fn nnz(&self) -> usize {
        self.fresh.saturating_add_signed(self.added)
    }

    /// Row and entries of update eta `e`.
    fn row_eta(&self, e: usize) -> (usize, &[(usize, f64)]) {
        let start = if e == 0 { 0 } else { self.r_heads[e - 1].1 };
        let (row, end) = self.r_heads[e];
        (row, &self.r[start..end])
    }

    fn apply_m(&self, w: &mut SparseVec) {
        w.sweep::<false>(&self.lorder, &self.lrank, |p, x| (x, self.lcol.line(p)));
        for e in 0..self.r_heads.len() {
            let (row, entries) = self.row_eta(e);
            let s: f64 = entries.iter().map(|&(i, mu)| mu * w.v[i]).sum();
            if s != 0.0 {
                w.add(row, -s);
            }
        }
    }

    /// Overwrites `b` (indexed by row) with `x = B^{-1} b` (indexed by basis position).
    pub(crate) fn ftran(&self, b: &mut SparseVec) {
        self.apply_m(b);
        b.sweep::<true>(&self.order, &self.rank, |p, x| {
            (x / self.diag[p], self.ucol.line(p))
        });
        b.permute(&self.position_of);
    }

    /// Overwrites `c` (indexed by basis position) with `y = B^{-T} c` (indexed by row).
    pub(crate) fn btran(&self, c: &mut SparseVec) {
        c.permute(&self.row_of);
        c.sweep::<false>(&self.order, &self.rank, |p, x| {
            (x / self.diag[p], self.urow.line(p))
        });
        for e in (0..self.r_heads.len()).rev() {
            let (row, entries) = self.row_eta(e);
            let y = c.v[row];
            if y != 0.0 {
                for &(i, mu) in entries {
                    c.add(i, -mu * y);
                }
            }
        }
        c.sweep::<true>(&self.lorder, &self.lrank, |p, x| (x, self.lrow.line(p)));
    }

    /// Forrest-Tomlin update: basis position `pos` now holds `column`. The spike `M a`
    /// replaces the pivot's column of `U`, the pivot moves to the end of the pivot order, and
    /// its old row is eliminated with one row eta. Returns false when the new diagonal is
    /// below `1e-11` of the spike, in which case the factorization must be rebuilt.
    pub(crate) fn replace(&mut self, pos: usize, column: &[(usize, f64)]) -> bool {
        let p = self.row_of[pos];
        let mut w = std::mem::replace(&mut self.work, SparseVec::new(0));
        for &(i, v) in column {
            w.add(i, v);
        }
        self.apply_m(&mut w);
        let before = self.ucol.line(p).len() + self.urow.line(p).len();
        for &(t, _) in self.ucol.line(p) {
            self.urow.remove(t, p);
        }
        self.ucol.span[p].1 = 0;
        let mut spike_norm = 0.0_f64;
        let mut d = 0.0;
        // An update eta can name a row twice: taking the value leaves zero for the second.
        for i in w.nz.drain(..) {
            let v = std::mem::take(&mut w.v[i]);
            spike_norm = spike_norm.max(v.abs());
            if i == p {
                d += v;
            } else if v != 0.0 {
                self.urow.push(i, (p, v));
                self.ucol.push(p, (i, v));
            }
        }
        for &(t, u) in self.urow.line(p) {
            self.ucol.remove(t, p);
            w.add(t, u);
        }
        self.urow.span[p].1 = 0;
        self.order[self.rank[p]] = NONE;
        self.rank[p] = self.order.len();
        self.order.push(p);
        // Solves `mu U = old row` over the later pivots; `mu` feeds `p` through the spike.
        w.sweep::<false>(&self.order, &self.rank, |t, x| {
            if t == p {
                (x, &[])
            } else {
                (x / self.diag[t], self.urow.line(t))
            }
        });
        for t in w.nz.drain(..) {
            let mu = std::mem::take(&mut w.v[t]);
            if t == p {
                d += mu;
            } else {
                self.r.push((t, mu));
            }
        }
        let eta = self.r.len() - self.r_heads.last().map_or(0, |h| h.1);
        if eta > 0 {
            self.r_heads.push((p, self.r.len()));
        }
        self.added += (self.ucol.line(p).len() + eta) as isize - before as isize;
        self.drag += self.added.max(0) as usize;
        self.work = w;
        self.diag[p] = d;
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
            check_solves(&f, m, &cols, &mut rng);
            for _ in 0..30 {
                let pos = rng.int(0, m as i64 - 1) as usize;
                let new_col = random_col(&mut rng, m, perm[pos]);
                if f.replace(pos, &new_col) {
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
            factored += 1;
            let err = backward_error(&f, &cols, &mut rng);
            assert!(err < 1e-9, "trial {trial}: backward error {err}");
            for step in 0..200 {
                let pos = rng.int(0, m as i64 - 1) as usize;
                let donor = scheduling_basis(&mut rng, m);
                let before = f.clone();
                if !f.replace(pos, &donor[pos]) {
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
}
