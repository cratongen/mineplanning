//! Sparse LU factorization of a simplex basis: Markowitz pivot order with threshold
//! pivoting, then Forrest-Tomlin updates when a basis column is replaced.
//!
//! The factorization keeps `M B = U`, where `M` applies the column etas of the
//! elimination (`L`) and then the row etas of the updates (`R`), and `U` is upper
//! triangular in a pivot order of steps. Step `s` pivots on row `prow[s]` and basis
//! position `pcol[s]`; `urow[s]` holds its off-diagonal entries `(step, value)`, each in a
//! step later in the order.

/// Threshold of the Markowitz search: a pivot is at least this fraction of the largest
/// active entry of its column, which bounds the growth of the factors.
pub(crate) const U_TOL: f64 = 0.1;

/// `w[i] -= l_i * w[row]` for each `(i, l_i)`.
#[derive(Clone, Debug)]
struct ColEta {
    row: usize,
    entries: Vec<(usize, f64)>,
}

/// `w[row] -= sum mu_i * w[i]` over `(i, mu_i)`.
#[derive(Clone, Debug)]
struct RowEta {
    row: usize,
    entries: Vec<(usize, f64)>,
}

#[derive(Clone, Debug)]
pub(crate) struct BasisFactor {
    m: usize,
    l: Vec<ColEta>,
    r: Vec<RowEta>,
    prow: Vec<usize>,
    pcol: Vec<usize>,
    diag: Vec<f64>,
    urow: Vec<Vec<(usize, f64)>>,
    order: Vec<usize>,
    rank: Vec<usize>,
    step_of_row: Vec<usize>,
    step_of_col: Vec<usize>,
    updates: usize,
}

/// Basis positions that have no pivot and rows that no position claimed.
#[derive(Clone, Debug)]
pub(crate) struct Deficiency {
    pub positions: Vec<usize>,
    pub free_rows: Vec<usize>,
}

impl BasisFactor {
    /// Factorizes the basis whose column `k` is `columns[k]` (sparse `(row, value)`).
    ///
    /// Each step takes, among the active entries at least [`U_TOL`] times the largest
    /// active entry of their column, the one with the smallest Markowitz count
    /// `(r_i - 1)(c_k - 1)`; ties go to the larger relative magnitude, then the smaller
    /// column and row. A column whose active entries all fall below `1e-11` of its
    /// original largest entry is dependent and reported in the [`Deficiency`].
    pub(crate) fn factor(m: usize, columns: &[Vec<(usize, f64)>]) -> Result<Self, Deficiency> {
        let mut colv: Vec<Vec<(usize, f64)>> = Vec::with_capacity(m);
        let mut col_norm = vec![0.0_f64; m];
        let mut dense = vec![0.0_f64; m];
        let mut seen = vec![false; m];
        for (k, col) in columns.iter().enumerate() {
            let mut rows = Vec::new();
            for &(i, v) in col {
                if !seen[i] {
                    seen[i] = true;
                    rows.push(i);
                }
                dense[i] += v;
            }
            rows.sort_unstable();
            let mut out = Vec::with_capacity(rows.len());
            for i in rows {
                if dense[i] != 0.0 {
                    out.push((i, dense[i]));
                    col_norm[k] = col_norm[k].max(dense[i].abs());
                }
                dense[i] = 0.0;
                seen[i] = false;
            }
            colv.push(out);
        }
        let mut row_pat: Vec<Vec<usize>> = vec![Vec::new(); m];
        let mut rcount = vec![0usize; m];
        for (k, col) in colv.iter().enumerate() {
            for &(i, _) in col {
                row_pat[i].push(k);
                rcount[i] += 1;
            }
        }
        let mut col_active = vec![true; m];
        let mut row_active = vec![true; m];
        let mut deficient = Vec::new();
        let mut mark = vec![usize::MAX; m];
        let mut f = Self {
            m,
            l: Vec::with_capacity(m),
            r: Vec::new(),
            prow: Vec::with_capacity(m),
            pcol: Vec::with_capacity(m),
            diag: Vec::with_capacity(m),
            urow: Vec::with_capacity(m),
            order: Vec::with_capacity(m),
            rank: Vec::new(),
            step_of_row: vec![usize::MAX; m],
            step_of_col: vec![usize::MAX; m],
            updates: 0,
        };
        let mut urow_by_col: Vec<Vec<(usize, f64)>> = Vec::with_capacity(m);
        loop {
            // (markowitz count, relative magnitude, column, row)
            let mut best: Option<(usize, f64, usize, usize)> = None;
            for k in 0..m {
                if !col_active[k] {
                    continue;
                }
                let cmax = colv[k].iter().fold(0.0_f64, |a, &(_, v)| a.max(v.abs()));
                if cmax <= 1e-11 * col_norm[k].max(1e-300) {
                    col_active[k] = false;
                    for &(i, _) in &colv[k] {
                        rcount[i] -= 1;
                    }
                    deficient.push(k);
                    continue;
                }
                let ck = colv[k].len() - 1;
                for &(i, v) in &colv[k] {
                    let rel = v.abs() / cmax;
                    if rel < U_TOL {
                        continue;
                    }
                    let cost = (rcount[i] - 1) * ck;
                    let better = match best {
                        None => true,
                        Some((bc, br, bk, bi)) => {
                            cost < bc
                                || (cost == bc && (rel > br || (rel == br && (k, i) < (bk, bi))))
                        }
                    };
                    if better {
                        best = Some((cost, rel, k, i));
                    }
                }
            }
            let Some((_, _, k, p)) = best else {
                break;
            };
            let piv = colv[k]
                .iter()
                .find(|e| e.0 == p)
                .map(|e| e.1)
                .unwrap_or(0.0);
            let lcol: Vec<(usize, f64)> = colv[k]
                .iter()
                .filter(|e| e.0 != p)
                .map(|&(i, v)| (i, v / piv))
                .collect();
            col_active[k] = false;
            for &(i, _) in &colv[k] {
                rcount[i] -= 1;
            }
            row_active[p] = false;
            let mut urow = Vec::new();
            let mut pat = std::mem::take(&mut row_pat[p]);
            pat.sort_unstable();
            pat.dedup();
            for j in pat {
                if !col_active[j] {
                    continue;
                }
                let Some(pos) = colv[j].iter().position(|e| e.0 == p) else {
                    continue;
                };
                let u = colv[j].swap_remove(pos).1;
                urow.push((j, u));
                for (idx, &(i, _)) in colv[j].iter().enumerate() {
                    mark[i] = idx;
                }
                for &(i, l) in &lcol {
                    if mark[i] != usize::MAX {
                        colv[j][mark[i]].1 -= l * u;
                    } else {
                        colv[j].push((i, -l * u));
                        row_pat[i].push(j);
                        rcount[i] += 1;
                    }
                }
                for &(i, _) in &colv[j] {
                    mark[i] = usize::MAX;
                }
            }
            let s = f.prow.len();
            f.prow.push(p);
            f.pcol.push(k);
            f.diag.push(piv);
            f.order.push(s);
            f.step_of_row[p] = s;
            f.step_of_col[k] = s;
            f.l.push(ColEta {
                row: p,
                entries: lcol,
            });
            urow_by_col.push(urow);
        }
        if !deficient.is_empty() || f.prow.len() < m {
            deficient.extend((0..m).filter(|&k| col_active[k]));
            deficient.sort_unstable();
            deficient.dedup();
            let free_rows = (0..m).filter(|&i| row_active[i]).collect();
            return Err(Deficiency {
                positions: deficient,
                free_rows,
            });
        }
        f.urow = urow_by_col
            .into_iter()
            .map(|row| {
                row.into_iter()
                    .map(|(j, u)| (f.step_of_col[j], u))
                    .collect()
            })
            .collect();
        f.rank = (0..m).collect();
        Ok(f)
    }

    /// Column replacements since the factorization.
    pub(crate) fn updates(&self) -> usize {
        self.updates
    }

    /// Non-zeros of the elimination etas, the update etas, and `U` (diagonal included).
    #[cfg(test)]
    pub(crate) fn nnz(&self) -> usize {
        self.l.iter().map(|e| e.entries.len()).sum::<usize>()
            + self.r.iter().map(|e| e.entries.len()).sum::<usize>()
            + self.urow.iter().map(Vec::len).sum::<usize>()
            + self.m
    }

    fn apply_m(&self, w: &mut [f64]) {
        for e in &self.l {
            let wp = w[e.row];
            if wp != 0.0 {
                for &(i, l) in &e.entries {
                    w[i] -= l * wp;
                }
            }
        }
        for e in &self.r {
            let mut s = w[e.row];
            for &(i, mu) in &e.entries {
                s -= mu * w[i];
            }
            w[e.row] = s;
        }
    }

    /// Overwrites `b` (indexed by row) with `x = B^{-1} b` (indexed by basis position).
    pub(crate) fn ftran(&self, b: &mut [f64]) {
        self.apply_m(b);
        let mut xs = vec![0.0; self.m];
        for &s in self.order.iter().rev() {
            let mut v = b[self.prow[s]];
            for &(t, u) in &self.urow[s] {
                v -= u * xs[t];
            }
            xs[s] = v / self.diag[s];
        }
        for (s, &x) in xs.iter().enumerate() {
            b[self.pcol[s]] = x;
        }
    }

    /// Overwrites `c` (indexed by basis position) with `y = B^{-T} c` (indexed by row).
    pub(crate) fn btran(&self, c: &mut [f64]) {
        let m = self.m;
        let mut cs: Vec<f64> = (0..m).map(|s| c[self.pcol[s]]).collect();
        for &s in &self.order {
            let zs = cs[s] / self.diag[s];
            cs[s] = zs;
            if zs != 0.0 {
                for &(t, u) in &self.urow[s] {
                    cs[t] -= u * zs;
                }
            }
        }
        for s in 0..m {
            c[self.prow[s]] = cs[s];
        }
        for e in self.r.iter().rev() {
            let yr = c[e.row];
            if yr != 0.0 {
                for &(i, mu) in &e.entries {
                    c[i] -= mu * yr;
                }
            }
        }
        for e in self.l.iter().rev() {
            let mut s = c[e.row];
            for &(i, l) in &e.entries {
                s -= l * c[i];
            }
            c[e.row] = s;
        }
    }

    /// Forrest-Tomlin update: basis position `pos` now holds `column`. The spike `M a`
    /// replaces the step's column of `U`, the step moves to the end of the pivot order, and
    /// its old row is eliminated with one row eta. Returns false when the new diagonal is
    /// below `1e-11` of the spike, in which case the factorization must be rebuilt.
    pub(crate) fn replace(&mut self, pos: usize, column: &[(usize, f64)]) -> bool {
        let m = self.m;
        let s = self.step_of_col[pos];
        let mut w = vec![0.0; m];
        for &(i, v) in column {
            w[i] += v;
        }
        self.apply_m(&mut w);
        let old = self.rank[s];
        for &t in &self.order[..old] {
            self.urow[t].retain(|e| e.0 != s);
        }
        let spike_norm = w.iter().fold(0.0_f64, |a, v| a.max(v.abs()));
        let mut d = 0.0;
        for (i, &v) in w.iter().enumerate() {
            if v == 0.0 {
                continue;
            }
            let t = self.step_of_row[i];
            if t == s {
                d = v;
            } else {
                self.urow[t].push((s, v));
            }
        }
        let old_row = std::mem::take(&mut self.urow[s]);
        self.order.remove(old);
        self.order.push(s);
        for (k, &t) in self.order.iter().enumerate().skip(old) {
            self.rank[t] = k;
        }
        let mut rv = vec![0.0; m];
        for (t, u) in old_row {
            rv[t] += u;
        }
        let mut eta = Vec::new();
        for k in old..m - 1 {
            let t = self.order[k];
            if rv[t] == 0.0 {
                continue;
            }
            let mu = rv[t] / self.diag[t];
            rv[t] = 0.0;
            eta.push((self.prow[t], mu));
            for &(t2, u) in &self.urow[t] {
                if t2 == s {
                    d -= mu * u;
                } else {
                    rv[t2] -= mu * u;
                }
            }
        }
        if !eta.is_empty() {
            self.r.push(RowEta {
                row: self.prow[s],
                entries: eta,
            });
        }
        self.diag[s] = d;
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
        let mut x = b.clone();
        f.ftran(&mut x);
        for i in 0..m {
            let ax: f64 = (0..m).map(|k| a[i * m + k] * x[k]).sum();
            assert!((ax - b[i]).abs() < 1e-9, "ftran row {i}: {ax} vs {}", b[i]);
        }
        let mut y = b.clone();
        f.btran(&mut y);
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

    #[test]
    fn dependent_columns_are_reported() {
        let cols = vec![vec![(0, 1.0), (1, 1.0)], vec![(0, 2.0), (1, 2.0)]];
        let d = BasisFactor::factor(2, &cols).unwrap_err();
        assert_eq!(d.positions.len(), 1);
        assert_eq!(d.free_rows.len(), 1);
    }
}
