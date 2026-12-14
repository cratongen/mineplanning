//! Analytical ramp-volume screening estimates: the rock a haul ramp adds when it is
//! cut into a pit wall, before any bench is projected.
//!
//! A ramp of effective width `W_eff` (the road width less the berm it replaces) cut into
//! a wall pushes the wall above it outward by `W_eff`. At inside-edge chainage `s` the
//! added cross-section is a parallelogram of area `A = W_eff h` (with `h` the wall
//! height above the road) whose centroid lies `x_bar = W_eff / 2 + h cot(beta) / 2`
//! outward of the inside edge. Swept along a plan curve of curvature `kappa` (positive
//! when the centre of curvature lies on the pit side), Pappus' theorem for a varying
//! section gives `V = int A (1 + kappa x_bar) ds`.

use mineplanning_core::MineplanningError;

fn invalid(msg: impl Into<String>) -> MineplanningError {
    MineplanningError::InvalidInput(msg.into())
}

fn check_ramp(w_eff: f64, depth: f64, gradient: f64) -> Result<(), MineplanningError> {
    if !(w_eff.is_finite() && w_eff > 0.0) {
        return Err(invalid(format!(
            "w_eff_m must be finite and > 0; got {w_eff}"
        )));
    }
    if !(depth.is_finite() && depth >= 0.0) {
        return Err(invalid(format!(
            "depth_m must be finite and >= 0; got {depth}"
        )));
    }
    if !(gradient.is_finite() && gradient > 0.0) {
        return Err(invalid(format!(
            "gradient must be finite and > 0; got {gradient}"
        )));
    }
    Ok(())
}

/// Straight-wall closed form `W_eff D^2 / (2 g)` for a ramp that descends a straight
/// wall of depth `D` at gradient `g`.
pub fn straight_wall_ramp_volume(
    w_eff: f64,
    depth: f64,
    gradient: f64,
) -> Result<f64, MineplanningError> {
    check_ramp(w_eff, depth, gradient)?;
    Ok(w_eff * depth * depth / (2.0 * gradient))
}

/// Constant-radius closed form `W_eff D^2 / (2 g) (1 + W_eff / (2 rho))` for a ramp on
/// a vertical wall whose inside edge keeps the plan radius `rho` (centre on the pit side).
pub fn constant_radius_ramp_volume(
    w_eff: f64,
    depth: f64,
    gradient: f64,
    radius: f64,
) -> Result<f64, MineplanningError> {
    check_ramp(w_eff, depth, gradient)?;
    if !(radius.is_finite() && radius > 0.0) {
        return Err(invalid(format!(
            "radius_m must be finite and > 0; got {radius}"
        )));
    }
    Ok(w_eff * depth * depth / (2.0 * gradient) * (1.0 + w_eff / (2.0 * radius)))
}

/// A Pappus screening estimate split into its analytical and bench-slice parts.
#[derive(Clone, Debug, PartialEq)]
pub struct RampVolume {
    /// `pappus_m3 + slice_m3`.
    pub volume_m3: f64,
    /// Trapezoid-rule Pappus integral over the station intervals that sweep without overlap.
    pub pappus_m3: f64,
    /// Bench-slice volumes of the benches that the excluded intervals cross, each bench once.
    pub slice_m3: f64,
    /// Per station: the swept section overlaps its neighbours, `1 + kappa (W_eff + h cot(beta)) <= 0`.
    pub overlap: Vec<bool>,
    /// Benches whose slice volume replaced the excluded intervals, ascending.
    pub slice_benches: Vec<u32>,
}

/// Pappus integral `int W_eff h (1 + kappa x_bar) ds` over stations along the ramp's
/// inside edge. An interval with a switchback or an overlapping station at either end
/// has no closed form; its volume comes from `bench_slice_m3` of the benches its two
/// stations lie on (each bench counted once), so `bench` and `bench_slice_m3` are then
/// required.
#[allow(clippy::too_many_arguments)]
pub fn pappus_ramp_volume(
    chainage: &[f64],
    wall_height: &[f64],
    curvature: &[f64],
    w_eff: &[f64],
    wall_angle_deg: &[f64],
    switchback: &[bool],
    bench: Option<&[u32]>,
    bench_slice_m3: Option<&[f64]>,
) -> Result<RampVolume, MineplanningError> {
    let n = chainage.len();
    if n < 2 {
        return Err(invalid("the Pappus integral needs at least two stations"));
    }
    for (name, len) in [
        ("wall_height_m", wall_height.len()),
        ("curvature", curvature.len()),
        ("w_eff_m", w_eff.len()),
        ("wall_angle_deg", wall_angle_deg.len()),
        ("switchback", switchback.len()),
    ] {
        if len != n {
            return Err(invalid(format!(
                "{name} needs one value per station ({n}); got {len}"
            )));
        }
    }
    for i in 0..n {
        let (s, h, k, w, b) = (
            chainage[i],
            wall_height[i],
            curvature[i],
            w_eff[i],
            wall_angle_deg[i],
        );
        if !(s.is_finite() && h.is_finite() && k.is_finite()) {
            return Err(invalid(format!(
                "station {i}: chainage, wall height and curvature must be finite"
            )));
        }
        if i > 0 && s < chainage[i - 1] {
            return Err(invalid(format!(
                "chainage must not decrease; station {i} is behind station {}",
                i - 1
            )));
        }
        if h < 0.0 {
            return Err(invalid(format!(
                "station {i}: wall_height_m must be >= 0; got {h}"
            )));
        }
        if !(w.is_finite() && w > 0.0) {
            return Err(invalid(format!(
                "station {i}: w_eff_m must be finite and > 0; got {w}"
            )));
        }
        if !(b > 0.0 && b <= 90.0) {
            return Err(invalid(format!(
                "station {i}: wall_angle_deg must be in (0, 90]; got {b}"
            )));
        }
    }
    // cot(90 deg) is 6e-17 in floating point, not 0: a vertical wall is exact.
    let cot = |b: f64| {
        if b == 90.0 {
            0.0
        } else {
            1.0 / b.to_radians().tan()
        }
    };
    let overlap: Vec<bool> = (0..n)
        .map(|i| 1.0 + curvature[i] * (w_eff[i] + wall_height[i] * cot(wall_angle_deg[i])) <= 0.0)
        .collect();
    let integrand = |i: usize| {
        let (w, h) = (w_eff[i], wall_height[i]);
        w * h * (1.0 + curvature[i] * (0.5 * w + 0.5 * h * cot(wall_angle_deg[i])))
    };
    let mut pappus = 0.0;
    let mut crossed: Vec<u32> = Vec::new();
    for i in 0..n - 1 {
        if overlap[i] || overlap[i + 1] || switchback[i] || switchback[i + 1] {
            let Some(bench) = bench else {
                return Err(invalid(format!(
                    "the interval after station {i} is a switchback or overlaps its neighbours; pass bench and bench_slice_m3 (for example DesignedPit.ramp_slice_volumes())"
                )));
            };
            if bench.len() != n {
                return Err(invalid(format!(
                    "bench needs one value per station ({n}); got {}",
                    bench.len()
                )));
            }
            crossed.extend([bench[i], bench[i + 1]]);
        } else {
            pappus += 0.5 * (integrand(i) + integrand(i + 1)) * (chainage[i + 1] - chainage[i]);
        }
    }
    crossed.sort_unstable();
    crossed.dedup();
    let mut slice = 0.0;
    if !crossed.is_empty() {
        let Some(vols) = bench_slice_m3 else {
            return Err(invalid(
                "switchback or overlapping intervals need bench_slice_m3 (for example DesignedPit.ramp_slice_volumes())",
            ));
        };
        for &k in &crossed {
            let v = *vols.get(k as usize).ok_or_else(|| {
                invalid(format!(
                    "bench {k} has no slice volume ({} given)",
                    vols.len()
                ))
            })?;
            if !v.is_finite() {
                return Err(invalid(format!(
                    "the slice volume of bench {k} is not finite"
                )));
            }
            slice += v;
        }
    }
    Ok(RampVolume {
        volume_m3: pappus + slice,
        pappus_m3: pappus,
        slice_m3: slice,
        overlap,
        slice_benches: crossed,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Check 12 of the conformance spec: the cross-section integral of a ramp descending a
    /// straight wall of inter-ramp angle 40 deg equals `W_eff D^2 / (2 g)`.
    #[test]
    fn straight_wall_matches_cross_section_integration() {
        let (depth, g, w_eff) = (300.0, 0.10, 20.0);
        let cot = 1.0 / 40f64.to_radians().tan();
        let (ns, nz) = (3000, 2000);
        let (ds, dz) = (depth / g / ns as f64, depth / nz as f64);
        let mut total = 0.0;
        for i in 0..ns {
            let road = depth - g * (i as f64 + 0.5) * ds;
            // The wall above the road moves out by W_eff; below it the wall stays.
            let area: f64 = (0..nz)
                .map(|j| {
                    let z = (j as f64 + 0.5) * dz;
                    let base = z * cot;
                    let shifted = base + if z > road { w_eff } else { 0.0 };
                    (shifted - base) * dz
                })
                .sum();
            total += area * ds;
        }
        let want = straight_wall_ramp_volume(w_eff, depth, g).unwrap();
        assert!((want - 9.0e6).abs() < 1e-6);
        assert!((total - want).abs() < 2e-3 * want, "{total} vs {want}");
    }

    #[test]
    fn pappus_on_a_straight_wall_and_on_a_constant_radius_reduce_to_the_closed_forms() {
        let (depth, g, w) = (100.0, 0.10, 20.0);
        let n = 20001;
        let span = depth / g;
        let s: Vec<f64> = (0..n).map(|i| span * i as f64 / (n - 1) as f64).collect();
        let h: Vec<f64> = s.iter().map(|&s| g * s).collect();
        let ones = |v: f64| vec![v; n];
        let none = vec![false; n];
        let straight =
            pappus_ramp_volume(&s, &h, &ones(0.0), &ones(w), &ones(55.0), &none, None, None)
                .unwrap();
        let want = straight_wall_ramp_volume(w, depth, g).unwrap();
        assert!((straight.volume_m3 - want).abs() < 1e-6 * want);
        let rho = 220.0;
        let curved = pappus_ramp_volume(
            &s,
            &h,
            &ones(1.0 / rho),
            &ones(w),
            &ones(90.0),
            &none,
            None,
            None,
        )
        .unwrap();
        let want = constant_radius_ramp_volume(w, depth, g, rho).unwrap();
        assert!((curved.volume_m3 - want).abs() < 1e-6 * want);
        assert_eq!(curved.slice_m3, 0.0);
    }

    #[test]
    fn overlapping_and_switchback_intervals_take_their_bench_slices() {
        let s = [0.0, 10.0, 20.0, 30.0, 40.0];
        let h = [0.0, 1.0, 2.0, 3.0, 4.0];
        // A concave station tighter than W_eff + h cot(beta) = 20 m overlaps.
        let k = [0.0, 0.0, -0.1, 0.0, 0.0];
        let sw = [false, false, false, false, true];
        let (w, b) = ([20.0; 5], [90.0; 5]);
        let bench = [0, 0, 1, 1, 2];
        let slices = [5.0, 7.0, 11.0];
        assert!(pappus_ramp_volume(&s, &h, &k, &w, &b, &sw, None, None).is_err());
        let r = pappus_ramp_volume(&s, &h, &k, &w, &b, &sw, Some(&bench), Some(&slices)).unwrap();
        assert_eq!(r.overlap, vec![false, false, true, false, false]);
        assert_eq!(r.slice_benches, vec![0, 1, 2]);
        assert_eq!(r.slice_m3, 23.0);
        // Only the first interval sweeps freely: 0.5 (0 + 20) 10.
        assert!((r.pappus_m3 - 100.0).abs() < 1e-12);
        assert_eq!(r.volume_m3, r.pappus_m3 + r.slice_m3);
    }
}
