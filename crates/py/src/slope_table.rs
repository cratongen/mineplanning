use mineplanning_core::{AzimuthInterp, SlopeSectorRow, SlopeSectorTable};
use pyo3::prelude::*;

use crate::to_py;

py_wrapper! {
    /// One knot of a slope-sector table: a geotechnical domain and a wall azimuth with their bench
    /// geometry.
    ///
    /// `azimuth_deg` is the **outward wall normal** (compass position of the pit wall: north wall
    /// `0`, east wall `90`, south wall `180`, west wall `270`), which is 180 degrees opposite to
    /// the geotechnical wall dip direction used by `DomainStrength.bedding_anisotropic`.
    ///
    /// The inter-ramp angle follows from the face angle, bench height and berm width. A given
    /// `inter_ramp_deg` that differs from it by more than 0.05 degrees raises `InvalidInput`.
    /// When provided, `ramp_allowance_deg` is the **resulting overall slope angle** (flatter than
    /// `inter_ramp_deg`), not an angular deduction subtracted from `inter_ramp_deg`.
    pub struct PySlopeSectorRow(SlopeSectorRow) as "SlopeSectorRow";
}

py_methods! {
    impl PySlopeSectorRow {
        getters {
            domain: i32,
            azimuth_deg: f64,
            face_angle_deg: f64,
            bench_height_m: f64,
            berm_width_m: f64,
            min_berm_width_m: f64,
            /// The given angle, or the bench angle when the row was built without one.
            inter_ramp_deg: f64 => |r| r.inter_ramp_deg.unwrap_or_else(|| {
                mineplanning_core::slope_table::bench_angle_deg(
                    r.face_angle_deg,
                    r.bench_height_m,
                    r.berm_width_m,
                )
            }),
            ramp_allowance_deg: Option<f64>,
        }
        json: serde_with(SlopeSectorRow, "a SlopeSectorRow", |r| {
            SlopeSectorTable::validate(std::slice::from_ref(&r), AzimuthInterp::Cosine)
                .into_result()
                .map(|()| r)
        });
        methods {
            #[new]
            #[pyo3(signature = (
                domain,
                azimuth_deg,
                face_angle_deg,
                bench_height_m,
                berm_width_m,
                min_berm_width_m,
                inter_ramp_deg = None,
                *,
                ramp_allowance_deg = None,
            ))]
            fn new(
                domain: i32,
                azimuth_deg: f64,
                face_angle_deg: f64,
                bench_height_m: f64,
                berm_width_m: f64,
                min_berm_width_m: f64,
                inter_ramp_deg: Option<f64>,
                ramp_allowance_deg: Option<f64>,
            ) -> PyResult<Self> {
                let inner = SlopeSectorRow {
                    domain,
                    azimuth_deg,
                    face_angle_deg,
                    bench_height_m,
                    berm_width_m,
                    min_berm_width_m,
                    inter_ramp_deg,
                    ramp_allowance_deg,
                };
                SlopeSectorTable::validate(std::slice::from_ref(&inner), AzimuthInterp::Cosine)
                    .into_result()
                    .map_err(to_py)?;
                Ok(Self { inner })
            }

            fn __repr__(&self) -> String {
                format!(
                    "SlopeSectorRow(domain={}, azimuth_deg={}, inter_ramp_deg={})",
                    self.inner.domain,
                    self.inner.azimuth_deg,
                    self.inter_ramp_deg()
                )
            }
        }
    }
}

py_wrapper! {
    /// Slope-sector knots by domain and wall azimuth, interpolated between knots.
    ///
    /// `wall_azimuth_deg` uses the **outward wall normal** (compass side of the pit: north wall
    /// `0`, east wall `90`, south wall `180`, west wall `270`), 180 degrees opposite to the wall
    /// dip direction (into the pit). `interp` is `"cosine"`, `"linear"` or `"stepped"`. The
    /// cosine curve has zero slope at every knot, so the angle has no kink at a sector boundary
    /// or across north. `inter_ramp_angle` and `face_parameters` read the table at any azimuth.
    pub struct PySlopeSectorTable(SlopeSectorTable) as "SlopeSectorTable";
}

py_methods! {
    impl PySlopeSectorTable {
        getters {
            interp: &'static str => |s| s.interp().as_str(),
            /// Rows sorted by domain, then azimuth, with the inter-ramp angle filled in.
            tuple_wrap rows: PySlopeSectorRow => |s| s.rows_slice().iter().cloned(),
        }
        json: core(SlopeSectorTable);
        methods {
            #[new]
            #[pyo3(signature = (rows, *, interp = "cosine"))]
            fn new(rows: Vec<PyRef<PySlopeSectorRow>>, interp: &str) -> PyResult<Self> {
                let interp = AzimuthInterp::parse(interp).map_err(to_py)?;
                let rows = rows.iter().map(|r| r.inner.clone()).collect();
                SlopeSectorTable::new(rows, interp)
                    .map(Self::from)
                    .map_err(to_py)
            }

            #[pyo3(signature = (domain, wall_azimuth_deg, *, use_ramp_allowance = true))]
            fn inter_ramp_angle(
                &self,
                domain: i32,
                wall_azimuth_deg: f64,
                use_ramp_allowance: bool,
            ) -> PyResult<f64> {
                self.inner
                    .inter_ramp_angle(domain, wall_azimuth_deg, use_ramp_allowance)
                    .map_err(to_py)
            }

            fn face_parameters(
                &self,
                domain: i32,
                wall_azimuth_deg: f64,
            ) -> PyResult<(f64, f64, f64, bool)> {
                self.inner
                    .face_parameters(domain, wall_azimuth_deg)
                    .map_err(to_py)
            }

            fn __repr__(&self) -> String {
                format!(
                    "SlopeSectorTable({} rows, interp={:?})",
                    self.inner.rows_slice().len(),
                    self.inner.interp().as_str()
                )
            }
        }
    }
}

pub fn register(m: &Bound<PyModule>) -> PyResult<()> {
    m.add_class::<PySlopeSectorRow>()?;
    m.add_class::<PySlopeSectorTable>()?;
    Ok(())
}
