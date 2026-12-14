use mineplanning_slope::gle::{EvalParams, Section, Slip, evaluate_surface};
use mineplanning_slope::montecarlo::{StrengthUncertainty, run_monte_carlo};
use mineplanning_slope::search::{
    SearchMode, SectionSlopeResult, SlopeAcceptance, SlopeCheckParams, SlopeCheckResult, Window,
    check_pit_slopes, check_section, judge, validate_slope_inputs,
};
use mineplanning_slope::section::{SectionCut, cut_slope_sections};
use mineplanning_slope::strength::{DomainStrength, StrengthModel};
use numpy::{PyArray1, PyArray2, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyString, PyTuple};

use crate::pit::table_to_py;
use crate::pit_design::{PyBenchString, PyDesignRecipe, topography_of};
use crate::slope_table::PySlopeSectorTable;
use crate::{invalid, to_py};

fn xy_array<'py>(py: Python<'py>, pts: &[[f64; 2]]) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let n = pts.len();
    let a = PyArray1::from_vec(py, pts.iter().flatten().copied().collect()).reshape([n, 2])?;
    a.getattr("flags")?.setattr("writeable", false)?;
    Ok(a)
}

fn read_xy(a: &PyReadonlyArray2<f64>, what: &str) -> PyResult<Vec<[f64; 2]>> {
    let a = a.as_array();
    if a.ncols() != 2 {
        return Err(invalid(format!("{what} must have shape (n, 2)")));
    }
    Ok(a.rows().into_iter().map(|r| [r[0], r[1]]).collect())
}

fn json_err(what: &str) -> impl Fn(serde_json::Error) -> PyErr + '_ {
    move |e| invalid(format!("not a {what} JSON: {e}"))
}

/// Strength, unit weight, and pore pressure of one geotechnical domain.
///
/// Build one with `mohr_coulomb`, `hoek_brown` (generalized Hoek-Brown 2002, used
/// through Balmer's instantaneous tangent at each slice base), or
/// `bedding_anisotropic` (Mohr-Coulomb parameters interpolated on the angle between
/// the slice base and the apparent dip of the bedding). Pore pressure is either
/// `u = ru * W / b` from the pore-pressure ratio or `u = gamma_w * (h - y_base)` from a
/// piezometric line in section coordinates, never both.
#[pyclass(
    module = "mineplanning",
    name = "DomainStrength",
    frozen,
    eq,
    skip_from_py_object
)]
#[derive(Clone, PartialEq)]
pub struct PyDomainStrength {
    pub inner: DomainStrength,
}

fn piezo(line: Option<PyReadonlyArray2<f64>>) -> PyResult<Option<Vec<[f64; 2]>>> {
    line.map(|a| read_xy(&a, "piezometric_xy")).transpose()
}

#[pymethods]
impl PyDomainStrength {
    /// Mohr-Coulomb strength `tau = c' + sigma_n' tan(phi')`.
    ///
    /// Parameters
    /// ----------
    /// domain : int
    ///     Geotechnical domain code.
    /// unit_weight_kn_m3 : float
    ///     Bulk unit weight, > 0.
    /// cohesion_kpa : float
    ///     Effective cohesion, >= 0.
    /// friction_deg : float
    ///     Effective friction angle, in [0, 90).
    /// ru : float, default 0.0
    ///     Pore-pressure ratio in [0, 1).
    /// piezometric_xy : numpy.ndarray, optional
    ///     Phreatic line, shape `(m, 2)`, in the frame of the section profile.
    ///
    /// Returns
    /// -------
    /// DomainStrength
    ///
    /// Raises
    /// ------
    /// InvalidInput
    ///     If a value is out of range, or both `ru > 0` and `piezometric_xy` are given.
    #[staticmethod]
    #[pyo3(signature = (domain, *, unit_weight_kn_m3, cohesion_kpa, friction_deg, ru = 0.0, piezometric_xy = None))]
    fn mohr_coulomb(
        domain: i32,
        unit_weight_kn_m3: f64,
        cohesion_kpa: f64,
        friction_deg: f64,
        ru: f64,
        piezometric_xy: Option<PyReadonlyArray2<f64>>,
    ) -> PyResult<Self> {
        let model = StrengthModel::MohrCoulomb {
            cohesion_kpa,
            friction_deg,
        };
        DomainStrength::new(domain, unit_weight_kn_m3, model, ru, piezo(piezometric_xy)?)
            .map(|inner| Self { inner })
            .map_err(to_py)
    }

    /// Generalized Hoek-Brown (2002) rock-mass strength.
    ///
    /// `sigma_1' = sigma_3' + sigma_ci (m_b sigma_3' / sigma_ci + s)^a`, with `m_b`, `s`
    /// and `a` from GSI, `m_i` and the disturbance factor `D`. Each slice uses the
    /// tangent cohesion and friction of the Mohr envelope at its base normal stress,
    /// iterated to convergence.
    ///
    /// Parameters
    /// ----------
    /// domain : int
    ///     Geotechnical domain code.
    /// unit_weight_kn_m3 : float
    ///     Bulk unit weight, > 0.
    /// sigma_ci_kpa : float
    ///     Intact uniaxial compressive strength, > 0.
    /// gsi : float
    ///     Geological Strength Index, in (0, 100].
    /// mi : float
    ///     Intact rock constant, > 0.
    /// disturbance : float, default 0.0
    ///     Blast damage factor `D` in [0, 1].
    /// ru : float, default 0.0
    ///     Pore-pressure ratio in [0, 1).
    /// piezometric_xy : numpy.ndarray, optional
    ///     Phreatic line, shape `(m, 2)`, in the frame of the section profile.
    ///
    /// Returns
    /// -------
    /// DomainStrength
    #[staticmethod]
    #[pyo3(signature = (domain, *, unit_weight_kn_m3, sigma_ci_kpa, gsi, mi, disturbance = 0.0, ru = 0.0, piezometric_xy = None))]
    fn hoek_brown(
        domain: i32,
        unit_weight_kn_m3: f64,
        sigma_ci_kpa: f64,
        gsi: f64,
        mi: f64,
        disturbance: f64,
        ru: f64,
        piezometric_xy: Option<PyReadonlyArray2<f64>>,
    ) -> PyResult<Self> {
        let model = StrengthModel::HoekBrown {
            sigma_ci_kpa,
            gsi,
            mi,
            disturbance,
        };
        DomainStrength::new(domain, unit_weight_kn_m3, model, ru, piezo(piezometric_xy)?)
            .map(|inner| Self { inner })
            .map_err(to_py)
    }

    /// Bedding-anisotropic Mohr-Coulomb strength.
    ///
    /// The section azimuth gives the apparent dip of the bedding on the section plane;
    /// each slice takes `(c, phi)` linearly interpolated between knots on the angle
    /// `delta` between its base and that apparent dip.
    ///
    /// Parameters
    /// ----------
    /// domain : int
    ///     Geotechnical domain code.
    /// unit_weight_kn_m3 : float
    ///     Bulk unit weight, > 0.
    /// dip_deg, dip_dir_deg : float
    ///     True dip and dip direction of the bedding.
    /// knots_delta_c_phi : sequence of (float, float, float)
    ///     `(delta_deg, cohesion_kpa, friction_deg)` knots, `delta` strictly increasing
    ///     from 0 to 90.
    /// ru : float, default 0.0
    ///     Pore-pressure ratio in [0, 1).
    /// piezometric_xy : numpy.ndarray, optional
    ///     Phreatic line, shape `(m, 2)`, in the frame of the section profile.
    ///
    /// Returns
    /// -------
    /// DomainStrength
    #[staticmethod]
    #[pyo3(signature = (domain, *, unit_weight_kn_m3, dip_deg, dip_dir_deg, knots_delta_c_phi, ru = 0.0, piezometric_xy = None))]
    fn bedding_anisotropic(
        domain: i32,
        unit_weight_kn_m3: f64,
        dip_deg: f64,
        dip_dir_deg: f64,
        knots_delta_c_phi: Vec<(f64, f64, f64)>,
        ru: f64,
        piezometric_xy: Option<PyReadonlyArray2<f64>>,
    ) -> PyResult<Self> {
        let model = StrengthModel::Bedding {
            dip_deg,
            dip_dir_deg,
            knots: knots_delta_c_phi.iter().map(|k| [k.0, k.1, k.2]).collect(),
        };
        DomainStrength::new(domain, unit_weight_kn_m3, model, ru, piezo(piezometric_xy)?)
            .map(|inner| Self { inner })
            .map_err(to_py)
    }

    #[getter]
    fn domain(&self) -> i32 {
        self.inner.domain
    }

    #[getter]
    fn unit_weight_kn_m3(&self) -> f64 {
        self.inner.unit_weight_kn_m3
    }

    #[getter]
    fn model(&self) -> &'static str {
        match self.inner.model {
            StrengthModel::MohrCoulomb { .. } => "mohr_coulomb",
            StrengthModel::HoekBrown { .. } => "hoek_brown",
            StrengthModel::Bedding { .. } => "bedding_anisotropic",
        }
    }

    #[getter]
    fn ru(&self) -> f64 {
        self.inner.ru
    }

    /// Instantaneous `(cohesion_kpa, friction_deg)` at effective normal stress
    /// `sigma_n_kpa` (Balmer's tangent for Hoek-Brown), or at angle `delta_deg`
    /// between the slice base and the apparent bedding dip.
    #[pyo3(signature = (sigma_n_kpa, *, delta_deg = 0.0))]
    fn tangent(&self, sigma_n_kpa: f64, delta_deg: f64) -> PyResult<(f64, f64)> {
        if !(sigma_n_kpa >= 0.0 && sigma_n_kpa.is_finite()) {
            return Err(invalid("sigma_n_kpa must be >= 0 and finite"));
        }
        if !(0.0..=90.0).contains(&delta_deg) {
            return Err(invalid("delta_deg must lie in [0, 90]"));
        }
        let (c, phi) = self.inner.instantaneous(sigma_n_kpa, delta_deg);
        Ok((c, phi.to_degrees()))
    }

    fn to_json(&self) -> PyResult<String> {
        serde_json::to_string(&self.inner).map_err(crate::invalid)
    }

    #[staticmethod]
    fn from_json(json_str: &str) -> PyResult<Self> {
        let d: DomainStrength =
            serde_json::from_str(json_str).map_err(json_err("DomainStrength"))?;
        DomainStrength::new(d.domain, d.unit_weight_kn_m3, d.model, d.ru, d.piezometric)
            .map(|inner| Self { inner })
            .map_err(to_py)
    }

    fn __repr__(&self) -> String {
        format!(
            "DomainStrength(domain={}, model={:?}, unit_weight_kn_m3={})",
            self.inner.domain,
            self.model(),
            self.inner.unit_weight_kn_m3
        )
    }
}

fn dist(text: &str) -> PyResult<bool> {
    match text {
        "normal" => Ok(false),
        "lognormal" => Ok(true),
        other => Err(invalid(format!(
            "distribution {other:?} is not normal or lognormal"
        ))),
    }
}

/// Gaussian-copula uncertainty of one Mohr-Coulomb domain's cohesion and friction.
///
/// Parameters
/// ----------
/// domain : int
///     Domain the uncertainty applies to.
/// cohesion_mean, cohesion_sd : float
///     Mean and standard deviation of the effective cohesion in kPa.
/// friction_mean_deg, friction_sd_deg : float
///     Mean and standard deviation of the effective friction angle.
/// cohesion_dist, friction_dist : {"normal", "lognormal"}, default "normal"
///     Marginal distributions. Draws with `c' < 0` or `phi'` outside (0, 90) are
///     redrawn, never clipped.
/// rho_c_phi : float, default 0.0
///     Gaussian-copula correlation of cohesion and friction, in (-1, 1).
#[pyclass(
    module = "mineplanning",
    name = "StrengthUncertainty",
    frozen,
    eq,
    skip_from_py_object
)]
#[derive(Clone, PartialEq)]
pub struct PyStrengthUncertainty {
    pub inner: StrengthUncertainty,
}

#[pymethods]
impl PyStrengthUncertainty {
    #[new]
    #[pyo3(signature = (domain, *, cohesion_mean, cohesion_sd, friction_mean_deg, friction_sd_deg, cohesion_dist = "normal", friction_dist = "normal", rho_c_phi = 0.0))]
    fn new(
        domain: i32,
        cohesion_mean: f64,
        cohesion_sd: f64,
        friction_mean_deg: f64,
        friction_sd_deg: f64,
        cohesion_dist: &str,
        friction_dist: &str,
        rho_c_phi: f64,
    ) -> PyResult<Self> {
        StrengthUncertainty::new(
            domain,
            dist(cohesion_dist)?,
            cohesion_mean,
            cohesion_sd,
            dist(friction_dist)?,
            friction_mean_deg,
            friction_sd_deg,
            rho_c_phi,
        )
        .map(|inner| Self { inner })
        .map_err(to_py)
    }

    #[getter]
    fn domain(&self) -> i32 {
        self.inner.domain
    }

    #[getter]
    fn rho_c_phi(&self) -> f64 {
        self.inner.rho_c_phi
    }

    fn to_json(&self) -> PyResult<String> {
        serde_json::to_string(&self.inner).map_err(crate::invalid)
    }

    #[staticmethod]
    fn from_json(json_str: &str) -> PyResult<Self> {
        let u: StrengthUncertainty =
            serde_json::from_str(json_str).map_err(json_err("StrengthUncertainty"))?;
        StrengthUncertainty::new(
            u.domain,
            u.cohesion_lognormal,
            u.cohesion_mean,
            u.cohesion_sd,
            u.friction_lognormal,
            u.friction_mean_deg,
            u.friction_sd_deg,
            u.rho_c_phi,
        )
        .map(|inner| Self { inner })
        .map_err(to_py)
    }

    fn __repr__(&self) -> String {
        let u = &self.inner;
        format!(
            "StrengthUncertainty(domain={}, cohesion=({}, {}), friction_deg=({}, {}), rho_c_phi={})",
            u.domain,
            u.cohesion_mean,
            u.cohesion_sd,
            u.friction_mean_deg,
            u.friction_sd_deg,
            u.rho_c_phi
        )
    }
}

fn scale(text: &str) -> PyResult<bool> {
    match text {
        "overall" => Ok(true),
        "inter_ramp" => Ok(false),
        other => Err(invalid(format!(
            "scale {other:?} is not inter_ramp or overall"
        ))),
    }
}

fn scale_str(overall: bool) -> &'static str {
    if overall { "overall" } else { "inter_ramp" }
}

/// Acceptance criterion (minimum FoS, maximum PoF) for one scale, with its source.
///
/// The library holds no default criteria: every limit is the caller's, with the
/// document it comes from.
///
/// Parameters
/// ----------
/// scale : {"overall", "inter_ramp"}
///     Slope scale the limits apply to.
/// fos_min : float
///     Minimum Morgenstern-Price factor of safety, > 0.
/// pof_max : float
///     Maximum probability of failure, in [0, 1].
/// source : str
///     Non-blank reference for the criterion.
#[pyclass(
    module = "mineplanning",
    name = "SlopeAcceptance",
    frozen,
    eq,
    skip_from_py_object
)]
#[derive(Clone, PartialEq)]
pub struct PySlopeAcceptance {
    pub inner: SlopeAcceptance,
}

#[pymethods]
impl PySlopeAcceptance {
    #[new]
    #[pyo3(signature = (*, scale, fos_min, pof_max, source))]
    fn new(scale: &str, fos_min: f64, pof_max: f64, source: String) -> PyResult<Self> {
        SlopeAcceptance::new(self::scale(scale)?, fos_min, pof_max, source)
            .map(|inner| Self { inner })
            .map_err(to_py)
    }

    #[getter]
    fn scale(&self) -> &'static str {
        scale_str(self.inner.overall)
    }

    #[getter]
    fn fos_min(&self) -> f64 {
        self.inner.fos_min
    }

    #[getter]
    fn pof_max(&self) -> f64 {
        self.inner.pof_max
    }

    #[getter]
    fn source(&self) -> String {
        self.inner.source.clone()
    }

    fn to_json(&self) -> PyResult<String> {
        serde_json::to_string(&self.inner).map_err(crate::invalid)
    }

    #[staticmethod]
    fn from_json(json_str: &str) -> PyResult<Self> {
        let a: SlopeAcceptance =
            serde_json::from_str(json_str).map_err(json_err("SlopeAcceptance"))?;
        SlopeAcceptance::new(a.overall, a.fos_min, a.pof_max, a.source)
            .map(|inner| Self { inner })
            .map_err(to_py)
    }

    fn __repr__(&self) -> String {
        format!(
            "SlopeAcceptance(scale={:?}, fos_min={}, pof_max={}, source={:?})",
            self.scale(),
            self.inner.fos_min,
            self.inner.pof_max,
            self.inner.source
        )
    }
}

/// Slice count, slip search, tension crack, and Monte Carlo settings.
///
/// Parameters
/// ----------
/// n_slices : int, default 50
///     Slices per trial surface.
/// section_spacing_m : float, default 100.0
///     Crest distance between pit sections in one sector.
/// search_mode : {"entry_exit", "grid_radius"}, default "entry_exit"
///     Circular candidate generator.
/// search_counts : (int, int, int), default (20, 20, 10)
///     Entry, exit, and radius counts (or grid x, grid y, and tangent elevations).
/// non_circular : bool, default True
///     Refine a 12-vertex convex polyline from the critical circle.
/// m_alpha_min : float, default 0.2
///     Smallest admissible slice denominator `m_alpha` at the solution.
/// fos_tol : float, default 1e-4
///     Tolerance on the factor of safety.
/// lambda_max : float, default 3.0
///     Bound on `|lambda|` for Spencer and Morgenstern-Price.
/// tension_crack_depth_m : float, optional
///     Depth of a vertical tension crack at the top of every surface.
/// tension_crack_water_m : float, default 0.0
///     Water depth in the crack, at most its depth.
/// mc_n0, mc_n_max : int, default 2000 and 100000
///     First and largest Monte Carlo sample counts; the count doubles until the
///     coefficient of variation of the PoF reaches `mc_cov_target`.
/// mc_cov_target : float, default 0.10
///     Target coefficient of variation of the PoF estimate.
/// seed : int, default 42
///     Seed of the per-trial random streams.
/// research : bool, default False
///     Search the critical slip surface again in every Monte Carlo trial, under that
///     trial's strengths, instead of solving the deterministic critical surface. Each
///     trial then costs one full search; trials without an admissible surface count as
///     failures. Needs a search, so `solve_gle_surface` refuses it.
#[pyclass(
    module = "mineplanning",
    name = "SlopeCheckParams",
    frozen,
    eq,
    skip_from_py_object
)]
#[derive(Clone, PartialEq)]
pub struct PySlopeCheckParams {
    pub inner: SlopeCheckParams,
}

#[pymethods]
impl PySlopeCheckParams {
    #[new]
    #[pyo3(signature = (*, n_slices = 50, section_spacing_m = 100.0, search_mode = "entry_exit", search_counts = (20, 20, 10), non_circular = true, m_alpha_min = 0.2, fos_tol = 1e-4, lambda_max = 3.0, tension_crack_depth_m = None, tension_crack_water_m = 0.0, mc_n0 = 2000, mc_n_max = 100000, mc_cov_target = 0.10, seed = 42, research = false))]
    fn new(
        n_slices: usize,
        section_spacing_m: f64,
        search_mode: &str,
        search_counts: (usize, usize, usize),
        non_circular: bool,
        m_alpha_min: f64,
        fos_tol: f64,
        lambda_max: f64,
        tension_crack_depth_m: Option<f64>,
        tension_crack_water_m: f64,
        mc_n0: usize,
        mc_n_max: usize,
        mc_cov_target: f64,
        seed: u64,
        research: bool,
    ) -> PyResult<Self> {
        let inner = SlopeCheckParams {
            n_slices,
            section_spacing_m,
            search_mode: SearchMode::parse(search_mode).map_err(to_py)?,
            search_counts: [search_counts.0, search_counts.1, search_counts.2],
            non_circular,
            m_alpha_min,
            fos_tol,
            lambda_max,
            tension_crack_depth_m,
            tension_crack_water_m,
            mc_n0,
            mc_n_max,
            mc_cov_target,
            seed,
            research,
        };
        inner.validate().map_err(to_py)?;
        Ok(Self { inner })
    }

    #[getter]
    fn n_slices(&self) -> usize {
        self.inner.n_slices
    }
    #[getter]
    fn section_spacing_m(&self) -> f64 {
        self.inner.section_spacing_m
    }
    #[getter]
    fn search_mode(&self) -> &'static str {
        self.inner.search_mode.as_str()
    }
    #[getter]
    fn search_counts(&self) -> (usize, usize, usize) {
        let c = self.inner.search_counts;
        (c[0], c[1], c[2])
    }
    #[getter]
    fn non_circular(&self) -> bool {
        self.inner.non_circular
    }
    #[getter]
    fn m_alpha_min(&self) -> f64 {
        self.inner.m_alpha_min
    }
    #[getter]
    fn fos_tol(&self) -> f64 {
        self.inner.fos_tol
    }
    #[getter]
    fn lambda_max(&self) -> f64 {
        self.inner.lambda_max
    }
    #[getter]
    fn tension_crack_depth_m(&self) -> Option<f64> {
        self.inner.tension_crack_depth_m
    }
    #[getter]
    fn tension_crack_water_m(&self) -> f64 {
        self.inner.tension_crack_water_m
    }
    #[getter]
    fn mc_n0(&self) -> usize {
        self.inner.mc_n0
    }
    #[getter]
    fn mc_n_max(&self) -> usize {
        self.inner.mc_n_max
    }
    #[getter]
    fn mc_cov_target(&self) -> f64 {
        self.inner.mc_cov_target
    }
    #[getter]
    fn seed(&self) -> u64 {
        self.inner.seed
    }
    #[getter]
    fn research(&self) -> bool {
        self.inner.research
    }

    fn to_json(&self) -> PyResult<String> {
        serde_json::to_string(&self.inner).map_err(crate::invalid)
    }

    #[staticmethod]
    fn from_json(json_str: &str) -> PyResult<Self> {
        let inner: SlopeCheckParams =
            serde_json::from_str(json_str).map_err(json_err("SlopeCheckParams"))?;
        inner.validate().map_err(to_py)?;
        Ok(Self { inner })
    }

    fn __repr__(&self) -> String {
        let p = &self.inner;
        format!(
            "SlopeCheckParams(n_slices={}, search_mode={:?}, search_counts={:?}, non_circular={}, seed={}, research={})",
            p.n_slices,
            p.search_mode.as_str(),
            p.search_counts,
            p.non_circular,
            p.seed,
            p.research
        )
    }
}

/// Critical slip surface and factors of safety of one section window.
#[pyclass(
    module = "mineplanning",
    name = "SectionSlopeResult",
    frozen,
    eq,
    skip_from_py_object
)]
#[derive(Clone, PartialEq)]
pub struct PySectionSlopeResult {
    pub inner: SectionSlopeResult,
}

#[pymethods]
impl PySectionSlopeResult {
    #[getter]
    fn section(&self) -> i32 {
        self.inner.section
    }
    #[getter]
    fn sector(&self) -> i32 {
        self.inner.sector
    }
    #[getter]
    fn domain(&self) -> i32 {
        self.inner.domain
    }
    #[getter]
    fn scale(&self) -> &'static str {
        scale_str(self.inner.overall)
    }
    #[getter]
    fn azimuth_deg(&self) -> Option<f64> {
        self.inner.azimuth_deg
    }
    #[getter]
    fn mirrored(&self) -> bool {
        self.inner.mirrored
    }
    #[getter]
    fn x_flip(&self) -> f64 {
        self.inner.x_sum
    }
    #[getter]
    fn profile_xy<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        xy_array(py, &self.inner.profile_xy)
    }
    #[getter]
    fn critical_slip_xy<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        xy_array(py, &self.inner.critical_slip_xy)
    }
    #[getter]
    fn circle(&self) -> Option<(f64, f64, f64)> {
        self.inner.circle.map(|c| (c[0], c[1], c[2]))
    }
    #[getter]
    fn moment_point(&self) -> (f64, f64) {
        (self.inner.moment_point[0], self.inner.moment_point[1])
    }
    #[getter]
    fn fos_morgenstern_price(&self) -> f64 {
        self.inner.fos_morgenstern_price
    }
    #[getter]
    fn lambda_morgenstern_price(&self) -> f64 {
        self.inner.lambda_morgenstern_price
    }
    #[getter]
    fn fos_spencer(&self) -> f64 {
        self.inner.fos_spencer
    }
    #[getter]
    fn lambda_spencer(&self) -> f64 {
        self.inner.lambda_spencer
    }
    #[getter]
    fn fos_bishop(&self) -> Option<f64> {
        self.inner.fos_bishop
    }
    #[getter]
    fn fos_bishop_surface(&self) -> Option<f64> {
        self.inner.fos_bishop_surface
    }
    #[getter]
    fn fos_janbu_uncorrected(&self) -> f64 {
        self.inner.fos_janbu_uncorrected.unwrap_or(f64::NAN)
    }
    #[getter]
    fn fos_janbu_corrected(&self) -> f64 {
        self.inner.fos_janbu_corrected().unwrap_or(f64::NAN)
    }
    #[getter]
    fn janbu_f0(&self) -> f64 {
        self.inner.janbu_f0
    }
    #[getter]
    fn min_m_alpha(&self) -> f64 {
        self.inner.min_m_alpha
    }
    #[getter]
    fn tension_crack_x(&self) -> Option<f64> {
        self.inner.tension_crack_x
    }
    #[getter]
    fn water_thrust_kn(&self) -> f64 {
        self.inner.water_thrust_kn
    }
    #[getter]
    fn slice_table<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        table_to_py(py, self.inner.slices.to_table())
    }
    #[getter]
    fn rejected_counts<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        for (k, v) in &self.inner.rejected_counts {
            d.set_item(k, v)?;
        }
        Ok(d)
    }
    #[getter]
    fn pof(&self) -> Option<f64> {
        self.inner.pof
    }
    #[getter]
    fn pof_is_upper_bound(&self) -> bool {
        self.inner.pof_is_upper_bound
    }
    #[getter]
    fn reliability_index(&self) -> Option<f64> {
        self.inner.reliability_index
    }
    #[getter]
    fn mc_samples(&self) -> u64 {
        self.inner.mc_samples
    }
    #[getter]
    fn validation(&self) -> Vec<(&'static str, String)> {
        self.inner
            .findings
            .iter()
            .map(|f| (f.severity.as_str(), f.message.clone()))
            .collect()
    }

    fn to_json(&self) -> PyResult<String> {
        serde_json::to_string(&self.inner).map_err(crate::invalid)
    }

    #[staticmethod]
    fn from_json(json_str: &str) -> PyResult<Self> {
        serde_json::from_str(json_str)
            .map(|inner| Self { inner })
            .map_err(json_err("SectionSlopeResult"))
    }

    fn __repr__(&self) -> String {
        let r = &self.inner;
        format!(
            "SectionSlopeResult(section={}, sector={}, scale={:?}, fos_morgenstern_price={:.4}, fos_spencer={:.4}, fos_bishop={:?})",
            r.section,
            r.sector,
            self.scale(),
            r.fos_morgenstern_price,
            r.fos_spencer,
            r.fos_bishop
        )
    }
}

/// Every checked section of a designed pit, a per-sector summary, and advisory findings.
#[pyclass(
    module = "mineplanning",
    name = "SlopeCheckResult",
    frozen,
    eq,
    skip_from_py_object
)]
#[derive(Clone, PartialEq)]
pub struct PySlopeCheckResult {
    pub inner: SlopeCheckResult,
}

#[pymethods]
impl PySlopeCheckResult {
    #[getter]
    fn sections<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        let items: Vec<PySectionSlopeResult> = self
            .inner
            .sections
            .iter()
            .map(|s| PySectionSlopeResult { inner: s.clone() })
            .collect();
        PyTuple::new(py, items)
    }
    #[getter]
    fn by_sector<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        table_to_py(py, self.inner.by_sector())
    }
    #[getter]
    fn validation(&self) -> Vec<(&'static str, String)> {
        self.inner
            .validation
            .findings
            .iter()
            .map(|f| (f.severity.as_str(), f.message.clone()))
            .collect()
    }

    fn to_json(&self) -> PyResult<String> {
        serde_json::to_string(&self.inner).map_err(crate::invalid)
    }

    #[staticmethod]
    fn from_json(json_str: &str) -> PyResult<Self> {
        serde_json::from_str(json_str)
            .map(|inner| Self { inner })
            .map_err(json_err("SlopeCheckResult"))
    }

    fn __repr__(&self) -> String {
        format!(
            "SlopeCheckResult({} sections, {} findings)",
            self.inner.sections.len(),
            self.inner.validation.findings.len()
        )
    }
}

/// One vertical section cut normal to a designed wall.
#[pyclass(
    module = "mineplanning",
    name = "SlopeSection",
    frozen,
    eq,
    skip_from_py_object
)]
#[derive(Clone, PartialEq)]
pub struct PySlopeSection {
    pub inner: SectionCut,
}

#[pymethods]
impl PySlopeSection {
    #[getter]
    fn sector(&self) -> i32 {
        self.inner.sector
    }
    #[getter]
    fn domain(&self) -> i32 {
        self.inner.domain
    }
    #[getter]
    fn wall_azimuth_deg(&self) -> f64 {
        self.inner.wall_azimuth_deg
    }
    #[getter]
    fn origin_xy(&self) -> (f64, f64) {
        (self.inner.origin[0], self.inner.origin[1])
    }
    #[getter]
    fn direction_xy(&self) -> (f64, f64) {
        (self.inner.direction[0], self.inner.direction[1])
    }
    #[getter]
    fn back_offset_m(&self) -> f64 {
        self.inner.back_offset_m
    }
    #[getter]
    fn wall_height_m(&self) -> f64 {
        self.inner.wall_height_m
    }
    #[getter]
    fn profile_xy<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        xy_array(py, &self.inner.profile)
    }
    /// `(scale, x_lo, x_hi, x_crest, x_toe)` of each search window.
    #[getter]
    fn windows(&self) -> Vec<(&'static str, f64, f64, f64, f64)> {
        self.inner
            .windows
            .iter()
            .map(|w| (scale_str(w.overall), w.x_lo, w.x_hi, w.x_top, w.x_toe))
            .collect()
    }

    fn to_json(&self) -> PyResult<String> {
        serde_json::to_string(&self.inner).map_err(json_err("SlopeSection"))
    }

    #[staticmethod]
    fn from_json(json_str: &str) -> PyResult<Self> {
        serde_json::from_str(json_str)
            .map(|inner| Self { inner })
            .map_err(json_err("SlopeSection"))
    }

    /// Plan `(x, y)` of profile abscissae: `origin + (back_offset_m - x) * direction`.
    fn plan_xy<'py>(&self, py: Python<'py>, x: Vec<f64>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let c = &self.inner;
        let pts: Vec<[f64; 2]> = x
            .iter()
            .map(|&x| {
                let s = c.back_offset_m - x;
                [
                    c.origin[0] + s * c.direction[0],
                    c.origin[1] + s * c.direction[1],
                ]
            })
            .collect();
        xy_array(py, &pts)
    }

    fn __repr__(&self) -> String {
        format!(
            "SlopeSection(sector={}, domain={}, wall_azimuth_deg={:.1}, wall_height_m={:.1}, {} windows)",
            self.inner.sector,
            self.inner.domain,
            self.inner.wall_azimuth_deg,
            self.inner.wall_height_m,
            self.inner.windows.len()
        )
    }
}

fn params_of(params: Option<PyRef<PySlopeCheckParams>>) -> SlopeCheckParams {
    params.map(|p| p.inner.clone()).unwrap_or_default()
}

fn section_of(
    profile_xy: &PyReadonlyArray2<f64>,
    strengths: &[PyRef<PyDomainStrength>],
    layer_boundaries_xy: &[PyReadonlyArray2<f64>],
    bottom_y: Option<f64>,
    section_azimuth_deg: f64,
) -> PyResult<(Section, Vec<[f64; 2]>)> {
    let profile = read_xy(profile_xy, "profile_xy")?;
    let bounds = layer_boundaries_xy
        .iter()
        .map(|b| read_xy(b, "layer boundary"))
        .collect::<PyResult<Vec<_>>>()?;
    let mats: Vec<DomainStrength> = strengths.iter().map(|s| s.inner.clone()).collect();
    let sec = Section::new(profile.clone(), bounds, mats, bottom_y, section_azimuth_deg)
        .map_err(to_py)?;
    Ok((sec, profile))
}

/// Search the critical slip surface of one 2D section and its factors of safety.
///
/// Circular candidates are ranked by Bishop simplified and the best are refined by
/// compass search; the critical circle is then refined with Morgenstern-Price (and,
/// with `params.non_circular`, a 12-vertex convex polyline). Spencer, Bishop, and
/// Janbu are reported on the critical surface from the same slice march. Monte Carlo
/// runs on the critical surface when an uncertainty matches a section domain.
///
/// Parameters
/// ----------
/// profile_xy : numpy.ndarray
///     Ground profile, shape `(n, 2)`, `x` strictly increasing. A profile that rises
///     toward `+x` is mirrored internally; results come back in the input frame.
/// strengths : sequence of DomainStrength
///     One strength per layer, top layer first (`len(layer_boundaries_xy) + 1`).
/// layer_boundaries_xy : sequence of numpy.ndarray, default ()
///     Layer contacts, each shape `(m, 2)` with `x` increasing; flat beyond their ends.
///     A point lies in layer `k` when `k` contacts pass above it.
/// bottom_y : float, optional
///     Lowest elevation a slip may reach. Defaults to the lowest ground point minus the
///     slope height.
/// section_azimuth_deg : float, default 90.0
///     Plan azimuth of the profile `+x` axis, used for the apparent dip of bedding.
/// params : SlopeCheckParams, optional
///     Search, slice, and Monte Carlo settings.
/// uncertainty : sequence of StrengthUncertainty, default ()
///     Mohr-Coulomb domains to sample for the probability of failure.
/// acceptance : sequence of SlopeAcceptance, default ()
///     Limits to judge the overall scale against.
///
/// Returns
/// -------
/// SectionSlopeResult
///
/// Raises
/// ------
/// InvalidInput
///     For inconsistent inputs, or uncertainty on a non Mohr-Coulomb domain.
/// SolverError
///     If no trial surface has an admissible solution.
///
/// Examples
/// --------
/// >>> soil = mp.DomainStrength.mohr_coulomb(1, unit_weight_kn_m3=20.0, cohesion_kpa=3.0, friction_deg=19.6)
/// >>> prof = np.array([[0.0, 25.0], [20.0, 25.0], [40.0, 35.0], [70.0, 35.0]])
/// >>> r = mp.check_section_2d(prof, [soil], bottom_y=20.0)  # doctest: +SKIP
#[pyfunction]
#[pyo3(signature = (profile_xy, strengths, *, layer_boundaries_xy = Vec::new(), bottom_y = None, section_azimuth_deg = 90.0, params = None, uncertainty = Vec::new(), acceptance = Vec::new()))]
fn check_section_2d(
    py: Python<'_>,
    profile_xy: PyReadonlyArray2<f64>,
    strengths: Vec<PyRef<PyDomainStrength>>,
    layer_boundaries_xy: Vec<PyReadonlyArray2<f64>>,
    bottom_y: Option<f64>,
    section_azimuth_deg: f64,
    params: Option<PyRef<PySlopeCheckParams>>,
    uncertainty: Vec<PyRef<PyStrengthUncertainty>>,
    acceptance: Vec<PyRef<PySlopeAcceptance>>,
) -> PyResult<PySectionSlopeResult> {
    let p = params_of(params);
    p.validate().map_err(to_py)?;
    let (sec, profile) = section_of(
        &profile_xy,
        &strengths,
        &layer_boundaries_xy,
        bottom_y,
        section_azimuth_deg,
    )?;
    let unc: Vec<StrengthUncertainty> = uncertainty.iter().map(|u| u.inner.clone()).collect();
    let acc: Vec<SlopeAcceptance> = acceptance.iter().map(|a| a.inner.clone()).collect();
    let win = Window::overall(&sec);
    let mut r = py
        .detach(|| check_section(&sec, &profile, &win, &p, &unc, 0))
        .map_err(to_py)?;
    judge(&mut r, "section", &acc);
    Ok(PySectionSlopeResult { inner: r })
}

/// Solve the method of slices on one given slip surface.
///
/// Parameters
/// ----------
/// profile_xy : numpy.ndarray
///     Ground profile, shape `(n, 2)`, `x` strictly increasing. A profile that rises
///     toward `+x` is mirrored internally; results come back in the input frame.
/// strengths : sequence of DomainStrength
///     One strength per layer, top layer first (`len(layer_boundaries_xy) + 1`).
/// slip_xy : numpy.ndarray, optional
///     Slip polyline, shape `(m, 2)`, `x` increasing, ends on the ground.
/// circle : (float, float, float), optional
///     Slip circle `(xc, yc, r)`. Give exactly one of `slip_xy` and `circle`.
/// layer_boundaries_xy : sequence of numpy.ndarray, default ()
///     Layer contacts, each shape `(m, 2)` with `x` increasing; flat beyond their ends.
///     A point lies in layer `k` when `k` contacts pass above it.
/// bottom_y : float, optional
///     Lowest elevation a slip may reach. Defaults to the lowest ground point minus the
///     slope height.
/// section_azimuth_deg : float, default 90.0
///     Plan azimuth of the profile `+x` axis, used for the apparent dip of bedding.
/// moment_point : (float, float), optional
///     Moment centre in the solve frame (`SectionSlopeResult.moment_point`). Defaults
///     to the circle centre, or above the middle of a polyline. Spencer and
///     Morgenstern-Price do not depend on it.
/// params : SlopeCheckParams, optional
///     Slice count, tension crack, and Monte Carlo settings.
/// uncertainty : sequence of StrengthUncertainty, default ()
///     Mohr-Coulomb domains to sample for the probability of failure.
///
/// Returns
/// -------
/// SectionSlopeResult
///     `fos_bishop` is set only for circles.
///
/// Raises
/// ------
/// InvalidInput
///     For a surface that leaves the section or rises above the ground.
/// SolverError
///     If the surface has no admissible solution.
#[pyfunction]
#[pyo3(signature = (profile_xy, strengths, *, slip_xy = None, circle = None, layer_boundaries_xy = Vec::new(), bottom_y = None, section_azimuth_deg = 90.0, moment_point = None, params = None, uncertainty = Vec::new()))]
fn solve_gle_surface(
    py: Python<'_>,
    profile_xy: PyReadonlyArray2<f64>,
    strengths: Vec<PyRef<PyDomainStrength>>,
    slip_xy: Option<PyReadonlyArray2<f64>>,
    circle: Option<(f64, f64, f64)>,
    layer_boundaries_xy: Vec<PyReadonlyArray2<f64>>,
    bottom_y: Option<f64>,
    section_azimuth_deg: f64,
    moment_point: Option<(f64, f64)>,
    params: Option<PyRef<PySlopeCheckParams>>,
    uncertainty: Vec<PyRef<PyStrengthUncertainty>>,
) -> PyResult<PySectionSlopeResult> {
    let p = params_of(params);
    p.validate().map_err(to_py)?;
    let (sec, profile) = section_of(
        &profile_xy,
        &strengths,
        &layer_boundaries_xy,
        bottom_y,
        section_azimuth_deg,
    )?;
    let fx = |x: f64| sec.input_x(x);
    let slip = match (slip_xy, circle) {
        (Some(s), None) => {
            let mut pts = read_xy(&s, "slip_xy")?;
            if sec.mirrored {
                pts = pts.iter().rev().map(|q| [fx(q[0]), q[1]]).collect();
            }
            mineplanning_slope::strength::check_polyline_pub(&pts, "slip_xy").map_err(to_py)?;
            for q in [pts[0], pts[pts.len() - 1]] {
                if (q[1] - sec.ground_y(q[0])).abs() > 1e-6 * sec.height {
                    return Err(invalid("slip_xy must start and end on the ground profile"));
                }
            }
            Slip::Polyline(pts)
        }
        (None, Some((xc, yc, r))) => {
            if !(r > 0.0 && xc.is_finite() && yc.is_finite() && r.is_finite()) {
                return Err(invalid("circle must be finite with a positive radius"));
            }
            Slip::Circle { xc: fx(xc), yc, r }
        }
        _ => return Err(invalid("give exactly one of slip_xy or circle")),
    };
    let ep: EvalParams = p.eval();
    let o = moment_point.map(|(x, y)| [fx(x), y]);
    let sr = py
        .detach(|| evaluate_surface(&sec, &slip, &ep, o))
        .map_err(|r| {
            crate::raise(
                "SolverError",
                format!(
                    "the slip surface has no admissible solution ({})",
                    r.as_str()
                ),
            )
        })?;
    let mut r = SectionSlopeResult::from_surface(&sec, &profile, &sr, None, Default::default());
    let unc: Vec<StrengthUncertainty> = uncertainty.iter().map(|u| u.inner.clone()).collect();
    let mc = py
        .detach(|| {
            run_monte_carlo(
                &sec,
                &sr.slices,
                sr.moment_point,
                sr.mp.lambda,
                &unc,
                &p,
                0,
                None,
            )
        })
        .map_err(to_py)?;
    if let Some(mc) = mc {
        r.pof = Some(mc.pof);
        r.pof_is_upper_bound = mc.upper_bound;
        r.reliability_index = mc.beta;
        r.mc_samples = mc.samples;
        if mc.unsolved > 0 {
            r.rejected_counts.insert("mc_unsolved".into(), mc.unsolved);
        }
    }
    Ok(PySectionSlopeResult { inner: r })
}

#[pyfunction]
#[pyo3(name = "_cut_slope_sections", signature = (strings, slopes, *, section_spacing_m = 100.0, recipe = None))]
fn cut_sections_py(
    strings: Vec<PyRef<PyBenchString>>,
    slopes: PyRef<PySlopeSectorTable>,
    section_spacing_m: f64,
    recipe: Option<PyRef<PyDesignRecipe>>,
) -> PyResult<(Vec<PySlopeSection>, Vec<String>)> {
    if !(section_spacing_m > 0.0 && section_spacing_m.is_finite()) {
        return Err(invalid("section_spacing_m must be positive"));
    }
    let s: Vec<_> = strings.iter().map(|b| b.inner.clone()).collect();
    let (cuts, warnings) = cut_slope_sections(
        &s,
        &slopes.inner,
        section_spacing_m,
        recipe
            .as_ref()
            .and_then(|r| r.inner.params.topography.as_ref()),
    )
    .map_err(to_py)?;
    Ok((
        cuts.into_iter()
            .map(|inner| PySlopeSection { inner })
            .collect(),
        warnings,
    ))
}

#[pyfunction]
#[pyo3(name = "_check_pit_slopes", signature = (strings, grid_args, domain, slopes, strengths, *, params = None, uncertainty = Vec::new(), acceptance = Vec::new(), recipe = None, phreatic = None))]
#[allow(clippy::too_many_arguments)]
fn check_pit_py<'py>(
    py: Python<'py>,
    strings: Vec<PyRef<'py, PyBenchString>>,
    grid_args: crate::GridArgs<'py>,
    domain: PyReadonlyArray1<'py, i32>,
    slopes: PyRef<PySlopeSectorTable>,
    strengths: Vec<PyRef<PyDomainStrength>>,
    params: Option<PyRef<PySlopeCheckParams>>,
    uncertainty: Vec<PyRef<PyStrengthUncertainty>>,
    acceptance: Vec<PyRef<PySlopeAcceptance>>,
    recipe: Option<PyRef<PyDesignRecipe>>,
    phreatic: Option<(PyReadonlyArray2<'py, f64>, PyReadonlyArray2<'py, i64>)>,
) -> PyResult<PySlopeCheckResult> {
    let topo = recipe.and_then(|r| r.inner.params.topography.clone());
    let water = topography_of(phreatic)?;
    let p = params_of(params);
    let s: Vec<_> = strings.iter().map(|b| b.inner.clone()).collect();
    let mats: Vec<DomainStrength> = strengths.iter().map(|m| m.inner.clone()).collect();
    let unc: Vec<StrengthUncertainty> = uncertainty.iter().map(|u| u.inner.clone()).collect();
    let acc: Vec<SlopeAcceptance> = acceptance.iter().map(|a| a.inner.clone()).collect();
    let table = slopes.inner.clone();
    let g = crate::grid(grid_args)?;
    let dom = domain.as_slice()?.to_vec();
    py.detach(|| {
        check_pit_slopes(
            &s,
            Some((&g, &dom)),
            &table,
            &mats,
            &p,
            &unc,
            &acc,
            topo.as_ref(),
            water.as_ref(),
        )
    })
    .map(|inner| PySlopeCheckResult { inner })
    .map_err(to_py)
}

/// Value of `key` in a row dict, `Err` naming the key when it has the wrong type.
fn row_value<'py, T>(row: &Bound<'py, PyDict>, key: &str) -> Result<Option<T>, String>
where
    T: for<'a> FromPyObject<'a, 'py>,
{
    match row.get_item(key) {
        Ok(Some(v)) if !v.is_none() => v
            .extract::<T>()
            .map(Some)
            .map_err(|_| format!("{key:?} has the wrong type")),
        _ => Ok(None),
    }
}

fn row_required<'py, T>(row: &Bound<'py, PyDict>, key: &str) -> Result<T, String>
where
    T: for<'a> FromPyObject<'a, 'py>,
{
    row_value(row, key)?.ok_or_else(|| format!("missing {key:?}"))
}

fn row_keys(row: &Bound<PyDict>, allowed: &[&str]) -> Result<(), String> {
    for k in row.keys() {
        let name = k
            .cast::<PyString>()
            .map(|s| s.to_string())
            .map_err(|_| "keys must be strings".to_string())?;
        if !allowed.contains(&name.as_str()) {
            return Err(format!("unknown key {name:?}"));
        }
    }
    Ok(())
}

/// A strength row built from the keyword arguments of the matching
/// `DomainStrength` constructor, with `model` naming it; not yet validated.
fn strength_row(row: &Bound<PyDict>) -> Result<DomainStrength, String> {
    let model_name: String = row_value(row, "model")?.unwrap_or_else(|| "mohr_coulomb".to_string());
    let common = [
        "model",
        "domain",
        "unit_weight_kn_m3",
        "ru",
        "piezometric_xy",
    ];
    let (model, extra): (StrengthModel, &[&str]) = match model_name.as_str() {
        "mohr_coulomb" => (
            StrengthModel::MohrCoulomb {
                cohesion_kpa: row_required(row, "cohesion_kpa")?,
                friction_deg: row_required(row, "friction_deg")?,
            },
            &["cohesion_kpa", "friction_deg"],
        ),
        "hoek_brown" => (
            StrengthModel::HoekBrown {
                sigma_ci_kpa: row_required(row, "sigma_ci_kpa")?,
                gsi: row_required(row, "gsi")?,
                mi: row_required(row, "mi")?,
                disturbance: row_value(row, "disturbance")?.unwrap_or(0.0),
            },
            &["sigma_ci_kpa", "gsi", "mi", "disturbance"],
        ),
        "bedding_anisotropic" => {
            let knots: Vec<(f64, f64, f64)> = row_required(row, "knots_delta_c_phi")?;
            (
                StrengthModel::Bedding {
                    dip_deg: row_required(row, "dip_deg")?,
                    dip_dir_deg: row_required(row, "dip_dir_deg")?,
                    knots: knots.into_iter().map(|k| [k.0, k.1, k.2]).collect(),
                },
                &["dip_deg", "dip_dir_deg", "knots_delta_c_phi"],
            )
        }
        other => {
            return Err(format!(
                "model {other:?} is not mohr_coulomb, hoek_brown or bedding_anisotropic"
            ));
        }
    };
    let allowed: Vec<&str> = common.iter().chain(extra).copied().collect();
    row_keys(row, &allowed)?;
    let piezometric = match row_value::<PyReadonlyArray2<f64>>(row, "piezometric_xy")? {
        Some(a) => Some(read_xy(&a, "piezometric_xy").map_err(|e| e.to_string())?),
        None => None,
    };
    Ok(DomainStrength {
        domain: row_required(row, "domain")?,
        unit_weight_kn_m3: row_required(row, "unit_weight_kn_m3")?,
        model,
        ru: row_value(row, "ru")?.unwrap_or(0.0),
        piezometric,
    })
}

fn uncertainty_row(row: &Bound<PyDict>) -> Result<StrengthUncertainty, String> {
    row_keys(
        row,
        &[
            "domain",
            "cohesion_mean",
            "cohesion_sd",
            "friction_mean_deg",
            "friction_sd_deg",
            "cohesion_dist",
            "friction_dist",
            "rho_c_phi",
        ],
    )?;
    let dist_of = |key: &str| -> Result<bool, String> {
        let name: String = row_value(row, key)?.unwrap_or_else(|| "normal".to_string());
        dist(&name).map_err(|_| format!("{key} {name:?} is not normal or lognormal"))
    };
    Ok(StrengthUncertainty {
        domain: row_required(row, "domain")?,
        cohesion_lognormal: dist_of("cohesion_dist")?,
        cohesion_mean: row_required(row, "cohesion_mean")?,
        cohesion_sd: row_required(row, "cohesion_sd")?,
        friction_lognormal: dist_of("friction_dist")?,
        friction_mean_deg: row_required(row, "friction_mean_deg")?,
        friction_sd_deg: row_required(row, "friction_sd_deg")?,
        rho_c_phi: row_value(row, "rho_c_phi")?.unwrap_or(0.0),
    })
}

fn acceptance_row(row: &Bound<PyDict>) -> Result<SlopeAcceptance, String> {
    row_keys(row, &["scale", "fos_min", "pof_max", "source"])?;
    let name: String = row_required(row, "scale")?;
    Ok(SlopeAcceptance {
        overall: scale(&name)
            .map_err(|_| format!("scale {name:?} is not inter_ramp or overall"))?,
        fos_min: row_required(row, "fos_min")?,
        pof_max: row_required(row, "pof_max")?,
        source: row_required(row, "source")?,
    })
}

/// Each item as a built object, or a dict row parsed by `parse`; a dict that
/// cannot be parsed adds one error and is left out.
fn rows_of<T: Clone, P: pyo3::PyClass>(
    items: &[Bound<PyAny>],
    what: &str,
    inner: impl Fn(&P) -> T,
    parse: impl Fn(&Bound<PyDict>) -> Result<T, String>,
    errors: &mut Vec<String>,
) -> Vec<T> {
    let mut out = Vec::with_capacity(items.len());
    for (k, item) in items.iter().enumerate() {
        if let Ok(obj) = item.cast::<P>() {
            out.push(inner(&obj.borrow()));
        } else if let Ok(row) = item.cast::<PyDict>() {
            match parse(row) {
                Ok(v) => out.push(v),
                Err(e) => errors.push(format!("{what} row {k}: {e}")),
            }
        } else {
            errors.push(format!(
                "{what} row {k}: expected a {what} object or a dict of its keyword arguments"
            ));
        }
    }
    out
}

/// Validate every slope-check input in one pass and list every error.
///
/// Construction of `DomainStrength`, `StrengthUncertainty` and `SlopeAcceptance` stops
/// at the first bad value. This function takes the same inputs as dicts of their keyword
/// arguments (for example rows read from a geotechnical spreadsheet), or as built objects,
/// and reports every problem at once: each out-of-range value in each row, each domain of
/// `slopes` with no strength row, and each uncertainty on a domain that is not
/// Mohr-Coulomb. `check_pit_slopes` runs the same checks before it solves anything.
///
/// Parameters
/// ----------
/// strengths : sequence of DomainStrength or dict
///     Strength rows. A dict holds the keyword arguments of `DomainStrength.mohr_coulomb`,
///     `hoek_brown` or `bedding_anisotropic` plus `"domain"`, with `"model"` naming the
///     constructor (default `"mohr_coulomb"`).
/// slopes : SlopeSectorTable, optional
///     Slope table whose domains each need a strength row.
/// uncertainty : sequence of StrengthUncertainty or dict, default ()
///     Uncertainty rows; a dict holds the `StrengthUncertainty` keyword arguments and
///     `"domain"`.
/// acceptance : sequence of SlopeAcceptance or dict, default ()
///     Acceptance rows; a dict holds the `SlopeAcceptance` keyword arguments.
///
/// Returns
/// -------
/// list of (str, str)
///     `("error", message)` pairs, one per problem, in input order; empty when every
///     input is valid.
///
/// Examples
/// --------
/// >>> rows = [{"domain": 1, "unit_weight_kn_m3": 0.0, "cohesion_kpa": -1.0, "friction_deg": 95.0}]
/// >>> len(mp.validate_slope_inputs(rows))
/// 3
#[pyfunction]
#[pyo3(name = "validate_slope_inputs", signature = (strengths, *, slopes = None, uncertainty = Vec::new(), acceptance = Vec::new()))]
fn validate_slope_inputs_py(
    strengths: Vec<Bound<PyAny>>,
    slopes: Option<PyRef<PySlopeSectorTable>>,
    uncertainty: Vec<Bound<PyAny>>,
    acceptance: Vec<Bound<PyAny>>,
) -> Vec<(&'static str, String)> {
    let mut errors = Vec::new();
    let s = rows_of(
        &strengths,
        "DomainStrength",
        |o: &PyDomainStrength| o.inner.clone(),
        strength_row,
        &mut errors,
    );
    let u = rows_of(
        &uncertainty,
        "StrengthUncertainty",
        |o: &PyStrengthUncertainty| o.inner.clone(),
        uncertainty_row,
        &mut errors,
    );
    let a = rows_of(
        &acceptance,
        "SlopeAcceptance",
        |o: &PySlopeAcceptance| o.inner.clone(),
        acceptance_row,
        &mut errors,
    );
    let domains: Vec<i32> = slopes
        .map(|t| t.inner.rows().iter().map(|r| r.domain).collect())
        .unwrap_or_default();
    let report = validate_slope_inputs(&domains, &s, &u, &a);
    errors
        .into_iter()
        .map(|m| ("error", m))
        .chain(
            report
                .findings
                .into_iter()
                .map(|f| (f.severity.as_str(), f.message)),
        )
        .collect()
}

pub fn register(m: &Bound<PyModule>) -> PyResult<()> {
    m.add_class::<PyDomainStrength>()?;
    m.add_class::<PyStrengthUncertainty>()?;
    m.add_class::<PySlopeAcceptance>()?;
    m.add_class::<PySlopeCheckParams>()?;
    m.add_class::<PySectionSlopeResult>()?;
    m.add_class::<PySlopeCheckResult>()?;
    m.add_class::<PySlopeSection>()?;
    m.add_function(wrap_pyfunction!(check_section_2d, m)?)?;
    m.add_function(wrap_pyfunction!(solve_gle_surface, m)?)?;
    m.add_function(wrap_pyfunction!(cut_sections_py, m)?)?;
    m.add_function(wrap_pyfunction!(check_pit_py, m)?)?;
    m.add_function(wrap_pyfunction!(validate_slope_inputs_py, m)?)?;
    Ok(())
}
