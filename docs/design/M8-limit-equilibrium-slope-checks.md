# M8: 2D Limit-Equilibrium Slope Checks on Designed Pits

> **Implementation status (done).** The shipped code differs from this note in
> these points. Sections come from the toe and crest strings and the design
> topography, not the surface mesh. Each sector run is sampled every 2 m of crest; one
> section goes through the sample with the largest wall height (daylight elevation
> minus floor toe) and one through the sample nearest every `section_spacing_m` from
> it. Ramps enter a section as the wide berms the bench strings carry, at the bench
> elevation, not as the graded road surface. Crest samples whose normal line leaves
> the pit before the floor toe (beside a ramp exit) are passed over, and a sector run
> with no usable sample is reported as a warning. `SlopeCheckResult.validation`
> and `SectionSlopeResult.validation` are lists of `(severity, message)`, as on
> `DesignedPit`. `fos_bishop` is the smallest Bishop value met in the search and
> `fos_bishop_surface` is Bishop on the final surface. Two signs differ from section 3:
> the horizontal base-force term of the moment residual is `-(y_m - y_O) F_x` with
> `F_x = N sin(alpha) - S cos(alpha)`, and the `lambda f_i` term of the slice normal
> force enters the denominator as `-lambda f_i (sin(alpha) - m cos(alpha))`; the tests
> check both against lever-arm and force-ratio oracles. Pit checks take `ru` pore
> pressure or a 3D phreatic surface (`phreatic_surface`, a mesh whose trace along each
> section line becomes the piezometric line of every domain); 2D piezometric lines stay
> section-only. `validate_slope_inputs` and `check_pit_slopes` accumulate every input
> error (each strength, uncertainty and acceptance value, every domain with no strength)
> into one report before solving. The critical surface gets an advisory warning that
> names the slices with `E < 0` or `N - u l < 0` and quotes the Rankine depth of the
> entry slice; no crack is inserted. `SlopeCheckParams(research=True)` re-searches the
> critical surface in every Monte Carlo trial.

## 1. Purpose and User-Facing Workflow

Milestone 8 introduces `crates/slope` (`mineplanning-slope`) to verify the geotechnical stability of the designed pit walls produced in M7:
1. **Automatic vertical section cutting (`cut_slope_sections`)**: cuts 2D vertical cross-sections normal to each wall sector of a `DesignedPit` (at the point of maximum wall height in each sector and every `section_spacing_m` along the crest), intersecting the designed triangulated pit surface (including actual ramp crossings and interpolated inter-ramp angles) and the 3D geotechnical domain model.
2. **General limit-equilibrium (GLE) method of slices (`solve_gle_surface`, `check_pit_slopes`)**: solves both force and moment equilibrium simultaneously via bracketed bisection on $(F, \lambda)$ for Morgenstern-Price (half-sine interslice function $f(\xi) = \sin(\pi\xi)$, the primary sector FoS) and Spencer (constant $f(\xi) = 1$), and reports Bishop simplified ($F_m(0)$ on circular surfaces) and Janbu simplified ($F_f(0)$ and corrected $f_0 F_f(0)$) from the exact same slice march at $\lambda = 0$.
3. **Circular and non-circular slip-surface search at inter-ramp and overall scales**: searches entry-exit and grid-radius circular families ranked by Bishop, refines the top 10 distinct circles with Morgenstern-Price and pattern search, and optimizes a 12-vertex concave-up non-circular polyline.
4. **Strength models, declared tension cracks, and Gaussian-copula Monte Carlo probability of failure (`PoF`)**: supports Mohr-Coulomb, generalized Hoek-Brown (2002) via Balmer's exact instantaneous tangent $(c_i, \phi_i)$, and bedding-anisotropic strength tables, optional water-filled tension cracks, and adaptive Gaussian-copula Monte Carlo simulation reporting $\hat{p}$ (or the $3/n$ rule-of-three upper bound when zero failures occur) and reliability index $\beta_R$ into an advisory `ValidationReport`.

## 2. Python API and Usage Sketch

### 2.1 Signatures (`mineplanning._mineplanning.pyi`)

```python
from typing import Literal, Sequence
import numpy as np
from numpy.typing import NDArray
from mineplanning import DesignedPit, SlopeSectorTable, ValidationReport

# BlockModel: any __minetypes__ object with kind "block_model", or NumPy arrays.
# Grid: kind "grid", or origin, size, and count arrays.
# Table: a value this library returns (kind "table").

class DomainStrength:
    @staticmethod
    def mohr_coulomb(
        domain: int,
        *,
        unit_weight_kn_m3: float,
        cohesion_kpa: float,
        friction_deg: float,
        ru: float = 0.0,
        piezometric_xy: NDArray[np.float64] | None = None,
    ) -> DomainStrength: ...

    @staticmethod
    def hoek_brown(
        domain: int,
        *,
        unit_weight_kn_m3: float,
        sigma_ci_kpa: float,
        gsi: float,
        mi: float,
        disturbance: float = 0.0,
        ru: float = 0.0,
        piezometric_xy: NDArray[np.float64] | None = None,
    ) -> DomainStrength: ...

    @staticmethod
    def bedding_anisotropic(
        domain: int,
        *,
        unit_weight_kn_m3: float,
        dip_deg: float,
        dip_dir_deg: float,
        knots_delta_c_phi: Sequence[tuple[float, float, float]],
        ru: float = 0.0,
        piezometric_xy: NDArray[np.float64] | None = None,
    ) -> DomainStrength: ...

class StrengthUncertainty:
    def __init__(
        self,
        domain: int,
        *,
        cohesion_dist: Literal["normal", "lognormal"] = "normal",
        cohesion_mean: float,
        cohesion_sd: float,
        friction_dist: Literal["normal", "lognormal"] = "normal",
        friction_mean_deg: float,
        friction_sd_deg: float,
        rho_c_phi: float = 0.0,
    ) -> None: ...

class SlopeAcceptance:
    def __init__(
        self,
        *,
        scale: Literal["inter_ramp", "overall"],
        fos_min: float,
        pof_max: float,
        source: str,
    ) -> None: ...

class SlopeCheckParams:
    def __init__(
        self,
        *,
        n_slices: int = 50,
        section_spacing_m: float = 100.0,
        search_mode: Literal["entry_exit", "grid_radius"] = "entry_exit",
        search_counts: tuple[int, int, int] = (20, 20, 10),
        non_circular: bool = True,
        m_alpha_min: float = 0.2,
        fos_tol: float = 1e-4,
        lambda_max: float = 3.0,
        tension_crack_depth_m: float | None = None,
        tension_crack_water_m: float = 0.0,
        mc_n0: int = 2000,
        mc_n_max: int = 100000,
        mc_cov_target: float = 0.10,
        seed: int = 42,
    ) -> None: ...

class SectionSlopeResult:
    @property
    def sector(self) -> int: ...
    @property
    def domain(self) -> int: ...
    @property
    def scale(self) -> Literal["inter_ramp", "overall"]: ...
    @property
    def profile_xy(self) -> NDArray[np.float64]: ...
    @property
    def critical_slip_xy(self) -> NDArray[np.float64]: ...
    @property
    def fos_morgenstern_price(self) -> float: ...
    @property
    def lambda_morgenstern_price(self) -> float: ...
    @property
    def fos_spencer(self) -> float: ...
    @property
    def lambda_spencer(self) -> float: ...
    @property
    def fos_bishop(self) -> float | None: ...
    @property
    def fos_janbu_uncorrected(self) -> float: ...
    @property
    def fos_janbu_corrected(self) -> float: ...
    @property
    def janbu_f0(self) -> float: ...
    @property
    def slice_table(self) -> Table: ...              # W_i, alpha_i, N_i, S_i, E_i, X_i, u_i per slice
    @property
    def rejected_counts(self) -> dict[str, int]: ...
    @property
    def pof(self) -> float | None: ...
    @property
    def pof_is_upper_bound(self) -> bool: ...
    @property
    def reliability_index(self) -> float | None: ...
    @property
    def mc_samples(self) -> int: ...

class SlopeCheckResult:
    @property
    def sections(self) -> tuple[SectionSlopeResult, ...]: ...
    @property
    def by_sector(self) -> Table: ...
    @property
    def validation(self) -> ValidationReport: ...
    def to_json(self) -> str: ...
    @staticmethod
    def from_json(json_str: str) -> SlopeCheckResult: ...

def check_section_2d(
    profile_xy: NDArray[np.float64],
    strengths: Sequence[DomainStrength],
    *,
    layer_boundaries_xy: Sequence[NDArray[np.float64]] = (),
    params: SlopeCheckParams | None = None,
    uncertainty: Sequence[StrengthUncertainty] = (),
    acceptance: Sequence[SlopeAcceptance] = (),
) -> SectionSlopeResult: ...

def check_pit_slopes(
    designed_pit: DesignedPit,
    model: BlockModel | Grid,
    slopes: SlopeSectorTable,
    strengths: Sequence[DomainStrength],
    *,
    domain: NDArray[np.int32] | NDArray[np.uint32] | str = "domain",
    params: SlopeCheckParams | None = None,
    uncertainty: Sequence[StrengthUncertainty] = (),
    acceptance: Sequence[SlopeAcceptance] = (),
) -> SlopeCheckResult: ...
```

### 2.2 Short Usage Sketch

```python
import mineplanning as mp

# Continuing from M1 and M7: designed, model, slopes
strengths = [
    mp.DomainStrength.mohr_coulomb(
        1,
        unit_weight_kn_m3=26.5,
        cohesion_kpa=180.0,
        friction_deg=36.0,
        ru=0.15,
    )
]
uncertainty = [
    mp.StrengthUncertainty(
        1,
        cohesion_mean=180.0,
        cohesion_sd=35.0,
        friction_mean_deg=36.0,
        friction_sd_deg=3.0,
        rho_c_phi=-0.35,
    )
]
acceptance = [
    mp.SlopeAcceptance(scale="inter_ramp", fos_min=1.20, pof_max=0.10, source="Project Geotech Basis 2026 Table 4"),
    mp.SlopeAcceptance(scale="overall", fos_min=1.30, pof_max=0.05, source="Project Geotech Basis 2026 Table 4"),
]

check = mp.check_pit_slopes(
    designed,
    model,
    slopes,
    strengths,
    uncertainty=uncertainty,
    acceptance=acceptance,
)
print(check.by_sector.to_polars())
```

## 3. Algorithms, Complexity, and Numerical Robustness

### 3.1 Section Cutting and Vertical Slice Discretization

1. **Section placement**:
   For each geotechnical domain and azimuth interval $[\theta_k, \theta_{k+1})$ in `SlopeSectorTable`, cut vertical 2D sections in the plane of the local outward wall normal (one through the maximum wall height in the sector, plus one every `section_spacing_m` along the crest), extending from $1.0 H_{\text{wall}}$ inside the toe to $1.5 H_{\text{wall}}$ behind the crest, and mirror the 2D profile $(x, y)$ so the sliding mass always moves toward $+x$ ($\alpha_i > 0$ where the slip base descends toward $+x$).
2. **Vertical slices**:
   Between slip entry $x_{\text{entry}}$ (or tension-crack bottom $x_c$) and exit $x_{\text{exit}}$, partition the sliding mass into $n = \texttt{n\_slices}$ (default $50$) vertical slices of equal width $b_i = (x_{\text{exit}} - x_{\text{entry}}) / n$:
   - Base chord inclination $\alpha_i = \arctan\bigl((y_{\text{base}, i-1} - y_{\text{base}, i}) / b_i\bigr)$, base chord length $\ell_i = b_i / \cos\alpha_i$.
   - Slice weight $W_i = \sum_{m} \gamma_m A_{i,m}$ integrated across material layers in column $i$ by Simpson's rule (left, midpoint, right).
   - Pore water pressure at base midpoint: $u_i = r_u W_i / b_i$ under $r_u$ mode, or $u_i = \gamma_w \max(0,\; y_{\text{pz}}(x_i) - y_{\text{base}}(x_i))$ with $\gamma_w = 9.81\text{ kN/m}^3$ under a piezometric line.

### 3.2 General Limit-Equilibrium (GLE) Slice March and Root Bracket

For a trial pair $(F, \lambda)$ with interslice shear function $X_i = \lambda f(\xi_i) E_i$ where $\xi_i = (x_i - x_{\text{entry}}) / (x_{\text{exit}} - x_{\text{entry}}) \in [0, 1]$ ($f(\xi) = \sin(\pi\xi)$ for Morgenstern-Price, $f(\xi) = 1$ for Spencer):
1. **Left-to-right slice march ($i = 1 \dots n$)**:
   Start with $E_0 = P_w = \tfrac{1}{2}\gamma_w z_w^2 \ge 0$ (zero when no water-filled tension crack is declared) and $f_0 = 0$.
   Let $m_i = \tan\phi'_i / F$ and $a_i = (c'_i - u_i \tan\phi'_i)\ell_i / F$. The denominator of slice $i$ is:
   $$D_i(F, \lambda) = \cos\alpha_i + m_i \sin\alpha_i + \lambda f_i (\sin\alpha_i - m_i \cos\alpha_i)$$
   **Shield 1 & Shield 3 (No $m_\alpha$ clamping and pole rejection)**: if $\min_{1 \le i \le n} D_i(F, \lambda) \le 0$, the trial $(F, \lambda)$ lies beyond a vertical equilibrium pole and is immediately flagged inadmissible (never clamped).
   Otherwise, compute normal force $N_i$, mobilized shear $S_i$, and down-slope interslice normal force $E_i$:
   $$N_i = \frac{W_i - a_i \sin\alpha_i + \lambda f_{i-1} E_{i-1} - \lambda f_i (E_{i-1} - a_i \cos\alpha_i)}{D_i}$$
   $$S_i = m_i N_i + a_i, \qquad E_i = N_i(\sin\alpha_i - m_i \cos\alpha_i) - a_i \cos\alpha_i + E_{i-1}$$
2. **Force and moment residuals**:
   - **Force equilibrium residual**: $R_f(F, \lambda) = E_n$.
   - **Moment equilibrium residual about point $O = (x_O, y_O)$**: because internal interslice forces $(E_i, X_i)$ cancel in pairwise action-reaction across slice interfaces, the total external plus base moment about $O$ is:
     $$R_m(F, \lambda) = -P_w (y_w - y_O) + \sum_{i=1}^n \Bigl[ -W_i (\bar{x}_i - x_O) + (N_i \sin\alpha_i - S_i \cos\alpha_i)(\bar{y}_{\text{base},i} - y_O) + (N_i \cos\alpha_i + S_i \sin\alpha_i)(\bar{x}_i - x_O) \Bigr]$$
3. **Bracketed bisection for $F_f(\lambda)$, $F_m(\lambda)$, and $\lambda^*$ (Shield 2)**:
   - For a fixed $\lambda$, scan $F$ downward from $F = 20.0$ to $F = 0.05$ on a 60-point geometric grid, stopping above the first pole where $\min_i D_i \le 0$. Locate the largest admissible sign-change bracket of $R_f(F, \lambda)$ (for $F_f(\lambda)$) and of $R_m(F, \lambda)$ (for $F_m(\lambda)$) and bisect each in 50 halvings to $10^{-11}$.
   - **Exact $\lambda = 0$ identities**: at $\lambda = 0$, $D_i = \cos\alpha_i + (\tan\phi'_i / F)\sin\alpha_i = m_{\alpha, i}$, so $F_m(0)$ about the circle centre equals Bishop simplified and $F_f(0)$ equals Janbu simplified uncorrected. Janbu's empirical correction factor (Janbu, 1973; Fredlund and Krahn, 1977) is:
     $$f_0 = 1 + b_1\left[\frac{d}{L} - 1.4\left(\frac{d}{L}\right)^2\right], \qquad b_1 = \begin{cases} 0.69 & \text{if } \phi' = 0 \text{ ($c$-only)} \\ 0.31 & \text{if } c' = 0 \text{ ($\phi$-only)} \\ 0.50 & \text{if } c' > 0 \text{ and } \phi' > 0 \text{ ($c$-$\phi$)} \end{cases}$$
     where $L$ is the chord length from slip entry to exit and $d$ is the maximum depth of the slip surface perpendicular to that chord (clamped to $d/L \le 0.35$).
   - **Outer $\lambda^*$ root**: scan $\lambda$ outward from $0$ in steps of $\Delta\lambda = 0.05$ up to $|\lambda| \le \lambda_{\max} = 3.0$, locate the first bracket $[\lambda_a, \lambda_b]$ where $\Delta F(\lambda) = F_m(\lambda) - F_f(\lambda)$ changes sign with both roots admissible, and bisect $\lambda^*$ in 40 halvings until $|F_m(\lambda^*) - F_f(\lambda^*)| < 10^{-8}$.
   - Reject the trial surface if $\min_i D_i(F^*, \lambda^*) < m_{\alpha,\min} = 0.2$ (`rejected_counts["m_alpha"] += 1`) or if no crossing exists (`rejected_counts["no_root"] += 1`).
   - **Self-check (Shield 5)**: evaluate $R_m(F^*, \lambda^*)$ at a second shifted moment point $O' = O + (10\text{ m}, 10\text{ m})$; since both $\sum F_x = 0$, $\sum F_y = 0$, and $\sum M_O = 0$ hold at $(F^*, \lambda^*)$, $|F^*(O') - F^*(O)| < 10^{-6}$ holds for every circular and non-circular surface.

### 3.3 Hoek-Brown (2002) Instantaneous Tangent and Bedding Anisotropy

1. **Generalized Hoek-Brown (Hoek, Carranza-Torres, and Corkum, 2002) via Balmer's tangent**:
   With $m_b = m_i \exp\bigl((\mathrm{GSI} - 100)/(28 - 14 D)\bigr)$, $s = \exp\bigl((\mathrm{GSI} - 100)/(9 - 3 D)\bigr)$, and $a = \frac{1}{2} + \frac{1}{6}(e^{-\mathrm{GSI}/15} - e^{-20/3})$, at minor principal stress $\sigma'_3 \ge -s \sigma_{ci} / m_b$:
   $$\sigma'_1 = \sigma'_3 + \sigma_{ci}\left(m_b \frac{\sigma'_3}{\sigma_{ci}} + s\right)^a, \qquad k = \frac{d\sigma'_1}{d\sigma'_3} = 1 + a m_b \left(m_b \frac{\sigma'_3}{\sigma_{ci}} + s\right)^{a-1}$$
   Balmer's tangent point $(\sigma'_n, \tau)$ on the Mohr circle is:
   $$\sigma'_n(\sigma'_3) = \sigma'_3 + \frac{\sigma'_1 - \sigma'_3}{k + 1}, \qquad \tau = \frac{(\sigma'_1 - \sigma'_3)\sqrt{k}}{k + 1}, \qquad \sin\phi'_i = \frac{k - 1}{k + 1}, \qquad c'_i = \tau - \sigma'_n \tan\phi'_i$$
   Because $\sigma'_n(\sigma'_3)$ is strictly increasing, bisection inverts $\sigma'_3(\sigma'_{n,i})$ at each slice's current effective normal stress $\sigma'_{n,i} = \max(0,\; N_i / \ell_i - u_i)$, and the outer loop alternates updating $(c'_i, \phi'_i)$ and solving the GLE until $|\Delta F^*| < 10^{-6}$ (iteration count not measured; seeded from the Fellenius initial normal stress $W_i \cos^2\alpha_i / b_i$).
2. **Bedding-anisotropic strength**:
   In a section with sliding azimuth $\theta_s$, a bedding plane of true dip $\delta_t$ and dip direction $\theta_d$ has apparent dip $\delta = \arctan\bigl(\tan\delta_t \cos(\theta_d - \theta_s)\bigr)$, and slice $i$ linearly interpolates $(c'_i, \phi'_i)$ from the declared knot table at angular difference $\Delta_i = \min\bigl(|\alpha_i - \delta|, 90^\circ\bigr)$.

### 3.4 Gaussian-Copula Monte Carlo Probability of Failure

1. **Correlated sampling by rejection-redrawn Gaussian copula**:
   For each domain with correlation $\rho \in (-1, 1)$, form the $2 \times 2$ Cholesky factor $L = \begin{pmatrix} 1 & 0 \\ \rho & \sqrt{1 - \rho^2} \end{pmatrix}$. For trial $t$ on section $s$, derive an independent `Xoshiro256PlusPlus` stream from `(seed, s, t)`, draw standard normals $(z_1, z_2)$ by Box-Muller, compute $(w_1, w_2)^\top = L (z_1, z_2)^\top$, and map $u_1 = \Phi(w_1), u_2 = \Phi(w_2)$ through the inverse CDF of the normal or lognormal marginals for $(c', \phi')$. If $c' < 0$ or $\phi' \notin (0^\circ, 90^\circ)$, reject and redraw from the same stream (never clipping to zero, which would create a false point mass at $c' = 0$).
2. **Adaptive doubling and rule-of-three bound**:
   Evaluate $F^*$ on the critical slip surface in batches doubling from $n_0 = 2\,000$ up to $n_{\max} = 100\,000$, stopping early when $\mathrm{CoV}(\hat{p}) = \sqrt{(1 - \hat{p})/(n \hat{p})} \le \texttt{mc\_cov\_target} = 0.10$. If $k = 0$ failures occur after $n$ trials, report the 95% rule-of-three upper bound $\hat{p} = 3 / n$ with `pof_is_upper_bound = True`.

## 4. Data Structures and Rust Crate / Module Layout

```text
crates/slope/
├── Cargo.toml
└── src/
    ├── lib.rs
    ├── section.rs      # Section cutting normal to wall sectors from DesignedPit & BlockGrid
    ├── strength.rs     # MohrCoulomb, HoekBrown (Balmer bisection), BeddingAnisotropic, PorePressure
    ├── gle.rs          # Slice discretization, GLE march, F_f / F_m / lambda* bisection, Bishop & Janbu
    ├── search.rs       # Entry-exit & grid-radius circular search, pattern refine, 12-vertex non-circular
    └── montecarlo.rs   # Gaussian-copula sampling, adaptive CoV loop, rule-of-three bound, reporting
```

## 5. Acceptance Tests and Mass/Metal Balance Assertions

Test file: `python/tests/test_m8_slope_stability.py`

1. **`test_acads_1a_homogeneous_benchmark`**:
   - On the published ACADS 1(a) homogeneous slope ($2\text{H}:1\text{V}$, height $10$ m, toe at $(20, 25)$, crest at $(40, 35)$, base at $y = 20$, $\gamma = 20.0\text{ kN/m}^3$, $c' = 3.0\text{ kPa}$, $\phi' = 19.6^\circ$, dry), assert grid-and-radius circular search plus refinement yields Bishop simplified, Spencer, and Morgenstern-Price factors of safety all within $[0.98, 1.02]$ (matching the referee value $1.00$ within $\pm 0.02$ and the blueprint oracle $0.984\text{--}0.986$ within $0.002$), and 50 slices agree with 400 slices within $0.5\%$.
2. **`test_gle_moment_point_invariance_and_lambda_zero_identities`**:
   - On a non-circular 12-vertex slip surface (with and without a water-filled tension crack $P_w = \frac{1}{2}\gamma_w z_w^2$), assert Spencer and Morgenstern-Price $(F^*, \lambda^*)$ are invariant to shifting the moment center $O$ by $(+25\text{ m}, +40\text{ m})$ within $10^{-6}$.
   - At $\lambda = 0$, assert $F_m(0)$ about the circle centre equals the exact Bishop lever-arm moment ratio within $10^{-7}$ and $F_f(0)$ equals the exact Janbu simplified force ratio within $10^{-7}$.
3. **`test_slice_mass_and_force_equilibrium_balance`**:
   - **Mass and force/moment balance assertion**: on a 2-layer designed pit section cut from M7:
     - Total sliding slice weight $\sum_{i=1}^n W_i$ equals the exact polygon-layer area integral $\sum_m \gamma_m \operatorname{area}(\text{SlipPolygon} \cap \text{Domain}_m)$ within $10^{-6}$ relative error (and within $10^{-12}$ on piecewise-linear layer boundaries).
     - At the converged $(F^*, \lambda^*)$ reported in `result.slice_table`, the global horizontal force balance $|E_0 - E_n + \sum_{i=1}^n (N_i \sin\alpha_i - S_i \cos\alpha_i)| \le 10^{-7} \sum_i W_i$, the global vertical force balance $|\sum_{i=1}^n (N_i \cos\alpha_i + S_i \sin\alpha_i - W_i)| \le 10^{-7} \sum_i W_i$, and the global moment residual $|R_m(F^*, \lambda^*)| \le 10^{-7} \sum_i W_i H_{\text{wall}}$ all hold simultaneously, **and** every individual slice $i \in \{1, \dots, n\}$ satisfies both slice horizontal equilibrium $|(E_{i-1} - E_i) + N_i \sin\alpha_i - S_i \cos\alpha_i| \le 10^{-11} W_i$ and slice vertical equilibrium $|(X_{i-1} - X_i) + N_i \cos\alpha_i + S_i \sin\alpha_i - W_i| \le 10^{-11} W_i$ where $X_i = \lambda^* f(\xi_i) E_i$.
4. **`test_hoek_brown_anisotropy_and_monte_carlo_copula`**:
   - Verify Balmer's tangent point lies on the generalized Hoek-Brown envelope ($\mathrm{GSI}=35, m_i=10$) to $10^{-5}$ and matches the infinite-slope closed form on a $L/z = 800$ slab within $1.5\%$.
   - Verify Gaussian-copula Monte Carlo PoF on a cohesionless slope ($c'=0$, normal $\phi'$) matches the analytical normal CDF $\Phi((\beta - \mu_\phi)/\sigma_\phi)$ within 4 standard errors, negative correlation $\rho = -0.5$ yields strictly lower PoF than $\rho = 0.0$ when $\bar{F} > 1$, zero failures return `pof == 3.0 / mc_samples` with `pof_is_upper_bound == True`, and results are bit-identical across `RAYON_NUM_THREADS=1, 2, 8`.

## 6. Published Benchmark Problems and References

1. **ACADS Slope Stability Referee Benchmark Suite**:
   - Donald, I. B., and Giam, P. S. K. (1989). Soil slope stability programs review. *Association for Computer Aided Design (ACADS) Publication No. U255*, Melbourne, Australia.
   - Giam, P. S. K., and Donald, I. B. (1989). Example problems for testing soil slope stability programs. *Civil Engineering Research Report No. 8/1989*, Monash University, Australia.
2. **Method of Slices Limit Equilibrium**:
   - Bishop, A. W. (1955). The use of the slip circle in the stability analysis of slopes. *Geotechnique*, 5(1), 7-17.
   - Morgenstern, N. R., and Price, V. E. (1965). The analysis of the stability of general slip surfaces. *Geotechnique*, 15(1), 79-93.
   - Spencer, E. (1967). A method of analysis of the stability of embankments assuming parallel inter-slice forces. *Geotechnique*, 17(1), 11-26.
   - Whitman, R. V., and Bailey, W. A. (1967). Use of computers for slope stability analysis. *Journal of the Soil Mechanics and Foundations Division, ASCE*, 93(SM4), 475-498.
   - Janbu, N. (1973). Slope stability computations. In Hirschfeld, R. C., and Poulos, S. J. (eds.), *Embankment-Dam Engineering: Casagrande Volume*, John Wiley & Sons, New York, 47-86.
   - Fredlund, D. G., and Krahn, J. (1977). Comparison of slope stability methods of analysis. *Canadian Geotechnical Journal*, 14(3), 429-439.
3. **Generalized Hoek-Brown Criterion and Open-Pit Slope Design**:
   - Balmer, G. (1952). A general analytic solution for Mohr's envelope. *Proceedings of the American Society for Testing and Materials (ASTM)*, 52, 1260-1271.
   - Hoek, E., Carranza-Torres, C., and Corkum, B. (2002). Hoek-Brown failure criterion - 2002 edition. *Proceedings of the North American Rock Mechanics Symposium (NARMS-TAC)*, Toronto, 1, 267-273.
   - Read, J., and Stacey, P. (2009). *Guidelines for Open Pit Slope Design*. CSIRO Publishing, Melbourne.

## 7. Risks and What Is Deliberately Left Out

### 7.1 Risks and Mitigations
- **False sign changes across vertical equilibrium poles $D_i = 0$**: in the method of slices, $R_f(F, \lambda)$ and $R_m(F, \lambda)$ have vertical asymptotes where $D_i(F, \lambda) = 0$ at small $F$; a naive secant or unguarded bisection can converge to a pole rather than a physical root. Mitigation: Shield 3 scans downward from $F = 20.0$ and rejects any interval containing $\min_i D_i \le 0$, and Shield 1 rejects any converged surface with $\min_i D_i < 0.2$ rather than clamping $D_i$.
- **Silent auto-flattening of pit walls**: if a slope check modified `SlopeSectorTable` automatically, the designed pit and the precedence graph would silently diverge from the declared geotechnical table. Mitigation: `check_pit_slopes` is strictly advisory; it reports warnings in `ValidationReport` and never mutates slope angles.

### 7.2 Deliberately Left Out
- **Built-in default FoS/PoF acceptance tables**: consequence classes are site-specific; `SlopeAcceptance` requires the caller to state `fos_min`, `pof_max`, and the project reference `source`.
- **2D/3D finite-element stress or strength-reduction solvers, groundwater seepage PDEs, seismic pseudo-static loads ($k_h$), and rock-bolt reinforcement**: out of scope for `mineplanning`.
