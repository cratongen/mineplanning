"""Generate underground stope candidates with dilution skins and section DP.

A planar framework with strike 0 runs u along grid +y and w along grid +x, from footwall to
hangingwall. A gold vein 5 m wide (horizontal) dips 76 degrees through a low-grade halo. The
lattice leans toward the footwall as it climbs, so the model extends past it on both sides.
"""

import mineplanning as mp
import numpy as np

dip_deg = 76.0
origin = np.array([-20.0, 0.0, -5.0])
size = np.array([1.0, 2.0, 5.0])
count = np.array([52, 20, 14])
nx, ny, nz = count
iz, iy, ix = np.meshgrid(np.arange(nz), np.arange(ny), np.arange(nx), indexing="ij")
cx = origin[0] + (ix.ravel() + 0.5) * size[0]
cz = origin[2] + (iz.ravel() + 0.5) * size[2]
w = cx + cz / np.tan(np.radians(dip_deg))  # lattice coordinate across the vein
density = np.full(cx.size, 2.85)
au_gpt = np.where(np.abs(w - 12.0) <= 2.5, 6.5, 0.4)


class Blocks:
    """Any object whose __minetypes__() has kind "block_model" is a valid input."""

    def __minetypes__(self) -> dict:
        return {
            "protocol": 1,
            "kind": "block_model",
            "layout": "regular",
            "origin": origin,
            "size": size,
            "count": count,
            "columns": {"density": density, "au": au_gpt},
            "units": {"density": "t/m3", "au": "g/t"},
            "categories": {},
            "crs": None,
            "length_unit": "m",
        }


model = Blocks()

fw = mp.StopeFramework.planar(
    model,
    origin=(0.0, 0.0, 0.0),
    strike_deg=0.0,
    dip_deg=dip_deg,
    section_spacing_m=2.0,
    level_interval_m=15.0,
    cell_m=1.0,
    u_count=20,
    v_count=4,
    w_count=30,
)
rules = mp.StopeRules(
    length_m=(6.0, 12.0),
    true_width_m=(3.0, 10.0),
    skins_m=(0.5, 0.5, 0.3, 0.3),
    cutoff_grade=2.5,
    grade_attr="au",
    wall_step_cells=1,
    objective="total_subject_to_cutoff",
)
econ = mp.EconomicModel(
    [
        mp.Destination("waste", kind="waste", mining_cost_per_t=0.0),
        mp.Destination(
            "mill",
            kind="process",
            grade_attr="au",
            price=65.0,
            recovery=0.92,
            grade_scale=1.0,
            mining_cost_per_t=45.0,
            processing_cost_per_t=25.0,
        ),
    ]
)

pool = mp.generate_stope_candidates(fw, rules, econ, model)
table = pool.to_table(include_rejected=False)
rejections = pool.rejection_summary()
print(pool)
print(f"viable stopes in table: {len(table)}, rejection rows: {len(rejections)}")

best = max(pool.viable_candidates, key=lambda c: c.value)
print(
    f"best candidate id={best.id} on level {best.level}: "
    f"diluted_tonnes={best.diluted_tonnes:,.1f} t, "
    f"diluted_grade={best.diluted_grade:.2f} g/t, "
    f"value={best.value:,.0f}"
)

# Mass, metal and true-width checks on every candidate.
for c in pool.candidates:
    assert np.isclose(c.designed_tonnes + c.skin_tonnes, c.diluted_tonnes, rtol=1e-12)
    assert np.isclose(c.designed_metal + c.skin_metal, c.diluted_metal, rtol=1e-12)
    assert np.isclose(c.diluted_grade, c.diluted_metal / c.diluted_tonnes, rtol=1e-12)
    assert np.all((c.true_widths >= 3.0 - 1e-9) & (c.true_widths <= 10.0 + 1e-9))
