"""Value a synthetic block model and build its slope precedence.

The model is a 40 x 40 x 15 grid of 10 m blocks with a lognormal copper grade.
Two geotechnical domains split it east and west, and the east domain is flatter
on its north wall. The last part reads revenue and cost per tonne from block attributes.
"""

import mineplanning as mp
import numpy as np

nx, ny, nz = 40, 40, 15
n = nx * ny * nz
rng = np.random.default_rng(42)
ix = np.tile(np.arange(nx), ny * nz)
columns = {
    "density": np.full(n, 2.75),
    "cu": rng.lognormal(mean=-0.8, sigma=0.5, size=n),
    "domain": np.where(ix < nx // 2, 1, 2).astype(np.int32),
}


class Blocks:
    """Any object whose __minetypes__() has kind "block_model" is a valid input.

    The protocol hands out the stored arrays, so every call sees the same data.
    """

    def __minetypes__(self):
        return {
            "protocol": 1,
            "kind": "block_model",
            "layout": "regular",
            "origin": np.array([1000.0, 2000.0, 100.0]),
            "size": np.array([10.0, 10.0, 10.0]),
            "count": np.array([nx, ny, nz]),
            "rotation": np.zeros(3),
            "columns": columns,
            "units": {"density": "t/m3", "cu": "%"},
            "categories": {},
            "crs": None,
            "length_unit": "m",
        }


model = Blocks()

slopes = mp.SlopeSectorTable(
    [
        mp.SlopeSectorRow(
            1, 0.0, face_angle_deg=65.0, bench_height_m=10.0, berm_width_m=6.0, min_berm_width_m=4.0
        ),
        mp.SlopeSectorRow(
            2, 0.0, face_angle_deg=60.0, bench_height_m=10.0, berm_width_m=7.0, min_berm_width_m=4.5
        ),
        mp.SlopeSectorRow(
            2, 180.0, face_angle_deg=65.0, bench_height_m=10.0, berm_width_m=5.0, min_berm_width_m=4.0
        ),
    ],
    interp="cosine",
)
for azimuth in (0.0, 90.0, 180.0):
    print(f"domain 2 inter-ramp angle at {azimuth:5.1f} deg: {slopes.inter_ramp_angle(2, azimuth):.2f}")

graph = mp.build_slope_precedence(model, slopes, max_bench_span=6)
print(graph)

econ = mp.EconomicModel(
    [
        mp.Destination("waste", kind="waste", mining_cost_per_t=2.50),
        mp.Destination(
            "mill",
            grade_attr="cu",
            price=8500.0,
            selling_cost=500.0,
            recovery=0.88,
            grade_scale=0.01,
            mining_cost_per_t=2.50,
            processing_cost_per_t=14.00,
        ),
    ]
)
print(f"mill marginal cut-off: {econ.marginal_cutoff('mill'):.3f} % Cu")
print(f"mill break-even cut-off: {econ.breakeven_cutoff('mill'):.3f} % Cu")

val = mp.evaluate_economics(model, econ)
ore = val.ore_tonnes > 0
print(f"ore blocks: {ore.sum()} of {n}, value of all ore: {val.value[ore].sum():,.0f}")

# Mining every ore block also mines every block above it in the slope cone.
pit = graph.closure_of(ore)
print(f"blocks in the closure of the ore: {pit.sum()}, value {val.value[pit].sum():,.0f}")

rock = columns["density"] * 1000.0
assert np.isclose(val.tonnes.sum(), rock.sum(), rtol=1e-12)
assert np.isclose(val.contained_metal.sum(), (rock * columns["cu"] * 0.01)[ore].sum(), rtol=1e-12)
assert graph.is_closed(pit)

# Recovery that rises with grade, and a mining cost per domain, as block attributes.
recovery = np.minimum(0.92, 0.70 + 0.4 * columns["cu"])
columns["smelter_return"] = 0.01 * columns["cu"] * recovery * (8500.0 - 500.0)
columns["rock_cost"] = np.where(columns["domain"] == 1, 2.20, 2.90)
by_block = mp.EconomicModel(
    [
        mp.Destination("waste", kind="waste", cost_per_t_attr="rock_cost"),
        mp.Destination(
            "mill",
            grade_attr="cu",
            grade_scale=0.01,
            processing_cost_per_t=14.00,
            revenue_per_t_attr="smelter_return",
            cost_per_t_attr="rock_cost",
        ),
    ]
)
val = mp.evaluate_economics(model, by_block)
ore = val.ore_tonnes > 0
print(f"ore blocks with grade-dependent recovery: {ore.sum()}, value {val.value[ore].sum():,.0f}")
margin = columns["smelter_return"] - 14.00
assert np.allclose(val.value, rock * (np.maximum(margin, 0.0) - columns["rock_cost"]), rtol=1e-9)
