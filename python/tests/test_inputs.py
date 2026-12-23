"""Protocol and NumPy inputs, rotation, air, errors, and serialization."""

import pickle

import mineplanning as mp
import numpy as np
import pytest
from conftest import Blocks, row, split_cells

SLOPES = mp.SlopeSectorTable([row(1, 0.0, 45.0)])


def test_grid_kind_with_3d_columns_matches_block_model():
    class Grid:
        def __minetypes__(self):
            return {
                "protocol": 1,
                "kind": "grid",
                "origin": (0.0, 0.0, 0.0),
                "size": (10.0, 10.0, 10.0),
                "count": (4, 3, 2),
                "rotation": (0.0, 0.0, 0.0),
                "columns": {},
                "units": {},
                "categories": {},
                "crs": None,
                "length_unit": "m",
            }

    domain = np.ones((2, 3, 4), dtype=np.int64)
    from_grid = mp.build_slope_precedence(Grid(), SLOPES, domain=domain, density=None, max_bench_span=2)
    model = Blocks((4, 3, 2), columns={"domain": domain.ravel()})
    from_model = mp.build_slope_precedence(model, SLOPES, density=None, max_bench_span=2)
    as_mapping = {
        "origin": (0, 0, 0),
        "size": (10, 10, 10),
        "count": (4, 3, 2),
        "columns": {"domain": domain},
    }
    from_mapping = mp.build_slope_precedence(as_mapping, SLOPES, density=None, max_bench_span=2)
    assert from_grid == from_model == from_mapping
    # Vertical neighbour of block (0, 0, 0) is block nx * ny.
    assert 12 in from_grid.predecessors_of(0)


def test_masked_model_drops_absent_cells():
    count = (3, 3, 2)
    full = mp.build_slope_precedence(
        Blocks(count, columns={"domain": np.ones(18, np.int32)}), SLOPES, density=None
    )
    index = np.arange(18, dtype=np.uint64)
    masked = Blocks(count, layout="masked", index=index, columns={"domain": np.ones(18, np.int32)})
    assert mp.build_slope_precedence(masked, SLOPES, density=None) == full
    keep = index[index != 13]
    sparse = Blocks(count, layout="masked", index=keep, columns={"domain": np.ones(17, np.int32)})
    graph = mp.build_slope_precedence(sparse, SLOPES, density=None, reduce=False)
    assert graph.n_nodes == 17
    # Row 4 is parent cell 4 = (1, 1, 0). A 45 degree cone on cubes reaches the four
    # edge neighbours one bench up; the vertical neighbour, cell 13, is absent.
    assert set(graph.predecessors_of(4).tolist()) == {int(np.searchsorted(keep, c)) for c in (10, 12, 14, 16)}


def test_air_blocks_get_no_arcs():
    n = 4 * 4 * 3
    density = np.full(n, 2.5)
    density[-16:] = np.nan
    density[5] = 0.0
    model = Blocks((4, 4, 3), columns={"domain": np.ones(n, np.int32), "density": density})
    graph = mp.build_slope_precedence(model, SLOPES)
    air = ~(density > 0)
    arcs = graph.arcs
    assert not air[arcs[:, 0]].any() and not air[arcs[:, 1]].any()


def test_rotation_about_vertical_turns_the_wall_azimuths():
    n = 9 * 9 * 3
    domain = np.ones(n, np.int32)
    north_flat = mp.SlopeSectorTable([row(1, 0.0, 30.0), row(1, 180.0, 60.0)])
    # Turning the grid 90 degrees points local +v East, so world North is local azimuth 270.
    west_flat = mp.SlopeSectorTable([row(1, 90.0, 60.0), row(1, 270.0, 30.0)])
    turned = Blocks((9, 9, 3), columns={"domain": domain}, rotation=np.array([90.0, 0.0, 0.0]))
    level = Blocks((9, 9, 3), columns={"domain": domain})
    a = mp.build_slope_precedence(turned, north_flat, density=None, max_bench_span=2)
    b = mp.build_slope_precedence(level, west_flat, density=None, max_bench_span=2)
    assert a == b
    tilted = Blocks((9, 9, 3), columns={"domain": domain}, rotation=np.array([0.0, 10.0, 0.0]))
    with pytest.raises(mp.InvalidInput, match="dip"):
        mp.build_slope_precedence(tilted, SLOPES, density=None)


def test_contact_takes_the_flatter_domain():
    nx, ny, nz = 12, 1, 3
    ix = np.tile(np.arange(nx), ny * nz)
    domain = np.where(ix < 6, 1, 2).astype(np.int32)
    slopes = mp.SlopeSectorTable([row(1, 0.0, 70.0, face=80.0), row(2, 0.0, 30.0)])
    graph = mp.build_slope_precedence(
        Blocks((nx, ny, nz), columns={"domain": domain}), slopes, density=None, reduce=False
    )
    # Block (5, 0, 0) sits in the 70 deg domain right beside the 30 deg domain (ix >= 6).
    # Ray-tracing east accumulates 0.5*cot(70) + 0.5*cot(30) = 10.5 m one bench up (dx = 1)
    # and 0.5*cot(70) + 1.5*cot(30) = 27.8 m two benches up (dx = 2, not 3); west of it
    # the 70 degree domain moves one block sideways only after three benches.
    above = set(graph.predecessors_of(5).tolist())
    assert above == {nx + 5, nx + 6, 2 * nx + 6, 2 * nx + 7}


def test_depth_cost_below_reference():
    econ = mp.EconomicModel(
        [mp.Destination("waste", kind="waste", mining_cost_per_t=1.0, depth_cost_per_t_m=0.1)]
    )
    val = econ.evaluate(Blocks((1, 1, 3)), np.full(3, 2.0))
    # Top centroid z = 25. Bench 0 is 20 m deeper.
    np.testing.assert_allclose(val.value, [-2000.0 * 3.0, -2000.0 * 2.0, -2000.0], rtol=1e-15)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"protocol": 2}, "protocol 2"),
        ({"kind": "mesh"}, "kind 'mesh'"),
        ({"layout": "subblocked"}, "sub-blocked"),
        ({"layout": "masked"}, "needs 'index'"),
        ({"count": np.array([2, 0, 1])}, "count"),
        ({"size": np.array([1.0, -1.0, 1.0])}, "size"),
        ({"origin": np.array([0.0, 0.0])}, "origin"),
    ],
)
def test_bad_protocol_dicts_name_the_key(change, message):
    model = Blocks((2, 2, 1), columns={"domain": np.ones(4, np.int32)})
    model.extra.update(change)
    with pytest.raises(mp.InvalidInput, match=message):
        mp.build_slope_precedence(model, SLOPES, density=None)


def test_open_pit_entry_points_reject_subblocked_models():
    count = (2, 2, 2)
    cols = {"domain": np.ones(8, np.int32), "density": np.full(8, 2.7), "au": np.ones(8)}
    sub = Blocks(count, **split_cells(count, cols, [((0, 0, 0), (1, 1, 0.5)), ((0, 0, 0.5), (1, 1, 1))]))
    econ = mp.EconomicModel(
        [
            mp.Destination("waste", kind="waste", mining_cost_per_t=1.0),
            mp.Destination("mill", grade_attr="au", price=10.0, processing_cost_per_t=2.0),
        ]
    )
    graph = mp.build_slope_precedence(Blocks(count, columns=cols), SLOPES)
    for call in (
        lambda: mp.evaluate_economics(sub, econ),
        lambda: mp.build_slope_precedence(sub, SLOPES),
        lambda: mp.solve_ultimate_pit(sub, graph, econ),
        lambda: mp.solve_nested_shells(sub, graph, econ),
        lambda: mp.solve_realisation_pits(sub, graph, econ, grades={"au": np.ones((16, 2))}),
        lambda: mp.select_pushbacks(sub, graph, econ, None, extraction_time=np.ones(16)),
        lambda: mp.evaluate_pit_reserves(sub, econ, np.zeros(16, np.int32)),
    ):
        with pytest.raises(mp.InvalidInput, match="sub-blocked"):
            call()


def test_input_errors():
    model = Blocks((2, 2, 2), columns={"domain": np.ones(8, np.int32)})
    with pytest.raises(mp.InvalidInput, match="'density' is not on the block model"):
        mp.build_slope_precedence(model, SLOPES)
    with pytest.raises(mp.InvalidInput, match="shape"):
        mp.build_slope_precedence(model, SLOPES, domain=np.ones(7, np.int32), density=None)
    with pytest.raises(mp.InvalidInput, match="not in the slope table"):
        mp.build_slope_precedence(model, SLOPES, domain=np.full(8, 3), density=None)
    with pytest.raises(mp.InvalidInput, match="whole-number"):
        mp.build_slope_precedence(model, SLOPES, domain=np.full(8, 1.5), density=None)
    with pytest.raises(mp.MemoryLimitExceeded, match="memory budget"):
        mp.build_slope_precedence(model, SLOPES, density=None, memory_budget_bytes=1)
    with pytest.raises(mp.InvalidInput):
        mp.build_slope_precedence(object(), SLOPES)
    econ = mp.EconomicModel([mp.Destination("w", kind="waste")])
    feet = Blocks((2, 2, 2), length_unit="ft", columns={"density": np.ones(8)})
    with pytest.raises(mp.InvalidInput, match="metres"):
        mp.evaluate_economics(feet, econ)
    kg = Blocks((2, 2, 2), units={"density": "kg/m3"}, columns={"density": np.ones(8)})
    with pytest.raises(mp.InvalidInput, match="t/m3"):
        mp.evaluate_economics(kg, econ)
    mill = mp.EconomicModel([mp.Destination("mill", grade_attr="au")])
    with pytest.raises(mp.InvalidInput, match="grade 'au'"):
        mp.evaluate_economics(Blocks((2, 2, 2), columns={"density": np.ones(8)}), mill)
    with pytest.raises(mp.InvalidInput, match="negative"):
        mp.evaluate_economics(Blocks((1, 1, 1)), econ, density=np.array([-1.0]))
    with pytest.raises(mp.InvalidInput):
        mp.Destination("mill")
    with pytest.raises(mp.InvalidInput):
        mp.SlopeSectorRow(1, 0.0, 60.0, 10.0, 5.0, 0.0, 52.0)
    with pytest.raises(mp.InvalidInput, match="strictly increasing"):
        mp.SlopeSectorTable([row(1, 0.0, 45.0), row(1, 0.0, 40.0)])
    with pytest.raises(mp.InvalidInput, match="shape"):
        mp.PrecedenceGraph(4, np.zeros((2, 3), np.int64))
    with pytest.raises(mp.InvalidInput, match="outside"):
        mp.PrecedenceGraph(4, [[0, 4]])
    with pytest.raises(mp.InvalidInput, match="outside"):
        mp.PrecedenceGraph(4, [[0, -1]])
    with pytest.raises(mp.InvalidInput, match="mask"):
        mp.PrecedenceGraph(4, []).closure_of(np.zeros(3, bool))


def test_values_round_trip_through_json_and_pickle():
    slopes = mp.SlopeSectorTable(
        [row(1, 0.0, 45.0), row(1, 180.0, 40.0, ramp_allowance_deg=35.0)], interp="linear"
    )
    econ = mp.EconomicModel(
        [mp.Destination("w", kind="waste"), mp.Destination("m", grade_attr="cu", price=2.0)]
    ).with_revenue_factor(0.8)
    graph = mp.PrecedenceGraph(3, [[0, 1], [1, 2]])
    for value in (slopes, slopes.rows[1], econ, econ.destinations[1], graph):
        assert type(value).from_json(value.to_json()) == value
        assert pickle.loads(pickle.dumps(value)) == value
    assert econ.revenue_factor == 0.8
    assert slopes.inter_ramp_angle(1, 180.0) == 35.0
    assert slopes.inter_ramp_angle(1, 180.0, use_ramp_allowance=False) == pytest.approx(40.0)


def test_face_parameters_clamp_to_the_minimum_berm():
    table = mp.SlopeSectorTable(
        [mp.SlopeSectorRow(1, 0.0, 70.0, 10.0, 6.0, 5.0), row(1, 180.0, 60.0, face=70.0)]
    )
    face, height, berm, clamped = table.face_parameters(1, 0.0)
    assert (face, height, clamped) == (70.0, 10.0, False)
    assert berm == pytest.approx(6.0, abs=1e-9)
    _, _, berm, clamped = table.face_parameters(1, 170.0)
    assert clamped and berm == 5.0


def test_table_output_is_a_read_only_protocol_table():
    econ = mp.EconomicModel([mp.Destination("w", kind="waste", mining_cost_per_t=1.0)])
    table = econ.evaluate(Blocks((2, 1, 1)), np.array([2.0, 0.0])).to_table()
    d = table.__minetypes__()
    assert d["kind"] == "table" and d["protocol"] == 1
    assert table.column_names[0] == "value" and len(table) == 2
    assert d["units"]["tonnes"] == "t"
    assert not table["value"].flags.writeable
    with pytest.raises(ValueError):
        table["value"][0] = 1.0


def test_table_converts_to_pandas_and_arrow():
    pa = pytest.importorskip("pyarrow")
    table = mp.Table({"a": np.arange(3.0)}, units={"a": "t"})
    assert pa.table(table).column("a").to_pylist() == [0.0, 1.0, 2.0]
    pytest.importorskip("pandas")
    assert table.to_pandas()["a"].tolist() == [0.0, 1.0, 2.0]


def test_boitata_block_model_is_accepted():
    bt = pytest.importorskip("boitata")
    model = bt.BlockModel(
        (0.0, 0.0, 0.0),
        (10.0, 10.0, 10.0),
        (3, 3, 2),
        attributes={"density": np.full(18, 2.5), "domain": np.ones(18)},
    )
    graph = mp.build_slope_precedence(model, SLOPES)
    econ = mp.EconomicModel([mp.Destination("w", kind="waste", mining_cost_per_t=1.0)])
    assert graph.n_nodes == 18
    assert mp.evaluate_economics(model, econ).tonnes.sum() == pytest.approx(18 * 2500.0)
