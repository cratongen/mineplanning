import math

import mineplanning as mp
import numpy as np
import pytest


def row(domain, azimuth, beta, face=None, height=10.0, **kwargs):
    """A slope row whose berm realises inter-ramp angle `beta`."""
    face = min(beta + 20.0, 85.0) if face is None else face
    berm = height * (1.0 / math.tan(math.radians(beta)) - 1.0 / math.tan(math.radians(face)))
    return mp.SlopeSectorRow(domain, azimuth, face, height, berm, 0.0, beta, **kwargs)


class Blocks:
    """A minimal protocol producer: any object with __minetypes__ of kind block_model."""

    def __init__(self, count, size=(10.0, 10.0, 10.0), origin=(0.0, 0.0, 0.0), **extra):
        self.count, self.size, self.origin = count, size, origin
        self.columns = extra.pop("columns", {})
        self.extra = extra

    def __minetypes__(self):
        d = {
            "protocol": 1,
            "kind": "block_model",
            "layout": "regular",
            "origin": np.array(self.origin, dtype=np.float64),
            "size": np.array(self.size, dtype=np.float64),
            "count": np.array(self.count, dtype=np.int64),
            "rotation": np.zeros(3),
            "index": None,
            "columns": self.columns,
            "units": {},
            "categories": {},
            "crs": None,
            "length_unit": "m",
        }
        d.update(self.extra)
        return d


def split_cells(count, columns, parts):
    """Protocol keys of a sub-blocked model: every cell of a regular `count` grid cut into
    `parts`, (lo, hi) corners in fractions of the cell, each carrying its cell's columns."""
    n = int(np.prod(count))
    lo, hi = (np.array([p[i] for p in parts], dtype=np.float64) for i in (0, 1))
    k = len(parts)
    return {
        "layout": "subblocked",
        "parent": np.repeat(np.arange(n, dtype=np.uint64), k),
        "offset": np.tile((0.5 * (lo + hi)).astype(np.float32), (n, 1)),
        "scale": np.tile((hi - lo).astype(np.float32), (n, 1)),
        "columns": {name: np.repeat(np.asarray(v).reshape(-1), k) for name, v in columns.items()},
    }


def subblock_boxes(origin, size, count, sub):
    """World (lo, hi) corners, shape (N, 3), of the sub-blocks in protocol keys `sub`."""
    nx, ny, _ = count
    p = sub["parent"].astype(np.int64)
    ijk = np.column_stack([p % nx, (p // nx) % ny, p // (nx * ny)]).astype(np.float64)
    off, sc = sub["offset"].astype(np.float64), sub["scale"].astype(np.float64)
    o, s = np.asarray(origin, dtype=np.float64), np.asarray(size, dtype=np.float64)
    return o + (ijk + off - 0.5 * sc) * s, o + (ijk + off + 0.5 * sc) * s


@pytest.fixture
def blocks():
    return Blocks
