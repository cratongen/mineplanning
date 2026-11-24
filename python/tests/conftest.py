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


@pytest.fixture
def blocks():
    return Blocks
