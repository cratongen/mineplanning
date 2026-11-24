"""Run every examples/NN-*/*.py script and stop at the first failure."""

import runpy
import sys
from pathlib import Path

here = Path(__file__).parent
scripts = sorted(here.glob("[0-9][0-9]-*/*.py"))
for script in scripts:
    print(f"== {script.relative_to(here)}", flush=True)
    runpy.run_path(str(script), run_name="__main__")
print(f"{len(scripts)} examples ran", file=sys.stderr)
