"""Run every examples/NN-*/*.py script and stop at the first failure.

Each script's printed output goes to the console and to output.txt next to the script. The docs
hook (docs/hooks.py) shows that file under the script on the example's page, so rerun this task
after changing an example.
"""

import contextlib
import io
import runpy
import sys
from pathlib import Path


class _Tee(io.TextIOBase):
    def __init__(self, *streams):
        self.streams = streams

    def write(self, s):
        for stream in self.streams:
            stream.write(s)
        return len(s)

    def flush(self):
        for stream in self.streams:
            stream.flush()


here = Path(__file__).parent
scripts = sorted(here.glob("[0-9][0-9]-*/*.py"))
for script in scripts:
    print(f"== {script.relative_to(here).as_posix()}", flush=True)
    captured = io.StringIO()
    with contextlib.redirect_stdout(_Tee(sys.stdout, captured)):
        runpy.run_path(str(script), run_name="__main__")
    (script.parent / "output.txt").write_text(captured.getvalue(), encoding="utf-8", newline="\n")
print(f"{len(scripts)} examples ran", file=sys.stderr)
