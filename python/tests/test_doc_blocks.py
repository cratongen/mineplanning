"""Run every ```python block of the docs pages and compare what it prints with the text block under it.

Each page runs in a fresh empty directory with one namespace, so a block sees the names the blocks
above it defined. A ```text block right after a ```python block (one blank line between them) is
that block's output, and the test fails when the printed text differs. The design notes under
docs/design are not part of the site and do not run.
"""

from __future__ import annotations

import contextlib
import io
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
DOCS = ROOT / "docs"
PAGES = [*sorted(DOCS.glob("*.md")), *sorted((DOCS / "guide").glob("*.md"))]
FENCE = re.compile(
    r"^```python\n(?P<code>.*?)^```\n(?:\n```text\n(?P<out>.*?)^```\n)?", re.DOTALL | re.MULTILINE
)


def blocks(page: Path) -> list[tuple[int, str, str | None]]:
    """(line, code, expected output or None) for each python block of `page`."""
    text = page.read_text(encoding="utf-8")
    return [
        (text[: m.start("code")].count("\n") + 1, m.group("code"), m.group("out"))
        for m in FENCE.finditer(text)
    ]


def run(page: Path) -> list[tuple[int, str, str | None]]:
    """(line, printed output, expected output) for each block, run in order in one namespace."""
    namespace: dict = {"__name__": "__main__"}
    results = []
    for line, code, expected in blocks(page):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            exec(compile(code, f"{page.name}:{line}", "exec"), namespace)  # noqa: S102
        results.append((line, out.getvalue(), expected))
    return results


PAGES_WITH_BLOCKS = [p for p in PAGES if blocks(p)]


@pytest.mark.parametrize("page", PAGES_WITH_BLOCKS, ids=lambda p: p.relative_to(DOCS).as_posix())
def test_documented_python_blocks_run_and_print_their_output(page, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    for line, printed, expected in run(page):
        if expected is not None:
            assert printed.rstrip() == expected.rstrip(), f"{page.name}:{line} prints something else"


def test_every_guide_page_has_a_checked_block():
    for page in sorted((DOCS / "guide").glob("*.md")):
        assert any(out is not None for _, _, out in blocks(page)), page.name
