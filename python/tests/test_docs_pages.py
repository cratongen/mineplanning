"""The site covers the package: every public name has an API entry and every example script a page.

The static checks read mkdocs.yml, docs/ and examples/. The checks on the built site read site/
(`mise run docs-build` runs this module with MP_REQUIRE_SITE=1); without a site they are skipped.
"""

from __future__ import annotations

import os
import re
from pathlib import Path

import mineplanning as mp
import pytest

REPO = Path(__file__).resolve().parents[2]
DOCS = REPO / "docs"
SITE = REPO / "site"
MKDOCS = (REPO / "mkdocs.yml").read_text(encoding="utf-8")
SOURCES = [
    REPO / "README.md",
    REPO / "mkdocs.yml",
    *sorted(p for p in DOCS.rglob("*") if p.suffix in {".md", ".css", ".svg", ".py"}),
    *sorted((REPO / "examples").rglob("*.py")),
    *sorted((REPO / "examples").rglob("output.txt")),
]
DIRECTIVE = re.compile(r"^::: mineplanning\.(\w+)\s*$", re.MULTILINE)


def _api_pages() -> list[Path]:
    return sorted((DOCS / "api").glob("*.md"))


def _documented() -> list[str]:
    return [name for page in _api_pages() for name in DIRECTIVE.findall(page.read_text(encoding="utf-8"))]


def _site() -> Path:
    if not (SITE / "index.html").is_file():
        if os.environ.get("MP_REQUIRE_SITE") == "1":
            pytest.fail("no built site: run mise run docs-build")
        pytest.skip("no built site (mise run docs-build)")
    return SITE


def test_every_public_name_has_one_api_entry():
    public = set(mp.__all__) - {"__version__"}
    documented = _documented()
    assert sorted(public - set(documented)) == [], "public names missing from docs/api"
    assert sorted(set(documented) - public) == [], "API entries for names outside mp.__all__"
    assert len(documented) == len(set(documented)), "a name has two API entries"


def test_every_api_page_is_in_the_nav():
    for page in _api_pages():
        assert f"api/{page.name}" in MKDOCS, page.name


def test_the_built_api_pages_hold_every_public_name():
    html = "".join(p.read_text(encoding="utf-8") for p in (_site() / "api").rglob("index.html"))
    missing = [n for n in set(mp.__all__) - {"__version__"} if f'id="mineplanning.{n}"' not in html]
    assert not missing, sorted(missing)


def test_every_example_script_has_a_page_and_recorded_output():
    scripts = sorted((REPO / "examples").glob("[0-9][0-9]-*/*.py"))
    assert scripts
    for script in scripts:
        assert f"examples/{script.parent.name}.md" in MKDOCS, script
        assert (script.parent / "output.txt").is_file(), f"run mise run examples: {script.parent.name}"


def test_every_example_page_is_built():
    for script in sorted((REPO / "examples").glob("[0-9][0-9]-*/*.py")):
        page = _site() / "examples" / script.parent.name / "index.html"
        assert page.is_file(), page
        assert script.name in page.read_text(encoding="utf-8")


def test_no_em_dash_in_the_site_sources_or_the_built_site():
    files = list(SOURCES)
    if (SITE / "index.html").is_file():
        files += [p for p in SITE.rglob("*") if p.suffix in {".html", ".css", ".js", ".json", ".xml"}]
    hits = [
        str(p.relative_to(REPO)) for p in files if "\u2014" in p.read_text(encoding="utf-8", errors="ignore")
    ]
    assert not hits, hits


def test_the_site_states_the_protocol_rules_inline():
    banned = re.compile(r"\bminetypes\b(?!__)|ECOSYSTEM|\.mtz\b|\bmt\.[A-Z]")
    for page in SOURCES:
        text = page.read_text(encoding="utf-8").replace("__minetypes__", "")
        assert not banned.search(text), f"{page.relative_to(REPO)}: {banned.search(text).group(0)}"
