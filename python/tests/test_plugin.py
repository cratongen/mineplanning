import importlib.util
import json
import re
import subprocess
import sys
import tempfile
import tomllib
from pathlib import Path

import mineplanning as mp
import pytest

ROOT = Path(__file__).parents[2]
PLUGIN = ROOT / "packaging" / "plugin"
SKILL_DIR = PLUGIN / "skills" / "mineplanning"
SKILL = SKILL_DIR / "SKILL.md"
REFS_DIR = SKILL_DIR / "references"
CLAUDE = PLUGIN / ".claude-plugin" / "plugin.json"
PORTABLE = PLUGIN / "plugin.json"
CLAUDE_MARKETPLACE = ROOT / ".claude-plugin" / "marketplace.json"
CODEX_MARKETPLACE = ROOT / ".agents" / "plugins" / "marketplace.json"
FENCE = re.compile(r"^```python\n(.*?)^```", re.MULTILINE | re.DOTALL)
SIBLING_TAG = re.compile(r"^#\s*sibling:\s*(\w+)", re.MULTILINE)
REL_LINK = re.compile(r"`(references/[A-Za-z0-9._/-]+\.md)`|\((references/[A-Za-z0-9._/-]+\.md)\)")
BANNED_SLOP = re.compile(
    r"\b(additionally|crucial|delve|enhance|foster|landscape|pivotal|showcase|testament|underscore|vibrant)\b",
    re.IGNORECASE,
)

pytestmark = pytest.mark.skipif(not PLUGIN.is_dir(), reason="packaging/plugin not present")


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def all_skill_docs() -> list[Path]:
    docs = [SKILL]
    if REFS_DIR.is_dir():
        docs.extend(sorted(REFS_DIR.glob("*.md")))
    return docs


def frontmatter() -> dict[str, str]:
    head = SKILL.read_text(encoding="utf-8").split("---\n")[1]
    return dict(line.split(": ", 1) for line in head.splitlines())


def code_blocks() -> list[tuple[str, str]]:
    blocks: list[tuple[str, str]] = []
    for path in all_skill_docs():
        if not path.is_file():
            continue
        rel = path.relative_to(SKILL_DIR).as_posix()
        for idx, source in enumerate(FENCE.findall(path.read_text(encoding="utf-8"))):
            blocks.append((f"{rel}#{idx}", source))
    return blocks


def _is_installed_package(name: str) -> bool:
    spec = importlib.util.find_spec(name)
    return spec is not None and spec.origin is not None


def test_manifests_carry_the_library_version() -> None:
    version = tomllib.loads((ROOT / "Cargo.toml").read_text(encoding="utf-8"))["workspace"]["package"][
        "version"
    ]
    assert {load(CLAUDE)["version"], load(PORTABLE)["version"]} == {version, mp.__version__}


def test_manifests_agree_on_what_the_plugin_is() -> None:
    claude, portable = load(CLAUDE), load(PORTABLE)
    claude_mp = load(CLAUDE_MARKETPLACE)["plugins"][0]
    for field in ("name", "description", "author", "homepage", "repository", "license", "keywords"):
        assert claude[field] == portable[field], field
    assert claude["name"] == "mineplanning"
    assert claude_mp["description"] == claude["description"]
    assert portable["extensions"]["com.openai"]["interface"]["longDescription"] == portable["description"]
    assert (
        claude["license"]
        == tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]["license"]
    )


def test_both_marketplaces_point_at_the_plugin_folder() -> None:
    claude = load(CLAUDE_MARKETPLACE)["plugins"]
    codex = load(CODEX_MARKETPLACE)["plugins"]
    assert [entry["name"] for entry in claude] == [entry["name"] for entry in codex] == ["mineplanning"]
    assert (ROOT / claude[0]["source"]).resolve() == PLUGIN.resolve()
    assert (ROOT / codex[0]["source"]["path"]).resolve() == PLUGIN.resolve()
    assert {"installation", "authentication"} <= set(codex[0]["policy"])
    assert codex[0]["category"]


def test_portable_manifest_stays_within_the_listing_limits() -> None:
    portable = load(PORTABLE)
    interface = portable["extensions"]["com.openai"]["interface"]
    assert len(interface["displayName"]) <= 30
    assert len(interface["shortDescription"]) <= 30
    assert len(portable["suggestedPrompts"]) <= 3


def test_skill_frontmatter_and_line_budget() -> None:
    fields = frontmatter()
    assert set(fields) == {"name", "description"}
    assert fields["name"] == SKILL.parent.name
    assert re.fullmatch(r"[a-z0-9]+(-[a-z0-9]+)*", fields["name"])
    assert 0 < len(fields["description"]) <= 1024
    assert not set("<>") & set(fields["description"])
    lines = SKILL.read_text(encoding="utf-8").splitlines()
    assert len(lines) < 400, f"SKILL.md has {len(lines)} lines; keep it under 400"


def test_skill_docs_name_only_what_the_library_exports() -> None:
    exported = {"__all__", *mp.__all__}
    missing = set()
    for path in all_skill_docs():
        text = path.read_text(encoding="utf-8")
        for name, attr in set(re.findall(r"\bmp\.([A-Za-z_]\w*)(?:\.([A-Za-z_]\w*))?", text)):
            if name not in exported or (attr and not hasattr(getattr(mp, name), attr)):
                missing.add(f"{path.name}: mp.{name}.{attr}" if attr else f"{path.name}: mp.{name}")
    assert missing == set()


def test_skill_docs_cover_full_public_api_and_datasets() -> None:
    combined = "\n".join(path.read_text(encoding="utf-8") for path in all_skill_docs())
    missing_all = [
        name
        for name in mp.__all__
        if not re.search(rf"(?<![A-Za-z0-9_]){re.escape(name)}(?![A-Za-z0-9_])", combined)
    ]
    missing_datasets = [
        name
        for name in mp.datasets.__all__
        if not re.search(rf"(?<![A-Za-z0-9_]){re.escape(name)}(?![A-Za-z0-9_])", combined)
    ]
    assert missing_all == [], f"Undocumented mp.__all__ symbols: {missing_all}"
    assert missing_datasets == [], f"Undocumented mp.datasets symbols: {missing_datasets}"


def test_skill_docs_prose_hygiene_and_relative_links() -> None:
    forbidden_chars = ("\u2014", "\u2013", "\u2018", "\u2019", "\u201c", "\u201d")
    for path in all_skill_docs():
        text = path.read_text(encoding="utf-8")
        for ch in forbidden_chars:
            assert ch not in text, f"Forbidden character {ch!r} in {path.name}"
        slop = BANNED_SLOP.findall(text)
        assert slop == [], f"Banned slop words {slop} in {path.name}"
        for m1, m2 in REL_LINK.findall(text):
            target = SKILL_DIR / (m1 or m2)
            assert target.is_file(), f"Broken relative reference {m1 or m2!r} in {path.name}"


_BLOCKS = code_blocks()


@pytest.mark.parametrize(("block_id", "source"), _BLOCKS, ids=[bid for bid, _ in _BLOCKS])
def test_skill_block_runs(block_id: str, source: str) -> None:
    deps = set(SIBLING_TAG.findall(source)) | set(re.findall(r"^(?:import|from) (\w+)", source, re.MULTILINE))
    for name in sorted(deps):
        if not _is_installed_package(name):
            pytest.skip(f"{block_id} requires optional package {name!r}")
    with tempfile.TemporaryDirectory() as cwd:
        result = subprocess.run(
            [sys.executable, "-I", "-c", source],
            check=False,
            cwd=cwd,
            capture_output=True,
            text=True,
            timeout=600,
        )
    assert result.returncode == 0, f"{block_id} failed:\n{result.stderr[-2000:]}"
