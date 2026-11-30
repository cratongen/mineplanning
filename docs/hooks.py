"""Writes one page per example script (examples/NN-name/*.py) into docs/examples/ before a build.

A page holds the script's docstring as its opening text, the code, the output that
`mise run examples` recorded in output.txt next to the script, and any PNG figure saved there.
The build does not run the examples.
"""

import ast
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "examples"
TARGET = ROOT / "docs" / "examples"


def scripts() -> list[Path]:
    return sorted(EXAMPLES.glob("[0-9][0-9]-*/*.py"))


def page_name(script: Path) -> str:
    return f"{script.parent.name}.md"


def title(script: Path) -> str:
    return script.parent.name[3:].replace("-", " ").capitalize()


def render(script: Path) -> str:
    source = script.read_text(encoding="utf-8")
    tree = ast.parse(source)
    intro = ast.get_docstring(tree) or ""
    code = source
    if intro:
        code = "\n".join(source.splitlines()[tree.body[0].end_lineno :]).strip("\n")
    parts = [f"# {title(script)}", intro, f"```python\n{code}\n```"]
    output = script.parent / "output.txt"
    if output.is_file():
        parts += ["It prints:", f"```text\n{output.read_text(encoding='utf-8').rstrip()}\n```"]
    parts += [f"![{png.stem}]({png.name})" for png in sorted(script.parent.glob("*.png"))]
    parts.append(
        f"Full script: [`{script.name}`]({script.name}). Run it from a clone with "
        f"`mise exec -- uv run --no-sync python examples/{script.parent.name}/{script.name}`."
    )
    return "\n\n".join(p for p in parts if p) + "\n"


def _write(path: Path, data: bytes) -> None:
    # Unchanged files keep their timestamps, so `mkdocs serve` does not rebuild in a loop.
    if not path.is_file() or path.read_bytes() != data:
        path.write_bytes(data)


def on_files(files, config):
    # The search runs in English. Material ships wordcut.js for Thai word segmentation only, and it
    # is the one built file with an em dash, so the site leaves it out.
    wordcut = files.get_file_from_path("assets/javascripts/lunr/wordcut.js")
    if wordcut is not None:
        files.remove(wordcut)
    return files


def on_pre_build(config):
    TARGET.mkdir(parents=True, exist_ok=True)
    keep = set()
    for script in scripts():
        page = TARGET / page_name(script)
        _write(page, render(script).encode("utf-8"))
        keep.add(page.name)
        for extra in [script, *script.parent.glob("*.png")]:
            _write(TARGET / extra.name, extra.read_bytes())
            keep.add(extra.name)
    for stale in TARGET.iterdir():
        if stale.name not in keep:
            shutil.rmtree(stale) if stale.is_dir() else stale.unlink()
