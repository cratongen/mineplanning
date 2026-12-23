"""MkDocs build hooks for mineplanning.

1. Before a build, writes one page per example script (examples/NN-name/*.py) into docs/examples/,
   copying the script, recorded output.txt, and any PNG figures saved next to it.
2. During file collection, strips Material's Thai wordcut.js and generates guide/glossary.md from
   docs/snippets/glossary/*.md.
3. During page rendering, boosts learn/ and guide/ in search, injects the Learn chapter trail on
   learn/0N-*.md, injects "Used in" chips on api/*.md, and appends capitalized glossary entries.
"""

import ast
import html
import re
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "examples"
DOCS = ROOT / "docs"
TARGET = DOCS / "examples"

LEARN_CHAPTERS = [
    ("01-block-value-and-precedence", "Block value and precedence"),
    ("02-ultimate-pits-and-shells", "Ultimate pits and shells"),
    ("03-pushbacks-design-and-slopes", "Pushbacks, design and slopes"),
    ("04-underground-stopes-and-development", "Stopes and development"),
    ("05-uncertainty-and-reconciliation", "Uncertainty and risk"),
]

LEARN_PAGE = re.compile(r"^learn/(\d\d)-[\w-]+\.md$")
HEADING = re.compile(r"^# .*$", re.MULTILINE)
API_DIRECTIVE = re.compile(r"^::: mineplanning\.(\w+)\s*$", re.MULTILINE)
TERM = re.compile(r"^\*\[(.+?)\]:\s*(.+?)\s*$", re.MULTILINE)
CODE = re.compile(r"`([^`]+)`")
CODE_HTML = r"<code>\1</code>"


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
    for png in sorted(script.parent.glob("*.png")):
        caption = png.stem.replace("_", " ").capitalize()
        parts.append(f"![{caption}]({png.name})")
    parts.append(
        f"Full script: [`{script.name}`]({script.name}). Run it from a clone with "
        f"`mise exec -- uv run --no-sync python examples/{script.parent.name}/{script.name}`."
    )
    return "\n\n".join(p for p in parts if p) + "\n"


def _write(path: Path, data: bytes) -> None:
    # Unchanged files keep their timestamps, so `mkdocs serve` does not rebuild in a loop.
    if not path.is_file() or path.read_bytes() != data:
        path.write_bytes(data)


def _glossary_terms() -> list[tuple[str, str]]:
    glossary_dir = DOCS / "snippets" / "glossary"
    if not glossary_dir.is_dir():
        return []
    return [
        t
        for path in sorted(glossary_dir.glob("*.md"))
        for t in TERM.findall(path.read_text(encoding="utf-8"))
    ]


def glossary_markdown(terms: list[tuple[str, str]]) -> str:
    """The glossary page as raw HTML so abbreviation tooltips leave its own headings alone."""
    unique = {term.casefold(): (term, text) for term, text in reversed(terms)}
    rows = "".join(
        f'<dt id="{re.sub(r"[^a-z0-9]+", "-", key).strip("-")}">{html.escape(term)}</dt>'
        f"<dd>{CODE.sub(CODE_HTML, html.escape(text))}</dd>\n"
        for key, (term, text) in sorted(unique.items())
    )
    intro = (
        "Short definitions of the mine planning terms these pages use. "
        "Elsewhere on the site, hover a dotted term to read its definition in place."
    )
    return f"# Glossary\n\n{intro}\n\n<dl>\n{rows}</dl>\n"


def capitalized_terms() -> str:
    """Markdown abbr matching is case-sensitive, so sentence-initial terms need capitalized entries."""
    lines = []
    for term, text in _glossary_terms():
        if term[0].islower():
            lines.append(f"*[{term[0].upper()}{term[1:]}]: {text}")
    return "\n\n" + "\n".join(lines) + "\n" if lines else ""


def learn_trail(number: str) -> str:
    """Chapter progress trail injected under the title of each Learn chapter."""
    items = []
    for slug, label in LEARN_CHAPTERS:
        ch = slug[:2]
        state = ' class="done"' if ch < number else ' class="here"' if ch == number else ""
        text = html.escape(f"{int(ch)}. {label}")
        exists = (DOCS / "learn" / f"{slug}.md").is_file()
        link = f"[{text}]({slug}.md)" if exists and "here" not in state else f"<span>{text}</span>"
        items.append(f'<li{state} markdown="span">{link}</li>')
    return '<ol class="bt-trail" markdown="1">\n' + "\n".join(items) + "\n</ol>\n"


def _source_pages() -> list[tuple[str, str, str]]:
    """(docs-relative path, label, source text) across Learn, Case studies, and Examples."""
    pages: list[tuple[str, str, str]] = []
    for slug, label in LEARN_CHAPTERS:
        path = DOCS / "learn" / f"{slug}.md"
        if path.is_file():
            pages.append((f"learn/{slug}.md", f"Learn {int(slug[:2])}: {label}", path.read_text("utf-8")))
    case_dir = DOCS / "case-studies"
    if case_dir.is_dir():
        for path in sorted(case_dir.glob("[0-9][0-9]-*.md")):
            text = path.read_text("utf-8")
            heading = HEADING.search(text)
            label = heading.group(0).lstrip("# ").strip() if heading else path.stem
            pages.append((f"case-studies/{path.name}", f"Case study: {label}", text))
    for script in scripts():
        pages.append(
            (
                f"examples/{page_name(script)}",
                f"Example: {title(script)}",
                script.read_text("utf-8"),
            )
        )
    return pages


def used_in_chips(names: list[str], cap: int = 8) -> str:
    """Build 'Used in' chips for an API page (one level deep under docs/api/)."""
    if not names:
        return ""
    pattern = re.compile(r"\b(?:mp|mineplanning)\.(?:" + "|".join(re.escape(n) for n in names) + r")\b")
    hits = [(uri, label) for uri, label, text in _source_pages() if pattern.search(text)]
    if not hits:
        return ""
    chips = "\n".join(
        f'<li markdown="span">[{html.escape(label)}](../{uri})</li>' for uri, label in hits[:cap]
    )
    return f'\n\n## Used in\n\n<ul class="bt-used-in" markdown="1">\n{chips}\n</ul>\n'


def on_files(files, config):
    from mkdocs.structure.files import File

    # The search runs in English. Material ships wordcut.js for Thai word segmentation only, and it
    # is the one built file with an em dash, so the site leaves it out.
    wordcut = files.get_file_from_path("assets/javascripts/lunr/wordcut.js")
    if wordcut is not None:
        files.remove(wordcut)

    terms = _glossary_terms()
    if terms:
        files.append(File.generated(config, "guide/glossary.md", content=glossary_markdown(terms)))
    return files


def on_page_markdown(markdown, page, **kwargs):
    uri = page.file.src_uri
    if uri.startswith(("learn/", "guide/", "case-studies/")):
        page.meta["search"] = {"boost": 2}

    if match := LEARN_PAGE.match(uri):
        markdown = HEADING.sub(
            lambda h: f"{h[0]}\n\n{learn_trail(match[1])}",
            markdown,
            count=1,
        )

    if uri.startswith("api/") and uri.endswith(".md"):
        names = API_DIRECTIVE.findall(markdown)
        markdown += used_in_chips(names)

    if uri != "guide/glossary.md":
        markdown += capitalized_terms()
    return markdown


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
