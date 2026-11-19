@AGENTS.md

## Claude Code

- Do not append `Co-Authored-By` or "Generated with Claude Code" trailers to
  commits or PR descriptions in this repo; this rule overrides the default
  attribution behavior.
- Run all build, test, lint, and benchmark commands through `mise run` or
  `mise exec` rather than bare `cargo`, `maturin`, `pytest`, or `uv`.
- Interview the user (one question at a time, recommended answer first) before
  starting any milestone that has an open design decision in `README.md`.
- Load `benchmark-checklist` before reporting any performance comparison and
  `stop-slop` before drafting documentation or example prose.
