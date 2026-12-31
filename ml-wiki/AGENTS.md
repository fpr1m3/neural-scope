# ML Learning Wiki Schema (`ml-wiki/`)

This directory is a Karpathy-pattern three-layer LLM knowledge base designed for `/understand-knowledge` (producing `ml-wiki/.ua/knowledge-graph.json`) and linked to the `neural-scope` codebase.

## Three-Layer Structure

1. **`raw/`** — Immutable source reference cards (`.md`) cataloging the primary Google Drive `ML Learning/` guides, datasets, landmark papers (1950–2026), and `neural-scope` code references. Binary PDFs stay in Google Drive to keep Git lean.
2. **`wiki/`** — Synthesized markdown articles organized in progressive learning folders with explicit `[[folder/stem|Display]]` wikilinks.
   - `wiki/index.md` — Master catalog whose `## Category` headings define topic nodes, architectural layers, and the guided tour order.
   - `log.md` — Chronological record of wiki ingests and updates.
3. **Schema (`AGENTS.md`)** — This file, governing structure, wikilink hygiene, and teaching format.

## Authoring Rules for New or Updated Articles

- Keep YAML frontmatter minimal with comma-separated `tags:`.
- Start with `# Title` followed immediately by a crisp 1–2 sentence opening paragraph (Scene Setter + Core Principle; this powers dashboard node summaries).
- Follow **Absorption Profile v1.0**:
  1. **1-sentence Scene Setter** naming the concrete problem space before introducing mechanisms.
  2. **Rule before numbers or diagrams** — state the governing principle before equations, traces, or diagrams.
  3. **Inline 4–7 word plain-English glosses** on first use of non-anchor ML jargon.
  4. **What Breaks (Failure Modes & Tradeoffs)** — highlight trust-boundary, scaling, or optimization failure modes explicitly.
  5. **Minimal Concrete Example** — one compact, low-number trace or `neural-scope` tie-in.
  6. **Gated delivery in chat** — when teaching from this wiki interactively, default to Layer 1 only and pause for `"next"` unless the user asks for `"full spec"` or `"low energy"`.
- Link to 3–6 existing articles using exact `[[folder/stem|Display]]` paths from `wiki/index.md` so `parse-knowledge-base.py` reports `0` unresolved wikilinks.
- Re-run `/understand-knowledge ml-wiki` after edits to refresh `ml-wiki/.ua/knowledge-graph.json`.
