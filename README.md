# AI Research Corpus

A local, self-contained reading corpus covering the lineage of modern AI/ML/LLM research up to **2026-12-30**, with emphasis on architecture decisions.

## Start here

- **[PRIMER.md](PRIMER.md)** - start here if deep learning still feels like a black box: a self-contained primer covering learning, backprop, CNNs, sequences, attention, modern architectures, training, agents, interpretability, and how to read a paper.
- **[INDEX.md](INDEX.md)** - the main catalog: 142 papers across 13 sections, reading paths, selection rationale, and a one-paragraph brief for every paper. Every title links to a local PDF using a relative path.
- **[ARCHITECTURE_LANDSCAPE.md](ARCHITECTURE_LANDSCAPE.md)** - synthesis: the historical arc, the architecture design space, where the 2025-2026 frontier is moving, open research directions, and a checklist for proposing and evaluating a new architecture.

## What is in the folder

```text
PRIMER.md                      From-zero primer on the concepts
INDEX.md                       Main annotated catalog
ARCHITECTURE_LANDSCAPE.md      Synthesis and proposal checklist
README.md                      This file
papers/                        142 downloaded PDFs, organized into 13 thematic folders
catalog/
  catalog.json                 Full metadata + local paths + SHA-256 hashes
  catalog.csv                  Spreadsheet-friendly catalog
  arxiv_metadata.json          Cached arXiv metadata (including abstracts)
scripts/
  catalog_defs.py              Shared catalog functions and section definitions
  catalog_part1.py             Entries for sections 1-7
  catalog_part2.py             Entries for sections 8-13
  build_corpus.py              Rebuilds metadata, downloads, catalog, and INDEX.md
```

## Quick facts

- **Papers:** 142 (all 142 PDFs verified locally; about 696 MB)
- **Span:** 1986-2026, with a dedicated 2025-2026 frontier section
- **Primary sources:** arXiv PDFs, plus selected papers from Nature, NeurIPS, and author/lab pages
- **Metadata:** fetched from the arXiv API and cached; 2026 frontier entries discovered from the live arXiv record and citation indexes as of 2026-12-30
- **Format:** all links are relative, so the folder works offline on this machine and can be pushed to GitHub as-is

## Rebuilding

From the repository root:

```bash
python scripts/build_corpus.py --index-only   # regenerate catalog + INDEX.md without network
python scripts/build_corpus.py                 # fetch missing metadata/PDFs and rebuild
```

To add a paper, append an `A(...)` or `D(...)` entry in `scripts/catalog_part1.py` or `scripts/catalog_part2.py`, then rerun the build script.

## Scope note

This is a curated canon and frontier map, not an exhaustive dump of every AI paper. The rationale, inclusion gates, known biases, and gaps are documented at the top of [INDEX.md](INDEX.md).
