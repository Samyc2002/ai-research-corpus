"""Fetch arXiv metadata, download PDFs, and generate catalog + INDEX.md.

Usage (from the repository root):
    python scripts/build_corpus.py
    python scripts/build_corpus.py --metadata-only
    python scripts/build_corpus.py --index-only
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from collections import Counter, OrderedDict
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import catalog_part1  # noqa: F401,E402
import catalog_part2  # noqa: F401,E402
from catalog_defs import PAPERS, SECTIONS  # noqa: E402

PAPERS_DIR = ROOT / "papers"
CATALOG_DIR = ROOT / "catalog"
META_CACHE = CATALOG_DIR / "arxiv_metadata.json"
CATALOG_JSON = CATALOG_DIR / "catalog.json"
CATALOG_CSV = CATALOG_DIR / "catalog.csv"
INDEX_MD = ROOT / "INDEX.md"
CUTOFF = "2026-12-30"
USER_AGENT = "research-corpus/1.0 (local reading corpus; contact: local-user)"

NS = {"a": "http://www.w3.org/2005/Atom"}
ARXIV_BATCH = 25
ARXIV_DELAY = 1.15


def fetch_url(url: str, timeout: int = 90, attempts: int = 3) -> bytes:
    last_exc = None
    for attempt in range(attempts):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read()
        except Exception as exc:  # noqa: BLE001
            last_exc = exc
            if attempt + 1 < attempts:
                time.sleep(3 + attempt * 3)
    raise RuntimeError(f"failed to fetch {url}: {last_exc}")


def load_meta_cache() -> dict:
    if META_CACHE.exists():
        return json.loads(META_CACHE.read_text(encoding="utf-8"))
    return {}


def save_meta_cache(cache: dict) -> None:
    CATALOG_DIR.mkdir(parents=True, exist_ok=True)
    ordered = dict(sorted(cache.items()))
    META_CACHE.write_text(json.dumps(ordered, indent=2, ensure_ascii=False), encoding="utf-8")


def fetch_arxiv_metadata() -> dict:
    cache = load_meta_cache()
    arxiv_ids = [p["arxiv"] for p in PAPERS if p["kind"] == "arxiv"]
    missing = [aid for aid in dict.fromkeys(arxiv_ids) if aid not in cache]
    if missing:
        print(f"Fetching arXiv metadata for {len(missing)} IDs in batches of {ARXIV_BATCH}...")
    for i in range(0, len(missing), ARXIV_BATCH):
        chunk = missing[i:i + ARXIV_BATCH]
        url = "https://export.arxiv.org/api/query?" + urllib.parse.urlencode({
            "id_list": ",".join(chunk),
            "max_results": len(chunk) * 2,
        })
        data = fetch_url(url, timeout=120, attempts=4)
        root = ET.fromstring(data)
        for entry in root.findall("a:entry", NS):
            raw_id = entry.find("a:id", NS).text
            aid = raw_id.split("/abs/")[-1]
            aid = re.sub(r"v\d+$", "", aid)
            cache[aid] = {
                "title": " ".join(entry.find("a:title", NS).text.split()),
                "authors": [a.find("a:name", NS).text for a in entry.findall("a:author", NS)],
                "published": entry.find("a:published", NS).text[:10],
                "updated": entry.find("a:updated", NS).text[:10],
                "summary": " ".join(entry.find("a:summary", NS).text.split()),
            }
        still_missing = [aid for aid in chunk if aid not in cache]
        if still_missing:
            print(f"  WARNING: arXiv returned no metadata for: {', '.join(still_missing)}")
        print(f"  metadata batch {i // ARXIV_BATCH + 1}/{(len(missing) + ARXIV_BATCH - 1) // ARXIV_BATCH}")
        save_meta_cache(cache)
        if i + ARXIV_BATCH < len(missing):
            time.sleep(3.2)
    return cache


def surname(name: str) -> str:
    name = name.strip()
    if not name:
        return ""
    parts = name.split()
    return parts[-1]


COLLECTIVE_HINTS = (
    "Team", "Collaboration", "NVIDIA", "OpenAI", "DeepSeek-AI", "GLM-", "Qwen",
    "Gemini", "Google", "Meta", "Microsoft", "Anthropic", "Mistral", "Cohere",
    "AI2", "Allen Institute",
)


def short_authors(authors: list[str]) -> str:
    if not authors:
        return "Unknown"
    first = authors[0].strip().strip(":").strip()
    # Lab/team bylines such as "Kimi Team", "Qwen Team", "DeepSeek-AI", "NVIDIA".
    if any(k.lower() in first.lower() for k in COLLECTIVE_HINTS):
        return first
    if len(authors) == 1:
        return surname(first)
    if len(authors) == 2:
        return f"{surname(authors[0])} & {surname(authors[1])}"
    if len(authors) == 3:
        return f"{surname(authors[0])}, {surname(authors[1])} & {surname(authors[2])}"
    return f"{surname(authors[0])} et al."


def enrich(meta_cache: dict) -> list[dict]:
    enriched = []
    seen_slugs = set()
    seen_arxiv = set()
    for raw in PAPERS:
        p = dict(raw)
        if p["slug"] in seen_slugs:
            raise ValueError(f"duplicate slug: {p['slug']}")
        seen_slugs.add(p["slug"])
        if p["kind"] == "arxiv":
            aid = p["arxiv"]
            if aid in seen_arxiv:
                raise ValueError(f"duplicate arXiv ID: {aid}")
            seen_arxiv.add(aid)
            if aid not in meta_cache:
                raise KeyError(f"missing arXiv metadata for {aid}")
            m = meta_cache[aid]
            p["title"] = m["title"]
            p["authors_full"] = m["authors"]
            p["authors"] = short_authors(m["authors"])
            p["year"] = int(m["published"][:4])
            p["published"] = m["published"]
            p["arxiv_url"] = f"https://arxiv.org/abs/{aid}"
            p["summary"] = m.get("summary", "")
            p["filename"] = f"{p['slug']}--{aid}.pdf"
            p["source_url"] = f"https://arxiv.org/pdf/{aid}"
        else:
            p["authors_full"] = [p["authors"]]
            p["published"] = str(p["year"])
            p["filename"] = f"{p['slug']}.pdf"
            p["source_url"] = p["url"]
        p["relpath"] = f"papers/{p['section']}/{p['filename']}"
        p["abspath"] = PAPERS_DIR / p["section"] / p["filename"]
        enriched.append(p)
    return enriched


def is_pdf_bytes(data: bytes) -> bool:
    return data[:5] == b"%PDF-"


def curl_download(url: str, dest: Path) -> bool:
    """Fallback for publisher sites (notably Nature) that serve a bot challenge to urllib."""
    curl = shutil.which("curl")
    if not curl:
        return False
    tmp = dest.with_suffix(dest.suffix + ".part")
    cmd = [
        curl, "-L", "-sS", "--fail", "--max-time", "180",
        "-A", "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0 Safari/537.36",
        "-o", str(tmp), url,
    ]
    try:
        subprocess.run(cmd, check=True, timeout=200)
        if tmp.exists() and is_pdf_bytes(tmp.read_bytes()[:5]):
            tmp.replace(dest)
            return True
    except Exception as exc:  # noqa: BLE001
        print(f"  curl fallback failed for {url}: {exc}")
    finally:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
    return False


def download_pdfs(papers: list[dict]) -> None:
    downloaded = skipped = failed = 0
    for p in papers:
        dest: Path = p["abspath"]
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.exists() and dest.stat().st_size > 10_000:
            head = dest.read_bytes()[:5]
            if head == b"%PDF-":
                skipped += 1
                continue
        urls = [p["source_url"]]
        if p["kind"] == "arxiv":
            urls.append(f"https://export.arxiv.org/pdf/{p['arxiv']}")
        ok = False
        for url in urls:
            try:
                data = fetch_url(url, timeout=120, attempts=2)
            except Exception as exc:  # noqa: BLE001
                print(f"  ! {p['slug']}: {exc}")
                if p["kind"] == "direct" and curl_download(url, dest):
                    ok = True
                    break
                continue
            if not is_pdf_bytes(data):
                print(f"  ! {p['slug']}: response from {url} is not a PDF ({len(data)} bytes, starts {data[:20]!r})")
                if p["kind"] == "direct" and curl_download(url, dest):
                    print(f"    -> retrieved via curl fallback ({dest.stat().st_size / 1_048_576:.1f} MB)")
                    ok = True
                    break
                continue
            dest.write_bytes(data)
            ok = True
            break
        if ok:
            downloaded += 1
            print(f"  [{downloaded + skipped:3d}/{len(papers)}] {p['relpath']} ({dest.stat().st_size / 1_048_576:.1f} MB)")
            time.sleep(ARXIV_DELAY if p["kind"] == "arxiv" else 0.5)
        else:
            failed += 1
            print(f"  FAILED {p['slug']}")
    print(f"Download summary: {downloaded} new, {skipped} already present, {failed} failed")


def finalize(papers: list[dict]) -> list[dict]:
    """Attach byte size, SHA-256 and availability to each entry."""
    for p in papers:
        dest: Path = p["abspath"]
        if dest.exists() and dest.read_bytes()[:5] == b"%PDF-":
            data = dest.read_bytes()
            p["bytes"] = len(data)
            p["sha256"] = hashlib.sha256(data).hexdigest()
            p["available"] = True
        else:
            p["bytes"] = 0
            p["sha256"] = ""
            p["available"] = False
    return papers


def write_catalog(papers: list[dict]) -> None:
    CATALOG_DIR.mkdir(parents=True, exist_ok=True)
    section_counts = Counter(p["section"] for p in papers)
    role_counts = Counter(p["role"] for p in papers)
    payload = {
        "generated_for": CUTOFF,
        "count": len(papers),
        "available": sum(1 for p in papers if p["available"]),
        "total_bytes": sum(p["bytes"] for p in papers),
        "sections": [{"id": sid, "title": title, "count": section_counts.get(sid, 0)} for sid, title, _ in SECTIONS],
        "role_counts": dict(role_counts),
        "papers": [],
    }
    skip = {"abspath", "summary", "url"}
    for p in papers:
        item = {k: v for k, v in p.items() if k not in skip}
        payload["papers"].append(item)
    CATALOG_JSON.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    fields = ["section", "title", "authors", "year", "arxiv", "role", "level", "priority",
              "relpath", "bytes", "available", "sha256", "why", "advance", "tags"]
    with CATALOG_CSV.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for p in papers:
            row = dict(p)
            row["tags"] = "; ".join(p.get("tags", []))
            writer.writerow(row)


READING_PATHS = OrderedDict([
    ("One-weekend orientation (12 papers)", [
        "vaswani-2017-attention", "brown-2020-gpt3", "hoffmann-2022-chinchilla",
        "ouyang-2022-instructgpt", "wei-2022-cot", "wang-2022-self-consistency",
        "lewis-2020-rag", "yao-2022-react", "deepseek-2025-r1", "gu-2023-mamba",
        "dai-2024-deepseekmoe", "zhao-2023-llm-survey",
    ]),
    ("Architecture-builder path (27 papers)", [
        "rumelhart-1986-backprop", "he-2015-resnet", "vaswani-2017-attention",
        "dosovitskiy-2020-vit", "su-2021-rope", "ainslie-2023-gqa",
        "dao-2022-flashattention", "deepseek-2024-v2", "gu-2023-mamba",
        "dao-2024-mamba2", "lieber-2024-jamba", "fedus-2021-switch",
        "dai-2024-deepseekmoe", "pagnoni-2024-blt", "behrouz-2025-titans",
        "deepseek-2025-nsa", "kaplan-2020-scaling-laws", "hoffmann-2022-chinchilla",
        "muennighoff-2023-data-constrained", "deepseek-2025-r1", "yu-2025-dapo",
        "qiu-2025-gated-attention", "kimi-2025-linear", "cheng-2026-conditional-memory",
        "qwen-2026-qwen38-next", "deepseek-2026-v4", "zadouri-2026-flashattention4",
    ]),
    ("Reasoning and agents path (16 papers)", [
        "ouyang-2022-instructgpt", "wei-2022-cot", "wang-2022-self-consistency",
        "lightman-2023-lets-verify", "snell-2024-testtime-scaling", "openai-2024-o1",
        "deepseek-2025-r1", "yu-2025-dapo", "yao-2022-react", "schick-2023-toolformer",
        "shinn-2023-reflexion", "packer-2023-memgpt", "yang-2024-sweagent",
        "kapoor-2024-agents-matter", "zhao-2026-self-distilled-reasoner", "deepseek-2026-v41-flash",
    ]),
    ("Safety and interpretability path (12 papers)", [
        "ouyang-2022-instructgpt", "bai-2022-constitutional-ai", "gao-2022-rm-overoptimization",
        "hubinger-2024-sleeper-agents", "greenblatt-2024-alignment-faking",
        "betley-2025-emergent-misalignment", "elhage-2022-superposition",
        "olsson-2022-induction-heads", "wang-2022-ioi", "cunningham-2023-sae",
        "templeton-2026-scaling-monosemanticity", "sharkey-2025-open-problems",
    ]),
])


def md_link(p: dict, label: str | None = None) -> str:
    return f"[{label or p['title']}]({p['relpath'].replace(os.sep, '/')})"


def generate_index(papers: list[dict]) -> None:
    by_slug = {p["slug"]: p for p in papers}
    by_section = OrderedDict((sid, []) for sid, _, _ in SECTIONS)
    for p in papers:
        by_section[p["section"]].append(p)

    available = sum(1 for p in papers if p["available"])
    total_mb = sum(p["bytes"] for p in papers) / 1_048_576
    years = [p["year"] for p in papers]
    role_counts = Counter(p["role"] for p in papers)
    level_counts = Counter(p["level"] for p in papers)
    lines: list[str] = []
    add = lines.append

    add("# AI, ML, and LLM Research: A Local Reading Corpus")
    add("")
    add(f"**Built:** {CUTOFF}  ")
    add(f"**Size:** {len(papers)} papers, {available} PDFs verified locally, {total_mb:.0f} MB  ")
    add(f"**Span:** {min(years)}-{max(years)} (with a deliberately large 2025-2026 frontier block)  ")
    add("**Entry point:** this file. Every paper title below links to a PDF in this repository using a relative path.  ")
    add("**Companion synthesis:** [ARCHITECTURE_LANDSCAPE.md](ARCHITECTURE_LANDSCAPE.md) turns the catalog into a design-space map, open-problem list, and proposal checklist.  ")
    add("**New to deep learning?** Start with [PRIMER.md](PRIMER.md), a from-scratch primer that teaches the concepts before you read the papers.")
    add("")
    add("---")
    add("")
    add("## Read this first")
    add("")
    add("This is a **curated canon plus a current frontier**, not literally every paper ever written on AI. The field produces far more than any person can read, and a flat dump of tens of thousands of PDFs would be less useful than a structured path.")
    add("")
    add("The collection is designed to answer four questions in order:")
    add("")
    add("1. **How did we get here?** What primitives does every modern model inherit, and what problem did each one solve?")
    add("2. **How is a modern model actually assembled?** Token mixing, memory, sparsity, data, objectives, post-training, inference.")
    add("3. **Where is the frontier moving?** Which assumptions are being challenged in 2025-2026, and by whom?")
    add("4. **Where is there room for a new architecture?** The paired papers below are chosen so that claims and counterclaims sit next to each other.")
    add("")
    add("### What is in scope")
    add("")
    add("- Foundational deep learning, sequence modeling, and the Transformer lineage.")
    add("- Architecture mechanisms: attention, position encoding, KV-cache compression, recurrence, state-space models, linear attention, MoE, test-time memory, and new sparsity axes.")
    add("- Training and data: scaling laws, compute-optimal allocation, data curation, synthetic data.")
    add("- Reasoning and test-time compute; agents, retrieval, tool use, and evaluation.")
    add("- Alignment, safety failures, and mechanistic interpretability.")
    add("- Generative modeling, multimodality, world models, robotics, and AI for science.")
    add("- Surveys and critical counterweights. A claim paper and its strongest critique are intentionally both included.")
    add("")
    add("### What is not in scope")
    add("")
    add("- Exhaustive coverage of application papers, domain-specific fine-tunes, or every model release.")
    add("- Most policy, law, economics, and governance literature.")
    add("- Most pre-2012 statistical machine learning. The corpus starts where deep representation learning becomes the through-line.")
    add("- Papers whose full text is paywalled and could not be legally hosted locally.")
    add("")
    add("### Deliberate omissions and access notes")
    add("")
    add("- **Rosenblatt (1958), *The Perceptron*.** The original paper is paywalled and no stable open PDF was available. The deep-learning lineage here therefore begins with the 1986 backpropagation paper and the 1997 LSTM paper; the perceptron idea is assumed background.")
    add("- **GPT-4 Technical Report (2023).** Omitted because it disclosed little architecture or training detail. GPT-3, Llama 3, and the 2025-2026 model reports carry that part of the lineage with more technical substance.")
    add("- **Transformer Circuits web essays (2021-2025).** *A Mathematical Framework for Transformer Circuits*, *Towards Monosemanticity*, and *On the Biology of a Large Language Model* are canonical but were published as web essays rather than arXiv PDFs. The interpretability section uses arXiv circuit/SAE papers plus the 2026 global-workspace paper instead.")
    add("- **AlphaGeometry (2024, Nature).** The publisher's PDF endpoint returned an error at build time, so the collection includes its 2025 successor, [AlphaGeometry2](papers/11_world_embodied_science/chervonyy-2025-alphageometry2--2502.03544.pdf), alongside AlphaFold, FunSearch, and AI co-scientist.")
    add("")
    add("---")
    add("")
    add("## How the papers were selected")
    add("")
    add("Selection was purposive, not a citation-count ranking. A paper had to earn its place through at least one of these gates:")
    add("")
    add("1. **Origin or leverage.** It introduced a primitive that later work still uses or argues against (residual connections, scaled dot-product attention, GRPO, sparse autoencoders).")
    add("2. **Empirical or practice-changing evidence.** It changed how models are trained, served, evaluated, or funded (AlexNet, GPT-3, Chinchilla, InstructGPT, DeepSeek-R1).")
    add("3. **Architectural relevance.** It directly informs a decision someone proposing a new architecture must make: what mixes tokens, what carries state, what is sparse, what is cached, what objective trains it, and what happens at inference.")
    add("4. **Counterweight.** It is the strongest correction to a neighboring claim (emergent abilities vs. the metric mirage; scaling law optimism vs. data-constrained regimes; agent demos vs. cost-controlled evaluation).")
    add("5. **Currency.** For 2025-2026, the live arXiv record was queried through the cutoff date, cross-checked with OpenAlex/Semantic Scholar citation signals, and then hand-filtered for technical substance rather than popularity alone.")
    add("")
    add("**Known biases.** The corpus is English-language and arXiv-heavy because those versions are open and durable. Well-documented open models and frontier-lab reports are over-represented relative to closed systems with no technical report. Citation signals for 2026 papers are provisional because the year is barely over. Recent papers are included because they are indicators, not because they are already canonical.")
    add("")
    add("**On the 2026 frontier.** Papers from 2026 were discovered from the live arXiv API and citation indexes as of 2026-12-30, then read at the abstract level for selection. Treat their claims as claims to verify, not settled facts. The older entries are more stable; the frontier entries tell you what questions are active right now.")
    add("")
    add("---")
    add("")
    add("## Reading paths")
    add("")
    add("Priority labels are about **reading order, not quality**:")
    add("")
    add("- **Priority 1** - start here if you are new to the sub-area; high leverage for architecture thinking.")
    add("- **Priority 2** - important follow-up or necessary counterpoint.")
    add("- **Priority 3** - specialized, historical, or useful mainly once you are already inside the sub-area.")
    add("")
    for title, slugs in READING_PATHS.items():
        add(f"### {title}")
        add("")
        for i, slug in enumerate(slugs, 1):
            p = by_slug[slug]
            add(f"{i}. {md_link(p)} - {p['authors']} ({p['year']})")
        add("")

    add("---")
    add("")
    add("## Coverage at a glance")
    add("")
    add("| Section | Papers | What it gives you |")
    add("|---|---:|---|")
    for sid, title, desc in SECTIONS:
        add(f"| [{title}](#{sid.replace('_', '-')}) | {len(by_section[sid])} | {desc} |")
    add("")
    add(f"**Roles:** " + ", ".join(f"{k} {v}" for k, v in sorted(role_counts.items(), key=lambda kv: (-kv[1], kv[0]))) + ".")
    add("")
    add(f"**Levels:** " + ", ".join(f"{k} {v}" for k, v in sorted(level_counts.items(), key=lambda kv: (-kv[1], kv[0]))) + ".")
    add("")
    add("---")
    add("")
    add("## The catalog")
    add("")

    for s_idx, (sid, title, desc) in enumerate(SECTIONS, 1):
        add(f"<a id=\"{sid.replace('_', '-')}\"></a>")
        add("")
        add(f"## {s_idx:02d} - {title}")
        add("")
        add(f"*{desc}*")
        add("")
        for p in by_section[sid]:
            pdf = md_link(p)
            add(f"### {pdf}")
            if p["kind"] == "arxiv":
                ident = f"arXiv:{p['arxiv']}"
            else:
                ident = "direct PDF"
            tags = ", ".join(p.get("tags", []))
            add("")
            add(f"`{ident}` | **{p['authors']}** | {p['year']} | **Priority {p['priority']}** | {p['level']} | {p['role']}" + (f" | tags: {tags}" if tags else ""))
            add("")
            add(f"**Why it is here.** {p['why']}")
            add("")
            add(f"**What it advances or changes.** {p['advance']}")
            add("")
        add("---")

    add("## Maintenance and provenance")
    add("")
    add("- `catalog/catalog.json` contains full metadata, local paths, byte sizes, SHA-256 hashes, and availability flags.")
    add("- `catalog/catalog.csv` is the same catalog in spreadsheet form; it opens directly in Excel, Google Sheets, or Zotero import tools.")
    add("- `catalog/arxiv_metadata.json` is the cached arXiv API metadata used to build the index.")
    add("- `scripts/build_corpus.py` re-fetches missing metadata, downloads missing PDFs, verifies `%PDF-` headers, and regenerates this index.")
    add("- To add a paper: add an `A(...)` entry to `scripts/catalog_part1.py` or `scripts/catalog_part2.py`, then run `python scripts/build_corpus.py`.")
    add("")
    add("If a link does not open on GitHub, make sure you are viewing the repository with the `papers/` directory included; the links are plain relative paths, not machine-specific absolute paths.")
    add("")

    INDEX_MD.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--metadata-only", action="store_true", help="fetch arXiv metadata and exit")
    parser.add_argument("--no-download", action="store_true", help="skip PDF downloads")
    parser.add_argument("--index-only", action="store_true", help="regenerate catalog/index from cached metadata without network")
    args = parser.parse_args()

    CATALOG_DIR.mkdir(parents=True, exist_ok=True)
    PAPERS_DIR.mkdir(parents=True, exist_ok=True)

    if args.index_only:
        meta_cache = load_meta_cache()
    else:
        meta_cache = fetch_arxiv_metadata()
    if args.metadata_only:
        return

    papers = enrich(meta_cache)
    if not args.index_only and not args.no_download:
        print(f"Downloading PDFs into {PAPERS_DIR} ...")
        download_pdfs(papers)
    papers = finalize(papers)
    write_catalog(papers)
    generate_index(papers)

    missing = [p for p in papers if not p["available"]]
    print(f"Catalog: {len(papers)} papers, {len(papers) - len(missing)} verified PDFs, "
          f"{sum(p['bytes'] for p in papers) / 1_048_576:.1f} MB")
    if missing:
        print("Missing PDFs:")
        for p in missing:
            print(f"  - {p['slug']} ({p['relpath']})")
        sys.exit(1)


if __name__ == "__main__":
    main()
