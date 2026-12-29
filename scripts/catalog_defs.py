"""Shared definitions for the research-paper corpus catalog."""

PAPERS = []

SECTIONS = [
    ("01_foundations", "Foundations: backpropagation to deep residual networks",
     "How neural networks learn, why depth became trainable, and the engineering primitives every later model inherits."),
    ("02_language_and_transformers", "Language modeling and the Transformer lineage",
     "From distributed word representations and seq2seq to pretraining, scaling, and open model families."),
    ("03_attention_and_architecture_atoms", "Transformer anatomy and efficient attention",
     "The parts of a modern Transformer most often swapped, compressed, or replaced: positions, KV sharing, kernels, and sparsity."),
    ("04_beyond_transformer", "Beyond the vanilla Transformer: recurrence, state space, memory, and sparsity",
     "The main alternative token-mixing and capacity mechanisms that a new architecture will be compared against."),
    ("05_scaling_and_data", "Scaling laws, data, and training economics",
     "Why bigger models worked, where the compute-optimal frontier moved, and why data quality and repetition now bind."),
    ("06_alignment_and_rlhf", "Alignment: preference learning, oversight, and failure modes",
     "How raw pretrained models become assistants, and the documented failure modes of that process."),
    ("07_reasoning_and_test_time", "Reasoning and test-time compute",
     "From prompting and search over thoughts to RL-trained reasoning and inference-time scaling."),
    ("08_agents_rag_and_memory", "Agents, tools, retrieval, memory, and evaluation",
     "How models act beyond a single forward pass, and why interfaces and benchmarks matter as much as weights."),
    ("09_interpretability", "Mechanistic interpretability",
     "Circuits, features, superposition, sparse autoencoders, and steering: evidence that models learn structured internal representations."),
    ("10_generative_and_multimodal", "Generative modeling and multimodality",
     "Diffusion, latent spaces, contrastive alignment, and unified models across text, image, audio, and video."),
    ("11_world_embodied_science", "World models, embodied agents, and AI for science",
     "Architectures that perceive, plan, act, and discover: robotics, world models, and scientific search."),
    ("12_surveys_and_maps", "Surveys and maps",
     "Orientation papers to read before or alongside the primary work."),
    ("13_frontier_2025_2026", "Frontier watchlist, 2025-2026",
     "Recent technical reports and papers that signal where architectures, training, and agent harnesses are moving now; treat claims as provisional."),
]


def A(section, slug, arxiv, why, advance, level="Core", role="Canonical", priority=2, tags=()):
    """Add an arXiv-backed paper. Metadata is fetched from arXiv at build time."""
    PAPERS.append({
        "kind": "arxiv",
        "section": section,
        "slug": slug,
        "arxiv": arxiv,
        "why": why,
        "advance": advance,
        "level": level,
        "role": role,
        "priority": priority,
        "tags": list(tags),
    })


def D(section, slug, title, authors, year, url, why, advance, level="Core", role="Foundational", priority=2, tags=()):
    """Add a paper hosted outside arXiv; metadata is supplied manually."""
    PAPERS.append({
        "kind": "direct",
        "section": section,
        "slug": slug,
        "title": title,
        "authors": authors,
        "year": year,
        "url": url,
        "why": why,
        "advance": advance,
        "level": level,
        "role": role,
        "priority": priority,
        "tags": list(tags),
    })
