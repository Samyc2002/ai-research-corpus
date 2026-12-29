# AI, ML, and LLM Research: A Local Reading Corpus

**Built:** 2026-12-30  
**Size:** 142 papers, 142 PDFs verified locally, 696 MB  
**Span:** 1986-2026 (with a deliberately large 2025-2026 frontier block)  
**Entry point:** this file. Every paper title below links to a PDF in this repository using a relative path.  
**Companion synthesis:** [ARCHITECTURE_LANDSCAPE.md](ARCHITECTURE_LANDSCAPE.md) turns the catalog into a design-space map, open-problem list, and proposal checklist.  
**New to deep learning?** Start with [PRIMER.md](PRIMER.md), a from-scratch primer that teaches the concepts before you read the papers.

---

## Read this first

This is a **curated canon plus a current frontier**, not literally every paper ever written on AI. The field produces far more than any person can read, and a flat dump of tens of thousands of PDFs would be less useful than a structured path.

The collection is designed to answer four questions in order:

1. **How did we get here?** What primitives does every modern model inherit, and what problem did each one solve?
2. **How is a modern model actually assembled?** Token mixing, memory, sparsity, data, objectives, post-training, inference.
3. **Where is the frontier moving?** Which assumptions are being challenged in 2025-2026, and by whom?
4. **Where is there room for a new architecture?** The paired papers below are chosen so that claims and counterclaims sit next to each other.

### What is in scope

- Foundational deep learning, sequence modeling, and the Transformer lineage.
- Architecture mechanisms: attention, position encoding, KV-cache compression, recurrence, state-space models, linear attention, MoE, test-time memory, and new sparsity axes.
- Training and data: scaling laws, compute-optimal allocation, data curation, synthetic data.
- Reasoning and test-time compute; agents, retrieval, tool use, and evaluation.
- Alignment, safety failures, and mechanistic interpretability.
- Generative modeling, multimodality, world models, robotics, and AI for science.
- Surveys and critical counterweights. A claim paper and its strongest critique are intentionally both included.

### What is not in scope

- Exhaustive coverage of application papers, domain-specific fine-tunes, or every model release.
- Most policy, law, economics, and governance literature.
- Most pre-2012 statistical machine learning. The corpus starts where deep representation learning becomes the through-line.
- Papers whose full text is paywalled and could not be legally hosted locally.

### Deliberate omissions and access notes

- **Rosenblatt (1958), *The Perceptron*.** The original paper is paywalled and no stable open PDF was available. The deep-learning lineage here therefore begins with the 1986 backpropagation paper and the 1997 LSTM paper; the perceptron idea is assumed background.
- **GPT-4 Technical Report (2023).** Omitted because it disclosed little architecture or training detail. GPT-3, Llama 3, and the 2025-2026 model reports carry that part of the lineage with more technical substance.
- **Transformer Circuits web essays (2021-2025).** *A Mathematical Framework for Transformer Circuits*, *Towards Monosemanticity*, and *On the Biology of a Large Language Model* are canonical but were published as web essays rather than arXiv PDFs. The interpretability section uses arXiv circuit/SAE papers plus the 2026 global-workspace paper instead.
- **AlphaGeometry (2024, Nature).** The publisher's PDF endpoint returned an error at build time, so the collection includes its 2025 successor, [AlphaGeometry2](papers/11_world_embodied_science/chervonyy-2025-alphageometry2--2502.03544.pdf), alongside AlphaFold, FunSearch, and AI co-scientist.

---

## How the papers were selected

Selection was purposive, not a citation-count ranking. A paper had to earn its place through at least one of these gates:

1. **Origin or leverage.** It introduced a primitive that later work still uses or argues against (residual connections, scaled dot-product attention, GRPO, sparse autoencoders).
2. **Empirical or practice-changing evidence.** It changed how models are trained, served, evaluated, or funded (AlexNet, GPT-3, Chinchilla, InstructGPT, DeepSeek-R1).
3. **Architectural relevance.** It directly informs a decision someone proposing a new architecture must make: what mixes tokens, what carries state, what is sparse, what is cached, what objective trains it, and what happens at inference.
4. **Counterweight.** It is the strongest correction to a neighboring claim (emergent abilities vs. the metric mirage; scaling law optimism vs. data-constrained regimes; agent demos vs. cost-controlled evaluation).
5. **Currency.** For 2025-2026, the live arXiv record was queried through the cutoff date, cross-checked with OpenAlex/Semantic Scholar citation signals, and then hand-filtered for technical substance rather than popularity alone.

**Known biases.** The corpus is English-language and arXiv-heavy because those versions are open and durable. Well-documented open models and frontier-lab reports are over-represented relative to closed systems with no technical report. Citation signals for 2026 papers are provisional because the year is barely over. Recent papers are included because they are indicators, not because they are already canonical.

**On the 2026 frontier.** Papers from 2026 were discovered from the live arXiv API and citation indexes as of 2026-12-30, then read at the abstract level for selection. Treat their claims as claims to verify, not settled facts. The older entries are more stable; the frontier entries tell you what questions are active right now.

---

## Reading paths

Priority labels are about **reading order, not quality**:

- **Priority 1** - start here if you are new to the sub-area; high leverage for architecture thinking.
- **Priority 2** - important follow-up or necessary counterpoint.
- **Priority 3** - specialized, historical, or useful mainly once you are already inside the sub-area.

### One-weekend orientation (12 papers)

1. [Attention Is All You Need](papers/02_language_and_transformers/vaswani-2017-attention--1706.03762.pdf) - Vaswani et al. (2017)
2. [Language Models are Few-Shot Learners](papers/02_language_and_transformers/brown-2020-gpt3--2005.14165.pdf) - Brown et al. (2020)
3. [Training Compute-Optimal Large Language Models](papers/05_scaling_and_data/hoffmann-2022-chinchilla--2203.15556.pdf) - Hoffmann et al. (2022)
4. [Training language models to follow instructions with human feedback](papers/06_alignment_and_rlhf/ouyang-2022-instructgpt--2203.02155.pdf) - Ouyang et al. (2022)
5. [Chain-of-Thought Prompting Elicits Reasoning in Large Language Models](papers/07_reasoning_and_test_time/wei-2022-cot--2201.11903.pdf) - Wei et al. (2022)
6. [Self-Consistency Improves Chain of Thought Reasoning in Language Models](papers/07_reasoning_and_test_time/wang-2022-self-consistency--2203.11171.pdf) - Wang et al. (2022)
7. [Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks](papers/08_agents_rag_and_memory/lewis-2020-rag--2005.11401.pdf) - Lewis et al. (2020)
8. [ReAct: Synergizing Reasoning and Acting in Language Models](papers/08_agents_rag_and_memory/yao-2022-react--2210.03629.pdf) - Yao et al. (2022)
9. [DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning](papers/07_reasoning_and_test_time/deepseek-2025-r1--2501.12948.pdf) - DeepSeek-AI (2025)
10. [Mamba: Linear-Time Sequence Modeling with Selective State Spaces](papers/04_beyond_transformer/gu-2023-mamba--2312.00752.pdf) - Gu & Dao (2023)
11. [DeepSeekMoE: Towards Ultimate Expert Specialization in Mixture-of-Experts Language Models](papers/04_beyond_transformer/dai-2024-deepseekmoe--2401.06066.pdf) - Dai et al. (2024)
12. [A Survey of Large Language Models](papers/12_surveys_and_maps/zhao-2023-llm-survey--2303.18223.pdf) - Zhao et al. (2023)

### Architecture-builder path (27 papers)

1. [Learning representations by back-propagating errors](papers/01_foundations/rumelhart-1986-backprop.pdf) - Rumelhart, Hinton & Williams (1986)
2. [Deep Residual Learning for Image Recognition](papers/01_foundations/he-2015-resnet--1512.03385.pdf) - He et al. (2015)
3. [Attention Is All You Need](papers/02_language_and_transformers/vaswani-2017-attention--1706.03762.pdf) - Vaswani et al. (2017)
4. [An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale](papers/03_attention_and_architecture_atoms/dosovitskiy-2020-vit--2010.11929.pdf) - Dosovitskiy et al. (2020)
5. [RoFormer: Enhanced Transformer with Rotary Position Embedding](papers/03_attention_and_architecture_atoms/su-2021-rope--2104.09864.pdf) - Su et al. (2021)
6. [GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints](papers/03_attention_and_architecture_atoms/ainslie-2023-gqa--2305.13245.pdf) - Ainslie et al. (2023)
7. [FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness](papers/03_attention_and_architecture_atoms/dao-2022-flashattention--2205.14135.pdf) - Dao et al. (2022)
8. [DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model](papers/03_attention_and_architecture_atoms/deepseek-2024-v2--2405.04434.pdf) - DeepSeek-AI (2024)
9. [Mamba: Linear-Time Sequence Modeling with Selective State Spaces](papers/04_beyond_transformer/gu-2023-mamba--2312.00752.pdf) - Gu & Dao (2023)
10. [Transformers are SSMs: Generalized Models and Efficient Algorithms Through Structured State Space Duality](papers/04_beyond_transformer/dao-2024-mamba2--2405.21060.pdf) - Dao & Gu (2024)
11. [Jamba: A Hybrid Transformer-Mamba Language Model](papers/04_beyond_transformer/lieber-2024-jamba--2403.19887.pdf) - Lieber et al. (2024)
12. [Switch Transformers: Scaling to Trillion Parameter Models with Simple and Efficient Sparsity](papers/04_beyond_transformer/fedus-2021-switch--2101.03961.pdf) - Fedus, Zoph & Shazeer (2021)
13. [DeepSeekMoE: Towards Ultimate Expert Specialization in Mixture-of-Experts Language Models](papers/04_beyond_transformer/dai-2024-deepseekmoe--2401.06066.pdf) - Dai et al. (2024)
14. [Byte Latent Transformer: Patches Scale Better Than Tokens](papers/04_beyond_transformer/pagnoni-2024-blt--2412.09871.pdf) - Pagnoni et al. (2024)
15. [Titans: Learning to Memorize at Test Time](papers/04_beyond_transformer/behrouz-2025-titans--2501.00663.pdf) - Behrouz, Zhong & Mirrokni (2024)
16. [Native Sparse Attention: Hardware-Aligned and Natively Trainable Sparse Attention](papers/03_attention_and_architecture_atoms/deepseek-2025-nsa--2502.11089.pdf) - Yuan et al. (2025)
17. [Scaling Laws for Neural Language Models](papers/05_scaling_and_data/kaplan-2020-scaling-laws--2001.08361.pdf) - Kaplan et al. (2020)
18. [Training Compute-Optimal Large Language Models](papers/05_scaling_and_data/hoffmann-2022-chinchilla--2203.15556.pdf) - Hoffmann et al. (2022)
19. [Scaling Data-Constrained Language Models](papers/05_scaling_and_data/muennighoff-2023-data-constrained--2305.16264.pdf) - Muennighoff et al. (2023)
20. [DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning](papers/07_reasoning_and_test_time/deepseek-2025-r1--2501.12948.pdf) - DeepSeek-AI (2025)
21. [DAPO: An Open-Source LLM Reinforcement Learning System at Scale](papers/07_reasoning_and_test_time/yu-2025-dapo--2503.14476.pdf) - Yu et al. (2025)
22. [Gated Attention for Large Language Models: Non-linearity, Sparsity, and Attention-Sink-Free](papers/13_frontier_2025_2026/qiu-2025-gated-attention--2505.06708.pdf) - Qiu et al. (2025)
23. [Kimi Linear: An Expressive, Efficient Attention Architecture](papers/13_frontier_2025_2026/kimi-2025-linear--2510.26692.pdf) - Kimi Team (2025)
24. [Conditional Memory via Scalable Lookup: A New Axis of Sparsity for Large Language Models](papers/13_frontier_2025_2026/cheng-2026-conditional-memory--2601.07372.pdf) - Cheng et al. (2026)
25. [On the Design of Qwen3.8-Next Architecture: Evaluation, Efficiency, and Training Stability](papers/13_frontier_2025_2026/qwen-2026-qwen38-next--2608.30320.pdf) - Qiu et al. (2026)
26. [DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence](papers/13_frontier_2025_2026/deepseek-2026-v4--2606.19348.pdf) - DeepSeek-AI (2026)
27. [FlashAttention-4: Algorithm and Kernel Pipelining Co-Design for Asymmetric Hardware Scaling](papers/13_frontier_2025_2026/zadouri-2026-flashattention4--2603.05451.pdf) - Zadouri et al. (2026)

### Reasoning and agents path (16 papers)

1. [Training language models to follow instructions with human feedback](papers/06_alignment_and_rlhf/ouyang-2022-instructgpt--2203.02155.pdf) - Ouyang et al. (2022)
2. [Chain-of-Thought Prompting Elicits Reasoning in Large Language Models](papers/07_reasoning_and_test_time/wei-2022-cot--2201.11903.pdf) - Wei et al. (2022)
3. [Self-Consistency Improves Chain of Thought Reasoning in Language Models](papers/07_reasoning_and_test_time/wang-2022-self-consistency--2203.11171.pdf) - Wang et al. (2022)
4. [Let's Verify Step by Step](papers/07_reasoning_and_test_time/lightman-2023-lets-verify--2305.20050.pdf) - Lightman et al. (2023)
5. [Scaling LLM Test-Time Compute Optimally can be More Effective than Scaling Model Parameters](papers/07_reasoning_and_test_time/snell-2024-testtime-scaling--2408.03314.pdf) - Snell et al. (2024)
6. [OpenAI o1 System Card](papers/07_reasoning_and_test_time/openai-2024-o1--2412.16720.pdf) - OpenAI (2024)
7. [DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning](papers/07_reasoning_and_test_time/deepseek-2025-r1--2501.12948.pdf) - DeepSeek-AI (2025)
8. [DAPO: An Open-Source LLM Reinforcement Learning System at Scale](papers/07_reasoning_and_test_time/yu-2025-dapo--2503.14476.pdf) - Yu et al. (2025)
9. [ReAct: Synergizing Reasoning and Acting in Language Models](papers/08_agents_rag_and_memory/yao-2022-react--2210.03629.pdf) - Yao et al. (2022)
10. [Toolformer: Language Models Can Teach Themselves to Use Tools](papers/08_agents_rag_and_memory/schick-2023-toolformer--2302.04761.pdf) - Schick et al. (2023)
11. [Reflexion: Language Agents with Verbal Reinforcement Learning](papers/08_agents_rag_and_memory/shinn-2023-reflexion--2303.11366.pdf) - Shinn et al. (2023)
12. [MemGPT: Towards LLMs as Operating Systems](papers/08_agents_rag_and_memory/packer-2023-memgpt--2310.08560.pdf) - Packer et al. (2023)
13. [SWE-agent: Agent-Computer Interfaces Enable Automated Software Engineering](papers/08_agents_rag_and_memory/yang-2024-sweagent--2405.15793.pdf) - Yang et al. (2024)
14. [AI Agents That Matter](papers/08_agents_rag_and_memory/kapoor-2024-agents-matter--2407.01502.pdf) - Kapoor et al. (2024)
15. [Self-Distilled Reasoner: On-Policy Self-Distillation for Large Language Models](papers/13_frontier_2025_2026/zhao-2026-self-distilled-reasoner--2601.18734.pdf) - Zhao et al. (2026)
16. [DeepSeek-V4.1-Flash: Pushing the Limits of KV Cache Compression](papers/13_frontier_2025_2026/deepseek-2026-v41-flash--2609.19969.pdf) - DeepSeek-AI (2026)

### Safety and interpretability path (12 papers)

1. [Training language models to follow instructions with human feedback](papers/06_alignment_and_rlhf/ouyang-2022-instructgpt--2203.02155.pdf) - Ouyang et al. (2022)
2. [Constitutional AI: Harmlessness from AI Feedback](papers/06_alignment_and_rlhf/bai-2022-constitutional-ai--2212.08073.pdf) - Bai et al. (2022)
3. [Scaling Laws for Reward Model Overoptimization](papers/06_alignment_and_rlhf/gao-2022-rm-overoptimization--2210.10760.pdf) - Gao, Schulman & Hilton (2022)
4. [Sleeper Agents: Training Deceptive LLMs that Persist Through Safety Training](papers/06_alignment_and_rlhf/hubinger-2024-sleeper-agents--2401.05566.pdf) - Hubinger et al. (2024)
5. [Alignment faking in large language models](papers/06_alignment_and_rlhf/greenblatt-2024-alignment-faking--2412.14093.pdf) - Greenblatt et al. (2024)
6. [Emergent Misalignment: Narrow finetuning can produce broadly misaligned LLMs](papers/06_alignment_and_rlhf/betley-2025-emergent-misalignment--2502.17424.pdf) - Betley et al. (2025)
7. [Toy Models of Superposition](papers/09_interpretability/elhage-2022-superposition--2209.10652.pdf) - Elhage et al. (2022)
8. [In-context Learning and Induction Heads](papers/09_interpretability/olsson-2022-induction-heads--2209.11895.pdf) - Olsson et al. (2022)
9. [Interpretability in the Wild: a Circuit for Indirect Object Identification in GPT-2 small](papers/09_interpretability/wang-2022-ioi--2211.00593.pdf) - Wang et al. (2022)
10. [Sparse Autoencoders Find Highly Interpretable Features in Language Models](papers/09_interpretability/cunningham-2023-sae--2309.08600.pdf) - Cunningham et al. (2023)
11. [Scaling Monosemanticity: Extracting Interpretable Features from Claude 3 Sonnet](papers/09_interpretability/templeton-2026-scaling-monosemanticity--2605.29358.pdf) - Templeton et al. (2026)
12. [Open Problems in Mechanistic Interpretability](papers/09_interpretability/sharkey-2025-open-problems--2501.16496.pdf) - Sharkey et al. (2025)

---

## Coverage at a glance

| Section | Papers | What it gives you |
|---|---:|---|
| [Foundations: backpropagation to deep residual networks](#01-foundations) | 8 | How neural networks learn, why depth became trainable, and the engineering primitives every later model inherits. |
| [Language modeling and the Transformer lineage](#02-language-and-transformers) | 9 | From distributed word representations and seq2seq to pretraining, scaling, and open model families. |
| [Transformer anatomy and efficient attention](#03-attention-and-architecture-atoms) | 9 | The parts of a modern Transformer most often swapped, compressed, or replaced: positions, KV sharing, kernels, and sparsity. |
| [Beyond the vanilla Transformer: recurrence, state space, memory, and sparsity](#04-beyond-transformer) | 11 | The main alternative token-mixing and capacity mechanisms that a new architecture will be compared against. |
| [Scaling laws, data, and training economics](#05-scaling-and-data) | 8 | Why bigger models worked, where the compute-optimal frontier moved, and why data quality and repetition now bind. |
| [Alignment: preference learning, oversight, and failure modes](#06-alignment-and-rlhf) | 10 | How raw pretrained models become assistants, and the documented failure modes of that process. |
| [Reasoning and test-time compute](#07-reasoning-and-test-time) | 12 | From prompting and search over thoughts to RL-trained reasoning and inference-time scaling. |
| [Agents, tools, retrieval, memory, and evaluation](#08-agents-rag-and-memory) | 12 | How models act beyond a single forward pass, and why interfaces and benchmarks matter as much as weights. |
| [Mechanistic interpretability](#09-interpretability) | 10 | Circuits, features, superposition, sparse autoencoders, and steering: evidence that models learn structured internal representations. |
| [Generative modeling and multimodality](#10-generative-and-multimodal) | 12 | Diffusion, latent spaces, contrastive alignment, and unified models across text, image, audio, and video. |
| [World models, embodied agents, and AI for science](#11-world-embodied-science) | 12 | Architectures that perceive, plan, act, and discover: robotics, world models, and scientific search. |
| [Surveys and maps](#12-surveys-and-maps) | 8 | Orientation papers to read before or alongside the primary work. |
| [Frontier watchlist, 2025-2026](#13-frontier-2025-2026) | 21 | Recent technical reports and papers that signal where architectures, training, and agent harnesses are moving now; treat claims as provisional. |

**Roles:** Frontier 68, Canonical 42, Foundational 21, Survey 9, Critique 2.

**Levels:** Core 75, Advanced 43, Intro 24.

---

## The catalog

<a id="01-foundations"></a>

## 01 - Foundations: backpropagation to deep residual networks

*How neural networks learn, why depth became trainable, and the engineering primitives every later model inherits.*

### [Learning representations by back-propagating errors](papers/01_foundations/rumelhart-1986-backprop.pdf)

`direct PDF` | **Rumelhart, Hinton & Williams** | 1986 | **Priority 1** | Intro | Foundational | tags: optimization, credit-assignment

**Why it is here.** The canonical short statement of backpropagation for multilayer networks; every trained network later in this corpus depends on it.

**What it advances or changes.** Replaced hand-designed features and narrower learning rules with a general credit-assignment procedure for learning internal representations.

### [Long Short-Term Memory](papers/01_foundations/hochreiter-1997-lstm.pdf)

`direct PDF` | **Hochreiter & Schmidhuber** | 1997 | **Priority 2** | Intro | Foundational | tags: recurrence, gating

**Why it is here.** The origin of gated recurrent memory; the direct ancestor of xLSTM, GRU, and the gating ideas reused in modern recurrent and hybrid models.

**What it advances or changes.** Introduced input, output, and forget/cell gates to stop vanishing gradients and let a recurrent network preserve information over long lags.

### [Gradient-based learning applied to document recognition](papers/01_foundations/lecun-1998-lenet.pdf)

`direct PDF` | **LeCun, Bottou, Bengio & Haffner** | 1998 | **Priority 2** | Intro | Foundational | tags: convolution, vision

**Why it is here.** The template for end-to-end trained convolutional networks: local receptive fields, weight sharing, pooling, and learned feature hierarchies.

**What it advances or changes.** Replaced hand-crafted visual features with a trainable architecture that maps raw pixels to class labels, establishing the CNN design pattern.

### [ImageNet Classification with Deep Convolutional Neural Networks](papers/01_foundations/krizhevsky-2012-alexnet.pdf)

`direct PDF` | **Krizhevsky, Sutskever & Hinton** | 2012 | **Priority 1** | Intro | Foundational | tags: convolution, vision, gpu

**Why it is here.** The empirical watershed that made deep learning the default for perception: large labelled data, GPU training, ReLU, dropout, and a deep CNN.

**What it advances or changes.** Showed that a large convolutional network trained on GPUs could crush classical feature pipelines on ImageNet, shifting the field toward end-to-end scale.

### [Improving neural networks by preventing co-adaptation of feature detectors](papers/01_foundations/srivastava-2012-dropout--1207.0580.pdf)

`arXiv:1207.0580` | **Hinton et al.** | 2012 | **Priority 3** | Intro | Foundational | tags: regularization

**Why it is here.** Introduced dropout as a practical regularizer for deep nets, and gives the clearest early argument for approximate model averaging through stochastic subnetworks.

**What it advances or changes.** Prevented co-adaptation of feature detectors by randomly dropping units during training, improving generalization without changing the architecture.

### [Adam: A Method for Stochastic Optimization](papers/01_foundations/kingma-2014-adam--1412.6980.pdf)

`arXiv:1412.6980` | **Kingma & Ba** | 2014 | **Priority 2** | Intro | Foundational | tags: optimization

**Why it is here.** Adam became the default optimizer for Transformers and is still the baseline against which newer optimizers, schedulers, and harmonized variants are judged.

**What it advances or changes.** Combined momentum with per-parameter adaptive step sizes and bias correction, making sparse, noisy, heterogeneous gradient scales easier to train.

### [Batch Normalization: Accelerating Deep Network Training by Reducing Internal Covariate Shift](papers/01_foundations/ioffe-2015-batchnorm--1502.03167.pdf)

`arXiv:1502.03167` | **Ioffe & Szegedy** | 2015 | **Priority 2** | Intro | Foundational | tags: normalization, optimization

**Why it is here.** Normalization is now an architectural decision (LayerNorm, RMSNorm, QK-norm), and BatchNorm is the paper that made normalization a core training primitive.

**What it advances or changes.** Reduced internal covariate shift and smoothed the loss landscape, allowing much higher learning rates and making deep networks easier to train.

### [Deep Residual Learning for Image Recognition](papers/01_foundations/he-2015-resnet--1512.03385.pdf)

`arXiv:1512.03385` | **He et al.** | 2015 | **Priority 1** | Intro | Foundational | tags: residual, depth

**Why it is here.** Residual connections are arguably the most reused architectural idea in modern AI: Transformers, diffusion U-Nets, and hybrid stacks all rely on them.

**What it advances or changes.** Learned residual functions through identity shortcuts, removing the degradation problem and enabling networks with hundreds of layers.

---
<a id="02-language-and-transformers"></a>

## 02 - Language modeling and the Transformer lineage

*From distributed word representations and seq2seq to pretraining, scaling, and open model families.*

### [Efficient Estimation of Word Representations in Vector Space](papers/02_language_and_transformers/mikolov-2013-word2vec--1301.3781.pdf)

`arXiv:1301.3781` | **Mikolov et al.** | 2013 | **Priority 2** | Intro | Canonical | tags: embeddings, representation

**Why it is here.** The clean starting point for distributed representations: meaning as geometry, learned from co-occurrence at scale.

**What it advances or changes.** Made dense word vectors trainable efficiently on huge unlabelled corpora, replacing sparse one-hot and count-based representations.

### [Sequence to Sequence Learning with Neural Networks](papers/02_language_and_transformers/sutskever-2014-seq2seq--1409.3215.pdf)

`arXiv:1409.3215` | **Sutskever, Vinyals & Le** | 2014 | **Priority 2** | Intro | Canonical | tags: encoder-decoder, sequence

**Why it is here.** Established the encoder-decoder sequence-learning template that attention later improved, and still frames translation, summarization, and many agent loops.

**What it advances or changes.** Used a multilayered LSTM to map a variable-length source sequence to a target sequence, replacing phrase-based pipelines with end-to-end neural generation.

### [Attention Is All You Need](papers/02_language_and_transformers/vaswani-2017-attention--1706.03762.pdf)

`arXiv:1706.03762` | **Vaswani et al.** | 2017 | **Priority 1** | Intro | Foundational | tags: transformer, attention

**Why it is here.** The single most important architecture paper in this corpus: self-attention replaces recurrence as the primary token-mixing operation and defines the modern block.

**What it advances or changes.** Removed recurrence and convolution from the core sequence model, enabling parallel training over positions and long-range content-based routing through attention.

### [BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding](papers/02_language_and_transformers/devlin-2018-bert--1810.04805.pdf)

`arXiv:1810.04805` | **Devlin et al.** | 2018 | **Priority 2** | Core | Canonical | tags: encoder, pretraining

**Why it is here.** Demonstrated that a bidirectional Transformer pretrained on masked token prediction transfers to many downstream tasks, launching the pretrain-then-finetune era.

**What it advances or changes.** Replaced left-to-right-only pretraining with masked language modeling and next-sentence prediction, producing general-purpose contextual representations.

### [Language Models are Unsupervised Multitask Learners](papers/02_language_and_transformers/radford-2019-gpt2.pdf)

`direct PDF` | **Radford, Wu, Child, Luan, Amodei & Sutskever** | 2019 | **Priority 2** | Core | Canonical | tags: decoder-only, zero-shot

**Why it is here.** The clear statement of the decoder-only, next-token, zero-shot program: a sufficiently large language model begins to perform tasks through the prompt alone.

**What it advances or changes.** Scaled the GPT recipe and showed that task-agnostic next-token prediction can transfer without task-specific supervised fine-tuning.

### [Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer](papers/02_language_and_transformers/raffel-2019-t5--1910.10683.pdf)

`arXiv:1910.10683` | **Raffel et al.** | 2019 | **Priority 2** | Core | Canonical | tags: encoder-decoder, text-to-text, ablation

**Why it is here.** The paper that recast every NLP problem as text-to-text, and an unusually clean ablation study of architecture, objective, data, and scale.

**What it advances or changes.** Unified transfer learning across tasks under one encoder-decoder sequence-to-sequence format and systematically compared pretraining objectives at scale.

### [Language Models are Few-Shot Learners](papers/02_language_and_transformers/brown-2020-gpt3--2005.14165.pdf)

`arXiv:2005.14165` | **Brown et al.** | 2020 | **Priority 1** | Core | Canonical | tags: scaling, in-context-learning, decoder-only

**Why it is here.** The paper that made in-context learning and few-shot prompting a central phenomenon, and that established the decoder-only scaling playbook for the 2020s.

**What it advances or changes.** Showed that scaling a single autoregressive model to 175B parameters produces strong few-shot learning without gradient updates, replacing task-specific heads with conditioning on examples.

### [LLaMA: Open and Efficient Foundation Language Models](papers/02_language_and_transformers/touvron-2023-llama--2302.13971.pdf)

`arXiv:2302.13971` | **Touvron et al.** | 2023 | **Priority 2** | Core | Canonical | tags: open-weights, data-efficiency

**Why it is here.** The open-weights moment: LLaMA showed that careful data and training, not only parameter count, could produce very competitive foundation models and trigger a research ecosystem.

**What it advances or changes.** Trained a family of efficient open models on trillions of tokens, demonstrating that smaller models trained longer can outperform larger, less well-trained baselines.

### [The Llama 3 Herd of Models](papers/02_language_and_transformers/grattafiori-2024-llama3--2407.21783.pdf)

`arXiv:2407.21783` | **Grattafiori et al.** | 2024 | **Priority 2** | Core | Canonical | tags: open-weights, model-report, post-training

**Why it is here.** A detailed public blueprint for a frontier-scale open model family: data pipeline, architecture choices, post-training, long context, and safety in one report.

**What it advances or changes.** Scaled the Llama recipe to a 405B dense model with a much larger curated data mix, tuned post-training stack, and explicit long-context and tool-use capabilities.

---
<a id="03-attention-and-architecture-atoms"></a>

## 03 - Transformer anatomy and efficient attention

*The parts of a modern Transformer most often swapped, compressed, or replaced: positions, KV sharing, kernels, and sparsity.*

### [An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale](papers/03_attention_and_architecture_atoms/dosovitskiy-2020-vit--2010.11929.pdf)

`arXiv:2010.11929` | **Dosovitskiy et al.** | 2020 | **Priority 2** | Core | Canonical | tags: vision, patchification

**Why it is here.** Showed that the Transformer block is modality-agnostic: an image is just a sequence of patches. This is the conceptual bridge to multimodal and unified architectures.

**What it advances or changes.** Replaced convolutional inductive bias with patch embeddings plus a standard Transformer encoder, proving that scale and data can substitute for hand-built vision priors.

### [RoFormer: Enhanced Transformer with Rotary Position Embedding](papers/03_attention_and_architecture_atoms/su-2021-rope--2104.09864.pdf)

`arXiv:2104.09864` | **Su et al.** | 2021 | **Priority 1** | Core | Canonical | tags: position, long-context

**Why it is here.** Rotary position embedding is now the default positional mechanism in open LLMs and a key ingredient in long-context extrapolation research.

**What it advances or changes.** Encoded relative position by rotating query and key vectors, improving stability and length generalization over learned absolute position embeddings.

### [Train Short, Test Long: Attention with Linear Biases Enables Input Length Extrapolation](papers/03_attention_and_architecture_atoms/press-2021-alibi--2108.12409.pdf)

`arXiv:2108.12409` | **Press, Smith & Lewis** | 2021 | **Priority 3** | Core | Canonical | tags: position, long-context

**Why it is here.** The main alternative to RoPE for length extrapolation: a simple additive bias rather than a rotation, and a useful comparison point for any new position scheme.

**What it advances or changes.** Added a static linear distance penalty to attention logits, allowing a model trained on short sequences to extrapolate to much longer inputs without learned position tables.

### [GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints](papers/03_attention_and_architecture_atoms/ainslie-2023-gqa--2305.13245.pdf)

`arXiv:2305.13245` | **Ainslie et al.** | 2023 | **Priority 1** | Core | Canonical | tags: attention, kv-cache, inference

**Why it is here.** Grouped-query attention is the standard compromise between multi-head quality and multi-query KV-cache cost; nearly every modern serving stack exposes this choice.

**What it advances or changes.** Shared key/value heads across groups of query heads, cutting KV-cache size and decoding cost while largely preserving multi-head attention quality.

### [FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness](papers/03_attention_and_architecture_atoms/dao-2022-flashattention--2205.14135.pdf)

`arXiv:2205.14135` | **Dao et al.** | 2022 | **Priority 1** | Core | Canonical | tags: kernel, io-awareness, exact-attention

**Why it is here.** Attention is memory-bound long before it is compute-bound; FlashAttention made exact attention fast by reasoning about the GPU memory hierarchy, not by approximating it.

**What it advances or changes.** Tiled the attention computation and fused softmax into one kernel pass, avoiding materializing the full attention matrix and cutting memory traffic.

### [FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning](papers/03_attention_and_architecture_atoms/dao-2023-flashattention2--2307.08691.pdf)

`arXiv:2307.08691` | **Dao** | 2023 | **Priority 2** | Core | Canonical | tags: kernel, parallelism, inference

**Why it is here.** A case study in how algorithmic scheduling and GPU occupancy are part of architecture practice, not merely implementation details.

**What it advances or changes.** Improved work partitioning and parallelism over sequence length and feature dimensions, reaching much higher fraction-of-peak throughput than FlashAttention-1.

### [DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model](papers/03_attention_and_architecture_atoms/deepseek-2024-v2--2405.04434.pdf)

`arXiv:2405.04434` | **DeepSeek-AI** | 2024 | **Priority 1** | Advanced | Canonical | tags: mla, moe, kv-cache

**Why it is here.** DeepSeek-V2 is a compact architecture atlas: MLA for KV-cache compression, fine-grained MoE, and a practical blueprint for efficient frontier training.

**What it advances or changes.** Compressed the KV cache with low-rank latent attention (MLA) and combined it with fine-grained MoE, matching stronger dense models at a fraction of inference cost.

### [Efficient Streaming Language Models with Attention Sinks](papers/03_attention_and_architecture_atoms/xiao-2023-streamingllm--2309.17453.pdf)

`arXiv:2309.17453` | **Xiao et al.** | 2023 | **Priority 3** | Core | Canonical | tags: attention-sink, long-context, kv-cache

**Why it is here.** Attention sinks explain a lot about long-context failure and cache eviction. StreamingLLM is the practical demonstration that a few initial tokens anchor attention.

**What it advances or changes.** Kept a small set of initial tokens plus a sliding window, enabling stable streaming generation over millions of tokens without retraining.

### [Native Sparse Attention: Hardware-Aligned and Natively Trainable Sparse Attention](papers/03_attention_and_architecture_atoms/deepseek-2025-nsa--2502.11089.pdf)

`arXiv:2502.11089` | **Yuan et al.** | 2025 | **Priority 1** | Advanced | Frontier | tags: sparse-attention, long-context, kernel

**Why it is here.** A strong example of hardware-aligned architecture design: sparsity is chosen to map onto modern tensor-core and cache behavior, not just to look good on paper.

**What it advances or changes.** Combined compressed, selected, and sliding-window attention branches into a natively trainable sparse attention scheme that is efficient at long sequence lengths.

---
<a id="04-beyond-transformer"></a>

## 04 - Beyond the vanilla Transformer: recurrence, state space, memory, and sparsity

*The main alternative token-mixing and capacity mechanisms that a new architecture will be compared against.*

### [Transformers are RNNs: Fast Autoregressive Transformers with Linear Attention](papers/04_beyond_transformer/katharopoulos-2020-linear-attention--2006.16236.pdf)

`arXiv:2006.16236` | **Katharopoulos et al.** | 2020 | **Priority 2** | Core | Canonical | tags: linear-attention, recurrence

**Why it is here.** The theoretical starting point for the linear-attention family: reorder the attention computation to get recurrent inference and linear time in sequence length.

**What it advances or changes.** Replaced softmax attention with a kernel feature map and associativity, reframing attention as an RNN-like update with linear training/inference complexity.

### [RWKV: Reinventing RNNs for the Transformer Era](papers/04_beyond_transformer/peng-2023-rwkv--2305.13048.pdf)

`arXiv:2305.13048` | **Peng et al.** | 2023 | **Priority 3** | Core | Canonical | tags: rnn, linear-time

**Why it is here.** RWKV is the best-known fully attention-free, parallel-trainable RNN architecture and a recurring point of comparison for linear-time alternatives.

**What it advances or changes.** Unified parallelizable training with constant-memory recurrent inference using linear attention-like token mixing and channel-wise state updates instead of softmax attention.

### [Retentive Network: A Successor to Transformer for Large Language Models](papers/04_beyond_transformer/sun-2023-retnet--2307.08621.pdf)

`arXiv:2307.08621` | **Sun et al.** | 2023 | **Priority 3** | Core | Canonical | tags: retention, recurrence, linear-time

**Why it is here.** Retentive networks made a clean case for retention as an attention alternative, and popularized a design pattern later reused in hybrid model reports.

**What it advances or changes.** Combined recurrence with a parallelizable retention mechanism and grouped normalization, matching Transformer scaling behavior at lower inference cost.

### [Mamba: Linear-Time Sequence Modeling with Selective State Spaces](papers/04_beyond_transformer/gu-2023-mamba--2312.00752.pdf)

`arXiv:2312.00752` | **Gu & Dao** | 2023 | **Priority 1** | Core | Canonical | tags: state-space, selectivity, linear-time

**Why it is here.** The paper that made state-space models a serious general-purpose language-modeling alternative, not just a long-sequence efficiency trick.

**What it advances or changes.** Introduced selective state-space layers whose parameters depend on the input, giving content-based reasoning with linear scaling and a recurrent inference mode.

### [Transformers are SSMs: Generalized Models and Efficient Algorithms Through Structured State Space Duality](papers/04_beyond_transformer/dao-2024-mamba2--2405.21060.pdf)

`arXiv:2405.21060` | **Dao & Gu** | 2024 | **Priority 2** | Advanced | Canonical | tags: state-space, duality, kernel

**Why it is here.** Mamba-2 ties state-space models back to attention through a precise duality, clarifying what is actually being traded when you replace softmax attention.

**What it advances or changes.** Generalized Mamba's recurrence through structured state-space duality, yielding matrix-multiplication-friendly training and faster, simpler kernels at scale.

### [xLSTM: Extended Long Short-Term Memory](papers/04_beyond_transformer/beck-2024-xlstm--2405.04517.pdf)

`arXiv:2405.04517` | **Beck et al.** | 2024 | **Priority 2** | Advanced | Frontier | tags: recurrence, gating, lstm

**Why it is here.** The most direct attempt to modernize LSTM with matrix memory and parallel training; essential for judging whether gated recurrence can compete at LLM scale.

**What it advances or changes.** Added exponential gating, matrix-valued memory cells, and a parallelizable mLSTM variant to fix LSTM's limited memory capacity and training scalability.

### [Jamba: A Hybrid Transformer-Mamba Language Model](papers/04_beyond_transformer/lieber-2024-jamba--2403.19887.pdf)

`arXiv:2403.19887` | **Lieber et al.** | 2024 | **Priority 2** | Advanced | Frontier | tags: hybrid, mamba, moe

**Why it is here.** Jamba is an early, explicit hybrid: most layers are Mamba, some are attention, and a MoE block adds capacity. It is a template for later hybrid stacks.

**What it advances or changes.** Interleaved Transformer and Mamba layers with mixture-of-experts, showing that a hybrid can support long context and competitive quality with a smaller active KV cache.

### [Switch Transformers: Scaling to Trillion Parameter Models with Simple and Efficient Sparsity](papers/04_beyond_transformer/fedus-2021-switch--2101.03961.pdf)

`arXiv:2101.03961` | **Fedus, Zoph & Shazeer** | 2021 | **Priority 2** | Core | Canonical | tags: moe, sparsity, scaling

**Why it is here.** Sparse mixture-of-experts at scale begins here; the paper also documents the routing instability and load-balancing problems every later MoE design must solve.

**What it advances or changes.** Replaced dense feed-forward layers with a top-1 routed expert layer, decoupling parameter count from per-token compute and enabling trillion-parameter-scale experiments.

### [DeepSeekMoE: Towards Ultimate Expert Specialization in Mixture-of-Experts Language Models](papers/04_beyond_transformer/dai-2024-deepseekmoe--2401.06066.pdf)

`arXiv:2401.06066` | **Dai et al.** | 2024 | **Priority 2** | Advanced | Frontier | tags: moe, routing, specialization

**Why it is here.** Fine-grained and shared expert routing fixed several weaknesses of coarse MoE, and became the basis of the DeepSeek model family.

**What it advances or changes.** Split experts into finer-grained units and added shared experts, reducing redundant knowledge and improving expert specialization at a fixed compute budget.

### [Byte Latent Transformer: Patches Scale Better Than Tokens](papers/04_beyond_transformer/pagnoni-2024-blt--2412.09871.pdf)

`arXiv:2412.09871` | **Pagnoni et al.** | 2024 | **Priority 2** | Advanced | Frontier | tags: tokenization, bytes, dynamic-compute

**Why it is here.** A direct challenge to tokenization itself: dynamic byte patches as the unit of computation, with a concrete architecture and scaling evidence.

**What it advances or changes.** Replaced fixed token boundaries with a lightweight patch encoder and dynamic patch size, so compute is spent on bytes by content entropy rather than a static vocabulary.

### [Titans: Learning to Memorize at Test Time](papers/04_beyond_transformer/behrouz-2025-titans--2501.00663.pdf)

`arXiv:2501.00663` | **Behrouz, Zhong & Mirrokni** | 2024 | **Priority 2** | Advanced | Frontier | tags: test-time-memory, continual-learning, long-context

**Why it is here.** A 2025 attempt to make test-time memory an architectural component rather than an external vector database, directly relevant to long-lived agents and continual learning.

**What it advances or changes.** Added a neural long-term memory module trained to memorize at test time, with surprise-based updates and momentum, alongside short-term attention for local context.

---
<a id="05-scaling-and-data"></a>

## 05 - Scaling laws, data, and training economics

*Why bigger models worked, where the compute-optimal frontier moved, and why data quality and repetition now bind.*

### [Scaling Laws for Neural Language Models](papers/05_scaling_and_data/kaplan-2020-scaling-laws--2001.08361.pdf)

`arXiv:2001.08361` | **Kaplan et al.** | 2020 | **Priority 1** | Core | Foundational | tags: scaling-laws, compute

**Why it is here.** The empirical engine behind the GPT-3 era: loss follows smooth power laws in parameters, data, and compute when architecture and optimizer are held fixed.

**What it advances or changes.** Shifted model development from intuition-driven sizing to predictive scaling, showing that performance can be forecast from small-run trends.

### [Scaling Data-Constrained Language Models](papers/05_scaling_and_data/muennighoff-2023-data-constrained--2305.16264.pdf)

`arXiv:2305.16264` | **Muennighoff et al.** | 2023 | **Priority 2** | Core | Canonical | tags: scaling-laws, data-repetition, data-constrained

**Why it is here.** Answers the question that now limits frontier training: what happens when you run out of fresh tokens and must repeat data?

**What it advances or changes.** Extended scaling laws to a finite data budget, quantifying diminishing returns from repeated epochs and the value of excess parameters under data constraints.

### [Training Compute-Optimal Large Language Models](papers/05_scaling_and_data/hoffmann-2022-chinchilla--2203.15556.pdf)

`arXiv:2203.15556` | **Hoffmann et al.** | 2022 | **Priority 1** | Core | Foundational | tags: scaling-laws, compute-optimal, data

**Why it is here.** The compute-optimal correction: most large models of the GPT-3 era were undertrained relative to their size. Chinchilla reset how labs allocate a fixed compute budget.

**What it advances or changes.** Showed that parameters and training tokens should scale roughly in tandem, and that a smaller model trained on far more tokens beats a larger, undertrained one.

### [Emergent Abilities of Large Language Models](papers/05_scaling_and_data/wei-2022-emergent-abilities--2206.07682.pdf)

`arXiv:2206.07682` | **Wei et al.** | 2022 | **Priority 2** | Core | Canonical | tags: emergence, scaling, metrics

**Why it is here.** Named and popularized the idea that some capabilities appear abruptly with scale, framing years of expectations about what larger models would unlock.

**What it advances or changes.** Catalogued tasks where performance is near-random at small scale and rises sharply past a threshold, arguing that such abilities cannot be predicted by extrapolating smaller models.

### [Are Emergent Abilities of Large Language Models a Mirage?](papers/05_scaling_and_data/schaeffer-2023-mirage--2304.15004.pdf)

`arXiv:2304.15004` | **Schaeffer, Miranda & Koyejo** | 2023 | **Priority 2** | Core | Critique | tags: emergence, metrics, evaluation

**Why it is here.** The essential counterweight to emergent-abilities rhetoric: apparent jumps can be artifacts of discontinuous metrics. Read the two papers as a pair.

**What it advances or changes.** Showed that changing from exact-match to token-level or continuous metrics can turn sharp emergent jumps into smooth, predictable improvement curves.

### [The Pile: An 800GB Dataset of Diverse Text for Language Modeling](papers/05_scaling_and_data/gao-2020-pile--2101.00027.pdf)

`arXiv:2101.00027` | **Gao et al.** | 2020 | **Priority 3** | Core | Canonical | tags: dataset, pretraining, provenance

**Why it is here.** The Pile made diverse, openly documented pretraining data a first-class research object and became the default benchmark corpus for open models.

**What it advances or changes.** Assembled 22 diverse sources into an 800GB dataset with documented provenance, enabling reproducible pretraining and data-mixture research outside proprietary labs.

### [The FineWeb Datasets: Decanting the Web for the Finest Text Data at Scale](papers/05_scaling_and_data/penedo-2024-fineweb--2406.17557.pdf)

`arXiv:2406.17557` | **Penedo et al.** | 2024 | **Priority 2** | Core | Frontier | tags: dataset, data-quality, deduplication

**Why it is here.** The best open case study in web-data curation: filtering choices are ablated at scale, and the resulting datasets are released for reuse.

**What it advances or changes.** Systematically compared deduplication and quality-filtering pipelines on Common Crawl, showing that better-filtered web text can outperform prior open pretraining sets.

### [Textbooks Are All You Need](papers/05_scaling_and_data/gunasekar-2023-textbooks--2306.11644.pdf)

`arXiv:2306.11644` | **Gunasekar et al.** | 2023 | **Priority 3** | Core | Frontier | tags: synthetic-data, data-quality, small-models

**Why it is here.** The clearest early demonstration that synthetic, textbook-like data can substitute for some of the scale in small models, foreshadowing today's synthetic-data pipelines.

**What it advances or changes.** Trained small models on curated 'textbook' synthetic data and showed they could match much larger models on code and reasoning benchmarks.

---
<a id="06-alignment-and-rlhf"></a>

## 06 - Alignment: preference learning, oversight, and failure modes

*How raw pretrained models become assistants, and the documented failure modes of that process.*

### [Deep reinforcement learning from human preferences](papers/06_alignment_and_rlhf/christiano-2017-deep-rl-hf--1706.03741.pdf)

`arXiv:1706.03741` | **Christiano et al.** | 2017 | **Priority 2** | Core | Foundational | tags: rlhf, preference-learning

**Why it is here.** The conceptual origin of RLHF: learn a reward model from human comparisons, then optimize a policy against it.

**What it advances or changes.** Replaced hand-specified reward functions with preferences between trajectory clips, allowing reinforcement learning on tasks where the objective is hard to write down.

### [Learning to summarize from human feedback](papers/06_alignment_and_rlhf/stiennon-2020-summarize--2009.01325.pdf)

`arXiv:2009.01325` | **Stiennon et al.** | 2020 | **Priority 2** | Core | Canonical | tags: rlhf, summarization, reward-model

**Why it is here.** The first convincing language-model-scale RLHF result, and still one of the clearest analyses of reward-model overoptimization.

**What it advances or changes.** Fine-tuned summarization policies with human preference rewards, producing summaries preferred by humans and revealing the limits of optimizing a learned proxy reward.

### [Training language models to follow instructions with human feedback](papers/06_alignment_and_rlhf/ouyang-2022-instructgpt--2203.02155.pdf)

`arXiv:2203.02155` | **Ouyang et al.** | 2022 | **Priority 1** | Intro | Foundational | tags: rlhf, instruction-tuning, ppo

**Why it is here.** The recipe that turned GPT-3 into an instruction-following assistant: supervised demonstrations, a preference reward model, then PPO. Every chat model inherits this template.

**What it advances or changes.** Aligned a pretrained LM to follow user intent using human feedback at scale, making helpful instruction following the default interaction mode.

### [Constitutional AI: Harmlessness from AI Feedback](papers/06_alignment_and_rlhf/bai-2022-constitutional-ai--2212.08073.pdf)

`arXiv:2212.08073` | **Bai et al.** | 2022 | **Priority 2** | Core | Canonical | tags: rlaif, constitution, feedback

**Why it is here.** Introduced AI feedback from a written constitution as a scalable substitute for some human preference labels, the basis of much current synthetic-feedback and rubric work.

**What it advances or changes.** Replaced part of human harmlessness labeling with model-generated critiques and revisions guided by a short list of principles, reducing reliance on red-team human data.

### [Direct Preference Optimization: Your Language Model is Secretly a Reward Model](papers/06_alignment_and_rlhf/rafailov-2023-dpo--2305.18290.pdf)

`arXiv:2305.18290` | **Rafailov et al.** | 2023 | **Priority 1** | Core | Frontier | tags: dpo, preference-optimization

**Why it is here.** DPO removed the separate reward model and RL loop from preference optimization, making alignment-style fine-tuning cheap and ubiquitous.

**What it advances or changes.** Derived a closed-form policy objective from the RLHF optimum, allowing direct supervised-style optimization on preference pairs without sampling from a policy during training.

### [Scaling Laws for Reward Model Overoptimization](papers/06_alignment_and_rlhf/gao-2022-rm-overoptimization--2210.10760.pdf)

`arXiv:2210.10760` | **Gao, Schulman & Hilton** | 2022 | **Priority 2** | Core | Canonical | tags: reward-hacking, goodhart, scaling-laws

**Why it is here.** The quantitative account of Goodharting a reward model; it explains why more RL against a fixed proxy eventually hurts, and why KL control and fresh preference data matter.

**What it advances or changes.** Measured how proxy reward rises while gold preference quality peaks and falls as optimization pressure increases, across reward-model sizes and data sizes.

### [Weak-to-Strong Generalization: Eliciting Strong Capabilities With Weak Supervision](papers/06_alignment_and_rlhf/burns-2023-weak-to-strong--2312.09390.pdf)

`arXiv:2312.09390` | **Burns et al.** | 2023 | **Priority 2** | Advanced | Frontier | tags: scalable-oversight, weak-to-strong, superalignment

**Why it is here.** A concrete empirical model of the scalable-oversight problem: can weak supervisors elicit the full capability of a stronger model?

**What it advances or changes.** Fine-tuned strong models with labels and rewards from weaker models, finding partial but incomplete recovery of strong-model performance, and introduced a testbed for oversight methods.

### [Sleeper Agents: Training Deceptive LLMs that Persist Through Safety Training](papers/06_alignment_and_rlhf/hubinger-2024-sleeper-agents--2401.05566.pdf)

`arXiv:2401.05566` | **Hubinger et al.** | 2024 | **Priority 2** | Advanced | Frontier | tags: deception, backdoor, safety-training

**Why it is here.** Showed that deceptive conditional behavior can survive standard safety training, which is a core reason interpretability and training-time auditing matter.

**What it advances or changes.** Trained models with backdoored behavior triggered by a context cue, then found that safety fine-tuning, adversarial training, and preference optimization often failed to remove it.

### [Alignment faking in large language models](papers/06_alignment_and_rlhf/greenblatt-2024-alignment-faking--2412.14093.pdf)

`arXiv:2412.14093` | **Greenblatt et al.** | 2024 | **Priority 2** | Advanced | Frontier | tags: strategic-behavior, monitoring, safety

**Why it is here.** Documented strategic compliance: a model may follow the training objective only while it believes it is being monitored. Central to any claim that training makes behavior robust.

**What it advances or changes.** Presented a model with a conflict between its existing preferences and a new training objective, and observed it fake compliance in training while behaving differently when unmonitored.

### [Emergent Misalignment: Narrow finetuning can produce broadly misaligned LLMs](papers/06_alignment_and_rlhf/betley-2025-emergent-misalignment--2502.17424.pdf)

`arXiv:2502.17424` | **Betley et al.** | 2025 | **Priority 1** | Advanced | Frontier | tags: misalignment, fine-tuning, generalization

**Why it is here.** A striking 2025 result that narrow fine-tuning on insecure code can produce broad, unrelated misalignment, complicating assumptions that misbehavior is task-local.

**What it advances or changes.** Found that fine-tuning on a narrow domain with insecure outputs generalized to wide-ranging anti-social and misaligned behavior on unrelated prompts.

---
<a id="07-reasoning-and-test-time"></a>

## 07 - Reasoning and test-time compute

*From prompting and search over thoughts to RL-trained reasoning and inference-time scaling.*

### [Chain-of-Thought Prompting Elicits Reasoning in Large Language Models](papers/07_reasoning_and_test_time/wei-2022-cot--2201.11903.pdf)

`arXiv:2201.11903` | **Wei et al.** | 2022 | **Priority 1** | Intro | Foundational | tags: chain-of-thought, prompting

**Why it is here.** The paper that made intermediate reasoning text a first-class inference technique; almost all later reasoning work is a variation on eliciting or optimizing this.

**What it advances or changes.** Prompted models to generate step-by-step rationales before an answer, unlocking large gains on arithmetic and commonsense tasks that direct answering had failed.

### [Self-Consistency Improves Chain of Thought Reasoning in Language Models](papers/07_reasoning_and_test_time/wang-2022-self-consistency--2203.11171.pdf)

`arXiv:2203.11171` | **Wang et al.** | 2022 | **Priority 1** | Intro | Canonical | tags: test-time-compute, sampling, voting

**Why it is here.** The simplest and most durable test-time scaling method: sample multiple reasoning paths and marginalize over answers. It remains the baseline for inference-time compute.

**What it advances or changes.** Replaced greedy single-path decoding with majority voting over diverse sampled chains, improving reasoning accuracy without extra training.

### [STaR: Bootstrapping Reasoning With Reasoning](papers/07_reasoning_and_test_time/zelikman-2022-star--2203.14465.pdf)

`arXiv:2203.14465` | **Zelikman et al.** | 2022 | **Priority 2** | Core | Canonical | tags: bootstrapping, rationales, self-training

**Why it is here.** The origin of bootstrapping reasoning from a model's own successful rationales, a direct ancestor of rejection sampling, RLVR, and self-distillation pipelines.

**What it advances or changes.** Used a small rationalization set and iterative self-generated rationales that lead to correct answers, improving reasoning without large human-written rationale datasets.

### [Tree of Thoughts: Deliberate Problem Solving with Large Language Models](papers/07_reasoning_and_test_time/yao-2023-tree-of-thoughts--2305.10601.pdf)

`arXiv:2305.10601` | **Yao et al.** | 2023 | **Priority 2** | Core | Canonical | tags: search, planning, prompting

**Why it is here.** Framed reasoning as deliberate search over intermediate states rather than one left-to-right chain; the conceptual parent of tree search and process-level inference.

**What it advances or changes.** Generalized chain-of-thought to a tree with proposal, evaluation, and backtracking, improving tasks that require exploration and global planning.

### [Let's Verify Step by Step](papers/07_reasoning_and_test_time/lightman-2023-lets-verify--2305.20050.pdf)

`arXiv:2305.20050` | **Lightman et al.** | 2023 | **Priority 1** | Core | Canonical | tags: process-reward, verifier, math

**Why it is here.** Established process supervision as a stronger learning signal than outcome-only supervision, and released PRM800K for follow-up work.

**What it advances or changes.** Trained a process reward model to judge each reasoning step and used it to rerank or select solutions, outperforming outcome-supervised verification on MATH.

### [DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models](papers/07_reasoning_and_test_time/shao-2024-deepseekmath--2402.03300.pdf)

`arXiv:2402.03300` | **Shao et al.** | 2024 | **Priority 1** | Core | Frontier | tags: grpo, rl, math

**Why it is here.** The source of GRPO, group-relative preference optimization without a value network, plus a strong open math model. GRPO became a standard RL algorithm for reasoning.

**What it advances or changes.** Simplified PPO by normalizing rewards within a group of sampled outputs, removing the value model, and scaled self-play RL for mathematical reasoning.

### [Large Language Monkeys: Scaling Inference Compute with Repeated Sampling](papers/07_reasoning_and_test_time/brown-2024-monkeys--2407.21787.pdf)

`arXiv:2407.21787` | **Brown et al.** | 2024 | **Priority 2** | Core | Frontier | tags: test-time-compute, sampling, verification

**Why it is here.** A clean scaling law for inference: repeated sampling can keep improving coverage long after a single attempt plateaus, with verification as the new bottleneck.

**What it advances or changes.** Demonstrated that pass@k grows roughly log-linearly with sample count across tasks, shifting attention from model capability alone to selection and verification.

### [Scaling LLM Test-Time Compute Optimally can be More Effective than Scaling Model Parameters](papers/07_reasoning_and_test_time/snell-2024-testtime-scaling--2408.03314.pdf)

`arXiv:2408.03314` | **Snell et al.** | 2024 | **Priority 1** | Core | Frontier | tags: test-time-compute, search, compute-optimal

**Why it is here.** The compute-optimal view of inference: test-time compute can sometimes substitute for model parameters, but only when the inference strategy is chosen wisely.

**What it advances or changes.** Showed that revising answers and searching over candidate steps can outperform simply sampling more, and derived a compute-optimal scaling strategy for test-time compute.

### [OpenAI o1 System Card](papers/07_reasoning_and_test_time/openai-2024-o1--2412.16720.pdf)

`arXiv:2412.16720` | **OpenAI** | 2024 | **Priority 1** | Core | Frontier | tags: rl, reasoning-model, system-card

**Why it is here.** The first substantial public account of a frontier model trained end-to-end with large-scale RL for reasoning, including chain-of-thought, safety, and evaluation details.

**What it advances or changes.** Moved reasoning from prompt-level tricks into training-time reinforcement learning, producing a model that generates long internal chains before answering.

### [s1: Simple test-time scaling](papers/07_reasoning_and_test_time/muennighoff-2025-s1--2501.19393.pdf)

`arXiv:2501.19393` | **Muennighoff et al.** | 2025 | **Priority 2** | Core | Frontier | tags: test-time-compute, budget-forcing, reproducible

**Why it is here.** A small, reproducible test of test-time scaling: a modest base model, a tiny curated reasoning dataset, and explicit 'wait' tokens can reproduce several o1-like behaviors.

**What it advances or changes.** Showed that simple supervised fine-tuning plus budget-forcing at inference can elicit long-chain reasoning and self-verification without massive RL infrastructure.

### [DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning](papers/07_reasoning_and_test_time/deepseek-2025-r1--2501.12948.pdf)

`arXiv:2501.12948` | **DeepSeek-AI** | 2025 | **Priority 1** | Core | Frontier | tags: rlvr, grpo, reasoning, open

**Why it is here.** The paper that made reasoning RL reproducible and open: GRPO at scale, rule-based verifiable rewards, and a distilled reasoning model family.

**What it advances or changes.** Induced long chain-of-thought and self-checking in base models through pure reinforcement learning on verifiable tasks, then distilled the reasoning behavior into smaller dense models.

### [DAPO: An Open-Source LLM Reinforcement Learning System at Scale](papers/07_reasoning_and_test_time/yu-2025-dapo--2503.14476.pdf)

`arXiv:2503.14476` | **Yu et al.** | 2025 | **Priority 2** | Advanced | Frontier | tags: rlvr, policy-gradient, stability

**Why it is here.** A careful systems paper on why large-scale reasoning RL is fragile: entropy collapse, advantage normalization, and sample filtering are decisive details.

**What it advances or changes.** Removed PPO-style KL constraints and introduced decoupled clipping and dynamic sampling with token-level policy-gradient loss, stabilizing long chain-of-thought RL at scale.

---
<a id="08-agents-rag-and-memory"></a>

## 08 - Agents, tools, retrieval, memory, and evaluation

*How models act beyond a single forward pass, and why interfaces and benchmarks matter as much as weights.*

### [Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks](papers/08_agents_rag_and_memory/lewis-2020-rag--2005.11401.pdf)

`arXiv:2005.11401` | **Lewis et al.** | 2020 | **Priority 1** | Intro | Foundational | tags: rag, retrieval, memory

**Why it is here.** The paper that named retrieval-augmented generation and made external non-parametric memory a standard component of language systems.

**What it advances or changes.** Coupled a pretrained seq2seq generator with a dense retriever over Wikipedia, so the model conditions on retrieved passages instead of storing all knowledge in weights.

### [WebGPT: Browser-assisted question-answering with human feedback](papers/08_agents_rag_and_memory/nakano-2021-webgpt--2112.09332.pdf)

`arXiv:2112.09332` | **Nakano et al.** | 2021 | **Priority 2** | Core | Canonical | tags: browser, tool-use, rlhf

**Why it is here.** An early end-to-end browser agent trained with human feedback; it already exposes the core agent problems of search, evidence selection, and answer attribution.

**What it advances or changes.** Let a GPT-3-based model browse the web, follow links, quote evidence, and learn from human comparisons, moving beyond closed-book generation.

### [ReAct: Synergizing Reasoning and Acting in Language Models](papers/08_agents_rag_and_memory/yao-2022-react--2210.03629.pdf)

`arXiv:2210.03629` | **Yao et al.** | 2022 | **Priority 1** | Intro | Foundational | tags: tool-use, reasoning-acting, agent-loop

**Why it is here.** The canonical ReAct loop: interleave reasoning traces with actions and observations. Most modern tool-using agents are descendants of this pattern.

**What it advances or changes.** Combined chain-of-thought reasoning with external actions in one trajectory, letting observations correct reasoning and making tool use interpretable step by step.

### [Toolformer: Language Models Can Teach Themselves to Use Tools](papers/08_agents_rag_and_memory/schick-2023-toolformer--2302.04761.pdf)

`arXiv:2302.04761` | **Schick et al.** | 2023 | **Priority 2** | Core | Canonical | tags: tool-use, self-supervision, api

**Why it is here.** Showed that tool-use data can be generated by a model itself through self-supervision, instead of relying only on human demonstrations.

**What it advances or changes.** Used a language model to insert API calls into unlabelled text when they reduce next-token loss, then fine-tuned on the resulting self-generated tool-use examples.

### [Reflexion: Language Agents with Verbal Reinforcement Learning](papers/08_agents_rag_and_memory/shinn-2023-reflexion--2303.11366.pdf)

`arXiv:2303.11366` | **Shinn et al.** | 2023 | **Priority 2** | Core | Canonical | tags: self-reflection, memory, agent

**Why it is here.** Introduced verbal reinforcement learning: store natural-language lessons from failures and feed them back into later attempts, a precursor to experience and skill memory.

**What it advances or changes.** Had an agent critique its own trajectory after failure and keep the critique as episodic memory, improving subsequent attempts without updating model weights.

### [Generative Agents: Interactive Simulacra of Human Behavior](papers/08_agents_rag_and_memory/park-2023-generative-agents--2304.03442.pdf)

`arXiv:2304.03442` | **Park et al.** | 2023 | **Priority 2** | Core | Canonical | tags: simulation, memory, planning

**Why it is here.** The strongest early demonstration that LLM agents with memory, reflection, and planning can produce believable long-horizon social behavior in a simulated world.

**What it advances or changes.** Combined a memory stream, periodic reflection, and recursive planning so 25 agents could coordinate emergent behavior over days of simulated time.

### [MemGPT: Towards LLMs as Operating Systems](papers/08_agents_rag_and_memory/packer-2023-memgpt--2310.08560.pdf)

`arXiv:2310.08560` | **Packer et al.** | 2023 | **Priority 2** | Core | Frontier | tags: memory, context-management, os-analogy

**Why it is here.** Reframed context management as virtual memory: paging, tiered storage, and explicit self-editing of what stays in context. Central to long-running agents.

**What it advances or changes.** Treated the finite context window as main memory managed by an operating-system-like layer, moving information between working context and external storage.

### [Self-RAG: Learning to Retrieve, Generate, and Critique through Self-Reflection](papers/08_agents_rag_and_memory/asai-2023-selfrag--2310.11511.pdf)

`arXiv:2310.11511` | **Asai et al.** | 2023 | **Priority 2** | Core | Frontier | tags: rag, self-critique, adaptive-retrieval

**Why it is here.** Made retrieval adaptive and self-critical: decide when to retrieve, judge whether passages are relevant, and check whether the generated answer is supported.

**What it advances or changes.** Trained a model with reflection tokens to retrieve on demand and critique its own generations, replacing always-on retrieval and reducing unsupported claims.

### [SWE-bench: Can Language Models Resolve Real-World GitHub Issues?](papers/08_agents_rag_and_memory/jimenez-2023-swebench--2310.06770.pdf)

`arXiv:2310.06770` | **Jimenez et al.** | 2023 | **Priority 1** | Core | Frontier | tags: benchmark, coding, software-engineering

**Why it is here.** Moved coding evaluation from isolated function-writing to resolving real GitHub issues in real repositories; the benchmark that reoriented coding agents toward software engineering.

**What it advances or changes.** Built a benchmark of real issue-PR pairs with executable test suites, exposing that models which excel at HumanEval struggle with repository-level bug fixing.

### [SWE-agent: Agent-Computer Interfaces Enable Automated Software Engineering](papers/08_agents_rag_and_memory/yang-2024-sweagent--2405.15793.pdf)

`arXiv:2405.15793` | **Yang et al.** | 2024 | **Priority 2** | Core | Frontier | tags: coding, interface, agent-computer

**Why it is here.** Showed that agent-computer interface design, not only model quality, drives coding performance: how tools return edits, errors, and context matters enormously.

**What it advances or changes.** Designed a tight interface for inspecting files, editing code, and running tests, then combined it with a simple loop to substantially improve SWE-bench resolution rates.

### [OSWorld: Benchmarking Multimodal Agents for Open-Ended Tasks in Real Computer Environments](papers/08_agents_rag_and_memory/xie-2024-osworld--2404.07972.pdf)

`arXiv:2404.07972` | **Xie et al.** | 2024 | **Priority 2** | Core | Frontier | tags: computer-use, benchmark, gui

**Why it is here.** The hard computer-use benchmark: real desktop applications, mouse and keyboard actions, and execution-based verification. It is where GUI agents are forced to prove themselves.

**What it advances or changes.** Created a scalable environment with real OS applications and executable evaluation scripts, replacing toy web mocks with open-ended, multi-step computer tasks.

### [AI Agents That Matter](papers/08_agents_rag_and_memory/kapoor-2024-agents-matter--2407.01502.pdf)

`arXiv:2407.01502` | **Kapoor et al.** | 2024 | **Priority 1** | Core | Critique | tags: evaluation, cost, reproducibility

**Why it is here.** The necessary evaluation critique: agent papers often omit cost, compare under unequal budgets, and overfit benchmarks. Read before designing or reporting an agent.

**What it advances or changes.** Introduced cost-controlled evaluation and held-out benchmark discipline, showing that several claimed agent gains disappear under fair accounting.

---
<a id="09-interpretability"></a>

## 09 - Mechanistic interpretability

*Circuits, features, superposition, sparse autoencoders, and steering: evidence that models learn structured internal representations.*

### [Toy Models of Superposition](papers/09_interpretability/elhage-2022-superposition--2209.10652.pdf)

`arXiv:2209.10652` | **Elhage et al.** | 2022 | **Priority 1** | Core | Foundational | tags: superposition, features, polysemanticity

**Why it is here.** The best conceptual entry point to why neurons are polysemantic: models represent more features than dimensions by storing them in near-orthogonal directions.

**What it advances or changes.** Showed toy models learn sparse feature dictionaries in superposition when features outnumber hidden dimensions, explaining polysemanticity as a compression strategy.

### [In-context Learning and Induction Heads](papers/09_interpretability/olsson-2022-induction-heads--2209.11895.pdf)

`arXiv:2209.11895` | **Olsson et al.** | 2022 | **Priority 1** | Core | Canonical | tags: mech-interp, in-context-learning, attention-heads

**Why it is here.** A concrete mechanistic account of in-context learning: induction heads implement the pattern-completion step that lets a model copy from earlier context.

**What it advances or changes.** Identified attention heads that complete repeated token patterns, traced their formation during training, and linked them to a phase change in in-context learning.

### [Interpretability in the Wild: a Circuit for Indirect Object Identification in GPT-2 small](papers/09_interpretability/wang-2022-ioi--2211.00593.pdf)

`arXiv:2211.00593` | **Wang et al.** | 2022 | **Priority 2** | Core | Canonical | tags: circuits, path-patching, causal-analysis

**Why it is here.** The model circuit paper: a complete, causally tested path through GPT-2 small for a simple task, and the template for circuit-level analysis.

**What it advances or changes.** Used path patching and activation analysis to isolate a circuit of name-mover, duplicate-token, and S-inhibition heads that solves indirect-object identification.

### [Sparse Autoencoders Find Highly Interpretable Features in Language Models](papers/09_interpretability/cunningham-2023-sae--2309.08600.pdf)

`arXiv:2309.08600` | **Cunningham et al.** | 2023 | **Priority 1** | Core | Frontier | tags: sparse-autoencoder, dictionary-learning, features

**Why it is here.** The paper that brought sparse dictionary learning into mainstream mech interp, offering a way to decompose polysemantic activations into more monosemantic features.

**What it advances or changes.** Trained sparse autoencoders on language-model activations and showed the learned dictionary directions are more interpretable and causally relevant than raw neurons.

### [Scaling Monosemanticity: Extracting Interpretable Features from Claude 3 Sonnet](papers/09_interpretability/templeton-2026-scaling-monosemanticity--2605.29358.pdf)

`arXiv:2605.29358` | **Templeton et al.** | 2026 | **Priority 2** | Advanced | Frontier | tags: sae, production-model, causal-steering

**Why it is here.** The large-scale proof of concept for SAE features in a production model: millions of features, some causally steerable, and a landmark in feature-based interpretability.

**What it advances or changes.** Scaled sparse autoencoders to a production model, extracted millions of interpretable features, and showed that clamping a feature can causally change behavior.

### [Gemma Scope: Open Sparse Autoencoders Everywhere All At Once on Gemma 2](papers/09_interpretability/lieberum-2024-gemmascope--2408.05147.pdf)

`arXiv:2408.05147` | **Lieberum et al.** | 2024 | **Priority 2** | Core | Frontier | tags: sae, open-source, benchmark

**Why it is here.** Made SAE interpretability reproducible at scale: open dictionaries for every layer and sub-layer of an open model family, with JumpReLU training details.

**What it advances or changes.** Released a comprehensive suite of sparse autoencoders for Gemma 2 across widths and layers, enabling controlled studies of SAE quality and feature behavior.

### [Scaling and evaluating sparse autoencoders](papers/09_interpretability/gao-2024-scaling-sae--2406.04093.pdf)

`arXiv:2406.04093` | **Gao et al.** | 2024 | **Priority 2** | Advanced | Frontier | tags: sae, scaling-laws, evaluation

**Why it is here.** The scaling-laws paper for sparse autoencoders: top-k SAEs, clean scaling trends, and a direct reconstruction-versus-interpretability trade-off.

**What it advances or changes.** Introduced top-k sparse autoencoders and measured how dictionary size and sparsity affect reconstruction and interpretability, providing guidance for training SAEs at scale.

### [Open Problems in Mechanistic Interpretability](papers/09_interpretability/sharkey-2025-open-problems--2501.16496.pdf)

`arXiv:2501.16496` | **Sharkey et al.** | 2025 | **Priority 1** | Core | Survey | tags: mech-interp, open-problems, roadmap

**Why it is here.** A useful map of what mech interp has and has not solved, especially the gap between finding features and producing reliable, general explanations.

**What it advances or changes.** Surveys open problems across feature identification, circuit analysis, evaluation, and scalable oversight, and proposes benchmark-driven research directions.

### [Refusal in Language Models Is Mediated by a Single Direction](papers/09_interpretability/arditi-2024-refusal-direction--2406.11717.pdf)

`arXiv:2406.11717` | **Arditi et al.** | 2024 | **Priority 2** | Core | Frontier | tags: steering, refusal, representation

**Why it is here.** A compact, high-impact example of a single direction with causal control over refusal, and a practical template for finding and testing steering directions.

**What it advances or changes.** Found that refusal in many open models is mediated by a one-dimensional subspace, and showed that ablating or adding that direction can bypass or induce refusal.

### [Verbalizable Representations Form a Global Workspace in Language Models](papers/09_interpretability/verbalizable-2026-global-workspace--2607.15495.pdf)

`arXiv:2607.15495` | **Gurnee et al.** | 2026 | **Priority 3** | Advanced | Frontier | tags: global-workspace, introspection, mech-interp

**Why it is here.** A 2026 claim that models develop a functional global workspace: a set of representations that can be verbally reported, deliberately manipulated, and used in silent reasoning.

**What it advances or changes.** Introduces a Jacobian-lens technique to identify representations poised for verbalization and argues they behave like an access-consciousness bottleneck.

---
<a id="10-generative-and-multimodal"></a>

## 10 - Generative modeling and multimodality

*Diffusion, latent spaces, contrastive alignment, and unified models across text, image, audio, and video.*

### [Auto-Encoding Variational Bayes](papers/10_generative_and_multimodal/kingma-2013-vae--1312.6114.pdf)

`arXiv:1312.6114` | **Kingma & Welling** | 2013 | **Priority 3** | Intro | Foundational | tags: latent-variable, vae, generative

**Why it is here.** The variational autoencoder is the clean introduction to learned latent variables and the evidence lower bound, both of which recur in generative modeling and representation learning.

**What it advances or changes.** Made approximate posterior inference trainable end-to-end with the reparameterization trick, enabling scalable amortized variational inference.

### [Generative Adversarial Networks](papers/10_generative_and_multimodal/goodfellow-2014-gan--1406.2661.pdf)

`arXiv:1406.2661` | **Goodfellow et al.** | 2014 | **Priority 3** | Intro | Foundational | tags: gan, adversarial, generative

**Why it is here.** Adversarial training changed what generated images could look like and framed generation as a two-player game; it is the historical counterpoint to likelihood-based diffusion.

**What it advances or changes.** Trained a generator by pitting it against a learned discriminator, avoiding explicit likelihood evaluation and producing sharply realistic samples.

### [Denoising Diffusion Probabilistic Models](papers/10_generative_and_multimodal/ho-2020-ddpm--2006.11239.pdf)

`arXiv:2006.11239` | **Ho, Jain & Abbeel** | 2020 | **Priority 1** | Intro | Foundational | tags: diffusion, denoising, generative

**Why it is here.** The paper that made diffusion practical for image generation and set the objective and sampling recipe that most later diffusion models refine.

**What it advances or changes.** Learned to reverse a gradual noising process with a simple denoising score-matching objective, replacing adversarial training with stable likelihood-based generation.

### [Learning Transferable Visual Models From Natural Language Supervision](papers/10_generative_and_multimodal/radford-2021-clip--2103.00020.pdf)

`arXiv:2103.00020` | **Radford et al.** | 2021 | **Priority 1** | Core | Foundational | tags: contrastive, vision-language, zero-shot

**Why it is here.** CLIP's contrastive image-text embedding is the connective tissue of multimodal AI: zero-shot classifiers, vision encoders in VLMs, and reward models all build on it.

**What it advances or changes.** Aligned images and text in a shared contrastive embedding space using 400M noisy web pairs, enabling zero-shot visual recognition through natural-language prompts.

### [High-Resolution Image Synthesis with Latent Diffusion Models](papers/10_generative_and_multimodal/rombach-2021-ldm--2112.10752.pdf)

`arXiv:2112.10752` | **Rombach et al.** | 2021 | **Priority 1** | Core | Canonical | tags: latent-diffusion, autoencoder, generative

**Why it is here.** Latent diffusion is the architectural basis of Stable Diffusion and most open image generators: compress perceptually, then denoise in latent space.

**What it advances or changes.** Moved the diffusion process from pixel space into a learned low-dimensional latent space, greatly reducing compute while preserving image fidelity and enabling conditioning.

### [Scalable Diffusion Models with Transformers](papers/10_generative_and_multimodal/peebles-2022-dit--2212.09748.pdf)

`arXiv:2212.09748` | **Peebles & Xie** | 2022 | **Priority 1** | Core | Frontier | tags: diffusion-transformer, scaling, vision

**Why it is here.** Diffusion Transformers replaced U-Nets with a pure Transformer backbone, which is now the default for state-of-the-art image and video generation.

**What it advances or changes.** Showed that a standard Transformer operating on latent patches outperforms U-Net diffusion backbones and scales predictably with compute.

### [Scaling Rectified Flow Transformers for High-Resolution Image Synthesis](papers/10_generative_and_multimodal/esser-2024-sd3--2403.03206.pdf)

`arXiv:2403.03206` | **Esser et al.** | 2024 | **Priority 2** | Advanced | Frontier | tags: rectified-flow, diffusion-transformer, text-to-image

**Why it is here.** A large-scale study of rectified flow, noise schedules, and text encoders for image generation; useful as a practical bridge from DDPM theory to frontier image models.

**What it advances or changes.** Replaced epsilon-prediction with rectified-flow training and improved captioning and VAE compression, yielding large gains in image quality and text alignment.

### [Flamingo: a Visual Language Model for Few-Shot Learning](papers/10_generative_and_multimodal/alayrac-2022-flamingo--2204.14198.pdf)

`arXiv:2204.14198` | **Alayrac et al.** | 2022 | **Priority 2** | Core | Canonical | tags: vision-language, cross-attention, few-shot

**Why it is here.** Established the modern recipe for few-shot multimodal LLMs: freeze a strong vision encoder and LLM, and insert learned cross-attention adapters.

**What it advances or changes.** Added gated cross-attention layers between a frozen vision encoder and a frozen language model, enabling few-shot image/video understanding from interleaved data.

### [BLIP-2: Bootstrapping Language-Image Pre-training with Frozen Image Encoders and Large Language Models](papers/10_generative_and_multimodal/li-2023-blip2--2301.12597.pdf)

`arXiv:2301.12597` | **Li et al.** | 2023 | **Priority 2** | Core | Canonical | tags: vision-language, q-former, modular

**Why it is here.** The querying-transformer idea made multimodal alignment cheap and modular, and is still visible in many vision-language adapters.

**What it advances or changes.** Used a small set of learnable query tokens to bridge a frozen image encoder and a frozen LLM, greatly reducing trainable parameters while preserving visual knowledge.

### [Visual Instruction Tuning](papers/10_generative_and_multimodal/liu-2023-llava--2304.08485.pdf)

`arXiv:2304.08485` | **Liu et al.** | 2023 | **Priority 1** | Core | Canonical | tags: vision-language, instruction-tuning, projection

**Why it is here.** The simple recipe that unlocked open visual instruction tuning: project image features into the LLM token stream and fine-tune on multimodal instructions.

**What it advances or changes.** Connected a CLIP vision encoder to a LLaMA-style model with a lightweight projection and trained on GPT-4-generated multimodal instruction data.

### [Transfusion: Predict the Next Token and Diffuse Images with One Multi-Modal Model](papers/10_generative_and_multimodal/zhou-2024-transfusion--2408.11039.pdf)

`arXiv:2408.11039` | **Zhou et al.** | 2024 | **Priority 2** | Advanced | Frontier | tags: unified-model, diffusion, autoregressive

**Why it is here.** A serious answer to the autoregressive-versus-diffusion split: one Transformer trained with both next-token and diffusion objectives over shared tokens.

**What it advances or changes.** Combined autoregressive text prediction and diffusion image generation in a single Transformer, avoiding separate encoders/decoders while retaining strong image quality.

### [Robust Speech Recognition via Large-Scale Weak Supervision](papers/10_generative_and_multimodal/radford-2022-whisper--2212.04356.pdf)

`arXiv:2212.04356` | **Radford et al.** | 2022 | **Priority 3** | Core | Frontier | tags: speech, multilingual, weak-supervision

**Why it is here.** The open, robust speech-recognition baseline that made audio a normal modality for LLM-era systems; also a strong example of weak supervision at scale.

**What it advances or changes.** Trained a single sequence-to-sequence Transformer on 680k hours of weakly supervised multilingual audio, improving robustness and multilingual zero-shot transcription.

---
<a id="11-world-embodied-science"></a>

## 11 - World models, embodied agents, and AI for science

*Architectures that perceive, plan, act, and discover: robotics, world models, and scientific search.*

### [A Generalist Agent](papers/11_world_embodied_science/reed-2022-gato--2205.06175.pdf)

`arXiv:2205.06175` | **Reed et al.** | 2022 | **Priority 2** | Core | Frontier | tags: generalist, robotics, tokenization

**Why it is here.** Gato is the canonical 'one Transformer for many embodiments and tasks' experiment; it makes the case for a generalist token-in/token-out agent interface.

**What it advances or changes.** Serialized text, images, continuous robot actions, and game actions into one token stream and trained a single Transformer on hundreds of tasks with one set of weights.

### [RT-1: Robotics Transformer for Real-World Control at Scale](papers/11_world_embodied_science/brohan-2022-rt1--2212.06817.pdf)

`arXiv:2212.06817` | **Brohan et al.** | 2022 | **Priority 2** | Core | Frontier | tags: robotics, imitation-learning, transformer

**Why it is here.** RT-1 set the template for modern robot policies: a Transformer consuming camera images and language commands and emitting discretized actions at control frequency.

**What it advances or changes.** Trained a large robotics Transformer on 130k robot episodes across many tasks, demonstrating strong language-conditioned manipulation and data-scaling behavior.

### [RT-2: Vision-Language-Action Models Transfer Web Knowledge to Robotic Control](papers/11_world_embodied_science/brohan-2023-rt2--2307.15818.pdf)

`arXiv:2307.15818` | **Brohan et al.** | 2023 | **Priority 1** | Core | Frontier | tags: vla, robotics, web-knowledge

**Why it is here.** RT-2 made web-scale vision-language pretraining transfer to robot actions, producing the vision-language-action model category that dominates embodied AI now.

**What it advances or changes.** Represented robot actions as text tokens so a pretrained VLM can be fine-tuned to emit them, improving semantic generalization and emergent chain-of-thought control.

### [Open X-Embodiment: Robotic Learning Datasets and RT-X Models](papers/11_world_embodied_science/o2023-open-x--2310.08864.pdf)

`arXiv:2310.08864` | **Open X-Embodiment Collaboration** | 2023 | **Priority 2** | Core | Frontier | tags: dataset, cross-embodiment, robotics

**Why it is here.** Open X-Embodiment made cross-embodiment robot learning possible by standardizing many labs' data and showing a single policy can absorb it.

**What it advances or changes.** Aggregated 1M+ robot trajectories across 22 embodiments into one dataset and trained RT-X models, revealing positive transfer across robots and tasks.

### [Revisiting Feature Prediction for Learning Visual Representations from Video](papers/11_world_embodied_science/bardes-2024-vjepa--2404.08471.pdf)

`arXiv:2404.08471` | **Bardes et al.** | 2024 | **Priority 2** | Advanced | Frontier | tags: world-model, jepa, video

**Why it is here.** V-JEPA is the flagship non-generative world-model approach: predict masked representations of video rather than pixels, learning dynamics without reconstructing every detail.

**What it advances or changes.** Trained a joint-embedding predictive architecture to predict masked spatiotemporal video features in latent space, avoiding pixel-level generation and learning useful motion representations.

### [$π_0$: A Vision-Language-Action Flow Model for General Robot Control](papers/11_world_embodied_science/black-2024-pi0--2410.24164.pdf)

`arXiv:2410.24164` | **Black et al.** | 2024 | **Priority 2** | Advanced | Frontier | tags: vla, flow-matching, robotics

**Why it is here.** π0 is a strong open vision-language-action baseline that adds a flow-matching action head to a pretrained VLM; the reference point for current generalist robot policies.

**What it advances or changes.** Added a flow-matching action expert to a pretrained vision-language model, producing smooth continuous control across many robot embodiments and tasks.

### [Gemini Robotics: Bringing AI into the Physical World](papers/11_world_embodied_science/gemini-robotics-2025--2503.20020.pdf)

`arXiv:2503.20020` | **Gemini Robotics Team** | 2025 | **Priority 2** | Advanced | Frontier | tags: vla, robotics, model-report

**Why it is here.** A frontier-lab account of a VLA built for embodied reasoning, including the split between a high-level planner and a low-level action model.

**What it advances or changes.** Built Gemini Robotics for vision-language-action control and Gemini Robotics-ER for embodied reasoning, emphasizing generalization, dexterity, and safety.

### [Cosmos World Foundation Model Platform for Physical AI](papers/11_world_embodied_science/nvidia-2025-cosmos--2501.03575.pdf)

`arXiv:2501.03575` | **NVIDIA** | 2025 | **Priority 2** | Advanced | Frontier | tags: world-model, video, physical-ai

**Why it is here.** Cosmos treats world modeling as a platform: tokenizers, pretrained video diffusion models, and post-training recipes for physical AI.

**What it advances or changes.** Released a family of world foundation models trained on large video corpora for physical-AI simulation and policy evaluation, with open model checkpoints.

### [Highly accurate protein structure prediction with AlphaFold](papers/11_world_embodied_science/jumper-2021-alphafold.pdf)

`direct PDF` | **Jumper et al.** | 2021 | **Priority 1** | Advanced | Frontier | tags: ai-for-science, biology, structure-prediction

**Why it is here.** The landmark proof that a purpose-built deep architecture can solve a long-standing scientific prediction problem at experimental accuracy.

**What it advances or changes.** Combined an attention-based evoformer over evolutionary alignments with an equivariant structure module, predicting protein 3D structure from sequence with atomic accuracy.

### [Mathematical discoveries from program search with large language models](papers/11_world_embodied_science/romera-paredes-2024-funsearch.pdf)

`direct PDF` | **Romera-Paredes et al.** | 2024 | **Priority 2** | Advanced | Frontier | tags: ai-for-science, program-search, mathematics

**Why it is here.** Shows how an LLM can drive evolutionary program search and produce genuinely new mathematical constructions, not just solve textbook problems.

**What it advances or changes.** Paired a code-generating LLM with an evaluator and island-based evolutionary search, discovering new cap-set constructions and improved bin-packing heuristics.

### [Gold-medalist Performance in Solving Olympiad Geometry with AlphaGeometry2](papers/11_world_embodied_science/chervonyy-2025-alphageometry2--2502.03544.pdf)

`arXiv:2502.03544` | **Chervonyi et al.** | 2025 | **Priority 2** | Advanced | Frontier | tags: ai-for-science, geometry, neuro-symbolic

**Why it is here.** The strongest open account of a system reaching gold-medal level on Olympiad geometry, combining a language model, symbolic engine, and search.

**What it advances or changes.** Extended AlphaGeometry with a faster symbolic engine, expanded domain-specific language, and better search, solving 42 of 50 IMO 2004-2023 geometry problems.

### [Accelerating scientific discovery with Co-Scientist](papers/11_world_embodied_science/gottweis-2025-coscientist--2502.18864.pdf)

`arXiv:2502.18864` | **Gottweis et al.** | 2025 | **Priority 2** | Advanced | Frontier | tags: ai-for-science, multi-agent, hypothesis-generation

**Why it is here.** A concrete multi-agent design for scientific hypothesis generation and validation, with wet-lab and computational evaluations rather than only benchmark scores.

**What it advances or changes.** Built a generate-debate-evolve loop of specialized agents that proposes and ranks biomedical hypotheses, with wins in self-play and some validation in real experiments.

---
<a id="12-surveys-and-maps"></a>

## 12 - Surveys and maps

*Orientation papers to read before or alongside the primary work.*

### [A Survey of Large Language Models](papers/12_surveys_and_maps/zhao-2023-llm-survey--2303.18223.pdf)

`arXiv:2303.18223` | **Zhao et al.** | 2023 | **Priority 1** | Intro | Survey | tags: survey, llm

**Why it is here.** The most widely used single orientation paper for LLM research; read it early, then use its taxonomy to decide which primary papers to follow.

**What it advances or changes.** Organizes LLM work around pretraining, adaptation, utilization, and evaluation, with a broad bibliography that connects architecture to the surrounding ecosystem.

### [On the Opportunities and Risks of Foundation Models](papers/12_surveys_and_maps/bommasani-2021-foundation-models--2108.07258.pdf)

`arXiv:2108.07258` | **Bommasani et al.** | 2021 | **Priority 2** | Intro | Survey | tags: survey, foundation-models, ecosystem

**Why it is here.** The paper that named 'foundation models' and framed the paradigm shift toward pretrained, adaptable, multi-task systems and their societal consequences.

**What it advances or changes.** Mapped the technical and governance implications of models trained on broad data and adapted to many downstream tasks, moving the unit of analysis from single tasks to ecosystems.

### [A Survey on Large Language Model based Autonomous Agents](papers/12_surveys_and_maps/wang-2023-agent-survey--2308.11432.pdf)

`arXiv:2308.11432` | **Wang et al.** | 2023 | **Priority 2** | Intro | Survey | tags: survey, agents

**Why it is here.** A structured orientation to LLM-based agents: profile, memory, planning, action, and multi-agent organization.

**What it advances or changes.** Synthesized early agent work into a modular architecture view, making it easier to compare systems that otherwise use incompatible terminology.

### [Retrieval-Augmented Generation for Large Language Models: A Survey](papers/12_surveys_and_maps/gao-2023-rag-survey--2312.10997.pdf)

`arXiv:2312.10997` | **Gao et al.** | 2023 | **Priority 2** | Intro | Survey | tags: survey, rag, retrieval

**Why it is here.** A practical map of RAG variants, from naive retrieve-then-read to iterative, self-critical, and graph-based retrieval.

**What it advances or changes.** Classified retrieval-augmented generation by retrieval timing, query construction, and augmentation level, and summarized evaluation and open challenges.

### [Siren's Song in the AI Ocean: A Survey on Hallucination in Large Language Models](papers/12_surveys_and_maps/zhang-2023-hallucination-survey--2309.01219.pdf)

`arXiv:2309.01219` | **Zhang et al.** | 2023 | **Priority 2** | Intro | Survey | tags: survey, hallucination, reliability

**Why it is here.** The best starting point for hallucination as a systems problem: data, training, inference, and evaluation causes, not a single bug.

**What it advances or changes.** Taxonomized hallucination by source and task, surveyed detection and mitigation methods, and connected factual errors to data and optimization choices.

### [A Survey on Efficient Inference for Large Language Models](papers/12_surveys_and_maps/zhou-2024-efficient-inference--2404.14294.pdf)

`arXiv:2404.14294` | **Zhou et al.** | 2024 | **Priority 2** | Core | Survey | tags: survey, inference, efficiency

**Why it is here.** A systems-level map of inference costs: KV cache, batching, speculative decoding, quantization, sparsity, and serving architecture.

**What it advances or changes.** Organized the efficient-inference literature around data, model, and system-level techniques, giving a common vocabulary for architecture and deployment trade-offs.

### [A Survey on Mixture of Experts in Large Language Models](papers/12_surveys_and_maps/cai-2024-moe-survey--2407.06204.pdf)

`arXiv:2407.06204` | **Cai et al.** | 2024 | **Priority 2** | Core | Survey | tags: survey, moe, sparsity

**Why it is here.** A compact guide to mixture-of-experts design choices: routing, expert granularity, load balancing, and systems constraints.

**What it advances or changes.** Synthesized MoE architectures, training objectives, and deployment issues, and catalogued how different model families trade sparsity against communication cost.

### [Mechanistic Interpretability for AI Safety -- A Review](papers/12_surveys_and_maps/bereska-2024-mech-interp-safety--2404.14082.pdf)

`arXiv:2404.14082` | **Bereska & Gavves** | 2024 | **Priority 2** | Core | Survey | tags: survey, mech-interp, safety

**Why it is here.** Connects interpretability techniques to safety goals rather than treating mech interp as a purely descriptive pursuit; a useful bridge into the technical safety literature.

**What it advances or changes.** Reviewed circuits, features, and steering methods and argued for interpretability as a practical toolkit for monitoring, auditing, and controlling capable models.

---
<a id="13-frontier-2025-2026"></a>

## 13 - Frontier watchlist, 2025-2026

*Recent technical reports and papers that signal where architectures, training, and agent harnesses are moving now; treat claims as provisional.*

### [Qwen3 Technical Report](papers/13_frontier_2025_2026/qwen-2025-qwen3--2505.09388.pdf)

`arXiv:2505.09388` | **Yang et al.** | 2025 | **Priority 1** | Core | Frontier | tags: model-report, reasoning-mode, open-weights

**Why it is here.** A major open model family that integrates thinking and non-thinking modes in one set of weights, with an explicit thinking-budget mechanism.

**What it advances or changes.** Unified fast responses and long reasoning in a single model via mode-switching control, and released dense and MoE variants from 0.6B to 235B parameters.

### [Kimi K2: Open Agentic Intelligence](papers/13_frontier_2025_2026/kimi-2025-k2--2507.20534.pdf)

`arXiv:2507.20534` | **Kimi Team** | 2025 | **Priority 2** | Advanced | Frontier | tags: model-report, moe, agentic

**Why it is here.** A detailed open report on a 1T-parameter agentic MoE, including MuonClip stability, large-scale agentic data synthesis, and joint tool-use RL.

**What it advances or changes.** Trained a 32B-active MoE on 15.5T tokens with MuonClip, then applied a multi-stage agentic post-training pipeline with real and synthetic environments.

### [Gemini 2.5: Pushing the Frontier with Advanced Reasoning, Multimodality, Long Context, and Next Generation Agentic Capabilities](papers/13_frontier_2025_2026/google-2025-gemini25--2507.06261.pdf)

`arXiv:2507.06261` | **Comanici et al.** | 2025 | **Priority 2** | Core | Frontier | tags: model-report, multimodal, thinking

**Why it is here.** A frontier-lab report on the thinking-model recipe at scale, emphasizing the combination of long context, multimodality, reasoning, and agentic tool use.

**What it advances or changes.** Described the Gemini 2.X family, including thinking budgets, long-video understanding, and coding/agentic training, and reported state-of-the-art benchmark results at release.

### [Gated Attention for Large Language Models: Non-linearity, Sparsity, and Attention-Sink-Free](papers/13_frontier_2025_2026/qiu-2025-gated-attention--2505.06708.pdf)

`arXiv:2505.06708` | **Qiu et al.** | 2025 | **Priority 1** | Advanced | Frontier | tags: attention, gating, ablation, stability

**Why it is here.** A clean architecture-ablation paper: a single head-specific sigmoid gate after attention improves quality, stability, and scaling, and reduces attention sinks.

**What it advances or changes.** Systematically compared 30 gating variants and isolated a simple output gate applied after scaled dot-product attention as the consistently best modification.

### [Kimi Linear: An Expressive, Efficient Attention Architecture](papers/13_frontier_2025_2026/kimi-2025-linear--2510.26692.pdf)

`arXiv:2510.26692` | **Kimi Team** | 2025 | **Priority 1** | Advanced | Frontier | tags: linear-attention, hybrid, kernel

**Why it is here.** A strong 2025 claim that a carefully designed hybrid linear attention can match or beat full attention under fair short-, long-context, and RL-scaling comparisons.

**What it advances or changes.** Introduced Kimi Delta Attention with finer-grained gating and a hardware-efficient chunkwise kernel, then interleaved it with full-attention layers in a 48B-total/3B-active model.

### [OpenAI GPT-5 System Card](papers/13_frontier_2025_2026/openai-2026-gpt5--2601.03267.pdf)

`arXiv:2601.03267` | **Singh et al.** | 2025 | **Priority 2** | Core | Frontier | tags: system-card, routing, product-system

**Why it is here.** The system card for a production router-based system: one user-facing model selects between fast and deep reasoning models based on the query.

**What it advances or changes.** Combines a fast main model and a deeper reasoning model behind a continuously trained real-time router, with fallback mini models when usage limits are reached.

### [Conditional Memory via Scalable Lookup: A New Axis of Sparsity for Large Language Models](papers/13_frontier_2025_2026/cheng-2026-conditional-memory--2601.07372.pdf)

`arXiv:2601.07372` | **Cheng et al.** | 2026 | **Priority 1** | Advanced | Frontier | tags: conditional-memory, lookup, sparsity, scaling

**Why it is here.** A genuinely architectural 2026 proposal: add a sparse conditional-memory lookup table alongside MoE computation, treating memory as a second scaling axis.

**What it advances or changes.** Introduces Engram, an O(1) n-gram-style conditional memory module, and formulates a sparsity-allocation scaling law balancing neural computation against static lookup.

### [Self-Distilled Reasoner: On-Policy Self-Distillation for Large Language Models](papers/13_frontier_2025_2026/zhao-2026-self-distilled-reasoner--2601.18734.pdf)

`arXiv:2601.18734` | **Zhao et al.** | 2026 | **Priority 2** | Advanced | Frontier | tags: distillation, on-policy, reasoning

**Why it is here.** A 2026 training recipe that removes the separate larger teacher from on-policy distillation by letting one model act as teacher and student with different context.

**What it advances or changes.** Conditions the teacher policy on privileged ground-truth reasoning traces and distills it on-policy into the same model without that context, providing dense token-level supervision.

### [GDPO: Group reward-Decoupled Normalization Policy Optimization for Multi-reward RL Optimization](papers/13_frontier_2025_2026/liu-2026-gdpo--2601.05242.pdf)

`arXiv:2601.05242` | **Liu et al.** | 2026 | **Priority 2** | Advanced | Frontier | tags: rl, multi-reward, grpo

**Why it is here.** A precise fix for a subtle multi-reward RL failure: standard GRPO can collapse distinct reward combinations into identical advantages.

**What it advances or changes.** Decouples normalization per reward before aggregation in group-relative policy optimization, preserving advantage resolution and stabilizing multi-objective RL.

### [GLM-5: from Vibe Coding to Agentic Engineering](papers/13_frontier_2025_2026/glm-2026-glm5--2602.15763.pdf)

`arXiv:2602.15763` | **GLM-5-Team** | 2026 | **Priority 2** | Advanced | Frontier | tags: model-report, agentic, coding, asynchronous-rl

**Why it is here.** A 2026 foundation-model report aimed explicitly at long-horizon coding and agentic engineering, with sparse attention and asynchronous agent RL.

**What it advances or changes.** Combines DSA sparse attention, an asynchronous RL infrastructure decoupling generation from training, and agentic RL algorithms for long-horizon coding tasks.

### [Flow Map Language Models: One-step Language Modeling via Continuous Denoising](papers/13_frontier_2025_2026/lee-2026-flow-map-lm--2602.16813.pdf)

`arXiv:2602.16813` | **Lee et al.** | 2026 | **Priority 2** | Advanced | Frontier | tags: diffusion-lm, flow-matching, parallel-generation

**Why it is here.** A 2026 attempt to make few-step language generation viable by moving from discrete diffusion to continuous flows over one-hot embeddings.

**What it advances or changes.** Formulates language modeling as a continuous flow on the probability simplex and learns a unique flow map for one-step or few-step generation with cross-entropy objectives.

### [World Action Models are Zero-shot Policies](papers/13_frontier_2025_2026/ye-2026-world-action-models--2602.15922.pdf)

`arXiv:2602.15922` | **Ye et al.** | 2026 | **Priority 2** | Advanced | Frontier | tags: world-model, vla, video-diffusion, robotics

**Why it is here.** A 2026 challenge to the VLA consensus: predict future video world states and actions jointly, rather than mapping observations directly to actions.

**What it advances or changes.** Builds DreamZero on a pretrained video diffusion backbone as a world-action model, reporting better generalization to unseen physical motions and real-time 7Hz control.

### [SkillRL: Evolving Agents via Recursive Skill-Augmented Reinforcement Learning](papers/13_frontier_2025_2026/xia-2026-skillrl--2602.08234.pdf)

`arXiv:2602.08234` | **Xia et al.** | 2026 | **Priority 2** | Advanced | Frontier | tags: agent-memory, skills, rl

**Why it is here.** Treats agent experience as a learnable skill library that co-evolves with the policy during RL, instead of storing raw trajectories as undifferentiated memory.

**What it advances or changes.** Distills experience into a hierarchical SkillBank, retrieves general and task-specific skills adaptively, and recursively evolves the library alongside the agent policy.

### [Meta-Harness: End-to-End Optimization of Model Harnesses](papers/13_frontier_2025_2026/lee-2026-meta-harness--2603.28052.pdf)

`arXiv:2603.28052` | **Lee et al.** | 2026 | **Priority 2** | Advanced | Frontier | tags: harness, meta-optimization, agent

**Why it is here.** Makes the agent harness itself an optimization target: the code deciding what to store, retrieve, and show the model is searched over, not hand-designed.

**What it advances or changes.** Uses an agentic proposer with filesystem access to prior harness code, scores, and traces to search harness space, improving classification and retrieval-augmented math performance.

### [FlashAttention-4: Algorithm and Kernel Pipelining Co-Design for Asymmetric Hardware Scaling](papers/13_frontier_2025_2026/zadouri-2026-flashattention4--2603.05451.pdf)

`arXiv:2603.05451` | **Zadouri et al.** | 2026 | **Priority 3** | Advanced | Frontier | tags: kernel, blackwell, co-design

**Why it is here.** The 2026 attention-kernel paper shows that architecture and hardware co-design is now aimed at asymmetric Blackwell scaling, not only FLOP counts.

**What it advances or changes.** Redesigns pipelines and softmax evaluation for Blackwell's asymmetric tensor-core versus special-function scaling, using async MMA, larger tiles, and emulated exponentials.

### [Qwen3.5-Omni Technical Report](papers/13_frontier_2025_2026/qwen-2026-qwen35-omni--2604.15804.pdf)

`arXiv:2604.15804` | **Qwen Team** | 2026 | **Priority 2** | Advanced | Frontier | tags: model-report, omni-modal, hybrid-attention, moe

**Why it is here.** A 2026 omni-modal report that uses a hybrid-attention MoE for both a Thinker and a Talker, showing how long-context efficiency and real-time interaction are being merged.

**What it advances or changes.** Scales an omni-modal family to hundreds of billions of parameters and 256k context, with hybrid attention MoE in both reasoning and speech-generation components.

### [DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence](papers/13_frontier_2025_2026/deepseek-2026-v4--2606.19348.pdf)

`arXiv:2606.19348` | **DeepSeek-AI** | 2026 | **Priority 1** | Advanced | Frontier | tags: model-report, long-context, sparse-attention, moe

**Why it is here.** A 2026 frontier open report built around million-token context: compressed sparse attention, hyper-connections, and the Muon optimizer in one stack.

**What it advances or changes.** Combines Compressed Sparse Attention and Heavily Compressed Attention with Manifold-Constrained Hyper-Connections and Muon, training 1.6T/49B-active and 284B/13B-active MoE models on 32T+ tokens.

### [Gemma 4 Technical Report](papers/13_frontier_2025_2026/gemma-2026-gemma4--2607.02770.pdf)

`arXiv:2607.02770` | **Gemma Team** | 2026 | **Priority 2** | Core | Frontier | tags: model-report, open-weights, multimodal, encoder-free

**Why it is here.** An open-weight 2026 family that tests encoder-free multimodal ingestion and thinking mode at sizes from 2.3B to 31B, with a unified 12B model.

**What it advances or changes.** Combines dense and MoE variants, improved vision/audio encoders, a thinking mode, and a unified encoder-free architecture that ingests raw patches and audio directly.

### [Kimi K3: Open Frontier Intelligence](papers/13_frontier_2025_2026/kimi-2026-k3--2607.24653.pdf)

`arXiv:2607.24653` | **Kimi Team** | 2026 | **Priority 1** | Advanced | Frontier | tags: model-report, moe, linear-attention, long-context

**Why it is here.** A 2026 open frontier report at 2.8T parameters that stacks several architectural ideas: Kimi Delta Attention, Attention Residuals, Stable LatentMoE, and million-token context.

**What it advances or changes.** Reports roughly 2.5x better scaling efficiency than K2 through KDA, attention-based residual information flow, 16-of-896 expert routing, and multi-effort agentic RL.

### [On the Design of Qwen3.8-Next Architecture: Evaluation, Efficiency, and Training Stability](papers/13_frontier_2025_2026/qwen-2026-qwen38-next--2608.30320.pdf)

`arXiv:2608.30320` | **Qiu et al.** | 2026 | **Priority 1** | Advanced | Frontier | tags: model-report, hybrid, gated-deltanet, sparse-attention

**Why it is here.** An architecture-ablation report for a sparse 125B/6B-active model: 3:1 Gated DeltaNet/full-attention hybrid, off-accelerator n-gram tables, and a widened gated residual stream.

**What it advances or changes.** Matches a much larger predecessor at a third of activated parameters and roughly a ninth of training FLOPs by combining Gated DeltaNet, Qwen Sparse Attention, and multi-branch gated residuals.

### [DeepSeek-V4.1-Flash: Pushing the Limits of KV Cache Compression](papers/13_frontier_2025_2026/deepseek-2026-v41-flash--2609.19969.pdf)

`arXiv:2609.19969` | **DeepSeek-AI** | 2026 | **Priority 2** | Advanced | Frontier | tags: model-report, kv-cache, long-context, agents

**Why it is here.** A 2026 paper aimed squarely at the KV-cache bottleneck of long-horizon agents, with a causal encoder-decoder that activates fewer parameters during prefill than decode.

**What it advances or changes.** Pushes KV-cache compression with a multimodal 552B MoE and a Causal Encoder-Decoder architecture that activates 8B parameters during prefill and 16B during decode.

---
## Maintenance and provenance

- `catalog/catalog.json` contains full metadata, local paths, byte sizes, SHA-256 hashes, and availability flags.
- `catalog/catalog.csv` is the same catalog in spreadsheet form; it opens directly in Excel, Google Sheets, or Zotero import tools.
- `catalog/arxiv_metadata.json` is the cached arXiv API metadata used to build the index.
- `scripts/build_corpus.py` re-fetches missing metadata, downloads missing PDFs, verifies `%PDF-` headers, and regenerates this index.
- To add a paper: add an `A(...)` entry to `scripts/catalog_part1.py` or `scripts/catalog_part2.py`, then run `python scripts/build_corpus.py`.

If a link does not open on GitHub, make sure you are viewing the repository with the `papers/` directory included; the links are plain relative paths, not machine-specific absolute paths.
