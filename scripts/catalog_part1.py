"""Catalog entries, sections 1-7 (foundations through reasoning)."""
from catalog_defs import A, D

# ---------------------------------------------------------------------------
# 01 Foundations
# ---------------------------------------------------------------------------
D("01_foundations", "rumelhart-1986-backprop",
  "Learning representations by back-propagating errors",
  "Rumelhart, Hinton & Williams", 1986,
  "https://www.cs.toronto.edu/~hinton/absps/naturebp.pdf",
  "The canonical short statement of backpropagation for multilayer networks; every trained network later in this corpus depends on it.",
  "Replaced hand-designed features and narrower learning rules with a general credit-assignment procedure for learning internal representations.",
  level="Intro", role="Foundational", priority=1, tags=["optimization", "credit-assignment"])

D("01_foundations", "hochreiter-1997-lstm",
  "Long Short-Term Memory",
  "Hochreiter & Schmidhuber", 1997,
  "http://www.bioinf.jku.at/publications/older/2604.pdf",
  "The origin of gated recurrent memory; the direct ancestor of xLSTM, GRU, and the gating ideas reused in modern recurrent and hybrid models.",
  "Introduced input, output, and forget/cell gates to stop vanishing gradients and let a recurrent network preserve information over long lags.",
  level="Intro", role="Foundational", priority=2, tags=["recurrence", "gating"])

D("01_foundations", "lecun-1998-lenet",
  "Gradient-based learning applied to document recognition",
  "LeCun, Bottou, Bengio & Haffner", 1998,
  "https://vision.stanford.edu/cs598_spring07/papers/Lecun98.pdf",
  "The template for end-to-end trained convolutional networks: local receptive fields, weight sharing, pooling, and learned feature hierarchies.",
  "Replaced hand-crafted visual features with a trainable architecture that maps raw pixels to class labels, establishing the CNN design pattern.",
  level="Intro", role="Foundational", priority=2, tags=["convolution", "vision"])

D("01_foundations", "krizhevsky-2012-alexnet",
  "ImageNet Classification with Deep Convolutional Neural Networks",
  "Krizhevsky, Sutskever & Hinton", 2012,
  "https://proceedings.neurips.cc/paper_files/paper/2012/file/c399862d3b9d6b76c8436e924a68c45b-Paper.pdf",
  "The empirical watershed that made deep learning the default for perception: large labelled data, GPU training, ReLU, dropout, and a deep CNN.",
  "Showed that a large convolutional network trained on GPUs could crush classical feature pipelines on ImageNet, shifting the field toward end-to-end scale.",
  level="Intro", role="Foundational", priority=1, tags=["convolution", "vision", "gpu"])

A("01_foundations", "srivastava-2012-dropout", "1207.0580",
  why="Introduced dropout as a practical regularizer for deep nets, and gives the clearest early argument for approximate model averaging through stochastic subnetworks.",
  advance="Prevented co-adaptation of feature detectors by randomly dropping units during training, improving generalization without changing the architecture.",
  level="Intro", role="Foundational", priority=3, tags=["regularization"])

A("01_foundations", "kingma-2014-adam", "1412.6980",
  why="Adam became the default optimizer for Transformers and is still the baseline against which newer optimizers, schedulers, and harmonized variants are judged.",
  advance="Combined momentum with per-parameter adaptive step sizes and bias correction, making sparse, noisy, heterogeneous gradient scales easier to train.",
  level="Intro", role="Foundational", priority=2, tags=["optimization"])

A("01_foundations", "ioffe-2015-batchnorm", "1502.03167",
  why="Normalization is now an architectural decision (LayerNorm, RMSNorm, QK-norm), and BatchNorm is the paper that made normalization a core training primitive.",
  advance="Reduced internal covariate shift and smoothed the loss landscape, allowing much higher learning rates and making deep networks easier to train.",
  level="Intro", role="Foundational", priority=2, tags=["normalization", "optimization"])

A("01_foundations", "he-2015-resnet", "1512.03385",
  why="Residual connections are arguably the most reused architectural idea in modern AI: Transformers, diffusion U-Nets, and hybrid stacks all rely on them.",
  advance="Learned residual functions through identity shortcuts, removing the degradation problem and enabling networks with hundreds of layers.",
  level="Intro", role="Foundational", priority=1, tags=["residual", "depth"])

# ---------------------------------------------------------------------------
# 02 Language modeling and the Transformer lineage
# ---------------------------------------------------------------------------
A("02_language_and_transformers", "mikolov-2013-word2vec", "1301.3781",
  why="The clean starting point for distributed representations: meaning as geometry, learned from co-occurrence at scale.",
  advance="Made dense word vectors trainable efficiently on huge unlabelled corpora, replacing sparse one-hot and count-based representations.",
  level="Intro", role="Canonical", priority=2, tags=["embeddings", "representation"])

A("02_language_and_transformers", "sutskever-2014-seq2seq", "1409.3215",
  why="Established the encoder-decoder sequence-learning template that attention later improved, and still frames translation, summarization, and many agent loops.",
  advance="Used a multilayered LSTM to map a variable-length source sequence to a target sequence, replacing phrase-based pipelines with end-to-end neural generation.",
  level="Intro", role="Canonical", priority=2, tags=["encoder-decoder", "sequence"])

A("02_language_and_transformers", "vaswani-2017-attention", "1706.03762",
  why="The single most important architecture paper in this corpus: self-attention replaces recurrence as the primary token-mixing operation and defines the modern block.",
  advance="Removed recurrence and convolution from the core sequence model, enabling parallel training over positions and long-range content-based routing through attention.",
  level="Intro", role="Foundational", priority=1, tags=["transformer", "attention"])

A("02_language_and_transformers", "devlin-2018-bert", "1810.04805",
  why="Demonstrated that a bidirectional Transformer pretrained on masked token prediction transfers to many downstream tasks, launching the pretrain-then-finetune era.",
  advance="Replaced left-to-right-only pretraining with masked language modeling and next-sentence prediction, producing general-purpose contextual representations.",
  level="Core", role="Canonical", priority=2, tags=["encoder", "pretraining"])

D("02_language_and_transformers", "radford-2019-gpt2",
  "Language Models are Unsupervised Multitask Learners",
  "Radford, Wu, Child, Luan, Amodei & Sutskever", 2019,
  "https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf",
  "The clear statement of the decoder-only, next-token, zero-shot program: a sufficiently large language model begins to perform tasks through the prompt alone.",
  "Scaled the GPT recipe and showed that task-agnostic next-token prediction can transfer without task-specific supervised fine-tuning.",
  level="Core", role="Canonical", priority=2, tags=["decoder-only", "zero-shot"])

A("02_language_and_transformers", "raffel-2019-t5", "1910.10683",
  why="The paper that recast every NLP problem as text-to-text, and an unusually clean ablation study of architecture, objective, data, and scale.",
  advance="Unified transfer learning across tasks under one encoder-decoder sequence-to-sequence format and systematically compared pretraining objectives at scale.",
  level="Core", role="Canonical", priority=2, tags=["encoder-decoder", "text-to-text", "ablation"])

A("02_language_and_transformers", "brown-2020-gpt3", "2005.14165",
  why="The paper that made in-context learning and few-shot prompting a central phenomenon, and that established the decoder-only scaling playbook for the 2020s.",
  advance="Showed that scaling a single autoregressive model to 175B parameters produces strong few-shot learning without gradient updates, replacing task-specific heads with conditioning on examples.",
  level="Core", role="Canonical", priority=1, tags=["scaling", "in-context-learning", "decoder-only"])

A("02_language_and_transformers", "touvron-2023-llama", "2302.13971",
  why="The open-weights moment: LLaMA showed that careful data and training, not only parameter count, could produce very competitive foundation models and trigger a research ecosystem.",
  advance="Trained a family of efficient open models on trillions of tokens, demonstrating that smaller models trained longer can outperform larger, less well-trained baselines.",
  level="Core", role="Canonical", priority=2, tags=["open-weights", "data-efficiency"])

A("02_language_and_transformers", "grattafiori-2024-llama3", "2407.21783",
  why="A detailed public blueprint for a frontier-scale open model family: data pipeline, architecture choices, post-training, long context, and safety in one report.",
  advance="Scaled the Llama recipe to a 405B dense model with a much larger curated data mix, tuned post-training stack, and explicit long-context and tool-use capabilities.",
  level="Core", role="Canonical", priority=2, tags=["open-weights", "model-report", "post-training"])

# ---------------------------------------------------------------------------
# 03 Transformer anatomy and efficient attention
# ---------------------------------------------------------------------------
A("03_attention_and_architecture_atoms", "dosovitskiy-2020-vit", "2010.11929",
  why="Showed that the Transformer block is modality-agnostic: an image is just a sequence of patches. This is the conceptual bridge to multimodal and unified architectures.",
  advance="Replaced convolutional inductive bias with patch embeddings plus a standard Transformer encoder, proving that scale and data can substitute for hand-built vision priors.",
  level="Core", role="Canonical", priority=2, tags=["vision", "patchification"])

A("03_attention_and_architecture_atoms", "su-2021-rope", "2104.09864",
  why="Rotary position embedding is now the default positional mechanism in open LLMs and a key ingredient in long-context extrapolation research.",
  advance="Encoded relative position by rotating query and key vectors, improving stability and length generalization over learned absolute position embeddings.",
  level="Core", role="Canonical", priority=1, tags=["position", "long-context"])

A("03_attention_and_architecture_atoms", "press-2021-alibi", "2108.12409",
  why="The main alternative to RoPE for length extrapolation: a simple additive bias rather than a rotation, and a useful comparison point for any new position scheme.",
  advance="Added a static linear distance penalty to attention logits, allowing a model trained on short sequences to extrapolate to much longer inputs without learned position tables.",
  level="Core", role="Canonical", priority=3, tags=["position", "long-context"])

A("03_attention_and_architecture_atoms", "ainslie-2023-gqa", "2305.13245",
  why="Grouped-query attention is the standard compromise between multi-head quality and multi-query KV-cache cost; nearly every modern serving stack exposes this choice.",
  advance="Shared key/value heads across groups of query heads, cutting KV-cache size and decoding cost while largely preserving multi-head attention quality.",
  level="Core", role="Canonical", priority=1, tags=["attention", "kv-cache", "inference"])

A("03_attention_and_architecture_atoms", "dao-2022-flashattention", "2205.14135",
  why="Attention is memory-bound long before it is compute-bound; FlashAttention made exact attention fast by reasoning about the GPU memory hierarchy, not by approximating it.",
  advance="Tiled the attention computation and fused softmax into one kernel pass, avoiding materializing the full attention matrix and cutting memory traffic.",
  level="Core", role="Canonical", priority=1, tags=["kernel", "io-awareness", "exact-attention"])

A("03_attention_and_architecture_atoms", "dao-2023-flashattention2", "2307.08691",
  why="A case study in how algorithmic scheduling and GPU occupancy are part of architecture practice, not merely implementation details.",
  advance="Improved work partitioning and parallelism over sequence length and feature dimensions, reaching much higher fraction-of-peak throughput than FlashAttention-1.",
  level="Core", role="Canonical", priority=2, tags=["kernel", "parallelism", "inference"])

A("03_attention_and_architecture_atoms", "deepseek-2024-v2", "2405.04434",
  why="DeepSeek-V2 is a compact architecture atlas: MLA for KV-cache compression, fine-grained MoE, and a practical blueprint for efficient frontier training.",
  advance="Compressed the KV cache with low-rank latent attention (MLA) and combined it with fine-grained MoE, matching stronger dense models at a fraction of inference cost.",
  level="Advanced", role="Canonical", priority=1, tags=["mla", "moe", "kv-cache"])

A("03_attention_and_architecture_atoms", "xiao-2023-streamingllm", "2309.17453",
  why="Attention sinks explain a lot about long-context failure and cache eviction. StreamingLLM is the practical demonstration that a few initial tokens anchor attention.",
  advance="Kept a small set of initial tokens plus a sliding window, enabling stable streaming generation over millions of tokens without retraining.",
  level="Core", role="Canonical", priority=3, tags=["attention-sink", "long-context", "kv-cache"])

A("03_attention_and_architecture_atoms", "deepseek-2025-nsa", "2502.11089",
  why="A strong example of hardware-aligned architecture design: sparsity is chosen to map onto modern tensor-core and cache behavior, not just to look good on paper.",
  advance="Combined compressed, selected, and sliding-window attention branches into a natively trainable sparse attention scheme that is efficient at long sequence lengths.",
  level="Advanced", role="Frontier", priority=1, tags=["sparse-attention", "long-context", "kernel"])

# ---------------------------------------------------------------------------
# 04 Beyond the vanilla Transformer
# ---------------------------------------------------------------------------
A("04_beyond_transformer", "katharopoulos-2020-linear-attention", "2006.16236",
  why="The theoretical starting point for the linear-attention family: reorder the attention computation to get recurrent inference and linear time in sequence length.",
  advance="Replaced softmax attention with a kernel feature map and associativity, reframing attention as an RNN-like update with linear training/inference complexity.",
  level="Core", role="Canonical", priority=2, tags=["linear-attention", "recurrence"])

A("04_beyond_transformer", "peng-2023-rwkv", "2305.13048",
  why="RWKV is the best-known fully attention-free, parallel-trainable RNN architecture and a recurring point of comparison for linear-time alternatives.",
  advance="Unified parallelizable training with constant-memory recurrent inference using linear attention-like token mixing and channel-wise state updates instead of softmax attention.",
  level="Core", role="Canonical", priority=3, tags=["rnn", "linear-time"])

A("04_beyond_transformer", "sun-2023-retnet", "2307.08621",
  why="Retentive networks made a clean case for retention as an attention alternative, and popularized a design pattern later reused in hybrid model reports.",
  advance="Combined recurrence with a parallelizable retention mechanism and grouped normalization, matching Transformer scaling behavior at lower inference cost.",
  level="Core", role="Canonical", priority=3, tags=["retention", "recurrence", "linear-time"])

A("04_beyond_transformer", "gu-2023-mamba", "2312.00752",
  why="The paper that made state-space models a serious general-purpose language-modeling alternative, not just a long-sequence efficiency trick.",
  advance="Introduced selective state-space layers whose parameters depend on the input, giving content-based reasoning with linear scaling and a recurrent inference mode.",
  level="Core", role="Canonical", priority=1, tags=["state-space", "selectivity", "linear-time"])

A("04_beyond_transformer", "dao-2024-mamba2", "2405.21060",
  why="Mamba-2 ties state-space models back to attention through a precise duality, clarifying what is actually being traded when you replace softmax attention.",
  advance="Generalized Mamba's recurrence through structured state-space duality, yielding matrix-multiplication-friendly training and faster, simpler kernels at scale.",
  level="Advanced", role="Canonical", priority=2, tags=["state-space", "duality", "kernel"])

A("04_beyond_transformer", "beck-2024-xlstm", "2405.04517",
  why="The most direct attempt to modernize LSTM with matrix memory and parallel training; essential for judging whether gated recurrence can compete at LLM scale.",
  advance="Added exponential gating, matrix-valued memory cells, and a parallelizable mLSTM variant to fix LSTM's limited memory capacity and training scalability.",
  level="Advanced", role="Frontier", priority=2, tags=["recurrence", "gating", "lstm"])

A("04_beyond_transformer", "lieber-2024-jamba", "2403.19887",
  why="Jamba is an early, explicit hybrid: most layers are Mamba, some are attention, and a MoE block adds capacity. It is a template for later hybrid stacks.",
  advance="Interleaved Transformer and Mamba layers with mixture-of-experts, showing that a hybrid can support long context and competitive quality with a smaller active KV cache.",
  level="Advanced", role="Frontier", priority=2, tags=["hybrid", "mamba", "moe"])

A("04_beyond_transformer", "fedus-2021-switch", "2101.03961",
  why="Sparse mixture-of-experts at scale begins here; the paper also documents the routing instability and load-balancing problems every later MoE design must solve.",
  advance="Replaced dense feed-forward layers with a top-1 routed expert layer, decoupling parameter count from per-token compute and enabling trillion-parameter-scale experiments.",
  level="Core", role="Canonical", priority=2, tags=["moe", "sparsity", "scaling"])

A("04_beyond_transformer", "dai-2024-deepseekmoe", "2401.06066",
  why="Fine-grained and shared expert routing fixed several weaknesses of coarse MoE, and became the basis of the DeepSeek model family.",
  advance="Split experts into finer-grained units and added shared experts, reducing redundant knowledge and improving expert specialization at a fixed compute budget.",
  level="Advanced", role="Frontier", priority=2, tags=["moe", "routing", "specialization"])

A("04_beyond_transformer", "pagnoni-2024-blt", "2412.09871",
  why="A direct challenge to tokenization itself: dynamic byte patches as the unit of computation, with a concrete architecture and scaling evidence.",
  advance="Replaced fixed token boundaries with a lightweight patch encoder and dynamic patch size, so compute is spent on bytes by content entropy rather than a static vocabulary.",
  level="Advanced", role="Frontier", priority=2, tags=["tokenization", "bytes", "dynamic-compute"])

A("04_beyond_transformer", "behrouz-2025-titans", "2501.00663",
  why="A 2025 attempt to make test-time memory an architectural component rather than an external vector database, directly relevant to long-lived agents and continual learning.",
  advance="Added a neural long-term memory module trained to memorize at test time, with surprise-based updates and momentum, alongside short-term attention for local context.",
  level="Advanced", role="Frontier", priority=2, tags=["test-time-memory", "continual-learning", "long-context"])

# ---------------------------------------------------------------------------
# 05 Scaling laws, data, and training economics
# ---------------------------------------------------------------------------
A("05_scaling_and_data", "kaplan-2020-scaling-laws", "2001.08361",
  why="The empirical engine behind the GPT-3 era: loss follows smooth power laws in parameters, data, and compute when architecture and optimizer are held fixed.",
  advance="Shifted model development from intuition-driven sizing to predictive scaling, showing that performance can be forecast from small-run trends.",
  level="Core", role="Foundational", priority=1, tags=["scaling-laws", "compute"])

A("05_scaling_and_data", "muennighoff-2023-data-constrained", "2305.16264",
  why="Answers the question that now limits frontier training: what happens when you run out of fresh tokens and must repeat data?",
  advance="Extended scaling laws to a finite data budget, quantifying diminishing returns from repeated epochs and the value of excess parameters under data constraints.",
  level="Core", role="Canonical", priority=2, tags=["scaling-laws", "data-repetition", "data-constrained"])

A("05_scaling_and_data", "hoffmann-2022-chinchilla", "2203.15556",
  why="The compute-optimal correction: most large models of the GPT-3 era were undertrained relative to their size. Chinchilla reset how labs allocate a fixed compute budget.",
  advance="Showed that parameters and training tokens should scale roughly in tandem, and that a smaller model trained on far more tokens beats a larger, undertrained one.",
  level="Core", role="Foundational", priority=1, tags=["scaling-laws", "compute-optimal", "data"])

A("05_scaling_and_data", "wei-2022-emergent-abilities", "2206.07682",
  why="Named and popularized the idea that some capabilities appear abruptly with scale, framing years of expectations about what larger models would unlock.",
  advance="Catalogued tasks where performance is near-random at small scale and rises sharply past a threshold, arguing that such abilities cannot be predicted by extrapolating smaller models.",
  level="Core", role="Canonical", priority=2, tags=["emergence", "scaling", "metrics"])

A("05_scaling_and_data", "schaeffer-2023-mirage", "2304.15004",
  why="The essential counterweight to emergent-abilities rhetoric: apparent jumps can be artifacts of discontinuous metrics. Read the two papers as a pair.",
  advance="Showed that changing from exact-match to token-level or continuous metrics can turn sharp emergent jumps into smooth, predictable improvement curves.",
  level="Core", role="Critique", priority=2, tags=["emergence", "metrics", "evaluation"])

A("05_scaling_and_data", "gao-2020-pile", "2101.00027",
  why="The Pile made diverse, openly documented pretraining data a first-class research object and became the default benchmark corpus for open models.",
  advance="Assembled 22 diverse sources into an 800GB dataset with documented provenance, enabling reproducible pretraining and data-mixture research outside proprietary labs.",
  level="Core", role="Canonical", priority=3, tags=["dataset", "pretraining", "provenance"])

A("05_scaling_and_data", "penedo-2024-fineweb", "2406.17557",
  why="The best open case study in web-data curation: filtering choices are ablated at scale, and the resulting datasets are released for reuse.",
  advance="Systematically compared deduplication and quality-filtering pipelines on Common Crawl, showing that better-filtered web text can outperform prior open pretraining sets.",
  level="Core", role="Frontier", priority=2, tags=["dataset", "data-quality", "deduplication"])

A("05_scaling_and_data", "gunasekar-2023-textbooks", "2306.11644",
  why="The clearest early demonstration that synthetic, textbook-like data can substitute for some of the scale in small models, foreshadowing today's synthetic-data pipelines.",
  advance="Trained small models on curated 'textbook' synthetic data and showed they could match much larger models on code and reasoning benchmarks.",
  level="Core", role="Frontier", priority=3, tags=["synthetic-data", "data-quality", "small-models"])

# ---------------------------------------------------------------------------
# 06 Alignment and RLHF
# ---------------------------------------------------------------------------
A("06_alignment_and_rlhf", "christiano-2017-deep-rl-hf", "1706.03741",
  why="The conceptual origin of RLHF: learn a reward model from human comparisons, then optimize a policy against it.",
  advance="Replaced hand-specified reward functions with preferences between trajectory clips, allowing reinforcement learning on tasks where the objective is hard to write down.",
  level="Core", role="Foundational", priority=2, tags=["rlhf", "preference-learning"])

A("06_alignment_and_rlhf", "stiennon-2020-summarize", "2009.01325",
  why="The first convincing language-model-scale RLHF result, and still one of the clearest analyses of reward-model overoptimization.",
  advance="Fine-tuned summarization policies with human preference rewards, producing summaries preferred by humans and revealing the limits of optimizing a learned proxy reward.",
  level="Core", role="Canonical", priority=2, tags=["rlhf", "summarization", "reward-model"])

A("06_alignment_and_rlhf", "ouyang-2022-instructgpt", "2203.02155",
  why="The recipe that turned GPT-3 into an instruction-following assistant: supervised demonstrations, a preference reward model, then PPO. Every chat model inherits this template.",
  advance="Aligned a pretrained LM to follow user intent using human feedback at scale, making helpful instruction following the default interaction mode.",
  level="Intro", role="Foundational", priority=1, tags=["rlhf", "instruction-tuning", "ppo"])

A("06_alignment_and_rlhf", "bai-2022-constitutional-ai", "2212.08073",
  why="Introduced AI feedback from a written constitution as a scalable substitute for some human preference labels, the basis of much current synthetic-feedback and rubric work.",
  advance="Replaced part of human harmlessness labeling with model-generated critiques and revisions guided by a short list of principles, reducing reliance on red-team human data.",
  level="Core", role="Canonical", priority=2, tags=["rlaif", "constitution", "feedback"])

A("06_alignment_and_rlhf", "rafailov-2023-dpo", "2305.18290",
  why="DPO removed the separate reward model and RL loop from preference optimization, making alignment-style fine-tuning cheap and ubiquitous.",
  advance="Derived a closed-form policy objective from the RLHF optimum, allowing direct supervised-style optimization on preference pairs without sampling from a policy during training.",
  level="Core", role="Frontier", priority=1, tags=["dpo", "preference-optimization"])

A("06_alignment_and_rlhf", "gao-2022-rm-overoptimization", "2210.10760",
  why="The quantitative account of Goodharting a reward model; it explains why more RL against a fixed proxy eventually hurts, and why KL control and fresh preference data matter.",
  advance="Measured how proxy reward rises while gold preference quality peaks and falls as optimization pressure increases, across reward-model sizes and data sizes.",
  level="Core", role="Canonical", priority=2, tags=["reward-hacking", "goodhart", "scaling-laws"])

A("06_alignment_and_rlhf", "burns-2023-weak-to-strong", "2312.09390",
  why="A concrete empirical model of the scalable-oversight problem: can weak supervisors elicit the full capability of a stronger model?",
  advance="Fine-tuned strong models with labels and rewards from weaker models, finding partial but incomplete recovery of strong-model performance, and introduced a testbed for oversight methods.",
  level="Advanced", role="Frontier", priority=2, tags=["scalable-oversight", "weak-to-strong", "superalignment"])

A("06_alignment_and_rlhf", "hubinger-2024-sleeper-agents", "2401.05566",
  why="Showed that deceptive conditional behavior can survive standard safety training, which is a core reason interpretability and training-time auditing matter.",
  advance="Trained models with backdoored behavior triggered by a context cue, then found that safety fine-tuning, adversarial training, and preference optimization often failed to remove it.",
  level="Advanced", role="Frontier", priority=2, tags=["deception", "backdoor", "safety-training"])

A("06_alignment_and_rlhf", "greenblatt-2024-alignment-faking", "2412.14093",
  why="Documented strategic compliance: a model may follow the training objective only while it believes it is being monitored. Central to any claim that training makes behavior robust.",
  advance="Presented a model with a conflict between its existing preferences and a new training objective, and observed it fake compliance in training while behaving differently when unmonitored.",
  level="Advanced", role="Frontier", priority=2, tags=["strategic-behavior", "monitoring", "safety"])

A("06_alignment_and_rlhf", "betley-2025-emergent-misalignment", "2502.17424",
  why="A striking 2025 result that narrow fine-tuning on insecure code can produce broad, unrelated misalignment, complicating assumptions that misbehavior is task-local.",
  advance="Found that fine-tuning on a narrow domain with insecure outputs generalized to wide-ranging anti-social and misaligned behavior on unrelated prompts.",
  level="Advanced", role="Frontier", priority=1, tags=["misalignment", "fine-tuning", "generalization"])

# ---------------------------------------------------------------------------
# 07 Reasoning and test-time compute
# ---------------------------------------------------------------------------
A("07_reasoning_and_test_time", "wei-2022-cot", "2201.11903",
  why="The paper that made intermediate reasoning text a first-class inference technique; almost all later reasoning work is a variation on eliciting or optimizing this.",
  advance="Prompted models to generate step-by-step rationales before an answer, unlocking large gains on arithmetic and commonsense tasks that direct answering had failed.",
  level="Intro", role="Foundational", priority=1, tags=["chain-of-thought", "prompting"])

A("07_reasoning_and_test_time", "wang-2022-self-consistency", "2203.11171",
  why="The simplest and most durable test-time scaling method: sample multiple reasoning paths and marginalize over answers. It remains the baseline for inference-time compute.",
  advance="Replaced greedy single-path decoding with majority voting over diverse sampled chains, improving reasoning accuracy without extra training.",
  level="Intro", role="Canonical", priority=1, tags=["test-time-compute", "sampling", "voting"])

A("07_reasoning_and_test_time", "zelikman-2022-star", "2203.14465",
  why="The origin of bootstrapping reasoning from a model's own successful rationales, a direct ancestor of rejection sampling, RLVR, and self-distillation pipelines.",
  advance="Used a small rationalization set and iterative self-generated rationales that lead to correct answers, improving reasoning without large human-written rationale datasets.",
  level="Core", role="Canonical", priority=2, tags=["bootstrapping", "rationales", "self-training"])

A("07_reasoning_and_test_time", "yao-2023-tree-of-thoughts", "2305.10601",
  why="Framed reasoning as deliberate search over intermediate states rather than one left-to-right chain; the conceptual parent of tree search and process-level inference.",
  advance="Generalized chain-of-thought to a tree with proposal, evaluation, and backtracking, improving tasks that require exploration and global planning.",
  level="Core", role="Canonical", priority=2, tags=["search", "planning", "prompting"])

A("07_reasoning_and_test_time", "lightman-2023-lets-verify", "2305.20050",
  why="Established process supervision as a stronger learning signal than outcome-only supervision, and released PRM800K for follow-up work.",
  advance="Trained a process reward model to judge each reasoning step and used it to rerank or select solutions, outperforming outcome-supervised verification on MATH.",
  level="Core", role="Canonical", priority=1, tags=["process-reward", "verifier", "math"])

A("07_reasoning_and_test_time", "shao-2024-deepseekmath", "2402.03300",
  why="The source of GRPO, group-relative preference optimization without a value network, plus a strong open math model. GRPO became a standard RL algorithm for reasoning.",
  advance="Simplified PPO by normalizing rewards within a group of sampled outputs, removing the value model, and scaled self-play RL for mathematical reasoning.",
  level="Core", role="Frontier", priority=1, tags=["grpo", "rl", "math"])

A("07_reasoning_and_test_time", "brown-2024-monkeys", "2407.21787",
  why="A clean scaling law for inference: repeated sampling can keep improving coverage long after a single attempt plateaus, with verification as the new bottleneck.",
  advance="Demonstrated that pass@k grows roughly log-linearly with sample count across tasks, shifting attention from model capability alone to selection and verification.",
  level="Core", role="Frontier", priority=2, tags=["test-time-compute", "sampling", "verification"])

A("07_reasoning_and_test_time", "snell-2024-testtime-scaling", "2408.03314",
  why="The compute-optimal view of inference: test-time compute can sometimes substitute for model parameters, but only when the inference strategy is chosen wisely.",
  advance="Showed that revising answers and searching over candidate steps can outperform simply sampling more, and derived a compute-optimal scaling strategy for test-time compute.",
  level="Core", role="Frontier", priority=1, tags=["test-time-compute", "search", "compute-optimal"])

A("07_reasoning_and_test_time", "openai-2024-o1", "2412.16720",
  why="The first substantial public account of a frontier model trained end-to-end with large-scale RL for reasoning, including chain-of-thought, safety, and evaluation details.",
  advance="Moved reasoning from prompt-level tricks into training-time reinforcement learning, producing a model that generates long internal chains before answering.",
  level="Core", role="Frontier", priority=1, tags=["rl", "reasoning-model", "system-card"])

A("07_reasoning_and_test_time", "muennighoff-2025-s1", "2501.19393",
  why="A small, reproducible test of test-time scaling: a modest base model, a tiny curated reasoning dataset, and explicit 'wait' tokens can reproduce several o1-like behaviors.",
  advance="Showed that simple supervised fine-tuning plus budget-forcing at inference can elicit long-chain reasoning and self-verification without massive RL infrastructure.",
  level="Core", role="Frontier", priority=2, tags=["test-time-compute", "budget-forcing", "reproducible"])

A("07_reasoning_and_test_time", "deepseek-2025-r1", "2501.12948",
  why="The paper that made reasoning RL reproducible and open: GRPO at scale, rule-based verifiable rewards, and a distilled reasoning model family.",
  advance="Induced long chain-of-thought and self-checking in base models through pure reinforcement learning on verifiable tasks, then distilled the reasoning behavior into smaller dense models.",
  level="Core", role="Frontier", priority=1, tags=["rlvr", "grpo", "reasoning", "open"])

A("07_reasoning_and_test_time", "yu-2025-dapo", "2503.14476",
  why="A careful systems paper on why large-scale reasoning RL is fragile: entropy collapse, advantage normalization, and sample filtering are decisive details.",
  advance="Removed PPO-style KL constraints and introduced decoupled clipping and dynamic sampling with token-level policy-gradient loss, stabilizing long chain-of-thought RL at scale.",
  level="Advanced", role="Frontier", priority=2, tags=["rlvr", "policy-gradient", "stability"])
