# Architecture Landscape: Where a New AI Architecture Could Actually Fit

**Companion to [INDEX.md](INDEX.md).** This is my synthesis after assembling the corpus, not a consensus document. Links point to the local PDFs. Claims from 2025-2026 technical reports are the authors' claims unless an independent critique is noted.

---

## 1. The short version

The Transformer did not win because attention was the only possible token-mixing operation. It won because it was the first sequence architecture that was simultaneously **expressive, hardware-friendly, and easy to scale in parallel**. Every serious alternative since then has tried to keep at least two of those properties while fixing one of the Transformer's costs:

| Cost of a dense Transformer | Alternatives in this corpus | What is still unresolved |
|---|---|---|
| Quadratic attention compute and memory | FlashAttention kernels, sparse attention, linear attention, state-space models, hybrid layers | Exact long-range recall at constant state size |
| Large KV cache during decode | MQA/GQA, MLA, cross-layer KV sharing, compressed/sparse attention, encoder-decoder prefill | Quality loss under aggressive compression, especially for agents with huge inputs |
| Dense parameters scale with every token | Mixture-of-experts, shared experts, fine-grained routing | Routing stability, expert communication cost, load balance |
| Fixed weights do not learn after deployment | Test-time memory, fast weights, retrieval, external memory, skills | Forgetting, interference, credit assignment across sessions |
| Next-token objective wastes supervision | RLVR, process rewards, self-distillation, JEPA-style prediction, diffusion/flow objectives | Stable training at scale, reward hacking, few-step generation quality |
| Model behavior is set only by weights | Harnesses, tool interfaces, memory policies, agent RL | Fair evaluation and separating model gains from scaffolding gains |

The most important empirical pattern in the 2025-2026 frontier is **not** that one alternative replaced the Transformer. It is that the strongest open systems became **hybrids**: a small number of full-attention layers plus a cheaper token-mixing layer, sparse experts, and additional memory or lookup structures.

Examples visible in the corpus:

- **Jamba (2024)** interleaves Mamba and attention layers plus MoE.
- **Kimi Linear (2025)** interleaves Kimi Delta Attention with full attention and reports competitive results under matched comparisons.
- **Qwen3.8-Next (2026)** uses one full-attention layer per four linear-attention (Gated DeltaNet) layers, then swaps those full-attention layers for sparse attention during continued pretraining.
- **DeepSeek-V4 (2026)** combines compressed sparse attention with heavily compressed attention, hyper-connections, and MoE.
- **Kimi K3 (2026)** combines Kimi Delta Attention, attention-based residual connections, and a 16-of-896 expert routing scheme.
- **Gemma 4 (2026)** ships dense and MoE variants and tests an encoder-free 12B model that ingests raw image patches and audio.
- **DeepSeek-V4.1-Flash (2026)** is explicitly organized around the KV-cache bottleneck of long-horizon agents, with a causal encoder-decoder that activates fewer parameters in prefill than in decode.

**Implication for a new architecture proposal:** the easy linear-attention/SSM story ("same quality, linear cost") is already crowded. The open space is in **what state is stored, how it is addressed, when it is updated, and how it is co-designed with inference and post-training**. A credible proposal should name one bottleneck and beat strong hybrids at matched parameters, tokens, FLOPs, KV bytes, and latency.

---

## 2. The lineage in one page

### 1986-2012: representation learning becomes trainable

Backpropagation, gated recurrence, convolutional weight sharing, and GPU-trained deep networks established the core bet: learn hierarchical representations end-to-end instead of engineering features. This period supplies the primitives every modern model still uses: gradients, normalization, residual connections, and stochastic regularization.

Key local papers: [Backpropagation](papers/01_foundations/rumelhart-1986-backprop.pdf), [LSTM](papers/01_foundations/hochreiter-1997-lstm.pdf), [LeNet](papers/01_foundations/lecun-1998-lenet.pdf), [AlexNet](papers/01_foundations/krizhevsky-2012-alexnet.pdf), [ResNet](papers/01_foundations/he-2015-resnet--1512.03385.pdf).

### 2013-2017: sequences become interfaces

Word embeddings turned meaning into geometry. Seq2seq turned variable-length input/output into one differentiable pipeline. Attention let the decoder query the encoder directly instead of squeezing everything through a fixed vector. The Transformer then removed recurrence entirely, making sequence training parallel across positions.

Key local papers: [word2vec](papers/02_language_and_transformers/mikolov-2013-word2vec--1301.3781.pdf), [seq2seq](papers/02_language_and_transformers/sutskever-2014-seq2seq--1409.3215.pdf), [Attention Is All You Need](papers/02_language_and_transformers/vaswani-2017-attention--1706.03762.pdf).

### 2018-2022: pretraining, scaling, and alignment

BERT showed transfer from unlabeled text. GPT-2/GPT-3 showed that next-token prediction at scale produces in-context learning and a single model for many tasks. Scaling laws turned architecture choices into predictable compute-allocation decisions. Chinchilla corrected the parameter/token balance. InstructGPT added preference learning and became the template for chat models.

Key local papers: [BERT](papers/02_language_and_transformers/devlin-2018-bert--1810.04805.pdf), [GPT-3](papers/02_language_and_transformers/brown-2020-gpt3--2005.14165.pdf), [Scaling Laws](papers/05_scaling_and_data/kaplan-2020-scaling-laws--2001.08361.pdf), [Chinchilla](papers/05_scaling_and_data/hoffmann-2022-chinchilla--2203.15556.pdf), [InstructGPT](papers/06_alignment_and_rlhf/ouyang-2022-instructgpt--2203.02155.pdf).

### 2023-2024: the architecture search widens

With the basic recipe settled, research spread along several axes at once: better attention kernels, KV-cache sharing, mixture-of-experts, state-space models, long-context attention sinks, multimodal tokenization, and test-time compute. DPO simplified preference optimization. Chain-of-thought became something models could be trained to do. SWE-bench and OSWorld moved evaluation from answers to actions.

Key local papers: [Mamba](papers/04_beyond_transformer/gu-2023-mamba--2312.00752.pdf), [FlashAttention](papers/03_attention_and_architecture_atoms/dao-2022-flashattention--2205.14135.pdf), [GQA](papers/03_attention_and_architecture_atoms/ainslie-2023-gqa--2305.13245.pdf), [DeepSeekMoE](papers/04_beyond_transformer/dai-2024-deepseekmoe--2401.06066.pdf), [StreamingLLM](papers/03_attention_and_architecture_atoms/xiao-2023-streamingllm--2309.17453.pdf), [DPO](papers/06_alignment_and_rlhf/rafailov-2023-dpo--2305.18290.pdf), [Scaling test-time compute](papers/07_reasoning_and_test_time/snell-2024-testtime-scaling--2408.03314.pdf).

### 2025-2026: inference economics and hybrids dominate

The frontier is now defined less by "a bigger dense Transformer" and more by a stack of interacting choices:

1. **Hybrid token mixing** - a few full-attention layers, many linear-attention/SSM layers, and sparse-attention variants.
2. **Sparse capacity** - fine-grained or latent MoE with shared experts and tighter routing.
3. **Memory as a separate axis** - KV compression, conditional lookup tables, attention residuals, and test-time memory modules.
4. **Post-training as architecture pressure** - reasoning RL, multi-reward RL, on-policy self-distillation, and agent RL are changing what the base model must expose.
5. **Harnesses and environments** - the code around the model (memory, tools, retries, retrieval) is now being optimized and trained, not just hand-written.

Key local papers: [DeepSeek-R1](papers/07_reasoning_and_test_time/deepseek-2025-r1--2501.12948.pdf), [Titans](papers/04_beyond_transformer/behrouz-2025-titans--2501.00663.pdf), [Native Sparse Attention](papers/03_attention_and_architecture_atoms/deepseek-2025-nsa--2502.11089.pdf), [Kimi Linear](papers/13_frontier_2025_2026/kimi-2025-linear--2510.26692.pdf), [Conditional Memory](papers/13_frontier_2025_2026/cheng-2026-conditional-memory--2601.07372.pdf), [DeepSeek-V4](papers/13_frontier_2025_2026/deepseek-2026-v4--2606.19348.pdf), [Qwen3.8-Next](papers/13_frontier_2025_2026/qwen-2026-qwen38-next--2608.30320.pdf), [Kimi K3](papers/13_frontier_2025_2026/kimi-2026-k3--2607.24653.pdf), [DeepSeek-V4.1-Flash](papers/13_frontier_2025_2026/deepseek-2026-v41-flash--2609.19969.pdf), [Meta-Harness](papers/13_frontier_2025_2026/lee-2026-meta-harness--2603.28052.pdf).

---

## 3. The design space, axis by axis

Use this as the checklist for any architecture proposal. Most "new architectures" change one or two rows and inherit the rest.

### 3.1 Token mixing

**Default:** softmax self-attention with causal masking, RoPE positions, grouped KV heads.

**Axes:** full vs. local/window vs. sparse vs. linear attention vs. SSM/RNN; number of full-attention layers; whether mixing is content-dependent; head sharing; query/key/value normalization; gating.

**Why it matters:** token mixing determines long-range recall, in-context learning, parallel training cost, and decode-time KV traffic.

**Evidence to know:**
- Linear attention reframes attention as a recurrent state update: [Transformers are RNNs](papers/04_beyond_transformer/katharopoulos-2020-linear-attention--2006.16236.pdf).
- Selective state-space models make the recurrence input-dependent: [Mamba](papers/04_beyond_transformer/gu-2023-mamba--2312.00752.pdf), with a precise attention duality in [Mamba-2](papers/04_beyond_transformer/dao-2024-mamba2--2405.21060.pdf).
- Purely linear/hybrid models need a small number of full-attention layers for strong recall: [Jamba](papers/04_beyond_transformer/lieber-2024-jamba--2403.19887.pdf), [Kimi Linear](papers/13_frontier_2025_2026/kimi-2025-linear--2510.26692.pdf), [Qwen3.8-Next](papers/13_frontier_2025_2026/qwen-2026-qwen38-next--2608.30320.pdf).
- Post-attention gating is a cheap, well-ablated win: [Gated Attention](papers/13_frontier_2025_2026/qiu-2025-gated-attention--2505.06708.pdf).
- Hardware co-design is not optional: [FlashAttention](papers/03_attention_and_architecture_atoms/dao-2022-flashattention--2205.14135.pdf), [FlashAttention-4](papers/13_frontier_2025_2026/zadouri-2026-flashattention4--2603.05451.pdf).

**Open angle:** content-dependent state allocation. Most linear-attention layers use a fixed-size state per head and update every token. A mechanism that learns *what to write*, *when to overwrite*, and *how much state to spend* on a token could beat fixed-size recurrence on recall-heavy tasks without reverting to full KV growth.

### 3.2 Memory and KV cache

**Default:** cache every layer's keys and values for every token; compress by sharing heads (GQA/MQA) or learned low-rank projection (MLA).

**Axes:** KV sharing across layers, latent KV, sparse selection, heavy compression, cross-layer state, external lookup tables, persistent test-time memory.

**Evidence to know:**
- MLA compresses KV into a latent vector and is a core part of [DeepSeek-V2](papers/03_attention_and_architecture_atoms/deepseek-2024-v2--2405.04434.pdf).
- Attention sinks explain why naive sliding windows fail: [StreamingLLM](papers/03_attention_and_architecture_atoms/xiao-2023-streamingllm--2309.17453.pdf).
- NSA combines compressed, selected, and sliding branches: [Native Sparse Attention](papers/03_attention_and_architecture_atoms/deepseek-2025-nsa--2502.11089.pdf).
- 2026 systems push compression much further: [DeepSeek-V4](papers/13_frontier_2025_2026/deepseek-2026-v4--2606.19348.pdf), [DeepSeek-V4.1-Flash](papers/13_frontier_2025_2026/deepseek-2026-v41-flash--2609.19969.pdf).
- A different axis is static lookup memory: [Conditional Memory via Scalable Lookup](papers/13_frontier_2025_2026/cheng-2026-conditional-memory--2601.07372.pdf) proposes O(1) n-gram memory tables alongside MoE computation, with a U-shaped sparsity-allocation law.
- Test-time memory is still immature: [Titans](papers/04_beyond_transformer/behrouz-2025-titans--2501.00663.pdf), [MemGPT](papers/08_agents_rag_and_memory/packer-2023-memgpt--2310.08560.pdf).

**Open angle:** separate **verbatim recall** (needs exact tokens or addresses) from **semantic memory** (can be lossy). Most compressed-KV and linear-state methods blend these into one state. A two-tier memory with a cheap exact-recall path and a compressed semantic path, trained end-to-end, is a plausible architecture thesis. The risk: the exact path becomes a KV cache by another name.

### 3.3 Capacity and sparsity

**Default:** dense feed-forward network; optionally top-k MoE with a load-balancing auxiliary loss.

**Axes:** expert granularity, shared experts, routing objective, top-k, latent experts, expert parallelism, conditional lookup tables.

**Evidence to know:**
- [Switch Transformer](papers/04_beyond_transformer/fedus-2021-switch--2101.03961.pdf) introduced top-1 routing at trillion-parameter scale.
- [DeepSeekMoE](papers/04_beyond_transformer/dai-2024-deepseekmoe--2401.06066.pdf) argues for fine-grained plus shared experts.
- [Kimi K2](papers/13_frontier_2025_2026/kimi-2025-k2--2507.20534.pdf) uses 32B active parameters out of 1T, with MuonClip for stability.
- [Kimi K3](papers/13_frontier_2025_2026/kimi-2026-k3--2607.24653.pdf) reports Stable LatentMoE with 16 of 896 experts active.
- [Qwen3.8-Next](papers/13_frontier_2025_2026/qwen-2026-qwen38-next--2608.30320.pdf) adds off-accelerator n-gram tables on top of MoE.

**Open angle:** routing that is **conditioned on memory content and task horizon**, not only the current token. An agent doing a 100-step task may benefit from expert sets that persist across a trajectory (a "task state" routed through experts), rather than re-routing every token. This connects architecture to agent harnesses. Evaluation must separate gains from simply increasing total parameters or using more compute.

### 3.4 Position, length, and topology

**Default:** RoPE in every attention layer; residual stream; fixed depth; feed-forward after attention.

**Axes:** position scheme (RoPE, ALiBi, NoPE, learned), length curriculum, residual topology (hyper-connections, attention residuals, multi-branch gated residuals), depth recurrence, adaptive computation, weight sharing.

**Evidence to know:**
- [RoPE](papers/03_attention_and_architecture_atoms/su-2021-rope--2104.09864.pdf) and [ALiBi](papers/03_attention_and_architecture_atoms/press-2021-alibi--2108.12409.pdf) represent two different bets about extrapolation.
- DeepSeek-V4 introduces "Manifold-Constrained Hyper-Connections" to improve residual connections: [DeepSeek-V4](papers/13_frontier_2025_2026/deepseek-2026-v4--2606.19348.pdf).
- Kimi K3 introduces "Attention Residuals" for information flow across depth: [Kimi K3](papers/13_frontier_2025_2026/kimi-2026-k3--2607.24653.pdf).
- Qwen3.8-Next widens the residual stream to four branches with an elementwise gate: [Qwen3.8-Next](papers/13_frontier_2025_2026/qwen-2026-qwen38-next--2608.30320.pdf).
- Universal computation depth is an old idea newly relevant if test-time compute is expensive: depth recurrence / adaptive halting. The corpus does not include a definitive modern result; that is a gap worth exploring.

**Open angle:** **depth as a test-time resource.** Allocate more layers or repeated blocks to hard tokens, fewer to easy ones, with training that makes the halting decision meaningful. The obvious failure is that the router learns to skip computation on the very tokens it should think about. Pair it with a verifiable reward or a process reward, not only next-token loss.

### 3.5 Objective and generation

**Default:** next-token cross-entropy, optionally followed by preference optimization and reasoning RL.

**Axes:** autoregressive vs. diffusion/flow; multi-token prediction; latent reasoning; verifiable RL; process rewards; self-distillation; JEPA-style predictive objectives.

**Evidence to know:**
- [Transfusion](papers/10_generative_and_multimodal/zhou-2024-transfusion--2408.11039.pdf) combines next-token and diffusion objectives in one Transformer for text and images.
- [Flow Map Language Models](papers/13_frontier_2025_2026/lee-2026-flow-map-lm--2602.16813.pdf) proposes continuous flows over one-hot embeddings with a learned flow map for few-step generation; this is a direct challenge to discrete diffusion LMs in the few-step regime.
- [DeepSeek-R1](papers/07_reasoning_and_test_time/deepseek-2025-r1--2501.12948.pdf) shows RL on verifiable rewards can elicit long reasoning.
- [DAPO](papers/07_reasoning_and_test_time/yu-2025-dapo--2503.14476.pdf) shows the details of that RL matter enormously.
- [Self-Distilled Reasoner](papers/13_frontier_2025_2026/zhao-2026-self-distilled-reasoner--2601.18734.pdf) lets one model be teacher and student with different context, avoiding a separate larger teacher.
- [GDPO](papers/13_frontier_2025_2026/liu-2026-gdpo--2601.05242.pdf) fixes advantage collapse when multiple rewards are normalized through vanilla GRPO.
- [V-JEPA](papers/11_world_embodied_science/bardes-2024-vjepa--2404.08471.pdf) predicts masked video features, not pixels.

**Open angle:** objectives that train **latent computation** rather than explicit long chains. A model that can spend hidden-state compute or a small number of continuous "thought vectors" before emitting tokens could reduce inference cost, but it must be trained with a signal that prevents shortcut behavior. The interpretability literature on verbalizable representations may give a measurement handle: [Verbalizable Representations Form a Global Workspace](papers/09_interpretability/verbalizable-2026-global-workspace--2607.15495.pdf).

### 3.6 Modality and embodiment

**Default:** separate encoders per modality, projected into an LLM; action as text tokens or a separate policy head.

**Axes:** encoder-free ingestion, shared token space, early vs. late fusion, any-to-any generation, world-action models, flow-matching action heads.

**Evidence to know:**
- [CLIP](papers/10_generative_and_multimodal/radford-2021-clip--2103.00020.pdf), [Flamingo](papers/10_generative_and_multimodal/alayrac-2022-flamingo--2204.14198.pdf), [BLIP-2](papers/10_generative_and_multimodal/li-2023-blip2--2301.12597.pdf), [LLaVA](papers/10_generative_and_multimodal/liu-2023-llava--2304.08485.pdf) trace the path from contrastive alignment to instruction-tuned multimodal LLMs.
- [Transfusion](papers/10_generative_and_multimodal/zhou-2024-transfusion--2408.11039.pdf) is a unified text/image architecture.
- [Gemma 4](papers/13_frontier_2025_2026/gemma-2026-gemma4--2607.02770.pdf) tests an encoder-free 12B model that consumes raw patches and audio.
- [Qwen3.5-Omni](papers/13_frontier_2025_2026/qwen-2026-qwen35-omni--2604.15804.pdf) uses hybrid-attention MoE for both reasoning and speech generation.
- [RT-2](papers/11_world_embodied_science/brohan-2023-rt2--2307.15818.pdf) and [π0](papers/11_world_embodied_science/black-2024-pi0--2410.24164.pdf) represent two VLA designs: action-as-text and flow-matching action expert.
- [World Action Models](papers/13_frontier_2025_2026/ye-2026-world-action-models--2602.15922.pdf) argues for jointly predicting future video world states and actions, rather than direct observation-to-action mapping.

**Open angle:** modality-specific tokenizers are still a huge source of engineering complexity. Encoder-free ingestion is promising but unproven at frontier scale. A defensible proposal needs strong evidence on data efficiency and robustness, not only one benchmark win.

### 3.7 Harness and system architecture

**Default:** the model is the product; everything else is glue.

**Axes:** memory policy, retrieval, tool interfaces, context management, retries, verifier placement, multi-agent decomposition, skill libraries, harness optimization.

**Evidence to know:**
- [ReAct](papers/08_agents_rag_and_memory/yao-2022-react--2210.03629.pdf), [Reflexion](papers/08_agents_rag_and_memory/shinn-2023-reflexion--2303.11366.pdf), [MemGPT](papers/08_agents_rag_and_memory/packer-2023-memgpt--2310.08560.pdf) show memory and control flow are architecture-like choices.
- [SWE-agent](papers/08_agents_rag_and_memory/yang-2024-sweagent--2405.15793.pdf) shows interface design changes measured capability.
- [AI Agents That Matter](papers/08_agents_rag_and_memory/kapoor-2024-agents-matter--2407.01502.pdf) is the required evaluation critique.
- [SkillRL](papers/13_frontier_2025_2026/xia-2026-skillrl--2602.08234.pdf) makes a skill library co-evolve with the policy.
- [Meta-Harness](papers/13_frontier_2025_2026/lee-2026-meta-harness--2603.28052.pdf) searches over harness code.

**Open angle:** "model-harness co-design" is probably the most under-explored direction for someone without frontier compute. If an architecture exposes an explicit, trainable memory or skill interface, the harness can call it directly rather than re-implementing memory in prompt glue. This is also a way to get publishable results at small scale, provided evaluation holds the base model fixed and reports cost.

---

## 4. What a credible architecture proposal needs

A new block diagram is cheap. A credible proposal earns the right to exist by making a falsifiable claim and testing it fairly. Use this as a gate before writing code.

### 4.1 One-sentence thesis

> "For [workload], the dominant cost is [bottleneck]. Current models handle it by [baseline mechanism], which fails when [condition] because [reason]. We replace that mechanism with [architecture] that [mechanism], giving [predicted measurable effect] at matched [budget]."

If you cannot fill every bracket, keep reading. If the predicted effect is "better performance and more efficient", the thesis is not yet a thesis.

### 4.2 Baselines that are actually strong

At minimum, compare against:

1. A dense Transformer with the same parameter count, trained on the same tokens.
2. A modern strong baseline: RoPE + GQA (or MLA) + SwiGLU + RMSNorm + FlashAttention.
3. If proposing hybrid/linear/SSM: a tuned hybrid baseline, not just pure full attention. [Kimi Linear](papers/13_frontier_2025_2026/kimi-2025-linear--2510.26692.pdf) and [Qwen3.8-Next](papers/13_frontier_2025_2026/qwen-2026-qwen38-next--2608.30320.pdf) are the recent comparison points.
4. If proposing MoE/memory: an iso-parameter and iso-FLOPs dense baseline, plus a parameter-matched baseline that spends the same extra parameters elsewhere.
5. If proposing a training objective: the same model and data with a strong post-training baseline (SFT/DPO/GRPO or the appropriate RLVR variant).

### 4.3 Matching budgets

Report all of these, not just one:

- total parameters and active parameters per token;
- training tokens and training FLOPs;
- KV-cache bytes per token per layer (and peak decode memory);
- prefill and decode latency at realistic batch sizes and sequence lengths;
- throughput and hardware type;
- wall-clock/energy where possible.

A method that wins at 2x parameters but "uses fewer FLOPs per token" is not a win unless total training and inference economics are compared honestly.

### 4.4 Evidence ladder

1. **Mechanistic sanity check.** Does the block do what the thesis says on a controlled synthetic task? Example: associative recall, copy, induction, long addition, state tracking.
2. **Small-scale language modeling.** Several sizes (e.g., 50M-1B) with matched tokens, seeds, and compute. Fit scaling trends; do not compare a single point.
3. **Long-context and retrieval stress tests.** Needle-in-a-haystack, multi-needle, variable-length extrapolation, exact copy, and long-document QA. Report where recall breaks.
4. **Downstream capabilities.** Reasoning, code, math, and agentic tasks only after basic language modeling is established.
5. **Systems viability.** A real kernel or at least a clear plan. If the method requires materializing an N×N matrix or an irregular gather that current GPUs hate, say so and estimate the gap.
6. **Ablations that isolate the mechanism.** Remove the proposed component; replace it with a parameter-matched control; vary its state size independently of model width.
7. **Failure analysis.** Document tasks where it loses, training instabilities, sensitivity to learning rate, and whether gains survive post-training.

### 4.5 Common traps

- **Comparing against a stale baseline.** Beating vanilla MHA in 2026 is not evidence against GQA + FlashAttention + MLA + hybrid stacks.
- **Mismatched tokens or active parameters.** MoE, lookup memory, and test-time methods all invite unfair comparisons.
- **Benchmark contamination.** A new architecture paper should include at least one held-out or procedurally generated evaluation.
- **Confusing training efficiency with inference efficiency.** A block can be cheap to train and expensive to serve, or the reverse.
- **One lucky seed.** Architecture differences at small scale are often within seed noise. Report variance.
- **"Linear attention solves long context."** It solves the cost, not necessarily exact recall. Test recall explicitly.
- **Overclaiming agent results.** Harness and prompt changes can dominate the model change; hold them fixed and report cost ([AI Agents That Matter](papers/08_agents_rag_and_memory/kapoor-2024-agents-matter--2407.01502.pdf)).
- **Ignoring post-training interactions.** A base-model win can vanish or invert after reasoning RL. If the architecture is meant for reasoning models, test it after RL.

---

## 5. Candidate research directions, ranked by feasibility for a small lab

These are starting points, not validated proposals. Each names a gap visible in the corpus and a cheap first experiment.

### 5.1 Two-tier memory: exact local recall plus compressed semantic state (high upside, high difficulty)

**Gap.** Linear attention/SSM hybrids are cheap but lossy. KV caches keep exact tokens but grow with context and dominate agent inference cost. 2026 reports push KV compression hard, but the exact-recall/lossy-semantic split is rarely explicit in the architecture.

**Idea.** Maintain two states per layer: a small compressed semantic state updated every token (linear attention or SSM-like), and a sparse exact-recall cache that stores a small number of token-level key/value slots selected by a learned content-addressed write policy. Train the write policy end-to-end with a recall auxiliary loss.

**First experiment.** Synthetic associative-recall task plus a 200M-scale language model at matched KV bytes. Compare to GQA, MLA, and a hybrid linear-attention baseline. Measure recall at 4k/16k/64k and tokens per second.

**Risk.** The exact cache becomes a KV cache with extra steps. The write policy may learn to store everything, collapsing the efficiency claim.

### 5.2 Conditional lookup memory beyond n-grams (high upside, medium difficulty)

**Gap.** [Conditional Memory](papers/13_frontier_2025_2026/cheng-2026-conditional-memory--2601.07372.pdf) revives n-gram lookup as a second sparsity axis next to MoE. It is new, and many questions are open: collision handling, learned addressing beyond surface n-grams, updating memory after pretraining, and interaction with tokenization.

**Idea.** Replace fixed n-gram hashing with a learned, multi-resolution address (surface tokens + contextual cluster + positional bucket) into a large sparse table, with a differentiable or straight-through read and a write gate. Test whether a small table can specialize for facts, code idioms, or entity names.

**First experiment.** Matched-parameter and matched-FLOPs comparison to Engram-style hashing and a parameter-matched MoE. Evaluate knowledge-heavy tasks, code completion, and rare-entity recall. Ablate address resolution.

**Risk.** Hash collisions and training instability; gains may come from extra parameters, not the addressing scheme. Must compare against a dense model with the same total parameters, including embeddings.

### 5.3 Depth as adaptive test-time compute (medium upside, medium difficulty)

**Gap.** Test-time compute currently means more tokens, more samples, or more search. Layer recursion is an older alternative that is not yet well integrated with modern reasoning RL.

**Idea.** A shared recurrent block applied a variable number of times per token, with a halting head trained jointly with task loss. Use a compute penalty and a verifiable-reward fine-tuning stage so the halting policy is not purely likelihood-driven.

**First experiment.** Start from a small pretrained Transformer, convert a contiguous set of layers into a weight-tied recurrent block, and train with a per-token compute budget. Compare accuracy at matched average FLOPs against standard depth and against self-consistency sampling.

**Risk.** Halting collapses to always one step or always max steps; hardware efficiency is poor at small batch; reasoning-heavy tasks may need token-level rather than layer-level computation.

### 5.4 Task-conditioned expert routing that persists across an agent trajectory (medium upside, medium difficulty)

**Gap.** MoE routing is per-token, while agent tasks unfold over long horizons. The expert set that helps parse a code diff may differ from the set needed to write a test, and routing every token independently wastes capacity and may cause instability.

**Idea.** Add a low-dimensional task-state vector that persists across an agent trajectory and biases router logits, updated by a small recurrent module. Train in two stages: ordinary pretraining, then agentic RL/behavior cloning with the persistent state unfrozen.

**First experiment.** SWE-bench-style or ALFWorld-style small environment with a 1B-7B MoE; compare per-token routing, task-conditioned routing, and a baseline with more experts. Measure success rate, routing entropy, and expert load balance.

**Risk.** Task state overfits to benchmark structure or collapses to a constant. Persistence can leak information across tasks if reset points are not carefully controlled.

### 5.5 Interpretability-native architecture design (medium upside, lower difficulty)

**Gap.** SAEs and steering are mostly applied after training. Architecture choices (gating, normalization, sparse memory) affect whether features are monosemantic and controllable, but this is rarely an explicit design objective.

**Idea.** Treat feature sparsity/controllability as a measured property during architecture search. For example, compare gated attention, softmax attention, and linear attention under a fixed SAE budget; ask whether a proposed memory module produces features that are more separable and causally steerable.

**First experiment.** Train small models with matched budgets across 3-4 architecture variants; train top-k SAEs on each at a fixed sparsity; measure reconstruction, auto-interpretability scores, and causal steering success on known behaviors (refusal, sentiment, factual recall). Use [Gemma Scope](papers/09_interpretability/lieberum-2024-gemmascope--2408.05147.pdf) and [Scaling Monosemanticity](papers/09_interpretability/templeton-2026-scaling-monosemanticity--2605.29358.pdf) as methodological references.

**Risk.** Auto-interpretability metrics are noisy; SAE results may not transfer across layers. But a negative result ("architecture X is harder to interpret") is still useful.

### 5.6 Few-step continuous/flow language models with strong few-step baselines (high difficulty)

**Gap.** [Flow Map LM](papers/13_frontier_2025_2026/lee-2026-flow-map-lm--2602.16813.pdf) is a 2026 proposal to beat discrete diffusion in the few-step regime. This area is young, and its claims need independent replication.

**Idea.** Reproduce a small flow-map LM, compare against a well-tuned discrete diffusion LM and an autoregressive baseline at matched parameters and tokens, and isolate which gains come from the continuous simplex formulation versus distillation.

**First experiment.** 100M-300M parameter scale on a standard corpus; measure generative perplexity, few-step sample quality, diversity, and latency. Ablate the flow-map distillation objective.

**Risk.** High implementation complexity, strong baselines are nontrivial, and compute for hyperparameter search is real. Better suited to a team than a solo first project.

---

## 6. Reading order for an architecture proposal

If you only follow one route through the corpus before drafting, use this:

1. **Orient:** [Survey of Large Language Models](papers/12_surveys_and_maps/zhao-2023-llm-survey--2303.18223.pdf), [Foundation Models](papers/12_surveys_and_maps/bommasani-2021-foundation-models--2108.07258.pdf).
2. **Core baseline:** [Attention](papers/02_language_and_transformers/vaswani-2017-attention--1706.03762.pdf), [GPT-3](papers/02_language_and_transformers/brown-2020-gpt3--2005.14165.pdf), [Chinchilla](papers/05_scaling_and_data/hoffmann-2022-chinchilla--2203.15556.pdf), [Llama 3](papers/02_language_and_transformers/grattafiori-2024-llama3--2407.21783.pdf).
3. **Efficiency levers:** [GQA](papers/03_attention_and_architecture_atoms/ainslie-2023-gqa--2305.13245.pdf), [FlashAttention](papers/03_attention_and_architecture_atoms/dao-2022-flashattention--2205.14135.pdf), [RoPE](papers/03_attention_and_architecture_atoms/su-2021-rope--2104.09864.pdf), [DeepSeek-V2/MLA](papers/03_attention_and_architecture_atoms/deepseek-2024-v2--2405.04434.pdf).
4. **Alternatives:** [Mamba](papers/04_beyond_transformer/gu-2023-mamba--2312.00752.pdf), [Mamba-2](papers/04_beyond_transformer/dao-2024-mamba2--2405.21060.pdf), [Jamba](papers/04_beyond_transformer/lieber-2024-jamba--2403.19887.pdf), [Titans](papers/04_beyond_transformer/behrouz-2025-titans--2501.00663.pdf), [Native Sparse Attention](papers/03_attention_and_architecture_atoms/deepseek-2025-nsa--2502.11089.pdf).
5. **Sparsity:** [Switch](papers/04_beyond_transformer/fedus-2021-switch--2101.03961.pdf), [DeepSeekMoE](papers/04_beyond_transformer/dai-2024-deepseekmoe--2401.06066.pdf), [MoE survey](papers/12_surveys_and_maps/cai-2024-moe-survey--2407.06204.pdf).
6. **Post-training / reasoning:** [InstructGPT](papers/06_alignment_and_rlhf/ouyang-2022-instructgpt--2203.02155.pdf), [CoT](papers/07_reasoning_and_test_time/wei-2022-cot--2201.11903.pdf), [DeepSeekMath/GRPO](papers/07_reasoning_and_test_time/shao-2024-deepseekmath--2402.03300.pdf), [DeepSeek-R1](papers/07_reasoning_and_test_time/deepseek-2025-r1--2501.12948.pdf), [DAPO](papers/07_reasoning_and_test_time/yu-2025-dapo--2503.14476.pdf).
7. **2025-2026 frontier:** [Kimi Linear](papers/13_frontier_2025_2026/kimi-2025-linear--2510.26692.pdf), [Conditional Memory](papers/13_frontier_2025_2026/cheng-2026-conditional-memory--2601.07372.pdf), [DeepSeek-V4](papers/13_frontier_2025_2026/deepseek-2026-v4--2606.19348.pdf), [Qwen3.8-Next](papers/13_frontier_2025_2026/qwen-2026-qwen38-next--2608.30320.pdf), [Kimi K3](papers/13_frontier_2025_2026/kimi-2026-k3--2607.24653.pdf), [DeepSeek-V4.1-Flash](papers/13_frontier_2025_2026/deepseek-2026-v41-flash--2609.19969.pdf).
8. **Reality check:** [AI Agents That Matter](papers/08_agents_rag_and_memory/kapoor-2024-agents-matter--2407.01502.pdf), [Are Emergent Abilities a Mirage?](papers/05_scaling_and_data/schaeffer-2023-mirage--2304.15004.pdf), [Open Problems in Mechanistic Interpretability](papers/09_interpretability/sharkey-2025-open-problems--2501.16496.pdf).

---

## 7. What would make me revise this map

This synthesis is a snapshot as of 2026-12-30. It would change materially if:

- an independent reproduction shows linear-attention hybrids fail at frontier scale under matched post-training;
- conditional lookup memory turns out to be a parameter-count trick rather than a new scaling axis;
- flow-map or diffusion LMs clearly beat autoregressive models at equal inference cost;
- world-action models replace VLAs on general manipulation tasks;
- agent RL produces architectures with persistent, learned task state that clearly outperform per-token routing and prompt-memory scaffolds;
- a new scaling law shows that one of the axes above (state size, lookup size, depth recurrence) dominates the others.

For now, the strongest reading of the evidence is: **the future is unlikely to be "the Transformer, but different." It is more likely to be a co-designed stack of sparse computation, compressed or tiered memory, hybrid token mixing, and learned post-training/inference policies.** A proposal that makes one of those interfaces sharper and tests it honestly has a real place to stand.
