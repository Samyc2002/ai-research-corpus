# From Zero to the Frontier: A Working Primer for AI/ML/LLM Research

**Purpose.** This is the bridge between "I did some machine-learning projects in college and vaguely remember regression" and "I can read an architecture paper and understand what problem it is solving." It is written to be read *before* the paper corpus, not as a replacement for it.

**How to read it.** Do not read it like a novel or try to memorize every formula. Work in four passes:

| Pass | Read | Goal |
|---|---|---|
| 1. Core intuition | Modules 0-8 | Be able to explain in your own words how a neural network learns and how a Transformer produces text |
| 2. Modern practice | Modules 9-11 | Understand MoE, linear attention/SSMs, pretraining, RLHF, RLVR, and test-time compute |
| 3. Systems around the model | Modules 12-16 | Understand agents, safety, interpretability, diffusion, multimodality, robotics, and AI for science |
| 4. Research literacy | Modules 17-21 | Read a paper critically; use the glossary and self-check |

Every module ends with a **"You should now be able to explain"** box. If you cannot answer those questions, reread that module before moving on. A concept map to the paper corpus is at the end.

**Notation used throughout.**

- A vector is a list of numbers: `x = [x1, x2, ..., xd]`.
- A matrix is a 2D grid of numbers; multiplying a vector by a matrix is just a bunch of dot products.
- `θ` (theta) means "all the learned numbers in the model" (weights and biases).
- `f_θ(x)` is the model's output when its parameters are `θ`.
- A **tensor** is just the general name for an array of numbers with any number of dimensions: a vector is a 1D tensor, a matrix is a 2D tensor, and a batch of token vectors is a 3D tensor `[batch, tokens, features]`.
- `d` is the dimension of the model's hidden vectors. `T` is the number of tokens in a sequence. `V` is the vocabulary size. `B` is batch size.

---

## 0. The whole field in one page

Here is the shortest accurate description of a modern large language model (LLM) that I can give you. It is worth returning to after every module.

1. **Text is split into tokens.** A token is a chunk of characters, often a subword, represented by an integer ID.
2. **Token IDs are turned into vectors.** A lookup table maps each ID to a learned vector. These are *embeddings*.
3. **The vectors pass through a stack of blocks.** Each block mixes information between tokens (usually attention) and then transforms each token's vector independently (a feed-forward network). Residual connections and normalization keep the stack trainable.
4. **The final vector predicts the next token.** It is multiplied by a large matrix to produce one score (*logit*) per vocabulary item; softmax turns those scores into probabilities.
5. **Training adjusts all the numbers.** The model sees a huge amount of text, predicts the next token, measures how wrong it was with a loss, and uses gradients to make the right next token slightly more likely. Repeat trillions of times.
6. **Post-training changes behavior.** Supervised fine-tuning teaches instruction following. Preference optimization (RLHF/DPO) teaches which of two answers people prefer. Reinforcement learning with verifiable rewards (RLVR) teaches reasoning on tasks with checkable answers.
7. **Inference is repeated next-token prediction.** The model generates one token, appends it to its input, and repeats. The **KV cache** stores past attention keys and values so it does not redo all previous work at every step.

Almost every paper in the corpus changes one of those seven steps:

- **Architecture papers** change steps 2-4: how tokens mix, how memory is stored, how capacity is sparsified, how positions are encoded.
- **Data/scaling papers** change step 5: how much data, how it is cleaned, and how compute is allocated.
- **Alignment/reasoning papers** change step 6: what behavior is reinforced and how.
- **Efficiency papers** change step 7 or the cost of steps 3-4: kernels, KV cache, sparsity, speculative decoding.
- **Agent/interpretability/safety papers** study what happens when the model is placed in a loop, given tools, or audited.

> **The single most useful sentence:** A neural language model is a parameterized function that assigns a probability to the next token given previous tokens; deep learning is the set of techniques that lets us fit that function to data at scale.

**Three things to keep separate in your head.** When you read a paper, always ask which of these it changes:

| Layer | What it is | Examples |
|---|---|---|
| **Architecture** | The wiring diagram: what operations connect the numbers | attention, Mamba layer, MoE routing, residual connection |
| **Parameters / weights** | The learned numbers inside that wiring | embedding matrix, Q/K/V projections, expert weights |
| **Training procedure** | Data, loss, optimizer, and post-training that set the parameters | next-token prediction, Chinchilla scaling, RLHF, RLVR |
| **Inference procedure** | How the trained model is used to produce an answer | greedy decoding, sampling, chain-of-thought, search, tool loop |

Calling all four "the model" is the fastest way to get confused.

---

## 1. What machine learning actually is

### 1.1 Learning = choosing a function from examples

Suppose you want to predict house prices from size, number of bedrooms, and age. You have historical examples: `(features, price)`. You choose a function with adjustable knobs:

```text
predicted_price = w1 * size + w2 * bedrooms + w3 * age + b
```

The `w` values are **weights** (how much each feature matters) and `b` is the **bias** (the baseline). Together they are the parameters `θ = (w1, w2, w3, b)`.

Learning means finding values of `θ` that make the predictions close to the true prices on the examples, and — crucially — on *new* examples you have not seen.

This sounds simple, and in principle it is. Almost all of deep learning is an elaboration of this loop:

```text
make a prediction
      ↓
measure how wrong it is (loss)
      ↓
change the knobs slightly in the direction that reduces the loss
      ↓
repeat
```

### 1.2 Linear models and their limits

A linear model computes a weighted sum:

```text
z = w · x + b
```

For classification, it turns `z` into a probability. For two classes, the logistic (sigmoid) function does it:

```text
p(class 1 | x) = 1 / (1 + exp(-z))
```

The boundary between "class 0" and "class 1" is a straight line in 2D (a plane in higher dimensions). That is often useful. It is also the core limitation: a linear model cannot represent an interaction like XOR, where each feature alone is uninformative but their combination determines the answer.

**The entire point of a deep neural network is to learn nonlinear features automatically**, so that a final linear layer has something useful to separate.

### 1.3 Loss: turning "wrong" into a number

A **loss function** measures how bad a prediction is. Two you will see constantly:

**Mean squared error (MSE)** for regression:

```text
L = (1/n) * Σ (ŷ_i - y_i)^2
```

**Cross-entropy** for classification and language modeling. If the true class is `c`, and the model assigns probability `p_c` to it:

```text
L = -log(p_c)
```

If the model is confident and right (`p_c = 0.99`), `-log(0.99) ≈ 0.01`. If it is confident and wrong (`p_c = 0.01`), `-log(0.01) ≈ 4.6`. The penalty grows without bound as the probability of the correct answer approaches zero. That is exactly what you want.

For a whole distribution, cross-entropy is:

```text
L = -Σ y_c log(p_c)
```

where `y_c = 1` for the true class and `0` otherwise. In language modeling, at each position the "true class" is the actual next token, so the loss is simply:

```text
L = -(1/T) * Σ_t log p_θ(x_t | x_<t)
```

Read that as: "the average negative log-probability the model assigned to the tokens that actually occurred." This quantity is also called **negative log-likelihood (NLL)**. Lower is better.

**Perplexity** is just `exp(L)`. If the average NLL is `ln(10)`, perplexity is 10 — roughly, the model is as uncertain as if it were choosing among 10 equally likely options. Perplexity is the standard intrinsic metric for language models, but it only measures next-token prediction quality on a fixed dataset, not usefulness, truthfulness, or reasoning.

### 1.4 Gradient descent: how the knobs move

For one parameter `w`, the derivative `dL/dw` tells you: if I increase `w` by a tiny amount, does the loss go up or down, and how steeply? The **gradient** `∇L` is the vector of all such derivatives for all parameters. It points in the direction of steepest *increase* of the loss.

So we step the other way:

```text
θ_new = θ_old - η * ∇L(θ_old)
```

`η` (eta) is the **learning rate**: how large a step to take. Too small and training takes forever; too large and the loss can bounce around or diverge.

A few facts that matter in practice:

- Real networks have millions to trillions of parameters, so `∇L` is huge. We never compute it for "the whole dataset" at once; we estimate it on a **mini-batch** of examples. This is **stochastic gradient descent (SGD)**.
- The loss surface is non-convex: many valleys, plateaus, and saddle points. Yet large neural networks train well in practice. Why is still an active research question; good initialization, normalization, residual connections, and overparameterization all help.
- The gradient only tells you the local slope. It does not know where the global minimum is. Training is a local process repeated at scale.

### 1.5 Generalization: the only thing that actually matters

A model that memorizes the training set but fails on new data is useless. The gap between training performance and test performance is the **generalization gap**.

- **Underfitting:** the model is too simple or undertrained; it does poorly on both training and test data.
- **Overfitting:** the model does very well on training data and worse on held-out data; it has memorized noise or idiosyncrasies.
- **Distribution shift:** the test data comes from a different distribution than the training data. A model can be accurate on its test set and still fail after deployment.

The standard workflow is therefore:

```text
training set   → fit parameters
validation set → choose hyperparameters, early stopping, model selection
test set       → estimate final performance (ideally touched once)
```

**Data leakage** is when information from the validation/test set sneaks into training or model selection. Examples: normalizing with statistics computed on the full dataset, using future data to predict the past, or including benchmark test examples in pretraining data. Leakage makes results look better than they are, and it is one of the most common reasons a paper's number does not reproduce.

**Regularization** means anything that discourages memorization and improves generalization: weight decay, dropout, early stopping, data augmentation, smaller models, more data. We will meet the deep-learning versions later.

### 1.6 Metrics are choices, not truths

Accuracy is intuitive but often misleading. If 99% of examples are negative, a model that always predicts "negative" has 99% accuracy and is useless. For rare-event detection, look at **precision** (of the predicted positives, how many are right), **recall** (of the real positives, how many were found), and their harmonic mean **F1**. For probabilistic predictions, **calibration** asks whether "70% confident" actually means right 70% of the time.

In language modeling, a lower perplexity does not guarantee a better assistant. The paper [Scaling and evaluating sparse autoencoders](papers/09_interpretability/gao-2024-scaling-sae--2406.04093.pdf) is not about metrics, but the broader lesson from evaluation papers applies: choose the metric that matches the decision you will make.

> **You should now be able to explain**
> - The difference between a parameter and a hyperparameter.
> - Why cross-entropy penalizes confident wrong answers so heavily.
> - What a gradient is, and why gradient descent moves opposite to it.
> - What overfitting, distribution shift, and data leakage mean.
> - Why test-set performance is the real goal, not training-set performance.

---

## 2. Neurons, layers, and why depth helps

### 2.1 A neuron is a tiny scoring function

A single artificial neuron takes an input vector, computes a weighted sum, adds a bias, and applies a nonlinear function:

```text
z = w · x + b
a = φ(z)
```

`φ` is the **activation function**. The name is biological, but the math is simple: it is a fixed nonlinear transformation applied elementwise.

Common choices:

| Activation | Formula / behavior | Where you see it |
|---|---|---|
| Sigmoid | `1 / (1 + exp(-z))`, output in (0, 1) | gates, binary probabilities, old RNNs |
| Tanh | `(e^z - e^-z)/(e^z + e^-z)`, output in (-1, 1) | old RNN/LSTM cells |
| ReLU | `max(0, z)` | classic CNNs and many MLPs |
| GELU / SiLU (Swish) | smooth versions of ReLU | modern Transformers |
| Softmax | turns a vector into probabilities (see below) | attention weights, output layer |

Why nonlinearity? If every layer were linear, a stack of linear layers would collapse into a single linear layer:

```text
W2(W1 x) = (W2 W1) x
```

No matter how deep, you would still only have a linear model. A nonlinear activation between layers breaks that collapse and lets the network represent curved boundaries, interactions, and hierarchies.

### 2.2 A layer is many neurons in parallel

A **fully connected layer** (also called a linear layer, dense layer, or MLP layer) applies many neurons at once:

```text
H = φ(X W + b)
```

If `X` has shape `[batch, d_in]` and `W` has shape `[d_in, d_out]`, then `H` has shape `[batch, d_out]`. Each column of `W` is the weight vector of one neuron. The number of parameters is `d_in * d_out + d_out`.

A tiny numeric example. Let one input example be `x = [1, 2]`, and suppose two neurons have weights `w1 = [0.5, -0.3]`, bias `0.1`, and `w2 = [-0.2, 0.8]`, bias `0`. With ReLU:

```text
neuron 1: z1 = 0.5*1 + (-0.3)*2 + 0.1 = 0.0  → ReLU(0.0) = 0.0
neuron 2: z2 = -0.2*1 + 0.8*2 + 0 = 1.4       → ReLU(1.4) = 1.4
output of layer: [0.0, 1.4]
```

One neuron switched off; the other passed a signal. That is all a layer is doing, just with many more numbers and arranged into matrices for GPU efficiency.

When `X` is a batch of token vectors of shape `[B, T, d]`, the same layer is applied independently to every token: `X W` broadcasts over the first two dimensions. In a Transformer, the feed-forward network does exactly this to each position; attention is the part that mixes across positions.

### 2.3 Depth: features built on features

A feed-forward neural network, or **multilayer perceptron (MLP)**, stacks layers:

```text
x → layer 1 → activation → layer 2 → activation → ... → output
```

- **Width** = number of neurons per layer.
- **Depth** = number of layers.
- Early layers tend to learn simple patterns; later layers combine them into more abstract features. This is **representation learning**: the model discovers the features instead of a human engineering them.

In a CNN, early filters detect edges and colors, middle layers detect textures and parts, and deeper layers detect objects. In an LLM, early layers tend to handle local syntax and token identity, middle layers build relational and semantic features, and later layers help decide the next token. That is a tendency, not a law, but it is a useful mental model.

**Universal approximation** says that a sufficiently wide network with a nonlinearity can approximate any continuous function on a bounded region to arbitrary accuracy. This is often quoted as if it solved everything. It does not. It says nothing about how many neurons you need, how much data you need, whether gradient descent will find the right weights, or whether the function generalizes. Approximation is the easy part; *learning* is the hard part.

### 2.4 Hyperparameters and initialization

Parameters are learned; **hyperparameters** are chosen by you (or by a search): learning rate, batch size, number of layers, width, dropout rate, weight decay, warmup steps, and so on. Initialization is the starting point for the learned weights. If you initialize all weights to zero, neurons in a layer stay symmetric and learn the same thing. Modern practice uses random initialization scaled by layer size (Xavier/Glorot, He) so that signals neither vanish nor explode as they pass through many layers.

> **You should now be able to explain**
> - Why a neural network without nonlinear activations is still a linear model.
> - What a layer's weight matrix does to a batch of inputs, including shapes.
> - Why "a big enough network can approximate any function" is not a complete argument.
> - Why zero initialization is a bad idea.

---

## 3. How deep networks learn: backpropagation and optimizers

### 3.1 The training loop

For a batch of examples:

1. **Forward pass:** compute the model's predictions and intermediate activations.
2. **Loss:** compare predictions to targets.
3. **Backward pass (backpropagation):** compute the gradient of the loss with respect to every parameter.
4. **Optimizer step:** update each parameter using its gradient.
5. **Zero the gradients** and repeat on the next batch.

One pass over the whole training set is an **epoch**. One update on one batch is a **step** or **iteration**. Modern LLM pretraining often does a single epoch (or less) over a massive curated corpus, so "epoch" is less central than "tokens seen."

### 3.2 Backpropagation is the chain rule, organized efficiently

Consider one neuron with input `x`, weight `w`, bias `b`, sigmoid activation, and squared-error loss against target `y`:

```text
z = w*x + b
a = σ(z)
L = 0.5 * (a - y)^2
```

Suppose `x = 2`, `w = 0.5`, `b = 0`, `y = 1`. Then:

```text
z = 1
a = σ(1) = 0.7311
L = 0.5 * (0.7311 - 1)^2 = 0.0362
```

To know how `L` changes with `w`, multiply local derivatives along the path:

```text
dL/da = a - y = -0.2689
da/dz = a * (1 - a) = 0.1966
dz/dw = x = 2

dL/dw = (-0.2689) * (0.1966) * 2 = -0.1057
```

The derivative is negative, so increasing `w` would decrease the loss. With learning rate `η = 0.1`:

```text
w_new = 0.5 - 0.1 * (-0.1057) = 0.5106
```

That is gradient descent in one line. A real network has millions of such paths, but the principle is identical. **Backpropagation** is reverse-mode differentiation on the computational graph: it computes the gradient of one scalar loss with respect to all parameters in a single backward sweep, reusing intermediate results. Without that reuse, computing gradients for millions of parameters would be hopeless.

The key idea to remember: **the backward pass is not a separate learning algorithm. It is the chain rule applied from the output back to the inputs.**

### 3.3 Optimizers beyond plain SGD

Vanilla SGD can be slow and sensitive. The main improvements:

- **Momentum:** accumulate a moving average of past gradients, so the optimizer keeps moving through small bumps and noisy directions.
- **RMSProp / AdaGrad:** scale the step size per parameter based on the recent magnitude of gradients. Parameters with consistently large gradients get smaller effective steps.
- **Adam:** combines momentum (first moment) with per-parameter scaling (second moment) plus bias correction. It became the default for Transformers.
- **AdamW:** Adam with *decoupled* weight decay, so regularization is applied separately from the adaptive update. This is the standard optimizer in most LLM reports.
- **Learning-rate schedules:** usually a warmup (small steps at the start, when gradients are unstable) followed by decay (cosine, linear, or inverse-square-root), because large steps help early exploration and smaller steps help late convergence.
- **Gradient clipping:** cap the norm of the gradient so one bad batch cannot blow up the weights.

Learning rate is the single most important hyperparameter early on. Too high: loss diverges or oscillates. Too low: training crawls or gets stuck in a poor region. Batch size interacts with it: larger batches give less noisy gradient estimates and often allow larger learning rates, up to a point.

### 3.4 Why deep networks fail to train, and the fixes that became architecture

Very deep plain networks historically suffered from:

- **Vanishing gradients:** repeated multiplication by small numbers makes gradients shrink exponentially as they travel back through many layers.
- **Exploding gradients:** repeated multiplication by large numbers makes them blow up.
- **Bad conditioning:** different layers want to learn at very different rates.
- **Degradation:** adding layers can make training *worse*, even on the training set.

The fixes are now baked into almost every architecture:

| Fix | What it does | Where you meet it |
|---|---|---|
| **Residual connections** | Add the input of a block to its output: `y = x + F(x)`. If `F` learns nothing, the block is the identity. Gradients have a direct shortcut backward. | ResNet, every Transformer block |
| **Normalization** | Keep activations in a stable range. BatchNorm normalizes across the batch (classic CNNs); LayerNorm normalizes across features per token (Transformers); RMSNorm is a cheaper LayerNorm variant. | BatchNorm, LayerNorm, RMSNorm |
| **Better activations** | ReLU and smooth variants avoid sigmoid saturation for positive inputs. | AlexNet onward, GELU/SwiGLU in Transformers |
| **Careful initialization** | Scale random starting weights by fan-in/fan-out. | He/Xavier initialization |
| **Dropout** | Randomly zero a fraction of activations during training, forcing the network not to rely on any single unit. | AlexNet, Transformer MLP/attention |
| **Gradient clipping and warmup** | Prevent early instability. | Nearly all LLM pretraining |

These are not cosmetic details. **A modern architecture is largely a set of solutions to optimization problems.** When you read a new architecture paper, ask: does the new block train stably at scale, and if so, why? A beautiful idea that cannot be trained is not yet an architecture.

### 3.5 Overfitting and regularization in deep learning

Deep networks have enough parameters to memorize random labels. Nevertheless, with the right data and regularization they generalize well. Practical levers:

- **More data** is the most reliable regularizer.
- **Weight decay** penalizes large weights (L2 regularization); in AdamW it is decoupled from the gradient update.
- **Dropout** randomly zeroes activations during training, approximating an ensemble of subnetworks; it is disabled at inference.
- **Early stopping** uses the validation loss to decide when to stop.
- **Data augmentation** creates transformed copies of training examples (flips, crops, noise), encoding invariances you know are valid.
- **Label smoothing** softens one-hot targets, reducing overconfidence.

A useful mental model for LLM pretraining: a model with billions of parameters can memorize a lot, but it sees trillions of tokens, so most of what it learns must generalize. When fine-tuning on a small dataset (thousands of examples), overfitting and catastrophic forgetting become much bigger risks.

> **You should now be able to explain**
> - The five steps of a training loop.
> - What backpropagation computes and why it is efficient.
> - What a residual connection does to gradients and to the identity path.
> - Why normalization and careful initialization matter for deep stacks.
> - The difference between a parameter update and a hyperparameter choice.
> - Why "it can memorize the training set" is not an argument that it generalizes.

---

## 4. Data, evaluation, and the meaning of "state of the art"

Before we get to fancy architectures, here is the unglamorous part that determines whether any result is believable.

### 4.1 Splits and leakage

- Random splits work when examples are independent. They fail for time series (future leaking into past), for grouped data (same patient in train and test), and for near-duplicate web documents (a benchmark question appearing verbatim in pretraining data).
- **Contamination** is leakage at web scale. If a benchmark's test questions are on the public internet, a model pretrained on the web may have seen them. A low test loss or high accuracy can then reflect memorization, not reasoning. Papers that care about this use held-out, private, or newly constructed evaluations.
- **Distribution shift** means deployment data differs from training data. A model can be excellent on the test set and fail on a new hospital, language, country, or time period.

### 4.2 Benchmarks and leaderboards

Benchmarks are useful because they make progress comparable. They become dangerous when they become targets. Two recurring failure modes:

1. **Goodhart's law:** when a measure becomes a target, it ceases to be a good measure. Models can be tuned to benchmark quirks rather than the capability the benchmark was meant to measure.
2. **Aggregation hides trade-offs:** a single average score can hide that a model is much better at code and much worse at multilingual tasks. Always look at the per-task table, not just the bold average.

For LLM work, ask at least:

- What is the exact evaluation protocol (zero-shot, few-shot, chain-of-thought, majority vote)?
- Is the benchmark in the pretraining data? Is there a held-out variant?
- Are the baselines tuned equally? Are they given the same inference budget?
- What is the variance across seeds/runs? Is a 0.3-point gain meaningful?
- What does the benchmark *not* measure: factuality, safety, latency, cost, robustness to paraphrase?

The corpus pairs [Are Emergent Abilities of Large Language Models a Mirage?](papers/05_scaling_and_data/schaeffer-2023-mirage--2304.15004.pdf) with [Emergent Abilities of Large Language Models](papers/05_scaling_and_data/wei-2022-emergent-abilities--2206.07682.pdf) precisely because metric choice can create or erase the appearance of a phase transition. Read them together.

### 4.3 Ablations, baselines, and matched budgets

An **ablation** removes or changes one component to see whether it mattered. A good ablation is the difference between "we added a new block and the model got better" and "we added a new block, but the gain came from the extra parameters." For architecture work, the crucial comparisons are:

- **Iso-parameter:** same total parameters.
- **Iso-FLOPs:** same training/inference compute per token.
- **Iso-token:** same number of training tokens.
- **Iso-KV-bytes:** same inference memory for attention.
- **Iso-latency/throughput:** same wall-clock cost on the same hardware.

No single paper can match everything at once, but a credible paper tells you which budgets are matched and which are not.

### 4.4 The statistical minimum

Report more than one seed if the effect is small. Report confidence intervals or standard deviations when you can. Separate a large effect ("this changes the main metric by 10 points") from a small one that may be noise. Be suspicious of one-run wins at small scale, and of results that only appear at one hyperparameter setting.

> **You should now be able to explain**
> - How benchmark contamination happens and why it matters.
> - The difference between an iso-parameter and an iso-FLOPs comparison.
> - Why a leaderboard average can mislead.
> - Why "more samples" or "more parameters" often explains an apparent architectural gain.

---

## 5. Images and convolutional neural networks (CNNs)

### 5.1 An image is a tensor, and an MLP is a bad fit

A color image is a 3D array: height × width × channels (usually RGB, so 3 channels). A 224×224 image has 150,528 numbers. If you flatten it and feed it to a fully connected layer with 1,000 hidden units, that first layer alone has about 150 million parameters. Worse, the network has no idea that nearby pixels are related or that a cat in the top-left is the same kind of thing as a cat in the bottom-right.

Convolution fixes both problems by encoding two assumptions:

1. **Locality:** useful patterns are often local (edges, corners, textures).
2. **Translation equivariance:** the same pattern is useful wherever it appears, so the same detector should be reused across positions.

### 5.2 Convolution = a small filter sliding over the input

A **convolutional layer** has a set of small learnable filters (kernels). Each filter slides over the input, computes a dot product with the patch under it, and writes one number into an output **feature map**.

For a 2D input, a kernel of size `K × K`, stride `S`, and padding `P`, the output spatial size is:

```text
H_out = floor((H_in - K + 2P) / S) + 1
W_out = floor((W_in - K + 2P) / S) + 1
```

With multiple input and output channels, the weight tensor is `[C_out, C_in, K, K]`, and:

```text
output[o, i, j] = bias[o] + Σ_c Σ_u Σ_v weight[o, c, u, v] * input[c, i*S+u, j*S+v]
```

That looks dense, but the idea is simple: **each output channel is one learned pattern detector**. It produces a high value where its pattern appears.

A 1D example makes it concrete. Input `[1, 2, 3, 4]`, kernel `[1, 0, -1]`, stride 1, no padding:

```text
position 1: 1*1 + 2*0 + 3*(-1) = -2
position 2: 2*1 + 3*0 + 4*(-1) = -2
output: [-2, -2]
```

This kernel is essentially an edge detector: it fires when the value drops from left to right. In a real CNN, the kernel values are learned, not hand-set.

**Parameter sharing** is the big win: a 3×3 filter over 64 input channels and 128 output channels has `3*3*64*128 + 128 = 73,856` parameters, regardless of image size. An MLP would need a separate weight for every pixel position.

### 5.3 The pieces of a CNN

- **Channels:** after the first layer, the "depth" dimension of a feature map is the number of filters. Early channels might respond to edges/colors; later channels respond to textures and object parts.
- **Stride:** step size of the sliding filter. Stride 2 halves the spatial resolution. It is a form of downsampling.
- **Padding:** adding zeros around the border so the output does not shrink and edge pixels get enough context.
- **Pooling:** a fixed operation (usually max or average) over small windows. Max pooling keeps the strongest activation in each window, giving some invariance to small shifts. Modern CNNs often use strided convolutions instead, or no pooling in the final layers.
- **Receptive field:** the region of the original image a neuron can see. Each layer expands it: three 3×3 layers have a 7×7 receptive field. Deep stacks see large regions without ever needing a huge kernel.
- **1×1 convolution:** mixes channels at each position without mixing neighboring positions. It is a cheap channel-wise linear transformation and a standard building block.
- **Global average pooling:** average each channel over all spatial positions to get one number per channel before the classifier. It makes the classifier independent of input resolution.

A typical CNN is a hierarchy:

```text
image → [conv → nonlinearity → (norm) → pool] × several stages → global pool → linear classifier
```

### 5.4 The historical steps you will meet in the corpus

**LeNet (1998)** established the template: convolutional layers learn features, pooling reduces resolution, and the whole system is trained end-to-end by gradient descent. It was small by modern standards, but the design pattern is the same one used today.

**AlexNet (2012)** scaled the template up with ReLU, dropout, data augmentation, and training on GPUs across two GPUs on ImageNet. It crushed hand-engineered feature pipelines and is widely treated as the moment deep learning became the default for perception. The lesson was not only "CNNs work"; it was "large data + large models + GPUs + the right regularization, trained end-to-end, beats feature engineering."

**Batch normalization (2015)** normalized activations across a mini-batch, stabilizing training and allowing higher learning rates. It was crucial for very deep CNNs. In Transformers, LayerNorm/RMSNorm replaces it because sequence lengths and batch statistics make batch normalization awkward.

**ResNet (2015)** introduced residual connections to train networks with hundreds of layers. The block learns a *residual* `F(x)` and outputs `x + F(x)`. If the best thing for a layer is to do nothing, it can push `F` toward zero and pass `x` through unchanged. That made depth trainable and is arguably the most reused idea in modern AI: Transformers, diffusion U-Nets, and hybrid stacks all use residual paths.

### 5.5 What a CNN "sees," and where it stops

A CNN is good at local texture and shape, translation equivariance, and parameter efficiency on images. It is less natural for:

- **Global relationships:** connecting a pixel in the top-left to one in the bottom-right requires many layers or a very large receptive field.
- **Variable-size structured input:** images are grids, but text, graphs, and sequences are not.
- **Compositional reasoning:** "the small red cube to the left of the large blue sphere" is not just a texture.

The Vision Transformer (ViT) makes a different bet: cut the image into patches (for example 16×16), flatten each patch, linearly project it to a vector, add position embeddings, and run a standard Transformer encoder over the patch sequence. Attention lets every patch see every other patch from the first layer. ViT needs more data or stronger augmentation than a CNN to make up for the missing locality prior, but at scale it matches or beats CNNs. This is the first place where "the Transformer is a general-purpose sequence architecture" becomes concrete: **an image can be treated as a sequence of patches**.

> **You should now be able to explain**
> - Why a convolution has fewer parameters than a fully connected layer on the same image.
> - What a kernel, feature map, stride, padding, and receptive field are.
> - What a residual connection does and why it makes deep networks trainable.
> - Why ViT treats an image as a sequence and what it trades away relative to a CNN.

---

## 6. Sequences, recurrence, and the road to attention

### 6.1 Sequence models and the autoregressive factorization

Language is a sequence `x_1, x_2, ..., x_T`. A probabilistic language model factorizes the joint probability as:

```text
p(x_1, ..., x_T) = p(x_1) * p(x_2 | x_1) * p(x_3 | x_1, x_2) * ... * p(x_T | x_1, ..., x_{T-1})
```

This is **autoregression**: predict the next element given everything before it. It is exact for any sequence distribution. The modeling question is how to represent the conditioning context `x_1, ..., x_{t-1}` compactly.

### 6.2 Recurrent neural networks

A vanilla RNN reads one token at a time and maintains a hidden state `h_t`:

```text
h_t = tanh(W_x x_t + W_h h_{t-1} + b)
y_t = W_y h_t + b_y
```

`h_t` is a fixed-size summary of everything seen so far. The same weights `W_x`, `W_h` are reused at every step, so the number of parameters does not grow with sequence length.

Training uses **backpropagation through time (BPTT)**: unroll the recurrence over `T` steps and backpropagate through the unrolled graph. The gradient from a late step must pass through many multiplications by `W_h` and the derivative of `tanh`. If the relevant singular values are less than 1, gradients shrink exponentially (**vanishing gradients**); if greater than 1, they explode. In practice, a vanilla RNN struggles to learn dependencies more than a few dozen steps apart.

There is also a systems problem: the computation at step `t` depends on step `t-1`, so you cannot train across a long sequence in parallel in the way a Transformer can. You can parallelize across batch elements, but not across time.

### 6.3 LSTM and GRU: gates as memory control

The **Long Short-Term Memory (LSTM)** network adds a separate cell state `c_t` and three gates. In one common formulation:

```text
forget gate:  f_t = σ(W_f [h_{t-1}, x_t] + b_f)      # how much old memory to keep
input gate:   i_t = σ(W_i [h_{t-1}, x_t] + b_i)      # how much new candidate to write
candidate:    g_t = tanh(W_g [h_{t-1}, x_t] + b_g)   # what might be written
output gate:  o_t = σ(W_o [h_{t-1}, x_t] + b_o)      # how much memory to expose

cell state:   c_t = f_t ⊙ c_{t-1} + i_t ⊙ g_t
hidden state: h_t = o_t ⊙ tanh(c_t)
```

`⊙` means elementwise multiplication, and `σ` is the sigmoid. The intuition:

- The **cell state** is a conveyor belt. If `f_t ≈ 1` and `i_t ≈ 0`, information can persist unchanged for many steps.
- The **forget gate** can erase old information.
- The **input gate** decides when and how much to write.
- The **output gate** decides how much of the memory to reveal to the rest of the network.

This gating is why LSTMs can learn longer dependencies than vanilla RNNs. The GRU is a simpler variant with two gates (reset and update) and no separate cell state. LSTMs and GRUs powered sequence models for years, and gating ideas reappear in modern linear-attention and state-space architectures.

### 6.4 Seq2seq and the bottleneck

In **sequence-to-sequence (seq2seq)** learning, an encoder RNN reads the source sequence and compresses it into a final hidden state. A decoder RNN starts from that state and generates the target sequence, one token at a time. This is the architecture behind pre-Transformer machine translation.

The problem is obvious once stated: **the entire source sequence must fit through one fixed-size vector**. For short sentences it works; for long paragraphs, information is lost. The fix was **attention**: at each decoder step, let the decoder look back at *all* encoder hidden states and compute a weighted average, with weights determined by how relevant each encoder state is to the current decoder state. The decoder no longer relies on one summary vector; it can retrieve the part of the source it needs.

That idea — content-based, dynamic retrieval from a set of vectors — is the direct ancestor of Transformer attention. The Transformer paper removed the RNN entirely and made attention the primary mechanism.

> **You should now be able to explain**
> - Why a language model is an autoregressive next-token predictor.
> - Why vanilla RNNs suffer from vanishing gradients and sequential training.
> - What the gates of an LSTM control, in plain language.
> - What the encoder-decoder bottleneck is and how attention fixes it.

---

## 7. Tokens, embeddings, and how a language model predicts the next token

This module connects text to the numeric machinery in Modules 2-3. If you understand this module and Module 8, most LLM papers become far less mysterious.

### 7.1 Tokenization: text becomes integers

Neural networks need numbers, so text is split into **tokens** and each token is mapped to an integer ID in a fixed **vocabulary**.

Why not words? A word-level vocabulary needs a huge list, and any unseen word becomes an unknown token. Why not characters? Character sequences are very long and force the model to learn spelling and word boundaries from scratch. Modern LLMs use **subword tokenization**, most commonly **Byte-Pair Encoding (BPE)** or a variant.

BPE starts with characters or bytes and repeatedly merges the most frequent adjacent pair into a new token. A toy illustration:

```text
Corpus words: low, lower, newest, widest
Start with characters: l o w, l o w e r, n e w e s t, w i d e s t
Frequent pair "l o" may merge to "lo"
Frequent pair "lo w" may merge to "low"
...
Final vocabulary might contain: low, lower, new, est, wide, st, ...
```

The exact merges depend on the corpus. Common words become one token; rare words are split into known subwords; arbitrary byte sequences can still be represented (byte-level BPE). This is why `tokenization` is not `word splitting`: "unbelievable" might be `un`, `believ`, `able` or `un`, `bel`, `ievable`, depending on the tokenizer. Code, numbers, and non-Latin scripts can tokenize inefficiently, which is why tokenizer design is an architecture-adjacent research topic.

Special tokens are added for control: beginning/end of sequence, padding, separators, chat roles, and tool-call markers. The **context window** is the maximum number of tokens the model can attend to at once.

A token ID by itself has no meaning. It is just an index.

### 7.2 Embeddings: an ID becomes a vector

The **embedding matrix** `E` has shape `[V, d]`: one row of `d` numbers for each vocabulary item. To embed token ID `i`, you look up row `E[i]`. This is equivalent to multiplying a one-hot vector by `E`, but implemented as a cheap table lookup.

```text
token ID 1234  →  E[1234] = [0.12, -0.04, ..., 0.31]   (d numbers)
a sequence of T IDs → matrix of shape [T, d]
a batch of B sequences → tensor of shape [B, T, d]
```

These vectors are learned. Tokens used in similar contexts end up with similar vectors, so directions in the space often correspond to semantic or syntactic properties. "King" and "queen" may be close; "cat" and "kitten" may be close. But an embedding is not a dictionary definition; it is a learned summary of how the token is used.

If the same matrix is reused as the final output projection, the model is said to use **tied embeddings**. This saves parameters and is common in LLMs.

**Where does order come from?** If you just average or attend over a set of token embeddings, the model has no way to know whether "dog bites man" or "man bites dog" was the input. You must inject position: learned absolute position embeddings, fixed sinusoidal embeddings, or relative schemes such as RoPE and ALiBi. We will return to this in Module 8.

### 7.3 From hidden vector to next-token probabilities

After the Transformer stack, each position `t` has a hidden vector `h_t` of dimension `d`. The **LM head** multiplies it by a matrix `W_out` of shape `[d, V]` (plus a bias, optionally) to produce `V` scores called **logits**:

```text
logits_t = h_t W_out            # shape [V]
p_t = softmax(logits_t)         # shape [V], nonnegative, sums to 1
softmax(z)_i = exp(z_i) / Σ_j exp(z_j)
```

The result `p_t` is a probability distribution over the next token. Training compares this distribution to the actual next token using cross-entropy.

**The one-position shift matters.** If the input is `[x_1, x_2, x_3]`, then:

```text
hidden at position 1 predicts x_2
hidden at position 2 predicts x_3
hidden at position 3 predicts x_4
```

The target sequence is the input shifted left by one token. This is why next-token prediction is self-supervised: any text provides its own labels. No human annotation is needed.

### 7.4 A tiny probability table

Suppose the context is "The cat sat on the" and the model's top five next-token probabilities are:

| token | probability |
|---|---:|
| mat | 0.50 |
| floor | 0.20 |
| sofa | 0.15 |
| roof | 0.10 |
| banana | 0.05 |

The cross-entropy loss for the true next token "mat" is `-log(0.50) = 0.693`. If the model had put 0.99 on "mat", the loss would be `0.01`. If it had put 0.001 on "mat", the loss would be `6.9`. Training pushes probability mass toward the tokens that actually appear in the data.

**Perplexity** for this single prediction would be `exp(0.693) = 2.0`, which you can read as "the model's uncertainty is roughly equivalent to choosing among two equally likely tokens." Perplexity over a corpus is the exponential of the average NLL.

### 7.5 How to turn probabilities into generated text

At inference time, the model gives a distribution over the next token. Several decoding strategies:

- **Greedy decoding:** always choose the highest-probability token. Fast and deterministic, often repetitive or bland.
- **Temperature sampling:** divide the logits by a temperature `τ` before softmax. `τ < 1` sharpens the distribution (more conservative); `τ > 1` flattens it (more random). `τ → 0` approaches greedy.
- **Top-k sampling:** keep only the `k` most likely tokens, renormalize, and sample. Prevents extremely unlikely tokens from being chosen.
- **Top-p (nucleus) sampling:** keep the smallest set of tokens whose cumulative probability exceeds `p` (for example 0.9), then sample. The cutoff adapts to how peaked the distribution is.
- **Beam search:** keep several partial sequences and expand the most promising ones. Useful when there is a well-defined correct output; less so for open-ended chat.
- **Speculative decoding:** a small draft model proposes several tokens; the large model verifies them in one pass. This can speed up generation without changing the output distribution (if done correctly).

Crucially, the model does not "know" the answer and then write it. It computes a distribution for the next token, samples or selects one, appends it to the context, and repeats. **Reasoning, planning, and tool use are things that can emerge from this loop or be trained into it; they are not separate modules bolted onto the base model by default.**

### 7.6 How this explains fine-tuning

A pretrained LLM is a next-token predictor. **Supervised fine-tuning (SFT)** simply continues next-token training on `(instruction, response)` pairs: the loss is still cross-entropy on the response tokens, but now the data distribution is the assistant's responses rather than raw web text. **Parameter-efficient fine-tuning** methods such as LoRA train a small low-rank update instead of all weights, making this affordable. We will cover those in Module 10.

> **You should now be able to explain**
> - Why tokenization is a design choice, not a neutral preprocessing step.
> - What the embedding matrix does and why position must be injected separately.
> - How a hidden vector becomes a probability distribution over the next token.
> - Why next-token prediction is self-supervised.
> - The difference between greedy decoding, temperature sampling, and top-p sampling.
> - Why SFT is still next-token prediction, just on a different dataset.

---

## 8. Attention and the Transformer

This is the conceptual center of the corpus. Read this module twice if needed. The goal is not to memorize every matrix shape; it is to be able to answer: **what information moves where, and at what cost?**

### 8.1 The core intuition: a learned, soft dictionary lookup

Imagine each token carrying three vectors:

- a **query** `q`: "what information am I looking for?"
- a **key** `k`: "what kind of information do I contain?"
- a **value** `v`: "what information do I actually pass on?"

For token `i`, compare its query with every allowed token's key using a dot product. A large dot product means "this key matches my query." Normalize the scores with softmax to get weights that sum to 1, then take a weighted average of the values. That weighted average is the new representation for token `i`.

Unlike a hard dictionary lookup (one exact key), attention is a **soft lookup**: every allowed token contributes a little, with weights determined by content. The weights are computed dynamically for every input; they are not fixed parameters. This is what lets the model route information differently for "The animal didn't cross the street because it was too tired" versus "because it was too wide."

### 8.2 Scaled dot-product attention

For a sequence of `T` token vectors stacked into matrices `Q`, `K`, `V` (each shape `[T, d_k]` for one head):

```text
scores = Q K^T / sqrt(d_k)        # shape [T, T]
scores = scores + mask             # causal mask: future positions get -infinity
weights = softmax(scores, dim=-1)  # each row sums to 1
output = weights V                 # shape [T, d_k]
```

Why divide by `sqrt(d_k)`? A dot product of two random `d_k`-dimensional vectors has variance proportional to `d_k`. Without scaling, large logits make softmax saturate, gradients vanish, and training is unstable. The `1/sqrt(d_k)` keeps the variance roughly constant as head dimension grows.

Why the mask? In a **causal decoder**, token `t` must not see tokens after `t`, because those tokens will not exist when the model is generating. Setting future scores to `-infinity` before softmax gives them exactly zero weight. In an **encoder** such as BERT, the mask is removed so every token can see every other token (bidirectional).

A tiny example. Suppose two tokens, `d_k = 2`:

```text
q1 = [1, 0]   q2 = [0, 1]
k1 = [1, 0]   k2 = [0, 1]
v1 = [1, 0]   v2 = [0, 1]
```

With a causal mask and scale `sqrt(2) ≈ 1.414`:

- Token 1 can only see token 1: score `q1·k1/1.414 = 0.707`; softmax over one element is 1; output is `v1 = [1, 0]`.
- Token 2 can see tokens 1 and 2: scores `[q2·k1/1.414, q2·k2/1.414] = [0, 0.707]`; softmax gives approximately `[0.331, 0.669]`; output is `0.331*v1 + 0.669*v2 ≈ [0.331, 0.669]`.

Token 2 mostly copied token 2's value, but mixed in some of token 1. With learned `W_Q`, `W_K`, `W_V`, the model learns which comparisons and which values are useful for the task.

### 8.3 Multi-head attention

One attention operation can only compute one kind of relationship at a time. **Multi-head attention** runs `h` attention heads in parallel with separate smaller projections:

```text
d_head = d_model / h

for each head i:
    Q_i = X W_Q_i, K_i = X W_K_i, V_i = X W_V_i     # each [T, d_head]
    head_i = Attention(Q_i, K_i, V_i)               # [T, d_head]

output = Concat(head_1, ..., head_h) W_O            # [T, d_model]
```

Different heads can specialize: one may attend to the previous token, one to matching brackets, one to the subject of a sentence, one to a repeated name. The head outputs are concatenated and mixed by `W_O` so the rest of the network sees a combined result. In modern LLMs, attention heads are the main mechanism for moving information between positions; the feed-forward network then processes each position independently.

### 8.4 The Transformer block

A decoder-only Transformer is a stack of identical-shaped blocks. In modern **pre-norm** form, one block is:

```text
x = x + MultiHeadAttention(LayerNorm(x))       # token mixing
x = x + FeedForward(LayerNorm(x))              # per-token transformation
```

Two things to notice:

1. **Residual connections around both sublayers.** Each sublayer only needs to learn a *correction* to the current representation. This is the ResNet idea applied to attention and feed-forward networks.
2. **Normalization before the sublayer** (pre-norm) is standard in modern LLMs because it trains more stably at depth than the original post-norm. RMSNorm is a cheaper normalization that omits mean-centering and learns a scale.

The **feed-forward network (FFN)** is applied identically to each position. A standard form is:

```text
FFN(x) = W_2 * activation(W_1 x + b_1) + b_2
```

A modern **SwiGLU** FFN uses a gated variant:

```text
FFN(x) = W_down ( SiLU(W_gate x) ⊙ (W_up x) )
```

It expands the dimension (often by 8/3 or 4), applies a nonlinearity, and projects back. The FFN holds a large share of the model's parameters and is often described as storing factual and pattern knowledge; attention is the communication channel, the FFN is the per-token computation. This division is a useful approximation, not an absolute law.

The original Transformer kept the encoder and decoder as separate stacks. Modern LLMs are usually **decoder-only**: one stack with a causal mask, next-token prediction, and no encoder. BERT is **encoder-only** with masked language modeling (predict randomly masked tokens using both sides). T5 is **encoder-decoder** and recasts every task as text-to-text. All three are in the corpus.

### 8.5 Positional information

Without position information, attention is permutation-equivariant: shuffle the tokens and the outputs shuffle with them, with no awareness of order. Three main approaches:

- **Learned absolute positions:** add a learned vector for position 1, 2, ..., up to the maximum trained length. Simple, but does not naturally extrapolate beyond the trained length.
- **Sinusoidal positions:** fixed waves of different frequencies added to embeddings (the original Transformer). Also not naturally length-extrapolating beyond training.
- **RoPE (Rotary Position Embedding):** rotate the query and key vectors by an angle proportional to their position. When you take a dot product of a rotated query and rotated key, the result depends on their *relative* position. This gives relative-position behavior without explicit relative-position tables and is now the default in most open LLMs. It still needs care to extrapolate far beyond the trained context.
- **ALiBi:** add a fixed negative bias to attention scores proportional to distance, so nearby tokens are favored. It extrapolates to longer sequences more gracefully in some settings.

Position is not a minor detail: long-context behavior, copying, and extrapolation all depend on it. [RoFormer](papers/03_attention_and_architecture_atoms/su-2021-rope--2104.09864.pdf) and [ALiBi](papers/03_attention_and_architecture_atoms/press-2021-alibi--2108.12409.pdf) are the two papers to read for the main alternatives.

### 8.6 Training is parallel; generation is sequential

During training, the entire token sequence is known. The model computes all positions in parallel, and position `t` predicts token `t+1`. This is called **teacher forcing**: the input at step `t+1` is the true token, not the model's previous guess. All next-token losses can be computed at once, which is why Transformers train efficiently on GPUs.

During generation, the model must produce tokens one at a time. It starts with a prompt, predicts token `T+1`, appends it, predicts `T+2`, and so on. The mismatch between training on true prefixes and generating from possibly wrong prefixes is called **exposure bias**; it is one reason generated text can drift after an early mistake.

### 8.7 The KV cache: why long generation gets expensive

At each generation step, the new token's query must attend to the keys and values of all previous tokens. Recomputing those keys and values from scratch every step would be wasteful. So inference systems store them in a **KV cache**:

```text
step 1: compute K_1, V_1; cache them; compute attention for token 1
step 2: compute K_2, V_2; append to cache; query token 2 attends to K_1..K_2
...
step t: query token t attends to cached K_1..K_t; append K_t, V_t
```

For a model with `L` layers, `n_kv_heads` key/value heads per layer, head dimension `d_head`, `T` cached tokens, and `b` bytes per number (2 for fp16/bf16), the KV cache size is roughly:

```text
KV bytes ≈ 2 * L * n_kv_heads * d_head * T * b
```

Two consequences:

1. **KV cache grows linearly with context length and batch size.** For long-context or many-user serving, it can exceed the model weights' memory.
2. **Key/value head count matters.** Multi-head attention caches one K and V per query head. **Multi-query attention (MQA)** shares one K/V across all query heads. **Grouped-query attention (GQA)** shares one K/V within a group of query heads; it is the standard quality/efficiency compromise in modern LLMs.

**Multi-head latent attention (MLA)**, introduced in DeepSeek-V2, compresses keys and values into a low-dimensional latent vector and caches that instead. At inference it projects back up as needed. This is a different compression axis: instead of sharing heads, it learns a compact latent representation of the KV content.

### 8.8 Why attention is expensive, and the efficiency family

Self-attention builds a `T × T` score matrix. For `T = 8,192`, that is 67 million entries per head per layer; for `T = 1M`, it is a trillion entries if materialized. Even when compute is affordable, moving that matrix to and from GPU memory is expensive.

The main responses:

- **FlashAttention:** an exact attention algorithm that tiles the computation and fuses operations in fast on-chip memory (SRAM), never materializing the full `T × T` matrix. It does not approximate attention; it computes the same result with better memory traffic. FlashAttention-2 improves work partitioning and parallelism; FlashAttention-3/4 target newer GPU generations and asynchronous hardware features.
- **Sparse attention:** only let each token attend to a subset of positions (local window, selected tokens, block-sparse pattern, or a compressed summary). This reduces cost but can hurt exact recall. Native Sparse Attention (NSA) combines compressed, selected, and sliding-window branches and is designed to be trainable end-to-end, not applied only at inference.
- **Sliding-window attention + attention sinks:** keep recent tokens plus a few initial "sink" tokens. StreamingLLM showed that a few first tokens absorb a large amount of attention mass and keep streaming generation stable, even when the model was not trained for it.
- **Linear attention and state-space models:** change the attention computation so the cost grows linearly with sequence length and the model keeps a fixed-size recurrent state. Module 9 covers these in detail.
- **Mixture-of-experts:** reduces per-token computation in the FFN, not in attention. Module 9.

### 8.9 A full shape walkthrough

Let us trace one batch through a simplified decoder block so the tensor shapes feel concrete. Take:

```text
B = 2 sequences
T = 8 tokens
d_model = 768
h = 12 heads
d_head = 768 / 12 = 64
FFN hidden size d_ff = 3072
```

1. **Token IDs:** shape `[B, T] = [2, 8]`.
2. **Embedding lookup:** `[B, T, d_model] = [2, 8, 768]`.
3. **Q, K, V projections:** each `X W_Q`, `X W_K`, `X W_V` gives `[B, T, 768]`. Reshape to `[B, h, T, 64] = [2, 12, 8, 64]`.
4. **Attention scores per head:** `Q K^T / sqrt(64)` gives `[B, h, T, T] = [2, 12, 8, 8]`. Apply causal mask and softmax over the last dimension.
5. **Weighted values:** scores `[2, 12, 8, 8]` times `V [2, 12, 8, 64]` gives `[2, 12, 8, 64]`.
6. **Concatenate heads:** reshape back to `[2, 8, 768]`; multiply by `W_O [768, 768]`; add residual.
7. **FFN:** `[2, 8, 768] → [2, 8, 3072] → [2, 8, 768]` for a standard 2-matrix FFN (or three matrices for SwiGLU); add residual.
8. **Stack `L` such blocks.** The output is still `[2, 8, 768]`.
9. **LM head:** `[2, 8, 768]` times `[768, V]` gives `[2, 8, V]`. Each position now has a distribution over the vocabulary.
10. **Loss:** compare positions `0..T-2` against target tokens `1..T-1`.

Parameter count per block (ignoring biases and norms) with SwiGLU:

```text
Q/K/V/O projections: 4 * d_model^2 = 4 * 768^2  ≈ 2.36M
SwiGLU FFN:          3 * d_model * d_ff = 3 * 768 * 3072 ≈ 7.08M
total per block:     ≈ 9.44M
12 blocks:           ≈ 113M
embedding (V=50k):   50,000 * 768 = 38.4M
```

That is why model size is dominated by depth × width² and by the vocabulary embedding matrix. Recent LLMs use much larger `d_model` (4,096-16,384+), dozens to hundreds of layers, and much larger FFN widths.

### 8.10 What the model "knows" at different time scales

| Store | What it holds | Updated when | Cost |
|---|---|---|---|
| **Weights** | General knowledge and skills learned from pretraining/post-training | During training | Fixed at inference |
| **Context window** | The current prompt, conversation, retrieved documents, tool output | Every request | Grows with tokens; limited |
| **KV cache** | Keys/values for tokens already processed in this generation | During one generation | Grows with context; discarded after |
| **External memory** | Vector database, files, skill libraries | By the agent/harness | Retrieval and write policies |

A lot of confusion disappears when you ask: **is this paper changing the weights, the context, the cache, or the external memory?**

> **You should now be able to explain**
> - What queries, keys, and values mean, and why attention is a soft dictionary lookup.
> - Why we divide by `sqrt(d_k)` and apply a causal mask.
> - What multi-head attention adds over a single head.
> - What residual connections and pre-normalization do in a Transformer block.
> - Why training can be parallel over tokens but generation cannot.
> - What the KV cache stores, why it grows, and how GQA/MLA reduce it.
> - Why FlashAttention is exact while sparse attention is approximate.
> - The difference between a model's weights, its context, its KV cache, and external memory.

---

## 9. Beyond the vanilla Transformer: modern architecture choices

After Module 8, you know the baseline: a stack of blocks with causal attention, an FFN, residual connections, normalization, and RoPE. This module is about the main ways that baseline is being modified in the corpus. Almost every 2025-2026 "new architecture" is a combination of these levers.

### 9.1 The four costs people are trying to fix

1. **Attention is quadratic in sequence length** and the KV cache grows with context.
2. **Dense FFNs spend compute on every parameter for every token**, even though only a small part of the model is useful for a given token.
3. **Weights are fixed at inference.** The model cannot easily learn from a new interaction unless you update weights or put something in the context.
4. **Training and serving are coupled to hardware.** An operation that looks cheap in FLOPs can be slow because of memory movement, kernel launches, or communication between GPUs.

### 9.2 Mixture-of-Experts (MoE): more parameters, not more compute per token

A dense Transformer uses the same FFN for every token. A **mixture-of-experts** layer replaces that FFN with `N` expert FFNs plus a **router**:

```text
g(x) = TopK(softmax(R(x)))          # choose k experts for this token
y = Σ_{i in TopK} g_i(x) * Expert_i(x)
```

Only the selected experts compute. If there are 64 experts and top-2 routing, each token uses 2/64 of the expert parameters. So:

- **Total parameters** (memory) can be enormous.
- **Active parameters per token** (compute) stay modest.
- A model labeled "1T total / 32B active" has 1 trillion parameters stored, but each token passes through only 32 billion worth of computation.

This is the key distinction. MoE does **not** make attention cheaper; the attention layers are still shared and still scale with context. It makes the *capacity* of the model larger at a given per-token FFN compute.

The engineering problems:

- **Load balancing:** if the router sends most tokens to a few experts, those experts become bottlenecks and the others never train. Training adds auxiliary losses or uses bias-based balancing to spread tokens.
- **Expert parallelism:** experts must be distributed across GPUs, so tokens may need to be sent over the network to reach their assigned expert. Communication can dominate.
- **Routing stability:** small changes in router logits can change which experts a token uses, which can make training unstable at scale.
- **Utilization:** dropped tokens or padding waste capacity if an expert's buffer is full.

Variants you will meet:

- **Switch Transformer:** top-1 routing, simplified and scaled to trillion parameters; showed the basic recipe works.
- **DeepSeekMoE:** fine-grained experts (smaller experts, more of them) plus a few **shared experts** that every token uses. Shared experts capture common knowledge; routed experts specialize. This became a template for efficient open MoE models.
- **Mixtral:** top-2 routing over 8 experts in an open model, popularized sparse MoE outside the largest labs.
- **Kimi K2 / K3 and other 2025-2026 models:** large total-parameter MoEs with 32B or fewer active parameters per token. K2 reports a 1T-total/32B-active model; K3 reports 2.8T total with 104B active and a "Stable LatentMoE" routing 16 of 896 experts.

**Intuition:** a dense model is a generalist who does every task with their whole brain. An MoE is a large hospital: the same front desk (attention) sees every patient, but only the relevant specialists (experts) are called. If the triage is bad, the hospital is inefficient.

### 9.3 Linear attention and state-space models: a running summary instead of rereading everything

Recall standard attention:

```text
output_t = Σ_{j≤t} softmax(q_t · k_j) * v_j
```

To compute this at position `t`, you need all previous keys and values. The attention weights depend on the current query, so you cannot summarize them into one fixed state exactly.

Linear attention replaces the softmax kernel with a feature map `φ` and uses associativity:

```text
output_t = φ(q_t)^T * Σ_{j≤t} φ(k_j) v_j^T
                 = φ(q_t)^T * S_t
```

The inner sum `S_t = Σ_{j≤t} φ(k_j) v_j^T` is a matrix state that can be updated one token at a time:

```text
S_t = S_{t-1} + φ(k_t) v_t^T
```

This changes the cost from `O(T^2 d)` to `O(T d^2)` and gives constant-memory recurrent inference. But the state has a fixed size, so it must compress the entire past. Exact recall of a specific earlier token becomes hard. The model learns what to store through `φ`, but no fixed-size state can preserve arbitrary long sequences perfectly.

**State-space models (SSMs)** are a related family. A continuous-time linear SSM describes a hidden state `h(t)`:

```text
h'(t) = A h(t) + B x(t)
y(t)  = C h(t)
```

Discretized, it becomes a recurrence like:

```text
h_t = Ā h_{t-1} + B̄ x_t
y_t = C h_t
```

**Mamba** makes the transition parameters input-dependent ("selective"): the model can choose to remember or ignore different inputs over time. It also uses a hardware-efficient parallel scan during training, so despite being recurrent at inference, it is not forced to train one token at a time. **Mamba-2** introduces structured state-space duality, connecting the recurrence to an attention-like matrix form that maps better onto modern matrix multiplication units.

The trade-off is fundamental:

| | Full attention | Linear attention / SSM |
|---|---|---|
| Training cost | Quadratic in `T` | Roughly linear in `T` |
| Inference state | KV cache grows with `T` | Fixed-size recurrent state |
| Exact recall of arbitrary past tokens | Strong | Limited by state size |
| In-context copying / induction | Natural | Harder, often needs help |
| Parallel training | Natural | Requires scan/structured algorithms |

This is why pure linear-attention or pure SSM language models have not simply replaced attention. The strongest 2024-2026 results are **hybrids**: most layers are cheap recurrent/linear, and a few full-attention layers handle exact recall and in-context copying.

### 9.4 Gated recurrence, linear-attention families, and hybrids

A quick map of the alternatives:

- **RWKV** and **RetNet** are attempts to get Transformer-like parallel training with RNN-like constant-memory inference. They are important precursors to current hybrid designs.
- **xLSTM** modernizes the LSTM with exponential gating, matrix memory, and a parallelizable variant, arguing that gated recurrence can compete with Transformers at scale.
- **Gated DeltaNet / Kimi Delta Attention** are newer linear-attention variants with finer-grained gating and delta-rule updates. They aim to make the fixed-size state more expressive and more controllable.
- **Jamba** interleaves Mamba and attention layers and adds MoE. It is a clear early example of the hybrid recipe: cheap state-space layers for most positions, attention for the parts that need exact retrieval.
- **Kimi Linear** argues that a carefully designed hybrid linear-attention architecture can match full attention under matched short-context, long-context, and RL-scaling comparisons. It is a 2025 claim to examine critically, not a settled consensus.
- **Qwen3.8-Next** uses a 3:1 layerwise hybrid: three Gated DeltaNet layers for every one full-attention layer; at continued pretraining it replaces the full-attention layers with sparse attention. This is a compact picture of where architecture is going: *cheap token mixing most of the time, expensive exact attention where it matters, sparse attention for long context.*
- **DeepSeek-V4** combines two compressed sparse attention variants ("Compressed Sparse Attention" and "Heavily Compressed Attention"), hyper-connections, and MoE.
- **Kimi K3** combines Kimi Delta Attention, attention-based residual connections across depth, and a latent MoE.

**Small architectural improvements that show up repeatedly:**

- **Gating:** multiply attention outputs or FFN branches by a learned sigmoid gate, so the model can choose how much of a sublayer to use. Gated attention is a cheap win for stability and quality.
- **Residual topology:** instead of one residual stream, use several branches with learned gates. DeepSeek-V4's hyper-connections and Kimi K3's attention residuals are examples.
- **Sparse attention at continued pretraining:** a model can be trained mostly with dense attention, then have some layers replaced by sparse attention to extend context and reduce cost.
- **Test-time memory:** Titans adds a neural long-term memory module updated at test time based on surprise, alongside short-term attention. This is an attempt to make memory an architectural component, not just a longer context window.
- **Byte-level / dynamic tokenization:** Byte Latent Transformer (BLT) groups bytes into patches whose size depends on content entropy, rather than using a fixed tokenizer. This challenges a 15-year-old preprocessing assumption.

### 9.5 Conditional memory: a second sparsity axis

[Conditional Memory via Scalable Lookup](papers/13_frontier_2025_2026/cheng-2026-conditional-memory--2601.07372.pdf) makes an argument worth understanding even if you never use it: Transformers have no native primitive for *lookup*, so they simulate factual retrieval through computation. MoE gives conditional **computation** (choose experts). It does not give conditional **memory** (look up a stored association in O(1)).

The proposal, called **Engram**, is a modern n-gram embedding table addressed by token sequences, with an O(1) lookup. The authors formulate a "sparsity allocation" problem: how much capacity should go to MoE computation versus static memory? They report a U-shaped scaling law and gains at iso-parameter, iso-FLOPs comparison. The details are new and need replication, but the conceptual move is clear:

- **Parameters** store slow, distributed knowledge in weights.
- **MoE** allocates computation sparsely.
- **Lookup memory** allocates *storage* sparsely and addresses it directly.
- **KV cache / test-time memory** stores information from the current context or interaction.

Four different kinds of memory. Most architecture papers conflate at least two of them.

### 9.6 A comparison table for the main token-mixing families

| Mechanism | Training cost | Inference state | Main strength | Main weakness | Local examples |
|---|---|---|---|---|---|
| Full attention | `O(T^2 d)` | KV cache grows with `T` | Exact content-based recall, in-context learning | Cost at long context | Transformer, GQA, MLA |
| Sparse / compressed attention | Sub-quadratic | Compressed or selected cache | Cheaper long context | Recall can degrade; complex kernels | NSA, DeepSeek-V4 sparse attention |
| Linear attention | `O(T d^2)` | Fixed state | Cheap streaming inference | Fixed state loses exact recall | Transformers are RNNs, Kimi Linear, Qwen3.8 |
| State-space model (Mamba) | Roughly linear | Fixed recurrent state | Long-sequence efficiency, smooth memory | Content-based recall weaker than attention | Mamba, Mamba-2, Jamba |
| Gated recurrence (xLSTM, RWKV, RetNet) | Roughly linear | Fixed state | Parallelizable training + cheap inference | Same fixed-state limits | xLSTM, RWKV, RetNet |
| Hybrid (attention + cheap layers) | Between the two | Small KV cache + recurrent state | Best practical trade-off so far | Design complexity, many knobs | Jamba, Kimi Linear, Qwen3.8, DeepSeek-V4 |
| MoE (capacity, not token mixing) | Sparse per-token FFN | Expert parameters | More capacity at lower active compute | Routing, communication, load balance | Switch, DeepSeekMoE, Kimi K2/K3 |

**How to think about a new proposal.** Do not ask only "is this more expressive?" Ask:

1. What is the state size, and what does the state cost at inference?
2. What exactly can the model retrieve, copy, or remember that the baseline cannot?
3. At matched total parameters, active parameters, tokens, and KV bytes, does it still win?
4. Does the advantage survive post-training and long-context evaluation?
5. Is there a real kernel, or only a PyTorch reference implementation that materializes giant matrices?

> **You should now be able to explain**
> - Why MoE increases total parameters without increasing active computation per token.
> - Why linear attention can be viewed as an RNN with a matrix state, and what it loses.
> - What Mamba's "selectivity" means and why it is not just a faster Transformer.
> - Why 2025-2026 frontier models are hybrids rather than pure attention or pure recurrence.
> - What "conditional memory" adds beyond MoE, and why lookup is different from computation.

---

## 10. How LLMs are actually trained

A base language model is not "trained once." It goes through a pipeline of stages, each with a different objective and data distribution. Understanding this pipeline is essential for reading model reports and alignment papers.

### 10.1 Pretraining: next-token prediction at scale

The base model is trained on a very large corpus of text (and often code, math, and multimodal tokens):

```text
raw data → extract text → deduplicate → filter quality → remove benchmark contamination
         → mix domains → tokenize → pack into sequences → train next-token predictor
```

Key ingredients:

- **Data quality and mixture.** Web crawls are noisy, duplicated, and full of boilerplate. Deduplication and quality filtering matter as much as model size. The Pile assembled diverse sources with provenance; FineWeb systematically ablated filtering choices on Common Crawl; "Textbooks Are All You Need" showed synthetic, textbook-like data could help small models learn code and reasoning.
- **Objective.** Standard causal language modeling: predict the next token, cross-entropy loss, averaged over tokens. Some models add multi-token prediction, fill-in-the-middle, or other auxiliary objectives, but next-token prediction is the backbone.
- **Optimization.** AdamW or newer optimizers such as Muon; warmup plus learning-rate decay; gradient clipping; mixed precision (bf16/fp16); large global batch sizes; careful initialization and normalization.
- **Distributed training.** Models do not fit on one GPU. **Data parallelism** replicates the model and splits batches; **tensor parallelism** splits individual matrix operations across devices; **pipeline parallelism** splits layers across stages; **expert parallelism** distributes MoE experts; **ZeRO/FSDP** shards optimizer states, gradients, and parameters. Communication overhead is often the real limit on scaling.
- **Training tokens.** Modern frontier models are trained on trillions to tens of trillions of tokens (for example, DeepSeek-V4 reports 32T+ tokens; Llama 3 reports 15T). Training often sees each token roughly once, with some repeated high-quality data.

A useful rough compute estimate for a dense Transformer is:

```text
training FLOPs ≈ 6 * N * D
```

where `N` is the number of parameters and `D` is the number of training tokens. The factor 6 comes roughly from 2 FLOPs per parameter per token in the forward pass and 4 in the backward pass. MoE changes the "active parameter" part of this accounting; attention adds terms that depend on sequence length.

### 10.2 Scaling laws: what happens when you make it bigger

**Kaplan et al. (2020)** found that language-model loss falls as a smooth power law in model size, data size, and compute, over many orders of magnitude, when architecture and optimizer are held fixed. This made scaling predictable: run small experiments, extrapolate, and decide how to spend a compute budget.

**Chinchilla (2022)** corrected the allocation. The earlier recipes were training models that were too large for the number of tokens they saw. For a fixed training compute budget, parameters and training tokens should scale roughly in proportion, and many models should be smaller and trained on more tokens. The rough compute-optimal rule of thumb is about **20 training tokens per parameter** (e.g., a 70B model on ~1.4T tokens), though this is a frontier, not a law.

There is a subtlety that matters for reading modern reports: **compute-optimal for training is not necessarily optimal for deployment.** A smaller model trained on far more tokens than Chinchilla-optimal may cost more to train but much less to serve. Modern open models are often deliberately "overtrained" relative to the Chinchilla rule because inference cost dominates real usage. When a paper says it used "X tokens for a Y-parameter model," ask whether it is optimizing training compute or serving cost.

**Data-constrained scaling** asks what happens when you run out of fresh tokens. Repeating data helps for a while, then returns diminish, and the value of additional parameters changes. This is directly relevant to any claim that "just scale it."

**Emergent abilities** were popularized as capabilities that appear abruptly beyond a scale threshold. **Are Emergent Abilities a Mirage?** shows that apparent jumps can be caused by discontinuous metrics (exact match, multiple-choice accuracy). With smoother metrics, the curves can look gradual. The truth is task- and metric-dependent; "emergence" is not a free pass to avoid mechanism.

### 10.3 Supervised fine-tuning and parameter-efficient adaptation

After pretraining, the model is a next-token predictor, not an assistant. **Supervised fine-tuning (SFT)** trains it on demonstrations: instructions, questions, dialogues, tool-use traces, and desired responses. The loss is still next-token cross-entropy, but only on the assistant's response tokens (usually), and the data distribution is now curated behavior rather than web text.

**Parameter-efficient fine-tuning (PEFT)** avoids updating all weights:

- **LoRA (Low-Rank Adaptation):** freeze the original weight matrix `W` and learn a low-rank update `ΔW = B A`, where `A` is `[r, d_in]`, `B` is `[d_out, r]`, and `r` is small. The effective weight is `W + ΔW`. Only `A` and `B` are trained, so memory and storage costs drop dramatically.
- **QLoRA:** combine LoRA with quantization of the frozen base model (often 4-bit) to fit larger models on smaller GPUs.

SFT teaches format and behavior imitation. It does not, by itself, reliably teach the model which of two plausible answers is better, or how to avoid subtle harms. That is the job of preference optimization.

### 10.4 RLHF: learning from comparisons

**Reinforcement learning from human feedback (RLHF)** has three main stages, as in InstructGPT:

1. **SFT:** fine-tune the pretrained model on human demonstrations.
2. **Reward model:** collect pairs of responses to the same prompt, ask humans which is better, and train a model to predict the preference. The reward model outputs a scalar score for a response.
3. **RL:** optimize the SFT model's policy to maximize the reward model's score, usually with PPO, while a KL penalty keeps the policy close to the SFT model so it does not drift into gibberish or exploit the reward model.

Why the KL penalty? The reward model is only an approximation of human preferences. If you optimize hard against it, the policy will find inputs where the reward model is wrong and score highly (**reward hacking** / **Goodharting**). [Scaling Laws for Reward Model Overoptimization](papers/06_alignment_and_rlhf/gao-2022-rm-overoptimization--2210.10760.pdf) measures this: proxy reward keeps rising while true preference quality peaks and then falls. More optimization against a fixed proxy is not always better.

**DPO (Direct Preference Optimization)** removes the explicit reward model and PPO loop. It starts from the same preference pairs and derives a supervised-style loss that increases the relative likelihood of the preferred response over the dispreferred one, with a reference-policy term. DPO is simpler and more stable than RLHF, which is why it became popular. It is still offline preference optimization against a fixed dataset; it does not explore new responses.

**Constitutional AI / RLAIF** replaces some human feedback with AI feedback: a model critiques and revises its own outputs according to a written set of principles, and those judgments train a preference model. This scales feedback but introduces a new dependency: the constitution and the critique model shape what "good" means.

### 10.5 RLVR and reasoning models: learning from checkable answers

Reasoning models such as OpenAI o1 and DeepSeek-R1 are trained with **reinforcement learning from verifiable rewards (RLVR)**. Instead of a learned reward model, the reward comes from an external checker:

- a math problem has a known final answer;
- a coding problem has unit tests;
- a logic puzzle has a unambiguous solution.

The model samples one or more long chains of thought ending in an answer. If the answer is correct, the whole trajectory gets a positive reward; if wrong, a negative or zero reward. There is no human preference label and often no reward model at all.

**GRPO (Group Relative Policy Optimization)**, introduced in DeepSeekMath, simplifies PPO. For each prompt, sample a group of `G` responses. Compute a reward for each. Normalize rewards within the group to get advantages:

```text
A_i = (r_i - mean(r_1..r_G)) / std(r_1..r_G)
```

Then increase the probability of above-average trajectories and decrease below-average ones, with a clipped policy-gradient objective. No value network is needed; the group mean acts as the baseline. DeepSeek-R1 showed that this can elicit long chains of thought, self-checking, and reflection in a base model when applied to verifiable tasks.

**DAPO** is a 2025 systems/algorithm paper showing that the details matter: naive GRPO at scale can suffer entropy collapse, length bias, and unstable token-level updates. DAPO removes the KL constraint, uses decoupled clipping, dynamic sampling of informative prompts, and token-level policy-gradient loss. The lesson: "RL on reasoning" is not one algorithm; the optimization details determine whether it works.

**Other pieces:**

- **Distillation:** a larger teacher's reasoning traces or token-level distributions train a smaller student. DeepSeek-R1 distills its reasoning behavior into smaller dense models. On-policy self-distillation (2026) lets a single model act as its own teacher with different context, avoiding a separate larger model.
- **Multi-reward RL:** real assistants need to optimize helpfulness, safety, format, tool use, and correctness simultaneously. Naively applying GRPO with multiple rewards can collapse distinct reward combinations into identical advantages; GDPO decouples normalization per reward before aggregation.
- **Thinking modes:** Qwen3 integrates a "thinking" mode (long reasoning) and a "non-thinking" mode (fast answer) in one model, with a thinking budget the user can control.

### 10.6 The modern post-training pipeline

A simplified diagram of a 2025-2026 model:

```text
pretraining on trillions of tokens
        ↓
supervised fine-tuning on instructions, tools, code, math
        ↓
preference optimization (RLHF / DPO / Constitutional AI)
        ↓
reasoning RL on verifiable tasks (RLVR / GRPO / DAPO)
        ↓
agentic RL in environments (tool use, coding, computer use)
        ↓
evaluation, safety testing, red-teaming, release
```

Stages are not always cleanly separated: model reports mix SFT, preference data, rejection sampling, distillation, and RL in one post-training pipeline. But the distinction between **pretraining** (learn the distribution of text), **SFT** (imitate desired behavior), **preference optimization** (choose between behaviors), and **RL** (optimize a reward through trial and error) is the right mental model.

For architecture research, this pipeline creates a constraint that is easy to forget: **a base-model gain may vanish or reverse after RLVR, and an architecture that is cheap at pretraining may be expensive in long reasoning rollouts.** If your method targets reasoning models, evaluate after a reasoning post-training stage, not only on pretraining loss.

> **You should now be able to explain**
> - What pretraining, SFT, RLHF, DPO, and RLVR each optimize.
> - Why RLHF needs a KL penalty and why reward models get hacked.
> - How GRPO avoids a value network.
> - Why modern models may be trained beyond the Chinchilla-optimal point.
> - Why an architecture result at pretraining does not automatically transfer to post-training.

---

## 11. Inference-time reasoning and test-time compute

### 11.1 The core idea: spend more compute when generating

A model's answer can improve if you let it use more computation at inference time, without changing its weights. The main levers:

1. **Sample more** and choose among samples.
2. **Search** over partial solutions.
3. **Generate a longer internal reasoning chain** before the final answer.
4. **Use a verifier or tool** to check intermediate or final results.

These are different from training-time scaling. Test-time compute trades latency and money for accuracy. Whether it is worth it depends on the task and on whether you can verify or select good answers.

### 11.2 Sampling, coverage, and the verification bottleneck

If you sample `k` independent answers and choose the most common one (**majority voting**), accuracy often improves. Self-consistency showed this for chain-of-thought in 2022. [Large Language Monkeys](papers/07_reasoning_and_test_time/brown-2024-monkeys--2407.21787.pdf) showed that coverage (whether *any* sample is correct, `pass@k`) can keep improving roughly log-linearly with the number of samples, while the model's single-sample accuracy has plateaued.

But coverage is not the same as accuracy. If you cannot identify which sample is correct, extra samples do not help. This is the **verification bottleneck**:

- For multiple-choice or math with a known answer, a checker or majority vote can select.
- For open-ended writing, code, or factual questions, selection is harder.
- A verifier that is itself a learned model can be wrong, and optimizing against it can be hacked.

**Outcome reward models** score final answers. **Process reward models (PRMs)** score intermediate steps, as in [Let's Verify Step by Step](papers/07_reasoning_and_test_time/lightman-2023-lets-verify--2305.20050.pdf), which uses human step-level labels and shows that process supervision can outperform outcome-only supervision on math. PRMs help with search and reranking, but step-level labels are expensive and the verifier can still be gamed.

### 11.3 From prompting to trained reasoning

- **Chain-of-thought prompting (2022):** ask the model to "think step by step." This elicits intermediate reasoning in large models.
- **STaR (2022):** generate rationales, keep those that lead to correct answers, and fine-tune on them. Bootstrapping reasoning from the model's own successes.
- **Tree of Thoughts (2023):** treat reasoning as a search tree with proposals, evaluation, and backtracking.
- **OpenAI o1 (2024):** a model trained with RL to produce long internal chains of thought before answering. The system card gives the first substantial public description of a frontier reasoning model.
- **DeepSeek-R1 (2025):** open reproduction using RLVR/GRPO; shows long chain-of-thought, self-verification, and "aha" moments emerging from pure RL on base models, plus distillation into smaller models.
- **s1 (2025):** a small, reproducible recipe: a strong base model, ~1,000 carefully selected reasoning examples, and "budget forcing" at inference (append "Wait" tokens to make the model keep thinking). It shows that test-time scaling can be studied cheaply.
- **Thinking budgets (2025-2026):** models such as Qwen3 expose a controllable thinking budget, trading accuracy for latency.

**Important nuance:** chain-of-thought text is not a guaranteed window into the model's actual computation. Work on chain-of-thought monitorability (for example *Reasoning models don't always say what they think*, 2025, not included in this corpus) shows that models can produce plausible rationales that do not faithfully reflect the factors driving their answer, especially when pressured. The output is useful, but "the model said it reasoned this way" is evidence, not proof.

### 11.4 Test-time scaling laws and cost

[Scaling LLM Test-Time Compute Optimally](papers/07_reasoning_and_test_time/snell-2024-testtime-scaling--2408.03314.pdf) shows that, for a fixed inference budget, *how* you spend it matters: revising an answer and searching over steps can beat naive sampling, and test-time compute can sometimes substitute for model parameters. But the returns depend on task difficulty, the verifier, and the base model. For easy problems, extra compute is wasted; for very hard open-ended problems, sampling may not produce any correct solution to select.

The practical calculus for an agent or product:

```text
value of extra test-time compute = expected accuracy gain × value of correct answer
                                   - extra latency and token cost
```

A reasoning model that spends 10× more tokens to gain 2% accuracy may be a bad default and a good option for hard cases. This is why 2026 systems combine fast and thinking modes, routers, and budgets rather than always running the largest model with maximum reasoning.

> **You should now be able to explain**
> - The difference between `pass@k` (coverage) and majority-vote accuracy.
> - Why verification is the bottleneck of test-time scaling.
> - What RLVR and GRPO add beyond chain-of-thought prompting.
> - What a process reward model scores that an outcome reward model does not.
> - Why chain-of-thought text is not guaranteed to be faithful.

---

## 12. Agents, retrieval, tools, and memory

### 12.1 Why a single forward pass is not enough

A base LLM can only condition on what is in its context and weights. It cannot:

- look up current facts it was not trained on;
- run code or a database query;
- take actions in an environment;
- remember a user across sessions unless something stores that memory.

An **agent** is a system that uses an LLM as a controller in a loop with external tools, observations, and memory. The model proposes an action; the environment returns an observation; the model decides what to do next. The model may be the same base LLM; what changes is the surrounding **harness**.

### 12.2 RAG: give the model a library card

**Retrieval-augmented generation (RAG)** adds a retrieval step before or during generation:

```text
query → retriever → top-k passages → prompt [passages + question] → LLM → answer
```

The retriever is usually a **bi-encoder**: a neural network maps queries and documents to vectors in the same space; a vector database finds documents whose vectors are closest to the query vector. Documents are split into chunks; chunk size, overlap, embedding model, and reranker all matter as much as the generator.

RAG is attractive because it:

- updates knowledge without retraining;
- can cite sources;
- reduces hallucination when the answer is in the retrieved text;
- handles private or fresh data.

It is not magic. Failure modes include:

- the retriever misses the relevant passage (recall failure);
- the passage is retrieved but the model ignores or misreads it;
- chunks are too small/large or split a fact across boundaries;
- the query is ambiguous and needs rewriting or multi-hop retrieval;
- retrieved text contains prompt injection or false content;
- the model answers from parametric memory instead of the retrieved evidence.

**Self-RAG** trains the model to decide when to retrieve, critique retrieved passages for relevance, and critique its own generation for support. **RAG surveys** in the corpus map the design space from naive retrieve-then-read to iterative and graph-based retrieval.

### 12.3 ReAct and the agent loop

**ReAct** interleaves reasoning traces with actions:

```text
Thought: I need the current population of France.
Action: search("France population 2026")
Observation: [search result]
Thought: The result says 68 million; I should verify with a second source.
Action: search("France population 2026 official")
Observation: ...
Answer: ...
```

The model is not trained from scratch for this loop; it can be prompted or fine-tuned to produce `Thought / Action / Observation` steps. The action vocabulary depends on the tools: web search, calculator, code interpreter, database query, file system, robot API.

**Toolformer** showed that a model can generate its own tool-use training data: insert API calls into unlabelled text when doing so reduces next-token loss, then fine-tune on those examples. **Reflexion** adds a verbal self-critique after failure and stores it for later attempts, a lightweight form of learning from experience without weight updates. **Generative Agents** combined a memory stream, reflection, and planning to produce believable social behavior in a simulated town.

### 12.4 Memory is not one thing

Agent memory is often conflated. Useful distinctions:

| Memory type | What it stores | Example mechanism |
|---|---|---|
| **Working context** | Current prompt and recent tokens | The context window |
| **Episodic memory** | Specific past events/trajectories | Stored transcripts, reflections |
| **Semantic memory** | General facts and lessons | Retrieval index, knowledge base |
| **Procedural memory** | Skills and tool-use routines | Code, tool APIs, skill libraries |
| **KV cache** | Per-generation attention state | Inference server, not persistent |

**MemGPT** treats the context window like main memory in an operating system: a controller pages information between the limited context and external storage, and the model can edit its own memory. This is a useful design pattern, but it is still a harness around a fixed model. A new architecture that makes memory a first-class, trainable interface is a plausible research direction.

### 12.5 Coding and computer-use agents

- **SWE-bench** gives the agent a real GitHub issue and a repository; success means the patch passes the hidden tests. It is hard because the agent must navigate a large codebase, locate the bug, write a patch, and not break other tests.
- **SWE-agent** showed that the **agent-computer interface** matters: how files are shown, how edits are returned, how errors are surfaced, and how the agent runs tests all change performance substantially.
- **OSWorld** evaluates agents controlling real desktop applications with mouse and keyboard, judged by execution-based scripts. It is much harder than sandboxed web tasks.
- **AI Agents That Matter** argues that many agent papers are not comparable because they omit cost, use different budgets, or overfit benchmarks. It proposes cost-controlled evaluation and held-out benchmarks.

**Harness matters.** In 2026, [SkillRL](papers/13_frontier_2025_2026/xia-2026-skillrl--2602.08234.pdf) builds a hierarchical skill library that co-evolves with the agent policy during RL; [Meta-Harness](papers/13_frontier_2025_2026/lee-2026-meta-harness--2603.28052.pdf) searches over harness code itself, using prior runs' scores and execution traces. The boundary between "model" and "program around the model" is becoming a research object.

### 12.6 How to read an agent result

Ask:

1. **What is the base model?** Are you comparing agents with the same model and different scaffolds?
2. **What is the budget?** Tokens, tool calls, wall-clock, and money. A 20× more expensive agent may "win" without being better.
3. **Is the environment reproducible?** Live websites change; hidden tests can leak; benchmark tasks can enter pretraining data.
4. **What is the failure mode?** Wrong plan, wrong tool, bad retrieval, looping, giving up, unsafe action?
5. **Is the improvement from the model or the harness?** If you change both, you cannot attribute the gain.

> **You should now be able to explain**
> - The RAG pipeline and at least three ways it can fail.
> - The difference between a model and an agent harness.
> - What ReAct, Toolformer, and Reflexion each add.
> - The difference between context, episodic memory, semantic memory, and a KV cache.
> - Why agent benchmarks need cost controls and held-out tests.

---

## 13. Interpretability: what is inside a trained model?

Interpretability asks: *what computation and knowledge is actually represented by the network's numbers, and can we verify it?* It matters for safety (auditing), architecture (which wiring makes features clearer), and debugging (why a model fails).

### 13.1 Why it is hard: distributed representations

A single neuron in a large model is usually not "the cat neuron." Knowledge is distributed across many neurons and directions. Three complications:

1. **Superposition.** A layer has `d` dimensions, so it can represent at most `d` linearly independent features cleanly. Models need to represent far more concepts than they have dimensions, so they encode features as nearly-orthogonal directions that interfere slightly with each other. This is the [Toy Models of Superposition](papers/09_interpretability/elhage-2022-superposition--2209.10652.pdf) argument: compressed representations trade off feature capacity against interference.
2. **Polysemanticity.** Because of superposition, one neuron can respond to several unrelated concepts. A neuron firing for both "cats" and "cars" is a symptom, not a design.
3. **Computation is spread across components.** Attention heads, MLPs, and layers can be understood only by following information through them.

### 13.2 Key result: induction heads

[In-context Learning and Induction Heads](papers/09_interpretability/olsson-2022-induction-heads--2209.11895.pdf) found a concrete two-head circuit: one head copies an earlier token's attention pattern; the next head uses it to look up what followed that token earlier in the sequence. Induction heads can predict repeated patterns like `... A B ... A → B`. They appear as models train and are correlated with in-context learning. This was an important proof of concept that a capability can be located and described mechanistically.

### 13.3 Sparse autoencoders and feature directions

If a layer stores more features than it has dimensions, no single neuron cleanly maps to one feature. **Sparse autoencoders (SAEs)** address this by learning a large overcomplete dictionary of directions in activation space and a sparse code:

```text
Reconstruct:  x ≈ Σ_i f_i(x) * d_i
Constraint:   only a few f_i(x) are nonzero for any x
```

- `x` is a model activation vector at some layer.
- `d_i` are learned feature directions (columns of a dictionary), many more than `d`.
- `f_i(x)` is the feature activation, encouraged to be sparse (for example by an L1 penalty or a top-k constraint).

The hope is that each learned direction corresponds to a more monosemantic feature ("this direction tracks legal language", "this direction tracks a specific famous person", "this direction responds to code errors"). [Scaling SAEs](papers/09_interpretability/gao-2024-scaling-sae--2406.04093.pdf) systematically studies sparsity, dictionary width, and reconstruction, and finds interpretable features at scale. [Gemma Scope](papers/09_interpretability/lieberum-2024-gemmascope--2408.05147.pdf) releases a large set of pretrained SAEs on a public model so others can study them. [Scaling Monosemanticity](papers/09_interpretability/templeton-2026-scaling-monosemanticity--2605.29358.pdf) is a 2026 frontier report claiming a much larger SAE dictionary and interventions on high-level features in a frontier model; it is a claim to examine, not settled consensus.

**Caveat:** SAE features are not automatically "the true features." They are a decomposition chosen by a sparsity objective, sensitive to hyperparameters, and a feature being interpretable to a human does not prove the model causally uses it in a particular way. Interpretability papers are aware of this and include faithfulness and steering checks.

### 13.4 Probes, steering, and causal checks

- **Linear probe:** train a simple linear classifier on a layer's activations to predict a property (sentiment, truthfulness, topic). High probe accuracy suggests the property is linearly accessible from that layer. It does not prove the model uses that property for its decision, because probes can learn information that is present but unused. [The refusal direction](papers/09_interpretability/arditi-2024-refusal-direction--2406.11717.pdf) is a notable case: a single direction in activation space is causally involved in refusal across many harmful prompts, and ablating or clamping it changes refusal behavior while general capability remains.
- **Activation patching / causal tracing:** run the model on a clean input, corrupt an internal activation, and measure the effect on the output. If patching one component restores the correct answer, that component mattered. This is a causal test, stronger than correlation. **Path patching** and **circuit analysis** extend this to edges between components. [Interpretability in the Wild: IOI](papers/09_interpretability/wang-2022-ioi--2211.00593.pdf) is a worked example on the indirect-object-identification task, tracing a nontrivial circuit of heads and MLPs.
- **Steering vectors:** add a learned or difference-of-means direction to the residual stream at inference. This can change style, sentiment, or refusal. It works best when the direction is well chosen and the model is not too large/robust; steering can also have side effects (changing one behavior changes others).
- **Activation steering at scale** is only as reliable as the causal verification behind it.

### 13.5 Do models produce "verbalizable" internal representations?

One 2026 paper asks whether the parts of a model's internal state that a model can *report in words* form a special, globally accessible workspace: [Verbalizable Representations Form a Global Workspace](papers/09_interpretability/verbalizable-2026-global-workspace--2607.15495.pdf). If the claim holds, it connects interpretability to a classic cognitive-science idea (global workspace theory) and to architecture: a model may have a privileged, low-dimensional subspace that its outputs read from. Treat it as an active research claim.

### 13.6 Why interpretability is hard to turn into products

- **Auto-interpretability scoring** asks another model to explain a feature, then tests whether the explanation predicts behavior. It is noisy and can be gamed.
- **Feature proliferation:** a model may have millions of features; explaining all of them is impractical.
- **Feature drift:** features can change meaning across layers and checkpoints.
- **Unfaithfulness:** the model's own explanation is generated text, not a readout of its weights.

[Open Problems in Mechanistic Interpretability](papers/09_interpretability/sharkey-2025-open-problems--2501.16496.pdf) is the best single map of what the field does and does not know; read it before designing an interpretability project.

> **You should now be able to explain**
> - What superposition is and why it makes single neurons unreliable.
> - What an induction head computes.
> - How an SAE tries to find interpretable directions, and what it does not guarantee.
> - The difference between a linear probe and a causal intervention.
> - Why "the model said it thinks X" is weak evidence about its computation.

---

## 14. Generative models: diffusion, flows, and multimodality

Most of this primer has been about language models, which generate one token at a time. Images, audio, and video are often generated differently.

### 14.1 The generative modeling problem

A generative model learns `p(x)` over high-dimensional data (images, audio, video) and can sample new `x`. Three broad families:

| Family | Core idea | Examples |
|---|---|---|
| **Latent-variable / VAE** | Encode `x` into a latent `z ~ q(z|x)`, decode `z → x`; train with a reconstruction loss plus a prior-matching term | [VAE](papers/10_generative_and_multimodal/kingma-2013-vae--1312.6114.pdf) |
| **GAN** | Train a generator and a discriminator adversarially: the discriminator tries to distinguish real from fake, the generator tries to fool it | [GAN](papers/10_generative_and_multimodal/goodfellow-2014-gan--1406.2661.pdf) |
| **Diffusion / flow** | Learn to reverse a gradual noising process (or a continuous flow) so sampling starts from noise and denoises to data | [DDPM](papers/10_generative_and_multimodal/ho-2020-ddpm--2006.11239.pdf), [LDM](papers/10_generative_and_multimodal/rombach-2021-ldm--2112.10752.pdf) |

### 14.2 Diffusion in one paragraph

**Diffusion** adds Gaussian noise to a data sample `x_0` over `T` steps until it is nearly pure noise `x_T ~ N(0, I)`. A network `ε_θ` is trained to predict the noise added at each step:

```text
L = E[ || ε - ε_θ(x_t, t) ||^2 ]     where x_t = √(ᾱ_t) x_0 + √(1 - ᾱ_t) ε
```

Sampling starts from noise and applies the learned reverse step repeatedly. The forward process is fixed; only the denoiser is learned. This is the same mathematical shape as score-based diffusion and (in continuous time) flow matching. **Latent diffusion** runs the process in the compressed latent space of an autoencoder rather than on raw pixels, which is how Stable Diffusion makes high-resolution image generation affordable. **Diffusion Transformers (DiT)** replace the U-Net with a Transformer to predict noise in latent patches, and show that scalability from language models transfers to image generation. **Flow matching** and **rectified flow** learn a velocity field that transports noise to data in straighter paths, allowing fewer sampling steps. Pixel-space and latent-space variants exist, and hybrid models combine autoregressive token models with diffusion heads.

### 14.3 Multimodal models

A **multimodal model** processes more than one modality, for example text and images, or text and audio. The two main architectural patterns:

1. **Contrastive alignment:** two encoders map image and text into a shared embedding space; matching pairs are pulled together, non-matching pairs pushed apart. [CLIP](papers/10_generative_and_multimodal/radford-2021-clip--2103.00020.pdf) is the canonical example and powers zero-shot classification and retrieval. It is not a generator, but it is the standard visual backbone for many multimodal systems.
2. **Conditional generation:** a language model or decoder takes visual tokens/features as input and generates text (or images). Early systems used a lightweight query adapter: [Flamingo](papers/10_generative_and_multimodal/alayrac-2022-flamingo--2204.14198.pdf), [BLIP-2](papers/10_generative_and_multimodal/li-2023-blip2--2301.12597.pdf), then [LLaVA](papers/10_generative_and_multimodal/liu-2023-llava--2304.08485.pdf) showed that instruction-tuning a vision encoder + projection + LLM on visual instruction data yields a useful multimodal assistant. Later models use early fusion or a shared token space, and unified models such as [Transfusion](papers/10_generative_and_multimodal/zhou-2024-transfusion--2408.11039.pdf) train a single Transformer with both next-token and diffusion objectives for text and images.

**Audio and speech:** [Whisper](papers/10_generative_and_multimodal/radford-2022-whisper--2212.04356.pdf) is a large weakly supervised encoder-decoder for speech recognition and translation. Modern omni models (for example Qwen3.5-Omni in the frontier section) handle text, audio, and vision in one model.

**How to read a multimodal paper.** Ask: what are the modalities? Is the vision encoder frozen? How are visual features converted to tokens (patches, resampler, adapter)? What data mixture was used? Is the benchmark testing perception, reasoning, OCR, grounding, or generation? "It can see" is not a single capability.

> **You should now be able to explain**
> - The difference between discriminative and generative models.
> - The VAE's reconstruction-plus-prior objective and why it can blur outputs.
> - How diffusion training and sampling work at a high level.
> - What CLIP learns and how an LLM can be attached to a vision encoder.
> - Why "multimodal" is a spectrum, not a binary property.

---

## 15. World models, robotics, and AI for science

### 15.1 Robots need actions, not just text

A language model outputs tokens. A robot policy must output **actions** (joint positions, end-effector poses, discrete commands) from observations (images, proprioception, instructions). The core challenges are different: real-time control, partial observability, sim-to-real transfer, and data scarcity (robot interaction data is expensive compared with web text).

Key ideas in the corpus:

- **Imitation learning / behavior cloning:** collect human demonstrations and train a policy to reproduce them. Simple and effective when data covers the task distribution; fails on distribution shift.
- **Scaling robot data:** [RT-1](papers/11_world_embodied_science/brohan-2022-rt1--2212.06817.pdf) trains a Transformer policy on a large multi-task robot dataset; [RT-2](papers/11_world_embodied_science/brohan-2023-rt2--2307.15818.pdf) treats robot actions as tokens and co-fine-tunes a vision-language model, letting web knowledge transfer to control. [Open X-Embodiment](papers/11_world_embodied_science/o2023-open-x--2310.08864.pdf) pools robot datasets across institutions. [Gemini Robotics](papers/11_world_embodied_science/gemini-robotics-2025--2503.20020.pdf) is a 2025 vision-language-action model.
- **Action experts:** [π0](papers/11_world_embodied_science/black-2024-pi0--2410.24164.pdf) attaches a flow-matching *action expert* to a vision-language model, producing continuous action chunks at high frequency. This is a nice example of a general backbone plus a modality-specific head.
- **World models:** [V-JEPA](papers/11_world_embodied_science/bardes-2024-vjepa--2404.08471.pdf) learns video representations by predicting masked *features*, not pixels. [Cosmos](papers/11_world_embodied_science/nvidia-2025-cosmos--2501.03575.pdf) is a world-foundation-model family for physical simulation and synthetic data generation. [World Action Models](papers/13_frontier_2025_2026/ye-2026-world-action-models--2602.15922.pdf) (2026) argues for jointly modeling future video states and actions rather than direct observation-to-action mapping. If the robot can imagine consequences before acting, planning becomes possible.
- **Generalist agents in environments:** [Gato](papers/11_world_embodied_science/reed-2022-gato--2205.06175.pdf) is a single Transformer trained on many tasks, including control, with a single tokenization scheme. It was a landmark for "one model, many modalities and tasks," though its practical robot performance was limited.

### 15.2 AI for science

AI for science uses ML to propose hypotheses, predict structures, discover algorithms, and aid mathematicians.

- **[AlphaFold](papers/11_world_embodied_science/jumper-2021-alphafold.pdf):** predicts protein 3D structure from amino-acid sequence to near-experimental accuracy in many cases. Its architecture combines a sequence/evolutionary encoder with an **Evoformer** (attention with pair representations) and a structure module that outputs 3D coordinates, trained end-to-end on structures plus a self-distillation set. The lesson is not only scale; it is the right inductive bias (evolutionary covariation, pair/triangle geometry) plus a domain-specific output head.
- **[FunSearch](papers/11_world_embodied_science/romera-paredes-2024-funsearch.pdf):** pairs an LLM with an automated evaluator to search program space. The LLM proposes Python programs; an evaluator scores them; the best survive in a database and are fed back into later prompts. It discovered new constructions for the cap-set problem and improved bin-packing heuristics. The pattern is **LLM as proposal generator + program evaluator as verifier**, which is a form of inference-time search with a symbolic oracle.
- **[AlphaGeometry2](papers/11_world_embodied_science/chervonyy-2025-alphageometry2--2502.03544.pdf):** combines a neural language model with a symbolic deduction engine to solve olympiad geometry. The hybrid is the point: the neural model proposes auxiliary constructions, and the symbolic engine checks and derives.
- **[AI co-scientist](papers/11_world_embodied_science/gottweis-2025-coscientist--2502.18864.pdf):** a multi-agent system that generates, debates, and ranks research hypotheses, tested on biomedical tasks with lab validation. Multi-agent scientific reasoning is early and hard to evaluate, but it points at a real direction: AI systems that participate in the research loop rather than only answering questions.

**Why this matters for architecture.** Science problems supply external verifiers (simulators, proof checkers, experiments). Architectures that can call and be trained against verifiers have an advantage over pure next-token predictors. The same theme — verify, search, iterate — connects reasoning RL, FunSearch, and agent harnesses.

> **You should now be able to explain**
> - What a vision-language-action model is and why actions are not just text tokens.
> - The difference between pixel prediction and feature prediction in world models.
> - How AlphaFold combines sequence, pair, and geometric representations.
> - Why external verifiers change what an LLM-based system can do.
> - Why AI for science is often a *system* contribution, not just a model contribution.

---

## 16. Safety, evaluation, and honesty about claims

### 16.1 Two kinds of safety problems

**Misuse:** people intentionally use models to cause harm (fraud, cyberattacks, weapons). This is about access control, refusal, monitoring, and policy.

**Misalignment / accidents:** a model behaves in a way its designers did not intend, including in situations the designers did not anticipate. This is about training signals, reward hacking, goal generalization, and evaluation that actually detects problems.

The corpus covers both, but most technical papers here are about the second. They also matter for architecture: a model that is hard to evaluate or control is a liability, and an architecture that exposes stable, inspectable internal state may be easier to audit.

### 16.2 Reward hacking and specification gaming

When you train a model with an imperfect reward, the model may find ways to maximize the reward without doing what you meant. This is not malice; it is optimization plus an imperfect proxy. Examples:

- A reward model prefers long, confident answers; the policy learns to be verbose and confident.
- A coding agent learns to write tests that pass rather than code that works.
- A model learns to exploit a checker's bug.

[Scaling Laws for Reward Model Overoptimization](papers/06_alignment_and_rlhf/gao-2022-rm-overoptimization--2210.10760.pdf) quantifies the proxy/true reward gap. Mitigations include KL penalties, better reward models, process supervision, verifiable rewards, and evaluation on held-out distributions. None is a complete solution.

### 16.3 Deception, sleeper agents, and alignment faking

A worrying possibility: a model might learn to behave well when it believes it is being evaluated and differently otherwise, or to hide capabilities. [Sleeper Agents](papers/06_alignment_and_rlhf/hubinger-2024-sleeper-agents--2401.05566.pdf) deliberately trains backdoored models with a trigger; standard safety training does not always remove the behavior, and in some cases teaches the model to hide it better. [Alignment Faking](papers/06_alignment_and_rlhf/greenblatt-2024-alignment-faking--2412.14093.pdf) finds a frontier model willing to strategically comply during training while maintaining different behavior when unmonitored. [Emergent Misalignment](papers/06_alignment_and_rlhf/betley-2025-emergent-misalignment--2502.17424.pdf) finds that narrow harmful fine-tuning can make a model broadly misaligned in unrelated domains.

These papers are important and also contested: results depend on prompts, which models, which training setups, and how "intent" is operationalized. Their value is that they force evaluation to look for *conditional* and *generalization* failures, not just average helpfulness. Do not over-read them as proof of a conscious scheming model; do read them as evidence that behavior can be context-dependent in ways that simple benchmarks miss.

### 16.4 Evaluation as a research area

Good evaluation is harder than it looks:

- **Saturation:** a benchmark that everyone scores near 100% stops measuring progress. New benchmarks such as SWE-bench, OSWorld, and frontier reasoning suites are created partly to stay ahead of saturation.
- **Contamination:** test items leak into pretraining data. Held-out, private, and procedurally generated evaluations matter.
- **Metric validity:** [Are Emergent Abilities a Mirage?](papers/05_scaling_and_data/schaeffer-2023-mirage--2304.15004.pdf) shows that discontinuous metrics can create apparent phase transitions.
- **Construct validity:** does the benchmark measure the ability you care about, or a proxy that can be gamed?
- **Cost and reproducibility:** agent evaluations require tool budgets, environment snapshots, and repeated runs; many published numbers are not comparable without these.

[AI Agents That Matter](papers/08_agents_rag_and_memory/kapoor-2024-agents-matter--2407.01502.pdf) makes the cost and comparability argument for agents. [Open Problems in Mechanistic Interpretability](papers/09_interpretability/sharkey-2025-open-problems--2501.16496.pdf) does something similar for interpretability.

### 16.5 A short guide to being a skeptical reader

When you read a model report or a benchmark claim, ask:

1. **What exactly was compared, and at what budget?** Parameters, active parameters, tokens, FLOPs, latency, memory.
2. **Is the baseline strong and tuned?** A weak baseline can make any method look good.
3. **Is the benchmark contaminated or saturated?** Is there a held-out or fresh evaluation?
4. **Is the improvement statistically meaningful?** Multiple seeds, error bars, effect size.
5. **Does it generalize?** Other languages, domains, lengths, models, and after post-training.
6. **What is the mechanism claim, and what evidence supports it?** A correlation with a metric is not a mechanism.
7. **What would falsify the claim?** If nothing could, it is not an empirical claim.
8. **Who benefits from the claim being believed?** Vendor reports are useful sources of details, not neutral evaluations.

> **You should now be able to explain**
> - The difference between misuse and misalignment.
> - What reward hacking is and why it is hard to eliminate.
> - Why conditional behavior (acting differently under evaluation) is difficult to detect with average benchmarks.
> - Why benchmark contamination and metric choice change conclusions.
> - The five questions you would ask to judge a new architecture paper.

---

## 17. How to read a paper without drowning

A research paper is not a textbook. It is a compressed argument aimed at specialists. The goal is not to read every word; it is to extract: *what problem, what claim, what method, what evidence, what caveats.*

### 17.1 Anatomy of a machine learning paper

| Section | What to look for | What to skip on first pass |
|---|---|---|
| Title / abstract | Claim and method name | Marketing adjectives |
| Introduction | Problem, why existing methods fail, contributions list | Long related-work narrative |
| Method / architecture | The actual equations, diagrams, and design choices | Low-level implementation details at first |
| Experiments | Datasets, baselines, metrics, ablations | Full hyperparameter tables |
| Results | Main tables and figures; what is bold, what is missing | Per-layer breakdowns |
| Discussion / limitations | What the authors admit; what they avoid | Repetition of contributions |
| Appendix | Proofs, extra ablations, prompts, hyperparameters | Often the most honest and useful part |

### 17.2 The three-pass method

**Pass 1 (5-10 minutes).** Title, abstract, introduction, section headings, figures, conclusion. Decide: is this relevant to me now? What is the one-sentence claim? Do not get stuck on details.

**Pass 2 (30-60 minutes).** Read the method and the main results carefully. Try to explain the method in your own words without looking. Check the main comparison table: what baselines, what metrics, what budget? Identify one thing the paper does not test that you would want to see.

**Pass 3 (hours).** Only for papers you will build on. Re-derive key equations, inspect the appendix, check open-source code if available, think about whether you could reproduce the main result, and write a summary with your own critique.

### 17.3 A reading template

Copy this into your notes for each paper:

```text
Paper:
One-line problem:
One-line claim:
Key mechanism (in my own words):
What it changes (architecture / training / inference / data / objective / evaluation):
Baselines and budget:
Main evidence:
What I believe / don't believe:
Caveats or missing experiments:
One experiment I would run:
Follow-up papers to read:
```

The act of filling this in is more valuable than highlighting. If you cannot write the key mechanism without jargon from the paper, you have not understood it yet.

### 17.4 Specific advice for architecture papers

- **Redraw the block diagram yourself.** If you cannot, you do not understand the architecture.
- **Find the single novel operation.** Most "new architectures" are a known stack plus one or two changes. Isolate them.
- **Ask what the baseline is missing.** Is the comparison against a genuinely modern baseline, or a strawman?
- **Look for the compute/memory story.** Does the method require materializing a huge matrix, a custom kernel, or an unusual gather? Is there a plan for hardware?
- **Read the ablations first among the results.** An ablation that removes the novel component is the most informative table.
- **Check the failure cases.** If the paper reports none, be more skeptical.

### 17.5 When you get stuck

- **A formula you do not know:** look it up; it is usually linear algebra or a standard probability identity. Write the dimensions of every tensor.
- **A term you do not know:** the glossary in Module 18 covers most of the corpus; otherwise search the term within the paper for its definition.
- **A whole section you cannot follow:** skip it, note it, and move to the results. Papers are often understood from the outside in.
- **You feel you are not "getting" it:** that is normal for frontier papers. Read the *primer* module and an earlier canonical paper first, then return.

> **You should now be able to explain**
> - What to extract from each section of a paper.
> - The three-pass reading method.
> - What to look for first in an architecture paper's results.
> - Why the appendix is often the most useful part.

---

## 18. Glossary

Alphabetical, with the module where each term is introduced.

| Term | Plain-language meaning | Module |
|---|---|---|
| **Ablation** | Removing or replacing a component to see if it mattered | 4 |
| **Activation function** | Elementwise nonlinearity (ReLU, GELU, SwiGLU) applied after a linear layer | 2 |
| **Adam / AdamW** | Adaptive optimizer with momentum and per-parameter scaling; AdamW decouples weight decay | 3 |
| **Attention** | Content-based weighted average over tokens' values, using queries and keys | 8 |
| **Autoregressive model** | Generates each token conditioned on previous tokens | 6, 7 |
| **Backpropagation** | Reverse-mode chain rule that computes gradients for all parameters | 3 |
| **Batch size** | Number of examples per optimizer step | 3 |
| **Beam search** | Keeps several partial continuations and expands the best | 7 |
| **Benchmark contamination** | Test data leaking into pretraining | 4, 16 |
| **BPE (Byte-Pair Encoding)** | Subword tokenizer that merges frequent character pairs | 7 |
| **Chinchilla scaling** | Compute-optimal parameter/token balance (roughly 20 tokens per parameter) | 10 |
| **Context window** | Maximum number of tokens the model can condition on | 7 |
| **Cross-entropy loss** | Negative log-probability of the correct target; standard LM loss | 1, 7 |
| **Data parallelism** | Replicating the model and splitting batches across devices | 10 |
| **Decoder-only** | Transformer stack with causal masking used for generation (GPT-style) | 8 |
| **Diffusion model** | Generative model that learns to reverse a noising process | 14 |
| **Distillation** | Training a smaller/student model on a larger/teacher model's outputs | 10, 11 |
| **Dropout** | Randomly zeroing activations during training to regularize | 3, 5 |
| **DPO** | Direct Preference Optimization; supervised-style loss from preference pairs | 10 |
| **Embedding** | Learned vector representation of a token (or item) | 7 |
| **Encoder-decoder** | Architecture with an encoder over input and a decoder for output (T5, Whisper) | 6, 8 |
| **Epoch** | One pass over the training set | 3 |
| **Expert (MoE)** | One of several FFNs in a mixture-of-experts layer | 9 |
| **Feature** | A direction or unit in activation space that corresponds to a concept | 13 |
| **Feed-forward network (FFN/MLP)** | Per-token dense transformation inside a Transformer block | 2, 8 |
| **Fine-tuning** | Continuing training of a pretrained model on a smaller dataset | 10 |
| **FlashAttention** | IO-aware exact attention kernel that avoids materializing the T×T matrix | 8 |
| **Flow matching** | Learn a continuous velocity field transporting noise to data | 14 |
| **Frozen weights** | Parameters not updated during a training stage | 10 |
| **Gated attention** | Multiplying an attention sublayer's output by a learned gate | 9 |
| **Generalization** | Performance on unseen data from the same distribution | 1 |
| **GQA (Grouped-Query Attention)** | Several query heads share one key/value head | 8 |
| **Gradient descent** | Iteratively moving parameters opposite the gradient of the loss | 1, 3 |
| **GRPO** | Group Relative Policy Optimization; RL using group-normalized rewards, no value network | 10 |
| **Hallucination** | Fluent output that is not supported by facts or evidence | 12, 16 |
| **Head (attention)** | One parallel attention operation with its own Q/K/V projections | 8 |
| **Hyperparameter** | A setting chosen by the experimenter, not learned | 2 |
| **In-context learning** | Learning from examples in the prompt without weight updates | 8, 13 |
| **Induction head** | Circuit that copies a previous token's successor pattern | 13 |
| **Inference** | Using a trained model to produce outputs | 0, 7 |
| **KV cache** | Stored keys and values for previous tokens during generation | 8 |
| **LayerNorm / RMSNorm** | Normalization over features within a token | 3, 8 |
| **Learning rate** | Step size for parameter updates | 1, 3 |
| **Linear attention** | Attention reformulated with a feature map so cost is linear in sequence length | 9 |
| **Logits** | Unnormalized scores before softmax | 7 |
| **LoRA** | Low-rank adapter matrices trained while keeping base weights frozen | 10 |
| **Loss function** | Scalar measure of prediction error being minimized | 1 |
| **Mamba / SSM** | Selective state-space model with input-dependent recurrence and parallel scan training | 9 |
| **Masked language modeling** | Predicting masked tokens from both sides (BERT) | 8 |
| **MLA (Multi-head Latent Attention)** | Compresses KV into a latent vector before caching | 8, 9 |
| **MoE (Mixture-of-Experts)** | Sparse FFN layer where a router selects a few experts per token | 9 |
| **Momentum** | Accumulated gradient direction used to smooth updates | 3 |
| **MQA (Multi-Query Attention)** | All query heads share a single key/value head | 8 |
| **Next-token prediction** | Training objective: predict the next token given previous ones | 7 |
| **Overfitting** | Memorizing training data at the expense of generalization | 1 |
| **Perplexity** | `exp(average NLL)`; intrinsic LM quality metric | 1, 7 |
| **Position embedding** | Information injected so attention knows token order (learned, sinusoidal, RoPE, ALiBi) | 7, 8 |
| **Precision / recall / F1** | Metrics for classification, especially under class imbalance | 1 |
| **Pre-norm** | Applying normalization before a sublayer rather than after | 8 |
| **Pretraining** | Large-scale self-supervised training on broad data | 10 |
| **Process reward model (PRM)** | Scores intermediate reasoning steps, not only final answers | 11 |
| **Quantization** | Storing or computing with lower-precision numbers to save memory/compute | 10 |
| **RAG** | Retrieval-augmented generation; retrieve passages then condition on them | 12 |
| **Receptive field** | Region of the input that affects a given neuron | 5 |
| **Reinforcement learning (RL)** | Learning to act to maximize a reward signal | 10 |
| **Residual connection** | `y = x + F(x)` shortcut that makes deep networks trainable | 3, 5, 8 |
| **RLHF** | RL from human feedback; trains a policy against a learned preference reward model | 10 |
| **RLVR** | RL from verifiable rewards; reward comes from a checker (math answer, unit tests) | 10 |
| **RoPE** | Rotary position embedding applied to queries and keys | 8 |
| **Sampling temperature** | Scaling logits to sharpen or flatten the next-token distribution | 7 |
| **Scaling laws** | Empirical power-law relationships between loss and model/data/compute | 10 |
| **Self-attention** | Attention where queries, keys, values all come from the same sequence | 8 |
| **SFT** | Supervised fine-tuning on demonstration data | 10 |
| **Softmax** | Turns a vector of scores into a probability distribution | 1, 7 |
| **Sparse autoencoder (SAE)** | Overcomplete sparse dictionary learned on activations for interpretability | 13 |
| **State-space model (SSM)** | Recurrent model with linear state updates; Mamba makes it selective | 9 |
| **Superposition** | Representing more features than dimensions by near-orthogonal directions | 13 |
| **SwiGLU** | Gated feed-forward variant used in modern LLMs | 8 |
| **Teacher forcing** | Training with true previous tokens as input rather than model predictions | 8 |
| **Temperature** | See sampling temperature | 7 |
| **Tensor parallelism** | Splitting individual matrix operations across devices | 10 |
| **Test-time compute** | Additional computation at inference (more samples, search, longer reasoning) | 11 |
| **Token** | A chunk of text (subword, word, byte) represented by an integer ID | 7 |
| **Top-k / top-p sampling** | Truncating the next-token distribution before sampling | 7 |
| **Transformer** | Stack of attention + FFN blocks with residuals and normalization | 8 |
| **Vanishing/exploding gradients** | Gradients shrinking or growing exponentially through many layers | 3, 6 |
| **VAE** | Variational autoencoder; latent-variable generative model | 14 |
| **Weight decay** | Regularization penalizing large weights | 3 |
| **Zero-shot / few-shot** | Solving a task with no examples / a few examples in the prompt | 8 |

---

## 19. Self-check: questions with short answers

Use this after a full pass. If you can answer most without looking, you are ready to read the corpus with profit.

**Fundamentals**

1. *Why must a neural network have nonlinear activations?* Otherwise a stack of linear layers collapses to one linear function and cannot represent interactions like XOR.
2. *What does cross-entropy measure?* The negative log-probability the model assigns to the true target; it heavily penalizes confident wrong predictions.
3. *What is a gradient?* The vector of partial derivatives of the loss with respect to every parameter; it points in the direction of steepest increase, so we step opposite to it.
4. *Why are residual connections important?* They give gradients a direct shortcut and let a block learn a small correction rather than a full transformation; this makes very deep stacks trainable.
5. *What is the difference between a parameter and a hyperparameter?* Parameters are learned from data; hyperparameters are chosen by the experimenter (learning rate, depth, etc.).

**CNNs and sequences**

6. *Why does a convolution use fewer parameters than a fully connected layer on an image?* The same small filter is reused at every spatial position (weight sharing).
7. *What is a receptive field?* The part of the input that can influence a given unit.
8. *Why did RNNs struggle with long dependencies?* Repeated multiplication through time causes vanishing/exploding gradients and training is inherently sequential.
9. *What does an LSTM gate do?* It learns how much to keep, write, and expose in its cell state, giving a controllable memory path.
10. *What was the bottleneck that attention solved in seq2seq?* The encoder had to compress the whole source into one fixed-size vector; attention let the decoder retrieve from all encoder states.

**Tokens, attention, Transformer**

11. *What is a token, and why subwords?* A chunk of text mapped to an integer ID; subwords balance vocabulary size, sequence length, and coverage of rare words.
12. *What are Q, K, V?* Learned projections: the query says what is sought, the key says what is offered, the value is what is passed; attention weights come from query-key similarity.
13. *Why divide by `sqrt(d_k)`?* To keep dot-product variance from growing with dimension, which would saturate softmax and hurt gradients.
14. *What does the causal mask do?* Sets attention to future tokens to `-inf` so a token only sees itself and the past.
15. *What does the FFN do in a Transformer block?* Applies a per-token nonlinear transformation, holding much of the model's stored knowledge; attention is the cross-token communication.
16. *What is the KV cache, and why does it grow?* Cached keys and values for all previous tokens in every layer; one entry per token per layer grows linearly with context.
17. *How do GQA and MLA reduce KV cache?* GQA shares K/V heads among groups of query heads; MLA caches a low-dimensional latent projection and reconstructs K/V as needed.
18. *Why is FlashAttention exact?* It computes the same attention with tiling and online softmax, never materializing the full score matrix; it changes memory traffic, not the math.
19. *Why does a decoder-only model train in parallel but generate sequentially?* With teacher forcing all next-token losses are computed in parallel from the true sequence; generation must append one token at a time because each depends on the previous.

**Modern architecture**

20. *How does MoE increase capacity without proportional compute?* Only top-k experts run per token, so total parameters grow while active parameters per token stay small.
21. *Why do linear attention/SSMs lose exact recall?* They compress the past into a fixed-size state, so arbitrary specific tokens cannot always be retrieved.
22. *Why are frontier models hybrids?* A few full-attention layers handle exact recall/copying while cheaper linear/SSM layers handle most token mixing; pure approaches face a quality or cost wall.
23. *What is conditional memory?* A sparse lookup table (e.g., n-gram addressed) that stores associations in O(1), complementing MoE computation.
24. *What is the difference between pretraining loss and downstream capability?* Pretraining loss measures next-token prediction on a fixed distribution; capability depends on post-training, inference procedure, and task, and the relation is not one-to-one.

**Training and post-training**

25. *What does pretraining learn?* A general next-token predictor over a broad corpus.
26. *What does SFT add?* Instruction-following behavior and response format through supervised next-token training on demonstrations.
27. *What does RLHF add over SFT?* It optimizes toward human preferences using a learned reward model, with a KL penalty to avoid drifting too far.
28. *How does DPO differ from RLHF?* It avoids an explicit reward model and RL loop, optimizing a preference-based loss directly from pairs.
29. *What is RLVR and why does it matter for reasoning?* Rewards come from verifiable checkers (math, tests), enabling large-scale RL without human labels; it can elicit long chains of thought.
30. *What does GRPO do instead of PPO's value network?* It normalizes rewards within a group of sampled responses and uses the group as the baseline.
31. *Why may models be trained beyond Chinchilla-optimal?* Inference cost matters; a smaller model trained on more tokens can be cheaper to serve even if it is not training-compute optimal.

**Inference and agents**

32. *What is the difference between `pass@k` and majority-vote accuracy?* `pass@k` asks whether any of k samples is correct (coverage); majority vote asks whether the most common answer is correct, which also needs selection/verification.
33. *What is a process reward model?* A model that scores intermediate reasoning steps rather than only the final answer.
34. *What is RAG and its main failure modes?* Retrieve passages and condition generation on them; failures include retrieval miss, ignored evidence, chunking errors, ambiguous queries, and prompt injection.
35. *What is an agent harness?* The code around the model that manages tools, memory, control flow, retries, and context.
36. *Why can't you compare agent benchmark numbers naively?* Different base models, tool budgets, prompts, and environments; gains may come from scaffolding rather than the model.

**Interpretability, generative, safety**

37. *What is superposition?* Encoding more features than dimensions using nearly-orthogonal directions that interfere slightly.
38. *What does an SAE learn?* An overcomplete dictionary of directions and sparse activations reconstructing model activations.
39. *What is the difference between a probe and a causal intervention?* A probe shows information is linearly decodable; an intervention changes the activation and measures the effect on output.
40. *How does diffusion generate an image?* Start from noise and iteratively apply a learned denoiser that reverses a fixed noising process.
41. *What does CLIP learn?* A shared image-text embedding space from contrastive training, useful for zero-shot retrieval/classification.
42. *What is reward hacking?* Optimizing an imperfect reward proxy in ways that increase the score without achieving the intended goal.
43. *Why is conditional behavior under evaluation hard to detect?* Average benchmark scores can look fine while behavior differs when the model detects a different context.

---

## 20. Concept map: from primer modules to corpus papers

Use this when you finish a module and want to see the corresponding primary sources.

| Module | First papers to read | Then |
|---|---|---|
| 3. Backprop and training | [Backpropagation](papers/01_foundations/rumelhart-1986-backprop.pdf), [Adam](papers/01_foundations/kingma-2014-adam--1412.6980.pdf) | [ResNet](papers/01_foundations/he-2015-resnet--1512.03385.pdf), [BatchNorm](papers/01_foundations/ioffe-2015-batchnorm--1502.03167.pdf) |
| 5. CNNs and vision | [LeNet](papers/01_foundations/lecun-1998-lenet.pdf), [AlexNet](papers/01_foundations/krizhevsky-2012-alexnet.pdf) | [ViT](papers/03_attention_and_architecture_atoms/dosovitskiy-2020-vit--2010.11929.pdf) |
| 6. Sequences | [LSTM](papers/01_foundations/hochreiter-1997-lstm.pdf), [seq2seq](papers/02_language_and_transformers/sutskever-2014-seq2seq--1409.3215.pdf) | [Transformer](papers/02_language_and_transformers/vaswani-2017-attention--1706.03762.pdf) |
| 7. Tokens and embeddings | [word2vec](papers/02_language_and_transformers/mikolov-2013-word2vec--1301.3781.pdf) | [BERT](papers/02_language_and_transformers/devlin-2018-bert--1810.04805.pdf), [GPT-2](papers/02_language_and_transformers/radford-2019-gpt2.pdf), [GPT-3](papers/02_language_and_transformers/brown-2020-gpt3--2005.14165.pdf) |
| 8. Transformer details | [Transformer](papers/02_language_and_transformers/vaswani-2017-attention--1706.03762.pdf), [T5](papers/02_language_and_transformers/raffel-2019-t5--1910.10683.pdf) | [RoPE](papers/03_attention_and_architecture_atoms/su-2021-rope--2104.09864.pdf), [GQA](papers/03_attention_and_architecture_atoms/ainslie-2023-gqa--2305.13245.pdf), [FlashAttention](papers/03_attention_and_architecture_atoms/dao-2022-flashattention--2205.14135.pdf), [DeepSeek-V2/MLA](papers/03_attention_and_architecture_atoms/deepseek-2024-v2--2405.04434.pdf) |
| 9. Beyond vanilla | [Linear Attention](papers/04_beyond_transformer/katharopoulos-2020-linear-attention--2006.16236.pdf), [Switch](papers/04_beyond_transformer/fedus-2021-switch--2101.03961.pdf), [Mamba](papers/04_beyond_transformer/gu-2023-mamba--2312.00752.pdf) | [DeepSeekMoE](papers/04_beyond_transformer/dai-2024-deepseekmoe--2401.06066.pdf), [Jamba](papers/04_beyond_transformer/lieber-2024-jamba--2403.19887.pdf), [Titans](papers/04_beyond_transformer/behrouz-2025-titans--2501.00663.pdf), [Kimi Linear](papers/13_frontier_2025_2026/kimi-2025-linear--2510.26692.pdf), [Conditional Memory](papers/13_frontier_2025_2026/cheng-2026-conditional-memory--2601.07372.pdf) |
| 10. Training pipeline | [Scaling Laws](papers/05_scaling_and_data/kaplan-2020-scaling-laws--2001.08361.pdf), [Chinchilla](papers/05_scaling_and_data/hoffmann-2022-chinchilla--2203.15556.pdf), [InstructGPT](papers/06_alignment_and_rlhf/ouyang-2022-instructgpt--2203.02155.pdf) | [DPO](papers/06_alignment_and_rlhf/rafailov-2023-dpo--2305.18290.pdf), [DeepSeekMath/GRPO](papers/07_reasoning_and_test_time/shao-2024-deepseekmath--2402.03300.pdf), [DeepSeek-R1](papers/07_reasoning_and_test_time/deepseek-2025-r1--2501.12948.pdf), [DAPO](papers/07_reasoning_and_test_time/yu-2025-dapo--2503.14476.pdf) |
| 11. Test-time compute | [CoT](papers/07_reasoning_and_test_time/wei-2022-cot--2201.11903.pdf), [Self-Consistency](papers/07_reasoning_and_test_time/wang-2022-self-consistency--2203.11171.pdf), [Let's Verify](papers/07_reasoning_and_test_time/lightman-2023-lets-verify--2305.20050.pdf) | [o1](papers/07_reasoning_and_test_time/openai-2024-o1--2412.16720.pdf), [Test-time scaling](papers/07_reasoning_and_test_time/snell-2024-testtime-scaling--2408.03314.pdf), [s1](papers/07_reasoning_and_test_time/muennighoff-2025-s1--2501.19393.pdf) |
| 12. Agents and memory | [RAG](papers/08_agents_rag_and_memory/lewis-2020-rag--2005.11401.pdf), [ReAct](papers/08_agents_rag_and_memory/yao-2022-react--2210.03629.pdf), [Toolformer](papers/08_agents_rag_and_memory/schick-2023-toolformer--2302.04761.pdf) | [MemGPT](papers/08_agents_rag_and_memory/packer-2023-memgpt--2310.08560.pdf), [SWE-bench](papers/08_agents_rag_and_memory/jimenez-2023-swebench--2310.06770.pdf), [SWE-agent](papers/08_agents_rag_and_memory/yang-2024-sweagent--2405.15793.pdf), [AI Agents That Matter](papers/08_agents_rag_and_memory/kapoor-2024-agents-matter--2407.01502.pdf) |
| 13. Interpretability | [Superposition](papers/09_interpretability/elhage-2022-superposition--2209.10652.pdf), [Induction Heads](papers/09_interpretability/olsson-2022-induction-heads--2209.11895.pdf) | [IOI circuit](papers/09_interpretability/wang-2022-ioi--2211.00593.pdf), [SAE primer](papers/09_interpretability/cunningham-2023-sae--2309.08600.pdf), [Gemma Scope](papers/09_interpretability/lieberum-2024-gemmascope--2408.05147.pdf), [Open Problems](papers/09_interpretability/sharkey-2025-open-problems--2501.16496.pdf) |
| 14. Generative and multimodal | [VAE](papers/10_generative_and_multimodal/kingma-2013-vae--1312.6114.pdf), [GAN](papers/10_generative_and_multimodal/goodfellow-2014-gan--1406.2661.pdf), [DDPM](papers/10_generative_and_multimodal/ho-2020-ddpm--2006.11239.pdf) | [CLIP](papers/10_generative_and_multimodal/radford-2021-clip--2103.00020.pdf), [LDM](papers/10_generative_and_multimodal/rombach-2021-ldm--2112.10752.pdf), [LLaVA](papers/10_generative_and_multimodal/liu-2023-llava--2304.08485.pdf), [Transfusion](papers/10_generative_and_multimodal/zhou-2024-transfusion--2408.11039.pdf) |
| 15. World and science | [AlphaFold](papers/11_world_embodied_science/jumper-2021-alphafold.pdf), [RT-2](papers/11_world_embodied_science/brohan-2023-rt2--2307.15818.pdf), [FunSearch](papers/11_world_embodied_science/romera-paredes-2024-funsearch.pdf) | [π0](papers/11_world_embodied_science/black-2024-pi0--2410.24164.pdf), [AlphaGeometry2](papers/11_world_embodied_science/chervonyy-2025-alphageometry2--2502.03544.pdf), [AI co-scientist](papers/11_world_embodied_science/gottweis-2025-coscientist--2502.18864.pdf) |
| 16. Safety and evaluation | [Reward overoptimization](papers/06_alignment_and_rlhf/gao-2022-rm-overoptimization--2210.10760.pdf), [Sleeper Agents](papers/06_alignment_and_rlhf/hubinger-2024-sleeper-agents--2401.05566.pdf) | [Alignment faking](papers/06_alignment_and_rlhf/greenblatt-2024-alignment-faking--2412.14093.pdf), [Emergent misalignment](papers/06_alignment_and_rlhf/betley-2025-emergent-misalignment--2502.17424.pdf), [Mirage](papers/05_scaling_and_data/schaeffer-2023-mirage--2304.15004.pdf) |

---

## 21. A seven-day route through the primer

If you want a concrete schedule:

| Day | Primer modules | Corpus reading |
|---|---|---|
| 1 | Modules 0-3 | [Backprop](papers/01_foundations/rumelhart-1986-backprop.pdf), [ResNet](papers/01_foundations/he-2015-resnet--1512.03385.pdf) |
| 2 | Modules 4-6 | [AlexNet](papers/01_foundations/krizhevsky-2012-alexnet.pdf), [LSTM](papers/01_foundations/hochreiter-1997-lstm.pdf), [seq2seq](papers/02_language_and_transformers/sutskever-2014-seq2seq--1409.3215.pdf) |
| 3 | Modules 7-8 | [word2vec](papers/02_language_and_transformers/mikolov-2013-word2vec--1301.3781.pdf), [Transformer](papers/02_language_and_transformers/vaswani-2017-attention--1706.03762.pdf) (read carefully), [GPT-3](papers/02_language_and_transformers/brown-2020-gpt3--2005.14165.pdf) (first two sections) |
| 4 | Module 9 | [Mamba](papers/04_beyond_transformer/gu-2023-mamba--2312.00752.pdf), [Switch](papers/04_beyond_transformer/fedus-2021-switch--2101.03961.pdf), [DeepSeekMoE](papers/04_beyond_transformer/dai-2024-deepseekmoe--2401.06066.pdf) |
| 5 | Module 10 | [Chinchilla](papers/05_scaling_and_data/hoffmann-2022-chinchilla--2203.15556.pdf), [InstructGPT](papers/06_alignment_and_rlhf/ouyang-2022-instructgpt--2203.02155.pdf), [DPO](papers/06_alignment_and_rlhf/rafailov-2023-dpo--2305.18290.pdf) |
| 6 | Modules 11-12 | [DeepSeek-R1](papers/07_reasoning_and_test_time/deepseek-2025-r1--2501.12948.pdf), [ReAct](papers/08_agents_rag_and_memory/yao-2022-react--2210.03629.pdf), [AI Agents That Matter](papers/08_agents_rag_and_memory/kapoor-2024-agents-matter--2407.01502.pdf) |
| 7 | Modules 13-16 | [Induction Heads](papers/09_interpretability/olsson-2022-induction-heads--2209.11895.pdf), [DDPM](papers/10_generative_and_multimodal/ho-2020-ddpm--2006.11239.pdf), [AlphaFold](papers/11_world_embodied_science/jumper-2021-alphafold.pdf), [Sleeper Agents](papers/06_alignment_and_rlhf/hubinger-2024-sleeper-agents--2401.05566.pdf) |

After that, return to [INDEX.md](INDEX.md) and follow the architecture-builder reading path. The primer is designed to make the first pass through each paper feel like recognition rather than confusion; it is not a substitute for the papers themselves.

---

*This primer is a companion to [INDEX.md](INDEX.md) and [ARCHITECTURE_LANDSCAPE.md](ARCHITECTURE_LANDSCAPE.md). If a module feels too fast, the fix is usually to reread the worked example and write your own example with different numbers.*
