# Word2Vec (Skip-gram with Negative Sampling) — Pure NumPy

An implementation of Word2Vec from scratch using only NumPy.  No PyTorch, no TensorFlow, no scikit-learn in the training path.

**Variant:** Skip-gram with Negative Sampling (SGNS)
**Dataset:** [Text8](http://mattmahoney.net/dc/text8.zip) — a preprocessed Wikipedia slice, the standard word2vec benchmark

---

## Table of Contents

1. [Mathematical Background](#mathematical-background)
2. [Architecture & Design Decisions](#architecture--design-decisions)
3. [Hyperparameters](#hyperparameters)
4. [Installation & Usage](#installation--usage)
5. [Project Structure](#project-structure)
6. [Expected Results](#expected-results)
7. [Possible Optimisations](#possible-optimisations)
8. [References](#references)

---

## Mathematical Background

### The Problem

Given a large corpus of text, learn a real-valued vector for every word such that words with similar meanings have similar vectors (high cosine similarity).

### Skip-gram Model

For a centre word `c` at position `i`, the skip-gram model tries to predict the surrounding context words within a window of radius `r`:

```
P(context | centre) = ∏_{-r ≤ j ≤ r, j≠0} P(w_{i+j} | w_i)
```

Maximising this over the entire corpus gives us the training objective.

### Why Negative Sampling?

The "pure" objective requires computing a softmax over the full vocabulary V at every step — O(V) per pair, which is prohibitive for V ≈ 70,000.

**Negative Sampling** (NEG) replaces the softmax with K+1 binary classification problems.  For each positive pair (c, o), we sample K "noise" words from a background distribution and train the model to:

- assign a HIGH score to the real context word (positive)
- assign LOW scores to the K noise words (negatives)

### SGNS Objective

For a single (centre c, context o) pair with K negative samples {n₁, …, n_K}:

```
L(c, o) = log σ(u_c · v_o)  +  Σ_{k=1}^{K} log σ(−u_c · v_{n_k})
```

We **maximise** L, equivalently **minimise** −L.  Here:

- `u_c = W_in[c]` — the centre-word embedding (row c of the input matrix)
- `v_o = W_out[o]` — the context-word embedding (row o of the output matrix)
- `σ(x) = 1 / (1 + e^{−x})` — sigmoid function

This is equation (4) in Mikolov et al. (2013).

### Gradient Derivation (from First Principles)

Let `s_pos = u_c · v_o` and `s_k = u_c · v_{n_k}`.

We need three gradients.  Using the identities:

```
d/dx [log σ(x)]      =  1 − σ(x)   =  σ(−x)
d/dx [log σ(−x)]     = −σ(x)
```

**Gradient w.r.t. u_c (centre word):**

```
∂(−L)/∂u_c  =  −(1 − σ(s_pos)) · v_o        ← from positive term
              +  Σ_k σ(s_k) · v_{n_k}         ← from each negative term

            =  (σ(s_pos) − 1) · v_o  +  Σ_k σ(s_k) · v_{n_k}
```

Intuition: the first term pushes `u_c` toward `v_o` (positive signal);
the second pushes `u_c` away from each negative `v_{n_k}`.

**Gradient w.r.t. v_o (positive context):**

```
∂(−L)/∂v_o  =  (σ(s_pos) − 1) · u_c
```

**Gradient w.r.t. v_{n_k} (each negative):**

```
∂(−L)/∂v_{n_k}  =  σ(s_k) · u_c
```

### Vectorised Batch Form

For a batch of B pairs with K negatives each:

| Symbol | Shape | Meaning |
|--------|-------|---------|
| `u_c` | (B, D) | Centre word embeddings |
| `v_o` | (B, D) | Context word embeddings |
| `v_neg` | (B, K, D) | Negative sample embeddings |
| `pos_scores` | (B,) | `(u_c * v_o).sum(axis=1)` |
| `neg_scores` | (B, K) | `einsum('bd,bkd->bk', u_c, v_neg)` |
| `sig_pos` | (B,) | `σ(pos_scores)` |
| `sig_neg` | (B, K) | `σ(neg_scores)` |

Gradients:
```
grad_uc   = (sig_pos − 1)[:, None] * v_o  +  (sig_neg[:,:,None] * v_neg).sum(1)
grad_vo   = (sig_pos − 1)[:, None] * u_c
grad_vneg = sig_neg[:, :, None] * u_c[:, None, :]
```

---

## Architecture & Design Decisions

### Two Embedding Matrices

The model maintains two matrices of shape (V, D):

- **W_in**: Looked up by the centre word.  Used as the final word embedding after training.
- **W_out**: Looked up by context and negative words.  Discarded after training.

This asymmetry follows the original paper and is essential for the negative sampling formulation to work correctly (otherwise the model would trivially satisfy the objective by making the same word's two copies identical).

### Initialisation

- **W_in**: `Uniform(−1/(2D), 1/(2D))` — keeps initial dot products near 0, so σ ≈ 0.5 and gradients start at near-maximum magnitude.
- **W_out**: zeros — the first gradient immediately breaks symmetry.

### Subsampling of Frequent Words (Paper eq. 5)

Words like "the" appear so often that they add little semantic signal.  We discard each occurrence of word w with probability:

```
P_discard(w) = 1 − √(t / f(w))
```

where f(w) is the word's corpus frequency and t = 1e-4.  This:
- Reduces the corpus by ~40-50% (speeds up training)
- Improves rare-word embeddings (rare words see more useful context)

Subsampling is applied fresh at the start of each epoch with a new random mask, acting as mild data augmentation.

### Dynamic Window Size

For each centre word, the context window radius is sampled uniformly:
```
radius ~ Uniform(1, window_size)
```
This implicitly weights closer words more heavily: a word at distance d is included in `(window_size − d + 1) / window_size` of all windows.

### Negative Sampling Table

We pre-compute a table of 10M integers where word `w` occupies a fraction proportional to `f(w)^0.75` of the slots.  Sampling is then O(1): draw a random integer in [0, 10M) and look up the table.

The 0.75 exponent smooths the distribution: without it, very frequent words would dominate as negatives, and rare words would almost never appear.

### Why `np.add.at` instead of fancy-index assignment

```python
# WRONG: silently ignores duplicate indices
W_in[center_ids] -= lr * grad_uc

# CORRECT: accumulates all contributions
np.add.at(W_in, center_ids, -lr * grad_uc)
```

If word 0 appears twice as a centre in the same batch, `W_in[[0, 0]] -= grads` only applies the last gradient.  `np.add.at` accumulates both.

---

## Hyperparameters

All values follow Mikolov et al. (2013) unless noted.

| Parameter | Value | Paper Source |
|-----------|-------|-------------|
| `embed_dim` | 300 | §4: "best results with 300 dimensions" |
| `window_size` | 5 | §3.1: window of 5 in all experiments |
| `num_negatives` | 10 | §2.2: K=5-20 for small datasets |
| `min_count` | 5 | §3: discard words with count < 5 |
| `subsample_t` | 1e-4 | eq.(5): range 1e-5 to 1e-3 |
| `lr_start` | 0.025 | §3: starting learning rate |
| `lr_floor` | 2.5e-5 | §3: lr decays to 0.0001 × start |
| `neg_smoothing_exp` | 0.75 | §2.2: empirically optimal |
| `epochs` | 5 | Common for text8 convergence |
| `batch_size` | 512 | Not in paper; balances BLAS utilisation |

---

## Installation & Usage

### Prerequisites

```bash
pip install -r requirements.txt
# numpy, matplotlib, requests, tqdm, pytest
```

### Step 1: Download the data

```bash
python scripts/download_data.py
# Downloads ~17MB zip, extracts to data/text8 (~100MB)
```

### Step 2: Train

```bash
# Full training (5 epochs, ~5-10 hours on a modern CPU)
python train.py

# Quick smoke test (500K tokens, finishes in minutes)
python train.py --debug --epochs 1 --embed-dim 50

# Custom hyperparameters
python train.py --embed-dim 100 --epochs 3 --num-negatives 5 --batch-size 1024
```

### Step 3: Run the tests

```bash
pytest tests/ -v
# The gradient check in test_model.py is the key correctness test
```

### Step 4: Evaluate a saved model

```bash
python train.py --evaluate checkpoints/final_model.npz

# With Google analogy benchmark (download questions-words.txt first)
python train.py --evaluate checkpoints/final_model.npz \
    --analogy-file data/questions-words.txt

# With t-SNE plot
python train.py --evaluate checkpoints/final_model.npz --tsne
```

---

## Project Structure

```
word2vec-numpy/
├── README.md
├── requirements.txt
├── train.py                     ← CLI entry point
├── src/
│   ├── vocabulary.py            ← word↔index mapping, frequency arrays
│   ├── dataset.py               ← subsampling, pair generation, neg-sample table
│   ├── model.py                 ← SGNS: forward, backward, SGD update
│   ├── trainer.py               ← training loop, LR schedule, checkpointing
│   └── evaluate.py              ← similarity, analogies, t-SNE
├── scripts/
│   └── download_data.py         ← fetches text8.zip
├── tests/
│   ├── test_vocabulary.py
│   ├── test_dataset.py
│   └── test_model.py            ← gradient check (most important test)
├── data/                        ← text8 corpus (not committed)
└── checkpoints/                 ← saved models (not committed)
```

---

## Expected Results

After 5 epochs on text8 (embed_dim=300, window=5, K=10):

**Loss curve**: decreases from ~7.0 at step 0 to ~3.5-4.0 by the end of epoch 1, continuing to ~3.0 by epoch 5.

**most_similar("king")**: queen, prince, emperor, throne, duke, …
**most_similar("france")**: germany, spain, italy, england, europe, …
**most_similar("computer")**: computers, software, hardware, ibm, …

**Analogy (3CosAdd)**:
- `king − man + woman` → queen
- `paris − france + germany` → berlin
- `good − better + bad` → worse

**Google Analogy Benchmark** (questions-words.txt):
- Semantic analogies (capital-country, currency, etc.): ~60-65%
- Syntactic analogies (superlatives, comparatives, etc.): ~55-60%
- Overall: ~60%

*(Exact numbers vary by random seed and hardware floating-point behaviour.)*

---

## Possible Optimisations

### Speed

1. **Multi-threading**: The original C word2vec uses `pthreads` to run one thread per CPU core.  NumPy releases the GIL for most BLAS operations, so `concurrent.futures.ThreadPoolExecutor` could parallelize batch processing.

2. **Cython / Numba**: The Python loop in `pair_generator` is the main bottleneck.  A Cython or Numba JIT version would match C speed.

3. **Larger batches on float32**: Modern CPUs have AVX2/AVX-512 SIMD that processes 8/16 float32 values simultaneously.  Larger batches (4096+) better saturate the SIMD pipeline.

4. **Precompute all pairs**: If RAM permits, generating all pairs upfront and shuffling enables better random access patterns during training.

### Quality

1. **Use W_in + W_out**: Averaging the two embedding matrices often improves downstream task accuracy slightly.

2. **Hierarchical Softmax**: An alternative training objective that doesn't approximate — uses a Huffman tree to compute exact probabilities in O(log V) per pair instead of O(V).

3. **Adam optimizer**: Adaptive learning rates can speed convergence, though vanilla SGD with the paper's linear decay is surprisingly competitive on this task.

4. **Larger vocab / more epochs**: text8 with min_count=1 and 10 epochs gives measurably better embeddings.

5. **Dynamic negative count**: Some implementations linearly increase K during training as the model improves.

### Memory

- Use `memmap` arrays for the embedding matrices to support V > 1M without running out of RAM.
- Store the negative sampling table as `int32` (already done) rather than `int64` to halve its memory usage.

---

## References

1. Mikolov, T., Sutskever, I., Chen, K., Corrado, G., Dean, J. (2013).
   **Distributed Representations of Words and Phrases and their Compositionality**.
   arXiv:1310.4915.

2. Mikolov, T., Chen, K., Corrado, G., Dean, J. (2013).
   **Efficient Estimation of Word Representations in Vector Space**.
   arXiv:1301.3781.

3. Goldberg, Y., & Levy, O. (2014).
   **word2vec Explained: Deriving Mikolov et al.'s Negative-Sampling Word-Embedding Method**.
   arXiv:1402.3722.

4. Levy, O., & Goldberg, Y. (2014).
   **Linguistic Regularities in Sparse and Explicit Word Representations**.
   Proceedings of CoNLL 2014.
