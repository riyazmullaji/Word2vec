"""
dataset.py
==========
Three preprocessing algorithms required by SGNS training:

1. Subsampling of frequent words   (Mikolov 2013, eq. 5)
2. Streaming (center, context) pair generation with dynamic window
3. Negative Sampling Table         (Mikolov 2013, §2.2)

Why these live in a separate file from model.py
-----------------------------------------------
The model knows nothing about how training pairs are generated or
how negative samples are drawn.  Keeping these concerns separate means
we can swap in a different corpus / sampling strategy without touching
the mathematical core.
"""

from __future__ import annotations

import numpy as np

from .vocabulary import Vocabulary


# ---------------------------------------------------------------------------
# 1. Subsampling
# ---------------------------------------------------------------------------

def subsample(
    encoded_tokens: np.ndarray,
    frequencies: np.ndarray,
    t: float = 1e-4,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """
    Probabilistically discard frequent words from the encoded corpus.

    Formula (Mikolov et al. 2013, eq. 5)
    -------------------------------------
        P_discard(w) = 1 - sqrt(t / f(w))

    where f(w) is the word's frequency in the corpus and t is a threshold
    (paper uses values in [1e-5, 1e-3]; we default to 1e-4).

    Intuition
    ---------
    Words like "the" appear so often that seeing them contributes almost
    nothing to the model's understanding of semantics.  Removing them ~90%
    of the time speeds up training AND improves rare-word embeddings because
    the rare words now appear more often relative to their useful neighbours.

    Implementation
    --------------
    Fully vectorised: no Python loop over the corpus.

        discard_probs = 1.0 - np.sqrt(t / frequencies[encoded_tokens])
        keep_mask     = rng.random(len(encoded_tokens)) > discard_probs

    Parameters
    ----------
    encoded_tokens : np.ndarray, shape (N,), dtype int32
        The full corpus as integer indices (output of Vocabulary.encode).
    frequencies : np.ndarray, shape (V,), dtype float32
        Word frequencies, indexed by word index.
    t : float
        Subsampling threshold.  Lower = more aggressive removal.
    rng : np.random.Generator, optional
        Pass an explicit generator for reproducibility (seeded tests).

    Returns
    -------
    np.ndarray, shape (M,), dtype int32
        The subsampled corpus (M <= N).
    """
    if rng is None:
        rng = np.random.default_rng()

    # Compute discard probability for every token position
    # clip to [0, 1]: words with f(w) <= t get prob <= 0, i.e. never discarded
    freq_of_each_token = frequencies[encoded_tokens]           # shape (N,)
    discard_probs = 1.0 - np.sqrt(t / np.maximum(freq_of_each_token, t))
    discard_probs = np.clip(discard_probs, 0.0, 1.0)

    # Random draw: keep token if uniform sample > discard probability
    keep_mask = rng.random(len(encoded_tokens), dtype=np.float32) > discard_probs
    return encoded_tokens[keep_mask]


# ---------------------------------------------------------------------------
# 2. Streaming pair generator
# ---------------------------------------------------------------------------

def pair_generator(
    tokens: np.ndarray,
    window_size: int = 5,
    batch_size: int = 512,
    rng: np.random.Generator | None = None,
):
    """
    Yield mini-batches of (center, context) index pairs.

    Dynamic window
    --------------
    For each center word at position i, the actual window radius is sampled:

        radius ~ Uniform(1, window_size)   [both endpoints inclusive]

    This is not an accident.  The dynamic window implicitly gives closer
    context words higher expected weight — each position j at distance d
    from the center is included in (window_size - d + 1) / window_size
    of all windows, so nearby words appear more often as training signal.
    This detail is described in Mikolov et al. 2013 §3.1 and matters
    for embedding quality.

    Memory efficiency
    -----------------
    For text8 with window=5, the full pair set is ~100M pairs × 8 bytes
    ≈ 800 MB.  We never materialise this.  Instead, this generator fills a
    buffer of `batch_size` pairs and yields it as an (B, 2) int32 array,
    so memory usage is O(batch_size) regardless of corpus size.

    Parameters
    ----------
    tokens : np.ndarray, shape (N,), dtype int32
        Subsampled, encoded corpus.
    window_size : int
        Maximum window radius (paper default: 5).
    batch_size : int
        Number of pairs per yielded batch.
    rng : np.random.Generator, optional

    Yields
    ------
    np.ndarray, shape (B, 2), dtype int32
        Each row is [center_idx, context_idx].
        The last batch may have B < batch_size.
    """
    if rng is None:
        rng = np.random.default_rng()

    N = len(tokens)
    buffer_center  = np.empty(batch_size, dtype=np.int32)
    buffer_context = np.empty(batch_size, dtype=np.int32)
    buf_pos = 0

    for i in range(N):
        center = tokens[i]
        # Dynamic window: sample actual radius for this center word
        radius = rng.integers(1, window_size + 1)   # [1, window_size]
        lo = max(0, i - radius)
        hi = min(N, i + radius + 1)

        for j in range(lo, hi):
            if j == i:
                continue
            buffer_center[buf_pos]  = center
            buffer_context[buf_pos] = tokens[j]
            buf_pos += 1

            if buf_pos == batch_size:
                batch = np.stack([buffer_center, buffer_context], axis=1)
                yield batch
                buf_pos = 0

    # Yield any remaining pairs in the buffer
    if buf_pos > 0:
        batch = np.stack(
            [buffer_center[:buf_pos], buffer_context[:buf_pos]], axis=1
        )
        yield batch


# ---------------------------------------------------------------------------
# 3. Negative Sampling Table
# ---------------------------------------------------------------------------

class NegativeSamplingTable:
    """
    O(1) negative sample lookup using a pre-computed integer table.

    Why not np.random.choice(vocab_size, p=distribution)?
    -------------------------------------------------------
    `np.random.choice` with a non-uniform `p` internally computes a
    cumulative sum and then does a binary search — O(V) per call.
    For V=70,000 and millions of training steps this is the dominant cost.

    The table trick (from the original word2vec C code):
    1. Build a 1-D integer array of size TABLE_SIZE.
    2. Word w occupies a contiguous block of
           round(f(w)^0.75 / Z * TABLE_SIZE)
       slots in the table, where Z is the normalisation constant.
    3. During training, draw a random integer in [0, TABLE_SIZE) and
       look it up in O(1).

    The 0.75 exponent
    -----------------
    It smooths the unigram distribution toward uniform.
    Without it, a word appearing 1000× more than another would be sampled
    1000× more often as a negative.  With the 0.75 exponent the ratio is
    only ~178×, giving rare words a better chance of appearing as negatives
    and preventing the model from ignoring them completely.

    Memory
    ------
    TABLE_SIZE=10,000,000 × 4 bytes (int32) = 40 MB.
    The paper uses 10^8 (400 MB); 10^7 gives sufficiently accurate
    sampling on typical hardware.
    """

    TABLE_SIZE: int = 10_000_000

    def __init__(self, frequencies: np.ndarray):
        """
        Parameters
        ----------
        frequencies : np.ndarray, shape (V,), dtype float32
            Word frequencies from Vocabulary (sum to 1.0).
        """
        # Apply 0.75 smoothing and re-normalise
        smoothed = frequencies.astype(np.float64) ** 0.75   # float64 for accuracy
        smoothed /= smoothed.sum()

        # Compute how many table slots each word gets
        slot_counts = np.round(smoothed * self.TABLE_SIZE).astype(np.int64)
        # Rounding can cause the total to differ from TABLE_SIZE by ±V;
        # adjust the most-frequent word to compensate.
        slot_counts[0] += self.TABLE_SIZE - slot_counts.sum()
        slot_counts = np.maximum(slot_counts, 0)             # no negative slots

        # Build the table: word i occupies slot_counts[i] consecutive slots
        # np.repeat is more memory-efficient than a Python loop
        word_indices = np.arange(len(frequencies), dtype=np.int32)
        self.table = np.repeat(word_indices, slot_counts)    # shape (TABLE_SIZE,)

        # Shuffle so that consecutive lookups are uncorrelated.
        # (Technically not required — random index access already decorrelates —
        # but it makes the distribution visually uniform in debugging.)
        rng = np.random.default_rng(42)
        rng.shuffle(self.table)

        self._rng = np.random.default_rng()

    def sample(self, n: int, k: int) -> np.ndarray:
        """
        Draw n×k negative sample indices.

        Parameters
        ----------
        n : int  — batch size
        k : int  — number of negatives per training pair

        Returns
        -------
        np.ndarray, shape (n, k), dtype int32
        """
        idx = self._rng.integers(0, len(self.table), size=n * k)
        return self.table[idx].reshape(n, k)

    def set_rng(self, rng: np.random.Generator) -> None:
        """Replace the internal RNG (useful for seeded tests)."""
        self._rng = rng
