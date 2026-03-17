"""
vocabulary.py
=============
Builds and stores the word<->index mapping and frequency statistics
needed by every other component.

Design decisions:
- Words sorted by descending frequency so frequent words get low indices.
  This makes debugging easier (printing the first few indices gives you
  the most common words) and keeps the negative sampling table intuitive.
- Frequencies stored as a float32 NumPy array indexed by word index,
  so dataset.py can do vectorised arithmetic without any Python loops.
- OOV words are silently dropped in encode().  The caller never needs
  to handle unknown tokens; the corpus has already been filtered.
"""

import collections
from pathlib import Path

import numpy as np


class Vocabulary:
    """
    Bidirectional word<->index mapping with frequency statistics.

    Attributes
    ----------
    word2idx : dict[str, int]
        Maps a word string to its integer index (0-based).
    idx2word : list[str]
        Reverse map: idx2word[i] gives the word at index i.
    frequencies : np.ndarray, shape (V,), dtype float32
        frequencies[i] = count(word_i) / total_corpus_tokens
        (computed over the filtered vocabulary, i.e. after min_count pruning)
    vocab_size : int
        Number of unique words kept (i.e. with count >= min_count).
    """

    def __init__(self, min_count: int = 5):
        self.min_count = min_count
        self.word2idx: dict[str, int] = {}
        self.idx2word: list[str] = []
        self.frequencies: np.ndarray | None = None
        self.vocab_size: int = 0

    # ------------------------------------------------------------------
    # Building
    # ------------------------------------------------------------------

    def build(self, tokens: list[str]) -> None:
        """
        Construct the vocabulary from a flat list of token strings.

        Steps
        -----
        1. Count all tokens in a single O(N) pass via collections.Counter.
        2. Discard words whose count < self.min_count.
        3. Sort remaining words by descending frequency (ties broken
           alphabetically for reproducibility).
        4. Assign integer indices 0, 1, 2, … in that order.
        5. Compute the normalised frequency array (counts / total).
           NOTE: 'total' is the sum of kept-word counts, not the raw
           corpus length, so the frequencies sum to 1.0 over the vocab.
           This matches what the paper uses for the subsampling formula.

        Parameters
        ----------
        tokens : list[str]
            The full (unsplit, already tokenised) corpus as a flat list.
        """
        raw_counts = collections.Counter(tokens)

        # Filter by minimum count
        filtered = {w: c for w, c in raw_counts.items() if c >= self.min_count}
        if not filtered:
            raise ValueError(
                f"No words survived min_count={self.min_count}. "
                "Try lowering min_count or using a larger corpus."
            )

        # Sort: primary key = descending count, secondary = word (alphabetical)
        sorted_words = sorted(filtered.items(), key=lambda wc: (-wc[1], wc[0]))

        # Assign indices
        self.idx2word = [w for w, _ in sorted_words]
        self.word2idx = {w: i for i, w in enumerate(self.idx2word)}
        self.vocab_size = len(self.idx2word)

        # Frequency array (float32 to halve memory vs float64)
        counts_arr = np.array([c for _, c in sorted_words], dtype=np.float32)
        self.frequencies = counts_arr / counts_arr.sum()

    # ------------------------------------------------------------------
    # Encoding / Decoding
    # ------------------------------------------------------------------

    def encode(self, tokens: list[str]) -> np.ndarray:
        """
        Convert a list of token strings to an int32 index array.

        Words not in the vocabulary (OOV — either because they were below
        min_count or because they never appeared during build()) are
        silently dropped.  This keeps the caller simple and avoids the
        need for a special <UNK> token in the index space.

        Returns
        -------
        np.ndarray, dtype int32
            Indices of all in-vocabulary tokens, in order.
        """
        indices = [self.word2idx[t] for t in tokens if t in self.word2idx]
        return np.array(indices, dtype=np.int32)

    def decode(self, indices: np.ndarray) -> list[str]:
        """Convert an array of indices back to word strings."""
        return [self.idx2word[i] for i in indices]

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save(self, path: str | Path) -> None:
        """
        Save the vocabulary to a .npz file.

        We store idx2word as a Unicode array so it can be reloaded without
        the original Python list.  Frequencies are stored as float32.
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            path,
            idx2word=np.array(self.idx2word),      # shape (V,), dtype '<U...'
            frequencies=self.frequencies,           # shape (V,), dtype float32
            min_count=np.array(self.min_count),
        )
        print(f"Vocabulary saved to {path}  (vocab_size={self.vocab_size})")

    @classmethod
    def load(cls, path: str | Path) -> "Vocabulary":
        """Reload a vocabulary that was previously saved with .save()."""
        path = Path(path)
        data = np.load(path, allow_pickle=False)
        vocab = cls(min_count=int(data["min_count"]))
        vocab.idx2word = list(data["idx2word"])
        vocab.word2idx = {w: i for i, w in enumerate(vocab.idx2word)}
        vocab.frequencies = data["frequencies"].astype(np.float32)
        vocab.vocab_size = len(vocab.idx2word)
        return vocab

    # ------------------------------------------------------------------
    # Dunder helpers
    # ------------------------------------------------------------------

    def __len__(self) -> int:
        return self.vocab_size

    def __contains__(self, word: str) -> bool:
        return word in self.word2idx

    def __repr__(self) -> str:
        top5 = self.idx2word[:5] if self.vocab_size >= 5 else self.idx2word
        return (
            f"Vocabulary(vocab_size={self.vocab_size}, "
            f"min_count={self.min_count}, "
            f"top5={top5})"
        )
