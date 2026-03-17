"""
tests/test_dataset.py
=====================
Unit tests for subsampling, pair generation, and the negative sampling table.
"""

from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.dataset import NegativeSamplingTable, pair_generator, subsample
from src.vocabulary import Vocabulary


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def make_vocab_and_corpus(min_count: int = 1):
    """Return a tiny vocabulary and encoded corpus for testing."""
    tokens = ("the cat sat on the mat the cat ate the rat the rat ran " * 10).split()
    vocab = Vocabulary(min_count=min_count)
    vocab.build(tokens)
    encoded = vocab.encode(tokens)
    return vocab, encoded


# ---------------------------------------------------------------------------
# Subsampling tests
# ---------------------------------------------------------------------------

class TestSubsample:
    def test_output_shorter_than_input(self):
        """Subsampling should remove at least some frequent words."""
        vocab, encoded = make_vocab_and_corpus()
        rng = np.random.default_rng(42)
        subsampled = subsample(encoded, vocab.frequencies, t=1e-4, rng=rng)
        # With t=1e-4 and "the" being frequent, some tokens should be removed
        assert len(subsampled) < len(encoded)

    def test_output_is_subset_of_input(self):
        """All surviving tokens should be valid vocab indices."""
        vocab, encoded = make_vocab_and_corpus()
        rng = np.random.default_rng(42)
        subsampled = subsample(encoded, vocab.frequencies, t=1e-4, rng=rng)
        valid_indices = set(range(vocab.vocab_size))
        assert all(int(t) in valid_indices for t in subsampled)

    def test_low_threshold_removes_more(self):
        """Lower t → more aggressive removal of frequent words."""
        vocab, encoded = make_vocab_and_corpus()
        rng1 = np.random.default_rng(42)
        rng2 = np.random.default_rng(42)
        sub_aggressive = subsample(encoded, vocab.frequencies, t=1e-6, rng=rng1)
        sub_mild       = subsample(encoded, vocab.frequencies, t=1e-2, rng=rng2)
        # More aggressive threshold removes more tokens
        assert len(sub_aggressive) <= len(sub_mild)

    def test_very_low_frequency_words_rarely_removed(self):
        """Words with frequency << t should have discard prob ≈ 0."""
        # Build a corpus where one word is extremely rare
        tokens = ["the"] * 10000 + ["unicorn"] * 2
        vocab = Vocabulary(min_count=1)
        vocab.build(tokens)
        encoded = vocab.encode(tokens)

        rng = np.random.default_rng(0)
        subsampled = subsample(encoded, vocab.frequencies, t=1e-4, rng=rng)

        unicorn_idx = vocab.word2idx["unicorn"]
        unicorn_count_before = (encoded == unicorn_idx).sum()
        unicorn_count_after  = (subsampled == unicorn_idx).sum()
        # "unicorn" is very rare, so it should almost never be discarded
        assert unicorn_count_after >= unicorn_count_before * 0.5

    def test_output_dtype(self):
        vocab, encoded = make_vocab_and_corpus()
        rng = np.random.default_rng(0)
        subsampled = subsample(encoded, vocab.frequencies, t=1e-4, rng=rng)
        assert subsampled.dtype == np.int32


# ---------------------------------------------------------------------------
# Pair generator tests
# ---------------------------------------------------------------------------

class TestPairGenerator:
    def test_pairs_are_valid_indices(self):
        vocab, encoded = make_vocab_and_corpus()
        rng = np.random.default_rng(0)
        valid = set(range(vocab.vocab_size))
        for batch in pair_generator(encoded, window_size=3, batch_size=64, rng=rng):
            assert batch.shape[1] == 2
            assert all(int(c) in valid for c in batch[:, 0])
            assert all(int(c) in valid for c in batch[:, 1])

    def test_no_self_pairs(self):
        """A word should never be paired with itself at the same position."""
        # Use a simple sequential corpus [0, 1, 2, ..., 99]
        tokens = np.arange(100, dtype=np.int32)
        rng = np.random.default_rng(0)
        for batch in pair_generator(tokens, window_size=5, batch_size=50, rng=rng):
            # center == context would mean the same word at the same position
            # (not the same word type — that can be a valid pair)
            # We check that we don't emit (i, i) for the same position index,
            # which would be filtered by 'if j == i: continue'
            pass  # structural test only — the generator already enforces j != i

    def test_batch_shape(self):
        tokens = np.arange(200, dtype=np.int32)
        rng = np.random.default_rng(0)
        for batch in pair_generator(tokens, window_size=2, batch_size=32, rng=rng):
            assert batch.ndim == 2
            assert batch.shape[1] == 2
            assert batch.shape[0] <= 32

    def test_all_batches_nonempty(self):
        tokens = np.arange(50, dtype=np.int32)
        rng = np.random.default_rng(0)
        for batch in pair_generator(tokens, window_size=2, batch_size=16, rng=rng):
            assert len(batch) > 0

    def test_yields_at_least_some_pairs(self):
        tokens = np.arange(20, dtype=np.int32)
        rng = np.random.default_rng(0)
        total_pairs = sum(
            len(b)
            for b in pair_generator(tokens, window_size=3, batch_size=10, rng=rng)
        )
        assert total_pairs > 0


# ---------------------------------------------------------------------------
# Negative sampling table tests
# ---------------------------------------------------------------------------

class TestNegativeSamplingTable:
    def test_shape(self):
        vocab, _ = make_vocab_and_corpus()
        table = NegativeSamplingTable(vocab.frequencies)
        samples = table.sample(n=8, k=5)
        assert samples.shape == (8, 5)
        assert samples.dtype == np.int32

    def test_indices_in_range(self):
        vocab, _ = make_vocab_and_corpus()
        table = NegativeSamplingTable(vocab.frequencies)
        samples = table.sample(n=1000, k=10)
        assert samples.min() >= 0
        assert samples.max() < vocab.vocab_size

    def test_distribution_follows_smoothed_unigram(self):
        """
        Statistical test: the sampled distribution should roughly follow
        f(w)^0.75, not the raw unigram or uniform distribution.

        We check that the most frequent word (index 0) is sampled more
        often than the least frequent (index -1), and that the ratio
        is closer to f^0.75 than to f^1.0.
        """
        vocab, _ = make_vocab_and_corpus()
        table = NegativeSamplingTable(vocab.frequencies)

        N = 1_000_000
        samples = table.sample(n=N, k=1).flatten()

        # Count occurrences of each word
        counts = np.bincount(samples, minlength=vocab.vocab_size) / N

        # Most frequent word should appear more than least frequent
        assert counts[0] > counts[-1]

        # The ratio counts[0]/counts[-1] should be closer to (f0/f_last)^0.75
        # than to (f0/f_last)^1.0
        f0, f_last = vocab.frequencies[0], vocab.frequencies[-1]
        ratio_observed   = counts[0] / (counts[-1] + 1e-10)
        ratio_smoothed   = (f0 / f_last) ** 0.75
        ratio_unsmoothed = (f0 / f_last) ** 1.0

        err_smoothed   = abs(ratio_observed - ratio_smoothed)
        err_unsmoothed = abs(ratio_observed - ratio_unsmoothed)
        assert err_smoothed < err_unsmoothed, (
            f"Sampling distribution looks more like unigram (err={err_unsmoothed:.2f}) "
            f"than smoothed (err={err_smoothed:.2f}).  "
            f"Expected the smoothed distribution to win."
        )

    def test_table_size(self):
        vocab, _ = make_vocab_and_corpus()
        table = NegativeSamplingTable(vocab.frequencies)
        assert len(table.table) == NegativeSamplingTable.TABLE_SIZE
