"""
tests/test_vocabulary.py
========================
Unit tests for the Vocabulary class.
"""

import tempfile
from pathlib import Path

import numpy as np
import pytest

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.vocabulary import Vocabulary


SAMPLE_TOKENS = (
    "the cat sat on the mat the cat ate the rat the rat ran".split()
)
# Counts: the=5, cat=2, rat=2, sat=1, on=1, mat=1, ate=1, ran=1


def test_build_basic():
    vocab = Vocabulary(min_count=1)
    vocab.build(SAMPLE_TOKENS)
    assert vocab.vocab_size == 8
    assert "the" in vocab
    assert "cat" in vocab


def test_min_count_filtering():
    """Words with count < min_count must be excluded."""
    vocab = Vocabulary(min_count=2)
    vocab.build(SAMPLE_TOKENS)
    # Only 'the'(5), 'cat'(2), 'rat'(2) survive
    assert vocab.vocab_size == 3
    assert "the" in vocab
    assert "cat" in vocab
    assert "rat" in vocab
    assert "sat" not in vocab
    assert "on" not in vocab


def test_sort_by_frequency():
    """Index 0 should be the most frequent word."""
    vocab = Vocabulary(min_count=1)
    vocab.build(SAMPLE_TOKENS)
    assert vocab.idx2word[0] == "the"   # most frequent (count=5)


def test_encode_decode_roundtrip():
    """encode then decode should recover the original in-vocab tokens."""
    vocab = Vocabulary(min_count=2)
    vocab.build(SAMPLE_TOKENS)
    tokens = ["the", "cat", "the", "rat"]
    encoded = vocab.encode(tokens)
    decoded = vocab.decode(encoded)
    assert decoded == tokens


def test_encode_drops_oov():
    """Out-of-vocabulary words should be silently dropped."""
    vocab = Vocabulary(min_count=2)
    vocab.build(SAMPLE_TOKENS)
    encoded = vocab.encode(["the", "unknownword", "cat"])
    assert len(encoded) == 2   # "unknownword" dropped


def test_frequencies_sum_to_one():
    """Frequency array should sum to 1.0 (normalised)."""
    vocab = Vocabulary(min_count=1)
    vocab.build(SAMPLE_TOKENS)
    assert abs(vocab.frequencies.sum() - 1.0) < 1e-5


def test_frequencies_dtype():
    vocab = Vocabulary(min_count=1)
    vocab.build(SAMPLE_TOKENS)
    assert vocab.frequencies.dtype == np.float32


def test_encode_dtype():
    vocab = Vocabulary(min_count=1)
    vocab.build(SAMPLE_TOKENS)
    encoded = vocab.encode(SAMPLE_TOKENS)
    assert encoded.dtype == np.int32


def test_save_and_load(tmp_path):
    """Save then load should produce an identical vocabulary."""
    vocab = Vocabulary(min_count=2)
    vocab.build(SAMPLE_TOKENS)

    path = tmp_path / "vocab.npz"
    vocab.save(path)

    loaded = Vocabulary.load(path)
    assert loaded.vocab_size == vocab.vocab_size
    assert loaded.idx2word == vocab.idx2word
    assert loaded.word2idx == vocab.word2idx
    np.testing.assert_array_almost_equal(loaded.frequencies, vocab.frequencies)


def test_empty_vocab_raises():
    """min_count too high → no words survive → ValueError."""
    vocab = Vocabulary(min_count=100)
    with pytest.raises(ValueError):
        vocab.build(SAMPLE_TOKENS)


def test_len():
    vocab = Vocabulary(min_count=2)
    vocab.build(SAMPLE_TOKENS)
    assert len(vocab) == vocab.vocab_size
