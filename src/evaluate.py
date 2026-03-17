"""
evaluate.py
===========
Tools for qualitative and quantitative evaluation of word embeddings.

Qualitative
-----------
- most_similar(word)  : top-N nearest neighbours by cosine similarity
- analogy(a, b, c)    : 3CosAdd — finds d such that b-a+c ≈ d

Quantitative
------------
- evaluate_analogies() : Google analogy test set accuracy per category

Visualisation (optional)
-------------------------
- tsne_plot()          : t-SNE projection of a word subset
  (uses sklearn only for this visualisation step, NOT for training)

All similarity computations are fully vectorised: we compute all V
cosine similarities in a single matrix-vector multiply rather than
looping over the vocabulary in Python.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .vocabulary import Vocabulary


# ---------------------------------------------------------------------------
# Similarity helpers
# ---------------------------------------------------------------------------

def _unit_normalise(matrix: np.ndarray) -> np.ndarray:
    """
    Return a copy of matrix with each row divided by its L2 norm.
    Adding 1e-8 prevents division by zero for all-zero rows.
    """
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    return matrix / (norms + 1e-8)


def most_similar(
    word: str,
    vocab: Vocabulary,
    embeddings: np.ndarray,
    top_n: int = 10,
    normalised: np.ndarray | None = None,
) -> list[tuple[str, float]]:
    """
    Return the `top_n` words most similar to `word` by cosine similarity.

    Cosine similarity:  sim(a, b) = (a · b) / (||a|| ||b||)

    After unit-normalising all rows of the embedding matrix, cosine
    similarity reduces to a plain dot product:
        similarities = normalised_embeddings @ query_vector

    This computes all V cosine similarities in one BLAS matrix-vector
    multiply — O(V·D) arithmetic but only one Python call.

    Parameters
    ----------
    word : str
    vocab : Vocabulary
    embeddings : np.ndarray, shape (V, D)
        Raw (non-normalised) embedding matrix (W_in from the model).
    top_n : int
    normalised : np.ndarray, optional
        Pre-computed unit-normalised embeddings.  Pass this if calling
        most_similar many times to avoid re-normalising each call.

    Returns
    -------
    list of (word, score) tuples, sorted by descending similarity.
    """
    if word not in vocab:
        raise KeyError(f"'{word}' is not in the vocabulary.")

    if normalised is None:
        normalised = _unit_normalise(embeddings)

    idx   = vocab.word2idx[word]
    query = normalised[idx]                                    # (D,)

    # Dot product with every row: (V, D) @ (D,) → (V,)
    similarities = normalised @ query                          # (V,)

    # argsort ascending, take last top_n+1 (includes the query itself)
    top_indices = np.argsort(similarities)[::-1][1 : top_n + 1]

    return [(vocab.idx2word[i], float(similarities[i])) for i in top_indices]


def analogy(
    word_a: str,
    word_b: str,
    word_c: str,
    vocab: Vocabulary,
    embeddings: np.ndarray,
    top_n: int = 5,
    normalised: np.ndarray | None = None,
) -> list[tuple[str, float]]:
    """
    3CosAdd analogy: find word d such that b - a + c ≈ d.

    Classic example: king - man + woman ≈ queen

    Method (Levy & Goldberg, 2014 "Linguistic Regularities..."):
        query = embed(b) - embed(a) + embed(c)
        d = argmax_{v ≠ a,b,c} cosine_sim(v, query)

    We exclude a, b, and c from the results to prevent trivial answers.

    Parameters
    ----------
    word_a, word_b, word_c : str
        The analogy words in the relationship  a:b :: c:?
    vocab : Vocabulary
    embeddings : np.ndarray, shape (V, D)
    top_n : int
    normalised : np.ndarray, optional

    Returns
    -------
    list of (word, score) tuples.
    """
    for w in (word_a, word_b, word_c):
        if w not in vocab:
            raise KeyError(f"'{w}' is not in the vocabulary.")

    if normalised is None:
        normalised = _unit_normalise(embeddings)

    ia, ib, ic = vocab.word2idx[word_a], vocab.word2idx[word_b], vocab.word2idx[word_c]
    query = normalised[ib] - normalised[ia] + normalised[ic]   # (D,)
    query = query / (np.linalg.norm(query) + 1e-8)             # re-normalise

    similarities = normalised @ query                           # (V,)

    # Mask out the three input words
    exclude = {ia, ib, ic}
    similarities[list(exclude)] = -np.inf

    top_indices = np.argsort(similarities)[::-1][:top_n]
    return [(vocab.idx2word[i], float(similarities[i])) for i in top_indices]


# ---------------------------------------------------------------------------
# Google analogy benchmark
# ---------------------------------------------------------------------------

def evaluate_analogies(
    analogy_file: str | Path,
    vocab: Vocabulary,
    embeddings: np.ndarray,
    verbose: bool = True,
) -> dict:
    """
    Evaluate on the Google Word Analogy Test Set.

    The file (questions-words.txt) has sections like:
        : capital-common-countries
        Athens Greece Baghdad Iraq
        ...

    Each line "a b c d" is a test: a:b :: c:? and the answer is d.
    We use 3CosAdd (the analogy() function above) to find the predicted d.
    A prediction is correct if it matches d exactly.

    Lines starting with ':' are category headers.
    Words not in our vocabulary are skipped (printed as OOV).

    Returns
    -------
    dict with keys:
        "overall_accuracy" : float
        "total"            : int
        "correct"          : int
        "skipped_oov"      : int
        "by_category"      : dict[str, dict]  — per-category breakdown
    """
    analogy_file = Path(analogy_file)
    if not analogy_file.exists():
        raise FileNotFoundError(f"Analogy file not found: {analogy_file}")

    # Pre-normalise once for efficiency across all test cases
    normalised = _unit_normalise(embeddings)

    results: dict[str, dict] = {}
    current_category = "unknown"
    total = correct = oov = 0

    with open(analogy_file, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if line.startswith(":"):
                current_category = line[2:]
                results[current_category] = {"total": 0, "correct": 0, "oov": 0}
                continue

            parts = line.lower().split()
            if len(parts) != 4:
                continue
            a, b, c, d = parts

            # Skip if any word is OOV
            if any(w not in vocab for w in (a, b, c, d)):
                oov += 1
                results[current_category]["oov"] += 1
                continue

            total += 1
            results[current_category]["total"] += 1

            # Get top-1 prediction
            preds = analogy(a, b, c, vocab, embeddings, top_n=1, normalised=normalised)
            if preds and preds[0][0] == d:
                correct += 1
                results[current_category]["correct"] += 1

    overall = correct / total if total > 0 else 0.0

    if verbose:
        print(f"\nGoogle Analogy Benchmark Results")
        print(f"  Total questions: {total + oov:,}  (OOV skipped: {oov:,})")
        print(f"  Evaluated:       {total:,}")
        print(f"  Correct:         {correct:,}")
        print(f"  Accuracy:        {overall:.2%}\n")
        print(f"  {'Category':<35} {'Acc':>6}  {'N':>6}")
        print(f"  {'-'*35} {'------':>6}  {'------':>6}")
        for cat, stats in results.items():
            if stats["total"] > 0:
                acc = stats["correct"] / stats["total"]
                print(f"  {cat:<35} {acc:>6.1%}  {stats['total']:>6,}")

    return {
        "overall_accuracy": overall,
        "total":            total,
        "correct":          correct,
        "skipped_oov":      oov,
        "by_category":      results,
    }


# ---------------------------------------------------------------------------
# Visualisation
# ---------------------------------------------------------------------------

def tsne_plot(
    vocab: Vocabulary,
    embeddings: np.ndarray,
    words: list[str] | None = None,
    n_words: int = 300,
    perplexity: int = 30,
    output_path: str | None = None,
) -> None:
    """
    2-D t-SNE projection of word embeddings.

    NOTE: this function uses sklearn ONLY for the t-SNE computation,
    which is a visualisation tool unrelated to training.  The word2vec
    training itself uses zero sklearn.

    Parameters
    ----------
    vocab : Vocabulary
    embeddings : np.ndarray, shape (V, D)
    words : list[str], optional
        Specific words to plot.  If None, plots the top `n_words`
        most frequent words (indices 0..n_words-1 in our vocab).
    n_words : int
        Number of words to plot when `words` is None.
    perplexity : int
        t-SNE perplexity parameter.
    output_path : str, optional
        If given, save the plot to this path; otherwise display interactively.
    """
    try:
        import matplotlib.pyplot as plt
        from sklearn.manifold import TSNE
    except ImportError:
        print("matplotlib and scikit-learn are required for t-SNE plotting.")
        print("Install: pip install matplotlib scikit-learn")
        return

    if words is None:
        indices = list(range(min(n_words, vocab.vocab_size)))
        words   = [vocab.idx2word[i] for i in indices]
    else:
        indices = [vocab.word2idx[w] for w in words if w in vocab]
        words   = [vocab.idx2word[i] for i in indices]

    vecs = embeddings[indices]   # (n_words, D)

    print(f"Running t-SNE on {len(words)} words (perplexity={perplexity}) ...")
    tsne  = TSNE(n_components=2, perplexity=perplexity, random_state=42, n_iter=1000)
    proj  = tsne.fit_transform(vecs)   # (n_words, 2)

    fig, ax = plt.subplots(figsize=(16, 12))
    ax.scatter(proj[:, 0], proj[:, 1], s=5, alpha=0.5)
    for i, word in enumerate(words):
        ax.annotate(word, (proj[i, 0], proj[i, 1]), fontsize=7, alpha=0.8)
    ax.set_title("Word2Vec embeddings — t-SNE projection")
    ax.axis("off")
    plt.tight_layout()

    if output_path:
        plt.savefig(output_path, dpi=150)
        print(f"Saved to {output_path}")
    else:
        plt.show()
