"""
train.py
========
Main entry point for training Word2Vec (SGNS) on the Text8 corpus.

Usage
-----
    # 1. Download the data (one-time)
    python scripts/download_data.py

    # 2. Train with default hyperparameters
    python train.py

    # 3. Train with custom settings
    python train.py --embed-dim 100 --epochs 3 --batch-size 1024

    # 4. Evaluate a saved checkpoint
    python train.py --evaluate checkpoints/epoch_05.npz

    # 5. Quick smoke-test on a tiny subset
    python train.py --debug

See --help for the full list of options.
"""

import argparse
import sys
from pathlib import Path

import numpy as np

# Make sure src/ is importable when running from the project root
sys.path.insert(0, str(Path(__file__).parent))

from src.evaluate import analogy, evaluate_analogies, most_similar, tsne_plot
from src.model import SkipGramNegativeSampling
from src.trainer import Trainer
from src.vocabulary import Vocabulary


# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Train Word2Vec (SGNS) in pure NumPy on the Text8 corpus."
    )

    # Paths
    p.add_argument("--data-dir",        type=Path, default=Path("data"),
                   help="Directory containing the text8 file (default: data/)")
    p.add_argument("--checkpoint-dir",  type=Path, default=Path("checkpoints"),
                   help="Directory for saving checkpoints (default: checkpoints/)")
    p.add_argument("--evaluate",        type=Path, default=None,
                   help="Path to a checkpoint .npz; skip training and evaluate only")
    p.add_argument("--analogy-file",    type=Path, default=None,
                   help="Path to questions-words.txt for analogy evaluation")
    p.add_argument("--tsne",            action="store_true",
                   help="Generate a t-SNE plot after training/evaluation")
    p.add_argument("--tsne-output",     type=Path, default=Path("tsne.png"),
                   help="Output path for t-SNE plot (default: tsne.png)")

    # Model hyperparameters
    p.add_argument("--embed-dim",       type=int,   default=300)
    p.add_argument("--window-size",     type=int,   default=5)
    p.add_argument("--num-negatives",   type=int,   default=10)
    p.add_argument("--min-count",       type=int,   default=5)
    p.add_argument("--subsample-t",     type=float, default=1e-4)

    # Training hyperparameters
    p.add_argument("--epochs",          type=int,   default=5)
    p.add_argument("--lr",              type=float, default=0.025)
    p.add_argument("--batch-size",      type=int,   default=512)
    p.add_argument("--seed",            type=int,   default=None)

    # Misc
    p.add_argument("--log-every",       type=int,   default=10_000,
                   help="Log loss every N SGD steps")
    p.add_argument("--debug",           action="store_true",
                   help="Use only the first 500K tokens (fast smoke test)")

    return p


# ---------------------------------------------------------------------------
# Corpus loading
# ---------------------------------------------------------------------------

def load_corpus(data_dir: Path, debug: bool = False) -> list[str]:
    """
    Read the text8 file and return a flat list of tokens.

    text8 is a single line of lowercase Latin words separated by spaces —
    no punctuation, no newlines.  Splitting on whitespace gives tokens directly.
    """
    text8_path = data_dir / "text8"
    if not text8_path.exists():
        print(f"ERROR: text8 corpus not found at {text8_path}")
        print("Run:  python scripts/download_data.py")
        sys.exit(1)

    print(f"Loading corpus from {text8_path} ...")
    with open(text8_path, "r", encoding="utf-8") as f:
        text = f.read()

    tokens = text.split()
    if debug:
        tokens = tokens[:500_000]
        print(f"  [debug] Using first {len(tokens):,} tokens")
    else:
        print(f"  {len(tokens):,} tokens")

    return tokens


# ---------------------------------------------------------------------------
# Evaluation helper
# ---------------------------------------------------------------------------

def run_evaluation(
    vocab: Vocabulary,
    model: SkipGramNegativeSampling,
    analogy_file: Path | None,
    do_tsne: bool,
    tsne_output: Path,
) -> None:
    """Print similar words and optionally run the analogy benchmark."""
    embeddings = model.embeddings   # W_in, shape (V, D)

    # ---- Qualitative: most similar words ----
    probe_words = ["king", "france", "computer", "good", "university", "microsoft"]
    print("\n--- Most similar words (cosine similarity) ---")
    for word in probe_words:
        if word not in vocab:
            print(f"  '{word}' not in vocabulary, skipping.")
            continue
        neighbours = most_similar(word, vocab, embeddings, top_n=8)
        neighbour_strs = ", ".join(f"{w}({s:.3f})" for w, s in neighbours)
        print(f"  {word:>12} -> {neighbour_strs}")

    # ---- Qualitative: analogies ----
    print("\n--- Analogy test (3CosAdd) ---")
    test_analogies = [
        ("king",    "man",     "woman"),    # → queen
        ("paris",   "france",  "berlin"),   # → germany
        ("good",    "better",  "bad"),      # → worse
    ]
    for a, b, c in test_analogies:
        try:
            preds = analogy(a, b, c, vocab, embeddings, top_n=3)
            pred_str = ", ".join(f"{w}({s:.3f})" for w, s in preds)
            print(f"  {b} - {a} + {c} = {pred_str}")
        except KeyError as e:
            print(f"  Skipped (OOV): {e}")

    # ---- Quantitative: Google analogy benchmark ----
    if analogy_file is not None and analogy_file.exists():
        evaluate_analogies(analogy_file, vocab, embeddings, verbose=True)
    elif analogy_file is not None:
        print(f"\nAnalogy file not found: {analogy_file}")
        print("Download from: https://raw.githubusercontent.com/nicholas-leonard/"
              "word2vec/master/questions-words.txt")

    # ---- t-SNE ----
    if do_tsne:
        tsne_plot(vocab, embeddings, output_path=str(tsne_output))


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    args = build_parser().parse_args()

    # ---- Evaluate-only mode ----
    if args.evaluate is not None:
        print(f"Loading checkpoint: {args.evaluate}")
        model = SkipGramNegativeSampling.load(str(args.evaluate))
        vocab = Vocabulary.load(args.evaluate.parent / "vocab.npz")
        run_evaluation(vocab, model, args.analogy_file, args.tsne, args.tsne_output)
        return

    # ---- Training mode ----
    tokens = load_corpus(args.data_dir, debug=args.debug)

    # Build vocabulary
    print("\nBuilding vocabulary ...")
    vocab = Vocabulary(min_count=args.min_count)
    vocab.build(tokens)
    print(f"  {vocab}")

    # Encode corpus to integer indices
    encoded = vocab.encode(tokens)
    print(f"  Encoded corpus: {len(encoded):,} tokens (dropped OOV)")

    # Initialise model
    model = SkipGramNegativeSampling(
        vocab_size=vocab.vocab_size,
        embed_dim=args.embed_dim,
        seed=args.seed,
    )

    # Build training config
    config = {
        "epochs":        args.epochs,
        "embed_dim":     args.embed_dim,
        "window_size":   args.window_size,
        "num_negatives": args.num_negatives,
        "min_count":     args.min_count,
        "subsample_t":   args.subsample_t,
        "lr_start":      args.lr,
        "batch_size":    args.batch_size,
        "log_every":     args.log_every,
        "seed":          args.seed,
    }

    trainer = Trainer(
        model=model,
        vocab=vocab,
        encoded_corpus=encoded,
        config=config,
        checkpoint_dir=args.checkpoint_dir,
    )

    # Train
    trainer.train()

    # Save final artefacts
    args.checkpoint_dir.mkdir(parents=True, exist_ok=True)
    vocab.save(args.checkpoint_dir / "vocab.npz")
    model.save(str(args.checkpoint_dir / "final_model.npz"))
    trainer.save_loss_history(args.checkpoint_dir / "loss_history.npy")
    print(f"\nFinal model saved to {args.checkpoint_dir}/final_model.npz")

    # Evaluate
    run_evaluation(vocab, model, args.analogy_file, args.tsne, args.tsne_output)


if __name__ == "__main__":
    main()
