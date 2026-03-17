"""
trainer.py
==========
Orchestrates the complete SGNS training loop:

    for each epoch:
        subsample the corpus (fresh random mask each epoch)
        for each mini-batch of (centre, context) pairs:
            1. draw negative samples
            2. forward pass  → loss
            3. backward pass → gradients
            4. update        → parameters
            5. decay learning rate linearly

Learning rate schedule
----------------------
The original word2vec C implementation uses a linear decay:

    lr(step) = lr_start × max(1 - step / total_steps, min_fraction)

where min_fraction = 0.0001 (paper §3).  This means after processing
all training pairs once (one epoch), lr has decayed by 1/epochs.
The floor prevents lr from reaching 0, which would freeze training.

Why linear decay?
    - Simple, no additional hyperparameters.
    - Guarantees convergence in the convex approximation (learning rate
      must decrease to satisfy Robbins-Monro conditions).
    - Empirically matched by SGD with momentum and even Adam on this
      specific task (word2vec embeddings are not improved by adaptivity
      in practice).

Memory design
-------------
We do NOT pre-generate all training pairs.  For text8 with window=5,
the full pair list is ~100M pairs × 8 bytes = 800 MB.  Instead,
dataset.pair_generator yields batches on the fly from the subsampled
corpus, keeping memory usage O(batch_size).
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from .dataset import NegativeSamplingTable, pair_generator, subsample
from .model import SkipGramNegativeSampling
from .vocabulary import Vocabulary


class Trainer:
    """
    SGNS training loop.

    Parameters
    ----------
    model : SkipGramNegativeSampling
    vocab : Vocabulary
    encoded_corpus : np.ndarray, shape (N,), dtype int32
        The full corpus encoded as integer indices (before subsampling).
        Subsampling is applied fresh at the start of each epoch.
    config : dict
        Training hyperparameters (see default_config()).
    checkpoint_dir : Path, optional
        Directory to save per-epoch checkpoints and the vocabulary.
    """

    def __init__(
        self,
        model: SkipGramNegativeSampling,
        vocab: Vocabulary,
        encoded_corpus: np.ndarray,
        config: dict,
        checkpoint_dir: Path | None = None,
    ):
        self.model    = model
        self.vocab    = vocab
        self.corpus   = encoded_corpus
        self.config   = config
        self.ckpt_dir = Path(checkpoint_dir) if checkpoint_dir else None

        # Build negative sampling table once (expensive: shuffles 10M elements)
        print("Building negative sampling table ...")
        self.neg_table = NegativeSamplingTable(vocab.frequencies)

        self.global_step  = 0
        self.loss_history: list[tuple[int, float]] = []   # (step, loss)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def train(self) -> None:
        """Run the full training loop for config['epochs'] epochs."""
        cfg          = self.config
        epochs       = cfg["epochs"]
        batch_size   = cfg["batch_size"]
        window_size  = cfg["window_size"]
        num_neg      = cfg["num_negatives"]
        lr_start     = cfg["lr_start"]
        lr_min       = lr_start * 0.0001             # paper's floor
        subsample_t  = cfg["subsample_t"]
        log_every    = cfg.get("log_every", 10_000)  # steps between log lines

        # Estimate total number of SGD steps so we can compute the LR decay.
        # We estimate pairs per token as ~2 × window_size on average
        # (dynamic window halves this: expected radius = window_size/2,
        # each centre has 2 × radius context words).
        # This is an estimate; the exact count varies with subsampling.
        estimated_pairs_per_token = window_size  # conservative estimate
        estimated_total_pairs     = (
            len(self.corpus) * estimated_pairs_per_token * epochs
        )

        print(
            f"\nTraining SGNS for {epochs} epoch(s)\n"
            f"  vocab_size   = {self.vocab.vocab_size:,}\n"
            f"  embed_dim    = {self.model.D}\n"
            f"  window_size  = {window_size}\n"
            f"  num_negatives= {num_neg}\n"
            f"  batch_size   = {batch_size}\n"
            f"  lr_start     = {lr_start}  ->  floor {lr_min:.2e}\n"
            f"  subsample_t  = {subsample_t}\n"
        )

        rng = np.random.default_rng(cfg.get("seed", None))
        t0  = time.time()

        for epoch in range(1, epochs + 1):
            print(f"\n--- Epoch {epoch}/{epochs} ---")

            # Fresh subsampling each epoch: different words are kept/discarded
            # each pass, which acts as a mild form of data augmentation.
            subsampled = subsample(
                self.corpus, self.vocab.frequencies, t=subsample_t, rng=rng
            )
            print(
                f"  Corpus after subsampling: {len(subsampled):,} tokens "
                f"({100*len(subsampled)/len(self.corpus):.1f}% of original)"
            )

            epoch_loss = 0.0
            epoch_batches = 0

            for batch in pair_generator(subsampled, window_size, batch_size, rng):
                center_ids  = batch[:, 0]    # (B,)
                context_ids = batch[:, 1]    # (B,)
                neg_ids     = self.neg_table.sample(len(batch), num_neg)  # (B, K)

                # --- forward ---
                loss, cache = self.model.forward(center_ids, context_ids, neg_ids)

                # --- backward ---
                grads = self.model.backward(cache)

                # --- learning rate (linear decay) ---
                lr = max(
                    lr_start * (1.0 - self.global_step / estimated_total_pairs),
                    lr_min,
                )

                # --- update ---
                self.model.update(grads, lr)

                # --- bookkeeping ---
                epoch_loss    += loss
                epoch_batches += 1
                self.global_step += 1

                if self.global_step % log_every == 0:
                    avg_loss = epoch_loss / epoch_batches
                    elapsed  = time.time() - t0
                    print(
                        f"  step={self.global_step:>10,}  "
                        f"loss={avg_loss:.4f}  "
                        f"lr={lr:.6f}  "
                        f"elapsed={elapsed:.0f}s"
                    )
                    self.loss_history.append((self.global_step, avg_loss))
                    epoch_loss    = 0.0
                    epoch_batches = 0

            # End-of-epoch checkpoint
            if self.ckpt_dir is not None:
                self._save_checkpoint(epoch)

        total_time = time.time() - t0
        print(f"\nTraining complete in {total_time/60:.1f} min")

    # ------------------------------------------------------------------
    # Checkpointing
    # ------------------------------------------------------------------

    def _save_checkpoint(self, epoch: int) -> None:
        self.ckpt_dir.mkdir(parents=True, exist_ok=True)
        ckpt_path = self.ckpt_dir / f"epoch_{epoch:02d}.npz"
        np.savez(
            ckpt_path,
            W_in=self.model.W_in,
            W_out=self.model.W_out,
            vocab_size=np.array(self.model.V),
            embed_dim=np.array(self.model.D),
            global_step=np.array(self.global_step),
            epoch=np.array(epoch),
        )
        print(f"  Checkpoint saved -> {ckpt_path}")

    def save_loss_history(self, path: str | Path) -> None:
        """Save the (step, loss) history to a .npy file for plotting."""
        arr = np.array(self.loss_history, dtype=np.float32)
        np.save(str(path), arr)

    # ------------------------------------------------------------------
    # Default configuration
    # ------------------------------------------------------------------

    @staticmethod
    def default_config() -> dict:
        """
        Return a config dict matching the paper's recommended settings.

        All values are justified in the README; see the hyperparameter table.
        """
        return {
            "epochs":        5,
            "embed_dim":     300,
            "window_size":   5,
            "num_negatives": 10,
            "min_count":     5,
            "subsample_t":   1e-4,
            "lr_start":      0.025,
            "batch_size":    512,
            "log_every":     10_000,
            "seed":          None,
        }
