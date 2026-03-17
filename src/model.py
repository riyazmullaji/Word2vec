"""
model.py
========
Skip-gram with Negative Sampling (SGNS) — the mathematical core.

References
----------
Mikolov et al. (2013) "Distributed Representations of Words and Phrases
and their Compositionality", arXiv:1310.4915  (hereafter "the paper")

Architecture
------------
The model has two embedding matrices:

    W_in  : shape (V, D)   — centre-word embeddings  u_c = W_in[c]
    W_out : shape (V, D)   — context-word embeddings  v_o = W_out[o]

For each training pair (c, o) with K negative samples {n_1, …, n_K}:

    Objective (paper eq. 4):
        L = -log σ(u_c · v_o) - Σ_{k=1}^{K} log σ(-u_c · v_{n_k})

    Equivalently:
        L = -log σ(u_c · v_o) - Σ_k log(1 - σ(u_c · v_{n_k}))

After training, W_in is used as the word embedding matrix.
W_out is typically discarded (though averaging W_in + W_out is an option).

Gradient Derivation (from first principles)
--------------------------------------------
Let s_pos = u_c · v_o   and   s_k = u_c · v_{n_k}

Using the identities:
    d/dx [-log σ(x)]     = σ(x) - 1          (positive term)
    d/dx [-log(1-σ(x))]  = σ(x)              (negative term)

∂L/∂u_c  =  (σ(s_pos) - 1) · v_o            ← from positive term
           + Σ_k σ(s_k) · v_{n_k}            ← from each negative term

∂L/∂v_o  =  (σ(s_pos) - 1) · u_c

∂L/∂v_{n_k}  =  σ(s_k) · u_c               (same for every negative k)

Vectorised over batch B (B pairs, K negatives each):

    u_c      : (B, D)
    v_o      : (B, D)
    v_neg    : (B, K, D)

    pos_score  = (u_c * v_o).sum(axis=1)             → (B,)
    neg_scores = einsum('bd,bkd->bk', u_c, v_neg)    → (B, K)

    sig_pos   = σ(pos_score)                          → (B,)
    sig_neg   = σ(neg_scores)                         → (B, K)

    grad_uc   = (sig_pos - 1)[:, None] * v_o          positive term
              + (sig_neg[:, :, None] * v_neg).sum(1)   negative terms
                                                       → (B, D)
    grad_vo   = (sig_pos - 1)[:, None] * u_c           → (B, D)
    grad_vneg = sig_neg[:, :, None] * u_c[:, None, :]  → (B, K, D)

Update rule (SGD):
    W_in[center_ids]    -= lr * grad_uc
    W_out[context_ids]  -= lr * grad_vo
    W_out[neg_ids]      -= lr * grad_vneg

IMPORTANT: use np.add.at for the update, NOT W_in[ids] -= grad.
The latter silently ignores duplicate indices in the same batch —
if the same word appears as a centre word twice, only one gradient
update is applied.  np.add.at accumulates all updates correctly.
"""

from __future__ import annotations

import numpy as np


def _sigmoid(x: np.ndarray) -> np.ndarray:
    """
    Numerically stable sigmoid.

    For large positive x, exp(-x) underflows to 0 — that's fine.
    For large negative x we use the identity σ(-x) = 1 - σ(x) to
    avoid overflow in exp(x).

    Both code paths are equivalent, but float32 overflows at |x| > 88,
    so we need the stable form.
    """
    # np.where selects element-wise: where x >= 0 use 1/(1+exp(-x)),
    # else use exp(x)/(1+exp(x)).  Both expressions agree on x=0.
    pos_mask = x >= 0
    result = np.empty_like(x)
    result[pos_mask]  = 1.0 / (1.0 + np.exp(-x[pos_mask]))
    exp_x = np.exp(x[~pos_mask])
    result[~pos_mask] = exp_x / (1.0 + exp_x)
    return result


class SkipGramNegativeSampling:
    """
    SGNS model: two embedding matrices + forward/backward/update.

    Parameters
    ----------
    vocab_size : int
        V — size of the vocabulary.
    embed_dim : int
        D — embedding dimensionality (paper: 300).
    seed : int, optional
        RNG seed for reproducible initialisation.
    """

    def __init__(self, vocab_size: int, embed_dim: int, seed: int | None = None):
        self.V = vocab_size
        self.D = embed_dim
        rng = np.random.default_rng(seed)

        # -----------------------------------------------------------
        # Initialisation
        # -----------------------------------------------------------
        # W_in: uniform in (-1/(2D), 1/(2D)).
        # This keeps initial dot products u_c · v_o small (≈ 0), so
        # σ(u_c · v_o) ≈ 0.5 and gradients are near their maximum
        # magnitude at the start of training.
        scale = 1.0 / (2 * embed_dim)
        self.W_in = rng.uniform(-scale, scale, (vocab_size, embed_dim)).astype(
            np.float32
        )

        # W_out: initialised to zero.
        # The first gradient immediately breaks symmetry because each
        # word's gradient is u_c (or v_o), which is non-zero from W_in's
        # random init.  Starting W_out at zero is standard practice and
        # converges to the same result as random init.
        self.W_out = np.zeros((vocab_size, embed_dim), dtype=np.float32)

    # -----------------------------------------------------------
    # Forward pass
    # -----------------------------------------------------------

    def forward(
        self,
        center_ids:  np.ndarray,   # shape (B,),    dtype int32
        context_ids: np.ndarray,   # shape (B,),    dtype int32
        neg_ids:     np.ndarray,   # shape (B, K),  dtype int32
    ) -> tuple[float, dict]:
        """
        Compute the SGNS loss for a mini-batch and cache intermediates
        needed by backward().

        Parameters
        ----------
        center_ids : (B,) int32
            Indices of the centre words.
        context_ids : (B,) int32
            Indices of the positive context words.
        neg_ids : (B, K) int32
            Indices of the K negative samples for each pair.

        Returns
        -------
        loss : float
            Mean SGNS loss over the batch.
        cache : dict
            All values needed by backward(), including the gathered
            embedding slices and sigmoid outputs.
        """
        # -- Gather embeddings ------------------------------------------
        u_c   = self.W_in[center_ids]           # (B, D) — centre words
        v_o   = self.W_out[context_ids]          # (B, D) — positive context
        v_neg = self.W_out[neg_ids]              # (B, K, D) — negatives

        # -- Dot products -----------------------------------------------
        # Positive score: u_c · v_o for each pair in the batch
        pos_scores = (u_c * v_o).sum(axis=1)    # (B,)  element-wise multiply, sum over D

        # Negative scores: u_c · v_{n_k} for each k
        # einsum 'bd,bkd->bk': for each batch item b and negative k,
        # sum over the D embedding dimensions.
        neg_scores = np.einsum("bd,bkd->bk", u_c, v_neg)   # (B, K)

        # -- Sigmoid activations ----------------------------------------
        sig_pos = _sigmoid(pos_scores)           # (B,)   σ(u_c · v_o)
        sig_neg = _sigmoid(neg_scores)           # (B, K) σ(u_c · v_{n_k})

        # -- Loss (paper eq. 4) -----------------------------------------
        # Positive term: -log σ(u_c · v_o)
        # Negative term: -Σ_k log σ(-u_c · v_{n_k})
        #              = -Σ_k log(1 - σ(u_c · v_{n_k}))
        # 1e-7 epsilon prevents log(0) for numerically degenerate cases
        pos_loss = -np.log(sig_pos + 1e-7)                          # (B,)
        neg_loss = -np.log(1.0 - sig_neg + 1e-7).sum(axis=1)       # (B,)
        # We use .sum() not .mean() so that grad_uc / grad_vo / grad_vneg
        # computed in backward() are the exact gradients of this loss.
        # backward() computes per-sample gradients of l_b and accumulates them,
        # which is equivalent to the gradient of Σ_b l_b (the sum).
        # Using .mean() would require dividing all backward gradients by B,
        # adding complexity without changing convergence (the LR absorbs it).
        loss = float((pos_loss + neg_loss).sum())

        # -- Cache for backward() ---------------------------------------
        cache = {
            "u_c":         u_c,
            "v_o":         v_o,
            "v_neg":       v_neg,
            "sig_pos":     sig_pos,
            "sig_neg":     sig_neg,
            "center_ids":  center_ids,
            "context_ids": context_ids,
            "neg_ids":     neg_ids,
        }
        return loss, cache

    # -----------------------------------------------------------
    # Backward pass (analytical gradients)
    # -----------------------------------------------------------

    def backward(self, cache: dict) -> dict:
        """
        Compute gradients of the SGNS loss w.r.t. the embedding rows
        that appeared in this batch.

        The derivation is in the module docstring.  This function is a
        direct transcription of those symbolic expressions into NumPy.

        Parameters
        ----------
        cache : dict
            Returned by the corresponding forward() call.

        Returns
        -------
        grads : dict with keys
            "grad_uc"   : (B, D) — gradient w.r.t. W_in[center_ids]
            "grad_vo"   : (B, D) — gradient w.r.t. W_out[context_ids]
            "grad_vneg" : (B, K, D) — gradient w.r.t. W_out[neg_ids]
            "center_ids", "context_ids", "neg_ids" — index arrays
              (copied through for use in update())
        """
        u_c     = cache["u_c"]       # (B, D)
        v_o     = cache["v_o"]       # (B, D)
        v_neg   = cache["v_neg"]     # (B, K, D)
        sig_pos = cache["sig_pos"]   # (B,)
        sig_neg = cache["sig_neg"]   # (B, K)

        # ---- Gradient w.r.t. u_c (centre word) ----------------------
        # Positive contribution: (σ(s_pos) - 1) · v_o
        #   sig_pos - 1 is negative (since σ < 1), correctly pointing
        #   the gradient toward increasing u_c · v_o
        pos_grad_uc = (sig_pos - 1.0)[:, None] * v_o          # (B, D)

        # Negative contribution: Σ_k σ(s_k) · v_{n_k}
        #   Each σ(s_k) is positive, so this pushes u_c away from v_{n_k}
        #   (sig_neg[:, :, None] * v_neg) has shape (B, K, D)
        #   summing over k (axis=1) gives shape (B, D)
        neg_grad_uc = (sig_neg[:, :, None] * v_neg).sum(axis=1) # (B, D)

        grad_uc = pos_grad_uc + neg_grad_uc                    # (B, D)

        # ---- Gradient w.r.t. v_o (positive context embedding) -------
        grad_vo = (sig_pos - 1.0)[:, None] * u_c              # (B, D)

        # ---- Gradient w.r.t. v_{n_k} (negative context embeddings) --
        # sig_neg[:, :, None] broadcasts (B, K) → (B, K, 1)
        # u_c[:, None, :] broadcasts (B, D) → (B, 1, D)
        # Product → (B, K, D): each negative's gradient is σ(s_k) · u_c
        grad_vneg = sig_neg[:, :, None] * u_c[:, None, :]     # (B, K, D)

        return {
            "grad_uc":    grad_uc,
            "grad_vo":    grad_vo,
            "grad_vneg":  grad_vneg,
            "center_ids":  cache["center_ids"],
            "context_ids": cache["context_ids"],
            "neg_ids":     cache["neg_ids"],
        }

    # -----------------------------------------------------------
    # Parameter update
    # -----------------------------------------------------------

    def update(self, grads: dict, learning_rate: float) -> None:
        """
        SGD update: subtract lr * gradient from the relevant embedding rows.

        We use np.add.at rather than fancy-index assignment.

        WHY THIS MATTERS
        ----------------
        NumPy fancy-index assignment (W_in[ids] -= grad) only applies
        the LAST gradient when the same index appears more than once:

            a = np.zeros(3)
            a[[0, 0]] -= np.array([1.0, 2.0])
            # a[0] == -2.0  ← the -1.0 update was silently lost!

        np.add.at accumulates all updates correctly:

            np.add.at(a, [0, 0], [-1.0, -2.0])
            # a[0] == -3.0  ✓

        This matters when the same word appears as the centre in multiple
        pairs within one batch (common for frequent words).

        Parameters
        ----------
        grads : dict
            Output of backward().
        learning_rate : float
            Current SGD step size.
        """
        lr = learning_rate

        # Update centre-word embeddings (W_in rows)
        np.add.at(self.W_in, grads["center_ids"], -lr * grads["grad_uc"])

        # Update positive context embeddings (W_out rows)
        np.add.at(self.W_out, grads["context_ids"], -lr * grads["grad_vo"])

        # Update negative context embeddings
        # neg_ids shape: (B, K) — need to flatten so np.add.at can index W_out
        neg_ids_flat    = grads["neg_ids"].reshape(-1)           # (B*K,)
        grad_vneg_flat  = grads["grad_vneg"].reshape(-1, self.D) # (B*K, D)
        np.add.at(self.W_out, neg_ids_flat, -lr * grad_vneg_flat)

    # -----------------------------------------------------------
    # Persistence
    # -----------------------------------------------------------

    def save(self, path: str) -> None:
        """Save both embedding matrices to a .npz file."""
        np.savez(
            path,
            W_in=self.W_in,
            W_out=self.W_out,
            vocab_size=np.array(self.V),
            embed_dim=np.array(self.D),
        )

    @classmethod
    def load(cls, path: str) -> "SkipGramNegativeSampling":
        """Reload a model saved with .save()."""
        data = np.load(path)
        model = cls(int(data["vocab_size"]), int(data["embed_dim"]))
        model.W_in  = data["W_in"]
        model.W_out = data["W_out"]
        return model

    # -----------------------------------------------------------
    # Properties
    # -----------------------------------------------------------

    @property
    def embeddings(self) -> np.ndarray:
        """
        The final word embedding matrix (W_in), shape (V, D).

        After training converges, the dot product W_in[i] · W_in[j]
        is proportional to the pointwise mutual information (PMI) of
        words i and j, which is why cosine similarity on these rows
        recovers semantic and syntactic relationships.
        """
        return self.W_in
