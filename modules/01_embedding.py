"""
modules/01_embedding.py
========================
WHAT IT DOES
------------
Converts integer token IDs into dense floating-point vectors.

WHY IT EXISTS
-------------
A neural network cannot work on raw token IDs (integers) directly.
We need each token to live in a continuous vector space where
similar tokens can end up close together after training.

MATH
----
  Embedding table  E  ∈  ℝ^(vocab_size × d_model)

  For token id  t:
      output = E[t]          ← just a row lookup

  After lookup the vector is scaled:
      output = E[t] × √d_model

  Vaswani et al. (2017) multiply by √d_model so that the embedding
  values are on a similar scale to the positional encoding values
  that will be ADDED in the next step.
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import torch
import torch.nn as nn
import numpy as np
from utils.visualize import banner, section, matrix, formula, note, result, heatmap

# ─────────────────────────────────────────────────────────────────────────────
class EmbeddingLayer(nn.Module):
    def __init__(self, vocab_size: int, d_model: int):
        super().__init__()
        self.d_model = d_model
        self.embedding = nn.Embedding(vocab_size, d_model)
        # Use small fixed weights so output is readable
        nn.init.uniform_(self.embedding.weight, -0.5, 0.5)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x shape: (batch, seq_len)  →  output: (batch, seq_len, d_model)
        return self.embedding(x) * (self.d_model ** 0.5)

# ─────────────────────────────────────────────────────────────────────────────
def demonstrate():
    banner("MODULE 01 — EMBEDDING LAYER")

    # ── config ────────────────────────────────────────────────────────────────
    VOCAB_SIZE = 10   # we only have 10 words in our tiny vocabulary
    D_MODEL    = 8    # each word maps to an 8-dimensional vector
    SEQ_LEN    = 5    # our sentence has 5 tokens

    section("1. Setup — vocabulary and sentence")
    vocab = {
        0: "<PAD>", 1: "the", 2: "cat",
        3: "sat",   4: "on",  5: "mat",
        6: "a",     7: "big", 8: "dog", 9: "<EOS>"
    }
    sentence_ids = [1, 2, 3, 4, 5]   # "the cat sat on mat"
    print(f"\n  Vocabulary size  : {VOCAB_SIZE}")
    print(f"  d_model          : {D_MODEL}  (each token → {D_MODEL}-dim vector)")
    print(f"  Sentence (tokens): {[vocab[i] for i in sentence_ids]}")
    print(f"  Sentence (ids)   : {sentence_ids}")

    # ── the embedding table ───────────────────────────────────────────────────
    section("2. The Embedding Table  E  ∈  ℝ^(vocab_size × d_model)")
    formula("E has shape [10, 8]  →  one row per word in vocabulary")
    note("Rows are learned during training. We init randomly here.")

    layer = EmbeddingLayer(VOCAB_SIZE, D_MODEL)
    E = layer.embedding.weight.detach().numpy()
    matrix("Embedding table E (all 10 rows)", E, fmt=".3f")

    # ── raw lookup ────────────────────────────────────────────────────────────
    section("3. Row Lookup — token id → vector")
    formula("output_raw[i] = E[ sentence_ids[i] ]")
    note("This is literally indexing a matrix row. No multiplication yet.")

    for idx, tok_id in enumerate(sentence_ids):
        vec = E[tok_id]
        vals = "  ".join(f"{v:+.3f}" for v in vec)
        print(f"\n  token '{vocab[tok_id]}' (id={tok_id})  →  [ {vals} ]")

    # ── scaling ───────────────────────────────────────────────────────────────
    section("4. Scaling by √d_model")
    scale = D_MODEL ** 0.5
    formula(f"output = E[t] × √d_model = E[t] × √{D_MODEL} = E[t] × {scale:.4f}")
    note("WHY? Positional encoding values are O(1). Without scaling,")
    note("embedding values (random init) would swamp the PE signal.")

    x = torch.tensor([sentence_ids])   # shape: (1, 5)
    with torch.no_grad():
        out = layer(x)                 # shape: (1, 5, 8)

    out_np = out[0].numpy()            # shape: (5, 8)
    print(f"\n  Scaled output shape: {out_np.shape}  → (seq_len=5, d_model=8)")

    for idx, tok_id in enumerate(sentence_ids):
        raw  = E[tok_id]
        scaled = raw * scale
        print(f"\n  '{vocab[tok_id]}':  raw={raw[0]:+.3f} ...  "
              f"×{scale:.3f}  =  {scaled[0]:+.3f} ...")

    # ── full output matrix ────────────────────────────────────────────────────
    section("5. Final Output Matrix — shape (seq_len=5, d_model=8)")
    formula("Shape: [5, 8]  →  5 tokens, each as an 8-dim float vector")
    matrix("Embedded sentence (scaled)", out_np, fmt=".4f")
    heatmap("Embedding heatmap (row=token, col=dimension)", out_np)

    note("Each ROW is one token's vector representation.")
    note("Positional Encoding will be ADDED to this matrix next.")

    # ── what this means ───────────────────────────────────────────────────────
    section("6. What the numbers mean")
    print("""
  Before training, the vectors are random — no structure.
  After training on data, tokens with similar meaning
  cluster together in this 8-dimensional space.

  Example (real GloVe-style intuition):
    king  ≈ [0.2, 0.9, -0.1, ...]
    queen ≈ [0.2, 0.9, -0.1, ...]  ← similar dimensions
    cat   ≈ [-0.8, 0.1, 0.7, ...]  ← very different

  The network LEARNS these values through backpropagation.
  We are just showing the lookup + scaling mechanism here.
    """)

    result("Output shape", f"(batch=1, seq_len={SEQ_LEN}, d_model={D_MODEL})")
    result("Next step", "Add Positional Encoding to this output →  Module 02")

    return out   # pass to next module

# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    demonstrate()