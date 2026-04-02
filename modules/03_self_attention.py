"""
modules/03_self_attention.py
=============================
WHAT IT DOES
------------
Every token looks at every other token and decides how much
to "attend" to each one. The output for each token is a
weighted sum of all tokens' values.

MATH (single head)
-------------------
  Given input  X  ∈  ℝ^(seq_len × d_model)

  1. Project to Queries, Keys, Values:
       Q = X · Wq      (seq_len × d_k)
       K = X · Wk      (seq_len × d_k)
       V = X · Wv      (seq_len × d_v)

  2. Compute raw attention scores (how similar is each Q to each K?):
       scores = Q · Kᵀ          (seq_len × seq_len)

  3. Scale to prevent vanishing gradients in softmax:
       scores_scaled = scores / √d_k

  4. Softmax → attention weights (each row sums to 1):
       weights = softmax(scores_scaled)    (seq_len × seq_len)

  5. Weighted sum of values:
       output = weights · V                (seq_len × d_v)

  WHY √d_k scaling?
  -----------------
  If d_k is large, the dot products grow large in magnitude.
  Large inputs to softmax push it into near-zero gradient regions.
  Dividing by √d_k keeps variance ≈ 1 regardless of d_k.
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import math
from utils.visualize import banner, section, matrix, formula, note, result, heatmap

# ─────────────────────────────────────────────────────────────────────────────
class SingleHeadAttention(nn.Module):
    def __init__(self, d_model: int, d_k: int):
        super().__init__()
        self.d_k = d_k
        self.Wq = nn.Linear(d_model, d_k, bias=False)
        self.Wk = nn.Linear(d_model, d_k, bias=False)
        self.Wv = nn.Linear(d_model, d_k, bias=False)
        nn.init.xavier_uniform_(self.Wq.weight)
        nn.init.xavier_uniform_(self.Wk.weight)
        nn.init.xavier_uniform_(self.Wv.weight)

    def forward(self, x, mask=None, verbose=False):
        # x: (batch, seq_len, d_model)
        Q = self.Wq(x)   # (batch, seq_len, d_k)
        K = self.Wk(x)
        V = self.Wv(x)

        scores  = torch.matmul(Q, K.transpose(-2, -1))           # (b, s, s)
        scaled  = scores / math.sqrt(self.d_k)
        if mask is not None:
            scaled = scaled.masked_fill(mask == 0, float('-inf'))
        weights = F.softmax(scaled, dim=-1)
        output  = torch.matmul(weights, V)                        # (b, s, d_k)

        if verbose:
            return output, Q, K, V, scores, scaled, weights
        return output, weights

# ─────────────────────────────────────────────────────────────────────────────
def demonstrate():
    banner("MODULE 03 — SINGLE-HEAD SELF ATTENTION")

    D_MODEL = 8
    D_K     = 4    # projection dimension
    SEQ_LEN = 5
    BATCH   = 1

    tokens = ["the", "cat", "sat", "on", "mat"]

    section("1. What problem does attention solve?")
    print("""
  Consider: "The animal didn't cross the street because it was too tired."
  What does "it" refer to?  → "animal"

  Self-attention lets the model figure this out by letting every token
  look at every other token and decide relevance.

  "it" queries all other tokens:
    attention("it" → "animal") = HIGH   ← most relevant
    attention("it" → "street") = medium
    attention("it" → "the")    = LOW
    """)

    section("2. Input — X matrix  (seq_len × d_model)")
    note("Each row = one token's embedding + positional encoding.")
    torch.manual_seed(7)
    X = torch.randn(BATCH, SEQ_LEN, D_MODEL) * 0.5
    matrix("X (input)", X[0], fmt=".3f")

    # ── projections ───────────────────────────────────────────────────────────
    section("3. Linear Projections — Q, K, V")
    formula("Q = X · Wq    (what am I looking for?)")
    formula("K = X · Wk    (what do I contain / advertise?)")
    formula("V = X · Wv    (what do I actually give if attended to?)")
    print(f"\n  Wq, Wk, Wv shapes:  ({D_MODEL}, {D_K})  →  project d_model={D_MODEL} → d_k={D_K}")
    note("Three DIFFERENT weight matrices → Q, K, V carry different info.")

    attn = SingleHeadAttention(D_MODEL, D_K)
    with torch.no_grad():
        out, Q, K, V, scores, scaled, weights = attn(X, verbose=True)

    matrix("Q — Queries  (what each token is looking for)", Q[0], fmt=".3f")
    matrix("K — Keys     (what each token advertises)", K[0], fmt=".3f")
    matrix("V — Values   (what each token will contribute)", V[0], fmt=".3f")

    # ── raw scores ────────────────────────────────────────────────────────────
    section("4. Raw Attention Scores  =  Q · Kᵀ")
    formula("scores[i][j] = dot(Q[i], K[j])  ←  how much token i attends to token j")
    note("Shape: (seq_len × seq_len) = every pair of tokens scored.")
    matrix("Raw scores  Q·Kᵀ", scores[0], fmt=".3f")
    heatmap("Raw scores heatmap (row=query, col=key)", scores[0].numpy())

    print("\n  Row-by-row meaning:")
    for i, qi in enumerate(tokens):
        row = scores[0, i].numpy()
        top_j = int(np.argmax(row))
        print(f"    '{qi}' attends most to '{tokens[top_j]}'  "
              f"(raw score {row[top_j]:.3f})")

    # ── scaling ───────────────────────────────────────────────────────────────
    section("5. Scaling by 1/√d_k")
    formula(f"scores_scaled = scores / √d_k = scores / √{D_K} = scores / {math.sqrt(D_K):.4f}")
    note("WHY? Dot products grow with d_k. Large values → softmax saturation.")
    print(f"\n  Before scaling — std of scores: {scores[0].std().item():.4f}")
    print(f"  After  scaling — std of scores: {scaled[0].std().item():.4f}")
    print(f"  Target std ≈ 1.0  (achieved by dividing by √{D_K}={math.sqrt(D_K):.2f})")
    matrix("Scaled scores", scaled[0], fmt=".3f")

    # ── softmax ───────────────────────────────────────────────────────────────
    section("6. Softmax → Attention Weights")
    formula("weights[i][j] = exp(scaled[i][j]) / Σ_k exp(scaled[i][k])")
    note("Each ROW sums to 1.0 → probability distribution over tokens.")
    note("High score → high weight → token j strongly influences token i's output.")

    matrix("Attention weights (post-softmax)", weights[0], fmt=".4f")
    heatmap("Attention weights heatmap", weights[0].detach().numpy())

    print("\n  Verifying each row sums to 1:")
    for i, tok in enumerate(tokens):
        row_sum = weights[0, i].sum().item()
        top_j   = weights[0, i].argmax().item()
        top_w   = weights[0, i, top_j].item()
        print(f"    row['{tok}']  sum={row_sum:.6f}  "
              f"→ attends most to '{tokens[top_j]}' with weight {top_w:.4f}")

    # ── weighted sum ──────────────────────────────────────────────────────────
    section("7. Weighted Sum of Values  =  weights · V")
    formula("output[i] = Σ_j  weights[i][j] × V[j]")
    note("Each output token = a blend of ALL value vectors, weighted by attention.")

    print(f"\n  Step-by-step for token 'sat' (row 2):")
    w_row = weights[0, 2].detach().numpy()   # attention from 'sat' to all tokens
    V_np  = V[0].detach().numpy()
    blend = np.zeros(D_K)
    for j, tok in enumerate(tokens):
        contribution = w_row[j] * V_np[j]
        blend += contribution
        vals = "  ".join(f"{v:+.4f}" for v in V_np[j, :4])
        print(f"    {w_row[j]:.4f} × V['{tok}']  [{vals} ...]")
    print(f"    {'─'*60}")
    vals = "  ".join(f"{v:+.4f}" for v in blend[:4])
    print(f"    output['sat'] = [{vals} ...]")

    matrix("Full attention output  (seq_len × d_k)", out[0], fmt=".4f")

    section("8. Summary")
    print(f"""
  Input  X        : ({SEQ_LEN}, {D_MODEL})
  Projections Q,K,V: ({SEQ_LEN}, {D_K})  each
  Scores Q·Kᵀ    : ({SEQ_LEN}, {SEQ_LEN})
  After softmax  : ({SEQ_LEN}, {SEQ_LEN})  ← attention map
  Output weights·V: ({SEQ_LEN}, {D_K})
    """)
    result("Output shape", f"(batch=1, seq_len={SEQ_LEN}, d_k={D_K})")
    result("Next step", "Multi-Head Attention runs h of these in parallel  →  Module 04")

    return out

# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    demonstrate()