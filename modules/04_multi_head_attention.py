"""
modules/04_multi_head_attention.py
====================================
WHAT IT DOES
------------
Runs h independent attention heads in parallel, each with its own
Q/K/V projections, then concatenates and re-projects the results.

WHY MULTIPLE HEADS?
-------------------
One attention head can only capture ONE type of relationship at a time.
Multiple heads allow the model to simultaneously attend to:
  - Head 1 → syntactic relationships (subject-verb)
  - Head 2 → semantic similarity
  - Head 3 → positional proximity
  ... etc.

MATH
----
  d_k = d_model / h      (each head gets a slice of dimensions)

  For head  i:
    head_i = Attention(X·Wq_i,  X·Wk_i,  X·Wv_i)
           where each W is (d_model × d_k)

  MultiHead(X) = Concat(head_1, …, head_h) · Wo
               where Concat result is (seq_len × d_model)
               and Wo is (d_model × d_model)

  Total param count per layer:
    h × (3 × d_model × d_k)  +  d_model × d_model
  = 3 × d_model² / h × h     +  d_model²
  = 4 × d_model²
  Same as one big attention! But we get h subspaces.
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
class MultiHeadAttention(nn.Module):
    def __init__(self, d_model: int, num_heads: int):
        super().__init__()
        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"
        self.d_model    = d_model
        self.num_heads  = num_heads
        self.d_k        = d_model // num_heads   # dim per head

        # Separate projection matrices per head (explicit, for demo clarity)
        self.Wq_heads = nn.ModuleList([
            nn.Linear(d_model, self.d_k, bias=False) for _ in range(num_heads)
        ])
        self.Wk_heads = nn.ModuleList([
            nn.Linear(d_model, self.d_k, bias=False) for _ in range(num_heads)
        ])
        self.Wv_heads = nn.ModuleList([
            nn.Linear(d_model, self.d_k, bias=False) for _ in range(num_heads)
        ])
        self.Wo = nn.Linear(d_model, d_model, bias=False)   # output projection

        for m in list(self.Wq_heads) + list(self.Wk_heads) + list(self.Wv_heads):
            nn.init.xavier_uniform_(m.weight)
        nn.init.xavier_uniform_(self.Wo.weight)

    def attention(self, Q, K, V, mask=None):
        scores  = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.d_k)
        if mask is not None:
            scores = scores.masked_fill(mask == 0, float('-inf'))
        weights = F.softmax(scores, dim=-1)
        return torch.matmul(weights, V), weights, scores

    def forward(self, x, mask=None):
        head_outputs = []
        head_weights = []
        head_scores  = []
        for i in range(self.num_heads):
            Q = self.Wq_heads[i](x)
            K = self.Wk_heads[i](x)
            V = self.Wv_heads[i](x)
            out, w, s = self.attention(Q, K, V, mask)
            head_outputs.append(out)
            head_weights.append(w)
            head_scores.append(s)

        concat  = torch.cat(head_outputs, dim=-1)   # (b, seq, d_model)
        output  = self.Wo(concat)
        return output, head_outputs, head_weights, head_scores, concat

# ─────────────────────────────────────────────────────────────────────────────
def demonstrate():
    banner("MODULE 04 — MULTI-HEAD ATTENTION")

    D_MODEL   = 8
    NUM_HEADS = 2
    D_K       = D_MODEL // NUM_HEADS   # = 4
    SEQ_LEN   = 5
    BATCH     = 1

    tokens = ["the", "cat", "sat", "on", "mat"]

    section("1. The core idea — h attention heads in parallel")
    print(f"""
  d_model   = {D_MODEL}
  num_heads = {NUM_HEADS}
  d_k       = d_model / num_heads = {D_MODEL}/{NUM_HEADS} = {D_K}  (each head works in {D_K} dims)

  Each head has its OWN Wq, Wk, Wv  ({D_MODEL}×{D_K} matrices).
  Heads learn to focus on DIFFERENT aspects of the input.
  Results are concatenated → single output.
    """)

    torch.manual_seed(99)
    X = torch.randn(BATCH, SEQ_LEN, D_MODEL) * 0.5
    matrix("Input X", X[0], fmt=".3f")

    mha = MultiHeadAttention(D_MODEL, NUM_HEADS)
    with torch.no_grad():
        output, head_outs, head_weights, head_scores, concat = mha(X)

    # ── per-head breakdown ────────────────────────────────────────────────────
    for h in range(NUM_HEADS):
        section(f"2.{h+1}  Head {h+1} of {NUM_HEADS}")
        print(f"\n  Head {h+1} has its own Wq_{h+1}, Wk_{h+1}, Wv_{h+1}  "
              f"each shape ({D_MODEL} × {D_K})")
        formula(f"Q_{h+1} = X·Wq_{h+1},  K_{h+1} = X·Wk_{h+1},  V_{h+1} = X·Wv_{h+1}")
        formula(f"scores_{h+1} = Q_{h+1}·K_{h+1}ᵀ / √{D_K}")
        formula(f"weights_{h+1} = softmax(scores_{h+1})")
        formula(f"head_{h+1} = weights_{h+1} · V_{h+1}")

        matrix(f"  Head {h+1} attention weights", head_weights[h][0], fmt=".4f")
        heatmap(f"  Head {h+1} attention map", head_weights[h][0].numpy())

        print(f"\n  Head {h+1} — who attends to whom:")
        for i, tok in enumerate(tokens):
            w_row   = head_weights[h][0, i].numpy()
            top_j   = int(np.argmax(w_row))
            top_w   = w_row[top_j]
            print(f"    '{tok}' → top target: '{tokens[top_j]}'  weight={top_w:.4f}")

        matrix(f"  Head {h+1} output  (seq_len × d_k={D_K})", head_outs[h][0], fmt=".4f")

    # ── concatenation ─────────────────────────────────────────────────────────
    section("3. Concatenation of all heads")
    formula("Concat = [head_1 | head_2 | ... | head_h]")
    note(f"  head_{1} shape: ({SEQ_LEN}, {D_K})")
    note(f"  head_{2} shape: ({SEQ_LEN}, {D_K})")
    note(f"  Concat shape:  ({SEQ_LEN}, {D_K}×{NUM_HEADS}) = ({SEQ_LEN}, {D_MODEL})")
    matrix("Concatenated heads", concat[0], fmt=".4f")

    print(f"\n  Visual layout of concat (showing which dims come from which head):")
    print(f"  dims 0..{D_K-1} = head 1,   dims {D_K}..{D_MODEL-1} = head 2")
    for pos, tok in enumerate(tokens):
        row = concat[0, pos].numpy()
        h1 = "  ".join(f"{v:+.3f}" for v in row[:D_K])
        h2 = "  ".join(f"{v:+.3f}" for v in row[D_K:])
        print(f"  '{tok}':  [{h1}  |  {h2}]")

    # ── output projection ─────────────────────────────────────────────────────
    section("4. Output Projection  Wo  ∈  ℝ^(d_model × d_model)")
    formula("output = Concat · Wo")
    note(f"Wo shape: ({D_MODEL}, {D_MODEL})")
    note("This mixes information ACROSS heads — each output dim sees all heads.")
    matrix("Wo (output projection weight)", mha.Wo.weight.detach().numpy(), fmt=".3f")
    matrix("Final MHA output  (seq_len × d_model)", output[0], fmt=".4f")

    # ── comparison ────────────────────────────────────────────────────────────
    section("5. Head comparison — do heads differ?")
    print("\n  Attention weight difference between head 1 and head 2:")
    diff = (head_weights[0][0] - head_weights[1][0]).abs().numpy()
    matrix("  |w_head1 - w_head2|", diff, fmt=".4f")
    avg_diff = diff.mean()
    print(f"\n  Average absolute difference: {avg_diff:.4f}")
    if avg_diff > 0.01:
        print("  → Heads are attending to DIFFERENT positions ✓")
    else:
        print("  → Heads are similar (expected with random weights)")

    section("6. Parameter count")
    total = sum(p.numel() for p in mha.parameters())
    print(f"""
  Per head:   3 matrices × ({D_MODEL} × {D_K}) = 3 × {D_MODEL*D_K} = {3*D_MODEL*D_K} params
  All heads:  {NUM_HEADS} × {3*D_MODEL*D_K} = {NUM_HEADS * 3 * D_MODEL * D_K} params
  Wo:         {D_MODEL} × {D_MODEL} = {D_MODEL*D_MODEL} params
  Total:      {total} params
  Formula:    4 × d_model² = 4 × {D_MODEL}² = {4*D_MODEL**2}  ← matches!
    """)

    result("Output shape", f"(batch=1, seq_len={SEQ_LEN}, d_model={D_MODEL})")
    result("Next step", "Add & Norm wraps this output  →  Module 05")

    return output

# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    demonstrate()