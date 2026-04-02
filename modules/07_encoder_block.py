"""
modules/07_encoder_block.py
============================
WHAT IT DOES
------------
Assembles one complete Encoder layer by chaining all previous modules:

  Input
    ↓
  Multi-Head Self-Attention
    ↓
  Add & Norm          (residual 1)
    ↓
  Feed-Forward Network
    ↓
  Add & Norm          (residual 2)
    ↓
  Output (same shape as input)

The full encoder stacks N of these blocks (N=6 in the original paper).

MATH
----
  x1 = LayerNorm(x  + MultiHeadAttention(x))
  x2 = LayerNorm(x1 + FFN(x1))
  output = x2
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import math
from utils.visualize import banner, section, matrix, formula, note, result, heatmap

# ── reuse the classes built in previous modules ────────────────────────────
class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, num_heads):
        super().__init__()
        self.d_k = d_model // num_heads
        self.num_heads = num_heads
        self.Wq = nn.Linear(d_model, d_model, bias=False)
        self.Wk = nn.Linear(d_model, d_model, bias=False)
        self.Wv = nn.Linear(d_model, d_model, bias=False)
        self.Wo = nn.Linear(d_model, d_model, bias=False)
    def forward(self, q, k, v, mask=None):
        b, s, d = q.shape
        h = self.num_heads
        dk = self.d_k
        Q = self.Wq(q).view(b, s, h, dk).transpose(1,2)
        K = self.Wk(k).view(b, s, h, dk).transpose(1,2)
        V = self.Wv(v).view(b, s, h, dk).transpose(1,2)
        scores = torch.matmul(Q, K.transpose(-2,-1)) / math.sqrt(dk)
        if mask is not None:
            scores = scores.masked_fill(mask==0, float('-inf'))
        w = F.softmax(scores, dim=-1)
        out = torch.matmul(w, V).transpose(1,2).contiguous().view(b, s, d)
        return self.Wo(out), w

class FeedForward(nn.Module):
    def __init__(self, d_model, d_ff):
        super().__init__()
        self.W1 = nn.Linear(d_model, d_ff)
        self.W2 = nn.Linear(d_ff, d_model)
    def forward(self, x):
        return self.W2(torch.relu(self.W1(x)))

class AddNorm(nn.Module):
    def __init__(self, d_model):
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
    def forward(self, x, sub):
        return self.norm(x + sub)

# ─────────────────────────────────────────────────────────────────────────────
class EncoderBlock(nn.Module):
    def __init__(self, d_model: int, num_heads: int, d_ff: int):
        super().__init__()
        self.attn     = MultiHeadAttention(d_model, num_heads)
        self.norm1    = AddNorm(d_model)
        self.ffn      = FeedForward(d_model, d_ff)
        self.norm2    = AddNorm(d_model)

    def forward(self, x, mask=None):
        attn_out, weights = self.attn(x, x, x, mask)
        x1  = self.norm1(x, attn_out)
        ffn_out = self.ffn(x1)
        x2  = self.norm2(x1, ffn_out)
        return x2, weights, attn_out, ffn_out

# ─────────────────────────────────────────────────────────────────────────────
def demonstrate():
    banner("MODULE 07 — FULL ENCODER BLOCK")

    D_MODEL   = 8
    NUM_HEADS = 2
    D_FF      = 32
    SEQ_LEN   = 5
    BATCH     = 1
    N_LAYERS  = 2   # stack 2 encoder blocks to show information evolution

    tokens = ["the", "cat", "sat", "on", "mat"]

    section("1. Encoder block architecture")
    print(f"""
  One Encoder Block:
  ┌────────────────────────────────────┐
  │  Input X  ({SEQ_LEN} × {D_MODEL})                │
  │      ↓                            │
  │  Multi-Head Self-Attention        │
  │      ↓                            │
  │  Add & Norm  →  x1                │
  │      ↓                            │
  │  Feed-Forward Network             │
  │      ↓                            │
  │  Add & Norm  →  x2 (output)       │
  └────────────────────────────────────┘

  Full Encoder = Stack N blocks (N=6 in original paper)
  Here we demo N={N_LAYERS} blocks to show evolution.
    """)

    section("2. Input: token embeddings + positional encoding")
    torch.manual_seed(42)
    X = torch.randn(BATCH, SEQ_LEN, D_MODEL) * 0.5
    matrix("Input X (embedding + PE combined)", X[0], fmt=".4f")

    section("3. Running through one Encoder Block — step by step")
    block = EncoderBlock(D_MODEL, NUM_HEADS, D_FF)

    with torch.no_grad():
        x2, weights, attn_out, ffn_out = block(X)

    # Manually re-run to capture intermediate norms
    with torch.no_grad():
        attn_out2, w2 = block.attn(X, X, X)
        x1 = block.norm1(X, attn_out2)
        ffn_out2 = block.ffn(x1)
        x2_ = block.norm2(x1, ffn_out2)

    formula("attn_out = MultiHeadAttention(X, X, X)")
    matrix("attn_out (raw attention output)", attn_out[0], fmt=".4f")

    formula("x1 = LayerNorm(X + attn_out)  ← first Add&Norm")
    matrix("x1 (after first Add & Norm)", x1[0], fmt=".4f")
    print(f"\n  x1 stats per token:")
    for i, tok in enumerate(tokens):
        row = x1[0, i].numpy()
        print(f"    '{tok}'  mean={row.mean():+.5f}  std={row.std():.5f}")

    formula("ffn_out = FFN(x1)  ← position-wise feed-forward")
    matrix("ffn_out (FFN result)", ffn_out[0], fmt=".4f")

    formula("x2 = LayerNorm(x1 + ffn_out)  ← second Add&Norm")
    matrix("x2 — ENCODER BLOCK OUTPUT", x2[0], fmt=".4f")
    print(f"\n  x2 stats per token:")
    for i, tok in enumerate(tokens):
        row = x2[0, i].numpy()
        print(f"    '{tok}'  mean={row.mean():+.5f}  std={row.std():.5f}")

    section("4. Attention weights — what the encoder 'sees'")
    heatmap("Encoder self-attention weights (avg over heads)", weights[0].mean(0).numpy())
    print(f"\n  Per-token top attention target:")
    avg_w = weights[0].mean(0).numpy()
    for i, tok in enumerate(tokens):
        row   = avg_w[i]
        top_j = int(np.argmax(row))
        print(f"    '{tok}' attends most to '{tokens[top_j]}'  (w={row[top_j]:.4f})")

    section("5. Information flow — input vs output comparison")
    print(f"\n  How much did X change after the encoder block?")
    diff = (x2[0] - X[0]).abs().detach().numpy()
    matrix("|output - input|", diff, fmt=".4f")
    print(f"\n  Mean absolute change per token:")
    for i, tok in enumerate(tokens):
        print(f"    '{tok}'  Δ={diff[i].mean():.4f}")

    section("6. Stacking N encoder blocks")
    print(f"\n  Running input through {N_LAYERS} encoder blocks in sequence...")

    blocks = nn.ModuleList([EncoderBlock(D_MODEL, NUM_HEADS, D_FF)
                             for _ in range(N_LAYERS)])
    current = X
    snapshots = [X[0].detach().numpy().copy()]

    with torch.no_grad():
        for layer_idx, blk in enumerate(blocks):
            current, w, _, _ = blk(current)
            snapshots.append(current[0].detach().numpy().copy())
            print(f"\n  After layer {layer_idx+1}:")
            for i, tok in enumerate(tokens):
                row = current[0, i].numpy()
                print(f"    '{tok}'  mean={row.mean():+.5f}  "
                      f"norm={np.linalg.norm(row):.4f}")

    print(f"\n  Token vector norm evolution (how much information 'grows'):")
    print(f"  {'Token':<6}  " +
          "  ".join(f"layer_{i}" for i in range(N_LAYERS+1)))
    print("  " + "─"*50)
    for i, tok in enumerate(tokens):
        norms = "  ".join(f"{np.linalg.norm(s[i]):6.4f}"
                          for s in snapshots)
        print(f"  {tok:<6}  {norms}")

    section("7. Shape invariance")
    print(f"""
  Input shape:   ({BATCH}, {SEQ_LEN}, {D_MODEL})
  Output shape:  {tuple(current.shape)}

  The encoder block PRESERVES shape — same (batch, seq, d_model).
  This allows stacking N blocks without any shape conversion.
    """)

    result("Output shape", f"(batch=1, seq_len={SEQ_LEN}, d_model={D_MODEL})")
    result("Next step", "Decoder starts here  →  Module 08 (Masked Self-Attention)")

    return current

# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    demonstrate()