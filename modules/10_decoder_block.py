"""
modules/10_decoder_block.py
============================
WHAT IT DOES
------------
One complete Decoder layer:

  Target Input
      ↓
  Masked Self-Attention   (tokens attend to past target tokens only)
      ↓
  Add & Norm              (residual 1)
      ↓
  Cross-Attention         (target queries attend to encoder output)
      ↓
  Add & Norm              (residual 2)
      ↓
  Feed-Forward Network
      ↓
  Add & Norm              (residual 3)
      ↓
  Output

Three sub-layers vs encoder's two. Three Add&Norm operations.
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import math
from utils.visualize import banner, section, matrix, formula, note, result, heatmap

# ── helper classes ─────────────────────────────────────────────────────────
class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, num_heads):
        super().__init__()
        self.d_k = d_model // num_heads
        self.h = num_heads
        self.Wq = nn.Linear(d_model, d_model, bias=False)
        self.Wk = nn.Linear(d_model, d_model, bias=False)
        self.Wv = nn.Linear(d_model, d_model, bias=False)
        self.Wo = nn.Linear(d_model, d_model, bias=False)
    def forward(self, q, k, v, mask=None):
        b,sq,d = q.shape; se = k.shape[1]
        h,dk = self.h, self.d_k
        Q = self.Wq(q).view(b,sq,h,dk).transpose(1,2)
        K = self.Wk(k).view(b,se,h,dk).transpose(1,2)
        V = self.Wv(v).view(b,se,h,dk).transpose(1,2)
        scores = torch.matmul(Q,K.transpose(-2,-1))/math.sqrt(dk)
        if mask is not None:
            if mask.dim()==2: mask=mask.unsqueeze(0).unsqueeze(0)
            scores = scores.masked_fill(mask==0, float('-inf'))
        w = F.softmax(scores, dim=-1)
        out = torch.matmul(w,V).transpose(1,2).contiguous().view(b,sq,d)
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
class DecoderBlock(nn.Module):
    def __init__(self, d_model: int, num_heads: int, d_ff: int):
        super().__init__()
        self.masked_attn  = MultiHeadAttention(d_model, num_heads)
        self.norm1        = AddNorm(d_model)
        self.cross_attn   = MultiHeadAttention(d_model, num_heads)
        self.norm2        = AddNorm(d_model)
        self.ffn          = FeedForward(d_model, d_ff)
        self.norm3        = AddNorm(d_model)

    def forward(self, tgt, enc_out, tgt_mask=None):
        # ① Masked self-attention
        a1, w_self  = self.masked_attn(tgt, tgt, tgt, tgt_mask)
        x1          = self.norm1(tgt, a1)

        # ② Cross-attention (Q=x1, K=V=enc_out)
        a2, w_cross = self.cross_attn(x1, enc_out, enc_out, mask=None)
        x2          = self.norm2(x1, a2)

        # ③ FFN
        a3          = self.ffn(x2)
        x3          = self.norm3(x2, a3)

        return x3, w_self, w_cross, x1, x2

# ─────────────────────────────────────────────────────────────────────────────
def demonstrate():
    banner("MODULE 10 — FULL DECODER BLOCK")

    D_MODEL   = 8
    NUM_HEADS = 2
    D_FF      = 32
    SRC_LEN   = 5
    TGT_LEN   = 5

    src_tokens = ["the", "cat", "sat", "on", "mat"]
    tgt_tokens = ["<SOS>", "le", "chat", "est", "assis"]

    section("1. Decoder block vs encoder block")
    print(f"""
  Encoder block has 2 sub-layers:
    ① Self-attention  (no mask)
    ② FFN

  Decoder block has 3 sub-layers:
    ① MASKED self-attention  (causal mask → no future peeking)
    ② CROSS-attention        (attend to encoder output)
    ③ FFN

  Each sub-layer is wrapped with Add & Norm (residual).
    """)

    torch.manual_seed(77)
    enc_out = torch.randn(1, SRC_LEN, D_MODEL) * 0.5   # from encoder
    tgt_in  = torch.randn(1, TGT_LEN, D_MODEL) * 0.5   # target embeddings + PE

    # Causal mask for target
    tgt_mask = torch.tril(torch.ones(TGT_LEN, TGT_LEN))

    matrix("Encoder output (memory)", enc_out[0], fmt=".3f")
    matrix("Target input (tgt emb + PE)", tgt_in[0], fmt=".3f")
    print(f"\n  Causal mask for target:")
    for i, tok in enumerate(tgt_tokens):
        row = tgt_mask[i].numpy()
        bar = "".join("✓ " if v else "✗ " for v in row)
        print(f"    {tok:<8}  {bar}")

    block = DecoderBlock(D_MODEL, NUM_HEADS, D_FF)
    with torch.no_grad():
        out, w_self, w_cross, x1, x2 = block(tgt_in, enc_out, tgt_mask)

    section("2. Sub-layer ① — Masked Self-Attention + Add&Norm")
    formula("a1 = MaskedSelfAttention(tgt, tgt, tgt, causal_mask)")
    formula("x1 = LayerNorm(tgt + a1)")

    w_self_avg = w_self[0].mean(0).detach().numpy()
    heatmap("Masked self-attention weights (lower triangular)", w_self_avg)
    print(f"\n  Upper triangle is 0 — future positions blocked ✓")
    matrix("x1 — after masked attn + Add&Norm", x1[0], fmt=".4f")

    section("3. Sub-layer ② — Cross-Attention + Add&Norm")
    formula("a2 = CrossAttention(Q=x1, K=enc_out, V=enc_out)")
    formula("x2 = LayerNorm(x1 + a2)")
    note("Q from decoder, K and V from ENCODER. No mask here.")

    w_cross_avg = w_cross[0].mean(0).detach().numpy()
    print(f"\n  Cross-attention weights  (rows=target, cols=source):")
    print(f"  {'':8}", end="")
    for t in src_tokens: print(f"  {t:>7}", end="")
    print()
    for i, tok in enumerate(tgt_tokens):
        print(f"  {tok:>8}", end="")
        row = w_cross_avg[i]
        for j in range(SRC_LEN):
            print(f"  {row[j]:>7.4f}", end="")
        top = int(np.argmax(row))
        print(f"  ← '{src_tokens[top]}'")

    heatmap("Cross-attention map (target→source)", w_cross_avg)
    matrix("x2 — after cross-attn + Add&Norm", x2[0], fmt=".4f")

    section("4. Sub-layer ③ — FFN + Add&Norm")
    formula("a3 = FFN(x2)")
    formula("x3 = LayerNorm(x2 + a3)  ← final decoder output")
    matrix("x3 — DECODER BLOCK OUTPUT", out[0], fmt=".4f")

    section("5. Residual flow — shape preservation at each step")
    print(f"\n  Shape at each stage:")
    print(f"    tgt_in  : {tgt_in.shape}")
    print(f"    x1      : {x1.shape}   (after masked attn + norm)")
    print(f"    x2      : {x2.shape}   (after cross attn + norm)")
    print(f"    out(x3) : {out.shape}   (after FFN + norm)")
    note("All shapes identical → residuals always valid")

    section("6. What each sub-layer contributes")
    delta_1 = (x1[0] - tgt_in[0]).abs().mean().item()
    delta_2 = (x2[0] - x1[0]).abs().mean().item()
    delta_3 = (out[0] - x2[0]).abs().mean().item()
    print(f"""
  Mean absolute change at each step:
    tgt → x1  (masked self-attn): {delta_1:.5f}
    x1  → x2  (cross-attention) : {delta_2:.5f}
    x2  → x3  (FFN)             : {delta_3:.5f}

  Interpretation:
    Masked self-attn → refines target representation using target context
    Cross-attention  → injects source (encoder) information
    FFN              → transforms the combined representation
    """)

    result("Output shape", f"(batch=1, tgt_len={TGT_LEN}, d_model={D_MODEL})")
    result("Next step", "Output projection → token probabilities  →  Module 11")

    return out, enc_out

# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    demonstrate()