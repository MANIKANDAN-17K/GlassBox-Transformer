"""
modules/08_masked_attention.py
================================
WHAT IT DOES
------------
Same as self-attention BUT with a causal mask that prevents each
decoder position from attending to FUTURE positions.

WHY?
----
During training, we feed the target sequence all at once (shifted right).
Without masking, position 2 could "cheat" by looking at position 3, 4...
The mask forces the model to predict each token using ONLY past tokens.

At inference time, tokens are generated one by one left-to-right,
so this mask mimics the real generation process.

MATH
----
  Same as regular attention but before softmax:
    scores[i][j] = -∞   if  j > i   (future position)
    scores[i][j] = Q·Kᵀ  otherwise

  After softmax, -∞ becomes 0 → zero attention to future positions.

  Mask matrix M  (seq_len × seq_len):
    M[i][j] = 1  if j ≤ i   (allowed: past and present)
    M[i][j] = 0  if j > i   (blocked: future)

  This gives a lower-triangular matrix:
    pos:  0  1  2  3  4
    0  [  1  0  0  0  0 ]   token 0 sees only itself
    1  [  1  1  0  0  0 ]   token 1 sees positions 0,1
    2  [  1  1  1  0  0 ]   token 2 sees positions 0,1,2
    3  [  1  1  1  1  0 ]
    4  [  1  1  1  1  1 ]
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
def build_causal_mask(seq_len: int) -> torch.Tensor:
    """Lower triangular mask. 1 = attend, 0 = block."""
    return torch.tril(torch.ones(seq_len, seq_len))

class MaskedSelfAttention(nn.Module):
    def __init__(self, d_model: int, num_heads: int):
        super().__init__()
        self.d_k = d_model // num_heads
        self.num_heads = num_heads
        self.Wq = nn.Linear(d_model, d_model, bias=False)
        self.Wk = nn.Linear(d_model, d_model, bias=False)
        self.Wv = nn.Linear(d_model, d_model, bias=False)
        self.Wo = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x, mask=None):
        b, s, d = x.shape
        h, dk = self.num_heads, self.d_k
        Q = self.Wq(x).view(b,s,h,dk).transpose(1,2)
        K = self.Wk(x).view(b,s,h,dk).transpose(1,2)
        V = self.Wv(x).view(b,s,h,dk).transpose(1,2)

        scores = torch.matmul(Q, K.transpose(-2,-1)) / math.sqrt(dk)

        # Apply mask: replace future positions with -inf
        if mask is not None:
            mask = mask.unsqueeze(0).unsqueeze(0)   # (1,1,s,s)
            scores = scores.masked_fill(mask == 0, float('-inf'))

        weights = F.softmax(scores, dim=-1)
        out = torch.matmul(weights, V).transpose(1,2).contiguous().view(b,s,d)
        return self.Wo(out), weights, scores

# ─────────────────────────────────────────────────────────────────────────────
def demonstrate():
    banner("MODULE 08 — MASKED SELF-ATTENTION (Decoder)")

    D_MODEL   = 8
    NUM_HEADS = 2
    SEQ_LEN   = 5

    target_tokens = ["<SOS>", "le", "chat", "est", "assis"]   # French target

    section("1. The problem without masking")
    print("""
  During training we want to predict: "le chat est assis"
  We feed (shifted): "<SOS> le chat est assis"

  Without masking, when predicting "chat" (pos 2):
    attention can see "est", "assis" (future!)  → CHEATING

  With masking, when predicting "chat" (pos 2):
    attention sees only "<SOS>", "le"  → correct auto-regressive behavior

  At INFERENCE we generate one token at a time anyway,
  but during TRAINING we process all positions in parallel.
  The mask enforces the causal constraint in parallel.
    """)

    section("2. The Causal Mask Matrix")
    mask = build_causal_mask(SEQ_LEN)
    formula("mask[i][j] = 1 if j ≤ i  else 0")
    print(f"\n  Mask matrix ({SEQ_LEN}×{SEQ_LEN}):")
    print(f"\n  {'':10}", end="")
    for tok in target_tokens:
        print(f"  {tok:>8}", end="")
    print()
    print("  " + "─"*60)
    for i, tok_i in enumerate(target_tokens):
        print(f"  {tok_i:>10}", end="")
        for j in range(SEQ_LEN):
            val = int(mask[i, j].item())
            sym = "  ✓" if val else "  ✗"
            print(f"  {sym:>8}", end="")
        print()

    print(f"\n  ✓ = can attend  |  ✗ = blocked (future position)")
    print(f"\n  Row 0 ('<SOS>'): can only see itself")
    print(f"  Row 2 ('chat'): can see '<SOS>', 'le', 'chat'")
    print(f"  Row 4 ('assis'): can see all 5 positions")

    section("3. How -inf masking works in softmax")
    formula("masked_scores[i][j] = scores[i][j]  if j ≤ i")
    formula("masked_scores[i][j] = -∞             if j > i")
    formula("softmax(-∞) = exp(-∞) / Σ = 0 / Σ ≈ 0  (blocked out)")

    print("\n  Example — raw scores for token 'chat' (pos 2):")
    raw_scores_example = np.array([-0.3, 0.7, 1.2, 0.9, -0.1])
    print(f"    raw scores: {raw_scores_example}")
    masked = raw_scores_example.copy()
    masked[3:] = float('-inf')
    print(f"    after mask: {masked}")
    exp_vals = np.array([np.exp(v) if v != float('-inf') else 0 for v in masked])
    softmax_out = exp_vals / exp_vals.sum()
    print(f"    exp values: {exp_vals.round(4)}")
    print(f"    softmax out:{softmax_out.round(4)}")
    print(f"    → positions 3,4 get EXACTLY 0 weight ✓")

    section("4. Full forward pass — unmasked vs masked comparison")
    torch.manual_seed(21)
    X = torch.randn(1, SEQ_LEN, D_MODEL) * 0.5
    attn = MaskedSelfAttention(D_MODEL, NUM_HEADS)

    with torch.no_grad():
        out_unmasked, w_unmasked, s_unmasked = attn(X, mask=None)
        out_masked,   w_masked,   s_masked   = attn(X, mask=mask)

    print("\n  Attention weights WITHOUT mask (head 0 avg):")
    w_no = w_unmasked[0].mean(0).numpy()
    print(f"  {'':10}", end="")
    for t in target_tokens: print(f"  {t:>8}", end="")
    print()
    for i, tok in enumerate(target_tokens):
        print(f"  {tok:>10}", end="")
        for j in range(SEQ_LEN):
            print(f"  {w_no[i,j]:>8.4f}", end="")
        print()

    print("\n  Attention weights WITH causal mask (head 0 avg):")
    w_m = w_masked[0].mean(0).detach().numpy()
    for i, tok in enumerate(target_tokens):
        print(f"  {tok:>10}", end="")
        for j in range(SEQ_LEN):
            val = w_m[i, j]
            sym = f"  {val:>8.4f}" if val > 1e-6 else "       0.0"
            print(sym, end="")
        print()

    heatmap("Masked attention weights (lower triangular)", w_m)
    note("Only lower-triangular entries are non-zero — future is blocked ✓")

    section("5. Output comparison")
    diff = (out_masked[0] - out_unmasked[0]).abs().detach().numpy()
    print(f"\n  Mean absolute difference (masked vs unmasked) per token:")
    for i, tok in enumerate(target_tokens):
        d = diff[i].mean()
        print(f"    '{tok}'  Δ = {d:.5f}")
    note("Early tokens (pos 0,1) differ most — they lose future context.")

    matrix("Masked attention output", out_masked[0], fmt=".4f")

    section("6. Summary")
    print(f"""
  Causal mask ensures:
    ① Auto-regressive property: predict token[i] from tokens[0..i-1]
    ② Parallel training:        process all positions simultaneously
    ③ No information leakage:   position j cannot influence position i < j

  At inference (generation):
    Step 1: feed <SOS>          → predict 'le'
    Step 2: feed <SOS>, le      → predict 'chat'
    Step 3: feed <SOS>, le, chat → predict 'est'
    ... the causal mask is implicitly satisfied by not having future tokens
    """)

    result("Output shape", f"(batch=1, seq_len={SEQ_LEN}, d_model={D_MODEL})")
    result("Next step", "Cross-Attention connects encoder memory  →  Module 09")

    return out_masked

# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    demonstrate()