"""
modules/06_feed_forward.py
===========================
WHAT IT DOES
------------
Applies two linear transformations with a ReLU activation in between,
independently to each token position.

MATH
----
  FFN(x) = max(0,  x·W1 + b1) · W2 + b2

  x    ∈  ℝ^d_model             (one token vector)
  W1   ∈  ℝ^(d_model × d_ff)   (expand)
  b1   ∈  ℝ^d_ff
  W2   ∈  ℝ^(d_ff × d_model)   (contract)
  b2   ∈  ℝ^d_model

  Typical:  d_ff = 4 × d_model   (e.g. 512 → 2048 → 512)

  Step 1: x·W1 + b1   →  expand to d_ff     (d_model → d_ff)
  Step 2: ReLU(...)   →  zero out negatives  (non-linearity)
  Step 3: ·W2 + b2    →  contract back       (d_ff → d_model)

WHY IS IT NEEDED?
-----------------
  Self-attention is a weighted SUM — it is purely LINEAR.
  Linear operations cannot learn XOR, detect features, etc.
  The FFN introduces non-linearity, giving the model expressive power
  to transform representations after attention has "mixed" information.

  Think of it like:
    Attention  → "who should talk to whom" (routing/mixing)
    FFN        → "process the mixed information" (computation)
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import torch
import torch.nn as nn
import numpy as np
from utils.visualize import banner, section, matrix, formula, note, result, heatmap

# ─────────────────────────────────────────────────────────────────────────────
class FeedForward(nn.Module):
    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.0):
        super().__init__()
        self.W1 = nn.Linear(d_model, d_ff)
        self.W2 = nn.Linear(d_ff, d_model)
        self.relu    = nn.ReLU()
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        # x: (batch, seq_len, d_model)
        h = self.relu(self.W1(x))   # (batch, seq_len, d_ff)
        h = self.dropout(h)
        return self.W2(h)           # (batch, seq_len, d_model)

# ─────────────────────────────────────────────────────────────────────────────
def demonstrate():
    banner("MODULE 06 — FEED-FORWARD NETWORK (FFN)")

    D_MODEL = 8
    D_FF    = 32    # 4 × d_model  (typical ratio)
    SEQ_LEN = 5
    BATCH   = 1

    tokens = ["the", "cat", "sat", "on", "mat"]

    section("1. Architecture")
    print(f"""
  Input  x       :  (seq_len={SEQ_LEN}, d_model={D_MODEL})
  ──────────────────────────────────
  Linear W1      :  ({D_MODEL}) → ({D_FF})    [expand ×{D_FF//D_MODEL}]
  ReLU           :  zero out negatives
  Linear W2      :  ({D_FF}) → ({D_MODEL})    [contract ÷{D_FF//D_MODEL}]
  ──────────────────────────────────
  Output         :  (seq_len={SEQ_LEN}, d_model={D_MODEL})

  IMPORTANT: FFN is applied INDEPENDENTLY to each token position.
  Tokens do NOT interact in the FFN (unlike attention).
    """)

    torch.manual_seed(13)
    X = torch.randn(BATCH, SEQ_LEN, D_MODEL) * 0.5
    ffn = FeedForward(D_MODEL, D_FF)

    matrix("Input X", X[0], fmt=".4f")

    section("2. Step 1 — Linear expansion  W1:  d_model → d_ff")
    formula(f"h_pre = X · W1 + b1    shape: ({SEQ_LEN},{D_MODEL}) × ({D_MODEL},{D_FF}) = ({SEQ_LEN},{D_FF})")
    note(f"d_ff = {D_FF} = 4 × d_model.  Each token is projected to {D_FF} dims.")
    note("W1 shape: " + f"({D_MODEL}, {D_FF})  = {D_MODEL*D_FF} parameters")

    with torch.no_grad():
        h_pre = ffn.W1(X)   # before ReLU
    print(f"\n  h_pre shape: {h_pre.shape}  (batch, seq_len, d_ff)")
    matrix("h_pre (before ReLU) — first 8 of 32 cols", h_pre[0, :, :8], fmt=".4f")
    print(f"\n  Stats before ReLU:")
    for i, tok in enumerate(tokens):
        row = h_pre[0, i].numpy()
        neg = (row < 0).sum()
        print(f"    '{tok}'  min={row.min():.3f}  max={row.max():.3f}  "
              f"negatives={neg}/{D_FF}")

    section("3. Step 2 — ReLU Activation")
    formula("ReLU(z) = max(0, z)   → negative values become 0")
    note("This is the ONLY non-linearity in the whole FFN.")
    note("Without it, W1 then W2 would collapse to a single linear layer.")

    h_relu = torch.relu(h_pre)

    print("\n  ReLU effect on token 'sat':")
    pre_row  = h_pre[0, 2, :8].numpy()
    relu_row = h_relu[0, 2, :8].numpy()
    print(f"    Before ReLU : {pre_row.round(3)}")
    print(f"    After  ReLU : {relu_row.round(3)}")
    print(f"    Zeros introduced: {(relu_row == 0).sum()} of 8 shown")

    print(f"\n  Sparsity after ReLU (fraction of zeros per token):")
    for i, tok in enumerate(tokens):
        row    = h_relu[0, i].numpy()
        zeros  = (row == 0).sum()
        pct    = zeros / D_FF * 100
        bar    = "█" * int(pct / 5)
        print(f"    '{tok}'  zeros={zeros}/{D_FF}  ({pct:.0f}%)  {bar}")

    note("Sparsity is useful — each token activates a DIFFERENT subset of neurons.")
    note("Think of d_ff neurons as a 'dictionary' of features; ReLU selects them.")

    matrix("h_relu (after ReLU) — first 8 of 32 cols", h_relu[0, :, :8], fmt=".4f")

    section("4. Step 3 — Linear contraction  W2:  d_ff → d_model")
    formula(f"output = h_relu · W2 + b2    shape: ({SEQ_LEN},{D_FF}) × ({D_FF},{D_MODEL}) = ({SEQ_LEN},{D_MODEL})")
    note(f"W2 shape: ({D_FF}, {D_MODEL})  = {D_FF*D_MODEL} parameters")
    note("Compresses the 32-dim representation back to 8 dims.")

    with torch.no_grad():
        output = ffn(X)

    matrix("FFN output", output[0], fmt=".4f")
    heatmap("FFN output heatmap", output[0].detach().numpy())

    section("5. Per-position independence — proof")
    note("Apply FFN to token 'sat' alone vs. as part of full sentence.")
    X_single = X[0, 2:3].unsqueeze(0)   # just 'sat', shape (1,1,8)
    with torch.no_grad():
        out_single = ffn(X_single)[0, 0].numpy()
        out_full   = output[0, 2].numpy()

    print(f"\n  FFN('sat' alone)    : {out_single[:4].round(4)}")
    print(f"  FFN('sat' in sent)  : {out_full[:4].round(4)}")
    print(f"  Difference          : {np.abs(out_single - out_full)[:4].round(6)}")
    print(f"  Max diff = {np.abs(out_single - out_full).max():.8f}  ← exactly 0")
    note("Confirmed: FFN is position-wise. Each token processed independently ✓")

    section("6. Parameter count")
    W1_params = D_MODEL * D_FF + D_FF          # weight + bias
    W2_params = D_FF * D_MODEL + D_MODEL
    total     = W1_params + W2_params
    print(f"""
  W1: {D_MODEL} × {D_FF} + {D_FF}(bias) = {W1_params}
  W2: {D_FF} × {D_MODEL} + {D_MODEL}(bias) = {W2_params}
  Total: {total} parameters

  In the real transformer (d_model=512, d_ff=2048):
    W1: 512×2048 = 1,048,576  params
    W2: 2048×512 = 1,048,576  params
    Total per FFN: ~2M params!
    """)

    result("Output shape", f"(batch=1, seq_len={SEQ_LEN}, d_model={D_MODEL})")
    result("Next step", "Full Encoder Block  →  Module 07")

    return output

# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    demonstrate()