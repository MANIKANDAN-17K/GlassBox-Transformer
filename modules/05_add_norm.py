"""
modules/05_add_norm.py
=======================
WHAT IT DOES
------------
Two operations applied after EVERY sub-layer (attention, FFN):
  1. ADD      → residual connection (add input to output)
  2. NORM     → Layer Normalization (normalize the vector)

MATH
----
  Residual connection:
    x_residual = x_input + sublayer(x_input)

  Layer Normalization (per token vector, across d_model dims):
    μ  = mean(x)              ← mean of the d_model values
    σ² = variance(x)          ← variance of the d_model values
    x̂  = (x - μ) / √(σ² + ε)  ← normalize to zero mean, unit variance
    y  = γ × x̂ + β            ← scale and shift (learned per dim)

  γ (gamma) and β (beta) are LEARNED parameters.
  ε (epsilon) ≈ 1e-5 prevents division by zero.

WHY RESIDUAL CONNECTION?
------------------------
  Without it, deep networks have vanishing gradients.
  The shortcut path guarantees gradient can flow directly
  from output back to input without passing through attention/FFN.

WHY LAYER NORM?
---------------
  - Keeps activations in a stable range → stable training
  - Applied per-token (across d_model dims), unlike BatchNorm
    which works across batch (bad for variable-length sequences)
  - Re-centers and re-scales each token's representation
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import torch
import torch.nn as nn
import numpy as np
from utils.visualize import banner, section, matrix, formula, note, result

# ─────────────────────────────────────────────────────────────────────────────
class AddNorm(nn.Module):
    def __init__(self, d_model: int, epsilon: float = 1e-5):
        super().__init__()
        self.norm = nn.LayerNorm(d_model, eps=epsilon)
        # gamma (weight) and beta (bias) are learned — init: γ=1, β=0

    def forward(self, x, sublayer_output):
        return self.norm(x + sublayer_output)

# ─────────────────────────────────────────────────────────────────────────────
def layer_norm_manual(x: np.ndarray, gamma: np.ndarray, beta: np.ndarray,
                       eps: float = 1e-5):
    """Manual LayerNorm for demonstration."""
    mu    = x.mean(axis=-1, keepdims=True)
    var   = x.var(axis=-1, keepdims=True)
    x_hat = (x - mu) / np.sqrt(var + eps)
    return gamma * x_hat + beta, mu, var, x_hat

# ─────────────────────────────────────────────────────────────────────────────
def demonstrate():
    banner("MODULE 05 — ADD & NORM (Residual + Layer Normalization)")

    D_MODEL = 8
    SEQ_LEN = 5
    BATCH   = 1
    EPSILON = 1e-5

    tokens = ["the", "cat", "sat", "on", "mat"]

    section("1. Why do we need this?")
    print("""
  Deep networks (6-12 encoder layers) suffer from:
    ① Vanishing gradients → early layers stop learning
    ② Covariate shift     → activations drift, training unstable

  Two cheap fixes applied after EVERY sub-layer:
    ① Residual connection → direct gradient highway
    ② Layer normalization → stable activation scale
    """)

    torch.manual_seed(5)
    X      = torch.randn(BATCH, SEQ_LEN, D_MODEL) * 2.0   # input to sub-layer
    sublayer_out = torch.randn(BATCH, SEQ_LEN, D_MODEL) * 1.5  # simulated attention output

    section("2. Step 1 — Residual (Add)")
    formula("x_residual = x_input + sublayer(x_input)")
    note("The input is added element-wise to the sub-layer output.")
    note("Shape does NOT change: both are (seq_len, d_model).")

    X_np   = X[0].numpy()
    sub_np = sublayer_out[0].numpy()
    res_np = X_np + sub_np

    print(f"\n  Token 'sat' (row 2) — addition step:")
    x_row   = X_np[2]
    sub_row = sub_np[2]
    res_row = res_np[2]
    print(f"    x_input      : {x_row[:4].round(3)}")
    print(f"    sublayer_out : {sub_row[:4].round(3)}")
    print(f"    sum          : {res_row[:4].round(3)}")

    matrix("x_input      (before sub-layer)", X_np, fmt=".3f")
    matrix("sublayer_out (attention output)", sub_np, fmt=".3f")
    matrix("x_residual   = x + sublayer",    res_np, fmt=".3f")

    print(f"\n  Why does this help gradients?")
    print(f"""
  Forward pass:  output = sublayer(x) + x
  Backward pass: dL/dx  = dL/d_output × (d_sublayer/dx + 1)
                                                          ↑
                                           This '1' ensures gradient
                                           ALWAYS flows, even if
                                           d_sublayer/dx ≈ 0
    """)

    section("3. Step 2 — Layer Normalization")
    formula("μ  = mean(x_residual)    over d_model dims, per token")
    formula("σ² = var(x_residual)     over d_model dims, per token")
    formula("x̂  = (x_residual - μ) / √(σ² + ε)")
    formula("y  = γ × x̂ + β         (γ, β are learned parameters)")
    print(f"\n  ε (epsilon) = {EPSILON}  (prevents divide-by-zero)")

    gamma = np.ones(D_MODEL)    # init: all 1s
    beta  = np.zeros(D_MODEL)   # init: all 0s
    note("At init: γ=1, β=0 → output = normalized input (no scaling/shifting yet).")
    note("Network learns γ and β during training to undo normalization if needed.")

    print(f"\n  Token-by-token normalization:")
    print(f"  {'Token':<6}  {'mean':>8}  {'variance':>10}  "
          f"{'norm_mean':>10}  {'norm_var':>10}  {'first 3 normed dims'}")
    print("  " + "─"*75)

    normed_rows = []
    for i, tok in enumerate(tokens):
        row = res_np[i]
        mu  = row.mean()
        var = row.var()
        y, mu_arr, var_arr, x_hat = layer_norm_manual(
            row[np.newaxis], gamma[np.newaxis], beta[np.newaxis], EPSILON
        )
        y = y[0]
        normed_rows.append(y)
        y_mean = y.mean()
        y_var  = y.var()
        dims   = "  ".join(f"{v:+.3f}" for v in y[:3])
        print(f"  {tok:<6}  {mu:>8.4f}  {var:>10.4f}  "
              f"{y_mean:>10.6f}  {y_var:>10.4f}  [{dims}]")

    note("After normalization: mean ≈ 0, variance ≈ 1 for every token row ✓")

    section("4. Detailed walk-through for token 'sat'")
    idx = 2
    row = res_np[idx]
    mu  = row.mean()
    var = row.var()
    print(f"\n  x_residual['sat'] = {row.round(4)}")
    print(f"\n  μ  = mean({row.round(2)}) = {mu:.6f}")
    print(f"  σ² = var(...)             = {var:.6f}")
    print(f"  σ  = √(σ² + ε)            = {np.sqrt(var + EPSILON):.6f}")
    x_hat = (row - mu) / np.sqrt(var + EPSILON)
    print(f"\n  x̂  = (x - μ) / σ         = {x_hat.round(4)}")
    print(f"  γ  = {gamma}")
    print(f"  β  = {beta}")
    y_out = gamma * x_hat + beta
    print(f"\n  y  = γ·x̂ + β              = {y_out.round(4)}")
    print(f"\n  Check: mean(y) = {y_out.mean():.8f}  (≈ 0)")
    print(f"         var(y)  = {y_out.var():.8f}  (≈ 1)")

    section("5. PyTorch AddNorm — full module")
    add_norm = AddNorm(D_MODEL)
    with torch.no_grad():
        output = add_norm(X, sublayer_out)
    matrix("Final AddNorm output", output[0], fmt=".4f")

    print("\n  Verify output statistics per token:")
    for i, tok in enumerate(tokens):
        row = output[0, i].numpy()
        print(f"    '{tok}'  mean={row.mean():+.6f}  std={row.std():.6f}")

    section("6. Where is Add&Norm used in the Transformer?")
    print("""
  Encoder layer:
    x1 = AddNorm(x,   MultiHeadAttention(x))
    x2 = AddNorm(x1,  FeedForward(x1))

  Decoder layer:
    x1 = AddNorm(x,   MaskedSelfAttention(x))
    x2 = AddNorm(x1,  CrossAttention(x1, encoder_out))
    x3 = AddNorm(x2,  FeedForward(x2))

  Applied 2× per encoder layer, 3× per decoder layer.
    """)

    result("Output shape", f"(batch=1, seq_len={SEQ_LEN}, d_model={D_MODEL})")
    result("Next step", "Feed-Forward Network  →  Module 06")

    return output

# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    demonstrate()