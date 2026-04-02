"""
modules/02_positional_encoding.py
==================================
WHAT IT DOES
------------
Adds a unique positional signal to each token's embedding so the
Transformer knows WHERE in the sequence each token sits.

WHY IT EXISTS
-------------
Self-attention has NO sense of order — "cat sat on mat" and
"mat on sat cat" would produce the SAME attention scores without PE.
We must inject position information explicitly.

MATH  (Vaswani et al. 2017, Section 3.5)
-----------------------------------------
  For position  pos  (0, 1, 2, …, seq_len-1)
  For dimension  i   (0, 1, 2, …, d_model/2 - 1)

  PE(pos, 2i)   = sin( pos / 10000^(2i / d_model) )
  PE(pos, 2i+1) = cos( pos / 10000^(2i / d_model) )

  ─ Even dimensions  → sine wave
  ─ Odd  dimensions  → cosine wave
  ─ Each dimension pair (2i, 2i+1) oscillates at a different frequency
  ─ Low  i  → high frequency (changes fast with position)
  ─ High i  → low  frequency (changes slowly with position)

  Final output = Embedding(x) + PE
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import torch
import torch.nn as nn
import numpy as np
import math
from utils.visualize import banner, section, matrix, formula, note, result, heatmap

# ─────────────────────────────────────────────────────────────────────────────
class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_seq_len: int = 50, dropout: float = 0.0):
        super().__init__()
        self.d_model = d_model
        self.dropout = nn.Dropout(dropout)

        # Build the PE matrix once — shape (max_seq_len, d_model)
        pe = torch.zeros(max_seq_len, d_model)
        position = torch.arange(0, max_seq_len).unsqueeze(1).float()  # (seq, 1)

        # div_term = 1 / 10000^(2i/d_model)  for i in 0..d_model/2
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float()
            * (-math.log(10000.0) / d_model)
        )

        pe[:, 0::2] = torch.sin(position * div_term)   # even dims
        pe[:, 1::2] = torch.cos(position * div_term)   # odd  dims

        # Register as buffer (not a learnable parameter)
        self.register_buffer("pe", pe.unsqueeze(0))    # (1, max_seq, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, seq_len, d_model)
        seq_len = x.size(1)
        return self.dropout(x + self.pe[:, :seq_len, :])

# ─────────────────────────────────────────────────────────────────────────────
def demonstrate():
    banner("MODULE 02 — POSITIONAL ENCODING")

    D_MODEL  = 8
    SEQ_LEN  = 5
    MAX_SEQ  = 20

    section("1. The Problem — why order matters")
    print("""
  Transformer self-attention computes:
      score(token_i, token_j) = dot(Q_i, K_j)

  This score is the SAME regardless of where i and j sit in
  the sequence. The model is "bag-of-words" without position info.

  Solution: add a unique positional vector to every token embedding
  BEFORE it enters attention. Same embedding + different position
  signal = different representation.
    """)

    section("2. The Formula — step by step")
    formula("PE(pos, 2i)   = sin( pos / 10000^(2i/d_model) )")
    formula("PE(pos, 2i+1) = cos( pos / 10000^(2i/d_model) )")
    print(f"\n  d_model = {D_MODEL}")
    print(f"  seq_len = {SEQ_LEN}  (positions 0 .. {SEQ_LEN-1})")
    print(f"  i runs from 0 to d_model/2 - 1 = {D_MODEL//2 - 1}")

    section("3. Computing div_term for each dimension pair")
    formula("div_term[i] = 1 / 10000^(2i/d_model)  =  exp(-2i * log(10000) / d_model)")
    note("This gives a different frequency for each (dim pair).")

    for i in range(D_MODEL // 2):
        freq = 1.0 / (10000 ** (2 * i / D_MODEL))
        print(f"  i={i}  →  div_term = 1/10000^({2*i}/{D_MODEL}) = {freq:.6f}"
              f"   wavelength ≈ {2*math.pi/freq:.1f} positions")

    section("4. Building the PE matrix row by row (one row = one position)")
    formula("Each row = the positional signal for that position")

    pe_layer = PositionalEncoding(D_MODEL, MAX_SEQ)
    PE = pe_layer.pe[0].numpy()   # shape (MAX_SEQ, D_MODEL)

    print(f"\n  Full PE matrix shape: {PE.shape}  (max_seq={MAX_SEQ}, d_model={D_MODEL})")
    print(f"\n  Showing first {SEQ_LEN} positions:\n")
    print("  pos |  dim0(sin)  dim1(cos)  dim2(sin)  dim3(cos)  "
          "dim4(sin)  dim5(cos)  dim6(sin)  dim7(cos)")
    print("  " + "-"*88)
    for pos in range(SEQ_LEN):
        vals = "  ".join(f"{PE[pos, d]:+.4f}" for d in range(D_MODEL))
        print(f"   {pos}  |  {vals}")

    section("5. Why sin AND cos? Why not just sin?")
    print("""
  For a fixed offset δ, the PE at (pos+δ) is a LINEAR FUNCTION
  of the PE at (pos).  This means the model can learn to attend
  "k positions ahead" using a simple linear transformation.

  With only sin:
      sin(pos + δ) = sin(pos)cos(δ) + cos(pos)sin(δ)
      → we NEED cos(pos) to express this!
  So we pair sin + cos for each frequency.

  With the pair (sin, cos) at frequency f:
      [sin(f·pos), cos(f·pos)]
  rotating by δ is just a 2×2 rotation matrix applied to the pair.
    """)

    section("6. Frequency bands — low vs high")
    note("Dim 0/1 (i=0): highest frequency — changes every position")
    note("Dim 6/7 (i=3): lowest frequency  — changes very slowly")
    print()
    for i in range(D_MODEL // 2):
        freq = 1.0 / (10000 ** (2 * i / D_MODEL))
        wave_len = 2 * math.pi / freq
        bar = "█" * max(1, min(40, int(wave_len / 50)))
        print(f"  dim {2*i}/{2*i+1}  freq={freq:.5f}  wavelength={wave_len:8.1f}  {bar}")

    section("7. Heatmap of the PE matrix (first 12 positions × 8 dims)")
    heatmap("PE matrix  (row=position, col=dimension)", PE[:12])

    section("8. Adding PE to Embeddings")
    formula("output = Embedding(tokens) × √d_model  +  PE[0:seq_len]")
    note("Both tensors have shape (seq_len, d_model) → elementwise add")

    # Create a dummy embedding output
    torch.manual_seed(42)
    dummy_emb = torch.randn(1, SEQ_LEN, D_MODEL) * 0.5
    pe_out    = pe_layer(dummy_emb)

    vocab = {0:"<PAD>",1:"the",2:"cat",3:"sat",4:"on",5:"mat"}
    tok_names = ["the","cat","sat","on","mat"]

    print(f"\n  {'Token':<6} {'Embedding (first 4 dims)':<40} "
          f"{'PE signal (first 4 dims)':<40} {'Sum (first 4 dims)'}")
    print("  " + "─"*120)
    for pos in range(SEQ_LEN):
        emb_v = dummy_emb[0, pos, :4].numpy()
        pe_v  = PE[pos, :4]
        sum_v = emb_v + pe_v
        e_str = "  ".join(f"{v:+.3f}" for v in emb_v)
        p_str = "  ".join(f"{v:+.3f}" for v in pe_v)
        s_str = "  ".join(f"{v:+.3f}" for v in sum_v)
        print(f"  {tok_names[pos]:<6} [{e_str}]  +  [{p_str}]  =  [{s_str}]")

    section("9. Final output shape")
    result("PE matrix shape", f"({MAX_SEQ}, {D_MODEL})")
    result("Output shape",    f"(batch=1, seq_len={SEQ_LEN}, d_model={D_MODEL})")
    result("Next step", "Feed this into Self-Attention  →  Module 03")

    return pe_out

# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    demonstrate()