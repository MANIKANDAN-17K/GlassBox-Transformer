"""
modules/09_cross_attention.py
==============================
WHAT IT DOES
------------
Connects encoder and decoder. The decoder queries the encoder's output.

MATH
----
  Queries  Q = decoder_hidden · Wq    ← from DECODER
  Keys     K = encoder_output · Wk    ← from ENCODER
  Values   V = encoder_output · Wv    ← from ENCODER

  scores  = Q · Kᵀ / √d_k
  weights = softmax(scores)
  output  = weights · V

  NO mask here — decoder positions can attend to ALL encoder positions.

WHY THIS DESIGN?
----------------
  Q from decoder:  "what information do I need right now?"
  K from encoder:  "what information does each source word carry?"
  V from encoder:  "here is the actual content of each source word"

  This allows the decoder to selectively "translate" by focusing on
  the relevant source words for each target word it generates.

  Example — translating "the cat sat":
    When generating "le"   → Q attends to K["the"]
    When generating "chat" → Q attends to K["cat"]
    When generating "est assis" → Q attends to K["sat"]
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
class CrossAttention(nn.Module):
    def __init__(self, d_model: int, num_heads: int):
        super().__init__()
        self.d_k = d_model // num_heads
        self.num_heads = num_heads
        self.Wq = nn.Linear(d_model, d_model, bias=False)  # decoder query
        self.Wk = nn.Linear(d_model, d_model, bias=False)  # encoder key
        self.Wv = nn.Linear(d_model, d_model, bias=False)  # encoder value
        self.Wo = nn.Linear(d_model, d_model, bias=False)

    def forward(self, decoder_hidden, encoder_output, mask=None):
        b  = decoder_hidden.size(0)
        sd = decoder_hidden.size(1)   # decoder seq len
        se = encoder_output.size(1)   # encoder seq len
        h, dk = self.num_heads, self.d_k

        Q = self.Wq(decoder_hidden).view(b, sd, h, dk).transpose(1,2)
        K = self.Wk(encoder_output).view(b, se, h, dk).transpose(1,2)
        V = self.Wv(encoder_output).view(b, se, h, dk).transpose(1,2)

        scores  = torch.matmul(Q, K.transpose(-2,-1)) / math.sqrt(dk)
        weights = F.softmax(scores, dim=-1)
        out = torch.matmul(weights, V).transpose(1,2).contiguous().view(b, sd, -1)
        return self.Wo(out), weights, scores

# ─────────────────────────────────────────────────────────────────────────────
def demonstrate():
    banner("MODULE 09 — CROSS-ATTENTION (Encoder-Decoder Bridge)")

    D_MODEL    = 8
    NUM_HEADS  = 2
    SRC_LEN    = 5   # encoder output length (source sentence)
    TGT_LEN    = 5   # decoder hidden length (target so far)

    src_tokens = ["the",   "cat",  "sat",   "on",    "mat"]
    tgt_tokens = ["<SOS>", "le",   "chat",  "est",   "assis"]

    section("1. What is different from self-attention?")
    print(f"""
  Self-attention  (encoder & decoder masked):
    Q, K, V all come from the SAME sequence
    → "how do tokens in MY sequence relate to each other?"

  Cross-attention (decoder only, second sub-layer):
    Q from DECODER hidden state  →  "what am I looking for?"
    K from ENCODER output        →  "what does the source contain?"
    V from ENCODER output        →  "what is the source content?"
    → "which source words are relevant for my current generation step?"

  Score matrix shape: (tgt_len={TGT_LEN}) × (src_len={SRC_LEN})
    Each decoder position scores against ALL encoder positions.
    No mask! Decoder can freely attend to any source position.
    """)

    section("2. Inputs")
    torch.manual_seed(55)
    encoder_output = torch.randn(1, SRC_LEN, D_MODEL) * 0.5
    decoder_hidden = torch.randn(1, TGT_LEN, D_MODEL) * 0.5

    print(f"  Encoder output shape: {encoder_output.shape}  ← from encoder final layer")
    print(f"  Decoder hidden shape: {decoder_hidden.shape}  ← from masked self-attention")
    matrix("Encoder output (source memory)", encoder_output[0], fmt=".3f")
    matrix("Decoder hidden (target query)",  decoder_hidden[0], fmt=".3f")

    section("3. Projection step")
    formula("Q = decoder_hidden · Wq      ← queries COME FROM DECODER")
    formula("K = encoder_output · Wk      ← keys   COME FROM ENCODER")
    formula("V = encoder_output · Wv      ← values COME FROM ENCODER")
    note("Wq projects decoder queries into the same space as encoder keys.")
    note("K and V are derived from encoder output — the 'memory' of the source.")

    cross_attn = CrossAttention(D_MODEL, NUM_HEADS)
    with torch.no_grad():
        output, weights, scores = cross_attn(decoder_hidden, encoder_output)

    section("4. Score matrix — (tgt_len × src_len)")
    formula("scores = Q · Kᵀ / √d_k    shape: (tgt_len, src_len)")
    print(f"\n  Score matrix shape: {scores[0, 0].shape}  "
          f"(one head, tgt_len={TGT_LEN} × src_len={SRC_LEN})")
    print(f"\n  rows = target tokens (decoder), cols = source tokens (encoder)")

    avg_scores = scores[0].mean(0).numpy()
    print(f"\n  {'':8}", end="")
    for t in src_tokens: print(f"  {t:>8}", end="")
    print()
    print("  " + "─"*60)
    for i, tok in enumerate(tgt_tokens):
        print(f"  {tok:>8}", end="")
        for j in range(SRC_LEN):
            print(f"  {avg_scores[i,j]:>8.3f}", end="")
        print()

    section("5. Attention weights — softmax of scores")
    formula("weights = softmax(scores)    each ROW sums to 1.0")
    avg_w = weights[0].mean(0).detach().numpy()

    print(f"\n  Attention weights (avg over {NUM_HEADS} heads):")
    print(f"  rows = TARGET tokens,  cols = SOURCE tokens")
    print(f"\n  {'':8}", end="")
    for t in src_tokens: print(f"  {t:>8}", end="")
    print()
    print("  " + "─"*60)
    for i, tok in enumerate(tgt_tokens):
        print(f"  {tok:>8}", end="")
        row = avg_w[i]
        for j in range(SRC_LEN):
            print(f"  {row[j]:>8.4f}", end="")
        top_j = int(np.argmax(row))
        print(f"  ← top: '{src_tokens[top_j]}'")

    heatmap("Cross-attention map (row=target, col=source)", avg_w)
    note("Bright spots show which source words each target word attends to.")

    section("6. Value retrieval — weighted sum of encoder content")
    formula("output[i] = Σ_j  weights[i][j] × V[j]")
    note("Each decoder position gets a custom blend of encoder information.")

    print(f"\n  For target token 'chat' (pos 2), retrieve from encoder:")
    w_row = avg_w[2]
    V_proj = cross_attn.Wv(encoder_output)[0].detach().numpy()   # projected values
    blend  = np.zeros(D_MODEL)
    for j, src_tok in enumerate(src_tokens):
        contribution = w_row[j] * V_proj[j]
        blend += contribution
        print(f"    {w_row[j]:.4f} × V['{src_tok}']  contrib_norm="
              f"{np.linalg.norm(w_row[j] * V_proj[j]):.4f}")
    print(f"    ─────────────────")
    print(f"    output['chat']  norm={np.linalg.norm(blend[:4]):.4f}")

    matrix("Cross-attention output  (tgt_len × d_model)", output[0], fmt=".4f")

    section("7. No masking needed here — why?")
    print(f"""
  In masked self-attention: we block future TARGET positions
  because we must not peek ahead in the target sequence.

  In cross-attention: there are no "future" encoder positions.
  The entire source sentence is already encoded and available.
  The decoder is FREE to attend to any source position at any time.

  Think of it like: a translator can re-read the original sentence
  as many times as needed, in any order, while writing the translation.
    """)

    result("Q source",    "Decoder hidden  (target sequence)")
    result("K,V source",  "Encoder output  (source sequence)")
    result("Score shape", f"({TGT_LEN}, {SRC_LEN})  = (tgt_len, src_len)")
    result("Output shape", f"(batch=1, tgt_len={TGT_LEN}, d_model={D_MODEL})")
    result("Next step", "Full Decoder Block  →  Module 10")

    return output

# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    demonstrate()