"""
modules/11_output_projection.py
================================
WHAT IT DOES
------------
Projects the decoder output (d_model dims) to vocabulary-size logits,
then applies softmax to get a probability distribution over all tokens.

MATH
----
  decoder_output  ∈  ℝ^(seq_len × d_model)

  logits  = decoder_output · W_out + b     shape: (seq_len, vocab_size)
  probs   = softmax(logits)                shape: (seq_len, vocab_size)

  For each position i:
    probs[i][v] = probability that the next token is v

  Predicted token = argmax(probs[i])   ← greedy decoding

  During training, we use cross-entropy loss:
    loss = -log(probs[i][gold_token_id])

NOTE on weight tying
--------------------
  Often W_out = Embedding_table.T  (weight tying).
  This shares parameters and often improves performance.
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from utils.visualize import banner, section, matrix, formula, note, result

# ─────────────────────────────────────────────────────────────────────────────
class OutputProjection(nn.Module):
    def __init__(self, d_model: int, vocab_size: int):
        super().__init__()
        self.linear = nn.Linear(d_model, vocab_size)

    def forward(self, x):
        logits = self.linear(x)
        probs  = F.softmax(logits, dim=-1)
        return logits, probs

# ─────────────────────────────────────────────────────────────────────────────
def demonstrate():
    banner("MODULE 11 — OUTPUT PROJECTION (Linear + Softmax)")

    D_MODEL    = 8
    VOCAB_SIZE = 10
    SEQ_LEN    = 5

    vocab = {
        0:"<PAD>", 1:"the",  2:"cat",  3:"sat",
        4:"on",    5:"mat",  6:"a",    7:"big",
        8:"dog",   9:"<EOS>"
    }
    tgt_tokens = ["<SOS>", "le", "chat", "est", "assis"]
    gold_ids   = [1, 2, 3, 4, 9]   # "the cat sat on <EOS>"  (dummy gold)

    section("1. Why do we need this layer?")
    print(f"""
  Decoder output is a vector of {D_MODEL} floats per position.
  But we need a PROBABILITY over {VOCAB_SIZE} vocabulary tokens.

  Solution:
    Linear projection: d_model={D_MODEL} → vocab_size={VOCAB_SIZE}
    Softmax:           raw scores → probabilities (sum to 1)

  W_out shape: ({D_MODEL}, {VOCAB_SIZE}) = {D_MODEL*VOCAB_SIZE} parameters
    """)

    torch.manual_seed(33)
    decoder_out = torch.randn(1, SEQ_LEN, D_MODEL) * 0.5
    proj = OutputProjection(D_MODEL, VOCAB_SIZE)

    matrix("Decoder output (input to projection)", decoder_out[0], fmt=".3f")

    section("2. Linear projection → logits")
    formula("logits = decoder_output · W_out + b    shape: (seq_len, vocab_size)")
    note("Each position independently projected to vocab-size scores (logits).")

    with torch.no_grad():
        logits, probs = proj(decoder_out)

    matrix("Logits (raw scores before softmax)", logits[0], fmt=".4f")

    section("3. Softmax → probability distribution")
    formula("probs[v] = exp(logit[v]) / Σ_k exp(logit[k])")
    note("Output: a probability distribution over entire vocabulary.")
    note("Each row sums to 1.0 and all values are ≥ 0.")

    print(f"\n  Probability distributions (one per decoder position):")
    print(f"  {'TgtTok':<8}", end="")
    for vid, vtok in vocab.items():
        print(f"  {vtok:>6}", end="")
    print(f"  {'argmax':>10}")
    print("  " + "─"*100)

    for i, tok in enumerate(tgt_tokens):
        row = probs[0, i].numpy()
        print(f"  {tok:<8}", end="")
        for j in range(VOCAB_SIZE):
            print(f"  {row[j]:>6.4f}", end="")
        pred_id = int(np.argmax(row))
        print(f"  → '{vocab[pred_id]}'")
        # verify sum
    print(f"\n  Row sums: {probs[0].sum(-1).numpy().round(6)}")
    note("All rows sum to 1.0 ✓")

    section("4. Greedy token prediction")
    formula("predicted_id = argmax(probs[i])")
    print(f"\n  Position-by-position prediction:")
    for i, tok in enumerate(tgt_tokens):
        pred_id  = int(probs[0, i].argmax())
        pred_tok = vocab[pred_id]
        conf     = probs[0, i, pred_id].item()
        bar      = "█" * int(conf * 20)
        print(f"    After '{tok}' → predict: '{pred_tok}' "
              f"(prob={conf:.4f})  {bar}")

    section("5. Cross-entropy loss (training objective)")
    formula("loss = -log(probs[i][gold_token_id])")
    note("We penalize low probability on the correct token.")
    print(f"\n  Computing loss at each position:")
    total_loss = 0.0
    for i, tok in enumerate(tgt_tokens):
        gold_id  = gold_ids[i]
        gold_tok = vocab[gold_id]
        p_gold   = probs[0, i, gold_id].item()
        loss_i   = -np.log(p_gold + 1e-9)
        total_loss += loss_i
        print(f"    pos {i} '{tok}' → gold='{gold_tok}' "
              f"p={p_gold:.4f}  -log(p)={loss_i:.4f}")
    print(f"\n  Average cross-entropy loss = {total_loss/SEQ_LEN:.4f}")
    print(f"  (Backprop through this to update ALL transformer weights)")

    section("6. Temperature scaling (bonus)")
    formula("scaled_logits = logits / T")
    print(f"\n  Temperature T controls confidence:")
    for T in [0.5, 1.0, 2.0]:
        scaled_probs = F.softmax(logits[0, 0] / T, dim=-1).numpy()
        max_p = scaled_probs.max()
        ent   = -np.sum(scaled_probs * np.log(scaled_probs + 1e-9))
        print(f"    T={T:.1f}  max_prob={max_p:.4f}  entropy={ent:.4f}  "
              + ("← sharp / confident" if T < 1 else
                 "← balanced" if T == 1 else "← flat / random"))

    result("Input",  f"(batch=1, seq_len={SEQ_LEN}, d_model={D_MODEL})")
    result("Logits", f"(batch=1, seq_len={SEQ_LEN}, vocab_size={VOCAB_SIZE})")
    result("Probs",  f"(batch=1, seq_len={SEQ_LEN}, vocab_size={VOCAB_SIZE})")
    result("Next step", "Full Transformer end-to-end  →  Module 12")

    return probs

# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    demonstrate()