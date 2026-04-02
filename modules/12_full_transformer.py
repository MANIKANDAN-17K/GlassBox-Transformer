"""
modules/12_full_transformer.py
================================
WHAT IT DOES
------------
Assembles ALL previous modules into a complete Encoder-Decoder Transformer.
Runs a full forward pass and shows the data flowing through every stage.
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import math
from utils.visualize import banner, section, matrix, formula, note, result, heatmap

# ══════════════════════════════════════════════════════════════════════════════
# All sub-modules in one file for completeness
# ══════════════════════════════════════════════════════════════════════════════

class Embedding(nn.Module):
    def __init__(self, vocab_size, d_model):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, d_model)
        self.scale = d_model ** 0.5
    def forward(self, x):
        return self.emb(x) * self.scale

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=100):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(max_len).unsqueeze(1).float()
        div = torch.exp(torch.arange(0, d_model, 2).float() *
                        (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0))
    def forward(self, x):
        return x + self.pe[:, :x.size(1)]

class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, h):
        super().__init__()
        self.dk = d_model // h; self.h = h
        self.Wq = nn.Linear(d_model, d_model, bias=False)
        self.Wk = nn.Linear(d_model, d_model, bias=False)
        self.Wv = nn.Linear(d_model, d_model, bias=False)
        self.Wo = nn.Linear(d_model, d_model, bias=False)
    def forward(self, q, k, v, mask=None):
        b, sq, d = q.shape; se = k.shape[1]
        Q = self.Wq(q).view(b,sq,self.h,self.dk).transpose(1,2)
        K = self.Wk(k).view(b,se,self.h,self.dk).transpose(1,2)
        V = self.Wv(v).view(b,se,self.h,self.dk).transpose(1,2)
        s = torch.matmul(Q, K.transpose(-2,-1)) / math.sqrt(self.dk)
        if mask is not None:
            if mask.dim()==2: mask=mask.unsqueeze(0).unsqueeze(0)
            s = s.masked_fill(mask==0, float('-inf'))
        w = F.softmax(s, dim=-1)
        out = torch.matmul(w,V).transpose(1,2).contiguous().view(b,sq,d)
        return self.Wo(out), w

class FFN(nn.Module):
    def __init__(self, d, dff):
        super().__init__()
        self.W1=nn.Linear(d,dff); self.W2=nn.Linear(dff,d)
    def forward(self, x):
        return self.W2(torch.relu(self.W1(x)))

class AddNorm(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.norm = nn.LayerNorm(d)
    def forward(self, x, sub):
        return self.norm(x + sub)

class EncoderBlock(nn.Module):
    def __init__(self, d, h, dff):
        super().__init__()
        self.attn=MultiHeadAttention(d,h); self.n1=AddNorm(d)
        self.ffn=FFN(d,dff); self.n2=AddNorm(d)
    def forward(self, x, mask=None):
        a,w=self.attn(x,x,x,mask)
        x1=self.n1(x,a)
        x2=self.n2(x1,self.ffn(x1))
        return x2, w

class DecoderBlock(nn.Module):
    def __init__(self, d, h, dff):
        super().__init__()
        self.sa=MultiHeadAttention(d,h); self.n1=AddNorm(d)
        self.ca=MultiHeadAttention(d,h); self.n2=AddNorm(d)
        self.ffn=FFN(d,dff); self.n3=AddNorm(d)
    def forward(self, tgt, enc, tgt_mask=None):
        a1,ws=self.sa(tgt,tgt,tgt,tgt_mask); x1=self.n1(tgt,a1)
        a2,wc=self.ca(x1,enc,enc); x2=self.n2(x1,a2)
        x3=self.n3(x2,self.ffn(x2))
        return x3, ws, wc

# ══════════════════════════════════════════════════════════════════════════════

class Transformer(nn.Module):
    def __init__(self, src_vocab, tgt_vocab, d_model, num_heads,
                 d_ff, num_enc_layers, num_dec_layers):
        super().__init__()
        self.src_emb = Embedding(src_vocab, d_model)
        self.tgt_emb = Embedding(tgt_vocab, d_model)
        self.src_pe  = PositionalEncoding(d_model)
        self.tgt_pe  = PositionalEncoding(d_model)
        self.encoder = nn.ModuleList(
            [EncoderBlock(d_model, num_heads, d_ff) for _ in range(num_enc_layers)])
        self.decoder = nn.ModuleList(
            [DecoderBlock(d_model, num_heads, d_ff) for _ in range(num_dec_layers)])
        self.proj = nn.Linear(d_model, tgt_vocab)

    def encode(self, src):
        x = self.src_pe(self.src_emb(src))
        enc_weights = []
        for layer in self.encoder:
            x, w = layer(x)
            enc_weights.append(w)
        return x, enc_weights

    def decode(self, tgt, enc_out):
        tgt_mask = torch.tril(torch.ones(tgt.size(1), tgt.size(1)))
        x = self.tgt_pe(self.tgt_emb(tgt))
        self_ws, cross_ws = [], []
        for layer in self.decoder:
            x, ws, wc = layer(x, enc_out, tgt_mask)
            self_ws.append(ws); cross_ws.append(wc)
        return x, self_ws, cross_ws

    def forward(self, src, tgt):
        enc_out, enc_w = self.encode(src)
        dec_out, sw, cw = self.decode(tgt, enc_out)
        logits = self.proj(dec_out)
        probs  = F.softmax(logits, dim=-1)
        return probs, logits, enc_out, dec_out, enc_w, sw, cw

# ─────────────────────────────────────────────────────────────────────────────
def demonstrate():
    banner("MODULE 12 — FULL TRANSFORMER (End-to-End)")

    SRC_VOCAB  = 12
    TGT_VOCAB  = 12
    D_MODEL    = 8
    NUM_HEADS  = 2
    D_FF       = 32
    N_ENC      = 2
    N_DEC      = 2
    SRC_LEN    = 5
    TGT_LEN    = 5

    src_vocab = {0:"<PAD>",1:"the",2:"cat",3:"sat",4:"on",5:"mat",
                 6:"a",7:"big",8:"dog",9:"<EOS>",10:"<SOS>",11:"<UNK>"}
    tgt_vocab = {0:"<PAD>",1:"le",2:"chat",3:"est",4:"assis",5:"sur",
                 6:"tapis",7:"un",8:"gros",9:"chien",10:"<SOS>",11:"<EOS>"}

    src_ids = torch.tensor([[1, 2, 3, 4, 5]])    # "the cat sat on mat"
    tgt_ids = torch.tensor([[10, 1, 2, 3, 4]])   # "<SOS> le chat est assis"
    src_toks = [src_vocab[i] for i in src_ids[0].tolist()]
    tgt_toks = [tgt_vocab[i] for i in tgt_ids[0].tolist()]

    section("1. Configuration")
    print(f"""
  Task           : English → French translation (toy)
  Source         : {src_toks}
  Target (in)    : {tgt_toks}
  d_model        : {D_MODEL}
  num_heads      : {NUM_HEADS}
  d_ff           : {D_FF}
  encoder layers : {N_ENC}
  decoder layers : {N_DEC}
  src vocab size : {SRC_VOCAB}
  tgt vocab size : {TGT_VOCAB}
    """)

    torch.manual_seed(0)
    model = Transformer(SRC_VOCAB, TGT_VOCAB, D_MODEL, NUM_HEADS,
                        D_FF, N_ENC, N_DEC)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"  Total parameters: {total_params:,}")

    section("2. ENCODER PASS")
    print(f"\n  Source IDs: {src_ids[0].tolist()}")

    with torch.no_grad():
        # Step by step encoder
        src_emb = model.src_emb(src_ids)
        print(f"\n  ① Source embedding  shape: {src_emb.shape}")
        matrix("  src_emb", src_emb[0], fmt=".3f")

        src_pe = model.src_pe(src_emb)
        print(f"\n  ② + Positional Encoding  shape: {src_pe.shape}")
        matrix("  src_emb + PE", src_pe[0], fmt=".3f")

        enc_x = src_pe
        for i, layer in enumerate(model.encoder):
            enc_x, ew = layer(enc_x)
            print(f"\n  ③ Encoder Layer {i+1}  shape: {enc_x.shape}")
            ew_avg = ew[0].mean(0).numpy()
            print(f"     Attention: {src_toks[int(ew_avg[0].argmax())]} "
                  f"→ top src attn from '{src_toks[0]}' = {ew_avg[0].max():.4f}")
        enc_out = enc_x
        matrix("  Final Encoder Output (memory)", enc_out[0], fmt=".4f")

    section("3. DECODER PASS")
    print(f"\n  Target IDs: {tgt_ids[0].tolist()}")

    with torch.no_grad():
        tgt_emb = model.tgt_emb(tgt_ids)
        print(f"\n  ① Target embedding  shape: {tgt_emb.shape}")

        tgt_pe = model.tgt_pe(tgt_emb)
        print(f"  ② + Positional Encoding  shape: {tgt_pe.shape}")

        tgt_mask = torch.tril(torch.ones(TGT_LEN, TGT_LEN))
        dec_x = tgt_pe
        for i, layer in enumerate(model.decoder):
            dec_x, ws, wc = layer(dec_x, enc_out, tgt_mask)
            print(f"\n  ③ Decoder Layer {i+1}  shape: {dec_x.shape}")
            wc_avg = wc[0].mean(0).detach().numpy()
            print(f"     Cross-attn: tgt pos 1 ('{tgt_toks[1]}') "
                  f"tops src '{src_toks[int(wc_avg[1].argmax())]}' "
                  f"w={wc_avg[1].max():.4f}")
        dec_out = dec_x
        matrix("  Final Decoder Output", dec_out[0], fmt=".4f")

    section("4. OUTPUT PROJECTION")
    with torch.no_grad():
        logits = model.proj(dec_out)
        probs  = F.softmax(logits, dim=-1)

    print(f"\n  Logits shape : {logits.shape}  (seq_len, vocab_size)")
    print(f"  Probs  shape : {probs.shape}")

    print(f"\n  Predicted tokens:")
    for i, tok in enumerate(tgt_toks):
        pred_id  = int(probs[0, i].argmax())
        pred_tok = tgt_vocab[pred_id]
        conf     = probs[0, i, pred_id].item()
        bar      = "█" * int(conf * 30)
        print(f"    After '{tok:>8}' → predict '{pred_tok:<8}' "
              f"prob={conf:.4f}  {bar}")

    section("5. Complete data flow summary")
    print(f"""
  ENCODER:
    src_ids          {tuple(src_ids.shape)}
      ↓ Embedding × √d
    src_emb          {tuple(src_emb.shape)}
      ↓ + PE
    src_emb+PE       {tuple(src_pe.shape)}
      ↓ × {N_ENC} EncoderBlocks (MHA → AddNorm → FFN → AddNorm)
    enc_out          {tuple(enc_out.shape)}  ← "memory"

  DECODER:
    tgt_ids          {tuple(tgt_ids.shape)}
      ↓ Embedding × √d
    tgt_emb          {tuple(tgt_emb.shape)}
      ↓ + PE
    tgt_emb+PE       {tuple(tgt_pe.shape)}
      ↓ × {N_DEC} DecoderBlocks (MaskedMHA → CrossAttn(enc_out) → FFN)
    dec_out          {tuple(dec_out.shape)}

  OUTPUT:
    dec_out          {tuple(dec_out.shape)}
      ↓ Linear
    logits           {tuple(logits.shape)}
      ↓ Softmax
    probs            {tuple(probs.shape)}
      ↓ argmax
    predicted token  per position
    """)

    section("6. Cross-attention heatmap — full model")
    with torch.no_grad():
        _, _, enc_out2, _, _, _, cross_ws = model(src_ids, tgt_ids)
    last_cross = cross_ws[-1][0].mean(0).detach().numpy()
    print(f"\n  Cross-attention (last decoder layer, avg heads):")
    print(f"  rows=target, cols=source")
    print(f"\n  {'':8}", end="")
    for t in src_toks: print(f"  {t:>6}", end="")
    print()
    for i, tok in enumerate(tgt_toks):
        print(f"  {tok:>8}", end="")
        for j in range(SRC_LEN):
            print(f"  {last_cross[i,j]:>6.4f}", end="")
        print()
    heatmap("Final cross-attention (target→source)", last_cross)

    result("Model total params", f"{total_params:,}")
    result("Final output shape", f"{tuple(probs.shape)}")
    print(f"\n{'═'*72}")
    print(f"  ALL MODULES COMPLETE — You've built a Transformer from scratch!")
    print(f"{'═'*72}\n")

# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    demonstrate()