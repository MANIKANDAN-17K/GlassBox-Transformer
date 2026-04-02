"""
main.py
=======
Run every module in sequence.
Each module is fully self-contained — you can also run them individually:
    python modules/01_embedding.py
    python modules/02_positional_encoding.py
    ...
"""

import sys, os
sys.path.insert(0, os.path.dirname(__file__))

MODULES = [
    ("modules.01_embedding",           "01 — Embedding"),
    ("modules.02_positional_encoding", "02 — Positional Encoding"),
    ("modules.03_self_attention",      "03 — Self Attention"),
    ("modules.04_multi_head_attention","04 — Multi-Head Attention"),
    ("modules.05_add_norm",            "05 — Add & Norm"),
    ("modules.06_feed_forward",        "06 — Feed-Forward Network"),
    ("modules.07_encoder_block",       "07 — Encoder Block"),
    ("modules.08_masked_attention",    "08 — Masked Self-Attention"),
    ("modules.09_cross_attention",     "09 — Cross Attention"),
    ("modules.10_decoder_block",       "10 — Decoder Block"),
    ("modules.11_output_projection",   "11 — Output Projection"),
    ("modules.12_full_transformer",    "12 — Full Transformer"),
]

def run_all():
    import importlib
    W = 72
    print("\n" + "█"*W)
    print("  TRANSFORMER FROM SCRATCH — Full Demonstration Run")
    print("  Each module shows its math + step-by-step output")
    print("█"*W)

    for mod_path, label in MODULES:
        print(f"\n\n{'▓'*W}")
        print(f"  RUNNING: {label}")
        print(f"{'▓'*W}")
        try:
            mod = importlib.import_module(mod_path)
            mod.demonstrate()
        except Exception as e:
            print(f"\n  ✗ ERROR in {mod_path}: {e}")
            import traceback; traceback.print_exc()
        input("\n  ── Press ENTER to continue to next module ──\n")

    print("\n" + "█"*W)
    print("  ALL DONE — Transformer fully demonstrated!")
    print("█"*W + "\n")

def run_single(n: int):
    """Run just module N (1-indexed)."""
    import importlib
    mod_path, label = MODULES[n - 1]
    print(f"\nRunning module {n}: {label}")
    mod = importlib.import_module(mod_path)
    mod.demonstrate()

if __name__ == "__main__":
    if len(sys.argv) == 2:
        run_single(int(sys.argv[1]))
    else:
        run_all()