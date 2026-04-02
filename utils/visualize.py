"""
utils/visualize.py
------------------
Shared printing helpers used by every module.
Every helper prints a titled box so output is easy to scan.
"""

import numpy as np

# ── terminal width ────────────────────────────────────────────────────────────
W = 72

def banner(title: str, char: str = "═") -> None:
    """Print a bold section header."""
    pad = max(0, W - len(title) - 4)
    left = pad // 2
    right = pad - left
    print(f"\n{char * W}")
    print(f"{char*left}  {title}  {char*right}")
    print(f"{char * W}")

def section(title: str) -> None:
    print(f"\n{'─' * W}")
    print(f"  ▶  {title}")
    print(f"{'─' * W}")

def matrix(name: str, arr, fmt: str = ".4f", max_rows: int = 8, max_cols: int = 8) -> None:
    """Print a named matrix with shape info."""
    import torch
    if hasattr(arr, "detach"):
        arr = arr.detach().numpy()
    arr = np.array(arr)
    print(f"\n  [{name}]  shape={arr.shape}")
    # truncate for readability
    r = min(arr.shape[0], max_rows)
    rows = arr[:r] if arr.ndim == 2 else arr
    if arr.ndim == 2:
        c = min(arr.shape[1], max_cols)
        rows = arr[:r, :c]
        for i, row in enumerate(rows):
            vals = "  ".join(f"{v:{fmt}}" for v in row)
            print(f"    row[{i}]: [ {vals} ]")
        if arr.shape[0] > max_rows:
            print(f"    ... ({arr.shape[0] - max_rows} more rows)")
        if arr.shape[1] > max_cols:
            print(f"    ... ({arr.shape[1] - max_cols} more cols)")
    elif arr.ndim == 1:
        vals = "  ".join(f"{v:{fmt}}" for v in arr[:max_cols])
        print(f"    [ {vals} ]")
    else:
        print(f"    {arr}")

def heatmap(name: str, arr, max_size: int = 8) -> None:
    """ASCII heatmap using block characters."""
    import torch
    if hasattr(arr, "detach"):
        arr = arr.detach().numpy()
    arr = np.array(arr, dtype=float)
    if arr.ndim != 2:
        return
    blocks = " ░▒▓█"
    r = min(arr.shape[0], max_size)
    c = min(arr.shape[1], max_size)
    sub = arr[:r, :c]
    lo, hi = sub.min(), sub.max()
    rng = hi - lo if hi != lo else 1.0
    print(f"\n  [{name}]  heatmap (shape={arr.shape})  min={lo:.3f}  max={hi:.3f}")
    for row in sub:
        line = ""
        for v in row:
            idx = int((v - lo) / rng * (len(blocks) - 1))
            line += blocks[idx] * 2
        print(f"    |{line}|")

def formula(text: str) -> None:
    print(f"\n  MATH  ▷  {text}")

def note(text: str) -> None:
    print(f"  NOTE  ·  {text}")

def result(label: str, value) -> None:
    print(f"  ✓  {label}: {value}")