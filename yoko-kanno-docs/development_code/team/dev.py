"""Dev-set protocol (276 external dev performances + 20 validation pieces). Sealed test is never loaded here.

- CLEAN rule (frozen, method-independent): drop a piece if the RAW matcher path has a constant offset to the
  ground truth (median signed error > +0.5 beat, IQR < 0.15; lag from delay is negative): that is a score/GT beat mismatch, not tracking.
- FOLDS: dev compositions split in two halves (seed 3). Tune on valid + fold A, check on fold B, and swap.
"""
import json
import random
import sys
from pathlib import Path

sys.path[:0] = [str(Path(__file__).parent), str(Path(__file__).parent.parent)]
import numpy as np
from fastpred import load

ROOT = Path(__file__).resolve().parents[2]
SPLIT = json.loads((ROOT / "external_data/_runs/split.json").read_text())
assert len(SPLIT["test"]) == 101


def offset_bad(c):
    i = np.searchsorted(c["t_ev"], c["gt_t"], side="right") - 1
    s = c["b_ev"][np.clip(i, 0, None)] - c["gt_b"]
    q1, med, q3 = np.quantile(s, [0.25, 0.5, 0.75])
    return med > 0.5 and q3 - q1 < 0.15  # ahead of GT: delay cannot cause this


def tag(d):
    return {k: dict(v, key=k) for k, v in d.items()}


def dev_sets():
    D, H = tag(load("dev_dannenberg")), load("dev_pthmm")
    test = {t.replace("/", "__") for t in SPLIT["test"]}
    assert not set(D) & test, "test piece in dev cache"
    bad = sorted(k for k, c in D.items() if offset_bad(c))
    D = {k: c for k, c in D.items() if k not in bad}
    comps = sorted({k.rsplit("__", 1)[0] for k in D})
    random.Random(3).shuffle(comps)
    A = set(comps[::2])
    fa = {k: c for k, c in D.items() if k.rsplit("__", 1)[0] in A}
    fb = {k: c for k, c in D.items() if k not in fa}
    return fa, fb, H, bad


if __name__ == "__main__":
    fa, fb, H, bad = dev_sets()
    print("fold A", len(fa), "fold B", len(fb), "dropped (GT offset)", len(bad))
    for k in bad:
        print("  ", k)
