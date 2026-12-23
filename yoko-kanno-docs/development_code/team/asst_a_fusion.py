"""Fast/slow fusion: robust follower on full-look-ahead notes (A, 146 ms) and a
fast follower on look-ahead-2 notes (B, 86 ms). Report B while |B-A| <= tol, else A.
Both are causal, so the fusion is causal."""
import numpy as np
from fastpred import eval_path, load, predict


def fused(a, b, lead_a=0.15, lead_b=0.08, tol=0.5):
    ta, pa = predict(a["t_ev"], a["b_ev"], a["onsets"], lead_a)
    tb, pb = predict(b["t_ev"], b["b_ev"], b["onsets"], lead_b)
    t = np.union1d(ta, tb)
    va = pa[np.clip(np.searchsorted(ta, t, side="right") - 1, 0, None)]
    vb = pb[np.clip(np.searchsorted(tb, t, side="right") - 1, 0, None)]
    return t, np.where(np.abs(va - vb) <= tol, vb, va)


def run(slow, fast, **kw):
    keys = sorted(set(slow) & set(fast))
    e = np.concatenate([eval_path(*fused(slow[k], fast[k], **kw), slow[k]) for k in keys])
    return round(float(e.mean()), 4), round(float((e <= 0.1).mean()), 4), len(keys)


if __name__ == "__main__":
    slow, fast = load("valid"), load("valid_madmom_L2")
    for tol in (0.25, 0.5, 1.0):
        for lb in (0.06, 0.08, 0.1):
            print("tol", tol, "lead_b", lb, run(slow, fast, lead_b=lb, tol=tol))
    print("slow only (same pieces)", run(slow, slow, lead_b=0.15, tol=0))
