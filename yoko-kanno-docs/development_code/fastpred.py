"""Fast harness: test a position-prediction function on cached follower paths.

  python fastpred.py            # self-check: current method must give pooled 0.1172

A predictor is f(c) -> (t, b): c is one cached piece (see cache_paths.py).
It must be CAUSAL: the value reported at time t may use only t_ev/b_ev/heard
entries with time <= t (and the score onsets). eval_set() returns the official
benchmark unit: mean |b - gt_b| in score beats, pooled over all notes, where b
is the last reported value at or before each gt time.
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
CACHE = Path(__file__).parent / "cache"


def load(split="valid"):
    return {f.stem: dict(np.load(f)) for f in sorted((CACHE / split).glob("*.npz"))}


def eval_path(t, b, c):
    i = np.searchsorted(t, c["gt_t"], side="right") - 1
    return np.abs(np.where(i >= 0, b[np.clip(i, 0, None)], b[0]) - c["gt_b"])


def eval_set(fn, data):
    errs = {k: eval_path(*fn(c), c) for k, c in data.items()}
    e = np.concatenate(list(errs.values()))
    return {"pooled": round(float(e.mean()), 4), "acc": round(float((e <= 0.1).mean()), 4),
            "worst": sorted(((round(float(v.mean()), 3), k) for k, v in errs.items()), reverse=True)[:3]}


TICK, WINDOW = 0.01, 3.0


def predict(t_ev, b_ev, onsets, lead, cap=False):
    ticks = np.arange(t_ev[0], t_ev[-1] + 1.0, TICK)
    out = np.empty_like(ticks)
    j, k0, t_change, last = 0, 0, t_ev[0], b_ev[0]
    for n, t in enumerate(ticks):
        while j + 1 < len(t_ev) and t_ev[j + 1] <= t:
            j += 1
            if b_ev[j] != last:
                last, t_change = b_ev[j], t_ev[j]
        while t_ev[k0] < t - WINDOW and k0 < j:
            k0 += 1
        dt = t - t_ev[k0]
        tempo = min(max((b_ev[j] - b_ev[k0]) / dt, 0.0), 8.0) if dt > 0.5 else 0.0
        p = b_ev[j] + tempo * (lead + t - t_change)
        if cap:
            i = np.searchsorted(onsets, b_ev[j], side="right")
            p = min(p, onsets[i]) if i < len(onsets) else b_ev[j]
        out[n] = p
    return ticks, out


def current(c, lead=0.15):
    """The method in the dashboard (copy of predict_sweep.predict, no cap)."""
    return predict(c["t_ev"], c["b_ev"], c["onsets"], lead)


if __name__ == "__main__":
    r = eval_set(current, load())
    print(r)
    assert abs(r["pooled"] - 0.1172) < 0.0015, "cache or harness does not reproduce the official number"
