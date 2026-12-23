"""Score-informed follower (SIF): listen for the NEXT score notes in the raw
transcriber activations, anchored by the robust DP matcher.

Per 20 ms frame f (known at time f/50 + lat):
  evidence(k) = mean over the pitches of score onset k of the onset activation
  (max over frames f-1..f). If evidence of onset k+1 (or k+2, k+3: missed notes)
  >= theta, confirm it. If the DP matcher disagrees by more than J beats for T
  seconds, resync to the DP position. Output: event stream -> next-onset reporting.
Causal: frame f is used only at time f/50 + lat.
"""
import sys
from pathlib import Path

sys.path[:0] = [str(Path(__file__).parent), str(Path(__file__).parent.parent)]
import numpy as np
import vpred

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / "experiments" / "cache"
ACT = {("valid", 5): ROOT / "experiments/amt/madmom_L5/act", ("valid", 2): ROOT / "experiments/amt/madmom_L2/act",
       ("ext", 5): ROOT / "external_data/_runs/notes_L5/act", ("ext", 2): ROOT / "external_data/_runs/notes_L2/act"}
FPS = 50


def score_sets(key):
    s = np.load(CACHE / "score" / f"{key}.npz")
    on, idx = np.unique(s["onset"], return_inverse=True)
    pitches = [s["pitch"][idx == i] - 21 for i in range(len(on))]
    return on, [p[(p >= 0) & (p < 88)] for p in pitches]


def sif_events(act, lat, on, P, dp, theta=0.35, look=3, J=2.0, T=1.0, q=0.5):
    n = len(act)
    # fresh note events: rising edge of the onset activation over theta (each counted once)
    hit = (act >= theta) & ~np.r_[np.zeros((1, act.shape[1]), bool), act[:-1] >= theta]
    now = np.arange(n) / FPS + lat
    dp_b = dp["b_ev"][np.clip(np.searchsorted(dp["t_ev"], now, side="right") - 1, 0, None)]
    k = int(np.searchsorted(on, dp_b[0], side="right") - 1) if dp_b[0] > on[0] else -1
    out_t, out_b, far_since = [], [], None
    fresh = np.zeros(act.shape[1], bool)  # pitches heard since the last confirmed onset
    for f in range(n):
        fresh |= hit[f]
        # confirm the next onset whose pitches are mostly fresh; skipping ahead needs all of them
        for j in range(k + 1, min(k + 1 + look, len(on))):
            need = q if j == k + 1 else 1.0
            if len(P[j]) and fresh[P[j]].mean() >= need:
                k = j
                out_t.append(now[f]); out_b.append(on[k])
                fresh[:] = False
                break
        # robust anchor: resync to DP after a sustained disagreement
        cur = on[k] if k >= 0 else on[0]
        if abs(dp_b[f] - cur) > J:
            far_since = now[f] if far_since is None else far_since
            if now[f] - far_since >= T:
                k = int(np.searchsorted(on, dp_b[f], side="right") - 1)
                out_t.append(now[f]); out_b.append(on[max(k, 0)]); far_since = None
        else:
            far_since = None
    if not out_t:
        return dp
    t, b = np.array(out_t), np.array(out_b)
    keep = np.r_[True, b[1:] != b[:-1]]
    return {"t_ev": np.r_[dp["t_ev"][0], t[keep]], "b_ev": np.r_[dp["b_ev"][0], b[keep]], "onsets": on}


def predictor(split, L, theta=0.35, lead=None, margin=0.03, J=2.0, T=1.0, q=0.5):
    lat = 0.046 + 0.02 * L
    lead = lat - 0.06 if lead is None else lead

    def f(c):
        on, P = score_sets(c["key"])
        act = np.load(ACT[(split, L)] / f"{c['key']}.npz")["onset"].astype(np.float32)
        e = sif_events(act, lat, on, P, c, theta=theta, J=J, T=T, q=q)
        return vpred.ceil(e, lead, margin)
    return f
