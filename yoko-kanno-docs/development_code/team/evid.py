"""Evidence arbiter: DP matcher by default; when DP and HMM disagree by more than
J beats, follow the one whose recent path explains more of the heard pitches
(score has that pitch within +-delta beats of the follower's position when the
note was heard). Causal: uses heard notes and both paths up to time t only."""
import sys
from multiprocessing import Pool
from pathlib import Path

sys.path[:0] = [str(Path(__file__).parent), str(Path(__file__).parent.parent)]
import numpy as np
from fastpred import eval_set, load
import vpred

CACHE = Path(__file__).resolve().parents[1] / "cache"
X = [l.strip() for l in open(Path(__file__).parent / "ext_clean.txt") if l.startswith("asap")]


def explains(path_t, path_b, heard, s_on, s_pitch, delta):
    """1/0 per heard note: does the score have its pitch near the path position at that time?"""
    pos = path_b[np.clip(np.searchsorted(path_t, heard[:, 0], side="right") - 1, 0, None)]
    lo = np.searchsorted(s_on, pos - delta, side="left")
    hi = np.searchsorted(s_on, pos + delta, side="right")
    return np.array([np.any(s_pitch[a:b] == p) for a, b, p in zip(lo, hi, heard[:, 1])], float)


def merged(dp, hmm, key, J=2.0, W=4.0, delta=1.0, m=0.1, tick=0.01):
    s = np.load(CACHE / "score" / f"{key}.npz")
    o = np.argsort(s["onset"], kind="stable")
    s_on, s_pitch = s["onset"][o], s["pitch"][o]
    heard = np.asarray(dp["heard"])
    ok_d = explains(dp["t_ev"], dp["b_ev"], heard, s_on, s_pitch, delta)
    ok_h = explains(hmm["t_ev"], hmm["b_ev"], heard, s_on, s_pitch, delta)
    cd, ch = np.r_[0, np.cumsum(ok_d)], np.r_[0, np.cumsum(ok_h)]
    t0, t1 = dp["t_ev"][0], max(dp["t_ev"][-1], hmm["t_ev"][-1])
    ticks = np.arange(t0, t1 + tick, tick)
    at = lambda c: c["b_ev"][np.clip(np.searchsorted(c["t_ev"], ticks, side="right") - 1, 0, None)]
    a, h = at(dp), at(hmm)
    hi = np.searchsorted(heard[:, 0], ticks, side="right")
    lo = np.searchsorted(heard[:, 0], ticks - W, side="left")
    n = np.maximum(hi - lo, 1)
    use_h = (np.abs(a - h) > J) & ((ch[hi] - ch[lo]) / n > (cd[hi] - cd[lo]) / n + m)
    b = np.where(use_h, h, a)
    keep = np.r_[True, b[1:] != b[:-1]]
    return {"t_ev": ticks[keep], "b_ev": b[keep], "onsets": dp["onsets"]}


def tag(d):
    return {k: dict(v, key=k) for k, v in d.items()}


V, E = tag(load("valid")), tag({k: v for k, v in load("ext").items() if k not in X})
VH, EH = load("valid_pthmm"), load("ext_pthmm")


def job(p):
    J, W, delta, m = p
    f = lambda H: (lambda c: vpred.ceil(merged(c, H[c["key"]], c["key"], J, W, delta, m), 0.08, 0.03))
    return J, W, delta, m, eval_set(f(VH), V)["pooled"], eval_set(f(EH), E)["pooled"]


if __name__ == "__main__":
    grid = [(J, W, d, m) for J in (1.0, 2.0, 4.0) for W in (2.0, 4.0, 8.0) for d in (0.5, 1.0) for m in (0.0, 0.1, 0.2)]
    with Pool(8) as pool:
        for row in sorted(pool.map(job, grid), key=lambda z: z[4] + z[5])[:10]:
            print("J %.0f W %.0f delta %.1f m %.1f  valid %.4f  ext %.4f" % row)
