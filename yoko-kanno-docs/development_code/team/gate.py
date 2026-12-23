"""Jump gate on the raw DP path, then next-onset reporting.
A matcher step that lands more than J beats away from where the tempo says we
should be is held back until K further events confirm the new region. Causal."""
import sys
from multiprocessing import Pool
from pathlib import Path
sys.path[:0] = [str(Path(__file__).parent), str(Path(__file__).parent.parent)]
import numpy as np
from fastpred import eval_set, load
import vpred

X = [l.strip() for l in open(Path(__file__).parent / "ext_clean.txt") if l.startswith("asap")]


def gated(c, J=2.0, K=3, tol=1.0):
    t_ev, b_ev = c["t_ev"], c["b_ev"]
    out_t, out_b = [t_ev[0]], [b_ev[0]]
    acc_t, acc_b, tempo = t_ev[0], b_ev[0], 0.0
    hist = [(t_ev[0], b_ev[0])]
    pend = []
    for t, b in zip(t_ev[1:], b_ev[1:]):
        if b == out_b[-1] and not pend:
            continue
        exp = acc_b + tempo * (t - acc_t)
        if abs(b - exp) <= J and not pend:
            ok = True
        else:
            pend.append((t, b))
            # confirmed if the pending run is self-consistent (monotone, small steps)
            steps = np.diff([p[1] for p in pend])
            ok = len(pend) >= K and np.all(steps >= -tol) and np.all(steps <= J)
            if not ok and abs(b - exp) <= J:  # back on track: drop the excursion
                pend, ok = [], True
        if ok:
            pend = []
            if b != out_b[-1]:
                out_t.append(t); out_b.append(b)
            hist.append((t, b)); hist = [h for h in hist if h[0] >= t - 3.0]
            dt = t - hist[0][0]
            if dt > 0.5:
                tempo = min(max((b - hist[0][1]) / dt, 0.0), 8.0)
            acc_t, acc_b = t, b
    return {"t_ev": np.array(out_t), "b_ev": np.array(out_b), "onsets": c["onsets"]}


V = load("valid"); E = {k: v for k, v in load("ext").items() if k not in X}


def job(p):
    J, K = p
    f = lambda c: vpred.ceil(gated(c, J, K), 0.08, 0.03)
    return J, K, eval_set(f, V)["pooled"], eval_set(f, E)["pooled"]


if __name__ == "__main__":
    grid = [(J, K) for J in (1.0, 2.0, 4.0, 8.0) for K in (2, 3, 5, 8)]
    with Pool(8) as pool:
        for row in sorted(pool.map(job, grid), key=lambda z: z[2] + z[3]):
            print("J %.1f K %d  valid %.4f  ext %.4f" % row)
