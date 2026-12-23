"""DP/HMM arbitration on raw paths, then next-onset reporting.
Use the DP matcher; when DP and HMM disagree by more than J beats for longer
than T seconds, follow the HMM until they agree again. Causal."""
import sys
from multiprocessing import Pool
from pathlib import Path
sys.path[:0] = [str(Path(__file__).parent), str(Path(__file__).parent.parent)]
import numpy as np
from fastpred import eval_set, load
import vpred

X = [l.strip() for l in open(Path(__file__).parent / "ext_clean.txt") if l.startswith("asap")]


def merged(dp, hmm, J=2.0, T=1.0, tick=0.01):
    t0 = min(dp["t_ev"][0], hmm["t_ev"][0]); t1 = max(dp["t_ev"][-1], hmm["t_ev"][-1])
    ticks = np.arange(t0, t1 + tick, tick)
    at = lambda c: c["b_ev"][np.clip(np.searchsorted(c["t_ev"], ticks, side="right") - 1, 0, None)]
    a, h = at(dp), at(hmm)
    far = np.abs(a - h) > J
    # length of the current run of disagreement, in seconds
    run = np.zeros(len(ticks))
    for i in range(1, len(ticks)):
        run[i] = run[i - 1] + tick if far[i] else 0.0
    use_h = run > T
    b = np.where(use_h, h, a)
    keep = np.r_[True, b[1:] != b[:-1]]  # compress to change events
    return {"t_ev": ticks[keep], "b_ev": b[keep], "onsets": dp["onsets"]}


def job(p):
    J, T = p
    out = []
    for D, H in SETS:
        out.append(eval_set(lambda c: vpred.ceil(merged(c, H[c["key"]], J, T), 0.08, 0.03), D)["pooled"])
    return J, T, *out


def tag(d):
    for k, v in d.items():
        v["key"] = k
    return d


V, E = tag(load("valid")), tag({k: v for k, v in load("ext").items() if k not in X})
VH, EH = load("valid_pthmm"), load("ext_pthmm")
SETS = [(V, VH), (E, EH)]

if __name__ == "__main__":
    print("HMM alone + ceil: valid", eval_set(lambda c: vpred.ceil(c, 0.08, 0.03), VH)["pooled"],
          "ext", eval_set(lambda c: vpred.ceil(c, 0.08, 0.03), {k: v for k, v in EH.items() if k not in X})["pooled"])
    grid = [(J, T) for J in (1.0, 2.0, 4.0) for T in (0.5, 1.0, 2.0, 4.0)]
    with Pool(6) as pool:
        for row in sorted(pool.map(job, grid), key=lambda z: z[2] + z[3]):
            print("J %.1f T %.1f  valid %.4f  ext %.4f" % row)
