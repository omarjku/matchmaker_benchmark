"""Best achievable error with PERFECT notes that arrive `delay` seconds late,
using next-onset reporting (grid over lead and margin). Shows what better listening can buy."""
import sys
from multiprocessing import Pool
from pathlib import Path
sys.path[:0] = [str(Path(__file__).parent), str(Path(__file__).parent.parent)]
import numpy as np
from fastpred import eval_set, load
import vpred

X = [l.strip() for l in open(Path(__file__).parent / "ext_clean.txt") if l.startswith("asap")]
V = load("valid"); E = {k: v for k, v in load("ext").items() if k not in X}


def perfect(c, delay):
    o = np.argsort(c["gt_t"], kind="stable")
    return {"t_ev": c["gt_t"][o] + delay, "b_ev": np.maximum.accumulate(c["gt_b"][o]), "onsets": c["onsets"]}


def job(p):
    d, lead, m = p
    f = lambda c: vpred.ceil(perfect(c, d), lead, m)
    return d, lead, m, eval_set(f, V)["pooled"], eval_set(f, E)["pooled"]


if __name__ == "__main__":
    grid = [(d, l, m) for d in (0.01, 0.02, 0.046, 0.086, 0.146)
            for l in np.arange(0, 0.21, 0.02) for m in (0.0, 0.03, 0.06, 0.1)]
    with Pool(8) as pool:
        r = pool.map(job, grid)
    for d in sorted({x[0] for x in r}):
        b = min((x for x in r if x[0] == d), key=lambda x: x[3] + x[4])
        print("delay %.3f  best lead %.2f margin %.2f  valid %.4f  ext %.4f" % b)
