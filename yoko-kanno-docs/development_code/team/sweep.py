import sys
from multiprocessing import Pool
from pathlib import Path
sys.path[:0] = [str(Path(__file__).parent), str(Path(__file__).parent.parent)]
import numpy as np
from fastpred import eval_set, load
import vpred

X = [l.strip() for l in open(Path(__file__).parent / "ext_clean.txt") if l.startswith("asap")]
V = load("valid")
E = {k: v for k, v in load("ext").items() if k not in X}


def job(p):
    lead, m = p
    f = lambda c: vpred.ceil(c, lead, m)
    return lead, m, eval_set(f, V)["pooled"], eval_set(f, E)["pooled"]


if __name__ == "__main__":
    a, b = eval_set(vpred.linear, V)["pooled"], eval_set(lambda c: vpred.ceil(c, 0.1, 0.1), V)["pooled"]
    print("check linear 0.1172 ->", a, " ceil(0.1,0.1) 0.0759 ->", b)
    grid = [(l, m) for l in np.arange(0.04, 0.161, 0.02) for m in (0.0, 0.03, 0.06, 0.1, 0.15, 0.2)]
    with Pool(8) as pool:
        r = pool.map(job, grid)
    for row in sorted(r, key=lambda z: z[2] + z[3])[:10]:
        print("lead %.2f margin %.2f  valid %.4f  ext %.4f" % row)
