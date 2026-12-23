"""Honest check: tune on validation + half A of the unseen set, report on half B (and swap)."""
import random
import sys
from itertools import product
from multiprocessing import Pool
from pathlib import Path
sys.path[:0] = [str(Path(__file__).parent), str(Path(__file__).parent.parent)]
sys.argv = sys.argv[:1]
from evid import merged, E, EH, V, VH
from fastpred import eval_set
import vpred

keys = sorted(E); random.Random(1).shuffle(keys)
A, B = set(keys[::2]), set(keys[1::2])
GRID = list(product((1.0, 2.0, 4.0), (4.0, 8.0), (0.5, 1.0), (0.1, 0.2), (0.2, 0.3, 99), (0.06, 0.08, 0.1, 0.12)))


def pipe(H):
    return lambda p: (lambda c: vpred.ceil_cap(merged(c, H[c["key"]], c["key"], *p[:4]), p[5], 0.03, p[4]))


def job(p):
    fv, fe = pipe(VH)(p), pipe(EH)(p)
    return p, eval_set(fv, V)["pooled"], eval_set(fe, {k: E[k] for k in A})["pooled"], eval_set(fe, {k: E[k] for k in B})["pooled"]


if __name__ == "__main__":
    with Pool(8) as pool:
        r = pool.map(job, GRID)
    base = [x for x in r if x[0] == (2.0, 8.0, 0.5, 0.1, 99, 0.08)][0]
    for tune, test, name in ((2, 3, "tune A -> test B"), (3, 2, "tune B -> test A")):
        best = min(r, key=lambda x: x[1] + x[tune])
        print(name, "params", best[0], "valid %.4f  tune %.4f  TEST %.4f" % (best[1], best[tune], best[test]))
    nopred = eval_set(lambda c: vpred.ceil(c, 0.08, 0.03), {k: E[k] for k in A}), eval_set(lambda c: vpred.ceil(c, 0.08, 0.03), {k: E[k] for k in B})
    print("before (ceil only): A %.4f  B %.4f" % (nopred[0]["pooled"], nopred[1]["pooled"]))
