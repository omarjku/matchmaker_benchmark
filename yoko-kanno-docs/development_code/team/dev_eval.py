"""Compare methods on valid, dev fold A, dev fold B (official pooled metric)."""
import sys
from itertools import product
from multiprocessing import Pool
from pathlib import Path
sys.path[:0] = [str(Path(__file__).parent), str(Path(__file__).parent.parent)]
sys.argv = sys.argv[:1]
from fastpred import eval_set, load
import vpred, evid, asst_b_pred, asst_c_pred
from dev import dev_sets, tag

FA, FB, H, _ = dev_sets()
V, VH = tag(load("valid")), load("valid_pthmm")
SETS = [("valid", V, VH), ("A", FA, H), ("B", FB, H)]


def full(Hd, J=2.0, W=8.0, d=0.5, m=0.1, lead=0.09, H_=0.25):
    return lambda c: vpred.ceil_cap(evid.merged(c, Hd[c["key"]], c["key"], J, W, d, m), lead, 0.03, H_)


METHODS = {
    "linear (start)": lambda Hd: vpred.linear,
    "next-onset": lambda Hd: (lambda c: vpred.ceil(c, 0.08, 0.03)),
    "asst_b alpha-beta": lambda Hd: asst_b_pred.predict,
    "asst_c onset-cap": lambda Hd: asst_c_pred.asst_c_pred,
    "arbiter + cap (frozen)": lambda Hd: full(Hd),
}


def job(name):
    return name, [eval_set(METHODS[name](Hd), D)["pooled"] for _, D, Hd in SETS]


def cv(p):
    return p, [eval_set(full(Hd, *p), D)["pooled"] for _, D, Hd in SETS]


if __name__ == "__main__":
    with Pool(3) as pool:
        for name, r in pool.map(job, list(METHODS)):
            print("%-24s valid %.4f  A %.4f  B %.4f" % (name, *r))
        grid = list(product((1.0, 2.0, 4.0), (4.0, 8.0), (0.5, 1.0), (0.1, 0.2), (0.06, 0.09, 0.12), (0.15, 0.25, 0.4)))
        r = pool.map(cv, grid)
    for tune, test, nm in ((1, 2, "tune valid+A -> test B"), (2, 1, "tune valid+B -> test A")):
        p, s = min(r, key=lambda x: x[1][0] + x[1][tune])
        print(nm, p, "valid %.4f tune %.4f TEST %.4f" % (s[0], s[tune], s[test]))
