"""Where is the tracking gap? Per-piece (current - perfect tracker) on dev A+B, reporter fixed at lead .06 cap .3."""
import sys
from multiprocessing import Pool
from pathlib import Path
sys.path[:0] = [str(Path(__file__).parent), str(Path(__file__).parent.parent)]
sys.argv = sys.argv[:1]
import numpy as np
import ceiling as K
from dev import dev_sets


def job(a):
    key, c = a
    cur, per = K.job(("ext", key, c))
    return key, len(cur), cur.sum(), min(p.sum() for p in per)


if __name__ == "__main__":
    FA, FB, _, _ = dev_sets()
    D = {**FA, **FB}
    with Pool(3) as p:
        r = p.map(job, D.items())
    n = sum(x[1] for x in r); gap = sum(x[2] - x[3] for x in r)
    r.sort(key=lambda x: -(x[2] - x[3]))
    acc = 0
    for i, (k, m, c, q) in enumerate(r[:15]):
        acc += c - q
        print(f"{k:55s} cur {c/m:.3f} perfect {q/m:.3f}  cum share {acc/gap:.0%}")
    print("pieces with gap > 0.1 beat:", sum((c - q) / m > 0.1 for k, m, c, q in r), "of", len(r))
