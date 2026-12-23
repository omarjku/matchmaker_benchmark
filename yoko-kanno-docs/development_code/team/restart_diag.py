"""How much new-dev error sits in recordings where the player jumps BACK in the score (restarts/repeats not in score)?"""
import sys
from multiprocessing import Pool
from pathlib import Path
sys.path[:0] = [str(Path(__file__).parent), str(Path(__file__).parent.parent)]
sys.argv = sys.argv[:1]
import numpy as np
import ceiling as K


def job(a):
    key, c = a
    cur, _ = K.job(("new", key, c))
    o = np.lexsort((c["gt_b"], c["gt_t"]))
    b = c["gt_b"][o]
    run = np.maximum.accumulate(b)
    back = int(((run - b) > 2.0).sum())  # notes played > 2 beats behind the furthest point reached
    return key, len(cur), cur.sum(), back


if __name__ == "__main__":
    with Pool(3) as p:
        r = p.map(job, K.new_dev().items())
    tot = sum(x[2] for x in r); n = sum(x[1] for x in r)
    rb = [x for x in r if x[3] > 5]
    print(f"new dev {len(r)} recs, mean {tot/n:.4f}; {len(rb)} recs with back-jumps hold {sum(x[2] for x in rb)/tot:.0%} of error")
    for k, m, s, bk in sorted(r, key=lambda x: -x[2])[:12]:
        print(f"  {k:50s} mean {s/m:.3f} share {s/tot:.1%} backnotes {bk}")
