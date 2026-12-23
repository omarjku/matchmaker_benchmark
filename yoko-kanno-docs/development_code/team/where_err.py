"""Where in time does error sit? Share in first 10 s vs rest, per set (current method, fixed labels)."""
import os, sys
from multiprocessing import Pool
from pathlib import Path
sys.path[:0] = [str(Path(__file__).parent), str(Path(__file__).parent.parent)]
sys.argv = sys.argv[:1]
os.environ["LABELFIX"] = "1"
import numpy as np
import ceiling as K
from fastpred import load
from dev import dev_sets


def job(a):
    split, key, c = a
    cur, per = K.job((split, key, c))
    t = np.sort(c["gt_t"]) - np.min(c["gt_t"])
    return cur, t


if __name__ == "__main__":
    FA, FB, _, _ = dev_sets()
    with Pool(3) as p:
        for name, split, D in [("dev A", "ext", FA), ("dev B", "ext", FB), ("new dev", "new", K.new_dev())]:
            r = p.map(job, [(split, k, c) for k, c in D.items()])
            e = np.concatenate([x[0] for x in r]); t = np.concatenate([x[1] for x in r])
            for lo, hi in [(0, 5), (5, 10), (10, 1e9)]:
                m = (t >= lo) & (t < hi)
                print(f"{name:8s} {lo:>3}-{hi if hi < 1e9 else 'end'}s  notes {m.mean():5.1%}  mean {e[m].mean():.3f}  error share {e[m].sum()/e.sum():5.1%}", flush=True)
