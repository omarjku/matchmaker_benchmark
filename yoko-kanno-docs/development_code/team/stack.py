import sys
from multiprocessing import Pool
from pathlib import Path
sys.path[:0] = [str(Path(__file__).parent), str(Path(__file__).parent.parent)]
sys.argv = sys.argv[:1]
from fastpred import eval_set
import evid, asst_b_pred
from dev_eval import SETS

def f(Hd):
    def g(c):
        m = evid.merged(c, Hd[c["key"]], c["key"], 1.0, 8.0, 0.5, 0.2)
        m.update(gt_t=c["gt_t"], gt_b=c["gt_b"], onsets=c["onsets"])
        return asst_b_pred.predict(m)
    return g

def job(s):
    n, D, Hd = s
    return n, eval_set(f(Hd), D)["pooled"]

if __name__ == "__main__":
    with Pool(3) as p:
        print("arbiter + asst_b alpha-beta:", p.map(job, SETS))
