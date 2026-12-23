import os
import sys
from multiprocessing import Pool
from pathlib import Path
sys.path[:0] = [str(Path(__file__).parent), str(Path(__file__).parent.parent)]
from fastpred import eval_set, load
import sif
import vpred

SPLIT = os.environ.get("SPLIT", "valid")
X = [l.strip() for l in open(Path(__file__).parent / "ext_clean.txt") if l.startswith("asap")]
have = {f[:-4] for f in os.listdir(sif.ACT[(SPLIT, 5)])}
D = {k: dict(v, key=k) for k, v in load(SPLIT).items() if k in have and k not in X}


def job(p):
    th, q, lead, J = p
    r = eval_set(sif.predictor(SPLIT, 5, theta=th, q=q, lead=lead, J=J), D)
    return th, q, lead, J, r["pooled"], r["acc"]


if __name__ == "__main__":
    print(SPLIT, len(D), "pieces; current ceil", eval_set(lambda c: vpred.ceil(c, 0.08, 0.03), D)["pooled"])
    grid = [(th, q, l, J) for th in (0.25, 0.4, 0.55) for q in (0.3, 0.5, 0.7) for l in (0.0, 0.06) for J in (1.0, 2.0)]
    with Pool(4) as pool:
        for row in sorted(pool.map(job, grid), key=lambda z: z[4])[:8]:
            print("theta %.2f q %.1f lead %.2f J %.0f  pooled %.4f acc %.3f" % row)
