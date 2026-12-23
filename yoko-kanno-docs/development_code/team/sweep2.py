import sys
from multiprocessing import Pool
from pathlib import Path
sys.path[:0] = [str(Path(__file__).parent), str(Path(__file__).parent.parent)]
from fastpred import eval_set, load
import vpred
X = [l.strip() for l in open(Path(__file__).parent / "ext_clean.txt") if l.startswith("asap")]
V = load("valid"); E = {k: v for k, v in load("ext").items() if k not in X}

def job(p):
    kind, a, lead, m = p
    f = (lambda c: vpred.ceil_reg(c, lead, m, a)) if kind == "reg" else (lambda c: vpred.ceil_win(c, lead, m, a))
    return kind, a, lead, m, eval_set(f, V)["pooled"], eval_set(f, E)["pooled"]

if __name__ == "__main__":
    grid = [("win", w, l, m) for w in (1.5, 2.0, 3.0, 4.0, 6.0) for l in (0.06, 0.08, 0.1) for m in (0.0, 0.03, 0.06)]
    grid += [("reg", n, l, m) for n in (4, 6, 8, 12, 16, 24) for l in (0.06, 0.08, 0.1) for m in (0.0, 0.03, 0.06)]
    with Pool(8) as pool:
        r = pool.map(job, grid)
    for row in sorted(r, key=lambda z: z[4] + z[5])[:10]:
        print("%s %s lead %.2f margin %.2f  valid %.4f  ext %.4f" % row)
