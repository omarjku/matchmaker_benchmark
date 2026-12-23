import sys
from multiprocessing import Pool
from pathlib import Path
sys.path[:0] = [str(Path(__file__).parent), str(Path(__file__).parent.parent)]
sys.argv = sys.argv[:1]
from evid import merged, E, EH, V, VH
from fastpred import eval_set
import vpred

MV = {k: merged(c, VH[k], k, 2.0, 8.0, 0.5, 0.1) for k, c in V.items()}
for k in MV: MV[k].update(gt_t=V[k]["gt_t"], gt_b=V[k]["gt_b"])
ME = {k: merged(c, EH[k], k, 2.0, 8.0, 0.5, 0.1) for k, c in E.items()}
for k in ME: ME[k].update(gt_t=E[k]["gt_t"], gt_b=E[k]["gt_b"])


def job(p):
    H, N, lead = p
    f = lambda c: vpred.ceil_cap(c, lead, 0.03, H, N)
    return H, N, lead, eval_set(f, MV)["pooled"], eval_set(f, ME)["pooled"]


if __name__ == "__main__":
    grid = [(H, 99, l) for H in (0.1, 0.15, 0.2, 0.25, 0.3) for l in (0.06, 0.08, 0.1, 0.12, 0.14, 0.16)]
    with Pool(8) as pool:
        for row in sorted(pool.map(job, grid), key=lambda z: z[3] + z[4])[:8]:
            print("H %.1f N %d lead %.2f  valid %.4f  ext %.4f" % row)
