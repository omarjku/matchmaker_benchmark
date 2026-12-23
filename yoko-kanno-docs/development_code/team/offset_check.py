"""For dev pieces with a large tracking gap: does ONE constant time shift of the labels remove the error?
If yes, the 'error' is a label clock offset (audio vs annotation), not a tracking failure. Diagnostic only."""
import sys
from multiprocessing import Pool
from pathlib import Path
sys.path[:0] = [str(Path(__file__).parent), str(Path(__file__).parent.parent)]
sys.argv = sys.argv[:1]
import numpy as np
import asst_b2_tracker as C
import asst_c2_final as N
import ceiling as K
from fastpred import eval_path
from dev import dev_sets

SHIFTS = np.arange(-2.0, 2.001, 0.02)


def job(a):
    key, c = a
    act, _ = N.load_onset_activations("ext", key, c)
    on, P, O = N.load_score_events(key)
    t, b = C.report(C.track(act, on, P, O), on, 0.10, 0.30)
    cur = eval_path(t, b, c).mean()
    per = min(eval_path(*C.report(K.perfect_ks(c, on, len(act)), on, l, m), c).mean() for l, m in K.GRID)
    if cur - per < 0.1:
        return None
    errs = [eval_path(t, b, {"gt_t": c["gt_t"] + s, "gt_b": c["gt_b"]}).mean() for s in SHIFTS]
    i = int(np.argmin(errs))
    return key, len(c["gt_t"]), cur, per, SHIFTS[i], errs[i]


if __name__ == "__main__":
    FA, FB, _, _ = dev_sets()
    with Pool(3) as p:
        r = [x for x in p.map(job, {**FA, **FB}.items()) if x]
    fixed = [x for x in r if x[5] < 0.1 and abs(x[4]) >= 0.1]
    for k, n, cur, per, s, e in sorted(r, key=lambda x: -x[2]):
        print(f"{k:55s} cur {cur:.3f} perfect {per:.3f}  best shift {s:+.2f}s -> {e:.3f}")
    tot = sum(x[1] * (x[2] - x[3]) for x in r)
    print(f"{len(fixed)} of {len(r)} gap pieces fixed by a constant label shift; they hold "
          f"{sum(x[1]*(x[2]-x[3]) for x in fixed)/tot:.0%} of the gap")
