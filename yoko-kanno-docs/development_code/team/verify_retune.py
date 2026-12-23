"""Assistant A's check of Assistant C's vtrack vs v3 tracker (both with report2), LAT .12, LABELFIX. Counts pieces with mean > 1 beat."""
import os, sys, zlib
from multiprocessing import Pool
from pathlib import Path
sys.path[:0] = [str(Path(__file__).parent), str(Path(__file__).parent.parent)]
sys.argv = sys.argv[:1]
os.environ["LABELFIX"] = "1"
import numpy as np
import ceiling as K, asst_c2_final as N, asst_c_predict as NP, asst_c_vtrack2 as V
from fastpred import eval_path, load
from dev import dev_sets


def job(a):
    split, key, c = a
    if K.FIX.get(key):
        c = dict(c, gt_t=c["gt_t"] + K.FIX[key])
    act = (np.load(K.ROOT / f"external_data/_runs/notes_L5/act/{key}.npz")["onset"].astype(np.float32)
           if split == "new" else N.load_onset_activations(split, key, c)[0])
    on, P, O = N.load_score_events(key)
    ks = V.track(act, on, P, O)
    r = [eval_path(*NP.report2(ks, on), c), eval_path(*NP.report2(ks, on, w_geom=0.65, geom_tau=2.5), c)]
    return key, r


if __name__ == "__main__":
    FA, FB, _, _ = dev_sets()
    nd = K.new_dev()
    with Pool(3) as p:
        for name, split, D in [("valid", "valid", load("valid")), ("dev A", "ext", FA), ("dev B", "ext", FB), ("new dev", "new", nd)]:
            r = p.map(job, [(split, k, c) for k, c in D.items()])
            a = [np.concatenate([x[1][i] for x in r]) for i in (0, 1)]
            lost = [sum(x[1][i].mean() > 1 for x in r) for i in (0, 1)]
            worse = sorted(((x[1][1].mean() - x[1][0].mean()), x[0]) for x in r)[-2:]
            print(f"{name:8s} n={len(D):3d}  old {a[0].mean():.4f}  retune {a[1].mean():.4f} ({a[1].mean()/a[0].mean()-1:+.1%})  "
                  f"pieces >1b: {lost[0]} -> {lost[1]}  worst regressions {[(round(d,3), k[-30:]) for d, k in worse]}", flush=True)
