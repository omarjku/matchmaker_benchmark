"""Live port check: report2 on a trailing window of W frames, evaluated every frame, vs full-history report2.
Live position at frame f == batch output at tick 2f == out[1 + 2*(len-1)] = out[-2] of report2(ks_window)."""
import os, sys, time
from multiprocessing import Pool
from pathlib import Path
sys.path[:0] = [str(Path(__file__).parent), str(Path(__file__).parent.parent)]
sys.argv = sys.argv[:1]
os.environ["LABELFIX"] = "1"
import numpy as np
import ceiling as K, asst_b2_tracker as C, asst_c2_final as N, asst_c_predict as NP
from fastpred import eval_path
from dev import dev_sets

W = int(os.environ.get("W", 3000))


def job(a):
    key, c = a
    if K.FIX.get(key):
        c = dict(c, gt_t=c["gt_t"] + K.FIX[key])
    act, _ = N.load_onset_activations("ext", key, c)
    on, P, O = N.load_score_events(key)
    ks = C.track(act, on, P, O)
    t2, b2 = NP.report2(ks, on)
    t0 = time.time()
    live = np.array([NP.report2(ks[max(0, f + 1 - W):f + 1], on)[1][-2] for f in range(len(ks))])
    dt = (time.time() - t0) / len(ks)
    tl = np.arange(len(ks)) / 50 + NP.LAT
    full = eval_path(t2, b2, c).mean()
    win = eval_path(np.r_[0, tl], np.r_[on[0], live], c).mean()
    return key, full, win, dt


if __name__ == "__main__":
    _, FB, _, _ = dev_sets()
    keys = sorted(FB)[::20]
    with Pool(3) as p:
        for k, f, w, dt in p.map(job, [(k, FB[k]) for k in keys]):
            print(f"{k[:50]:50s} full {f:.4f} window {w:.4f}  {dt*1000:.1f} ms/frame", flush=True)
