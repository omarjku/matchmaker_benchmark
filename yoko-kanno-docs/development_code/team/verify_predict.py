"""Assistant A's independent check of Assistant C's report2 on HELD-OUT data (dev B + new odd), real tracker, LAT 0.12, LABELFIX.
Plus a causality check: report2 on a truncated tracker output must equal the prefix of the full output."""
import json, os, sys, zlib
from multiprocessing import Pool
from pathlib import Path
sys.path[:0] = [str(Path(__file__).parent), str(Path(__file__).parent.parent)]
sys.argv = sys.argv[:1]
os.environ["LABELFIX"] = "1"
import numpy as np
import ceiling as K, asst_b2_tracker as C, asst_c2_final as N, asst_c_predict as NP
from fastpred import eval_path
from dev import dev_sets


def job(a):
    split, key, c = a
    if K.FIX.get(key):
        c = dict(c, gt_t=c["gt_t"] + K.FIX[key])
    act = (np.load(K.ROOT / f"external_data/_runs/notes_L5/act/{key}.npz")["onset"].astype(np.float32)
           if split == "new" else N.load_onset_activations(split, key, c)[0])
    on, P, O = N.load_score_events(key)
    ks = C.track(act, on, P, O)
    a0 = eval_path(*C.report(ks, on, 0.10, 0.30), c)
    t2, b2 = NP.report2(ks, on)
    a1 = eval_path(t2, b2, c)
    cut = len(ks) // 2
    tc, bc = NP.report2(ks[:cut], on)
    causal = np.allclose(bc, b2[:len(bc)])
    return a0, a1, causal


if __name__ == "__main__":
    _, FB, _, _ = dev_sets()
    nd = K.new_dev()
    odd = {k: c for k, c in nd.items() if zlib.crc32(k.rsplit("__", 1)[0].encode()) % 2 == 1}
    with Pool(3) as p:
        for name, split, D in [("dev B", "ext", FB), ("new odd", "new", odd)]:
            r = p.map(job, [(split, k, c) for k, c in D.items()])
            a0 = np.concatenate([x[0] for x in r]); a1 = np.concatenate([x[1] for x in r])
            print(f"{name:8s} n={len(D)}  current {a0.mean():.4f}  asst_c report2 {a1.mean():.4f}  "
                  f"({(a1.mean()/a0.mean()-1):+.1%})  acc@0.1 {(a0<=.1).mean():.3f}->{(a1<=.1).mean():.3f}  causal {all(x[2] for x in r)}", flush=True)
