"""Compare v5 snapped report vs v6 flowing display position on valid + dev B: mean beat error and smoothness."""
import sys
from pathlib import Path
H = Path(__file__).resolve().parent
sys.path[:0] = [str(H / "submission"), str(H.parent / "team"), str(H.parent)]
sys.argv = sys.argv[:1]
import numpy as np
import asst_c_online as NO, asst_c2_final as N, asst_c_vtrack2 as V2, ceiling as K
from fastpred import eval_path, load
from dev import dev_sets


def run(act, on, P, O):
    ks = V2.track(act, on, P, O); rep = NO.Report2Online(on, w_geom=0.65, geom_tau=2.5)
    n = len(ks); t = np.r_[0.0, np.arange(n) / 50 + 0.12]; s = np.empty(n + 1); f = np.empty(n + 1); s[0] = f[0] = on[0]
    for i, k in enumerate(ks.tolist()):
        rep.push(k); s[i + 1] = rep.position(); f[i + 1] = rep.flow_position()
    return t, s, f


def jerk(b):  # share of 20 ms steps with no motion, and mean |second difference| of the beat (lower = smoother)
    d = np.diff(b); return np.mean(np.abs(d) < 1e-9), np.abs(np.diff(d)).mean()


_, FB, _, _ = dev_sets()
for name, split, D in [("valid", "valid", load("valid")), ("dev B", "ext", FB)]:
    es, ef, js, jf = [], [], [], []
    for k, c in D.items():
        if K.FIX.get(k): c = dict(c, gt_t=c["gt_t"] + K.FIX[k])
        act = N.load_onset_activations(split, k, c)[0]; on, P, O = N.load_score_events(k)
        t, s, f = run(act, on, P, O)
        es.append(eval_path(t, s, c)); ef.append(eval_path(t, f, c)); js.append(jerk(s)); jf.append(jerk(f))
    es, ef = np.concatenate(es), np.concatenate(ef)
    print(f"{name}: error snapped {es.mean():.4f} flow {ef.mean():.4f} | standing still snapped {np.mean([j[0] for j in js]):.2f} "
          f"flow {np.mean([j[0] for j in jf]):.2f} | jerk snapped {np.mean([j[1] for j in js]):.4f} flow {np.mean([j[1] for j in jf]):.4f}", flush=True)
