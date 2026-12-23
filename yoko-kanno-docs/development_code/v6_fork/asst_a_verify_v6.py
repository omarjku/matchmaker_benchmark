"""Assistant A's independent check of Assistant C's recovery tracker (v6_fork/asst_c_recover.py) vs v5 (submission si_online.py).

Live form: tracker at 50 Hz -> Report2Online(w_geom=0.65, geom_tau=2.5), 0.12 s clock, LABELFIX=1.
Splits: dev B (dev.py fold B, 122) and new-dev odd half (asst_b3_eval.folds(held_out=True)["odd"], 32).
Also: causality (prefix truncation) and frame-by-frame vs batch parity on the pieces where recovery changes the path.
"""
import os, sys
from pathlib import Path
H = Path(__file__).resolve().parent
sys.path[:0] = [str(H), str(H / "submission"), str(H.parent / "team"), str(H.parent)]
sys.argv = sys.argv[:1]
os.environ["LABELFIX"] = "1"
import numpy as np
import importlib.util as IU
import ceiling as K, asst_c2_final as N, asst_c_recover as R, asst_b3_eval as C3
_s = IU.spec_from_file_location("v5_si_online", H / "submission/si_online.py"); V5 = IU.module_from_spec(_s); _s.loader.exec_module(V5)
from asst_c_online import Report2Online
from fastpred import eval_path
from dev import dev_sets


def act_for(split, key, c):
    if split == "new":
        return np.load(K.ROOT / f"external_data/_runs/notes_L5/act/{key}.npz")["onset"].astype(np.float32)
    return N.load_onset_activations(split, key, c)[0]


def live(ks, on):
    rep = Report2Online(on, w_geom=0.65, geom_tau=2.5)
    b = np.empty(len(ks) + 1); b[0] = on[0]
    for i, k in enumerate(ks.tolist()):
        rep.push(k); b[i + 1] = rep.position()
    return np.r_[0.0, np.arange(len(ks)) / 50 + 0.12], b


def online(act, on, P, O):  # exactly how solution.py drives the tracker: one frame per call
    st = R.new_state(len(on), init_tempo=R.PARAMS["init_tempo"]); out = np.full(len(act), -1, np.int32); k = -1
    for f in range(len(act)):
        if k < 0: st[-1][1] = 1
        kk = R.si_hmm_step(act[f:f + 1], f, *st, on, P, O, **R.PARAMS)[0]
        if k < 0:
            best = int(st[-1][0]); kk = best - 1 if best > 0 else -1
        out[f] = kk
        if kk >= 0: k = kk
    return out


_, FB, _, _ = dev_sets()
nd = K.new_dev(); odd = C3.folds(held_out=True)["odd"]
changed = []
for name, split, D in [("dev B", "ext", FB), ("new odd", "new", {k: nd[k] for k in odd})]:
    e5, e6, m5, m6 = [], [], [], []
    for key, c in D.items():
        if K.FIX.get(key): c = dict(c, gt_t=c["gt_t"] + K.FIX[key])
        act = act_for(split, key, c); on, P, O = N.load_score_events(key)
        k5, k6 = V5.track(act, on, P, O), R.track(act, on, P, O)
        a, b = eval_path(*live(k5, on), c), eval_path(*live(k6, on), c)
        e5.append(a); e6.append(b); m5.append(a.mean()); m6.append(b.mean())
        if not np.array_equal(k5, k6):
            changed.append((split, key, c)); print(f"  path differs: {key[-45:]} {a.mean():.4f} -> {b.mean():.4f}", flush=True)
    e5, e6 = np.concatenate(e5), np.concatenate(e6)
    print(f"{name}: n={len(D)} v5 {e5.mean():.4f}  v6 {e6.mean():.4f}  pieces>1b {sum(x > 1 for x in m5)} -> {sum(x > 1 for x in m6)}", flush=True)

# causality: tracker output on a prefix must equal the full-run output truncated there; parity: online == batch
ok_c = ok_p = n = 0
for split, key, c in changed[:4] + [("ext", k, FB[k]) for k in list(FB)[:2]]:
    act = act_for(split, key, c); on, P, O = N.load_score_events(key); full = R.track(act, on, P, O)
    for T in np.linspace(len(act) * 0.2, len(act) * 0.9, 5).astype(int):
        n += 1; ok_c += np.array_equal(R.track(act[:T].copy(), on, P, O), full[:T])
    ok_p += np.array_equal(online(act, on, P, O), full)
print(f"causality prefix checks {ok_c}/{n}; online-vs-batch parity {ok_p}/{min(len(changed), 4) + 2}")
