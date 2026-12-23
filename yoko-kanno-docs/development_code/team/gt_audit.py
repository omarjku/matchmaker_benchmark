"""Ground-truth audit, audio evidence only. Per recording: share of labelled notes whose pitch has an onset peak
(activation >= 0.3) within +-50 ms of the label, and the median label-to-peak offset (ms). Uses label_offsets.json."""
import json, sys
from multiprocessing import Pool
from pathlib import Path
sys.path[:0] = [str(Path(__file__).parent), str(Path(__file__).parent.parent)]
sys.argv = sys.argv[:1]
import numpy as np
import asst_c2_final as N
from fastpred import load
from label_offsets import job as _j  # noqa: F401  (same loaders)

FPS, W = 50, 5  # +-100 ms search, scored at +-50 ms
SH = json.load(open(Path(__file__).with_name("label_offsets.json")))


def audit(a):
    split, key, c = a
    act, _ = N.load_onset_activations(split, key, c)
    on, P, O = N.load_score_events(key)
    t = c["gt_t"] + SH.get(key, 0.0); b = c["gt_b"]
    i = np.searchsorted(on, b); ok = (i < len(on)) & (on[np.clip(i, 0, len(on) - 1)] == b)
    hit, off = [], []
    for tt, j in zip(t[ok], i[ok]):
        f = int(round(tt * FPS))
        if f - W < 0 or f + W >= len(act): continue
        win = act[f - W:f + W + 1, P[O[j]:O[j + 1]]].max(axis=1)
        k = int(win.argmax()); hit.append(win[k] >= 0.3 and abs(k - W) <= 2.5); off.append((k - W) * 20)
    return key, float(np.mean(hit)), float(np.median(off)), len(hit)


if __name__ == "__main__":
    items = [("valid", k, c) for k, c in load("valid").items()]
    with Pool(3) as p:
        r = p.map(audit, items)
    json.dump({k: [h, o, n] for k, h, o, n in r}, open(Path(__file__).with_name("gt_audit_valid.json"), "w"), indent=1)
    for k, h, o, n in sorted(r, key=lambda x: x[1]):
        print(f"{k[-42:]:42s} confirmed {h:5.1%}  median offset {o:+4.0f} ms  notes {n}  shift {SH.get(k, 0)}")
