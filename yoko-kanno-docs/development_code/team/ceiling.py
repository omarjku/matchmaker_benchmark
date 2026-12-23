"""Error decomposition at the live 120 ms clock.
perfect-tracker: the follower knows exactly which score event each past note belongs to (from GT);
only the reporting/prediction between notes remains. Gap current - perfect = tracking errors (fixable by better listening/tracking).
perfect-tracker error itself = prediction error (when will the next note come) + chord spread + GT noise."""
import json, sys
from multiprocessing import Pool
from pathlib import Path
sys.path[:0] = [str(Path(__file__).parent), str(Path(__file__).parent.parent)]
sys.argv = sys.argv[:1]
import numpy as np
import asst_b2_tracker as C
import asst_c2_final as N
from fastpred import eval_path, load
from dev import dev_sets

C.LAT = 0.12
GRID = [(l, m) for l in (0.0, 0.03, 0.06, 0.1, 0.15) for m in (0.15, 0.3, 0.5)]
ROOT = Path(__file__).resolve().parents[2]


def perfect_ks(c, on, frames):
    o = np.lexsort((c["gt_b"], c["gt_t"]))  # by time; chord notes by beat
    t, b = c["gt_t"][o], c["gt_b"][o]  # latest note's beat: follows restarts and jumps back
    j = np.searchsorted(t, np.arange(frames) / 50.0, side="right") - 1
    k = np.clip(np.searchsorted(on, b[np.clip(j, 0, None)] - 1e-6), 0, len(on) - 1)
    return np.where(j >= 0, k, -1).astype(np.int32)


FIX = json.loads((Path(__file__).with_name("label_offsets.json")).read_text()) if __import__("os").environ.get("LABELFIX") else {}


def job(a):
    split, key, c = a
    if FIX.get(key):
        c = dict(c, gt_t=c["gt_t"] + FIX[key])  # tracker-free label clock fix (team/label_offsets.py)
    if split == "new":
        act = np.load(ROOT / f"external_data/_runs/notes_L5/act/{key}.npz")["onset"].astype(np.float32)
    else:
        act, _ = N.load_onset_activations(split, key, c)
    on, P, O = N.load_score_events(key)
    cur = eval_path(*C.report(C.track(act, on, P, O), on, 0.10, 0.30), c)
    pk = perfect_ks(c, on, len(act))
    per = [eval_path(*C.report(pk, on, l, m), c) for l, m in GRID]
    return cur, per


def new_dev():
    dev = json.loads((ROOT / "external_data/_runs/split_new.json").read_text())["dev"]
    out = {}
    for p in dev:
        k = p.replace("/", "__")
        if "894-4" in k or "Sonata_3__3rd" in k:
            continue
        g = np.load(ROOT / f"experiments/cache/new_gt/{k}.npz")
        out[k] = {"gt_t": g["gt_t"], "gt_b": g["gt_b"]}
    return out


if __name__ == "__main__":
    FA, FB, _, _ = dev_sets()
    sets = {"valid": ("valid", load("valid")), "dev A": ("ext", FA), "dev B": ("ext", FB), "new dev": ("new", new_dev())}
    with Pool(3) as p:
        for name, (split, D) in sets.items():
            r = p.map(job, [(split, k, c) for k, c in D.items()])
            cur = np.concatenate([x[0] for x in r])
            per = min((np.concatenate([x[1][g] for x in r]) for g in range(len(GRID))), key=np.mean)  # best reporter per set (optimistic)
            print(f"{name:8s} n={len(D):3d}  current {cur.mean():.4f}  perfect-tracker {per.mean():.4f}  "
                  f"tracking share {(cur.mean()-per.mean())/cur.mean():.0%}", flush=True)
