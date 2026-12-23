"""Current submission method (Assistant B tracker + reporter, 120 ms) vs Assistant C baseline on the NEW dev recordings only."""
import json, sys
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path
sys.path[:0] = [str(Path(__file__).parent), str(Path(__file__).parent.parent)]
import numpy as np
import asst_b2_tracker as C
import asst_c2_final as N
from fastpred import eval_path

C.LAT = 0.12
ROOT = Path(__file__).resolve().parents[2]
DEV = json.loads((ROOT / "external_data/_runs/split_new.json").read_text())["dev"]
SKIP = ("894-4", "Sonata_3__3rd")  # GT broken (asst_c_newdata_report: whole composition)


def job(pid):
    key = pid.replace("/", "__")
    g = np.load(ROOT / f"experiments/cache/new_gt/{key}.npz")
    c = {"gt_t": g["gt_t"], "gt_b": g["gt_b"]}
    act = np.load(ROOT / f"external_data/_runs/notes_L5/act/{key}.npz")["onset"].astype(np.float32)
    on, P, O = N.load_score_events(key)
    e_new = eval_path(*C.report(C.track(act, on, P, O), on, 0.10, 0.30), c)
    t, b = N.ceil_cap_hold(N.track_piece(act, on, P, O))
    e_old = eval_path(t + (0.12 - 0.146), b, c)  # same 120 ms clock for the baseline
    return key, e_new, e_old


if __name__ == "__main__":
    keys = [p for p in DEV if not any(s in p.replace("/", "__") for s in SKIP)]
    with Pool(3) as p:
        res = p.map(job, keys)
    by = defaultdict(lambda: ([], []))
    for k, a, b in res:
        ds = k.split("__")[0]
        by[ds][0].append(a); by[ds][1].append(b)
        by["ALL"][0].append(a); by["ALL"][1].append(b)
    for ds, (a, b) in sorted(by.items()):
        a, b = np.concatenate(a), np.concatenate(b)
        print(f"{ds:10s} n={len(by[ds][0]) if ds!='ALL' else len(res):3d}  asst_c {b.mean():.4f}  current {a.mean():.4f}  acc@0.1 {(a<=0.1).mean():.3f}")
    print("worst current:", sorted(((float(a.mean()), k) for k, a, _ in res), reverse=True)[:4])
