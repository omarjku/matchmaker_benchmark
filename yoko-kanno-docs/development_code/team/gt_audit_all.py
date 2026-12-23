"""Audit the true beat of EVERY recording we score on (dev + sealed test 1), audio evidence only.
Rule fixed before running: TRUSTED if >= 85% of labelled notes have a same-pitch onset peak within +-50 ms and
|median offset| <= 30 ms; REVIEW if 70-85%; BAD below 70% or |median| > 30 ms. Writes team/gt_audit_all.json."""
import json, sys
from multiprocessing import Pool
from pathlib import Path
H = Path(__file__).resolve().parent
sys.path[:0] = [str(H), str(H.parent)]
sys.argv = sys.argv[:1]
import numpy as np
import asst_c2_final as N
from fastpred import load
from dev import dev_sets

FPS, W = 50, 5
SH = json.load(open(H / "label_offsets.json"))


def score(act, key, t, b):
    on, P, O = N.load_score_events(key)
    i = np.searchsorted(on, b); ok = (i < len(on)) & (on[np.clip(i, 0, len(on) - 1)] == b)
    hit, off = [], []
    for tt, j in zip(t[ok], i[ok]):
        f = int(round(tt * FPS))
        if f - W < 0 or f + W >= len(act): continue
        win = act[f - W:f + W + 1, P[O[j]:O[j + 1]]].max(axis=1); k = int(win.argmax())
        hit.append(win[k] >= 0.3 and abs(k - W) <= 2.5); off.append((k - W) * 20)
    if not hit: return 0.0, 0.0, 0
    return float(np.mean(hit)), float(np.median(off)), len(hit)


def job(it):
    grp, key, src, c, shift = it
    try:
        if src[0] == "split": act = N.load_onset_activations(src[1], key, c)[0]
        else:
            with np.load(src[1]) as f: act = f["onset"].astype(np.float32)
        h, o, n = score(act, key, np.asarray(c["gt_t"]) + shift, np.asarray(c["gt_b"]))
    except Exception as e:
        return grp, key, -1.0, 0.0, 0, repr(e)[:80]
    return grp, key, h, o, n, ""


def items():
    import ceiling as K, sealed_run as S
    out = [("valid", k, ("split", "valid"), c, SH.get(k, 0.0)) for k, c in load("valid").items()]
    FA, FB, _, _ = dev_sets()
    out += [("dev_nasap", k, ("split", "ext"), c, SH.get(k, 0.0)) for k, c in {**FA, **FB}.items()]
    R = H.parents[1] / "external_data/_runs/notes_L5/act"
    out += [("dev_new", k, ("npz", str(R / f"{k}.npz")), c, SH.get(k, 0.0)) for k, c in K.new_dev().items()]
    for it in S.load_sealed_items():
        g = np.load(it["gt_path"]); c = {"gt_t": g["gt_t"], "gt_b": g["gt_b"]}
        out.append(("sealed1_" + it["subgroup"], it["key"], ("npz", it["act_path"]), c, float(it["label_offset"])))
    return out


def verdict(h, o):
    if h < 0: return "ERROR"
    if h < 0.70 or abs(o) > 30: return "BAD"
    return "TRUSTED" if h >= 0.85 else "REVIEW"


if __name__ == "__main__":
    its = items(); print(len(its), "recordings", flush=True)
    with Pool(2) as p:
        r = p.map(job, its, chunksize=4)
    res = {k: {"group": g, "confirmed": h, "median_ms": o, "notes": n, "verdict": verdict(h, o), "err": e} for g, k, h, o, n, e in r}
    json.dump(res, open(H / "gt_audit_all.json", "w"), indent=1)
    from collections import Counter
    for g in sorted({v["group"] for v in res.values()}):
        cnt = Counter(v["verdict"] for v in res.values() if v["group"] == g)
        print(f"{g:22s} {dict(cnt)}")
    for k, v in sorted(res.items(), key=lambda x: x[1]["confirmed"]):
        if v["verdict"] != "TRUSTED": print(f"  {v['verdict']:7s} {v['group']:16s} {k[-45:]:45s} {v['confirmed']:.0%} {v['median_ms']:+.0f}ms {v['err']}")
