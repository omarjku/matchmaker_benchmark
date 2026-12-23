"""Build fixed MIDI caches (*_fixed_cache.npz + *_fixed_meta.json) in Assistant D's build_cache.py format.

Never overwrites any existing file in experiments/midi/cache/.
Writes new_even_fixed and new_odd_fixed (the two splits affected by the float32/pretty_midi GT clock bug),
and audits all 5 splits (valid, dev_A, dev_B, new_even_fixed, new_odd_fixed) for GT-vs-mido clock alignment.
"""
import json
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
sys.setrecursionlimit(max(sys.getrecursionlimit(), 20000))

EXP_DIR = Path(__file__).resolve().parents[1]
ROOT = EXP_DIR.parent
BENCH = ROOT / "code" / "matchmaker_benchmark"
for p in (EXP_DIR / "midi", BENCH, BENCH / "matchmaker_eval"):
    s = str(p)
    if s not in sys.path:
        sys.path.insert(0, s)

import numpy as np
import partitura as pt
from matchmaker.utils.misc import get_tempo_from_score
from verify_tracking import musical_beat_factors
import si_midi as SM
import eval_midi as EM

CACHE_DIR = EXP_DIR / "midi" / "cache"
MANIFEST = EXP_DIR / "v6_fork" / "midi_dev_manifest.json"
SPLIT_JSON = ROOT / "external_data" / "_runs" / "split.json"


def load_unfolded_part(score_path: str):
    ext = Path(score_path).suffix.lower()
    if ext in (".musicxml", ".xml", ".mxl"):
        try:
            sc = pt.load_musicxml(score_path, ignore_invisible_objects=True, force_note_ids="keep")
        except AttributeError:
            sc = pt.load_musicxml(score_path, ignore_invisible_objects=False, force_note_ids="keep")
    else:
        sc = pt.load_score(score_path)
    try:
        unf = pt.score.unfold_part_maximal(sc, ignore_leaps=False)
        part = pt.score.merge_parts(unf.parts)
    except Exception:
        part = pt.score.merge_parts(sc.parts)
    return part


def check_oracle_onset_match(t_arr, gt_t, gt_b, on):
    idx = np.searchsorted(t_arr, gt_t, side="left")
    ok_t = np.zeros(len(gt_t), dtype=bool)
    in_r = idx < len(t_arr)
    ok_t[in_r] = np.abs(t_arr[idx[in_r]] - gt_t[in_r]) <= 1e-3
    in_l = idx > 0
    ok_t[in_l] |= np.abs(t_arr[idx[in_l] - 1] - gt_t[in_l]) <= 1e-3
    bi = np.searchsorted(on, gt_b, side="left")
    ok_b = np.zeros(len(gt_b), dtype=bool)
    bin_r = bi < len(on)
    ok_b[bin_r] = np.abs(on[bi[bin_r]] - gt_b[bin_r]) <= 1e-4
    return int(np.sum(ok_t)), int(np.sum(ok_b)), int(np.sum(ok_t & ok_b))


def audit_clock(items, label):
    n_tot = n_exact0 = n_neg1ms = n_pos1ms = n_gt1ms = 0
    for it in items:
        t = it["t_arr"]
        gt = it["gt_t"]
        idx = np.searchsorted(t, gt, side="left")
        ir = np.clip(idx, 0, len(t) - 1)
        il = np.clip(idx - 1, 0, len(t) - 1)
        dr = gt - t[ir]
        dl = gt - t[il]
        d = np.where(np.abs(dl) <= np.abs(dr), dl, dr)
        n_tot += len(gt)
        n_exact0 += int((d == 0).sum())
        n_neg1ms += int(((d < 0) & (d >= -1e-3)).sum())
        n_pos1ms += int(((d > 0) & (d <= 1e-3)).sum())
        n_gt1ms += int((np.abs(d) > 1e-3).sum())
    print(
        f"  AUDIT {label:16s}: pcs={len(items):3d} n_gt={n_tot:7d} exact0={n_exact0:7d} "
        f"neg<=1ms={n_neg1ms:5d} ({100*n_neg1ms/max(n_tot,1):.3f}%) pos<=1ms={n_pos1ms:5d} |d|>1ms={n_gt1ms:4d}",
        flush=True,
    )


def main():
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(MANIFEST.read_text())
    split_test = {t.replace("/", "__") for t in json.loads(SPLIT_JSON.read_text())["test"]}

    by_split = {}
    for e in manifest["entries"]:
        k = e["key"]
        assert k not in split_test, f"FATAL: test piece {k} in midi_dev_manifest!"
        if e.get("gt_audit_verdict") not in ("TRUSTED", "REVIEW"):
            continue
        by_split.setdefault(e["split"], []).append(e)

    score_cache = {}
    for split_name in ("new_even", "new_odd"):
        entries = by_split[split_name]
        c_npz = CACHE_DIR / f"{split_name}_fixed_cache.npz"
        c_meta = CACHE_DIR / f"{split_name}_fixed_meta.json"
        arrays = {}
        meta = []
        tot_gt = tot_ok_t = tot_ok_b = tot_ok_tb = coll_n = 0
        coll_err = 0.0
        for e in entries:
            k = e["key"]
            sp = e["score_path"]
            if sp not in score_cache:
                part = load_unfolded_part(sp)
                on, s_lo, s_hi, s_sz = SM.score_bitmasks(part)
                bpm = get_tempo_from_score(part, sp)
                if bpm is None:
                    bpm = 120.0
                score_cache[sp] = (on, s_lo, s_hi, s_sz, float(bpm))
            on, s_lo, s_hi, s_sz, bpm = score_cache[sp]
            ps, ts = EM.extract_note_ons(e["midi_path"])
            gt = np.load(e["gt_path"])
            gt_t = np.asarray(gt["gt_t"], dtype=np.float64)
            gt_b = np.asarray(gt["gt_b"], dtype=np.float64)
            meter = json.loads(Path(e["meter_path"]).read_text())
            fac = musical_beat_factors(gt_b, meter)
            ot, ob, otb = check_oracle_onset_match(ts, gt_t, gt_b, on)
            ce, cn = EM.gt_collision_floor(gt_t, gt_b)
            tot_gt += len(gt_t)
            tot_ok_t += ot
            tot_ok_b += ob
            tot_ok_tb += otb
            coll_err += ce
            coll_n += cn
            arrays[f"{k}__p"] = ps
            arrays[f"{k}__t"] = ts
            arrays[f"{k}__on"] = on
            arrays[f"{k}__slo"] = s_lo
            arrays[f"{k}__shi"] = s_hi
            arrays[f"{k}__ssz"] = s_sz
            arrays[f"{k}__gtt"] = gt_t
            arrays[f"{k}__gtb"] = gt_b
            arrays[f"{k}__fac"] = fac
            meta.append(dict(
                key=k, comp=e["composition"], split=split_name,
                dataset=e["dataset"], composer=e.get("composer", "?"),
                bpm=bpm, verdict=e["gt_audit_verdict"],
                n_notes=int(len(ps)), n_events=int(len(on)), n_gt=int(len(gt_t)),
                oracle_ok_t=ot, oracle_ok_b=ob, oracle_ok_tb=otb,
                coll_err=ce, coll_n=cn,
            ))
        np.savez_compressed(c_npz, **arrays)
        c_meta.write_text(json.dumps(meta, indent=1))
        print(
            f"WROTE {c_npz.name} + {c_meta.name}: {len(meta)} pcs, {tot_gt} GT, "
            f"ok_t={tot_ok_t/tot_gt:.5f}, ok_b={tot_ok_b/tot_gt:.5f}, ok_tb={tot_ok_tb/tot_gt:.5f}, "
            f"coll_floor={coll_err/tot_gt:.6f} ({coll_n})",
            flush=True,
        )

    print("\n=== POST-FIX CLOCK AUDIT ===")
    for sp in ("valid", "dev_A", "dev_B", "new_even_fixed", "new_odd_fixed"):
        audit_clock(EM.load_split(sp), sp)

    # Quick sanity check: si_midi allow_sub_skip=0 before vs after on new_even
    cfg = dict(SM.PARAMS, allow_sub_skip=0)
    s_old, _ = EM.run_items(EM.load_split("new_even"), params=cfg)
    s_new, _ = EM.run_items(EM.load_split("new_even_fixed"), params=cfg)
    print(f"\nSANITY si_midi(allow_sub_skip=0) new_even OLD: tr={s_old['tracked']}/{s_old['n']} mean_b={s_old['mean_b']:.5f} acc01={s_old['acc01']:.4f}")
    print(f"SANITY si_midi(allow_sub_skip=0) new_even FIX: tr={s_new['tracked']}/{s_new['n']} mean_b={s_new['mean_b']:.5f} acc01={s_new['acc01']:.4f}")


if __name__ == "__main__":
    main()
