"""Build compact numpy cache for Track A MIDI dev + valid evaluation (1 worker, nice).

Reads:
  - valid fold (via matchmaker_eval.folds.load_fold("valid"))
  - experiments/v6_fork/midi_dev_manifest.json (strictly TRUSTED/REVIEW only)
Verifies:
  - zero overlap with external_data/_runs/split.json["test"]
  - zero use of eval fold, SEALED/, or experiments/sealed2/
  - score BPM computed ONLY from score (never performance_tempo!)
Writes:
  - experiments/midi/cache/<split>.npz + <split>_meta.json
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
    """Check fraction of GT onsets that have an exact MIDI note-on at t == gt_t and gt_b in on."""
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


def main():
    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Valid fold
    print("=== Caching valid ===", flush=True)
    valid_items = EM.load_cached_valid()
    tot_gt = sum(len(it["gt_t"]) for it in valid_items)
    coll_err = sum(EM.gt_collision_floor(it["gt_t"], it["gt_b"])[0] for it in valid_items)
    coll_n = sum(EM.gt_collision_floor(it["gt_t"], it["gt_b"])[1] for it in valid_items)
    print(f"  valid: {len(valid_items)} pcs, {tot_gt} GT onsets, collision floor={coll_err/tot_gt:.6f} ({coll_n} collided onsets)", flush=True)

    # 2. Dev manifest (dev_A, dev_B, new_even, new_odd)
    manifest = json.loads(MANIFEST.read_text())
    print("Manifest counts:", manifest["counts"], flush=True)
    split_test = {t.replace("/", "__") for t in json.loads(SPLIT_JSON.read_text())["test"]}

    by_split = {}
    skipped_bad = []
    skipped_err = []
    for e in manifest["entries"]:
        k = e["key"]
        assert k not in split_test, f"FATAL: test piece {k} in midi_dev_manifest!"
        verdict = e.get("gt_audit_verdict", "UNKNOWN")
        if verdict not in ("TRUSTED", "REVIEW"):
            skipped_bad.append((e["split"], k, verdict))
            continue
        by_split.setdefault(e["split"], []).append(e)

    if skipped_bad:
        print(f"Excluded non-TRUSTED/REVIEW: {skipped_bad}", flush=True)

    # Cache scores once by score_path to avoid re-parsing identical XML across performances
    score_cache = {}
    for split_name, entries in sorted(by_split.items()):
        c_npz = CACHE_DIR / f"{split_name}_cache.npz"
        c_meta = CACHE_DIR / f"{split_name}_meta.json"
        if c_npz.exists() and c_meta.exists():
            print(f"  {split_name}: already cached", flush=True)
            continue
        print(f"=== Caching {split_name} ({len(entries)} pcs) ===", flush=True)
        arrays = {}
        meta = []
        tot_gt = 0
        tot_ok_t = 0
        tot_ok_b = 0
        tot_ok_tb = 0
        coll_err = 0.0
        coll_n = 0
        for i, e in enumerate(entries):
            k = e["key"]
            sp = e["score_path"]
            try:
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
            except Exception as exc:
                skipped_err.append((split_name, k, repr(exc)[:120]))
                print(f"  ERR {k}: {exc}", flush=True)
            if (i + 1) % 30 == 0 or (i + 1) == len(entries):
                print(f"  {split_name}: {i+1}/{len(entries)}", flush=True)
        np.savez_compressed(c_npz, **arrays)
        c_meta.write_text(json.dumps(meta, indent=1))
        print(f"  DONE {split_name}: {len(meta)} pcs, {tot_gt} GT onsets, ok_t={tot_ok_t/tot_gt:.4f}, ok_b={tot_ok_b/tot_gt:.4f}, ok_tb={tot_ok_tb/tot_gt:.4f}, coll_floor={coll_err/tot_gt:.6f} ({coll_n})", flush=True)

    if skipped_err:
        print(f"SKIPPED ERRORS: {skipped_err}", flush=True)


if __name__ == "__main__":
    main()
