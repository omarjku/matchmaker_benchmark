"""Build unfolded score caches, GT caches (gt_t, gt_b), and static score meter maps for the 3 sealed test sets.

STRICT HYGIENE:
  - Inputs ONLY. Never runs any follower/tracker.
  - Never computes, prints, or stores any metric, plot, or statistic on sealed labels.
  - Never touches benchmark eval fold.
  - Single process, grouped by unique score path, < 1.5 GB RAM.

Targets:
  1. external_data/_runs/split.json "test" (101 recs):
       -> experiments/cache/score/<key>.npz
       -> experiments/cache/ext_test_gt/<key>.npz
       -> experiments/cache/meter/<key>.json
  2. external_data/_runs/split_new.json "test" (90 recs):
       -> verifies experiments/cache/score/<key>.npz and experiments/cache/new_gt/<key>.npz exist
       -> experiments/cache/meter/<key>.json
  3. external_data/synth/pairs.csv split=="test" (66 recs):
       -> experiments/cache/score/synth__<key>.npz
       -> experiments/cache/synth_gt/synth__<key>.npz
       -> experiments/cache/meter/synth__<key>.json
"""
import csv
import gc
import json
import os
import resource
import sys
import time
import warnings
from collections import defaultdict
from pathlib import Path

warnings.filterwarnings("ignore")
sys.setrecursionlimit(max(sys.getrecursionlimit(), 20000))

ROOT = Path(__file__).resolve().parents[2]
BENCH = ROOT / "code" / "matchmaker_benchmark"
for p in (ROOT / "experiments", BENCH, BENCH / "matchmaker_eval"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import numpy as np
import partitura as pt
from matchmaker.utils.eval import resolve_gt
from verify_tracking import score_meter_map

EXT = ROOT / "external_data"
RUNS = EXT / "_runs"
CACHE = ROOT / "experiments" / "cache"
CACHE_SCORE = CACHE / "score"
CACHE_EXT_TEST_GT = CACHE / "ext_test_gt"
CACHE_NEW_GT = CACHE / "new_gt"
CACHE_SYNTH_GT = CACHE / "synth_gt"
CACHE_METER = CACHE / "meter"


def rss_mb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 * 1024)


def save_npz_atomic(path: Path, **arrays):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.stem}.tmp.{os.getpid()}.npz")
    np.savez(tmp, **arrays)
    tmp.replace(path)


def save_json_atomic(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.stem}.tmp.{os.getpid()}.json")
    tmp.write_text(json.dumps(obj, indent=1))
    tmp.replace(path)


def load_unfolded_score(score_path: Path):
    """Unfold score identically to Matchmaker.__init__ / asst_c_newdata_build.py / asst_c_synth_build.py."""
    sys.setrecursionlimit(max(sys.getrecursionlimit(), 20000))
    ext = score_path.suffix.lower()
    note = ""
    if ext in (".musicxml", ".xml", ".mxl"):
        try:
            score = pt.load_musicxml(str(score_path), ignore_invisible_objects=True, force_note_ids="keep")
        except AttributeError:
            score = pt.load_musicxml(str(score_path), ignore_invisible_objects=False, force_note_ids="keep")
            note = "ignore_invisible_objects=False"
    else:
        score = pt.load_score(str(score_path))

    try:
        unfolded = pt.score.unfold_part_maximal(score, ignore_leaps=False)
        part = pt.score.merge_parts(unfolded.parts)
    except Exception as e:
        part = pt.score.merge_parts(score.parts)
        note = (note + ";" if note else "") + f"unfold_failed:{type(e).__name__}"

    na = part.note_array()
    return part, na, note


def safe_meter_map(part):
    try:
        return score_meter_map(part)
    except ValueError as e:
        # Rare multi-staff score where staves declare differing TS at same beat: fall back to first TS per beat
        from partitura.score import TimeSignature
        from verify_tracking import (
            POSITION_ERROR_UNIT,
            TRACKING_ERROR_UNIT,
            denominator_notes_per_beat,
        )
        sigs = sorted(part.iter_all(TimeSignature), key=lambda ts: ts.start.t)
        changes = []
        for ts in sigs:
            if ts.beat_type <= 0:
                continue
            ch = {
                "start_score_beat": float(part.beat_map(ts.start.t)),
                "numerator": int(ts.beats),
                "denominator": int(ts.beat_type),
                "denominator_notes_per_beat": denominator_notes_per_beat(ts.beats),
            }
            if changes and ch["start_score_beat"] == changes[-1]["start_score_beat"]:
                continue
            changes.append(ch)
        if not changes:
            changes = [{"start_score_beat": 0.0, "numerator": 4, "denominator": 4, "denominator_notes_per_beat": 1}]
        return {
            "schema": 1,
            "position_unit": POSITION_ERROR_UNIT,
            "tracking_error_unit": TRACKING_ERROR_UNIT,
            "assumed_time_signature": not bool(sigs),
            "changes": changes,
            "fallback_note": str(e),
        }


def build_split1_test():
    """Set 1: external_data/_runs/split.json 'test' (101 recs)."""
    pids = json.loads((RUNS / "split.json").read_text())["test"]
    assert len(pids) == 101, f"Expected 101 split.json test recs, got {len(pids)}"
    nasap = {r["piece_id"]: r for r in csv.DictReader(open(EXT / "nasap_selected.csv"))}

    by_xml = defaultdict(list)
    for pid in pids:
        row = nasap[pid]
        by_xml[row["xml_score"]].append((pid, row))

    sc_w = gt_w = m_w = 0
    for g_idx, (xml_rel, grp) in enumerate(sorted(by_xml.items()), 1):
        need = any(
            not (CACHE_SCORE / f"{pid.replace('/', '__')}.npz").exists()
            or not (CACHE_EXT_TEST_GT / f"{pid.replace('/', '__')}.npz").exists()
            or not (CACHE_METER / f"{pid.replace('/', '__')}.json").exists()
            for pid, _ in grp
        )
        if not need:
            continue
        xml_path = EXT / "nasap" / xml_rel
        assert xml_path.exists(), f"Missing XML: {xml_path}"
        part, na, note = load_unfolded_score(xml_path)
        onset = na["onset_beat"].astype(float)
        pitch = na["pitch"].astype(int)
        meter = safe_meter_map(part)

        for pid, row in grp:
            key = pid.replace("/", "__")
            sc_p = CACHE_SCORE / f"{key}.npz"
            gt_p = CACHE_EXT_TEST_GT / f"{key}.npz"
            m_p = CACHE_METER / f"{key}.json"
            if not sc_p.exists():
                save_npz_atomic(sc_p, onset=onset, pitch=pitch)
                sc_w += 1
            if not gt_p.exists():
                match_p = EXT / "nasap" / row["match_file"]
                assert match_p.exists(), f"Missing match file: {match_p}"
                gt_t, gt_b = resolve_gt(str(match_p), na)
                assert len(gt_t) == len(gt_b) and len(gt_t) > 0, f"Empty GT for {key}"
                save_npz_atomic(gt_p, gt_t=np.asarray(gt_t, float), gt_b=np.asarray(gt_b, float))
                gt_w += 1
            if not m_p.exists():
                save_json_atomic(m_p, meter)
                m_w += 1
        if note or meter.get("fallback_note"):
            print(f"  [split1] note on {xml_rel}: unfold={note!r} meter={meter.get('fallback_note')!r}", flush=True)
        del part, na, onset, pitch
        gc.collect()
    print(f"[split1 test] done: scores_written={sc_w}, gts_written={gt_w}, meters_written={m_w}, rss={rss_mb():.0f}MB", flush=True)


def build_split_new_test_meters():
    """Set 2: external_data/_runs/split_new.json 'test' (90 recs) — verify score+GT exist, write static meter maps."""
    pids = json.loads((RUNS / "split_new.json").read_text())["test"]
    assert len(pids) == 90, f"Expected 90 split_new test recs, got {len(pids)}"

    cat = {}
    for r in csv.DictReader(open(EXT / "chopin_cleaned/pairs.csv")):
        cat[r["id"]] = dict(r, dataset="chopin_cleaned")
    for r in csv.DictReader(open(EXT / "jiang2023/pairs.csv")):
        cat[f"jiang2023/{r['id']}"] = dict(r, dataset="jiang2023")
    for r in csv.DictReader(open(EXT / "kraisler/pairs.csv")):
        cat[f"kraisler/{r['id']}"] = dict(r, dataset="kraisler")
    for r in csv.DictReader(open(EXT / "benetos2012/pairs.csv")):
        cat[f"benetos2012/{r['id']}"] = dict(r, dataset="benetos2012")

    by_sc = defaultdict(list)
    for pid in pids:
        key = pid.replace("/", "__")
        assert (CACHE_SCORE / f"{key}.npz").exists(), f"Missing score cache for {key}"
        assert (CACHE_NEW_GT / f"{key}.npz").exists(), f"Missing new_gt cache for {key}"
        sp = EXT / cat[pid]["score"]
        if not sp.exists() and (sp.parent / "xml.xml").exists():
            sp = sp.parent / "xml.xml"
        assert sp.exists(), f"Missing score file: {sp}"
        by_sc[str(sp)].append(key)

    m_w = 0
    for sp_str, keys in sorted(by_sc.items()):
        if all((CACHE_METER / f"{k}.json").exists() for k in keys):
            continue
        part, _, note = load_unfolded_score(Path(sp_str))
        meter = safe_meter_map(part)
        for k in keys:
            m_p = CACHE_METER / f"{k}.json"
            if not m_p.exists():
                save_json_atomic(m_p, meter)
                m_w += 1
        if note or meter.get("fallback_note"):
            print(f"  [split_new] note on {Path(sp_str).name}: unfold={note!r} meter={meter.get('fallback_note')!r}", flush=True)
        del part
        gc.collect()
    print(f"[split_new test] verified 90/90 score+gt, meters_written={m_w}, rss={rss_mb():.0f}MB", flush=True)


def build_synth_test():
    """Set 3: external_data/synth/pairs.csv split=='test' (66 recs)."""
    rows = []
    with open(EXT / "synth" / "pairs.csv") as f:
        for r in csv.DictReader(f):
            if r["split"] == "test":
                assert r["audio_type"] == "SYNTHESIZED"
                r["key"] = "synth__" + r["piece_id"].replace("/", "__")
                rows.append(r)
    assert len(rows) == 66, f"Expected 66 synth test recs, got {len(rows)}"

    by_xml = defaultdict(list)
    for r in rows:
        by_xml[r["xml_score"]].append(r)

    sc_w = gt_w = m_w = 0
    for xml_rel, grp in sorted(by_xml.items()):
        need = any(
            not (CACHE_SCORE / f"{r['key']}.npz").exists()
            or not (CACHE_SYNTH_GT / f"{r['key']}.npz").exists()
            or not (CACHE_METER / f"{r['key']}.json").exists()
            for r in grp
        )
        if not need:
            continue
        xml_path = EXT / xml_rel
        assert xml_path.exists(), f"Missing synth XML: {xml_path}"
        part, na, note = load_unfolded_score(xml_path)
        onset = na["onset_beat"].astype(float)
        pitch = na["pitch"].astype(int)
        meter = safe_meter_map(part)

        for r in grp:
            key = r["key"]
            sc_p = CACHE_SCORE / f"{key}.npz"
            gt_p = CACHE_SYNTH_GT / f"{key}.npz"
            m_p = CACHE_METER / f"{key}.json"
            if not sc_p.exists():
                save_npz_atomic(sc_p, onset=onset, pitch=pitch)
                sc_w += 1
            if not gt_p.exists():
                match_p = EXT / r["match_file"]
                assert match_p.exists(), f"Missing synth match: {match_p}"
                gt_t, gt_b = resolve_gt(str(match_p), na)
                assert len(gt_t) == len(gt_b) and len(gt_t) > 0, f"Empty GT for {key}"
                save_npz_atomic(gt_p, gt_t=np.asarray(gt_t, float), gt_b=np.asarray(gt_b, float))
                gt_w += 1
            if not m_p.exists():
                save_json_atomic(m_p, meter)
                m_w += 1
        if note or meter.get("fallback_note"):
            print(f"  [synth] note on {xml_rel}: unfold={note!r} meter={meter.get('fallback_note')!r}", flush=True)
        del part, na, onset, pitch
        gc.collect()
    print(f"[synth test] done: scores_written={sc_w}, gts_written={gt_w}, meters_written={m_w}, rss={rss_mb():.0f}MB", flush=True)


def main():
    t0 = time.time()
    CACHE_SCORE.mkdir(parents=True, exist_ok=True)
    CACHE_EXT_TEST_GT.mkdir(parents=True, exist_ok=True)
    CACHE_SYNTH_GT.mkdir(parents=True, exist_ok=True)
    CACHE_METER.mkdir(parents=True, exist_ok=True)

    build_split1_test()
    build_split_new_test_meters()
    build_synth_test()
    print(f"ALL SEALED SCORE/GT/METER CACHES READY in {time.time()-t0:.1f}s (maxrss={rss_mb():.0f}MB)", flush=True)


if __name__ == "__main__":
    main()
