"""Build score caches, verified GT, dev Dannenberg cache, and test inputs for the 4 new datasets.

Datasets (external_data/MANIFEST.md run-2):
  - chopin_cleaned (cc/*)
  - jiang2023 (jiang2023/*)
  - kraisler (kraisler/*)
  - benetos2012 (benetos2012/*)

Split is read from external_data/_runs/split_new.json (frozen, composition-level).
Follower (Dannenberg) is ONLY ever run on the "dev" list -> experiments/cache/new_dannenberg/<key>.npz.
For the "test" list, only inputs (madmom activations, score cache, GT + heard) are produced.

Usage (from repo root, .venv-bench/bin/python):
  nice -n 15 .venv-bench/bin/python experiments/team/asst_c_newdata_build.py scores
  nice -n 15 .venv-bench/bin/python experiments/team/asst_c_newdata_build.py gt
  nice -n 15 .venv-bench/bin/python experiments/team/asst_c_newdata_build.py cache_dev
  nice -n 15 .venv-bench/bin/python experiments/team/asst_c_newdata_build.py cache_test_inputs
  nice -n 15 .venv-bench/bin/python experiments/team/asst_c_newdata_build.py verify
"""
import csv
import gc
import json
import sys
import tempfile
import time
import warnings
from fractions import Fraction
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

EXT = ROOT / "external_data"
RUNS = EXT / "_runs"
NOTES_L5_OUT = RUNS / "notes_L5" / "out"
NOTES_L5_ACT = RUNS / "notes_L5" / "act"
CACHE = ROOT / "experiments" / "cache"
CACHE_SCORE = CACHE / "score"
CACHE_GT = CACHE / "new_gt"
CACHE_DEV = CACHE / "new_dannenberg"
CACHE_TEST_IN = CACHE / "new_test_inputs"
SPLIT_PATH = RUNS / "split_new.json"
GT_STATS_PATH = ROOT / "experiments" / "team" / "asst_c_newdata_gt_stats.json"
LATENCY = 0.146


def load_catalog():
    """Return dict pid -> metadata row across all 4 new datasets."""
    cat = {}
    for r in csv.DictReader(open(EXT / "chopin_cleaned/pairs.csv")):
        cat[r["id"]] = dict(r, dataset="chopin_cleaned", pid=r["id"])
    for r in csv.DictReader(open(EXT / "jiang2023/pairs.csv")):
        pid = f"jiang2023/{r['id']}"
        cat[pid] = dict(r, dataset="jiang2023", pid=pid)
    for r in csv.DictReader(open(EXT / "kraisler/pairs.csv")):
        pid = f"kraisler/{r['id']}"
        cat[pid] = dict(r, dataset="kraisler", pid=pid)
    for r in csv.DictReader(open(EXT / "benetos2012/pairs.csv")):
        pid = f"benetos2012/{r['id']}"
        cat[pid] = dict(r, dataset="benetos2012", pid=pid)
    return cat


def resolve_score_path(row):
    p = EXT / row["score"]
    note = ""
    if not p.exists() and (p.parent / "xml.xml").exists():
        p = p.parent / "xml.xml"
        note = "fallback_xml.xml"
    assert p.exists(), f"Missing score file: {p}"
    return p, note


def load_unfolded_score(score_path):
    """Load and unfold score identically to Matchmaker.__init__, with AttributeError fallback."""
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


def dedup_gt(secs, beats):
    """Matchmaker gt_from_match convention: sort by time (stable), drop consecutive equal beats."""
    secs = np.asarray(secs, dtype=float)
    beats = np.asarray(beats, dtype=float)
    if len(secs) == 0:
        return secs, beats
    order = np.argsort(secs, kind="stable")
    secs, beats = secs[order], beats[order]
    keep = np.ones(len(beats), dtype=bool)
    keep[1:] = beats[1:] != beats[:-1]
    return secs[keep], beats[keep]


def build_scores():
    CACHE_SCORE.mkdir(parents=True, exist_ok=True)
    split = json.loads(SPLIT_PATH.read_text())
    pids = split["dev"] + split["test"]
    cat = load_catalog()
    # Cache parsed score arrays by resolved path (many recordings share one score!)
    parsed = {}
    written = 0
    for pid in pids:
        key = pid.replace("/", "__")
        out_p = CACHE_SCORE / f"{key}.npz"
        row = cat[pid]
        sp, note1 = resolve_score_path(row)
        if out_p.exists():
            continue
        if str(sp) not in parsed:
            _, na, note2 = load_unfolded_score(sp)
            parsed[str(sp)] = (na["onset_beat"].astype(float), na["pitch"].astype(int), note1, note2)
        onset, pitch, n1, n2 = parsed[str(sp)]
        np.savez(out_p, onset=onset, pitch=pitch)
        written += 1
        if n1 or n2:
            print(f"  score {key}: n={len(onset)} notes ({n1} {n2})", flush=True)
    print(f"scores done: wrote {written}, total expected {len(pids)}", flush=True)


def extract_gt_one(pid, row, score_cache, matcher):
    """Extract (gt_t, gt_b, stats_dict) for one recording."""
    ds = row["dataset"]
    sp, sp_note = resolve_score_path(row)
    if str(sp) not in score_cache:
        part, na, u_note = load_unfolded_score(sp)
        score_cache[str(sp)] = (part, na, u_note)
    part, na, u_note = score_cache[str(sp)]
    uniq_b = np.unique(na["onset_beat"].astype(float))

    stats = {
        "pid": pid, "dataset": ds, "score_notes": int(len(na)),
        "score_onsets": int(len(uniq_b)),
        "score_beat_min": float(uniq_b.min()), "score_beat_max": float(uniq_b.max()),
        "notes": ";".join(x for x in (sp_note, u_note) if x),
    }

    if ds == "kraisler":
        from matchmaker.utils.eval import resolve_gt
        gt_parts = [x.strip() for x in row["gt"].split(";")]
        match_path = EXT / gt_parts[0]
        gt_t, gt_b = resolve_gt(str(match_path), na)
        stats["method"] = "resolve_gt(.match)"
        stats["onset_coverage"] = round(len(set(np.round(gt_b, 4)) & set(np.round(uniq_b, 4))) / max(len(uniq_b), 1), 4)

    elif ds == "benetos2012":
        gt_parts = [x.strip() for x in row["gt"].split(";")]
        cna = pt.load_performance_midi(str(EXT / gt_parts[0])).note_array()
        mna = pt.load_performance_midi(str(EXT / gt_parts[2])).note_array()
        aln = matcher(na, cna)
        matches = [a for a in aln if a["label"] == "match"]
        s_by_id = {str(n["id"]): n for n in na}
        p_by_id = {str(n["id"]): n for n in cna}
        secs, beats, pitch_ok = [], [], 0
        for a in matches:
            sn, pn = s_by_id.get(str(a["score_id"])), p_by_id.get(str(a["performance_id"]))
            if sn is not None and pn is not None:
                if int(sn["pitch"]) == int(pn["pitch"]):
                    pitch_ok += 1
                secs.append(float(pn["onset_sec"]))
                beats.append(float(sn["onset_beat"]))
        gt_t, gt_b = dedup_gt(secs, beats)
        stats["method"] = "parangonar(Score.mid, correct.mid)"
        stats["correct_notes"] = int(len(cna))
        stats["missed_notes"] = int(len(mna))
        stats["matched_notes"] = int(len(matches))
        stats["pitch_ok"] = int(pitch_ok)
        stats["onset_coverage"] = round(len(set(np.round(gt_b, 4)) & set(np.round(uniq_b, 4))) / max(len(uniq_b), 1), 4)

    elif ds == "jiang2023":
        ts_list = list(part.iter_all(pt.score.TimeSignature))
        assert len(ts_list) == 1, f"{pid}: unexpected time signatures {ts_list}"
        beat_type = ts_list[0].beat_type
        m_start = {m.number: float(part.beat_map(m.start.t)) for m in part.iter_all(pt.score.Measure)}
        lines = [l.strip().split("\t") for l in (EXT / row["gt"]).read_text().splitlines() if l.strip()]
        secs, beats = [], []
        dropped_non_onset = 0
        for pos_s, t_s in lines:
            m_str, frac_str = pos_s.split("+")
            b = m_start[int(m_str)] + float(Fraction(frac_str)) * beat_type
            idx = int(np.argmin(np.abs(uniq_b - b)))
            if abs(uniq_b[idx] - b) < 1e-3:
                secs.append(float(t_s))
                beats.append(float(uniq_b[idx]))
            else:
                dropped_non_onset += 1
        gt_t, gt_b = dedup_gt(secs, beats)
        stats["method"] = "measure+whole_frac*beat_type (onset-filtered)"
        stats["raw_lines"] = len(lines)
        stats["dropped_non_onset"] = dropped_non_onset
        stats["onset_coverage"] = round(len(set(np.round(gt_b, 4)) & set(np.round(uniq_b, 4))) / max(len(uniq_b), 1), 4)

    elif ds == "chopin_cleaned":
        gt_parts = [x.strip() for x in row["gt"].split(";")]
        perf_mid = EXT / gt_parts[2]
        pna = pt.load_performance_midi(str(perf_mid)).note_array()
        off = float(row.get("cc_minus_audio_s") or 0.0)
        aln = matcher(na, pna)
        matches = [a for a in aln if a["label"] == "match"]
        s_by_id = {str(n["id"]): n for n in na}
        p_by_id = {str(n["id"]): n for n in pna}
        secs, beats = [], []
        pitch_ok = 0
        dropped_neg_t = 0
        for a in matches:
            sn, pn = s_by_id.get(str(a["score_id"])), p_by_id.get(str(a["performance_id"]))
            if sn is not None and pn is not None:
                if int(sn["pitch"]) == int(pn["pitch"]):
                    pitch_ok += 1
                t = float(pn["onset_sec"]) - off
                if t < 0.0:
                    dropped_neg_t += 1
                    continue
                secs.append(t)
                beats.append(float(sn["onset_beat"]))
        gt_t, gt_b = dedup_gt(secs, beats)
        stats["method"] = "parangonar(unfolded_xml, perf.mid) - cc_minus_audio_s"
        stats["cc_minus_audio_s"] = off
        stats["perf_notes"] = int(len(pna))
        stats["matched_notes"] = int(len(matches))
        stats["matched_frac_score"] = round(len(matches) / max(len(na), 1), 4)
        stats["matched_frac_perf"] = round(len(matches) / max(len(pna), 1), 4)
        stats["nakamura_matched_frac"] = float(row.get("matched_frac") or 0.0)
        stats["pitch_ok_frac"] = round(pitch_ok / max(len(matches), 1), 4)
        stats["dropped_neg_t"] = dropped_neg_t
        stats["onset_coverage"] = round(len(set(np.round(gt_b, 4)) & set(np.round(uniq_b, 4))) / max(len(uniq_b), 1), 4)
    else:
        raise ValueError(ds)

    stats["gt_pts"] = int(len(gt_t))
    stats["gt_t_min"] = round(float(gt_t.min()), 3) if len(gt_t) else None
    stats["gt_t_max"] = round(float(gt_t.max()), 3) if len(gt_t) else None
    stats["gt_b_min"] = round(float(gt_b.min()), 3) if len(gt_b) else None
    stats["gt_b_max"] = round(float(gt_b.max()), 3) if len(gt_b) else None
    stats["non_mono_b"] = int(np.sum(np.diff(gt_b) < -1e-6)) if len(gt_b) > 1 else 0
    return gt_t, gt_b, stats


def build_gt(only_split=None):
    import parangonar as pa
    CACHE_GT.mkdir(parents=True, exist_ok=True)
    split = json.loads(SPLIT_PATH.read_text())
    if only_split in ("dev", "test"):
        pids = list(split[only_split])
        stats_path = ROOT / "experiments" / "team" / f"asst_c_newdata_gt_stats_{only_split}.json"
    else:
        pids = split["dev"] + split["test"]
        stats_path = GT_STATS_PATH
    cat = load_catalog()
    existing_stats = json.loads(stats_path.read_text()) if stats_path.exists() else {}
    score_cache = {}
    matcher = pa.AutomaticNoteMatcher()

    for idx, pid in enumerate(pids, 1):
        key = pid.replace("/", "__")
        out_p = CACHE_GT / f"{key}.npz"
        if out_p.exists():
            if key not in existing_stats:
                gt = np.load(out_p)
                gt_t, gt_b = gt["gt_t"], gt["gt_b"]
                sc = np.load(CACHE_SCORE / f"{key}.npz")
                uniq_b = np.unique(sc["onset"].astype(float))
                existing_stats[key] = {
                    "pid": pid, "dataset": cat[pid]["dataset"],
                    "split": "dev" if pid in set(split["dev"]) else "test",
                    "score_notes": int(len(sc["onset"])), "score_onsets": int(len(uniq_b)),
                    "gt_pts": int(len(gt_t)),
                    "gt_t_min": round(float(gt_t.min()), 3) if len(gt_t) else None,
                    "gt_t_max": round(float(gt_t.max()), 3) if len(gt_t) else None,
                    "gt_b_min": round(float(gt_b.min()), 3) if len(gt_b) else None,
                    "gt_b_max": round(float(gt_b.max()), 3) if len(gt_b) else None,
                    "non_mono_b": int(np.sum(np.diff(gt_b) < -1e-6)) if len(gt_b) > 1 else 0,
                    "onset_coverage": round(len(set(np.round(gt_b, 4)) & set(np.round(uniq_b, 4))) / max(len(uniq_b), 1), 4),
                    "reused_npz": True,
                }
            continue
        t0 = time.time()
        gt_t, gt_b, st = extract_gt_one(pid, cat[pid], score_cache, matcher)
        np.savez(out_p, gt_t=gt_t, gt_b=gt_b)
        st["split"] = "dev" if pid in set(split["dev"]) else "test"
        existing_stats[key] = st
        # Keep score_cache tiny and reclaim memory after each piece
        if len(score_cache) > 2 or cat[pid]["dataset"] == "chopin_cleaned":
            score_cache.clear()
            gc.collect()
        if idx % 10 == 0 or cat[pid]["dataset"] in ("chopin_cleaned", "benetos2012"):
            print(f"[{idx:3d}/{len(pids)}] {key:48s} gt={len(gt_t):4d} cov={st['onset_coverage']:.3f} dt={time.time()-t0:.1f}s", flush=True)
        stats_path.write_text(json.dumps(existing_stats, indent=1))

    stats_path.write_text(json.dumps(existing_stats, indent=1))
    print(f"gt({only_split or 'all'}) done: {len(existing_stats)} entries saved to {stats_path}", flush=True)


def _patch_load_musicxml_fallback():
    """Allow Matchmaker to load Liszt HR6 where ignore_invisible_objects=True hits partitura Rest bug."""
    orig = pt.load_musicxml

    def wrapped(filename, *args, **kwargs):
        try:
            return orig(filename, *args, **kwargs)
        except AttributeError:
            kw2 = dict(kwargs)
            kw2["ignore_invisible_objects"] = False
            return orig(filename, *args, **kw2)

    pt.load_musicxml = wrapped


def build_cache_dev():
    """Run Dannenberg follower ONLY on split_new.json['dev'] and write experiments/cache/new_dannenberg/<key>.npz."""
    from matchmaker import Matchmaker
    from amt_replay_valid import write_midi

    _patch_load_musicxml_fallback()
    CACHE_DEV.mkdir(parents=True, exist_ok=True)
    split = json.loads(SPLIT_PATH.read_text())
    dev_pids = list(split["dev"])
    test_keys = {p.replace("/", "__") for p in split["test"]}
    cat = load_catalog()

    done = 0
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        for idx, pid in enumerate(dev_pids, 1):
            key = pid.replace("/", "__")
            assert key not in test_keys, f"REFUSING to run follower on test key {key}!"
            out_p = CACHE_DEV / f"{key}.npz"
            if out_p.exists():
                done += 1
                continue
            notes_p = NOTES_L5_OUT / f"{key}.json"
            gt_p = CACHE_GT / f"{key}.npz"
            if not notes_p.exists():
                print(f"  WAIT missing notes: {notes_p}", flush=True)
                continue
            if not gt_p.exists():
                print(f"  WAIT missing gt: {gt_p}", flush=True)
                continue
            row = cat[pid]
            sp, _ = resolve_score_path(row)
            notes = json.loads(notes_p.read_text())["notes"]
            midi = tmp / f"{key}.mid"
            write_midi(notes, LATENCY, midi)
            t0 = time.time()
            mm = Matchmaker(
                score_file=str(sp),
                performance_file=str(midi),
                input_type="midi",
                method="dannenberg",
                wait=False,
                unfold_score=True,
            )
            list(mm.run(verbose=False))
            t_ev, b_ev = (np.asarray(x, float) for x in mm.score_follower.alignment_path)
            onsets = np.unique(np.asarray(mm.score_follower.score_positions, float))
            gt = np.load(gt_p)
            heard = np.array([[max(on + LATENCY, 0.0), p] for on, p, *_ in notes], float) if notes else np.zeros((0, 2), float)
            np.savez(
                out_p,
                t_ev=t_ev,
                b_ev=b_ev,
                composer=str(row["composer"]),
                dataset=str(row["dataset"]),
                onsets=onsets,
                gt_t=np.asarray(gt["gt_t"], float),
                gt_b=np.asarray(gt["gt_b"], float),
                heard=heard,
            )
            midi.unlink(missing_ok=True)
            del mm
            gc.collect()
            done += 1
            print(f"[dev {idx:2d}/{len(dev_pids)}] {key:48s} t_ev={len(t_ev):4d} gt={len(gt['gt_t']):4d} dt={time.time()-t0:.1f}s", flush=True)
    print(f"cache_dev done: {done}/{len(dev_pids)} in {CACHE_DEV}", flush=True)


def build_cache_test_inputs():
    """Save test inputs ONLY (onsets, gt_t, gt_b, heard, composer, dataset) — NEVER runs any follower!"""
    CACHE_TEST_IN.mkdir(parents=True, exist_ok=True)
    split = json.loads(SPLIT_PATH.read_text())
    test_pids = list(split["test"])
    cat = load_catalog()
    done = 0
    for pid in test_pids:
        key = pid.replace("/", "__")
        out_p = CACHE_TEST_IN / f"{key}.npz"
        if out_p.exists():
            done += 1
            continue
        notes_p = NOTES_L5_OUT / f"{key}.json"
        gt_p = CACHE_GT / f"{key}.npz"
        sc_p = CACHE_SCORE / f"{key}.npz"
        if not (notes_p.exists() and gt_p.exists() and sc_p.exists()):
            print(f"  WAIT missing input for test {key}", flush=True)
            continue
        row = cat[pid]
        notes = json.loads(notes_p.read_text())["notes"]
        gt = np.load(gt_p)
        sc = np.load(sc_p)
        onsets = np.unique(np.asarray(sc["onset"], float))
        heard = np.array([[max(on + LATENCY, 0.0), p] for on, p, *_ in notes], float) if notes else np.zeros((0, 2), float)
        np.savez(
            out_p,
            composer=str(row["composer"]),
            dataset=str(row["dataset"]),
            onsets=onsets,
            gt_t=np.asarray(gt["gt_t"], float),
            gt_b=np.asarray(gt["gt_b"], float),
            heard=heard,
        )
        done += 1
    print(f"cache_test_inputs done: {done}/{len(test_pids)} in {CACHE_TEST_IN}", flush=True)


def verify_all():
    """Verify cache completeness, schema, dev-only isolation, and offset_bad diagnostics (NEVER runs follower on test)."""
    split = json.loads(SPLIT_PATH.read_text())
    dev_keys = {p.replace("/", "__") for p in split["dev"]}
    test_keys = {p.replace("/", "__") for p in split["test"]}
    assert not (dev_keys & test_keys), "dev/test overlap!"

    dd_keys = {p.stem for p in CACHE_DEV.glob("*.npz")}
    assert not (dd_keys & test_keys), "LEAK: test key found in new_dannenberg!"
    print(f"Completeness check (dev={len(dev_keys)}, test={len(test_keys)}):")
    print(f"  act_L5:       dev={sum((NOTES_L5_ACT / f'{k}.npz').exists() for k in dev_keys)}/{len(dev_keys)}  test={sum((NOTES_L5_ACT / f'{k}.npz').exists() for k in test_keys)}/{len(test_keys)}")
    print(f"  out_L5:       dev={sum((NOTES_L5_OUT / f'{k}.json').exists() for k in dev_keys)}/{len(dev_keys)}  test={sum((NOTES_L5_OUT / f'{k}.json').exists() for k in test_keys)}/{len(test_keys)}")
    print(f"  score:        dev={sum((CACHE_SCORE / f'{k}.npz').exists() for k in dev_keys)}/{len(dev_keys)}  test={sum((CACHE_SCORE / f'{k}.npz').exists() for k in test_keys)}/{len(test_keys)}")
    print(f"  new_gt:       dev={sum((CACHE_GT / f'{k}.npz').exists() for k in dev_keys)}/{len(dev_keys)}  test={sum((CACHE_GT / f'{k}.npz').exists() for k in test_keys)}/{len(test_keys)}")
    print(f"  new_dannenb:  dev={len(dd_keys & dev_keys)}/{len(dev_keys)}  test_leak={len(dd_keys & test_keys)}")
    print(f"  new_test_in:  test={sum((CACHE_TEST_IN / f'{k}.npz').exists() for k in test_keys)}/{len(test_keys)}")

    # Check dev_dannenberg schema + offset_bad + fastpred/asst_c2_final compatibility (dev ONLY!)
    req_fields = {"t_ev", "b_ev", "composer", "onsets", "gt_t", "gt_b", "heard"}
    by_ds = {}
    bad_offset = []
    for k in sorted(dd_keys):
        d = dict(np.load(CACHE_DEV / f"{k}.npz"))
        assert req_fields.issubset(d.keys()), f"{k} missing {req_fields - set(d.keys())}"
        ds = str(d.get("dataset", k.split("__")[0]))
        i = np.searchsorted(d["t_ev"], d["gt_t"], side="right") - 1
        s = d["b_ev"][np.clip(i, 0, None)] - d["gt_b"]
        q1, med, q3 = np.quantile(s, [0.25, 0.5, 0.75])
        mae = float(np.mean(np.abs(s)))
        is_bad = bool(med > 0.5 and (q3 - q1) < 0.15)
        if is_bad:
            bad_offset.append((k, round(float(med), 3), round(float(q3 - q1), 3)))
        by_ds.setdefault(ds, []).append((k, mae, float(med), float(q3 - q1)))
    print("\nDev raw Dannenberg diagnostics (median signed error, IQR, MAE):")
    for ds, vals in sorted(by_ds.items()):
        maes = [v[1] for v in vals]
        meds = [v[2] for v in vals]
        print(f"  {ds:16s} n={len(vals):2d}  median_MAE={np.median(maes):.3f}  mean_MAE={np.mean(maes):.3f}  median_signed={np.median(meds):+.3f}")
    print(f"offset_bad count: {len(bad_offset)}")
    for b in bad_offset:
        print("  offset_bad:", b)


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "scores"
    if cmd == "scores":
        build_scores()
    elif cmd == "gt":
        build_gt(sys.argv[2] if len(sys.argv) > 2 else None)
    elif cmd == "cache_dev":
        build_cache_dev()
    elif cmd == "cache_test_inputs":
        build_cache_test_inputs()
    elif cmd == "verify":
        verify_all()
    else:
        raise SystemExit(f"Unknown command: {cmd}")
