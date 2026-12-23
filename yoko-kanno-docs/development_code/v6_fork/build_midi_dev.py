"""Build standardized MIDI dev sets matching exact dev A / dev B / new dev splits (Track B).

Outputs:
  - experiments/cache/midi_dev/gt/<key>.npz         (gt_t, gt_b on exact performance MIDI clock)
  - experiments/cache/midi_dev/meter/<key>.json     (static score meter map for official check_tracking)
  - experiments/cache/midi_dev/benetos_perf/<key>.mid (merged correct+fa performance MIDI for benetos2012)
  - experiments/v6_fork/midi_dev_manifest.json      (unified manifest reusable by Track A & Track B)
"""
import csv
import gc
import json
import os
import sys
import time
import warnings
import zlib
from collections import defaultdict
from pathlib import Path

warnings.filterwarnings("ignore")
sys.setrecursionlimit(max(sys.getrecursionlimit(), 20000))

EXP_DIR = Path(__file__).resolve().parents[1]
ROOT = EXP_DIR.parent
EXT = ROOT / "external_data"
BENCH = ROOT / "code" / "matchmaker_benchmark"

for p in (EXP_DIR / "team", EXP_DIR, BENCH, BENCH / "matchmaker_eval"):
    s = str(p)
    if s not in sys.path:
        sys.path.insert(0, s)

import mido
import numpy as np
import partitura as pt
import pretty_midi
from matchmaker.utils.eval import resolve_gt
from verify_tracking import (
    POSITION_ERROR_UNIT,
    TRACKING_ERROR_UNIT,
    denominator_notes_per_beat,
    score_meter_map,
)
import ceiling as K
from dev import dev_sets

OUT_CACHE = EXP_DIR / "cache" / "midi_dev"
MANIFEST_PATH = EXP_DIR / "v6_fork" / "midi_dev_manifest.json"


def load_unfolded_part(score_path: Path):
    ext = score_path.suffix.lower()
    if ext in (".musicxml", ".xml", ".mxl"):
        try:
            sc = pt.load_musicxml(str(score_path), ignore_invisible_objects=True, force_note_ids="keep")
        except AttributeError:
            sc = pt.load_musicxml(str(score_path), ignore_invisible_objects=False, force_note_ids="keep")
    else:
        sc = pt.load_score(str(score_path))
    try:
        unf = pt.score.unfold_part_maximal(sc, ignore_leaps=False)
        part = pt.score.merge_parts(unf.parts)
    except Exception:
        part = pt.score.merge_parts(sc.parts)
    return part


def safe_meter(part):
    try:
        return score_meter_map(part)
    except ValueError as e:
        from partitura.score import TimeSignature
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


def estimate_bpm(gt_t, gt_b):
    """Estimate piece performance BPM from GT (matching benchmark estimated_bpm convention)."""
    if len(gt_t) < 2:
        return 120.0
    dt = float(gt_t[-1] - gt_t[0])
    db = float(gt_b[-1] - gt_b[0])
    if dt <= 0.5 or db <= 0.5:
        return 120.0
    bpm = 60.0 * db / dt
    return round(float(np.clip(bpm, 30.0, 260.0)), 1)


def merge_benetos_midi(correct_p: Path, fa_p: Path, out_p: Path):
    """Merge Benetos 2012 correct + false-alarm MIDI notes losslessly in native mido ticks."""
    out_p.parent.mkdir(parents=True, exist_ok=True)
    mc = mido.MidiFile(str(correct_p))
    tpb = mc.ticks_per_beat
    meta_events = []
    chan_events = []

    def _collect(mf: mido.MidiFile, include_meta: bool):
        assert mf.ticks_per_beat == tpb, f"TPB mismatch: {mf.ticks_per_beat} != {tpb}"
        for ti, tr in enumerate(mf.tracks):
            abs_tick = 0
            for idx, msg in enumerate(tr):
                abs_tick += msg.time
                if msg.is_meta:
                    if include_meta and msg.type != "end_of_track":
                        meta_events.append((abs_tick, ti, idx, msg.copy(time=0)))
                else:
                    # Order note_off before note_on at identical tick
                    is_on = 1 if (msg.type == "note_on" and msg.velocity > 0) else 0
                    chan_events.append((abs_tick, is_on, ti, idx, msg.copy(time=0)))

    _collect(mc, include_meta=True)
    if fa_p.exists():
        mf = mido.MidiFile(str(fa_p))
        _collect(mf, include_meta=False)

    meta_events.sort(key=lambda x: (x[0], x[1], x[2]))
    chan_events.sort(key=lambda x: (x[0], x[1], x[2], x[3]))

    out_mid = mido.MidiFile(type=1, ticks_per_beat=tpb)
    tr_meta = mido.MidiTrack()
    prev = 0
    for abs_tick, _, _, msg in meta_events:
        tr_meta.append(msg.copy(time=abs_tick - prev))
        prev = abs_tick
    tr_meta.append(mido.MetaMessage("end_of_track", time=0))
    out_mid.tracks.append(tr_meta)

    tr_notes = mido.MidiTrack()
    prev = 0
    for abs_tick, _, _, _, msg in chan_events:
        tr_notes.append(msg.copy(time=abs_tick - prev))
        prev = abs_tick
    tr_notes.append(mido.MetaMessage("end_of_track", time=0))
    out_mid.tracks.append(tr_notes)

    out_mid.save(str(out_p))
    return out_p


def extract_mido_note_on_times(midi_path: Path) -> np.ndarray:
    """Exact Matchmaker float64 note-on timestamps via midi_messages_from_performance."""
    from matchmaker.utils.symbolic import midi_messages_from_performance
    msgs, times = midi_messages_from_performance(perf=str(midi_path))
    ts = [float(t) for m, t in zip(msgs, times) if getattr(m, "type", "other") == "note_on" and getattr(m, "velocity", 0) > 0]
    return np.sort(np.asarray(ts, dtype=np.float64))


def snap_gt_to_mido_clock(gt_t: np.ndarray, midi_path: Path, max_tol_s: float = 1e-4) -> tuple[np.ndarray, float]:
    """Restore exact float64 mido event timestamps from float32-rounded GT times.

    partitura's note_array()['onset_sec'] uses float32 (~0.5 ULP up to ~30 us at 450 s),
    whereas matchmaker.utils.symbolic.midi_messages_from_performance reads float64
    ppart.notes['note_on']. Snapping within max_tol_s recovers exact float64 identity.
    """
    gt_t = np.asarray(gt_t, dtype=np.float64)
    if len(gt_t) == 0:
        return gt_t, 0.0
    t_u = np.unique(extract_mido_note_on_times(midi_path))
    idx = np.searchsorted(t_u, gt_t, side="left")
    ir = np.clip(idx, 0, len(t_u) - 1)
    il = np.clip(idx - 1, 0, len(t_u) - 1)
    dr = np.abs(t_u[ir] - gt_t)
    dl = np.abs(t_u[il] - gt_t)
    use_l = dl <= dr
    nearest = np.where(use_l, t_u[il], t_u[ir])
    err = np.where(use_l, dl, dr)
    max_err = float(err.max())
    assert max_err <= max_tol_s, (
        f"GT snap error {max_err*1e6:.2f} us exceeds tolerance {max_tol_s*1e6:.1f} us for {midi_path}"
    )
    return nearest, max_err


def midi_onset_med_err_ms(midi_path: Path, gt_t: np.ndarray) -> float:
    mts = extract_mido_note_on_times(midi_path)
    if len(mts) == 0 or len(gt_t) == 0:
        return 999.0
    j = np.clip(np.searchsorted(mts, gt_t), 0, len(mts) - 1)
    j0 = np.clip(j - 1, 0, len(mts) - 1)
    return round(float(np.median(np.minimum(np.abs(mts[j] - gt_t), np.abs(mts[j0] - gt_t)))) * 1000.0, 4)


def main():
    t0 = time.time()
    (OUT_CACHE / "gt").mkdir(parents=True, exist_ok=True)
    (OUT_CACHE / "meter").mkdir(parents=True, exist_ok=True)
    (OUT_CACHE / "benetos_perf").mkdir(parents=True, exist_ok=True)

    ga = json.loads((EXP_DIR / "team" / "gt_audit_all.json").read_text())
    FA, FB, _, dropped_bad = dev_sets()
    nd = K.new_dev()

    # Exact new_even / new_odd composition split (matching team/asst_b3_eval.py)
    new_names = {}
    for folder in ("chopin_cleaned", "jiang2023", "kraisler", "benetos2012"):
        with (EXT / folder / "pairs.csv").open() as f:
            for row in csv.DictReader(f):
                pid = row["id"] if folder == "chopin_cleaned" else f"{folder}/{row['id']}"
                key = pid.replace("/", "__")
                if key in nd:
                    new_names[key] = row["piece"].removesuffix("_no_repeat").removesuffix("_repeat")

    entries = []
    # 1. dev A (146) and dev B (122) from nASAP
    nasap = {r["piece_id"].replace("/", "__"): r for r in csv.DictReader((EXT / "nasap_selected.csv").open())}
    by_xml = defaultdict(list)
    for split_name, D in [("dev_A", FA), ("dev_B", FB)]:
        for k in sorted(D):
            r = nasap[k]
            xml_p = EXT / "nasap" / r["xml_score"]
            by_xml[str(xml_p)].append((split_name, k, r))

    for xml_str, grp in sorted(by_xml.items()):
        xml_p = Path(xml_str)
        part = load_unfolded_part(xml_p)
        na = part.note_array()
        meter = safe_meter(part)
        for split_name, k, r in grp:
            mid_p = EXT / "nasap" / r["midi_performance"]
            mat_p = EXT / "nasap" / r["match_file"]
            assert mid_p.exists() and mat_p.exists(), f"Missing {k}"
            gt_t, gt_b = resolve_gt(str(mat_p), na, performance=str(mid_p))
            gt_t = np.asarray(gt_t, dtype=np.float64)
            gt_b = np.asarray(gt_b, dtype=np.float64)
            gt_out = OUT_CACHE / "gt" / f"{k}.npz"
            m_out = OUT_CACHE / "meter" / f"{k}.json"
            np.savez(gt_out, gt_t=gt_t, gt_b=gt_b)
            m_out.write_text(json.dumps(meter, indent=1))
            verdict = ga.get(k, {}).get("verdict", "UNKNOWN")
            entries.append({
                "key": k,
                "split": split_name,
                "dataset": "nasap",
                "composer": r["composer"],
                "composition": k.rsplit("__", 1)[0],
                "midi_path": str(mid_p),
                "score_path": str(xml_p),
                "match_path": str(mat_p),
                "gt_path": str(gt_out),
                "meter_path": str(m_out),
                "n_gt": int(len(gt_t)),
                "duration_s": round(float(gt_t.max() - gt_t.min()), 2) if len(gt_t) else 0.0,
                "performance_tempo": estimate_bpm(gt_t, gt_b),
                "midi_gt_med_err_ms": midi_onset_med_err_ms(mid_p, gt_t),
                "gt_audit_verdict": verdict,
            })
        del part, na
        gc.collect()

    # 2. new_dev MIDI recordings (chopin_cleaned 32, kraisler 10, benetos2012 3; jiang2023 41 have no MIDI)
    # 2a. chopin_cleaned
    cc_by_xml = defaultdict(list)
    for r in csv.DictReader((EXT / "chopin_cleaned/pairs.csv").open()):
        k = r["id"].replace("/", "__")
        if k not in nd:
            continue
        sp = EXT / r["score"]
        if not sp.exists() and (sp.parent / "xml.xml").exists():
            sp = sp.parent / "xml.xml"
        cc_by_xml[str(sp)].append((k, r))

    for sp_str, grp in sorted(cc_by_xml.items()):
        sp = Path(sp_str)
        part = load_unfolded_part(sp)
        meter = safe_meter(part)
        for k, r in grp:
            perf = r["id"].rsplit("/", 1)[1]
            mid_p = sp.parent / f"{perf}.mid"
            assert mid_p.exists(), f"Missing cc mid: {mid_p}"
            shift = float(r.get("cc_minus_audio_s", 0.0))
            gt_t_raw = np.asarray(nd[k]["gt_t"], dtype=np.float64) + shift
            gt_t, snap_err_s = snap_gt_to_mido_clock(gt_t_raw, mid_p, max_tol_s=1e-4)
            gt_b = np.asarray(nd[k]["gt_b"], dtype=np.float64)
            gt_out = OUT_CACHE / "gt" / f"{k}.npz"
            m_out = OUT_CACHE / "meter" / f"{k}.json"
            np.savez(gt_out, gt_t=gt_t, gt_b=gt_b)
            m_out.write_text(json.dumps(meter, indent=1))
            sub_sp = "new_odd" if (zlib.crc32(new_names[k].encode()) % 2 == 1) else "new_even"
            verdict = ga.get(k, {}).get("verdict", "UNKNOWN")
            entries.append({
                "key": k,
                "split": sub_sp,
                "dataset": "chopin_cleaned",
                "composer": r["composer"],
                "composition": new_names[k],
                "midi_path": str(mid_p),
                "score_path": str(sp),
                "match_path": None,
                "gt_path": str(gt_out),
                "meter_path": str(m_out),
                "n_gt": int(len(gt_t)),
                "duration_s": round(float(gt_t.max() - gt_t.min()), 2) if len(gt_t) else 0.0,
                "performance_tempo": estimate_bpm(gt_t, gt_b),
                "midi_gt_med_err_ms": midi_onset_med_err_ms(mid_p, gt_t),
                "gt_audit_verdict": verdict,
            })
        del part
        gc.collect()

    # 2b. kraisler
    for r in csv.DictReader((EXT / "kraisler/pairs.csv").open()):
        k = f"kraisler__{r['id']}"
        if k not in nd:
            continue
        sp = EXT / r["score"]
        mid_p = EXT / "kraisler/KRAISLER/performance_midi" / f"{r['id']}_PF.mid"
        mat_p = EXT / "kraisler/KRAISLER/alignment_match" / f"{r['id']}_PF.match"
        assert sp.exists() and mid_p.exists() and mat_p.exists(), f"Missing kraisler files for {k}"
        part = load_unfolded_part(sp)
        na = part.note_array()
        meter = safe_meter(part)
        gt_t, gt_b = resolve_gt(str(mat_p), na, performance=str(mid_p))
        gt_t = np.asarray(gt_t, dtype=np.float64)
        gt_b = np.asarray(gt_b, dtype=np.float64)
        gt_out = OUT_CACHE / "gt" / f"{k}.npz"
        m_out = OUT_CACHE / "meter" / f"{k}.json"
        np.savez(gt_out, gt_t=gt_t, gt_b=gt_b)
        m_out.write_text(json.dumps(meter, indent=1))
        sub_sp = "new_odd" if (zlib.crc32(new_names[k].encode()) % 2 == 1) else "new_even"
        verdict = ga.get(k, {}).get("verdict", "UNKNOWN")
        entries.append({
            "key": k,
            "split": sub_sp,
            "dataset": "kraisler",
            "composer": r["composer"],
            "composition": new_names[k],
            "midi_path": str(mid_p),
            "score_path": str(sp),
            "match_path": str(mat_p),
            "gt_path": str(gt_out),
            "meter_path": str(m_out),
            "n_gt": int(len(gt_t)),
            "duration_s": round(float(gt_t.max() - gt_t.min()), 2) if len(gt_t) else 0.0,
            "performance_tempo": estimate_bpm(gt_t, gt_b),
            "midi_gt_med_err_ms": midi_onset_med_err_ms(mid_p, gt_t),
            "gt_audit_verdict": verdict,
        })
        del part, na
        gc.collect()

    # 2c. benetos2012
    for r in csv.DictReader((EXT / "benetos2012/pairs.csv").open()):
        k = f"benetos2012__{r['id']}"
        if k not in nd:
            continue
        sp = EXT / r["score"]
        corr_p = EXT / "benetos2012/mod" / f"{r['id']}_correct.mid"
        fa_p = EXT / "benetos2012/mod" / f"{r['id']}_fa.mid"
        mid_p = merge_benetos_midi(corr_p, fa_p, OUT_CACHE / "benetos_perf" / f"{k}.mid")
        part = load_unfolded_part(sp)
        meter = safe_meter(part)
        gt_t_raw = np.asarray(nd[k]["gt_t"], dtype=np.float64)
        gt_t, snap_err_s = snap_gt_to_mido_clock(gt_t_raw, mid_p, max_tol_s=1e-4)
        gt_b = np.asarray(nd[k]["gt_b"], dtype=np.float64)
        gt_out = OUT_CACHE / "gt" / f"{k}.npz"
        m_out = OUT_CACHE / "meter" / f"{k}.json"
        np.savez(gt_out, gt_t=gt_t, gt_b=gt_b)
        m_out.write_text(json.dumps(meter, indent=1))
        sub_sp = "new_odd" if (zlib.crc32(new_names[k].encode()) % 2 == 1) else "new_even"
        verdict = ga.get(k, {}).get("verdict", "UNKNOWN")
        entries.append({
            "key": k,
            "split": sub_sp,
            "dataset": "benetos2012",
            "composer": r["composer"],
            "composition": new_names[k],
            "midi_path": str(mid_p),
            "score_path": str(sp),
            "match_path": None,
            "gt_path": str(gt_out),
            "meter_path": str(m_out),
            "n_gt": int(len(gt_t)),
            "duration_s": round(float(gt_t.max() - gt_t.min()), 2) if len(gt_t) else 0.0,
            "performance_tempo": estimate_bpm(gt_t, gt_b),
            "midi_gt_med_err_ms": midi_onset_med_err_ms(mid_p, gt_t),
            "gt_audit_verdict": verdict,
        })
        del part
        gc.collect()

    entries.sort(key=lambda e: (e["split"], e["key"]))
    counts = {}
    for sp in ("dev_A", "dev_B", "new_even", "new_odd"):
        sub = [e for e in entries if e["split"] == sp]
        tr_sub = [e for e in sub if e["gt_audit_verdict"] in ("TRUSTED", "REVIEW")]
        errs = [e["midi_gt_med_err_ms"] for e in sub]
        counts[sp] = {
            "total": len(sub),
            "trusted_or_review": len(tr_sub),
            "bad": len(sub) - len(tr_sub),
            "max_midi_gt_med_err_ms": max(errs) if errs else 0.0,
            "total_gt_notes": sum(e["n_gt"] for e in sub),
        }

    manifest = {
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "notes": (
            "MIDI dev sets matching exact team/dev.py (dev_A=146, dev_B=122) and "
            "K.new_dev() MIDI-available subset (45/86: chopin_cleaned 32, kraisler 10, "
            "benetos2012 3; jiang2023 41 are audio-only with no performance MIDI)."
        ),
        "dropped_offset_bad_nasap": dropped_bad,
        "counts": counts,
        "entries": entries,
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2))
    print(f"Built MIDI dev manifest ({len(entries)} recordings) in {time.time()-t0:.1f}s:")
    for sp, st in counts.items():
        print(f"  {sp:10s}: total={st['total']:3d} (trusted/rev={st['trusted_or_review']:3d}, bad={st['bad']}) "
              f"gt_notes={st['total_gt_notes']:6d} max_midi_gt_med_err={st['max_midi_gt_med_err_ms']:.2f}ms")
    # Print any recording with midi_gt_med_err_ms > 5.0
    high_err = [(e["split"], e["key"], e["midi_gt_med_err_ms"]) for e in entries if e["midi_gt_med_err_ms"] > 5.0]
    print(f"  Recordings with midi_gt_med_err_ms > 5.0ms: {len(high_err)} {high_err[:5]}")


if __name__ == "__main__":
    main()
