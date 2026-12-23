"""Build pre-registered MIDI sealed test inputs (experiments/sealed2_midi/).

Pre-registration (notes/MAX_PLAN.md, fixed 2026-12-21 13:00):
  - PRIMARY: sealed2 MusicNet recordings (76 TRUSTED; 3 quarantined <60% excluded).
      Performance MIDI stream built losslessly from aligned MusicNet EM MIDI (75/76,
      with same-pitch overlaps resolved so partitura/Matchmaker drops 0 notes) and
      labels.csv (1/76: 2305, no EM). Score MIDI built from sealed2/score/*.npz
      on exact beat grid (verified <=1e-3b round-trip through partitura.load_score).
      GT = exact sealed2/gt/*.npz snapped 0.0us to the performance MIDI clock.
  - SECONDARY: sealed1 nASAP test split (external_data/_runs/split.json["test"],
      101 recordings, all TRUSTED/REVIEW) with real performance MIDI + unfolded MusicXML
      scores + exact resolve_gt() float64 GT.

COMPLIANCE:
  - ZERO follower or reference code is imported or executed.
  - Reads experiments/sealed2/ read-only.
  - Writes manifest.json, SHA256SUMS.txt, and locks folder via chmod -R a-w (done by caller).
"""
import csv
import gc
import hashlib
import json
import shutil
import sys
import time
import warnings
from collections import defaultdict
from pathlib import Path

warnings.filterwarnings("ignore")
sys.setrecursionlimit(max(sys.getrecursionlimit(), 20000))

EXP_DIR = Path(__file__).resolve().parents[1]
ROOT = EXP_DIR.parent
EXT = ROOT / "external_data"
S2_AUDIO = EXP_DIR / "sealed2"
OUT_DIR = EXP_DIR / "sealed2_midi"
BENCH = ROOT / "code" / "matchmaker_benchmark"

for p in (BENCH, BENCH / "matchmaker_eval"):
    s = str(p)
    if s not in sys.path:
        sys.path.insert(0, s)

import mido
import numpy as np
import partitura as pt
import pretty_midi
from matchmaker.utils.eval import resolve_gt
from matchmaker.utils.misc import get_tempo_from_score
from matchmaker.utils.symbolic import midi_messages_from_performance
from verify_tracking import (
    POSITION_ERROR_UNIT,
    TRACKING_ERROR_UNIT,
    denominator_notes_per_beat,
    musical_beat_factors,
    score_meter_map,
)

TPB_PERF = 960
TEMPO_PERF_US = 480000  # 2000 ticks/sec = 0.5 ms
TICKS_PER_SEC = TPB_PERF * 1_000_000 / TEMPO_PERF_US  # 2000.0
TPB_SCORE = 480
TEMPO_SCORE_US = 500000  # 120 BPM neutral score header (never leaks perf tempo)


def bitmasks_from_onset_pitch(onsets: np.ndarray, pitches: np.ndarray):
    """Exact 128-bit pitch bitmasks per unique score onset beat (matches si_midi.score_bitmasks)."""
    on, inv = np.unique(np.asarray(onsets, dtype=np.float64), return_inverse=True)
    M = len(on)
    s_lo = np.zeros(M, dtype=np.uint64)
    s_hi = np.zeros(M, dtype=np.uint64)
    s_sz = np.zeros(M, dtype=np.int32)
    ps = np.asarray(pitches, dtype=np.int64)
    for i in range(len(ps)):
        p = int(ps[i])
        if 0 <= p < 64:
            s_lo[inv[i]] |= np.uint64(1) << np.uint64(p)
        elif 64 <= p < 128:
            s_hi[inv[i]] |= np.uint64(1) << np.uint64(p - 64)
    for m in range(M):
        s_sz[m] = int(bin(int(s_lo[m])).count("1") + bin(int(s_hi[m])).count("1"))
    return on, s_lo, s_hi, s_sz


def extract_mido_note_ons(midi_path: Path):
    msgs, times = midi_messages_from_performance(perf=str(midi_path))
    ps, ts = [], []
    for msg, t in zip(msgs, times):
        if getattr(msg, "type", "other") == "note_on" and getattr(msg, "velocity", 0) > 0:
            ps.append(int(msg.note))
            ts.append(float(t))
    return np.asarray(ps, dtype=np.int32), np.asarray(ts, dtype=np.float64)


def write_clean_perf_midi(notes: list[tuple[float, float, int, int]], out_path: Path):
    """Write non-overlapping-per-pitch MIDI at 2000 ticks/s so partitura drops 0 notes."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    # Quantize to integer ticks, group by pitch to prevent same-pitch overlap
    by_pitch = defaultdict(list)
    for on_s, off_s, pitch, vel in notes:
        t_on = max(0, int(round(on_s * TICKS_PER_SEC)))
        t_off = max(t_on + 20, int(round(off_s * TICKS_PER_SEC)))
        p = int(np.clip(pitch, 0, 127))
        v = max(1, min(127, int(vel)))
        by_pitch[p].append([t_on, t_off, v])

    events = []
    idx = 0
    for p, lst in by_pitch.items():
        lst.sort(key=lambda x: (x[0], x[1]))
        # Deduplicate identical (pitch, t_on) by nudging 2nd onset +1 tick only if needed,
        # and clamp previous note_off <= next note_on so partitura matches every note_on cleanly.
        for i in range(len(lst)):
            if i > 0 and lst[i][0] <= lst[i - 1][0]:
                lst[i][0] = lst[i - 1][0] + 1
                lst[i][1] = max(lst[i][1], lst[i][0] + 10)
        for i in range(len(lst) - 1):
            if lst[i][1] > lst[i + 1][0]:
                lst[i][1] = lst[i + 1][0]
            if lst[i][1] <= lst[i][0]:
                lst[i][1] = lst[i][0] + 1
        for t_on, t_off, v in lst:
            events.append((t_on, 1, p, v, idx))
            events.append((t_off, 0, p, 0, idx))
            idx += 1

    # Order note_off (0) before note_on (1) at identical tick
    events.sort(key=lambda x: (x[0], x[1], x[2], x[4]))

    mf = mido.MidiFile(type=1, ticks_per_beat=TPB_PERF)
    tr_meta = mido.MidiTrack()
    tr_meta.append(mido.MetaMessage("set_tempo", tempo=TEMPO_PERF_US, time=0))
    tr_meta.append(mido.MetaMessage("end_of_track", time=0))
    mf.tracks.append(tr_meta)

    tr = mido.MidiTrack()
    prev = 0
    for tick, is_on, p, v, _ in events:
        dt = tick - prev
        prev = tick
        if is_on:
            tr.append(mido.Message("note_on", note=p, velocity=v, channel=0, time=dt))
        else:
            tr.append(mido.Message("note_off", note=p, velocity=0, channel=0, time=dt))
    tr.append(mido.MetaMessage("end_of_track", time=0))
    mf.tracks.append(tr)
    mf.save(str(out_path))
    return idx


def write_score_midi_from_beats(onsets: np.ndarray, pitches: np.ndarray, out_path: Path):
    """Write a clean 4/4 score MIDI where 1 denominator-beat = TPB_SCORE ticks (120 BPM neutral)."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    min_b = float(np.min(onsets))
    shift_b = -min_b if min_b < 0.0 else 0.0
    by_pitch = defaultdict(list)
    for b, p in zip(onsets, pitches):
        t_on = max(0, int(round((float(b) + shift_b) * TPB_SCORE)))
        t_off = t_on + max(12, TPB_SCORE // 8)
        by_pitch[int(np.clip(int(p), 0, 127))].append([t_on, t_off])

    events = []
    idx = 0
    for p, lst in by_pitch.items():
        lst.sort(key=lambda x: x[0])
        # Collapse exact duplicate (pitch, beat) in score (can't have two identical score notes at same tick)
        dedup = []
        for item in lst:
            if dedup and dedup[-1][0] == item[0]:
                continue
            dedup.append(item)
        for i in range(len(dedup) - 1):
            if dedup[i][1] > dedup[i + 1][0]:
                dedup[i][1] = max(dedup[i][0] + 1, dedup[i + 1][0])
        for t_on, t_off in dedup:
            events.append((t_on, 1, p, 64, idx))
            events.append((t_off, 0, p, 0, idx))
            idx += 1

    events.sort(key=lambda x: (x[0], x[1], x[2], x[4]))
    mf = mido.MidiFile(type=1, ticks_per_beat=TPB_SCORE)
    tr_meta = mido.MidiTrack()
    tr_meta.append(mido.MetaMessage("time_signature", numerator=4, denominator=4, clocks_per_click=24, notated_32nd_notes_per_beat=8, time=0))
    tr_meta.append(mido.MetaMessage("set_tempo", tempo=TEMPO_SCORE_US, time=0))
    # Explicit bar-2 time signature anchors Measure 1 to [0, 4*TPB) and prevents partitura anacrusis shift
    tr_meta.append(mido.MetaMessage("time_signature", numerator=4, denominator=4, clocks_per_click=24, notated_32nd_notes_per_beat=8, time=4 * TPB_SCORE))
    tr_meta.append(mido.MetaMessage("end_of_track", time=0))
    mf.tracks.append(tr_meta)

    tr = mido.MidiTrack()
    prev = 0
    for tick, is_on, p, v, _ in events:
        dt = tick - prev
        prev = tick
        if is_on:
            tr.append(mido.Message("note_on", note=p, velocity=v, channel=0, time=dt))
        else:
            tr.append(mido.Message("note_off", note=p, velocity=0, channel=0, time=dt))
    tr.append(mido.MetaMessage("end_of_track", time=0))
    mf.tracks.append(tr)
    mf.save(str(out_path))
    return shift_b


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


def snap_and_audit(gt_t: np.ndarray, ts: np.ndarray, snap_tol: float = 0.002):
    """Snap gt_t within snap_tol to exact float64 ts, then audit clock lag."""
    t_u = np.unique(ts)
    idx = np.searchsorted(t_u, gt_t, side="left")
    ir = np.clip(idx, 0, len(t_u) - 1)
    il = np.clip(idx - 1, 0, len(t_u) - 1)
    dr = np.abs(t_u[ir] - gt_t)
    dl = np.abs(t_u[il] - gt_t)
    use_l = dl <= dr
    nearest = np.where(use_l, t_u[il], t_u[ir])
    dmin = np.where(use_l, dl, dr)
    snapped = np.where(dmin <= snap_tol, nearest, gt_t)
    # Audit post-snap
    idx2 = np.searchsorted(t_u, snapped, side="left")
    ir2 = np.clip(idx2, 0, len(t_u) - 1)
    il2 = np.clip(idx2 - 1, 0, len(t_u) - 1)
    d2 = np.where(np.abs(snapped - t_u[il2]) <= np.abs(snapped - t_u[ir2]), snapped - t_u[il2], snapped - t_u[ir2])
    n_exact = int((d2 == 0).sum())
    n_neg1ms = int(((d2 < 0) & (d2 >= -1e-3)).sum())
    n_gt2ms = int((np.abs(d2) > 0.002).sum())
    return snapped, n_exact, n_neg1ms, n_gt2ms, float(np.median(dmin) * 1000.0)


def gt_collision_floor(gt_t, gt_b):
    order = np.argsort(gt_t, kind="stable")
    t, b = gt_t[order], gt_b[order]
    err = 0.0
    n_coll = 0
    i = 0
    while i < len(t):
        j = i + 1
        while j < len(t) and t[j] == t[i]:
            j += 1
        if j - i > 1 and np.max(b[i:j]) > np.min(b[i:j]):
            n_coll += j - i
            err += float(np.sum(np.abs(b[i:j] - np.median(b[i:j]))))
        i = j
    return err, n_coll


def build_primary_musicnet():
    """PRIMARY: 76 TRUSTED sealed2 MusicNet recordings (3 quarantined excluded)."""
    s2_man = json.loads((S2_AUDIO / "manifest.json").read_text())
    mn_all = [r for r in s2_man["recordings"] if r["dataset"] == "musicnet"]
    mn_quar = [r for r in mn_all if r.get("quarantined")]
    mn_ok = [r for r in mn_all if not r.get("quarantined")]
    assert len(mn_ok) == 76 and len(mn_quar) == 3, f"Unexpected MusicNet counts: ok={len(mn_ok)} quar={len(mn_quar)}"

    pdir = OUT_DIR / "primary"
    for sub in ("midi", "score_mid", "gt", "meter"):
        (pdir / sub).mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "cache").mkdir(parents=True, exist_ok=True)

    mn_root = EXT / "musicnet"
    entries = []
    arrays = {}
    meta_cache = []
    tot_gt = tot_exact = tot_neg = tot_gt2ms = tot_notes_written = tot_notes_read = 0
    max_score_rt_err = 0.0

    for i, r in enumerate(mn_ok, 1):
        k = r["key"]
        oid = r["orig_id"]
        em_used = bool(r["gt_quality"].get("em_used"))
        sc_npz = np.load(S2_AUDIO / r["files"]["score"])
        sc_on = sc_npz["onset"].astype(np.float64)
        sc_p = sc_npz["pitch"].astype(np.int32)
        gt_npz = np.load(S2_AUDIO / r["files"]["gt"])
        gt_t_orig = gt_npz["gt_t"].astype(np.float64)
        gt_b = gt_npz["gt_b"].astype(np.float64)
        meter = json.loads((S2_AUDIO / r["files"]["meter"]).read_text())

        # Extract aligned note stream
        notes = []
        if em_used:
            em_p = mn_root / "musicnet_em" / f"{oid}.mid"
            assert em_p.exists(), f"Missing musicnet_em/{oid}.mid"
            pm = pretty_midi.PrettyMIDI(str(em_p))
            for inst in pm.instruments:
                for n in inst.notes:
                    notes.append((float(n.start), float(n.end), int(n.pitch), max(1, int(n.velocity))))
            stream_src = f"musicnet_em/{oid}.mid"
        else:
            # 2305: build from labels.csv directly (44.1 kHz samples)
            lp = mn_root / "musicnet" / "train_labels" / f"{oid}.csv"
            if not lp.exists():
                lp = mn_root / "musicnet" / "test_labels" / f"{oid}.csv"
            assert lp.exists(), f"Missing labels csv for {oid}"
            with lp.open() as f:
                for row in csv.DictReader(f):
                    on_s = float(row["start_time"]) / 44100.0
                    off_s = max(on_s + 0.02, float(row["end_time"]) / 44100.0)
                    notes.append((on_s, off_s, int(row["note"]), 64))
            stream_src = str(lp.relative_to(mn_root))

        mid_out = pdir / "midi" / f"{k}.mid"
        n_written = write_clean_perf_midi(notes, mid_out)
        ps, ts = extract_mido_note_ons(mid_out)
        assert len(ps) == n_written, f"Partitura dropped notes on {k}: wrote {n_written}, read {len(ps)}"
        tot_notes_written += n_written
        tot_notes_read += len(ps)

        # Write clean score MIDI + verify round-trip beats through partitura.load_score
        smid_out = pdir / "score_mid" / f"{k}.mid"
        shift_b = write_score_midi_from_beats(sc_on, sc_p, smid_out)
        assert shift_b == 0.0, f"Unexpected negative beat in MusicNet score {k}: {shift_b}"
        # Verify score MIDI round-trip via partitura
        sp_rt = pt.score.merge_parts(pt.load_score(str(smid_out)).parts)
        na_rt = sp_rt.note_array()
        rt_u = np.unique(na_rt["onset_beat"].astype(np.float64))
        orig_u = np.unique(sc_on)
        idx_rt = np.searchsorted(rt_u, orig_u, side="left")
        ir_rt = np.clip(idx_rt, 0, len(rt_u) - 1)
        il_rt = np.clip(idx_rt - 1, 0, len(rt_u) - 1)
        rt_err = float(np.max(np.minimum(np.abs(rt_u[ir_rt] - orig_u), np.abs(rt_u[il_rt] - orig_u))))
        max_score_rt_err = max(max_score_rt_err, rt_err)

        # Snap GT to exact performance MIDI clock & sort stably
        gt_t, n_ex, n_neg, n_gt2, med_snap_ms = snap_and_audit(gt_t_orig, ts, snap_tol=0.002)
        order = np.argsort(gt_t, kind="stable")
        gt_t = gt_t[order]
        gt_b = gt_b[order]
        fac = musical_beat_factors(gt_b, meter)
        ce, cn = gt_collision_floor(gt_t, gt_b)

        gt_out = pdir / "gt" / f"{k}.npz"
        m_out = pdir / "meter" / f"{k}.json"
        np.savez(gt_out, gt_t=gt_t, gt_b=gt_b, factors=fac)
        m_out.write_text(json.dumps(meter, indent=1))

        on, s_lo, s_hi, s_sz = bitmasks_from_onset_pitch(sc_on, sc_p)
        arrays[f"{k}__p"] = ps
        arrays[f"{k}__t"] = ts
        arrays[f"{k}__on"] = on
        arrays[f"{k}__slo"] = s_lo
        arrays[f"{k}__shi"] = s_hi
        arrays[f"{k}__ssz"] = s_sz
        arrays[f"{k}__gtt"] = gt_t
        arrays[f"{k}__gtb"] = gt_b
        arrays[f"{k}__fac"] = fac

        dur_s = round(float(gt_t[-1] - gt_t[0]), 2) if len(gt_t) > 1 else 0.0
        tot_gt += len(gt_t)
        tot_exact += n_ex
        tot_neg += n_neg
        tot_gt2ms += n_gt2

        meta_cache.append({
            "key": k,
            "comp": r["canonical_comp"],
            "split": "sealed2_midi_primary",
            "dataset": "musicnet",
            "composer": r["composer"],
            "bpm": 120.0,
            "verdict": r["gt_audit"]["verdict"],
            "n_notes": int(len(ps)),
            "n_events": int(len(on)),
            "n_gt": int(len(gt_t)),
            "coll_err": ce,
            "coll_n": cn,
        })
        entries.append({
            "key": k,
            "tier": "primary",
            "dataset": "musicnet",
            "orig_id": oid,
            "canonical_comp": r["canonical_comp"],
            "composer": r["composer"],
            "work": r["work"],
            "stream_source": stream_src,
            "em_used": em_used,
            "score_path": str(smid_out.relative_to(OUT_DIR)),
            "midi_path": str(mid_out.relative_to(OUT_DIR)),
            "gt_path": str(gt_out.relative_to(OUT_DIR)),
            "meter_path": str(m_out.relative_to(OUT_DIR)),
            "n_notes": int(len(ps)),
            "n_score_notes": int(len(sc_on)),
            "n_score_events": int(len(on)),
            "n_gt": int(len(gt_t)),
            "duration_s": dur_s,
            "gt_audit_verdict": r["gt_audit"]["verdict"],
            "gt_audit_confirmed": r["gt_audit"]["confirmed"],
            "clock_exact0": n_ex,
            "clock_neg1ms": n_neg,
            "clock_gt2ms": n_gt2,
            "med_snap_ms": round(med_snap_ms, 4),
            "score_rt_max_err_b": round(rt_err, 6),
            "flags": r.get("flags", []),
        })
        if i % 20 == 0 or i == len(mn_ok):
            print(f"  PRIMARY MusicNet {i:2d}/{len(mn_ok)}", flush=True)

    np.savez_compressed(OUT_DIR / "cache" / "primary_cache.npz", **arrays)
    (OUT_DIR / "cache" / "primary_meta.json").write_text(json.dumps(meta_cache, indent=1))

    stats = {
        "n_source_sealed2_musicnet": len(mn_all),
        "n_excluded_quarantined": len(mn_quar),
        "excluded_keys": [r["key"] for r in mn_quar],
        "n_usable": len(entries),
        "unique_comps": len(set(e["canonical_comp"] for e in entries)),
        "total_hours": round(sum(e["duration_s"] for e in entries) / 3600.0, 2),
        "total_notes_written": tot_notes_written,
        "total_notes_read_partitura": tot_notes_read,
        "total_gt": tot_gt,
        "clock_exact0": tot_exact,
        "clock_neg1ms": tot_neg,
        "clock_gt2ms": tot_gt2ms,
        "max_score_rt_err_b": round(max_score_rt_err, 6),
    }
    print("PRIMARY DONE:", stats, flush=True)
    return entries, stats


def build_secondary_nasap():
    """SECONDARY: sealed1 nASAP test split (external_data/_runs/split.json['test'], 101 pcs)."""
    split = json.loads((EXT / "_runs" / "split.json").read_text())
    test_pids = split["test"]
    dev_keys = {p.replace("/", "__") for p in split["dev"]}
    ga = json.loads((EXP_DIR / "team" / "gt_audit_all.json").read_text())
    quar = set(json.loads((EXP_DIR / "team" / "gt_quarantine.json").read_text()).get("keys", []))
    nasap = {r["piece_id"].replace("/", "__"): r for r in csv.DictReader((EXT / "nasap_selected.csv").open())}

    # Check zero overlap with dev_A, dev_B, new_even, new_odd, valid
    dev_man = json.loads((EXP_DIR / "v6_fork" / "midi_dev_manifest.json").read_text())
    dev_man_keys = {e["key"] for e in dev_man["entries"]}
    valid_meta = json.loads((EXP_DIR / "midi" / "cache" / "valid_meta.json").read_text())
    valid_keys = {m["key"] for m in valid_meta}

    sdir = OUT_DIR / "secondary"
    for sub in ("midi", "score_xml", "gt", "meter"):
        (sdir / sub).mkdir(parents=True, exist_ok=True)

    # Group by xml_score to parse each MusicXML only once
    by_xml = defaultdict(list)
    excluded = []
    for pid in test_pids:
        k = pid.replace("/", "__")
        assert k not in dev_keys and k not in dev_man_keys and k not in valid_keys, f"Overlap leak: {k}"
        verdict = ga.get(k, {}).get("verdict", "UNKNOWN")
        if verdict not in ("TRUSTED", "REVIEW") or k in quar:
            excluded.append((k, verdict))
            continue
        r = nasap[k]
        xml_p = EXT / "nasap" / r["xml_score"]
        by_xml[str(xml_p)].append((k, r, verdict))

    entries = []
    arrays = {}
    meta_cache = []
    tot_gt = tot_exact = tot_neg = tot_gt2ms = 0
    xml_copy_map = {}

    done = 0
    total_ok = sum(len(v) for v in by_xml.values())
    for xml_str, grp in sorted(by_xml.items()):
        xml_p = Path(xml_str)
        # Copy score xml into self-contained sealed2_midi/secondary/score_xml/
        rel_xml_name = "__".join(xml_p.relative_to(EXT / "nasap").parts)
        xml_dst = sdir / "score_xml" / rel_xml_name
        if not xml_dst.exists():
            shutil.copy2(xml_p, xml_dst)
        xml_copy_map[xml_str] = xml_dst

        part = load_unfolded_part(xml_p)
        na = part.note_array()
        on, s_lo, s_hi, s_sz = bitmasks_from_onset_pitch(na["onset_beat"], na["pitch"])
        bpm = get_tempo_from_score(part, str(xml_p))
        bpm = float(bpm) if bpm is not None else 120.0
        meter = safe_meter(part)

        for k, r, verdict in grp:
            mid_src = EXT / "nasap" / r["midi_performance"]
            mat_src = EXT / "nasap" / r["match_file"]
            assert mid_src.exists() and mat_src.exists(), f"Missing files for {k}"
            mid_dst = sdir / "midi" / f"{k}.mid"
            shutil.copy2(mid_src, mid_dst)

            gt_t, gt_b = resolve_gt(str(mat_src), na, performance=str(mid_dst))
            gt_t = np.asarray(gt_t, dtype=np.float64)
            gt_b = np.asarray(gt_b, dtype=np.float64)
            ps, ts = extract_mido_note_ons(mid_dst)
            gt_t, n_ex, n_neg, n_gt2, med_snap_ms = snap_and_audit(gt_t, ts, snap_tol=1e-4)
            fac = musical_beat_factors(gt_b, meter)
            ce, cn = gt_collision_floor(gt_t, gt_b)

            gt_out = sdir / "gt" / f"{k}.npz"
            m_out = sdir / "meter" / f"{k}.json"
            np.savez(gt_out, gt_t=gt_t, gt_b=gt_b, factors=fac)
            m_out.write_text(json.dumps(meter, indent=1))

            arrays[f"{k}__p"] = ps
            arrays[f"{k}__t"] = ts
            arrays[f"{k}__on"] = on
            arrays[f"{k}__slo"] = s_lo
            arrays[f"{k}__shi"] = s_hi
            arrays[f"{k}__ssz"] = s_sz
            arrays[f"{k}__gtt"] = gt_t
            arrays[f"{k}__gtb"] = gt_b
            arrays[f"{k}__fac"] = fac

            dur_s = round(float(gt_t[-1] - gt_t[0]), 2) if len(gt_t) > 1 else 0.0
            tot_gt += len(gt_t)
            tot_exact += n_ex
            tot_neg += n_neg
            tot_gt2ms += n_gt2
            comp = k.rsplit("__", 1)[0]

            meta_cache.append({
                "key": k,
                "comp": comp,
                "split": "sealed2_midi_secondary",
                "dataset": "nasap",
                "composer": r["composer"],
                "bpm": bpm,
                "verdict": verdict,
                "n_notes": int(len(ps)),
                "n_events": int(len(on)),
                "n_gt": int(len(gt_t)),
                "coll_err": ce,
                "coll_n": cn,
            })
            entries.append({
                "key": k,
                "tier": "secondary",
                "dataset": "nasap",
                "composer": r["composer"],
                "composition": comp,
                "score_path": str(xml_dst.relative_to(OUT_DIR)),
                "midi_path": str(mid_dst.relative_to(OUT_DIR)),
                "gt_path": str(gt_out.relative_to(OUT_DIR)),
                "meter_path": str(m_out.relative_to(OUT_DIR)),
                "n_notes": int(len(ps)),
                "n_score_notes": int(len(na)),
                "n_score_events": int(len(on)),
                "n_gt": int(len(gt_t)),
                "duration_s": dur_s,
                "bpm": bpm,
                "gt_audit_verdict": verdict,
                "gt_audit_confirmed": ga.get(k, {}).get("confirmed"),
                "clock_exact0": n_ex,
                "clock_neg1ms": n_neg,
                "clock_gt2ms": n_gt2,
                "med_snap_ms": round(med_snap_ms, 4),
            })
            done += 1
            if done % 25 == 0 or done == total_ok:
                print(f"  SECONDARY nASAP {done:3d}/{total_ok}", flush=True)
        del part, na
        gc.collect()

    np.savez_compressed(OUT_DIR / "cache" / "secondary_cache.npz", **arrays)
    (OUT_DIR / "cache" / "secondary_meta.json").write_text(json.dumps(meta_cache, indent=1))

    stats = {
        "n_source_split_test": len(test_pids),
        "n_excluded": len(excluded),
        "excluded_keys": excluded,
        "n_usable": len(entries),
        "n_trusted": sum(1 for e in entries if e["gt_audit_verdict"] == "TRUSTED"),
        "n_review": sum(1 for e in entries if e["gt_audit_verdict"] == "REVIEW"),
        "unique_comps": len(set(e["composition"] for e in entries)),
        "unique_scores": len(xml_copy_map),
        "total_hours": round(sum(e["duration_s"] for e in entries) / 3600.0, 2),
        "total_gt": tot_gt,
        "clock_exact0": tot_exact,
        "clock_neg1ms": tot_neg,
        "clock_gt2ms": tot_gt2ms,
    }
    print("SECONDARY DONE:", stats, flush=True)
    return entries, stats


def write_sha256sums():
    files = sorted(
        p for p in OUT_DIR.rglob("*")
        if p.is_file() and p.name != "SHA256SUMS.txt"
    )
    lines = []
    for p in files:
        h = hashlib.sha256(p.read_bytes()).hexdigest()
        rel = p.relative_to(OUT_DIR).as_posix()
        lines.append(f"{h}  {rel}")
    (OUT_DIR / "SHA256SUMS.txt").write_text("\n".join(lines) + "\n")
    print(f"Wrote SHA256SUMS.txt ({len(lines)} files)", flush=True)
    return len(lines)


def main():
    t0 = time.time()
    assert not OUT_DIR.exists(), f"{OUT_DIR} already exists! Refusing to overwrite sealed directory."
    OUT_DIR.mkdir(parents=True, exist_ok=False)

    p_entries, p_stats = build_primary_musicnet()
    s_entries, s_stats = build_secondary_nasap()

    manifest = {
        "name": "SEALED TEST 2 MIDI (Pre-registered 2026-12-21 13:00 in notes/MAX_PLAN.md)",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "followers_run": 0,
        "primary_summary": p_stats,
        "secondary_summary": s_stats,
        "primary": p_entries,
        "secondary": s_entries,
    }
    (OUT_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2))
    n_files = write_sha256sums()
    print(f"DONE sealed2_midi in {time.time()-t0:.1f}s ({n_files} hashed files)", flush=True)


if __name__ == "__main__":
    main()
