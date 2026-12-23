"""Build score caches and GT caches for the 352 SYNTHETIC DEV recordings (robust alignment only).

Inputs (read-only):
  - external_data/_runs/synth_dev_audio_0.json (176 keys)
  - external_data/_runs/synth_dev_audio_1.json (176 keys)
  - external_data/synth/pairs.csv

Outputs (DEV ONLY — never touches any test split):
  - experiments/cache/score/<key>.npz        (onset: float64, pitch: int64; Matchmaker-unfolded)
  - experiments/cache/synth_gt/<key>.npz     (gt_t: float64, gt_b: float64; via resolve_gt)
  - experiments/team/asst_c_synth_gt_stats.json (per-piece audit stats)

Onset-alignment offset:
  0.0 s — during rendering (external_data/synth/render_synth.py), Salamander pre-attack silence
  was already compensated (-12.0 ms) and all 3 OpenAIR room IRs were zero-aligned to the direct
  sound arrival; measured residual onset offsets across all 4 pianos x 3 rooms were -0.6 to +6.0 ms
  (median ~+2.4 ms), matching real MAESTRO/ASAP madmom-vs-GT timing within ~2-3 ms.

Usage (single worker, nice +15, < 2 GB RAM):
  nice -n 15 .venv-bench/bin/python experiments/team/asst_c_synth_build.py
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

EXT = ROOT / "external_data"
RUNS = EXT / "_runs"
CACHE_SCORE = ROOT / "experiments" / "cache" / "score"
CACHE_GT = ROOT / "experiments" / "cache" / "synth_gt"
STATS_PATH = ROOT / "experiments" / "team" / "asst_c_synth_gt_stats.json"

# Rendering already compensated Salamander (-12 ms) and zero-aligned IR direct arrival;
# residual physical attack offset is ~0-4 ms (median ~+2.4 ms), so no extra shift is applied.
ONSET_OFFSET_S = 0.0


def load_dev_items():
    """Load the exact 352 synthetic DEV items from synth_dev_audio_{0,1}.json and verify DEV-only."""
    items = []
    for idx in (0, 1):
        items.extend(json.loads((RUNS / f"synth_dev_audio_{idx}.json").read_text()))
    assert len(items) == 352, f"Expected 352 items, got {len(items)}"
    keys = [it["key"] for it in items]
    assert len(set(keys)) == 352, "Duplicate keys in synth_dev_audio_{0,1}.json"

    by_key = {}
    with open(EXT / "synth" / "pairs.csv") as f:
        for row in csv.DictReader(f):
            k = "synth__" + row["piece_id"].replace("/", "__")
            by_key[k] = row

    rows = []
    for it in items:
        k = it["key"]
        assert k in by_key, f"Key {k} not found in pairs.csv"
        row = dict(by_key[k])
        assert row["split"] == "dev", f"REFUSING non-dev key {k} (split={row['split']})"
        assert row["audio_type"] == "SYNTHESIZED", f"Unexpected audio_type for {k}: {row['audio_type']}"
        assert row["robust_note_alignment"] in ("1", "1.0", "True"), f"Non-robust key {k}"
        row["key"] = k
        row["audio"] = it["audio"]
        rows.append(row)
    return rows


def load_unfolded_score(score_path: Path):
    """Unfold MusicXML identically to Matchmaker.__init__ / experiments/cache_scores.py."""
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
    return na, note


def save_npz_atomic(path: Path, **arrays):
    """Write .npz atomically via a temporary file in the same directory."""
    tmp = path.with_name(f".{path.stem}.tmp.{os.getpid()}.npz")
    np.savez(tmp, **arrays)
    tmp.replace(path)


def rss_mb() -> float:
    # macOS ru_maxrss is in bytes
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 * 1024)


def main():
    t_start = time.time()
    CACHE_SCORE.mkdir(parents=True, exist_ok=True)
    CACHE_GT.mkdir(parents=True, exist_ok=True)

    rows = load_dev_items()
    by_xml = defaultdict(list)
    for r in rows:
        by_xml[r["xml_score"]].append(r)

    print(
        f"Building SYNTHETIC DEV caches: {len(rows)} recordings across {len(by_xml)} unique XML scores "
        f"(offset={ONSET_OFFSET_S*1000:+.1f} ms)",
        flush=True,
    )

    stats = {}
    scores_written = 0
    gts_written = 0
    done_recs = 0

    for g_idx, (xml_rel, group) in enumerate(sorted(by_xml.items()), 1):
        xml_path = EXT / xml_rel
        assert xml_path.exists(), f"Missing XML score: {xml_path}"

        # Check if all files in this XML group already exist and stats are not needed
        need_parse = any(
            not (CACHE_SCORE / f"{r['key']}.npz").exists() or not (CACHE_GT / f"{r['key']}.npz").exists()
            for r in group
        )
        t0 = time.time()
        na, u_note = load_unfolded_score(xml_path)
        onset = na["onset_beat"].astype(float)
        pitch = na["pitch"].astype(int)
        uniq_b = np.unique(onset)
        max_beat_gap = float(np.max(np.diff(uniq_b))) if len(uniq_b) > 1 else 0.0

        for r in group:
            key = r["key"]
            score_out = CACHE_SCORE / f"{key}.npz"
            gt_out = CACHE_GT / f"{key}.npz"

            if not score_out.exists():
                save_npz_atomic(score_out, onset=onset, pitch=pitch)
                scores_written += 1

            if not gt_out.exists():
                match_path = EXT / r["match_file"]
                assert match_path.exists(), f"Missing match file: {match_path}"
                gt_t, gt_b = resolve_gt(str(match_path), na)
                if ONSET_OFFSET_S != 0.0:
                    gt_t = gt_t + ONSET_OFFSET_S
                save_npz_atomic(gt_out, gt_t=gt_t.astype(float), gt_b=gt_b.astype(float))
                gts_written += 1
            else:
                g = np.load(gt_out)
                gt_t = g["gt_t"].astype(float)
                gt_b = g["gt_b"].astype(float)

            cov = len(set(np.round(gt_b, 4)) & set(np.round(uniq_b, 4))) / max(len(uniq_b), 1)
            non_mono_b = int(np.sum(np.diff(gt_b) < -1e-6)) if len(gt_b) > 1 else 0
            non_mono_t = int(np.sum(np.diff(gt_t) < -1e-9)) if len(gt_t) > 1 else 0
            stats[key] = {
                "piece_id": r["piece_id"],
                "piano": r["piano"],
                "room": r["room"],
                "xml_score": xml_rel,
                "duration_s": float(r["duration_s"]),
                "flags": r["flags"],
                "score_notes": int(len(na)),
                "score_onsets": int(len(uniq_b)),
                "score_beat_min": round(float(uniq_b.min()), 4) if len(uniq_b) else None,
                "score_beat_max": round(float(uniq_b.max()), 4) if len(uniq_b) else None,
                "max_score_beat_gap": round(max_beat_gap, 3),
                "gt_pts": int(len(gt_t)),
                "gt_t_min": round(float(gt_t.min()), 3) if len(gt_t) else None,
                "gt_t_max": round(float(gt_t.max()), 3) if len(gt_t) else None,
                "gt_b_min": round(float(gt_b.min()), 4) if len(gt_b) else None,
                "gt_b_max": round(float(gt_b.max()), 4) if len(gt_b) else None,
                "onset_coverage": round(float(cov), 4),
                "non_mono_b": non_mono_b,
                "non_mono_t": non_mono_t,
                "unfold_note": u_note,
                "offset_s": ONSET_OFFSET_S,
            }
            done_recs += 1

        del na, onset, pitch, uniq_b
        gc.collect()

        if g_idx % 10 == 0 or g_idx == len(by_xml) or u_note or max_beat_gap > 30.0:
            print(
                f"[{g_idx:2d}/{len(by_xml)}] {done_recs:3d}/352  xml={xml_rel:55s} "
                f"n={len(group):2d} max_gap={max_beat_gap:5.1f} dt={time.time()-t0:.1f}s "
                f"maxrss={rss_mb():.0f}MB {u_note}",
                flush=True,
            )

    STATS_PATH.write_text(json.dumps(stats, indent=1))

    # Summary audit
    covs = [s["onset_coverage"] for s in stats.values()]
    gt_pts = [s["gt_pts"] for s in stats.values()]
    low_cov = sorted((s["onset_coverage"], k) for k, s in stats.items() if s["onset_coverage"] < 0.80)
    big_gap = sorted(((s["max_score_beat_gap"], k) for k, s in stats.items() if s["max_score_beat_gap"] > 30.0), reverse=True)
    unfold_issues = [(k, s["unfold_note"]) for k, s in stats.items() if s["unfold_note"]]
    zero_gt = [k for k, s in stats.items() if s["gt_pts"] == 0]

    print(
        f"\nDONE in {time.time()-t_start:.1f}s: scores_written={scores_written}, gts_written={gts_written}, "
        f"total={len(stats)}/352, maxrss={rss_mb():.0f}MB",
        flush=True,
    )
    print(
        f"GT pts: total={sum(gt_pts)}, min={min(gt_pts)}, med={int(np.median(gt_pts))}, max={max(gt_pts)}",
        flush=True,
    )
    print(
        f"Onset coverage: min={min(covs):.4f}, p05={np.quantile(covs, 0.05):.4f}, "
        f"med={np.median(covs):.4f}, max={max(covs):.4f}",
        flush=True,
    )
    print(f"zero_gt={len(zero_gt)}, low_cov(<0.80)={len(low_cov)}, big_beat_gap(>30b)={len(big_gap)}, unfold_notes={len(unfold_issues)}", flush=True)
    for c, k in low_cov[:10]:
        print(f"  low_cov: {k} cov={c:.4f} gt={stats[k]['gt_pts']}/{stats[k]['score_onsets']}", flush=True)
    for g, k in big_gap[:10]:
        print(f"  big_gap: {k} max_gap={g:.1f}b", flush=True)
    for k, note in unfold_issues[:10]:
        print(f"  unfold_note: {k} {note}", flush=True)


if __name__ == "__main__":
    main()
