"""Current submission method (Assistant B tracker + reporter, 120 ms) vs Assistant C baseline on SYNTHETIC DEV recordings only.

Copied and adapted from experiments/team/newdata_eval.py (original untouched).
Single-process sequential execution (respects max 1 extra worker, nice +15, < 2 GB).
Every metric produced by this script is SYNTHETIC (rendered from (n)ASAP MIDI).

Usage:
  nice -n 15 .venv-bench/bin/python experiments/team/asst_c_synth_eval.py
"""
import argparse
import csv
import gc
import json
import resource
import sys
import time
from collections import defaultdict
from pathlib import Path

sys.path[:0] = [str(Path(__file__).parent), str(Path(__file__).parent.parent)]
import numpy as np
import asst_b2_tracker as C
import asst_c2_final as N
from fastpred import eval_path

C.LAT = 0.12
ROOT = Path(__file__).resolve().parents[2]
EXT = ROOT / "external_data"
RUNS = EXT / "_runs"
ACT_DIR = RUNS / "synth_L5" / "act"
OUT_DIR = RUNS / "synth_L5" / "out"
GT_DIR = ROOT / "experiments" / "cache" / "synth_gt"
RESULTS_JSON = Path(__file__).parent / "asst_c_synth_eval_results.json"


def load_synth_dev():
    """Load the 352 synthetic DEV items from synth_dev_audio_{0,1}.json and verify DEV-only."""
    items = []
    for idx in (0, 1):
        items.extend(json.loads((RUNS / f"synth_dev_audio_{idx}.json").read_text()))
    assert len(items) == 352, f"Expected 352 synth dev items, got {len(items)}"

    by_key = {}
    with open(EXT / "synth" / "pairs.csv") as f:
        for r in csv.DictReader(f):
            k = "synth__" + r["piece_id"].replace("/", "__")
            by_key[k] = r

    rows = []
    for it in items:
        k = it["key"]
        r = dict(by_key[k])
        assert r["split"] == "dev", f"REFUSING non-dev key {k} (split={r['split']})"
        assert r["audio_type"] == "SYNTHESIZED", f"Non-synthesized row: {k}"
        r["key"] = k
        r["composer"] = r["wav"].split("/")[2]
        rows.append(r)
    return rows


def madmom_gt_offset_ms(key, gt_t):
    """Median (madmom_note_onset - nearest_gt_t) in ms for notes within 50 ms."""
    out_p = OUT_DIR / f"{key}.json"
    if not out_p.exists() or len(gt_t) == 0:
        return None
    notes = json.loads(out_p.read_text()).get("notes", [])
    if not notes:
        return None
    mad_t = np.array([n[0] for n in notes], dtype=float)
    idx = np.searchsorted(gt_t, mad_t)
    i1 = np.clip(idx, 0, len(gt_t) - 1)
    i2 = np.clip(idx - 1, 0, len(gt_t) - 1)
    d1 = mad_t - gt_t[i1]
    d2 = mad_t - gt_t[i2]
    diff = np.where(np.abs(d1) < np.abs(d2), d1, d2)
    close = diff[np.abs(diff) < 0.05]
    return round(float(np.median(close) * 1000.0), 2) if len(close) >= 10 else None


def job(row):
    key = row["key"]
    g = np.load(GT_DIR / f"{key}.npz")
    c = {"gt_t": g["gt_t"], "gt_b": g["gt_b"]}
    act = np.load(ACT_DIR / f"{key}.npz")["onset"].astype(np.float32)
    on, P, O = N.load_score_events(key)
    e_new = eval_path(*C.report(C.track(act, on, P, O), on, 0.10, 0.30), c)
    t, b = N.ceil_cap_hold(N.track_piece(act, on, P, O))
    e_old = eval_path(t + (0.12 - 0.146), b, c)  # same 120 ms clock for the baseline
    off_ms = madmom_gt_offset_ms(key, c["gt_t"])
    return key, e_new, e_old, off_ms


def summarize(group_rows, errs_new, errs_old):
    a = np.concatenate(errs_new)
    b = np.concatenate(errs_old)
    piece_new = np.array([float(x.mean()) for x in errs_new])
    piece_old = np.array([float(x.mean()) for x in errs_old])
    return {
        "n_pieces": len(group_rows),
        "n_gt_pts": int(len(a)),
        "asst_c_pooled": round(float(b.mean()), 4),
        "current_pooled": round(float(a.mean()), 4),
        "delta_pooled": round(float(a.mean() - b.mean()), 4),
        "asst_c_acc01": round(float((b <= 0.1).mean()), 4),
        "current_acc01": round(float((a <= 0.1).mean()), 4),
        "asst_c_acc025": round(float((b <= 0.25).mean()), 4),
        "current_acc025": round(float((a <= 0.25).mean()), 4),
        "asst_c_acc05": round(float((b <= 0.5).mean()), 4),
        "current_acc05": round(float((a <= 0.5).mean()), 4),
        "asst_c_piece_med": round(float(np.median(piece_old)), 4),
        "current_piece_med": round(float(np.median(piece_new)), 4),
        "asst_c_piece_p90": round(float(np.quantile(piece_old, 0.90)), 4),
        "current_piece_p90": round(float(np.quantile(piece_new, 0.90)), 4),
        "asst_c_gt1b": int(np.sum(piece_old > 1.0)),
        "current_gt1b": int(np.sum(piece_new > 1.0)),
    }


def print_table(title, bucket_map):
    print(f"\n=== {title} (SYNTHETIC DEV, 120 ms clock) ===")
    print(
        f"{'Group':22s} {'n':>4s} {'pts':>7s} | {'asst_c':>7s} {'curr':>7s} {'diff':>8s} | "
        f"{'n@0.1':>6s} {'c@0.1':>6s} | {'med_n':>6s} {'med_c':>6s} | {'>1b n/c':>7s}"
    )
    print("-" * 102)
    out = {}
    for name in sorted(bucket_map.keys()):
        rows, en, eo = bucket_map[name]
        s = summarize(rows, en, eo)
        out[name] = s
        print(
            f"{name:22s} {s['n_pieces']:4d} {s['n_gt_pts']:7d} | "
            f"{s['asst_c_pooled']:7.4f} {s['current_pooled']:7.4f} {s['delta_pooled']:+8.4f} | "
            f"{s['asst_c_acc01']:6.3f} {s['current_acc01']:6.3f} | "
            f"{s['asst_c_piece_med']:6.4f} {s['current_piece_med']:6.4f} | "
            f"{s['asst_c_gt1b']:3d}/{s['current_gt1b']:<3d}"
        )
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--partial", action="store_true", help="Allow running before all 352 activations exist")
    ap.add_argument("--save", type=str, default=str(RESULTS_JSON), help="Path to write JSON summary")
    args = ap.parse_args()

    t0 = time.time()
    all_rows = load_synth_dev()
    ready = [r for r in all_rows if (ACT_DIR / f"{r['key']}.npz").exists()]
    missing = [r["key"] for r in all_rows if not (ACT_DIR / f"{r['key']}.npz").exists()]

    print(f"SYNTHETIC DEV evaluation: {len(ready)}/{len(all_rows)} activations ready", flush=True)
    if missing and not args.partial:
        raise SystemExit(f"ERROR: {len(missing)} activations still missing (pass --partial to preview).")

    by_all = defaultdict(lambda: ([], [], []))
    by_piano = defaultdict(lambda: ([], [], []))
    by_room = defaultdict(lambda: ([], [], []))
    by_cell = defaultdict(lambda: ([], [], []))
    by_comp = defaultdict(lambda: ([], [], []))
    by_flag = defaultdict(lambda: ([], [], []))
    per_piece = []

    for idx, r in enumerate(ready, 1):
        key, e_new, e_old, off_ms = job(r)
        for bucket, label in (
            (by_all, "ALL"),
            (by_piano, r["piano"]),
            (by_room, r["room"]),
            (by_cell, f"{r['piano']}__{r['room']}"),
            (by_comp, r["composer"]),
            (by_flag, "flagged_eval_valid" if r["flags"] else "unflagged"),
        ):
            bucket[label][0].append(r)
            bucket[label][1].append(e_new)
            bucket[label][2].append(e_old)

        per_piece.append({
            "key": key,
            "piece_id": r["piece_id"],
            "piano": r["piano"],
            "room": r["room"],
            "composer": r["composer"],
            "flags": r["flags"],
            "n_gt_pts": int(len(e_new)),
            "current_mae": round(float(e_new.mean()), 4),
            "asst_c_mae": round(float(e_old.mean()), 4),
            "current_acc01": round(float((e_new <= 0.1).mean()), 4),
            "asst_c_acc01": round(float((e_old <= 0.1).mean()), 4),
            "current_med": round(float(np.median(e_new)), 4),
            "asst_c_med": round(float(np.median(e_old)), 4),
            "mad_minus_gt_ms": off_ms,
        })
        if idx % 50 == 0 or idx == len(ready):
            rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 * 1024)
            print(f"  evaluated {idx:3d}/{len(ready)} ({time.time()-t0:.1f}s, maxrss={rss_mb:.0f}MB)", flush=True)
            gc.collect()

    s_all = print_table("OVERALL", by_all)
    s_piano = print_table("PER PIANO", by_piano)
    s_room = print_table("PER ROOM", by_room)
    s_cell = print_table("PER PIANO x ROOM", by_cell)
    s_comp = print_table("PER COMPOSER", by_comp)
    s_flag = print_table("BY OVERLAP FLAG", by_flag)

    # Madmom-vs-GT offset summary per piano & room
    print("\n=== MADMOM-VS-GT TIMING OFFSET CHECK (SYNTHETIC DEV, ms) ===")
    for dim in ("piano", "room"):
        grp = defaultdict(list)
        for p in per_piece:
            if p["mad_minus_gt_ms"] is not None:
                grp[p[dim]].append(p["mad_minus_gt_ms"])
        for k, vals in sorted(grp.items()):
            print(f"  {dim:5s} {k:18s} n={len(vals):3d}  med={np.median(vals):+6.2f} ms  iqr={np.quantile(vals,0.75)-np.quantile(vals,0.25):5.2f} ms")

    worst_curr = sorted(per_piece, key=lambda x: x["current_mae"], reverse=True)[:15]
    worst_asst_c = sorted(per_piece, key=lambda x: x["asst_c_mae"], reverse=True)[:10]
    print("\n=== WORST 15 CURRENT (SYNTHETIC DEV) ===")
    for w in worst_curr:
        print(
            f"  curr={w['current_mae']:7.3f}  asst_c={w['asst_c_mae']:7.3f}  c@0.1={w['current_acc01']:.3f}  "
            f"med={w['current_med']:.3f}  {w['piano']:16s} {w['room']:15s} {w['key']}"
        )

    payload = {
        "synthetic": True,
        "split": "dev",
        "clock_latency_s": C.LAT,
        "n_evaluated": len(ready),
        "n_expected": len(all_rows),
        "elapsed_s": round(time.time() - t0, 2),
        "maxrss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 * 1024), 1),
        "overall": s_all,
        "by_piano": s_piano,
        "by_room": s_room,
        "by_piano_room": s_cell,
        "by_composer": s_comp,
        "by_flag": s_flag,
        "worst_current": worst_curr,
        "worst_asst_c": worst_asst_c,
        "per_piece": per_piece,
    }
    Path(args.save).write_text(json.dumps(payload, indent=1))
    print(f"\nSaved full SYNTHETIC results to {args.save}")


if __name__ == "__main__":
    main()
