"""One-command FINAL sealed test evaluation (refuses to run without --i-am-the-final-run).

Evaluates the FROZEN method vs the previous method baseline on the three sealed test sets:
  1. external_data/_runs/split.json "test"     (101 real nASAP/MAESTRO recordings)
  2. external_data/_runs/split_new.json "test" ( 90 real recordings across 4 datasets)
  3. external_data/synth/pairs.csv split=test  ( 66 SYNTHESIZED recordings)
Benchmark eval fold is NEVER touched.

Methods (both at live clock LAT = 0.12 s, with pre-registered tracker-free label offsets
from team/label_offsets_test.json):
  - FROZEN method (v5): asst_c_vtrack2.track + asst_c_online.Report2Online(w_geom=.65, geom_tau=2.5) (fed frame by frame at 50 Hz)
  - Previous method: asst_b2_tracker.track + asst_b2_tracker.report(lead=0.10, cap=0.30)

Metrics (official benchmark definitions):
  - Pooled mean beat error (score beats, pooled across all GT notes)
  - acc@0.1 (share of GT notes with |error| <= 0.1 score beats)
  - Tracked share (official verify_tracking.check_tracking: 30 s onset-wise sliding window
    median <= 1.0 musical beat using score_meter_map / musical_beat_factors)

Usage:
  # Verification on 2 DEV pieces ONLY (never touches sealed tests or team/RESULTS.md):
  nice -n 10 ../.venv-bench/bin/python team/sealed_run.py --dev-smoke

  # Final one-shot sealed test evaluation (appends one table to team/RESULTS.md):
  nice -n 10 ../.venv-bench/bin/python team/sealed_run.py --i-am-the-final-run
"""
import argparse
import csv
import datetime
import gc
import json
import os
import resource
import sys
import time
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BENCH = ROOT / "code" / "matchmaker_benchmark"
for p in (Path(__file__).parent, ROOT / "experiments", BENCH, BENCH / "matchmaker_eval"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import numpy as np
import asst_b2_tracker as C
import asst_c_vtrack2 as V2  # frozen v5 tracker (= submission si_online.py)
import asst_c2_final as N
import asst_c_online as NO
from fastpred import eval_path
from verify_tracking import TRACKING_THRESHOLDS, check_tracking, musical_beat_factors

LAT = 0.12
C.LAT = LAT
FPS = 50.0

EXT = ROOT / "external_data"
RUNS = EXT / "_runs"
CACHE = ROOT / "experiments" / "cache"
RESULTS_MD = Path(__file__).with_name("RESULTS.md")
SEALED_JSON = Path(__file__).with_name("sealed_run_results.json")
OFFSETS_TEST_JSON = Path(__file__).with_name("label_offsets_test.json")
OFFSETS_DEV_JSON = Path(__file__).with_name("label_offsets.json")


def run_report2_online_frame_by_frame(ks, on):
    """Feed tracker output `ks` frame by frame into asst_c_online.Report2Online (50 Hz)."""
    rep = NO.Report2Online(on, w_geom=0.65, geom_tau=2.5)  # frozen v5 reporter (= submission solution.py)
    n_frames = len(ks)
    t = np.empty(n_frames + 1, dtype=np.float64)
    b = np.empty(n_frames + 1, dtype=np.float64)
    t[0] = 0.0
    b[0] = float(on[0]) if len(on) else 0.0
    t[1:] = np.arange(n_frames, dtype=np.float64) / FPS + LAT
    push = rep.push
    pos = rep.position
    for f, k in enumerate(ks.tolist()):
        push(k)
        b[f + 1] = pos()
    return t, b


def compute_tracked(t, b, gt_t, gt_b, meter):
    """Official audio tracking criterion (30 s onset-wise median <= 1.0 musical beat)."""
    t_wp = t
    if len(gt_t) and float(gt_t.min()) < float(t[0]):
        # Tiny negative gt_t can occur after constant label-offset shift (e.g. -2 ms quantization);
        # initial follower state b[0] holds for t <= 0, matching fastpred.eval_path.
        t_wp = t.copy()
        t_wp[0] = float(gt_t.min())
    wp = np.column_stack([t_wp, b])
    gt = np.column_stack([gt_t, gt_b])
    factors = musical_beat_factors(gt_b, meter)
    res = check_tracking(
        wp,
        gt,
        segment_duration=30.0,
        threshold=TRACKING_THRESHOLDS["audio"],
        beat_factors=factors,
    )
    return bool(res["tracked"]), float(res["max_deviation"])


def eval_one(item):
    """Evaluate one piece with both frozen (Report2Online) and previous (C.report 0.10/0.30)."""
    C.LAT = LAT
    key = item["key"]
    with np.load(item["act_path"]) as f:
        act = f["onset"].astype(np.float32)
    on, P, O = N.load_score_events(key)

    with np.load(item["gt_path"]) as gt_npz:
        gt_t = np.asarray(gt_npz["gt_t"], dtype=np.float64) + float(item["label_offset"])
        gt_b = np.asarray(gt_npz["gt_b"], dtype=np.float64)
    c = {"gt_t": gt_t, "gt_b": gt_b}

    meter = item["meter"]
    if meter is None:
        meter = json.loads(Path(item["meter_path"]).read_text())

    ks = C.track(act, on, P, O)

    # 1. FROZEN method v5: asst_c_vtrack2.track + Report2Online(w_geom .65, geom_tau 2.5) frame-by-frame
    t_froz, b_froz = run_report2_online_frame_by_frame(V2.track(act, on, P, O), on)
    err_froz = eval_path(t_froz, b_froz, c)
    tr_froz, maxdev_froz = compute_tracked(t_froz, b_froz, gt_t, gt_b, meter)

    # 2. Previous method baseline: asst_b2_tracker.report(lead=0.10, cap=0.30)
    t_prev, b_prev = C.report(ks, on, 0.10, 0.30)
    err_prev = eval_path(t_prev, b_prev, c)
    tr_prev, maxdev_prev = compute_tracked(t_prev, b_prev, gt_t, gt_b, meter)

    del act, ks, t_froz, b_froz, t_prev, b_prev
    return {
        "key": key,
        "set_name": item["set_name"],
        "dataset": item["dataset"],
        "subgroup": item.get("subgroup", ""),
        "n_gt": int(len(gt_b)),
        "label_offset": float(item["label_offset"]),
        "err_froz": err_froz,
        "err_prev": err_prev,
        "tr_froz": tr_froz,
        "tr_prev": tr_prev,
        "maxdev_froz": maxdev_froz,
        "maxdev_prev": maxdev_prev,
    }


def load_sealed_items():
    """Assemble all 257 sealed test items (split.json 101 + split_new.json 90 + synth 66)."""
    assert OFFSETS_TEST_JSON.exists(), f"Missing {OFFSETS_TEST_JSON} (run label_offsets_test.py first)"
    offsets = json.loads(OFFSETS_TEST_JSON.read_text())

    # Safety check: benchmark eval fold must never overlap
    eval_list_p = ROOT / "notes" / "eval_fold_pieces.txt"
    eval_ids = set()
    if eval_list_p.exists():
        eval_ids = {ln.strip() for ln in eval_list_p.read_text().splitlines() if ln.strip()}

    items = []

    # Set 1: split.json "test" (101 real nASAP/MAESTRO recordings)
    s1 = json.loads((RUNS / "split.json").read_text())["test"]
    assert len(s1) == 101, f"Expected 101 split.json test recs, got {len(s1)}"
    for pid in s1:
        assert pid not in eval_ids, f"Eval fold leak detected: {pid}"
        k = pid.replace("/", "__")
        items.append({
            "key": k,
            "set_name": "split_test",
            "dataset": "nasap_asap",
            "subgroup": "real",
            "act_path": str(RUNS / "notes_L5" / "act" / f"{k}.npz"),
            "gt_path": str(CACHE / "ext_test_gt" / f"{k}.npz"),
            "meter_path": str(CACHE / "meter" / f"{k}.json"),
            "meter": None,
            "label_offset": float(offsets[k]),
        })

    # Set 2: split_new.json "test" (90 real recordings across 4 datasets)
    s2 = json.loads((RUNS / "split_new.json").read_text())["test"]
    assert len(s2) == 90, f"Expected 90 split_new.json test recs, got {len(s2)}"
    ds_map = {"cc": "chopin_cleaned", "jiang2023": "jiang2023", "kraisler": "kraisler", "benetos2012": "benetos2012"}
    for pid in s2:
        assert pid not in eval_ids, f"Eval fold leak detected: {pid}"
        k = pid.replace("/", "__")
        ds = ds_map[pid.split("/")[0]]
        items.append({
            "key": k,
            "set_name": "split_new_test",
            "dataset": ds,
            "subgroup": "real",
            "act_path": str(RUNS / "notes_L5" / "act" / f"{k}.npz"),
            "gt_path": str(CACHE / "new_gt" / f"{k}.npz"),
            "meter_path": str(CACHE / "meter" / f"{k}.json"),
            "meter": None,
            "label_offset": float(offsets[k]),
        })

    # Set 3: synth test (66 SYNTHESIZED recordings)
    s3 = [r for r in csv.DictReader(open(EXT / "synth" / "pairs.csv")) if r["split"] == "test"]
    assert len(s3) == 66, f"Expected 66 synth test recs, got {len(s3)}"
    for r in s3:
        assert r["audio_type"] == "SYNTHESIZED"
        assert r["piece_id"] not in eval_ids, f"Eval fold leak detected: {r['piece_id']}"
        k = "synth__" + r["piece_id"].replace("/", "__")
        rob = "robust" if r["robust_note_alignment"] in ("1", "1.0", "True") else "non_robust"
        items.append({
            "key": k,
            "set_name": "synth_test",
            "dataset": f"synth_{r['piano']}",
            "subgroup": rob,
            "act_path": str(RUNS / "synth_L5" / "act" / f"{k}.npz"),
            "gt_path": str(CACHE / "synth_gt" / f"{k}.npz"),
            "meter_path": str(CACHE / "meter" / f"{k}.json"),
            "meter": None,
            "label_offset": float(offsets[k]),
        })

    assert len(items) == 257
    # Pre-flight verify every required cache file exists before running anything
    for it in items:
        assert Path(it["act_path"]).exists(), f"Missing act: {it['act_path']}"
        assert Path(it["gt_path"]).exists(), f"Missing gt: {it['gt_path']}"
        assert Path(it["meter_path"]).exists(), f"Missing meter: {it['meter_path']}"
        assert (CACHE / "score" / f"{it['key']}.npz").exists(), f"Missing score: {it['key']}"
    return items


def load_dev_smoke_items():
    """Load 2 clean DEV pieces ONLY (asserted disjoint from all sealed tests) for smoke testing."""
    import partitura as pt
    from dev import dev_sets
    from verify_tracking import score_meter_map

    # Verify disjointness from all sealed splits
    sealed_keys = set()
    sealed_keys |= {p.replace("/", "__") for p in json.loads((RUNS / "split.json").read_text())["test"]}
    sealed_keys |= {p.replace("/", "__") for p in json.loads((RUNS / "split_new.json").read_text())["test"]}
    with open(EXT / "synth" / "pairs.csv") as f:
        sealed_keys |= {"synth__" + r["piece_id"].replace("/", "__") for r in csv.DictReader(f) if r["split"] == "test"}

    fa, fb, _, _ = dev_sets()
    all_dev = sorted(list(fa.items()) + list(fb.items()))
    nasap = {r["piece_id"].replace("/", "__"): r for r in csv.DictReader(open(EXT / "nasap_selected.csv"))}
    offsets = json.loads(OFFSETS_DEV_JSON.read_text()) if OFFSETS_DEV_JSON.exists() else {}

    # Pick 2 short/medium dev pieces with existing L5 activations and score caches
    picked = []
    for k, _ in all_dev:
        assert k not in sealed_keys, f"LEAK: {k} in sealed keys"
        act_p = RUNS / "notes_L5" / "act" / f"{k}.npz"
        gt_p = CACHE / "dev_dannenberg" / f"{k}.npz"
        sc_p = CACHE / "score" / f"{k}.npz"
        if not (act_p.exists() and gt_p.exists() and sc_p.exists()):
            continue
        # Prefer Bach Fugue / Prelude (compact XML, fast smoke test)
        if "Fugue" in k or "Prelude" in k:
            xml_p = EXT / "nasap" / nasap[k]["xml_score"]
            score = pt.load_musicxml(str(xml_p), ignore_invisible_objects=True, force_note_ids="keep")
            part = pt.score.merge_parts(pt.score.unfold_part_maximal(score, ignore_leaps=False).parts)
            meter = score_meter_map(part)
            picked.append({
                "key": k,
                "set_name": "dev_smoke",
                "dataset": "dev_nasap_asap",
                "subgroup": "dev",
                "act_path": str(act_p),
                "gt_path": str(gt_p),
                "meter_path": "",
                "meter": meter,
                "label_offset": float(offsets.get(k, 0.0)),
            })
            if len(picked) == 2:
                break
    assert len(picked) == 2, f"Expected 2 dev smoke pieces, found {len(picked)}"
    return picked


def agg_stats(rows):
    n = len(rows)
    ef = np.concatenate([r["err_froz"] for r in rows])
    ep = np.concatenate([r["err_prev"] for r in rows])
    tr_f = sum(1 for r in rows if r["tr_froz"])
    tr_p = sum(1 for r in rows if r["tr_prev"])
    return {
        "n": n,
        "notes": int(len(ef)),
        "prev_mean": float(ep.mean()),
        "froz_mean": float(ef.mean()),
        "prev_acc01": float((ep <= 0.1).mean()),
        "froz_acc01": float((ef <= 0.1).mean()),
        "prev_tr": tr_p,
        "froz_tr": tr_f,
        "prev_tr_share": tr_p / max(n, 1),
        "froz_tr_share": tr_f / max(n, 1),
    }


def build_summary_rows(results, smoke=False):
    """Build ordered (label, stats) rows per set and per dataset."""
    out = []
    if smoke:
        out.append(("dev_smoke (2 DEV pieces)", agg_stats(results)))
        for r in results:
            out.append((f"  piece: {r['key']}", agg_stats([r])))
        return out

    by_set = defaultdict(list)
    by_ds_new = defaultdict(list)
    by_ds_synth = defaultdict(list)
    for r in results:
        by_set[r["set_name"]].append(r)
        if r["set_name"] == "split_new_test":
            by_ds_new[r["dataset"]].append(r)
        elif r["set_name"] == "synth_test":
            by_ds_synth[r["dataset"]].append(r)

    # Set 1: split.json test (101 real nASAP)
    out.append(("split.json test (real, nASAP)", agg_stats(by_set["split_test"])))

    # Set 2: split_new.json test (90 real, 4 datasets)
    out.append(("split_new.json test (real, ALL)", agg_stats(by_set["split_new_test"])))
    for ds in ("chopin_cleaned", "jiang2023", "kraisler", "benetos2012"):
        if by_ds_new[ds]:
            out.append((f"  {ds}", agg_stats(by_ds_new[ds])))

    # Real test pooled (191)
    real_all = by_set["split_test"] + by_set["split_new_test"]
    out.append(("ALL REAL SEALED (split + split_new)", agg_stats(real_all)))

    # Set 3: synthetic test (66 SYNTHESIZED)
    synth_all = by_set["synth_test"]
    out.append(("synth test (SYNTHESIZED, ALL)", agg_stats(synth_all)))
    synth_rob = [r for r in synth_all if r["subgroup"] == "robust"]
    if synth_rob and len(synth_rob) < len(synth_all):
        out.append(("  synth robust_alignment=1", agg_stats(synth_rob)))
    for ds in sorted(by_ds_synth):
        out.append((f"  {ds}", agg_stats(by_ds_synth[ds])))
    return out


def format_console_table(rows):
    lines = []
    hdr = (
        f"{'Set / Dataset':37s} {'n':>4s} {'notes':>7s} | "
        f"{'Prev mean':>9s} {'Froz mean':>9s} {'Delta':>7s} | "
        f"{'Prev@0.1':>8s} {'Froz@0.1':>8s} | "
        f"{'Prev tracked':>14s} {'Froz tracked':>14s}"
    )
    lines.append(hdr)
    lines.append("-" * len(hdr))
    for label, s in rows:
        delta = (s["froz_mean"] / s["prev_mean"] - 1.0) if s["prev_mean"] > 0 else 0.0
        pt = f"{s['prev_tr']}/{s['n']} ({s['prev_tr_share']:.1%})"
        ft = f"{s['froz_tr']}/{s['n']} ({s['froz_tr_share']:.1%})"
        lines.append(
            f"{label:37s} {s['n']:4d} {s['notes']:7d} | "
            f"{s['prev_mean']:9.4f} {s['froz_mean']:9.4f} {delta:+6.1%} | "
            f"{s['prev_acc01']:8.3f} {s['froz_acc01']:8.3f} | "
            f"{pt:>14s} {ft:>14s}"
        )
    return "\n".join(lines)


def format_markdown_section(rows):
    ts = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")
    lines = [
        "",
        f"## Sealed Test Results ({ts}) — FROZEN method vs Previous method (`team/sealed_run.py`)",
        "Frozen method: `asst_b2_tracker.track` (LAT 0.12 s) + `asst_c_online.Report2Online` (fed frame by frame, 50 Hz).  ",
        "Previous method: `asst_b2_tracker.track` + `asst_b2_tracker.report(lead=0.10, cap=0.30)` (LAT 0.12 s).  ",
        "Label offsets: pre-registered tracker-free `team/label_offsets_test.json`. Tracked = official 30 s window median <= 1.0 musical beat.",
        "",
        "| Set / Dataset | n | Notes | Prev mean_b | **Frozen mean_b** | Rel Δ | Prev acc@0.1 | **Frozen acc@0.1** | Prev tracked | **Frozen tracked** |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for label, s in rows:
        delta = (s["froz_mean"] / s["prev_mean"] - 1.0) if s["prev_mean"] > 0 else 0.0
        bold = not label.startswith("  ")
        lbl = f"**{label}**" if bold else f"`{label.strip()}`"
        fm = f"**{s['froz_mean']:.4f}**" if bold else f"{s['froz_mean']:.4f}"
        fa = f"**{s['froz_acc01']:.3f}**" if bold else f"{s['froz_acc01']:.3f}"
        pt = f"{s['prev_tr']}/{s['n']} ({s['prev_tr_share']:.1%})"
        ft = f"{s['froz_tr']}/{s['n']} ({s['froz_tr_share']:.1%})"
        ft_str = f"**{ft}**" if bold else ft
        lines.append(
            f"| {lbl} | {s['n']} | {s['notes']:,} | {s['prev_mean']:.4f} | {fm} | {delta:+.1%} | "
            f"{s['prev_acc01']:.3f} | {fa} | {pt} | {ft_str} |"
        )
    lines.append("")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description="Frozen one-shot sealed test runner.")
    ap.add_argument(
        "--i-am-the-final-run",
        action="store_true",
        help="Required safety lock to run the 3 sealed tests and append to team/RESULTS.md.",
    )
    ap.add_argument(
        "--dev-smoke",
        action="store_true",
        help="Test the full pipeline on 2 DEV pieces only (never touches sealed tests or team/RESULTS.md).",
    )
    ap.add_argument(
        "--workers",
        type=int,
        default=2,
        help="Parallel worker count (max 2 to respect resource limits; default 2).",
    )
    args = ap.parse_args()

    if args.i_am_the_final_run and args.dev_smoke:
        raise SystemExit("REFUSED: --i-am-the-final-run and --dev-smoke are mutually exclusive.")
    if not args.i_am_the_final_run and not args.dev_smoke:
        raise SystemExit(
            "REFUSED: sealed tests are locked. Pass --i-am-the-final-run for the ONE final run, "
            "or --dev-smoke to test on 2 DEV pieces only."
        )

    workers = max(1, min(int(args.workers), 2))
    t0 = time.time()

    if args.dev_smoke:
        print("=== DEV SMOKE TEST (2 DEV pieces only; sealed tests & RESULTS.md untouched) ===", flush=True)
        items = load_dev_smoke_items()
    else:
        print("=== FINAL SEALED TEST RUN (257 recordings across 3 sealed sets) ===", flush=True)
        items = load_sealed_items()

    if workers == 1:
        results = [eval_one(it) for it in items]
    else:
        with Pool(workers, maxtasksperchild=20) as pool:
            results = []
            for idx, r in enumerate(pool.imap_unordered(eval_one, items), 1):
                results.append(r)
                if idx % 25 == 0 or idx == len(items):
                    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 * 1024)
                    print(f"  progress {idx:3d}/{len(items)} ({time.time() - t0:.1f}s, main_rss={rss:.0f}MB)", flush=True)
        # Preserve deterministic ordering by key
        order = {it["key"]: i for i, it in enumerate(items)}
        results.sort(key=lambda r: order[r["key"]])

    gc.collect()
    summary_rows = build_summary_rows(results, smoke=args.dev_smoke)
    print("\n" + format_console_table(summary_rows) + "\n", flush=True)
    md_section = format_markdown_section(summary_rows)

    rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 * 1024)
    print(f"Finished {len(results)} recordings in {time.time() - t0:.1f}s (maxrss={rss_mb:.0f}MB).", flush=True)

    if args.dev_smoke:
        print("\n--- Preview of Markdown table (NOT appended in --dev-smoke mode) ---")
        print(md_section)
        return

    # Append ONE table to team/RESULTS.md and persist per-piece audit JSON
    with open(RESULTS_MD, "a", encoding="utf-8") as f:
        f.write(md_section)
    print(f"Appended sealed results table to {RESULTS_MD}", flush=True)

    audit = {
        "timestamp": datetime.datetime.now().isoformat(timespec="seconds"),
        "lat_s": LAT,
        "n_total": len(results),
        "summary": [{**s, "label": lbl} for lbl, s in summary_rows],
        "per_piece": [
            {
                "key": r["key"],
                "set_name": r["set_name"],
                "dataset": r["dataset"],
                "subgroup": r["subgroup"],
                "n_gt": r["n_gt"],
                "label_offset": r["label_offset"],
                "prev_mean": round(float(r["err_prev"].mean()), 5),
                "froz_mean": round(float(r["err_froz"].mean()), 5),
                "prev_acc01": round(float((r["err_prev"] <= 0.1).mean()), 5),
                "froz_acc01": round(float((r["err_froz"] <= 0.1).mean()), 5),
                "prev_tracked": r["tr_prev"],
                "froz_tracked": r["tr_froz"],
                "prev_maxdev": round(r["maxdev_prev"], 4),
                "froz_maxdev": round(r["maxdev_froz"], 4),
            }
            for r in results
        ],
    }
    SEALED_JSON.write_text(json.dumps(audit, indent=1))
    print(f"Saved per-piece audit to {SEALED_JSON}", flush=True)


if __name__ == "__main__":
    main()
