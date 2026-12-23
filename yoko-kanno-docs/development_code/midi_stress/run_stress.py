"""Run si_midi (allow_sub_skip=0) and MIDI reference methods on experiments/midi_stress/ and write report.

Uses exact eval_midi.eval_piece + strict verify_tracking.check_tracking(threshold=0.1).
Supports incremental JSONL resume per method and 1-entry unfolded score cache.
"""
import argparse
import gc
import json
import os
import resource
import signal
import sys
import time
import warnings
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

warnings.filterwarnings("ignore")
sys.setrecursionlimit(max(sys.getrecursionlimit(), 20000))

STRESS_DIR = Path(__file__).resolve().parent
EXP_DIR = STRESS_DIR.parent
ROOT = EXP_DIR.parent
BENCH = ROOT / "code" / "matchmaker_benchmark"

for p in (STRESS_DIR, EXP_DIR / "midi", EXP_DIR / "v6_fork", BENCH, BENCH / "matchmaker_eval"):
    s = str(p)
    if s not in sys.path:
        sys.path.insert(0, s)

import numpy as np
import eval_midi as EM
import si_midi as SM
import loader as SL
import midi_dev_eval as MDE

RUNS_DIR = STRESS_DIR / "runs"
REPORT_MD = EXP_DIR / "v6_fork" / "asst_c_midi_stress.md"

REF_METHODS = [
    "dannenberg",
    "arzt",
    "dixon",
    "SL_OLTW",
    "SLT_OLTW",
    "OTM",
    "OPTM",
    "pthmm",
    "hmm",
    "outerhmm",
]


def run_v2():
    """Run frozen yoko-kanno-midi-v2 across all 12 conditions."""
    import importlib.util
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    v2_path = EXP_DIR / "midi" / "yoko-kanno-midi-v2" / "si_midi_online.py"
    spec = importlib.util.spec_from_file_location("si_midi_v2_frozen", str(v2_path))
    V2 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(V2)

    out_p = RUNS_DIR / "yoko_kanno_midi_v2.jsonl"
    recs = []
    t0 = time.time()
    for cond in SL.CONDITIONS:
        items = SL.load_condition(cond)
        rows = []
        n_jumps = 0
        for it in items:
            cfg = dict(V2.PARAMS)
            cfg["init_tempo"] = float(np.clip(it["bpm"] / 60.0, cfg["v_min"], cfg["v_max"]))
            ks, st = V2.track_events(it["p_arr"], it["t_arr"], it["on"], it["s_lo"], it["s_hi"], it["s_sz"], cfg)
            n_jumps += int(st[10])
            wp_t = it["t_arr"]
            wp_b = it["on"][ks]
            if len(it["on"]) > 1:
                end_hits = np.flatnonzero(ks >= len(it["on"]) - 1)
                if len(end_hits):
                    cut = int(end_hits[0]) + 1
                    wp_t = wp_t[:cut]
                    wp_b = wp_b[:cut]
            r = EM.eval_piece(wp_t, wp_b, it["gt_t"], it["gt_b"], it["factors"], threshold=0.1)
            r["key"] = it["key"]
            r["comp"] = it["comp"]
            r["jumps"] = int(st[10])
            rows.append(r)
            recs.append({
                "trial_id": f"{cond}__{it['key']}",
                "cond": cond,
                "key": it["key"],
                "base_split": it["base_split"],
                "dataset": it["dataset"],
                "status": "ok",
                "error": "",
                "tracked": bool(r["tracked"]),
                "n_gt": int(r["n_gt"]),
                "n_fin": int(r["n_fin"]),
                "sum_ae": float(r["sum_ae"]),
                "n_005": int(r["n_005"]),
                "n_01": int(r["n_01"]),
                "mean_b": round(float(r["sum_ae"] / r["n_fin"]), 5) if r["n_fin"] else None,
                "acc_01": round(float(r["n_01"] / r["n_gt"]), 5) if r["n_gt"] else None,
                "max_deviation": round(float(r["max_dev"]), 5) if np.isfinite(r["max_dev"]) else 9999.0,
                "jumps": int(r["jumps"]),
                "duration_s": it["duration_s"],
            })
        s = EM.summarize(rows)
        print(
            f"  [v2_frozen] {cond:18s}: tracked={s['tracked']:2d}/{s['n']:2d} "
            f"lost_rate={100*(1-s['tracked']/s['n']):5.1f}% mean_b={s['mean_b']:.4f} "
            f"acc01={s['acc01']:.4f} jumps={n_jumps}",
            flush=True,
        )
    out_p.write_text("\n".join(json.dumps(r) for r in recs) + "\n")
    print(f"Wrote {out_p} ({len(recs)} trials) in {time.time()-t0:.1f}s", flush=True)


def run_si_midi():
    """Run current si_midi (dict(SM.PARAMS, allow_sub_skip=0)) across all 12 conditions."""
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    cfg = dict(SM.PARAMS, allow_sub_skip=0)
    out_p = RUNS_DIR / "si_midi_subskip0.jsonl"
    recs = []
    t0 = time.time()
    for cond in SL.CONDITIONS:
        items = SL.load_condition(cond)
        s, rows = EM.run_items(items, params=cfg, use_score_tempo=True, stop_at_end=True)
        for it, r in zip(items, rows):
            recs.append({
                "trial_id": f"{cond}__{it['key']}",
                "cond": cond,
                "key": it["key"],
                "base_split": it["base_split"],
                "dataset": it["dataset"],
                "status": "ok",
                "error": "",
                "tracked": bool(r["tracked"]),
                "n_gt": int(r["n_gt"]),
                "n_fin": int(r["n_fin"]),
                "sum_ae": float(r["sum_ae"]),
                "n_005": int(r["n_005"]),
                "n_01": int(r["n_01"]),
                "mean_b": round(float(r["sum_ae"] / r["n_fin"]), 5) if r["n_fin"] else None,
                "acc_01": round(float(r["n_01"] / r["n_gt"]), 5) if r["n_gt"] else None,
                "max_deviation": round(float(r["max_dev"]), 5) if np.isfinite(r["max_dev"]) else 9999.0,
                "jumps": int(r["jumps"]),
                "duration_s": it["duration_s"],
            })
        print(
            f"  [si_midi] {cond:18s}: tracked={s['tracked']:2d}/{s['n']:2d} "
            f"lost_rate={100*(1-s['tracked']/s['n']):5.1f}% mean_b={s['mean_b']:.4f} "
            f"acc01={s['acc01']:.4f} jumps={s['jumps']}",
            flush=True,
        )
    out_p.write_text("\n".join(json.dumps(r) for r in recs) + "\n")
    print(f"Wrote {out_p} ({len(recs)} trials) in {time.time()-t0:.1f}s", flush=True)


def run_refs(methods: list[str], timeout_s: float = 180.0):
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    manifest = SL.load_manifest()
    trials = list(manifest["trials"])
    # Group by score_path so 1-entry XML cache parses each score only ONCE!
    trials.sort(key=lambda t: (t["score_path"], t["cond"], t["key"]))

    MDE.enable_score_cache(True)
    done_by_m = {}
    fouts = {}
    for m in methods:
        jp = RUNS_DIR / f"{m}.jsonl"
        done = {}
        if jp.exists():
            for line in jp.read_text().splitlines():
                if line.strip():
                    rec = json.loads(line)
                    done[rec["trial_id"]] = rec
        done_by_m[m] = done
        fouts[m] = jp.open("a")

    t_start = time.time()
    n_run = 0
    try:
        for ti, tr in enumerate(trials, 1):
            tid = tr["trial_id"]
            needed = [m for m in methods if tid not in done_by_m[m]]
            if not needed:
                continue
            entry = {
                "key": tr["key"],
                "split": tr["cond"],
                "dataset": tr["dataset"],
                "gt_audit_verdict": "TRUSTED",
                "score_path": tr["score_path"],
                "midi_path": tr["midi_path"],
                "gt_path": tr["gt_path"],
                "meter_path": tr["meter_path"],
                "duration_s": tr["duration_s"],
                "performance_tempo": tr["bpm"],
            }
            for m in needed:
                rec = MDE.run_one_piece(m, entry, timeout_s=timeout_s)
                rec["trial_id"] = tid
                rec["cond"] = tr["cond"]
                rec["base_split"] = tr["base_split"]
                fouts[m].write(json.dumps(rec) + "\n")
                fouts[m].flush()
                done_by_m[m][tid] = rec
                n_run += 1
            if ti % 24 == 0 or ti == len(trials):
                gc.collect()
                print(
                    f"  stress progress {ti:3d}/{len(trials)} (runs={n_run:4d}) "
                    f"dt={time.time()-t_start:6.1f}s rss={MDE.rss_mb():4.0f}MB",
                    flush=True,
                )
    finally:
        for f in fouts.values():
            f.close()
        MDE.enable_score_cache(False)


def write_report():
    manifest = SL.load_manifest()
    all_methods = ["yoko_kanno_midi_v2", "si_midi_subskip0"] + REF_METHODS
    data = {}
    for m in all_methods:
        jp = RUNS_DIR / f"{m}.jsonl"
        if not jp.exists():
            continue
        by_cond = {c: [] for c in SL.CONDITIONS}
        seen = {}
        for line in jp.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                seen[r["trial_id"]] = r
        # Only include methods that completed all 240 trials in main tables
        if len(seen) < manifest["n_trials"]:
            continue
        for r in seen.values():
            if r["cond"] in by_cond:
                by_cond[r["cond"]].append(r)
        data[m] = by_cond

    def agg(rows):
        n = len(rows)
        if n == 0:
            return None
        tr = sum(1 for r in rows if r["tracked"])
        lost_rate = (n - tr) / n
        n_fin = sum(r["n_fin"] for r in rows)
        n_gt = sum(r["n_gt"] for r in rows)
        mb = sum(r["sum_ae"] for r in rows) / n_fin if n_fin else float("inf")
        a01 = sum(r["n_01"] for r in rows) / n_gt if n_gt else 0.0
        tr_rows = [r for r in rows if r["tracked"]]
        tr_fin = sum(r["n_fin"] for r in tr_rows)
        tr_mb = sum(r["sum_ae"] for r in tr_rows) / tr_fin if tr_fin else None
        jumps = sum(r.get("jumps", 0) for r in rows)
        return dict(n=n, tracked=tr, lost=n - tr, lost_rate=lost_rate, mean_b=mb, tr_mean_b=tr_mb, acc01=a01, jumps=jumps)

    present = [m for m in all_methods if m in data]
    lines = []
    lines.append("# MIDI Stress Suite Report (`experiments/midi_stress/`)")
    lines.append("")
    lines.append("**Author:** Assistant C (Track B)  ")
    lines.append(f"**Dataset:** `experiments/midi_stress/` (`{manifest['n_base_pieces']}` TUNE-only base pieces: `8` `valid` + `12` `dev_A`, `{len(SL.CONDITIONS)}` conditions = `{manifest['n_trials']}` trials, fixed seed `{manifest['seed']}`, `0` held-out/eval/sealed pieces, clock audit `{manifest['clock_audit_neg_1ms']}/{manifest['clock_audit_gt_total']}` lagging notes).  ")
    lines.append("**Scoring:** Exact `eval_midi.eval_piece` + strict MIDI lost-piece rule (`verify_tracking.check_tracking(..., threshold=0.1)` in musical beats over 30 s windows).  ")
    lines.append("**Commands:** `experiments/midi_stress/build_stress.py`, `experiments/midi_stress/run_stress.py --si-midi`, `experiments/midi_stress/run_stress.py --refs ...`. Outputs: `experiments/midi_stress/runs/<method>.jsonl`.")
    lines.append("")

    # Overall stress summary (11 perturbed conditions, excluding clean)
    pert_conds = [c for c in SL.CONDITIONS if c != "clean"]
    lines.append("## 1. Overall Summary Across All 11 Perturbed Conditions (220 perturbed trials) vs `clean` (20 trials)")
    lines.append("")
    lines.append("| Method | `clean` Lost Rate | `clean` `mean_b` | **Stress (11 conds) Lost Rate** | **Stress Tracked** | **Stress `mean_b`** | **Stress `acc@0.1`** |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    summary_order = []
    for m in present:
        c_st = agg(data[m]["clean"])
        p_rows = [r for c in pert_conds for r in data[m][c]]
        p_st = agg(p_rows)
        summary_order.append((m, c_st, p_st))
    summary_order.sort(key=lambda x: (x[2]["lost_rate"] if x[2] else 9, x[2]["mean_b"] if x[2] else 999))
    for m, c_st, p_st in summary_order:
        if m == "yoko_kanno_midi_v2":
            label = "**`yoko-kanno-midi-v2` (frozen)**"
        elif m == "si_midi_subskip0":
            label = "`si_midi (allow_sub_skip=0)`"
        else:
            label = f"`{m}`"
        lines.append(
            f"| {label} | {100*c_st['lost_rate']:.1f}% ({c_st['lost']}/{c_st['n']}) | {c_st['mean_b']:.4f} | "
            f"**{100*p_st['lost_rate']:.1f}%** ({p_st['lost']}/{p_st['n']}) | {p_st['tracked']}/{p_st['n']} | "
            f"{p_st['mean_b']:.4f} | {p_st['acc01']:.4f} |"
        )
    lines.append("")

    # Matrix 1: Lost-piece rate (%) per perturbation x method
    ordered_methods = [x[0] for x in summary_order]
    short_hdr = [
        ("v2_frozen" if m == "yoko_kanno_midi_v2" else ("si_midi" if m == "si_midi_subskip0" else m))
        for m in ordered_methods
    ]

    lines.append("## 2. Lost-Piece Rate (%) per Perturbation (strict 0.1-beat 30 s window rule)")
    lines.append("")
    lines.append("| Perturbation | " + " | ".join(f"`{h}`" for h in short_hdr) + " |")
    lines.append("|---|" + "|".join(["---:"] * len(ordered_methods)) + "|")
    for cond in SL.CONDITIONS:
        cells = []
        for m in ordered_methods:
            st = agg(data[m][cond])
            cells.append(f"{100*st['lost_rate']:.0f}% ({st['lost']}/{st['n']})" if st else "—")
        lines.append(f"| `{cond}` | " + " | ".join(cells) + " |")
    lines.append("")

    # Matrix 2: Mean beat error per perturbation x method
    lines.append("## 3. Pooled Mean Beat Error (`mean_b`) per Perturbation")
    lines.append("")
    lines.append("| Perturbation | " + " | ".join(f"`{h}`" for h in short_hdr) + " |")
    lines.append("|---|" + "|".join(["---:"] * len(ordered_methods)) + "|")
    for cond in SL.CONDITIONS:
        cells = []
        for m in ordered_methods:
            st = agg(data[m][cond])
            cells.append(f"{st['mean_b']:.4f}" if st else "—")
        lines.append(f"| `{cond}` | " + " | ".join(cells) + " |")
    lines.append("")

    # Section 4: Detailed frozen v2 & si_midi breakdown (including jumps & lost pieces per perturbation)
    for key_m, heading in [
        ("yoko_kanno_midi_v2", "## 4. Frozen `yoko-kanno-midi-v2` Detailed Stress Diagnosis"),
        ("si_midi_subskip0", "## 5. Baseline `si_midi` (`dict(SM.PARAMS, allow_sub_skip=0)`) Detailed Stress Diagnosis"),
    ]:
        if key_m in data:
            lines.append(heading)
            lines.append("")
            lines.append("| Perturbation | Tracked | Lost Rate | `mean_b` | Tracked `mean_b` | `acc@0.1` | SW Jumps | Lost Pieces |")
            lines.append("|---|---:|---:|---:|---:|---:|---:|---|")
            for cond in SL.CONDITIONS:
                rows = data[key_m][cond]
                st = agg(rows)
                lost_k = sorted(r["key"] for r in rows if not r["tracked"])
                lost_s = ", ".join(f"`{k}`" for k in lost_k[:6]) + (f" (+{len(lost_k)-6})" if len(lost_k) > 6 else "") if lost_k else "—"
                tr_mb_s = f"{st['tr_mean_b']:.4f}" if st["tr_mean_b"] is not None else "—"
                lines.append(
                    f"| `{cond}` | {st['tracked']}/{st['n']} | {100*st['lost_rate']:.1f}% | "
                    f"{st['mean_b']:.4f} | {tr_mb_s} | {st['acc01']:.4f} | {st['jumps']} | {lost_s} |"
                )
            lines.append("")

    REPORT_MD.write_text("\n".join(lines) + "\n")
    print(f"Wrote {REPORT_MD} ({len(lines)} lines)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--v2", action="store_true")
    ap.add_argument("--si-midi", action="store_true")
    ap.add_argument("--refs", nargs="*", default=None)
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--timeout", type=float, default=180.0)
    args = ap.parse_args()

    if args.v2:
        run_v2()
    if args.si_midi:
        run_si_midi()
    if args.refs is not None:
        methods = args.refs if len(args.refs) > 0 else REF_METHODS
        run_refs(methods, timeout_s=args.timeout)
    if args.report:
        write_report()


if __name__ == "__main__":
    main()
