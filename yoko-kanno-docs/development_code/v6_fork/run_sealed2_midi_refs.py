"""Run MIDI reference methods ONCE on the locked experiments/sealed2_midi/ test set.

COMPLIANCE:
  - Runs ONLY built-in Matchmaker MIDI reference methods (NEVER runs our own followers!).
  - Reads experiments/sealed2_midi/ strictly read-only.
  - Scores with the EXACT same eval_midi.eval_piece + verify_tracking.check_tracking(0.1)
    functions used by Assistant D so tables match 1-to-1.
  - Writes per-recording JSONL outputs to experiments/midi_sealed_runs/<tier>_<method>.jsonl
    and summary report to experiments/v6_fork/asst_c_sealed2_midi_refs.md.
  - Single-threaded BLAS, 1-entry XML/score cache, incremental JSONL resume.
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

EXP_DIR = Path(__file__).resolve().parents[1]
ROOT = EXP_DIR.parent
BENCH = ROOT / "code" / "matchmaker_benchmark"
SEALED_DIR = EXP_DIR / "sealed2_midi"
OUT_RUNS = EXP_DIR / "midi_sealed_runs"
REPORT_MD = EXP_DIR / "v6_fork" / "asst_c_sealed2_midi_refs.md"

for p in (EXP_DIR / "midi", EXP_DIR / "v6_fork", BENCH, BENCH / "matchmaker_eval"):
    s = str(p)
    if s not in sys.path:
        sys.path.insert(0, s)

import numpy as np
import midi_dev_eval as MDE

# Strictly allow ONLY built-in Matchmaker reference methods (never our own followers!)
ALLOWED_REF_METHODS = {
    "dannenberg",
    "pthmm",
    "SLT_OLTW",
    "arzt",
    "dixon",
    "OTM",
    "SL_OLTW",
    "OPTM",
    "hmm",
    "outerhmm",
}

CORE_6_METHODS = [
    "dannenberg",
    "pthmm",
    "SLT_OLTW",
    "arzt",
    "dixon",
    "OTM",
]


def load_tier_entries(tier: str) -> list[dict]:
    man = json.loads((SEALED_DIR / "manifest.json").read_text())
    raw = man[tier]
    entries = []
    for r in raw:
        entries.append({
            "key": r["key"],
            "split": tier,
            "dataset": r["dataset"],
            "composer": r.get("composer", "?"),
            "gt_audit_verdict": r.get("gt_audit_verdict", "TRUSTED"),
            "score_path": str(SEALED_DIR / r["score_path"]),
            "midi_path": str(SEALED_DIR / r["midi_path"]),
            "gt_path": str(SEALED_DIR / r["gt_path"]),
            "meter_path": str(SEALED_DIR / r["meter_path"]),
            "duration_s": float(r["duration_s"]),
            "performance_tempo": float(r.get("bpm", 120.0)),
        })
    # Group by score_path for 1-entry XML/score cache locality
    entries.sort(key=lambda e: (e["score_path"], e["key"]))
    return entries


def run_tier(tier: str, methods: list[str], timeout_s: float = 240.0):
    for m in methods:
        assert m in ALLOWED_REF_METHODS, f"Refusing non-reference method on sealed2_midi: {m}"

    OUT_RUNS.mkdir(parents=True, exist_ok=True)
    entries = load_tier_entries(tier)
    print(f"SEALED2 MIDI REFS [{tier}]: {len(entries)} recordings, methods={methods}", flush=True)

    MDE.enable_score_cache(True)
    done_by_m = {}
    fouts = {}
    for m in methods:
        jp = OUT_RUNS / f"{tier}_{m}.jsonl"
        done = {}
        if jp.exists():
            for line in jp.read_text().splitlines():
                if line.strip():
                    rec = json.loads(line)
                    done[rec["key"]] = rec
        done_by_m[m] = done
        fouts[m] = jp.open("a")

    t0 = time.time()
    n_run = 0
    try:
        for pi, entry in enumerate(entries, 1):
            k = entry["key"]
            needed = [m for m in methods if k not in done_by_m[m]]
            if not needed:
                continue
            for m in needed:
                rec = MDE.run_one_piece(m, entry, timeout_s=timeout_s)
                rec["tier"] = tier
                rec["composer"] = entry["composer"]
                fouts[m].write(json.dumps(rec) + "\n")
                fouts[m].flush()
                done_by_m[m][k] = rec
                n_run += 1
            if pi % 15 == 0 or pi == len(entries):
                gc.collect()
                print(
                    f"  [{tier}] {pi:3d}/{len(entries)} (runs={n_run:4d}) "
                    f"dt={time.time()-t0:6.1f}s rss={MDE.rss_mb():4.0f}MB",
                    flush=True,
                )
    finally:
        for f in fouts.values():
            f.close()
        MDE.enable_score_cache(False)

    print(f"\n=== SUMMARY [{tier}] ===", flush=True)
    for m in methods:
        rows = [done_by_m[m][e["key"]] for e in entries if e["key"] in done_by_m[m]]
        sm = MDE.summarize_rows(rows)
        if sm:
            print(
                f"  {m:10s}: tr={sm['n_tracked']:3d}/{sm['n_pieces']:3d} ({sm['tracked_rate']*100:5.1f}%) "
                f"all_b={sm['all_mean_b']} tr_b={sm['tr_mean_b']} acc01={sm['all_acc01']} err={sm['n_err']} rtf={sm['rtf']}",
                flush=True,
            )


def fmt(v, nd=4):
    if v is None:
        return "—"
    return f"{v:.{nd}f}"


def write_report():
    man = json.loads((SEALED_DIR / "manifest.json").read_text())
    all_order = CORE_6_METHODS + ["SL_OLTW", "OPTM", "hmm", "outerhmm"]
    results = {"primary": {}, "secondary": {}}
    for tier in ("primary", "secondary"):
        valid_keys = {r["key"] for r in man[tier]}
        for m in all_order:
            jp = OUT_RUNS / f"{tier}_{m}.jsonl"
            if not jp.exists():
                continue
            by_k = {}
            for line in jp.read_text().splitlines():
                if line.strip():
                    rec = json.loads(line)
                    if rec["key"] in valid_keys:
                        by_k[rec["key"]] = rec
            if by_k:
                results[tier][m] = MDE.summarize_rows(list(by_k.values()))

    lines = []
    lines.append("# Sealed Test 2 MIDI — Reference Methods Benchmark (`experiments/sealed2_midi/`)")
    lines.append("")
    lines.append("**Author:** Assistant C (Track B)  ")
    lines.append("**Compliance:** Built-in Matchmaker MIDI reference methods run **ONCE** on locked read-only `experiments/sealed2_midi/`. **Zero team followers (`si_midi` / `yoko-kanno-midi-v2`) were run by Assistant C** (Assistant D runs our frozen follower separately). Eval fold untouched.  ")
    lines.append("**Scoring:** Exact `experiments/midi/eval_midi.py:eval_piece()` + strict `verify_tracking.check_tracking(..., threshold=0.1)` in musical beats over 30 s onset-anchored windows (pooled `mean_b`, pooled `acc@0.1`, matching Assistant D's harness 1-to-1).  ")
    lines.append("**Outputs:** Per-recording JSONL in `experiments/midi_sealed_runs/<tier>_<method>.jsonl`. Command: `nice -n 10 .venv-bench/bin/python experiments/v6_fork/run_sealed2_midi_refs.py ...`.")
    lines.append("")

    for tier, title in [
        ("primary", "## 1. PRIMARY — `sealed2` MusicNet (76 TRUSTED recordings, 69 comps, 7.13 h, blind)"),
        ("secondary", "## 2. SECONDARY — `sealed1` nASAP (`split.json['test']`, 101 recordings: 83 TRUSTED / 18 REVIEW, 37 comps, 7.16 h, partly blind)"),
    ]:
        lines.append(title)
        lines.append("")
        lines.append("| Method | Tracked | Track Rate | All `mean_b` | Tracked `mean_b` | All `acc@0.1` | Errors/Timeouts | Pooled RTF |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
        items = list(results[tier].items())
        items.sort(key=lambda kv: (-kv[1]["n_tracked"], kv[1]["all_mean_b"] if kv[1]["all_mean_b"] is not None else 999))
        for m, sm in items:
            lines.append(
                f"| `{m}` | {sm['n_tracked']}/{sm['n_pieces']} | {100*sm['tracked_rate']:.1f}% | "
                f"{fmt(sm['all_mean_b'])} | {fmt(sm['tr_mean_b'])} | {fmt(sm['all_acc01'])} | "
                f"{sm['n_err']} | {fmt(sm['rtf'], 5)} |"
            )
        lines.append("")

    # Combined summary table (Primary + Secondary side-by-side)
    present_both = [m for m in all_order if m in results["primary"] or m in results["secondary"]]
    present_both.sort(key=lambda m: (
        -(results["primary"].get(m, {}).get("n_tracked", 0) + results["secondary"].get(m, {}).get("n_tracked", 0)),
        results["primary"].get(m, {}).get("all_mean_b", 999) or 999,
    ))
    lines.append("## 3. Combined Primary + Secondary Comparison")
    lines.append("")
    lines.append("| Method | PRIMARY MusicNet (76): Tracked / `mean_b` / `acc@0.1` | SECONDARY nASAP (101): Tracked / `mean_b` / `acc@0.1` |")
    lines.append("|---|---|---|")
    for m in present_both:
        p = results["primary"].get(m)
        s = results["secondary"].get(m)
        ps = f"**{p['n_tracked']}/{p['n_pieces']}** ({100*p['tracked_rate']:.1f}%) / {fmt(p['all_mean_b'])} / {fmt(p['all_acc01'], 3)}" if p else "—"
        ss = f"**{s['n_tracked']}/{s['n_pieces']}** ({100*s['tracked_rate']:.1f}%) / {fmt(s['all_mean_b'])} / {fmt(s['all_acc01'], 3)}" if s else "—"
        lines.append(f"| `{m}` | {ps} | {ss} |")
    lines.append("")

    # Lost piece lists per tier and method
    lines.append("## 4. Lost Pieces per Tier & Method")
    lines.append("")
    for tier in ("primary", "secondary"):
        lines.append(f"### {tier.upper()}")
        for m in present_both:
            sm = results[tier].get(m)
            if not sm:
                continue
            lost = sm["lost_keys"]
            lines.append(
                f"- **`{m}` ({len(lost)}/{sm['n_pieces']} lost):** "
                + (", ".join(f"`{k}`" for k in lost) if lost else "none")
            )
        lines.append("")

    REPORT_MD.write_text("\n".join(lines) + "\n")
    print(f"Wrote {REPORT_MD} ({len(lines)} lines)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tiers", nargs="*", default=["primary", "secondary"], choices=["primary", "secondary"])
    ap.add_argument("--methods", nargs="*", default=CORE_6_METHODS)
    ap.add_argument("--timeout", type=float, default=240.0)
    ap.add_argument("--report", action="store_true")
    args = ap.parse_args()

    for tier in args.tiers:
        run_tier(tier, args.methods, timeout_s=args.timeout)
    if args.report:
        write_report()


if __name__ == "__main__":
    main()
