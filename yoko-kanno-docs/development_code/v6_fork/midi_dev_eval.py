"""Evaluate all built-in MIDI reference methods on standardized MIDI dev sets (Track B).

Uses the EXACT official benchmark evaluation primitives from matchmaker_eval & eval_midi:
  - Matchmaker(input_type="midi", method=..., wait=False, unfold_score=True, tempo=...)
  - outerhmm: mm.score_follower.S[:] = 0.0 (matching run_submission.py)
  - Metric: eval_midi.eval_piece (exact perf->score last-entry transfer_positions +
    strict verify_tracking.check_tracking threshold=0.1 musical beat over 30 s windows).
  - Strictly excludes quarantined / non-TRUSTED/REVIEW pieces (312 pieces total:
    dev_A 146, dev_B 122, new_even 23, new_odd 21).
  - Iterates grouped by score_path with a 1-entry unfolded-score cache (saves ~30x XML parsing)
    and incremental per-method JSONL resume.
  - Strictly single-threaded BLAS, 1 worker, bounded memory (< 3 GB RSS).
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
from collections import defaultdict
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

for p in (EXP_DIR / "midi", BENCH, BENCH / "matchmaker_eval"):
    s = str(p)
    if s not in sys.path:
        sys.path.insert(0, s)

import numpy as np
import partitura as pt
from matchmaker import Matchmaker
from verify_tracking import musical_beat_factors
import eval_midi as EM

MANIFEST_PATH = EXP_DIR / "v6_fork" / "midi_dev_manifest.json"
QUARANTINE_PATH = EXP_DIR / "team" / "gt_quarantine.json"
OUT_DIR = EXP_DIR / "v6_fork" / "midi_dev_runs"

# The 10 official valid-fold reference methods with complete metrics.json
OFFICIAL_10_METHODS = [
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


class PieceTimeout(Exception):
    pass


def _alarm_handler(signum, frame):
    raise PieceTimeout("piece timeout")


def rss_mb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 * 1024)


# 1-entry score cache (monkey-patched cleanly during run_one_piece when use_cache=True)
_ORIG_LOAD_XML = pt.load_musicxml
_ORIG_LOAD_SCORE = pt.load_score
_ORIG_UNFOLD = pt.score.unfold_part_maximal
_SCORE_CACHE = {"path": None, "raw": None, "unfolded": None}


def _cached_load_xml(filename, *args, **kwargs):
    p = str(filename)
    if _SCORE_CACHE["path"] == p and _SCORE_CACHE["raw"] is not None:
        return _SCORE_CACHE["raw"]
    try:
        sc = _ORIG_LOAD_XML(filename, *args, **kwargs)
    except AttributeError:
        kw2 = dict(kwargs)
        kw2["ignore_invisible_objects"] = False
        sc = _ORIG_LOAD_XML(filename, *args, **kw2)
    _SCORE_CACHE["path"] = p
    _SCORE_CACHE["raw"] = sc
    _SCORE_CACHE["unfolded"] = None
    return sc


def _cached_load_score(filename, *args, **kwargs):
    p = str(filename)
    if _SCORE_CACHE["path"] == p and _SCORE_CACHE["raw"] is not None:
        return _SCORE_CACHE["raw"]
    sc = _ORIG_LOAD_SCORE(filename, *args, **kwargs)
    _SCORE_CACHE["path"] = p
    _SCORE_CACHE["raw"] = sc
    _SCORE_CACHE["unfolded"] = None
    return sc


def _cached_unfold(score, *args, **kwargs):
    if score is _SCORE_CACHE["raw"] and _SCORE_CACHE["unfolded"] is not None:
        return _SCORE_CACHE["unfolded"]
    unf = _ORIG_UNFOLD(score, *args, **kwargs)
    if score is _SCORE_CACHE["raw"]:
        _SCORE_CACHE["unfolded"] = unf
    return unf


def enable_score_cache(enable: bool):
    if enable:
        pt.load_musicxml = _cached_load_xml
        pt.load_score = _cached_load_score
        pt.score.unfold_part_maximal = _cached_unfold
    else:
        pt.load_musicxml = _ORIG_LOAD_XML
        pt.load_score = _ORIG_LOAD_SCORE
        pt.score.unfold_part_maximal = _ORIG_UNFOLD
        _SCORE_CACHE["path"] = None
        _SCORE_CACHE["raw"] = None
        _SCORE_CACHE["unfolded"] = None


def run_one_piece(method: str, entry: dict, timeout_s: float = 240.0) -> dict:
    key = entry["key"]
    gt_d = np.load(entry["gt_path"])
    gt_t = gt_d["gt_t"].astype(np.float64)
    gt_b = gt_d["gt_b"].astype(np.float64)
    meter = json.loads(Path(entry["meter_path"]).read_text())
    factors = musical_beat_factors(gt_b, meter)

    tempo = entry["performance_tempo"] if method == "pfkorz" else None
    t0 = time.perf_counter()
    prev_h = signal.signal(signal.SIGALRM, _alarm_handler)
    signal.setitimer(signal.ITIMER_REAL, timeout_s)
    try:
        mm = Matchmaker(
            score_file=entry["score_path"],
            performance_file=entry["midi_path"],
            input_type="midi",
            method=method,
            wait=False,
            unfold_score=True,
            tempo=tempo,
            kwargs=None,
        )
        if method == "outerhmm":
            mm.score_follower.S[:] = 0.0
        list(mm.run(verbose=False))
        wp = mm.score_follower.alignment_path
        if wp is None or wp.size == 0:
            raise ValueError("empty alignment_path")
        wp_perf = mm._wp_perf_to_seconds(wp[0].astype(np.float64))
        wp_score = wp[1].astype(np.float64)
        elapsed = time.perf_counter() - t0
    except Exception as e:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, prev_h)
        return {
            "key": key,
            "split": entry["split"],
            "dataset": entry["dataset"],
            "gt_audit_verdict": entry["gt_audit_verdict"],
            "status": "timeout" if isinstance(e, PieceTimeout) else "error",
            "error": f"{type(e).__name__}: {str(e)[:120]}",
            "tracked": False,
            "n_gt": int(len(gt_t)),
            "n_fin": 0,
            "sum_ae": 0.0,
            "n_005": 0,
            "n_01": 0,
            "n_05": 0,
            "n_1": 0,
            "mean_b": None,
            "acc_01": None,
            "max_deviation": float("inf"),
            "n_failed_segments": -1,
            "elapsed_s": round(time.perf_counter() - t0, 3),
            "duration_s": entry["duration_s"],
        }
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, prev_h)

    ev = EM.eval_piece(wp_perf, wp_score, gt_t, gt_b, factors, threshold=0.1)
    rtf = elapsed / max(entry["duration_s"], 1e-3)
    res = {
        "key": key,
        "split": entry["split"],
        "dataset": entry["dataset"],
        "gt_audit_verdict": entry["gt_audit_verdict"],
        "status": "ok",
        "error": "",
        "tracked": bool(ev["tracked"]),
        "n_gt": int(ev["n_gt"]),
        "n_fin": int(ev["n_fin"]),
        "sum_ae": float(ev["sum_ae"]),
        "n_005": int(ev["n_005"]),
        "n_01": int(ev["n_01"]),
        "n_05": int(ev["n_05"]),
        "n_1": int(ev["n_1"]),
        "mean_b": round(float(ev["sum_ae"] / ev["n_fin"]), 5) if ev["n_fin"] else None,
        "acc_01": round(float(ev["n_01"] / ev["n_gt"]), 5) if ev["n_gt"] else None,
        "max_deviation": round(float(ev["max_dev"]), 5) if np.isfinite(ev["max_dev"]) else 9999.0,
        "n_failed_segments": int(ev["n_failed"]),
        "elapsed_s": round(elapsed, 3),
        "rtf": round(rtf, 5),
        "duration_s": entry["duration_s"],
    }
    del mm, wp, wp_perf, wp_score, ev
    return res


def summarize_rows(rows):
    n = len(rows)
    if n == 0:
        return {}
    ok = [r for r in rows if r["status"] == "ok"]
    tr = [r for r in ok if r["tracked"]]

    def pool(sub):
        n_fin = sum(r["n_fin"] for r in sub)
        n_gt = sum(r["n_gt"] for r in sub)
        if n_fin == 0 or n_gt == 0:
            return None, None
        return (
            round(sum(r["sum_ae"] for r in sub) / n_fin, 5),
            round(sum(r["n_01"] for r in sub) / n_gt, 4),
        )

    all_mb, all_a01 = pool(rows)
    tr_mb, tr_a01 = pool(tr)
    tot_el = sum(r["elapsed_s"] for r in ok)
    tot_dur = sum(r["duration_s"] for r in ok)
    lost = sorted(r["key"] for r in rows if not r["tracked"])
    return {
        "n_pieces": n,
        "n_ok": len(ok),
        "n_err": n - len(ok),
        "n_tracked": len(tr),
        "tracked_rate": round(len(tr) / n, 4),
        "all_mean_b": all_mb,
        "all_acc01": all_a01,
        "tr_mean_b": tr_mb,
        "tr_acc01": tr_a01,
        "rtf": round(tot_el / max(tot_dur, 1e-3), 5) if tot_dur > 0 else None,
        "lost_keys": lost,
    }


def load_trusted_entries(splits):
    manifest = json.loads(MANIFEST_PATH.read_text())
    quarantine = set(json.loads(QUARANTINE_PATH.read_text()).get("keys", []))
    entries = [
        e for e in manifest["entries"]
        if e["split"] in set(splits)
        and e.get("gt_audit_verdict") in ("TRUSTED", "REVIEW")
        and e["key"] not in quarantine
    ]
    # Group by score_path for 1-entry XML cache locality
    entries.sort(key=lambda e: (e["score_path"], e["split"], e["key"]))
    return entries


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--methods", nargs="*", default=OFFICIAL_10_METHODS)
    ap.add_argument("--splits", nargs="*", default=["dev_A", "dev_B", "new_even", "new_odd"])
    ap.add_argument("--timeout", type=float, default=240.0)
    ap.add_argument("--no-score-cache", action="store_true")
    ap.add_argument("--limit", type=int, default=0, help="If >0, only run first N pieces (for testing)")
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    entries = load_trusted_entries(args.splits)
    if args.limit > 0:
        entries = entries[: args.limit]
    print(
        f"MIDI dev eval: {len(entries)} TRUSTED/REVIEW pieces across {args.splits}, "
        f"methods={args.methods}, score_cache={not args.no_score_cache}",
        flush=True,
    )

    enable_score_cache(not args.no_score_cache)

    # Load existing done maps per method
    done_by_m = {}
    fouts = {}
    for m in args.methods:
        jp = OUT_DIR / f"{m}.jsonl"
        done = {}
        if jp.exists():
            for line in jp.read_text().splitlines():
                if line.strip():
                    rec = json.loads(line)
                    done[rec["key"]] = rec
        done_by_m[m] = done
        fouts[m] = jp.open("a")

    t_start = time.time()
    n_run = 0
    try:
        for pi, entry in enumerate(entries, 1):
            k = entry["key"]
            needed = [m for m in args.methods if k not in done_by_m[m]]
            if not needed:
                continue
            for m in needed:
                rec = run_one_piece(m, entry, timeout_s=args.timeout)
                fouts[m].write(json.dumps(rec) + "\n")
                fouts[m].flush()
                done_by_m[m][k] = rec
                n_run += 1
            if pi % 20 == 0 or pi == len(entries):
                gc.collect()
                print(
                    f"  progress piece {pi:3d}/{len(entries)} (runs={n_run:4d}) "
                    f"dt={time.time()-t_start:6.1f}s rss={rss_mb():4.0f}MB",
                    flush=True,
                )
    finally:
        for f in fouts.values():
            f.close()
        enable_score_cache(False)

    print("\n=== PER-METHOD / PER-SPLIT SUMMARIES ===")
    for m in args.methods:
        rows = [done_by_m[m][e["key"]] for e in entries if e["key"] in done_by_m[m]]
        for sp in args.splits:
            sub = [r for r in rows if r["split"] == sp]
            if sub:
                sm = summarize_rows(sub)
                print(
                    f"  {m:10s} {sp:9s}: tr={sm['n_tracked']:3d}/{sm['n_pieces']:3d} ({sm['tracked_rate']*100:5.1f}%) "
                    f"all_b={sm['all_mean_b']} tr_b={sm['tr_mean_b']} acc01={sm['all_acc01']} err={sm['n_err']} rtf={sm['rtf']}",
                    flush=True,
                )


if __name__ == "__main__":
    main()
