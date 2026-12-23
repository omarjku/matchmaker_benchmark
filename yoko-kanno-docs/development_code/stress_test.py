"""Stress test for MIDI score followers on the VALIDATION fold only.

Each validation performance is perturbed in a controlled way, the ground
truth is moved with it, and every follower is scored with the benchmark's own
tracking check. Perturbations:

  clean   - unchanged (sanity check against test_submission.py)
  wrong   - 10 % of notes shifted by 1-2 semitones
  extra   - 10 % extra random notes inserted
  pause   - a 4 s silence inserted at 40 % of the piece
  skip    - 6 s of the performance deleted at 40 % (the player jumps ahead)

Usage (from the benchmark repo root, benchmark venv):
  python ../../experiments/stress_test.py pthmm dannenberg yoko-kanno
"""

import importlib.util
import json
import os
import sys
import tempfile
from pathlib import Path

REPO = Path.cwd()
for p in (REPO, REPO / "matchmaker_eval"):
    sys.path.insert(0, str(p))

import numpy as np
import partitura as pt
from matchmaker import Matchmaker
from matchmaker.utils.eval import resolve_gt
from matchmaker_eval.folds import load_fold
from verify_tracking import (TRACKING_THRESHOLDS, check_tracking,
                             musical_beat_factors, score_meter_map)

PERTURBATIONS = ["clean", "wrong", "extra", "pause", "skip"]
OUT = Path(__file__).parent / "out" / "stress"


def register_submissions():
    for sol in (REPO / "submissions").glob("*/solution.py"):
        if sol.parent.name.startswith("_"):
            continue
        spec = importlib.util.spec_from_file_location(f"sub_{sol.parent.name}", sol)
        spec.loader.exec_module(importlib.util.module_from_spec(spec))


def perturb(na, gt, kind, rng):
    """Return a changed note array and the matching ground truth."""
    na, gt = na.copy(), gt.copy()
    end = float(na["onset_sec"].max())
    if kind == "wrong":
        idx = rng.choice(len(na), size=len(na) // 10, replace=False)
        na["pitch"][idx] = np.clip(na["pitch"][idx] + rng.choice([-2, -1, 1, 2], len(idx)), 21, 108)
    elif kind == "extra":
        n = len(na) // 10
        extra = na[rng.choice(len(na), size=n, replace=False)].copy()
        extra["onset_sec"] = rng.uniform(0, end, n)
        extra["pitch"] = rng.integers(36, 96, n)
        if "id" in extra.dtype.names:
            extra["id"] = [f"x{i}" for i in range(n)]
        na = np.sort(np.concatenate([na, extra]), order="onset_sec")
    elif kind == "pause":
        t0, gap = 0.4 * end, 4.0
        na["onset_sec"][na["onset_sec"] >= t0] += gap
        gt[gt[:, 0] >= t0, 0] += gap
    elif kind == "skip":
        t0, cut = 0.4 * end, 6.0
        keep = (na["onset_sec"] < t0) | (na["onset_sec"] >= t0 + cut)
        na = na[keep]
        na["onset_sec"][na["onset_sec"] >= t0 + cut] -= cut
        gkeep = (gt[:, 0] < t0) | (gt[:, 0] >= t0 + cut)
        gt = gt[gkeep]
        gt[gt[:, 0] >= t0 + cut, 0] -= cut
    return na, gt


def score_run(wp, gt, part):
    """Mean beat error at the ground-truth onsets, plus the tracking check."""
    times, beats = wp[0], wp[1]
    idx = np.searchsorted(times, gt[:, 0], side="right") - 1
    pred = np.where(idx >= 0, beats[np.clip(idx, 0, None)], beats[0])
    err = np.abs(pred - gt[:, 1])
    factors = musical_beat_factors(gt[:, 1], score_meter_map(part))
    tr = check_tracking(np.stack([times, beats]).T, gt, segment_duration=30.0,
                        threshold=TRACKING_THRESHOLDS["midi"], beat_factors=factors)
    return float(np.mean(err / factors)), bool(tr["tracked"])


def main(methods):
    register_submissions()
    OUT.mkdir(parents=True, exist_ok=True)
    pieces = load_fold("valid", input_type="midi")[:int(os.environ.get("LIMIT", 20))]
    results = []
    with tempfile.TemporaryDirectory() as tmp:
        for pi, piece in enumerate(pieces):
            perf_file = str(piece.performance_path("midi"))
            ppart = pt.load_performance_midi(perf_file)
            na0 = ppart.note_array()
            for kind in PERTURBATIONS:
                for method in methods:
                    mm = Matchmaker(score_file=str(piece.score_path), performance_file=perf_file,
                                    input_type="midi", method=method, wait=False, unfold_score=True)
                    gt_s, gt_b = resolve_gt(piece.match_path, mm.score_part.note_array(),
                                            performance=perf_file)
                    gt0 = np.column_stack([gt_s, gt_b])
                    na, gt = perturb(na0, gt0, kind, rng=np.random.default_rng(1000 * pi + PERTURBATIONS.index(kind)))
                    path = Path(tmp) / f"{pi}_{kind}.mid"
                    if not path.exists():
                        pt.save_performance_midi(pt.performance.PerformedPart.from_note_array(na), str(path))
                    mm = Matchmaker(score_file=str(piece.score_path), performance_file=str(path),
                                    input_type="midi", method=method, wait=False, unfold_score=True)
                    list(mm.run(verbose=False))
                    mean_b, tracked = score_run(mm.score_follower.alignment_path, gt, mm.score_part)
                    results.append(dict(piece=piece.piece_id, kind=kind, method=method,
                                        mean_b=mean_b, tracked=tracked))
                    print(f"{piece.piece_id[:38]:38s} {kind:6s} {method:12s} "
                          f"{'TRACKED' if tracked else 'LOST   '} {mean_b:.4f}", flush=True)
    (OUT / "results.json").write_text(json.dumps(results, indent=1))

    print("\nsummary (tracked / 20, mean beat error)")
    print(f"{'':8s}" + "".join(f"{m:>22s}" for m in methods))
    for kind in PERTURBATIONS:
        row = f"{kind:8s}"
        for m in methods:
            r = [x for x in results if x["kind"] == kind and x["method"] == m]
            row += f"{sum(x['tracked'] for x in r):>12d}/20 {np.mean([x['mean_b'] for x in r]):7.3f}"
        print(row)


if __name__ == "__main__":
    main(sys.argv[1:] or ["pthmm", "dannenberg", "yoko-kanno"])
