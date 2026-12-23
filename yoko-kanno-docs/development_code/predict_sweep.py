"""Causal per-frame position prediction on top of a note follower (VALIDATION fold).

A real audio submission is called every audio frame. Here the note follower is
called once per transcribed note, so we rebuild what a per-frame wrapper would
report: at every 10 ms tick t, using only output up to t,

    pred(t) = min(pos + tempo * (lead + t - t_last_change), next_score_onset)

tempo = beats/s over the follower's last WINDOW seconds of output. The score
uses the benchmark's rule (last reported position at or before each GT onset)
and its tracking check.

Usage (benchmark repo root, benchmark venv):
  python ../../experiments/predict_sweep.py MODEL LATENCY FOLLOWER lead1 lead2 ...
"""

import json
import os
import sys
from pathlib import Path

REPO = Path.cwd()
for p in (REPO, REPO / "matchmaker_eval", Path(__file__).parent):
    sys.path.insert(0, str(p))

import numpy as np
from matchmaker import Matchmaker
from matchmaker.utils.eval import resolve_gt
from matchmaker_eval.folds import load_fold
from verify_tracking import TRACKING_THRESHOLDS, check_tracking, musical_beat_factors, score_meter_map
from amt_replay_valid import AMT, register_submissions, write_midi

TICK, WINDOW = 0.01, 3.0


def predict(t_ev, b_ev, onsets, lead, cap=os.environ.get("CAP", "1") == "1"):
    ticks = np.arange(t_ev[0], t_ev[-1] + 1.0, TICK)
    out = np.empty_like(ticks)
    j, k0, t_change, last = 0, 0, t_ev[0], b_ev[0]
    for n, t in enumerate(ticks):
        while j + 1 < len(t_ev) and t_ev[j + 1] <= t:
            j += 1
            if b_ev[j] != last:
                last, t_change = b_ev[j], t_ev[j]
        while t_ev[k0] < t - WINDOW and k0 < j:
            k0 += 1
        dt = t - t_ev[k0]
        tempo = min(max((b_ev[j] - b_ev[k0]) / dt, 0.0), 8.0) if dt > 0.5 else 0.0
        p = b_ev[j] + tempo * (lead + t - t_change)
        if cap:
            i = np.searchsorted(onsets, b_ev[j], side="right")
            p = min(p, onsets[i]) if i < len(onsets) else b_ev[j]
        out[n] = p
    return ticks, out


def score(t, b, gt, part):
    i = np.searchsorted(t, gt[:, 0], side="right") - 1
    pred = b[np.clip(i, 0, None)]
    f = musical_beat_factors(gt[:, 1], score_meter_map(part))
    err = np.abs(pred - gt[:, 1])  # official unit: score beats, no musical-beat factor
    tr = check_tracking(np.stack([t, b]).T, gt, segment_duration=30.0,
                        threshold=TRACKING_THRESHOLDS["audio"], beat_factors=f)
    return float(err.mean()), float((err <= 0.1).mean()), bool(tr["tracked"]), len(err)


def main(model, latency, follower, leads):
    register_submissions()
    pieces = load_fold("valid", input_type="audio")
    res = {l: [] for l in leads}
    tmp = Path("<scratch>")
    tmp.mkdir(parents=True, exist_ok=True)
    for piece in pieces:
        key = piece.piece_id.replace("/", "__")
        midi = tmp / f"{model}_{key}.mid"
        write_midi(json.loads((AMT / model / "out" / f"{key}.json").read_text())["notes"], latency, midi)
        mm = Matchmaker(score_file=str(piece.score_path), performance_file=str(midi),
                        input_type="midi", method=follower, wait=False, unfold_score=True)
        list(mm.run(verbose=False))
        t_ev, b_ev = mm.score_follower.alignment_path
        gs, gb = resolve_gt(piece.match_path, mm.score_part.note_array())
        gt = np.column_stack([gs, gb])
        onsets = np.unique(np.asarray(mm.score_follower.score_positions, dtype=float))
        for l in leads:
            res[l].append(score(*predict(t_ev, b_ev, onsets, l), gt, mm.score_part))
        print(piece.piece_id[:40], " ".join(f"{l}:{res[l][-1][0]:.3f}" for l in leads), flush=True)
    print(f"\n{model} lat{latency} {follower}: lead  tracked/20  mean_b  acc@0.1b")
    for l in leads:
        r = np.array(res[l])
        pooled = (r[:, 0] * r[:, 3]).sum() / r[:, 3].sum()
        print(f"  {l:5.2f}  {int(r[:, 2].sum()):2d}/20  pooled {pooled:.3f}  {r[:, 1].mean():.3f}")


if __name__ == "__main__":
    main(sys.argv[1], float(sys.argv[2]), sys.argv[3], [float(x) for x in sys.argv[4:]])
