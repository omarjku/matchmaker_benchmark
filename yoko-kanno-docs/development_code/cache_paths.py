"""Cache the raw follower output per piece, so prediction ideas test in seconds.

  python ../../experiments/cache_paths.py [MODEL LATENCY]   # default madmom 0.146 -> cache/valid

Run from the benchmark repo root with the benchmark venv. Writes
experiments/cache/valid/<key>.npz with:
  t_ev, b_ev   raw DP-matcher path (perf seconds, score beats), madmom notes +146 ms
  onsets       unique score onset beats
  gt_t, gt_b   ground truth (perf seconds, score beats)
  heard        transcribed notes [time_known_s, pitch]
Official metric for a candidate path (t, b): see eval_path() in fastpred.py.
"""

import json
import sys
from multiprocessing import Pool
from pathlib import Path

REPO = Path.cwd()
for p in (REPO, REPO / "matchmaker_eval", Path(__file__).parent):
    sys.path.insert(0, str(p))

import numpy as np
from matchmaker import Matchmaker
from matchmaker.utils.eval import resolve_gt
from matchmaker_eval.folds import load_fold
from amt_replay_valid import AMT, write_midi
from dashboard_export import FOLLOWER, LATENCY, MODEL
import os
FOLLOWER = os.environ.get("FOLLOWER", FOLLOWER)

if len(sys.argv) > 2:
    MODEL, LATENCY = sys.argv[1], float(sys.argv[2])
OUT = Path(__file__).parent / "cache" / (("valid" if len(sys.argv) < 3 else f"valid_{MODEL}") + os.environ.get("SUFFIX", ""))


def cache(piece):
    key = piece.piece_id.replace("/", "__")
    notes = json.loads((AMT / MODEL / "out" / f"{key}.json").read_text())["notes"]
    midi = OUT / f"{key}.mid"
    write_midi(notes, LATENCY, midi)
    mm = Matchmaker(score_file=str(piece.score_path), performance_file=str(midi), input_type="midi",
                    method=FOLLOWER, wait=False, unfold_score=True)
    list(mm.run(verbose=False))
    t_ev, b_ev = (np.asarray(x, float) for x in mm.score_follower.alignment_path)
    gs, gb = resolve_gt(piece.match_path, mm.score_part.note_array())
    np.savez(OUT / f"{key}.npz", t_ev=t_ev, b_ev=b_ev,
             onsets=np.unique(np.asarray(mm.score_follower.score_positions, float)),
             gt_t=np.asarray(gs, float), gt_b=np.asarray(gb, float),
             heard=np.array([[max(on + LATENCY, 0), p] for on, p, *_ in notes], float))
    midi.unlink()
    return key


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    with Pool(6, maxtasksperchild=1) as pool:
        print(len(pool.map(cache, load_fold("valid", input_type="audio"))), "cached")
