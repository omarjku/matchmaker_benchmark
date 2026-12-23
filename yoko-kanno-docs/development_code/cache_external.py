"""Cache follower paths for the 40 unseen external pieces (same picks as test_external.py).

  python ../../experiments/cache_external.py [MODEL_DIR=_runs/notes LATENCY=0.146]
Run from the benchmark repo root, benchmark venv. Writes experiments/cache/ext/<key>.npz
(same fields as cache_paths.py) plus 'composer'. Uses notes transcribed by test_external.py.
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
from amt_replay_valid import write_midi
from dashboard_export import FOLLOWER
import os
FOLLOWER = os.environ.get("FOLLOWER", FOLLOWER)
from test_external import EXT, RUNS, pick

NOTES = RUNS / (sys.argv[1] if len(sys.argv) > 1 else "notes")
LATENCY = float(sys.argv[2]) if len(sys.argv) > 2 else 0.146
OUT = Path(__file__).parent / "cache" / os.environ.get("OUTNAME", ("ext" if len(sys.argv) < 2 else f"ext_{NOTES.name}") + os.environ.get("SUFFIX", ""))


def cache(row):
    key = row["piece_id"].replace("/", "__")
    notes = json.loads((NOTES / f"{key}.json").read_text())["notes"]
    midi = OUT / f"{key}.mid"
    write_midi(notes, LATENCY, midi)
    mm = Matchmaker(score_file=str(EXT / "nasap" / row["xml_score"]), performance_file=str(midi),
                    input_type="midi", method=FOLLOWER, wait=False, unfold_score=True)
    list(mm.run(verbose=False))
    t_ev, b_ev = (np.asarray(x, float) for x in mm.score_follower.alignment_path)
    gs, gb = resolve_gt(str(EXT / "nasap" / row["match_file"]), mm.score_part.note_array())
    np.savez(OUT / f"{key}.npz", t_ev=t_ev, b_ev=b_ev, composer=row["composer"],
             onsets=np.unique(np.asarray(mm.score_follower.score_positions, float)),
             gt_t=np.asarray(gs, float), gt_b=np.asarray(gb, float),
             heard=np.array([[max(on + LATENCY, 0), p] for on, p, *_ in notes], float))
    midi.unlink()
    return key


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    rows = pick(40)
    if os.environ.get("SPLIT"):  # dev or test list from external_data/_runs/split.json
        import csv
        ids = set(json.loads((RUNS / "split.json").read_text())[os.environ["SPLIT"]])
        rows = [r for r in csv.DictReader(open(EXT / "nasap_selected.csv")) if r["piece_id"] in ids]
        rows = [r for r in rows if not (OUT / f"{r['piece_id'].replace('/', '__')}.npz").exists()
                and (NOTES / f"{r['piece_id'].replace('/', '__')}.json").exists()]
    with Pool(3, maxtasksperchild=1) as pool:
        print(len(pool.map(cache, rows)), "cached")
