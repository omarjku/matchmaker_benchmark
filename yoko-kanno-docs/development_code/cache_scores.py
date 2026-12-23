"""Save the unfolded score note array (onset_beat, pitch) per cached piece: cache/score/<key>.npz.
Run from the benchmark repo root with the benchmark venv."""
import sys
from multiprocessing import Pool
from pathlib import Path
REPO = Path.cwd()
for p in (REPO, REPO / "matchmaker_eval", Path(__file__).parent):
    sys.path.insert(0, str(p))
import numpy as np
from matchmaker import Matchmaker
from matchmaker_eval.folds import load_fold
from test_external import EXT, pick

OUT = Path(__file__).parent / "cache" / "score"


def save(item):
    key, score = item
    mm = Matchmaker(score_file=str(score), performance_file="<project>/experiments/amt/madmom/out/asap__Fugue_bwv_858__VuV01M.mid", input_type="midi", method="dannenberg",
                    wait=False, unfold_score=True)
    na = mm.score_part.note_array()
    np.savez(OUT / f"{key}.npz", onset=na["onset_beat"].astype(float), pitch=na["pitch"].astype(int))
    return key


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    items = [(p.piece_id.replace("/", "__"), p.score_path) for p in load_fold("valid", input_type="audio")]
    import csv, json, os
    rows = pick(40)
    if os.environ.get("SPLIT"):
        ids = set(json.loads((EXT / "_runs" / "split.json").read_text())[os.environ["SPLIT"]])
        rows = [r for r in csv.DictReader(open(EXT / "nasap_selected.csv")) if r["piece_id"] in ids]
    items += [(r["piece_id"].replace("/", "__"), EXT / "nasap" / r["xml_score"]) for r in rows]
    items = [i for i in items if not (OUT / f"{i[0]}.npz").exists()]
    with Pool(3, maxtasksperchild=1) as pool:
        print(len(pool.map(save, items)), "scores")
