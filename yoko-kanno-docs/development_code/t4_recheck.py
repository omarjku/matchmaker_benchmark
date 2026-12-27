"""All rows of table T4 in the official unit (score beats, all notes pooled), 20 public pieces.
Usage (benchmark repo root): python t4_recheck.py MODEL LATENCY FOLLOWER   -> without and with prediction (lead = latency, no cap)"""
import json, sys, os, tempfile
from pathlib import Path
import numpy as np
os.environ["CAP"] = "0"
sys.path.insert(0, str(Path(__file__).parent))
from predict_sweep import *
model, lat, fol = sys.argv[1], float(sys.argv[2]), sys.argv[3]
pieces = load_fold("valid", input_type="audio"); assert len(pieces) == 20
rows = {"no prediction": [], "prediction": []}
with tempfile.TemporaryDirectory() as d:
    for pc in pieces:
        notes = json.loads((AMT / model / "out" / f"{pc.piece_id.replace('/', '__')}.json").read_text())["notes"]
        m = Path(d) / "x.mid"; write_midi(notes, lat, m)
        mm = Matchmaker(score_file=str(pc.score_path), performance_file=str(m), input_type="midi", method=fol, wait=False, unfold_score=True)
        list(mm.run(verbose=False)); t, b = map(np.asarray, mm.score_follower.alignment_path)
        gt = np.column_stack(resolve_gt(pc.match_path, mm.score_part.note_array())); on = np.unique(np.asarray(mm.score_follower.score_positions, float))
        rows["no prediction"].append(score(t, b, gt, mm.score_part)); rows["prediction"].append(score(*predict(t, b, on, lat), gt, mm.score_part))
for k, v in rows.items():
    r = np.array(v, float); print(f"{model:10s} {fol:10s} late {lat} {k:14s} tracked {int(r[:,2].sum())}/20 pooled {(r[:,0]*r[:,3]).sum()/r[:,3].sum():.4f} notes {int(r[:,3].sum())}")
