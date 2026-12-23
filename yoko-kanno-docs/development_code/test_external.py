"""Test our follower on unseen (n)ASAP + MAESTRO performances (not in the benchmark folds).

  python ../../experiments/test_external.py [N=40]

Run from the benchmark repo root with the benchmark venv. Picks N robust, unflagged
performances (fixed seed), transcribes them with madmom, runs our follower
(DP matcher + per-frame prediction, same settings as the dashboard) and the
arzt_tempo baseline, and scores both with the official pooled beat error.
Results: external_data/_runs/results.json + printed summary.
"""

import csv
import json
import random
import subprocess
import sys
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

REPO = Path.cwd()
for p in (REPO, REPO / "matchmaker_eval", Path(__file__).parent):
    sys.path.insert(0, str(p))

import numpy as np
from matchmaker import Matchmaker
from matchmaker.utils.eval import resolve_gt
from add_piece import MADMOM_PY, ROOT, TRANSCRIBE
from amt_replay_valid import write_midi
from dashboard_export import BASE, FOLLOWER, LATENCY, LEAD
from predict_sweep import predict, score

EXT = ROOT / "external_data"
RUNS = EXT / "_runs"


def pick(n):
    rows = [r for r in csv.DictReader(open(EXT / "nasap_selected.csv"))
            if r["robust_note_alignment"] in ("1", "1.0", "True") and not r["flags"]]
    rows.sort(key=lambda r: r["piece_id"])
    return random.Random(0).sample(rows, min(n, len(rows)))


def run(row):
    key = row["piece_id"].replace("/", "__")
    out = RUNS / f"{key}.json"
    if out.exists():
        return json.loads(out.read_text())
    audio = EXT / "maestro_asap_audio" / row["audio_performance"]
    score_file = EXT / "nasap" / row["xml_score"]
    match = EXT / "nasap" / row["match_file"]
    notes_json, midi = RUNS / "notes" / f"{key}.json", RUNS / "notes" / f"{key}.mid"
    if not notes_json.exists():
        subprocess.run([str(MADMOM_PY), "-I", "-c", TRANSCRIBE, str(audio), str(notes_json),
                        str(ROOT / "experiments" / "amt" / "madmom")], check=True, capture_output=True)
    write_midi(json.loads(notes_json.read_text())["notes"], LATENCY, midi)
    res = {"id": row["piece_id"], "composer": row["composer"]}
    try:
        mm = Matchmaker(score_file=str(score_file), performance_file=str(midi), input_type="midi",
                        method=FOLLOWER, wait=False, unfold_score=True)
        list(mm.run(verbose=False))
        t_ev, b_ev = (np.asarray(x, float) for x in mm.score_follower.alignment_path)
        gs, gb = resolve_gt(str(match), mm.score_part.note_array())
        gt = np.column_stack([gs, gb])
        onsets = np.unique(np.asarray(mm.score_follower.score_positions, dtype=float))
        res["ours"] = score(*predict(t_ev, b_ev, onsets, LEAD, cap=False), gt, mm.score_part)
        res["raw"] = score(t_ev, b_ev, gt, mm.score_part)
        base = Matchmaker(score_file=str(score_file), performance_file=str(audio), input_type="audio",
                          method=BASE, wait=False, unfold_score=True)
        list(base.run(verbose=False))
        res["base"] = score(*(np.asarray(x, float) for x in base.score_follower.alignment_path), gt, mm.score_part)
    except Exception as e:  # one broken score/match must not stop the batch
        res["error"] = f"{type(e).__name__}: {e}"[:300]
    out.write_text(json.dumps(res))
    print(key, {k: v for k, v in res.items() if k in ("ours", "base", "error")}, flush=True)
    return res


def summary(results):
    ok = [r for r in results if "error" not in r]
    print(f"\n{len(ok)}/{len(results)} pieces ran ({len(results) - len(ok)} errors)")
    for k in ("ours", "raw", "base"):
        n = sum(r[k][3] for r in ok)
        pooled = sum(r[k][0] * r[k][3] for r in ok) / n
        acc = sum(r[k][1] * r[k][3] for r in ok) / n
        print(f"  {k:5s} tracked {sum(r[k][2] for r in ok)}/{len(ok)}  pooled mean_b {pooled:.3f}  acc@0.1 {acc:.3f}")
    by = defaultdict(list)
    for r in ok:
        by[r["composer"]].append(r)
    for c, rs in sorted(by.items()):
        n = sum(r["ours"][3] for r in rs)
        print(f"  {c:14s} {len(rs):2d} pieces  ours {sum(r['ours'][0]*r['ours'][3] for r in rs)/n:.3f}"
              f"  base {sum(r['base'][0]*r['base'][3] for r in rs)/n:.3f}"
              f"  tracked ours {sum(r['ours'][2] for r in rs)}/{len(rs)} base {sum(r['base'][2] for r in rs)}/{len(rs)}")


if __name__ == "__main__":
    (RUNS / "notes").mkdir(parents=True, exist_ok=True)
    rows = pick(int(sys.argv[1]) if len(sys.argv) > 1 else 40)
    with Pool(6, maxtasksperchild=1) as pool:
        results = pool.map(run, rows)
    (RUNS / "results.json").write_text(json.dumps(results, indent=1))
    summary(results)
