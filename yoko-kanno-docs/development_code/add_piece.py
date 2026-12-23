"""Add your own solo-piano recording to the dashboard (no ground truth).

  python ../../experiments/add_piece.py RECORDING.(mp3|wav) SCORE.(musicxml|mxl|mei|krn|mid) "Title"

Run from the benchmark repo root with the benchmark venv. Steps:
madmom transcribes the audio (madmom venv), our follower (DP matcher +
per-frame prediction) and the arzt_tempo baseline follow the score, and the
result is written to dashboard/data/own__<slug>.json + dashboard/audio/.
With no hand alignment there is no error number: the dashboard shows the cursors only.
"""

import json
import re
import subprocess
import sys
from pathlib import Path

REPO = Path.cwd()
for p in (REPO, REPO / "matchmaker_eval", Path(__file__).parent):
    sys.path.insert(0, str(p))

import numpy as np
from matchmaker import Matchmaker
from amt_replay_valid import write_midi
from dashboard_export import BASE, DT, FOLLOWER, LATENCY, LEAD, OUT, series
from predict_sweep import predict

ROOT = Path(__file__).resolve().parents[1]
MADMOM_PY = ROOT / ".venv-amt-madmom" / "bin" / "python"
TRANSCRIBE = """
import sys, json
sys.path.insert(0, sys.argv[3])
from madmom.audio.signal import Signal
from madmom.features.notes import CNNPianoNoteProcessor
from run import causal_notes
act = CNNPianoNoteProcessor()(Signal(sys.argv[1], num_channels=1, sample_rate=44100))
open(sys.argv[2], 'w').write(json.dumps({'notes': causal_notes(act)}))
"""


def main(audio, score_file, title):
    key = "own__" + re.sub(r"[^A-Za-z0-9]+", "_", title).strip("_")
    work = OUT / "own_work"
    work.mkdir(parents=True, exist_ok=True)
    notes_json, midi = work / f"{key}.json", work / f"{key}.mid"

    print("1/4 transcribing (madmom)...", flush=True)
    subprocess.run([str(MADMOM_PY), "-I", "-c", TRANSCRIBE, str(audio), str(notes_json),
                    str(ROOT / "experiments" / "amt" / "madmom")], check=True)
    notes = json.loads(notes_json.read_text())["notes"]
    write_midi(notes, LATENCY, midi)

    print("2/4 our follower...", flush=True)
    mm = Matchmaker(score_file=str(score_file), performance_file=str(midi), input_type="midi",
                    method=FOLLOWER, wait=False, unfold_score=True)
    list(mm.run(verbose=False))
    t_ev, b_ev = (np.asarray(x, float) for x in mm.score_follower.alignment_path)
    onsets = np.unique(np.asarray(mm.score_follower.score_positions, dtype=float))
    t_pr, b_pr = predict(t_ev, b_ev, onsets, LEAD, cap=False)

    print("3/4 baseline (arzt_tempo)...", flush=True)
    base = Matchmaker(score_file=str(score_file), performance_file=str(audio), input_type="audio",
                      method=BASE, wait=False, unfold_score=True)
    list(base.run(verbose=False))
    t_b, b_b = (np.asarray(x, float) for x in base.score_follower.alignment_path)

    print("4/4 writing dashboard files...", flush=True)
    mp3 = OUT / "audio" / f"{key}.mp3"
    subprocess.run(["ffmpeg", "-y", "-v", "quiet", "-i", str(audio), "-ac", "1", "-b:a", "48k", str(mp3)], check=True)
    dur = float(subprocess.run(["ffprobe", "-v", "quiet", "-show_entries", "format=duration", "-of", "csv=p=0",
                                str(mp3)], capture_output=True, text=True).stdout)
    na = mm.score_part.note_array()
    data = {
        "id": f"own/{title}", "dataset": "own", "duration": round(dur, 2),
        "score": [[round(float(o), 3), round(float(d), 3), int(p)]
                  for o, d, p in zip(na["onset_beat"], na["duration_beat"], na["pitch"])],
        "gt": [],
        "heard": [[round(max(float(on) + LATENCY, 0), 3), int(p)] for on, p, *_ in notes],
        "ours": series(t_pr, b_pr, dur), "raw": series(t_ev, b_ev, dur), "base": series(t_b, b_b, dur),
        "metrics": None,
    }
    (OUT / "data" / f"{key}.json").write_text(json.dumps(data, separators=(",", ":")))
    index_path = OUT / "data" / "index.json"
    rows = [r for r in json.loads(index_path.read_text()) if r["key"] != key]
    rows.append({"key": key, "id": data["id"], "dataset": "own", "duration": data["duration"],
                 "notes": len(na), "metrics": None})
    index_path.write_text(json.dumps(rows, indent=1))
    print(f"done: {key} ({dur:.0f} s, {len(notes)} notes heard). Reload the dashboard.")


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve(), sys.argv[3] if len(sys.argv) > 3 else Path(sys.argv[1]).stem)
