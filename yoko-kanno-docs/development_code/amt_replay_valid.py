"""Score transcriber + note-follower pipelines on the VALIDATION fold (audio GT).

For transcriber M, notes come from experiments/amt/M/out/<key>.json. Every
onset is delayed by the model's latency L (it cannot report a note before
then), written to a MIDI file, and streamed through a symbolic follower.
Scoring is the benchmark's own run_piece with input_type="audio", so the
ground truth and the 1-beat tracking rule match the audio leaderboard.

Usage (benchmark repo root, benchmark venv):
  python ../../experiments/amt_replay_valid.py MODEL LATENCY_S follower [follower ...]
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
import matchmaker_eval.run_submission as rs
from matchmaker import Matchmaker
from matchmaker_eval.folds import load_fold

AMT = Path(__file__).parent / "amt"


def register_submissions():
    for sol in (REPO / "submissions").glob("*/solution.py"):
        if not sol.parent.name.startswith("_"):
            spec = importlib.util.spec_from_file_location(f"sub_{sol.parent.name}", sol)
            spec.loader.exec_module(importlib.util.module_from_spec(spec))


def write_midi(notes, latency, path):
    # partitura's writer: matchmaker's MIDI stream misreads pretty_midi's two-track files
    na = np.array([(max(float(on) + latency, 0.0),
                    0.1 if off is None else max(float(off) - float(on), 0.03),
                    int(p), int(v or 64), f"n{i}")
                   for i, (on, p, v, off) in enumerate(notes)],
                  dtype=[("onset_sec", "f4"), ("duration_sec", "f4"), ("pitch", "i4"),
                         ("velocity", "i4"), ("id", "U12")])
    pt.save_performance_midi(pt.performance.PerformedPart.from_note_array(na), str(path))


COMP = float(os.environ.get("COMP", 0))     # seconds of delay to compensate
WINDOW = float(os.environ.get("WINDOW", 3))  # seconds of past path used for tempo


def add_latency_compensation(follower, comp, window):
    """Predict the position `comp` seconds ahead, causally.

    tempo = beats/s over the last `window` s of the follower's own output.
    Between position changes the prediction keeps advancing with elapsed time
    (needs a follower called every frame, e.g. pthmm's 10 ms windows), and it
    is capped at the next score onset so it never runs past an unplayed note.
    """
    raw_get = follower.get_current_position
    sp = np.asarray(follower.score_positions, dtype=float)
    hist, last = [], {"pos": None, "t": 0.0}

    def compensated():
        pos, t = raw_get(), follower.current_perf_time
        if pos != last["pos"]:
            last.update(pos=pos, t=t)
        hist.append((t, pos))
        while len(hist) > 2 and hist[0][0] < t - window:
            hist.pop(0)
        t0, p0 = hist[0]
        tempo = min(max((pos - p0) / (t - t0), 0.0), 8.0) if t - t0 > 0.5 else 0.0
        nxt = sp[np.searchsorted(sp, pos, side="right")] if pos < sp[-1] else pos
        return min(pos + tempo * (comp + t - last["t"]), nxt)

    follower.get_current_position = compensated


def main(model, latency, followers):
    register_submissions()
    pieces = load_fold("valid", input_type="audio")
    out = AMT / model / "scores"
    out.mkdir(exist_ok=True)
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        for i, piece in enumerate(pieces, 1):
            key = piece.piece_id.replace("/", "__")
            notes = json.loads((AMT / model / "out" / f"{key}.json").read_text())["notes"]
            midi = Path(tmp) / f"{key}.mid"
            write_midi(notes, latency, midi)

            def mm_on_transcription(**kw):
                kw.update(input_type="midi", performance_file=str(midi))
                mm = Matchmaker(**kw)
                if COMP:
                    add_latency_compensation(mm.score_follower, COMP, WINDOW)
                return mm

            for f in followers:
                rs.Matchmaker = mm_on_transcription
                try:
                    m = rs.run_piece(f, piece, "audio", i, Path(tmp), False)
                except Exception as e:  # one bad piece must not stop the sweep
                    m = {"mean_b": float("nan"), "tracked": False, "error": repr(e)}
                rs.Matchmaker = Matchmaker
                rows.append(dict(piece=piece.piece_id, follower=f, mean_b=m["mean_b"],
                                 acc01=m.get("accuracy_0.1b"), tracked=m["tracked"]))
                print(f"{piece.piece_id[:40]:40s} {f:12s} {'TRACKED' if m['tracked'] else 'LOST   '} "
                      f"{m['mean_b']:.3f}", flush=True)
    tag = f"lat{int(round(latency * 1000))}ms" + (f"_comp{int(COMP * 1000)}w{WINDOW:g}" if COMP else "")
    (out / f"{tag}.json").write_text(json.dumps(rows, indent=1))
    print(f"\n{model} {tag}: follower  tracked/20  mean_b  acc@0.1b")
    for f in followers:
        r = [x for x in rows if x["follower"] == f]
        print(f"  {f:12s} {sum(x['tracked'] for x in r):2d}/20  {np.nanmean([x['mean_b'] for x in r]):.3f}"
              f"  {np.nanmean([x['acc01'] or np.nan for x in r]):.3f}")


if __name__ == "__main__":
    main(sys.argv[1], float(sys.argv[2]), sys.argv[3:] or ["pthmm", "dannenberg", "yoko-kanno"])
