"""Black-box causality check of a submission through the real Matchmaker pipeline (Track D).

Runs the submission on a full valid performance and on streams cut at random times. A causal
follower must give the identical alignment path (times and positions) before each cut.
The last 0.1 s before a cut is skipped: the stream may pad the final partial hop.
Usage (one submission per process, from code/matchmaker_benchmark):
  python asst_a_causal_check.py <submission_dir> <audio|midi> <piece_id> [<piece_id> ...] [--cuts N]
Valid data is read from MATCHMAKER_DATA_DIR (default ~/data). Never use eval pieces here.
"""
import argparse
import csv
import importlib.util
import os
import sys
import tempfile
from pathlib import Path

import numpy as np

BENCH = Path(__file__).resolve().parents[2] / "code" / "matchmaker_benchmark"
DATA = Path(os.environ.get("MATCHMAKER_DATA_DIR", "~/data")).expanduser()
MARGIN = 0.1


def load_submission(folder):
    sys.path.insert(0, str(folder))
    spec = importlib.util.spec_from_file_location("submission_solution", folder / "solution.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)  # registers the method with matchmaker


def method_name(folder):
    text = (folder / "solution.py").read_text()
    i = text.index("register_method(")
    return text[i:].split('"')[1]


def run(method, score, perf, input_type):
    from matchmaker import Matchmaker
    mm = Matchmaker(score_file=str(score), performance_file=str(perf), input_type=input_type,
                    method=method, wait=False, unfold_score=True)
    list(mm.run(verbose=False))
    wp = mm.score_follower.alignment_path
    return np.stack([wp[0].astype(float), wp[1].astype(float)]).T


def cut_audio(src, t_cut, dst):
    import librosa
    import soundfile as sf
    y, sr = librosa.load(str(src), sr=44100, mono=True)
    sf.write(str(dst), y[: int(t_cut * sr)] if t_cut else y, sr)


def cut_midi(t_cut):
    """Truncate the MIDI message stream at t_cut (None restores the full stream).

    Matchmaker orders messages with an unstable np.argsort, so a rewritten (shorter) file can
    reorder equal-time messages anywhere in the piece. Cutting the already-sorted message list
    keeps the prefix identical, which is exactly what a live stream delivers up to t_cut.
    """
    import matchmaker.io.midi as mio
    from matchmaker.utils.symbolic import midi_messages_from_performance as full

    def cut(perf):
        msgs, times = full(perf)
        keep = times <= t_cut
        return msgs[keep], times[keep]

    mio.midi_messages_from_performance = full if t_cut is None else cut


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("submission")
    ap.add_argument("input_type", choices=["audio", "midi"])
    ap.add_argument("pieces", nargs="+")
    ap.add_argument("--cuts", type=int, default=2)
    a = ap.parse_args()
    folder = Path(a.submission).resolve()
    load_submission(folder)
    method = method_name(folder)
    rows = {r["piece_id"]: r for r in csv.DictReader(open(BENCH / "data/folds/valid.csv"))}
    rng = np.random.default_rng(11)
    ok = n = 0
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        for pid in a.pieces:
            r = rows[pid]  # KeyError if the piece is not in the valid fold
            ds = r["dataset"]
            score = DATA / ds / r["xml_score"]
            if a.input_type == "audio":
                src = DATA / ds / r["audio_performance"]
                full = tmp / "full.wav"
                cut_audio(src, None, full)
            else:
                full = DATA / ds / r["midi_performance"]
            wf = run(method, score, full, a.input_type)
            dur = wf[-1, 0]
            for c in range(a.cuts):
                t_cut = float(rng.uniform(0.15, 0.85) * dur)
                if a.input_type == "audio":
                    part = tmp / f"cut{c}.wav"
                    cut_audio(src, t_cut, part)
                else:
                    part = full
                    cut_midi(t_cut)
                wc = run(method, score, part, a.input_type)
                if a.input_type == "midi":
                    cut_midi(None)
                lim = t_cut - MARGIN
                A, B = wf[wf[:, 0] <= lim], wc[wc[:, 0] <= lim]
                same = A.shape == B.shape and np.array_equal(A, B)
                n += 1
                ok += same
                first = None
                if not same:
                    m = min(len(A), len(B))
                    diff = np.nonzero(np.any(A[:m] != B[:m], axis=1))[0]
                    first = A[diff[0]] if len(diff) else (A.shape, B.shape)
                print(f"{pid} cut {t_cut:7.2f}s rows {len(A)}/{len(B)} identical={same} first_diff={first}", flush=True)
    print(f"CAUSAL {ok}/{n} {method}")


if __name__ == "__main__":
    main()
