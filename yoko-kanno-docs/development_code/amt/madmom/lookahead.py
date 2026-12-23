"""madmom piano CNN with less look-ahead (lower delay), VALIDATION fold.

The CNN sees 11 frames (t-5..t+5, 20 ms each). For look-ahead L < 5, frames
after t+L are replaced by a copy of frame t+L, so output t needs audio only up
to t+L: delay = 46 ms (half window) + L*20 ms instead of 146 ms.

  ../../../.venv-amt-madmom/bin/python lookahead.py L [keys...]
Writes ../madmom_L{L}/out/<key>.json (same format as madmom/out).
"""
import json
import sys
from pathlib import Path

import numpy as np
from madmom.features.notes import CNNPianoNoteProcessor

sys.path.insert(0, str(Path(__file__).parent))
from run import causal_notes  # noqa: E402

HERE = Path(__file__).resolve().parent
CHUNK = 2000


def activations(proc, path, L):
    pre, nn = proc.processors
    spec = np.asarray(pre(path), np.float32)  # already padded by 5 frames each side
    T = len(spec) - 10
    if L >= 5:
        return nn(spec)
    out = []
    for s in range(0, T, CHUNK):
        idx = np.arange(s, min(s + CHUNK, T))
        rows = idx[:, None] + np.minimum(np.arange(11), 5 + L)[None, :]  # clamp future frames
        win = spec[rows].reshape(-1, spec.shape[1])
        out.append(nn(win)[::11][: len(idx)])
    return np.concatenate(out)


def demo(proc, path):
    full = proc(path)
    same = activations(proc, path, 4.99 and 5)
    assert np.allclose(full, same), "L=5 must equal the normal CNN output"


if __name__ == "__main__":
    L = int(sys.argv[1])
    import os
    items = json.loads(Path(os.environ.get("AUDIO_LIST", HERE.parent / "valid_audio.json")).read_text())
    keys = set(sys.argv[2:]) or {it["key"] for it in items}
    proc = CNNPianoNoteProcessor()
    out = Path(os.environ.get("OUT_DIR", HERE.parent / f"madmom_L{L}" / "out"))
    out.mkdir(parents=True, exist_ok=True)
    for it in items:
        act_file = out.parent / "act" / f"{it['key']}.npz"
        if it["key"] not in keys or ((out / f"{it['key']}.json").exists() and act_file.exists()):
            continue
        act = activations(proc, it["audio"], L)
        act_file.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(act_file, onset=act[:, :, 1].astype(np.float16), frame=act[:, :, 0].astype(np.float16))
        (out / f"{it['key']}.json").write_text(json.dumps({"notes": causal_notes(act)}))
        print(it["key"], len(act), flush=True)
