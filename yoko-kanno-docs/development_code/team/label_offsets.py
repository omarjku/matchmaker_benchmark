"""Label clean-up, tracker-free: per recording, find the constant clock offset between audio and labels from
audio evidence only (onset activations at the labelled times for the score pitches; Assistant B's method, whole piece).
Accept a shift only if |shift| >= 0.1 s and the pitch support at the shift is >= 1.5x the support at 0.
Writes team/label_offsets.json {key: shift_s}. Same rule can be applied unchanged to sealed test labels."""
import json, sys
from multiprocessing import Pool
from pathlib import Path
sys.path[:0] = [str(Path(__file__).parent), str(Path(__file__).parent.parent)]
sys.argv = sys.argv[:1]
import numpy as np
import asst_c2_final as N
from fastpred import load
from dev import dev_sets

FPS, PAD = 50, 100  # +-2 s


def offset(act, on, pitches, offsets, gt_t, gt_b):
    i = np.searchsorted(on, gt_b)
    frame = np.rint(gt_t * FPS).astype(int)
    ok = (frame >= PAD) & (frame + PAD < len(act)) & (i < len(on))
    ok &= on[np.clip(i, 0, len(on) - 1)] == gt_b
    ix = np.flatnonzero(ok)
    if len(ix) < 20:
        return 0.0, 0.0
    sizes = np.diff(offsets)[i[ix]]
    f = np.repeat(frame[ix], sizes)
    p = np.concatenate([pitches[offsets[j]:offsets[j + 1]] for j in i[ix]])
    w = np.repeat(1 / np.maximum(sizes, 1), sizes)
    sup = np.array([(act[f + d, p] * w).sum() for d in range(-PAD, PAD + 1)])
    best = int(sup.argmax())
    shift = (best - PAD) / FPS
    ratio = sup[best] / max(sup[PAD], 1e-9)
    return (shift if abs(shift) >= 0.1 and ratio >= 1.5 else 0.0), float(ratio)


def job(a):
    split, key, c = a
    if split == "new":
        act = np.load(Path(__file__).resolve().parents[2] / f"external_data/_runs/notes_L5/act/{key}.npz")["onset"].astype(np.float32)
    else:
        act, _ = N.load_onset_activations(split, key, c)
    on, P, O = N.load_score_events(key)
    s, r = offset(act, on, P, O, c["gt_t"], c["gt_b"])
    return key, s, r


if __name__ == "__main__":
    import ceiling as K
    FA, FB, _, _ = dev_sets()
    items = [("valid", k, c) for k, c in load("valid").items()] + [("ext", k, c) for k, c in {**FA, **FB}.items()] \
        + [("new", k, c) for k, c in K.new_dev().items()]
    with Pool(3) as p:
        r = p.map(job, items)
    out = {k: s for k, s, _ in r}
    json.dump(out, open(Path(__file__).with_name("label_offsets.json"), "w"), indent=1)
    moved = [(k, s, round(q, 1)) for k, s, q in r if s]
    print(len(moved), "of", len(r), "recordings shifted; shifts:", sorted({s for _, s, _ in moved}))
    for m in moved[:60]:
        print(" ", m)
