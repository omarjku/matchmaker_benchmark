"""Shrink the pickled note-array caches to compressed npz with only the numeric fields the probes use."""
import pickle, sys, numpy as np
FIELDS = ["onset_beat", "duration_beat", "pitch", "alter", "ks_fifths", "ks_mode", "ts_beats"]
def pack(arrs, out):
    off = np.cumsum([0] + [len(a) for a in arrs])
    np.savez_compressed(out, offsets=off, **{f: np.concatenate([a[f] for a in arrs]).astype(np.float32) for f in FIELDS})
src, kind = sys.argv[1], sys.argv[2]
D = pickle.load(open(src, "rb"))  # self-generated cache
keys = list(D)
if kind == "difficulty":
    pack([D[k][0] for k in keys], "out/difficulty_part0.npz"); pack([D[k][1] for k in keys], "out/difficulty_all.npz")
else:
    pack([D[k][1] for k in keys], "out/composer_notes.npz")
np.save(f"out/{kind}_keys.npy", np.array(keys))
