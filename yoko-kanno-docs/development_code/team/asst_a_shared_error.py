"""How much of a follower's error falls where every reference follower is also wrong (valid fold, per annotated onset).

envelope = min over reference runs of the per-onset error: what the best reference achieves at that onset, with hindsight
choice of reference. Error of the target at onsets where even the envelope exceeds a threshold is shared with every reference
(MIDI references read the exact notes), so it points at score/label issues or genuinely ambiguous music, not at audio detection.
Usage: python asst_a_shared_error.py <target_run_dir> <ref_run_dir> [<ref_run_dir> ...]
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from asst_a_complementarity import errs  # noqa: E402  (same scoring rule; reproduces official means)

T, refs = Path(sys.argv[1]), [Path(p) for p in sys.argv[2:]]
et, env, piece = [], [], []
for k in range(1, 21):
    e = errs(T, k)
    et.append(e)
    env.append(np.min([errs(r, k) for r in refs], axis=0))
    piece.append(np.full(len(e), k))
et, env, piece = map(np.concatenate, (et, env, piece))
print(f'target {T.name}: mean {et.mean():.5f}, mass {et.sum():.1f} beats over {len(et)} onsets; {len(refs)} references')
print(f'reference envelope (best reference per onset, hindsight): mean {env.mean():.5f}')
for thr in (0.1, 0.5, 1.0):
    m = env > thr
    print(f'  onsets where every reference errs > {thr}: {m.mean():.4f} of onsets, hold {et[m].sum() / et.sum():.1%} of target mass')
print(f'  target mass not explained by the envelope, sum max(0, e - env): {np.maximum(0, et - env).sum():.1f} beats')
k = np.bincount(piece, et)
worst = np.argsort(k)[::-1][:3]
for w in worst:
    m = piece == w
    print(f'  piece {w}: target mass {k[w]:.1f}, envelope mass there {env[m].sum():.1f}')
