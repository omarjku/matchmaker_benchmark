"""Hard lower bounds on the benchmark's mean beat error, from the ground truth alone (Track D).

Scoring rule (matchmaker_eval): at every annotated onset t_i the benchmark takes the LAST
warping-path entry at or before t_i and scores |p - b_i| in denominator-note beats.

So any follower, even one that knows the future, outputs ONE value per path timestamp.
All annotations that fall between two consecutive path timestamps share that value.
  grid floor     : min over free values per group = sum of |b_i - group median|.
  monotone floor : the same, but the values may never decrease (L1 isotonic regression,
                   PAVA with block medians). Binds only followers that never move backwards.
Audio path timestamps: the follower's 50 Hz grid (taken from its wp file).
MIDI path timestamps : the note-on times (taken from the MIDI follower's wp file).
Usage: python asst_a_floors.py <run_dir> [<run_dir> ...]   (run dirs hold wp_<i>.tsv, gt_<i>.tsv)
"""
import sys
from pathlib import Path

import numpy as np


def load(f):
    a = np.loadtxt(f, skiprows=1, ndmin=2)
    return a[:, 0], a[:, 1]


def actual_errors(wt, wb, gt, gb):
    o = np.argsort(wt, kind="stable")
    wt, wb = wt[o], wb[o]
    keep = np.r_[wt[1:] != wt[:-1], True]          # last entry at duplicate timestamps
    wt, wb = wt[keep], wb[keep]
    i = np.searchsorted(wt, gt, side="right") - 1
    p = np.where(i >= 0, wb[np.maximum(i, 0)], wb[0])  # before the first entry: first value
    return np.abs(p - gb)


def groups(wt, gt):
    u = np.unique(wt)
    return np.searchsorted(u, gt, side="right") - 1    # group id = index of last path time <= t


def grid_floor(g, gb):
    tot = 0.0
    for k in np.unique(g):
        b = gb[g == k]
        tot += np.abs(b - np.median(b)).sum()
    return tot


def monotone_floor(g, gb):
    """L1 isotonic regression over groups ordered in time (PAVA, block = multiset, value = median)."""
    order = np.argsort(g, kind="stable")
    g, gb = g[order], gb[order]
    blocks = []                                       # [values (sorted list), median]
    for k in np.unique(g):
        vals = np.sort(gb[g == k])
        blocks.append([vals, np.median(vals)])
        while len(blocks) > 1 and blocks[-2][1] > blocks[-1][1]:
            v = np.sort(np.r_[blocks[-2][0], blocks[-1][0]])
            blocks[-2:] = [[v, np.median(v)]]
    return sum(np.abs(v - m).sum() for v, m in blocks)


def main(dirs):
    for d in map(Path, dirs):
        n = act = gf = mf = 0.0
        for gfile in sorted(d.glob("gt_*.tsv"), key=lambda f: int(f.stem.split("_")[1])):
            wfile = d / gfile.name.replace("gt_", "wp_")
            wt, wb = load(wfile)
            gt, gb = load(gfile)
            ok = np.isfinite(gt) & np.isfinite(gb)
            gt, gb = gt[ok], gb[ok]
            g = groups(wt, gt)
            n += len(gb)
            act += actual_errors(wt, wb, gt, gb).sum()
            gf += grid_floor(g, gb)
            mf += monotone_floor(g, gb)
        print(f"{d.name:28s} notes {int(n):6d}  actual {act / n:.5f}  grid floor {gf / n:.5f}"
              f"  monotone floor {mf / n:.5f}  actual/grid {act / max(gf, 1e-12):6.1f}x"
              f"  actual/monotone {act / max(mf, 1e-12):5.2f}x")


if __name__ == "__main__":
    main(sys.argv[1:])
