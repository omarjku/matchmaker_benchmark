"""Two offline tests: can a hybrid of two score followers help?

Test 1, error correlation: do two followers make their mistakes on the same notes?
Test 2, perfect switch:    at every note, use the follower that is closer to the truth.
                           It looks at the ground truth, so it is NOT a real follower. It is the
                           best result that ANY switch between the two followers could reach.

Run:  python hybrid_tests.py      (needs only Python 3 and numpy; takes a few seconds)
Data: data/<method>/wp_<piece>.tsv       predicted score position (beats) over time (seconds)
      data/ground_truth/gt_<piece>.tsv   true score position of every annotated onset
"""
import csv
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
PIECES = range(1, 21)  # the 20 pieces of the public "valid" fold
TOLERANCE = 0.1        # beats
PAIRS = [
    ("hmm", "arzt"), ("hmm", "dixon"), ("hmm", "pthmm"), ("arzt", "dixon"), ("pthmm", "arzt"), ("pthmm", "dixon"),
    ("hmm", "dannenberg"), ("arzt", "dannenberg"), ("hmm", "our_midi_v3"), ("arzt", "our_midi_v3"),
]


def piece_errors(method, piece):
    """Absolute error in beats at each true onset, using the last position reported up to that time."""
    path = np.loadtxt(DATA / method / f"wp_{piece}.tsv", skiprows=1, ndmin=2)
    truth = np.loadtxt(DATA / "ground_truth" / f"gt_{piece}.tsv", skiprows=1, ndmin=2)
    path = path[np.argsort(path[:, 0], kind="stable")]
    path = path[np.r_[path[1:, 0] != path[:-1, 0], True]]  # same time twice: keep the last report
    last = np.searchsorted(path[:, 0], truth[:, 0], "right") - 1
    return np.abs(path[np.maximum(last, 0), 1] - truth[:, 1])


def errors(method):
    """Errors of all pieces in one list. Must agree with the official benchmark score."""
    e = np.concatenate([piece_errors(method, k) for k in PIECES])
    official = json.loads((DATA / method / "metrics.json").read_text())["summary_all"]["mean_b"]
    assert abs(e.mean() - official) < 1e-4, f"{method}: {e.mean():.5f} here, {official} in metrics.json"
    return e


def top_share(e):
    """Share of the total error that comes from the worst 1% of the notes."""
    return np.sort(e)[::-1][: len(e) // 100].sum() / e.sum()


def compare(a, b):
    ok_a, ok_b = a <= TOLERANCE, b <= TOLERANCE
    return {
        "mean_error_A": a.mean(),
        "mean_error_B": b.mean(),
        "error_correlation": np.corrcoef(a, b)[0, 1],     # test 1
        "perfect_switch_error": np.minimum(a, b).mean(),  # test 2
        "both_ok": (ok_a & ok_b).mean(),
        "only_A_ok": (ok_a & ~ok_b).mean(),
        "only_B_ok": (~ok_a & ok_b).mean(),
        "both_wrong": (~ok_a & ~ok_b).mean(),
        "worst_1pct_share_A": top_share(a),
        "worst_1pct_share_B": top_share(b),
    }


if __name__ == "__main__":
    e = {m: errors(m) for m in sorted({m for pair in PAIRS for m in pair})}
    rows = [{"A": a, "B": b, "notes": len(e[a]), **{k: f"{v:.5f}" for k, v in compare(e[a], e[b]).items()}}
            for a, b in PAIRS]
    with open(HERE / "results.csv", "w", newline="") as f:
        w = csv.DictWriter(f, rows[0])
        w.writeheader()
        w.writerows(rows)
    print(f"{'A':12}{'B':13}{'err A':>9}{'err B':>9}{'corr':>7}{'switch':>9}{'only A ok':>11}{'only B ok':>11}{'both wrong':>12}")
    for r in rows:
        x = {k: float(v) for k, v in r.items() if k not in "AB"}
        print(f"{r['A']:12}{r['B']:13}{x['mean_error_A']:9.5f}{x['mean_error_B']:9.5f}{x['error_correlation']:7.2f}"
              f"{x['perfect_switch_error']:9.5f}{x['only_A_ok']:11.2%}{x['only_B_ok']:11.2%}{x['both_wrong']:12.2%}")
