"""Re-tune reporting for the live 120 ms delay: tune on dev fold A, check on fold B (validation untouched)."""
import sys
from itertools import product
from multiprocessing import Pool
from pathlib import Path
sys.path[:0] = [str(Path(__file__).parent), str(Path(__file__).parent.parent)]
sys.argv = sys.argv[:1]
import numpy as np
from fastpred import eval_path
import asst_c2_final as N
from dev import dev_sets

N.LAT = 0.12
FA, FB, _, _ = dev_sets()
PATHS = {}


def tracked(split_set):
    out = {}
    for k, c in split_set.items():
        act, _ = N.load_onset_activations("ext", k, c)
        on, P, O = N.load_score_events(k)
        out[k] = N.track_piece(act, on, P, O)
    return out


def score(args):
    tr, D, (lead, H, s_hold) = args
    e = np.concatenate([eval_path(*N.ceil_cap_hold(tr[k], lead, 0.03, H, s_hold), D[k]) for k in D])
    return float(e.mean())


if __name__ == "__main__":
    with Pool(3) as p:
        TA = dict(zip(FA, p.map(lambda k: None, []))) if False else None
    TA, TB = tracked(FA), tracked(FB)
    grid = list(product((0.03, 0.05, 0.065, 0.08, 0.09, 0.11), (0.15, 0.25, 0.4), (0.04, 0.06, 0.08, 0.1)))
    with Pool(3) as p:
        ra = p.map(score, [(TA, FA, g) for g in grid])
    best = sorted(zip(ra, grid))[:5]
    for a, g in best:
        print("lead %.3f H %.2f hold %.2f   A %.4f  B %.4f" % (*g, a, score((TB, FB, g))))
    print("current (0.09, 0.25, 0.08): A %.4f  B %.4f" % (score((TA, FA, (0.09, 0.25, 0.08))), score((TB, FB, (0.09, 0.25, 0.08)))))
