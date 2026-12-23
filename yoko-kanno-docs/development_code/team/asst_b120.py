"""Assistant B tracker+reporter at the live 120 ms delay. Tune lead/cap on A, check B once. Compare with current submission."""
import sys
from itertools import product
from multiprocessing import Pool
from pathlib import Path
sys.path[:0] = [str(Path(__file__).parent), str(Path(__file__).parent.parent)]
sys.argv = sys.argv[:1]
import numpy as np
import asst_b2_tracker as C
import asst_c2_final as N
from fastpred import eval_path
from dev import dev_sets

C.LAT = 0.12
FA, FB, _, _ = dev_sets()


def job(args):
    key, c = args
    act, _ = N.load_onset_activations("ext", key, c)
    on, P, O = N.load_score_events(key)
    return key, C.track(act, on, P, O), on


def score(T, D, lead, cap):
    return float(np.concatenate([eval_path(*C.report(T[k][0], T[k][1], lead, cap), D[k]) for k in D]).mean())


if __name__ == "__main__":
    with Pool(3) as p:
        TA = {k: (ks, on) for k, ks, on in p.map(job, FA.items())}
        TB = {k: (ks, on) for k, ks, on in p.map(job, FB.items())}
    res = sorted((score(TA, FA, l, c), l, c) for l, c in product((0.06, 0.08, 0.1, 0.13, 0.16), (0.2, 0.3, 0.4)))
    for a, l, c in res[:3]:
        print("lead %.2f cap %.2f  A %.4f  B %.4f" % (l, c, a, score(TB, FB, l, c)))
    print("submission now (120 ms): A 0.1132  B 0.1502")
