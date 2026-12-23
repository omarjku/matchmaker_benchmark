"""Independent check of asst_c2_final: (1) causality by future scrambling, (2) dev folds unseen by Assistant C."""
import sys
from multiprocessing import Pool
from pathlib import Path
sys.path[:0] = [str(Path(__file__).parent), str(Path(__file__).parent.parent)]
sys.argv = sys.argv[:1]
import numpy as np
from fastpred import eval_set, load
import vpred
import asst_c2_final as N
from dev import dev_sets, tag

FA, FB, H, _ = dev_sets()
SEEN = set(load("ext"))  # the 40 pieces Assistant C tuned on
V = tag(load("valid"))


def causal_check(split, key):
    act, _ = N.load_onset_activations(split, key)
    on, P, O = N.load_score_events(key)
    full = N.si_hmm_track(act, on, P, O, **N.DEFAULT_PARAMS)
    rng = np.random.default_rng(0)
    for F in (len(act) // 4, len(act) // 2):
        a2 = act.copy()
        a2[F:] = rng.random(a2[F:].shape, dtype=np.float32)
        out = N.si_hmm_track(a2, on, P, O, **N.DEFAULT_PARAMS)
        assert np.array_equal(out[:F], full[:F]), f"NOT causal at F={F} {key}"
    return True


def run(args):
    split, D = args
    def f(c):
        act, _ = N.load_onset_activations(split, c["key"], c)
        on, P, O = N.load_score_events(c["key"])
        return vpred.ceil_cap(N.track_piece(act, on, P, O), 0.09, 0.03, 0.25)
    def g(c):
        act, _ = N.load_onset_activations(split, c["key"], c)
        on, P, O = N.load_score_events(c["key"])
        return N.ceil_cap_hold(N.track_piece(act, on, P, O))
    r1, r2 = eval_set(f, D), eval_set(g, D)
    return len(D), r1["pooled"], r2["pooled"], r1["acc"], r1["worst"]


if __name__ == "__main__":
    print("causal:", causal_check("valid", sorted(V)[0]), causal_check("ext", sorted(FB)[3]))
    sets = {"valid": ("valid", V), "A unseen-by-Assistant C": ("ext", {k: c for k, c in FA.items() if k not in SEEN}),
            "B unseen-by-Assistant C": ("ext", {k: c for k, c in FB.items() if k not in SEEN}),
            "A all": ("ext", FA), "B all": ("ext", FB)}
    with Pool(3) as p:
        for name, r in zip(sets, p.map(run, sets.values())):
            print("%-18s n=%3d  ceil_cap %.4f  hold %.4f  acc %.3f  worst %s" % (name, *r[:4], r[4][:2]))
