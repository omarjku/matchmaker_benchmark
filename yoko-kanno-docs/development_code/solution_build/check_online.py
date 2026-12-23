import sys, numpy as np
sys.path[:0] = ["../team", "..", "."]
import asst_c2_final as N, si_online as S
from fastpred import load
for split, key in (("valid", sorted(load("valid"))[0]), ("ext", "asap__Ballades_4__Nikiforov13M")):
    act, _ = N.load_onset_activations(split, key)
    on, P, O = N.load_score_events(key)
    full = N.si_hmm_track(act, on, P, O, **N.DEFAULT_PARAMS)
    st = S.new_state(len(on))
    out = np.concatenate([S.si_hmm_step(act[f:f + 1], f, *st, on, P, O, **S.DEFAULT_PARAMS) for f in range(len(act))])
    print(key, len(act), "identical:", np.array_equal(out, full))
