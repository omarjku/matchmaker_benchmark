"""Round 3 tracker. Only the log-tempo EMA weight changes from v3."""
import numpy as np

import asst_b2_tracker as base


PARAMS = dict(base.PARAMS, tempo_alpha=.12)


def track(act, on, pitches, offsets):
    """Replay the same kernel and start-state guard as asst_b2_tracker.track."""
    state = base.si.new_state(len(on))
    bounds = state[-1]
    ks = np.full(len(act), -1, np.int32)
    for f in range(len(act)):
        # Until the first match, keep the separately normalized start state
        # out of the active range, even if the previous frame reset it.
        bounds[1] = 1
        base.si.si_hmm_step(act[f:f + 1], f, *state, on, pitches, offsets, **PARAMS)
        if bounds[0] > 0:
            ks[f] = bounds[0] - 1
            ks[f + 1:] = base.si.si_hmm_step(
                act[f + 1:], f + 1, *state, on, pitches, offsets, **PARAMS)
            break
    return ks
