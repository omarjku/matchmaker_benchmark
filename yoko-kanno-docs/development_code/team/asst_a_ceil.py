"""'Next onset' reporting: the metric looks only at true onsets, so at time t the
ideal report is the upcoming score onset. Predict the current position p with the
local tempo (causal), then report the smallest score onset >= p - margin
(never below the matcher's own position)."""
import numpy as np
from fastpred import TICK, WINDOW


def ceil_predict(t_ev, b_ev, onsets, lead, margin=0.1):
    ticks = np.arange(t_ev[0], t_ev[-1] + 1.0, TICK)
    out = np.empty_like(ticks)
    j, k0, t_change, last = 0, 0, t_ev[0], b_ev[0]
    for n, t in enumerate(ticks):
        while j + 1 < len(t_ev) and t_ev[j + 1] <= t:
            j += 1
            if b_ev[j] != last:
                last, t_change = b_ev[j], t_ev[j]
        while t_ev[k0] < t - WINDOW and k0 < j:
            k0 += 1
        dt = t - t_ev[k0]
        tempo = min(max((b_ev[j] - b_ev[k0]) / dt, 0.0), 8.0) if dt > 0.5 else 0.0
        p = b_ev[j] + tempo * (lead + t - t_change)
        i = np.searchsorted(onsets, p - margin, side="left")
        out[n] = max(b_ev[j], onsets[i]) if i < len(onsets) else b_ev[j]
    return ticks, out
