"""Causal position/tempo experiments on the validation cache.

Run from experiments/ with ../.venv-bench/bin/python -B team/asst_b_pred.py.
"""

import sys
from functools import partial
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import fastpred


# 146 ms availability delay, attacks picked ~16 ms early, half a 10 ms tick.
LEAD = .135


def track(times, beats, score, alpha):
    """Alpha-beta clock in matcher time. Return the last accepted state per event."""
    idx = np.searchsorted(score, beats).clip(max=len(score) - 1)
    states = np.empty((len(times), 4))
    start = times[0]
    pos = last = score[0]
    tempo = 2.
    anchor = 0
    ready = False
    rejected = None
    for i, (t, b, j) in enumerate(zip(times, beats, idx)):
        dt = t - start
        # DP interpolations and repeated notes of a chord carry no new phase.
        if score[j] == b and b != last and dt > .04:
            prior = pos + tempo * dt
            err = b - prior
            # Allow timing jitter plus uncertainty proportional to elapsed time.
            gate = max(.25, tempo * (.10 + .40 * dt))
            if not ready and 0 < b - last <= 8 * dt:
                pos, tempo = b, max((b - last) / dt, .25)
                ready = True
            elif abs(err) <= gate:
                pos = prior + alpha * err
                tempo = np.clip(tempo + .2 * err / max(dt, .25), .25, 8.)
            elif rejected is not None and 0 < b - rejected[1] <= 8 * (t - rejected[0]):
                # Two distinct onsets support a new clock, even after a tempo change.
                rate = (b - rejected[1]) / (t - rejected[0])
                tempo = max(.25, (tempo + rate) / 2)
                pos = b
            else:
                if rejected is None or b != rejected[1]:
                    rejected = t, b
                states[i] = start, pos, tempo, anchor
                continue
            start, last, anchor = t, b, j
            rejected = None
        states[i] = start, pos, tempo, anchor
    return states.T


def predict(c, report="nearest", *, alpha=.7, margin=.04):
    times, score = c["t_ev"], c["onsets"]
    ticks = np.arange(times[0], times[-1] + 1., fastpred.TICK)
    # Each tick can see only the last state already computed by that time.
    event = np.searchsorted(times, ticks, side="right") - 1
    start, pos, tempo, anchor = track(times, c["b_ev"], score, alpha)[:, event]
    phase = pos + tempo * (ticks - start + LEAD)
    if report == "ramp":
        out = phase
    elif report == "step":
        # The threshold for beat b is start + (b - pos)/tempo - LEAD - margin.
        j = np.searchsorted(score, phase + tempo * margin, side="right") - 1
        out = score[j.clip(min=0)]
    elif report == "nearest":
        midpoints = (score[:-1] + score[1:]) / 2
        out = score[np.searchsorted(midpoints, phase)]
    else:
        raise ValueError(report)
    # Before the first detection only the score's starting beat is known.
    if times[0] > 0:
        return np.r_[0., ticks], np.r_[score[0], out]
    return ticks, out


def main():
    data = fastpred.load("valid")
    methods = [
        ("current", fastpred.current),
        ("alpha-beta ramp", partial(predict, report="ramp")),
        ("step 40 ms", partial(predict, report="step", margin=.04)),
        ("step 80 ms", partial(predict, report="step", margin=.08)),
        ("nearest", predict),
    ]
    print(f"{'method':22}  pooled   acc@0.1  worst three (beats)")
    for name, fn in methods:
        r = fastpred.eval_set(fn, data)
        worst = ", ".join(f"{key.split('__')[-1]} {e:.3f}" for e, key in r["worst"])
        print(f"{name:22}  {r['pooled']:.4f}   {r['acc']:.4f}   {worst}", flush=True)


if __name__ == "__main__":
    main()
