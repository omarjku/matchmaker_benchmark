"""Causal SI-HMM replay on the team's 50 Hz activation clock."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from solution_build import si_online as si


# The kernel compares floating-point seconds. A threshold halfway between
# frames 3 and 4 accepts *all* four-frame repeats, including 0.12 - 0.04.
PARAMS = dict(si.DEFAULT_PARAMS, min_rep_dt=3.5 / si.FPS, pi_prior=.075, lam_fast=5.)
LAT = .146


def rasterize(heard, frames):
    """Binary fallback for cached (time known, MIDI pitch) pairs."""
    times, pitch = heard.T
    available = np.arange(frames) / si.FPS + LAT
    act = np.zeros((frames, 88), np.float32)
    index = np.searchsorted(available, times)
    keep = index < frames
    act[index[keep], pitch[keep].astype(int) - 21] = .99
    return act


def track(act, on, pitches, offsets):
    """Return one score index per frame, with -1 before the first match."""
    state = si.new_state(len(on))
    bounds = state[-1]  # best state, low and high active states
    ks = np.full(len(act), -1, np.int32)
    for f in range(len(act)):
        # State zero is normalized separately. Keep it out of the active
        # range, including after a frame with no viable score states.
        bounds[1] = 1
        si.si_hmm_step(act[f:f + 1], f, *state, on, pitches, offsets, **PARAMS)
        if bounds[0] > 0:
            ks[f] = bounds[0] - 1
            # From here a real state survives normalization on every frame.
            ks[f + 1:] = si.si_hmm_step(act[f + 1:], f + 1, *state, on, pitches, offsets, **PARAMS)
            break
    return ks


def report(ks, on, lead=.13, cap=.4):
    """Report at 10 ms ticks using the last available state and a trailing 3 s tempo."""
    ticks = np.arange(2 * len(ks))
    times = np.r_[0., ticks / 100 + LAT]
    out = np.full(len(times), on[0], float)
    changes = np.flatnonzero(np.diff(ks, prepend=-1))
    if not len(changes):
        return times, out

    # Work in integer ticks so the 0.5 s and 3 s boundaries are exact.
    events = 2 * changes
    now = ticks[events[0]:]
    j = np.searchsorted(events, now, side="right") - 1
    k = np.minimum(j, np.searchsorted(events, now - 300))
    age = now - events[j]
    span = now - events[k]
    indices = ks[changes]
    current = indices[j]
    beat = on[current]
    speed = (beat - on[indices[k]]) * 100 / np.maximum(span, 1)
    tempo = np.where(span > 50, np.clip(speed, 0., 8.), 0.)

    # A ceiling can jump across a long rest milliseconds after a short
    # note. Cross the midpoint instead. Once an attack is heard, even a
    # stopped tempo clock should target the next onset on this delayed feed.
    phase = beat + tempo * np.minimum(lead + age / 100, cap)
    nearest = np.searchsorted((on[1:] + on[:-1]) / 2, phase)
    out[1 + events[0]:] = on[np.minimum(np.maximum(nearest, current + 1), len(on) - 1)]
    return times, out


def predict(act, on, pitches, offsets):
    return report(track(act, on, pitches, offsets), on)
