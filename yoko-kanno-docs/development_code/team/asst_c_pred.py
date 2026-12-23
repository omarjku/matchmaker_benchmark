"""Causal onset-horizon position predictor (Assistant C).

Fixes the dominant error source identified in asst_c_report.md: unbounded
extrapolation overshoot between onsets (33.7% of total error) coupled with
the baseline's tempo-window dilution bug (11.0% overall, 56.1% on Vienna).

Two coupled changes to fastpred.predict, with zero newly tuned parameters
(using madmom's known physical look-ahead latency LATENCY = 0.146 s):
  1. Event-rate tempo (no silence dilution): update tempo only when b_ev
     changes, dividing (b_ev[j] - b_ev[k0]) by (t_change - t_ev[k0]) rather
     than (t - t_ev[k0]), and hold the last valid tempo across inter-onset gaps.
  2. Causal onset-horizon cap: at wall-clock time t, since no note after
     b_cur = b_ev[j] has arrived yet, the next score onset b_next = next(b_cur)
     cannot have been played before (t - lead). Therefore any score onset
     occurring at time t must lie within the blind-window horizon
     b_next + tempo * lead. Capping at the largest score onset <= that horizon
     parks cleanly on b_next during slow notes/rubato/rests while still
     bridging multiple in-flight notes during fast passages (IOI < lead).

Usage (from experiments/ with ../.venv-bench/bin/python):
  python team/asst_c_pred.py
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import fastpred

TICK = 0.01
WINDOW = 3.0
LATENCY = 0.146  # madmom piano CNN physical look-ahead latency (s)


def predict(t_ev, b_ev, onsets, lead=LATENCY, window=WINDOW):
    """Causal per-frame position prediction with onset-horizon cap.

    At every 10 ms tick t, uses ONLY (t_ev, b_ev) entries with t_ev <= t
    plus the static score onset array `onsets`.
    """
    ticks = np.arange(t_ev[0], t_ev[-1] + 1.0, TICK)
    out = np.empty_like(ticks)
    j, k0 = 0, 0
    t_change, last = t_ev[0], b_ev[0]
    tempo = 0.0

    for n, t in enumerate(ticks):
        changed = False
        while j + 1 < len(t_ev) and t_ev[j + 1] <= t:
            j += 1
            if b_ev[j] != last:
                last, t_change = b_ev[j], t_ev[j]
                changed = True

        if changed:
            while t_ev[k0] < t_change - window and k0 < j:
                k0 += 1
            dt = t_change - t_ev[k0]
            if dt > 0.5:
                tempo = min(max((b_ev[j] - b_ev[k0]) / dt, 0.0), 8.0)

        b_cur = b_ev[j]
        p = b_cur + tempo * (lead + t - t_change)

        i = np.searchsorted(onsets, b_cur, side="right")
        if i < len(onsets):
            b_next = onsets[i]
            ih = np.searchsorted(onsets, b_next + tempo * lead, side="right") - 1
            p = min(p, onsets[max(i, ih)])
        else:
            p = b_cur

        out[n] = p
    return ticks, out


def asst_c_pred(c, lead=LATENCY):
    """Predictor interface for fastpred.eval_set(fn, data)."""
    return predict(c["t_ev"], c["b_ev"], c["onsets"], lead=lead)


def check_causality(data):
    """Verify strict causality: mutating future events and stripping gt_* leaves t <= t_cut identical."""
    rng = np.random.default_rng(0)
    for k in sorted(data.keys())[:5]:
        c = data[k]
        t_ev, b_ev, onsets = c["t_ev"], c["b_ev"], c["onsets"]
        clean_c = {"t_ev": t_ev.copy(), "b_ev": b_ev.copy(), "onsets": onsets.copy()}
        t_ref, b_ref = asst_c_pred(clean_c)

        for frac in (0.2, 0.5, 0.8):
            t_cut = float(t_ev[0] + frac * (t_ev[-1] - t_ev[0]))
            fut = t_ev > t_cut
            b_mut = b_ev.copy()
            b_mut[fut] = b_mut[fut] + rng.uniform(-50.0, 50.0, size=fut.sum())
            mut_c = {"t_ev": t_ev.copy(), "b_ev": b_mut, "onsets": onsets.copy()}
            t_m, b_m = asst_c_pred(mut_c)
            mask = t_ref <= t_cut
            assert np.array_equal(t_ref[mask], t_m[mask]), f"tick mismatch on {k}"
            assert np.array_equal(b_ref[mask], b_m[mask]), f"CAUSALITY VIOLATION on {k} at t={t_cut}"


def main():
    data = fastpred.load("valid")
    check_causality(data)
    print("Causality check PASSED (bit-for-bit invariant to future mutations, no gt_* access).")

    base = fastpred.eval_set(fastpred.current, data)
    ours = fastpred.eval_set(asst_c_pred, data)
    print(f"\nBaseline (fastpred.current, lead=0.15): {base}")
    print(f"Assistant C fix (onset-horizon,    lead=0.146): {ours}")

    print("\nPer-dataset pooled MAE (score beats):")
    for ds in ("asap", "batik", "vienna"):
        sub = {k: v for k, v in data.items() if k.startswith(ds + "__")}
        rb = fastpred.eval_set(fastpred.current, sub)
        ro = fastpred.eval_set(asst_c_pred, sub)
        print(f"  {ds:<8}: {rb['pooled']:.4f} -> {ro['pooled']:.4f} "
              f"(acc@0.1: {rb['acc']:.4f} -> {ro['acc']:.4f})")


if __name__ == "__main__":
    main()
