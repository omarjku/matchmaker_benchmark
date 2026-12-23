"""Tune the NID reporter on dev_A + new_even_fixed + the stress suite (valid printed as a sanity check only).
Choose by dev_A mean with tracking not worse anywhere. The follower runs once per piece.
Usage: python sweep.py
"""
import itertools
import time

import numpy as np

import harness as H
from nid import NID_PARAMS, nid_report

STRESS = ["stress:" + c for c in ("clean", "skip_2s", "skip_4s", "skip_6s", "repeat_4_8s", "wrong_pitch_5pct", "drop_5pct",
                                   "insert_5pct", "trill_tremolo", "tempo_08x", "tempo_125x", "pause_3_5s")]
TUNE = ("dev_A", "new_even", *STRESS, "valid")


def main():
    data = {}
    for s in TUNE:
        its = H.load(s)
        data[s] = [(it, H.follow(it)) for it in its]

    def run(params):
        out = []
        for s in TUNE:
            rows = []
            for it, ks in data[s]:
                beats = it["on"][ks] if params is None else nid_report(
                    it["p_arr"], it["t_arr"], ks, it["on"], it["s_lo"], it["s_hi"], **params)
                rows.append(H.evaluate(it, ks, beats))
            out.append(H.EM.summarize(rows))
        return out

    def show(label, params):
        t0 = time.perf_counter()
        res = run(params)
        st = res[2:-1]
        trs, ns = sum(r["tracked"] for r in st), sum(r["n"] for r in st)
        sm = np.mean([r["mean_b"] for r in st])
        print(f"{label:30s} | dev_A {H.fmt(res[0])} acc01 {res[0]['acc01']:.4f} | new_even {H.fmt(res[1])} | "
              f"stress {trs}/{ns} avg {sm:.5f} | valid(sanity) {H.fmt(res[-1])} ({time.perf_counter() - t0:.0f}s)", flush=True)

    show("follower only", None)
    for order, F, W in itertools.product((1, 0), (2, 3, 4, 5, 6), (0, 2, 4, 8)):
        show(f"order={order} F={F} W={W}", dict(W=W, F=F, dt_max=1.0, order=order))
    for dt in (0.5, 2.0):
        show(f"order=1 F=4 W=4 dt={dt}", dict(W=4, F=4, dt_max=dt, order=1))

if __name__ == "__main__":
    main()
