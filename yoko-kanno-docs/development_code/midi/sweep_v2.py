"""TUNE-only ablation around allow_sub_skip=0 (valid, dev_A, new_even_snap1ms).

Never touches dev_B or new_odd.
"""
import sys
import time
from pathlib import Path

import numpy as np

EXP_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EXP_DIR / "midi"))
import eval_midi as EM
import si_midi as SM


def snap_1ms(it):
    gt_t = it["gt_t"].copy()
    t_arr = it["t_arr"]
    idx = np.searchsorted(t_arr, gt_t, "left")
    for i in range(len(gt_t)):
        best = gt_t[i]
        bd = 1e-3
        for j in (idx[i] - 1, idx[i]):
            if 0 <= j < len(t_arr):
                d = abs(t_arr[j] - gt_t[i])
                if d < bd:
                    bd = d
                    best = t_arr[j]
        gt_t[i] = best
    return dict(it, gt_t=gt_t)


def eval_tune(valid_its, deva_its, newe_its, params, label):
    t0 = time.perf_counter()
    sv, rv = EM.run_items(valid_its, params=params)
    sa, ra = EM.run_items(deva_its, params=params)
    sn, rn = EM.run_items(newe_its, params=params)
    dt = time.perf_counter() - t0
    print(
        f"{label:30s} | "
        f"val {sv['tracked']:2d}/20 {sv['mean_b']:.5f} | "
        f"devA {sa['tracked']:3d}/146 {sa['mean_b']:.5f} a1={sa['acc01']:.4f} | "
        f"newE {sn['tracked']:2d}/23 {sn['mean_b']:.5f} | "
        f"j={sv['jumps']+sa['jumps']+sn['jumps']} ({dt:.1f}s)",
        flush=True,
    )


def main():
    valid_its = EM.load_split("valid")
    deva_its = EM.load_split("dev_A")
    newe_its = [snap_1ms(it) for it in EM.load_split("new_even")]
    EM.run_items(valid_its[:2], params=dict(SM.PARAMS, allow_sub_skip=0))

    base = dict(SM.PARAMS, allow_sub_skip=0)
    eval_tune(valid_its, deva_its, newe_its, base, "BASE sub_skip=0")

    tests = [
        ("c_extra=0.45", dict(c_extra=0.45)),
        ("c_extra=0.85", dict(c_extra=0.85)),
        ("c_extra=1.10", dict(c_extra=1.10)),
        ("c_extra_rep=0.30", dict(c_extra_rep=0.30)),
        ("c_extra_rep=0.10", dict(c_extra_rep=0.10)),
        ("c_extra_rep=0.00", dict(c_extra_rep=0.00)),
        ("c_miss_prev=0.30", dict(c_miss_prev=0.30)),
        ("c_miss_prev=0.75", dict(c_miss_prev=0.75)),
        ("c_miss_prev=1.00", dict(c_miss_prev=1.00)),
        ("skip_base=0.20,note=0.30", dict(skip_base=0.20, skip_note=0.30)),
        ("skip_base=0.60,note=0.60", dict(skip_base=0.60, skip_note=0.60)),
        ("skip_base=0.80,note=0.80", dict(skip_base=0.80, skip_note=0.80)),
        ("skip_base=1.20,note=0.80", dict(skip_base=1.20, skip_note=0.80)),
        ("lam_fast=0.8", dict(lam_fast=0.8)),
        ("lam_fast=1.2", dict(lam_fast=1.2)),
        ("lam_fast=3.0", dict(lam_fast=3.0)),
        ("lam_fast=4.5,fcap=6,add=2", dict(lam_fast=4.5, fast_cap=6.0, fast_cap_skip_add=2.0)),
        ("lam_slow=0.0,pcap=0.0", dict(lam_slow=0.0, pause_cap=0.0)),
        ("lam_slow=0.15,pcap=0.5", dict(lam_slow=0.15, pause_cap=0.5)),
        ("fast_cap=6.0,add=2.0", dict(fast_cap=6.0, fast_cap_skip_add=2.0)),
        ("chord_soft=0.08,age=2.0", dict(chord_soft_dt=0.08, chord_age_pen=2.0)),
        ("chord_soft=0.30,age=0.5", dict(chord_soft_dt=0.30, chord_age_pen=0.5)),
        ("chord_age_pen=0.0", dict(chord_age_pen=0.0)),
        ("tempo_alpha=0.35", dict(tempo_alpha=0.35)),
        ("tempo_alpha=0.12", dict(tempo_alpha=0.12)),
        ("tau0=0.03", dict(tau0=0.03)),
        ("tau0=0.10", dict(tau0=0.10)),
        ("stay_decay=0.3", dict(stay_decay=0.3)),
    ]
    for label, upd in tests:
        eval_tune(valid_its, deva_its, newe_its, dict(base, **upd), label)


if __name__ == "__main__":
    main()
