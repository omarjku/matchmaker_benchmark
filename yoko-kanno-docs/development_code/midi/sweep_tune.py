"""Focused TUNE-only one-factor-at-a-time ablation for si_midi.py.

Splits used (strictly TUNE; NEVER touches dev_B or new_odd):
  - valid (20 pcs)
  - dev_A (146 pcs)
  - new_even (23 TRUSTED/REVIEW pcs, with <=1ms float-rounding snap for Assistant C clock mismatch)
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
        f"{label:28s} | "
        f"val {sv['tracked']:2d}/20 {sv['mean_b']:.5f} | "
        f"devA {sa['tracked']:3d}/146 {sa['mean_b']:.5f} a1={sa['acc01']:.4f} | "
        f"newE {sn['tracked']:2d}/23 {sn['mean_b']:.5f} | "
        f"j={sv['jumps']+sa['jumps']+sn['jumps']} ({dt:.1f}s)",
        flush=True,
    )
    return sv, sa, sn


def main():
    valid_its = EM.load_split("valid")
    deva_its = EM.load_split("dev_A")
    newe_its = [snap_1ms(it) for it in EM.load_split("new_even")]

    # Warmup numba
    EM.run_items(valid_its[:2], params=SM.PARAMS)

    base = dict(SM.PARAMS)
    eval_tune(valid_its, deva_its, newe_its, base, "BASELINE v1")

    tests = [
        ("allow_sub_skip=0", dict(allow_sub_skip=0)),
        ("reloc_enabled=0", dict(reloc_enabled=0)),
        ("c_extra_rep=0.25", dict(c_extra_rep=0.25)),
        ("c_extra_rep=0.10", dict(c_extra_rep=0.10)),
        ("c_extra_rep=0.02", dict(c_extra_rep=0.02)),
        ("c_extra=0.35,rep=0.15", dict(c_extra=0.35, c_extra_rep=0.15)),
        ("c_extra=0.20,rep=0.05", dict(c_extra=0.20, c_extra_rep=0.05)),
        ("c_extra=0.10,rep=0.05", dict(c_extra=0.10, c_extra_rep=0.05)),
        ("c_extra=1.00", dict(c_extra=1.00)),
        ("fast_cap=6,add=2", dict(fast_cap=6.0, fast_cap_skip_add=2.0)),
        ("fast_cap=12,add=4", dict(fast_cap=12.0, fast_cap_skip_add=4.0)),
        ("lam_fast=4.0,fcap=10", dict(lam_fast=4.0, fast_cap=10.0, fast_cap_skip_add=3.0)),
        ("lam_fast=0.8", dict(lam_fast=0.8)),
        ("lam_slow=0.0,pcap=0", dict(lam_slow=0.0, pause_cap=0.0)),
        ("lam_slow=1.0,pcap=2", dict(lam_slow=1.0, pause_cap=2.0)),
        ("skip_base=0.8,note=0.8", dict(skip_base=0.8, skip_note=0.8)),
        ("skip_base=1.0,note=1.0", dict(skip_base=1.0, skip_note=1.0)),
        ("skip_base=0.2,note=0.3", dict(skip_base=0.2, skip_note=0.3)),
        ("c_miss_prev=0.25", dict(c_miss_prev=0.25)),
        ("c_miss_prev=0.80", dict(c_miss_prev=0.80)),
        ("chord_age_pen=0.0", dict(chord_age_pen=0.0)),
        ("chord_age_pen=3.0", dict(chord_age_pen=3.0)),
        ("max_skip=8", dict(max_skip=8)),
        ("max_skip=32", dict(max_skip=32)),
        ("stay_decay=0.5", dict(stay_decay=0.5)),
        ("use_argmax=0", dict(use_argmax=0)),
        # Combined sanity hypothesis: low extra/rep + strong fast cap + no sub_skip
        ("COMBO1 ex.25,rep.05,fc10", dict(c_extra=0.25, c_extra_rep=0.05, lam_fast=3.0, fast_cap=10.0, fast_cap_skip_add=3.0, allow_sub_skip=0)),
        ("COMBO2 ex.15,rep.05,fc10", dict(c_extra=0.15, c_extra_rep=0.05, lam_fast=3.0, fast_cap=10.0, fast_cap_skip_add=3.0, allow_sub_skip=0)),
        ("COMBO3 ex.15,rep.05,sb.8", dict(c_extra=0.15, c_extra_rep=0.05, skip_base=0.8, skip_note=0.8, lam_fast=4.0, fast_cap=12.0, fast_cap_skip_add=4.0, allow_sub_skip=0)),
        ("COMBO4 ex.25,rep.05,sb1", dict(c_extra=0.25, c_extra_rep=0.05, skip_base=1.0, skip_note=0.8, lam_fast=4.0, fast_cap=12.0, fast_cap_skip_add=4.0, allow_sub_skip=0)),
    ]
    for label, upd in tests:
        cfg = dict(base, **upd)
        eval_tune(valid_its, deva_its, newe_its, cfg, label)


if __name__ == "__main__":
    main()
