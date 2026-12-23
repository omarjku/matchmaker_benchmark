"""TUNE-only structural ablation of si_midi_v2.py (trill/repeat/LSE/beat-skip/adaptive tempo).

Never touches dev_B or new_odd.
"""
import sys
import time
from pathlib import Path

import numpy as np

EXP_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EXP_DIR / "midi"))
import eval_midi as EM
import si_midi_v2 as S2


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


def run_v2(items, params):
    rows = []
    t_total = 0.0
    dur_total = 0.0
    n_jumps = 0
    for it in items:
        cfg = dict(S2.PARAMS_V2)
        cfg.update(params)
        cfg["init_tempo"] = float(np.clip(it["bpm"] / 60.0, cfg["v_min"], cfg["v_max"]))
        t0 = time.perf_counter()
        ks, st = S2.track_events_v2(it["p_arr"], it["t_arr"], it["on"], it["s_lo"], it["s_hi"], it["s_sz"], cfg)
        t_total += time.perf_counter() - t0
        n_jumps += int(st[10])
        wp_t = it["t_arr"]
        wp_b = it["on"][ks]
        if len(it["on"]) > 1:
            end_hits = np.flatnonzero(ks >= len(it["on"]) - 1)
            if len(end_hits):
                cut = int(end_hits[0]) + 1
                wp_t = wp_t[:cut]
                wp_b = wp_b[:cut]
        if len(it["gt_t"]) > 1:
            dur_total += float(it["gt_t"][-1] - it["gt_t"][0])
        r = EM.eval_piece(wp_t, wp_b, it["gt_t"], it["gt_b"], it["factors"], threshold=0.1)
        r["key"] = it["key"]
        r["comp"] = it["comp"]
        r["jumps"] = int(st[10])
        rows.append(r)
    s = EM.summarize(rows)
    s["rtf"] = t_total / dur_total if dur_total > 0 else 0.0
    s["jumps"] = n_jumps
    return s, rows


def main():
    valid_its = EM.load_split("valid")
    deva_its = EM.load_split("dev_A")
    newe_its = [snap_1ms(it) for it in EM.load_split("new_even")]
    run_v2(valid_its[:2], {})

    def go(label, upd):
        t0 = time.perf_counter()
        sv, _ = run_v2(valid_its, upd)
        sa, _ = run_v2(deva_its, upd)
        sn, _ = run_v2(newe_its, upd)
        dt = time.perf_counter() - t0
        print(
            f"{label:34s} | "
            f"val {sv['tracked']:2d}/20 {sv['mean_b']:.5f} | "
            f"devA {sa['tracked']:3d}/146 {sa['mean_b']:.5f} a1={sa['acc01']:.4f} | "
            f"newE {sn['tracked']:2d}/23 {sn['mean_b']:.5f} | "
            f"j={sv['jumps']+sa['jumps']+sn['jumps']} ({dt:.1f}s)",
            flush=True,
        )

    go("BASE v2 (=v1 sub_skip=0)", {})
    # 1. Recent-pitch trill / tremolo absorption
    go("rec_win=0.30 c_rec=0.15", dict(recent_rep_win=0.30, c_extra_rec=0.15))
    go("rec_win=0.45 c_rec=0.15", dict(recent_rep_win=0.45, c_extra_rec=0.15))
    go("rec_win=0.45 c_rec=0.05", dict(recent_rep_win=0.45, c_extra_rec=0.05))
    go("rec_win=0.45 c_rec=0.15 rsk=0.5", dict(recent_rep_win=0.45, c_extra_rec=0.15, recent_skip_pen=0.5))
    go("rec_win=0.45 c_rec=0.15 rsk=1.5", dict(recent_rep_win=0.45, c_extra_rec=0.15, recent_skip_pen=1.5))
    go("rec_win=0.45 c_rec=0.15 nonchord", dict(recent_rep_win=0.45, c_extra_rec=0.15, rec_only_nonchord=1))
    go("rec_alt=1 win=0.35 cnt=0.8 c=.1", dict(recent_rep_win=0.35, rec_alt_mode=1, rec_rep_cnt_win=0.80, c_extra_rec=0.10))
    go("rec_alt=1 win=0.45 cnt=1.0 c=.1", dict(recent_rep_win=0.45, rec_alt_mode=1, rec_rep_cnt_win=1.00, c_extra_rec=0.10))
    go("rec_alt=1 win=0.45 rsk=1.0", dict(recent_rep_win=0.45, rec_alt_mode=1, rec_rep_cnt_win=1.00, c_extra_rec=0.10, recent_skip_pen=1.0))
    # 2. Score-neighbor trill
    go("trill_nbr=2.5 c_nbr=0.20", dict(trill_nbr_win=2.5, c_extra_nbr=0.20))
    go("trill_nbr=4.0 c_nbr=0.15", dict(trill_nbr_win=4.0, c_extra_nbr=0.15))
    # 3. Beat-span skip penalty
    go("skip_beat_pen=0.15", dict(skip_beat_pen=0.15))
    go("skip_beat_pen=0.40", dict(skip_beat_pen=0.40))
    go("skip_beat_pen=0.80", dict(skip_beat_pen=0.80))
    go("fast_cap_beat_add=1.0", dict(fast_cap_beat_add=1.0))
    go("fast_cap_beat_add=2.5", dict(fast_cap_beat_add=2.5))
    # 4. Adaptive tempo tracking
    go("v_dir_adapt=1 alpha=0.55", dict(v_dir_adapt=1, v_adapt_alpha=0.55, v_adapt_thresh=0.35))
    go("v_dir_adapt=1 alpha=0.45 t=.25", dict(v_dir_adapt=1, v_adapt_alpha=0.45, v_adapt_thresh=0.25))
    # 5. Forward logsumexp + posterior median
    go("logsumexp=1 beta=1.0 argmax", dict(use_logsumexp=1, lse_beta=1.0, report_mode=0))
    go("logsumexp=1 beta=2.0 argmax", dict(use_logsumexp=1, lse_beta=2.0, report_mode=0))
    go("logsumexp=1 beta=0.7 argmax", dict(use_logsumexp=1, lse_beta=0.7, report_mode=0))
    go("logsumexp=1 beta=1.0 median", dict(use_logsumexp=1, lse_beta=1.0, report_mode=1))
    go("viterbi posterior median b=1.0", dict(use_logsumexp=0, lse_beta=1.0, report_mode=1))
    go("viterbi posterior median b=2.0", dict(use_logsumexp=0, lse_beta=2.0, report_mode=1))


if __name__ == "__main__":
    main()
