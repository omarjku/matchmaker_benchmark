"""TUNE-only ablation of si_midi_v3.py principled upgrades (fast_cap_0, pause_reset, fresh pitch, ostinato skip).

Never touches dev_B or new_odd.
"""
import sys
import time
from pathlib import Path
import numpy as np

EXP_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EXP_DIR / "midi"))
import eval_midi as EM
import si_midi_v3 as S3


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


def run_v3(items, params):
    rows = []
    t_total = 0.0
    dur_total = 0.0
    n_jumps = 0
    for it in items:
        cfg = dict(S3.PARAMS_V3)
        cfg.update(params)
        cfg["init_tempo"] = float(np.clip(it["bpm"] / 60.0, cfg["v_min"], cfg["v_max"]))
        t0 = time.perf_counter()
        ks, st = S3.track_events_v3(it["p_arr"], it["t_arr"], it["on"], it["s_lo"], it["s_hi"], it["s_sz"], cfg)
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
    newe_fixed = EXP_DIR / "midi" / "cache" / "new_even_fixed_cache.npz"
    newe_its = EM.load_split("new_even_fixed") if newe_fixed.exists() else [snap_1ms(it) for it in EM.load_split("new_even")]
    print(f"Using new_even source: {'fixed cache' if newe_fixed.exists() else 'snap_1ms'}", flush=True)

    run_v3(valid_its[:2], {})  # warmup JIT

    def go(label, upd):
        t0 = time.perf_counter()
        sv, _ = run_v3(valid_its, upd)
        sa, ra = run_v3(deva_its, upd)
        sn, rn = run_v3(newe_its, upd)
        dt = time.perf_counter() - t0
        lost_a = [r["key"].split("__")[-1] for r in ra if not r["tracked"]]
        lost_n = [r["key"].split("__")[-1] for r in rn if not r["tracked"]]
        print(
            f"{label:38s} | "
            f"val {sv['tracked']:2d}/20 {sv['mean_b']:.5f} | "
            f"devA {sa['tracked']:3d}/146 {sa['mean_b']:.5f} a1={sa['acc01']:.4f} | "
            f"newE {sn['tracked']:2d}/23 {sn['mean_b']:.5f} | "
            f"LA={lost_a} LN={lost_n} ({dt:.1f}s)",
            flush=True,
        )

    go("BASE v3 (=v2 sub_skip=0)", {})
    # 1. Single-step fast_cap_0 (fix Adagio -> Allegro freeze!)
    go("fast_cap_0=0.0 (off on n_sk=0)", dict(fast_cap_0=0.0))
    go("fast_cap_0=0.5", dict(fast_cap_0=0.5))
    go("fast_cap_0=1.0", dict(fast_cap_0=1.0))
    go("fast_cap_0=1.5", dict(fast_cap_0=1.5))
    # 2. Pause-aware tempo reset
    go("pause_reset_dt=2.0", dict(pause_reset_dt=2.0))
    go("pause_reset_dt=3.0", dict(pause_reset_dt=3.0))
    go("pause_reset_dt=4.0", dict(pause_reset_dt=4.0))
    # 3. Fresh-pitch extra penalty (salience)
    go("fresh=1.0 c_fr=1.2", dict(fresh_win=1.0, c_extra_fresh=1.2))
    go("fresh=1.5 c_fr=1.5", dict(fresh_win=1.5, c_extra_fresh=1.5))
    go("fresh=1.5 c_fr=2.2", dict(fresh_win=1.5, c_extra_fresh=2.2))
    go("fresh=1.5 c_fr=1.5 in_k_rep=1", dict(fresh_win=1.5, c_extra_fresh=1.5, fresh_in_k_rep=1))
    go("fresh=1.5 match_bonus=0.5", dict(fresh_win=1.5, fresh_match_bonus=0.5))
    go("fresh=1.5 match_bonus=1.0", dict(fresh_win=1.5, fresh_match_bonus=1.0))
    # 4. Dynamic recent-pitch skip discount (dropped tremolo cycles)
    go("skip_rec=0.5 ns=0.3 bs=1.0", dict(skip_rec_win=0.5, skip_rec_note_scale=0.3, skip_rec_base_scale=1.0))
    go("skip_rec=0.5 ns=0.3 bs=0.5", dict(skip_rec_win=0.5, skip_rec_note_scale=0.3, skip_rec_base_scale=0.5))
    go("skip_rec=0.8 ns=0.2 bs=0.5", dict(skip_rec_win=0.8, skip_rec_note_scale=0.2, skip_rec_base_scale=0.5))
    go("skip_rec=0.8 ns=0.0 bs=0.2", dict(skip_rec_win=0.8, skip_rec_note_scale=0.0, skip_rec_base_scale=0.2))
    go("skip_rec=0.5 ns=0.3 miss=0.5", dict(skip_rec_win=0.5, skip_rec_note_scale=0.3, miss_rec_scale=0.5))
    # 5. Score-static ostinato skip discount (purely causal from score)
    go("ost_lb=2 ns=0.3 bs=1.0", dict(ost_lookback=2, ost_note_scale=0.3, ost_base_scale=1.0))
    go("ost_lb=2 ns=0.2 bs=0.5", dict(ost_lookback=2, ost_note_scale=0.2, ost_base_scale=0.5))
    go("ost_lb=3 ns=0.3 bs=0.5", dict(ost_lookback=3, ost_note_scale=0.3, ost_base_scale=0.5))
    # 6. First check of v2 winners individually with v3
    go("rec_win=0.30 c_rec=0.15", dict(recent_rep_win=0.30, c_extra_rec=0.15))
    go("c_extra_rep=0.10", dict(c_extra_rep=0.10))
    go("chord_age_pen=0.0", dict(chord_age_pen=0.0))
    go("tempo_alpha=0.12", dict(tempo_alpha=0.12))


if __name__ == "__main__":
    main()
