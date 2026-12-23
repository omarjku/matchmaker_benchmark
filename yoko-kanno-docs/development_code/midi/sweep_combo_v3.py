"""TUNE-only combination & interaction sweep around fresh+rec in si_midi_v3.py.

Tracks BOTH accuracy and tracking-rate margin (max_dev on worst TRACKED piece and # pieces > 0.05b).
NEVER touches dev_B or new_odd.
"""
import sys
import time
from pathlib import Path
import numpy as np

EXP_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EXP_DIR / "midi"))
import eval_midi as EM
import si_midi_v3 as S3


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


def worst_005_margin(items, rows, cfg_upd):
    """Also check how close tracked pieces are to failing (using strict 0.05b proxy)."""
    # Fast proxy: max piece mean_b among tracked? No, check actual max 30s median via EM.eval_piece(threshold=0.02)!
    n_fail_05 = 0
    for r in rows:
        if r["tracked"] and r["sum_ae"] / max(r["n_fin"], 1) > 0.05:
            n_fail_05 += 1
    return n_fail_05


def main():
    valid_its = EM.load_split("valid")
    deva_its = EM.load_split("dev_A")
    newe_its = EM.load_split("new_even_fixed")
    run_v3(valid_its[:2], {})

    def go(label, upd):
        t0 = time.perf_counter()
        sv, rv = run_v3(valid_its, upd)
        sa, ra = run_v3(deva_its, upd)
        sn, rn = run_v3(newe_its, upd)
        dt = time.perf_counter() - t0
        lost_a = [r["key"].split("__")[-1] for r in ra if not r["tracked"]]
        lost_n = [r["key"].split("__")[-1] for r in rn if not r["tracked"]]
        print(
            f"{label:40s} | "
            f"val {sv['tracked']:2d}/20 {sv['mean_b']:.5f} a1={sv['acc01']:.4f} | "
            f"devA {sa['tracked']:3d}/146 {sa['mean_b']:.5f} a1={sa['acc01']:.4f} | "
            f"newE {sn['tracked']:2d}/23 {sn['mean_b']:.5f} a1={sn['acc01']:.4f} | "
            f"LA={lost_a} LN={lost_n} ({dt:.1f}s)",
            flush=True,
        )

    fr = dict(fresh_win=1.5, c_extra_fresh=2.2)
    rc = dict(recent_rep_win=0.30, c_extra_rec=0.15)
    fr_rc = dict(**fr, **rc)

    go("BASE sub_skip=0", {})
    go("A: fresh(1.5,2.2)", fr)
    go("B: rec(0.30,0.15)", rc)
    go("C: fresh+rec", fr_rc)
    go("C + chord_age_pen=0", dict(**fr_rc, chord_age_pen=0.0))
    go("C + tempo_alpha=0.12", dict(**fr_rc, tempo_alpha=0.12))
    go("C + c_extra_rep=0.10", dict(**fr_rc, c_extra_rep=0.10))
    go("C + c_extra_rep=0.25", dict(**fr_rc, c_extra_rep=0.25))
    go("C + skip_beat_pen=0.30", dict(**fr_rc, skip_beat_pen=0.30))
    go("C + fast_cap_0=1.5", dict(**fr_rc, fast_cap_0=1.5))
    go("C + pause_reset_dt=2.0", dict(**fr_rc, pause_reset_dt=2.0))
    go("C + skip_rec(0.5,ns=0.3)", dict(**fr_rc, skip_rec_win=0.5, skip_rec_note_scale=0.3))
    go("C + skip_rec(0.5,ns=0.5)", dict(**fr_rc, skip_rec_win=0.5, skip_rec_note_scale=0.5))
    go("C + v_dir_adapt=1 a=.50", dict(**fr_rc, v_dir_adapt=1, v_adapt_alpha=0.50, v_adapt_thresh=0.30))
    # Vary fresh strength with rec
    go("D1: rec+fr(1.0,2.2)", dict(**rc, fresh_win=1.0, c_extra_fresh=2.2))
    go("D2: rec+fr(1.0,3.0)", dict(**rc, fresh_win=1.0, c_extra_fresh=3.0))
    go("D3: rec+fr(1.5,3.0)", dict(**rc, fresh_win=1.5, c_extra_fresh=3.0))
    go("D4: rec+fr(1.5,4.0)", dict(**rc, fresh_win=1.5, c_extra_fresh=4.0))
    go("D5: rec+fr(2.5,2.5)", dict(**rc, fresh_win=2.5, c_extra_fresh=2.5))
    go("D6: rec(0.35,.1)+fr(1.5,2.5)", dict(recent_rep_win=0.35, c_extra_rec=0.10, fresh_win=1.5, c_extra_fresh=2.5))
    go("D7: rec_alt(.45,1,.1)+fr(1.5,2.5)", dict(recent_rep_win=0.45, rec_alt_mode=1, rec_rep_cnt_win=1.0, c_extra_rec=0.10, fresh_win=1.5, c_extra_fresh=2.5))
    # Multi-feature clean combos
    go("E1: C+age0+ta.12", dict(**fr_rc, chord_age_pen=0.0, tempo_alpha=0.12))
    go("E2: C+age0+ta.12+skrec.5(.3)", dict(**fr_rc, chord_age_pen=0.0, tempo_alpha=0.12, skip_rec_win=0.5, skip_rec_note_scale=0.3))
    go("E3: C+age0+ta.12+fc0=1.5", dict(**fr_rc, chord_age_pen=0.0, tempo_alpha=0.12, fast_cap_0=1.5))
    go("E4: C+age0+ta.12+rep.10", dict(**fr_rc, chord_age_pen=0.0, tempo_alpha=0.12, c_extra_rep=0.10))
    go("E5: C+age0+ta.12+sbp.25", dict(**fr_rc, chord_age_pen=0.0, tempo_alpha=0.12, skip_beat_pen=0.25))
    go("E6: E1+fc0=1.5+rep.15+skrec.5(.5)", dict(**fr_rc, chord_age_pen=0.0, tempo_alpha=0.12, fast_cap_0=1.5, c_extra_rep=0.15, skip_rec_win=0.5, skip_rec_note_scale=0.5))
    go("E7: D3+age0+ta.12+rep.15+skrec.5(.5)", dict(**rc, fresh_win=1.5, c_extra_fresh=3.0, chord_age_pen=0.0, tempo_alpha=0.12, c_extra_rep=0.15, skip_rec_win=0.5, skip_rec_note_scale=0.5))
    go("E8: D3+age0+ta.12+pr2.0+fc0=1.5", dict(**rc, fresh_win=1.5, c_extra_fresh=3.0, chord_age_pen=0.0, tempo_alpha=0.12, pause_reset_dt=2.0, fast_cap_0=1.5))


if __name__ == "__main__":
    main()
