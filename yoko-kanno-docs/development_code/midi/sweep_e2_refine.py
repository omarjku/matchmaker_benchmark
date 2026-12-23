"""TUNE-only focused refinement & ablation around E2 to test remaining distinct ideas and map plateau.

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
            eh = np.flatnonzero(ks >= len(it["on"]) - 1)
            if len(eh):
                cut = int(eh[0]) + 1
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
    newe_its = EM.load_split("new_even_fixed")
    e2 = dict(
        fresh_win=1.5, c_extra_fresh=2.2,
        recent_rep_win=0.30, c_extra_rec=0.15,
        chord_age_pen=0.0, tempo_alpha=0.12,
        skip_rec_win=0.5, skip_rec_note_scale=0.3,
    )
    run_v3(valid_its[:2], e2)

    def go(label, upd):
        cfg = dict(e2, **upd)
        t0 = time.perf_counter()
        sv, _ = run_v3(valid_its, cfg)
        sa, ra = run_v3(deva_its, cfg)
        sn, rn = run_v3(newe_its, cfg)
        dt = time.perf_counter() - t0
        la = [r["key"].split("__")[-1] for r in ra if not r["tracked"]]
        ln = [r["key"].split("__")[-1] for r in rn if not r["tracked"]]
        print(
            f"{label:32s} | "
            f"val {sv['tracked']:2d}/20 {sv['mean_b']:.5f} a1={sv['acc01']:.4f} | "
            f"devA {sa['tracked']:3d}/146 {sa['mean_b']:.5f} a1={sa['acc01']:.4f} | "
            f"newE {sn['tracked']:2d}/23 {sn['mean_b']:.5f} a1={sn['acc01']:.4f} | "
            f"j={sv['jumps']+sa['jumps']+sn['jumps']} LA={la} LN={ln} ({dt:.1f}s)",
            flush=True,
        )

    go("E2 BASE", {})
    # 1. Recency / fresh sensitivity
    go("rec_win=0.22", dict(recent_rep_win=0.22))
    go("rec_win=0.40", dict(recent_rep_win=0.40))
    go("c_extra_rec=0.08", dict(c_extra_rec=0.08))
    go("c_extra_rec=0.25", dict(c_extra_rec=0.25))
    go("fresh_win=1.0", dict(fresh_win=1.0))
    go("fresh_win=2.0", dict(fresh_win=2.0))
    go("c_extra_fresh=1.8", dict(c_extra_fresh=1.8))
    go("c_extra_fresh=2.6", dict(c_extra_fresh=2.6))
    # 2. skip_rec sensitivity + miss_rec
    go("skrec_win=0.35", dict(skip_rec_win=0.35))
    go("skrec_win=0.70", dict(skip_rec_win=0.70))
    go("skrec_ns=0.15", dict(skip_rec_note_scale=0.15))
    go("skrec_bs=0.6", dict(skip_rec_base_scale=0.6))
    go("miss_rec_scale=0.5", dict(miss_rec_scale=0.5))
    # 3. Core cost sensitivity
    go("c_extra=0.50", dict(c_extra=0.50))
    go("c_extra=0.85", dict(c_extra=0.85))
    go("c_miss_prev=0.35", dict(c_miss_prev=0.35))
    go("c_miss_prev=0.70", dict(c_miss_prev=0.70))
    go("skip_base=0.25", dict(skip_base=0.25))
    go("skip_base=0.60", dict(skip_base=0.60))
    go("skip_note=0.35", dict(skip_note=0.35))
    go("skip_note=0.70", dict(skip_note=0.70))
    # 4. Tempo & skip horizon sensitivity
    go("lam_fast=1.2", dict(lam_fast=1.2))
    go("lam_fast=2.6", dict(lam_fast=2.6))
    go("lam_slow=0.15", dict(lam_slow=0.15))
    go("lam_slow=0.70", dict(lam_slow=0.70))
    go("tau0=0.03", dict(tau0=0.03))
    go("tau0=0.10", dict(tau0=0.10))
    go("tempo_alpha=0.08", dict(tempo_alpha=0.08))
    go("tempo_alpha=0.18", dict(tempo_alpha=0.18))
    go("fast_cap=1.8", dict(fast_cap=1.8))
    go("fast_cap=3.5", dict(fast_cap=3.5))
    go("max_skip=24", dict(max_skip=24))
    go("start_skip_scale=2.0", dict(start_skip_scale=2.0))


if __name__ == "__main__":
    main()
