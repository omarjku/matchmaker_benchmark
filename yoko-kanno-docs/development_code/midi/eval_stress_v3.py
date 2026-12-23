"""Evaluate si_midi_v3 candidates on Assistant C's TUNE-only MIDI stress suite (240 trials, 12 conditions).

Also reports clean baseline & perturbed total tracked / 220, mean_b, jumps, and failing pieces.
"""
import sys
import time
from pathlib import Path
import numpy as np

EXP_DIR = Path(__file__).resolve().parents[1]
for p in (EXP_DIR / "midi", EXP_DIR / "midi_stress"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import eval_midi as EM
import si_midi_v3 as S3
import loader as SL


def eval_cfg_on_stress(label, upd, conds=None, verbose=False):
    if conds is None:
        conds = SL.CONDITIONS
    t0 = time.perf_counter()
    tot_tr = 0
    tot_n = 0
    p_tr = 0
    p_n = 0
    p_sum_ae = 0.0
    p_fin = 0
    tot_jumps = 0
    lines = []
    for c in conds:
        items = SL.load_condition(c)
        rows = []
        cj = 0
        for it in items:
            cfg = dict(S3.PARAMS_V3)
            cfg.update(upd)
            cfg["init_tempo"] = float(np.clip(it["bpm"] / 60.0, cfg["v_min"], cfg["v_max"]))
            ks, st = S3.track_events_v3(it["p_arr"], it["t_arr"], it["on"], it["s_lo"], it["s_hi"], it["s_sz"], cfg)
            cj += int(st[10])
            wp_t = it["t_arr"]
            wp_b = it["on"][ks]
            if len(it["on"]) > 1:
                end_hits = np.flatnonzero(ks >= len(it["on"]) - 1)
                if len(end_hits):
                    cut = int(end_hits[0]) + 1
                    wp_t = wp_t[:cut]
                    wp_b = wp_b[:cut]
            r = EM.eval_piece(wp_t, wp_b, it["gt_t"], it["gt_b"], it["factors"], threshold=0.1)
            r["key"] = it["key"]
            r["comp"] = it["comp"]
            r["jumps"] = int(st[10])
            rows.append(r)
        s = EM.summarize(rows)
        tot_tr += s["tracked"]
        tot_n += s["n"]
        tot_jumps += cj
        if c != "clean":
            p_tr += s["tracked"]
            p_n += s["n"]
            p_sum_ae += sum(r["sum_ae"] for r in rows if np.isfinite(r["sum_ae"]))
            p_fin += sum(r["n_fin"] for r in rows)
        lost = [r["key"].split("__")[-1] for r in rows if not r["tracked"]]
        lines.append(f"  {c:18s}: {s['tracked']:2d}/{s['n']:2d} mean={s['mean_b']:.5f} a1={s['acc01']:.4f} j={cj:2d} lost={lost}")
    dt = time.perf_counter() - t0
    p_mean = p_sum_ae / p_fin if p_fin else float("inf")
    print(f"\n=== {label} | PERTURBED {p_tr}/{p_n} mean={p_mean:.5f} | ALL {tot_tr}/{tot_n} | j={tot_jumps} ({dt:.1f}s) ===", flush=True)
    if verbose:
        for ln in lines:
            print(ln, flush=True)
    return p_tr, p_n, p_mean, lines


def main():
    # Warmup
    its0 = SL.load_condition("clean")[:1]
    for it in its0:
        cfg = dict(S3.PARAMS_V3)
        cfg["init_tempo"] = float(np.clip(it["bpm"] / 60.0, cfg["v_min"], cfg["v_max"]))
        S3.track_events_v3(it["p_arr"], it["t_arr"], it["on"], it["s_lo"], it["s_hi"], it["s_sz"], cfg)

    candidates = [
        ("BASE sub_skip=0", {}),
        ("A: fresh(1.5,2.2)", dict(fresh_win=1.5, c_extra_fresh=2.2)),
        ("B: rec(0.30,0.15)", dict(recent_rep_win=0.30, c_extra_rec=0.15)),
        ("C: fr(1.5,2.2)+rc(.30,.15)", dict(fresh_win=1.5, c_extra_fresh=2.2, recent_rep_win=0.30, c_extra_rec=0.15)),
        ("E1: C+age0+ta.12", dict(fresh_win=1.5, c_extra_fresh=2.2, recent_rep_win=0.30, c_extra_rec=0.15, chord_age_pen=0.0, tempo_alpha=0.12)),
        ("E2: E1+skrec(.5,.3)", dict(fresh_win=1.5, c_extra_fresh=2.2, recent_rep_win=0.30, c_extra_rec=0.15, chord_age_pen=0.0, tempo_alpha=0.12, skip_rec_win=0.5, skip_rec_note_scale=0.3)),
        ("E2+fc0=1.5", dict(fresh_win=1.5, c_extra_fresh=2.2, recent_rep_win=0.30, c_extra_rec=0.15, chord_age_pen=0.0, tempo_alpha=0.12, skip_rec_win=0.5, skip_rec_note_scale=0.3, fast_cap_0=1.5)),
        ("E6: E1+fc1.5+rep.15+skrec(.5,.5)", dict(fresh_win=1.5, c_extra_fresh=2.2, recent_rep_win=0.30, c_extra_rec=0.15, chord_age_pen=0.0, tempo_alpha=0.12, fast_cap_0=1.5, c_extra_rep=0.15, skip_rec_win=0.5, skip_rec_note_scale=0.5)),
    ]
    for label, upd in candidates:
        eval_cfg_on_stress(label, upd, verbose=True)


if __name__ == "__main__":
    main()
