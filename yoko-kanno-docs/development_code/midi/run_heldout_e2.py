"""ONE-SHOT held-out evaluation of v1 (si_midi.py) vs frozen E2 (yoko-kanno-midi-v2/si_midi_online.py).

Splits: dev_B (122 TRUSTED/REVIEW) and new_odd_fixed (21 TRUSTED/REVIEW).
Never tunes anything; writes logs/heldout_e2.txt and logs/heldout_e2.json.
"""
import json
import sys
import time
from pathlib import Path
import numpy as np

EXP_DIR = Path(__file__).resolve().parents[1]
MIDI_DIR = EXP_DIR / "midi"
FROZEN_V2 = MIDI_DIR / "yoko-kanno-midi-v2"

# Import eval_midi + v1 first, then frozen v2 under an explicit alias
sys.path.insert(0, str(MIDI_DIR))
import eval_midi as EM
import si_midi as V1

sys.path.insert(0, str(FROZEN_V2))
import si_midi_online as V2


def eval_model(items, mod, label):
    rows = []
    t_tot = 0.0
    dur_tot = 0.0
    n_jumps = 0
    for it in items:
        cfg = dict(mod.PARAMS)
        cfg["init_tempo"] = float(np.clip(it["bpm"] / 60.0, cfg["v_min"], cfg["v_max"]))
        t0 = time.perf_counter()
        ks, st = mod.track_events(it["p_arr"], it["t_arr"], it["on"], it["s_lo"], it["s_hi"], it["s_sz"], cfg)
        t_tot += time.perf_counter() - t0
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
            dur_tot += float(it["gt_t"][-1] - it["gt_t"][0])
        r = EM.eval_piece(wp_t, wp_b, it["gt_t"], it["gt_b"], it["factors"], threshold=0.1)
        r["key"] = it["key"]
        r["comp"] = it["comp"]
        r["jumps"] = int(st[10])
        rows.append(r)
    s = EM.summarize(rows)
    s["rtf"] = t_tot / dur_tot if dur_tot > 0 else 0.0
    s["jumps"] = n_jumps
    return s, rows


def paired_boot_recording(rows_v1, rows_v2, n_boot=10000, seed=42):
    """Per-recording paired bootstrap 95% CI of gain = mean_b(v1) - mean_b(E2)."""
    n = len(rows_v1)
    assert n == len(rows_v2)
    sa1 = np.array([r["sum_ae"] for r in rows_v1], dtype=np.float64)
    sa2 = np.array([r["sum_ae"] for r in rows_v2], dtype=np.float64)
    nn = np.array([r["n_fin"] for r in rows_v1], dtype=np.float64)
    for r1, r2 in zip(rows_v1, rows_v2):
        assert r1["key"] == r2["key"] and r1["n_fin"] == r2["n_fin"]
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    # Pooled onset-weighted gain: mean_b(v1) - mean_b(E2)
    m1 = sa1[idx].sum(axis=1) / nn[idx].sum(axis=1)
    m2 = sa2[idx].sum(axis=1) / nn[idx].sum(axis=1)
    d = m1 - m2
    pt = float(sa1.sum() / nn.sum() - sa2.sum() / nn.sum())
    lo, hi = np.quantile(d, [0.025, 0.975])

    # Unweighted per-recording mean gain (sanity check)
    pm1 = sa1 / nn
    pm2 = sa2 / nn
    pd = pm1 - pm2
    pd_boot = pd[idx].mean(axis=1)
    p_pt = float(pd.mean())
    p_lo, p_hi = np.quantile(pd_boot, [0.025, 0.975])

    # Also acc@0.1 gain (E2 - v1)
    a1 = np.array([r["n_01"] for r in rows_v1], dtype=np.float64)
    a2 = np.array([r["n_01"] for r in rows_v2], dtype=np.float64)
    ng = np.array([r["n_gt"] for r in rows_v1], dtype=np.float64)
    da = a2[idx].sum(axis=1) / ng[idx].sum(axis=1) - a1[idx].sum(axis=1) / ng[idx].sum(axis=1)
    apt = float(a2.sum() / ng.sum() - a1.sum() / ng.sum())
    alo, ahi = np.quantile(da, [0.025, 0.975])

    # Composition-clustered bootstrap (extra sanity check)
    c_pt, c_lo, c_hi = EM.bootstrap_diff_ci(rows_v1, rows_v2, n_boot=n_boot, seed=seed)

    return dict(
        pooled_gain=(pt, float(lo), float(hi)),
        rec_unweighted_gain=(p_pt, float(p_lo), float(p_hi)),
        acc01_gain_e2_minus_v1=(apt, float(alo), float(ahi)),
        comp_clustered_gain=(c_pt, c_lo, c_hi),
    )


def clock_check(items):
    n_lag = 0
    n_tot = 0
    for it in items:
        ta, gt = it["t_arr"], it["gt_t"]
        ix = np.searchsorted(ta, gt, "right") - 1
        nxt = ix + 1
        in_r = nxt < len(ta)
        d_nxt = np.where(in_r, ta[np.minimum(nxt, len(ta) - 1)] - gt, 999.0)
        n_lag += int(np.sum(in_r & (d_nxt > 0) & (d_nxt <= 1e-3)))
        n_tot += len(gt)
    return n_lag, n_tot


def main():
    # Warmup JIT on a tiny dummy array (does not read held-out twice!)
    p0 = np.array([60, 62, 64], dtype=np.int32)
    t0 = np.array([0.0, 0.5, 1.0], dtype=np.float64)
    on0 = np.array([0.0, 1.0, 2.0], dtype=np.float64)
    sl0 = np.array([1 << 60, 1 << 62, 0], dtype=np.uint64)
    sh0 = np.array([0, 0, 1 << 0], dtype=np.uint64)
    sz0 = np.array([1, 1, 1], dtype=np.int32)
    V1.track_events(p0, t0, on0, sl0, sh0, sz0, V1.PARAMS)
    V2.track_events(p0, t0, on0, sl0, sh0, sz0, V2.PARAMS)

    lines = []
    lines.append("ONE-SHOT HELD-OUT EVALUATION: v1 (si_midi.py) vs frozen E2 (yoko-kanno-midi-v2/si_midi_online.py)")
    lines.append(f"E2 PARAMS: { {k: V2.PARAMS[k] for k in ('allow_sub_skip','fresh_win','c_extra_fresh','recent_rep_win','c_extra_rec','chord_age_pen','tempo_alpha','skip_rec_win','skip_rec_note_scale','c_extra','c_extra_rep','c_miss_prev','skip_base','skip_note')} }")
    lines.append("Bootstrap: 10000 resamples, seed=42, gain = mean_b(v1) - mean_b(E2) (positive = E2 better).")
    lines.append("")

    out_json = {}
    for sp in ("dev_B", "new_odd_fixed"):
        items = EM.load_split(sp)
        n_lag, n_tot = clock_check(items)
        s1, r1 = eval_model(items, V1, "v1")
        s2, r2 = eval_model(items, V2, "E2")
        ci = paired_boot_recording(r1, r2, n_boot=10000, seed=42)

        lost1 = [(r["key"], round(r["max_dev"], 4), round(r["sum_ae"]/max(r["n_fin"],1), 5)) for r in r1 if not r["tracked"]]
        lost2 = [(r["key"], round(r["max_dev"], 4), round(r["sum_ae"]/max(r["n_fin"],1), 5)) for r in r2 if not r["tracked"]]

        pt, lo, hi = ci["pooled_gain"]
        upt, ulo, uhi = ci["rec_unweighted_gain"]
        apt, alo, ahi = ci["acc01_gain_e2_minus_v1"]
        cpt, clo, chi = ci["comp_clustered_gain"]

        lines.append(f"=== {sp} (n={s1['n']}, GT onsets={n_tot}, clock micro_lag={n_lag}/{n_tot}) ===")
        lines.append(f"  v1: tracked={s1['tracked']:3d}/{s1['n']}  mean_b={s1['mean_b']:.5f}  tr_mean={s1['tr_mean_b']:.5f}  acc@0.05={s1['acc005']:.4f}  acc@0.1={s1['acc01']:.4f}  acc@0.5={s1['acc05']:.4f}  jumps={s1['jumps']}  rtf={s1['rtf']:.5f}")
        lines.append(f"  E2: tracked={s2['tracked']:3d}/{s2['n']}  mean_b={s2['mean_b']:.5f}  tr_mean={s2['tr_mean_b']:.5f}  acc@0.05={s2['acc005']:.4f}  acc@0.1={s2['acc01']:.4f}  acc@0.5={s2['acc05']:.4f}  jumps={s2['jumps']}  rtf={s2['rtf']:.5f}")
        lines.append(f"  Paired bootstrap (per-rec, 10000) v1-E2 pooled mean_b gain : {pt:+.5f}  95% CI [{lo:+.5f}, {hi:+.5f}]  ({100*pt/s1['mean_b']:+.1f}% vs v1)")
        lines.append(f"  Paired bootstrap (per-rec, 10000) v1-E2 rec-avg mean_b gain: {upt:+.5f}  95% CI [{ulo:+.5f}, {uhi:+.5f}]")
        lines.append(f"  Paired bootstrap (per-rec, 10000) E2-v1 acc@0.1 gain       : {apt:+.5f}  95% CI [{alo:+.5f}, {ahi:+.5f}]")
        lines.append(f"  Comp-clustered bootstrap (10000)  v1-E2 pooled mean_b gain : {cpt:+.5f}  95% CI [{clo:+.5f}, {chi:+.5f}]")
        lines.append(f"  v1 lost ({len(lost1)}): {lost1}")
        lines.append(f"  E2 lost ({len(lost2)}): {lost2}")
        lines.append("")

        out_json[sp] = {
            "v1_summary": s1, "e2_summary": s2, "ci": ci,
            "v1_lost": lost1, "e2_lost": lost2,
            "clock_lag": [n_lag, n_tot],
            "v1_pieces": [{k: (float(v) if isinstance(v, (np.floating,)) else int(v) if isinstance(v, (np.integer,)) else v)
                           for k, v in r.items() if k not in ("ae", "err")} for r in r1],
            "e2_pieces": [{k: (float(v) if isinstance(v, (np.floating,)) else int(v) if isinstance(v, (np.integer,)) else v)
                           for k, v in r.items() if k not in ("ae", "err")} for r in r2],
        }

    txt = "\n".join(lines) + "\n"
    (MIDI_DIR / "logs" / "heldout_e2.txt").write_text(txt)
    (MIDI_DIR / "logs" / "heldout_e2.json").write_text(json.dumps(out_json, indent=1))
    print(txt, flush=True)


if __name__ == "__main__":
    main()
