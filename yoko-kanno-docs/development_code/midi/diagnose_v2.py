"""Detailed diagnosis of lost pieces, worst errors, and floors on TUNE splits only.

Splits: valid, dev_A, new_even (with snap_1ms). NEVER touches dev_B or new_odd.
"""
import sys
from pathlib import Path
import numpy as np

EXP_DIR = Path(__file__).resolve().parents[1]
ROOT = EXP_DIR.parent
for p in (EXP_DIR / "midi", ROOT / "code" / "matchmaker_benchmark" / "matchmaker_eval"):
    s = str(p)
    if s not in sys.path:
        sys.path.insert(0, s)

import eval_midi as EM
import si_midi_v2 as S2
from verify_tracking import check_tracking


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


def monotonic_gt_floor(it):
    """Exact optimal monotone non-decreasing prediction on (gt_t, gt_b) under L1 (PAVA for L1)."""
    gt_t = it["gt_t"]
    gt_b = it["gt_b"]
    order = np.argsort(gt_t, kind="stable")
    t = gt_t[order]
    b = gt_b[order]
    # Group equal timestamps
    groups_b = []
    i = 0
    while i < len(t):
        j = i + 1
        while j < len(t) and t[j] == t[i]:
            j += 1
        groups_b.append(b[i:j])
        i = j
    # Pool adjacent violators for weighted median (exact L1 isotonic regression)
    blocks = []  # each block: sorted array of values
    for gb in groups_b:
        blocks.append(np.sort(gb))
        while len(blocks) >= 2:
            m1 = float(np.median(blocks[-2]))
            m2 = float(np.median(blocks[-1]))
            if m1 > m2:
                merged = np.sort(np.concatenate([blocks[-2], blocks[-1]]))
                blocks[-2] = merged
                blocks.pop()
            else:
                break
    ae = 0.0
    n_rev_gt = 0
    prev_m = None
    for bl in blocks:
        m = float(np.median(bl))
        ae += float(np.sum(np.abs(bl - m)))
    for i in range(1, len(groups_b)):
        if float(np.min(groups_b[i])) < float(np.max(groups_b[i - 1])) - 1e-6:
            n_rev_gt += 1
    # Also compute count of gt reversals (gt_b[i] < gt_b[i-1])
    rev_steps = int(np.sum(np.diff(b) < -1e-6))
    max_back = float(np.max(np.maximum.accumulate(b) - b)) if len(b) else 0.0
    return ae, len(b), rev_steps, max_back


def analyze_split(name, items, cfg_upd, label):
    print(f"\n================ {name} | {label} ================", flush=True)
    tot_mono = 0.0
    tot_coll = 0.0
    tot_gt = 0
    piece_floors = []
    for it in items:
        mae, n, rev, mb = monotonic_gt_floor(it)
        cae, cn = EM.gt_collision_floor(it["gt_t"], it["gt_b"])
        tot_mono += mae
        tot_coll += cae
        tot_gt += n
        piece_floors.append((mae / n, cae / n, rev, mb, it["key"], n))
    print(f"Floors: coll={tot_coll/tot_gt:.5f}, mono_L1={tot_mono/tot_gt:.5f} (total GT={tot_gt})")
    piece_floors.sort(reverse=True)
    print("Top 5 mono_L1 floor pieces:")
    for mf, cf, rev, mb, k, n in piece_floors[:5]:
        if mf > 0.002:
            print(f"  {k:55s} mono={mf:.5f} coll={cf:.5f} rev_steps={rev:4d} max_back={mb:6.2f}b n={n}")

    # Track
    rows = []
    preds = []
    for it in items:
        cfg = dict(S2.PARAMS_V2)
        cfg.update(cfg_upd)
        cfg["init_tempo"] = float(np.clip(it["bpm"] / 60.0, cfg["v_min"], cfg["v_max"]))
        ks, st = S2.track_events_v2(it["p_arr"], it["t_arr"], it["on"], it["s_lo"], it["s_hi"], it["s_sz"], cfg)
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
        r["checks"] = int(st[11])
        r["ks"] = ks
        r["wp_t"] = wp_t
        r["wp_b"] = wp_b
        rows.append(r)

    s = EM.summarize(rows)
    print(f"Summary: tracked={s['tracked']}/{s['n']} mean_b={s['mean_b']:.5f} tr_mean={s['tr_mean_b']:.5f} acc0.05={s['acc005']:.4f} acc0.1={s['acc01']:.4f} acc0.5={s['acc05']:.4f}")

    # Detailed lost piece analysis
    lost = [(r, it) for r, it in zip(rows, items) if not r["tracked"]]
    print(f"\nLOST PIECES ({len(lost)}):")
    for r, it in sorted(lost, key=lambda x: -x[0]["max_dev"]):
        tr = check_tracking(np.column_stack([r["wp_t"], r["wp_b"]]),
                            np.column_stack([it["gt_t"], it["gt_b"]]),
                            threshold=0.1, beat_factors=it["factors"])
        ww = tr["worst_window"]
        t0, t1 = ww["t0"], ww["t1"]
        gt_t, gt_b, err = it["gt_t"], it["gt_b"], r["err"]
        in_w = (gt_t >= t0) & (gt_t <= t1)
        sub_e = err[in_w]
        sub_t = gt_t[in_w]
        sub_gb = gt_b[in_w]
        sub_pb = sub_gb + sub_e
        fac_w = it["factors"][in_w]
        mae_it, n_it, rev_it, mb_it = monotonic_gt_floor(it)
        print(f"\n  *** {it['key']} (bpm={it['bpm']:.1f}, M={len(it['on'])}, E={len(it['p_arr'])}, n_gt={n_it})")
        print(f"      mean_b={r['sum_ae']/r['n_fin']:.4f} max_dev={r['max_dev']:.4f}b n_fail={r['n_failed']} jumps={r['jumps']} checks={r['checks']} mono_L1={mae_it/n_it:.4f} max_back={mb_it:.2f}b")
        print(f"      worst window [{t0:.2f}, {t1:.2f}]s n_pts={ww['n_points']} factor_med={np.median(fac_w):.0f} err_q=[{np.nanquantile(sub_e, [0.1,0.25,0.5,0.75,0.9])}]")
        # Print piece-wide error profile in 10s chunks
        t_min, t_max = float(gt_t.min()), float(gt_t.max())
        # Show first time |err|/fac > 0.5 for >= 5 consecutive onsets
        bad = np.where(np.abs(err) / it["factors"] > 0.5)[0]
        if len(bad):
            runs = np.split(bad, np.where(np.diff(bad) > 3)[0] + 1)
            big_runs = [rn for rn in runs if len(rn) >= 5]
            print(f"      sustained |err|/fac>0.5 runs (len>=5): {len(big_runs)}")
            for rn in big_runs[:6]:
                i0, i1 = rn[0], rn[-1]
                print(f"        t=[{gt_t[i0]:.2f}..{gt_t[i1]:.2f}]s gt_b=[{gt_b[i0]:.2f}..{gt_b[i1]:.2f}] pred_b=[{(gt_b[i0]+err[i0]):.2f}..{(gt_b[i1]+err[i1]):.2f}] med_err={np.nanmedian(err[rn]):+.2f}b n={len(rn)}")
        # Show 8 events right before & into the first big divergence (or worst window start)
        focus_i = int(np.where(in_w)[0][0])
        if len(bad):
            runs = np.split(bad, np.where(np.diff(bad) > 3)[0] + 1)
            big_runs = [rn for rn in runs if len(rn) >= 5]
            if big_runs:
                focus_i = max(0, int(big_runs[0][0]) - 5)
        lo_t = gt_t[focus_i] - 0.5
        hi_t = gt_t[min(len(gt_t) - 1, focus_i + 10)] + 0.2
        ev_idx = np.where((it["t_arr"] >= lo_t) & (it["t_arr"] <= hi_t))[0]
        print(f"      trace around t=[{lo_t:.2f}, {hi_t:.2f}]s (gt_t, gt_b -> pred_b [err]):")
        gt_idx = np.where((gt_t >= lo_t) & (gt_t <= hi_t))[0]
        for gi in gt_idx[:18]:
            print(f"        GT t={gt_t[gi]:7.3f} b={gt_b[gi]:7.3f} -> pred={gt_b[gi]+err[gi]:7.3f} err={err[gi]:+7.3f} (fac={it['factors'][gi]:.0f})")
        # Also count MIDI note-ons vs GT onsets in that window
        print(f"        MIDI notes in window: {len(ev_idx)} (pitches: {list(it['p_arr'][ev_idx[:25]])})")
        # Check if GT itself drops backward anywhere
        gb_diff = np.diff(gt_b)
        big_back = np.where(gb_diff < -2.0)[0]
        if len(big_back):
            print(f"      GT BACKWARD JUMPS (<-2b): {[(round(float(gt_t[i]),2), round(float(gt_b[i]),2), '->', round(float(gt_b[i+1]),2)) for i in big_back[:8]]}")
        big_fwd = np.where(gb_diff > 4.0)[0]
        if len(big_fwd):
            print(f"      GT FORWARD JUMPS (>+4b): {[(round(float(gt_t[i]),2), round(float(gt_b[i]),2), '->', round(float(gt_b[i+1]),2)) for i in big_fwd[:8]]}")

    print("\nTop 10 worst by sum_ae:")
    for r, it in sorted(zip(rows, items), key=lambda x: -x[0]["sum_ae"])[:10]:
        print(f"  {it['key']:55s} tr={int(r['tracked'])} sum_ae={r['sum_ae']:7.1f} mean={r['sum_ae']/r['n_fin']:.4f} max_dev={r['max_dev']:.3f} a1={r['n_01']/r['n_gt']:.4f} checks={r['checks']} j={r['jumps']}")


def main():
    valid_its = EM.load_split("valid")
    deva_its = EM.load_split("dev_A")
    newe_its = [snap_1ms(it) for it in EM.load_split("new_even")]
    # Check raw drift stats on valid, dev_A, new_even
    for nm, raw in [("valid", EM.load_split("valid")), ("dev_A", EM.load_split("dev_A")), ("new_even_raw", EM.load_split("new_even"))]:
        n_lag = 0
        n_tot = 0
        n_gt1ms = 0
        for it in raw:
            ta = it["t_arr"]
            gt = it["gt_t"]
            ix = np.searchsorted(ta, gt, "right") - 1
            nxt = ix + 1
            in_r = nxt < len(ta)
            d_nxt = np.where(in_r, ta[np.minimum(nxt, len(ta)-1)] - gt, 999.0)
            lag = in_r & (d_nxt > 0) & (d_nxt <= 1e-3)
            n_lag += int(np.sum(lag))
            ix_l = np.searchsorted(ta, gt, "left")
            d1 = np.where(ix_l < len(ta), np.abs(ta[np.minimum(ix_l, len(ta)-1)] - gt), 999.0)
            d0 = np.where(ix_l > 0, np.abs(ta[np.maximum(ix_l - 1, 0)] - gt), 999.0)
            n_gt1ms += int(np.sum(np.minimum(d0, d1) > 1e-3))
            n_tot += len(gt)
        print(f"Drift check {nm:12s}: micro_lag(<=1ms before MIDI)={n_lag}/{n_tot} ({n_lag/n_tot:.4f}), no_midi_within_1ms={n_gt1ms}/{n_tot} ({n_gt1ms/n_tot:.4f})")

    upd = dict(recent_rep_win=0.45, rec_alt_mode=1, rec_rep_cnt_win=1.00, c_extra_rec=0.10)
    analyze_split("valid", valid_its, upd, "rec_alt=1 win=0.45 cnt=1.0 c=.1")
    analyze_split("dev_A", deva_its, upd, "rec_alt=1 win=0.45 cnt=1.0 c=.1")
    analyze_split("new_even", newe_its, upd, "rec_alt=1 win=0.45 cnt=1.0 c=.1")


if __name__ == "__main__":
    main()
