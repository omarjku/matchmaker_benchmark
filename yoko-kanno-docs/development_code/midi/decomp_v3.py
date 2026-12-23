"""Step 3: Exact error decomposition, floors, and tracking margin on TUNE splits (valid, dev_A, new_even_fixed).

Decomposes every GT onset error into mutually exclusive buckets:
  1. start_of_piece   : first 10 GT onsets (or before first matched beat > 0)
  2. lost_segment     : sustained run of >=4 bad onsets (gap <=2) with median |err| > 0.5b
  3. gt_reversal_same : GT beat goes backwards relative to running max GT beat (impossible for monotone state)
  4. collision_floor  : duplicate exact GT timestamps with distinct GT score beats (irreducible even with oracle)
  5. extra_unmatched  : GT timestamp has no MIDI note within 1 ms (or GT score beat not in score event list)
  6. trill_rec_err    : |err| > 0.05 on a note where pitch repeated within 0.35 s (or adjacent beat near trill/tremolo)
  7. wrong_identity   : all remaining onset-level tracking mismatches (sub-split into <=0.5b and >0.5b)
"""
import sys
from collections import defaultdict
from pathlib import Path
import numpy as np

EXP_DIR = Path(__file__).resolve().parents[1]
ROOT = EXP_DIR.parent
for p in (EXP_DIR / "midi", ROOT / "code" / "matchmaker_benchmark" / "matchmaker_eval"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import eval_midi as EM
import si_midi_v3 as S3
from verify_tracking import check_tracking


def mono_l1_floor(it):
    order = np.argsort(it["gt_t"], kind="stable")
    t = it["gt_t"][order]
    b = it["gt_b"][order]
    blocks = []
    i = 0
    while i < len(t):
        j = i + 1
        while j < len(t) and t[j] == t[i]:
            j += 1
        blocks.append(np.sort(b[i:j]))
        while len(blocks) >= 2 and float(np.median(blocks[-2])) > float(np.median(blocks[-1])):
            blocks[-2] = np.sort(np.concatenate([blocks[-2], blocks[-1]]))
            blocks.pop()
        i = j
    return sum(float(np.sum(np.abs(bl - np.median(bl)))) for bl in blocks), len(b)


def analyze_cfg(label, upd, splits=("valid", "dev_A", "new_even_fixed")):
    print(f"\n==================== {label} ====================", flush=True)
    for sp in splits:
        its = EM.load_split(sp)
        tot_gt = 0
        tot_ae = 0.0
        tot_coll = 0.0
        tot_mono = 0.0
        buckets = defaultdict(float)
        counts = defaultdict(int)
        n_tracked = 0
        n_tr_005 = 0
        n_tr_003 = 0
        max_devs = []
        by_comp = defaultdict(lambda: [0.0, 0, 0])
        worst_pcs = []

        for it in its:
            cfg = dict(S3.PARAMS_V3)
            cfg.update(upd)
            cfg["init_tempo"] = float(np.clip(it["bpm"] / 60.0, cfg["v_min"], cfg["v_max"]))
            ks, st = S3.track_events_v3(it["p_arr"], it["t_arr"], it["on"], it["s_lo"], it["s_hi"], it["s_sz"], cfg)
            wp_t = it["t_arr"]
            wp_b = it["on"][ks]
            if len(it["on"]) > 1:
                eh = np.flatnonzero(ks >= len(it["on"]) - 1)
                if len(eh):
                    cut = int(eh[0]) + 1
                    wp_t = wp_t[:cut]
                    wp_b = wp_b[:cut]
            r = EM.eval_piece(wp_t, wp_b, it["gt_t"], it["gt_b"], it["factors"], threshold=0.1)
            if r["tracked"]:
                n_tracked += 1
            # Tracking margins at tighter thresholds
            wp2 = np.column_stack([wp_t, wp_b])
            gt2 = np.column_stack([it["gt_t"], it["gt_b"]])
            if check_tracking(wp2, gt2, threshold=0.05, beat_factors=it["factors"])["tracked"]:
                n_tr_005 += 1
            if check_tracking(wp2, gt2, threshold=0.03, beat_factors=it["factors"])["tracked"]:
                n_tr_003 += 1
            max_devs.append((r["max_dev"], it["key"], r["sum_ae"] / max(r["n_fin"], 1)))

            cae, _ = EM.gt_collision_floor(it["gt_t"], it["gt_b"])
            mae, ng = mono_l1_floor(it)
            tot_coll += cae
            tot_mono += mae
            tot_gt += ng
            tot_ae += r["sum_ae"]
            by_comp[it["comp"]][0] += r["sum_ae"]
            by_comp[it["comp"]][1] += r["n_fin"]
            by_comp[it["comp"]][2] += 1
            worst_pcs.append((r["sum_ae"], r["sum_ae"] / max(r["n_fin"], 1), r["tracked"], it["key"], r["max_dev"]))

            # Per-onset decomposition
            gt_t, gt_b, ta, pa = it["gt_t"], it["gt_b"], it["t_arr"], it["p_arr"]
            err, ae = r["err"], r["ae"]
            order = np.argsort(gt_t, kind="stable")
            gt_t_s = gt_t[order]
            gt_b_s = gt_b[order]
            ae_s = ae[order]

            # Collision mask (duplicate exact gt_t with distinct gt_b)
            coll_mask = np.zeros(len(gt_t_s), dtype=bool)
            coll_err_arr = np.zeros(len(gt_t_s), dtype=np.float64)
            i = 0
            while i < len(gt_t_s):
                j = i + 1
                while j < len(gt_t_s) and gt_t_s[j] == gt_t_s[i]:
                    j += 1
                if j - i > 1 and np.max(gt_b_s[i:j]) > np.min(gt_b_s[i:j]):
                    coll_mask[i:j] = True
                    med = float(np.median(gt_b_s[i:j]))
                    coll_err_arr[i:j] = np.abs(gt_b_s[i:j] - med)
                i = j

            # GT reversal mask (gt_b strictly below running max)
            run_max = np.maximum.accumulate(gt_b_s)
            rev_mask = gt_b_s < run_max - 1e-6

            # Unmatched mask (no MIDI note within 1ms)
            ix = np.searchsorted(ta, gt_t_s, "left")
            d1 = np.where(ix < len(ta), np.abs(ta[np.minimum(ix, len(ta) - 1)] - gt_t_s), 999.0)
            d0 = np.where(ix > 0, np.abs(ta[np.maximum(ix - 1, 0)] - gt_t_s), 999.0)
            unm_mask = np.minimum(d0, d1) > 1e-3

            # Sustained lost segment mask
            bad = np.where(np.isfinite(ae_s) & (ae_s > 0.05))[0]
            lost_mask = np.zeros(len(gt_t_s), dtype=bool)
            if len(bad):
                for rn in np.split(bad, np.where(np.diff(bad) > 2)[0] + 1):
                    if len(rn) >= 4 and np.median(ae_s[rn]) > 0.5:
                        lost_mask[rn] = True

            # Recent-repeat pitch activity around gt_t_s (causal check on MIDI stream)
            last_pt = np.full(128, -1e9, dtype=np.float64)
            is_rep_ev = np.zeros(len(ta), dtype=bool)
            for ei in range(len(ta)):
                pp = int(pa[ei])
                if 0 <= pp < 128:
                    if (ta[ei] - last_pt[pp]) <= 0.45:
                        is_rep_ev[ei] = True
                    last_pt[pp] = ta[ei]
            # Check if any MIDI event in [gt_t - 0.15, gt_t] is a rapid repeat
            r_ix = np.searchsorted(ta, gt_t_s, "right") - 1
            rep_cs = np.r_[0, np.cumsum(is_rep_ev)]
            l_ix = np.searchsorted(ta, gt_t_s - 0.15, "left")
            near_rep = (rep_cs[np.clip(r_ix + 1, 0, len(ta))] - rep_cs[np.clip(l_ix, 0, len(ta))]) > 0

            for gi in range(len(gt_t_s)):
                e = float(ae_s[gi]) if np.isfinite(ae_s[gi]) else 0.0
                if e <= 1e-6:
                    continue
                if coll_mask[gi]:
                    c_part = min(e, coll_err_arr[gi])
                    buckets["collision_floor"] += c_part
                    if c_part > 1e-6:
                        counts["collision_floor"] += 1
                    e -= c_part
                    if e <= 1e-6:
                        continue
                if gi < 10:
                    buckets["start_of_piece"] += e
                    counts["start_of_piece"] += 1
                elif unm_mask[gi]:
                    buckets["extra_unmatched"] += e
                    counts["extra_unmatched"] += 1
                elif lost_mask[gi]:
                    buckets["lost_segment"] += e
                    counts["lost_segment"] += 1
                elif rev_mask[gi]:
                    buckets["gt_reversal"] += e
                    counts["gt_reversal"] += 1
                elif near_rep[gi]:
                    buckets["trill_rep_ctx"] += e
                    counts["trill_rep_ctx"] += 1
                elif e <= 0.5:
                    buckets["wrong_id_small"] += e
                    counts["wrong_id_small"] += 1
                else:
                    buckets["wrong_id_large"] += e
                    counts["wrong_id_large"] += 1

        n_pcs = len(its)
        print(f"\n[{sp}] n={n_pcs} tracked@0.1={n_tracked}/{n_pcs} (@0.05={n_tr_005}/{n_pcs}, @0.03={n_tr_003}/{n_pcs})")
        print(f"  mean_b={tot_ae/tot_gt:.5f} | coll_floor={tot_coll/tot_gt:.5f} | mono_L1={tot_mono/tot_gt:.5f} | gap_to_mono={(tot_ae-tot_mono)/tot_gt:.5f}")
        print(f"  total sum_ae={tot_ae:.1f} over {tot_gt} onsets:")
        for bk in ("collision_floor", "start_of_piece", "extra_unmatched", "gt_reversal", "lost_segment", "trill_rep_ctx", "wrong_id_small", "wrong_id_large"):
            val = buckets[bk]
            print(f"    {bk:18s}: sum_ae={val:7.1f} ({100*val/max(tot_ae,1e-9):5.1f}%)  mean={val/tot_gt:.5f}  n={counts[bk]:5d}")
        print("  Top 6 compositions:")
        for c, (sa, nf, npcs) in sorted(by_comp.items(), key=lambda x: -x[1][0])[:6]:
            print(f"    {c:48s} pcs={npcs:2d} sum_ae={sa:6.1f} ({100*sa/max(tot_ae,1e-9):4.1f}%) mean={sa/nf:.5f}")
        worst_pcs.sort(reverse=True)
        print("  Top 5 pieces by sum_ae:")
        for sa, mb, tr, k, md in worst_pcs[:5]:
            print(f"    {k:55s} tr={int(tr)} sum_ae={sa:6.1f} mean={mb:.5f} max_dev={md:.3f}")


def main():
    e2 = dict(
        fresh_win=1.5, c_extra_fresh=2.2,
        recent_rep_win=0.30, c_extra_rec=0.15,
        chord_age_pen=0.0, tempo_alpha=0.12,
        skip_rec_win=0.5, skip_rec_note_scale=0.3,
    )
    analyze_cfg("E2 (fresh+rec+age0+ta.12+skrec)", e2)
    e6 = dict(
        fresh_win=1.5, c_extra_fresh=2.2,
        recent_rep_win=0.30, c_extra_rec=0.15,
        chord_age_pen=0.0, tempo_alpha=0.12,
        fast_cap_0=1.5, c_extra_rep=0.15,
        skip_rec_win=0.5, skip_rec_note_scale=0.5,
    )
    analyze_cfg("E6 (+fc0=1.5+rep.15+skrec.5)", e6, splits=("valid", "dev_A"))


if __name__ == "__main__":
    main()
