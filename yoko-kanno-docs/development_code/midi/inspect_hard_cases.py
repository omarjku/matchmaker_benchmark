"""Inspect exact score events, MIDI notes, GT, and tracker predictions for key error passages (TUNE only)."""
import sys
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


def decode_mask(lo, hi):
    ps = []
    for p in range(64):
        if (int(lo) >> p) & 1:
            ps.append(p)
    for p in range(64):
        if (int(hi) >> p) & 1:
            ps.append(p + 64)
    return ps


def dump_window(it, ks, t0, t1, label, max_lines=50):
    print(f"\n--- {label} [{t0:.2f}..{t1:.2f}s] ---")
    ta, pa = it["t_arr"], it["p_arr"]
    on, slo, shi = it["on"], it["s_lo"], it["s_hi"]
    gt_t, gt_b = it["gt_t"], it["gt_b"]

    # Map gt_t -> list of gt_b
    gt_by_i = {}
    idx_gt = np.searchsorted(ta, gt_t, "left")
    for gi in range(len(gt_t)):
        # nearest note with same t
        t = gt_t[gi]
        if idx_gt[gi] < len(ta) and abs(ta[idx_gt[gi]] - t) < 1e-4:
            gt_by_i.setdefault(float(round(t, 5)), []).append(float(gt_b[gi]))

    ev_idxs = np.where((ta >= t0) & (ta <= t1))[0]
    k_min = int(np.min(ks[ev_idxs])) if len(ev_idxs) else 0
    k_max = int(np.max(ks[ev_idxs])) if len(ev_idxs) else 0
    print(f"Score events near pred [{max(0,k_min-2)}..{min(len(on)-1,k_max+3)}]:")
    for k in range(max(0, k_min - 2), min(len(on), k_max + 4)):
        if k > max(0, k_min - 2) + 25:
            print("  ...")
            break
        print(f"  k={k:4d} b={on[k]:7.3f} pitches={decode_mask(slo[k], shi[k])}")

    print("MIDI notes -> pred_b vs GT(at same t):")
    shown = 0
    for i in ev_idxs:
        t = ta[i]
        pb = on[ks[i]]
        # find GT at exact timestamp
        g_bs = gt_b[np.abs(gt_t - t) < 5e-4]
        g_str = ",".join(f"{x:.3f}" for x in g_bs) if len(g_bs) else "-"
        p_in = p_in_mask(int(pa[i]), slo[ks[i]], shi[ks[i]])
        print(f"  i={i:4d} t={t:7.3f} p={int(pa[i]):2d} -> k={int(ks[i]):4d} b={pb:7.3f} (inS={int(p_in)}) | GT={g_str}")
        shown += 1
        if shown >= max_lines:
            print(f"  ... ({len(ev_idxs)-shown} more MIDI notes)")
            break


def p_in_mask(p, lo, hi):
    if p < 64:
        return ((int(lo) >> p) & 1) != 0
    return ((int(hi) >> (p - 64)) & 1) != 0


def main():
    valid = {it["key"]: it for it in EM.load_split("valid")}
    deva = {it["key"]: it for it in EM.load_split("dev_A")}
    newe = {it["key"]: snap_1ms(it) for it in EM.load_split("new_even")}

    upd = dict(recent_rep_win=0.45, rec_alt_mode=1, rec_rep_cnt_win=1.00, c_extra_rec=0.10)

    def run_one(it):
        cfg = dict(S2.PARAMS_V2, **upd)
        cfg["init_tempo"] = float(np.clip(it["bpm"] / 60.0, cfg["v_min"], cfg["v_max"]))
        ks, st = S2.track_events_v2(it["p_arr"], it["t_arr"], it["on"], it["s_lo"], it["s_hi"], it["s_sz"], cfg)
        return ks, st

    # 1. Beethoven 17-1 Richardson02M (the 1 lost dev_A piece)
    it = deva["asap__Piano_Sonatas_17-1__Richardson02M"]
    ks, _ = run_one(it)
    dump_window(it, ks, 132.5, 138.0, "Richardson02M worst win start", 45)
    dump_window(it, ks, 50.6, 52.0, "Richardson02M early lag", 35)

    # 2. Beethoven 17-1 Rizikov02 (new_even, max_dev=17)
    it = newe["cc__Beethoven__Piano_Sonatas__17-1_no_repeat__Rizikov02"]
    ks, _ = run_one(it)
    dump_window(it, ks, 158.0, 173.0, "Rizikov02 worst win", 45)

    # 3. Valid #1 worst: CaoJ03M (Transcendental Etudes 10)
    it = valid["asap__Transcendental_Etudes_10__CaoJ03M"]
    ks, _ = run_one(it)
    r = EM.eval_piece(it["t_arr"], it["on"][ks], it["gt_t"], it["gt_b"], it["factors"], 0.1)
    bad = np.where(np.abs(r["err"]) > 0.2)[0]
    print(f"\nCaoJ03M: sum_ae={r['sum_ae']:.1f}, n_gt={r['n_gt']}, n(|err|>0.2)={len(bad)}, n(|err|>0.5)={int(np.sum(np.abs(r['err'])>0.5))}")
    for gi in bad[:20]:
        print(f"  t={it['gt_t'][gi]:7.3f} gt_b={it['gt_b'][gi]:7.3f} pred={it['gt_b'][gi]+r['err'][gi]:7.3f} err={r['err'][gi]:+6.3f}")
    if len(bad):
        t0 = float(it["gt_t"][bad[0]]) - 0.5
        dump_window(it, ks, t0, t0 + 3.0, "CaoJ03M first bad passage", 35)

    # 4. Valid #2 worst: Lisiecki13M
    it = valid["asap__Prelude_bwv_873__Lisiecki13M"]
    ks, _ = run_one(it)
    r = EM.eval_piece(it["t_arr"], it["on"][ks], it["gt_t"], it["gt_b"], it["factors"], 0.1)
    bad = np.where(np.abs(r["err"]) > 0.1)[0]
    print(f"\nLisiecki13M: sum_ae={r['sum_ae']:.1f}, n(|err|>0.1)={len(bad)}")
    for gi in bad[:15]:
        print(f"  t={it['gt_t'][gi]:7.3f} gt_b={it['gt_b'][gi]:7.3f} pred={it['gt_b'][gi]+r['err'][gi]:7.3f} err={r['err'][gi]:+6.3f}")

    # 5. dev_A #2 worst: Ballades_4 Mizumoto02M
    it = deva["asap__Ballades_4__Mizumoto02M"]
    ks, _ = run_one(it)
    r = EM.eval_piece(it["t_arr"], it["on"][ks], it["gt_t"], it["gt_b"], it["factors"], 0.1)
    bad = np.where(np.abs(r["err"]) > 0.5)[0]
    runs = np.split(bad, np.where(np.diff(bad) > 3)[0] + 1) if len(bad) else []
    big = sorted(runs, key=lambda rn: -len(rn))[:3]
    print(f"\nMizumoto02M: sum_ae={r['sum_ae']:.1f}, top big runs (|err|>0.5):")
    for rn in big:
        print(f"  t=[{it['gt_t'][rn[0]]:.2f}..{it['gt_t'][rn[-1]]:.2f}] gt_b=[{it['gt_b'][rn[0]]:.2f}..{it['gt_b'][rn[-1]]:.2f}] med_err={np.nanmedian(r['err'][rn]):+.2f} n={len(rn)}")

    # 6. dev_A #4 worst: Impromptu Teo06M
    it = deva["asap__Impromptu_op.90_D.899_1__Teo06M"]
    ks, _ = run_one(it)
    r = EM.eval_piece(it["t_arr"], it["on"][ks], it["gt_t"], it["gt_b"], it["factors"], 0.1)
    bad = np.where(np.abs(r["err"]) > 0.5)[0]
    runs = np.split(bad, np.where(np.diff(bad) > 3)[0] + 1) if len(bad) else []
    big = sorted(runs, key=lambda rn: -len(rn))[:3]
    print(f"\nTeo06M: sum_ae={r['sum_ae']:.1f}, top big runs (|err|>0.5):")
    for rn in big:
        print(f"  t=[{it['gt_t'][rn[0]]:.2f}..{it['gt_t'][rn[-1]]:.2f}] gt_b=[{it['gt_b'][rn[0]]:.2f}..{it['gt_b'][rn[-1]]:.2f}] med_err={np.nanmedian(r['err'][rn]):+.2f} n={len(rn)}")

    # 7. new_even ChowK03 (Beethoven 29-2)
    it = newe["cc__Beethoven__Piano_Sonatas__29-2__ChowK03"]
    ks, _ = run_one(it)
    r = EM.eval_piece(it["t_arr"], it["on"][ks], it["gt_t"], it["gt_b"], it["factors"], 0.1)
    bad = np.where(np.abs(r["err"]) > 0.5)[0]
    runs = np.split(bad, np.where(np.diff(bad) > 3)[0] + 1) if len(bad) else []
    big = sorted(runs, key=lambda rn: -len(rn))[:4]
    print(f"\nChowK03 (Beethoven 29-2): sum_ae={r['sum_ae']:.1f}, M={len(it['on'])}, E={len(it['p_arr'])}, n_gt={len(it['gt_t'])}, top runs:")
    for rn in big:
        print(f"  t=[{it['gt_t'][rn[0]]:.2f}..{it['gt_t'][rn[-1]]:.2f}] gt_b=[{it['gt_b'][rn[0]]:.2f}..{it['gt_b'][rn[-1]]:.2f}] med_err={np.nanmedian(r['err'][rn]):+.2f} n={len(rn)}")
    if big:
        t0 = float(it["gt_t"][big[0][0]]) - 0.5
        dump_window(it, ks, t0, t0 + 2.5, "ChowK03 biggest run start", 30)


if __name__ == "__main__":
    main()
