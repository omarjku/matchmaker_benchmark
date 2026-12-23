"""Deep diagnostics for SI-HMM v3 vs baseline (evid + ceil_cap):
1. Per-piece comparison (valid + ext)
2. Exact root cause of lf=8.0 and cw=3 cliff-edge freezes
3. Signed error & latency profile (why raw@146 vs pooled gap exists)
4. Detailed failure inspection on worst pieces
"""
import sys
from pathlib import Path
import numpy as np

sys.path[:0] = [str(Path(__file__).parent), str(Path(__file__).parent.parent)]
from fastpred import eval_path
import vpred, evid
from asst_c2_ablate import preload_all, viterbi_v3, FPS, LAT


def make_path(it, **kw):
    ks = viterbi_v3(it["act"], it["on"], it["pitches"], it["offsets"], **kw)
    t = np.arange(len(ks), dtype=np.float64) / FPS + LAT
    b = it["on"][ks]
    keep = np.r_[True, b[1:] != b[:-1]]
    return {"t_ev": t[keep], "b_ev": b[keep], "onsets": it["on"]}, ks


def analyze_piece_errors(p, c, lead=0.07, margin=0.03, H=0.25):
    t_p, b_p = vpred.ceil_cap(p, lead, margin, H)
    i = np.searchsorted(t_p, c["gt_t"], side="right") - 1
    pred_b = np.where(i >= 0, b_p[np.clip(i, 0, None)], b_p[0])
    signed = pred_b - c["gt_b"]
    ae = np.abs(signed)

    ir = np.searchsorted(p["t_ev"], c["gt_t"] + LAT, side="right") - 1
    raw_b = p["b_ev"][np.clip(ir, 0, None)]
    raw_signed = raw_b - c["gt_b"]
    raw_ae = np.abs(raw_signed)
    return signed, ae, raw_signed, raw_ae


def main():
    data = preload_all()
    kw_best = dict(p_hit=0.55, q0=0.01, pi_prior=0.10, chord_win=2, lam_fast=3.0)

    print("=== 1. PER-PIECE COMPARISON (Baseline evid+ceil_cap vs SI-HMM v3) ===")
    for split in ("valid", "ext"):
        rows = []
        all_signed, all_raw_signed = [], []
        all_ae, all_base_ae = [], []
        for k, it in data[split].items():
            c, h = it["c"], it["h"]
            m = evid.merged(c, h, k, J=2, W=8, delta=0.5, m=0.1)
            eb = eval_path(*vpred.ceil_cap(m, 0.09, 0.03, 0.25), c)
            p, ks = make_path(it, **kw_best)
            signed, ae, rs, rae = analyze_piece_errors(p, c, lead=0.07, margin=0.03, H=0.25)
            # Check monotonicity (backward steps in ks)
            n_back = int(np.sum(np.diff(ks) < 0))
            n_big_jump = int(np.sum(np.abs(np.diff(it["on"][ks])) > 2.0))
            rows.append((ae.mean(), eb.mean(), rae.mean(), (ae * (ae > 1)).sum() / len(ae),
                         (ae * (signed > 0)).mean(), (ae * (signed < 0)).mean(),
                         n_back, n_big_jump, len(ae), k, it["has_act"]))
            all_signed.append(signed)
            all_raw_signed.append(rs)
            all_ae.append(ae)
            all_base_ae.append(eb)
        rows.sort(reverse=True)
        ae_cat = np.concatenate(all_ae)
        eb_cat = np.concatenate(all_base_ae)
        s_cat = np.concatenate(all_signed)
        rs_cat = np.concatenate(all_raw_signed)
        print(f"\n--- {split.upper()} (base={eb_cat.mean():.4f} -> v3={ae_cat.mean():.4f}) ---")
        print(f"  v3 err split: ahead={(ae_cat*(s_cat>0)).mean():.4f}  behind={(ae_cat*(s_cat<0)).mean():.4f}  "
              f">1b_ahead={(ae_cat*(s_cat>1)).mean():.4f}  >1b_behind={(ae_cat*(s_cat<-1)).mean():.4f}")
        print(f"  raw@146 split: ahead={(np.abs(rs_cat)*(rs_cat>0)).mean():.4f}  behind={(np.abs(rs_cat)*(rs_cat<0)).mean():.4f}  "
              f"median_raw={np.median(rs_cat):.4f}  p10/p90={np.quantile(rs_cat,[0.1,0.9]).round(4)}")
        print(f"  pred signed:   median={np.median(s_cat):.4f}  p10/p90={np.quantile(s_cat,[0.1,0.9]).round(4)}")
        print("  Top 12 worst pieces:")
        print(f"  {'v3':>6s} {'base':>6s} {'raw':>6s} {'>1b':>6s} {'ahd':>6s} {'bhd':>6s} {'bk':>4s} {'jmp':>3s} {'N':>5s}  key")
        for r in rows[:12]:
            flag = "" if r[10] else " [NO_ACT]"
            print(f"  {r[0]:6.3f} {r[1]:6.3f} {r[2]:6.3f} {r[3]:6.3f} {r[4]:6.3f} {r[5]:6.3f} {r[6]:4d} {r[7]:3d} {r[8]:5d}  {r[9]}{flag}")
        wins = sum(1 for r in rows if r[0] < r[1])
        print(f"  Piece win rate: {wins}/{len(rows)}")

    print("\n=== 2. CLIFF-EDGE FREEZE INVESTIGATION (lf=8.0 and cw=3) ===")
    for lbl, kw in [
        ("lf=8.0", dict(p_hit=0.55, q0=0.01, pi_prior=0.10, chord_win=2, lam_fast=8.0)),
        ("cw=3", dict(p_hit=0.55, q0=0.01, pi_prior=0.12, chord_win=3, lam_fast=5.0)),
    ]:
        print(f"\nConfig: {lbl}")
        for k, it in data["ext"].items():
            p, ks = make_path(it, **kw)
            ae = eval_path(*vpred.ceil_cap(p, 0.07, 0.03, 0.25), it["c"])
            if ae.mean() > 1.0:
                c = it["c"]
                t = np.arange(len(ks)) / FPS + LAT
                b = it["on"][ks]
                # Find first time |b - gt_b| > 4 beats
                ir = np.searchsorted(t, c["gt_t"] + LAT, side="right") - 1
                diff = b[np.clip(ir, 0, None)] - c["gt_b"]
                bad = np.where(np.abs(diff) > 4.0)[0]
                first_i = int(bad[0]) if len(bad) else 0
                print(f"  DIVERGED {k}: mean={ae.mean():.2f}, first>4b at gt_t={c['gt_t'][first_i]:.2f}s "
                      f"gt_b={c['gt_b'][first_i]:.2f} pred_b={b[ir[first_i]]:.2f} diff={diff[first_i]:+.2f} "
                      f"(max_b={b.max():.1f}/{it['on'][-1]:.1f})")

    print("\n=== 3. EFFECTIVE LATENCY SWEEP ON RAW SI-HMM PATH ===")
    # Check what shift delta_t minimizes |b_ev(gt_t + delta_t) - gt_b|
    for split in ("valid", "ext"):
        paths = {k: make_path(it, **kw_best)[0] for k, it in data[split].items()}
        line = []
        for dt in (0.06, 0.08, 0.10, 0.12, 0.146, 0.16, 0.18):
            es = []
            for k, it in data[split].items():
                c = it["c"]
                p = paths[k]
                idx = np.searchsorted(p["t_ev"], c["gt_t"] + dt, side="right") - 1
                es.append(np.abs(p["b_ev"][np.clip(idx, 0, None)] - c["gt_b"]))
            line.append(f"dt={dt:.3f}:{np.concatenate(es).mean():.4f}")
        print(f"  {split:5s}: " + "  ".join(line))


if __name__ == "__main__":
    main()
