"""Experiment 4:
1. Check unexp_pen x skip_base plateau
2. Measure millisecond detection-lag distribution of SI-HMM vs DP
3. Test causal arbitration between SI-HMM and DP / pthmm (evid.merged)
4. Test clean causal held-chord / rest-guard reporting fix on BOTH baseline and SI-HMM
   (always reporting unchanged vpred.ceil_cap(0.09, 0.03, 0.25) alongside!).
"""
import sys
import time
from pathlib import Path
import numpy as np

sys.path[:0] = [str(Path(__file__).parent), str(Path(__file__).parent.parent)]
from fastpred import eval_path
import vpred, evid
from asst_c2_sihmm import FPS, LAT
from asst_c2_exp3 import preload_onset_only, viterbi_v6


def run_sihmm_paths(data, **kw):
    paths = {}
    for sp in ("valid", "ext"):
        paths[sp] = {}
        for k, it in data[sp].items():
            ks = viterbi_v6(it["act"], it["on"], it["pitches"], it["offsets"], **kw)
            t = np.arange(len(ks), dtype=np.float64) / FPS + LAT
            b = it["on"][ks]
            keep = np.r_[True, b[1:] != b[:-1]]
            paths[sp][k] = {"t_ev": t[keep], "b_ev": b[keep], "onsets": it["on"], "heard": it["c"]["heard"]}
    return paths


def score_paths(data, paths, pred_fn):
    out = {}
    for sp in ("valid", "ext"):
        errs, raws = {}, []
        for k, it in data[sp].items():
            p = paths[sp][k]
            c = it["c"]
            errs[k] = eval_path(*pred_fn(p), c)
            idx = np.searchsorted(p["t_ev"], c["gt_t"] + LAT, side="right") - 1
            raws.append(np.abs(p["b_ev"][np.clip(idx, 0, None)] - c["gt_b"]))
        e = np.concatenate(list(errs.values()))
        re = np.concatenate(raws)
        out[sp] = (float(e.mean()), float(re.mean()), float((e <= 0.1).mean()),
                   float((e * (e > 1.0)).sum() / len(e)), max(float(v.mean()) for v in errs.values()), errs)
    return out


def ceil_cap_hold(c, lead=0.09, margin=0.03, H=0.25, s_hold=0.08, N=99, hold_next=True):
    """Same as vpred.ceil_cap, plus: once s_hold seconds have elapsed after the last
    position change (past any rolled-chord spread), always advance at least to the
    immediate next score onset even if trailing 3s tempo collapsed to 0 during a long hold."""
    ticks, b, tc, tempo = vpred.state(c["t_ev"], c["b_ev"])
    p = b + tempo * np.minimum(lead + ticks - tc, H)
    on = c["onsets"]
    i = np.searchsorted(on, p - margin, side="left")
    ib = np.searchsorted(on, b, side="left")
    i = np.minimum(i, ib + N)
    pred = np.maximum(b, np.where(i < len(on), on[np.minimum(i, len(on) - 1)], b))
    if hold_next:
        inxt = np.searchsorted(on, b, side="right")
        nxt = np.where(inxt < len(on), on[np.minimum(inxt, len(on) - 1)], b)
        pred = np.where(ticks - tc >= s_hold, np.maximum(pred, nxt), pred)
    return ticks, pred


def main():
    t0 = time.perf_counter()
    data = preload_onset_only()
    print(f"Preloaded in {time.perf_counter()-t0:.2f}s\n")

    # 1. Plateau check: unexp_pen x skip_base (fixed ceil_cap 0.09/0.03/0.25)
    print("=== 1. unexp_pen x skip_base plateau (fixed ceil_cap 0.09/0.03/0.25) ===")
    base = dict(p_hit=0.55, q0=0.01, pi_prior=0.10, chord_win=2, single_win1=True,
                lam_fast=4.0, fast_cap=3.0, fast_cap_skip_add=1.5,
                max_skip=16, stay_decay=0.5, unexp_mode=0)
    fixed_pred = lambda p: vpred.ceil_cap(p, 0.09, 0.03, 0.25)
    best_paths = None
    best_kw = None
    for up in (0.50, 0.75, 1.00):
        for sb in (0.65, 0.75, 0.85, 1.00):
            kw = dict(base, unexp_pen=up, skip_base=sb)
            ps = run_sihmm_paths(data, **kw)
            r = score_paths(data, ps, fixed_pred)
            v, e = r["valid"], r["ext"]
            print(f"  up={up:.2f} sb={sb:.2f} | V: {v[0]:.4f} (raw {v[1]:.4f} >1b {v[3]:.4f}) | E: {e[0]:.4f} (raw {e[1]:.4f} >1b {e[3]:.4f} max {e[4]:.2f})")
            if up == 0.75 and sb == 0.75:
                best_paths = ps
                best_kw = kw

    # 2. Millisecond detection lag distribution (SI-HMM vs DP) on matched onsets
    print("\n=== 2. Millisecond detection lag of first matching beat: t_ev - (gt_t + 0.146) ===")
    for name, get_p in [
        ("DP raw", lambda sp, k, it: it["c"]),
        ("SI-HMM", lambda sp, k, it: best_paths[sp][k]),
    ]:
        for sp in ("valid", "ext"):
            lags = []
            for k, it in data[sp].items():
                if not it["has_act"]:
                    continue
                p = get_p(sp, k, it)
                c = it["c"]
                # Unique gt onsets (first note of each chord)
                ub, idx = np.unique(c["gt_b"], return_index=True)
                ut = c["gt_t"][idx]
                # First time p["b_ev"] >= ub - 1e-4
                te, be = p["t_ev"], p["b_ev"]
                bmax = np.maximum.accumulate(be)
                j = np.searchsorted(bmax, ub - 1e-4, side="left")
                ok = (j < len(te)) & (np.abs(bmax[np.minimum(j, len(te)-1)] - ub) < 0.05)
                dt_ms = (te[j[ok]] - (ut[ok] + LAT)) * 1000.0
                dt_ms = dt_ms[(dt_ms > -120) & (dt_ms < 200)]
                lags.append(dt_ms)
            lags = np.concatenate(lags)
            qs = np.quantile(lags, [0.1, 0.25, 0.5, 0.75, 0.9])
            print(f"  {name:6s} {sp:5s}: mean={lags.mean():+5.1f}ms  q10/25/50/75/90={np.round(qs,1)}")

    # 3. Causal Arbitration: SI-HMM merged with DP / pthmm / evid
    print("\n=== 3. Causal Arbitration with DP / pthmm (fixed ceil_cap 0.09/0.03/0.25) ===")
    base_evid_paths = {
        sp: {k: evid.merged(it["c"], it["h"], k, J=2, W=8, delta=0.5, m=0.1) for k, it in data[sp].items()}
        for sp in ("valid", "ext")
    }
    rb = score_paths(data, base_evid_paths, fixed_pred)
    rs = score_paths(data, best_paths, fixed_pred)
    print(f"  Baseline evid(DP,HMM)      | V: {rb['valid'][0]:.4f} (acc {rb['valid'][2]:.4f}) | E: {rb['ext'][0]:.4f} (acc {rb['ext'][2]:.4f})")
    print(f"  SI-HMM standalone (all 54) | V: {rs['valid'][0]:.4f} (acc {rs['valid'][2]:.4f}) | E: {rs['ext'][0]:.4f} (acc {rs['ext'][2]:.4f})")
    # Also check valid without the 1 NO_ACT piece
    v19_b = np.concatenate([v for k, v in rb["valid"][5].items() if data["valid"][k]["has_act"]]).mean()
    v19_s = np.concatenate([v for k, v in rs["valid"][5].items() if data["valid"][k]["has_act"]]).mean()
    print(f"  Valid 19 pieces w/ act     | Base: {v19_b:.4f} | SI-HMM: {v19_s:.4f}")

    for alt_name, get_alt in [
        ("DP", lambda sp, k, it: it["c"]),
        ("pthmm", lambda sp, k, it: it["h"]),
        ("evid(DP,HMM)", lambda sp, k, it: base_evid_paths[sp][k]),
    ]:
        for J, W, m in [(2.0, 8.0, 0.1), (3.0, 8.0, 0.15), (4.0, 8.0, 0.15)]:
            m_paths = {
                sp: {k: evid.merged(best_paths[sp][k], get_alt(sp, k, it), k, J=J, W=W, delta=0.5, m=m)
                     for k, it in data[sp].items()}
                for sp in ("valid", "ext")
            }
            rm = score_paths(data, m_paths, fixed_pred)
            print(f"  evid(SI,{alt_name:12s}) J={J:.0f} m={m:.2f} | V: {rm['valid'][0]:.4f} | E: {rm['ext'][0]:.4f}")

    # 4. Reporting check: does fixing the v=0 held-chord bug help BOTH baseline and SI-HMM?
    print("\n=== 4. Causal Reporting Check: ceil_cap vs ceil_cap_hold (on BOTH baseline & SI-HMM) ===")
    for lbl, fn in [
        ("ceil_cap(0.09,0.03,H=0.25) [team std]", lambda p: vpred.ceil_cap(p, 0.09, 0.03, 0.25)),
        ("ceil_cap_hold(s=0.06, N=99)", lambda p: ceil_cap_hold(p, 0.09, 0.03, 0.25, s_hold=0.06, N=99)),
        ("ceil_cap_hold(s=0.08, N=99)", lambda p: ceil_cap_hold(p, 0.09, 0.03, 0.25, s_hold=0.08, N=99)),
        ("ceil_cap_hold(s=0.12, N=99)", lambda p: ceil_cap_hold(p, 0.09, 0.03, 0.25, s_hold=0.12, N=99)),
        ("ceil_cap_hold(s=0.08, N=2)", lambda p: ceil_cap_hold(p, 0.09, 0.03, 0.25, s_hold=0.08, N=2)),
        ("ceil_cap_hold(s=0.08, N=3)", lambda p: ceil_cap_hold(p, 0.09, 0.03, 0.25, s_hold=0.08, N=3)),
        ("ceil_cap(lead=0.08,0.03,H=0.25,N=2)+hold", lambda p: ceil_cap_hold(p, 0.08, 0.03, 0.25, s_hold=0.08, N=2)),
        ("ceil_cap(lead=0.10,0.03,H=0.25,N=3)+hold", lambda p: ceil_cap_hold(p, 0.10, 0.03, 0.25, s_hold=0.08, N=3)),
    ]:
        r_b = score_paths(data, base_evid_paths, fn)
        r_s = score_paths(data, best_paths, fn)
        print(f"  {lbl:42s} | Base V:{r_b['valid'][0]:.4f} E:{r_b['ext'][0]:.4f} | SI V:{r_s['valid'][0]:.4f} E:{r_s['ext'][0]:.4f}")


if __name__ == "__main__":
    main()
