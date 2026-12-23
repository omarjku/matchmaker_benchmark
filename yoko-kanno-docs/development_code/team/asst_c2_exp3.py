"""Experiment 3: Unexplained-onset precision penalty + combined clean upgrades on SI-HMM.
Onset-only (no frame tensor needed), evaluated with FIXED vpred.ceil_cap(0.09, 0.03, 0.25)
on valid (20) + clean ext (34).
"""
import sys
import time
from pathlib import Path

import numba as nb
import numpy as np

sys.path[:0] = [str(Path(__file__).parent), str(Path(__file__).parent.parent)]
from fastpred import eval_path, load
import vpred
from asst_c2_sihmm import ACT_DIRS, FPS, LAT, load_score_events


def preload_onset_only():
    X = [l.strip() for l in open(Path(__file__).parent / "ext_clean.txt") if l.startswith("asap")]
    V_raw = {k: dict(v, key=k) for k, v in load("valid").items()}
    E_raw = {k: dict(v, key=k) for k, v in load("ext").items() if k not in X}
    VH, EH = load("valid_pthmm"), load("ext_pthmm")
    data = {}
    for split, D, H in [("valid", V_raw, VH), ("ext", E_raw, EH)]:
        items = {}
        for k, c in sorted(D.items()):
            on, pitches, offsets = load_score_events(k)
            ap = ACT_DIRS[split] / f"{k}.npz"
            if ap.exists():
                act = np.load(ap)["onset"].astype(np.float32)
                has_act = True
            else:
                heard = np.asarray(c["heard"])
                t_end = max(float(c["t_ev"][-1]), float(heard[:, 0].max()) if len(heard) else 1.0)
                T = int(np.ceil((t_end - LAT) * FPS)) + 10
                act = np.zeros((max(T, 10), 88), dtype=np.float32)
                for tk, p in heard:
                    f = int(np.ceil((tk - LAT) * FPS))
                    pi = int(round(p)) - 21
                    if 0 <= f < len(act) and 0 <= pi < 88:
                        act[f, pi] = 0.99
                has_act = False
            items[k] = {
                "key": k, "c": c, "h": H[k], "on": on, "pitches": pitches, "offsets": offsets,
                "act": act, "has_act": has_act,
            }
        data[split] = items
    return data


@nb.njit(cache=True)
def viterbi_v6(
    act,
    on,
    pitches,
    offsets,
    p_hit=0.55,
    q0=0.01,
    pi_prior=0.10,
    gamma=0.5,
    step_cost=0.25,
    skip_base=1.0,
    skip_note=0.4,
    lam_fast=4.0,
    lam_slow=1.0,
    fast_cap=3.0,
    fast_cap_skip_add=1.5,
    pause_cap=4.0,
    tau0=0.06,
    max_skip=16,
    win_back=80,
    win_fwd=100,
    min_rep_dt=0.08,
    tail_ratio=0.98,
    chord_win=2,
    chord_decay=0.85,
    single_win1=True,
    tempo_alpha=0.22,
    max_vstep=0.8,
    init_tempo=2.0,
    max_neg_dp=-80.0,
    stay_decay=0.5,
    stay_overdue=1.5,
    unexp_pen=0.5,
    unexp_mode=0,    # 0: count rf>=0.5, 1: soft sum max(0, rf-0.35)/(1-0.35), 2: count rf>=0.35, 3: count uc>=0.5
    unexp_cap=0.0,   # >0 caps unexplained penalty per frame
):
    T = act.shape[0]
    M = len(on)
    N = M + 1
    NEG_INF = -1e18

    dp = np.full(N, NEG_INF, dtype=np.float64)
    t_ent = np.full(N, -1.0, dtype=np.float64)
    v_est = np.full(N, init_tempo, dtype=np.float64)
    n_steps = np.zeros(N, dtype=np.int32)

    dp[0] = 0.0
    best_state = 0

    out_k = np.empty(T, dtype=np.int32)
    prev_a = np.zeros(88, dtype=np.float32)
    r_prev1 = np.zeros(88, dtype=np.float32)
    L1 = np.empty(88, dtype=np.float64)
    Lc = np.empty(88, dtype=np.float64)
    rf_arr = np.empty(88, dtype=np.float32)
    unexp_w = np.empty(88, dtype=np.float64)

    ev_skip = np.empty(M, dtype=np.float64)
    next_db = np.empty(M, dtype=np.float64)
    for m in range(M):
        sz = offsets[m + 1] - offsets[m]
        ev_skip[m] = skip_base + skip_note * (float(sz) ** (1.0 - gamma)) if sz > 0 else skip_base
        next_db[m] = (on[m + 1] - on[m]) if (m + 1 < M) else 1.0
    ev_skip_cs = np.zeros(M + 1, dtype=np.float64)
    for m in range(M):
        ev_skip_cs[m + 1] = ev_skip_cs[m] + ev_skip[m]

    new_dp = np.empty(N, dtype=np.float64)
    new_t = np.empty(N, dtype=np.float64)
    new_v = np.empty(N, dtype=np.float64)
    new_ns = np.empty(N, dtype=np.int32)

    inv_pi = 1.0 / pi_prior
    inv_1mpi = 1.0 / (1.0 - pi_prior)

    act_lo = 0
    act_hi = 0

    for f in range(T):
        t_now = f / FPS
        any_pos = False
        max_rf = 0.0
        tot_unexp = 0.0
        for p in range(88):
            af = float(act[f, p])
            ap = float(prev_a[p])
            prev_a[p] = act[f, p]

            rf = af if af >= tail_ratio * ap else 0.0
            rf_arr[p] = rf
            if rf > max_rf:
                max_rf = rf

            uc = rf
            if chord_win >= 2:
                v1 = chord_decay * float(r_prev1[p])
                if v1 > uc:
                    uc = v1
            r_prev1[p] = rf

            u1 = rf if single_win1 else uc
            if uc > pi_prior or u1 > pi_prior:
                any_pos = True

            # Unexplained onset weight for pitch p
            uw = 0.0
            if unexp_mode == 0:
                uw = 1.0 if rf >= 0.5 else 0.0
            elif unexp_mode == 1:
                if rf > 0.35:
                    uw = (rf - 0.35) / 0.65
            elif unexp_mode == 2:
                uw = 1.0 if rf >= 0.35 else 0.0
            else:
                uw = 1.0 if uc >= 0.5 else 0.0
            unexp_w[p] = uw
            tot_unexp += uw

            # L1
            uu = u1
            if uu < 1e-5:
                uu = 1e-5
            elif uu > 1.0 - 1e-5:
                uu = 1.0 - 1e-5
            num = (1.0 - p_hit) * (1.0 - uu) * inv_1mpi + p_hit * uu * inv_pi
            den = (1.0 - q0) * (1.0 - uu) * inv_1mpi + q0 * uu * inv_pi
            L1[p] = np.log(num / den)

            if single_win1:
                uu = uc
                if uu < 1e-5:
                    uu = 1e-5
                elif uu > 1.0 - 1e-5:
                    uu = 1.0 - 1e-5
                num = (1.0 - p_hit) * (1.0 - uu) * inv_1mpi + p_hit * uu * inv_pi
                den = (1.0 - q0) * (1.0 - uu) * inv_1mpi + q0 * uu * inv_pi
                Lc[p] = np.log(num / den)
            else:
                Lc[p] = L1[p]

        if not any_pos:
            out_k[f] = best_state - 1 if best_state > 0 else 0
            continue

        k_lo = best_state - win_back
        if k_lo < 1:
            k_lo = 1
        k_hi = best_state + win_fwd
        if k_hi > M:
            k_hi = M

        loud_frame = (stay_decay > 0.0) and (max_rf >= 0.5)
        for k in range(k_lo, k_hi + 1):
            val_stay = dp[k]
            if loud_frame and val_stay > NEG_INF * 0.5 and n_steps[k] >= 2:
                ev_k = k - 1
                dt_s = t_now - t_ent[k]
                dt_exp_next = next_db[ev_k] / v_est[k]
                if dt_s > stay_overdue * (dt_exp_next + tau0):
                    p_s = offsets[ev_k]
                    p_e = offsets[ev_k + 1]
                    max_in_k = 0.0
                    for idx in range(p_s, p_e):
                        rv = float(rf_arr[pitches[idx]])
                        if rv > max_in_k:
                            max_in_k = rv
                    if max_in_k < 0.35:
                        val_stay -= stay_decay
            new_dp[k] = val_stay
            new_t[k] = t_ent[k]
            new_v[k] = v_est[k]
            new_ns[k] = n_steps[k]

        for k in range(k_lo, k_hi + 1):
            ev_k = k - 1
            p_start = offsets[ev_k]
            p_end = offsets[ev_k + 1]
            sz = p_end - p_start
            if sz == 0:
                continue

            if sz == 1:
                llr = L1[pitches[p_start]]
            else:
                llr = 0.0
                for idx in range(p_start, p_end):
                    llr += Lc[pitches[idx]]
                if gamma != 0.0:
                    llr /= float(sz) ** gamma

            if unexp_pen > 0.0 and tot_unexp > 0.0:
                explained = 0.0
                for idx in range(p_start, p_end):
                    explained += unexp_w[pitches[idx]]
                extra = tot_unexp - explained
                if extra > 0.0:
                    up = unexp_pen * extra
                    if unexp_cap > 0.0 and up > unexp_cap:
                        up = unexp_cap
                    llr -= up

            if llr <= step_cost:
                continue

            j_lo = k - max_skip - 1
            if j_lo < 0:
                j_lo = 0

            best_val = new_dp[k]
            best_t = new_t[k]
            best_v = new_v[k]
            best_ns = new_ns[k]

            for j in range(j_lo, k):
                base = dp[j]
                if base <= NEG_INF * 0.5:
                    continue

                if j == 0:
                    sk = ev_skip_cs[ev_k]
                    val = base + llr - step_cost - sk
                    if val > best_val:
                        best_val = val
                        best_t = t_now
                        best_v = init_tempo
                        best_ns = 1
                else:
                    ev_j = j - 1
                    dt = t_now - t_ent[j]
                    if dt < 1e-6:
                        continue
                    if dt < min_rep_dt:
                        overlap = False
                        j_ps = offsets[ev_j]
                        j_pe = offsets[ev_j + 1]
                        for a_i in range(p_start, p_end):
                            pa = pitches[a_i]
                            for b_i in range(j_ps, j_pe):
                                if pitches[b_i] == pa:
                                    overlap = True
                                    break
                            if overlap:
                                break
                        if overlap:
                            continue

                    n_sk = k - j - 1
                    sk = ev_skip_cs[ev_k] - ev_skip_cs[ev_j + 1]
                    db = on[ev_k] - on[ev_j]
                    vj = v_est[j]
                    t_pen = 0.0
                    if n_steps[j] >= 2 and db > 0.0:
                        dt_exp = db / vj
                        lr = np.log((dt + tau0) / (dt_exp + tau0))
                        trust = 1.0 if n_steps[j] >= 5 else 0.25 * (n_steps[j] - 1)
                        if lr < 0.0:
                            tp = trust * lam_fast * lr * lr
                            fc = fast_cap + fast_cap_skip_add * float(n_sk)
                            if fc > 0.0 and tp > fc:
                                tp = fc
                            t_pen = tp
                        else:
                            tp = trust * lam_slow * lr * lr
                            if tp > pause_cap:
                                tp = pause_cap
                            t_pen = tp

                    val = base + llr - step_cost - sk - t_pen
                    if val > best_val:
                        best_val = val
                        best_t = t_now
                        best_ns = n_steps[j] + 1
                        if (k - j) <= 4 and dt >= 0.04 and db > 0.02 and dt <= 2.5:
                            inst_v = db / dt
                            if inst_v < 0.3:
                                inst_v = 0.3
                            elif inst_v > 9.0:
                                inst_v = 9.0
                            if n_steps[j] < 3:
                                best_v = inst_v
                            else:
                                dlog = np.log(inst_v / vj)
                                if dlog > max_vstep:
                                    dlog = max_vstep
                                elif dlog < -max_vstep:
                                    dlog = -max_vstep
                                best_v = vj * np.exp(tempo_alpha * dlog)
                                if best_v < 0.3:
                                    best_v = 0.3
                                elif best_v > 9.0:
                                    best_v = 9.0
                        else:
                            best_v = vj

            new_dp[k] = best_val
            new_t[k] = best_t
            new_v[k] = best_v
            new_ns[k] = best_ns

        for k in range(k_lo, k_hi + 1):
            dp[k] = new_dp[k]
            t_ent[k] = new_t[k]
            v_est[k] = new_v[k]
            n_steps[k] = new_ns[k]

        if k_lo < act_lo:
            act_lo = k_lo
        if k_hi > act_hi:
            act_hi = k_hi

        b_s = 0
        b_val = dp[0]
        for k in range(act_lo, act_hi + 1):
            if dp[k] > b_val:
                b_val = dp[k]
                b_s = k

        new_lo = N
        new_hi = 0
        if dp[0] > NEG_INF * 0.5:
            dp[0] -= b_val
            if dp[0] < max_neg_dp:
                dp[0] = NEG_INF
        for k in range(act_lo, act_hi + 1):
            if dp[k] > NEG_INF * 0.5:
                v = dp[k] - b_val
                if v < max_neg_dp:
                    dp[k] = NEG_INF
                else:
                    dp[k] = v
                    if k < new_lo:
                        new_lo = k
                    if k > new_hi:
                        new_hi = k
        act_lo = new_lo if new_lo <= new_hi else 0
        act_hi = new_hi

        best_state = b_s
        out_k[f] = b_s - 1 if b_s > 0 else 0

    return out_k


def eval_v6(data, label, **kw):
    out = {}
    for split in ("valid", "ext"):
        errs, raws = {}, []
        for k, it in data[split].items():
            ks = viterbi_v6(it["act"], it["on"], it["pitches"], it["offsets"], **kw)
            t = np.arange(len(ks), dtype=np.float64) / FPS + LAT
            b = it["on"][ks]
            keep = np.r_[True, b[1:] != b[:-1]]
            p = {"t_ev": t[keep], "b_ev": b[keep], "onsets": it["on"]}
            c = it["c"]
            idx = np.searchsorted(p["t_ev"], c["gt_t"] + LAT, side="right") - 1
            raws.append(np.abs(p["b_ev"][np.clip(idx, 0, None)] - c["gt_b"]))
            errs[k] = eval_path(*vpred.ceil_cap(p, 0.09, 0.03, 0.25), c)
        e = np.concatenate(list(errs.values()))
        re = np.concatenate(raws)
        max_p = max(float(v.mean()) for v in errs.values())
        out[split] = (float(e.mean()), float(re.mean()), float((e * (e > 1.0)).sum() / len(e)), max_p)
    v, e = out["valid"], out["ext"]
    print(f"{label:44s} | V: {v[0]:.4f} (raw {v[1]:.4f} >1b {v[2]:.4f}) | E: {e[0]:.4f} (raw {e[1]:.4f} >1b {e[2]:.4f} max {e[3]:.2f})")
    return out


if __name__ == "__main__":
    t0 = time.perf_counter()
    data = preload_onset_only()
    print(f"Preloaded in {time.perf_counter()-t0:.2f}s")

    base = dict(p_hit=0.55, q0=0.01, pi_prior=0.10, chord_win=2, single_win1=True,
                skip_base=1.0, lam_fast=4.0, fast_cap=3.0, fast_cap_skip_add=1.5,
                max_skip=16, stay_decay=0.5, unexp_pen=0.0, unexp_mode=0, unexp_cap=0.0)
    eval_v6(data, "0. Base (sw1+fcs=1.5, unexp=0)", **base)

    # 1. Sweep unexp_pen strength (mode 0: rf>=0.5)
    for up in (0.5, 0.75, 1.0, 1.25, 1.5, 2.0):
        eval_v6(data, f"1. unexp_pen={up:.2f} (rf>=0.5)", **{**base, "unexp_pen": up})

    # 2. Test soft/threshold modes & cap at unexp_pen=1.0
    eval_v6(data, "2a. mode=1 (soft rf>0.35) up=1.0", **{**base, "unexp_pen": 1.0, "unexp_mode": 1})
    eval_v6(data, "2b. mode=1 (soft rf>0.35) up=1.5", **{**base, "unexp_pen": 1.5, "unexp_mode": 1})
    eval_v6(data, "2c. mode=2 (rf>=0.35) up=1.0", **{**base, "unexp_pen": 1.0, "unexp_mode": 2})
    eval_v6(data, "2d. mode=3 (uc>=0.5) up=1.0", **{**base, "unexp_pen": 1.0, "unexp_mode": 3})
    eval_v6(data, "2e. mode=0 up=1.0 cap=2.5", **{**base, "unexp_pen": 1.0, "unexp_cap": 2.5})
    eval_v6(data, "2f. mode=0 up=1.25 cap=3.0", **{**base, "unexp_pen": 1.25, "unexp_cap": 3.0})

    # 3. Interaction with skip_base and window width once unexp_pen=1.0 is active
    u_base = dict(base, unexp_pen=1.0, unexp_mode=0)
    for sb in (0.7, 0.85, 1.0, 1.2):
        eval_v6(data, f"3a. up=1.0 sb={sb:.2f}", **{**u_base, "skip_base": sb})
    eval_v6(data, "3b. up=1.0 wide(wb=120 wf=140 ms=20)", **{**u_base, "win_back": 120, "win_fwd": 140, "max_skip": 20, "max_neg_dp": -120.0})
    eval_v6(data, "3c. up=1.0 stay_decay=0.0", **{**u_base, "stay_decay": 0.0})
    eval_v6(data, "3d. up=1.0 stay_decay=0.8", **{**u_base, "stay_decay": 0.8})
