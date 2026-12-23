"""Controlled ablation of structural fixes to SI-HMM (v4) on valid (20) + clean ext (34).
Fixed downstream predictor: vpred.ceil_cap(lead=0.09, margin=0.03, H=0.25) (same as team baseline)
so all gains are purely from better listening/matching.
"""
import sys
import time
from pathlib import Path

import numba as nb
import numpy as np

sys.path[:0] = [str(Path(__file__).parent), str(Path(__file__).parent.parent)]
from fastpred import eval_path
import vpred
from asst_c2_ablate import preload_all, FPS, LAT


@nb.njit(cache=True)
def viterbi_v4(
    act,
    on,
    pitches,
    offsets,
    p_hit=0.55,
    q0=0.01,
    pi_prior=0.10,
    gamma=0.5,
    step_cost=0.25,
    skip_base=1.5,
    skip_note=0.4,
    lam_fast=4.0,
    lam_slow=1.0,
    fast_cap=3.5,
    pause_cap=4.0,
    tau0=0.06,
    max_skip=16,
    win_back=80,
    win_fwd=100,
    min_rep_dt=0.08,
    tail_ratio=0.98,
    chord_win=2,
    chord_decay=0.85,
    tempo_alpha=0.22,
    max_vstep=0.8,
    init_tempo=2.0,
    max_neg_dp=-80.0,
    stay_decay=0.0,
    stay_overdue=1.5,
    hyst=0.0,
    use_log_tempo=True,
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
    rep_state = 0

    out_k = np.empty(T, dtype=np.int32)
    prev_a = np.zeros(88, dtype=np.float32)
    r_prev1 = np.zeros(88, dtype=np.float32)
    r_prev2 = np.zeros(88, dtype=np.float32)
    L = np.empty(88, dtype=np.float64)
    rf_arr = np.empty(88, dtype=np.float32)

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
        for p in range(88):
            af = float(act[f, p])
            ap = float(prev_a[p])
            rf = af if af >= tail_ratio * ap else 0.0
            prev_a[p] = act[f, p]
            rf_arr[p] = rf
            if rf > max_rf:
                max_rf = rf

            u = rf
            if chord_win >= 2:
                v1 = chord_decay * float(r_prev1[p])
                if v1 > u:
                    u = v1
            if chord_win >= 3:
                v2 = chord_decay * chord_decay * float(r_prev2[p])
                if v2 > u:
                    u = v2
            r_prev2[p] = r_prev1[p]
            r_prev1[p] = rf

            if u > pi_prior:
                any_pos = True
            if u < 1e-5:
                u = 1e-5
            elif u > 1.0 - 1e-5:
                u = 1.0 - 1e-5
            num = (1.0 - p_hit) * (1.0 - u) * inv_1mpi + p_hit * u * inv_pi
            den = (1.0 - q0) * (1.0 - u) * inv_1mpi + q0 * u * inv_pi
            L[p] = np.log(num / den)

        if not any_pos:
            out_k[f] = rep_state - 1 if rep_state > 0 else 0
            continue

        k_lo = best_state - win_back
        if k_lo < 1:
            k_lo = 1
        k_hi = best_state + win_fwd
        if k_hi > M:
            k_hi = M

        # Copy STAY values for active window, with optional overdue-stay decay on loud unexplained frames
        loud_frame = (stay_decay > 0.0) and (max_rf >= 0.5)
        for k in range(k_lo, k_hi + 1):
            val_stay = dp[k]
            if loud_frame and val_stay > NEG_INF * 0.5 and n_steps[k] >= 2:
                ev_k = k - 1
                dt_s = t_now - t_ent[k]
                dt_exp_next = next_db[ev_k] / v_est[k]
                if dt_s > stay_overdue * (dt_exp_next + tau0):
                    # Check if loud pitch is NOT in state k (i.e. genuinely unexplained by k)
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

            llr = 0.0
            for idx in range(p_start, p_end):
                llr += L[pitches[idx]]
            if gamma != 0.0:
                llr /= float(sz) ** gamma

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
                            if fast_cap > 0.0 and tp > fast_cap:
                                tp = fast_cap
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
                            elif use_log_tempo:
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
                                ratio = inst_v / vj
                                if 0.35 <= ratio <= 2.8:
                                    best_v = (1.0 - tempo_alpha) * vj + tempo_alpha * inst_v
                                else:
                                    best_v = (1.0 - 0.3 * tempo_alpha) * vj + 0.3 * tempo_alpha * inst_v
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
        if hyst > 0.0 and rep_state > 0 and b_s != rep_state:
            # Allow smooth small forward steps (rep_state+1..rep_state+2) freely;
            # require margin `hyst` for backward jumps or big forward jumps
            if b_s < rep_state or b_s > rep_state + 2:
                # dp[b_s] == 0.0 after normalization; switch only if dp[rep_state] < -hyst
                if dp[rep_state] >= -hyst:
                    pass  # keep rep_state
                else:
                    rep_state = b_s
            else:
                rep_state = b_s
        else:
            rep_state = b_s
        out_k[f] = rep_state - 1 if rep_state > 0 else 0

    return out_k


def eval_v4(data, label, lead=0.09, margin=0.03, H=0.25, **kw):
    out = {}
    for split in ("valid", "ext"):
        errs, raws = {}, []
        for k, it in data[split].items():
            ks = viterbi_v4(it["act"], it["on"], it["pitches"], it["offsets"], **kw)
            t = np.arange(len(ks), dtype=np.float64) / FPS + LAT
            b = it["on"][ks]
            keep = np.r_[True, b[1:] != b[:-1]]
            p = {"t_ev": t[keep], "b_ev": b[keep], "onsets": it["on"]}
            c = it["c"]
            idx = np.searchsorted(p["t_ev"], c["gt_t"] + LAT, side="right") - 1
            raws.append(np.abs(p["b_ev"][np.clip(idx, 0, None)] - c["gt_b"]))
            errs[k] = eval_path(*vpred.ceil_cap(p, lead, margin, H), c)
        e = np.concatenate(list(errs.values()))
        re = np.concatenate(raws)
        max_p = max(float(v.mean()) for v in errs.values())
        out[split] = (float(e.mean()), float(re.mean()), float((e * (e > 1.0)).sum() / len(e)), max_p, errs)
    v, e = out["valid"], out["ext"]
    print(f"{label:42s} | V: {v[0]:.4f} (raw {v[1]:.4f} >1b {v[2]:.4f}) | E: {e[0]:.4f} (raw {e[1]:.4f} >1b {e[2]:.4f} max {e[3]:.2f})")
    return out


if __name__ == "__main__":
    t0 = time.perf_counter()
    data = preload_all()
    print(f"Preloaded in {time.perf_counter()-t0:.2f}s (all evaluated with fixed ceil_cap 0.09/0.03/0.25)")

    # Reference v3 equivalent (uncapped fast_cap=0, old linear tempo, skip_base=2.2, lf=3.0)
    base_kw = dict(p_hit=0.55, q0=0.01, pi_prior=0.10, chord_win=2, skip_base=2.2, lam_fast=3.0,
                   fast_cap=0.0, use_log_tempo=False, max_skip=12, stay_decay=0.0, hyst=0.0)
    eval_v4(data, "0. Ref v3 (lf=3, sb=2.2, no fast_cap)", **base_kw)

    # Fix A: fast_cap + log_tempo (also test lf=8.0 to prove cliff-edge freeze is GONE!)
    eval_v4(data, "A1. +fast_cap=4.0 +log_tempo (lf=3)", **{**base_kw, "fast_cap": 4.0, "use_log_tempo": True})
    eval_v4(data, "A2. +fast_cap=3.0 +log_tempo (lf=4)", **{**base_kw, "fast_cap": 3.0, "lam_fast": 4.0, "use_log_tempo": True})
    eval_v4(data, "A3. +fast_cap=3.5 +log_tempo (lf=8!)", **{**base_kw, "fast_cap": 3.5, "lam_fast": 8.0, "use_log_tempo": True})
    eval_v4(data, "A4. +fast_cap=2.5 +log_tempo (lf=4)", **{**base_kw, "fast_cap": 2.5, "lam_fast": 4.0, "use_log_tempo": True})

    # Fix B: Calibrated skip_base + max_skip=16
    a_best = dict(base_kw, fast_cap=3.5, lam_fast=4.0, use_log_tempo=True, max_skip=16)
    for sb in (0.8, 1.0, 1.2, 1.5, 1.8):
        eval_v4(data, f"B. +sb={sb:.1f} max_skip=16", **{**a_best, "skip_base": sb})

    # Fix C: Overdue-stay decay on loud unexplained frames
    b_best = dict(a_best, skip_base=1.2)
    for sd in (0.2, 0.4, 0.8, 1.2):
        eval_v4(data, f"C. sb=1.2 +stay_decay={sd:.1f}", **{**b_best, "stay_decay": sd})

    # Fix D: Jump hysteresis
    for hy in (0.5, 1.0, 2.0):
        eval_v4(data, f"D. sb=1.2 +hyst={hy:.1f}", **{**b_best, "hyst": hy})
