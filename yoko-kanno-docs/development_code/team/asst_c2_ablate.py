"""Fast in-memory experimentation & ablation harness for SI-HMM on valid (20) + clean ext (34)."""
import sys
import time
from pathlib import Path

import numba as nb
import numpy as np

sys.path[:0] = [str(Path(__file__).parent), str(Path(__file__).parent.parent)]
from fastpred import eval_path, load
from evid import merged
import vpred
from asst_c2_sihmm import FPS, LAT, load_activations, load_score_events


def preload_all():
    X = [l.strip() for l in open(Path(__file__).parent / "ext_clean.txt") if l.startswith("asap")]
    V_raw = {k: dict(v, key=k) for k, v in load("valid").items()}
    E_raw = {k: dict(v, key=k) for k, v in load("ext").items() if k not in X}
    VH, EH = load("valid_pthmm"), load("ext_pthmm")

    data = {}
    for split, D, H in [("valid", V_raw, VH), ("ext", E_raw, EH)]:
        items = {}
        for k, c in sorted(D.items()):
            on, pitches, offsets = load_score_events(k)
            act, has_act = load_activations(split, k, c)
            items[k] = {
                "key": k,
                "c": c,
                "h": H[k],
                "on": on,
                "pitches": pitches,
                "offsets": offsets,
                "act": act,
                "has_act": has_act,
            }
        data[split] = items
    return data


@nb.njit(cache=True)
def viterbi_v3(
    act,
    on,
    pitches,
    offsets,
    p_hit=0.55,
    q0=0.01,
    pi_prior=0.12,
    gamma=0.5,
    step_cost=0.25,
    skip_base=2.2,
    skip_note=0.4,
    lam_fast=5.0,
    lam_slow=1.0,
    pause_cap=4.0,
    tau0=0.06,
    max_skip=12,
    win_back=80,
    win_fwd=80,
    min_rep_dt=0.08,
    tail_ratio=0.98,
    chord_win=2,
    chord_decay=0.85,
    tempo_alpha=0.20,
    init_tempo=2.0,
    max_neg_dp=-80.0,
    back_pen=-1.0,
):
    """v3: causal rising-edge filter + optional short causal chord aggregation (chord_win frames)
    + gentle miss penalty (p_hit~0.55) + exact global normalization."""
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
    # Ring buffer of rising-filtered activations for short causal chord window (1..3 frames)
    r_prev1 = np.zeros(88, dtype=np.float32)
    r_prev2 = np.zeros(88, dtype=np.float32)
    L = np.empty(88, dtype=np.float64)

    ev_skip = np.empty(M, dtype=np.float64)
    for m in range(M):
        sz = offsets[m + 1] - offsets[m]
        ev_skip[m] = skip_base + skip_note * (float(sz) ** (1.0 - gamma)) if sz > 0 else skip_base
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
        for p in range(88):
            af = float(act[f, p])
            ap = float(prev_a[p])
            # Strictly rising/peak only (kills falling tails)
            rf = af if af >= tail_ratio * ap else 0.0
            prev_a[p] = act[f, p]

            # Short causal max over rising edges to aggregate rolled chords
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
            out_k[f] = best_state - 1 if best_state > 0 else 0
            continue

        k_lo = best_state - win_back
        if k_lo < 1:
            k_lo = 1
        k_hi = best_state + win_fwd
        if k_hi > M:
            k_hi = M

        for k in range(k_lo, k_hi + 1):
            new_dp[k] = dp[k]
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
                            t_pen = trust * lam_fast * lr * lr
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
                        if (k - j) <= 3 and dt >= 0.05 and db > 0.02 and dt <= 2.5:
                            inst_v = db / dt
                            if inst_v < 0.3:
                                inst_v = 0.3
                            elif inst_v > 8.0:
                                inst_v = 8.0
                            if n_steps[j] < 3:
                                best_v = inst_v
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
        out_k[f] = b_s - 1 if b_s > 0 else 0

    return out_k


def run_eval(data, label="", lead=0.07, margin=0.03, H=0.25, **kw):
    out = {}
    for split in ("valid", "ext"):
        errs, raws = {}, []
        for k, it in data[split].items():
            ks = viterbi_v3(it["act"], it["on"], it["pitches"], it["offsets"], **kw)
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
        worst = sorted(((round(float(v.mean()), 3), k) for k, v in errs.items()), reverse=True)[:3]
        out[split] = (float(e.mean()), float(re.mean()), float((e <= 0.1).mean()),
                      float((e * (e > 1.0)).sum() / len(e)), worst)
    v, e = out["valid"], out["ext"]
    print(f"{label:38s} | V: {v[0]:.4f} (raw {v[1]:.4f}, >1b {v[3]:.4f}) | E: {e[0]:.4f} (raw {e[1]:.4f}, >1b {e[3]:.4f})")
    return out


if __name__ == "__main__":
    t0 = time.perf_counter()
    data = preload_all()
    print(f"Preloaded 54 pieces in {time.perf_counter()-t0:.2f}s")

    # Test principled variations of p_hit, pi_prior, chord_win, lam_fast, lead
    configs = [
        ("p_hit=0.55 pi=0.12 cw=2 lead=0.07", dict(p_hit=0.55, q0=0.01, pi_prior=0.12, chord_win=2, lead=0.07)),
        ("p_hit=0.55 pi=0.12 cw=3 lead=0.07", dict(p_hit=0.55, q0=0.01, pi_prior=0.12, chord_win=3, lead=0.07)),
        ("p_hit=0.45 pi=0.12 cw=2 lead=0.07", dict(p_hit=0.45, q0=0.01, pi_prior=0.12, chord_win=2, lead=0.07)),
        ("p_hit=0.55 pi=0.08 cw=2 lead=0.07", dict(p_hit=0.55, q0=0.01, pi_prior=0.08, chord_win=2, lead=0.07)),
        ("p_hit=0.55 pi=0.10 cw=2 lead=0.07", dict(p_hit=0.55, q0=0.01, pi_prior=0.10, chord_win=2, lead=0.07)),
        ("p_hit=0.55 pi=0.10 cw=2 lf=3.0", dict(p_hit=0.55, q0=0.01, pi_prior=0.10, chord_win=2, lam_fast=3.0, lead=0.07)),
        ("p_hit=0.55 pi=0.10 cw=2 lf=8.0", dict(p_hit=0.55, q0=0.01, pi_prior=0.10, chord_win=2, lam_fast=8.0, lead=0.07)),
        ("p_hit=0.55 pi=0.10 cw=2 sb=1.5", dict(p_hit=0.55, q0=0.01, pi_prior=0.10, chord_win=2, skip_base=1.5, lead=0.07)),
        ("p_hit=0.55 pi=0.10 cw=2 g=0.7", dict(p_hit=0.55, q0=0.01, pi_prior=0.10, chord_win=2, gamma=0.7, lead=0.07)),
        ("p_hit=0.55 pi=0.10 cw=2 lead=0.05", dict(p_hit=0.55, q0=0.01, pi_prior=0.10, chord_win=2, lead=0.05)),
    ]
    best = None
    for lbl, kw in configs:
        r = run_eval(data, lbl, **kw)
        if best is None or (r["valid"][0] + r["ext"][0]) < (best[1]["valid"][0] + best[1]["ext"][0]):
            best = (lbl, r)
    print("\nBest so far:", best[0])
    print("  Valid worst:", best[1]["valid"][4])
    print("  Ext worst:  ", best[1]["ext"][4])
