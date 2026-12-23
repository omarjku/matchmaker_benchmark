"""Causal Score-Informed Onset-Activation Matcher (SI-HMM / Viterbi v2).

Fixes from v1 diagnostics:
1. Properly calibrated zero-crossing prior (pi_prior ~ 0.15) so sub-threshold
   harmonic bleed (0.01-0.08) is strictly negative while soft notes (0.20-0.49)
   remain strongly positive.
2. Strict rising-edge / peak-only onset filter (falling tails = 0) + physical
   refractory guard (min_rep_dt = 0.08s) so a 3-frame madmom onset bump never
   double-triggers repeated chords or arpeggios.
3. Exact global normalization of dp[0..M] (fixing the v1 stale-boundary bug
   that caused teleportation jumps when best_state shifted).
4. Wider causal window (win_back=80, win_fwd=80) so true hypotheses survive
   temporary excursions.
5. Proper entry cost / tempo penalty calibration.
"""
import sys
import time
from pathlib import Path

import numba as nb
import numpy as np

sys.path[:0] = [str(Path(__file__).parent), str(Path(__file__).parent.parent)]
from fastpred import eval_path, load
import vpred

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / "experiments" / "cache"
ACT_DIRS = {
    "valid": ROOT / "experiments/amt/madmom_L5/act",
    "ext": ROOT / "external_data/_runs/notes_L5/act",
}
FPS = 50.0
LAT = 0.146


def load_score_events(key):
    s = np.load(CACHE / "score" / f"{key}.npz")
    on, inv = np.unique(s["onset"], return_inverse=True)
    pitches_list = []
    offsets = np.zeros(len(on) + 1, dtype=np.int32)
    for i in range(len(on)):
        ps = np.unique(s["pitch"][inv == i] - 21)
        ps = ps[(ps >= 0) & (ps < 88)]
        pitches_list.append(ps.astype(np.int32))
        offsets[i + 1] = offsets[i] + len(ps)
    pitches = np.concatenate(pitches_list) if pitches_list else np.zeros(0, dtype=np.int32)
    return on.astype(np.float64), pitches, offsets


def load_activations(split, key, c):
    ap = ACT_DIRS[split] / f"{key}.npz"
    if ap.exists():
        d = np.load(ap)
        return d["onset"].astype(np.float32), True
    heard = np.asarray(c["heard"])
    t_end = max(float(c["t_ev"][-1]), float(heard[:, 0].max()) if len(heard) else 1.0)
    T = int(np.ceil((t_end - LAT) * FPS)) + 10
    act = np.zeros((max(T, 10), 88), dtype=np.float32)
    for tk, p in heard:
        f = int(round((tk - LAT) * FPS))
        pi = int(round(p)) - 21
        if 0 <= f < len(act) and 0 <= pi < 88:
            act[f, pi] = 0.99
    return act, False


@nb.njit(cache=True)
def _viterbi_track(
    act,
    on,
    pitches,
    offsets,
    p_hit=0.80,
    q0=0.02,
    pi_prior=0.15,
    gamma=0.5,
    step_cost=0.3,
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
    tempo_alpha=0.20,
    init_tempo=2.0,
    max_neg_dp=-80.0,
    mode_u=0,
):
    """mode_u:
      0 = rising/peak only (u = a[f] if a[f] >= tail_ratio * a[f-1] else 0)
      1 = causal rising flux (u = max(0, a[f] - 0.5 * a[f-1]))
      2 = raw a[f]
    """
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

    # Track active range of non-NEG_INF states to keep normalization exact and fast
    act_lo = 0
    act_hi = 0

    for f in range(T):
        t_now = f / FPS
        any_pos = False
        for p in range(88):
            af = float(act[f, p])
            ap = float(prev_a[p])
            if mode_u == 0:
                u = af if af >= tail_ratio * ap else 0.0
            elif mode_u == 1:
                u = af - 0.5 * ap
                if u < 0.0:
                    u = 0.0
            else:
                u = af
            if u > pi_prior:
                any_pos = True
            if u < 1e-5:
                u = 1e-5
            elif u > 1.0 - 1e-5:
                u = 1.0 - 1e-5
            num = (1.0 - p_hit) * (1.0 - u) * inv_1mpi + p_hit * u * inv_pi
            den = (1.0 - q0) * (1.0 - u) * inv_1mpi + q0 * u * inv_pi
            L[p] = np.log(num / den)
            prev_a[p] = act[f, p]

        # Silent frame shortcut: if no pitch exceeds pi_prior, L[p] <= 0 for all p,
        # so no advance can improve over staying!
        if not any_pos:
            out_k[f] = best_state - 1 if best_state > 0 else 0
            continue

        k_lo = best_state - win_back
        if k_lo < 1:
            k_lo = 1
        k_hi = best_state + win_fwd
        if k_hi > M:
            k_hi = M

        # Copy STAY values for active window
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

            # Skip transition scan if entering k has negative net evidence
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
                        # Check pitch overlap for physical key-repeat refractory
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

        # Commit window
        for k in range(k_lo, k_hi + 1):
            dp[k] = new_dp[k]
            t_ent[k] = new_t[k]
            v_est[k] = new_v[k]
            n_steps[k] = new_ns[k]

        if k_lo < act_lo:
            act_lo = k_lo
        if k_hi > act_hi:
            act_hi = k_hi

        # Find global best over ALL active states (exact!)
        b_s = 0
        b_val = dp[0]
        for k in range(act_lo, act_hi + 1):
            if dp[k] > b_val:
                b_val = dp[k]
                b_s = k

        # Normalize ALL active states & prune dead ones (fixes v1 boundary bug!)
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


def track_piece(split, key, c, **kw):
    on, pitches, offsets = load_score_events(key)
    act, has_act = load_activations(split, key, c)
    ks = _viterbi_track(act, on, pitches, offsets, **kw)
    t = np.arange(len(ks), dtype=np.float64) / FPS + LAT
    b = on[ks]
    keep = np.r_[True, b[1:] != b[:-1]]
    return {"t_ev": t[keep], "b_ev": b[keep], "onsets": on, "gt_t": c["gt_t"], "gt_b": c["gt_b"], "has_act": has_act}


def eval_config(V, E, lead=0.07, margin=0.03, H=0.25, **kw):
    res = {}
    for split, D in [("valid", V), ("ext", E)]:
        paths = {}
        raw_errs = []
        errs = {}
        for k, c in D.items():
            p = track_piece(split, k, c, **kw)
            paths[k] = p
            idx = np.searchsorted(p["t_ev"], c["gt_t"] + LAT, side="right") - 1
            raw_errs.append(np.abs(p["b_ev"][np.clip(idx, 0, None)] - c["gt_b"]))
            t_p, b_p = vpred.ceil_cap(p, lead, margin, H)
            errs[k] = eval_path(t_p, b_p, c)
        e = np.concatenate(list(errs.values()))
        re = np.concatenate(raw_errs)
        worst = sorted(((round(float(v.mean()), 3), k) for k, v in errs.items()), reverse=True)[:5]
        res[split] = {
            "pooled": round(float(e.mean()), 4),
            "acc": round(float((e <= 0.1).mean()), 4),
            "raw146": round(float(re.mean()), 4),
            "gt1": round(float((e * (e > 1.0)).sum() / len(e)), 4),
            "mid": round(float((e * ((e > 0.25) & (e <= 1.0))).sum() / len(e)), 4),
            "worst": worst,
            "paths": paths,
        }
    return res


if __name__ == "__main__":
    X = [l.strip() for l in open(Path(__file__).parent / "ext_clean.txt") if l.startswith("asap")]
    V = {k: dict(v, key=k) for k, v in load("valid").items()}
    E = {k: dict(v, key=k) for k, v in load("ext").items() if k not in X}

    t0 = time.perf_counter()
    r = eval_config(V, E)
    t1 = time.perf_counter()
    print(f"Elapsed: {t1 - t0:.2f}s")
    for sp in ("valid", "ext"):
        x = r[sp]
        print(f"{sp:5s}: pooled={x['pooled']:.4f}  acc={x['acc']:.4f}  raw@146={x['raw146']:.4f}  >1b={x['gt1']:.4f}  0.25-1={x['mid']:.4f}")
        print("  worst:", x["worst"])
