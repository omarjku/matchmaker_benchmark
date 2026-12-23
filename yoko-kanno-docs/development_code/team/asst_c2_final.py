"""Clean causal Score-Informed Onset-Activation Matcher (SI-HMM) for piano score following.

Replaces hard onset thresholding (0.5) + Dannenberg DP + pthmm + evidence arbiter with a
single self-contained causal Viterbi trellis operating directly on madmom CNN raw onset
activations (50 fps, 88 keys, 146 ms look-ahead latency).

Key components (each verified by controlled ablation on valid 20 + unseen clean ext 34):
1. Calibrated continuous onset log-likelihood ratio L(u; p_hit=0.55, q0=0.01, pi_prior=0.10)
   on strictly rising/peak edges (killing falling onset tails), with a 2-frame causal
   rolled-chord aggregation ONLY for multi-note chords (sz >= 2) and physical 80 ms
   refractory guard for repeated overlapping pitches.
2. Precision penalty (unexp_pen=0.55) for entering a candidate score event when other loud
   simultaneous onsets (rf >= 0.5) remain unexplained — prevents 1-note events from hijacking
   multi-note chords.
3. Bounded fast-side & slow-side log-tempo penalty (fast_cap=3.0 + 1.5*n_skip, pause_cap=4.0)
   with log-space tempo EMA — handles 10x+ subito presto/lento switches without freezing while
   blocking premature multi-event forward teleports.
4. Bayesian-calibrated event skip cost (skip_base=0.55, skip_note=0.4) + overdue-stay decay
   (stay_decay=0.5 on loud unexplained frames) — tracks cleanly through sustain-masked fast
   arpeggios without freezing, while holding pauses/fermatas cleanly.
5. Exact global active-range DP normalization (zero stale-boundary teleportation).

Also includes `ceil_cap_hold`: a 1-line causal fix to `vpred.ceil_cap` that advances to the
immediate next score onset once `s_hold=0.08 s` has passed after a position change even when
the 3 s trailing tempo window collapses to 0 during long held chords.
"""
import sys
from pathlib import Path

import numba as nb
import numpy as np

sys.path[:0] = [str(Path(__file__).parent), str(Path(__file__).parent.parent)]
import vpred

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / "experiments" / "cache"
ACT_DIRS = {
    "valid": ROOT / "experiments/amt/madmom_L5/act",
    "ext": ROOT / "external_data/_runs/notes_L5/act",
}
FPS = 50.0
LAT = 0.146

# Clean, principled default configuration (sits in the center of a wide flat basin)
DEFAULT_PARAMS = dict(
    p_hit=0.55,
    q0=0.01,
    pi_prior=0.10,
    gamma=0.5,
    step_cost=0.25,
    skip_base=0.55,
    skip_note=0.40,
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
    chord_decay=0.85,
    tempo_alpha=0.22,
    max_vstep=0.8,
    init_tempo=2.0,
    max_neg_dp=-80.0,
    stay_decay=0.5,
    stay_overdue=1.5,
    unexp_pen=0.55,
)


def load_score_events(key):
    """Load unique score onset beats and packed 0..87 pitch indices per onset."""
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


def load_onset_activations(split, key, c=None):
    """Load cached madmom L5 onset activations (T, 88) float32; causal fallback to `heard` if absent."""
    ap = ACT_DIRS[split] / f"{key}.npz"
    if ap.exists():
        return np.load(ap)["onset"].astype(np.float32), True
    if c is None:
        raise FileNotFoundError(f"Missing activation file {ap} and no fallback dict provided")
    heard = np.asarray(c["heard"])
    t_end = max(float(c["t_ev"][-1]), float(heard[:, 0].max()) if len(heard) else 1.0)
    T = int(np.ceil((t_end - LAT) * FPS)) + 10
    act = np.zeros((max(T, 10), 88), dtype=np.float32)
    for tk, p in heard:
        f = int(np.ceil((tk - LAT) * FPS))  # causal ceil: never earlier than tk
        pi = int(round(p)) - 21
        if 0 <= f < len(act) and 0 <= pi < 88:
            act[f, pi] = 0.99
    return act, False


@nb.njit(cache=True)
def si_hmm_track(
    act,
    on,
    pitches,
    offsets,
    p_hit=0.55,
    q0=0.01,
    pi_prior=0.10,
    gamma=0.5,
    step_cost=0.25,
    skip_base=0.55,
    skip_note=0.40,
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
    chord_decay=0.85,
    tempo_alpha=0.22,
    max_vstep=0.8,
    init_tempo=2.0,
    max_neg_dp=-80.0,
    stay_decay=0.5,
    stay_overdue=1.5,
    unexp_pen=0.55,
):
    """Strictly causal frame-by-frame Viterbi score tracker on raw onset activations.

    At frame f (corresponding to audio available at time f/FPS + LAT), uses ONLY
    act[0..f] and the score (on, pitches, offsets) to emit the MAP score-event index out_k[f].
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
    r_prev1 = np.zeros(88, dtype=np.float32)
    L1 = np.empty(88, dtype=np.float64)
    Lc = np.empty(88, dtype=np.float64)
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
        n_loud = 0

        for p in range(88):
            af = float(act[f, p])
            ap = float(prev_a[p])
            prev_a[p] = act[f, p]

            # Causal rising/peak onset filter (kills falling tails)
            rf = af if af >= tail_ratio * ap else 0.0
            rf_arr[p] = rf
            if rf > max_rf:
                max_rf = rf
            if rf >= 0.5:
                n_loud += 1

            # 2-frame causal aggregation for multi-note rolled chords
            uc = rf
            v1 = chord_decay * float(r_prev1[p])
            if v1 > uc:
                uc = v1
            r_prev1[p] = rf

            if uc > pi_prior or rf > pi_prior:
                any_pos = True

            # Single-note emission LLR (sharp 1-frame rising edge)
            u1 = rf
            if u1 < 1e-5:
                u1 = 1e-5
            elif u1 > 1.0 - 1e-5:
                u1 = 1.0 - 1e-5
            num = (1.0 - p_hit) * (1.0 - u1) * inv_1mpi + p_hit * u1 * inv_pi
            den = (1.0 - q0) * (1.0 - u1) * inv_1mpi + q0 * u1 * inv_pi
            L1[p] = np.log(num / den)

            # Chord emission LLR (2-frame causal max)
            u2 = uc
            if u2 < 1e-5:
                u2 = 1e-5
            elif u2 > 1.0 - 1e-5:
                u2 = 1.0 - 1e-5
            num = (1.0 - p_hit) * (1.0 - u2) * inv_1mpi + p_hit * u2 * inv_pi
            den = (1.0 - q0) * (1.0 - u2) * inv_1mpi + q0 * u2 * inv_pi
            Lc[p] = np.log(num / den)

        if not any_pos:
            out_k[f] = best_state - 1 if best_state > 0 else 0
            continue

        k_lo = best_state - win_back
        if k_lo < 1:
            k_lo = 1
        k_hi = best_state + win_fwd
        if k_hi > M:
            k_hi = M

        # STAY branch (+ gentle overdue-stay decay on loud unexplained frames)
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

        # ADVANCE branch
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

            if unexp_pen > 0.0 and n_loud > 0:
                explained = 0
                for idx in range(p_start, p_end):
                    if rf_arr[pitches[idx]] >= 0.5:
                        explained += 1
                extra = n_loud - explained
                if extra > 0:
                    llr -= unexp_pen * float(extra)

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

        # Exact global active-range argmax & normalization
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


def track_piece(act, on, pitches, offsets, **kw):
    """Run SI-HMM on (act, score) and return a causal event-stream dict compatible with vpred."""
    params = dict(DEFAULT_PARAMS)
    params.update(kw)
    ks = si_hmm_track(act, on, pitches, offsets, **params)
    t = np.arange(len(ks), dtype=np.float64) / FPS + LAT
    b = on[ks]
    keep = np.r_[True, b[1:] != b[:-1]]
    return {"t_ev": t[keep], "b_ev": b[keep], "onsets": on}


def ceil_cap_hold(c, lead=0.09, margin=0.03, H=0.25, s_hold=0.08, N=99):
    """Causal vpred.ceil_cap plus held-chord fix: once s_hold seconds have elapsed after
    the last position change (past chord spread), report at least the immediate next score
    onset even when the 3 s trailing tempo collapses to 0 during long held notes/rests."""
    ticks, b, tc, tempo = vpred.state(c["t_ev"], c["b_ev"])
    p = b + tempo * np.minimum(lead + ticks - tc, H)
    on = c["onsets"]
    i = np.searchsorted(on, p - margin, side="left")
    ib = np.searchsorted(on, b, side="left")
    i = np.minimum(i, ib + N)
    pred = np.maximum(b, np.where(i < len(on), on[np.minimum(i, len(on) - 1)], b))
    inxt = np.searchsorted(on, b, side="right")
    nxt = np.where(inxt < len(on), on[np.minimum(inxt, len(on) - 1)], b)
    pred = np.where(ticks - tc >= s_hold, np.maximum(pred, nxt), pred)
    return ticks, pred
