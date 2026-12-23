"""Causal SI-HMM score tracker vtrack3: soft/pedaled adaptive AGC + soft-threshold stay decay (Assistant C).

Drop-in variant of ``team/asst_c_vtrack2.py`` / ``asst_b2_tracker.track`` /
``solution_build.si_online.si_hmm_step`` with identical ``track(act, on, pitches, offsets)``
signature and strictly causal frame-by-frame state interface (``new_state`` + ``si_hmm_step``).

Retains all six improvements from ``team/asst_c_vtrack2.py``:
1. Calibrated soft/pedaled emission model (``pi_prior=0.05``, ``p_hit=0.45``).
2. Leading-edge-only overdue-stay decay (1-bit ``prev_loud`` in ``st[3]``) +
   end-of-score guard (``ev_k < M - 1``).
3. Fermata-safe slow-side tempo cap (``pause_cap=1.5``, keeping ``lam_slow=1.0``).
4. Matched fast-side temporal guard (``lam_fast=5.5``).
5. Bidirectional frontier-following search window (``max_win_back=200``, ``max_win_fwd=400``).
6. Deeper Viterbi beam survival (``max_neg_dp=-160.0``).

Adds two minimal, zero-overhead causal mechanisms specifically targeting soft *pp* + pedal
and upright-piano attenuated passages (validated strictly on 367 clean TUNE pieces, 50
ProxyTune segments, and a 216-trial TUNE recovery stress suite):
7. Asymmetric peak-follower, noise-floor-safe soft-passage gain (1 scalar float state
   ``env_st[0] = env_peak``, initialized to ``0.90``):
   - Updates ``env_peak`` only on genuine onset frames (``max_rf_raw >= env_upd_min=0.10``)
     with fast attack (``env_a_up=0.08``) and slower release (``env_a_dn=0.04``), so brief
     inter-note ripples in loud passages never drag the envelope down.
   - Completely inactive (bit-for-bit identical to ``vtrack2``) on normal/loud passages
     (``env_peak >= env_thr=0.75``).
   - In genuinely soft *pp* / upright passages (``env_peak < 0.75``), applies bounded gain
     ``g = min(env_max_gain=1.8, 0.75 / max(env_peak, 0.20))`` strictly ABOVE the emission
     noise floor ``pi_prior``: ``rf <- min(1.0, pi_prior + (rf - pi_prior) * g)`` for
     ``rf > pi_prior``. Sub-threshold pedal/resonance ripples (``<= pi_prior``) are never
     amplified, preventing repeated-pitch false triggers while lifting soft *pp* onsets
     and partial-chord melody hits cleanly above ``step_cost``.
8. Soft-threshold leading-edge overdue-stay decay (``stay_loud_thr=0.30``, linear soft
   scaling ``min(1.0, max_rf / 0.5)``): allows overdue-stay escape in *pp* passages where
   consecutive real onsets peak at ``0.30..0.49`` while keeping silent frames and fermatas
   strictly undecayed.
"""
import numba as nb
import numpy as np

FPS = 50.0
LAT = 0.12

PARAMS = dict(
    p_hit=0.45,
    q0=0.01,
    pi_prior=0.05,
    gamma=0.5,
    step_cost=0.25,
    skip_base=0.55,
    skip_note=0.40,
    lam_fast=5.5,
    lam_slow=1.0,
    fast_cap=3.0,
    fast_cap_skip_add=1.5,
    pause_cap=1.5,
    tau0=0.06,
    max_skip=16,
    win_back=80,
    win_fwd=100,
    max_win_back=200,
    max_win_fwd=400,
    min_rep_dt=3.5 / FPS,
    tail_ratio=0.98,
    chord_decay=0.85,
    tempo_alpha=0.22,
    max_vstep=0.8,
    init_tempo=2.0,
    max_neg_dp=-160.0,
    stay_decay=0.5,
    stay_overdue=1.5,
    stay_loud_thr=0.30,
    unexp_pen=0.55,
    env_thr=0.75,
    env_max_gain=1.8,
    env_upd_min=0.10,
    env_a_up=0.08,
    env_a_dn=0.04,
)


@nb.njit(cache=True)
def si_hmm_step(
    act,
    f0,
    dp,
    t_ent,
    v_est,
    n_steps,
    prev_a,
    r_prev1,
    env_st,
    st,
    on,
    pitches,
    offsets,
    p_hit=0.45,
    q0=0.01,
    pi_prior=0.05,
    gamma=0.5,
    step_cost=0.25,
    skip_base=0.55,
    skip_note=0.40,
    lam_fast=5.5,
    lam_slow=1.0,
    fast_cap=3.0,
    fast_cap_skip_add=1.5,
    pause_cap=1.5,
    tau0=0.06,
    max_skip=16,
    win_back=80,
    win_fwd=100,
    max_win_back=200,
    max_win_fwd=400,
    min_rep_dt=3.5 / FPS,
    tail_ratio=0.98,
    chord_decay=0.85,
    tempo_alpha=0.22,
    max_vstep=0.8,
    init_tempo=2.0,
    max_neg_dp=-160.0,
    stay_decay=0.5,
    stay_overdue=1.5,
    stay_loud_thr=0.30,
    unexp_pen=0.55,
    env_thr=0.75,
    env_max_gain=1.8,
    env_upd_min=0.10,
    env_a_up=0.08,
    env_a_dn=0.04,
):
    """Strictly causal frame-by-frame Viterbi score tracker on raw 50 Hz onset activations.

    Expressible directly in ``solution_build/si_online.py`` style: calling this function
    one frame at a time (``act[f:f+1], f``) produces bit-for-bit identical states and
    outputs to calling it on a contiguous slice.
    """
    T = act.shape[0]
    M = len(on)
    N = M + 1
    NEG_INF = -1e18

    out_k = np.empty(T, dtype=np.int32)
    if T == 0 or M == 0:
        for f in range(T):
            out_k[f] = 0
        return out_k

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

    best_state = st[0]
    act_lo = st[1]
    act_hi = st[2]
    prev_loud = st[3]
    env_peak = env_st[0]

    for f in range(T):
        t_now = (f0 + f) / FPS
        any_pos = False
        max_rf_raw = 0.0

        # Pass 1: causal rising-edge onset filter + raw frame peak
        for p in range(88):
            af = float(act[f, p])
            ap = float(prev_a[p])
            prev_a[p] = act[f, p]

            rf = af if af >= tail_ratio * ap else 0.0
            rf_arr[p] = rf
            if rf > max_rf_raw:
                max_rf_raw = rf

        # Causal asymmetric peak follower for soft-passage detection
        if max_rf_raw >= env_upd_min:
            if max_rf_raw > env_peak:
                env_peak = (1.0 - env_a_up) * env_peak + env_a_up * max_rf_raw
            else:
                env_peak = (1.0 - env_a_dn) * env_peak + env_a_dn * max_rf_raw

        act_gain = 1.0
        if env_max_gain > 1.0 and env_peak < env_thr:
            g = env_thr / (env_peak if env_peak > 0.20 else 0.20)
            if g > env_max_gain:
                g = env_max_gain
            act_gain = g

        # Pass 2: noise-floor-safe soft-passage gain + 2-frame chord aggregation + LLRs
        max_rf = 0.0
        n_loud = 0
        for p in range(88):
            rf = float(rf_arr[p])
            if act_gain > 1.0 and rf > pi_prior:
                rf = pi_prior + (rf - pi_prior) * act_gain
                if rf > 1.0:
                    rf = 1.0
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
            prev_loud = 0
            out_k[f] = best_state - 1 if best_state > 0 else 0
            continue

        # Bidirectional frontier-following search window (bounded for compute safety)
        k_lo = best_state - win_back
        k_hi = best_state + win_fwd
        if best_state > 0:
            if act_lo > 0 and act_lo < k_lo:
                k_lo = act_lo
            if k_lo < best_state - max_win_back:
                k_lo = best_state - max_win_back
            f_hi = act_hi + max_skip + 1
            if f_hi > k_hi:
                k_hi = f_hi
            if k_hi > best_state + max_win_fwd:
                k_hi = best_state + max_win_fwd
        if k_lo < 1:
            k_lo = 1
        if k_hi > M:
            k_hi = M

        # STAY branch (+ soft-threshold leading-edge overdue-stay decay + end-of-score guard)
        is_loud_now = 1 if (max_rf >= stay_loud_thr) else 0
        loud_frame = (stay_decay > 0.0) and (is_loud_now == 1) and (prev_loud == 0)
        prev_loud = is_loud_now
        eff_stay_decay = stay_decay * (max_rf / 0.5) if max_rf < 0.5 else stay_decay

        for k in range(k_lo, k_hi + 1):
            val_stay = dp[k]
            if loud_frame and val_stay > NEG_INF * 0.5 and n_steps[k] >= 2:
                ev_k = k - 1
                if ev_k < M - 1:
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
                            val_stay -= eff_stay_decay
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

    st[0] = best_state
    st[1] = act_lo
    st[2] = act_hi
    st[3] = prev_loud
    env_st[0] = env_peak
    return out_k


def new_state(M, init_tempo=2.0):
    """Allocate fresh causal Viterbi state for a score with M onset events."""
    N = M + 1
    dp = np.full(N, -1e18)
    dp[0] = 0.0
    return [
        dp,
        np.full(N, -1.0),
        np.full(N, float(init_tempo)),
        np.zeros(N, np.int32),
        np.zeros(88, np.float32),
        np.zeros(88, np.float32),
        np.array([0.90], np.float64),  # [env_peak]
        np.zeros(4, np.int64),         # [best_state, act_lo, act_hi, prev_loud]
    ]


def track(act, on, pitches, offsets):
    """Return one score index per 50 Hz frame, with -1 before the first match."""
    act = np.ascontiguousarray(act, dtype=np.float32)
    on = np.ascontiguousarray(on, dtype=np.float64)
    pitches = np.ascontiguousarray(pitches, dtype=np.int32)
    offsets = np.ascontiguousarray(offsets, dtype=np.int32)
    ks = np.full(len(act), -1, np.int32)
    if len(act) == 0 or len(on) == 0:
        return ks
    state = new_state(len(on), init_tempo=PARAMS["init_tempo"])
    bounds = state[-1]
    for f in range(len(act)):
        # State zero is normalized separately. Keep it out of the active
        # range, including after a frame with no viable score states.
        bounds[1] = 1
        si_hmm_step(act[f:f + 1], f, *state, on, pitches, offsets, **PARAMS)
        if bounds[0] > 0:
            ks[f] = bounds[0] - 1
            ks[f + 1:] = si_hmm_step(act[f + 1:], f + 1, *state, on, pitches, offsets, **PARAMS)
            break
    return ks
