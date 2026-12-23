"""Event-driven SI-HMM MIDI score follower v3 (causal, Numba-accelerated).

Extends ``si_midi_v2.py`` (leaves ``si_midi.py`` untouched!) with four principled,
independently toggleable causal upgrades motivated by TUNE-only diagnosis of
``Richardson02M``, ``Giesbrecht02``, ``Ballades_4``, ``Impromptu D.899-1``,
``Barcarolle``, and ``CaoJ03M``:

  1. ``fast_cap_0``: separate cap on fast-tempo penalty when ``n_sk == 0`` (advancing
     to the literal next score event with an exact pitch match), so a stale slow tempo
     from a recitative / fermata never freezes the tracker at an Allegro entry.
  2. ``pause_reset_dt``: when inter-onset gap ``dt > pause_reset_dt`` (a pause / fermata /
     recitative break), reset ``n_steps`` to 1 so the stale pre-pause tempo is not trusted.
  3. ``c_extra_fresh`` (with ``fresh_win``): higher stay cost when discarding a *fresh*,
     non-recent pitch (not played within ``fresh_win`` s) rather than matching it by
     advancing/skipping. Symmetric complement to ``c_extra_rec`` (recent trill/tremolo).
  4. ``skip_rec_scale`` (with ``skip_rec_win``): discount ``skip_note`` (and optionally
     ``skip_base`` via ``skip_rec_base_scale``) for skipped notes whose pitch was played
     within ``skip_rec_win`` s (repeated ostinato/tremolo cycles dropped by the pianist).
  5. ``c_extra_rep_stay_only``: optional separation between ``c_extra_rep`` (already-used
     pitch) and ``recent_rep_win``; plus ``fast_cap_n0_skip`` and ``skip_ost_scale``
     (purely causal score-local repeat discount: pitch in ``S_{m-1}`` or ``S_{m-2}``).
  6. ``skip_score_rep_scale``: score-static ostinato discount for skipped events whose
     pitches already appeared in the preceding ``ost_lookback`` score events (e.g.
     ``[54,57],[61],[54,57],[61]``). Strictly causal and O(1) precomputed.
  7. ``skip_max_n_decay`` / ``n0_beat_reset``: optional cleanup; ``early_tempo_unfreeze``
     accelerates upward tempo recovery after a slow->fast jump.

Strictly causal: processing one note-on at a time yields bit-for-bit identical output
to batch calls.
"""
import math
import numba as nb
import numpy as np

from si_midi import (
    B_MAX,
    _popcount64,
    _popcount128,
    _reloc_search_midi,
    build_ev_skip_cs,
    score_bitmasks,
    score_bitmasks_from_events,
)

PARAMS_V3 = dict(
    # Core event-level costs
    match_gain=1.0,
    c_extra=0.65,
    c_extra_rep=0.65,
    c_miss_prev=0.50,
    skip_base=0.40,
    skip_note=0.50,
    skip_beat_pen=0.0,
    allow_sub_skip=0,
    # Recent-pitch trill / tremolo / unwritten-repeat model
    recent_rep_win=0.0,
    c_extra_rec=0.15,
    recent_skip_pen=0.0,
    rec_only_nonchord=0,
    rec_alt_mode=0,
    rec_rep_cnt_win=0.80,
    # Fresh (salient, non-recent) pitch extra cost
    fresh_win=0.0,          # 0 = disabled; e.g. 1.5 s
    c_extra_fresh=0.65,     # stay cost when p not seen in fresh_win (and not in S_k)
    fresh_in_k_rep=0,       # if 1, also apply c_extra_fresh when p in used_k (impossible if fresh)
    # Dynamic recent-pitch skip discount (dropped tremolo/ostinato cycles)
    skip_rec_win=0.0,       # 0 = disabled; e.g. 0.5 s
    skip_rec_note_scale=1.0,# multiplier on skip_note for pitches seen within skip_rec_win
    skip_rec_base_scale=1.0,# multiplier on skip_base if ALL pitches in skipped event seen recently
    # Score-static local ostinato repeat discount (purely causal from S_{m-1..m-L})
    ost_lookback=0,         # 0 = disabled; e.g. 2 or 3 score events back
    ost_note_scale=1.0,
    ost_base_scale=1.0,
    # Chord timing
    chord_soft_dt=0.15,
    chord_age_pen=1.5,
    chord_age_cap=1.5,
    # Tempo model
    lam_fast=1.8,
    lam_slow=0.4,
    fast_cap=2.5,
    fast_cap_0=-1.0,        # if >= 0, separate fast_cap when n_sk == 0 (single step advance)
    fast_cap_skip_add=0.8,
    fast_cap_beat_add=0.0,
    pause_cap=1.0,
    pause_reset_dt=0.0,     # if > 0 and dt > pause_reset_dt, reset n_steps to 1 (unfreeze after fermata)
    tau0=0.06,
    tempo_alpha=0.22,
    max_vstep=0.8,
    v_dir_adapt=0,
    v_adapt_alpha=0.55,
    v_adapt_thresh=0.35,
    init_tempo=2.0,
    v_min=0.25,
    v_max=25.0,
    min_ns_tempo=2,
    full_trust_ns=5,
    min_v_dt=0.04,
    min_v_db=0.02,
    max_v_dt=2.5,
    max_v_jump=4,
    stay_decay=0.0,
    stay_overdue=2.0,
    # Beam / window
    max_skip=16,
    win_back=60,
    win_fwd=80,
    max_win_back=160,
    max_win_fwd=320,
    max_neg_dp=-120.0,
    start_skip_scale=1.0,
    # Optional causal bonus for matching a chord-leading/unique pitch on jump
    adv_bonus=0.0,
    # Optional post-match exact-pitch boost on fresh pitch (added to match_gain when p fresh)
    fresh_match_bonus=0.0,
    # Causal SW relocaliser
    reloc_enabled=1,
    merge_dt=0.035,
    reloc_w=16,
    trig_w=10,
    trig_max_gain=4.0,
    check_stride=2,
    jump_cooldown=12,
    reloc_max_skip=5,
    reloc_ins_pen=1.2,
    reloc_t_lam=1.5,
    reloc_t_cap=2.5,
    reloc_dist_alpha=0.3,
    local_r=25,
    excl_r=15,
    min_score=14.0,
    min_matches=7,
    min_pitches=5,
    min_span_s=1.0,
    margin_local=8.0,
    margin_second=4.0,
    confirm_steps=2,
    confirm_min_dt=0.7,
    confirm_max_dt=6.0,
    overdue_cap_s=6.0,
    seed_r=8,
    # Optional high-water mark (0 = always argmax)
    use_hwm=0,
    # Optional: disable tempo penalty on n_sk == 0 when dt is very small and v_est is stale?
    # Covered cleanly by fast_cap_0 + pause_reset_dt + v_dir_adapt.
    # Optional: dynamic c_extra scaling when a pitch IS in S_{k-1}..S_{k-back_abs} (non-destructive)
    # Wait: test separately if needed!
    # Optional: cap miss_j penalty for already-recently-played pitches in previous event
    miss_rec_scale=1.0,
)


def build_ev_skip_cs_ost(s_lo, s_hi, s_sz, skip_base, skip_note, ost_lookback, ost_note_scale, ost_base_scale):
    """Build causal cumulative skip cost with optional local score-ostinato discount."""
    M = len(s_sz)
    cs = np.zeros(M + 1, dtype=np.float64)
    for m in range(M):
        if ost_lookback > 0 and m > 0:
            prev_lo = np.uint64(0)
            prev_hi = np.uint64(0)
            j0 = max(0, m - ost_lookback)
            for j in range(j0, m):
                prev_lo |= s_lo[j]
                prev_hi |= s_hi[j]
            rep_lo = s_lo[m] & prev_lo
            rep_hi = s_hi[m] & prev_hi
            n_rep = int(bin(int(rep_lo)).count("1") + bin(int(rep_hi)).count("1"))
            n_tot = int(s_sz[m])
            n_new = n_tot - n_rep
            b_cost = skip_base * ost_base_scale if (n_tot > 0 and n_new == 0) else skip_base
            n_cost = skip_note * (float(n_new) + ost_note_scale * float(n_rep))
            cs[m + 1] = cs[m] + b_cost + n_cost
        else:
            cs[m + 1] = cs[m] + skip_base + skip_note * float(s_sz[m])
    return cs


@nb.njit
def midi_hmm_step_v3(
    p_arr,
    t_arr,
    dp,
    used_lo,
    used_hi,
    t_ent,
    v_est,
    n_steps,
    v_dir,
    last_t1,
    last_t2,
    buf_lo,
    buf_hi,
    buf_t,
    buf_gain,
    st,
    on,
    s_lo,
    s_hi,
    s_sz,
    ev_skip_cs,
    match_gain=1.0,
    c_extra=0.65,
    c_extra_rep=0.65,
    c_miss_prev=0.50,
    skip_base=0.40,
    skip_note=0.50,
    skip_beat_pen=0.0,
    allow_sub_skip=0,
    recent_rep_win=0.0,
    c_extra_rec=0.15,
    recent_skip_pen=0.0,
    rec_only_nonchord=0,
    rec_alt_mode=0,
    rec_rep_cnt_win=0.80,
    fresh_win=0.0,
    c_extra_fresh=0.65,
    fresh_in_k_rep=0,
    skip_rec_win=0.0,
    skip_rec_note_scale=1.0,
    skip_rec_base_scale=1.0,
    ost_lookback=0,
    ost_note_scale=1.0,
    ost_base_scale=1.0,
    chord_soft_dt=0.15,
    chord_age_pen=1.5,
    chord_age_cap=1.5,
    lam_fast=1.8,
    lam_slow=0.4,
    fast_cap=2.5,
    fast_cap_0=-1.0,
    fast_cap_skip_add=0.8,
    fast_cap_beat_add=0.0,
    pause_cap=1.0,
    pause_reset_dt=0.0,
    tau0=0.06,
    tempo_alpha=0.22,
    max_vstep=0.8,
    v_dir_adapt=0,
    v_adapt_alpha=0.55,
    v_adapt_thresh=0.35,
    init_tempo=2.0,
    v_min=0.25,
    v_max=25.0,
    min_ns_tempo=2,
    full_trust_ns=5,
    min_v_dt=0.04,
    min_v_db=0.02,
    max_v_dt=2.5,
    max_v_jump=4,
    stay_decay=0.0,
    stay_overdue=2.0,
    max_skip=16,
    win_back=60,
    win_fwd=80,
    max_win_back=160,
    max_win_fwd=320,
    max_neg_dp=-120.0,
    start_skip_scale=1.0,
    adv_bonus=0.0,
    fresh_match_bonus=0.0,
    reloc_enabled=1,
    merge_dt=0.035,
    reloc_w=16,
    trig_w=10,
    trig_max_gain=4.0,
    check_stride=2,
    jump_cooldown=12,
    reloc_max_skip=5,
    reloc_ins_pen=1.2,
    reloc_t_lam=1.5,
    reloc_t_cap=2.5,
    reloc_dist_alpha=0.3,
    local_r=25,
    excl_r=15,
    min_score=14.0,
    min_matches=7,
    min_pitches=5,
    min_span_s=1.0,
    margin_local=8.0,
    margin_second=4.0,
    confirm_steps=2,
    confirm_min_dt=0.7,
    confirm_max_dt=6.0,
    overdue_cap_s=6.0,
    seed_r=8,
    use_hwm=0,
    miss_rec_scale=1.0,
):
    E = len(p_arr)
    M = len(on)
    N = M + 1
    NEG_INF = -1e18

    out_k = np.empty(E, dtype=np.int32)
    if E == 0 or M == 0:
        for i in range(E):
            out_k[i] = 0
        return out_k

    new_dp = np.empty(N, dtype=np.float64)
    new_ulo = np.empty(N, dtype=np.uint64)
    new_uhi = np.empty(N, dtype=np.uint64)
    new_t = np.empty(N, dtype=np.float64)
    new_v = np.empty(N, dtype=np.float64)
    new_ns = np.empty(N, dtype=np.int32)
    new_vd = np.empty(N, dtype=np.int8)

    rdp = np.empty(M, dtype=np.float64)
    rt = np.empty(M, dtype=np.float64)
    rt0 = np.empty(M, dtype=np.float64)
    rv = np.empty(M, dtype=np.float64)
    rnm = np.empty(M, dtype=np.int32)
    rlast = np.empty(M, dtype=np.int32)
    rplo = np.empty(M, dtype=np.uint64)
    rphi = np.empty(M, dtype=np.uint64)
    ndp = np.empty(M, dtype=np.float64)
    nt = np.empty(M, dtype=np.float64)
    nt0 = np.empty(M, dtype=np.float64)
    nv = np.empty(M, dtype=np.float64)
    nnm = np.empty(M, dtype=np.int32)
    nlast = np.empty(M, dtype=np.int32)
    nplo = np.empty(M, dtype=np.uint64)
    nphi = np.empty(M, dtype=np.uint64)

    best_state = st[0]
    act_lo = st[1]
    act_hi = st[2]
    buf_head = st[3]
    buf_count = st[4]
    ev_total = st[5]
    last_check_ev = st[6]
    last_jump_ev = st[7]
    cand_k = st[8]
    cand_ev = st[9]
    n_jumps = st[10]
    n_checks = st[11]
    out_state = st[12]

    bcap = buf_lo.shape[0]
    pending_gain = buf_gain[bcap]
    cand_t = buf_gain[bcap + 1]
    last_ev_t = buf_gain[bcap + 2]

    denom_trust = float(full_trust_ns - min_ns_tempo + 1)
    if denom_trust < 1.0:
        denom_trust = 1.0

    use_skip_rec = (skip_rec_win > 0.0) and (skip_rec_note_scale < 1.0 or skip_rec_base_scale < 1.0)
    use_miss_rec = (skip_rec_win > 0.0) and (miss_rec_scale < 1.0)

    for i in range(E):
        p = int(p_arr[i])
        t_now = float(t_arr[i])
        if p < 0 or p >= 128:
            out_k[i] = out_state - 1 if out_state > 0 else 0
            continue

        if p < 64:
            pm_lo = np.uint64(1) << np.uint64(p)
            pm_hi = np.uint64(0)
        else:
            pm_lo = np.uint64(0)
            pm_hi = np.uint64(1) << np.uint64(p - 64)

        is_recent = False
        if recent_rep_win > 0.0:
            if rec_alt_mode != 0:
                if (t_now - last_t1[p]) <= recent_rep_win and (t_now - last_t2[p]) <= rec_rep_cnt_win:
                    is_recent = True
            else:
                if (t_now - last_t1[p]) <= recent_rep_win:
                    is_recent = True

        is_fresh = False
        if fresh_win > 0.0:
            if (t_now - last_t1[p]) > fresh_win:
                is_fresh = True

        # Build recent-pitch bitmask for dynamic ostinato/tremolo skip & miss discounting
        rec_lo = np.uint64(0)
        rec_hi = np.uint64(0)
        if use_skip_rec or use_miss_rec:
            cutoff = t_now - skip_rec_win
            for q in range(64):
                if last_t1[q] >= cutoff:
                    rec_lo |= np.uint64(1) << np.uint64(q)
            for q in range(64):
                if last_t1[q + 64] >= cutoff:
                    rec_hi |= np.uint64(1) << np.uint64(q)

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

        # Dummy start state 0
        s0_pen = c_extra
        if is_fresh and c_extra_fresh > s0_pen:
            s0_pen = c_extra_fresh
        new_dp[0] = dp[0] - s0_pen if dp[0] > NEG_INF * 0.5 else NEG_INF
        new_ulo[0] = np.uint64(0)
        new_uhi[0] = np.uint64(0)
        new_t[0] = t_ent[0]
        new_v[0] = v_est[0]
        new_ns[0] = n_steps[0]
        new_vd[0] = np.int8(0)

        mg = match_gain + fresh_match_bonus if is_fresh else match_gain

        for k in range(k_lo, k_hi + 1):
            ev_k = k - 1
            sk_lo = s_lo[ev_k]
            sk_hi = s_hi[ev_k]
            in_k = ((sk_lo & pm_lo) | (sk_hi & pm_hi)) != np.uint64(0)

            best_val = NEG_INF
            best_ulo = np.uint64(0)
            best_uhi = np.uint64(0)
            best_t = t_ent[k]
            best_v = v_est[k]
            best_ns = n_steps[k]
            best_vd = v_dir[k]

            d_k = dp[k]
            if d_k > NEG_INF * 0.5:
                uk_lo = used_lo[k]
                uk_hi = used_hi[k]
                if in_k:
                    already = ((uk_lo & pm_lo) | (uk_hi & pm_hi)) != np.uint64(0)
                    if not already:
                        age_p = 0.0
                        if chord_age_pen > 0.0 and n_steps[k] >= 1:
                            dt_c = t_now - t_ent[k]
                            if dt_c > chord_soft_dt:
                                age_p = chord_age_pen * (dt_c - chord_soft_dt)
                                if age_p > chord_age_cap:
                                    age_p = chord_age_cap
                        best_val = d_k + mg - age_p
                        best_ulo = uk_lo | pm_lo
                        best_uhi = uk_hi | pm_hi
                    else:
                        pen_r = c_extra_rep
                        if is_recent and rec_only_nonchord == 0 and c_extra_rec < pen_r:
                            pen_r = c_extra_rec
                        elif is_fresh and fresh_in_k_rep != 0 and c_extra_fresh > pen_r:
                            pen_r = c_extra_fresh
                        best_val = d_k - pen_r
                        best_ulo = uk_lo
                        best_uhi = uk_hi
                else:
                    s_pen = c_extra
                    if is_recent and c_extra_rec < s_pen:
                        s_pen = c_extra_rec
                    elif is_fresh and c_extra_fresh > s_pen:
                        s_pen = c_extra_fresh
                    if stay_decay > 0.0 and n_steps[k] >= 2 and ev_k < M - 1:
                        dt_s = t_now - t_ent[k]
                        dt_exp_next = (on[ev_k + 1] - on[ev_k]) / v_est[k]
                        if dt_s > stay_overdue * (dt_exp_next + tau0):
                            s_pen += stay_decay
                    best_val = d_k - s_pen
                    best_ulo = uk_lo
                    best_uhi = uk_hi

            if in_k:
                j_lo = k - max_skip - 1
                if j_lo < 0:
                    j_lo = 0
                for j in range(j_lo, k):
                    base = dp[j]
                    if base <= NEG_INF * 0.5:
                        continue
                    if j == 0:
                        sk = start_skip_scale * ev_skip_cs[ev_k]
                        val = base + mg - sk + adv_bonus
                        if val > best_val:
                            best_val = val
                            best_ulo = pm_lo
                            best_uhi = pm_hi
                            best_t = t_now
                            best_v = init_tempo
                            best_ns = 1
                            best_vd = np.int8(0)
                    else:
                        ev_j = j - 1
                        dt = t_now - t_ent[j]
                        if dt < 0.0:
                            continue
                        n_sk = k - j - 1
                        un_lo = s_lo[ev_j] & ~used_lo[j]
                        un_hi = s_hi[ev_j] & ~used_hi[j]
                        if use_miss_rec:
                            n_m_rec = _popcount128(un_lo & rec_lo, un_hi & rec_hi)
                            n_m_all = _popcount128(un_lo, un_hi)
                            miss_cost = c_miss_prev * (float(n_m_all - n_m_rec) + miss_rec_scale * float(n_m_rec))
                        else:
                            miss_cost = c_miss_prev * float(_popcount128(un_lo, un_hi))

                        if n_sk > 0 and use_skip_rec:
                            sk_ev = 0.0
                            for m in range(ev_j + 1, ev_k):
                                ml = s_lo[m]
                                mh = s_hi[m]
                                n_r = _popcount128(ml & rec_lo, mh & rec_hi)
                                n_t = s_sz[m]
                                n_n = n_t - n_r
                                bc = skip_base * skip_rec_base_scale if (n_t > 0 and n_n == 0) else skip_base
                                nc = skip_note * (float(n_n) + skip_rec_note_scale * float(n_r))
                                sk_ev += bc + nc
                            sk = miss_cost + sk_ev
                        else:
                            sk = miss_cost + (ev_skip_cs[ev_k] - ev_skip_cs[ev_j + 1])

                        if n_sk > 0 and skip_beat_pen > 0.0:
                            db_sk = on[ev_k] - on[ev_j + 1]
                            if db_sk > 0.0:
                                sk += skip_beat_pen * db_sk
                        if n_sk > 0 and is_recent and recent_skip_pen > 0.0:
                            sk += recent_skip_pen

                        vj = v_est[j]
                        db = on[ev_k] - on[ev_j]
                        is_pause_break = (pause_reset_dt > 0.0) and (dt > pause_reset_dt)
                        t_pen = 0.0
                        if (not is_pause_break) and n_steps[j] >= min_ns_tempo and db > 0.0:
                            dt_exp = db / vj
                            lr = math.log((dt + tau0) / (dt_exp + tau0))
                            if n_steps[j] >= full_trust_ns:
                                trust = 1.0
                            else:
                                trust = float(n_steps[j] - min_ns_tempo + 1) / denom_trust
                            if lr < 0.0:
                                tp = trust * lam_fast * lr * lr
                                if n_sk == 0 and fast_cap_0 >= 0.0:
                                    fc = fast_cap_0
                                else:
                                    fc = fast_cap + fast_cap_skip_add * float(n_sk)
                                    if fast_cap_beat_add > 0.0 and n_sk > 0:
                                        fc += fast_cap_beat_add * db
                                if fc > 0.0 and tp > fc:
                                    tp = fc
                                t_pen = tp
                            else:
                                tp = trust * lam_slow * lr * lr
                                if tp > pause_cap:
                                    tp = pause_cap
                                t_pen = tp

                        val = base + mg - sk - t_pen + adv_bonus
                        if val > best_val:
                            best_val = val
                            best_ulo = pm_lo
                            best_uhi = pm_hi
                            best_t = t_now
                            if is_pause_break:
                                best_ns = 1
                                best_v = vj
                                best_vd = np.int8(0)
                            else:
                                best_ns = n_steps[j] + 1
                                if (k - j) <= max_v_jump and dt >= min_v_dt and db > min_v_db and dt <= max_v_dt:
                                    inst_v = db / dt
                                    if inst_v < v_min:
                                        inst_v = v_min
                                    elif inst_v > v_max:
                                        inst_v = v_max
                                    if n_steps[j] < 3:
                                        best_v = inst_v
                                        best_vd = np.int8(0)
                                    else:
                                        dlog = math.log(inst_v / vj)
                                        alpha = tempo_alpha
                                        ndir = np.int8(0)
                                        if v_dir_adapt != 0 and n_sk == 0:
                                            if dlog < -v_adapt_thresh:
                                                ndir = np.int8(-1)
                                                if v_dir[j] < 0:
                                                    alpha = v_adapt_alpha
                                            elif dlog > v_adapt_thresh:
                                                ndir = np.int8(1)
                                                if v_dir[j] > 0:
                                                    alpha = v_adapt_alpha
                                        max_vs = max_vstep if alpha == tempo_alpha else 1.5
                                        if dlog > max_vs:
                                            dlog = max_vs
                                        elif dlog < -max_vs:
                                            dlog = -max_vs
                                        bv = vj * math.exp(alpha * dlog)
                                        if bv < v_min:
                                            bv = v_min
                                        elif bv > v_max:
                                            bv = v_max
                                        best_v = bv
                                        best_vd = ndir
                                else:
                                    best_v = vj
                                    best_vd = v_dir[j]

            new_dp[k] = best_val
            new_ulo[k] = best_ulo
            new_uhi[k] = best_uhi
            new_t[k] = best_t
            new_v[k] = best_v
            new_ns[k] = best_ns
            new_vd[k] = best_vd

        if allow_sub_skip != 0:
            for k in range(k_lo + 1, k_hi + 1):
                prev_k = k - 1
                base = new_dp[prev_k]
                if base <= NEG_INF * 0.5 or prev_k == 0:
                    continue
                ev_pk = prev_k - 1
                miss_pk = _popcount128(s_lo[ev_pk] & ~new_ulo[prev_k], s_hi[ev_pk] & ~new_uhi[prev_k])
                v_sub = base - skip_base - c_miss_prev * float(miss_pk)
                if v_sub > new_dp[k]:
                    new_dp[k] = v_sub
                    new_ulo[k] = np.uint64(0)
                    new_uhi[k] = np.uint64(0)
                    new_t[k] = new_t[prev_k]
                    new_v[k] = new_v[prev_k]
                    new_ns[k] = new_ns[prev_k]
                    new_vd[k] = new_vd[prev_k]

        dp[0] = new_dp[0]
        t_ent[0] = new_t[0]
        v_est[0] = new_v[0]
        n_steps[0] = new_ns[0]
        v_dir[0] = new_vd[0]
        for k in range(k_lo, k_hi + 1):
            dp[k] = new_dp[k]
            used_lo[k] = new_ulo[k]
            used_hi[k] = new_uhi[k]
            t_ent[k] = new_t[k]
            v_est[k] = new_v[k]
            n_steps[k] = new_ns[k]
            v_dir[k] = new_vd[k]

        # Update causal pitch history AFTER evaluating note i
        last_t2[p] = last_t1[p]
        last_t1[p] = t_now

        if k_lo < act_lo or act_lo == 0:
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
            v0 = dp[0] - b_val
            dp[0] = NEG_INF if v0 < max_neg_dp else v0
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

        if b_val > -10.0 and b_val < 20.0:
            pending_gain += b_val

        if use_hwm != 0:
            if best_state > out_state:
                out_state = best_state
        else:
            out_state = best_state

        # ---- Causal chord ring buffer & Smith-Waterman relocalisation ----
        if reloc_enabled != 0:
            new_ev = False
            if buf_count > 0 and (t_now - last_ev_t) <= merge_dt:
                slot = (buf_head - 1) % bcap
                buf_lo[slot] |= pm_lo
                buf_hi[slot] |= pm_hi
                buf_gain[slot] += pending_gain
                pending_gain = 0.0
            else:
                slot = buf_head % bcap
                buf_lo[slot] = pm_lo
                buf_hi[slot] = pm_hi
                buf_t[slot] = t_now
                buf_gain[slot] = pending_gain
                pending_gain = 0.0
                buf_head = (buf_head + 1) % bcap
                if buf_count < bcap:
                    buf_count += 1
                ev_total += 1
                last_ev_t = t_now
                new_ev = True

            if new_ev and reloc_w > 0 and M > local_r and buf_count >= reloc_w:
                if (ev_total - last_check_ev) >= check_stride and (ev_total - last_jump_ev) >= jump_cooldown:
                    not_overdue = False
                    if best_state > 0 and n_steps[best_state] >= 3 and best_state - 1 < M - 1:
                        ev_b = best_state - 1
                        dt_s = t_now - t_ent[best_state]
                        dt_exp_next = (on[ev_b + 1] - on[ev_b]) / v_est[best_state]
                        if dt_exp_next > overdue_cap_s:
                            dt_exp_next = overdue_cap_s
                        if dt_s < dt_exp_next:
                            not_overdue = True

                    gain_trig = 0.0
                    tw = trig_w if trig_w <= buf_count else buf_count
                    for ii in range(tw):
                        sl = (buf_head - 1 - ii) % bcap
                        gain_trig += buf_gain[sl]

                    if (not not_overdue) and gain_trig <= trig_max_gain:
                        last_check_ev = ev_total
                        n_checks += 1
                        gain_w = 0.0
                        for ii in range(reloc_w):
                            sl = (buf_head - 1 - ii) % bcap
                            gain_w += buf_gain[sl]
                        if gain_w < 0.0:
                            gain_w = 0.0

                        k_cur = best_state - 1 if best_state > 0 else -1
                        bk, braw, badj, sloc, ssec, bnm, bnp, bspan = _reloc_search_midi(
                            buf_lo, buf_hi, buf_t, buf_head, reloc_w, k_cur,
                            on, s_lo, s_hi, s_sz, ev_skip_cs,
                            match_gain, c_extra, c_miss_prev, tau0, init_tempo, v_min, v_max,
                            reloc_max_skip, reloc_ins_pen, reloc_t_lam, reloc_t_cap,
                            reloc_dist_alpha, local_r, excl_r,
                            rdp, rt, rt0, rv, rnm, rlast, rplo, rphi,
                            ndp, nt, nt0, nv, nnm, nlast, nplo, nphi,
                        )
                        ref_local = sloc if sloc > gain_w else gain_w
                        far_enough = (k_cur < 0) or (abs(bk - k_cur) > local_r)
                        good_cand = (
                            bk >= 0 and far_enough
                            and bnm >= min_matches and bnp >= min_pitches and bspan >= min_span_s
                            and braw >= min_score
                            and (braw - ref_local) >= margin_local
                            and (braw - ssec) >= margin_second
                        )
                        if good_cand:
                            do_jump = False
                            if confirm_steps <= 1:
                                do_jump = True
                            else:
                                if cand_k >= 0:
                                    dev = ev_total - cand_ev
                                    dt_c = t_now - cand_t
                                    dk_c = bk - cand_k
                                    if dt_c > confirm_max_dt or dev > check_stride * 6:
                                        cand_k = bk
                                        cand_ev = ev_total
                                        cand_t = t_now
                                    elif dt_c >= confirm_min_dt:
                                        if 0 < dk_c <= 4 * dev + 8:
                                            do_jump = True
                                        else:
                                            cand_k = bk
                                            cand_ev = ev_total
                                            cand_t = t_now
                                else:
                                    cand_k = bk
                                    cand_ev = ev_total
                                    cand_t = t_now
                            if do_jump:
                                dp[0] = NEG_INF
                                if act_lo > 0 and act_hi >= act_lo:
                                    for k in range(act_lo, act_hi + 1):
                                        dp[k] = NEG_INF
                                s_lo_j = max(0, bk - seed_r)
                                s_hi_j = min(M - 1, bk + seed_r)
                                n_lo = N
                                n_hi = 0
                                for m in range(s_lo_j, s_hi_j + 1):
                                    if m == bk or (rdp[m] > braw - 12.0 and rnm[m] >= 2):
                                        s = m + 1
                                        dp[s] = rdp[m] - braw
                                        used_lo[s] = np.uint64(0)
                                        used_hi[s] = np.uint64(0)
                                        t_ent[s] = rt[m]
                                        v_est[s] = rv[m]
                                        n_steps[s] = 5 if rnm[m] >= 5 else rnm[m]
                                        v_dir[s] = np.int8(0)
                                        if s < n_lo:
                                            n_lo = s
                                        if s > n_hi:
                                            n_hi = s
                                s_star = bk + 1
                                dp[s_star] = 0.0
                                used_lo[s_star] = s_lo[bk] & buf_lo[(buf_head - 1) % bcap]
                                used_hi[s_star] = s_hi[bk] & buf_hi[(buf_head - 1) % bcap]
                                t_ent[s_star] = rt[bk]
                                v_est[s_star] = rv[bk]
                                n_steps[s_star] = 5 if bnm >= 5 else bnm
                                v_dir[s_star] = np.int8(0)
                                best_state = s_star
                                out_state = s_star
                                act_lo = n_lo
                                act_hi = n_hi
                                cand_k = -1
                                cand_ev = 0
                                cand_t = -1.0
                                last_jump_ev = ev_total
                                n_jumps += 1
                        else:
                            if cand_k >= 0 and (t_now - cand_t) > confirm_max_dt:
                                cand_k = -1
                    elif gain_trig > trig_max_gain:
                        cand_k = -1

        out_k[i] = out_state - 1 if out_state > 0 else 0

    buf_gain[bcap] = pending_gain
    buf_gain[bcap + 1] = cand_t
    buf_gain[bcap + 2] = last_ev_t
    st[0] = best_state
    st[1] = act_lo
    st[2] = act_hi
    st[3] = buf_head
    st[4] = buf_count
    st[5] = ev_total
    st[6] = last_check_ev
    st[7] = last_jump_ev
    st[8] = cand_k
    st[9] = cand_ev
    st[10] = n_jumps
    st[11] = n_checks
    st[12] = out_state
    return out_k


def new_state_v3(M, init_tempo=2.0, bcap=B_MAX):
    N = M + 1
    dp = np.full(N, -1e18, dtype=np.float64)
    dp[0] = 0.0
    st = np.zeros(13, dtype=np.int64)
    st[7] = -1000
    st[8] = -1
    buf_gain = np.zeros(bcap + 3, dtype=np.float64)
    buf_gain[bcap + 1] = -1.0
    buf_gain[bcap + 2] = -1000.0
    return [
        dp,
        np.zeros(N, dtype=np.uint64),
        np.zeros(N, dtype=np.uint64),
        np.full(N, -1.0, dtype=np.float64),
        np.full(N, float(init_tempo), dtype=np.float64),
        np.zeros(N, dtype=np.int32),
        np.zeros(N, dtype=np.int8),
        np.full(128, -1e9, dtype=np.float64),
        np.full(128, -1e9, dtype=np.float64),
        np.zeros(bcap, dtype=np.uint64),
        np.zeros(bcap, dtype=np.uint64),
        np.zeros(bcap, dtype=np.float64),
        buf_gain,
        st,
    ]


def track_events_v3(p_arr, t_arr, on, s_lo, s_hi, s_sz, params=None):
    cfg = dict(PARAMS_V3)
    if params:
        cfg.update(params)
    p_arr = np.ascontiguousarray(p_arr, dtype=np.int32)
    t_arr = np.ascontiguousarray(t_arr, dtype=np.float64)
    on = np.ascontiguousarray(on, dtype=np.float64)
    s_lo = np.ascontiguousarray(s_lo, dtype=np.uint64)
    s_hi = np.ascontiguousarray(s_hi, dtype=np.uint64)
    s_sz = np.ascontiguousarray(s_sz, dtype=np.int32)
    ev_skip_cs = build_ev_skip_cs_ost(
        s_lo, s_hi, s_sz, cfg["skip_base"], cfg["skip_note"],
        cfg["ost_lookback"], cfg["ost_note_scale"], cfg["ost_base_scale"],
    )
    state = new_state_v3(len(on), init_tempo=cfg["init_tempo"], bcap=max(B_MAX, cfg["reloc_w"] + 2))
    ks = midi_hmm_step_v3(p_arr, t_arr, *state, on, s_lo, s_hi, s_sz, ev_skip_cs, **cfg)
    return ks, state[-1]
