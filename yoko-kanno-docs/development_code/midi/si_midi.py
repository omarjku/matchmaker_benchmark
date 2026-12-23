"""Causal event-driven SI-HMM MIDI score follower with bitmask chord tracking & SW relocaliser.

Adapted directly from ``yoko-kanno-audio-v6/si_online.py`` for exact MIDI note-on streams:
- Exact float64 event timestamps (no 50 Hz frame quantization, no CNN detection delay).
- Full MIDI 0..127 pitch bitmasks (two uint64 words) for O(1) chord pitch membership
  and per-state ``used`` pitch tracking (handles arbitrarily wide rolled chords).
- Exact-event Viterbi transitions:
    * Extend current chord ``r -> r`` (unused pitch in S_r, optional soft chord-age penalty).
    * Insertion / extra / ornament / trill ``r -> r`` (penalty ``c_extra``; keeps t_ent/used/v_est).
    * Advance ``j -> r`` (missing-note cost for unused pitches in ``j``, per-event + per-note skip
      cost for ``j+1..r-1``, asymmetric log-ratio tempo penalty from ``si_online.py``).
    * Optional vertical skip ``j -> r`` without matching current pitch (wrong-note substitution).
- Frontier-following active beam (``max_win_back``, ``max_win_fwd``, ``max_neg_dp``) from v6.
- Event-driven causal Smith-Waterman relocaliser (from v6 ``_reloc_search``) operating on
  a ring buffer of merged MIDI onset chords when recent Viterbi net gain degrades.

Strictly causal: processing one note-on at a time yields bit-for-bit identical output
to batch calls.
"""
import numba as nb
import numpy as np

B_MAX = 24

PARAMS = dict(
    # Emission / event-level costs
    match_gain=1.0,
    c_extra=0.65,           # extra / wrong / repeated pitch staying on current event
    c_extra_rep=0.65,       # optional separate cost when pitch already in used_r (trill/repeat)
    c_miss_prev=0.50,       # missing unused pitch in state j when advancing j -> r
    skip_base=0.40,         # per-skipped-event cost (for j+1..r-1)
    skip_note=0.50,         # per-note cost in skipped events (for j+1..r-1)
    allow_sub_skip=1,       # allow vertical skip j -> r (paying skip + c_extra) for wrong-note substitution
    # Chord timing
    chord_soft_dt=0.15,     # s after t_ent[r] before chord extension incurs age penalty
    chord_age_pen=1.5,      # penalty per second (capped) beyond chord_soft_dt
    chord_age_cap=1.5,
    # Tempo model (from si_online.py)
    lam_fast=1.8,
    lam_slow=0.4,
    fast_cap=2.5,
    fast_cap_skip_add=0.8,
    pause_cap=1.0,
    tau0=0.06,
    tempo_alpha=0.22,
    max_vstep=0.8,
    init_tempo=2.0,
    v_min=0.25,
    v_max=25.0,             # wide enough for compound meter (e.g. 6/8 presto in denom beats/s)
    min_ns_tempo=2,         # require >= min_ns_tempo matched events before tempo penalty applies
    full_trust_ns=5,
    min_v_dt=0.04,
    min_v_db=0.02,
    max_v_dt=2.5,
    max_v_jump=4,
    # Stay / overdue decay
    stay_decay=0.0,         # extra stay penalty when overdue on non-chord onset
    stay_overdue=2.0,
    # Beam / window (from si_online.py vtrack2)
    max_skip=16,
    win_back=60,
    win_fwd=80,
    max_win_back=160,
    max_win_fwd=320,
    max_neg_dp=-120.0,
    # Start-of-piece prior
    start_skip_scale=1.0,   # multiplier on skip cost from dummy start state 0 -> k
    # Monotonic-vs-argmax reporting
    use_argmax=1,           # 1: always emit argmax dp (can self-correct backward); 0: high-water mark
    # Causal chord-level Smith-Waterman relocaliser (from si_online.py)
    reloc_enabled=1,
    merge_dt=0.035,         # s to merge consecutive MIDI note-ons into one reloc chord slot
    reloc_w=16,
    trig_w=10,
    trig_max_gain=4.0,      # net Viterbi gain over last trig_w chords (on-track ~10-30+)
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
    # Anti-false-advance: optional small bonus when entering event with match vs staying
    # (kept 0 by default; tuned only if dev demands)
    adv_bonus=0.0,
)


def score_bitmasks(part):
    """Extract sorted unique score onset beats and 128-bit pitch bitmasks per event."""
    na = part.note_array()
    on, inv = np.unique(na["onset_beat"].astype(np.float64), return_inverse=True)
    M = len(on)
    s_lo = np.zeros(M, dtype=np.uint64)
    s_hi = np.zeros(M, dtype=np.uint64)
    s_sz = np.zeros(M, dtype=np.int32)
    pitches = na["pitch"].astype(np.int64)
    for i in range(len(pitches)):
        p = int(pitches[i])
        if 0 <= p < 64:
            s_lo[inv[i]] |= np.uint64(1) << np.uint64(p)
        elif 64 <= p < 128:
            s_hi[inv[i]] |= np.uint64(1) << np.uint64(p - 64)
    for m in range(M):
        s_sz[m] = int(bin(int(s_lo[m])).count("1") + bin(int(s_hi[m])).count("1"))
    return on, s_lo, s_hi, s_sz


def score_bitmasks_from_events(on, pitches, offsets):
    """Build 128-bit pitch bitmasks from (on, pitches-21, offsets) cached score arrays."""
    on = np.ascontiguousarray(on, dtype=np.float64)
    M = len(on)
    s_lo = np.zeros(M, dtype=np.uint64)
    s_hi = np.zeros(M, dtype=np.uint64)
    s_sz = np.zeros(M, dtype=np.int32)
    for m in range(M):
        for idx in range(offsets[m], offsets[m + 1]):
            p = int(pitches[idx]) + 21
            if 0 <= p < 64:
                s_lo[m] |= np.uint64(1) << np.uint64(p)
            elif 64 <= p < 128:
                s_hi[m] |= np.uint64(1) << np.uint64(p - 64)
        s_sz[m] = int(bin(int(s_lo[m])).count("1") + bin(int(s_hi[m])).count("1"))
    return on, s_lo, s_hi, s_sz


@nb.njit(inline="always")
def _popcount64(x):
    x = x - ((x >> np.uint64(1)) & np.uint64(0x5555555555555555))
    x = (x & np.uint64(0x3333333333333333)) + ((x >> np.uint64(2)) & np.uint64(0x3333333333333333))
    x = (x + (x >> np.uint64(4))) & np.uint64(0x0F0F0F0F0F0F0F0F)
    return int((x * np.uint64(0x0101010101010101)) >> np.uint64(56))


@nb.njit(inline="always")
def _popcount128(lo, hi):
    return _popcount64(lo) + _popcount64(hi)


@nb.njit
def _reloc_search_midi(
    buf_lo,
    buf_hi,
    buf_t,
    buf_head,
    w_len,
    k_cur,
    on,
    s_lo,
    s_hi,
    s_sz,
    ev_skip_cs,
    match_gain,
    c_extra,
    c_miss_prev,
    tau0,
    init_tempo,
    v_min,
    v_max,
    reloc_max_skip,
    reloc_ins_pen,
    reloc_t_lam,
    reloc_t_cap,
    reloc_dist_alpha,
    local_r,
    excl_r,
    rdp,
    rt,
    rt0,
    rv,
    rnm,
    rlast,
    rplo,
    rphi,
    ndp,
    nt,
    nt0,
    nv,
    nnm,
    nlast,
    nplo,
    nphi,
):
    """Causal Smith-Waterman mini-Viterbi over the last ``w_len`` merged MIDI chord slots."""
    M = len(on)
    NEG_INF = -1e18
    for m in range(M):
        rdp[m] = NEG_INF
        rt[m] = -1.0
        rt0[m] = -1.0
        rv[m] = init_tempo
        rnm[m] = 0
        rlast[m] = -1
        rplo[m] = np.uint64(0)
        rphi[m] = np.uint64(0)

    bcap = buf_lo.shape[0]
    start_slot = (buf_head - w_len) % bcap

    for i in range(w_len):
        slot = (start_slot + i) % bcap
        t_i = buf_t[slot]
        olo = buf_lo[slot]
        ohi = buf_hi[slot]
        n_obs = _popcount128(olo, ohi)
        if n_obs == 0:
            continue

        for m in range(M):
            best_val = NEG_INF
            best_t = -1.0
            best_t0 = -1.0
            best_v = init_tempo
            best_nm = 0
            best_last = -1
            best_plo = np.uint64(0)
            best_phi = np.uint64(0)

            # Insertion: skip observed chord i
            if rdp[m] > NEG_INF * 0.5:
                v_ins = rdp[m] - reloc_ins_pen
                if v_ins > 0.0:
                    best_val = v_ins
                    best_t = rt[m]
                    best_t0 = rt0[m]
                    best_v = rv[m]
                    best_nm = rnm[m]
                    best_last = rlast[m]
                    best_plo = rplo[m]
                    best_phi = rphi[m]

            mlo = s_lo[m] & olo
            mhi = s_hi[m] & ohi
            n_hit = _popcount128(mlo, mhi)
            if n_hit > 0:
                n_extra = n_obs - n_hit
                n_miss = s_sz[m] - n_hit
                # Cap chord score slightly so huge chords don't swamp melody, yet reward polyphony
                sc_ev = match_gain * float(n_hit) - c_extra * float(n_extra) - 0.5 * c_miss_prev * float(n_miss)
                if sc_ev > 0.0:
                    if sc_ev > best_val:
                        best_val = sc_ev
                        best_t = t_i
                        best_t0 = t_i
                        best_v = init_tempo
                        best_nm = 1
                        best_last = i
                        best_plo = mlo
                        best_phi = mhi

                    j_lo = m - reloc_max_skip - 1
                    if j_lo < 0:
                        j_lo = 0
                    for j in range(j_lo, m):
                        base = rdp[j]
                        if base <= NEG_INF * 0.5:
                            continue
                        dt = t_i - rt[j]
                        if dt < 0.015:
                            continue
                        db = on[m] - on[j]
                        if db <= 1e-6:
                            continue
                        inst_v = db / dt
                        if inst_v < v_min or inst_v > v_max:
                            continue
                        sk = ev_skip_cs[m] - ev_skip_cs[j + 1]
                        t_pen = 0.0
                        vj = rv[j]
                        if rnm[j] >= 2:
                            dt_exp = db / vj
                            lr = np.log((dt + tau0) / (dt_exp + tau0))
                            tp = reloc_t_lam * lr * lr
                            if tp > reloc_t_cap:
                                tp = reloc_t_cap
                            t_pen = tp
                        val = base + sc_ev - sk - t_pen
                        if val > best_val:
                            best_val = val
                            best_t = t_i
                            best_t0 = rt0[j]
                            best_nm = rnm[j] + 1
                            best_last = i
                            best_plo = rplo[j] | mlo
                            best_phi = rphi[j] | mhi
                            cv = inst_v
                            if cv < v_min:
                                cv = v_min
                            elif cv > v_max:
                                cv = v_max
                            if rnm[j] < 2:
                                best_v = cv
                            else:
                                dlog = np.log(cv / vj)
                                if dlog > 0.8:
                                    dlog = 0.8
                                elif dlog < -0.8:
                                    dlog = -0.8
                                bv = vj * np.exp(0.35 * dlog)
                                if bv < v_min:
                                    bv = v_min
                                elif bv > v_max:
                                    bv = v_max
                                best_v = bv

            ndp[m] = best_val
            nt[m] = best_t
            nt0[m] = best_t0
            nv[m] = best_v
            nnm[m] = best_nm
            nlast[m] = best_last
            nplo[m] = best_plo
            nphi[m] = best_phi

        for m in range(M):
            rdp[m] = ndp[m]
            rt[m] = nt[m]
            rt0[m] = nt0[m]
            rv[m] = nv[m]
            rnm[m] = nnm[m]
            rlast[m] = nlast[m]
            rplo[m] = nplo[m]
            rphi[m] = nphi[m]

    best_k = -1
    best_adj = NEG_INF
    best_raw = NEG_INF
    best_nm = 0
    best_np = 0
    best_span = 0.0
    s_local = 0.0

    for m in range(M):
        sc = rdp[m]
        if sc <= NEG_INF * 0.5:
            continue
        if k_cur >= 0 and abs(m - k_cur) <= local_r:
            if sc > s_local:
                s_local = sc
        if rlast[m] >= w_len - 2:
            d_pen = 0.0
            if reloc_dist_alpha > 0.0 and k_cur >= 0:
                d_pen = reloc_dist_alpha * np.log(1.0 + abs(m - k_cur) / 50.0)
            adj = sc - d_pen
            if adj > best_adj:
                best_adj = adj
                best_raw = sc
                best_k = m
                best_nm = rnm[m]
                best_np = _popcount128(rplo[m], rphi[m])
                best_span = rt[m] - rt0[m]

    s_second = 0.0
    if best_k >= 0:
        for m in range(M):
            if abs(m - best_k) > excl_r:
                sc = rdp[m]
                if sc > s_second:
                    s_second = sc

    return best_k, best_raw, best_adj, s_local, s_second, best_nm, best_np, best_span


@nb.njit
def midi_hmm_step(
    p_arr,
    t_arr,
    dp,
    used_lo,
    used_hi,
    t_ent,
    v_est,
    n_steps,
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
    allow_sub_skip=1,
    chord_soft_dt=0.15,
    chord_age_pen=1.5,
    chord_age_cap=1.5,
    lam_fast=1.8,
    lam_slow=0.4,
    fast_cap=2.5,
    fast_cap_skip_add=0.8,
    pause_cap=1.0,
    tau0=0.06,
    tempo_alpha=0.22,
    max_vstep=0.8,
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
    use_argmax=1,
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
    adv_bonus=0.0,
):
    """Process one or more causal MIDI note-ons ``(p_arr[i], t_arr[i])`` and return event index ``k``."""
    E = len(p_arr)
    M = len(on)
    N = M + 1
    NEG_INF = -1e18

    out_k = np.empty(E, dtype=np.int32)
    if E == 0 or M == 0:
        for i in range(E):
            out_k[i] = 0
        return out_k

    # Scratch arrays for column update
    new_dp = np.empty(N, dtype=np.float64)
    new_ulo = np.empty(N, dtype=np.uint64)
    new_uhi = np.empty(N, dtype=np.uint64)
    new_t = np.empty(N, dtype=np.float64)
    new_v = np.empty(N, dtype=np.float64)
    new_ns = np.empty(N, dtype=np.int32)

    # Scratch arrays for relocaliser (allocated only if reloc_enabled)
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
    best_hw = buf_gain[bcap + 3]

    denom_trust = float(full_trust_ns - min_ns_tempo + 1)
    if denom_trust < 1.0:
        denom_trust = 1.0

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

        # Active search range around best_state, extended to live frontier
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

        # Dummy state 0 (not started yet): allow skipping first note as extra
        new_dp[0] = dp[0] - c_extra if dp[0] > NEG_INF * 0.5 else NEG_INF
        new_ulo[0] = np.uint64(0)
        new_uhi[0] = np.uint64(0)
        new_t[0] = t_ent[0]
        new_v[0] = v_est[0]
        new_ns[0] = n_steps[0]

        for k in range(k_lo, k_hi + 1):
            ev_k = k - 1
            sk_lo = s_lo[ev_k]
            sk_hi = s_hi[ev_k]
            in_k = ((sk_lo & pm_lo) | (sk_hi & pm_hi)) != np.uint64(0)

            # ---- Option 1: STAY / EXTEND on state k ----
            best_val = NEG_INF
            best_ulo = np.uint64(0)
            best_uhi = np.uint64(0)
            best_t = t_ent[k]
            best_v = v_est[k]
            best_ns = n_steps[k]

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
                        best_val = d_k + match_gain - age_p
                        best_ulo = uk_lo | pm_lo
                        best_uhi = uk_hi | pm_hi
                    else:
                        best_val = d_k - c_extra_rep
                        best_ulo = uk_lo
                        best_uhi = uk_hi
                else:
                    s_pen = c_extra
                    if stay_decay > 0.0 and n_steps[k] >= 2 and ev_k < M - 1:
                        dt_s = t_now - t_ent[k]
                        dt_exp_next = (on[ev_k + 1] - on[ev_k]) / v_est[k]
                        if dt_s > stay_overdue * (dt_exp_next + tau0):
                            s_pen += stay_decay
                    best_val = d_k - s_pen
                    best_ulo = uk_lo
                    best_uhi = uk_hi

            # ---- Option 2: ADVANCE j -> k (matching p in S_{k-1}) ----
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
                        val = base + match_gain - sk + adv_bonus
                        if val > best_val:
                            best_val = val
                            best_ulo = pm_lo
                            best_uhi = pm_hi
                            best_t = t_now
                            best_v = init_tempo
                            best_ns = 1
                    else:
                        ev_j = j - 1
                        dt = t_now - t_ent[j]
                        if dt < 0.0:
                            continue
                        n_sk = k - j - 1
                        miss_j = _popcount128(s_lo[ev_j] & ~used_lo[j], s_hi[ev_j] & ~used_hi[j])
                        sk = c_miss_prev * float(miss_j) + (ev_skip_cs[ev_k] - ev_skip_cs[ev_j + 1])

                        db = on[ev_k] - on[ev_j]
                        vj = v_est[j]
                        t_pen = 0.0
                        if n_steps[j] >= min_ns_tempo and db > 0.0:
                            dt_exp = db / vj
                            lr = np.log((dt + tau0) / (dt_exp + tau0))
                            if n_steps[j] >= full_trust_ns:
                                trust = 1.0
                            else:
                                trust = float(n_steps[j] - min_ns_tempo + 1) / denom_trust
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

                        val = base + match_gain - sk - t_pen + adv_bonus
                        if val > best_val:
                            best_val = val
                            best_ulo = pm_lo
                            best_uhi = pm_hi
                            best_t = t_now
                            best_ns = n_steps[j] + 1
                            if (k - j) <= max_v_jump and dt >= min_v_dt and db > min_v_db and dt <= max_v_dt:
                                inst_v = db / dt
                                if inst_v < v_min:
                                    inst_v = v_min
                                elif inst_v > v_max:
                                    inst_v = v_max
                                if n_steps[j] < 3:
                                    best_v = inst_v
                                else:
                                    dlog = np.log(inst_v / vj)
                                    if dlog > max_vstep:
                                        dlog = max_vstep
                                    elif dlog < -max_vstep:
                                        dlog = -max_vstep
                                    bv = vj * np.exp(tempo_alpha * dlog)
                                    if bv < v_min:
                                        bv = v_min
                                    elif bv > v_max:
                                        bv = v_max
                                    best_v = bv
                            else:
                                best_v = vj

            new_dp[k] = best_val
            new_ulo[k] = best_ulo
            new_uhi[k] = best_uhi
            new_t[k] = best_t
            new_v[k] = best_v
            new_ns[k] = best_ns

        # ---- Option 3: Vertical skip (k-1 -> k) without matching p (substitution error) ----
        if allow_sub_skip != 0:
            for k in range(k_lo + 1, k_hi + 1):
                prev_k = k - 1
                base = new_dp[prev_k]
                if base <= NEG_INF * 0.5 or prev_k == 0:
                    continue
                # If p didn't match prev_k, skipping prev_k with unused notes already pays c_miss_prev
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

        # Commit updated columns
        dp[0] = new_dp[0]
        t_ent[0] = new_t[0]
        v_est[0] = new_v[0]
        n_steps[0] = new_ns[0]
        for k in range(k_lo, k_hi + 1):
            dp[k] = new_dp[k]
            used_lo[k] = new_ulo[k]
            used_hi[k] = new_uhi[k]
            t_ent[k] = new_t[k]
            v_est[k] = new_v[k]
            n_steps[k] = new_ns[k]

        if k_lo < act_lo or act_lo == 0:
            act_lo = k_lo
        if k_hi > act_hi:
            act_hi = k_hi

        # Find best state in active range (prefer higher k only on exact tie? No: keep earliest or best)
        b_s = 0
        b_val = dp[0]
        for k in range(act_lo, act_hi + 1):
            if dp[k] > b_val:
                b_val = dp[k]
                b_s = k

        # Normalize relative to b_val and prune beam
        new_lo = N
        new_hi = 0
        if dp[0] > NEG_INF * 0.5:
            v0 = dp[0] - b_val
            if v0 < max_neg_dp:
                dp[0] = NEG_INF
            else:
                dp[0] = v0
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

        # Track output state (argmax vs high-water mark)
        if use_argmax != 0:
            out_state = best_state
        else:
            # High-water mark on cumulative score (reset on reloc jump)
            if b_val >= best_hw:
                best_hw = b_val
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
                            buf_lo,
                            buf_hi,
                            buf_t,
                            buf_head,
                            reloc_w,
                            k_cur,
                            on,
                            s_lo,
                            s_hi,
                            s_sz,
                            ev_skip_cs,
                            match_gain,
                            c_extra,
                            c_miss_prev,
                            tau0,
                            init_tempo,
                            v_min,
                            v_max,
                            reloc_max_skip,
                            reloc_ins_pen,
                            reloc_t_lam,
                            reloc_t_cap,
                            reloc_dist_alpha,
                            local_r,
                            excl_r,
                            rdp,
                            rt,
                            rt0,
                            rv,
                            rnm,
                            rlast,
                            rplo,
                            rphi,
                            ndp,
                            nt,
                            nt0,
                            nv,
                            nnm,
                            nlast,
                            nplo,
                            nphi,
                        )
                        ref_local = sloc if sloc > gain_w else gain_w
                        far_enough = (k_cur < 0) or (abs(bk - k_cur) > local_r)
                        good_cand = (
                            bk >= 0
                            and far_enough
                            and bnm >= min_matches
                            and bnp >= min_pitches
                            and bspan >= min_span_s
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
                                s_lo_j = bk - seed_r
                                s_hi_j = bk + seed_r
                                if s_lo_j < 0:
                                    s_lo_j = 0
                                if s_hi_j >= M:
                                    s_hi_j = M - 1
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
                                        ns_v = rnm[m]
                                        if ns_v > 5:
                                            ns_v = 5
                                        n_steps[s] = ns_v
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
                                best_state = s_star
                                out_state = s_star
                                best_hw = -1e18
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
    buf_gain[bcap + 3] = best_hw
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


def build_ev_skip_cs(s_sz, skip_base, skip_note):
    M = len(s_sz)
    cs = np.zeros(M + 1, dtype=np.float64)
    for m in range(M):
        cs[m + 1] = cs[m] + skip_base + skip_note * float(s_sz[m])
    return cs


def new_state(M, init_tempo=2.0, bcap=B_MAX):
    N = M + 1
    dp = np.full(N, -1e18, dtype=np.float64)
    dp[0] = 0.0
    st = np.zeros(13, dtype=np.int64)
    st[7] = -1000   # last_jump_ev
    st[8] = -1      # cand_k
    buf_gain = np.zeros(bcap + 4, dtype=np.float64)
    buf_gain[bcap + 1] = -1.0     # cand_t
    buf_gain[bcap + 2] = -1000.0  # last_ev_t
    buf_gain[bcap + 3] = -1e18    # best_hw
    return [
        dp,
        np.zeros(N, dtype=np.uint64),
        np.zeros(N, dtype=np.uint64),
        np.full(N, -1.0, dtype=np.float64),
        np.full(N, float(init_tempo), dtype=np.float64),
        np.zeros(N, dtype=np.int32),
        np.zeros(bcap, dtype=np.uint64),
        np.zeros(bcap, dtype=np.uint64),
        np.zeros(bcap, dtype=np.float64),
        buf_gain,
        st,
    ]


def track_events(p_arr, t_arr, on, s_lo, s_hi, s_sz, params=None):
    """Run causal tracking on an array of MIDI note-ons ``(p_arr[i], t_arr[i])``."""
    cfg = dict(PARAMS)
    if params:
        cfg.update(params)
    p_arr = np.ascontiguousarray(p_arr, dtype=np.int32)
    t_arr = np.ascontiguousarray(t_arr, dtype=np.float64)
    on = np.ascontiguousarray(on, dtype=np.float64)
    s_lo = np.ascontiguousarray(s_lo, dtype=np.uint64)
    s_hi = np.ascontiguousarray(s_hi, dtype=np.uint64)
    s_sz = np.ascontiguousarray(s_sz, dtype=np.int32)
    ev_skip_cs = build_ev_skip_cs(s_sz, cfg["skip_base"], cfg["skip_note"])
    state = new_state(len(on), init_tempo=cfg["init_tempo"], bcap=max(B_MAX, cfg["reloc_w"] + 2))
    ks = midi_hmm_step(p_arr, t_arr, *state, on, s_lo, s_hi, s_sz, ev_skip_cs, **cfg)
    return ks, state[-1]
