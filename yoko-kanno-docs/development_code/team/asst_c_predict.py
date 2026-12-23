"""Causal next-onset reporter for the live score follower (Assistant C).

Drop-in replacement for ``asst_b2_tracker.report(ks, on, ...)`` that operates
strictly causally on the tracker's 50 Hz score-index stream ``ks`` and the
static score onset array ``on``.

Four coupled, ablated improvements over the 3 s diluted boxcar + midpoint rule:
1. Online self-gating metrical relative-slowness model:
   Tracks per-beat-phase relative slowness r = (dt / db) * v_3s across candidate
   metrical periods P in (0.5, 1, 2, 3, 4, 6) beats (12 bins/beat). Relative
   slowness is harmonic-consistent with the time-weighted boxcar tempo v_3s
   (zero global tempo bias). Each candidate period is evaluated causally on its
   one-step prediction error *before* updating, and weighted by its online
   variance reduction R^2_P (shutting off cleanly on non-periodic/erratic play).
2. Step-by-step arrival-time prediction:
   Predicts expected arrival times T_{c+1}, T_{c+2}, ... for upcoming events
   using each step's own metrical slowness multiplier, switching at temporal
   midpoints (T_m + T_{m+1}) / 2 (exact generalization of beat midpoints).
3. Pause-safe event-rate geometric tempo blend (and 12 beats/s ceiling):
   Blends the 3 s diluted tempo with a time-decayed geometric mean of recent
   clean forward step speeds (only when v_3s > 0, age-diluted, and capped at
   1.5 * v_3s so pauses and slowdowns are never overridden).
4. Skip-rate-adaptive causal censoring horizon with relaxed outer cap (0.40 s):
   When the tracker advances cleanly without skipping events (causal EWMA of
   dk > 1 near 0), non-arrival of event c+1 before t - lead bounds advance past
   T_{c+1} by hor_clean = lead - 0.02 s, preventing fermata/rubato overshoot;
   when skips occur, the horizon relaxes smoothly to cap = 0.40 s to bridge
   missed notes in fast passages.
"""
import math

import numpy as np

LAT = 0.12
DEFAULT_LEAD = 0.105
DEFAULT_CAP = 0.40
PERIODS = (0.5, 1.0, 2.0, 3.0, 4.0, 6.0)
SCALE = 12  # bins per score beat (exact for 1/2, 1/3, 1/4, 1/6, 1/12 beats)
K_LOOKAHEAD = 6


def _metrical_and_aux(
    ev_s,
    ev_b,
    indices,
    on,
    v3_ev,
    *,
    periods=PERIODS,
    scale=SCALE,
    met_alpha=1.0,
    met_decay=0.90,
    met_prior=2.0,
    r2_thresh=0.08,
    r2_power=2.0,
    loss_decay=0.96,
    geom_tau=2.0,
    vmax=12.0,
    k_la=K_LOOKAHEAD,
):
    """Causal per-event metrical slowness multipliers, geometric tempo, and skip rate.

    Pure Python scalar loop over event changes (~500-3000 events/piece, ~3 ms/piece).
    For every event index i, uses ONLY transitions j <= i.
    """
    m_ev = len(ev_s)
    n_on = len(on)
    n_p = len(periods)

    smult = np.ones((m_ev, k_la), dtype=np.float64)
    skip_rate = np.zeros(m_ev, dtype=np.float64)
    v_geom = np.zeros(m_ev, dtype=np.float64)

    # Precompute static score phase bins (depends only on static score `on`)
    rel_b = np.rint((on - on[0]) * scale).astype(np.int64)
    nbins_list = [int(round(P * scale)) for P in periods]
    on_bins = [(rel_b % nb).tolist() for nb in nbins_list]

    tab_sum = [[0.0] * nb for nb in nbins_list]
    tab_cnt = [[met_prior] * nb for nb in nbins_list]
    tab_loss = [0.0] * n_p
    base_loss = 0.0
    n_eval = 0.0
    mean_r = 1.0

    sr = 0.0
    g_sum = 0.0
    g_w = 0.0

    ev_s_l = ev_s.tolist()
    ev_b_l = ev_b.tolist()
    idx_l = indices.tolist()
    v3_l = v3_ev.tolist()
    sr_l = [0.0] * m_ev
    vg_l = [0.0] * m_ev

    inv_gtau = 1.0 / geom_tau
    exp = math.exp
    log = math.log

    for i in range(m_ev):
        if i > 0:
            dt = ev_s_l[i] - ev_s_l[i - 1]
            db = ev_b_l[i] - ev_b_l[i - 1]
            dk = idx_l[i] - idx_l[i - 1]
            sr = 0.94 * sr + (0.06 if dk > 1 else 0.0)
            sr_l[i] = sr

            if dt > 0.0:
                lam_g = exp(-dt * inv_gtau)
                g_sum *= lam_g
                g_w *= lam_g
                if db > 1e-6 and dt > 0.015:
                    if dt < 2.0:
                        spd = db / dt
                        if spd > vmax:
                            spd = vmax
                        elif spd < 0.1:
                            spd = 0.1
                        g_sum += log(spd)
                        g_w += 1.0
                elif db < -1e-6:
                    g_sum *= 0.3
                    g_w *= 0.3

            if g_w >= 1.5:
                vg_l[i] = exp(g_sum / g_w)

            v_ref = v3_l[i - 1]
            if n_p > 0 and dk == 1 and db > 1e-6 and 0.015 < dt < 1.5 and v_ref > 0.2:
                r = (dt / db) * v_ref
                if r < 0.35:
                    r = 0.35
                elif r > 2.8:
                    r = 2.8
                y = r - mean_r
                mean_r = 0.97 * mean_r + 0.03 * r

                prev_idx = idx_l[i - 1]
                base_loss = loss_decay * base_loss + y * y
                n_eval = loss_decay * n_eval + 1.0
                for p in range(n_p):
                    bp = on_bins[p][prev_idx]
                    ts_p = tab_sum[p]
                    tc_p = tab_cnt[p]
                    pred_y = ts_p[bp] / tc_p[bp]
                    ep = y - pred_y
                    tab_loss[p] = loss_decay * tab_loss[p] + ep * ep
                    ts_p[bp] = met_decay * ts_p[bp] + y
                    tc_p[bp] = met_decay * (tc_p[bp] - met_prior) + met_prior + 1.0

        if n_p > 0 and n_eval >= 8.0 and base_loss > 1e-6:
            w_sum = 0.0
            best_r2 = 0.0
            active_p = []
            inv_bl = 1.0 / base_loss
            for p in range(n_p):
                r2 = 1.0 - tab_loss[p] * inv_bl
                if r2 > 0.0:
                    if r2 > best_r2:
                        best_r2 = r2
                    wp = r2 * r2 if r2_power == 2.0 else (r2 ** r2_power)
                    active_p.append((p, wp))
                    w_sum += wp
            if best_r2 > 0.015 and w_sum > 0.0:
                conf = best_r2 / r2_thresh
                if conf > 1.0:
                    conf = 1.0
                scale_w = (conf * met_alpha) / w_sum
                cur_k = idx_l[i]
                row = smult[i]
                for s in range(k_la):
                    ks_step = cur_k + s
                    if ks_step >= n_on:
                        ks_step = n_on - 1
                    est = 0.0
                    for p, wp in active_p:
                        bp = on_bins[p][ks_step]
                        est += wp * (tab_sum[p][bp] / tab_cnt[p][bp])
                    m_s = 1.0 + scale_w * est
                    if m_s < 0.45:
                        m_s = 0.45
                    elif m_s > 2.2:
                        m_s = 2.2
                    row[s] = m_s

    skip_rate[:] = sr_l
    v_geom[:] = vg_l
    return smult, skip_rate, v_geom


def report2(
    ks,
    on,
    lead=DEFAULT_LEAD,
    cap=DEFAULT_CAP,
    *,
    lat=None,
    w_geom=0.20,
    geom_tau=2.0,
    hor_offset=-0.02,
    hor_skip_scale=0.03,
    periods=PERIODS,
    met_alpha=1.0,
    vmax=12.0,
):
    """Causal 10 ms-tick reporter: same signature style as ``asst_b2_tracker.report``.

    Parameters
    ----------
    ks : np.ndarray of int
        Score onset index per 50 Hz frame (``-1`` before the first match).
    on : np.ndarray of float
        Sorted unique score onset beats.
    lead : float
        Look-ahead lead in seconds (default 0.105 s for the live 120 ms clock).
    cap : float
        Maximum extrapolation horizon in seconds (default 0.40 s).
    lat : float or None
        Clock availability latency in seconds (defaults to module ``LAT = 0.12``).
    w_geom : float
        Blend weight for the pause-safe geometric event-rate tempo (0 disables).
    geom_tau : float
        Exponential time-decay constant in seconds for ``v_geom``.
    hor_offset : float or None
        Offset from ``lead`` defining the clean-tracking causal horizon
        ``hor_clean = max(lead + hor_offset, 0.02)`` (None disables horizon).
    hor_skip_scale : float
        Skip-rate EWMA level at which the horizon relaxes fully to ``cap``.
    periods : tuple of float
        Candidate metrical periods in beats (empty tuple disables metrical model).
    met_alpha : float
        Strength of the metrical relative-slowness modulation (0 disables).
    vmax : float
        Upper tempo clamp in beats/second.

    Returns
    -------
    times : np.ndarray of float
        Report timestamps (10 ms ticks offset by ``lat``, prepended with ``0.0``).
    out : np.ndarray of float
        Reported score beat at each timestamp.
    """
    lat_val = LAT if lat is None else float(lat)
    on = np.asarray(on, dtype=np.float64)
    ks = np.asarray(ks, dtype=np.int64)
    n_on = len(on)
    ticks = np.arange(2 * len(ks))
    times = np.r_[0.0, ticks / 100.0 + lat_val]
    if n_on == 0:
        return times, np.zeros(len(times), dtype=np.float64)
    out = np.full(len(times), on[0], dtype=np.float64)
    if len(ks) == 0:
        return times, out

    # Only consider frames after the first valid match (ks >= 0)
    changes = np.flatnonzero(np.diff(ks, prepend=-1))
    if not len(changes):
        return times, out
    # Drop any spurious transitions back to -1 (if a tracker ever emitted one)
    valid_chg = ks[changes] >= 0
    changes = changes[valid_chg]
    if not len(changes):
        return times, out

    events = 2 * changes
    ev_s = events / 100.0
    indices = np.clip(ks[changes], 0, n_on - 1)
    ev_b = on[indices]

    # Per-event 3 s trailing tempo (strictly causal: uses only events <= i)
    k3e = np.minimum(np.arange(len(events)), np.searchsorted(events, events - 300))
    sp3e = events - events[k3e]
    v3_ev = np.where(
        sp3e > 50,
        np.clip((ev_b - ev_b[k3e]) * 100.0 / np.maximum(sp3e, 1), 0.0, vmax),
        0.0,
    )

    smult, skip_rate, v_geom = _metrical_and_aux(
        ev_s,
        ev_b,
        indices,
        on,
        v3_ev,
        periods=periods if met_alpha > 0.0 else (),
        met_alpha=met_alpha,
        geom_tau=geom_tau,
        vmax=vmax,
        k_la=K_LOOKAHEAD,
    )

    now = ticks[events[0]:]
    j = np.searchsorted(events, now, side="right") - 1
    current = indices[j]
    beat = on[current]
    raw_age = (now - events[j]) / 100.0

    # Diluted 3 s trailing tempo at each 10 ms tick
    k3 = np.minimum(j, np.searchsorted(events, now - 300))
    sp3 = now - events[k3]
    tempo = np.where(
        sp3 > 50,
        np.clip((beat - ev_b[k3]) * 100.0 / np.maximum(sp3, 1), 0.0, vmax),
        0.0,
    )

    # Pause-safe blend with time-decayed geometric event-rate tempo
    if w_geom > 0.0:
        vg = v_geom[j] * (geom_tau / (geom_tau + raw_age))
        has_both = (vg > 0.05) & (tempo > 0.05)
        vg_cap = np.minimum(vg, 1.5 * tempo)
        tempo = np.where(has_both, (1.0 - w_geom) * tempo + w_geom * vg_cap, tempo)

    t_eff = np.minimum(lead + raw_age, cap)
    has_v = tempo > 0.05
    inv_v = np.where(has_v, 1.0 / np.maximum(tempo, 0.05), 1e9)

    # Step-by-step expected arrival times T[0..K_LOOKAHEAD-1] relative to event c
    T = np.empty((K_LOOKAHEAD, len(now)), dtype=np.float64)
    cum = np.zeros(len(now), dtype=np.float64)
    for s in range(K_LOOKAHEAD):
        k0 = np.minimum(current + s, n_on - 1)
        k1 = np.minimum(current + s + 1, n_on - 1)
        db_s = on[k1] - on[k0]
        dt_s = np.where(k1 > k0, db_s * inv_v * smult[j, s], 1e9)
        cum = cum + dt_s
        T[s] = cum

    # Skip-rate-adaptive causal censoring horizon
    if hor_offset is not None:
        hor_clean = min(max(lead + hor_offset, 0.02), cap)
        sr_j = skip_rate[j]
        hor_eff = hor_clean + (cap - hor_clean) * np.minimum(sr_j / hor_skip_scale, 1.0)
        t_eff = np.minimum(t_eff, T[0] + hor_eff)

    # Switch from event m to m+1 when t_eff crosses temporal midpoint (T_m + T_{m+1}) / 2
    step = np.ones(len(now), dtype=np.int64)
    for s in range(1, K_LOOKAHEAD):
        mid_t = 0.5 * (T[s - 1] + T[s])
        step = np.where(t_eff >= mid_t, s + 1, step)

    pred_idx = np.minimum(current + step, n_on - 1)

    # Fallback if a rare >6-event cascade fits inside t_eff
    far = has_v & (t_eff >= T[-1])
    if far.any():
        phase_far = beat[far] + tempo[far] * t_eff[far]
        n_far = np.searchsorted(0.5 * (on[1:] + on[:-1]), phase_far)
        pred_idx[far] = np.minimum(np.maximum(n_far, current[far] + 1), n_on - 1)

    out[1 + events[0]:] = on[pred_idx]
    return times, out
