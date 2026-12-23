"""Vectorized causal predictors (same results as the loop versions, ~50x faster)."""
import numpy as np

TICK, WINDOW = 0.01, 3.0


def state(t_ev, b_ev, tick=TICK, window=WINDOW):
    """Per tick: current matcher beat, time of last position change, local tempo."""
    ticks = np.arange(t_ev[0], t_ev[-1] + 1.0, tick)
    j = np.searchsorted(t_ev, ticks, side="right") - 1
    b = b_ev[j]
    chg = np.r_[True, b_ev[1:] != b_ev[:-1]]
    last_chg = np.maximum.accumulate(np.where(chg, np.arange(len(b_ev)), 0))
    t_change = t_ev[last_chg[j]]
    k0 = np.minimum(np.searchsorted(t_ev, ticks - window, side="left"), j)
    dt = ticks - t_ev[k0]
    with np.errstate(divide="ignore", invalid="ignore"):
        tempo = np.where(dt > 0.5, np.clip((b - b_ev[k0]) / dt, 0, 8), 0.0)
    return ticks, b, t_change, tempo


def linear(c, lead=0.15):
    ticks, b, tc, tempo = state(c["t_ev"], c["b_ev"])
    return ticks, b + tempo * (lead + ticks - tc)


def ceil(c, lead=0.1, margin=0.1):
    ticks, b, tc, tempo = state(c["t_ev"], c["b_ev"])
    p = b + tempo * (lead + ticks - tc)
    on = c["onsets"]
    i = np.searchsorted(on, p - margin, side="left")
    nxt = np.where(i < len(on), on[np.minimum(i, len(on) - 1)], b)
    return ticks, np.maximum(b, nxt)


def state_reg(t_ev, b_ev, n=8, tick=TICK, min_span=0.3):
    """Tempo = least-squares slope of beat vs time over the last n position changes."""
    ticks = np.arange(t_ev[0], t_ev[-1] + 1.0, tick)
    chg = np.r_[True, b_ev[1:] != b_ev[:-1]]
    tc_all, bc_all = t_ev[chg], b_ev[chg]
    # slope at each change index over a trailing window of n changes (cumulative sums)
    m = len(tc_all)
    S = lambda x: np.r_[0, np.cumsum(x)]
    st, sb, stt, stb = S(tc_all), S(bc_all), S(tc_all ** 2), S(tc_all * bc_all)
    hi = np.arange(1, m + 1)
    lo = np.maximum(hi - n, 0)
    k = hi - lo
    mt, mb = (st[hi] - st[lo]) / k, (sb[hi] - sb[lo]) / k
    vt = (stt[hi] - stt[lo]) / k - mt ** 2
    cov = (stb[hi] - stb[lo]) / k - mt * mb
    span = tc_all[hi - 1] - tc_all[lo]
    with np.errstate(divide="ignore", invalid="ignore"):
        slope = np.where((k >= 3) & (span > min_span), np.clip(cov / vt, 0, 8), np.nan)
    # carry last valid slope forward
    idx = np.where(np.isnan(slope), 0, np.arange(m))
    idx = np.maximum.accumulate(idx)
    slope = np.nan_to_num(slope[idx])
    ci = np.searchsorted(tc_all, ticks, side="right") - 1
    j = np.searchsorted(t_ev, ticks, side="right") - 1
    return ticks, b_ev[j], tc_all[ci], slope[ci]


def ceil_reg(c, lead=0.08, margin=0.03, n=8):
    ticks, b, tc, tempo = state_reg(c["t_ev"], c["b_ev"], n)
    p = b + tempo * (lead + ticks - tc)
    on = c["onsets"]
    i = np.searchsorted(on, p - margin, side="left")
    return ticks, np.maximum(b, np.where(i < len(on), on[np.minimum(i, len(on) - 1)], b))


def ceil_win(c, lead=0.08, margin=0.03, window=3.0):
    ticks, b, tc, tempo = state(c["t_ev"], c["b_ev"], window=window)
    p = b + tempo * (lead + ticks - tc)
    on = c["onsets"]
    i = np.searchsorted(on, p - margin, side="left")
    return ticks, np.maximum(b, np.where(i < len(on), on[np.minimum(i, len(on) - 1)], b))


def wait_next(c, s=0.04, lead=0.0, margin=0.03):
    """Hold the current onset for s seconds after it is heard (chord spread),
    then report the next score onset, or further ahead with the tempo."""
    ticks, b, tc, tempo = state(c["t_ev"], c["b_ev"])
    on = c["onsets"]
    i = np.searchsorted(on, b, side="right")
    nxt = np.where(i < len(on), on[np.minimum(i, len(on) - 1)], b)
    p = b + tempo * (lead + ticks - tc)
    j = np.searchsorted(on, p - margin, side="left")
    far = np.where(j < len(on), on[np.minimum(j, len(on) - 1)], b)
    return ticks, np.where(ticks - tc >= s, np.maximum(nxt, far), b)


def ceil_cap(c, lead=0.08, margin=0.03, H=1.0, N=99):
    """ceil, but extrapolate at most H seconds past the last position change,
    and never report more than N score onsets ahead of the matcher."""
    ticks, b, tc, tempo = state(c["t_ev"], c["b_ev"])
    p = b + tempo * np.minimum(lead + ticks - tc, H)
    on = c["onsets"]
    i = np.searchsorted(on, p - margin, side="left")
    ib = np.searchsorted(on, b, side="left")
    i = np.minimum(i, ib + N)
    return ticks, np.maximum(b, np.where(i < len(on), on[np.minimum(i, len(on) - 1)], b))
