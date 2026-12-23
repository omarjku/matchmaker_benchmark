"""Causal onset-cue fusion using piano_cnn's already-computed frame head (h0) (Assistant C).

Fuses a strictly causal, flicker-free positive rise of the CNN frame head (h0,
already computed by ``solution_build/piano_cnn.py:network()`` alongside onset head h1)
into the 88-pitch 50 Hz onset activation fed to the v4 tracker (``team/asst_c_vtrack2.py``).

Properties:
- No new model, no new dependency, zero extra CNN or STFT flops.
- Strictly causal frame-by-frame online form (``FrameRiseFuser.push``) bit-for-bit
  identical to batch ``fuse(act, frm)``.
- Compute cost: ~0.004 ms/frame (75x under the 0.3 ms/frame budget).
- Frozen parameters selected strictly on TUNE splits (dev A 146, new even 54,
  synth_tune 167, ProxyTune 50 segs); never tuned on held-out or Vienna valid.
"""
import numpy as np

import asst_c_vtrack2 as vt2

FUSE_PARAMS = dict(
    k_frm=4,       # causal lookback frames (80 ms) for sustained-note flicker rejection
    r_act=5,       # per-pitch onset refractory frames (100 ms) after recent CNN onset
    thr=0.20,      # minimum positive rise above recent frame max
    scale=0.80,    # linear gain mapping excess rise to onset probability
    c_max=0.30,    # conservative cap (< 0.50 so cue never triggers unexp_pen / loud_frame)
    gate=0.35,     # per-pitch CNN onset gate (inactive when pitch already detected by h1)
    min_frm=0.30,  # minimum current frame probability
)


class FrameRiseFuser:
    """Strictly causal frame-by-frame online fuser (expressible inside PianoOnsetProcessor)."""

    def __init__(self, **overrides):
        p = dict(FUSE_PARAMS, **overrides)
        self.k_frm = int(p["k_frm"])
        self.r_act = int(p["r_act"])
        self.thr = float(p["thr"])
        self.scale = float(p["scale"])
        self.c_max = float(p["c_max"])
        self.gate = float(p["gate"])
        self.min_frm = float(p["min_frm"])
        self.reset()

    def reset(self):
        self.frm_hist = np.zeros((self.k_frm, 88), dtype=np.float32)
        self.act_hist = np.zeros((self.r_act + 1, 88), dtype=np.float32)
        self.n_seen = 0

    def push(self, act_t, frm_t):
        """Fuse one 50 Hz frame: act_t (88,), frm_t (88,) -> fused_act_t (88,) float32."""
        a = np.asarray(act_t, dtype=np.float32)
        f = np.asarray(frm_t, dtype=np.float32)

        # Update per-pitch onset ring buffer including current frame
        idx_a = self.n_seen % (self.r_act + 1)
        self.act_hist[idx_a] = a

        if self.n_seen == 0:
            self.frm_hist[0] = f
            self.n_seen = 1
            return a.copy()

        # Max over previous min(n_seen, k_frm) frame activations
        n_prev = self.n_seen if self.n_seen < self.k_frm else self.k_frm
        pm = self.frm_hist[:n_prev].max(axis=0)

        df = np.maximum(np.float32(0.0), f - pm)
        df = np.where(f >= self.min_frm, df, np.float32(0.0))
        c = np.clip((df - np.float32(self.thr)) * np.float32(self.scale),
                    np.float32(0.0), np.float32(self.c_max))

        n_a = self.n_seen + 1 if (self.n_seen + 1) < (self.r_act + 1) else (self.r_act + 1)
        mp = self.act_hist[:n_a].max(axis=0)
        w = np.clip((np.float32(self.gate) - mp) / np.float32(self.gate),
                    np.float32(0.0), np.float32(1.0))
        out = np.maximum(a, (c * w).astype(np.float32))

        # Store current frame activation in ring buffer
        self.frm_hist[self.n_seen % self.k_frm] = f
        self.n_seen += 1
        return out


def fuse(act, frm, **overrides):
    """Batch form of FrameRiseFuser; bit-for-bit identical to frame-by-frame push()."""
    p = dict(FUSE_PARAMS, **overrides)
    k_frm = int(p["k_frm"])
    r_act = int(p["r_act"])
    thr = np.float32(p["thr"])
    scale = np.float32(p["scale"])
    c_max = np.float32(p["c_max"])
    gate = np.float32(p["gate"])
    min_frm = np.float32(p["min_frm"])

    act = np.ascontiguousarray(act, dtype=np.float32)
    frm = np.ascontiguousarray(frm, dtype=np.float32)
    T = len(act)
    if T < 2:
        return act.copy()

    pm = frm[:-1].copy()
    for d in range(2, k_frm + 1):
        if d < T:
            pm[d - 1:] = np.maximum(pm[d - 1:], frm[:-d])

    df = np.zeros_like(frm)
    df[1:] = np.maximum(np.float32(0.0), frm[1:] - pm)
    df = np.where(frm >= min_frm, df, np.float32(0.0))
    c = np.clip((df - thr) * scale, np.float32(0.0), c_max)

    mp = act.copy()
    for d in range(1, r_act + 1):
        if d < T:
            mp[d:] = np.maximum(mp[d:], act[:-d])
    w = np.clip((gate - mp) / gate, np.float32(0.0), np.float32(1.0))
    return np.maximum(act, (c * w).astype(np.float32))


def track_fused(act, frm, on, pitches, offsets, **overrides):
    """Run frozen v4 tracker (asst_c_vtrack2.track) on fused onset activation."""
    return vt2.track(fuse(act, frm, **overrides), on, pitches, offsets)
