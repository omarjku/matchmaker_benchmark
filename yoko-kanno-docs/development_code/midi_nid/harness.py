"""Shared harness: load TRUSTED/REVIEW splits, run the frozen follower, evaluate wp with eval_midi."""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
sys.path.insert(0, str(EXP / "midi"))
import eval_midi as EM  # noqa: E402  (read-only import; puts experiments/midi on sys.path)
V2 = EXP / "midi" / "yoko-kanno-midi-v2"   # Assistant D's frozen v2 (E2), imported unmodified
sys.path.insert(0, str(V2))
import si_midi_online as SO  # noqa: E402

FOLLOWER_NAME = "yoko-kanno-midi-v2 (si_midi_online.PARAMS, frozen)"
AUDIT = json.loads((EXP / "team" / "gt_audit_all.json").read_text())
SPLITS = {"valid": "valid", "dev_A": "dev_A", "new_even": "new_even_fixed",
          "dev_B": "dev_B", "new_odd": "new_odd_fixed"}


def load(split, trusted_only=True):
    if split.startswith("stress:"):
        sys.path.insert(0, str(EXP / "midi_stress"))
        import loader as SL
        items = SL.load_condition(split[7:])
    else:
        items = EM.load_split(SPLITS[split])
    if trusted_only:
        items = [it for it in items if AUDIT.get(it["key"], {}).get("verdict", it.get("verdict")) in ("TRUSTED", "REVIEW")]
    for it in items:
        it["mask"] = [int(a) | (int(b) << 64) for a, b in zip(it["s_lo"], it["s_hi"])]
    return items


def follow(it, params=None):
    """v2 follower on the whole note-on stream (bit-identical to one note-on at a time)."""
    cfg = dict(SO.PARAMS, **(params or {}))
    cfg["init_tempo"] = float(np.clip(it["bpm"] / 60.0, cfg["v_min"], cfg["v_max"]))
    on, lo, hi, sz = (np.ascontiguousarray(it[k]) for k in ("on", "s_lo", "s_hi", "s_sz"))
    cs = SO.build_ev_skip_cs(lo, hi, sz, cfg["skip_base"], cfg["skip_note"], cfg["ost_lookback"],
                             cfg["ost_note_scale"], cfg["ost_base_scale"])
    state = SO.new_state(len(on), init_tempo=cfg["init_tempo"], bcap=max(SO.B_MAX, cfg["reloc_w"] + 2))
    p = np.ascontiguousarray(it["p_arr"], dtype=np.int32)
    t = np.ascontiguousarray(it["t_arr"], dtype=np.float64)
    return np.asarray(SO.midi_hmm_step(p, t, *state, on, lo, hi, sz, cs, **cfg), dtype=np.int64)


def cut_end(ks, M):
    """Same stop rule as run_items/run_v2: keep outputs up to the first time the follower hits the last onset."""
    hits = np.flatnonzero(ks >= M - 1) if M > 1 else []
    return int(hits[0]) + 1 if len(hits) else len(ks)


def evaluate(it, ks, beats):
    n = cut_end(ks, len(it["on"]))
    r = EM.eval_piece(it["t_arr"][:n], beats[:n], it["gt_t"], it["gt_b"], it["factors"], threshold=0.1)
    r["key"], r["comp"] = it["key"], it["comp"]
    return r


def fmt(s):
    return f"{s['tracked']:3d}/{s['n']:<3d} {s['mean_b']:.5f}"
