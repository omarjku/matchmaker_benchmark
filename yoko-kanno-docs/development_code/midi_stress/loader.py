"""Loadable dataset interface for the MIDI stress suite (experiments/midi_stress/).

Usage (Assistant D / si_midi / eval_midi):
    import sys
    sys.path.insert(0, "experiments/midi_stress")
    import loader as SL

    for cond in SL.CONDITIONS:
        items = SL.load_condition(cond)
        s, rows = EM.run_items(items, params=dict(SM.PARAMS, allow_sub_skip=0))
        print(cond, s["tracked"], s["n"], s["mean_b"])

Usage (Matchmaker references):
    manifest = SL.load_manifest()
    for trial in manifest["trials"]:
        # trial has: cond, key, base_split, score_path, midi_path, gt_path, meter_path, bpm, meta
        ...
"""
import json
from pathlib import Path
import numpy as np

STRESS_DIR = Path(__file__).resolve().parent
MANIFEST_PATH = STRESS_DIR / "manifest.json"
CACHE_DIR = STRESS_DIR / "cache"

CONDITIONS = [
    "clean",
    "skip_2s",
    "skip_4s",
    "skip_6s",
    "repeat_4_8s",
    "wrong_pitch_5pct",
    "drop_5pct",
    "insert_5pct",
    "trill_tremolo",
    "tempo_08x",
    "tempo_125x",
    "pause_3_5s",
]


def load_manifest() -> dict:
    return json.loads(MANIFEST_PATH.read_text())


def load_condition(cond: str) -> list[dict]:
    """Load one stress condition in exact eval_midi.load_split() item format."""
    c_npz = CACHE_DIR / f"{cond}_cache.npz"
    c_meta = CACHE_DIR / f"{cond}_meta.json"
    meta = json.loads(c_meta.read_text())
    data = np.load(c_npz)
    items = []
    for m in meta:
        k = m["key"]
        items.append({
            **m,
            "p_arr": data[f"{k}__p"],
            "t_arr": data[f"{k}__t"],
            "on": data[f"{k}__on"],
            "s_lo": data[f"{k}__slo"],
            "s_hi": data[f"{k}__shi"],
            "s_sz": data[f"{k}__ssz"],
            "gt_t": data[f"{k}__gtt"],
            "gt_b": data[f"{k}__gtb"],
            "factors": data[f"{k}__fac"],
        })
    return items


def load_all() -> dict[str, list[dict]]:
    return {c: load_condition(c) for c in CONDITIONS}
