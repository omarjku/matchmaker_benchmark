"""Apply the frozen tracker-free label-offset rule (team/label_offsets.py) to all 3 sealed test sets.

STRICT HYGIENE:
  - Uses audio activations + static score + labels ONLY (zero tracker, zero follower).
  - Applies the EXACT `offset()` function imported from `team/label_offsets.py` unchanged.
  - Writes `team/label_offsets_test.json` ({key: shift_s}) for all 257 sealed test recordings.
  - Prints NO statistics, counts of shifted recordings, or distributions on sealed labels.
"""
import csv
import json
import sys
import time
from pathlib import Path

sys.path[:0] = [str(Path(__file__).parent), str(Path(__file__).parent.parent)]
sys.argv = sys.argv[:1]

import numpy as np
import asst_c2_final as N
from label_offsets import offset

ROOT = Path(__file__).resolve().parents[2]
EXT = ROOT / "external_data"
RUNS = EXT / "_runs"
CACHE = ROOT / "experiments" / "cache"
OUT_PATH = Path(__file__).with_name("label_offsets_test.json")


def collect_sealed_items():
    items = []

    # 1. split.json "test" (101)
    s1 = json.loads((RUNS / "split.json").read_text())["test"]
    assert len(s1) == 101, f"Expected 101 split.json test items, got {len(s1)}"
    for pid in s1:
        k = pid.replace("/", "__")
        items.append((
            k,
            RUNS / "notes_L5" / "act" / f"{k}.npz",
            CACHE / "ext_test_gt" / f"{k}.npz",
        ))

    # 2. split_new.json "test" (90)
    s2 = json.loads((RUNS / "split_new.json").read_text())["test"]
    assert len(s2) == 90, f"Expected 90 split_new.json test items, got {len(s2)}"
    for pid in s2:
        k = pid.replace("/", "__")
        items.append((
            k,
            RUNS / "notes_L5" / "act" / f"{k}.npz",
            CACHE / "new_gt" / f"{k}.npz",
        ))

    # 3. synth test (66)
    s3 = [r for r in csv.DictReader(open(EXT / "synth" / "pairs.csv")) if r["split"] == "test"]
    assert len(s3) == 66, f"Expected 66 synth test items, got {len(s3)}"
    for r in s3:
        k = "synth__" + r["piece_id"].replace("/", "__")
        items.append((
            k,
            RUNS / "synth_L5" / "act" / f"{k}.npz",
            CACHE / "synth_gt" / f"{k}.npz",
        ))

    keys = [it[0] for it in items]
    assert len(keys) == 257 and len(set(keys)) == 257, "Duplicate or missing sealed test keys"
    return items


def main():
    t0 = time.time()
    items = collect_sealed_items()

    # Pre-check all required input files exist before computing anything
    for key, act_p, gt_p in items:
        assert act_p.exists(), f"Missing activation: {act_p}"
        assert gt_p.exists(), f"Missing GT cache: {gt_p}"
        assert (CACHE / "score" / f"{key}.npz").exists(), f"Missing score cache: {key}"

    out = {}
    for key, act_p, gt_p in items:
        with np.load(act_p) as f:
            act = f["onset"].astype(np.float32)
        with np.load(gt_p) as gt:
            gt_t = gt["gt_t"]
            gt_b = gt["gt_b"]
        on, P, O = N.load_score_events(key)
        shift, _ = offset(act, on, P, O, gt_t, gt_b)
        out[key] = float(shift)

    tmp = OUT_PATH.with_name(f".{OUT_PATH.name}.tmp")
    tmp.write_text(json.dumps(out, indent=1))
    tmp.replace(OUT_PATH)
    # Intentionally do NOT print shift counts or label statistics (sealed test hygiene).
    print(f"Wrote {len(out)} entries to {OUT_PATH} in {time.time() - t0:.1f}s (no label stats computed).", flush=True)


if __name__ == "__main__":
    main()
