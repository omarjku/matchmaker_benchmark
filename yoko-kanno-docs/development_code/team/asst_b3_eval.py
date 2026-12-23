"""Replay one recording at a time. Default to the three tuning sets."""
import argparse
import csv
import json
import os
import random
import resource
import zlib
from pathlib import Path

import numpy as np

import asst_b2_tracker as base
import asst_b3_tracker as candidate
import asst_c2_final as asst_c
from asst_c_online import Report2Online
from fastpred import eval_path

LAT = .12
EXT = asst_c.ROOT / "external_data"
FIX = json.loads(Path(__file__).with_name("label_offsets.json").read_text())

# Frozen output of dev.offset_bad on dev_dannenberg. dev.py itself opens
# the sealed list on import. Use only the two dev-only cache inventories.
EXCLUDED = {
    "asap__Fugue_bwv_856__LuoJ01M", "asap__Fugue_bwv_864__SunD01M",
    "asap__Fugue_bwv_884__LiA01M", "asap__Fugue_bwv_893__Kleisen04M",
    "asap__Fugue_bwv_893__Levitsky04M", "asap__Fugue_bwv_893__Wong01M",
    "asap__Piano_Sonatas_17-3__USHIKI05M", "asap__Piano_Sonatas_29-4__ChowK05M",
}


def keys(folder):
    return {p.stem for p in (asst_c.CACHE / folder).glob("*.npz")}


def folds(held_out=False):
    dev = keys("dev_dannenberg") - EXCLUDED
    comps = sorted({k.rsplit("__", 1)[0] for k in dev})
    random.Random(3).shuffle(comps)
    a = set(comps[::2])
    old = sorted(k for k in dev if (k.rsplit("__", 1)[0] in a) != held_out)
    assert len(old) == (122 if held_out else 146)

    new = {k for k in keys("new_dannenberg")
           if "894-4" not in k and "Sonata_3__3rd" not in k}
    names = {}
    for folder in ("chopin_cleaned", "jiang2023", "kraisler", "benetos2012"):
        with (EXT / folder / "pairs.csv").open() as f:
            for row in csv.DictReader(f):
                pid = row["id"] if folder == "chopin_cleaned" else folder + "/" + row["id"]
                key = pid.replace("/", "__")
                if key in new:
                    names[key] = row["piece"].removesuffix("_no_repeat").removesuffix("_repeat")
    assert names.keys() == new and len(new) == 86
    selected = sorted(k for k in new if zlib.crc32(names[k].encode()) % 2 == held_out)
    if held_out:
        return {"B": old, "odd": selected}
    return {"valid": sorted(keys("valid")), "A": old, "even": selected}


def validation_activations(key):
    """Recompute missing validation CNN output in memory, preserving weak attacks."""
    import soundfile as sf
    from solution_build import piano_cnn as cnn

    files = json.loads((asst_c.ROOT / "experiments/amt/valid_audio.json").read_text())
    audio = next(row["audio"] for row in files if row["key"] == key)
    samples, sr = sf.read(audio, dtype="float32", always_2d=True)
    assert sr == cnn.SR
    x = np.pad(samples.mean(axis=1), cnn.FRAME // 2)
    n = len(samples) // cnn.HOP + 1
    spec = np.stack([cnn.spec_frame(x[i:i + cnn.FRAME])
                     for i in range(0, n * cnn.HOP, cnn.HOP)])
    spec = np.pad(spec, ((5, 5), (0, 0)), mode="edge")
    act = np.empty((n, 88), np.float32)
    for i in range(0, n, 64):
        act[i:i + 64] = cnn.network(spec[i:i + 74])[:, :, 1]
    return act


def load(name, key):
    folder = {"valid": "valid", "A": "dev_dannenberg", "B": "dev_dannenberg"}.get(name, "new_gt")
    split = "valid" if name == "valid" else "ext"
    with np.load(asst_c.CACHE / folder / f"{key}.npz") as data:
        ref = {k: data[k] for k in ("gt_t", "gt_b")}
        if split == "valid" and not (asst_c.ACT_DIRS[split] / f"{key}.npz").exists():
            act = validation_activations(key)
        else:
            act, _ = asst_c.load_onset_activations(split, key)
    if key in FIX:
        ref["gt_t"] = ref["gt_t"] + FIX[key]
    return act, asst_c.load_score_events(key), ref


def report(ks, on):
    rep = Report2Online(on, lat=LAT)
    beats = np.empty(len(ks) + 1)
    beats[0] = rep.position()
    for i, k in enumerate(ks, 1):
        rep.push(k)
        beats[i] = rep.position()
    return np.r_[0., np.arange(len(ks)) / 50 + LAT], beats


def repeated_targets(score, beats):
    """GT points whose score event shares a key with its immediate predecessor."""
    on, pitches, offsets = score
    overlap = np.zeros(len(on), bool)
    for j in range(1, len(on)):
        prev = pitches[offsets[j - 1]:offsets[j]]
        curr = pitches[offsets[j]:offsets[j + 1]]
        overlap[j] = not set(prev).isdisjoint(curr)
    index = np.searchsorted(on, beats - 1e-5).clip(max=len(on) - 1)
    return overlap[index] & (np.abs(on[index] - beats) <= 1e-5)


def evaluate(groups):
    if os.environ.get("LABELFIX") != "1":
        raise SystemExit("Run with LABELFIX=1 for corrected dev clocks.")
    print("group,key,shift,n,v3,tempo,n_repeat,v3_repeat,tempo_repeat")
    summaries = []
    for group, items in groups.items():
        rows = []
        for key in items:
            act, score, ref = load(group, key)
            repeated = repeated_targets(score, ref["gt_b"])
            errors, subset = [], []
            for track in (base.track, candidate.track):
                ks = track(act, *score)
                err = eval_path(*report(ks, score[0]), ref)
                errors.append(float(err.sum()))
                subset.append(float(err[repeated].sum()))
            rows.append([len(repeated), *errors, repeated.sum(), *subset])
            print(group, key, FIX.get(key, 0), *rows[-1], sep=",", flush=True)
        total = np.sum(rows, axis=0)
        n, before, after, nr, rb, ra = total
        summaries.append(f"# {group} {len(items)} recs {int(n)} points "
                         f"{before/n:.7f} -> {after/n:.7f} "
                         f"repeat {int(nr)} points {rb/nr:.7f} -> {ra/nr:.7f}")
    print(*summaries, sep="\n")
    print(f"# peak RSS {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20:.1f} MiB")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--held-out", action="store_true", help="One frozen B and odd run")
    evaluate(folds(parser.parse_args().held_out))
