"""Replay valid + A by default. Use --fold-b once, after freezing the tracker."""
import argparse
import json
import os
import resource

import numpy as np

from asst_b2_tracker import predict, rasterize
from dev import SPLIT, dev_sets
from fastpred import eval_path, load
import asst_c2_final as asst_c


DIAGNOSE = {
    "asap__Fugue_bwv_870__LeeE01M",  # A, apparent offset
    "asap__Scherzos_31__ChenW04M",  # A, control
    "asap__Fugue_bwv_885__SINKEV06",
    "asap__Piano_Sonatas_7-4__LeeS05M",
}


def folds(held_out):
    # dev_sets checks for leakage *after* loading. Check filenames first,
    # including the second matcher cache and validation.
    sealed = {k.replace("/", "__") for k in SPLIT["test"]}
    allowed = {k.replace("/", "__") for k in SPLIT["dev"]}
    for name in ("dev_dannenberg", "dev_pthmm", "valid"):
        keys = {p.stem for p in (asst_c.CACHE / name).glob("*.npz")}
        if keys & sealed or (name != "valid" and keys != allowed):
            raise ValueError(f"Unexpected split in {name}")
    a, b, _, dropped = dev_sets()
    print("A / B / excluded:", len(a), len(b), len(dropped))
    return {"B": b} if held_out else {"valid": load("valid"), "A": a}


def diagnose(c, act, score, baseline):
    """Offline only. Estimate audio minus annotation time from pitch evidence."""
    on, pitches, offsets = score
    i = np.searchsorted(on, c["gt_b"])
    frame = np.rint(c["gt_t"] * asst_c.FPS).astype(int)
    # Omit both edges so no proposed offset gets extra coverage.
    pad = int(2 * asst_c.FPS)
    valid = (frame >= pad) & (frame + pad < len(act))
    valid &= (i < len(on)) & (on[i.clip(max=len(on) - 1)] == c["gt_b"])
    ix = np.flatnonzero(valid)
    sizes = np.diff(offsets)[i[ix]]
    # Equal weight per GT event, averaging over its expected pitches.
    f = np.repeat(frame[ix], sizes)
    p = np.concatenate([pitches[offsets[j]:offsets[j + 1]] for j in i[ix]])
    weights = np.repeat(1 / sizes, sizes)
    cuts = np.searchsorted(ix, np.arange(1, 4) * len(frame) / 4)
    start = np.r_[0, sizes.cumsum()[cuts]]
    support = np.array([np.add.reduceat(act[f + d, p] * weights, start)
                        for d in range(-pad, pad + 1)])
    best = support[:, :2].sum(axis=1).argmax()
    rest = support[:, 2:].sum(axis=1) / (len(ix) - cuts[1])
    shift = (best - pad) / asst_c.FPS
    print("  quarter peaks (s)", (support.argmax(axis=0) - pad) / asst_c.FPS,
          "first-half fit", shift, "second-half pitch support", rest[pad], rest[best])
    later = np.arange(len(frame)) >= len(frame) / 2
    for dt in (0., shift):
        ref = dict(gt_t=c["gt_t"][later] + dt, gt_b=c["gt_b"][later])
        err = eval_path(*baseline, ref)
        print(f"  second-half Assistant C at {dt:+.2f}s: {err.mean():.5f} acc {(err <= .1).mean():.4f}")


def evaluate(name, pieces):
    split = "valid" if name == "valid" else "ext"
    errors = []
    for key, c in pieces.items():
        score = asst_c.load_score_events(key)
        act, cached = asst_c.load_onset_activations(split, key, c)
        baseline = asst_c.ceil_cap_hold(asst_c.track_piece(act, *score))
        if not cached:
            print("binary fallback", key)
            timing = asst_c.ROOT / "experiments/amt/madmom/timing.json"
            files = json.loads(timing.read_text())["files"]
            frames = next(item["frames"] for item in files if item["key"] == key)
            act = rasterize(c["heard"], frames)
        candidate = predict(act, *score)
        pair = np.array([eval_path(*path, c) for path in (baseline, candidate)])
        errors.append(pair)
        if key in DIAGNOSE:
            print(key, len(c["gt_t"]), "events, Assistant C / candidate", pair.mean(axis=1))
            diagnose(c, act, score, baseline)

    pooled = np.concatenate(errors, axis=1)
    means = np.array([pair.mean(axis=1) for pair in errors])
    print(name, len(pieces), "pieces,", pooled.shape[1], "events")
    for label, e in zip(("Assistant C", "Assistant B"), pooled):
        print(f"  {label} pooled {e.mean():.7f} acc {(e <= .1).mean():.5f} "
              f">1b contribution {e[e > 1].sum() / len(e):.5f}")
    delta = means[:, 1] - means[:, 0]
    print("  wins/ties/losses", (delta < 0).sum(), (delta == 0).sum(), (delta > 0).sum())
    for j in np.argsort(-delta)[:3]:
        print("  largest increases", list(pieces)[j], means[j])
    unseen = [i for i, key in enumerate(pieces) if not (asst_c.CACHE / "ext" / f"{key}.npz").exists()]
    if name != "valid":
        print("  unseen by Assistant C", len(unseen), np.concatenate([errors[i] for i in unseen], axis=1).mean(axis=1))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fold-b", action="store_true")
    print("nice", os.getpriority(os.PRIO_PROCESS, 0))
    for name, pieces in folds(parser.parse_args().fold_b).items():
        evaluate(name, pieces)
    print("peak RSS (macOS bytes)", resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
