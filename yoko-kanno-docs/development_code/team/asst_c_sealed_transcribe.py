"""Transcribe the 67 missing sealed-test recordings with madmom CNN L5 (exact bit-for-bit match to lookahead.py 5).

Inputs only (audio -> onset/frame activations + causal decoded notes). Never touches labels or trackers.
Runs in 1 single process, nice +10, chunked nn(spec) (4000 frames/chunk -> exact 0.0 diff vs unchunked, < 1 GB RAM).

Targets:
  1. asap__Sonatas_5__Yeletskiy07M -> external_data/_runs/notes_L5/{act,out}/
  2. 66 synthetic test recordings (external_data/synth/pairs.csv split=='test') -> external_data/_runs/synth_L5/{act,out}/
"""
import csv
import gc
import json
import os
import resource
import sys
import time
from pathlib import Path

import numpy as np
from madmom.features.notes import CNNPianoNoteProcessor

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments" / "amt" / "madmom"))
from run import causal_notes  # noqa: E402

EXT = ROOT / "external_data"
RUNS = EXT / "_runs"
CHUNK = 4000  # 80 s per CNN chunk; exact 0.0 diff vs full nn(spec), keeps peak RSS < 800 MB


def activations_l5_chunked(proc, audio_path):
    pre, nn = proc.processors
    spec = np.asarray(pre(str(audio_path)), np.float32)
    T = len(spec) - 10
    chunks = []
    for s in range(0, T, CHUNK):
        e = min(s + CHUNK, T)
        chunks.append(nn(spec[s : e + 10]))
    return np.concatenate(chunks, axis=0)


def save_npz_atomic(path: Path, **arrays):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.stem}.tmp.{os.getpid()}.npz")
    np.savez_compressed(tmp, **arrays)
    tmp.replace(path)


def save_json_atomic(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.stem}.tmp.{os.getpid()}.json")
    tmp.write_text(json.dumps(obj))
    tmp.replace(path)


def rss_mb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 * 1024)


def build_jobs():
    jobs = []

    # 1. Missing split.json test file: Yeletskiy07M
    split1 = json.loads((RUNS / "split.json").read_text())["test"]
    nasap = {r["piece_id"]: r for r in csv.DictReader(open(EXT / "nasap_selected.csv"))}
    for pid in split1:
        key = pid.replace("/", "__")
        act_p = RUNS / "notes_L5" / "act" / f"{key}.npz"
        out_p = RUNS / "notes_L5" / "out" / f"{key}.json"
        if not (act_p.exists() and out_p.exists()):
            audio_p = EXT / "maestro_asap_audio" / nasap[pid]["audio_performance"]
            assert audio_p.exists(), f"Missing audio: {audio_p}"
            jobs.append(("split1", key, audio_p, act_p, out_p))

    # 2. All 66 synthetic test files
    synth_items = []
    with open(EXT / "synth" / "pairs.csv") as f:
        for r in csv.DictReader(f):
            if r["split"] != "test":
                continue
            assert r["audio_type"] == "SYNTHESIZED"
            key = "synth__" + r["piece_id"].replace("/", "__")
            audio_p = EXT / r["wav"]
            assert audio_p.exists(), f"Missing synth audio: {audio_p}"
            synth_items.append({"key": key, "audio": str(audio_p)})
            act_p = RUNS / "synth_L5" / "act" / f"{key}.npz"
            out_p = RUNS / "synth_L5" / "out" / f"{key}.json"
            if not (act_p.exists() and out_p.exists()):
                jobs.append(("synth", key, audio_p, act_p, out_p))

    assert len(synth_items) == 66, f"Expected 66 synth test items, got {len(synth_items)}"
    save_json_atomic(RUNS / "synth_test_audio.json", synth_items)
    return jobs


def main():
    t0 = time.time()
    jobs = build_jobs()
    print(f"Madmom L5 sealed transcription: {len(jobs)} files to process", flush=True)
    if not jobs:
        print("All files already transcribed.", flush=True)
        return

    # All 67 target WAVs are uniform 44.1 kHz stereo PCM_16 (int16), safe for one CNNPianoNoteProcessor
    proc = CNNPianoNoteProcessor()
    for idx, (tag, key, audio_p, act_p, out_p) in enumerate(jobs, 1):
        ts = time.time()
        act = activations_l5_chunked(proc, audio_p)
        save_npz_atomic(
            act_p,
            onset=act[:, :, 1].astype(np.float16),
            frame=act[:, :, 0].astype(np.float16),
        )
        save_json_atomic(out_p, {"notes": causal_notes(act)})
        n_frames = len(act)
        del act
        gc.collect()
        print(
            f"[{idx:2d}/{len(jobs)}] ({tag:6s}) {key:55s} frames={n_frames:6d} "
            f"dt={time.time()-ts:5.1f}s rss={rss_mb():5.0f}MB",
            flush=True,
        )

    print(f"DONE {len(jobs)} files in {time.time()-t0:.1f}s (maxrss={rss_mb():.0f}MB)", flush=True)


if __name__ == "__main__":
    main()
