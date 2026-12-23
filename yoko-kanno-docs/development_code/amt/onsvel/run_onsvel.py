"""Run Onsets&Velocities (iamusica_demo) on valid_audio.json the way the demo's
live recording loop does (DemoSession.wav_update_callback), but fed from files.

Usage: python run_onsvel.py [key ...]   (no keys = all 20)
"""
import json, os, subprocess, sys, time
import numpy as np, torch, mido

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "src", "iamusica_demo"))
from iamusica_demo import (OV_MODEL_PATH, OV_MODEL_CONV1X1_HEAD, OV_MODEL_LRELU_SLOPE,
                           WAV_SAMPLERATE as SR, MEL_FRAME_SIZE, MEL_FRAME_HOP as HOP,
                           NUM_MELS, NUM_PIANO_KEYS, MEL_FMIN, MEL_FMAX, MEL_WINDOW)
from iamusica_demo.models import TorchWavToLogmelDemo, get_ov_demo_model

# README-recommended demo settings
TRIM_L, BODY, TRIM_R = 100, 30, 100
PTHRESH, MEL_OFFSET = 0.75, -12
IN_NUMHOPS = 4          # demo AUDIO_RECORDING_NUMHOPS: audio arrives in 4-hop chunks
SHIFT = -0.01           # onset time shift used in iamusica_training eval (SEARCH_SHIFTS)
MIDI_LO = 21
OUT = os.path.join(HERE, "out")

torch.set_num_threads(os.cpu_count())
logmel = TorchWavToLogmelDemo(SR, MEL_FRAME_SIZE, HOP, NUM_MELS, MEL_FMIN, MEL_FMAX, MEL_WINDOW)
model = get_ov_demo_model(OV_MODEL_PATH, NUM_MELS, NUM_PIANO_KEYS,
                          OV_MODEL_CONV1X1_HEAD, OV_MODEL_LRELU_SLOPE, "cpu")


def load(path):
    pcm = subprocess.run(["ffmpeg", "-v", "error", "-i", path, "-ac", "1", "-ar", str(SR),
                          "-f", "f32le", "-"], capture_output=True, check=True).stdout
    return np.frombuffer(pcm, np.float32).copy()


def stream(wav):
    """Causal chunked inference. Returns list of (frame, key, vel01)."""
    # TRIM_L hops of silence before, BODY+TRIM_R after: as if the demo started
    # recording 2.4 s early and kept recording ~3 s after the piece (the demo blanks
    # the first TRIM_L frames and drops the unfinished tail otherwise).
    wav = np.concatenate([np.zeros(TRIM_L * HOP, np.float32), wav,
                          np.zeros((BODY + TRIM_R) * HOP, np.float32)])
    chunk = IN_NUMHOPS * HOP
    notes, done = [], TRIM_L  # done = next frame index to detect (demo's mel_len)
    for have in range(chunk, len(wav) + 1, chunk):  # audio received so far
        while have - done * HOP >= (BODY + TRIM_R) * HOP:  # demo can_extend
            beg = (done - TRIM_L) * HOP
            x = torch.from_numpy(wav[beg:(done + BODY + TRIM_R) * HOP])
            _, df = model(logmel(x, MEL_OFFSET, 0), PTHRESH)
            df = df[(df.t_idx >= TRIM_L) & (df.t_idx < TRIM_L + BODY)]
            notes += [(beg // HOP + t, k, v) for t, k, v in zip(df.t_idx, df.key, df.vel)]
            done += BODY
    return [((f - TRIM_L) * HOP / SR + SHIFT, k + MIDI_LO, v) for f, k, v in notes]


def save(key, notes):
    rows = sorted([[round(t, 4), int(p), int(np.clip(round(v * 127), 1, 127)), None]
                   for t, p, v in notes])
    with open(os.path.join(OUT, key + ".json"), "w") as f:
        json.dump({"notes": rows}, f)
    mid = mido.MidiFile(ticks_per_beat=480)  # default tempo 120 bpm -> 960 ticks/s
    tr = mido.MidiTrack(); mid.tracks.append(tr)
    ev = sorted([(max(t, 0), 1, p, v) for t, p, v, _ in rows] +
                [(max(t, 0) + 0.1, 0, p, 0) for t, p, v, _ in rows])
    last = 0
    for t, on, p, v in ev:
        tick = round(t * 960)
        tr.append(mido.Message("note_on" if on else "note_off", note=p, velocity=v, time=tick - last))
        last = tick
    mid.save(os.path.join(OUT, key + ".mid"))
    return rows


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    items = json.load(open(os.path.join(HERE, "..", "valid_audio.json")))
    if sys.argv[1:]:
        items = [i for i in items if i["key"] in sys.argv[1:]]
    tot_a = tot_p = 0
    for it in items:
        wav = load(it["audio"])
        t0 = time.perf_counter()
        rows = save(it["key"], stream(wav))
        dt = time.perf_counter() - t0
        dur = len(wav) / SR
        tot_a += dur; tot_p += dt
        print(f"{it['key']}: {len(rows)} notes, {dur:.1f}s audio, {dt:.1f}s proc, RTF {dt/dur:.3f}", flush=True)
    print(f"TOTAL {tot_a:.1f}s audio, {tot_p:.1f}s proc, RTF {tot_p/tot_a:.3f}")
