"""Stream each audio file through jdasam/online_amt OnlineTranscriber, 512 samples (one hop) at a time.
Usage: python run.py [key ...]   (no keys = all 20 in valid_audio.json)"""
import json, sys, time
from pathlib import Path
import numpy as np, torch, librosa, mido

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "src"))
from transcribe import OnlineTranscriber  # noqa: E402
from autoregressive import models  # noqa: E402

SR, HOP = 16000, 512
# Output at chunk k (1-based, buffer ends at sample k*HOP) is the label frame centred at (k-5)*HOP:
# newest STFT window [kH-2048, kH) is centred at kH-1024 = frame k-2; 3 unpadded 3x3 convs need 3 frames
# of right context, so the decoded frame is k-5. => algorithmic latency 5*HOP = 0.16 s.
LAG = 5
torch.set_num_threads(1)


def load_model():
    p = torch.load(HERE / "ckpt/model-180000.pt", map_location="cpu", weights_only=True)
    m = models.AR_Transcriber(229, 88, p["model_complexity_conv"], p["model_complexity_lstm"])
    m.load_state_dict(p["model_state_dict"])
    return m


def transcribe(model, audio):
    tr = OnlineTranscriber(model, return_roll=False)
    open_, notes = {}, []
    for k in range(1, len(audio) // HOP + 1):
        on, off = tr.inference(audio[(k - 1) * HOP:k * HOP])
        t = (k - LAG) * HOP / SR
        for p in off + on:  # offset state closes; onset (re-)opens
            if p in open_:
                notes[open_.pop(p)][3] = t
        for p in on:
            open_[p] = len(notes)
            notes.append([t, p + 21, None, None])
    return notes


def write_midi(notes, path):
    mid = mido.MidiFile(ticks_per_beat=480)  # default tempo 120 bpm -> 960 ticks/s
    tr = mido.MidiTrack(); mid.tracks.append(tr)
    ev = []
    for on, p, _, off in notes:
        end = off if off is not None and off > on else on + 0.1
        ev += [(on, 1, p), (end, 0, p)]
    now = 0
    for t, is_on, p in sorted(ev):
        tick = round(max(t, 0) * 960)
        tr.append(mido.Message("note_on", note=p, velocity=64 if is_on else 0, time=tick - now))
        now = tick
    mid.save(path)


def main():
    items = json.load(open(HERE.parent / "valid_audio.json"))
    if sys.argv[1:]:
        items = [i for i in items if i["key"] in sys.argv[1:]]
    out = HERE / "out"; out.mkdir(exist_ok=True)
    model = load_model()
    tot_audio = tot_proc = 0.0
    for it in items:
        audio, _ = librosa.load(it["audio"], sr=SR, mono=True)
        audio = np.clip(audio, -1, 1)  # mel.py asserts range
        t0 = time.time()
        notes = transcribe(model, audio)
        dt = time.time() - t0
        dur = len(audio) / SR
        tot_audio += dur; tot_proc += dt
        json.dump({"notes": notes}, open(out / f"{it['key']}.json", "w"))
        write_midi(notes, out / f"{it['key']}.mid")
        print(f"{it['key']}: {len(notes)} notes, audio {dur:.1f}s, proc {dt:.1f}s, RTF {dt/dur:.3f}", flush=True)
    print(f"TOTAL audio {tot_audio:.1f}s proc {tot_proc:.1f}s RTF {tot_proc/tot_audio:.3f}")


if __name__ == "__main__":
    main()
