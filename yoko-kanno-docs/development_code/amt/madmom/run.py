"""Run madmom CNNPianoNoteProcessor (Kelz/Boeck 2019) on valid_audio.json.

out/       causal decoding: per-pitch rising edge of onset activation >= 0.5,
           offset = first later frame where the frame activation < 0.5.
out_adsr/  offline reference: madmom's ADSRNoteTrackingProcessor (Viterbi).
Times are frame index / fps (frame centre = when the sound is in the audio).
"""
import json, sys, time
from pathlib import Path
import numpy as np
import pretty_midi
from madmom.audio.signal import Signal
from madmom.features.notes import CNNPianoNoteProcessor, ADSRNoteTrackingProcessor

FPS, TH = 50, 0.5
HERE = Path(__file__).resolve().parent


def causal_notes(act):
    """act: (T, 88, 3) [frame, onset, offset]. Uses only past/current frames."""
    frame, onset = act[:, :, 0], act[:, :, 1]
    notes = []
    for p in range(88):
        on = onset[:, p] >= TH
        starts = np.nonzero(on & ~np.r_[False, on[:-1]])[0]
        for i, s in enumerate(starts):
            end = starts[i + 1] if i + 1 < len(starts) else len(act)
            below = np.nonzero(frame[s + 1:end, p] < TH)[0]
            e = s + 1 + below[0] if len(below) else end
            notes.append([s / FPS, p + 21, None, e / FPS])
    return sorted(notes)


def save(notes, path):
    path.parent.mkdir(exist_ok=True)
    path.with_suffix('.json').write_text(json.dumps({'notes': notes}))
    pm = pretty_midi.PrettyMIDI()
    inst = pretty_midi.Instrument(0)
    for on, p, v, off in notes:
        inst.notes.append(pretty_midi.Note(v or 80, int(p), on, off if off and off > on else on + 0.1))
    pm.instruments.append(inst)
    pm.write(str(path.with_suffix('.mid')))


def demo():
    act = np.zeros((10, 88, 3), np.float32)
    act[2:4, 40, 1] = 0.9; act[2:6, 40, 0] = 0.9; act[7, 40, 1] = 0.9
    assert causal_notes(act) == [[0.04, 61, None, 0.12], [0.14, 61, None, 0.16]], causal_notes(act)


if __name__ == '__main__':
    demo()
    items = json.loads((HERE.parent / 'valid_audio.json').read_text())
    cnn, adsr = CNNPianoNoteProcessor(), ADSRNoteTrackingProcessor()
    total_audio = total_cnn = total_dec = 0.0
    log = []
    for it in items:
        sig = Signal(it['audio'], num_channels=1, sample_rate=44100)
        dur = len(sig) / 44100
        t0 = time.perf_counter(); act = cnn(sig); t1 = time.perf_counter()
        notes = causal_notes(act); t2 = time.perf_counter()
        save(notes, HERE / 'out' / it['key'])
        save([[float(o), int(p), None, float(o + d)] for o, p, d in adsr(act)], HERE / 'out_adsr' / it['key'])
        total_audio += dur; total_cnn += t1 - t0; total_dec += t2 - t1
        log.append(dict(key=it['key'], dur=dur, frames=len(act), cnn_s=t1 - t0, n_notes=len(notes)))
        print(f"{it['key']}: {dur:.1f}s audio, {len(notes)} notes, cnn {t1-t0:.1f}s", flush=True)
    summ = dict(total_audio_s=total_audio, cnn_s=total_cnn, causal_decode_s=total_dec,
                rtf=(total_cnn + total_dec) / total_audio, files=log)
    (HERE / 'timing.json').write_text(json.dumps(summ, indent=1))
    print({k: v for k, v in summ.items() if k != 'files'})
