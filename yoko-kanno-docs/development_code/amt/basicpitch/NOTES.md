# basic-pitch on the 20 valid pieces

- Code: `basic-pitch` 0.4.0 (Spotify), pip, Python 3.11, venv `R/.venv-amt-basicpitch`.
- Backend: ONNX (`basic_pitch/saved_models/icassp_2022/nmp.onnx`, onnxruntime 1.32.0, CPU). No TensorFlow.
- Weights: ICASSP 2022 "NMP" model, shipped inside the pip package.
- Licenses: code Apache-2.0; weights ship in the same repo/package, Apache-2.0. Training data (paper): GuitarSet, iKala, MAESTRO, MedleyDB-Pitch, Slakh. MAESTRO is CC BY-NC-SA, so commercial use of the weights is not clear. Research use is fine.
- Parameters: 35,740 float values in the ONNX graph (includes batch-norm statistics and constants; trainable parameters are fewer).
- Settings: library defaults (onset 0.5, frame 0.3, min note 127.70 ms, melodia trick on). Velocity = round(127 x amplitude).
- Run: `R/.venv-amt-basicpitch/bin/python run.py` (in this dir). Log: `run.log`.
- Output: `out/<key>.json` (`[onset_s, midi, velocity, offset_s]`, sorted by onset) and `out/<key>.mid` (same notes, from basic-pitch's own MIDI writer).

## Causal? Latency

Not causal. The model is a fully convolutional CNN on a harmonic CQT and looks at
past and future frames inside each window. Note creation is also non-causal: it
tracks each note forward until energy stays low for 11 frames and keeps only notes
longer than 127.7 ms.

Frame rate: 22050 Hz / 256 hop = 86.13 frames/s (11.6 ms/frame).

Chunking in `inference.py`: window = 43,844 samples (1.988 s), overlap = 30 frames
(7,680 samples), hop = 36,164 samples (1.640 s). From each window's output, 15 frames
(174 ms) are cut at each end.

Latency if run in streaming chunks with these same settings (derived from the
constants above): a note can be reported only when the window that holds its kept
part has fully arrived. A note sounding at the start of a window's kept region
waits about hop + cut = 1.640 + 0.174 = 1.81 s (worst case). A note at the end
waits 0.174 s (best case). Mean is about 1.0 s. Add the minimum note length
(0.128 s) and the compute time. With a smaller hop (more overlap) the lower bound is
about 0.17 s right context + 0.13 s minimum note length = 0.3 s.

## Timing on this Mac (Apple M4, CPU)

20 files, 4019.3 s of audio (67 min). Processing 390.6 s (including mp3 decode and
resampling by librosa). RTF = 0.097. Other heavy jobs ran on the machine at the
same time, so this is a pessimistic value.

## Sanity check (batik__kv279_3__kv279_3, 278 s)

2398 notes, pitches 36-84, onsets 1.30-275.5 s, velocities 24-103. The MIDI has the
same 2398 notes. Compared with Transkun on the same piece: 2284 of 2398 notes have
a same-pitch Transkun onset within 100 ms; median difference -2.3 ms. So there is
no systematic time offset.

## Problems

- `resampy` imports `pkg_resources`: needed `setuptools<81`.
- Default backend selection on macOS prefers CoreML (prints debug lines per window); ONNX is used explicitly.
- scikit-learn version warning from coremltools: harmless.
