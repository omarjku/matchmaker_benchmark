# Onsets and Velocities (Fernandez, EUSIPCO 2023) on valid_audio.json

## Source
- Code: github.com/andres-fr/iamusica_demo @ 6f2067ef734a8fba0cdf4db2c106248d1e66ffe3 (2023-09-05), in `src/iamusica_demo`.
  Also cloned for reference (not run): iamusica_training @ 629ff11aceadf01ecc456b1c7f26a104f7e1e571.
- Checkpoint: `src/iamusica_demo/iamusica_demo/assets/OnsetsAndVelocities_2023_03_04_09_53_53.289step=43500_f1=0.9675__0.9480.torch`
  (shipped in the demo repo; trained on MAESTRO v3), sha256 90901ff8c7cb15c76a4da2f4aca643a10295c834ac9e549ee16097d4bbce642d.
- Parameters: 3,127,168.
- Runner: `run_onsvel.py`. Venv: `R/.venv-amt-onsvel` (Python 3.11, torch 2.16.0, torchaudio 2.11.1, pandas, mido, pytz, coloredlogs). Log: `run_log.txt`.

## Licenses
- Code: GPL-3.0 (LICENSE file in both repos is the plain GNU GPL v3 text; GitHub shows NOASSERTION only because it does not parse it).
- Weights: no separate terms. The checkpoint is a file inside the GPL-3.0 demo repo, so treat it as GPL-3.0.
  It was trained on MAESTRO v3 (CC BY-NC-SA 4.0). The author makes no statement on that; a cautious reading is non-commercial use.

## How it was run (as the demo's live-recording loop, `DemoSession.wav_update_callback`)
- Audio: ffmpeg decode, mono, 16 kHz float32 (the demo uses torchaudio load + Resample; no peak normalisation in either).
- Log-mel: the demo's `TorchWavToLogmelDemo` (2048 window, hop 384, 229 mels, 50-8000 Hz).
- Audio arrives in chunks of 4 hops (1536 samples, demo default `AUDIO_RECORDING_NUMHOPS=4`).
- Sliding window `OVIF=(100, 30, 100)`: when 30+100 new frames past the last detected frame exist, run the model on
  230 frames (100 left context, 30 body, 100 right context) and keep onsets in the 30-frame body.
  `PTHRESH=0.75`, `MEL_OFFSET=-12` dB (README-recommended settings). Decoder: the demo's NMS decoder.
- Onset time = frame index x 0.024 s - 0.01 s (the -0.01 s shift is the value used in iamusica_training eval).
  This is the estimated sound time, not the emission time.
- Velocity: model output in [0,1] x 127, rounded, clipped to 1..127. Offset: null (model detects onsets only). MIDI: 0.1 s notes.
- Two deviations from the demo, both causal: 2.4 s (100 frames) of silence is put before the audio, so the first
  2.4 s get detected (the demo blanks them); 3.1 s of silence is put after, so the last chunk is flushed (the demo drops it).

## Causality and latency
- Frame rate: 16000 / 384 = 41.67 fps (0.024 s per frame).
- The CNN is NOT causal and has no finite look-ahead: its SE / context blocks pool over the whole input window.
  Check: changing one mel frame of a 600-frame input changed outputs at all frames (-299 to +299).
  So look-ahead is set only by the window right context, i.e. the run is causal at the window level.
- Algorithmic latency (note sounds -> first reported), with OVIF (100, 30, 100) and 4-hop input chunks:
  last body frame waits 100 + 1 frames, first body frame waits 130 frames + up to 3 hops for chunk alignment
  (30 is not a multiple of 4) = 101..133 frames = 2.42..3.19 s (mean about 2.8 s). Compute time comes on top
  (about 0.45 s per 230-frame window on this Mac, see below). The README's "about 5.5 s" is the full window (230 frames).
- Smaller right context gives lower latency but worse detections (not tested here).

## Speed (Apple M4, 10 cores, CPU, torch default threads)
TIMING_PLACEHOLDER

## Sanity check (batik kv279_3)
- 2943 notes, pitches 31-88 (inside 21-108), onsets 1.31-275.29 s for 278.0 s audio, spread evenly over the piece,
  velocities 19-80 (median 59). MIDI reads back with 2943 note-ons.
- Against batik ground-truth MIDI (2923 notes, same pitch, +-50 ms, greedy match): P 0.975, R 0.982, F1 0.978,
  median onset error -5 ms.

## Problems
- Slow for a "real-time" model: each 30-frame step recomputes a 230-frame window (7.7x redundant work), so RTF is about 0.6.
  It keeps up with real time on this Mac, but with small margin.
- Demo deps are old (PySide2, torch 1.11, conda). Not needed: only `models/` and `__init__.py` are imported; GUI and
  microphone (PyAudio) are skipped. Needed pytz and coloredlogs only because `models/ov.py` imports the package utils.
- Harmless warning from the demo code (non-writable numpy array to torch).
