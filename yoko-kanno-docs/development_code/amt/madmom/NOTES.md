# madmom piano transcription (CNN, Kelz/Böck/Widmer ICASSP 2019)

## What ran
- Code: madmom git master 27f032e (2024-08-25), installed from `src/madmom` into `../../../.venv-amt-madmom` (Python 3.11, numpy 2.4.6, opencv-python-headless for fast conv).
- Model: `madmom.features.notes.CNNPianoNoteProcessor`, weights `madmom/models/notes/2019/notes_cnn.pkl` (models submodule 7e3dc1b). Same model as madmom's `PianoTranscriptor` program.
- Input features: mono 44.1 kHz, frame 4096, hop 882 (50 fps), log-filtered spectrogram (24 bands/oct, 30 Hz-10 kHz).
- Output per frame: (88 pitches × 3) = [note sounding, onset, offset] probabilities.
- Parameters: 326,398 (one network; conv 3x3, 1x35, 7x1, then 3 heads conv 3x3 + dense 1060->88).
- Not used: `RNNPianoNoteProcessor` (2013). It is a bidirectional RNN, so it needs the whole file (not causal).

## Two decodings (same CNN activations)
- `out/` (MAIN, causal): per pitch, note onset = rising edge of onset prob >= 0.5; offset = first later frame where sounding prob < 0.5 (or next onset of same pitch). Uses no future frames. Code: `run.py:causal_notes`. Velocity = null.
- `out_adsr/` (offline reference): madmom `ADSRNoteTrackingProcessor` (per-pitch ADSR HMM, Viterbi over the full file). Not causal. This is the published decoding.
- Times = frame index / 50. madmom frames are centred, so the time is when the note sounds in the audio, not when it is emitted. Resolution 20 ms.

## Causality and latency
- CNN is not strictly causal but has a fixed, finite lookahead. Time-axis kernel sizes 3,1,7,3 ('valid') -> receptive field 11 frames = t-5..t+5 (madmom pads 5 frames at each end, `_cnn_pad`). Future context = 5 frames × 20 ms = 100 ms.
- The STFT frame for frame t is centred on t and spans ±2048 samples = ±46.4 ms.
- Algorithmic latency = 100 + 46.4 = ~146 ms after the note sounds before the model can report it (+ 0 for the causal decoder).
- Checked by experiment: zero the audio after 10.00 s; first changed output frame is at 9.86 s (frame-quantised 140 ms).
- Streaming mode (not implemented): keep a ring buffer of audio; every 882 samples compute one spectrogram frame; keep the last 11 frames; run the CNN on that 11-frame window (gives one output frame for t-5); feed that frame to the rising-edge decoder. The ADSR Viterbi has no online form in madmom (would need forward filtering / fixed-lag smoothing).

## Speed (this Mac, arm64 CPU, one process)
- 20 files, 4019 s (67 min) of audio. CNN 511.5 s + causal decode 0.4 s -> RTF 0.127 (audio decode by ffmpeg and ADSR decoding not counted; whole script wall time 538 s).
- Without opencv, madmom falls back to scipy conv: ~5-6x slower (RTF ~0.9). Outputs equal to 7e-7.

## Licenses
- Code: BSD 2-clause style (JKU / OFAI), see `src/madmom/LICENSE`.
- Model weights: CC BY-NC-SA 4.0 (non-commercial; commercial use needs contact with G. Widmer, JKU).

## Sanity check
- `asap__Prelude_bwv_862__Song04M` (75.2 s): 813 notes, pitches 36-87, onsets 1.06-72.84 s.
- `batik__kv279_3__kv279_3` (278.0 s): 2851 notes, pitches 29-88, onsets 1.28-275.26 s.
- All 20 json + mid in `out/` and `out_adsr/`. Per-file timing in `timing.json`, log in `run.log`.

## Problems
- Causal decoder gives 35,499 notes vs 29,826 for ADSR (+19%); 299 of them are same-pitch re-onsets within 100 ms (flicker). The rest are likely short or weak notes that the ADSR HMM rejects (not checked). No accuracy check against ground truth was done.
- No velocity output from this model.
- PyPI madmom 0.16 not tried; git master builds and runs with numpy 2.4.
