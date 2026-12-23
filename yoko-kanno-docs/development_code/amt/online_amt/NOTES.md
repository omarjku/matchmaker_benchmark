# online_amt (Jeong/Kwon/Nam, KAIST) on 20 validation recordings

- Repo: github.com/jdasam/online_amt, commit ad12550909a1d86f699097d11885f427054a5ac2 (2025-11-03), in src/.
- Checkpoint: model-180000.pt (170.5 MB), the repo's own Git-LFS object. Fetched from
  https://media.githubusercontent.com/media/jdasam/online_amt/master/model-180000.pt and saved in ckpt/.
  Its sha256 (54ab4907…35e3a0) matches the LFS pointer. The README also links a Google Drive copy; I did not use it.
  The model was trained on MAESTRO v2.0.0. Config: conv complexity 64, LSTM complexity 32.
- Licenses: the code is MIT (LICENSE, (c) 2025 Dasaem Jeong). The weights have no separate license.
  They ship inside the MIT repo, so MIT presumably covers them. The training data (MAESTRO) is CC BY-NC-SA 4.0.
- Parameters: 13,421,314.
- Causal: yes. I used the repo's `OnlineTranscriber` (transcribe.py) as is. It takes 512 samples at a time and keeps
  rolling mel/CNN buffers and the LSTM state. The LSTM is unidirectional and autoregressive. No future audio
  is used beyond the model's fixed lookahead.
- Hop/frame rate: 16 kHz, hop 512 = 32 ms (31.25 frames/s). The STFT window is 2048 samples.
- Algorithmic latency: 0.16 s (5 hops). How I derived it: the newest STFT window, [n-2048, n), is centred at n-1024
  (2 hops). The 3 time-unpadded 3x3 convs need 3 more frames of right context. So the frame decoded at sample n
  describes time n-2560 samples. Onsets are reported at that frame time (n-2560)/16000, not at emission time.
  Reporting also has 32 ms granularity. I checked this on batik kv279_3 against the ground-truth MIDI.
  2841 of 2862 predicted notes fell within 150 ms of a same-pitch GT onset. The median error was -9 ms
  (IQR -17 to 0 ms).
- Output: out/<key>.json {"notes": [[onset_s, midi, null, offset_s], ...]} and out/<key>.mid.
  Velocity is null because the model predicts none; the MIDI uses velocity 64. Offsets come from the model's
  offset state or from a re-onset.
- Time: 4019 s of audio in 711.5 s of processing, RTF 0.177. CPU, 1 torch thread, Apple M4.
  The RTF per file ranged from 0.11 to 0.48. The first 6 files were slower, probably because of other load.
  Decoding the mp3 is not included in this time.
- Run: `../../../.venv-amt-onlineamt/bin/python run.py [key ...]` (venv: Python 3.10, torch 2.14.1,
  librosa 0.9.2, numpy 1.23.5, setuptools<70, mido).

## Problems
- git-lfs is not installed, so `git clone` could not check out the files. I fetched the LFS object over HTTPS instead.
- The code needs old librosa (it calls mel()/pad_center() positionally) and pkg_resources. That is why the venv pins
  librosa 0.9.2 and setuptools<70. torch.load uses weights_only=True; this works.
- The repo has a silence gate: if the buffer's peak-to-peak stays under 0.05 for more than 100 frames (3.2 s), it outputs
  nothing and freezes its state until sound returns. I kept this because it is part of the repo's streaming behaviour.
- transcribe.py contains a no-op line (`self.model.acoustic_model.cnn[i]`). It is harmless.
