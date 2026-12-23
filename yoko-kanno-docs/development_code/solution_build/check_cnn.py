import json, sys, numpy as np
from madmom.features.notes import CNNPianoNoteProcessor
import madmom.ml.nn.layers as L
sys.path.insert(0, "."); import piano_cnn as P
audio = json.load(open("../amt/valid_audio.json"))[0]["audio"]
proc = CNNPianoNoteProcessor(); pre, nn = proc.processors
ref_spec = np.asarray(pre(audio), np.float32)
# conv flip check on layer 1 with random input
c1 = nn.processors[0].processors[0].processors[1]
x = np.random.default_rng(0).random((20, 30, 1)).astype(np.float32)
print("conv match:", np.abs(c1.activate(x) - P.conv(x, P.W["c1_w"], P.W["c1_b"])).max())
ref = nn(ref_spec[:600])
mine = P.network(ref_spec[:600])
print("net on madmom spec, max diff:", np.abs(ref - mine).max())
# spectrogram check
from madmom.audio.signal import Signal
sig = np.asarray(Signal(audio, num_channels=1, sample_rate=44100), np.float32) / 32768
pad = np.r_[np.zeros(FR := 2048, np.float32), sig, np.zeros(2048, np.float32)]
frames = [P.spec_frame(pad[t * 882: t * 882 + 4096]) for t in range(300)]
print("spec max diff (frames 0-299 vs madmom 5-304):", np.abs(np.array(frames) - ref_spec[5:305]).max(), "ref spec pad rows equal?", np.allclose(ref_spec[0], ref_spec[4]))
