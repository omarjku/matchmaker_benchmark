"""Export madmom piano-note CNN weights + filterbank to a plain .npz (run with the madmom venv)."""
import numpy as np
from madmom.features.notes import CNNPianoNoteProcessor
from madmom.audio.filters import LogarithmicFilterbank
from madmom.audio.stft import fft_frequencies

p = CNNPianoNoteProcessor(); pre, nn = p.processors
seq = nn.processors[0].processors[0]
bn, c1, c2, c3, heads = seq.processors[:5]
out = {"bn_mean": bn.mean, "bn_inv_std": bn.inv_std, "bn_gamma": bn.gamma, "bn_beta": bn.beta}
for i, c in enumerate((c1, c2, c3), 1):
    out[f"c{i}_w"], out[f"c{i}_b"] = c.weights, c.bias
for h, hs in enumerate(heads.processors):
    conv, _, _, ff = hs.processors
    out[f"h{h}_cw"], out[f"h{h}_cb"], out[f"h{h}_fw"], out[f"h{h}_fb"] = conv.weights, conv.bias, ff.weights, ff.bias
fb = LogarithmicFilterbank(fft_frequencies(2048, 44100), num_bands=24, fmin=30, fmax=10000, fref=440.0, norm_filters=True, unique_filters=True)
out["filterbank"] = np.asarray(fb)
np.savez_compressed("piano_cnn.npz", **{k: np.asarray(v, np.float32) for k, v in out.items()})
print({k: np.shape(v) for k, v in out.items()})
