"""Score-informed piano follower for audio input.

1. Listening: a piano onset CNN (weights from madmom's CNNPianoNoteProcessor, run in plain numpy)
   turns each 20 ms audio frame into 88 note-onset probabilities. It needs 5 frames of
   look-ahead, so each frame is known 120 ms after it happens on the benchmark clock.
2. Tracking: a causal Viterbi search over the score's onset events scores how well the
   expected notes of each event explain the onset probabilities (si_online.py).
3. Reporting: project the 3 s tempo ahead (lead 0.10 s, cap 0.30 s) and report the nearest
   score onset, at least the next one after a match (limits the delay the listening stage adds).
"""
import sys
from pathlib import Path

import numpy as np
from matchmaker import register_method
from matchmaker.base import OnlineAlignment
from matchmaker.features.processor import Processor

sys.path.insert(0, str(Path(__file__).parent))
import piano_cnn as P  # noqa: E402
import si_online as S  # noqa: E402

FPS = 50
HOP = P.HOP  # 882 samples at 44.1 kHz
LEAD, CAP, WINDOW = 0.10, 0.30, 3.0  # tuned on dev fold A at 120 ms (team/asst_b120.py)
PARAMS = dict(S.DEFAULT_PARAMS, min_rep_dt=3.5 / FPS, pi_prior=0.075, lam_fast=5.0)  # Assistant B review


class PianoOnsetProcessor(Processor):
    """Audio hop -> onset probabilities (88,) of the newest frame the CNN can finish, or None."""

    n_fft = 4096  # makes the stream pass whole windows; only the newest hop is used

    def __init__(self):
        self.reset()

    def reset(self):
        self.audio = np.zeros(P.FRAME // 2, np.float32)  # madmom pads 2048 zeros before t=0
        self.specs = []  # spectrogram frames computed so far
        self.next_spec = 0

    def __call__(self, data):
        chunk, perf_time = data
        x = np.asarray(chunk, np.float32)
        if x.ndim > 1:
            x = x.mean(axis=1)
        self.audio = np.concatenate([self.audio, x[-HOP:]])
        # spectrogram frame c is centred on sample c*HOP and needs samples up to c*HOP + 2048
        while (self.next_spec * HOP + P.FRAME) <= len(self.audio):
            s = self.next_spec * HOP
            self.specs.append(P.spec_frame(self.audio[s:s + P.FRAME]))
            self.next_spec += 1
        # network output for frame g needs spectrogram frames g-5 .. g+5 (first frame repeated as padding)
        g = len(self.specs) - 6
        if g < 0:
            return None, perf_time
        idx = np.clip(np.arange(g - 5, g + 6), 0, None)
        win = np.stack([self.specs[i] for i in idx])
        return P.network(win)[0, :, 1].astype(np.float32), perf_time


def score_events(part):
    na = part.note_array()
    on, inv = np.unique(na["onset_beat"].astype(float), return_inverse=True)
    lists, offsets = [], np.zeros(len(on) + 1, np.int32)
    for i in range(len(on)):
        ps = np.unique(na["pitch"][inv == i].astype(int) - 21)
        ps = ps[(ps >= 0) & (ps < 88)].astype(np.int32)
        lists.append(ps)
        offsets[i + 1] = offsets[i] + len(ps)
    return on, np.concatenate(lists) if lists else np.zeros(0, np.int32), offsets


class ScoreInformedFollower(OnlineAlignment):
    def __init__(self, score_positions, part, queue=None, **kwargs):
        super().__init__(score_positions=score_positions, queue=queue, **kwargs)
        self.on, self.pitches, self.offsets = score_events(part)
        self.mid = (self.on[1:] + self.on[:-1]) / 2
        self.state = S.new_state(len(self.on))
        self.frame = 0
        self.k = -1  # matched score event; -1 until the first real match
        self.events = []  # (time, event index) at each change

    def step(self, features):
        if features is not None:
            if self.k < 0:
                self.state[-1][1] = 1  # keep state zero out of the active range until a real match
            k = S.si_hmm_step(features[None, :], self.frame, *self.state,
                              self.on, self.pitches, self.offsets, **PARAMS)[0]
            if self.k < 0:
                best = int(self.state[-1][0])
                k = best - 1 if best > 0 else -1
            self.frame += 1
            if k >= 0 and k != self.k:
                self.k = int(k)
                self.events.append((self.current_perf_time, self.k))
        b = self.on[max(self.k, 0)]
        index = int(np.searchsorted(self.score_positions, b, side="right")) - 1
        self.current_index = int(np.clip(index, 0, len(self.score_positions) - 1))

    def get_current_position(self):
        if self.k < 0:
            return float(self.on[0])
        t = self.current_perf_time
        t_last = self.events[-1][0]
        t0, k0 = next(e for e in self.events if e[0] >= t - WINDOW - 1e-9) if t_last >= t - WINDOW - 1e-9 else self.events[-1]
        span = t - t0
        tempo = min(max((self.on[self.k] - self.on[k0]) / span, 0.0), 8.0) if span > 0.5 else 0.0
        phase = self.on[self.k] + tempo * min(LEAD + t - t_last, CAP)
        i = max(int(np.searchsorted(self.mid, phase)), self.k + 1)  # nearest onset, at least the next one
        return float(self.on[min(i, len(self.on) - 1)])


register_method(
    "yoko-kanno-audio",
    input_type="audio",
    build_processor=lambda mm: PianoOnsetProcessor(),
    build_follower=lambda mm: ScoreInformedFollower(
        score_positions=mm.score_positions, part=mm.score_part, queue=mm.stream.queue,
        reference_features=mm.reference_features),
    default_kwargs={"sample_rate": 44100, "hop_length": HOP},
)
