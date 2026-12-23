"""Score-informed piano follower for audio input.

1. Listening: a piano onset CNN (weights from madmom's CNNPianoNoteProcessor, run in plain numpy)
   turns each 20 ms audio frame into 88 note-onset probabilities. It needs 5 frames of
   look-ahead, so each frame is known 120 ms after it happens on the benchmark clock.
2. Tracking: a causal Viterbi search over the score's onset events scores how well the
   expected notes of each event explain the onset probabilities (si_online.py).
3. Reporting: between events, predict ahead with the local tempo and report the next
   score onset once it is due (limits the delay the listening stage adds).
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
LEAD, MARGIN, H_CAP, S_HOLD, WINDOW = 0.065, 0.03, 0.15, 0.08, 3.0  # tuned on dev fold A (team/lead120.py)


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
        self.state = S.new_state(len(self.on))
        self.frame = 0
        self.b = float(self.on[0])  # matched score beat
        self.t_change = 0.0
        self.events = [(0.0, self.b)]  # (time, beat) at each position change

    def step(self, features):
        if features is not None:
            k = S.si_hmm_step(features[None, :], self.frame, *self.state,
                              self.on, self.pitches, self.offsets, **S.DEFAULT_PARAMS)[0]
            self.frame += 1
            b = float(self.on[k])
            if b != self.b:
                self.b, self.t_change = b, self.current_perf_time
                self.events.append((self.t_change, b))
        index = int(np.searchsorted(self.score_positions, self.b, side="right")) - 1
        self.current_index = int(np.clip(index, 0, len(self.score_positions) - 1))

    def get_current_position(self):
        t = self.current_perf_time
        while len(self.events) > 1 and self.events[0][0] < t - WINDOW:
            self.events.pop(0)  # keep the first change inside the window (or the current one)
        t0, b0 = self.events[0]
        dt = t - t0
        tempo = min(max((self.b - b0) / dt, 0.0), 8.0) if dt > 0.5 else 0.0
        p = self.b + tempo * min(LEAD + t - self.t_change, H_CAP)
        on = self.on
        i = min(np.searchsorted(on, p - MARGIN, side="left"), len(on) - 1)
        pred = max(self.b, on[i])
        if t - self.t_change >= S_HOLD:
            j = min(np.searchsorted(on, self.b, side="right"), len(on) - 1)
            pred = max(pred, on[j])
        return float(pred)


register_method(
    "yoko-kanno-audio",
    input_type="audio",
    build_processor=lambda mm: PianoOnsetProcessor(),
    build_follower=lambda mm: ScoreInformedFollower(
        score_positions=mm.score_positions, part=mm.score_part, queue=mm.stream.queue,
        reference_features=mm.reference_features),
    default_kwargs={"sample_rate": 44100, "hop_length": HOP},
)
