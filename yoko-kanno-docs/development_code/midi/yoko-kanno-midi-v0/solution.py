"""Direct MIDI v0 baseline ported from yoko-kanno-audio-v6 (si_online.py + asst_c_online.py).

Feeds exact MIDI note-on events into the unchanged v6 SI-HMM Viterbi tracker +
Smith-Waterman relocaliser (si_online.py), with exact event timestamps in seconds
(no CNN, no 20 ms frame quantization, no detection delay) and reports the matched
score onset beat directly (no +1-event audio-lag lookahead).

Mode toggle via env MIDI_V0_MODE (default "exact_raw"):
  - "exact_raw": feed one-hot (88,) per note-on at exact perf_time, report on[k]
  - "chord_win": not here (kept pure v0 baseline)
  - "rep_v6":    report verbatim v6 Report2Online(lead=0.105) at 50 Hz ticks up to perf_time
  - "rep_l0":    report Report2Online(lead=0.0, hor_offset=None) clamped at k+0
"""
import os
import sys
from pathlib import Path

import numpy as np
from matchmaker import register_method
from matchmaker.base import OnlineAlignment
from matchmaker.features.midi import PitchProcessor

V6_DIR = Path(__file__).resolve().parents[3] / "code" / "matchmaker_benchmark" / "submissions" / "yoko-kanno-audio-v6"
sys.path.insert(0, str(V6_DIR))
import si_online as S  # noqa: E402
from asst_c_online import Report2Online  # noqa: E402

PARAMS = S.PARAMS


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


class ScoreInformedMidiV0(OnlineAlignment):
    def __init__(self, score_positions, part, queue=None, **kwargs):
        super().__init__(score_positions=score_positions, queue=queue, **kwargs)
        self.on, self.pitches, self.offsets = score_events(part)
        if len(self.on) == 0:
            raise ValueError("score has no note onsets")
        self.state = S.new_state(len(self.on), init_tempo=PARAMS["init_tempo"])
        self.t0 = None
        self.frame = 0
        self.k = -1
        self.mode = os.environ.get("MIDI_V0_MODE", "exact_raw")
        self.rep = Report2Online(self.on, w_geom=0.65, geom_tau=2.5) if self.mode == "rep_v6" else None

    def _advance_frames(self, target_frame):
        # For rep_v6 compatibility only: push held k for elapsed 20 ms ticks
        zeros = np.zeros((1, 88), dtype=np.float32)
        while self.frame < target_frame:
            if self.k < 0:
                self.state[-1][1] = 1
            k = S.si_hmm_step(zeros, self.frame, *self.state,
                              self.on, self.pitches, self.offsets, **PARAMS)[0]
            if self.k < 0:
                best = int(self.state[-1][0])
                k = best - 1 if best > 0 else -1
            self.frame += 1
            if self.rep is not None:
                self.rep.push(int(k) if k >= 0 else -1)
            if k >= 0:
                self.k = int(k)

    def step(self, features):
        t = float(self.current_perf_time)
        if self.t0 is None:
            self.t0 = t
        f = max(self.frame, int(round((t - self.t0) * S.FPS)))
        if self.mode == "rep_v6":
            self._advance_frames(f)
        else:
            # No empty-frame padding needed: feed exact frame index from elapsed time
            # so t_now = (f0 + 0) / FPS matches the real MIDI timestamp to 20 ms.
            # (v0 keeps si_online.py 100% unmodified!)
            self.frame = f

        act = np.zeros((1, 88), dtype=np.float32)
        for p in np.atleast_1d(features):
            idx = int(p) - 21
            if 0 <= idx < 88:
                act[0, idx] = 1.0

        if act.any():
            if self.k < 0:
                self.state[-1][1] = 1
            k = S.si_hmm_step(act, self.frame, *self.state,
                              self.on, self.pitches, self.offsets, **PARAMS)[0]
            if self.k < 0:
                best = int(self.state[-1][0])
                k = best - 1 if best > 0 else -1
            self.frame += 1
            if self.rep is not None:
                self.rep.push(int(k) if k >= 0 else -1)
            if k >= 0 and k != self.k:
                self.k = int(k)

        b = self.on[max(self.k, 0)]
        index = int(np.searchsorted(self.score_positions, b, side="right")) - 1
        self.current_index = int(np.clip(index, 0, len(self.score_positions) - 1))

    def is_still_following(self):
        return len(self.on) == 1 or super().is_still_following()

    def get_current_position(self):
        if self.k < 0:
            return float(self.on[0])
        if self.rep is not None:
            return float(self.rep.position())
        return float(self.on[self.k])


register_method(
    "yoko-kanno-midi-v0",
    input_type="midi",
    build_processor=lambda mm: PitchProcessor(piano_range=False, return_pitch_list=True),
    build_follower=lambda mm: ScoreInformedMidiV0(
        score_positions=mm.score_positions, part=mm.score_part, queue=mm.stream.queue,
    ),
    default_kwargs={"polling_period": None},
)
