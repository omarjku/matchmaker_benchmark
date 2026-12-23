"""Causality checks on the live clock. Run directly from experiments/."""
import unittest

import numpy as np

from asst_b3_eval import base, report
from asst_b3_tracker import PARAMS, track


def predict(act, on, pitches, offsets):
    return report(track(act, on, pitches, offsets), on)


def score(keys, step=.25):
    return (np.arange(len(keys)) * step, np.array(keys, np.int32),
            np.arange(len(keys) + 1, dtype=np.int32))


def check_prefix(test, act, s, cuts):
    ks = track(act, *s)
    t, b = predict(act, *s)
    for cut in cuts:
        past = t < cut / 50 + .12
        short = predict(act[:cut], *s)
        changed = act.copy()
        changed[cut:] = np.random.default_rng(cut).random(changed[cut:].shape)
        t2, b2 = predict(changed, *s)
        np.testing.assert_array_equal(track(act[:cut], *s), ks[:cut])
        np.testing.assert_array_equal(track(changed, *s)[:cut], ks[:cut])
        np.testing.assert_array_equal(t, t2)
        np.testing.assert_array_equal(short[0], t[past])
        np.testing.assert_array_equal(short[1], b[past])
        np.testing.assert_array_equal(b2[past], b[past])
        test.assertTrue(np.all(np.isin(b[past], s[0])))


class CausalReplay(unittest.TestCase):
    def test_only_tempo_weight_changed(self):
        self.assertEqual(PARAMS, dict(base.PARAMS, tempo_alpha=.12))
        self.assertEqual(base.PARAMS["tempo_alpha"], .22)

    def test_quiet_repeat_after_two_stretched_intervals(self):
        s = score([21, 23, 25, 26, 28, 30, 30, 30, 30, 30, 30, 32], step=1.)
        frames = np.cumsum([5, 20, 20, 20, 20, 40, 40, 20, 20, 20, 20, 20])
        act = np.zeros((frames[-1] + 12, 88), np.float32)
        act[frames, s[1]] = .95
        act[frames[7], 30] = .15
        self.assertEqual(base.track(act, *s)[frames[7]], 6)
        np.testing.assert_array_equal(track(act, *s)[frames], np.arange(len(frames)))
        check_prefix(self, act, s, [0, 5, 6, 165, 185, 186, 205, 265])

    def test_frame_zero_cannot_change_the_first_120_ms(self):
        act = np.zeros((10, 88), np.float32)
        act[0, 40] = .99
        t, b = predict(act, *score([39, 40]))
        self.assertEqual((t[0], b[0]), (0., 0.))
        self.assertEqual(t[b == .25][0], .12)

    def test_silence_then_fast_run_then_rest_and_restart(self):
        act = np.zeros((420, 88), np.float32)
        act[30 + 5 * np.arange(20), np.arange(20)] = .95
        act[300 + 6 * np.arange(15), np.arange(5, 20)] = .99
        s = score(range(22))
        t, b = predict(act, *s)
        np.testing.assert_array_equal(b[t < .72], 0.)
        check_prefix(self, act, s, [1, 30, 31, 82, 126, 234, 300, 360])


if __name__ == "__main__":
    unittest.main()
