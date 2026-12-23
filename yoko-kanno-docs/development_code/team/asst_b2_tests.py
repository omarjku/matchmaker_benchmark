"""Short synthetic replays with no performance labels or cached pieces."""
import unittest

import numpy as np

from asst_b2_tracker import predict, rasterize, track


def score(beats, keys):
    return np.array(beats, float), np.array(keys, np.int32), np.arange(len(keys) + 1, dtype=np.int32)


class CausalReplay(unittest.TestCase):
    def test_exact_and_just_late_heard_times_land_on_the_right_frames(self):
        time = 2 / 50 + .146
        heard = np.array([[time, 60], [np.nextafter(time, 1.), 61]])
        act = rasterize(heard, 4)
        np.testing.assert_array_equal(np.argwhere(act), [[2, 39], [3, 40]])
        np.testing.assert_array_equal(rasterize(heard, 3), act[:3])

    def test_exact_four_frame_repeat_does_not_depend_on_time_origin(self):
        s = score([0, .5], [39, 39])
        for gap, expected in [(3, 0), (4, 1)]:
            for start in range(10):
                act = np.zeros((start + gap + 1, 88), np.float32)
                act[[start, -1], 39] = .99
                self.assertEqual(track(act, *s)[-1], expected, (start, gap))

    def test_loud_false_start_can_be_reconsidered(self):
        act = np.zeros((8, 88), np.float32)
        act[0, 60] = .9  # unrelated sound before the first score pitch
        act[2, 40], act[7, 39] = .90, .999
        indices = track(act, *score([0, 1], [39, 40]))
        np.testing.assert_array_equal(indices[[2, 7]], [1, 0])

    def test_silence_and_a_future_attack_give_the_same_complete_prefix(self):
        s = score([-1, 0, 1], [39, 40, 41])
        act = np.zeros((200, 88), np.float32)
        act[150, 39] = .99
        t, b = predict(act, *s)
        before = t < 3.146
        np.testing.assert_array_equal(b[before], -1.)
        self.assertEqual(b[~before][0], 0.)
        short_t, short_b = predict(act[:150], *s)
        np.testing.assert_array_equal(short_t, t[before])
        np.testing.assert_array_equal(short_b, b[before])

    def test_wait_for_evidence_then_advance_even_without_a_tempo(self):
        act = np.zeros((20, 88), np.float32)
        act[5, 39] = .99
        t, b = predict(act, *score([0, 1, 2], [39, 40, 41]))
        np.testing.assert_array_equal(b[t < .246], 0.)
        np.testing.assert_array_equal(b[t >= .246], 1.)

    def test_no_frame_zero_backfill_before_146_ms(self):
        act = np.zeros((1, 88), np.float32)
        act[0, 40] = .99
        t, b = predict(act, *score([-1, 0], [39, 40]))
        self.assertEqual((t[0], b[0]), (0., -1.))
        self.assertEqual(t[b == 0][0], .146)

    def test_short_note_before_a_rest_does_not_skip_the_rest(self):
        s = score([0, 1, 2, 2.25, 8], range(39, 44))
        act = np.zeros((65, 88), np.float32)
        act[[0, 25, 50], [39, 40, 41]] = .99
        t, b = predict(act, *s)
        self.assertEqual(b[np.searchsorted(t, 1.23, side="right") - 1], 2.25)

    def test_future_attack_after_a_rest_cannot_change_a_held_value(self):
        s = score([0, 1, 2, 2.1, 2.2, 2.3, 2.4, 3], range(39, 47))
        act = np.zeros((300, 88), np.float32)
        act[[0, 25, 50], [39, 40, 41]] = .99
        held = []
        for value in (0., .99):
            act[250, 42] = value
            t, b = predict(act, *s)
            held.append(b[np.searchsorted(t, 4., side="right") - 1])
        self.assertEqual(held, [2.1, 2.1])

    def test_unrelated_future_audio_cannot_change_report_times_or_beats(self):
        s = score(np.arange(16) / 4, range(16))
        act = np.zeros((250, 88), np.float32)
        act[np.arange(16) * 7, np.arange(16)] = .95
        t, b = predict(act, *s)
        for cut in (1, 7, 61, 190):
            changed = act.copy()
            changed[cut:] = np.random.default_rng(cut).random(changed[cut:].shape)
            t2, b2 = predict(changed, *s)
            np.testing.assert_array_equal(t, t2)
            past = t < cut / 50 + .146
            np.testing.assert_array_equal(b[past], b2[past])


if __name__ == "__main__":
    unittest.main()
