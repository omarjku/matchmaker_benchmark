"""Small causal replays, with no ground truth available to the predictor."""

import unittest

import numpy as np

from team.asst_b_pred import predict


def path(times, beats):
    return dict(t_ev=np.array(times, float), b_ev=np.array(beats, float),
                onsets=np.arange(20.0))


class PredictionTest(unittest.TestCase):
    def test_isolated_jump_and_chord_do_not_move_the_clock(self):
        clean = path([0, .5, 1, 1.5], [0, 1, 2, 3])
        noisy = path([0, .5, 1, 1, 1.02, 1.1, 1.2, 1.5], [0, 1, 2, 2, 2, 2.4, 17, 3])
        ticks, ramp = predict(noisy, "ramp")
        np.testing.assert_allclose(ramp, predict(clean, "ramp")[1])
        np.testing.assert_allclose(ramp[100:150], 2 * (ticks[100:150] + .135))

    def test_step_crosses_the_deadline_and_holds(self):
        c = path([0, .5, 1], [0, 1, 2])
        # Beat 3 is due at 1.5 - .135 s. A 40 ms margin makes 1.33 the first tick.
        _, beats = predict(c, "step", margin=.04)
        np.testing.assert_array_equal(beats[[132, 133, 170]], [2, 3, 3])

    def test_chord_cannot_confirm_a_wrong_jump(self):
        c = path([0, .5, 1, 1.2, 1.2, 1.22, 1.5], [0, 1, 2, 17, 17, 17, 3])
        self.assertAlmostEqual(predict(c, "ramp")[1][125], 2.77)

    def test_clock_recovers_from_a_slow_opening(self):
        c = path([0, 1.25, 1.75, 2.25, 2.75, 3.25, 3.75, 4.25], np.arange(8))
        _, beats = predict(c, "ramp")
        # Back at two beats/s after a drawn-out first beat.
        self.assertAlmostEqual(beats[460], 8, delta=.25)

    def test_score_reporting_handles_both_fast_runs_and_rests(self):
        c = path([0, .5, 1], [0, 1, 2])
        c["onsets"] = np.array([0, 1, 2, 2.2, 2.4, 4])
        _, beats = predict(c)
        self.assertAlmostEqual(beats[106], 2.4)
        self.assertAlmostEqual(beats[185], 4)
        self.assertTrue(np.isin(beats, c["onsets"]).all())

    def test_future_events_cannot_change_past_reports(self):
        short = path([0, .6, 1], [0, 1, 2])
        long = path([0, .6, 1, 1.45, 1.45, 1.9], [0, 1, 2, 8, 3, 4])
        for mode in ("ramp", "step", "nearest"):
            t, b = predict(short, mode)
            mask = t < 1.45
            np.testing.assert_array_equal(b[mask], predict(long, mode)[1][:mask.sum()])
