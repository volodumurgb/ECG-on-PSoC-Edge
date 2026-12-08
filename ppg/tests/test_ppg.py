"""Synthetic-signal and matcher checks (no dataset needed): python -m unittest discover -s tests"""
import pathlib
import sys
import unittest

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "analysis"))
import common as c  # noqa: E402


def pulses(bpm, seconds=60, noise=0.0, invert=True, offset=5000):
    t = np.arange(int(seconds * c.FS)) / c.FS
    period = 60.0 / bpm
    truth = np.arange(0.5, seconds, period)
    y = sum(np.exp(-0.5 * ((t - p) / 0.09) ** 2) for p in truth)
    y = (-y if invert else y) * 2000 + offset
    y += np.random.default_rng(0).normal(0, noise, len(t))
    return np.rint(y).astype("<i2"), truth


class DetectorTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.exe = c.build_host()

    def check(self, minimum, **kwargs):
        x, truth = pulses(**kwargs)
        det = c.run_c(self.exe, x)
        pairs = c.match(truth, det)
        f1 = c.scores(len(pairs), len(truth), len(det))[2]
        self.assertGreaterEqual(f1, minimum, f"{kwargs}: F1={f1:.3f}")
        self.assertTrue(np.all(np.diff(det) >= 0.25))

    def test_heart_rate_range(self):
        for bpm in (40, 60, 75, 100, 140, 180):
            self.check(0.98, bpm=bpm)

    def test_noise_and_offset(self):
        self.check(0.97, bpm=72, noise=100, offset=25000)

    def test_flat_signal_gives_no_peaks(self):
        self.assertEqual(len(c.run_c(self.exe, np.full(3000, 1234))), 0)

    def test_short_signal_gives_no_peaks(self):
        self.assertEqual(len(c.run_c(self.exe, pulses(60, seconds=5)[0])), 0)

    def test_streaming_output_is_prefix_of_flushed(self):
        x, _ = pulses(80, seconds=33)
        streamed, flushed = c.run_c(self.exe, x, flush=False), c.run_c(self.exe, x)
        np.testing.assert_array_equal(streamed, flushed[:len(streamed)])
        self.assertGreater(len(flushed), len(streamed))

    def test_matches_independent_port(self):
        """neurokit2 re-implements MSPTDfast v2; filtering and merging differ, so compare loosely."""
        x, _ = pulses(90, noise=60)
        ours, theirs = c.run_c(self.exe, x), c.run_offline(x, "msptdfast")
        lag = c.align(theirs, ours)
        pairs = c.match(theirs, ours - lag, tolerance=0.05)
        self.assertGreaterEqual(c.scores(len(pairs), len(theirs), len(ours))[2], 0.97)


class MatcherTest(unittest.TestCase):
    def test_counts_extra_and_missed(self):
        pairs = c.match(np.array([1.0, 2.0, 3.0]), np.array([1.1, 1.12, 3.2]))
        self.assertEqual(pairs, [(0, 0)])

    def test_align_recovers_delay(self):
        ref = np.cumsum(np.random.default_rng(1).uniform(0.7, 1.0, 100))
        self.assertAlmostEqual(c.align(ref, ref + 0.34), 0.34, places=6)


if __name__ == "__main__":
    unittest.main()
