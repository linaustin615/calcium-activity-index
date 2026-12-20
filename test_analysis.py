"""Regression tests that run without a model directory or lab recordings."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

import analyze
from examples import examples, scored_examples
from features import measurements, standardize
from score import ActivityIndex, elevation_inputs, slow_trend


class TraceTests(unittest.TestCase):
    def test_percent_dff_uses_own_lower_quartile(self):
        raw = np.arange(1, 241)
        np.testing.assert_allclose(standardize(raw), 100 * (raw - 60.75) / 60.75)

    def test_gain_and_input_integrity(self):
        raw = examples()["Mixed"]
        before = raw.copy()
        a, b = measurements(raw), measurements(7 * raw)
        self.assertEqual(len(a), 29)
        np.testing.assert_allclose(list(a.values()), list(b.values()), atol=1e-10)
        np.testing.assert_array_equal(raw, before)

    def test_dimensions_and_bad_inputs(self):
        for n in (202, 240, 361):
            self.assertEqual(standardize(np.arange(1, n + 1)).shape, (n,))
        for bad in (
            np.arange(201),
            np.arange(362),
            np.ones(240),
            np.arange(-180, 60),
            np.ones((2, 240)),
            np.r_[np.arange(239), np.nan],
            np.r_[np.arange(239), np.inf],
            np.arange(240).astype(complex),
        ):
            with self.subTest(shape=bad.shape), self.assertRaises(ValueError):
                measurements(bad)
        with self.assertRaises(ValueError):
            measurements(np.arange(240), fps=5)

    def test_example_inputs_and_saved_predictions(self):
        rows = list(scored_examples())
        self.assertEqual(len(rows), 4)
        _, background, baseline = rows[0]
        for _, raw, score in rows[1:]:
            self.assertAlmostEqual(np.mean(raw - background), 3)
            self.assertGreater(score, baseline)
        self.assertAlmostEqual(rows[1][2] - baseline, 0.817233587883, places=9)

    def test_changed_signal_cannot_reuse_prediction(self):
        traces = examples()
        traces["Mixed"][42] += 1
        with patch("examples.examples", return_value=traces), self.assertRaises(ValueError):
            list(scored_examples())

    def test_peak_measurements(self):
        values = measurements(examples()["Rapid peaks"])
        self.assertAlmostEqual(values["peak_sum"], 4.218228709881, places=8)
        self.assertAlmostEqual(values["step4"], 1.503565444715, places=8)

    def test_trend_and_two_views(self):
        x = np.linspace(-5, 5, 240)
        trend = slow_trend(x)
        self.assertTrue(np.all(np.diff(trend) >= -1e-8))
        self.assertAlmostEqual(np.median(trend), 0)
        self.assertLess(np.std(x - trend), 0.1)
        inputs, scale = elevation_inputs(standardize(examples()["Mixed"]))
        self.assertEqual(inputs.shape, (49,))
        self.assertTrue(np.isfinite(inputs).all())
        self.assertGreater(scale, 0)

    def test_missing_weights_do_not_return_an_example(self):
        with TemporaryDirectory() as folder, self.assertRaises(FileNotFoundError):
            ActivityIndex(Path(folder))


class BenchmarkTests(unittest.TestCase):
    def test_equal_neuron_weight(self):
        rows = [dict.fromkeys(("area", "original", "v1"), value) for value in (0, 1)]
        rows[0]["pairs"], rows[1]["pairs"] = 1, 25
        self.assertEqual(analyze.mean_order(rows)["v1"], 0.5)

    def test_electrical_order_and_group_resampling(self):
        rows = analyze.read_table("paired_order.csv")
        self.assertEqual(len(rows), 132)
        self.assertEqual(sum(int(r["pairs"]) for r in rows), 1537)
        self.assertEqual(len({r["source_group"] for r in rows}), 29)
        self.assertEqual(sum(r["cell_type"] == "interneuron" for r in rows), 15)
        rates = analyze.mean_order(rows)
        self.assertAlmostEqual(rates["v1"] - rates["original"], 0.014177838155)
        np.testing.assert_allclose(
            analyze.bootstrap_gap(rows), [-0.015907995, 0.048679837], atol=1e-8
        )

    def test_controls_and_selection(self):
        old, nested, fallback, folds = analyze.selection()
        self.assertEqual((fallback, folds), (6, 25))
        self.assertAlmostEqual(old, 0.813615, places=6)
        self.assertAlmostEqual(nested, 0.813098, places=5)
        rates = analyze.controls()
        np.testing.assert_allclose(
            [rates[k] for k in ("random", "shuffled", "v1")],
            [0.487476, 0.739204, 0.827496],
            atol=1e-6,
        )

    def test_paired_signal_checks(self):
        totals = analyze.signal_checks()
        np.testing.assert_array_equal(totals["Sustained rise"], [1320, 289, 1129])
        for name in analyze.SHAPES:
            self.assertEqual(totals[name][0], 1320)
        n, _, wins = totals[analyze.DRIFT]
        self.assertAlmostEqual(wins / n, 0.501550364)

    def test_repeated_draw_fails(self):
        rows = analyze.read_table("signal_checks.csv")
        with (
            patch("analyze.read_table", return_value=rows + rows[:1]),
            self.assertRaises(ValueError),
        ):
            analyze.signal_checks()


if __name__ == "__main__":
    unittest.main()
