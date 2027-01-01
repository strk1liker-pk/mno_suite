import unittest

from experiments.generalization.run_lift_layout_consistent import FAMILIES, METRICS, aggregate_trials


class LayoutAggregationTests(unittest.TestCase):
    def trials(self):
        return [
            {"family": family, "seed": seed,
             **{f"{metric}_mean": value for metric in METRICS},
             **{f"{metric}_std_within_test": 999 for metric in METRICS}}
            for family in FAMILIES
            for seed, value in [(1, 0.001), (2, 0.003), (3, 0.005)]
        ]

    def test_sample_sd_and_plot_units(self):
        aggregates, plot = aggregate_trials(self.trials(), [1, 2, 3])
        for row in aggregates:
            self.assertAlmostEqual(row["RMSE_mean"], 0.003)
            self.assertAlmostEqual(row["RMSE_std"], 0.002)
        self.assertEqual(plot["labels"], ["Sobol", "Random", "Uniform"])
        self.assertAlmostEqual(plot["Grad-RMSE"]["std"][0], 2.0)
        self.assertAlmostEqual(plot["SSIM"]["std"][0], 0.002)

    def test_missing_trial_rejected(self):
        with self.assertRaises(ValueError):
            aggregate_trials(self.trials()[:-1], [1, 2, 3])

    def test_duplicate_seeds_rejected(self):
        with self.assertRaises(ValueError):
            aggregate_trials(self.trials(), [1, 1, 2])

    def test_nonfinite_rejected(self):
        rows = self.trials()
        rows[0]["RMSE_mean"] = float("nan")
        with self.assertRaises(ValueError):
            aggregate_trials(rows, [1, 2, 3])


if __name__ == "__main__":
    unittest.main()
