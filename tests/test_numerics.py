import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from applications.nhefs_analysis import compute_global_sample_weights, fit_adjusted_lasso as empirical_fit
from experiments.design import generate_covariance, generate_one_rep
from tlal.estimators import compute_sample_level_weights, fit_adjusted_lasso


class NumericalChecks(unittest.TestCase):
    def test_large_penalty_preserves_treatment(self):
        x = np.arange(12, dtype=float).reshape(-1, 1)
        treatment = np.tile([0.0, 1.0], 6)
        outcome = 4 + 2 * treatment
        weights = np.linspace(0.5, 1.5, len(outcome))
        for fit in (fit_adjusted_lasso, empirical_fit):
            model = fit(x, treatment, outcome, 100.0, sample_weight=weights)
            np.testing.assert_allclose(model["alpha"], 2, atol=1e-6)
            np.testing.assert_allclose(model["beta"], 0, atol=1e-6)
            rescaled = fit(x, treatment, outcome, 100.0, sample_weight=10 * weights)
            np.testing.assert_allclose(rescaled["alpha"], model["alpha"], atol=1e-7)

    def test_orthogonal_design_matches_soft_threshold_solution(self):
        x = np.tile([-1., 1.], 4).reshape(-1, 1)
        treatment = np.repeat([0., 1.], 4)
        outcome = 3 + 2 * treatment + 1.5 * x[:, 0]
        for fit in (fit_adjusted_lasso, empirical_fit):
            model = fit(x, treatment, outcome, 0.4)
            np.testing.assert_allclose(model["intercept"], 3.0, atol=1e-6)
            np.testing.assert_allclose(model["alpha"], 2.0, atol=1e-6)
            np.testing.assert_allclose(model["beta"], [1.1], atol=1e-6)

    def test_identical_source_weights(self):
        x = np.arange(12, dtype=float).reshape(-1, 1)
        treatment = np.tile([0.0, 1.0], 6)
        outcome = 4 + 2 * treatment + np.sin(x[:, 0])
        domain = (x, treatment, outcome)
        model = fit_adjusted_lasso(*domain, 1.0)
        weights, pi, _ = compute_sample_level_weights(domain, [domain, domain], model, [model, model])
        np.testing.assert_allclose(pi, [0.5, 0.5])
        np.testing.assert_allclose(weights, 0.5)
        empirical, _, _ = compute_global_sample_weights(domain, [("source", domain)], 1.0)
        np.testing.assert_allclose(empirical, 1.0)

    def test_generator_is_seeded(self):
        def generate():
            return generate_one_rep("Case3_mixed", 8, 3, 12, 16, 2, 1, .4,
                                    generate_covariance(8), np.random.default_rng(42))
        target_a, source_a = generate()
        target_b, source_b = generate()
        for a, b in zip([target_a, *source_a], [target_b, *source_b]):
            for aa, bb in zip(a, b):
                np.testing.assert_array_equal(aa, bb)

    def test_historical_summaries(self):
        root = Path(__file__).resolve().parents[1] / "results/historical"
        sim = pd.read_csv(root / "results_kde_sample.csv")
        self.assertEqual(len(sim), 216)
        self.assertFalse(sim.duplicated(["Case", "Ka", "tau", "Method"]).any())
        np.testing.assert_allclose(sim.MSE, sim.Bias**2 + (199 / 200) * sim.SD**2, atol=1e-12)
        results = pd.read_csv(root / "empirical_nhefs_estimates.csv").set_index("method")
        draws = pd.read_csv(root / "empirical_nhefs_bootstrap.csv")
        self.assertFalse(draws.duplicated(["method", "bootstrap_id"]).any())
        grouped = draws.groupby("method").estimate
        np.testing.assert_allclose(grouped.std(), results.loc[grouped.size().index, "bootstrap_se"])
        np.testing.assert_allclose(grouped.quantile(.025), results.loc[grouped.size().index, "ci_low"])
        np.testing.assert_allclose(grouped.quantile(.975), results.loc[grouped.size().index, "ci_high"])
        np.testing.assert_array_equal(grouped.size(), results.loc[grouped.size().index, "bootstrap_B_used"])


if __name__ == "__main__":
    unittest.main()
