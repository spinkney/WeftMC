"""Ensemble warmup on a custom Python target whose shared variational chart fails the PSIS gate.

When the shared chart fails the gate, the ensemble path fits scout charts from dispersed starts. It
checked those starts with ``backend.evaluate``, which a ``StanTarget`` has and the adapter around a
custom Python target does not, so every non-Gaussian custom target raised AttributeError.
"""
from __future__ import annotations

from types import SimpleNamespace
import unittest
from unittest import mock
import warnings

import numpy as np

from weftmc import WeftDiagnosticWarning, psis_diagnostics, sample
import weftmc.sampler as sampler_module


def _banana(curvature: float, dimension: int = 3):
    """x_1, ..., x_{d-1} ~ N(0, 1) and x_d | x_1 ~ N(curvature * (x_1^2 - 1), 1)."""

    def evaluate(x, *, score=False, strict=True):
        with np.errstate(over="ignore", invalid="ignore"):
            res = x[:, -1] - curvature * (x[:, 0] ** 2 - 1.0)
            lp = -0.5 * np.sum(x[:, :-1] ** 2, axis=1) - 0.5 * res**2
            if not score:
                return lp
            grad = -x.copy()
            grad[:, -1] = -res
            grad[:, 0] = -x[:, 0] + res * 2.0 * curvature * x[:, 0]
            return lp, grad

    return SimpleNamespace(evaluate=evaluate, dimension=dimension)


class CustomTargetEnsembleTests(unittest.TestCase):
    def test_scouts_run_for_a_custom_python_target(self):
        # With curvature 2 no affine chart passes the gate (k_hat 0.48 to 0.54 after the scouts).
        with mock.patch.object(sampler_module, "_prepare_chain", wraps=sampler_module._prepare_chain) as scouts:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", WeftDiagnosticWarning)
                draws, info = sample(_banana(2.0), chains=16, draws=100, seed=7)
        self.assertGreaterEqual(scouts.call_count, 1)
        self.assertTrue(info["ensemble_warmup"])
        self.assertEqual(draws.shape, (16, 100, 3))
        self.assertTrue(np.isfinite(draws).all())
        self.assertIn(info["production_kernel"], ("nuts", "variational_mtm"))
        flat = draws.reshape(-1, 3)
        np.testing.assert_allclose(flat[:, :2].mean(axis=0), 0.0, atol=0.3)
        self.assertGreater(float(flat[:, 0].var()), 0.5)
        self.assertLess(float(flat[:, 0].var()), 1.5)

    def test_gaussian_custom_target_needs_no_scouts(self):
        def evaluate(x, *, score=False, strict=True):
            lp = -0.5 * np.sum(x * x, axis=1)
            return (lp, -x) if score else lp

        with mock.patch.object(sampler_module, "_prepare_chain", wraps=sampler_module._prepare_chain) as scouts:
            draws, info = sample(SimpleNamespace(evaluate=evaluate, dimension=3), chains=16, draws=50, seed=3)
        self.assertEqual(scouts.call_count, 0)
        self.assertTrue(info["ensemble_warmup"])
        self.assertTrue(info["psis_gate"]["passed"])
        self.assertEqual(draws.shape, (16, 50, 3))
        self.assertIsNone(info["health"])
        self.assertLess(info["psis_gate"]["max_weight_ratio"], 3.5)

    def test_scout_start_search_handles_domain_errors_and_counts_scores(self):
        calls = {"score": 0, "domain_errors": 0}

        def evaluate(x, *, score=False, strict=True):
            if score:
                calls["score"] += len(x)
            if np.any(np.abs(x) >= 1.2):
                calls["domain_errors"] += 1
                raise FloatingPointError("outside (-1.2, 1.2)^3 domain")
            u = 6.0 * x
            res = u[:, -1] - 2.5 * (u[:, 0] ** 2 - 1.0)
            barrier = np.sum(np.log(1.44 - x * x), axis=1)
            lp = -0.5 * np.sum(u[:, :-1] ** 2, axis=1) - 0.5 * res**2 + 0.25 * barrier
            if not score:
                return lp
            grad_u = -u.copy()
            grad_u[:, -1] = -res
            grad_u[:, 0] = -u[:, 0] + res * 5.0 * u[:, 0]
            grad_b = -0.5 * x / (1.44 - x * x)
            return lp, 6.0 * grad_u + grad_b

        target = SimpleNamespace(evaluate=evaluate, dimension=3)
        starts = np.zeros((16, 3), dtype=np.float64)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", WeftDiagnosticWarning)
            draws, info = sample(target, starts=starts, chains=16, draws=40, seed=11, ensemble_warmup=True)
        self.assertEqual(draws.shape, (16, 40, 3))
        self.assertTrue(np.isfinite(draws).all())
        self.assertGreaterEqual(calls["domain_errors"], 1)
        self.assertEqual(info["gradient_calls"], calls["score"])

    def test_psis_gate_tracks_weight_tails_and_short_ensemble_thresholds(self):
        rng = np.random.default_rng(19)
        flat_diag = psis_diagnostics(rng.normal(scale=0.05, size=1024))
        self.assertTrue(flat_diag["valid"])
        self.assertGreaterEqual(flat_diag["max_raw_weight_ratio"], 1.0)
        self.assertLess(flat_diag["max_weight_ratio"], 2.0)

        heavy_lw = rng.pareto(1.8, size=1024)
        heavy_diag = psis_diagnostics(np.log(heavy_lw))
        self.assertGreater(heavy_diag["max_raw_weight_ratio"], 20.0)

        def gauss(x, *, score=False, strict=True):
            lp = -0.5 * np.sum(x * x, axis=1)
            return (lp, -x) if score else lp

        target = SimpleNamespace(evaluate=gauss, dimension=4)
        _, short_info = sample(target, chains=16, draws=50, seed=5)
        self.assertAlmostEqual(short_info["psis_gate"]["k_hat_threshold"], 0.45)
        self.assertAlmostEqual(short_info["psis_gate"]["ess_fraction_threshold"], 0.65)

        _, long_info = sample(target, chains=16, draws=300, seed=5)
        self.assertAlmostEqual(long_info["psis_gate"]["k_hat_threshold"], 0.50)
        self.assertAlmostEqual(long_info["psis_gate"]["ess_fraction_threshold"], 0.50)

    def test_mtm_ensemble_recovers_banana_tail_variance_and_warns_when_underbudgeted(self):
        target6 = _banana(0.6, dimension=6)
        var_ratios = []
        cross_ratios = []
        for s in range(1, 13):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", WeftDiagnosticWarning)
                draws, info = sample(target6, chains=80, draws=50, seed=s)
            if info["production_kernel"] == "variational_mtm":
                self.assertIsNone(info["health"])
                self.assertGreaterEqual(info["tries"], 4)
                flat = draws.reshape(-1, 6)
                var_ratios.append(float(flat[:, -1].var(ddof=1)) / 1.72)
                cross_ratios.append(float(np.mean((flat[:, 0] ** 2) * flat[:, -1])) / 1.20)
        self.assertGreaterEqual(len(var_ratios), 4)
        self.assertAlmostEqual(float(np.mean(var_ratios)), 1.0, delta=0.06)
        self.assertAlmostEqual(float(np.mean(cross_ratios)), 1.0, delta=0.12)

        # Forcing MTM with pinned tiny warmup/draws on a heavy-tailed affine chart triggers the weight-tail warning.
        heavy_banana = _banana(4.0, dimension=8)
        with self.assertWarns(WeftDiagnosticWarning) as caught:
            _, forced = sample(
                heavy_banana, chains=16, draws=10, warmup=2, seed=7, kernel="mtm", transport="affine"
            )
        self.assertEqual(forced["production_kernel"], "variational_mtm")
        self.assertIsNotNone(forced["health"])
        self.assertTrue(
            any("importance weight" in msg for msg in forced["health"]["problems"]),
            forced["health"]["problems"],
        )
        self.assertIn("importance weight", str(caught.warning))


if __name__ == "__main__":
    unittest.main()
