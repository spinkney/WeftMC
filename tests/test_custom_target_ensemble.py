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

from weftmc import WeftDiagnosticWarning, sample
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


if __name__ == "__main__":
    unittest.main()
