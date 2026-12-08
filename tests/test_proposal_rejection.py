"""Multiple-try Metropolis proposals that land where the target has no finite log density.

The proposal mixture gives 7% of its mass to a radial Student-t with 6 degrees of freedom, so a few
proposals in every ten thousand land many scales out. Wherever the target is zero, overflows or
throws there, the latent evaluator returns NaN. Such a proposal carries zero weight; it used to
abort the run.
"""
from __future__ import annotations

from types import SimpleNamespace
import unittest
import warnings

import numpy as np

from weftmc import SampleResult, WeftDiagnosticWarning, sample
from weftmc.diagnostics import MAX_REJECTED_PROPOSAL_FRACTION, format_trajectory_health, proposal_health
from weftmc.sampler import _proposal_log_ratios, _sampler_health

STARTS = np.array([[0.5, -0.2, 0.1], [-1.0, 0.3, 0.8], [0.2, 1.1, -0.6], [-0.3, -0.9, 0.4]])


def _ball_normal(radius: float):
    """Standard normal in three dimensions with zero density outside a ball."""

    def evaluate(x, *, score=False, strict=True):
        r_sq = np.einsum("ij,ij->i", x, x)
        inside = r_sq < radius * radius
        lp = np.where(inside, -0.5 * r_sq, -np.inf)
        if not score:
            return lp
        return lp, np.where(inside[:, None], -x, 0.0)

    return SimpleNamespace(evaluate=evaluate)


class ProposalRejectionTests(unittest.TestCase):
    def test_undefined_densities_become_zero_weights(self):
        lp = np.array([-1.0, np.nan, -np.inf, 0.5])
        logq = np.array([-2.0, -3.0, -4.0, -5.0])
        ratios, rejected = _proposal_log_ratios(lp, logq)
        self.assertEqual(rejected, 2)
        np.testing.assert_array_equal(ratios, [1.0, -np.inf, -np.inf, 5.5])
        clean, none_rejected = _proposal_log_ratios(lp[[0, 3]], logq[[0, 3]])
        self.assertEqual(none_rejected, 0)
        np.testing.assert_array_equal(clean, [1.0, 5.5])
        # An infinite density, or a proposal the mixture cannot score, is still an error.
        with self.assertRaises(FloatingPointError):
            _proposal_log_ratios(np.array([0.0, np.inf]), logq[:2])
        with self.assertRaises(FloatingPointError):
            _proposal_log_ratios(lp[:2], np.array([-2.0, np.nan]))

    def test_health_record_for_rejected_proposals(self):
        self.assertIsNone(proposal_health(50_000, 0))
        self.assertIsNone(proposal_health(None, None))
        few = proposal_health(50_048, 14, chains=4)
        self.assertEqual((few["kernel"], few["chains"], few["rejected_proposals"]), ("variational_mtm", 4, 14))
        self.assertLess(few["rejected_fraction"], MAX_REJECTED_PROPOSAL_FRACTION)
        self.assertEqual(few["problems"], [])
        self.assertEqual(format_trajectory_health(few), "rejected_proposals=14 of 50048")
        many = proposal_health(50_048, 122, chains=4)
        self.assertEqual(len(many["problems"]), 1)
        self.assertIn("122 of 50048 proposals (0.24%)", many["problems"][0])

        info = {"production_kernel": "variational_mtm", "chains": 4, "proposals": 50_048, "rejected_proposals": 14}
        self.assertEqual(_sampler_health(info), few)
        self.assertIsNone(_sampler_health({**info, "rejected_proposals": 0}))
        draws = np.random.default_rng(3).normal(size=(4, 100, 3))
        fit = SampleResult(
            draws=draws, unconstrained=draws, wall_seconds=1.0,
            diagnostics={**info, "warmup": 64, "gradient_calls": 9, "health": _sampler_health(info)},
        )
        self.assertIn("Health: rejected_proposals=14 of 50048", fit.summary())
        self.assertNotIn("WARNING", fit.summary())

    def test_zero_density_proposals_are_rejected_not_fatal(self):
        # Beyond 7.5 standard deviations the target is zero. A handful of the 50,048 proposals land
        # there (14 to 21 over three seeds), each of which raised FloatingPointError before.
        with warnings.catch_warnings():
            warnings.simplefilter("error", WeftDiagnosticWarning)
            draws, info = sample(_ball_normal(7.5), STARTS, draws=1500, warmup=64, seed=5, kernel="mtm")
        self.assertEqual(info["production_kernel"], "variational_mtm")
        self.assertEqual(info["proposals"], 4 * (64 + 1500) * info["tries"])
        self.assertGreater(info["rejected_proposals"], 0)
        self.assertLess(info["rejected_proposals"] / info["proposals"], MAX_REJECTED_PROPOSAL_FRACTION)
        self.assertEqual(info["health"]["rejected_proposals"], info["rejected_proposals"])
        self.assertEqual(info["health"]["problems"], [])
        flat = draws.reshape(-1, 3)
        self.assertTrue(np.isfinite(flat).all())
        self.assertLess(float(np.linalg.norm(flat, axis=1).max()), 7.5)
        # The truncation removes 1e-12 of the mass, so the moments are those of the standard normal.
        np.testing.assert_allclose(flat.mean(axis=0), 0.0, atol=0.08)
        np.testing.assert_allclose(flat.var(axis=0), 1.0, atol=0.12)

        # Where every proposal evaluates, nothing is reported and the record stays empty.
        _, wide = sample(_ball_normal(1e3), STARTS, draws=300, warmup=64, seed=5, kernel="mtm")
        self.assertEqual(wide["rejected_proposals"], 0)
        self.assertIsNone(wide["health"])

    def test_frequent_rejections_are_reported(self):
        # At 5 standard deviations 0.24 to 0.30% of proposals land outside, above what a proposal that
        # passed the PSIS gate can produce. The run completes and says so.
        with self.assertWarns(WeftDiagnosticWarning) as caught:
            draws, info = sample(_ball_normal(5.0), STARTS, draws=1500, warmup=64, seed=5, kernel="mtm")
        self.assertIn("had no finite log density and were rejected", str(caught.warning))
        self.assertGreater(info["rejected_proposals"] / info["proposals"], MAX_REJECTED_PROPOSAL_FRACTION)
        self.assertEqual(len(info["health"]["problems"]), 1)
        self.assertFalse(info["psis_gate"]["passed"])           # kernel="mtm" bypassed a failed gate
        flat = draws.reshape(-1, 3)
        self.assertLess(float(np.linalg.norm(flat, axis=1).max()), 5.0)
        np.testing.assert_allclose(flat.mean(axis=0), 0.0, atol=0.08)
        np.testing.assert_allclose(flat.var(axis=0), 1.0, atol=0.12)

        # kernel="auto" on the same target: the gate sees the failures and routes to NUTS, as before.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", WeftDiagnosticWarning)
            _, auto = sample(_ball_normal(5.0), STARTS, draws=200, warmup=100, seed=5)
        self.assertFalse(auto["psis_gate"]["passed"])
        self.assertNotEqual(auto["production_kernel"], "variational_mtm")
        self.assertIsNone(auto["proposals"])


if __name__ == "__main__":
    unittest.main()
