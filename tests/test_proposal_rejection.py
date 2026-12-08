"""Multiple-try Metropolis proposals that land where the target has no finite log density.

The proposal mixture gives 7% of its mass to a radial Student-t with 6 degrees of freedom, so a few
proposals in every ten thousand land many scales out. A proposal where the target is zero (-inf) or
could not be evaluated (an error, a NaN) carries zero weight; either used to abort the run. A target
that returns +inf still stops it. The native latent evaluators report the three cases apart, and
tests/fixtures/density_modes.stan produces each of them outside |x| < 4.
"""
from __future__ import annotations

from types import SimpleNamespace
import unittest
import warnings

import numpy as np

from tests.stan_models import compiled_fixture
from weftmc import PythonTargetAdapter, SampleResult, StanTarget, WeftDiagnosticWarning, sample, sample_stan
from weftmc.bridge import load_kernel
from weftmc.diagnostics import MAX_REJECTED_PROPOSAL_FRACTION, format_trajectory_health, proposal_health
import weftmc.sampler as sampler_module
from weftmc.sampler import _proposal_log_ratios, _sampler_health
from weftmc.vi import _evaluate_latent_mt

STARTS = np.array([[0.5, -0.2, 0.1], [-1.0, 0.3, 0.8], [0.2, 1.1, -0.6], [-0.3, -0.9, 0.4]])
# What each mode of density_modes.stan returns outside |x| < 4: zero density, +inf, an error.
STAN_MODES = ((1, -np.inf), (2, np.inf), (3, np.nan))


def _ball_normal(radius: float, outside: float = -np.inf):
    """Standard normal in three dimensions whose log density is ``outside`` beyond a ball."""

    def evaluate(x, *, score=False, strict=True):
        r_sq = np.einsum("ij,ij->i", x, x)
        inside = r_sq < radius * radius
        lp = np.where(inside, -0.5 * r_sq, outside)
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


class LatentEvaluatorTests(unittest.TestCase):
    """The native evaluators keep -inf and +inf apart from a failed evaluation; the wrappers fold them."""

    def _check(self, kernel, backend, is_stan, plan, z, inside, outside, thread_counts):
        expected = np.full(int((~inside).sum()), outside)
        for threads in thread_counts:
            _, raw = sampler_module._evaluate_latent(
                kernel, backend, is_stan, plan, z, threads=threads, keep_infinite=True
            )
            _, folded = sampler_module._evaluate_latent(kernel, backend, is_stan, plan, z, threads=threads)
            self.assertTrue(np.isfinite(raw[inside]).all())
            np.testing.assert_array_equal(raw[inside], folded[inside])
            np.testing.assert_array_equal(raw[~inside], expected)       # NaN compares equal to NaN here
            self.assertTrue(np.isnan(folded[~inside]).all())
        # The variational module, and with it the PSIS gate, reads every such point as NaN.
        _, vi_lp = _evaluate_latent_mt(kernel, backend, is_stan, plan, z, 1)
        np.testing.assert_array_equal(vi_lp[inside], raw[inside])
        self.assertTrue(np.isnan(vi_lp[~inside]).all())

    def test_stan_evaluators_report_zero_and_infinite_density(self):
        kernel = load_kernel()
        lib = compiled_fixture("density_modes")
        z = np.linspace(-7.0, 7.0, 29)[:, None]
        for mode, outside in STAN_MODES:
            target = StanTarget(lib, {"mode": mode}, seed=911)
            plan = sampler_module._prepare_chain(kernel, target, True, np.zeros(1), 20261208, 2)
            try:
                inside = np.abs(plan.forward(z)[:, 0]) < 4.0
                self.assertTrue(inside.any() and (~inside).any())
                # threads=1 is the serial evaluator and threads=2 the pooled one.
                self.assertGreater(target.worker_models(2, need_grad=bool(target.sensitivity_density))[0], 1)
                self._check(kernel, target, True, plan, z, inside, outside, (1, 2))
            finally:
                plan.close()

    def test_callback_evaluator_reports_zero_and_infinite_density(self):
        kernel = load_kernel()
        rng = np.random.default_rng(20261208)
        z = rng.normal(size=(64, 3)) * np.linspace(0.2, 4.0, 64)[:, None]
        for outside in (-np.inf, np.inf, np.nan):
            backend = PythonTargetAdapter(_ball_normal(4.0, outside), 3)
            plan = sampler_module._prepare_chain(kernel, backend, False, np.zeros(3), 20261208, 2)
            try:
                inside = np.linalg.norm(plan.forward(z), axis=1) < 4.0
                self.assertTrue(inside.any() and (~inside).any())
                self._check(kernel, backend, False, plan, z, inside, outside, (1,))
            finally:
                plan.close()

    def test_stan_targets_reject_zero_density_and_stop_on_infinite_density(self):
        lib = compiled_fixture("density_modes")
        results = {}
        for mode in (1, 3):
            for threads in (1, 2):
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", WeftDiagnosticWarning)
                    fit = sample_stan(
                        StanTarget(lib, {"mode": mode}, seed=911),
                        chains=4, draws=1500, threads=threads, seed=5, kernel="mtm",
                    )
                info = fit.diagnostics
                self.assertEqual(info["production_kernel"], "variational_mtm")
                self.assertGreater(info["rejected_proposals"], 0)
                self.assertEqual(fit.health()["rejected_proposals"], info["rejected_proposals"])
                x = np.asarray(fit.unconstrained).ravel()
                self.assertLess(float(np.abs(x).max()), 4.0)
                self.assertAlmostEqual(float(x.mean()), 0.0, delta=0.08)
                self.assertAlmostEqual(float(x.var()), 1.0, delta=0.1)
                results[(mode, threads)] = (info["rejected_proposals"], x)
        # Zero density and an exception are handled alike, and the two evaluators agree draw for draw.
        reference_count, reference_draws = results[(1, 1)]
        for count, draws in results.values():
            self.assertEqual(count, reference_count)
            np.testing.assert_array_equal(draws, reference_draws)

        for threads in (1, 2):
            with self.assertRaisesRegex(FloatingPointError, r"log density of \+inf"):
                sample_stan(
                    StanTarget(lib, {"mode": 2}, seed=911),
                    chains=4, draws=1500, threads=threads, seed=5, kernel="mtm",
                )

    def test_custom_targets_reject_failed_evaluations_and_stop_on_infinite_density(self):
        # A NaN outside the ball is a failed evaluation: rejected and counted like zero density.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", WeftDiagnosticWarning)
            zero, zero_info = sample(_ball_normal(6.0), STARTS, draws=1500, warmup=64, seed=5, kernel="mtm")
            failed, failed_info = sample(
                _ball_normal(6.0, np.nan), STARTS, draws=1500, warmup=64, seed=5, kernel="mtm"
            )
        self.assertGreater(zero_info["rejected_proposals"], 0)
        self.assertEqual(failed_info["rejected_proposals"], zero_info["rejected_proposals"])
        np.testing.assert_array_equal(failed, zero)
        # An unbounded density cannot be given zero weight. Folded into NaN it was rejected too.
        with self.assertRaisesRegex(FloatingPointError, r"log density of \+inf"):
            sample(_ball_normal(6.0, np.inf), STARTS, draws=1500, warmup=64, seed=5, kernel="mtm")


if __name__ == "__main__":
    unittest.main()
