"""Reliability reporting, source-resolved centering weights, and refinement on a hierarchical funnel.

The integration tests use tests/fixtures/collatz: 2,400 Collatz total stopping times modeled as
first-passage times, with drift and diffusion pooled over 12 bit-length blocks. Both hierarchical
scales sit near zero, so the centered program is a funnel, and the block likelihood precisions are
known in closed form (1e3 to 4e4 for log_mu, 100 for log_v).
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import re
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock
import warnings

import numpy as np

from tests.stan_models import compiled_fixture
from tests.test_reparam_and_stan_io import _verify_exact_jacobian_equivalence
from weftmc import (
    SampleResult,
    StanTarget,
    WeftDiagnosticWarning,
    diagnose,
    fit_sr_vi,
    fit_vi,
    reparameterize_stan,
)
from weftmc.diagnostics import psis_is_reliable, trajectory_health
import weftmc.insights as insights_module
from weftmc.insights import _source_prior_scales
from weftmc.reparam import _partial_centering_weight
from weftmc.sampler import _sampler_health
from weftmc.vi import _refinement_needs_diagonal_frame

FIXTURE = Path(__file__).resolve().parent / "fixtures" / "collatz"
COLLATZ_PARAMS = ["log_mu_bar", "log_v_bar", "tau_mu", "tau_v", "log_mu", "log_v"]


def _collatz_data() -> dict:
    return json.loads((FIXTURE / "data.json").read_text())


def _collatz_likelihood_precisions(data: dict) -> tuple[np.ndarray, np.ndarray]:
    """Closed-form likelihood precision of log_mu[b] and log_v[b] at each block's conditional MLE.

    The block log likelihood is -(n/2) log v - (S1 - 2 mu S2 + mu^2 S3) / (2 v) with S2 = sum(a),
    S3 = sum(t), so mu | v ~ N(S2/S3, v/S3) and, to second order, log v has precision n/2.
    """
    a = np.asarray(data["a"]); t = np.asarray(data["t"]); g = np.asarray(data["block"]) - 1
    n_blocks = int(data["B"])
    s2 = np.array([a[g == b].sum() for b in range(n_blocks)])
    s3 = np.array([t[g == b].sum() for b in range(n_blocks)])
    counts = np.array([(g == b).sum() for b in range(n_blocks)], dtype=float)
    mu_hat = s2 / s3
    v_hat = np.array([np.mean((a[g == b] - mu_hat[b] * t[g == b]) ** 2 / t[g == b]) for b in range(n_blocks)])
    return s3 * mu_hat**2 / v_hat, counts / 2.0


class PureDiagnosticsTests(unittest.TestCase):
    def test_source_prior_scales_from_sampling_statements(self):
        source = """
data { int<lower=1> K; }
parameters {
  real mu;
  real<lower=0> tau;
  real<lower=0> sigma;
  vector[K] z;
  vector[K] beta;
  vector[K] alpha;
  vector<lower=0>[K] theta;
  vector[K] gamma;
  vector<lower=0>[K] w;
}
model {
  z ~ std_normal();
  beta ~ normal(0, 2.5);
  alpha ~ normal(mu, tau);
  target += lognormal_lpdf(theta | mu, sigma);
  gamma ~ normal(0, 2 * tau);   // expression scale: left unresolved
  w ~ normal(0, 1);             // normal prior on a positive block: not a scale on log w
}
"""
        k = 3
        names = ["mu", "tau", "sigma"]
        specs = [
            {"kind": "identity", "lower": None, "upper": None},
            {"kind": "exp_lower", "lower": 0.0, "upper": None},
            {"kind": "exp_lower", "lower": 0.0, "upper": None},
        ]
        for block, kind in (("z", "identity"), ("beta", "identity"), ("alpha", "identity"),
                            ("theta", "exp_lower"), ("gamma", "identity"), ("w", "exp_lower")):
            names += [f"{block}.{i + 1}" for i in range(k)]
            specs += [{"kind": kind, "lower": 0.0 if kind == "exp_lower" else None, "upper": None}] * k
        d = len(names)
        mean = np.zeros(d); marg = np.full(d, 0.1)
        mean[1], marg[1] = np.log(0.1), 0.3      # tau: median 0.1, sd(log tau) 0.3
        mean[2], marg[2] = np.log(0.5), 2.0      # sigma: sd(log sigma) is capped at 1 in the exponent

        priors = _source_prior_scales(source, names, mean, marg, specs)
        self.assertEqual(set(priors), {"z", "beta", "alpha", "theta"})
        self.assertEqual((priors["z"].scale, priors["z"].parent), (1.0, None))
        self.assertEqual((priors["beta"].scale, priors["beta"].parent), (2.5, None))
        # E_q[tau^-2] = exp(-2 m + 2 s^2) for log tau ~ N(m, s^2), so the effective sd is exp(m - s^2).
        self.assertEqual(priors["alpha"].parent, "tau")
        self.assertAlmostEqual(priors["alpha"].scale, 0.1 * np.exp(-0.09), places=12)
        self.assertEqual(priors["theta"].parent, "sigma")
        self.assertAlmostEqual(priors["theta"].scale, 0.5 * np.exp(-1.0), places=12)

        # No Stan source, or no constraint information, resolves nothing that depends on a parameter.
        self.assertEqual(_source_prior_scales(None, names, mean, marg, specs), {})
        without_specs = _source_prior_scales(source, names, mean, marg, None)
        self.assertEqual(set(without_specs), {"z"})

    def test_partial_centering_weight_is_the_likelihood_precision(self):
        advice = SimpleNamespace(likelihood_precision=6895.02483, lambda_weight=0.2055, prior_sd=0.00615)
        self.assertEqual(_partial_centering_weight(advice), 6895.0)
        # Without a stored precision: (1 / prior_sd^2) * lambda / (1 - lambda), and no cap at 19.
        legacy = SimpleNamespace(likelihood_precision=None, lambda_weight=0.999, prior_sd=1.0)
        self.assertAlmostEqual(_partial_centering_weight(legacy), 999.0, delta=0.5)
        scaled = SimpleNamespace(likelihood_precision=None, lambda_weight=0.5, prior_sd=0.26)
        self.assertAlmostEqual(_partial_centering_weight(scaled), 1.0 / 0.26**2, delta=0.01)
        for bad in (float("nan"), -3.0):
            noisy = SimpleNamespace(likelihood_precision=bad, lambda_weight=0.0, prior_sd=1.0)
            self.assertEqual(_partial_centering_weight(noisy), 0.0)
        # s(tau) = tau / sqrt(1 + w tau^2) with w = 1 / sigma^2 gives unit conditional precision of z
        # for every tau: s^2 (1 / tau^2 + 1 / sigma^2) = 1.
        sigma = 0.0123
        w = _partial_centering_weight(SimpleNamespace(likelihood_precision=sigma**-2, lambda_weight=0.5, prior_sd=1.0))
        for tau in (1e-4, 0.005, 0.05, 2.0):
            s_sq = tau**2 / (1.0 + w * tau**2)
            self.assertAlmostEqual(s_sq * (tau**-2 + sigma**-2), 1.0, delta=2e-3)

    def test_trajectory_health_and_benchmark_qualification(self):
        clean = {"retained_numerical_failures": 0, "bfmi": 0.9, "depth_cap_fraction": 0.0, "flagged": False}
        reflected = {**clean, "retained_numerical_failures": 301, "warmup_numerical_failures": 6}
        health = trajectory_health([clean, clean, clean, reflected])
        self.assertEqual((health["reflected_steps"], health["reflected_chains"]), (301, 1))
        self.assertEqual(len(health["problems"]), 1)
        self.assertIn("301", health["problems"][0])
        self.assertEqual(trajectory_health([clean] * 4)["problems"], [])

        low_energy = trajectory_health([{**clean, "bfmi": 0.12}, clean])
        self.assertTrue(any("E-BFMI" in p for p in low_energy["problems"]))
        capped = trajectory_health([{**clean, "depth_cap_fraction": 0.9}, clean])
        self.assertTrue(any("tree-depth cap" in p for p in capped["problems"]))

        # Ensemble runs pool E-BFMI and depth-cap rates over their short chains.
        short = [{**clean, "bfmi": 0.1, "depth_cap_fraction": 0.02 if i == 0 else 0.0} for i in range(80)]
        pooled = _sampler_health({
            "production_kernel": "nuts", "nuts_chains": short, "ensemble_warmup": True,
            "ensemble_details": {"ensemble_bfmi": 0.8},
        })
        self.assertEqual(pooled["problems"], [])
        self.assertIsNone(_sampler_health({"production_kernel": "variational_mtm", "nuts_chains": []}))
        per_chain = _sampler_health({"production_kernel": "nuts", "nuts_chains": [clean, reflected]})
        self.assertEqual(per_chain["reflected_steps"], 301)

        self.assertTrue(psis_is_reliable({"valid": True, "k_hat": 0.69}))
        self.assertFalse(psis_is_reliable({"valid": True, "k_hat": 0.71}))
        self.assertFalse(psis_is_reliable({"valid": False, "k_hat": 0.1}))
        self.assertFalse(psis_is_reliable({"valid": True, "k_hat": float("inf")}))

        # The benchmark holds the WeftMC arm to the rule it applies to CmdStan divergences.
        from benchmarks.protocol import candidate_diagnostic_failures

        self.assertEqual(
            candidate_diagnostic_failures({"production_kernel": "nuts", "nuts_chains": [clean, clean]}), []
        )
        self.assertEqual(
            candidate_diagnostic_failures({"production_kernel": "nuts", "nuts_chains": [clean, reflected]}),
            ["numerical_failures"],
        )

    def test_refinement_frame_rule_matches_fit_transport(self):
        threshold_28 = max(1.45, 0.071 * np.sqrt(28))
        self.assertEqual(threshold_28, 1.45)
        self.assertFalse(_refinement_needs_diagonal_frame({"selected_audit": {"log_ratio_sd": 1.44}}, 28))
        self.assertTrue(_refinement_needs_diagonal_frame({"selected_audit": {"log_ratio_sd": 1.46}}, 28))
        self.assertFalse(_refinement_needs_diagonal_frame({"selected_audit": {"log_ratio_sd": 9.0}}, 11))
        self.assertFalse(_refinement_needs_diagonal_frame({"selected_audit": {"log_ratio_sd": 7.0}}, 10_000))
        self.assertTrue(_refinement_needs_diagonal_frame({"selected_audit": {"log_ratio_sd": 7.2}}, 10_000))
        self.assertTrue(_refinement_needs_diagonal_frame({"selected_audit": {"log_ratio_sd": float("nan")}}, 28))
        self.assertTrue(_refinement_needs_diagonal_frame({"selected_audit": {"invalid": 3, "log_ratio_sd": 0.1}}, 28))
        self.assertTrue(_refinement_needs_diagonal_frame({}, 28))
        # When a nonlinear transport was accepted, refinement_plan strips it back to the Gaussian
        # affine chart, so gaussian_holdout governs whether the off-diagonal basis is dropped.
        self.assertTrue(
            _refinement_needs_diagonal_frame(
                {
                    "selected_kind": "hierarchical",
                    "gaussian_holdout": {"log_ratio_sd": 2.4},
                    "selected_audit": {"log_ratio_sd": 1.1},
                },
                28,
            )
        )
        self.assertFalse(
            _refinement_needs_diagonal_frame(
                {
                    "selected_kind": "hierarchical",
                    "gaussian_holdout": {"log_ratio_sd": 1.2},
                    "selected_audit": {"log_ratio_sd": 2.0},
                },
                28,
            )
        )

    def test_sample_result_summary_reports_health(self):
        rng = np.random.default_rng(5)
        draws = rng.normal(size=(4, 200, 2))
        chain = {"retained_numerical_failures": 0, "bfmi": 0.9, "depth_cap_fraction": 0.0, "flagged": False}
        info = {
            "production_kernel": "nuts", "ensemble_warmup": False, "warmup": 500, "gradient_calls": 1234,
            "nuts_chains": [chain, chain, chain, {**chain, "retained_numerical_failures": 7, "bfmi": 0.2}],
        }
        info["health"] = _sampler_health(info)
        fit = SampleResult(draws=draws, unconstrained=draws, diagnostics=info, wall_seconds=1.0)
        text = fit.summary()
        self.assertTrue(text.startswith("SampleResult: 4 chains x 200 draws (nuts,"))
        self.assertIn("Health: reflected_steps=7, min E-BFMI=0.20", text)
        self.assertIn("WARNING: 7 retained leapfrog step(s)", text)
        self.assertEqual(fit.health()["reflected_chains"], 1)

        mtm = SampleResult(
            draws=draws, unconstrained=draws, wall_seconds=1.0,
            diagnostics={"production_kernel": "variational_mtm", "warmup": 128, "gradient_calls": 9},
        )
        self.assertIsNone(mtm.health())
        self.assertNotIn("Health:", mtm.summary())


class CollatzHierarchyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = _collatz_data()
        cls.centered_lib = compiled_fixture("collatz_centered")
        cls.tmp = tempfile.TemporaryDirectory(prefix="weftmc-collatz-")
        cls.plain_path = Path(cls.tmp.name) / "collatz_reparam.stan"
        cls.plain = reparameterize_stan(FIXTURE / "collatz_centered.stan", output_path=cls.plain_path)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_fixture_data_is_reproducible(self):
        spec = importlib.util.spec_from_file_location("collatz_make_data", FIXTURE / "make_data.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        self.assertEqual(module.build(), self.data)
        self.assertEqual(module.stopping_time(27), 70)   # 111 steps of the 3n+1 map, 41 of them odd

    def test_centered_block_weights_use_the_scale_parent(self):
        target = StanTarget(self.centered_lib, self.data, seed=911)
        self.assertIsNotNone(target.stan_source)
        insights = diagnose(target, threads=1, seed=911)
        by_name = {c.group_name: c for c in insights.centering_weights}
        self.assertEqual(set(by_name), {"log_mu", "log_v"})
        exact_mu, exact_v = _collatz_likelihood_precisions(self.data)
        for name, parent, exact in (("log_mu", "tau_mu", exact_mu), ("log_v", "tau_v", exact_v)):
            advice = by_name[name]
            self.assertEqual(advice.prior_sd_source, "stan_source")
            self.assertEqual(advice.scale_parent, parent)
            # Measured against the unit default these blocks report lambda = 1.000 and 0.996.
            self.assertLess(advice.lambda_weight, 0.8)
            self.assertNotEqual(advice.classification, "centered_or_s2z_recommended")
            self.assertLess(advice.prior_sd, 0.5)
            ratio = advice.likelihood_precision / float(np.median(exact))
            self.assertGreater(ratio, 0.5)
            self.assertLess(ratio, 2.0)
        self.assertIn("from tau_mu", insights.summary())

        # An explicit prior scale still takes precedence over the Stan source.
        explicit = diagnose(target, threads=1, seed=911, prior_scales={"log_mu": 1.0, "log_v": 1.0})
        for advice in explicit.centering_weights:
            self.assertEqual(advice.prior_sd_source, "explicit")
            self.assertGreater(advice.lambda_weight, 0.99)

        # Re-diagnosing an existing VariationalResult with a partial prior_scales override still
        # resolves the remaining blocks from the Stan program.
        vi_res = fit_vi(target, draws=256, threads=1, seed=911, refine="never", warn_unreliable=False)
        partial = {c.group_name: c for c in diagnose(vi_res, prior_scales={"log_v": 1.0}).centering_weights}
        self.assertEqual(partial["log_v"].prior_sd_source, "explicit")
        self.assertEqual(partial["log_mu"].prior_sd_source, "stan_source")
        self.assertEqual(partial["log_mu"].scale_parent, "tau_mu")

    def test_guided_rewrite_uses_likelihood_precision_and_fixes_the_chart(self):
        target = StanTarget(self.centered_lib, self.data, seed=911)
        # This test is about the block weight. The fixture's log_mu precisions span a factor of 41
        # (5 from the median to the largest), which sits at the limit where the advisor switches to
        # one weight per element: it does on 3 of 6 seeds. The switch is held off here, and
        # tests/test_element_centering.py covers it on data where the spread is 90.
        with mock.patch.object(insights_module, "CENTERING_SPREAD_LIMIT", float("inf")):
            insights = diagnose(target, threads=1, seed=911)
        self.assertFalse(any(c.heterogeneous for c in insights.centering_weights))
        guided_path = Path(self.tmp.name) / "collatz_guided.stan"
        guided = reparameterize_stan(FIXTURE / "collatz_centered.stan", insights=insights, output_path=guided_path)
        self.assertEqual({a.kind for a in guided.applied}, {"conjugate_hypermean"})

        pattern = re.compile(r"s_sub_weft = sig_weft / sqrt\(1\.0 \+ ([0-9.eE+-]+) \* sig_sq_weft\)")
        weights = [float(w) for w in pattern.findall(guided.stan_code)]
        self.assertEqual(len(weights), 2)
        exact_mu, exact_v = _collatz_likelihood_precisions(self.data)
        for weight, exact in zip(weights, (exact_mu, exact_v)):
            self.assertGreater(weight, 19.0)             # the old lambda clip capped both at 19
            self.assertGreater(weight / float(np.median(exact)), 0.5)
            self.assertLess(weight / float(np.median(exact)), 2.0)
        self.assertEqual([float(w) for w in pattern.findall(self.plain.stan_code)], [0.0, 0.0])

        guided_target = StanTarget(guided_path, self.data, seed=911)
        self.assertLess(_verify_exact_jacobian_equivalence(target, guided_target, COLLATZ_PARAMS), 1e-5)

        # k_hat is 0.33 here and 0.33 to 0.60 over four seeds; the unguided rewrite gives 1.4 to 1.8.
        with warnings.catch_warnings():
            warnings.simplefilter("error", WeftDiagnosticWarning)
            vi = fit_sr_vi(guided_target, draws=2000, threads=1, seed=2)
        self.assertEqual(vi.reliability()["status"], "reliable")
        self.assertLessEqual(vi.psis["k_hat"], 0.7)
        # Reference posterior mean of tau_mu is 0.0062 (sd 0.0054); the unguided chart reports 0.06.
        self.assertLess(float(vi["tau_mu"].mean()), 0.02)

    def test_unreliable_variational_draws_warn_and_refinement_recovers(self):
        plain_target = StanTarget(self.plain_path, self.data, seed=911)
        # Default fit_sr_vi now solves the plain Collatz hierarchy directly via EBL (0s MCMC).
        with warnings.catch_warnings():
            warnings.simplefilter("error", WeftDiagnosticWarning)
            vi_ebl = fit_sr_vi(plain_target, draws=2000, threads=1, seed=911)
        self.assertEqual(vi_ebl.diagnostics["selected_kind"], "ebl_dense_gp_laplace")
        self.assertLessEqual(vi_ebl.psis["k_hat"], 0.5)
        self.assertLess(float(vi_ebl["tau_mu"].mean()), 0.02)

        # Restricting to woodbury VI (no EBL/blowup) exercises the unreliable-VI warning and
        # diagonal-frame NUTS refinement recovery path.
        with self.assertWarns(WeftDiagnosticWarning) as caught:
            vi = fit_vi(plain_target, draws=2000, threads=1, transport="woodbury", refine="never", seed=911)
        self.assertIn("PSIS k_hat", str(caught.warning))
        verdict = vi.reliability()
        self.assertEqual(verdict["status"], "unreliable")
        self.assertGreater(verdict["k_hat"], 0.7)
        self.assertLess(verdict["distinct_draws"], verdict["draws"])
        table = vi.format_posterior_table(prefixes=["tau"])
        self.assertTrue(table.startswith("PSIS-SIR draws, no MCMC: k_hat="))
        self.assertIn("WARNING: k_hat exceeds 0.7", table)
        self.assertIn("WARNING:", vi.summary())
        self.assertTrue(all(not c.reliable for c in vi.insights.centering_weights))

        # Chart-only and insights-only callers stay quiet.
        with warnings.catch_warnings():
            warnings.simplefilter("error", WeftDiagnosticWarning)
            fit_vi(plain_target, draws=256, threads=1, transport="woodbury", refine="never", seed=911, warn_unreliable=False)
            diagnose(plain_target, threads=1, seed=911)

        # The refinement drops the chart's frozen directions when the chart fails fit_transport's
        # held-out rule. Before, these chains ran at the depth cap (566k gradients for 4,000 draws
        # here, and 88 to 97% of transitions capped on the hand non-centered form).
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", WeftDiagnosticWarning)
            refined = fit_vi(plain_target, draws=400, threads=1, transport="woodbury", seed=911, refine="auto")
        record = refined.diagnostics["ensemble_refinement"]
        self.assertTrue(record["enabled"])
        self.assertTrue(record["diagonal_frame"])
        self.assertTrue(all(c["depth_cap_fraction"] <= 0.01 for c in record["nuts_chains"]))
        self.assertLessEqual(record["health"]["depth_cap_fraction"], 0.01)
        self.assertIn(refined.reliability()["status"], ("refined", "refinement_problems"))
        self.assertLess(float(refined["tau_mu"].mean()), 0.02)
        self.assertFalse(refined.format_posterior_table().startswith("PSIS-SIR"))

    def test_ill_conditioned_hierarchical_transport_falls_back_to_diagonal(self):
        from weftmc import sample

        noncentered_code = """
data {
  int<lower=1> N;
  int<lower=1> B;
  array[N] int<lower=1, upper=B> block;
  vector<lower=0>[N] a;
  vector<lower=0>[N] t;
}
parameters {
  real log_mu_bar;
  real log_v_bar;
  real<lower=0> tau_mu;
  real<lower=0> tau_v;
  vector[B] z_mu;
  vector[B] z_v;
}
transformed parameters {
  vector[B] log_mu = log_mu_bar + tau_mu * z_mu;
  vector[B] log_v = log_v_bar + tau_v * z_v;
}
model {
  log_mu_bar ~ normal(-2, 1);
  log_v_bar ~ normal(-1, 1);
  tau_mu ~ normal(0, 0.5);
  tau_v ~ normal(0, 0.5);
  z_mu ~ std_normal();
  z_v ~ std_normal();
  {
    vector[N] mu_i = exp(log_mu[block]);
    vector[N] lv_i = log_v[block];
    target += -0.5 * sum(lv_i) - 0.5 * sum(square(a - mu_i .* t) ./ t .* exp(-lv_i));
  }
}
"""
        nc_path = Path(self.tmp.name) / "collatz_noncentered.stan"
        nc_path.write_text(noncentered_code)
        nc_target = StanTarget(nc_path, self.data, seed=911)
        # Every chain whose affine chart fails diag_sd_thresh must only accept a hierarchical map
        # if that map brings both holdout and audit log_ratio_sd within diag_sd_thresh.
        _, info = sample(nc_target, draws=500, seed=14, threads=1, warmup_refit=False)
        for tc in info["transport_chains"]:
            if tc.get("selected_kind") == "hierarchical":
                self.assertLessEqual(tc["selected_audit"]["log_ratio_sd"], 1.45)
        self.assertEqual(info["health"]["reflected_steps"], 0)
        self.assertEqual(info["health"]["problems"], [])


if __name__ == "__main__":
    unittest.main()
