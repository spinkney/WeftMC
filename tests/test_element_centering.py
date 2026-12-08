"""Per-element partial-centering weights for hierarchical blocks with unequal group information.

A block weight w in s(tau) = tau / sqrt(1 + w tau^2) assumes every effect has about the same
likelihood precision. The integration test uses the Collatz fixture program on 10-bit to 768-bit
integers, where a block's total stopping time sets the precision of its drift and the precisions of
log_mu span a factor of about 90 (550 to 50,000) while those of log_v are all 100.
"""
from __future__ import annotations

import importlib.util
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
from weftmc import StanTarget, WeftDiagnosticWarning, diagnose, fit_sr_vi, reparameterize_stan
import weftmc.insights as insights_module
from weftmc.insights import (
    CENTERING_SPREAD_LIMIT,
    _centering_spread,
    _scale_upper_quantile,
    _source_prior_scales,
)
from weftmc.reparam import _MAX_ELEMENT_WEIGHTS, _element_centering_weights, _weight_vector_lines

FIXTURE = Path(__file__).resolve().parent / "fixtures" / "collatz"
COLLATZ_PARAMS = ["log_mu_bar", "log_v_bar", "tau_mu", "tau_v", "log_mu", "log_v"]

# Every hierarchical form the rewriter handles outside the fixture's vector + conjugate hypermean.
MIXED_BLOCKS = """
data {
  int<lower=3> K;
  vector[K] y;
  vector<lower=0>[K] se;
}
parameters {
  real m;
  real nu;
  real<lower=0> tau_a;
  real<lower=0> tau_b;
  real<lower=0> tau_g;
  real<lower=0> tau_t;
  vector[K] alpha;
  array[K] real beta;
  array[K] real gamma;
  vector<lower=0>[K] theta;
}
model {
  m ~ normal(0.5, 2);
  nu ~ student_t(4, 0, 1);
  tau_a ~ normal(0, 1);
  tau_b ~ normal(0, 1);
  tau_g ~ normal(0, 1);
  tau_t ~ normal(0, 1);
  alpha ~ normal(0, tau_a);        // scale-only funnel, vector
  beta ~ normal(nu, tau_b);        // mean without a conjugate normal prior, array
  gamma ~ normal(m, tau_g);        // conjugate hypermean, array
  theta ~ lognormal(0, tau_t);     // scale-only funnel on the log scale
  y ~ normal(alpha + to_vector(beta) + to_vector(gamma) + log(theta), se);
}
"""
MIXED_PARAMS = ["m", "nu", "tau_a", "tau_b", "tau_g", "tau_t", "alpha", "beta", "gamma", "theta"]


def _advice(block: str, weights, *, heterogeneous: bool = True, block_weight: float = 3.0):
    return SimpleNamespace(
        group_name=block,
        stan_block=block,
        lambda_weight=0.5,
        likelihood_precision=block_weight,
        prior_sd=1.0,
        heterogeneous=heterogeneous,
        element_likelihood_precisions=None if weights is None else tuple(weights),
    )


def _insights(*advice):
    return SimpleNamespace(centering_weights=list(advice), parameter_names=(), conditional_scales=())


def _wide_data() -> dict:
    spec = importlib.util.spec_from_file_location("collatz_make_data", FIXTURE / "make_data.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.build(module.WIDE_BITS, module.WIDE_SEED)


def _drift_precisions(data: dict) -> np.ndarray:
    """Closed-form likelihood precision of log_mu[b]: S3 mu_hat^2 / v_hat with S3 = sum of t in block b."""
    a = np.asarray(data["a"]); t = np.asarray(data["t"]); g = np.asarray(data["block"]) - 1
    out = []
    for b in range(int(data["B"])):
        ab, tb = a[g == b], t[g == b]
        mu_hat = ab.sum() / tb.sum()
        v_hat = np.mean((ab - mu_hat * tb) ** 2 / tb)
        out.append(tb.sum() * mu_hat**2 / v_hat)
    return np.array(out)


class ElementWeightRuleTests(unittest.TestCase):
    def test_centering_spread_is_the_conditional_precision_ratio(self):
        # x = m + s(tau) z, s(tau) = tau / sqrt(1 + w tau^2), prior x ~ normal(m, tau), likelihood
        # precision w_i: the conditional precision of z is s^2 (w_i + 1 / tau^2).
        w, tau = 1460.0, 0.04
        elements = np.array([102.0, 1460.0, 50411.0])
        s_sq = tau**2 / (1.0 + w * tau**2)
        direct = s_sq * (elements + tau**-2)
        lo, hi = _centering_spread(elements, w, tau)
        self.assertAlmostEqual(lo, direct.min(), places=12)
        self.assertAlmostEqual(hi, direct.max(), places=12)
        self.assertAlmostEqual(direct[1], 1.0, places=12)          # the matched element is stabilized
        self.assertGreater(hi, CENTERING_SPREAD_LIMIT)
        # No mismatch shows as tau -> 0, and the ratio tends to w_i / w as tau grows.
        lo0, hi0 = _centering_spread(elements, w, 1e-6)
        self.assertAlmostEqual(lo0, 1.0, places=6)
        self.assertAlmostEqual(hi0, 1.0, places=6)
        lo_inf, hi_inf = _centering_spread(elements, w, 1e6)
        self.assertAlmostEqual(lo_inf, 102.0 / w, places=6)
        self.assertAlmostEqual(hi_inf, 50411.0 / w, places=4)
        # Estimation noise in a block of equal effects stays inside the limit.
        noisy = np.array([64.0, 94.0, 105.0, 147.0])
        lo_n, hi_n = _centering_spread(noisy, float(np.median(noisy)), 0.25)
        self.assertGreater(lo_n, 1.0 / CENTERING_SPREAD_LIMIT)
        self.assertLess(hi_n, CENTERING_SPREAD_LIMIT)

    def test_upper_quantile_of_the_scale_parameter(self):
        mean = np.array([np.log(0.01), 0.3, 0.0, np.log(0.01), 0.0])
        marg = np.array([0.6, 0.1, 1.0, 5.0, 1.0])
        specs = [
            {"kind": "exp_lower", "lower": 0.0, "upper": None},
            {"kind": "identity", "lower": None, "upper": None},
            {"kind": "logit_bounded", "lower": 0.0, "upper": 2.0},
            {"kind": "exp_lower", "lower": 0.0, "upper": None},
            {"kind": "unknown", "lower": None, "upper": None},
        ]
        self.assertAlmostEqual(_scale_upper_quantile(0, mean, marg, specs), 0.01 * np.exp(1.645 * 0.6), places=12)
        self.assertAlmostEqual(_scale_upper_quantile(1, mean, marg, specs), 0.3 + 0.1645, places=12)
        self.assertAlmostEqual(_scale_upper_quantile(2, mean, marg, specs), 2.0 / (1.0 + np.exp(-1.645)), places=12)
        # The standard deviation is capped at 2, so a diffuse fit gives a finite point.
        self.assertAlmostEqual(_scale_upper_quantile(3, mean, marg, specs), 0.01 * np.exp(3.29), places=10)
        self.assertIsNone(_scale_upper_quantile(4, mean, marg, specs))

        source = """
parameters { real mu; real<lower=0> tau; vector[3] alpha; vector[3] beta; }
model { alpha ~ normal(mu, tau); beta ~ normal(0, 2.5); }
"""
        names = ["mu", "tau"] + [f"alpha.{i}" for i in (1, 2, 3)] + [f"beta.{i}" for i in (1, 2, 3)]
        all_specs = [specs[1], specs[0]] + [specs[1]] * 6
        m = np.zeros(8); sd = np.full(8, 0.1)
        m[1], sd[1] = np.log(0.01), 0.6
        priors = _source_prior_scales(source, names, m, sd, all_specs)
        self.assertAlmostEqual(priors["alpha"].upper_scale, 0.01 * np.exp(1.645 * 0.6), places=12)
        self.assertIsNone(priors["beta"].upper_scale)          # a literal scale has no range

    def test_element_weights_are_used_only_for_heterogeneous_blocks(self):
        raw = (247.123, 102.4, 0.0, 50411.2)
        self.assertEqual(_element_centering_weights(_advice("x", raw), 4), (247.1, 102.4, 0.0, 50410.0))
        self.assertEqual(_element_centering_weights(_advice("x", raw), None), (247.1, 102.4, 0.0, 50410.0))
        self.assertIsNone(_element_centering_weights(_advice("x", raw, heterogeneous=False), 4))
        self.assertIsNone(_element_centering_weights(_advice("x", raw), 5))          # declared size differs
        self.assertIsNone(_element_centering_weights(_advice("x", None), 4))
        self.assertIsNone(_element_centering_weights(_advice("x", raw[:2]), 2))      # pairs use another path
        self.assertIsNone(_element_centering_weights(_advice("x", (1.0, float("nan"), 2.0)), 3))
        self.assertIsNone(_element_centering_weights(_advice("x", (1.0, -4.0, 2.0)), 3))
        too_many = tuple(float(i) for i in range(_MAX_ELEMENT_WEIGHTS + 1))
        self.assertIsNone(_element_centering_weights(_advice("x", too_many), len(too_many)))
        # An advice object without the new fields (older callers) keeps the block weight.
        self.assertIsNone(_element_centering_weights(SimpleNamespace(likelihood_precision=3.0), 4))

        short = _weight_vector_lines("K", (1.0, 2.5, 300.0))
        self.assertEqual(short, ["  vector[K] w_weft = [1.0, 2.5, 300.0]';"])
        weights = tuple(float(f"{v:.4g}") for v in np.geomspace(0.37, 5.0e4, 19))
        wrapped = _weight_vector_lines("K", weights)
        self.assertEqual(len(wrapped), 4)                       # opening line + 8 + 8 + 3 values
        text = " ".join(wrapped)
        self.assertTrue(text.startswith("  vector[K] w_weft = [") and text.endswith("]';"))
        parsed = [float(v) for v in text[text.index("[", text.index("=")) + 1 : text.rindex("]")].split(",")]
        self.assertEqual(tuple(parsed), weights)

    def test_manifest_states_the_weight_and_flags_uncalibrated_rewrites(self):
        source = FIXTURE / "collatz_centered.stan"
        plain = reparameterize_stan(source)
        self.assertEqual(len(plain.applied), 2)
        for item in plain.applied:
            self.assertIn("centering weight 0 (non-centered and not calibrated", item.description)
        self.assertNotIn("w_weft", plain.stan_code)

        scalar = reparameterize_stan(
            source,
            insights=_insights(
                _advice("log_mu", None, heterogeneous=False, block_weight=6895.0),
                _advice("log_v", None, heterogeneous=False, block_weight=96.13),
            ),
        )
        self.assertIn("with centering weight 6895.", scalar.applied[0].description)
        self.assertIn("with centering weight 96.13.", scalar.applied[1].description)
        self.assertNotIn("w_weft", scalar.stan_code)

        per_element = tuple(float(v) for v in (250, 100, 340, 420, 820, 1200, 1700, 2400, 5500, 12000, 24000, 50000))
        mixed = reparameterize_stan(
            source,
            insights=_insights(
                _advice("log_mu", per_element, block_weight=1460.0),
                _advice("log_v", None, heterogeneous=False, block_weight=99.8),
            ),
        )
        self.assertIn("one centering weight per element (100 to 5e+04)", mixed.applied[0].description)
        self.assertIn("with centering weight 99.8.", mixed.applied[1].description)
        code = mixed.stan_code
        self.assertEqual(code.count("vector[B] w_weft = ["), 1)
        self.assertIn("vector[B] s_sub_weft = sig_weft * inv_sqrt(1.0 + w_weft * sig_sq_weft);", code)
        self.assertIn("vector[B] dev_weft = s_sub_weft .* z_subj_log_mu;", code)
        self.assertIn("real bar_weft = anchor_weft + mean(dev_weft);", code)
        self.assertIn("sum(log(s_sub_weft)) + log(sum(inv(s_sub_weft)))", code)
        self.assertIn("real s_sub_weft = sig_weft / sqrt(1.0 + 99.8 * sig_sq_weft);", code)

        # Past the size limit the block keeps its median weight, and the manifest says why.
        many = tuple(float(i + 1) for i in range(_MAX_ELEMENT_WEIGHTS + 1))
        capped = reparameterize_stan(
            source, insights=_insights(_advice("log_mu", many, block_weight=500.0))
        )
        self.assertIn(f"written for at most {_MAX_ELEMENT_WEIGHTS}", capped.applied[0].description)
        self.assertNotIn("w_weft", capped.stan_code)

        # Size-2 relative-pair blocks report their centering weight in both conjugate and non-conjugate forms.
        pair_stan = """
        data { vector[2] y; }
        parameters {
          real m;
          real nu;
          real<lower=0> tau_a;
          real<lower=0> tau_b;
          vector[2] a;
          vector[2] b;
        }
        model {
          m ~ normal(0, 1);
          nu ~ student_t(4, 0, 1);
          tau_a ~ normal(0, 1);
          tau_b ~ normal(0, 1);
          a ~ normal(m, tau_a);
          b ~ normal(nu, tau_b);
          y ~ normal(a + b, 0.5);
        }
        """
        pair_uncal = reparameterize_stan(pair_stan)
        self.assertEqual([x.kind for x in pair_uncal.applied], ["relative_pair_reparam", "relative_pair_reparam"])
        for item in pair_uncal.applied:
            self.assertIn("centering weight 0 (non-centered and not calibrated", item.description)

        pair_cal = reparameterize_stan(
            pair_stan,
            insights=_insights(
                _advice("a", None, heterogeneous=False, block_weight=12.5),
                _advice("b", None, heterogeneous=False, block_weight=4.2),
            ),
        )
        self.assertIn("with centering weight 12.5.", pair_cal.applied[0].description)
        self.assertIn("with centering weight 4.2.", pair_cal.applied[1].description)


class ElementWeightRewriteTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory(prefix="weftmc-element-")

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_every_hierarchical_form_preserves_the_posterior(self):
        k = 5
        rng = np.random.default_rng(20261208)
        data = {"K": k, "y": rng.normal(size=k).tolist(), "se": rng.uniform(0.5, 2.0, size=k).tolist()}
        weights = {
            "alpha": (0.0, 0.7, 2.5, 40.0, 900.0),
            "beta": (3.0, 3.0, 55.0, 0.2, 1200.0),
            "gamma": (880.0, 0.0, 12.0, 1.5, 6.0),
            "theta": (0.4, 19.0, 0.0, 310.0, 2.0),
        }
        original = Path(self.tmp.name) / "mixed.stan"
        original.write_text(MIXED_BLOCKS)
        rewritten = Path(self.tmp.name) / "mixed_elementwise.stan"
        result = reparameterize_stan(
            original, insights=_insights(*(_advice(b, w) for b, w in weights.items())), output_path=rewritten
        )
        kinds = {tuple(a.target_params): a.kind for a in result.applied}
        self.assertEqual(
            kinds,
            {
                ("alpha",): "partial_centered_s2z",
                ("beta",): "partial_centered_s2z",
                ("m", "gamma"): "conjugate_hypermean",
                ("theta",): "partial_centered_s2z",
            },
        )
        self.assertEqual(result.stan_code.count("vector[K] w_weft = ["), 4)
        self.assertTrue(all("one centering weight per element" in a.description for a in result.applied))
        # Scale-only funnels multiply elementwise; the sum-to-zero splits carry the unequal-scale Jacobian.
        self.assertIn("alpha = (0) + s_sub_weft .* z_alpha;", result.stan_code)
        self.assertEqual(result.stan_code.count("log(sum(inv(s_sub_weft)))"), 2)

        orig_target = StanTarget(original, data, seed=911)
        rep_target = StanTarget(rewritten, data, seed=911)
        self.assertEqual(rep_target.dimension, orig_target.dimension)
        self.assertLess(_verify_exact_jacobian_equivalence(orig_target, rep_target, MIXED_PARAMS, trials=6), 1e-5)

    def test_wide_blocks_get_element_weights_end_to_end(self):
        data = _wide_data()
        exact = _drift_precisions(data)
        self.assertGreater(exact.max() / exact.min(), 50.0)

        target = StanTarget(compiled_fixture("collatz_centered"), data, seed=911)
        insights = diagnose(target, threads=1, seed=911)
        by_name = {c.group_name: c for c in insights.centering_weights}
        drift, diffusion = by_name["log_mu"], by_name["log_v"]
        self.assertTrue(drift.heterogeneous)
        self.assertFalse(diffusion.heterogeneous)
        # The median calls this block non-centered; its best-informed elements are mostly centered.
        self.assertLess(drift.lambda_weight, 0.5)
        self.assertGreater(drift.lambda_range[1], 0.6)
        self.assertLess(drift.lambda_range[0], 0.2)
        self.assertEqual(drift.classification, "partial_centering_recommended")
        self.assertIn("per-element partial centering", drift.recommendation)
        self.assertIn("elements ", insights.summary())
        estimated = np.asarray(drift.element_likelihood_precisions)
        self.assertEqual(estimated.shape, exact.shape)
        # The precisions that matter are the large ones, and those are estimated to a few percent.
        top = np.argsort(exact)[-3:]
        np.testing.assert_allclose(estimated[top], exact[top], rtol=0.15)
        self.assertEqual(len(diffusion.element_likelihood_precisions), int(data["B"]))
        self.assertIn("heterogeneous", drift.to_dict())

        guided_path = Path(self.tmp.name) / "collatz_wide_guided.stan"
        guided = reparameterize_stan(FIXTURE / "collatz_centered.stan", insights=insights, output_path=guided_path)
        self.assertEqual({a.kind for a in guided.applied}, {"conjugate_hypermean"})
        self.assertIn("one centering weight per element", guided.applied[0].description)
        self.assertNotIn("per element", guided.applied[1].description)
        self.assertEqual(guided.stan_code.count("vector[B] w_weft = ["), 1)
        scalar = re.findall(r"real s_sub_weft = sig_weft / sqrt\(1\.0 \+ ([0-9.eE+-]+) \* sig_sq_weft\)", guided.stan_code)
        self.assertEqual(len(scalar), 1)
        self.assertGreater(float(scalar[0]), 50.0)
        self.assertLess(float(scalar[0]), 200.0)                 # log_v: n / 2 = 100 in every block

        guided_target = StanTarget(guided_path, data, seed=911)
        self.assertLess(_verify_exact_jacobian_equivalence(target, guided_target, COLLATZ_PARAMS), 1e-5)

        # k_hat is 0.25 to 0.48 over three seeds with element weights and 0.39 to 0.59 with the
        # block median; the unguided rewrite gives 1.0 to 1.7.
        with warnings.catch_warnings():
            warnings.simplefilter("error", WeftDiagnosticWarning)
            vi = fit_sr_vi(guided_target, draws=2000, threads=1, seed=911)
        self.assertEqual(vi.reliability()["status"], "reliable")
        self.assertLess(float(vi["tau_mu"].mean()), 0.03)        # reference 0.009; unguided charts report 0.07 to 0.19

        # With the rule switched off the same advice gives one weight for the block.
        with mock.patch.object(insights_module, "CENTERING_SPREAD_LIMIT", float("inf")):
            pooled = diagnose(target, threads=1, seed=911)
        self.assertFalse(any(c.heterogeneous for c in pooled.centering_weights))
        pooled_code = reparameterize_stan(FIXTURE / "collatz_centered.stan", insights=pooled).stan_code
        self.assertNotIn("w_weft", pooled_code)


if __name__ == "__main__":
    unittest.main()
