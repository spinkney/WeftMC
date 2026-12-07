"""Tests for ergonomic Stan API (fit_sr_vi, sample_ensemble, sample_stan, to_dict, nested R-hat, CLI)."""
from __future__ import annotations

import contextlib
import io
import unittest
from unittest.mock import patch

import numpy as np

from tests.stan_models import compiled_fixture
from weftmc import (
    StanTarget,
    extract_structured_draws,
    fit_sr_vi,
    sample,
    sample_ensemble,
    sample_stan,
    summarize_draws,
)
from weftmc.cli import main as cli_main

INLINE_MATRIX_STAN = """
data {
  int<lower=1> R;
  int<lower=1> C;
  matrix[R, C] y;
}
parameters {
  real mu;
  matrix[R, C] b;
}
transformed parameters {
  vector[R] row_sum;
  for (r in 1:R) {
    row_sum[r] = sum(b[r]);
  }
}
model {
  mu ~ normal(1.5, 0.5);
  to_vector(b) ~ normal(mu, 0.4);
  to_vector(y) ~ normal(to_vector(b), 0.3);
}
"""


class TestErgonomicApi(unittest.TestCase):
    def test_inline_stan_fit_sr_vi_and_structured_to_dict(self):
        y = [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]
        data = {"R": 2, "C": 3, "y": y}

        vi = fit_sr_vi(INLINE_MATRIX_STAN, data=data, draws=600, threads=2, seed=42)
        self.assertFalse(bool(vi.diagnostics.get("ensemble_refinement", {}).get("enabled", False)))

        d_vi = vi.to_dict()
        self.assertEqual(d_vi["mu"].shape, (600,))
        self.assertEqual(d_vi["b"].shape, (600, 2, 3))
        self.assertEqual(d_vi["row_sum"].shape, (600, 2))
        np.testing.assert_allclose(d_vi["b"].sum(axis=-1), d_vi["row_sum"], atol=1e-10)
        np.testing.assert_allclose(vi["b"], d_vi["b"])
        # Posterior entries of b[r, c] should track y[r, c] in exact (R, C) layout (not transposed)
        post_b = d_vi["b"].mean(axis=0)
        self.assertLess(post_b[0, 1], post_b[1, 0])

        d_params_only = vi.to_dict(outputs=False)
        self.assertIn("b", d_params_only)
        self.assertNotIn("row_sum", d_params_only)

    def test_sample_ensemble_and_sample_stan_and_nested_rhat_fallback(self):
        simplex_lib = compiled_fixture("simplex")

        fit_ens = sample_ensemble(simplex_lib, chains=32, draws=25, threads="max", seed=77)
        self.assertEqual(fit_ens.unconstrained.shape, (32, 25, 4))
        self.assertEqual(fit_ens.draws.shape, (32, 25, 5))
        self.assertTrue(bool(fit_ens.diagnostics["ensemble_warmup"]))
        np.testing.assert_allclose(fit_ens["p"].sum(axis=-1), 1.0, atol=1e-12)

        txt = fit_ens.summary()
        self.assertIn("rhat_nest", txt)
        rows_default = fit_ens.posterior_summary()
        self.assertTrue(all(r["r_hat_nested"] is not None and r["r_hat_nested"] < 1.08 for r in rows_default))

        # Verify pure-NumPy nested R-hat fallback when arviz_stats is unavailable
        import builtins

        real_import = builtins.__import__

        def _no_arviz(name, *args, **kwargs):
            if name.startswith("arviz_stats"):
                raise ImportError("simulated missing arviz_stats")
            return real_import(name, *args, **kwargs)

        with patch("builtins.__import__", side_effect=_no_arviz):
            rows_np = summarize_draws(fit_ens.draws, fit_ens.parameter_labels())
        for r_def, r_np in zip(rows_default, rows_np):
            self.assertIsNotNone(r_np["r_hat_nested"])
            self.assertAlmostEqual(r_def["r_hat_nested"], r_np["r_hat_nested"], delta=0.03)
            self.assertAlmostEqual(r_def["r_hat"], r_np["r_hat"], delta=0.03)

        # Standard 4-chain sample_stan and raw sample(..., starts=None)
        fit_4 = sample_stan(simplex_lib, chains=4, draws=80, warmup=60, threads=2, seed=77)
        self.assertEqual(fit_4.draws.shape, (4, 80, 5))
        self.assertNotIn("rhat_nest", fit_4.summary())

        unc_auto, info_auto = sample(simplex_lib, chains=16, draws=20, threads=2, seed=77)
        self.assertEqual(unc_auto.shape, (16, 20, 4))
        self.assertTrue(bool(info_auto["ensemble_warmup"]))

    def test_cli_without_out_prints_posterior_tables(self):
        simplex_lib = compiled_fixture("simplex")

        buf_vi = io.StringIO()
        with contextlib.redirect_stdout(buf_vi):
            cli_main(["vi", str(simplex_lib), "--draws", "300", "--refine", "never", "--threads", "2"])
        out_vi = buf_vi.getvalue()
        self.assertIn("VariationalResult:", out_vi)
        self.assertIn("p[1]", out_vi)

        buf_mc = io.StringIO()
        with contextlib.redirect_stdout(buf_mc):
            cli_main(["sample", str(simplex_lib), "--chains", "16", "--draws", "20", "--threads", "max"])
        out_mc = buf_mc.getvalue()
        self.assertIn("SampleResult: 16 chains x 20 draws", out_mc)
        self.assertIn("rhat_nest", out_mc)


if __name__ == "__main__":
    unittest.main()
