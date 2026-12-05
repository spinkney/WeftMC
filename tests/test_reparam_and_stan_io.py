"""Tests for automatic Stan schema discovery, Reparameterization Advisor rules, and reparameterize_stan."""
from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from weftmc import StanTarget, VariationalResult, fit_vi, format_summary_table, reparameterize_stan, sample, summarize_draws


def _verify_exact_jacobian_equivalence(
    orig_target: StanTarget,
    rep_target: StanTarget,
    param_names_orig: list[str],
    *,
    trials: int = 5,
    seed: int = 42,
) -> float:
    """Verify log p_rep(u) == log p_orig(T(u)) + log|det dT/du| + const across random points."""
    rep_tp_names = list(rep_target.model.param_names(include_tp=True, include_gq=False))
    tp_idx = {n: i for i, n in enumerate(rep_tp_names)}

    def map_u_to_v(u: np.ndarray) -> np.ndarray:
        tp = rep_target.model.param_constrain(u, include_tp=True, include_gq=False)
        d_json: dict = {}
        for pname in param_names_orig:
            if pname in tp_idx:
                d_json[pname] = float(tp[tp_idx[pname]])
            else:
                elems = []
                k = 1
                while f"{pname}.{k}" in tp_idx:
                    elems.append(float(tp[tp_idx[f"{pname}.{k}"]]))
                    k += 1
                d_json[pname] = elems
        return orig_target.model.param_unconstrain_json(json.dumps(d_json))

    rng = np.random.default_rng(seed)
    dim = rep_target.dimension
    eps = 1e-6
    deltas = []
    for _ in range(trials):
        u = rng.normal(scale=0.5, size=dim)
        v = map_u_to_v(u)
        j_mat = np.column_stack(
            [
                (map_u_to_v(u + eps * np.eye(dim)[j]) - map_u_to_v(u - eps * np.eye(dim)[j])) / (2.0 * eps)
                for j in range(dim)
            ]
        )
        _, logabsdet = np.linalg.slogdet(j_mat)
        lp_rep = float(rep_target.evaluate(u[None, :], score=True)[0][0])
        lp_orig = float(orig_target.evaluate(v[None, :], score=True)[0][0])
        deltas.append(lp_rep - (lp_orig + float(logabsdet)))
    return float(np.ptp(deltas))


class ReparamAndStanIoTests(unittest.TestCase):
    def test_gamma_shape_mean_orthogonal_reparam_and_equivalence(self):
        stan_src = """
data {
  int<lower=1> N;
  vector<lower=0>[N] y;
}
parameters {
  real<lower=0> alpha;
  real<lower=0> beta;
}
model {
  alpha ~ lognormal(0, 1);
  beta ~ lognormal(0, 1);
  y ~ gamma(alpha, beta);
}
"""
        rng = np.random.default_rng(3220)
        y_obs = rng.gamma(shape=2.5, scale=1.0 / 4.0, size=120).tolist()
        data = {"N": 120, "y": y_obs}

        with tempfile.TemporaryDirectory() as tmp:
            p_orig = Path(tmp) / "gamma_orig.stan"
            p_rep = Path(tmp) / "gamma_reparam.stan"
            p_orig.write_text(stan_src)

            t_orig = StanTarget(p_orig, data, seed=11)
            vi_orig = fit_vi(t_orig, draws=800, threads=1, transport="affine", seed=11)
            kinds = {t.kind for t in vi_orig.insights.reparameterizations}
            self.assertIn("gamma_shape_mean_orthogonal", kinds)

            rep_res = vi_orig.reparameterize_stan(output_path=p_rep)
            self.assertTrue(rep_res.changed)
            self.assertEqual(rep_res.applied[0].kind, "gamma_shape_mean_orthogonal")

            t_rep = StanTarget(p_rep, data, seed=11)
            ptp = _verify_exact_jacobian_equivalence(t_orig, t_rep, ["alpha", "beta"])
            self.assertLess(ptp, 1e-8)

            vi_rep = fit_vi(t_rep, draws=800, threads=1, transport="affine", seed=11)
            # In orthogonal (log alpha, log mu) coordinates, ridge ratio drops from ~2.27 (r=0.90) to ~1.0!
            self.assertGreater(float(np.max(vi_orig.ridge_ratios)), 2.0)
            self.assertLess(float(np.max(vi_rep.ridge_ratios)), 1.10)

    def test_cauchy_and_inv_gamma_reparam_equivalence(self):
        stan_src = """
data {
  int<lower=1> N;
  vector[N] y;
}
parameters {
  real theta;
  real<lower=0> sigma_sq;
}
model {
  theta ~ cauchy(0.0, 2.5);
  target += scaled_inv_chi_square_lpdf(sigma_sq | 2.0, 1.0);
  y ~ normal(theta, sqrt(sigma_sq));
}
"""
        data = {"N": 6, "y": [3.2, 3.8, 2.9, 4.1, 3.5, 3.4]}
        with tempfile.TemporaryDirectory() as tmp:
            p_orig = Path(tmp) / "cauchy_ig.stan"
            p_rep = Path(tmp) / "cauchy_ig_rep.stan"
            p_orig.write_text(stan_src)

            t_orig = StanTarget(p_orig, data, seed=31)
            rep_res = reparameterize_stan(p_orig, output_path=p_rep)
            applied_kinds = {a.kind for a in rep_res.applied}
            self.assertEqual(applied_kinds, {"cauchy_tan_reparam", "inv_gamma_softplus_precision"})

            t_rep = StanTarget(p_rep, data, seed=31)
            ptp = _verify_exact_jacobian_equivalence(t_orig, t_rep, ["theta", "sigma_sq"])
            self.assertLess(ptp, 1e-8)

    def test_uncentered_exponential_hyperprior_reparam_and_overflow_safety(self):
        stan_src = """
data {
  int<lower=1> K;
  vector[K] y;
}
parameters {
  real<lower=0> lam;
  real<lower=0> sigma;
  real mu;
  vector[K] alpha;
}
model {
  lam ~ exponential(1.0);
  sigma ~ exponential(lam);
  mu ~ normal(0.0, 2.0);
  alpha ~ normal(mu, sigma);
  y ~ normal(alpha, 0.5);
}
"""
        rng = np.random.default_rng(21224)
        y_obs = (1.2 + rng.normal(scale=0.6, size=8)).tolist()
        data = {"K": 8, "y": y_obs}

        with tempfile.TemporaryDirectory() as tmp:
            p_orig = Path(tmp) / "exp_hier.stan"
            p_rep = Path(tmp) / "exp_hier_reparam.stan"
            p_orig.write_text(stan_src)

            t_orig = StanTarget(p_orig, data, seed=21)
            vi_orig = fit_vi(t_orig, draws=500, threads=1, transport="affine", seed=21)
            kinds = {t.kind for t in vi_orig.insights.reparameterizations}
            self.assertIn("uncentered_exponential_icdf", kinds)

            rep_res = reparameterize_stan(p_orig, insights=vi_orig.insights, output_path=p_rep)
            applied_kinds = {a.kind for a in rep_res.applied}
            self.assertIn("uncentered_exponential_icdf", applied_kinds)
            self.assertIn("conjugate_hypermean", applied_kinds)

            t_rep = StanTarget(p_rep, data, seed=21)
            ptp = _verify_exact_jacobian_equivalence(t_orig, t_rep, ["lam", "sigma", "mu", "alpha"])
            self.assertLess(ptp, 1e-7)

            # Overflow/underflow safety at z = +40 (where inv_logit(40) == 1.0 in float64 would crash -log(u)):
            extreme = np.zeros((1, t_rep.dimension))
            extreme[0, 0] = 40.0
            extreme[0, 1] = 40.0
            lp_ext, gr_ext = t_rep.evaluate(extreme, score=True, strict=False)
            self.assertTrue(np.isfinite(lp_ext[0]))
            self.assertTrue(np.all(np.isfinite(gr_ext[0])))

            # Verify automatic parameter_labels(), format_posterior_table(), and save_csv():
            vi_rep = fit_vi(t_rep, draws=400, threads=1, transport="affine", seed=21)
            tbl = vi_rep.format_posterior_table(prefixes=("mu", "sigma", "lam", "alpha["))
            self.assertIn("alpha[1]", tbl)
            csv_path = Path(tmp) / "draws.csv"
            vi_rep.save_csv(csv_path)
            self.assertTrue(csv_path.is_file())

    def test_all_repo_stan_models_compile_and_preserve_jacobians(self):
        import bridgestan
        import subprocess

        repo_root = Path(__file__).resolve().parents[1]
        bs_dir = Path(bridgestan.compile.get_bridgestan_path())
        stanc_bin = bs_dir / "bin" / "stanc"
        self.assertTrue(stanc_bin.is_file())

        stan_files = []
        for sub in ("benchmarks/cases", "examples", "tests/fixtures"):
            stan_files.extend(sorted((repo_root / sub).rglob("*.stan")))
        self.assertGreaterEqual(len(stan_files), 38)

        transformed_by_rel: dict[str, tuple[Path, list[str]]] = {}
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            for idx, sf in enumerate(stan_files):
                rel = str(sf.relative_to(repo_root))
                res = reparameterize_stan(sf)
                out_stan = tmp_p / f"check_{idx}.stan"
                out_hpp = tmp_p / f"check_{idx}.hpp"
                out_stan.write_text(res.stan_code)
                proc = subprocess.run([str(stanc_bin), str(out_stan), f"--o={out_hpp}"], capture_output=True, text=True)
                self.assertEqual(proc.returncode, 0, f"stanc failed on {rel}: {proc.stderr}")
                if res.changed:
                    transformed_by_rel[rel] = (sf, [a.kind for a in res.applied])

            # Ensure already-well-parameterized models are not falsely rewritten:
            for clean_rel in (
                "benchmarks/cases/dogs-dogs/dogs.stan",
                "benchmarks/cases/sblrc-blr/blr.stan",
                "benchmarks/cases/gp_pois_regr-gp_pois_regr/gp_pois_regr.stan",
                "benchmarks/cases/eight_schools-eight_schools_noncentered/eight_schools_noncentered.stan",
                "benchmarks/cases/loss_curves-losscurve_sislob/losscurve_sislob.stan",
            ):
                self.assertNotIn(clean_rel, transformed_by_rel)

            # Verify exact Jacobian equivalence and VI improvement on key transformed repo models:
            jac_checks = [
                ("benchmarks/cases/arma-arma11/arma11.stan", "benchmarks/cases/arma-arma11/data.json"),
                (
                    "benchmarks/cases/eight_schools-eight_schools_centered/eight_schools_centered.stan",
                    "benchmarks/cases/eight_schools-eight_schools_centered/data.json",
                ),
                ("examples/sir.stan", "examples/sir_data.json"),
                ("tests/fixtures/funnel.stan", "{}"),
            ]
            for j_idx, (s_rel, d_rel) in enumerate(jac_checks):
                self.assertIn(s_rel, transformed_by_rel)
                sf = repo_root / s_rel
                df = (repo_root / d_rel) if d_rel != "{}" else "{}"
                rep_stan = tmp_p / f"rep_{j_idx}_{sf.name}"
                reparameterize_stan(sf, output_path=rep_stan)
                t_orig = StanTarget(sf, df, seed=911)
                t_rep = StanTarget(rep_stan, df, seed=911)
                self.assertEqual(t_orig.dimension, t_rep.dimension)

                orig_names = list(t_orig.model.param_names())
                rep_names = list(t_rep.model.param_names(include_tp=True, include_gq=False))
                col_idx = [rep_names.index(nm) for nm in orig_names]

                def map_rep_to_orig(u: np.ndarray) -> np.ndarray:
                    c_all = t_rep.model.param_constrain(u, include_tp=True, include_gq=False)
                    return t_orig.model.param_unconstrain(np.ascontiguousarray(c_all[col_idx], dtype=np.float64))

                rng = np.random.default_rng(700 + j_idx)
                d = t_rep.dimension
                eps = 1e-6
                deltas = []
                for _ in range(4):
                    u = rng.normal(scale=0.25, size=d)
                    v = map_rep_to_orig(u)
                    j_mat = np.column_stack(
                        [
                            (map_rep_to_orig(u + eps * np.eye(d)[j]) - map_rep_to_orig(u - eps * np.eye(d)[j]))
                            / (2.0 * eps)
                            for j in range(d)
                        ]
                    )
                    sign, logdet = np.linalg.slogdet(j_mat)
                    self.assertGreater(abs(sign), 0.5)
                    lp_rep = t_rep.model.log_density(u, propto=False, jacobian=True)
                    lp_orig = t_orig.model.log_density(v, propto=False, jacobian=True)
                    deltas.append((lp_rep - float(logdet)) - lp_orig)
                self.assertLess(float(np.ptp(deltas)), 1e-8, f"Jacobian mismatch on {s_rel}")

    def test_sample_warm_started_from_weftvi_and_npz(self):
        repo_root = Path(__file__).resolve().parents[1]
        sf = repo_root / "benchmarks/cases/eight_schools-eight_schools_centered/eight_schools_centered.stan"
        df = repo_root / "benchmarks/cases/eight_schools-eight_schools_centered/data.json"
        with tempfile.TemporaryDirectory() as tmp:
            rep_stan = Path(tmp) / "es_reparam.stan"
            reparameterize_stan(sf, output_path=rep_stan)
            target = StanTarget(rep_stan, df, seed=911)
            vi_res = fit_vi(target, draws=512, threads=2, transport="affine", seed=911)
            npz_path = Path(tmp) / "es_vi.npz"
            vi_res.save_npz(npz_path)

            draws_vi, info_vi = sample(target, vi_res, chains=2, draws=120, warmup=80, threads=2, seed=911)
            self.assertEqual(draws_vi.shape, (2, 120, target.dimension))

            loaded_vi = VariationalResult.load_npz(npz_path, target=target)
            self.assertEqual(loaded_vi.mean.shape, (target.dimension,))
            draws_npz, info_npz = sample(target, npz_path, chains=2, draws=120, warmup=80, threads=2, seed=911)
            self.assertEqual(draws_npz.shape, (2, 120, target.dimension))
            self.assertIn(info_npz["production_kernel"], ("variational_mtm", "nuts", "gist"))

            out_3d = target.transform(draws_npz, outputs=True, seed=911)
            labels = target.parameter_labels(include_tp=True, include_gq=True)
            rows_3d = summarize_draws(out_3d, labels, ci_prob=0.89)
            self.assertEqual(len(rows_3d), len(labels))
            self.assertIsNotNone(rows_3d[0]["ess_tail"])
            self.assertIsNotNone(rows_3d[0]["r_hat"])
            txt_3d = format_summary_table(rows_3d, ci_prob=0.89)
            self.assertIn("ess_tail", txt_3d)
            self.assertIn("r_hat", txt_3d)

    def test_size_two_vector_relative_reparam_and_equivalence(self):
        stan_hier2 = """
data {
  real y1;
  real y2;
}
parameters {
  real mu;
  real<lower=0> tau;
  vector[2] theta;
}
model {
  mu ~ normal(0, 5);
  tau ~ exponential(1);
  theta ~ normal(mu, tau);
  y1 ~ normal(theta[1], 0.05);
  y2 ~ normal(theta[2], 2.0);
}
"""
        stan_s2z2 = """
data {
  real y1;
  real y2;
}
parameters {
  real alpha;
  sum_to_zero_vector[2] beta;
}
model {
  alpha ~ normal(0, 10);
  beta ~ normal(0, 1);
  y1 ~ normal(alpha + beta[1], 0.1);
  y2 ~ normal(alpha + beta[2], 2.0);
}
"""
        stan_ridge2 = """
data {
  real y1;
  real y2;
}
parameters {
  real alpha;
  vector[2] beta;
}
model {
  alpha ~ normal(0, 5);
  beta ~ normal(0, 2);
  y1 ~ normal(alpha + beta[1], 0.05);
  y2 ~ normal(alpha + beta[2], 0.25);
}
"""
        data_pair = {"y1": 1.5, "y2": -0.5}
        with tempfile.TemporaryDirectory() as tmp:
            # 1. Size-2 hierarchical vector: never emits sum_to_zero_vector[2], preserves exact posterior.
            rep1 = reparameterize_stan(stan_hier2)
            self.assertNotIn("sum_to_zero_vector", rep1.stan_code)
            self.assertIn("relative_pair_reparam", [a.kind for a in rep1.applied])
            f1_orig = Path(tmp) / "h2_orig.stan"
            f1_rep = Path(tmp) / "h2_rep.stan"
            f1_orig.write_text(stan_hier2)
            f1_rep.write_text(rep1.stan_code)
            t1_orig = StanTarget(f1_orig, data_pair, seed=11)
            t1_rep = StanTarget(f1_rep, data_pair, seed=11)
            orig_names1 = list(t1_orig.model.param_names(include_tp=False, include_gq=False))
            rep_all1 = list(t1_rep.model.param_names(include_tp=True, include_gq=False))
            idx1 = [rep_all1.index(nm) for nm in orig_names1]

            def map1(u_vec: np.ndarray) -> np.ndarray:
                c_all = t1_rep.model.param_constrain(u_vec, include_tp=True, include_gq=False)
                return t1_orig.model.param_unconstrain(np.asarray(c_all[idx1], dtype=np.float64))

            rng = np.random.default_rng(123)
            eps = 1e-6
            d1 = t1_rep.dimension
            deltas1 = []
            for _ in range(5):
                u = rng.normal(scale=0.3, size=d1)
                v = map1(u)
                jm = np.column_stack([(map1(u + eps * np.eye(d1)[j]) - map1(u - eps * np.eye(d1)[j])) / (2 * eps) for j in range(d1)])
                sgn, ldet = np.linalg.slogdet(jm)
                self.assertGreater(abs(sgn), 0.5)
                deltas1.append((t1_rep.model.log_density(u, propto=False, jacobian=True) - float(ldet)) - t1_orig.model.log_density(v, propto=False, jacobian=True))
            self.assertLess(float(np.ptp(deltas1)), 1e-9)

            # 2. Explicit (alpha, sum_to_zero_vector[2] beta): decouples strong anti-diagonal correlation.
            rep2 = reparameterize_stan(stan_s2z2)
            self.assertNotIn("sum_to_zero_vector", rep2.stan_code)
            self.assertIn("relative_pair_reparam", [a.kind for a in rep2.applied])
            f2_orig = Path(tmp) / "s2_orig.stan"
            f2_rep = Path(tmp) / "s2_rep.stan"
            f2_orig.write_text(stan_s2z2)
            f2_rep.write_text(rep2.stan_code)
            t2_orig = StanTarget(f2_orig, data_pair, seed=22)
            t2_rep = StanTarget(f2_rep, data_pair, seed=22)

            vi2_orig = fit_vi(t2_orig, draws=1024, threads=2, seed=22)
            vi2_rep = fit_vi(t2_rep, draws=1024, threads=2, seed=22)
            corr_orig = abs(float(np.corrcoef(vi2_orig.proposal_draws.T)[0, 1]))
            corr_rep = abs(float(np.corrcoef(vi2_rep.proposal_draws.T)[0, 1]))
            self.assertGreater(corr_orig, 0.90)
            self.assertLess(corr_rep, 0.25)

            orig_names2 = list(t2_orig.model.param_names(include_tp=False, include_gq=False))
            rep_all2 = list(t2_rep.model.param_names(include_tp=True, include_gq=False))
            idx2 = [rep_all2.index(nm) for nm in orig_names2]

            def map2(u_vec: np.ndarray) -> np.ndarray:
                c_all = t2_rep.model.param_constrain(u_vec, include_tp=True, include_gq=False)
                return t2_orig.model.param_unconstrain(np.asarray(c_all[idx2], dtype=np.float64))

            d2 = t2_rep.dimension
            deltas2 = []
            for _ in range(5):
                u = rng.normal(scale=0.5, size=d2)
                v = map2(u)
                jm = np.column_stack([(map2(u + eps * np.eye(d2)[j]) - map2(u - eps * np.eye(d2)[j])) / (2 * eps) for j in range(d2)])
                sgn, ldet = np.linalg.slogdet(jm)
                self.assertGreater(abs(sgn), 0.5)
                deltas2.append((t2_rep.model.log_density(u, propto=False, jacobian=True) - float(ldet)) - t2_orig.model.log_density(v, propto=False, jacobian=True))
            self.assertLess(float(np.ptp(deltas2)), 1e-8)

            # 3. PosteriorInsights on a 2-element ridge recommends relative parameterization, not s2z[2].
            f3 = Path(tmp) / "r2.stan"
            f3.write_text(stan_ridge2)
            t3 = StanTarget(f3, data_pair, seed=33)
            vi3 = fit_vi(t3, draws=1024, threads=2, seed=33)
            self.assertGreaterEqual(len(vi3.insights.s2z_ridges), 1)
            rec_txt = vi3.insights.s2z_ridges[0].recommendation
            self.assertIn("relative to", rec_txt)
            self.assertNotIn("Apply sum_to_zero_vector", rec_txt)

    def test_external_cpp_user_header_derivative_specialization(self):
        hdr_code = """
#pragma once
#include <stan/math.hpp>

template <typename T, stan::require_arithmetic_t<T>* = nullptr>
inline double sq_ext(const T& x, std::ostream* pstream__) {
  return static_cast<double>(x) * static_cast<double>(x);
}

inline stan::math::var sq_ext(const stan::math::var& x, std::ostream* pstream__) {
  const double xv = x.val();
  stan::math::var res(xv * xv);
  stan::math::reverse_pass_callback([x, res, xv]() mutable {
    x.adj() += 2.0 * xv * res.adj();
  });
  return res;
}
"""
        stan_ext = """
functions {
  real sq_ext(real x);
}
parameters {
  real x;
}
model {
  target += -0.5 * sq_ext(x - 1.5);
}
"""
        with tempfile.TemporaryDirectory() as tmp:
            hp = Path(tmp) / "sq_ext.hpp"
            sp = Path(tmp) / "ext_m.stan"
            hp.write_text(hdr_code)
            sp.write_text(stan_ext)
            tgt = StanTarget(sp, "{}", user_header=hp, seed=7)
            lp, grad = tgt.model.log_density_gradient(np.array([2.5]), propto=False, jacobian=True)
            self.assertAlmostEqual(float(lp), -0.5, places=12)
            self.assertAlmostEqual(float(grad[0]), -1.0, places=12)

    def test_automatic_vi_ensemble_refinement_recovers_curved_posterior_moments(self):
        # Exact moments: z1 ~ N(0, 1.5), z2 | z1 ~ N(0.5 * (z1^2 - 2.25), 0.35)
        # => E[z1] = 0, SD[z1] = 1.5; E[z2] = 0, Var[z2] = 0.25 * (2 * 1.5^4) + 0.35^2 = 2.65375 => SD[z2] = 1.6290.
        stan_banana = """
parameters {
  real z1;
  real z2;
}
model {
  z1 ~ normal(0.0, 1.5);
  z2 ~ normal(0.5 * (square(z1) - 2.25), 0.35);
}
"""
        with tempfile.TemporaryDirectory() as tmp:
            sp = Path(tmp) / "banana.stan"
            sp.write_text(stan_banana)
            t1 = StanTarget(sp, "{}", seed=51)
            t4 = StanTarget(sp, "{}", seed=51)

            vi_unrefined = fit_vi(t1, draws=1500, threads=1, transport="affine", refine=False, seed=911)
            self.assertGreater(vi_unrefined.psis["k_hat"], 0.5)
            self.assertFalse(vi_unrefined.diagnostics["ensemble_refinement"]["enabled"])
            sd2_unref = float(np.std(vi_unrefined.draws[:, 1], ddof=1))
            self.assertLess(sd2_unref, 0.90)  # Gaussian VI compresses SD[z2] = 1.63 by >2x

            vi_auto_1 = fit_vi(t1, draws=1600, threads=1, transport="affine", seed=911)
            vi_auto_4 = fit_vi(t4, draws=1600, threads=4, transport="affine", seed=911)
            self.assertTrue(vi_auto_1.diagnostics["ensemble_refinement"]["enabled"])
            self.assertGreater(vi_auto_1.diagnostics["ensemble_refinement"]["gradient_calls"], 0)
            np.testing.assert_array_equal(vi_auto_1.draws, vi_auto_4.draws)

            m1, m2 = np.mean(vi_auto_1.draws, axis=0)
            sd1, sd2 = np.std(vi_auto_1.draws, axis=0, ddof=1)
            self.assertAlmostEqual(float(m1), 0.0, delta=0.25)
            self.assertAlmostEqual(float(m2), 0.0, delta=0.35)
            self.assertAlmostEqual(float(sd1), 1.5, delta=0.25)
            self.assertAlmostEqual(float(sd2), 1.6290, delta=0.45)


if __name__ == "__main__":
    unittest.main()
