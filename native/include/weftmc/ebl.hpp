#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

#include "weftmc/core.hpp"
#include "weftmc/stein_vi.hpp"

namespace weftmc {
namespace ebl {

struct BlockSpec {
  std::size_t dim = 0;
  std::vector<std::size_t> globals;              // len = g_dim
  std::vector<std::vector<std::size_t>> blocks;  // K disjoint local blocks
  std::size_t b_max = 0;
  std::size_t total_L_elems = 0;                 // sum_k b_k * b_k
  std::vector<std::size_t> L_offsets;            // len = K + 1
  std::size_t d_local = 0;
};

// Lower-triangular Cholesky decomposition of symmetric n x n matrix A (row-major).
// Returns true iff A is strictly SPD with min(diag(L)) > min_diag.
inline bool try_cholesky(std::size_t n, const double* A, double* L, double min_diag) {
  std::memset(L, 0, n * n * sizeof(double));
  for (std::size_t i = 0; i < n; ++i) {
    for (std::size_t j = 0; j <= i; ++j) {
      double s = A[i * n + j];
      for (std::size_t k = 0; k < j; ++k) {
        s -= L[i * n + k] * L[j * n + k];
      }
      if (i == j) {
        if (!std::isfinite(s) || s <= min_diag * min_diag) return false;
        L[i * n + i] = std::sqrt(s);
      } else {
        L[i * n + j] = s / L[j * n + j];
      }
    }
  }
  return true;
}

// Deterministic symmetric Jacobi eigendecomposition of symmetric n x n matrix A (row-major).
// Outputs eigenvalues in evals (len n) and eigenvectors as columns of V (row-major n x n: V[r*n + c]).
inline void symmetric_jacobi_eigh(std::size_t n, const double* A_in,
                                  std::vector<double>& evals,
                                  std::vector<double>& V) {
  std::vector<double> A(A_in, A_in + n * n);
  V.assign(n * n, 0.0);
  for (std::size_t i = 0; i < n; ++i) V[i * n + i] = 1.0;

  if (n <= 1) {
    evals.assign(1, n == 1 ? A[0] : 0.0);
    return;
  }

  const int max_sweeps = 60;
  for (int sweep = 0; sweep < max_sweeps; ++sweep) {
    double max_off = 0.0;
    for (std::size_t p = 0; p < n; ++p) {
      for (std::size_t q = p + 1; q < n; ++q) {
        const double a = std::abs(A[p * n + q]);
        if (a > max_off) max_off = a;
      }
    }
    if (max_off <= 1e-13) break;

    for (std::size_t p = 0; p < n; ++p) {
      for (std::size_t q = p + 1; q < n; ++q) {
        const double apq = A[p * n + q];
        if (std::abs(apq) <= 1e-15 * std::max(1.0, max_off)) continue;
        const double app = A[p * n + p];
        const double aqq = A[q * n + q];
        const double tau = (aqq - app) / (2.0 * apq);
        const double t = (tau >= 0.0)
            ? (1.0 / (tau + std::hypot(1.0, tau)))
            : (-1.0 / (-tau + std::hypot(1.0, tau)));
        const double c = 1.0 / std::hypot(1.0, t);
        const double s = t * c;

        A[p * n + p] = app - t * apq;
        A[q * n + q] = aqq + t * apq;
        A[p * n + q] = 0.0;
        A[q * n + p] = 0.0;

        for (std::size_t r = 0; r < n; ++r) {
          if (r == p || r == q) continue;
          const double arp = A[r * n + p];
          const double arq = A[r * n + q];
          const double nrp = c * arp - s * arq;
          const double nrq = s * arp + c * arq;
          A[r * n + p] = nrp;
          A[p * n + r] = nrp;
          A[r * n + q] = nrq;
          A[q * n + r] = nrq;
        }
        for (std::size_t r = 0; r < n; ++r) {
          const double vrp = V[r * n + p];
          const double vrq = V[r * n + q];
          V[r * n + p] = c * vrp - s * vrq;
          V[r * n + q] = s * vrp + c * vrq;
        }
      }
    }
  }

  evals.resize(n);
  for (std::size_t i = 0; i < n; ++i) evals[i] = A[i * n + i];
}

// Compute SPD lower-triangular Cholesky L of symmetric n x n matrix H.
// When saddle_free = true (used for Newton search directions), negative eigenvalues are
// reflected to |lambda| (Dauphin saddle-free Newton) rather than crushed to a tiny floor,
// preventing 10^7-amplified orthogonal explosions in non-convex regions (e.g. log-scale GPs).
inline double spd_cholesky_block(std::size_t n, const double* H_in, double* L_out,
                                 double floor_rel, double floor_abs, bool& was_floored,
                                 bool saddle_free = false) {
  was_floored = false;
  std::vector<double> H(n * n);
  double max_diag = 1.0;
  for (std::size_t i = 0; i < n; ++i) {
    for (std::size_t j = 0; j < n; ++j) {
      const double v = 0.5 * (H_in[i * n + j] + H_in[j * n + i]);
      H[i * n + j] = std::isfinite(v) ? v : (i == j ? 1.0 : 0.0);
    }
    if (std::abs(H[i * n + i]) > max_diag) max_diag = std::abs(H[i * n + i]);
  }

  const double eff_floor = std::max(floor_abs, floor_rel * max_diag);
  if (try_cholesky(n, H.data(), L_out, std::sqrt(eff_floor))) {
    double ld = 0.0;
    for (std::size_t i = 0; i < n; ++i) ld += std::log(L_out[i * n + i]);
    return ld;
  }

  was_floored = true;
  std::vector<double> evals, V;
  symmetric_jacobi_eigh(n, H.data(), evals, V);
  double mx = 1.0;
  for (double e : evals) {
    if (std::isfinite(e) && std::abs(e) > mx) mx = std::abs(e);
  }
  const double fl = std::max(floor_abs, floor_rel * mx);
  for (double& e : evals) {
    if (!std::isfinite(e)) {
      e = fl;
    } else if (saddle_free) {
      e = std::max(std::abs(e), fl);
    } else if (e < fl) {
      e = fl;
    }
  }

  std::vector<double> H_spd(n * n, 0.0);
  for (std::size_t i = 0; i < n; ++i) {
    for (std::size_t j = 0; j <= i; ++j) {
      double s = 0.0;
      for (std::size_t k = 0; k < n; ++k) {
        s += V[i * n + k] * evals[k] * V[j * n + k];
      }
      H_spd[i * n + j] = s;
      H_spd[j * n + i] = s;
    }
  }
  // Tiny jitter safeguard if rounding leaves diagonal slightly shy
  if (!try_cholesky(n, H_spd.data(), L_out, 1e-12)) {
    for (std::size_t i = 0; i < n; ++i) H_spd[i * n + i] += fl;
    try_cholesky(n, H_spd.data(), L_out, 0.0);
  }
  double ld = 0.0;
  for (std::size_t i = 0; i < n; ++i) ld += std::log(std::max(L_out[i * n + i], 1e-15));
  return ld;
}

// Forward substitution: solve L * y = rhs (L is lower-triangular n x n).
inline void solve_lower(std::size_t n, const double* L, const double* rhs, double* y) {
  for (std::size_t i = 0; i < n; ++i) {
    double s = rhs[i];
    for (std::size_t j = 0; j < i; ++j) s -= L[i * n + j] * y[j];
    y[i] = s / L[i * n + i];
  }
}

// Backward substitution: solve L^T * x = y (L is lower-triangular n x n).
inline void solve_upper_transpose(std::size_t n, const double* L, const double* y, double* x) {
  for (std::size_t ii = n; ii-- > 0;) {
    double s = y[ii];
    for (std::size_t j = ii + 1; j < n; ++j) s -= L[j * n + ii] * x[j];
    x[ii] = s / L[ii * n + ii];
  }
}

struct MarginalSolveResult {
  bool valid = false;
  bool was_floored = false;
  double lp = NAN;
  double logdet_L = NAN;
  double marg_val = NAN;
  std::vector<double> q_mode;
  std::vector<double> L_blocks;
};

// Single-point conditional Block-Newton solver with simultaneous block coloring.
// EvalScoreFn signature: bool(const double* q, double& out_lp, double* out_grad)
// returning true iff finite logp and finite score gradient.
template <typename EvalScoreFn>
inline MarginalSolveResult solve_conditional_blocks_one(
    const BlockSpec& spec,
    const double* xg,          // len = spec.globals.size() (nullable if g == 0)
    const double* q_init,      // len = spec.dim
    int max_newton,
    double tol,
    double fd_eps,
    EvalScoreFn&& eval_score) {
  MarginalSolveResult res;
  const std::size_t d = spec.dim;
  const std::size_t K = spec.blocks.size();
  const std::size_t g_dim = spec.globals.size();

  std::vector<double> q(q_init, q_init + d);
  for (std::size_t j = 0; j < g_dim; ++j) {
    if (!std::isfinite(xg[j]) || std::abs(xg[j]) > 35.0) return res;
    q[spec.globals[j]] = xg[j];
  }
  for (double v : q) {
    if (!std::isfinite(v)) return res;
  }

  double lp = NAN;
  std::vector<double> g(d, NAN);
  if (!eval_score(q.data(), lp, g.data())) return res;

  std::vector<double> L_blocks(spec.total_L_elems, 0.0);
  std::vector<double> H_buf(spec.b_max * spec.b_max, 0.0);
  std::vector<double> q_probe(d, 0.0);
  std::vector<double> g_probe(d, 0.0);
  std::vector<double> g_blocks_buf(spec.b_max * d, 0.0);
  std::vector<double> dq(d, 0.0);
  std::vector<double> q_try(d, 0.0);
  std::vector<double> g_try(d, 0.0);
  std::vector<double> g_b(spec.b_max), y_b(spec.b_max), step_b(spec.b_max);

  auto compute_block_hessians_and_factor = [&](bool central, double floor_rel, double floor_abs,
                                               bool saddle_free,
                                               double& out_logdet, bool& out_floored) -> bool {
    // Evaluate perturbed gradients using simultaneous block coloring: b_max (fwd) or 2*b_max (central).
    for (std::size_t c = 0; c < spec.b_max; ++c) {
      std::memcpy(q_probe.data(), q.data(), d * sizeof(double));
      for (std::size_t k = 0; k < K; ++k) {
        if (c < spec.blocks[k].size()) q_probe[spec.blocks[k][c]] += fd_eps;
      }
      double lp_p = NAN;
      if (!eval_score(q_probe.data(), lp_p, g_probe.data())) return false;
      double* col_dst = g_blocks_buf.data() + c * d;
      if (central) {
        std::memcpy(col_dst, g_probe.data(), d * sizeof(double));
        std::memcpy(q_probe.data(), q.data(), d * sizeof(double));
        for (std::size_t k = 0; k < K; ++k) {
          if (c < spec.blocks[k].size()) q_probe[spec.blocks[k][c]] -= fd_eps;
        }
        double lp_m = NAN;
        if (!eval_score(q_probe.data(), lp_m, g_probe.data())) return false;
        const double inv_2h = -0.5 / fd_eps;
        for (std::size_t j = 0; j < d; ++j) {
          col_dst[j] = (col_dst[j] - g_probe[j]) * inv_2h;
        }
      } else {
        const double inv_h = -1.0 / fd_eps;
        for (std::size_t j = 0; j < d; ++j) {
          col_dst[j] = (g_probe[j] - g[j]) * inv_h;
        }
      }
    }

    out_logdet = 0.0;
    out_floored = false;
    for (std::size_t k = 0; k < K; ++k) {
      const auto& blk = spec.blocks[k];
      const std::size_t m = blk.size();
      for (std::size_t c = 0; c < m; ++c) {
        const double* col_c = g_blocks_buf.data() + c * d;
        for (std::size_t r = 0; r < m; ++r) {
          H_buf[r * m + c] = col_c[blk[r]];
        }
      }
      bool fl_k = false;
      const double ld_k = spd_cholesky_block(
          m, H_buf.data(), L_blocks.data() + spec.L_offsets[k],
          floor_rel, floor_abs, fl_k, saddle_free);
      if (!std::isfinite(ld_k)) return false;
      out_logdet += ld_k;
      if (fl_k) out_floored = true;
    }
    return true;
  };

  auto compute_whitened_grad_norm = [&]() -> double {
    double max_w = 0.0;
    for (std::size_t k = 0; k < K; ++k) {
      const auto& blk = spec.blocks[k];
      const std::size_t m = blk.size();
      const double* Lk = L_blocks.data() + spec.L_offsets[k];
      for (std::size_t r = 0; r < m; ++r) g_b[r] = g[blk[r]];
      solve_lower(m, Lk, g_b.data(), y_b.data());
      double yn2 = 0.0;
      for (std::size_t r = 0; r < m; ++r) yn2 += y_b[r] * y_b[r];
      const double yn = std::sqrt(yn2);
      if (yn > max_w) max_w = yn;
    }
    return max_w;
  };

  double logdet_L = 0.0;
  bool any_floored = false;
  bool hessian_fresh = false;
  bool hessian_is_exact_final = false;
  const int eff_iters = std::max(1, max_newton);

  for (int it = 0; it < eff_iters; ++it) {
    if (!hessian_fresh) {
      if (!compute_block_hessians_and_factor(false, 1e-4, 1e-3, true, logdet_L, any_floored)) {
        return res;
      }
      hessian_fresh = true;
      hessian_is_exact_final = !any_floored;
    }

    std::fill(dq.begin(), dq.end(), 0.0);
    double max_step_w = 0.0;
    for (std::size_t k = 0; k < K; ++k) {
      const auto& blk = spec.blocks[k];
      const std::size_t m = blk.size();
      const double* Lk = L_blocks.data() + spec.L_offsets[k];
      for (std::size_t r = 0; r < m; ++r) g_b[r] = g[blk[r]];
      solve_lower(m, Lk, g_b.data(), y_b.data());
      double yn2 = 0.0;
      for (std::size_t r = 0; r < m; ++r) yn2 += y_b[r] * y_b[r];
      const double yn = std::sqrt(yn2);
      if (yn > max_step_w) max_step_w = yn;
      solve_upper_transpose(m, Lk, y_b.data(), step_b.data());
      for (std::size_t r = 0; r < m; ++r) dq[blk[r]] = step_b[r];
    }

    if (max_step_w < tol) {
      break;
    }

    if (max_step_w > 15.0) {
      const double sc = 15.0 / max_step_w;
      for (std::size_t k = 0; k < K; ++k) {
        for (std::size_t idx : spec.blocks[k]) dq[idx] *= sc;
      }
    }

    double slope = 0.0;
    for (std::size_t k = 0; k < K; ++k) {
      for (std::size_t idx : spec.blocks[k]) slope += g[idx] * dq[idx];
    }

    double alpha = 1.0;
    bool accepted = false;
    for (int ls = 0; ls < 16; ++ls) {
      for (std::size_t j = 0; j < d; ++j) q_try[j] = q[j] + alpha * dq[j];
      double lp_t = NAN;
      if (eval_score(q_try.data(), lp_t, g_try.data()) &&
          lp_t >= lp + 1e-4 * alpha * std::max(slope, 0.0) - 1e-10) {
        q.swap(q_try);
        g.swap(g_try);
        lp = lp_t;
        accepted = true;
        break;
      }
      alpha *= 0.5;
    }
    if (!accepted) {
      // Fallback: normalized steepest ascent in local coordinates to escape saddle/bad curvature.
      double g_inf = 0.0;
      for (std::size_t k = 0; k < K; ++k) {
        for (std::size_t idx : spec.blocks[k]) g_inf = std::max(g_inf, std::abs(g[idx]));
      }
      if (g_inf > 0.0 && std::isfinite(g_inf)) {
        std::fill(dq.begin(), dq.end(), 0.0);
        const double inv_g = 1.0 / std::max(g_inf, 1.0);
        double slope_g = 0.0;
        for (std::size_t k = 0; k < K; ++k) {
          for (std::size_t idx : spec.blocks[k]) {
            dq[idx] = g[idx] * inv_g;
            slope_g += g[idx] * dq[idx];
          }
        }
        alpha = 0.5;
        for (int ls = 0; ls < 16; ++ls) {
          for (std::size_t j = 0; j < d; ++j) q_try[j] = q[j] + alpha * dq[j];
          double lp_t = NAN;
          if (eval_score(q_try.data(), lp_t, g_try.data()) &&
              lp_t >= lp + 1e-4 * alpha * slope_g - 1e-10) {
            q.swap(q_try);
            g.swap(g_try);
            lp = lp_t;
            accepted = true;
            hessian_fresh = false;
            hessian_is_exact_final = false;
            break;
          }
          alpha *= 0.5;
        }
      }
      if (!accepted) break;
      continue;
    }

    const double post_w = compute_whitened_grad_norm();
    if (post_w < tol) {
      // Refresh Hessian unless this was an exact 1-step quadratic Newton solve (post_w << max_step_w).
      const bool exact_quad =
          (!any_floored && it == 0 && alpha == 1.0 && post_w < 1e-6 * std::max(max_step_w, 1e-8));
      if (!exact_quad) {
        const bool use_central = (spec.b_max <= 8);
        if (!compute_block_hessians_and_factor(use_central, 1e-7, 1e-7, false, logdet_L, any_floored)) {
          return res;
        }
      }
      hessian_fresh = true;
      hessian_is_exact_final = true;
      break;
    }

    // Chord-Newton reuse for large blocks (b_max >= 10) when SPD and converging rapidly.
    const bool reuse_chord =
        (!any_floored && spec.b_max >= 10 && alpha == 1.0 && post_w < 0.35 * max_step_w && it + 1 < eff_iters);
    hessian_fresh = reuse_chord;
    if (!reuse_chord) hessian_is_exact_final = false;
  }

  // Ensure exact final Hessian at q_mode (non-saddle-free, tight floor 1e-7).
  if (!hessian_is_exact_final) {
    const bool use_central = (spec.b_max <= 8);
    if (!compute_block_hessians_and_factor(use_central, 1e-7, 1e-7, false, logdet_L, any_floored)) {
      return res;
    }
  }

  // Reject non-converged solves so extreme/saddle failures never corrupt marginal or IS weights.
  const double final_w = compute_whitened_grad_norm();
  if (!std::isfinite(final_w) || final_w > 1e-2) {
    return res;
  }

  const double marg_val = lp - logdet_L;
  if (!std::isfinite(marg_val)) return res;

  res.valid = true;
  res.was_floored = any_floored;
  res.lp = lp;
  res.logdet_L = logdet_L;
  res.marg_val = marg_val;
  res.q_mode = std::move(q);
  res.L_blocks = std::move(L_blocks);
  return res;
}

}  // namespace ebl
}  // namespace weftmc
