#pragma once
// Moving O(d * r^2) Woodbury conditional Gaussian chart P(h) = diag(lambda_0) + W(h) W(h)^T
// with W(h) = diag(a(h)) U_r, and zero-evaluation warmup pi-side Stein / feasible-GLS refitting.
#include "stein_vi.hpp"
#include "transport.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <numeric>
#include <string>
#include <utility>
#include <vector>

namespace weftmc {

constexpr double kWoodburyWeightLogBound = 8.0;

struct WoodburyParameters {
  Vec parent_shift;          // [p]
  Vec parent_log_scale;      // [p]
  Vec parent_linear;         // [p*(p-1)/2]
  Vec parent_shear;          // [p*(p-1)/2]
  Vec parent_cond_scale;     // [p*(p-1)/2]
  Vec fiber_shift;           // [q]
  Vec fiber_log_scale;       // [q]
  Vec fiber_linear;          // [q * p], row-major (i * p + j)
  Vec fiber_cond_scale;      // [q * p], row-major (i * p + j)
  Vec woodbury_log_weight;   // [q]
  Vec woodbury_weight_slope; // [q * p], row-major (i * p + j)
};

namespace woodbury_detail {

inline void bounded_woodbury_weight(double raw, double& ell, double& deriv) {
  const double t = std::tanh(raw / kWoodburyWeightLogBound);
  ell = kWoodburyWeightLogBound * t;
  deriv = 1.0 - t * t;
}

inline std::size_t parameter_count_qp(std::size_t q, std::size_t p) {
  require(p > 0 && q > 0, "Woodbury transport requires p > 0 and q > 0");
  const std::size_t low = transport_detail::lower_size(p);
  return 2 * p + 3 * low + 3 * q + 3 * q * p;
}

inline WoodburyParameters identity_parameters(std::size_t q, std::size_t p) {
  require(p > 0 && q > 0, "Woodbury transport requires p > 0 and q > 0");
  const std::size_t low = transport_detail::lower_size(p);
  return {
      Vec(p, 0.0), Vec(p, 0.0), Vec(low, 0.0), Vec(low, 0.0), Vec(low, 0.0),
      Vec(q, 0.0), Vec(q, 0.0), Vec(q * p, 0.0), Vec(q * p, 0.0),
      Vec(q, 0.0), Vec(q * p, 0.0),
  };
}

inline WoodburyParameters unpack(const Vec& values, std::size_t q, std::size_t p) {
  require(values.size() == parameter_count_qp(q, p),
          "Woodbury parameter vector dimension mismatch");
  const std::size_t low = transport_detail::lower_size(p);
  WoodburyParameters out;
  std::size_t pos = 0;
  auto slice = [&](std::size_t len) {
    Vec v(values.begin() + pos, values.begin() + pos + len);
    pos += len;
    return v;
  };
  out.parent_shift = slice(p);
  out.parent_log_scale = slice(p);
  out.parent_linear = slice(low);
  out.parent_shear = slice(low);
  out.parent_cond_scale = slice(low);
  out.fiber_shift = slice(q);
  out.fiber_log_scale = slice(q);
  out.fiber_linear = slice(q * p);
  out.fiber_cond_scale = slice(q * p);
  out.woodbury_log_weight = slice(q);
  out.woodbury_weight_slope = slice(q * p);
  return out;
}

inline Vec pack(const WoodburyParameters& params) {
  Vec out;
  for (const Vec* part : {
           &params.parent_shift, &params.parent_log_scale, &params.parent_linear,
           &params.parent_shear, &params.parent_cond_scale, &params.fiber_shift,
           &params.fiber_log_scale, &params.fiber_linear, &params.fiber_cond_scale,
           &params.woodbury_log_weight, &params.woodbury_weight_slope}) {
    out.insert(out.end(), part->begin(), part->end());
  }
  finite(out, "Woodbury transport parameters");
  return out;
}

// Singularity-free Loewner divided difference of g(x) = 1 / (x + sqrt(x)) on [1, inf):
// (g(a) - g(b)) / (a - b) = -(1 + 1 / (sqrt(a) + sqrt(b))) / ((a + sqrt(a)) * (b + sqrt(b))).
inline double loewner_inv_plus_sqrt(double lam_k, double lam_l) {
  const double sk = std::sqrt(std::max(1.0, lam_k));
  const double sl = std::sqrt(std::max(1.0, lam_l));
  const double dk = lam_k + sk;
  const double dl = lam_l + sl;
  return -(1.0 + 1.0 / (sk + sl)) / (dk * dl);
}

// Lower-triangular Cholesky L * L^T = C for r x r SPD capacitance matrix C >= I_r.
inline bool cholesky_spd(const Vec& C, std::size_t r, Vec& L) {
  L.assign(r * r, 0.0);
  for (std::size_t i = 0; i < r; ++i) {
    for (std::size_t j = 0; j <= i; ++j) {
      double s = C[i * r + j];
      for (std::size_t k = 0; k < j; ++k) s -= L[i * r + k] * L[j * r + k];
      if (i == j) {
        if (!(s > 0.0) || !std::isfinite(s)) return false;
        L[i * r + i] = std::sqrt(s);
      } else {
        L[i * r + j] = s / L[j * r + j];
      }
    }
  }
  return true;
}

struct CapacitanceFrame {
  std::size_t q = 0, r = 0;
  Vec fib_ell, fib_deriv, s_scale;
  Vec wb_ell, wb_deriv, a_weight;
  Vec mu_shift;           // [q]: beta_w + B_shift * 2 tanh(0.5 h)
  Vec V;                  // [q * r] row-major: V[i * r + k] = d0[i] * a[i] * U[i, k]
  Vec C;                  // [r * r] symmetric capacitance I_r + V^T V
  Vec L_C;                // [r * r] lower-triangular Cholesky of C
  Vec eig_vals;           // [r] eigenvalues of C (>= 1)
  Vec Q_C;                // [r * r] eigenvectors of C (column k at Q_C[l * r + k])
  Vec y_mean;             // [q]: P(h)^{-1} (a(h) .* b_lin)
  double logdet_cap = 0.0;
};

} // namespace woodbury_detail

// Moving O(d * r^2) Woodbury conditional Gaussian transport:
//   Base coordinates h in R^p (1 <= p <= 16) transform via a lower-triangular shear/scale map;
//   Fiber coordinates w in R^q (q = d - p) transform via
//     w = m_w(h) + diag(s(h)) P(h)^{-1/2} z_w,
//   where P(h) = diag(lambda_0) + W(h) W(h)^T, W(h) = diag(a(h)) U_r, and
//   m_w(h) = mu_w(h) + diag(s(h)) P(h)^{-1} (a(h) .* b_lin),
//   composed with q_phys = mean + basis * u(h, w).
class WoodburyConditionalTransport final : public TransportMap {
  Vec mean_;
  std::shared_ptr<const LowRankBasis> basis_;
  std::vector<std::size_t> parents_, fibers_;
  Vec lambda0_, d0_;       // [q]: lambda0 > 0, d0 = 1 / sqrt(lambda0)
  Vec U_row_major_;        // [q * r]: U[i * r + k]
  std::size_t wb_rank_ = 0;
  Vec linear_rhs_;         // [q]: b_lin
  WoodburyParameters parameters_;
  double basis_log_determinant_ = 0.0;
  double d0_log_sum_ = 0.0;

  void validate() {
    const std::size_t d = mean_.size(), p = parents_.size(), q = fibers_.size();
    require(bool(basis_) && d > 1 && basis_->diagonal.size() == d,
            "invalid Woodbury affine base");
    require(p > 0 && p <= 16 && q > 0 && p + q == d,
            "Woodbury index partition must cover {0, ..., d-1} with 1 <= p <= 16");
    require(wb_rank_ <= 64, "Woodbury low-rank dimension must be <= 64");
    std::vector<bool> seen(d, false);
    for (auto idx : parents_) {
      require(idx < d && !seen[idx], "duplicate or out-of-range Woodbury parent index");
      seen[idx] = true;
    }
    for (auto idx : fibers_) {
      require(idx < d && !seen[idx], "duplicate or out-of-range Woodbury fiber index");
      seen[idx] = true;
    }
    require(lambda0_.size() == q && U_row_major_.size() == q * wb_rank_ &&
                linear_rhs_.size() == q,
            "invalid Woodbury structural matrix shapes");
    finite(mean_, "Woodbury mean");
    finite(lambda0_, "Woodbury lambda0");
    if (!U_row_major_.empty()) finite(U_row_major_, "Woodbury U_r");
    finite(linear_rhs_, "Woodbury linear rhs");
    finite(woodbury_detail::pack(parameters_), "Woodbury parameters");

    const std::size_t low = transport_detail::lower_size(p);
    require(parameters_.parent_shift.size() == p &&
                parameters_.parent_log_scale.size() == p &&
                parameters_.parent_linear.size() == low &&
                parameters_.parent_shear.size() == low &&
                parameters_.parent_cond_scale.size() == low &&
                parameters_.fiber_shift.size() == q &&
                parameters_.fiber_log_scale.size() == q &&
                parameters_.fiber_linear.size() == q * p &&
                parameters_.fiber_cond_scale.size() == q * p &&
                parameters_.woodbury_log_weight.size() == q &&
                parameters_.woodbury_weight_slope.size() == q * p,
            "invalid Woodbury parameter sizes");

    d0_.resize(q);
    d0_log_sum_ = 0.0;
    for (std::size_t i = 0; i < q; ++i) {
      require(lambda0_[i] > 0.0, "Woodbury lambda0 entries must be strictly positive");
      d0_[i] = 1.0 / std::sqrt(lambda0_[i]);
      d0_log_sum_ += std::log(d0_[i]);
    }
    basis_log_determinant_ = 0.0;
    for (double val : basis_->diagonal) basis_log_determinant_ += std::log(val);
    for (double val : basis_->multipliers) basis_log_determinant_ += std::log(val);
    finite(d0_log_sum_, "Woodbury baseline log determinant");
    finite(basis_log_determinant_, "Woodbury basis log determinant");
  }

  void parent_forward(const Vec& z, Vec& h, Vec& par_ell, Vec& par_deriv) const {
    const std::size_t p = parents_.size();
    h.resize(p);
    par_ell.resize(p);
    par_deriv.resize(p);
    for (std::size_t k = 0; k < p; ++k) {
      const double ak = z[parents_[k]];
      double raw = parameters_.parent_log_scale[k];
      double loc = parameters_.parent_shift[k];
      for (std::size_t j = 0; j < k; ++j) {
        const double aj = z[parents_[j]];
        const auto idx = transport_detail::lower_index(k, j);
        raw += parameters_.parent_cond_scale[idx] * aj;
        loc += parameters_.parent_linear[idx] * aj +
               parameters_.parent_shear[idx] * (aj * aj - 1.0);
      }
      transport_detail::bounded_log_scale(raw, par_ell[k], par_deriv[k]);
      h[k] = loc + std::exp(par_ell[k]) * ak;
    }
    finite(h, "Woodbury base coordinates");
  }

  Vec pullback_parent_map(const Vec& z, const Vec& par_ell, const Vec& par_deriv,
                          const Vec& grad_h) const {
    const std::size_t p = parents_.size();
    Vec out_zp(p, 0.0);
    for (std::size_t j = 0; j < p; ++j) {
      const double aj = z[parents_[j]];
      double acc = std::exp(par_ell[j]) * grad_h[j];
      for (std::size_t k = j + 1; k < p; ++k) {
        const double ak = z[parents_[k]];
        const auto idx = transport_detail::lower_index(k, j);
        const double d_hk_d_aj =
            parameters_.parent_linear[idx] +
            2.0 * parameters_.parent_shear[idx] * aj +
            std::exp(par_ell[k]) * ak * par_deriv[k] * parameters_.parent_cond_scale[idx];
        acc += grad_h[k] * d_hk_d_aj;
      }
      out_zp[j] = acc;
    }
    return out_zp;
  }

  woodbury_detail::CapacitanceFrame build_frame(const Vec& h) const {
    const std::size_t p = parents_.size(), q = fibers_.size(), r = wb_rank_;
    woodbury_detail::CapacitanceFrame f;
    f.q = q;
    f.r = r;
    f.fib_ell.resize(q);
    f.fib_deriv.resize(q);
    f.s_scale.resize(q);
    f.wb_ell.resize(q);
    f.wb_deriv.resize(q);
    f.a_weight.resize(q);
    f.mu_shift.resize(q);

    Vec tanh_half(p);
    for (std::size_t j = 0; j < p; ++j) tanh_half[j] = 2.0 * std::tanh(0.5 * h[j]);

    for (std::size_t i = 0; i < q; ++i) {
      double raw_s = parameters_.fiber_log_scale[i];
      double raw_a = parameters_.woodbury_log_weight[i];
      double loc = parameters_.fiber_shift[i];
      const std::size_t row = i * p;
      for (std::size_t j = 0; j < p; ++j) {
        raw_s += parameters_.fiber_cond_scale[row + j] * h[j];
        raw_a += parameters_.woodbury_weight_slope[row + j] * h[j];
        loc += parameters_.fiber_linear[row + j] * tanh_half[j];
      }
      transport_detail::bounded_log_scale(raw_s, f.fib_ell[i], f.fib_deriv[i]);
      woodbury_detail::bounded_woodbury_weight(raw_a, f.wb_ell[i], f.wb_deriv[i]);
      f.s_scale[i] = std::exp(f.fib_ell[i]);
      f.a_weight[i] = std::exp(f.wb_ell[i]);
      f.mu_shift[i] = loc;
    }

    if (r == 0) {
      f.y_mean.resize(q);
      for (std::size_t i = 0; i < q; ++i) {
        f.y_mean[i] = d0_[i] * d0_[i] * f.a_weight[i] * linear_rhs_[i];
      }
      return f;
    }

    f.V.resize(q * r);
    for (std::size_t i = 0; i < q; ++i) {
      const double scale = d0_[i] * f.a_weight[i];
      const double* u_row = U_row_major_.data() + i * r;
      double* v_row = f.V.data() + i * r;
      for (std::size_t k = 0; k < r; ++k) v_row[k] = scale * u_row[k];
    }

    // Form r x r capacitance C(h) = I_r + V(h)^T V(h) in O(q * r^2).
    f.C.assign(r * r, 0.0);
    for (std::size_t k = 0; k < r; ++k) f.C[k * r + k] = 1.0;
    for (std::size_t i = 0; i < q; ++i) {
      const double* v_row = f.V.data() + i * r;
      for (std::size_t k = 0; k < r; ++k) {
        const double vk = v_row[k];
        double* c_row = f.C.data() + k * r;
        for (std::size_t l = k; l < r; ++l) c_row[l] += vk * v_row[l];
      }
    }
    for (std::size_t k = 0; k < r; ++k) {
      for (std::size_t l = 0; l < k; ++l) f.C[k * r + l] = f.C[l * r + k];
    }

    require(woodbury_detail::cholesky_spd(f.C, r, f.L_C),
            "Woodbury capacitance Cholesky failed");
    pilot_detail::symmetric_eigen(f.C, r, f.eig_vals, f.Q_C);
    f.logdet_cap = 0.0;
    for (std::size_t k = 0; k < r; ++k) {
      f.eig_vals[k] = std::max(1.0, f.eig_vals[k]);
      f.logdet_cap += std::log(f.eig_vals[k]);
    }

    // Compute y_mean(h) = P(h)^{-1} (a(h) .* b_lin) = d0 .* (b_tilde - V C^{-1} V^T b_tilde).
    Vec b_tilde(q);
    Vec vt_b(r, 0.0);
    for (std::size_t i = 0; i < q; ++i) {
      b_tilde[i] = d0_[i] * f.a_weight[i] * linear_rhs_[i];
      const double bi = b_tilde[i];
      const double* v_row = f.V.data() + i * r;
      for (std::size_t k = 0; k < r; ++k) vt_b[k] += v_row[k] * bi;
    }
    Vec c_inv_vtb(r, 0.0);
    for (std::size_t k = 0; k < r; ++k) {
      double proj = 0.0;
      for (std::size_t l = 0; l < r; ++l) proj += f.Q_C[l * r + k] * vt_b[l];
      proj /= f.eig_vals[k];
      for (std::size_t l = 0; l < r; ++l) c_inv_vtb[l] += f.Q_C[l * r + k] * proj;
    }
    f.y_mean.resize(q);
    for (std::size_t i = 0; i < q; ++i) {
      const double* v_row = f.V.data() + i * r;
      double corr = 0.0;
      for (std::size_t k = 0; k < r; ++k) corr += v_row[k] * c_inv_vtb[k];
      f.y_mean[i] = d0_[i] * (b_tilde[i] - corr);
    }
    return f;
  }

  // Apply M(C) = (C + C^{1/2})^{-1} to an r-vector x.
  static Vec apply_M(const woodbury_detail::CapacitanceFrame& f, const Vec& x) {
    const std::size_t r = f.r;
    Vec out(r, 0.0);
    for (std::size_t k = 0; k < r; ++k) {
      double proj = 0.0;
      for (std::size_t l = 0; l < r; ++l) proj += f.Q_C[l * r + k] * x[l];
      const double lam = f.eig_vals[k];
      proj /= (lam + std::sqrt(lam));
      for (std::size_t l = 0; l < r; ++l) out[l] += f.Q_C[l * r + k] * proj;
    }
    return out;
  }

  // Apply M_inv(C) = (C^{1/2} + I_r)^{-1} to an r-vector x.
  static Vec apply_M_inv(const woodbury_detail::CapacitanceFrame& f, const Vec& x) {
    const std::size_t r = f.r;
    Vec out(r, 0.0);
    for (std::size_t k = 0; k < r; ++k) {
      double proj = 0.0;
      for (std::size_t l = 0; l < r; ++l) proj += f.Q_C[l * r + k] * x[l];
      proj /= (std::sqrt(f.eig_vals[k]) + 1.0);
      for (std::size_t l = 0; l < r; ++l) out[l] += f.Q_C[l * r + k] * proj;
    }
    return out;
  }

  // Apply C^{-1} to an r-vector x.
  static Vec apply_C_inv(const woodbury_detail::CapacitanceFrame& f, const Vec& x) {
    const std::size_t r = f.r;
    Vec out(r, 0.0);
    for (std::size_t k = 0; k < r; ++k) {
      double proj = 0.0;
      for (std::size_t l = 0; l < r; ++l) proj += f.Q_C[l * r + k] * x[l];
      proj /= f.eig_vals[k];
      for (std::size_t l = 0; l < r; ++l) out[l] += f.Q_C[l * r + k] * proj;
    }
    return out;
  }

  // Compute B_wb(h) * z_w = d0 .* (z_w - V M V^T z_w) in O(q * r + r^2).
  Vec apply_B_wb(const woodbury_detail::CapacitanceFrame& f, const Vec& z_w) const {
    const std::size_t q = f.q, r = f.r;
    Vec out(q);
    if (r == 0) {
      for (std::size_t i = 0; i < q; ++i) out[i] = d0_[i] * z_w[i];
      return out;
    }
    Vec beta(r, 0.0);
    for (std::size_t i = 0; i < q; ++i) {
      const double zwi = z_w[i];
      const double* v_row = f.V.data() + i * r;
      for (std::size_t k = 0; k < r; ++k) beta[k] += v_row[k] * zwi;
    }
    const Vec m_beta = apply_M(f, beta);
    for (std::size_t i = 0; i < q; ++i) {
      const double* v_row = f.V.data() + i * r;
      double corr = 0.0;
      for (std::size_t k = 0; k < r; ++k) corr += v_row[k] * m_beta[k];
      out[i] = d0_[i] * (z_w[i] - corr);
    }
    return out;
  }

  // Compute grad_h log|det(dw / dz_w)(h)| in O(q * r^2 + p * q).
  Vec fiber_logdet_grad_h(const woodbury_detail::CapacitanceFrame& f) const {
    const std::size_t p = parents_.size(), q = f.q, r = f.r;
    Vec leverage(q, 0.0);
    if (r > 0) {
      for (std::size_t i = 0; i < q; ++i) {
        const double* v_row = f.V.data() + i * r;
        double lev = 0.0;
        for (std::size_t k = 0; k < r; ++k) {
          double g_ik = 0.0;
          for (std::size_t l = 0; l < r; ++l) g_ik += v_row[l] * f.Q_C[l * r + k];
          lev += (g_ik * g_ik) / f.eig_vals[k];
        }
        leverage[i] = lev;
      }
    }
    Vec grad_h(p, 0.0);
    for (std::size_t i = 0; i < q; ++i) {
      const double ds = f.fib_deriv[i];
      const double da = leverage[i] * f.wb_deriv[i];
      const std::size_t row = i * p;
      for (std::size_t j = 0; j < p; ++j) {
        grad_h[j] += ds * parameters_.fiber_cond_scale[row + j] -
                     da * parameters_.woodbury_weight_slope[row + j];
      }
    }
    return grad_h;
  }

public:
  WoodburyConditionalTransport(Vec mean,
                               std::shared_ptr<const LowRankBasis> basis,
                               std::vector<std::size_t> parents,
                               std::vector<std::size_t> fibers,
                               Vec lambda0,
                               std::size_t woodbury_rank,
                               Vec U_row_major,
                               Vec linear_rhs,
                               WoodburyParameters parameters)
      : mean_(std::move(mean)),
        basis_(std::move(basis)),
        parents_(std::move(parents)),
        fibers_(std::move(fibers)),
        lambda0_(std::move(lambda0)),
        U_row_major_(std::move(U_row_major)),
        wb_rank_(woodbury_rank),
        linear_rhs_(std::move(linear_rhs)),
        parameters_(std::move(parameters)) {
    validate();
  }

  WoodburyConditionalTransport(Vec mean,
                               std::shared_ptr<const LowRankBasis> basis,
                               std::vector<std::size_t> parents,
                               std::vector<std::size_t> fibers,
                               Vec lambda0,
                               std::size_t woodbury_rank,
                               Vec U_row_major,
                               Vec linear_rhs,
                               const Vec& packed_parameters)
      : mean_(std::move(mean)),
        basis_(std::move(basis)),
        parents_(std::move(parents)),
        fibers_(std::move(fibers)),
        lambda0_(std::move(lambda0)),
        U_row_major_(std::move(U_row_major)),
        wb_rank_(woodbury_rank),
        linear_rhs_(std::move(linear_rhs)),
        parameters_(woodbury_detail::unpack(packed_parameters, fibers_.size(), parents_.size())) {
    validate();
  }

  std::size_t dimension() const override { return mean_.size(); }
  std::size_t rank() const override { return wb_rank_; }
  std::size_t parent_count() const { return parents_.size(); }
  const char* kind() const override { return "woodbury"; }
  const Vec& mean() const override { return mean_; }
  const LowRankBasis& basis() const override { return *basis_; }
  const std::shared_ptr<const LowRankBasis>& basis_pointer() const { return basis_; }
  const std::vector<std::size_t>& parents() const { return parents_; }
  const std::vector<std::size_t>& fibers() const { return fibers_; }
  const Vec& lambda0() const { return lambda0_; }
  const Vec& U_row_major() const { return U_row_major_; }
  const Vec& linear_rhs() const { return linear_rhs_; }
  const WoodburyParameters& parameters() const { return parameters_; }
  double affine_log_abs_det_jacobian() const override { return basis_log_determinant_ + d0_log_sum_; }

  // Return lower-triangular r x r Cholesky factor L_C(h) satisfying L_C L_C^T = I_r + W(h)^T Lambda_0^{-1} W(h).
  Vec capacitance_cholesky(const Vec& h) const {
    require(h.size() == parents_.size(), "Woodbury base coordinate dimension mismatch");
    finite(h, "Woodbury base coordinate");
    return build_frame(h).L_C;
  }

  Vec affine_coordinates(const Vec& z) const override {
    require(z.size() == dimension(), "Woodbury input dimension mismatch");
    finite(z, "Woodbury input");
    Vec h, par_ell, par_deriv;
    parent_forward(z, h, par_ell, par_deriv);
    const auto f = build_frame(h);
    const std::size_t p = parents_.size(), q = fibers_.size();
    Vec z_w(q);
    for (std::size_t i = 0; i < q; ++i) z_w[i] = z[fibers_[i]];
    const Vec y_osc = apply_B_wb(f, z_w);

    Vec u(dimension());
    for (std::size_t j = 0; j < p; ++j) u[parents_[j]] = h[j];
    for (std::size_t i = 0; i < q; ++i) {
      u[fibers_[i]] = f.mu_shift[i] + f.s_scale[i] * (f.y_mean[i] + y_osc[i]);
    }
    finite(u, "Woodbury affine coordinates");
    return u;
  }

  Vec forward(const Vec& z) const override {
    Vec u = affine_coordinates(z);
    Vec q = basis_->apply(std::move(u));
    for (std::size_t j = 0; j < q.size(); ++j) q[j] += mean_[j];
    finite(q, "Woodbury forward output");
    return q;
  }

  Vec inverse(const Vec& q_phys) const override {
    require(q_phys.size() == dimension(), "Woodbury inverse dimension mismatch");
    finite(q_phys, "Woodbury inverse input");
    Vec u = q_phys;
    for (std::size_t j = 0; j < u.size(); ++j) u[j] -= mean_[j];
    u = basis_->apply(std::move(u), false, true);

    const std::size_t p = parents_.size(), q = fibers_.size(), r = wb_rank_;
    Vec h(p);
    for (std::size_t j = 0; j < p; ++j) h[j] = u[parents_[j]];

    Vec z(dimension(), 0.0);
    // Invert lower-triangular base map h -> z_p.
    for (std::size_t k = 0; k < p; ++k) {
      double raw = parameters_.parent_log_scale[k];
      double loc = parameters_.parent_shift[k];
      for (std::size_t j = 0; j < k; ++j) {
        const double aj = z[parents_[j]];
        const auto idx = transport_detail::lower_index(k, j);
        raw += parameters_.parent_cond_scale[idx] * aj;
        loc += parameters_.parent_linear[idx] * aj +
               parameters_.parent_shear[idx] * (aj * aj - 1.0);
      }
      double ell = 0.0, deriv = 0.0;
      transport_detail::bounded_log_scale(raw, ell, deriv);
      z[parents_[k]] = (h[k] - loc) / std::exp(ell);
      finite(z[parents_[k]], "Woodbury inverse parent");
    }

    // Invert fiber map w -> z_w at exact h using F(h)^{-1} = I_q + V M_inv V^T.
    const auto f = build_frame(h);
    Vec delta(q);
    for (std::size_t i = 0; i < q; ++i) {
      const double w_i = u[fibers_[i]];
      const double y_osc_i = (w_i - f.mu_shift[i]) / f.s_scale[i] - f.y_mean[i];
      delta[i] = y_osc_i / d0_[i];
    }
    if (r == 0) {
      for (std::size_t i = 0; i < q; ++i) z[fibers_[i]] = delta[i];
    } else {
      Vec vt_d(r, 0.0);
      for (std::size_t i = 0; i < q; ++i) {
        const double di = delta[i];
        const double* v_row = f.V.data() + i * r;
        for (std::size_t k = 0; k < r; ++k) vt_d[k] += v_row[k] * di;
      }
      const Vec m_inv_vtd = apply_M_inv(f, vt_d);
      for (std::size_t i = 0; i < q; ++i) {
        const double* v_row = f.V.data() + i * r;
        double corr = 0.0;
        for (std::size_t k = 0; k < r; ++k) corr += v_row[k] * m_inv_vtd[k];
        z[fibers_[i]] = delta[i] + corr;
      }
    }
    finite(z, "Woodbury inverse output");
    return z;
  }

  double log_abs_det_jacobian(const Vec& z) const override {
    require(z.size() == dimension(), "Woodbury logdet dimension mismatch");
    finite(z, "Woodbury logdet input");
    Vec h, par_ell, par_deriv;
    parent_forward(z, h, par_ell, par_deriv);
    const auto f = build_frame(h);
    const double out = basis_log_determinant_ + d0_log_sum_ +
                       transport_detail::sum(par_ell) +
                       transport_detail::sum(f.fib_ell) - 0.5 * f.logdet_cap;
    finite(out, "Woodbury log determinant");
    return out;
  }

  Vec pullback(const Vec& z, const Vec& physical_gradient) const override {
    require(z.size() == dimension() && physical_gradient.size() == dimension(),
            "Woodbury pullback dimension mismatch");
    finite(z, "Woodbury pullback z");
    finite(physical_gradient, "Woodbury pullback gradient");

    Vec h, par_ell, par_deriv;
    parent_forward(z, h, par_ell, par_deriv);
    const auto f = build_frame(h);
    const Vec gamma = basis_->apply(physical_gradient, true);

    const std::size_t p = parents_.size(), q = fibers_.size(), r = wb_rank_;
    Vec z_w(q), gamma_w(q), eta(q), tilde_gamma(q);
    for (std::size_t i = 0; i < q; ++i) {
      const std::size_t fi = fibers_[i];
      z_w[i] = z[fi];
      gamma_w[i] = gamma[fi];
      eta[i] = f.s_scale[i] * gamma_w[i];
      tilde_gamma[i] = d0_[i] * eta[i];
    }

    Vec out(dimension(), 0.0);

    // 1) Fiber pullback wrt z_w: F(h) * tilde_gamma = tilde_gamma - V M V^T tilde_gamma.
    Vec alpha(r, 0.0), beta(r, 0.0);
    if (r == 0) {
      for (std::size_t i = 0; i < q; ++i) out[fibers_[i]] = tilde_gamma[i];
    } else {
      for (std::size_t i = 0; i < q; ++i) {
        const double* v_row = f.V.data() + i * r;
        const double tg = tilde_gamma[i];
        const double zw = z_w[i];
        for (std::size_t k = 0; k < r; ++k) {
          alpha[k] += v_row[k] * tg;
          beta[k] += v_row[k] * zw;
        }
      }
      const Vec m_alpha = apply_M(f, alpha);
      for (std::size_t i = 0; i < q; ++i) {
        const double* v_row = f.V.data() + i * r;
        double corr = 0.0;
        for (std::size_t k = 0; k < r; ++k) corr += v_row[k] * m_alpha[k];
        out[fibers_[i]] = tilde_gamma[i] - corr;
      }
    }

    // 2) Compute (dw / dh)^T gamma_w in O(q * r^2 + r^3 + p * q).
    const Vec y_osc = apply_B_wb(f, z_w);
    Vec phi_a(q, 0.0); // Per-fiber sensitivity multiplying wb_deriv[i] * woodbury_weight_slope[i, j].

    if (r == 0) {
      for (std::size_t i = 0; i < q; ++i) {
        phi_a[i] = eta[i] * f.y_mean[i];
      }
    } else {
      // 2a) Contribution from y_mean(h) = P(h)^{-1} (a(h) .* b_lin).
      // v_adj = P(h)^{-1} eta = d0 .* (tilde_gamma - V C^{-1} V^T tilde_gamma).
      const Vec c_inv_alpha = apply_C_inv(f, alpha);
      Vec v_adj(q);
      Vec xi_adj(r, 0.0), xi_mean(r, 0.0);
      for (std::size_t i = 0; i < q; ++i) {
        const double* v_row = f.V.data() + i * r;
        double corr = 0.0;
        for (std::size_t k = 0; k < r; ++k) corr += v_row[k] * c_inv_alpha[k];
        v_adj[i] = d0_[i] * (tilde_gamma[i] - corr);

        // W_{ik} = a_i U_{ik} = V_{ik} / d0_i.
        const double inv_d0 = 1.0 / d0_[i];
        const double va = v_adj[i] * inv_d0;
        const double vm = f.y_mean[i] * inv_d0;
        for (std::size_t k = 0; k < r; ++k) {
          xi_adj[k] += v_row[k] * va;
          xi_mean[k] += v_row[k] * vm;
        }
      }
      for (std::size_t i = 0; i < q; ++i) {
        const double* v_row = f.V.data() + i * r;
        const double inv_d0 = 1.0 / d0_[i];
        double w_adj_i = 0.0, w_mean_i = 0.0;
        for (std::size_t k = 0; k < r; ++k) {
          w_adj_i += v_row[k] * xi_adj[k];
          w_mean_i += v_row[k] * xi_mean[k];
        }
        w_adj_i *= inv_d0;
        w_mean_i *= inv_d0;
        phi_a[i] += v_adj[i] * f.a_weight[i] * linear_rhs_[i] -
                    (v_adj[i] * w_mean_i + w_adj_i * f.y_mean[i]);
      }

      // 2b) Contribution from y_osc(h, z_w) = d0 .* (z_w - V M(C) V^T z_w).
      const Vec m_alpha = apply_M(f, alpha);
      const Vec m_beta = apply_M(f, beta);

      // Eigenbasis projections alpha_hat = Q_C^T alpha, beta_hat = Q_C^T beta.
      Vec alpha_hat(r, 0.0), beta_hat(r, 0.0);
      for (std::size_t k = 0; k < r; ++k) {
        double sa = 0.0, sb = 0.0;
        for (std::size_t l = 0; l < r; ++l) {
          sa += f.Q_C[l * r + k] * alpha[l];
          sb += f.Q_C[l * r + k] * beta[l];
        }
        alpha_hat[k] = sa;
        beta_hat[k] = sb;
      }

      // Symmetric r x r Loewner kernel K_{kl} = D_g(lam_k, lam_l) * 0.5 * (alpha_hat_k beta_hat_l + alpha_hat_l beta_hat_k).
      Vec K(r * r, 0.0);
      for (std::size_t k = 0; k < r; ++k) {
        for (std::size_t l = k; l < r; ++l) {
          const double dg = woodbury_detail::loewner_inv_plus_sqrt(f.eig_vals[k], f.eig_vals[l]);
          const double val =
              0.5 * dg * (alpha_hat[k] * beta_hat[l] + alpha_hat[l] * beta_hat[k]);
          K[k * r + l] = K[l * r + k] = val;
        }
      }
      // Rotate K back to R^{r x r}: M_frechet = Q_C * K * Q_C^T in O(r^3).
      Vec QK(r * r, 0.0);
      for (std::size_t a_idx = 0; a_idx < r; ++a_idx) {
        for (std::size_t l = 0; l < r; ++l) {
          double s = 0.0;
          for (std::size_t k = 0; k < r; ++k) s += f.Q_C[a_idx * r + k] * K[k * r + l];
          QK[a_idx * r + l] = s;
        }
      }
      Vec M_frechet(r * r, 0.0);
      for (std::size_t a_idx = 0; a_idx < r; ++a_idx) {
        for (std::size_t b_idx = a_idx; b_idx < r; ++b_idx) {
          double s = 0.0;
          for (std::size_t l = 0; l < r; ++l) s += QK[a_idx * r + l] * f.Q_C[b_idx * r + l];
          M_frechet[a_idx * r + b_idx] = M_frechet[b_idx * r + a_idx] = s;
        }
      }

      for (std::size_t i = 0; i < q; ++i) {
        const double* v_row = f.V.data() + i * r;
        double vm_beta = 0.0, vm_alpha = 0.0, quad_f = 0.0;
        for (std::size_t k = 0; k < r; ++k) {
          vm_beta += v_row[k] * m_beta[k];
          vm_alpha += v_row[k] * m_alpha[k];
          double mf_v = 0.0;
          const double* mf_row = M_frechet.data() + k * r;
          for (std::size_t l = 0; l < r; ++l) mf_v += mf_row[l] * v_row[l];
          quad_f += v_row[k] * mf_v;
        }
        phi_a[i] += -(tilde_gamma[i] * vm_beta + vm_alpha * z_w[i] + 2.0 * quad_f);
      }
    }

    // 3) Accumulate grad_h = gamma_h + (dw / dh)^T gamma_w, then pull back through h(z_p).
    Vec grad_h(p, 0.0);
    Vec dtanh_h(p);
    for (std::size_t j = 0; j < p; ++j) {
      grad_h[j] = gamma[parents_[j]];
      const double th = std::tanh(0.5 * h[j]);
      dtanh_h[j] = 1.0 - th * th;
    }

    for (std::size_t i = 0; i < q; ++i) {
      const double y_total_i = f.y_mean[i] + y_osc[i];
      const double coeff_s = eta[i] * y_total_i * f.fib_deriv[i];
      const double coeff_a = phi_a[i] * f.wb_deriv[i];
      const double gw = gamma_w[i];
      const std::size_t row = i * p;
      for (std::size_t j = 0; j < p; ++j) {
        grad_h[j] += gw * parameters_.fiber_linear[row + j] * dtanh_h[j] +
                     coeff_s * parameters_.fiber_cond_scale[row + j] +
                     coeff_a * parameters_.woodbury_weight_slope[row + j];
      }
    }

    const Vec pulled_zp = pullback_parent_map(z, par_ell, par_deriv, grad_h);
    for (std::size_t j = 0; j < p; ++j) out[parents_[j]] = pulled_zp[j];
    finite(out, "Woodbury pullback output");
    return out;
  }

  Vec log_abs_det_gradient(const Vec& z) const override {
    require(z.size() == dimension(), "Woodbury logdet gradient dimension mismatch");
    finite(z, "Woodbury logdet gradient input");
    Vec h, par_ell, par_deriv;
    parent_forward(z, h, par_ell, par_deriv);
    const auto f = build_frame(h);

    const std::size_t p = parents_.size();
    const Vec grad_h = fiber_logdet_grad_h(f);
    Vec zp_grad = pullback_parent_map(z, par_ell, par_deriv, grad_h);
    for (std::size_t j = 0; j < p; ++j) {
      for (std::size_t k = j + 1; k < p; ++k) {
        zp_grad[j] += par_deriv[k] *
                      parameters_.parent_cond_scale[transport_detail::lower_index(k, j)];
      }
    }

    Vec out(dimension(), 0.0);
    for (std::size_t j = 0; j < p; ++j) out[parents_[j]] = zp_grad[j];
    finite(out, "Woodbury log determinant gradient");
    return out;
  }
};

struct TrajectoryRefitResult {
  std::shared_ptr<const TransportMap> map;
  std::shared_ptr<const LowRankBasis> basis;
  Vec mean;
  Vec z_last, q_last;
  std::vector<std::size_t> detected_parents;
  std::string selected_kind = "affine";
  std::size_t used_states = 0;
  std::size_t subspace_rank = 0;
  std::size_t woodbury_rank = 0;
  double initial_score_residual_rms = std::numeric_limits<double>::infinity();
  double affine_score_residual_rms = std::numeric_limits<double>::infinity();
  double woodbury_score_residual_rms = std::numeric_limits<double>::infinity();
  double selected_score_residual_rms = std::numeric_limits<double>::infinity();
  bool updated = false;
};

namespace woodbury_detail {

// Evaluate internal trajectory score residual RMS:
// sqrt( (1 / (N * d)) sum_t || DT(z_t)^T g_t - grad_z log|det DT(z_t)| - z_t ||^2 )
// using ONLY already-collected (q_t, g_t) states (zero target calls).
inline double trajectory_score_residual_rms(const TransportMap& map,
                                            const std::vector<Vec>& q_rows,
                                            const std::vector<Vec>& g_rows) {
  if (q_rows.empty()) return std::numeric_limits<double>::infinity();
  const std::size_t d = map.dimension();
  double sum_sq = 0.0;
  std::size_t count = 0;
  for (std::size_t t = 0; t < q_rows.size(); ++t) {
    try {
      const Vec z = map.inverse(q_rows[t]);
      const Vec pb = map.pullback(z, g_rows[t]);
      const Vec ld = map.log_abs_det_gradient(z);
      for (std::size_t j = 0; j < d; ++j) {
        const double r = pb[j] - ld[j] - z[j];
        if (!std::isfinite(r)) return std::numeric_limits<double>::infinity();
        sum_sq += r * r;
      }
      ++count;
    } catch (const NumericalError&) {
      return std::numeric_limits<double>::infinity();
    }
  }
  return count ? std::sqrt(sum_sq / static_cast<double>(count * d))
               : std::numeric_limits<double>::infinity();
}

// Detect scale parents directly from whitened trajectory positions u_t and gradients gamma_t
// via correlation between u_{t, p} and log(gamma_{t, i}^2 + eps) - log(u_{t, i}^2 + eps).
inline std::vector<std::size_t> detect_trajectory_parents(
    const std::vector<Vec>& u_rows,
    const std::vector<Vec>& gamma_rows,
    const std::vector<std::size_t>& prior_parents,
    std::size_t max_parents = 4) {
  const std::size_t n = u_rows.size();
  if (n < 24 || u_rows[0].size() < 2) return prior_parents;
  const std::size_t d = u_rows[0].size();

  Vec mean_u(d, 0.0), var_u(d, 0.0);
  Vec log_curv(n * d, 0.0), mean_lc(d, 0.0), var_lc(d, 0.0);
  for (std::size_t t = 0; t < n; ++t) {
    for (std::size_t j = 0; j < d; ++j) {
      const double u = u_rows[t][j];
      const double g = gamma_rows[t][j];
      mean_u[j] += u;
      const double lc = std::log(g * g + 0.05) - std::log(u * u + 0.05);
      log_curv[t * d + j] = lc;
      mean_lc[j] += lc;
    }
  }
  for (std::size_t j = 0; j < d; ++j) {
    mean_u[j] /= static_cast<double>(n);
    mean_lc[j] /= static_cast<double>(n);
  }
  for (std::size_t t = 0; t < n; ++t) {
    for (std::size_t j = 0; j < d; ++j) {
      const double du = u_rows[t][j] - mean_u[j];
      const double dl = log_curv[t * d + j] - mean_lc[j];
      var_u[j] += du * du;
      var_lc[j] += dl * dl;
    }
  }

  std::vector<std::pair<double, std::size_t>> scored;
  const double r2_thresh = std::max(0.18, 8.0 / static_cast<double>(n));
  for (std::size_t p_cand = 0; p_cand < d; ++p_cand) {
    if (!(var_u[p_cand] > 1e-10)) continue;
    double sum_r2 = 0.0;
    std::size_t hits = 0;
    for (std::size_t i = 0; i < d; ++i) {
      if (i == p_cand || !(var_lc[i] > 1e-10)) continue;
      double cov = 0.0;
      for (std::size_t t = 0; t < n; ++t) {
        cov += (u_rows[t][p_cand] - mean_u[p_cand]) *
               (log_curv[t * d + i] - mean_lc[i]);
      }
      const double r2 = (cov * cov) / (var_u[p_cand] * var_lc[i]);
      if (r2 >= r2_thresh) {
        sum_r2 += r2;
        ++hits;
      }
    }
    if (hits > 0) scored.push_back({sum_r2, p_cand});
  }
  std::sort(scored.begin(), scored.end(),
            [](const auto& a, const auto& b) { return a.first > b.first; });

  std::vector<std::size_t> out = prior_parents;
  for (const auto& kv : scored) {
    if (out.size() >= std::min(max_parents, d - 1)) break;
    if (std::find(out.begin(), out.end(), kv.second) == out.end()) {
      out.push_back(kv.second);
    }
  }
  if (out.size() >= d) out.resize(d - 1);
  return out;
}

// Fit a WoodburyConditionalTransport directly on whitened (u_rows, gamma_rows) with zero target calls.
inline std::shared_ptr<const WoodburyConditionalTransport> fit_woodbury_on_whitened_samples(
    const Vec& mean,
    const std::shared_ptr<const LowRankBasis>& basis,
    const std::vector<std::size_t>& parents_in,
    const std::vector<Vec>& u_rows,
    const std::vector<Vec>& gamma_rows,
    std::size_t max_wb_rank = 8) {
  const std::size_t n = u_rows.size();
  const std::size_t d = mean.size();
  if (n < 16 || parents_in.empty() || parents_in.size() >= d) return nullptr;

  std::vector<std::size_t> parents;
  std::vector<bool> is_parent(d, false);
  for (auto idx : parents_in) {
    if (idx < d && !is_parent[idx] && parents.size() < std::min<std::size_t>(16, d - 1)) {
      is_parent[idx] = true;
      parents.push_back(idx);
    }
  }
  if (parents.empty()) return nullptr;
  std::vector<std::size_t> fibers;
  fibers.reserve(d - parents.size());
  for (std::size_t j = 0; j < d; ++j) {
    if (!is_parent[j]) fibers.push_back(j);
  }
  const std::size_t p = parents.size(), q = fibers.size();
  auto params = identity_parameters(q, p);

  // 1) Calibrate parent shifts and marginal log-scales (with 1.05x tail safety).
  std::vector<Vec> h_rows(n, Vec(p, 0.0));
  for (std::size_t k = 0; k < p; ++k) {
    const std::size_t pk = parents[k];
    double mu = 0.0;
    for (std::size_t t = 0; t < n; ++t) mu += u_rows[t][pk];
    mu /= static_cast<double>(n);
    double v_u = 0.0, v_g = 0.0;
    for (std::size_t t = 0; t < n; ++t) {
      const double du = u_rows[t][pk] - mu;
      v_u += du * du;
      v_g += gamma_rows[t][pk] * gamma_rows[t][pk];
      h_rows[t][k] = u_rows[t][pk];
    }
    v_u = std::max(1e-4, v_u / static_cast<double>(std::max<std::size_t>(1, n - 1)));
    v_g = std::max(1e-4, v_g / static_cast<double>(n));
    const double sd_emp = std::sqrt(v_u);
    const double sd_fish = 1.0 / std::sqrt(v_g);
    const double sd_blend = 1.05 * std::sqrt(sd_emp * std::max(sd_emp, 0.5 * sd_fish));
    params.parent_shift[k] = std::clamp(mu, -4.0, 4.0);
    params.parent_log_scale[k] = std::clamp(std::log(std::clamp(sd_blend, 0.25, 4.0)), -1.5, 1.5);
  }

  // Build design matrix H_design [p x p] with ridge regularization for fiber regressions on h.
  Vec HtH(p * p, 0.0);
  Vec mean_h(p, 0.0);
  for (std::size_t t = 0; t < n; ++t) {
    for (std::size_t j = 0; j < p; ++j) mean_h[j] += h_rows[t][j];
  }
  for (std::size_t j = 0; j < p; ++j) mean_h[j] /= static_cast<double>(n);

  const double reg_h = 4.0;
  for (std::size_t j = 0; j < p; ++j) HtH[j * p + j] = reg_h;
  for (std::size_t t = 0; t < n; ++t) {
    for (std::size_t j = 0; j < p; ++j) {
      const double hj = h_rows[t][j] - mean_h[j];
      for (std::size_t l = 0; l < p; ++l) {
        HtH[j * p + l] += hj * (h_rows[t][l] - mean_h[l]);
      }
    }
  }

  // 2) Fit fiber outer conditional log-scale ell_{s, i}(h) and conditional shift B_shift.
  // For u_i | h ~ N(mu_i(h), exp(2 ell_{s, i}(h))), log(gamma_i^2 + eps) - log(u_i^2 + eps) ≈ -4 ell_{s, i}(h).
  for (std::size_t i = 0; i < q; ++i) {
    const std::size_t fi = fibers[i];
    Vec rhs_s(p, 0.0);
    double mean_target_s = 0.0;
    std::vector<double> target_s(n, 0.0);
    for (std::size_t t = 0; t < n; ++t) {
      const double ui = u_rows[t][fi];
      const double gi = gamma_rows[t][fi];
      const double val = -0.25 * (std::log(gi * gi + 0.08) - std::log(ui * ui + 0.08));
      target_s[t] = val;
      mean_target_s += val;
    }
    mean_target_s /= static_cast<double>(n);
    for (std::size_t t = 0; t < n; ++t) {
      const double dv = target_s[t] - mean_target_s;
      for (std::size_t j = 0; j < p; ++j) {
        rhs_s[j] += (h_rows[t][j] - mean_h[j]) * dv;
      }
    }
    Vec slope_s;
    if (stein_detail::solve_linear_system(HtH, rhs_s, p, 1, slope_s)) {
      double intercept_s = mean_target_s;
      for (std::size_t j = 0; j < p; ++j) {
        const double sl = std::clamp(slope_s[j], -1.5, 1.5);
        params.fiber_cond_scale[i * p + j] = sl;
        intercept_s -= sl * mean_h[j];
      }
      params.fiber_log_scale[i] = std::clamp(intercept_s + 0.04, -2.0, 2.0);
    }

    // Score-debiased conditional location regression on 2 * tanh(0.5 * h).
    Vec TtT(p * p, 0.0), rhs_loc(p, 0.0);
    for (std::size_t j = 0; j < p; ++j) TtT[j * p + j] = reg_h;
    double sum_loc = 0.0;
    Vec mean_th(p, 0.0);
    for (std::size_t t = 0; t < n; ++t) {
      for (std::size_t j = 0; j < p; ++j) mean_th[j] += 2.0 * std::tanh(0.5 * h_rows[t][j]);
    }
    for (std::size_t j = 0; j < p; ++j) mean_th[j] /= static_cast<double>(n);

    std::vector<double> loc_est(n, 0.0);
    for (std::size_t t = 0; t < n; ++t) {
      double raw_s = params.fiber_log_scale[i];
      for (std::size_t j = 0; j < p; ++j) raw_s += params.fiber_cond_scale[i * p + j] * h_rows[t][j];
      double ell_s = 0.0, d_s = 0.0;
      transport_detail::bounded_log_scale(raw_s, ell_s, d_s);
      const double var_s = std::exp(2.0 * ell_s);
      const double step = std::clamp(var_s * gamma_rows[t][fi], -3.0 * std::sqrt(var_s), 3.0 * std::sqrt(var_s));
      loc_est[t] = u_rows[t][fi] - 0.5 * step;
      sum_loc += loc_est[t];
    }
    const double mean_loc = sum_loc / static_cast<double>(n);
    for (std::size_t t = 0; t < n; ++t) {
      for (std::size_t j = 0; j < p; ++j) {
        const double tj = 2.0 * std::tanh(0.5 * h_rows[t][j]) - mean_th[j];
        rhs_loc[j] += tj * (loc_est[t] - mean_loc);
        for (std::size_t l = 0; l < p; ++l) {
          TtT[j * p + l] += tj * (2.0 * std::tanh(0.5 * h_rows[t][l]) - mean_th[l]);
        }
      }
    }
    Vec slope_loc;
    if (stein_detail::solve_linear_system(TtT, rhs_loc, p, 1, slope_loc)) {
      double intercept_loc = mean_loc;
      for (std::size_t j = 0; j < p; ++j) {
        const double sl = std::clamp(slope_loc[j], -2.0, 2.0);
        params.fiber_linear[i * p + j] = sl;
        intercept_loc -= sl * mean_th[j];
      }
      params.fiber_shift[i] = std::clamp(intercept_loc, -3.0, 3.0);
    }
  }

  // 3) Extract moving low-rank Woodbury precision factor U_r in R^{q x r_wb} from
  // rescaled fiber scores across primary parent h_0 halves.
  Vec lambda0(q, 1.0);
  Vec linear_rhs(q, 0.0);
  std::size_t wb_rank = 0;
  Vec U_row_major;

  if (max_wb_rank > 0 && q >= 2 && n >= 24) {
    // Rescale fiber coordinates & scores by outer conditional scale s_i(h_t).
    std::vector<Vec> z_res(n, Vec(q, 0.0)), g_res(n, Vec(q, 0.0));
    std::vector<double> h0_vals(n, 0.0);
    for (std::size_t t = 0; t < n; ++t) {
      h0_vals[t] = h_rows[t][0];
      for (std::size_t i = 0; i < q; ++i) {
        const std::size_t fi = fibers[i];
        double raw_s = params.fiber_log_scale[i];
        double loc = params.fiber_shift[i];
        for (std::size_t j = 0; j < p; ++j) {
          raw_s += params.fiber_cond_scale[i * p + j] * h_rows[t][j];
          loc += params.fiber_linear[i * p + j] * (2.0 * std::tanh(0.5 * h_rows[t][j]));
        }
        double ell_s = 0.0, d_s = 0.0;
        transport_detail::bounded_log_scale(raw_s, ell_s, d_s);
        const double s_i = std::exp(ell_s);
        z_res[t][i] = (u_rows[t][fi] - loc) / s_i;
        g_res[t][i] = s_i * gamma_rows[t][fi];
      }
    }

    const double h0_med = stein_detail::median_of(h0_vals);
    double sum_h_hi = 0.0, sum_h_lo = 0.0;
    std::size_t n_hi = 0, n_lo = 0;
    for (std::size_t t = 0; t < n; ++t) {
      if (h0_vals[t] >= h0_med) { sum_h_hi += h0_vals[t]; ++n_hi; }
      else { sum_h_lo += h0_vals[t]; ++n_lo; }
    }

    if (n_hi >= 8 && n_lo >= 8) {
      const double dh = (sum_h_hi / static_cast<double>(n_hi)) -
                        (sum_h_lo / static_cast<double>(n_lo));
      if (dh > 0.25) {
        // Build subspace span from residual score excesses (g_res - z_res) in O(n * q).
        const std::size_t r_cand = std::min({max_wb_rank, q, n / 4});
        std::vector<Vec> raw_cols;
        raw_cols.reserve(r_cand);
        RNG proj_rng(0x9e3779b97f4a7c15ULL ^ static_cast<std::uint64_t>(q * 131 + n));
        for (std::size_t k = 0; k < r_cand; ++k) {
          Vec col(q, 0.0);
          for (std::size_t t = 0; t < n; ++t) {
            const double w = proj_rng.normal();
            for (std::size_t i = 0; i < q; ++i) {
              col[i] += w * (g_res[t][i] - z_res[t][i]);
            }
          }
          raw_cols.push_back(std::move(col));
        }
        const auto Q_sub = stein_detail::orthonormalize_columns(raw_cols, q);
        const std::size_t r_sub = Q_sub.size();
        if (r_sub > 0) {
          // Compare projected secant precision on hi vs lo halves in R^{r_sub x r_sub}.
          auto half_precision = [&](bool hi_half) {
            Vec ZtZ(r_sub * r_sub, 0.0), ZtG(r_sub * r_sub, 0.0);
            for (std::size_t k = 0; k < r_sub; ++k) {
              ZtZ[k * r_sub + k] = 2.0;
              ZtG[k * r_sub + k] = 2.0;
            }
            for (std::size_t t = 0; t < n; ++t) {
              if ((h0_vals[t] >= h0_med) != hi_half) continue;
              Vec z_proj(r_sub, 0.0), g_proj(r_sub, 0.0);
              for (std::size_t k = 0; k < r_sub; ++k) {
                z_proj[k] = dot(Q_sub[k], z_res[t]);
                g_proj[k] = dot(Q_sub[k], g_res[t]);
              }
              for (std::size_t k = 0; k < r_sub; ++k) {
                for (std::size_t l = 0; l < r_sub; ++l) {
                  ZtZ[k * r_sub + l] += z_proj[k] * z_proj[l];
                  ZtG[k * r_sub + l] += z_proj[k] * g_proj[l];
                }
              }
            }
            Vec P_sub;
            if (!stein_detail::solve_linear_system(ZtZ, ZtG, r_sub, r_sub, P_sub)) {
              P_sub.assign(r_sub * r_sub, 0.0);
              for (std::size_t k = 0; k < r_sub; ++k) P_sub[k * r_sub + k] = 1.0;
            }
            for (std::size_t k = 0; k < r_sub; ++k) {
              for (std::size_t l = 0; l < k; ++l) {
                const double avg = 0.5 * (P_sub[k * r_sub + l] + P_sub[l * r_sub + k]);
                P_sub[k * r_sub + l] = P_sub[l * r_sub + k] = avg;
              }
            }
            return P_sub;
          };

          const Vec P_hi = half_precision(true);
          const Vec P_lo = half_precision(false);
          double diff_hi = 0.0, diff_lo = 0.0;
          Vec dP_pos(r_sub * r_sub, 0.0), dP_neg(r_sub * r_sub, 0.0);
          for (std::size_t idx = 0; idx < r_sub * r_sub; ++idx) {
            dP_pos[idx] = P_hi[idx] - P_lo[idx];
            dP_neg[idx] = P_lo[idx] - P_hi[idx];
            diff_hi += std::max(0.0, dP_pos[idx]);
            diff_lo += std::max(0.0, dP_neg[idx]);
          }
          const bool hi_stronger = (diff_hi >= diff_lo);
          const Vec& dP = hi_stronger ? dP_pos : dP_neg;
          Vec eig_v, eig_Q;
          pilot_detail::symmetric_eigen(dP, r_sub, eig_v, eig_Q);

          std::vector<Vec> u_cols;
          for (std::size_t k = r_sub; k-- > 0;) {
            if (eig_v[k] > 0.20) {
              const double amp = std::sqrt(std::min(eig_v[k], 16.0) * 0.5);
              Vec col(q, 0.0);
              for (std::size_t l = 0; l < r_sub; ++l) {
                const double c = amp * eig_Q[l * r_sub + k];
                for (std::size_t i = 0; i < q; ++i) col[i] += c * Q_sub[l][i];
              }
              u_cols.push_back(std::move(col));
            }
          }
          wb_rank = u_cols.size();
          if (wb_rank > 0) {
            U_row_major.assign(q * wb_rank, 0.0);
            const double slope_a =
                std::clamp((hi_stronger ? 1.0 : -1.0) * (0.5 / std::max(0.5, dh)), -1.0, 1.0);
            for (std::size_t i = 0; i < q; ++i) {
              double row_sq = 0.0;
              for (std::size_t k = 0; k < wb_rank; ++k) {
                U_row_major[i * wb_rank + k] = u_cols[k][i];
                row_sq += u_cols[k][i] * u_cols[k][i];
              }
              params.woodbury_weight_slope[i * p + 0] = slope_a;
              // Compensate baseline outer log-scale at h = 0 so marginal variance at h = 0 stays calibrated.
              params.fiber_log_scale[i] += 0.25 * std::log1p(row_sq);
            }
          }
        }
      }
    }
  }

  return std::make_shared<WoodburyConditionalTransport>(
      mean, basis, std::move(parents), std::move(fibers), std::move(lambda0),
      wb_rank, std::move(U_row_major), std::move(linear_rhs), std::move(params));
}

// Lift an L-BFGS-fitted HierarchicalTransport into a WoodburyConditionalTransport, preserving
// its calibrated funnel parent/fiber scales while adding moving low-rank Woodbury precision modes
// extracted from typical-set probes (u_rows, gamma_rows).
inline std::shared_ptr<const WoodburyConditionalTransport> lift_hierarchical_to_woodbury(
    const HierarchicalTransport& hier,
    const std::vector<Vec>& u_rows,
    const std::vector<Vec>& gamma_rows,
    std::size_t max_wb_rank = 8) {
  const auto& parents = hier.parents();
  const auto& fibers = hier.fibers();
  const std::size_t p = parents.size(), q = fibers.size();
  const auto& hp = hier.parameters();

  auto params = identity_parameters(q, p);
  params.parent_shift = hp.parent_shift;
  params.parent_log_scale = hp.parent_log_scale;
  params.parent_linear = hp.parent_linear;
  params.parent_shear = hp.parent_shear;
  params.parent_cond_scale = hp.parent_cond_scale;

  Vec inv_sp(p, 1.0);
  for (std::size_t j = 0; j < p; ++j) {
    double ell0 = 0.0, d0 = 0.0;
    transport_detail::bounded_log_scale(hp.parent_log_scale[j], ell0, d0);
    inv_sp[j] = std::exp(-ell0);
  }
  for (std::size_t i = 0; i < q; ++i) {
    double log_s0 = hp.fiber_log_scale[i];
    double shift0 = hp.fiber_shift[i];
    for (std::size_t j = 0; j < p; ++j) {
      const double sl_s = hp.fiber_cond_scale[i * p + j] * inv_sp[j];
      const double sl_loc = hp.fiber_linear[i * p + j] * inv_sp[j];
      params.fiber_cond_scale[i * p + j] = sl_s;
      params.fiber_linear[i * p + j] = sl_loc;
      log_s0 -= sl_s * hp.parent_shift[j];
      shift0 -= sl_loc * (2.0 * std::tanh(0.5 * hp.parent_shift[j]));
    }
    params.fiber_log_scale[i] = std::clamp(log_s0, -kLogScaleBound + 0.1, kLogScaleBound - 0.1);
    params.fiber_shift[i] = shift0;
  }

  Vec lambda0(q, 1.0);
  Vec linear_rhs(q, 0.0);
  std::size_t wb_rank = 0;
  Vec U_row_major;

  const std::size_t n = u_rows.size();
  if (max_wb_rank > 0 && q >= 2 && n >= 24) {
    std::vector<Vec> z_res(n, Vec(q, 0.0)), g_res(n, Vec(q, 0.0));
    std::vector<double> h0_vals(n, 0.0);
    for (std::size_t t = 0; t < n; ++t) {
      h0_vals[t] = u_rows[t][parents[0]];
      for (std::size_t i = 0; i < q; ++i) {
        const std::size_t fi = fibers[i];
        double raw_s = params.fiber_log_scale[i];
        double loc = params.fiber_shift[i];
        for (std::size_t j = 0; j < p; ++j) {
          const double hj = u_rows[t][parents[j]];
          raw_s += params.fiber_cond_scale[i * p + j] * hj;
          loc += params.fiber_linear[i * p + j] * (2.0 * std::tanh(0.5 * hj));
        }
        double ell_s = 0.0, d_s = 0.0;
        transport_detail::bounded_log_scale(raw_s, ell_s, d_s);
        const double s_i = std::exp(ell_s);
        z_res[t][i] = (u_rows[t][fi] - loc) / s_i;
        g_res[t][i] = s_i * gamma_rows[t][fi];
      }
    }
    const double h0_med = stein_detail::median_of(h0_vals);
    double sum_hi = 0.0, sum_lo = 0.0;
    std::size_t n_hi = 0, n_lo = 0;
    for (std::size_t t = 0; t < n; ++t) {
      if (h0_vals[t] >= h0_med) { sum_hi += h0_vals[t]; ++n_hi; }
      else { sum_lo += h0_vals[t]; ++n_lo; }
    }
    if (n_hi >= 8 && n_lo >= 8) {
      const double dh = (sum_hi / static_cast<double>(n_hi)) - (sum_lo / static_cast<double>(n_lo));
      if (dh > 0.25) {
        const std::size_t r_cand = std::min({max_wb_rank, q, n / 4});
        std::vector<Vec> raw_cols;
        RNG proj_rng(0x517cc1b727220a95ULL ^ static_cast<std::uint64_t>(q * 97 + n));
        for (std::size_t k = 0; k < r_cand; ++k) {
          Vec col(q, 0.0);
          for (std::size_t t = 0; t < n; ++t) {
            const double w = proj_rng.normal();
            for (std::size_t i = 0; i < q; ++i) col[i] += w * (g_res[t][i] - z_res[t][i]);
          }
          raw_cols.push_back(std::move(col));
        }
        const auto Q_sub = stein_detail::orthonormalize_columns(raw_cols, q);
        const std::size_t r_sub = Q_sub.size();
        if (r_sub > 0) {
          auto half_prec = [&](bool hi_half) {
            Vec ZtZ(r_sub * r_sub, 0.0), ZtG(r_sub * r_sub, 0.0);
            for (std::size_t k = 0; k < r_sub; ++k) {
              ZtZ[k * r_sub + k] = 2.0;
              ZtG[k * r_sub + k] = 2.0;
            }
            for (std::size_t t = 0; t < n; ++t) {
              if ((h0_vals[t] >= h0_med) != hi_half) continue;
              Vec zp(r_sub), gp(r_sub);
              for (std::size_t k = 0; k < r_sub; ++k) {
                zp[k] = dot(Q_sub[k], z_res[t]);
                gp[k] = dot(Q_sub[k], g_res[t]);
              }
              for (std::size_t k = 0; k < r_sub; ++k) {
                for (std::size_t l = 0; l < r_sub; ++l) {
                  ZtZ[k * r_sub + l] += zp[k] * zp[l];
                  ZtG[k * r_sub + l] += zp[k] * gp[l];
                }
              }
            }
            Vec P_sub;
            if (!stein_detail::solve_linear_system(ZtZ, ZtG, r_sub, r_sub, P_sub)) {
              P_sub.assign(r_sub * r_sub, 0.0);
              for (std::size_t k = 0; k < r_sub; ++k) P_sub[k * r_sub + k] = 1.0;
            }
            for (std::size_t k = 0; k < r_sub; ++k) {
              for (std::size_t l = 0; l < k; ++l) {
                const double avg = 0.5 * (P_sub[k * r_sub + l] + P_sub[l * r_sub + k]);
                P_sub[k * r_sub + l] = P_sub[l * r_sub + k] = avg;
              }
            }
            return P_sub;
          };
          const Vec P_hi = half_prec(true), P_lo = half_prec(false);
          double diff_hi = 0.0, diff_lo = 0.0;
          Vec dP_pos(r_sub * r_sub, 0.0), dP_neg(r_sub * r_sub, 0.0);
          for (std::size_t idx = 0; idx < r_sub * r_sub; ++idx) {
            dP_pos[idx] = P_hi[idx] - P_lo[idx];
            dP_neg[idx] = P_lo[idx] - P_hi[idx];
            diff_hi += std::max(0.0, dP_pos[idx]);
            diff_lo += std::max(0.0, dP_neg[idx]);
          }
          const bool hi_stronger = diff_hi >= diff_lo;
          Vec eig_v, eig_Q;
          pilot_detail::symmetric_eigen(hi_stronger ? dP_pos : dP_neg, r_sub, eig_v, eig_Q);
          std::vector<Vec> u_cols;
          for (std::size_t k = r_sub; k-- > 0;) {
            if (eig_v[k] > 0.35) {
              const double amp = std::sqrt(std::min(eig_v[k], 16.0) * 0.5);
              Vec col(q, 0.0);
              for (std::size_t l = 0; l < r_sub; ++l) {
                const double c = amp * eig_Q[l * r_sub + k];
                for (std::size_t i = 0; i < q; ++i) col[i] += c * Q_sub[l][i];
              }
              u_cols.push_back(std::move(col));
            }
          }
          wb_rank = u_cols.size();
          if (wb_rank > 0) {
            U_row_major.assign(q * wb_rank, 0.0);
            const double slope_a =
                std::clamp((hi_stronger ? 1.0 : -1.0) * (0.5 / std::max(0.5, dh)), -1.0, 1.0);
            for (std::size_t i = 0; i < q; ++i) {
              double row_sq = 0.0;
              for (std::size_t k = 0; k < wb_rank; ++k) {
                U_row_major[i * wb_rank + k] = u_cols[k][i];
                row_sq += u_cols[k][i] * u_cols[k][i];
              }
              params.woodbury_weight_slope[i * p + 0] = slope_a;
              params.fiber_log_scale[i] += 0.25 * std::log1p(row_sq);
            }
          }
        }
      }
    }
  }

  return std::make_shared<WoodburyConditionalTransport>(
      hier.mean(), hier.basis_pointer(), parents, fibers, std::move(lambda0),
      wb_rank, std::move(U_row_major), std::move(linear_rhs), std::move(params));
}

} // namespace woodbury_detail

// Refit (mean, B_0) and optional WoodburyConditionalTransport directly on collected pi-states
// and physical negative log-density gradients (zero target evaluations).
inline TrajectoryRefitResult refit_from_pi_trajectory(
    const std::shared_ptr<const TransportMap>& current_map,
    const std::vector<std::size_t>& prior_parents,
    const double* q_traj,
    const double* g_traj,
    std::size_t n_states,
    std::size_t dim,
    bool allow_woodbury = true) {
  require(bool(current_map) && current_map->dimension() == dim && dim > 0,
          "invalid map or dimension for trajectory refit");
  TrajectoryRefitResult res;
  res.map = current_map;
  res.basis = std::make_shared<LowRankBasis>(current_map->basis());
  res.mean = current_map->mean();
  res.selected_kind = current_map->kind();
  res.detected_parents = prior_parents;

  if (n_states == 0 || !q_traj || !g_traj) return res;

  // Discard initial 25% burn-in states from the burst and filter nonfinite rows.
  const std::size_t skip = n_states >= 32 ? (n_states / 4) : 0;
  std::vector<Vec> q_rows, g_rows;
  q_rows.reserve(n_states - skip);
  g_rows.reserve(n_states - skip);
  for (std::size_t t = skip; t < n_states; ++t) {
    const double* qt = q_traj + t * dim;
    const double* gt = g_traj + t * dim;
    if (all_finite(qt, dim) && all_finite(gt, dim)) {
      q_rows.emplace_back(qt, qt + dim);
      g_rows.emplace_back(gt, gt + dim);
    }
  }
  res.used_states = q_rows.size();
  if (!q_rows.empty()) {
    res.q_last = q_rows.back();
    try {
      res.z_last = current_map->inverse(res.q_last);
    } catch (const NumericalError&) {
      res.z_last.assign(dim, 0.0);
    }
  }
  if (q_rows.size() < 20) return res;

  res.initial_score_residual_rms =
      woodbury_detail::trajectory_score_residual_rms(*current_map, q_rows, g_rows);
  res.selected_score_residual_rms = res.initial_score_residual_rms;

  const std::size_t n = q_rows.size();
  const LowRankBasis& B_old = current_map->basis();

  // 1) Compute empirical mean q_bar, mean gradient g_bar, and centered whitened differences.
  Vec q_bar(dim, 0.0), g_bar(dim, 0.0);
  for (std::size_t t = 0; t < n; ++t) {
    for (std::size_t j = 0; j < dim; ++j) {
      q_bar[j] += q_rows[t][j];
      g_bar[j] += g_rows[t][j];
    }
  }
  for (std::size_t j = 0; j < dim; ++j) {
    q_bar[j] /= static_cast<double>(n);
    g_bar[j] /= static_cast<double>(n);
  }

  std::vector<Vec> dU(n), dS(n);
  Vec var_u(dim, 0.0), sec_us(dim, 0.0), var_s(dim, 0.0);
  for (std::size_t t = 0; t < n; ++t) {
    Vec dq(dim), dg(dim);
    for (std::size_t j = 0; j < dim; ++j) {
      dq[j] = q_rows[t][j] - q_bar[j];
      dg[j] = g_rows[t][j] - g_bar[j];
    }
    dU[t] = B_old.apply(std::move(dq), false, true);
    dS[t] = B_old.apply(dg, true, false);
    for (std::size_t j = 0; j < dim; ++j) {
      var_u[j] += dU[t][j] * dU[t][j];
      sec_us[j] += dU[t][j] * dS[t][j];
      var_s[j] += dS[t][j] * dS[t][j];
    }
  }

  // 2) Envelope diagonal scale update across all d coordinates:
  // On unmixed short bursts s_emp << s_sec, while on heavy-tailed targets s_emp > s_sec.
  // Taking max(s_sec, s_emp) avoids shrinking slow directions toward correlated burst variance.
  const double df = static_cast<double>(n - 1);
  Vec d_corr(dim, 1.0);
  for (std::size_t j = 0; j < dim; ++j) {
    const double s_emp = std::sqrt((var_u[j] + 0.25) / (df + 0.25));
    double s_sec = 1.0;
    if (var_u[j] > 1e-8 && sec_us[j] > 1e-8) {
      const double raw_sec = std::sqrt(var_u[j] / sec_us[j]);
      const double vis = var_u[j] / (var_u[j] + 0.05);
      s_sec = vis * raw_sec + (1.0 - vis) * 1.0;
    }
    d_corr[j] = std::clamp(1.03 * std::max(s_sec, s_emp), 0.05, 32.0);
  }

  // 3) Subspace Stein-GLS secant + sample-covariance envelope in span of dU / d_corr.
  const std::size_t r_max = std::min<std::size_t>({n > 6 ? n / 2 : 0, 32, dim});
  std::vector<Vec> Q_sub;
  if (r_max > 0) {
    std::vector<Vec> raw_dirs;
    if (dim <= r_max) {
      raw_dirs.assign(dim, Vec(dim, 0.0));
      for (std::size_t j = 0; j < dim; ++j) raw_dirs[j][j] = 1.0;
    } else {
      Vec Gram(n * n, 0.0);
      for (std::size_t t = 0; t < n; ++t) {
        for (std::size_t s_idx = t; s_idx < n; ++s_idx) {
          double ip = 0.0;
          for (std::size_t j = 0; j < dim; ++j) {
            ip += (dU[t][j] / d_corr[j]) * (dU[s_idx][j] / d_corr[j]);
          }
          Gram[t * n + s_idx] = Gram[s_idx * n + t] = ip;
        }
      }
      Vec g_vals, g_vecs;
      pilot_detail::symmetric_eigen(std::move(Gram), n, g_vals, g_vecs);
      for (std::size_t k = n; k-- > 0 && raw_dirs.size() < r_max;) {
        if (!(g_vals[k] > 1e-8)) break;
        Vec dir(dim, 0.0);
        for (std::size_t t = 0; t < n; ++t) {
          const double w = g_vecs[t * n + k];
          for (std::size_t j = 0; j < dim; ++j) dir[j] += w * (dU[t][j] / d_corr[j]);
        }
        raw_dirs.push_back(std::move(dir));
      }
    }
    Q_sub = stein_detail::orthonormalize_columns(raw_dirs, dim);
  }

  std::vector<Vec> Q_c;
  Vec psi_c;
  res.subspace_rank = Q_sub.size();
  if (!Q_sub.empty()) {
    const std::size_t r_s = Q_sub.size();
    Vec UtU_raw(r_s * r_s, 0.0), UtS_raw(r_s * r_s, 0.0);
    for (std::size_t t = 0; t < n; ++t) {
      Vec u_tilde(dim), s_tilde(dim);
      for (std::size_t j = 0; j < dim; ++j) {
        u_tilde[j] = dU[t][j] / d_corr[j];
        s_tilde[j] = dS[t][j] * d_corr[j];
      }
      Vec up(r_s), sp(r_s);
      for (std::size_t k = 0; k < r_s; ++k) {
        up[k] = dot(Q_sub[k], u_tilde);
        sp[k] = dot(Q_sub[k], s_tilde);
      }
      for (std::size_t k = 0; k < r_s; ++k) {
        for (std::size_t l = 0; l < r_s; ++l) {
          UtU_raw[k * r_s + l] += up[k] * up[l];
          UtS_raw[k * r_s + l] += up[k] * sp[l];
        }
      }
    }

    double tr_u = 0.0;
    for (std::size_t k = 0; k < r_s; ++k) tr_u += UtU_raw[k * r_s + k];
    const double reg_tiny = std::max(1e-6, 1e-5 * (tr_u / static_cast<double>(r_s)));
    Vec UtU = UtU_raw, UtS = UtS_raw;
    for (std::size_t k = 0; k < r_s; ++k) {
      UtU[k * r_s + k] += reg_tiny;
      UtS[k * r_s + k] += reg_tiny;
    }

    Vec P_sub;
    if (stein_detail::solve_linear_system(UtU, UtS, r_s, r_s, P_sub)) {
      for (std::size_t k = 0; k < r_s; ++k) {
        for (std::size_t l = 0; l < k; ++l) {
          const double avg = 0.5 * (P_sub[k * r_s + l] + P_sub[l * r_s + k]);
          P_sub[k * r_s + l] = P_sub[l * r_s + k] = avg;
        }
      }
      Vec p_vals, p_vecs;
      pilot_detail::symmetric_eigen(P_sub, r_s, p_vals, p_vecs);

      // Envelope of inverse secant precision P_sub^{-1} and empirical covariance Sigma_emp
      // along each eigenmode of P_sub, shrunk to 1.0 only along unvisited directions.
      Vec C_sub(r_s * r_s, 0.0);
      for (std::size_t m = 0; m < r_s; ++m) {
        // Measure excitation energy along p_vecs[:, m].
        double exc = 0.0;
        for (std::size_t k = 0; k < r_s; ++k) {
          const double vk = p_vecs[k * r_s + m];
          for (std::size_t l = 0; l < r_s; ++l) {
            exc += vk * UtU_raw[k * r_s + l] * p_vecs[l * r_s + m];
          }
        }
        const double vis = exc / (exc + 0.05);
        const double inv_lam_raw = 1.0 / std::clamp(p_vals[m], 1e-3, 1e3);
        const double inv_lam = vis * inv_lam_raw + (1.0 - vis) * 1.0;
        const double sig_emp_m = exc / std::max(1.0, df);
        const double env_var = 1.06 * std::max(inv_lam, sig_emp_m);
        for (std::size_t k = 0; k < r_s; ++k) {
          for (std::size_t l = 0; l < r_s; ++l) {
            C_sub[k * r_s + l] += p_vecs[k * r_s + m] * env_var * p_vecs[l * r_s + m];
          }
        }
      }
      for (std::size_t k = 0; k < r_s; ++k) {
        for (std::size_t l = 0; l < k; ++l) {
          const double avg = 0.5 * (C_sub[k * r_s + l] + C_sub[l * r_s + k]);
          C_sub[k * r_s + l] = C_sub[l * r_s + k] = avg;
        }
      }
      Vec c_vals, c_vecs;
      pilot_detail::symmetric_eigen(C_sub, r_s, c_vals, c_vecs);
      for (std::size_t m = 0; m < r_s; ++m) {
        const double mult = std::clamp(std::sqrt(std::max(1e-4, c_vals[m])), 0.05, 32.0);
        if (std::abs(std::log(mult)) < 0.02) continue;
        Vec dir(dim, 0.0);
        for (std::size_t k = 0; k < r_s; ++k) {
          const double w = c_vecs[k * r_s + m];
          for (std::size_t j = 0; j < dim; ++j) dir[j] += w * Q_sub[k][j];
        }
        Q_c.push_back(std::move(dir));
        psi_c.push_back(mult);
      }
      Q_c = stein_detail::orthonormalize_columns(Q_c, dim);
      psi_c.resize(Q_c.size());
    }
  }

  const std::size_t max_basis_rank = std::min<std::size_t>(std::max<std::size_t>(dim, 24), 64);
  auto B_new = stein_detail::compose_low_rank_bases(B_old, d_corr, Q_c, psi_c, max_basis_rank);

  // 4) Score-debiased Stein-GLS mean update: m_cand(eta) = q_bar - eta * B_new * B_new^T * g_bar,
  // selecting eta by minimum zero-call trajectory score residual RMS.
  // Note B_new includes the 1.03 * sqrt(1.06) ~= 1.06x PSIS tail overdispersion factor, so
  // B_new * B_new^T ≈ 1.124 * P^{-1}; testing eta in {1.0, 1.0 / 1.124, 0.65, 0.35, 0.0} hits exact Newton too!
  const Vec bt_gbar = B_new->apply(g_bar, true, false);
  const Vec step_mu = B_new->apply(bt_gbar, false, false);
  Vec m_new = q_bar;
  std::shared_ptr<const LowRankTransport> affine_cand;
  double best_affine_rms = std::numeric_limits<double>::infinity();
  for (double eta_try : {1.0 / 1.124, 1.0, 0.65, 0.35, 0.0}) {
    Vec m_try(dim);
    for (std::size_t j = 0; j < dim; ++j) m_try[j] = q_bar[j] - eta_try * step_mu[j];
    auto cand_try = std::make_shared<LowRankTransport>(
        m_try, B_new, std::vector<Vec>{}, transport_detail::identity_parameters(0));
    const double rms_try =
        woodbury_detail::trajectory_score_residual_rms(*cand_try, q_rows, g_rows);
    if (rms_try < best_affine_rms) {
      best_affine_rms = rms_try;
      m_new = std::move(m_try);
      affine_cand = std::move(cand_try);
    }
  }
  if (!affine_cand) {
    affine_cand = std::make_shared<LowRankTransport>(
        m_new, B_new, std::vector<Vec>{}, transport_detail::identity_parameters(0));
    best_affine_rms = woodbury_detail::trajectory_score_residual_rms(*affine_cand, q_rows, g_rows);
  }
  res.affine_score_residual_rms = best_affine_rms;

  std::shared_ptr<const TransportMap> best_cand = affine_cand;
  double best_rms = res.affine_score_residual_rms;
  std::string best_kind = "affine";

  // 5) Transform trajectory into (m_new, B_new) whitened space and test WoodburyConditionalTransport.
  if (allow_woodbury && dim >= 2) {
    std::vector<Vec> u_rows(n), gamma_rows(n);
    for (std::size_t t = 0; t < n; ++t) {
      Vec dq(dim);
      for (std::size_t j = 0; j < dim; ++j) dq[j] = q_rows[t][j] - m_new[j];
      u_rows[t] = B_new->apply(std::move(dq), false, true);
      gamma_rows[t] = B_new->apply(g_rows[t], true, false);
    }
    res.detected_parents =
        woodbury_detail::detect_trajectory_parents(u_rows, gamma_rows, prior_parents);
    if (!res.detected_parents.empty()) {
      auto wb_cand = woodbury_detail::fit_woodbury_on_whitened_samples(
          m_new, B_new, res.detected_parents, u_rows, gamma_rows);
      if (wb_cand) {
        res.woodbury_rank = wb_cand->rank();
        res.woodbury_score_residual_rms =
            woodbury_detail::trajectory_score_residual_rms(*wb_cand, q_rows, g_rows);
        if (std::isfinite(res.woodbury_score_residual_rms) &&
            res.woodbury_score_residual_rms < 0.98 * best_rms) {
          best_cand = wb_cand;
          best_rms = res.woodbury_score_residual_rms;
          best_kind = "woodbury";
        }
      }
    }
  }

  // Always return the refitted candidate in res (caller runs PSIS Gate #2 to compare against Gate #1!),
  // unless internal residuals blew up nonfinitely.
  if (std::isfinite(best_rms)) {
    res.map = best_cand;
    res.basis = B_new;
    res.mean = std::move(m_new);
    res.selected_kind = best_kind;
    res.selected_score_residual_rms = best_rms;
    res.updated = true;
    try {
      res.z_last = res.map->inverse(res.q_last);
    } catch (const NumericalError&) {
      res.z_last.assign(dim, 0.0);
    }
  }
  return res;
}

} // namespace weftmc
