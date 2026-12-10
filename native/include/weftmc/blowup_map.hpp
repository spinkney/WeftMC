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

// Native C++17 implementation of MultiParentPulledBackTarget (block lower-triangular O(d)
// multi-parent Rao-Blackwell blow-up diffeomorphism).
class MultiParentBlowupMap {
 public:
  struct ParentTerm {
    std::size_t parent = 0;
    std::vector<std::size_t> child_positions;  // indices into children_
    std::vector<double> alpha;                 // len = child_positions.size()
    std::vector<double> c_prior;               // len = child_positions.size()
    std::vector<double> mu0;                   // len = child_positions.size()
    std::vector<double> hm_M;                  // row-major (child_positions.size() x hm_cols_.size())
  };

  static constexpr double kPrecFloor = 1e-12;
  static constexpr double kExpLinearLimit = 14.0;
  static constexpr double kExpSatMargin = 2.0;

  MultiParentBlowupMap() = default;

  MultiParentBlowupMap(std::size_t dim,
                       std::vector<std::size_t> children,
                       std::vector<double> w0,
                       std::vector<double> a0,
                       std::vector<std::size_t> hm_cols,
                       std::vector<double> hm_q0,
                       std::vector<ParentTerm> parent_terms)
      : dim_(dim),
        children_(std::move(children)),
        w0_(std::move(w0)),
        a0_(std::move(a0)),
        hm_cols_(std::move(hm_cols)),
        hm_q0_(std::move(hm_q0)),
        parent_terms_(std::move(parent_terms)) {
    require(dim_ > 0, "MultiParentBlowupMap: dim must be positive");
    const std::size_t n_ch = children_.size();
    require(w0_.size() == n_ch && a0_.size() == n_ch, "MultiParentBlowupMap: w0/a0 size mismatch");
    require(hm_cols_.size() == hm_q0_.size(), "MultiParentBlowupMap: hm size mismatch");
    for (std::size_t c : children_) require(c < dim_, "MultiParentBlowupMap: child index out of range");
    for (std::size_t h : hm_cols_) require(h < dim_, "MultiParentBlowupMap: hm index out of range");
    for (const auto& t : parent_terms_) {
      require(t.parent < dim_, "MultiParentBlowupMap: parent index out of range");
      const std::size_t mt = t.child_positions.size();
      require(t.alpha.size() == mt && t.c_prior.size() == mt && t.mu0.size() == mt,
              "MultiParentBlowupMap: term array size mismatch");
      require(t.hm_M.empty() || t.hm_M.size() == mt * hm_cols_.size(),
              "MultiParentBlowupMap: hm_M size mismatch");
      for (std::size_t pos : t.child_positions) {
        require(pos < n_ch, "MultiParentBlowupMap: child_position out of range");
      }
    }
  }

  std::size_t dimension() const { return dim_; }
  bool empty() const { return children_.empty(); }

  static inline void soft_clamp_exp_arg(double u, double& u_eff, double& du_eff) {
    const double au = std::abs(u);
    if (au <= kExpLinearLimit) {
      u_eff = u;
      du_eff = 1.0;
      return;
    }
    const double excess = (au - kExpLinearLimit) / kExpSatMargin;
    const double th = std::tanh(excess);
    u_eff = (u >= 0.0 ? 1.0 : -1.0) * (kExpLinearLimit + kExpSatMargin * th);
    du_eff = 1.0 - th * th;
  }

  // Forward map single row: xi (dim) -> q (dim), returns log |det dq/dxi|.
  // Scratch buffers prec_buf, num_buf, s_buf, mu_post_buf have size children_.size().
  double forward_row(const double* xi, double* q_out,
                     std::vector<double>& prec_buf,
                     std::vector<double>& num_buf) const {
    std::memcpy(q_out, xi, dim_ * sizeof(double));
    const std::size_t n_ch = children_.size();
    if (n_ch == 0) return 0.0;

    prec_buf.resize(n_ch);
    num_buf.resize(n_ch);
    for (std::size_t i = 0; i < n_ch; ++i) {
      prec_buf[i] = w0_[i] + kPrecFloor;
      num_buf[i] = a0_[i];
    }

    const std::size_t n_hm = hm_cols_.size();
    std::vector<double> d_hm(n_hm);
    for (std::size_t h = 0; h < n_hm; ++h) {
      d_hm[h] = xi[hm_cols_[h]] - hm_q0_[h];
    }

    for (const auto& t : parent_terms_) {
      const double xi_p = xi[t.parent];
      const std::size_t mt = t.child_positions.size();
      const bool has_hm = (n_hm > 0 && !t.hm_M.empty());
      for (std::size_t k = 0; k < mt; ++k) {
        const std::size_t pos = t.child_positions[k];
        double u_eff = 0.0, du_eff = 1.0;
        soft_clamp_exp_arg(t.alpha[k] * xi_p, u_eff, du_eff);
        const double kp = t.c_prior[k] * std::exp(u_eff);
        double mu_p = t.mu0[k];
        if (has_hm) {
          const double* m_row = t.hm_M.data() + k * n_hm;
          for (std::size_t h = 0; h < n_hm; ++h) mu_p += m_row[h] * d_hm[h];
        }
        prec_buf[pos] += kp;
        num_buf[pos] += kp * mu_p;
      }
    }

    double log_jac = 0.0;
    for (std::size_t i = 0; i < n_ch; ++i) {
      const double inv_sqrt_p = 1.0 / std::sqrt(prec_buf[i]);
      const double mu_post = num_buf[i] / prec_buf[i];
      const std::size_t ch_idx = children_[i];
      q_out[ch_idx] = mu_post + inv_sqrt_p * xi[ch_idx];
      log_jac += std::log(inv_sqrt_p);
    }
    return log_jac;
  }

  // Forward map + exact potential gradient pullback:
  // Given U_q = -logp(q) and g_U_q = -grad_q logp(q), computes:
  //   U_xi = U_q - log_jac
  //   g_U_xi = J^T g_U_q - grad_xi(log_jac)
  void forward_and_pullback_potential(const double* xi,
                                      const double* g_u_q,
                                      double* g_u_xi_out,
                                      double& log_jac_out) const {
    std::memcpy(g_u_xi_out, g_u_q, dim_ * sizeof(double));
    const std::size_t n_ch = children_.size();
    if (n_ch == 0) {
      log_jac_out = 0.0;
      return;
    }

    std::vector<double> prec(n_ch), num(n_ch);
    for (std::size_t i = 0; i < n_ch; ++i) {
      prec[i] = w0_[i] + kPrecFloor;
      num[i] = a0_[i];
    }

    const std::size_t n_hm = hm_cols_.size();
    std::vector<double> d_hm(n_hm);
    for (std::size_t h = 0; h < n_hm; ++h) {
      d_hm[h] = xi[hm_cols_[h]] - hm_q0_[h];
    }

    struct TermCache {
      std::vector<double> kp;
      std::vector<double> mu_p;
      std::vector<double> al_eff;
    };
    std::vector<TermCache> caches(parent_terms_.size());

    for (std::size_t ti = 0; ti < parent_terms_.size(); ++ti) {
      const auto& t = parent_terms_[ti];
      const double xi_p = xi[t.parent];
      const std::size_t mt = t.child_positions.size();
      const bool has_hm = (n_hm > 0 && !t.hm_M.empty());
      auto& tc = caches[ti];
      tc.kp.resize(mt);
      tc.mu_p.resize(mt);
      tc.al_eff.resize(mt);
      for (std::size_t k = 0; k < mt; ++k) {
        const std::size_t pos = t.child_positions[k];
        double u_eff = 0.0, du_eff = 1.0;
        soft_clamp_exp_arg(t.alpha[k] * xi_p, u_eff, du_eff);
        const double kp = t.c_prior[k] * std::exp(u_eff);
        double mu_p = t.mu0[k];
        if (has_hm) {
          const double* m_row = t.hm_M.data() + k * n_hm;
          for (std::size_t h = 0; h < n_hm; ++h) mu_p += m_row[h] * d_hm[h];
        }
        prec[pos] += kp;
        num[pos] += kp * mu_p;
        tc.kp[k] = kp;
        tc.mu_p[k] = mu_p;
        tc.al_eff[k] = t.alpha[k] * du_eff;
      }
    }

    std::vector<double> s(n_ch), mu_post(n_ch);
    double log_jac = 0.0;
    for (std::size_t i = 0; i < n_ch; ++i) {
      s[i] = 1.0 / std::sqrt(prec[i]);
      mu_post[i] = num[i] / prec[i];
      log_jac += std::log(s[i]);
    }
    log_jac_out = log_jac;

    for (std::size_t ti = 0; ti < parent_terms_.size(); ++ti) {
      const auto& t = parent_terms_[ti];
      const auto& tc = caches[ti];
      const std::size_t mt = t.child_positions.size();
      const bool has_hm = (n_hm > 0 && !t.hm_M.empty());
      double acc_p = 0.0;
      for (std::size_t k = 0; k < mt; ++k) {
        const std::size_t pos = t.child_positions[k];
        const std::size_t ch_idx = children_[pos];
        const double g_m = g_u_q[ch_idx];
        const double lam = tc.kp[k] / prec[pos];
        const double al_e = tc.al_eff[k];
        const double dq_dv = al_e * lam * (tc.mu_p[k] - mu_post[pos]) -
                             0.5 * al_e * lam * (s[pos] * xi[ch_idx]);
        const double dlogjac_dv = -0.5 * al_e * lam;
        // For potential U_xi = U_q - log_jac: dU_xi/dp = dU_q/dp + sum g_U_m * dq_dv - dlogjac_dv.
        acc_p += g_m * dq_dv - dlogjac_dv;
        if (has_hm) {
          const double w_hm = g_m * lam;
          const double* m_row = t.hm_M.data() + k * n_hm;
          for (std::size_t h = 0; h < n_hm; ++h) {
            g_u_xi_out[hm_cols_[h]] += w_hm * m_row[h];
          }
        }
      }
      g_u_xi_out[t.parent] += acc_p;
    }

    for (std::size_t i = 0; i < n_ch; ++i) {
      const std::size_t ch_idx = children_[i];
      g_u_xi_out[ch_idx] = g_u_q[ch_idx] * s[i];
    }
  }

 private:
  std::size_t dim_ = 0;
  std::vector<std::size_t> children_;
  std::vector<double> w0_;
  std::vector<double> a0_;
  std::vector<std::size_t> hm_cols_;
  std::vector<double> hm_q0_;
  std::vector<ParentTerm> parent_terms_;
};

// Native BatchTarget wrapper applying MultiParentBlowupMap directly in C++ (zero Python callbacks).
class BlowupBatchTarget final : public BatchTarget {
 public:
  BlowupBatchTarget(const BatchTarget& base, const MultiParentBlowupMap& map)
      : base_(base), map_(map) {
    require(base_.dimension() == map_.dimension(), "BlowupBatchTarget dimension mismatch");
  }

  std::size_t dimension() const override { return base_.dimension(); }
  std::size_t threads() const override { return base_.threads(); }

  void evaluate(const Vec& xi, double& potential, Vec& gradient) const override {
    const std::size_t d = dimension();
    require(xi.size() == d, "BlowupBatchTarget input dimension mismatch");
    Vec q(d);
    std::vector<double> prec_buf, num_buf;
    const double log_jac = map_.forward_row(xi.data(), q.data(), prec_buf, num_buf);
    double u_q = 0.0;
    Vec g_u_q;
    base_.evaluate(q, u_q, g_u_q);
    double lj_check = log_jac;
    gradient.resize(d);
    map_.forward_and_pullback_potential(xi.data(), g_u_q.data(), gradient.data(), lj_check);
    potential = u_q - lj_check;
    finite(potential, "BlowupBatchTarget potential");
    finite(gradient, "BlowupBatchTarget gradient");
  }

  void evaluate_batch(std::size_t m, const double* xi, bool need_grad,
                      double* out_u, double* out_grad,
                      std::uint8_t* out_valid) const override {
    if (m == 0) return;
    const std::size_t d = dimension();
    std::vector<double> q_batch(m * d, NAN);
    std::vector<double> log_jacs(m, NAN);
    std::vector<std::uint8_t> map_ok(m, 0);
    std::vector<double> prec_buf, num_buf;

    for (std::size_t r = 0; r < m; ++r) {
      const double* xi_r = xi + r * d;
      bool fin = true;
      for (std::size_t j = 0; j < d; ++j) {
        if (!std::isfinite(xi_r[j])) { fin = false; break; }
      }
      if (!fin) continue;
      double* q_r = q_batch.data() + r * d;
      const double lj = map_.forward_row(xi_r, q_r, prec_buf, num_buf);
      bool q_fin = std::isfinite(lj);
      if (q_fin) {
        for (std::size_t j = 0; j < d; ++j) {
          if (!std::isfinite(q_r[j])) { q_fin = false; break; }
        }
      }
      if (q_fin) {
        log_jacs[r] = lj;
        map_ok[r] = 1;
      } else {
        for (std::size_t j = 0; j < d; ++j) q_r[j] = NAN;
      }
    }

    std::vector<double> g_q_batch(need_grad ? m * d : 0, NAN);
    base_.evaluate_batch(m, q_batch.data(), need_grad, out_u,
                         need_grad ? g_q_batch.data() : nullptr, out_valid);

    for (std::size_t r = 0; r < m; ++r) {
      if (!map_ok[r] || !out_valid[r] || !std::isfinite(out_u[r])) {
        out_valid[r] = 0;
        out_u[r] = NAN;
        if (need_grad && out_grad) {
          for (std::size_t j = 0; j < d; ++j) out_grad[r * d + j] = NAN;
        }
        continue;
      }
      if (need_grad && out_grad) {
        double lj = 0.0;
        map_.forward_and_pullback_potential(xi + r * d, g_q_batch.data() + r * d,
                                            out_grad + r * d, lj);
        out_u[r] -= lj;
        bool ok_g = std::isfinite(out_u[r]);
        if (ok_g) {
          for (std::size_t j = 0; j < d; ++j) {
            if (!std::isfinite(out_grad[r * d + j])) { ok_g = false; break; }
          }
        }
        if (!ok_g) {
          out_valid[r] = 0;
          out_u[r] = NAN;
          for (std::size_t j = 0; j < d; ++j) out_grad[r * d + j] = NAN;
        }
      } else {
        out_u[r] -= log_jacs[r];
        if (!std::isfinite(out_u[r])) {
          out_valid[r] = 0;
          out_u[r] = NAN;
        }
      }
    }
  }

 private:
  const BatchTarget& base_;
  const MultiParentBlowupMap& map_;
};

}  // namespace weftmc
