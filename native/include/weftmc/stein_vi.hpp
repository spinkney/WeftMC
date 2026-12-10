#pragma once
#include "transport.hpp"

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <exception>
#include <functional>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <thread>
#if !defined(_WIN32)
#include <pthread.h>
#endif

namespace weftmc {

// Persistent C++17 worker pool for lock-free row-partitioned batch evaluations.
// On POSIX/macOS, std::thread defaults to a 512 KB stack on secondary threads,
// which overflows on large generated Stan models (e.g., ctsem state-space EKF).
// Allocate 16 MB stacks on POSIX worker threads to match main-thread headroom.
class WorkerPool {
  std::size_t n_threads_;
  std::mutex mutex_;
  std::condition_variable cv_work_;
  std::condition_variable cv_done_;
  std::uint64_t generation_ = 0;
  std::size_t active_workers_ = 0;
  bool stop_ = false;
  std::function<void(std::size_t)> task_;
#if !defined(_WIN32)
  struct WorkerArg {
    WorkerPool* self;
    std::size_t id;
  };
  std::vector<pthread_t> workers_;
  static void* pthread_entry(void* raw) {
    std::unique_ptr<WorkerArg> arg(static_cast<WorkerArg*>(raw));
    arg->self->worker_loop(arg->id);
    return nullptr;
  }
#else
  std::vector<std::thread> workers_;
#endif

  void worker_loop(std::size_t worker_id) {
    std::uint64_t seen = 0;
    for (;;) {
      std::function<void(std::size_t)> fn;
      {
        std::unique_lock<std::mutex> lock(mutex_);
        cv_work_.wait(lock, [&] { return stop_ || generation_ != seen; });
        if (stop_) return;
        seen = generation_;
        fn = task_;
      }
      fn(worker_id);
      {
        std::lock_guard<std::mutex> lock(mutex_);
        if (--active_workers_ == 0) cv_done_.notify_one();
      }
    }
  }

public:
  explicit WorkerPool(std::size_t n_threads)
      : n_threads_(std::max<std::size_t>(1, n_threads)) {
    if (n_threads_ > 1) {
      workers_.reserve(n_threads_ - 1);
#if !defined(_WIN32)
      pthread_attr_t attr;
      if (pthread_attr_init(&attr) != 0) {
        throw std::runtime_error("pthread_attr_init failed in WorkerPool");
      }
      constexpr std::size_t kStackBytes = 16u * 1024u * 1024u;
      (void)pthread_attr_setstacksize(&attr, kStackBytes);
      for (std::size_t t = 1; t < n_threads_; ++t) {
        auto arg = std::make_unique<WorkerArg>(WorkerArg{this, t});
        pthread_t tid{};
        const int rc = pthread_create(&tid, &attr, &WorkerPool::pthread_entry, arg.get());
        if (rc != 0) {
          pthread_attr_destroy(&attr);
          {
            std::lock_guard<std::mutex> lock(mutex_);
            stop_ = true;
          }
          cv_work_.notify_all();
          for (pthread_t w : workers_) (void)pthread_join(w, nullptr);
          workers_.clear();
          throw std::runtime_error("pthread_create failed in WorkerPool");
        }
        (void)arg.release();
        workers_.push_back(tid);
      }
      pthread_attr_destroy(&attr);
#else
      for (std::size_t t = 1; t < n_threads_; ++t) {
        workers_.emplace_back([this, t] { worker_loop(t); });
      }
#endif
    }
  }

  ~WorkerPool() {
    if (!workers_.empty()) {
      {
        std::lock_guard<std::mutex> lock(mutex_);
        stop_ = true;
      }
      cv_work_.notify_all();
#if !defined(_WIN32)
      for (pthread_t w : workers_) {
        (void)pthread_join(w, nullptr);
      }
#else
      for (auto& w : workers_) {
        if (w.joinable()) w.join();
      }
#endif
    }
  }

  WorkerPool(const WorkerPool&) = delete;
  WorkerPool& operator=(const WorkerPool&) = delete;

  std::size_t size() const { return n_threads_; }

  template <typename RangeFn>
  void parallel_rows(std::size_t total_rows, RangeFn&& fn) {
    if (total_rows == 0) return;
    const std::size_t use_threads = std::min(n_threads_, total_rows);
    if (use_threads <= 1) {
      fn(0, 0, total_rows);
      return;
    }
    std::vector<std::exception_ptr> errors(use_threads);
    auto run_slice = [&](std::size_t t) {
      if (t >= use_threads) return;
      const std::size_t begin = (total_rows * t) / use_threads;
      const std::size_t end = (total_rows * (t + 1)) / use_threads;
      if (begin >= end) return;
      try {
        fn(t, begin, end);
      } catch (...) {
        errors[t] = std::current_exception();
      }
    };
    {
      std::lock_guard<std::mutex> lock(mutex_);
      task_ = run_slice;
      active_workers_ = n_threads_ - 1;
      ++generation_;
    }
    cv_work_.notify_all();
    run_slice(0);
    {
      std::unique_lock<std::mutex> lock(mutex_);
      cv_done_.wait(lock, [&] { return active_workers_ == 0; });
      task_ = nullptr;
    }
    for (auto& ep : errors) {
      if (ep) std::rethrow_exception(ep);
    }
  }

  template <typename ItemFn>
  void parallel_dynamic(std::size_t total_items, ItemFn&& fn) {
    if (total_items == 0) return;
    const std::size_t use_threads = std::min(n_threads_, total_items);
    if (use_threads <= 1) {
      for (std::size_t i = 0; i < total_items; ++i) {
        fn(0, i);
      }
      return;
    }
    std::atomic<std::size_t> next_item{0};
    std::vector<std::exception_ptr> errors(use_threads);
    auto run_items = [&](std::size_t t) {
      if (t >= use_threads) return;
      for (;;) {
        const std::size_t idx = next_item.fetch_add(1, std::memory_order_relaxed);
        if (idx >= total_items) break;
        try {
          fn(t, idx);
        } catch (...) {
          errors[t] = std::current_exception();
          next_item.store(total_items, std::memory_order_relaxed);
          break;
        }
      }
    };
    {
      std::lock_guard<std::mutex> lock(mutex_);
      task_ = run_items;
      active_workers_ = n_threads_ - 1;
      ++generation_;
    }
    cv_work_.notify_all();
    run_items(0);
    {
      std::unique_lock<std::mutex> lock(mutex_);
      cv_done_.wait(lock, [&] { return active_workers_ == 0; });
      task_ = nullptr;
    }
    for (auto& ep : errors) {
      if (ep) std::rethrow_exception(ep);
    }
  }
};

// Contiguous M x d batch evaluator over unconstrained coordinates.
// Potential U = -log_density and gradient = -score, matching weftmc::Target.
// Recoverable numerical/domain failures set out_valid[m] = 0 and out_u[m] = NAN
// rather than throwing across thread boundaries.
class BatchTarget : public Target {
public:
  virtual std::size_t threads() const = 0;
  virtual void evaluate_batch(std::size_t m, const double* q, bool need_grad,
                              double* out_u, double* out_grad,
                              std::uint8_t* out_valid) const = 0;
};

struct ParentCoupling {
  std::size_t parent_index = 0;
  std::vector<std::size_t> children;
  Vec child_r2;
  double mean_r2 = 0.0;
  double max_r2 = 0.0;
  double log_scale_slope = 0.0;
};

struct SteinPassRecord {
  std::size_t pass = 0;
  std::size_t valid_pairs = 0;
  std::size_t subspace_rank = 0;
  double step_scale = 0.0;
  double holdout_elbo = -std::numeric_limits<double>::infinity();
  double score_residual_rms = std::numeric_limits<double>::infinity();
  bool accepted = false;
};

struct SteinViOptions {
  std::size_t rank = 24;
  std::size_t lbfgs_iterations = 250;
  std::size_t lbfgs_history = 12;
  std::size_t stein_passes = 4;
  std::size_t holdout_pairs = 32;
  std::size_t direction_pairs = 24;
  std::size_t fit_budget = 16000;
  bool preserve_basin = false;
  int transport_mode = 2;  // 0 = none, 1 = affine, 2 = auto
  std::size_t transport_rank = 8;
  std::size_t transport_steps = 4;
  std::size_t transport_iterations = 30;
  std::size_t objective_pairs = 16;
  double tau = 0.5;
  bool enable_hierarchical = true;
};

struct SteinAtlasChart {
  Vec mean;
  std::shared_ptr<const LowRankBasis> basis;
  std::shared_ptr<const TransportMap> map;
  TransportEvidence audit;
  TransportEvidence gaussian_audit;
  std::string kind = "affine";
};

struct SteinViResult {
  Vec mean, z_start, q_start;
  std::shared_ptr<const LowRankBasis> basis;
  std::shared_ptr<const TransportMap> map;
  std::vector<SteinAtlasChart> atlas_charts;
  Vec marginal_scales, conditional_scales;
  Vec gaussian_score_residual_ms, transport_score_residual_ms;
  std::vector<ParentCoupling> parent_couplings;
  std::vector<std::size_t> detected_parents;
  std::vector<SteinPassRecord> passes;
  TransportEvidence gaussian_holdout, transport_holdout, selected_audit;
  TransportComparison holdout_comparison;
  std::size_t lbfgs_iterations = 0;
  std::size_t transport_steps = 0;
  std::size_t transport_iterations = 0;
  std::size_t fit_evaluations = 0;
  std::size_t selected_path = 0;
  bool transport_accepted = false;
  bool diagonal_fallback = false;
  bool fitting_budget_exhausted = false;
  std::string selected_kind = "affine";
  std::string termination_reason = "converged";
  std::string fallback_reason;
};

namespace stein_detail {

class BudgetBatchTarget final : public BatchTarget {
  const BatchTarget& target_;
  std::size_t limit_;
public:
  mutable std::size_t used = 0;

  BudgetBatchTarget(const BatchTarget& target, std::size_t limit)
      : target_(target), limit_(limit) {}

  std::size_t dimension() const override { return target_.dimension(); }
  std::size_t threads() const override { return target_.threads(); }
  const BatchTarget& underlying() const { return target_; }
  bool available(std::size_t need = 1) const { return used + need <= limit_; }

  void evaluate(const Vec& q, double& U, Vec& grad) const override {
    if (used >= limit_) throw variational_detail::BudgetExhausted();
    ++used;
    target_.evaluate(q, U, grad);
  }

  void evaluate_batch(std::size_t m, const double* q, bool need_grad,
                      double* out_u, double* out_grad,
                      std::uint8_t* out_valid) const override {
    if (m == 0) return;
    if (used + m > limit_) throw variational_detail::BudgetExhausted();
    used += m;
    target_.evaluate_batch(m, q, need_grad, out_u, out_grad, out_valid);
  }
};

// Two-pass Modified Gram-Schmidt orthonormalization using exact weftmc::dot order.
inline std::vector<Vec> orthonormalize_columns(const std::vector<Vec>& raw_cols,
                                               std::size_t d,
                                               double rel_tol = 1e-10) {
  std::vector<Vec> out;
  out.reserve(raw_cols.size());
  for (const auto& src : raw_cols) {
    if (src.size() != d) continue;
    Vec v = src;
    const double before = std::sqrt(dot(v, v));
    if (!(before > 0.0) || !std::isfinite(before)) continue;
    for (int pass = 0; pass < 2; ++pass) {
      for (const auto& u : out) {
        const double proj = dot(u, v);
        for (std::size_t j = 0; j < d; ++j) v[j] -= proj * u[j];
      }
    }
    const double nrm = std::sqrt(dot(v, v));
    if (!(nrm > rel_tol * before) || !std::isfinite(nrm)) continue;
    for (double& x : v) x /= nrm;
    // Final strict check against LowRankBasis tolerance.
    bool ortho_ok = true;
    for (const auto& u : out) {
      if (std::abs(dot(u, v)) >= 1e-9) { ortho_ok = false; break; }
    }
    if (ortho_ok) out.push_back(std::move(v));
  }
  return out;
}

// Solve n x n linear system A * X = B (row-major A [n x n], B [n x nrhs]) with partial pivoting
// and small diagonal ridge fallback when near-singular.
inline bool solve_linear_system(Vec A, Vec B, std::size_t n, std::size_t nrhs, Vec& X) {
  if (n == 0) { X.clear(); return true; }
  auto attempt_lu = [&](Vec a, Vec b) -> bool {
    double max_diag = 0.0;
    for (std::size_t i = 0; i < n; ++i) max_diag = std::max(max_diag, std::abs(a[i * n + i]));
    const double piv_tol = 1e-12 * std::max(max_diag, 1e-30);
    for (std::size_t k = 0; k < n; ++k) {
      std::size_t piv = k;
      double best = std::abs(a[k * n + k]);
      for (std::size_t i = k + 1; i < n; ++i) {
        const double cand = std::abs(a[i * n + k]);
        if (cand > best) { best = cand; piv = i; }
      }
      if (!(best > piv_tol) || !std::isfinite(best)) return false;
      if (piv != k) {
        for (std::size_t j = k; j < n; ++j) std::swap(a[k * n + j], a[piv * n + j]);
        for (std::size_t j = 0; j < nrhs; ++j) std::swap(b[k * nrhs + j], b[piv * nrhs + j]);
      }
      const double diag = a[k * n + k];
      for (std::size_t i = k + 1; i < n; ++i) {
        const double factor = a[i * n + k] / diag;
        a[i * n + k] = 0.0;
        for (std::size_t j = k + 1; j < n; ++j) a[i * n + j] -= factor * a[k * n + j];
        for (std::size_t j = 0; j < nrhs; ++j) b[i * nrhs + j] -= factor * b[k * nrhs + j];
      }
    }
    X.assign(n * nrhs, 0.0);
    for (std::size_t i = n; i-- > 0;) {
      const double diag = a[i * n + i];
      for (std::size_t j = 0; j < nrhs; ++j) {
        double s = b[i * nrhs + j];
        for (std::size_t k = i + 1; k < n; ++k) s -= a[i * n + k] * X[k * nrhs + j];
        X[i * nrhs + j] = s / diag;
        if (!std::isfinite(X[i * nrhs + j])) return false;
      }
    }
    return true;
  };

  if (attempt_lu(A, B)) return true;
  double tr = 0.0;
  for (std::size_t i = 0; i < n; ++i) tr += std::abs(A[i * n + i]);
  const double base_ridge = std::max(1e-8, 1e-6 * (tr / static_cast<double>(n)));
  for (int r_try = 0; r_try < 4; ++r_try) {
    Vec A_reg = A;
    const double ridge = base_ridge * std::pow(10.0, r_try);
    for (std::size_t i = 0; i < n; ++i) A_reg[i * n + i] += ridge;
    if (attempt_lu(std::move(A_reg), B)) return true;
  }
  return false;
}

inline double median_of(Vec v) {
  if (v.empty()) return 0.0;
  const std::size_t mid = v.size() / 2;
  std::nth_element(v.begin(), v.begin() + mid, v.end());
  double hi = v[mid];
  if (v.size() % 2 == 1) return hi;
  std::nth_element(v.begin(), v.begin() + (mid - 1), v.begin() + mid);
  return 0.5 * (v[mid - 1] + hi);
}

// Deterministic 64-bit SplitMix64 stream mixer for thread-count-invariant per-chain VI refinement.
inline std::uint64_t splitmix64_seed(std::uint64_t base_seed, std::size_t stream_id) {
  std::uint64_t z = base_seed + (static_cast<std::uint64_t>(stream_id) + 1ULL) * 0x9e3779b97f4a7c15ULL;
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
  return z ^ (z >> 31);
}

// Compose B_new * B_new^T ≈ B_old * C * C^T * B_old^T in O(d * (r_old + r_c)^2),
// where C = diag(d_c) [I + Q_c diag(psi_c - 1) Q_c^T], keeping at most max_rank modes
// while preserving exact marginal diagonal variances when truncating.
inline std::shared_ptr<const LowRankBasis> compose_low_rank_bases(
    const LowRankBasis& B_old,
    const Vec& d_c,
    const std::vector<Vec>& Q_c,
    const Vec& psi_c,
    std::size_t max_rank) {
  const std::size_t d = B_old.diagonal.size();
  const std::size_t r_c = Q_c.size();
  Vec D_base(d);
  for (std::size_t j = 0; j < d; ++j) {
    D_base[j] = std::clamp(B_old.diagonal[j] * d_c[j], 1e-12, 1e12);
  }
  LowRankBasis C_basis(d_c, Q_c, psi_c);

  std::vector<Vec> raw_span;
  raw_span.reserve(2 * B_old.directions.size() + r_c);
  for (const auto& q_old : B_old.directions) {
    Vec v_inv(d), v_fwd(d);
    for (std::size_t j = 0; j < d; ++j) {
      v_inv[j] = q_old[j] / d_c[j];
      v_fwd[j] = q_old[j] * d_c[j];
    }
    raw_span.push_back(std::move(v_inv));
    raw_span.push_back(std::move(v_fwd));
  }
  for (const auto& qc : Q_c) raw_span.push_back(qc);

  std::vector<Vec> W_span = orthonormalize_columns(raw_span, d, 1e-10);
  if (W_span.empty()) {
    return std::make_shared<LowRankBasis>(std::move(D_base), std::vector<Vec>{}, Vec{});
  }

  const std::size_t m_sub = W_span.size();
  Vec M_sub(m_sub * m_sub, 0.0);
  Vec tmp1(d), tmp2(d), tmp3(d);
  for (std::size_t k = 0; k < m_sub; ++k) {
    for (std::size_t j = 0; j < d; ++j) tmp1[j] = W_span[k][j] / D_base[j];
    B_old.apply_to(tmp1.data(), tmp2.data(), true, false);
    C_basis.apply_to(tmp2.data(), tmp3.data(), true, false);
    C_basis.apply_to(tmp3.data(), tmp2.data(), false, false);
    B_old.apply_to(tmp2.data(), tmp1.data(), false, false);
    for (std::size_t j = 0; j < d; ++j) tmp1[j] /= D_base[j];
    for (std::size_t i = 0; i <= k; ++i) {
      const double val = pilot_detail::inner(W_span[i], tmp1);
      M_sub[i * m_sub + k] = M_sub[k * m_sub + i] = val;
    }
  }

  Vec nu, E_sub;
  pilot_detail::symmetric_eigen(std::move(M_sub), m_sub, nu, E_sub);
  for (double& ev : nu) ev = std::clamp(std::isfinite(ev) ? ev : 1.0, 1e-12, 1e12);

  std::vector<std::size_t> order(m_sub);
  std::iota(order.begin(), order.end(), 0);
  std::sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
    return std::abs(std::log(nu[a])) > std::abs(std::log(nu[b]));
  });

  const std::size_t cap_rank = std::min<std::size_t>({max_rank, 128, d});
  std::vector<Vec> full_dirs(m_sub, Vec(d, 0.0));
  for (std::size_t idx = 0; idx < m_sub; ++idx) {
    for (std::size_t i = 0; i < m_sub; ++i) {
      const double w = E_sub[i * m_sub + idx];
      for (std::size_t j = 0; j < d; ++j) full_dirs[idx][j] += W_span[i][j] * w;
    }
  }

  std::vector<Vec> kept_raw;
  Vec kept_mults;
  Vec dropped_var(d, 1.0);
  for (std::size_t pos = 0; pos < m_sub; ++pos) {
    const std::size_t idx = order[pos];
    const double mult = std::sqrt(nu[idx]);
    if (kept_raw.size() < cap_rank && std::abs(std::log(mult)) > 1e-6) {
      kept_raw.push_back(std::move(full_dirs[idx]));
      kept_mults.push_back(mult);
    } else {
      const double delta_v = nu[idx] - 1.0;
      for (std::size_t j = 0; j < d; ++j) {
        dropped_var[j] += delta_v * full_dirs[idx][j] * full_dirs[idx][j];
      }
    }
  }

  for (std::size_t j = 0; j < d; ++j) {
    D_base[j] = std::clamp(D_base[j] * std::sqrt(std::max(dropped_var[j], 1e-12)), 1e-12, 1e12);
  }

  // Re-orthonormalize kept directions to guarantee strict LowRankBasis invariants.
  std::vector<Vec> clean_dirs;
  Vec clean_mults;
  clean_dirs.reserve(kept_raw.size());
  clean_mults.reserve(kept_raw.size());
  for (std::size_t k = 0; k < kept_raw.size(); ++k) {
    Vec v = std::move(kept_raw[k]);
    const double before = std::sqrt(dot(v, v));
    if (!(before > 0.5)) continue;
    for (int pass = 0; pass < 2; ++pass) {
      for (const auto& u : clean_dirs) {
        const double proj = dot(u, v);
        for (std::size_t j = 0; j < d; ++j) v[j] -= proj * u[j];
      }
    }
    const double nrm = std::sqrt(dot(v, v));
    if (!(nrm > 0.5 * before) || !std::isfinite(nrm)) continue;
    for (double& x : v) x /= nrm;
    clean_dirs.push_back(std::move(v));
    clean_mults.push_back(kept_mults[k]);
  }

  return std::make_shared<LowRankBasis>(std::move(D_base), std::move(clean_dirs), std::move(clean_mults));
}

// Parallel antithetic transport / Gaussian evidence evaluation across BatchTarget.
inline TransportEvidence batch_transport_evidence(
    const BatchTarget& target, const TransportMap& map,
    std::size_t pairs, std::uint64_t seed,
    std::vector<double>* pair_values = nullptr,
    Vec* out_coord_score_res_ms = nullptr,
    bool need_grad = true) {
  const std::size_t d = map.dimension();
  require(target.dimension() == d && pairs > 0, "invalid batch transport evidence request");
  if (pair_values) { pair_values->clear(); pair_values->reserve(pairs); }
  if (out_coord_score_res_ms) {
    out_coord_score_res_ms->assign(d, 0.0);
    need_grad = true;
  }

  const std::size_t m_total = 2 * pairs;
  std::vector<Vec> z_rows(m_total, Vec(d));
  std::vector<double> q_flat(m_total * d, 0.0);
  std::vector<double> logdets(m_total, NAN);
  std::vector<std::uint8_t> map_valid(m_total, 0);

  RNG random(seed);
  for (std::size_t k = 0; k < pairs; ++k) {
    Vec base(d);
    for (double& v : base) v = random.normal();
    const double signs[2] = {-1.0, 1.0};
    for (std::size_t s = 0; s < 2; ++s) {
      const std::size_t row = 2 * k + s;
      for (std::size_t j = 0; j < d; ++j) z_rows[row][j] = signs[s] * base[j];
      try {
        Vec qi = map.forward(z_rows[row]);
        logdets[row] = map.log_abs_det_jacobian(z_rows[row]);
        std::memcpy(q_flat.data() + row * d, qi.data(), d * sizeof(double));
        map_valid[row] = 1;
      } catch (const NumericalError&) {
        map_valid[row] = 0;
      }
    }
  }

  std::vector<double> u_out(m_total, NAN);
  std::vector<double> g_out(need_grad ? m_total * d : 0, NAN);
  std::vector<std::uint8_t> eval_valid(m_total, 0);
  target.evaluate_batch(m_total, q_flat.data(), need_grad, u_out.data(),
                        need_grad ? g_out.data() : nullptr, eval_valid.data());

  TransportEvidence out;
  double average = 0.0, m2 = 0.0, raw_mean = 0.0, raw_m2 = 0.0, residual_sum = 0.0;
  std::size_t raw_count = 0, residual_count = 0;
  Vec grad_row(need_grad ? d : 0);

  for (std::size_t k = 0; k < pairs; ++k) {
    double pair_value = 0.0;
    bool pair_valid = true;
    for (std::size_t s = 0; s < 2; ++s) {
      const std::size_t row = 2 * k + s;
      if (!map_valid[row] || !eval_valid[row] || !std::isfinite(u_out[row])) {
        ++out.invalid;
        pair_valid = false;
        continue;
      }
      try {
        const double log_jac = logdets[row];
        const double ratio = 0.5 * dot(z_rows[row], z_rows[row]) + log_jac - u_out[row];
        finite(ratio, "batch transport evidence ratio");
        pair_value += 0.5 * ratio;
        const double delta = ratio - raw_mean;
        raw_mean += delta / static_cast<double>(++raw_count);
        raw_m2 += delta * (ratio - raw_mean);
        out.log_jacobian_min = std::min(out.log_jacobian_min, log_jac);
        out.log_jacobian_max = std::max(out.log_jacobian_max, log_jac);

        if (need_grad) {
          std::memcpy(grad_row.data(), g_out.data() + row * d, d * sizeof(double));
          Vec residual = map.pullback(z_rows[row], grad_row);
          const Vec det_grad = map.log_abs_det_gradient(z_rows[row]);
          double squared = 0.0;
          for (std::size_t j = 0; j < d; ++j) {
            residual[j] -= det_grad[j] + z_rows[row][j];
            const double rsq = residual[j] * residual[j];
            squared += rsq;
            if (out_coord_score_res_ms) (*out_coord_score_res_ms)[j] += rsq;
            out.score_residual_max = std::max(out.score_residual_max, std::abs(residual[j]));
          }
          residual_sum += squared;
          ++residual_count;
        }
      } catch (const NumericalError&) {
        ++out.invalid;
        pair_valid = false;
      }
    }
    if (pair_values) {
      pair_values->push_back(pair_valid ? pair_value : std::numeric_limits<double>::quiet_NaN());
    }
    const double delta = pair_value - average;
    average += delta / static_cast<double>(k + 1);
    m2 += delta * (pair_value - average);
  }

  out.pairs = pairs;
  if (!out.invalid) {
    out.mean = average;
    if (pairs > 1) out.mcse = std::sqrt(std::max(0.0, m2) / static_cast<double>(pairs * (pairs - 1)));
    if (raw_count > 1) out.log_ratio_sd = std::sqrt(std::max(0.0, raw_m2) / static_cast<double>(raw_count - 1));
    if (residual_count > 0) {
      out.score_residual_rms = std::sqrt(residual_sum / static_cast<double>(residual_count * d));
      if (out_coord_score_res_ms) {
        const double inv_n = 1.0 / static_cast<double>(residual_count);
        for (double& v : *out_coord_score_res_ms) v *= inv_n;
      }
    }
  }
  return out;
}

inline TransportEvidence batch_gaussian_evidence(
    const BatchTarget& target, const Vec& mean, const std::shared_ptr<const LowRankBasis>& basis,
    std::size_t pairs, std::uint64_t seed, Vec* out_coord_score_res_ms = nullptr,
    bool need_grad = true) {
  LowRankTransport affine(mean, basis, std::vector<Vec>{}, transport_detail::identity_parameters(0));
  return batch_transport_evidence(target, affine, pairs, seed, nullptr, out_coord_score_res_ms, need_grad);
}

// Parallel boundary backoff when an initial or fitted Gaussian crosses hard domain walls.
inline TransportEvidence ensure_valid_batch_gaussian(
    const BatchTarget& target, const Vec& mean, std::shared_ptr<const LowRankBasis>& basis,
    std::size_t pairs, std::uint64_t seed, Vec* out_coord_score_res_ms = nullptr,
    bool need_grad = true) {
  auto ev = batch_gaussian_evidence(target, mean, basis, pairs, seed, out_coord_score_res_ms, need_grad);
  if (!ev.invalid) return ev;

  const std::size_t d = mean.size();
  double u_c = 0.0;
  Vec g_c;
  target.evaluate(mean, u_c, g_c);
  finite(u_c, "stein_vi center potential");
  finite(g_c, "stein_vi center gradient");

  if (d <= 256) {
    Vec msd = basis->marginal_scales();
    bool coord_shrunk = false;
    std::vector<std::size_t> active(d);
    std::iota(active.begin(), active.end(), 0);
    for (int step = 0; step < 10 && !active.empty(); ++step) {
      const std::size_t na = active.size();
      std::vector<double> probes(2 * na * d);
      for (std::size_t idx = 0; idx < na; ++idx) {
        const std::size_t j = active[idx];
        std::memcpy(probes.data() + (2 * idx) * d, mean.data(), d * sizeof(double));
        std::memcpy(probes.data() + (2 * idx + 1) * d, mean.data(), d * sizeof(double));
        probes[(2 * idx) * d + j] -= 4.25 * msd[j];
        probes[(2 * idx + 1) * d + j] += 4.25 * msd[j];
      }
      std::vector<double> u_p(2 * na, NAN);
      std::vector<std::uint8_t> ok_p(2 * na, 0);
      target.evaluate_batch(2 * na, probes.data(), false, u_p.data(), nullptr, ok_p.data());
      std::vector<std::size_t> still_bad;
      for (std::size_t idx = 0; idx < na; ++idx) {
        if (!ok_p[2 * idx] || !ok_p[2 * idx + 1]) {
          msd[active[idx]] *= 0.5;
          coord_shrunk = true;
          still_bad.push_back(active[idx]);
        }
      }
      active = std::move(still_bad);
    }
    if (coord_shrunk) {
      basis = std::make_shared<LowRankBasis>(std::move(msd), std::vector<Vec>{}, Vec{});
      ev = batch_gaussian_evidence(target, mean, basis, pairs, seed, out_coord_score_res_ms, need_grad);
    }
  }

  for (int step = 0; step < 8 && ev.invalid; ++step) {
    Vec shrunk_D = basis->diagonal;
    for (double& x : shrunk_D) x *= 0.5;
    basis = std::make_shared<LowRankBasis>(std::move(shrunk_D), basis->directions, basis->multipliers);
    ev = batch_gaussian_evidence(target, mean, basis, pairs, seed, out_coord_score_res_ms, need_grad);
  }
  return ev;
}

struct ParallelDirectionAnalysis {
  std::vector<std::size_t> parents;
  std::vector<std::size_t> fibers;
  std::vector<ParentCoupling> couplings;
  std::vector<Vec> residual_directions;
  Vec coord_skew_init;
  std::vector<Vec> whitened_u_rows;
  std::vector<Vec> whitened_gamma_rows;
  double score_residual_rms = std::numeric_limits<double>::quiet_NaN();
};

// Parallel batch version of odd log-curvature parent detection + score-residual subspace extraction,
// also recording detailed ParentCoupling R^2 and log-scale slope metrics for the Reparameterization Advisor.
inline ParallelDirectionAnalysis analyze_residuals_parallel(
    const BatchTarget& target, const Vec& mean, const LowRankBasis& basis,
    std::size_t requested_rank, std::size_t pairs, std::uint64_t seed,
    bool detect_parents) {
  ParallelDirectionAnalysis result;
  const std::size_t d = mean.size();
  result.coord_skew_init.assign(d, 0.0);
  if (pairs == 0 || (requested_rank == 0 && !detect_parents)) return result;

  RNG random(seed);
  std::vector<Vec> raw_bases(pairs, Vec(d));
  std::vector<double> q_batch(2 * pairs * d, 0.0);
  for (std::size_t p = 0; p < pairs; ++p) {
    for (double& v : raw_bases[p]) v = random.normal();
    const Vec off = basis.apply(raw_bases[p]);
    for (std::size_t j = 0; j < d; ++j) {
      q_batch[(2 * p) * d + j] = mean[j] + off[j];
      q_batch[(2 * p + 1) * d + j] = mean[j] - off[j];
    }
  }

  std::vector<double> u_batch(2 * pairs, NAN);
  std::vector<double> g_batch(2 * pairs * d, NAN);
  std::vector<std::uint8_t> valid_batch(2 * pairs, 0);
  target.evaluate_batch(2 * pairs, q_batch.data(), true,
                        u_batch.data(), g_batch.data(), valid_batch.data());

  std::vector<Vec> bases;
  std::vector<Vec> odd_curv;
  std::vector<Vec> residuals;
  bases.reserve(pairs);
  odd_curv.reserve(pairs);
  residuals.reserve(2 * pairs);
  result.whitened_u_rows.reserve(2 * pairs);
  result.whitened_gamma_rows.reserve(2 * pairs);

  Vec skew_num(d, 0.0), skew_den(d, 4.0);
  Vec g_pos(d), g_neg(d);
  for (std::size_t p = 0; p < pairs; ++p) {
    if (!valid_batch[2 * p] || !valid_batch[2 * p + 1]) continue;
    std::memcpy(g_pos.data(), g_batch.data() + (2 * p) * d, d * sizeof(double));
    std::memcpy(g_neg.data(), g_batch.data() + (2 * p + 1) * d, d * sizeof(double));
    try {
      Vec gz_pos = basis.apply(g_pos, true);
      Vec gz_neg = basis.apply(g_neg, true);
      result.whitened_u_rows.push_back(raw_bases[p]);
      result.whitened_gamma_rows.push_back(gz_pos);
      Vec neg_base(d);
      for (std::size_t j = 0; j < d; ++j) neg_base[j] = -raw_bases[p][j];
      result.whitened_u_rows.push_back(std::move(neg_base));
      result.whitened_gamma_rows.push_back(gz_neg);

      Vec oc(d);
      for (std::size_t j = 0; j < d; ++j) {
        const double z_pos = raw_bases[p][j];
        const double z_neg = -raw_bases[p][j];
        const double z2_m1 = z_pos * z_pos - 1.0;
        const double even_score = -0.5 * (gz_pos[j] + gz_neg[j]);
        skew_num[j] += z2_m1 * even_score;
        skew_den[j] += z2_m1 * z2_m1;
        const double l_pos = std::log(std::hypot(z_pos * gz_pos[j], 0.05));
        const double l_neg = std::log(std::hypot(z_neg * gz_neg[j], 0.05));
        oc[j] = 0.5 * (l_pos - l_neg);
        gz_pos[j] -= z_pos;
        gz_neg[j] -= z_neg;
      }
      bases.push_back(raw_bases[p]);
      odd_curv.push_back(std::move(oc));
      residuals.push_back(std::move(gz_pos));
      residuals.push_back(std::move(gz_neg));
    } catch (const NumericalError&) {
      continue;
    }
  }
  for (std::size_t j = 0; j < d; ++j) {
    const double raw_sk = skew_num[j] / std::max(skew_den[j], 1.0);
    result.coord_skew_init[j] = std::isfinite(raw_sk) ? std::clamp(0.5 * raw_sk, -0.60, 0.60) : 0.0;
  }

  if (residuals.empty()) return result;
  {
    double res_sq_sum = 0.0;
    for (const auto& r : residuals) res_sq_sum += dot(r, r);
    result.score_residual_rms =
        std::sqrt(res_sq_sum / static_cast<double>(residuals.size() * d));
  }
  const std::size_t valid_pairs = bases.size();

  if (detect_parents && d >= 2 && valid_pairs >= 8) {
    const std::size_t max_parents = std::min<std::size_t>({std::max<std::size_t>(requested_rank, 4), 8, d - 1});
    std::vector<bool> chosen(d, false);
    std::vector<Vec> work_bases = bases;
    std::vector<Vec> work_curv = odd_curv;
    Vec initial_c_norm(d, 0.0);
    for (std::size_t p = 0; p < valid_pairs; ++p) {
      for (std::size_t j = 0; j < d; ++j) initial_c_norm[j] += odd_curv[p][j] * odd_curv[p][j];
    }
    for (std::size_t j = 0; j < d; ++j) initial_c_norm[j] = std::sqrt(initial_c_norm[j]);

    for (std::size_t step = 0; step < max_parents; ++step) {
      Vec z_norm(d, 0.0), c_norm(d, 0.0);
      for (std::size_t p = 0; p < valid_pairs; ++p) {
        for (std::size_t j = 0; j < d; ++j) {
          z_norm[j] += work_bases[p][j] * work_bases[p][j];
          c_norm[j] += work_curv[p][j] * work_curv[p][j];
        }
      }
      for (std::size_t j = 0; j < d; ++j) {
        z_norm[j] = std::sqrt(std::max(z_norm[j], 1e-30));
        c_norm[j] = std::sqrt(c_norm[j]);
      }

      std::vector<std::size_t> active_fibers;
      for (std::size_t j = 0; j < d; ++j) {
        if (!chosen[j] && c_norm[j] > 0.02 * std::sqrt(static_cast<double>(valid_pairs)) &&
            c_norm[j] > 0.50 * initial_c_norm[j]) {
          active_fibers.push_back(j);
        }
      }
      if (active_fibers.size() < 2) break;

      Vec c_gram(valid_pairs * valid_pairs, 0.0), c_evals, c_evecs;
      for (std::size_t p1 = 0; p1 < valid_pairs; ++p1) {
        for (std::size_t p2 = 0; p2 <= p1; ++p2) {
          double g_sum = 0.0;
          for (auto j : active_fibers) {
            g_sum += (work_curv[p1][j] / c_norm[j]) * (work_curv[p2][j] / c_norm[j]);
          }
          c_gram[p1 * valid_pairs + p2] = c_gram[p2 * valid_pairs + p1] = g_sum;
        }
      }
      pilot_detail::symmetric_eigen(std::move(c_gram), valid_pairs, c_evals, c_evecs);
      std::vector<std::size_t> eig_order(valid_pairs);
      std::iota(eig_order.begin(), eig_order.end(), 0);
      std::sort(eig_order.begin(), eig_order.end(), [&](std::size_t a, std::size_t b) {
        return c_evals[a] > c_evals[b];
      });
      const double top_eval = c_evals[eig_order[0]];
      if (!(top_eval > 1.35)) break;

      std::vector<Vec> sig_modes;
      for (std::size_t m = 0; m < std::min<std::size_t>(6, valid_pairs); ++m) {
        const std::size_t col = eig_order[m];
        const double thresh = (m == 0) ? 1.35 : std::max(1.50, 0.10 * top_eval);
        if (!(c_evals[col] > thresh)) break;
        Vec u(valid_pairs, 0.0);
        double nrm = 0.0;
        for (std::size_t p = 0; p < valid_pairs; ++p) {
          u[p] = c_evecs[p * valid_pairs + col];
          nrm += u[p] * u[p];
        }
        nrm = std::sqrt(std::max(nrm, 1e-30));
        for (double& v : u) v /= nrm;
        sig_modes.push_back(std::move(u));
      }
      const double base_r2 = (sig_modes.size() == 1) ? 0.55 : 0.65;
      const double dim_adj = 0.04 * std::log(static_cast<double>(std::max<std::size_t>(d, 64)) / 64.0);
      const double min_subspace_r2 = std::min(0.88, base_r2 + dim_adj);
      const std::size_t min_cluster = (d <= 16) ? 2 : 3;
      const double noise_floor_r2 = 1.5 / static_cast<double>(valid_pairs);

      std::size_t best_s = d;
      double best_explained = 0.0;
      for (std::size_t s = 0; s < d; ++s) {
        if (chosen[s] || !(z_norm[s] > 0.25 * std::sqrt(static_cast<double>(valid_pairs)))) continue;
        double sub_r2 = 0.0;
        for (const auto& mode_u : sig_modes) {
          double m_dot = 0.0;
          for (std::size_t p = 0; p < valid_pairs; ++p) {
            m_dot += (work_bases[p][s] / z_norm[s]) * mode_u[p];
          }
          sub_r2 += m_dot * m_dot;
        }
        if (sub_r2 <= 0.18) continue;

        std::size_t mod_children = 0;
        std::size_t strong_children = 0;
        double explained = 0.0;
        std::vector<double> child_r2s;
        for (auto j : active_fibers) {
          if (j == s) continue;
          double dot_val = 0.0;
          for (std::size_t p = 0; p < valid_pairs; ++p) {
            dot_val += (work_bases[p][s] / z_norm[s]) * (work_curv[p][j] / c_norm[j]);
          }
          const double r2 = dot_val * dot_val;
          explained += std::max(0.0, r2 - noise_floor_r2);
          if (r2 > 0.22) ++mod_children;
          if (r2 > 0.24) ++strong_children;
          if (r2 > 0.18) child_r2s.push_back(r2);
        }

        bool qualifies = (sub_r2 > min_subspace_r2 && mod_children >= 2);
        if (!qualifies && strong_children >= min_cluster && child_r2s.size() >= min_cluster) {
          std::sort(child_r2s.begin(), child_r2s.end(), std::greater<double>());
          const std::size_t top_k = std::min<std::size_t>(child_r2s.size(), std::max<std::size_t>(min_cluster, strong_children));
          double sum_top = 0.0;
          for (std::size_t ti = 0; ti < top_k; ++ti) sum_top += child_r2s[ti];
          const double top_mean_r2 = sum_top / static_cast<double>(top_k);
          if (top_mean_r2 >= 0.32) qualifies = true;
        }
        if (qualifies && explained > best_explained) {
          best_s = s;
          best_explained = explained;
        }
      }
      if (best_s == d) break;

      ParentCoupling pc;
      pc.parent_index = best_s;
      double sum_r2 = 0.0, sum_slope = 0.0;
      const double z_var_s = z_norm[best_s] * z_norm[best_s];
      for (auto j : active_fibers) {
        if (j == best_s) continue;
        double dot_val = 0.0, cov_zc = 0.0;
        for (std::size_t p = 0; p < valid_pairs; ++p) {
          dot_val += (work_bases[p][best_s] / z_norm[best_s]) * (work_curv[p][j] / c_norm[j]);
          cov_zc += work_bases[p][best_s] * work_curv[p][j];
        }
        const double r2 = dot_val * dot_val;
        if (r2 > 0.12) {
          pc.children.push_back(j);
          pc.child_r2.push_back(r2);
          sum_r2 += r2;
          pc.max_r2 = std::max(pc.max_r2, r2);
          // Positive odd_curv means higher precision (smaller scale); flip sign so positive
          // log_scale_slope means child scale expands as parent increases (e.g. exp(0.5 * y)).
          sum_slope += -(cov_zc / std::max(z_var_s, 1e-30));
        }
      }
      if (!pc.children.empty()) {
        pc.mean_r2 = sum_r2 / static_cast<double>(pc.children.size());
        pc.log_scale_slope = sum_slope / static_cast<double>(pc.children.size());
      }

      result.parents.push_back(best_s);
      result.couplings.push_back(std::move(pc));
      chosen[best_s] = true;

      Vec unit_p(valid_pairs);
      for (std::size_t p = 0; p < valid_pairs; ++p) unit_p[p] = work_bases[p][best_s] / z_norm[best_s];
      for (std::size_t j = 0; j < d; ++j) {
        double proj_b = 0.0, proj_c = 0.0;
        for (std::size_t p = 0; p < valid_pairs; ++p) {
          proj_b += unit_p[p] * work_bases[p][j];
          proj_c += unit_p[p] * work_curv[p][j];
        }
        for (std::size_t p = 0; p < valid_pairs; ++p) {
          work_bases[p][j] -= proj_b * unit_p[p];
          work_curv[p][j] -= proj_c * unit_p[p];
        }
      }
    }

    if (!result.parents.empty()) {
      Vec final_c_norm(d, 0.0);
      for (std::size_t p = 0; p < valid_pairs; ++p) {
        for (std::size_t j = 0; j < d; ++j) final_c_norm[j] += work_curv[p][j] * work_curv[p][j];
      }
      for (std::size_t j = 0; j < d; ++j) {
        if (chosen[j]) continue;
        const double fc = std::sqrt(final_c_norm[j]);
        if (initial_c_norm[j] > 0.02 * std::sqrt(static_cast<double>(valid_pairs)) &&
            fc < 0.96 * initial_c_norm[j]) {
          result.fibers.push_back(j);
        }
      }
      if (result.fibers.size() < 2) {
        result.parents.clear();
        result.fibers.clear();
        result.couplings.clear();
      } else if (requested_rank > 0 && result.parents.size() > requested_rank) {
        result.parents.resize(requested_rank);
        result.couplings.resize(requested_rank);
      }
    }
  }

  if (requested_rank > 0) {
    const std::size_t n = residuals.size();
    Vec gram(n * n, 0.0), values, vectors;
    for (std::size_t i = 0; i < n; ++i) {
      for (std::size_t j = 0; j <= i; ++j) {
        gram[i * n + j] = gram[j * n + i] =
            pilot_detail::inner(residuals[i], residuals[j]) / static_cast<double>(n);
      }
    }
    pilot_detail::symmetric_eigen(std::move(gram), n, values, vectors);
    std::vector<std::size_t> order(n);
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
      return values[a] > values[b];
    });
    const double maximum = values[order.front()];
    if (maximum > 1e-16 * static_cast<double>(std::max<std::size_t>(1, d)) && std::isfinite(maximum)) {
      std::vector<Vec> cand_dirs;
      for (std::size_t index : order) {
        if (cand_dirs.size() >= requested_rank || !(values[index] > 1e-12 * maximum) ||
            !std::isfinite(values[index])) {
          break;
        }
        Vec dir(d, 0.0);
        for (std::size_t i = 0; i < n; ++i) {
          const double w = vectors[i * n + index];
          for (std::size_t j = 0; j < d; ++j) dir[j] += residuals[i][j] * w;
        }
        cand_dirs.push_back(std::move(dir));
      }
      result.residual_directions = orthonormalize_columns(cand_dirs, d, 1e-10);
      if (result.residual_directions.size() > requested_rank) {
        result.residual_directions.resize(requested_rank);
      }
    }
  }
  return result;
}

// Parallel batch version of SharedCouplingTransportObjective.
class BatchSharedCouplingObjective final : public Target {
  const BatchTarget& target_;
  const Vec& mean_;
  const LowRankBasis& basis_;
  const std::vector<Vec>& directions_;
  Vec previous_;
  std::size_t pairs_;
  std::uint64_t seed_;
  double inverse_tau_;
public:
  BatchSharedCouplingObjective(const BatchTarget& target, const Vec& mean,
                               const LowRankBasis& basis, const std::vector<Vec>& directions,
                               Vec previous, std::size_t pairs, std::uint64_t seed, double tau)
      : target_(target), mean_(mean), basis_(basis), directions_(directions),
        previous_(std::move(previous)), pairs_(pairs), seed_(seed),
        inverse_tau_(std::isinf(tau) ? 0.0 : 1.0 / tau) {}

  std::size_t dimension() const override { return previous_.size(); }

  void evaluate(const Vec& values, double& objective, Vec& gradient) const override {
    const std::size_t d = mean_.size();
    const std::size_t rank = directions_.size();
    const std::size_t lower = transport_detail::lower_size(rank);
    require(values.size() == dimension(), "batch transport objective dimension mismatch");
    finite(values, "batch transport objective parameters");
    const auto parameters = transport_detail::unpack(values, rank);
    const auto previous = transport_detail::unpack(previous_, rank);

    const std::size_t m_total = 2 * pairs_;
    std::vector<Vec> a_rows(m_total), img_rows(m_total), logd_rows(m_total),
                     sderiv_rows(m_total), old_img_rows(m_total);
    std::vector<double> q_batch(m_total * d, 0.0);

    RNG random(seed_);
    for (std::size_t pair = 0; pair < pairs_; ++pair) {
      Vec base(d);
      for (double& v : base) v = random.normal();
      const double signs[2] = {-1.0, 1.0};
      for (std::size_t s = 0; s < 2; ++s) {
        const std::size_t row = 2 * pair + s;
        Vec z = base;
        for (double& v : z) v *= signs[s];
        a_rows[row] = transport_detail::project(directions_, z);
        Vec old_ld, old_sd;
        transport_detail::reduced_forward(a_rows[row], parameters,
                                          img_rows[row], logd_rows[row], sderiv_rows[row]);
        transport_detail::reduced_forward(a_rows[row], previous,
                                          old_img_rows[row], old_ld, old_sd);
        Vec inner = z, corr = img_rows[row];
        for (std::size_t i = 0; i < rank; ++i) corr[i] -= a_rows[row][i];
        transport_detail::add_projection(inner, directions_, corr);
        Vec q = basis_.apply(std::move(inner));
        for (std::size_t j = 0; j < d; ++j) q[j] += mean_[j];
        finite(q, "batch transport objective point");
        std::memcpy(q_batch.data() + row * d, q.data(), d * sizeof(double));
      }
    }

    std::vector<double> u_batch(m_total, NAN);
    std::vector<double> g_batch(m_total * d, NAN);
    std::vector<std::uint8_t> valid_batch(m_total, 0);
    target_.evaluate_batch(m_total, q_batch.data(), true,
                           u_batch.data(), g_batch.data(), valid_batch.data());

    objective = 0.0;
    gradient.assign(values.size(), 0.0);
    const double weight = 1.0 / static_cast<double>(m_total);
    Vec phys_grad(d);

    for (std::size_t row = 0; row < m_total; ++row) {
      if (!valid_batch[row] || !std::isfinite(u_batch[row])) {
        throw NumericalError("nonfinite batch transport objective evaluation");
      }
      std::memcpy(phys_grad.data(), g_batch.data() + row * d, d * sizeof(double));
      const Vec inner_gradient = basis_.apply(phys_grad, true);
      Vec coefficient = transport_detail::project(directions_, inner_gradient);
      double movement = 0.0;
      for (std::size_t i = 0; i < rank; ++i) {
        const double delta = img_rows[row][i] - old_img_rows[row][i];
        movement += delta * delta;
        coefficient[i] += inverse_tau_ * delta;
      }
      objective += weight * (u_batch[row] - transport_detail::sum(logd_rows[row]) +
                             0.5 * inverse_tau_ * movement);
      for (std::size_t i = 0; i < rank; ++i) {
        const double scale = std::exp(logd_rows[row][i]);
        const double scale_term =
            (coefficient[i] * scale * a_rows[row][i] - 1.0) * sderiv_rows[row][i];
        gradient[i] += weight * coefficient[i];
        gradient[rank + i] += weight * scale_term;
        for (std::size_t j = 0; j < i; ++j) {
          const auto index = transport_detail::lower_index(i, j);
          double qv = 0.0, qd = 0.0;
          transport_detail::bounded_quad(a_rows[row][j], qv, qd);
          gradient[2 * rank + index] += weight * coefficient[i] * qv;
          gradient[2 * rank + lower + index] += weight * scale_term * a_rows[row][j];
        }
      }
    }
    finite(objective, "batch transport objective");
    finite(gradient, "batch transport objective gradient");
  }
};

// Parallel batch version of HierarchicalTransportObjective.
class BatchHierarchicalObjective final : public Target {
  const BatchTarget& target_;
  const Vec& mean_;
  const LowRankBasis& basis_;
  const std::vector<std::size_t>& parents_;
  const std::vector<std::size_t>& fibers_;
  Vec previous_;
  std::size_t pairs_;
  std::uint64_t seed_;
  double inverse_tau_;
  double location_ridge_;
  double scale_shrink_;
public:
  BatchHierarchicalObjective(const BatchTarget& target, const Vec& mean,
                             const LowRankBasis& basis,
                             const std::vector<std::size_t>& parents,
                             const std::vector<std::size_t>& fibers,
                             Vec previous, std::size_t pairs, std::uint64_t seed,
                             double tau, double location_ridge = 0.0, double scale_shrink = 1.0)
      : target_(target), mean_(mean), basis_(basis), parents_(parents), fibers_(fibers),
        previous_(std::move(previous)), pairs_(pairs), seed_(seed),
        inverse_tau_(std::isinf(tau) ? 0.0 : 1.0 / tau),
        location_ridge_(location_ridge), scale_shrink_(scale_shrink) {}

  std::size_t dimension() const override { return previous_.size(); }

  void evaluate(const Vec& values, double& objective, Vec& gradient) const override {
    const std::size_t d = mean_.size(), r = parents_.size(), m = fibers_.size();
    const std::size_t low = transport_detail::lower_size(r);
    require(values.size() == dimension(), "batch hierarchical objective dimension mismatch");
    finite(values, "batch hierarchical objective parameters");
    const auto p = transport_detail::unpack_hierarchical_mr(values, m, r);

    objective = 0.0;
    gradient.assign(values.size(), 0.0);
    const std::size_t off_pshift = 0;
    const std::size_t off_pscale = r;
    const std::size_t off_plin = 2 * r;
    const std::size_t off_pshear = 2 * r + low;
    const std::size_t off_pcond = 2 * r + 2 * low;
    const std::size_t off_fshift = 2 * r + 3 * low;
    const std::size_t off_fscale = off_fshift + m;
    const std::size_t off_flin = off_fscale + m;
    const std::size_t off_fcond = off_flin + m * r;

    const double m_inv = 1.0 / static_cast<double>(m);
    const double prox_parent = 0.25 * inverse_tau_;
    const double prox_fiber = prox_parent * m_inv;
    for (std::size_t j = 0; j < values.size(); ++j) {
      const double w_prox = (j < off_fshift) ? prox_parent : prox_fiber;
      const double diff = values[j] - previous_[j];
      objective += 0.5 * w_prox * diff * diff;
      gradient[j] += w_prox * diff;
    }

    // Zero-centered per-fiber scale/slope regularization + high-d empirical-Bayes block pooling
    // (shrinking per-fiber noise around block averages while leaving uncoupled coordinates near zero).
    {
      double reg_sq = 0.0;
      const double w_reg = 0.02 * scale_shrink_ * m_inv;
      for (std::size_t i = 0; i < m; ++i) {
        const double ds = p.fiber_log_scale[i];
        reg_sq += ds * ds;
        gradient[off_fscale + i] += w_reg * ds;
        const std::size_t row = i * r;
        for (std::size_t k = 0; k < r; ++k) {
          const double fc = p.fiber_cond_scale[row + k];
          reg_sq += fc * fc;
          gradient[off_fcond + row + k] += w_reg * fc;
        }
      }
      objective += 0.5 * w_reg * reg_sq;

      if (m >= 24 && scale_shrink_ > 1.0) {
        const double w_pool = 0.02 * scale_shrink_ * m_inv;
        double mean_ds = 0.0;
        Vec mean_fc(r, 0.0);
        for (std::size_t i = 0; i < m; ++i) {
          mean_ds += p.fiber_log_scale[i];
          const std::size_t row = i * r;
          for (std::size_t k = 0; k < r; ++k) mean_fc[k] += p.fiber_cond_scale[row + k];
        }
        mean_ds *= m_inv;
        for (std::size_t k = 0; k < r; ++k) mean_fc[k] *= m_inv;

        double pool_sq = 0.0;
        for (std::size_t i = 0; i < m; ++i) {
          const double dds = p.fiber_log_scale[i] - mean_ds;
          pool_sq += dds * dds;
          gradient[off_fscale + i] += w_pool * dds;
          const std::size_t row = i * r;
          for (std::size_t k = 0; k < r; ++k) {
            const double dfc = p.fiber_cond_scale[row + k] - mean_fc[k];
            pool_sq += dfc * dfc;
            gradient[off_fcond + row + k] += w_pool * dfc;
          }
        }
        objective += 0.5 * w_pool * pool_sq;
      }
    }
    if (location_ridge_ > 0.0) {
      double loc_sq = 0.0;
      for (std::size_t i = 0; i < m; ++i) {
        loc_sq += p.fiber_shift[i] * p.fiber_shift[i];
        gradient[off_fshift + i] += location_ridge_ * p.fiber_shift[i];
        const std::size_t row = i * r;
        for (std::size_t k = 0; k < r; ++k) {
          loc_sq += p.fiber_linear[row + k] * p.fiber_linear[row + k];
          gradient[off_flin + row + k] += location_ridge_ * p.fiber_linear[row + k];
        }
      }
      objective += 0.5 * location_ridge_ * loc_sq;
    }

    RNG random(seed_);
    const std::size_t m_total = 2 * pairs_;
    const double weight = 1.0 / static_cast<double>(m_total);
    const std::size_t num_blocks = (pairs_ + 1) / 2;
    Vec parent0_strata(num_blocks, 0.0);
    double strata_m2 = 0.0;
    for (std::size_t blk = 0; blk < num_blocks; ++blk) {
      const double u_mid = 0.5 + (static_cast<double>(blk) + 0.5) /
                                     (2.0 * static_cast<double>(num_blocks));
      parent0_strata[blk] = transport_detail::normal_upper_quantile(u_mid);
      strata_m2 += parent0_strata[blk] * parent0_strata[blk];
    }
    const double strata_scale =
        strata_m2 > 0.0 ? std::sqrt(static_cast<double>(num_blocks) / strata_m2) : 1.0;
    for (double& qv : parent0_strata) qv *= strata_scale;

    std::vector<Vec> z_rows(m_total, Vec(d, 0.0));
    std::vector<Vec> par_ell(m_total), par_deriv(m_total), fib_ell(m_total), fib_deriv(m_total);
    std::vector<double> q_batch(m_total * d, 0.0);

    Vec saved_parent(r, 0.0), saved_base(d, 0.0);
    for (std::size_t pair = 0; pair < pairs_; ++pair) {
      if (pair % 2 == 0) {
        saved_parent[0] = parent0_strata[pair / 2];
        for (std::size_t k = 1; k < r; ++k) saved_parent[k] = random.normal();
      }
      for (std::size_t j = 0; j < d; ++j) saved_base[j] = random.normal();
      const double p_sign = (pair % 2 == 0) ? 1.0 : -1.0;
      const double f_signs[2] = {-1.0, 1.0};
      for (std::size_t s = 0; s < 2; ++s) {
        const std::size_t row = 2 * pair + s;
        for (std::size_t j = 0; j < d; ++j) z_rows[row][j] = f_signs[s] * saved_base[j];
        for (std::size_t k = 0; k < r; ++k) z_rows[row][parents_[k]] = p_sign * saved_parent[k];
        Vec u;
        transport_detail::hierarchical_inner(z_rows[row], parents_, fibers_, p, u,
                                             par_ell[row], par_deriv[row],
                                             fib_ell[row], fib_deriv[row]);
        Vec q = basis_.apply(u);
        for (std::size_t j = 0; j < d; ++j) q[j] += mean_[j];
        finite(q, "batch hierarchical objective point");
        std::memcpy(q_batch.data() + row * d, q.data(), d * sizeof(double));
      }
    }

    std::vector<double> u_batch(m_total, NAN);
    std::vector<double> g_batch(m_total * d, NAN);
    std::vector<std::uint8_t> valid_batch(m_total, 0);
    target_.evaluate_batch(m_total, q_batch.data(), true,
                           u_batch.data(), g_batch.data(), valid_batch.data());

    Vec phys_grad(d);
    for (std::size_t row = 0; row < m_total; ++row) {
      if (!valid_batch[row] || !std::isfinite(u_batch[row])) {
        throw NumericalError("nonfinite batch hierarchical objective evaluation");
      }
      std::memcpy(phys_grad.data(), g_batch.data() + row * d, d * sizeof(double));
      const Vec gamma = basis_.apply(phys_grad, true);
      const double logdet = transport_detail::sum(par_ell[row]) + transport_detail::sum(fib_ell[row]);
      objective += weight * (u_batch[row] - logdet);

      for (std::size_t k = 0; k < r; ++k) {
        const std::size_t pk = parents_[k];
        const double ak = z_rows[row][pk];
        const double g_pk = gamma[pk];
        const double scale_term =
            (g_pk * std::exp(par_ell[row][k]) * ak - 1.0) * par_deriv[row][k];
        gradient[off_pshift + k] += weight * g_pk;
        gradient[off_pscale + k] += weight * scale_term;
        for (std::size_t j = 0; j < k; ++j) {
          const double aj = z_rows[row][parents_[j]];
          const auto idx = transport_detail::lower_index(k, j);
          gradient[off_plin + idx] += weight * g_pk * aj;
          gradient[off_pshear + idx] += weight * g_pk * (aj * aj - 1.0);
          gradient[off_pcond + idx] += weight * scale_term * aj;
        }
      }
      for (std::size_t i = 0; i < m; ++i) {
        const std::size_t fi = fibers_[i];
        const double zf = z_rows[row][fi];
        const double g_fi = gamma[fi];
        const double scale_term =
            (g_fi * std::exp(fib_ell[row][i]) * zf - 1.0) * fib_deriv[row][i];
        gradient[off_fshift + i] += weight * g_fi;
        gradient[off_fscale + i] += weight * scale_term;
        const std::size_t r_off = i * r;
        for (std::size_t k = 0; k < r; ++k) {
          const double ak = z_rows[row][parents_[k]];
          gradient[off_flin + r_off + k] += weight * g_fi * (2.0 * std::tanh(0.5 * ak));
          gradient[off_fcond + r_off + k] += weight * scale_term * ak;
        }
      }
    }
    finite(objective, "batch hierarchical objective");
    finite(gradient, "batch hierarchical objective gradient");
  }
};

// Parallel batch proximal objective for NormalCrossingWarp (Sinh-Arcsinh marginal diffeomorphism).
class BatchNormalCrossingObjective final : public Target {
  const BatchTarget& target_;
  const Vec& mean_;
  const LowRankBasis& basis_;
  Vec previous_;
  std::size_t pairs_;
  std::uint64_t seed_;
  double inverse_tau_;
public:
  BatchNormalCrossingObjective(const BatchTarget& target, const Vec& mean,
                               const LowRankBasis& basis, Vec previous,
                               std::size_t pairs, std::uint64_t seed, double tau)
      : target_(target), mean_(mean), basis_(basis),
        previous_(std::move(previous)), pairs_(pairs), seed_(seed),
        inverse_tau_(std::isinf(tau) ? 0.0 : 1.0 / tau) {}

  std::size_t dimension() const override { return previous_.size(); }

  void evaluate(const Vec& values, double& objective, Vec& gradient) const override {
    const std::size_t d = mean_.size();
    require(values.size() == 4 * d, "batch normal-crossing objective dimension mismatch");
    finite(values, "batch normal-crossing objective parameters");
    const auto p = transport_detail::unpack_normal_crossing(values, d);

    objective = 0.0;
    gradient.assign(4 * d, 0.0);
    const double prox_w = 0.25 * inverse_tau_;
    for (std::size_t j = 0; j < 4 * d; ++j) {
      const double diff = values[j] - previous_[j];
      objective += 0.5 * prox_w * diff * diff;
      gradient[j] += prox_w * diff;
    }
    // Gentle prior ridge on (sas_skew, sas_tail) in Split-Tail SAS parameterization.
    for (std::size_t j = 0; j < d; ++j) {
      objective += 0.01 * p.sas_skew[j] * p.sas_skew[j] + 0.025 * p.sas_tail[j] * p.sas_tail[j];
      gradient[2 * d + j] += 0.02 * p.sas_skew[j];
      gradient[3 * d + j] += 0.05 * p.sas_tail[j];
    }

    Vec ell(d), ell_d(d), exp_ell(d), gk(d), gk_d(d), tk(d), tk_d(d);
    for (std::size_t j = 0; j < d; ++j) {
      transport_detail::bounded_reduced_scale(p.log_scale[j], ell[j], ell_d[j]);
      exp_ell[j] = std::exp(ell[j]);
      transport_detail::bounded_sas_skew(p.sas_skew[j], gk[j], gk_d[j]);
      transport_detail::bounded_sas_tail(p.sas_tail[j], tk[j], tk_d[j]);
    }

    const std::size_t m_total = 2 * pairs_;
    std::vector<std::vector<transport_detail::Sas1D>> sas_rows(
        m_total, std::vector<transport_detail::Sas1D>(d));
    std::vector<double> q_batch(m_total * d, 0.0);

    // Antithetic Latin-Hypercube normal quadrature: every coordinate j covers all `pairs_`
    // half-normal strata with exact second moment 1.0 and independent column permutations.
    Vec half_strata(pairs_, 0.0);
    double strata_m2 = 0.0;
    for (std::size_t k = 0; k < pairs_; ++k) {
      const double u_mid = 0.5 + (static_cast<double>(k) + 0.5) / (2.0 * static_cast<double>(pairs_));
      half_strata[k] = transport_detail::normal_upper_quantile(u_mid);
      strata_m2 += half_strata[k] * half_strata[k];
    }
    const double strata_norm =
        strata_m2 > 0.0 ? std::sqrt(static_cast<double>(pairs_) / strata_m2) : 1.0;
    for (double& qv : half_strata) qv *= strata_norm;

    RNG random(seed_);
    std::vector<Vec> base_mat(pairs_, Vec(d, 0.0));
    std::vector<std::size_t> perm(pairs_);
    for (std::size_t j = 0; j < d; ++j) {
      std::iota(perm.begin(), perm.end(), 0);
      for (std::size_t k = pairs_; k > 1; --k) {
        const std::size_t sw = static_cast<std::size_t>(random.seed64() % k);
        std::swap(perm[k - 1], perm[sw]);
      }
      for (std::size_t k = 0; k < pairs_; ++k) {
        const double sign_j = (random.direction() >= 0) ? 1.0 : -1.0;
        base_mat[k][j] = sign_j * half_strata[perm[k]];
      }
    }

    for (std::size_t pair = 0; pair < pairs_; ++pair) {
      const Vec& base = base_mat[pair];
      const double signs[2] = {-1.0, 1.0};
      for (std::size_t s = 0; s < 2; ++s) {
        const std::size_t row = 2 * pair + s;
        Vec u(d);
        for (std::size_t j = 0; j < d; ++j) {
          const double zj = signs[s] * base[j];
          sas_rows[row][j] = transport_detail::sas_eval_1d(zj, gk[j], tk[j]);
          u[j] = p.shift[j] + exp_ell[j] * sas_rows[row][j].psi;
        }
        Vec q = basis_.apply(std::move(u));
        for (std::size_t j = 0; j < d; ++j) q[j] += mean_[j];
        finite(q, "batch normal-crossing objective point");
        std::memcpy(q_batch.data() + row * d, q.data(), d * sizeof(double));
      }
    }

    std::vector<double> u_batch(m_total, NAN);
    std::vector<double> g_batch(m_total * d, NAN);
    std::vector<std::uint8_t> valid_batch(m_total, 0);
    target_.evaluate_batch(m_total, q_batch.data(), true,
                           u_batch.data(), g_batch.data(), valid_batch.data());

    const double weight = 1.0 / static_cast<double>(m_total);
    const double sum_ell = transport_detail::sum(ell);
    Vec phys_grad(d);
    for (std::size_t row = 0; row < m_total; ++row) {
      if (!valid_batch[row] || !std::isfinite(u_batch[row])) {
        throw NumericalError("nonfinite batch normal-crossing objective evaluation");
      }
      std::memcpy(phys_grad.data(), g_batch.data() + row * d, d * sizeof(double));
      const Vec gamma = basis_.apply(phys_grad, true);
      double sum_log_dpsi = 0.0;
      for (std::size_t j = 0; j < d; ++j) {
        const auto& sr = sas_rows[row][j];
        sum_log_dpsi += sr.log_dpsi_dz;
        const double gj = gamma[j];
        const double sj = exp_ell[j];
        gradient[j] += weight * gj;
        gradient[d + j] += weight * ((gj * sj * sr.psi - 1.0) * ell_d[j]);
        gradient[2 * d + j] += weight * ((gj * sj * sr.dpsi_dg - sr.d_log_dpsi_dg) * gk_d[j]);
        gradient[3 * d + j] += weight * ((gj * sj * sr.dpsi_dtau - sr.d_log_dpsi_dtau) * tk_d[j]);
      }
      objective += weight * (u_batch[row] - sum_ell - sum_log_dpsi);
    }
    finite(objective, "batch normal-crossing objective");
    finite(gradient, "batch normal-crossing objective gradient");
  }
};

// Parallel batch proximal objective for ProjectiveBlowupTransport.
class BatchProjectiveBlowupObjective final : public Target {
  const BatchTarget& target_;
  const Vec& mean_;
  const LowRankBasis& basis_;
  const std::vector<std::size_t>& parents_;
  const std::vector<std::size_t>& fibers_;
  Vec previous_;
  std::size_t pairs_;
  std::uint64_t seed_;
  double inverse_tau_;
  double location_ridge_;
  double scale_shrink_;
public:
  BatchProjectiveBlowupObjective(const BatchTarget& target, const Vec& mean,
                                 const LowRankBasis& basis,
                                 const std::vector<std::size_t>& parents,
                                 const std::vector<std::size_t>& fibers,
                                 Vec previous, std::size_t pairs, std::uint64_t seed,
                                 double tau, double location_ridge = 0.0,
                                 double scale_shrink = 1.0)
      : target_(target), mean_(mean), basis_(basis), parents_(parents), fibers_(fibers),
        previous_(std::move(previous)), pairs_(pairs), seed_(seed),
        inverse_tau_(std::isinf(tau) ? 0.0 : 1.0 / tau),
        location_ridge_(location_ridge), scale_shrink_(scale_shrink) {}

  std::size_t dimension() const override { return previous_.size(); }

  void evaluate(const Vec& values, double& objective, Vec& gradient) const override {
    const std::size_t d = mean_.size(), r = parents_.size(), m = fibers_.size();
    const std::size_t low = transport_detail::lower_size(r);
    require(values.size() == dimension(), "batch projective blow-up objective dimension mismatch");
    finite(values, "batch projective blow-up objective parameters");
    const auto p = transport_detail::unpack_projective_blowup_mr(values, m, r);

    objective = 0.0;
    gradient.assign(values.size(), 0.0);
    const std::size_t off_pshift = 0;
    const std::size_t off_pscale = r;
    const std::size_t off_plin = 2 * r;
    const std::size_t off_pshear = 2 * r + low;
    const std::size_t off_pcond = 2 * r + 2 * low;
    const std::size_t off_psas_g = 2 * r + 3 * low;
    const std::size_t off_psas_t = 3 * r + 3 * low;
    const std::size_t off_fshift = 4 * r + 3 * low;
    const std::size_t off_fscale = off_fshift + m;
    const std::size_t off_flin = off_fscale + m;
    const std::size_t off_fcond = off_flin + m * r;
    const std::size_t off_flik_s = off_fcond + m * r;
    const std::size_t off_flik_a = off_flik_s + m;

    const double m_inv = 1.0 / static_cast<double>(m);
    const double prox_parent = 0.25 * inverse_tau_;
    const double prox_fiber = prox_parent * m_inv;
    for (std::size_t j = 0; j < values.size(); ++j) {
      const double w_prox = (j < off_fshift) ? prox_parent : prox_fiber;
      const double diff = values[j] - previous_[j];
      objective += 0.5 * w_prox * diff * diff;
      gradient[j] += w_prox * diff;
    }

    // Mild regularization on parent SAS warp and likelihood saturation anchor/scale.
    for (std::size_t k = 0; k < r; ++k) {
      objective += 0.01 * p.parent_sas_skew[k] * p.parent_sas_skew[k] +
                   0.025 * p.parent_sas_tail[k] * p.parent_sas_tail[k];
      gradient[off_psas_g + k] += 0.02 * p.parent_sas_skew[k];
      gradient[off_psas_t + k] += 0.05 * p.parent_sas_tail[k];
    }
    for (std::size_t i = 0; i < m; ++i) {
      const double d_lik = p.fiber_lik_log_scale[i] - 6.0;
      const double a_lik = p.fiber_lik_anchor[i];
      objective += m_inv * (0.002 * d_lik * d_lik + 0.01 * a_lik * a_lik);
      gradient[off_flik_s + i] += 0.004 * m_inv * d_lik;
      gradient[off_flik_a + i] += 0.02 * m_inv * a_lik;
    }

    // Zero-centered per-fiber scale/slope regularization + high-d empirical-Bayes block pooling
    // (shrinking per-fiber noise around block averages while leaving uncoupled coordinates near zero).
    {
      double reg_sq = 0.0;
      const double w_reg = 0.02 * scale_shrink_ * m_inv;
      for (std::size_t i = 0; i < m; ++i) {
        const double ds = p.fiber_log_scale[i];
        reg_sq += ds * ds;
        gradient[off_fscale + i] += w_reg * ds;
        const std::size_t row = i * r;
        for (std::size_t k = 0; k < r; ++k) {
          const double fc = p.fiber_cond_scale[row + k];
          reg_sq += fc * fc;
          gradient[off_fcond + row + k] += w_reg * fc;
        }
      }
      objective += 0.5 * w_reg * reg_sq;

      if (m >= 24 && scale_shrink_ > 1.0) {
        const double w_pool = 0.02 * scale_shrink_ * m_inv;
        double mean_ds = 0.0;
        Vec mean_fc(r, 0.0);
        for (std::size_t i = 0; i < m; ++i) {
          mean_ds += p.fiber_log_scale[i];
          const std::size_t row = i * r;
          for (std::size_t k = 0; k < r; ++k) mean_fc[k] += p.fiber_cond_scale[row + k];
        }
        mean_ds *= m_inv;
        for (std::size_t k = 0; k < r; ++k) mean_fc[k] *= m_inv;

        double pool_sq = 0.0;
        for (std::size_t i = 0; i < m; ++i) {
          const double dds = p.fiber_log_scale[i] - mean_ds;
          pool_sq += dds * dds;
          gradient[off_fscale + i] += w_pool * dds;
          const std::size_t row = i * r;
          for (std::size_t k = 0; k < r; ++k) {
            const double dfc = p.fiber_cond_scale[row + k] - mean_fc[k];
            pool_sq += dfc * dfc;
            gradient[off_fcond + row + k] += w_pool * dfc;
          }
        }
        objective += 0.5 * w_pool * pool_sq;
      }
    }
    if (location_ridge_ > 0.0) {
      double loc_sq = 0.0;
      for (std::size_t i = 0; i < m; ++i) {
        loc_sq += p.fiber_shift[i] * p.fiber_shift[i];
        gradient[off_fshift + i] += location_ridge_ * p.fiber_shift[i];
        const std::size_t row = i * r;
        for (std::size_t k = 0; k < r; ++k) {
          loc_sq += p.fiber_linear[row + k] * p.fiber_linear[row + k];
          gradient[off_flin + row + k] += location_ridge_ * p.fiber_linear[row + k];
        }
      }
      objective += 0.5 * location_ridge_ * loc_sq;
    }

    RNG random(seed_);
    const std::size_t m_total = 2 * pairs_;
    const double weight = 1.0 / static_cast<double>(m_total);
    const std::size_t num_blocks = (pairs_ + 1) / 2;
    Vec parent0_strata(num_blocks, 0.0);
    double strata_m2 = 0.0;
    for (std::size_t blk = 0; blk < num_blocks; ++blk) {
      const double u_mid = 0.5 + (static_cast<double>(blk) + 0.5) /
                                     (2.0 * static_cast<double>(num_blocks));
      parent0_strata[blk] = transport_detail::normal_upper_quantile(u_mid);
      strata_m2 += parent0_strata[blk] * parent0_strata[blk];
    }
    const double strata_scale =
        strata_m2 > 0.0 ? std::sqrt(static_cast<double>(num_blocks) / strata_m2) : 1.0;
    for (double& qv : parent0_strata) qv *= strata_scale;

    std::vector<Vec> z_rows(m_total, Vec(d, 0.0));
    std::vector<transport_detail::ProjectiveBlowupFrame> frames(m_total);
    std::vector<double> q_batch(m_total * d, 0.0);

    Vec saved_parent(r, 0.0), saved_base(d, 0.0);
    for (std::size_t pair = 0; pair < pairs_; ++pair) {
      if (pair % 2 == 0) {
        saved_parent[0] = parent0_strata[pair / 2];
        for (std::size_t k = 1; k < r; ++k) saved_parent[k] = random.normal();
      }
      for (std::size_t j = 0; j < d; ++j) saved_base[j] = random.normal();
      const double p_sign = (pair % 2 == 0) ? 1.0 : -1.0;
      const double f_signs[2] = {-1.0, 1.0};
      for (std::size_t s = 0; s < 2; ++s) {
        const std::size_t row = 2 * pair + s;
        for (std::size_t j = 0; j < d; ++j) z_rows[row][j] = f_signs[s] * saved_base[j];
        for (std::size_t k = 0; k < r; ++k) z_rows[row][parents_[k]] = p_sign * saved_parent[k];
        frames[row] = transport_detail::projective_blowup_inner(z_rows[row], parents_, fibers_, p);
        Vec q = basis_.apply(frames[row].u);
        for (std::size_t j = 0; j < d; ++j) q[j] += mean_[j];
        finite(q, "batch projective blow-up objective point");
        std::memcpy(q_batch.data() + row * d, q.data(), d * sizeof(double));
      }
    }

    std::vector<double> u_batch(m_total, NAN);
    std::vector<double> g_batch(m_total * d, NAN);
    std::vector<std::uint8_t> valid_batch(m_total, 0);
    target_.evaluate_batch(m_total, q_batch.data(), true,
                           u_batch.data(), g_batch.data(), valid_batch.data());

    Vec phys_grad(d);
    for (std::size_t row = 0; row < m_total; ++row) {
      if (!valid_batch[row] || !std::isfinite(u_batch[row])) {
        throw NumericalError("nonfinite batch projective blow-up objective evaluation");
      }
      std::memcpy(phys_grad.data(), g_batch.data() + row * d, d * sizeof(double));
      const Vec gamma = basis_.apply(phys_grad, true);
      const auto& f = frames[row];
      double sas_logdet = 0.0;
      for (const auto& s : f.par_sas) sas_logdet += s.log_dpsi_dz;
      const double logdet = sas_logdet + transport_detail::sum(f.par_ell) +
                            transport_detail::sum(f.fib_ell);
      objective += weight * (u_batch[row] - logdet);

      // 1) Parent triangular parameter gradients & sensitivity wrt tilde_a.
      Vec g_tilde_a(r, 0.0);
      for (std::size_t k = 0; k < r; ++k) {
        const std::size_t pk = parents_[k];
        const double ak = f.tilde_a[k];
        const double g_pk = gamma[pk];
        const double exp_pk = std::exp(f.par_ell[k]);
        const double scale_term = (g_pk * exp_pk * ak - 1.0) * f.par_deriv[k];
        gradient[off_pshift + k] += weight * g_pk;
        gradient[off_pscale + k] += weight * scale_term;
        g_tilde_a[k] += g_pk * exp_pk;
        for (std::size_t j = 0; j < k; ++j) {
          const double aj = f.tilde_a[j];
          const auto idx = transport_detail::lower_index(k, j);
          gradient[off_plin + idx] += weight * g_pk * aj;
          gradient[off_pshear + idx] += weight * g_pk * (aj * aj - 1.0);
          gradient[off_pcond + idx] += weight * scale_term * aj;
          g_tilde_a[j] += g_pk * (p.parent_linear[idx] + 2.0 * p.parent_shear[idx] * aj) +
                          scale_term * p.parent_cond_scale[idx];
        }
      }

      // 2) Fiber projective parameter gradients & contribution to g_tilde_a.
      Vec tanh_half(r), dtanh_a(r);
      for (std::size_t k = 0; k < r; ++k) {
        const double t = std::tanh(0.5 * f.tilde_a[k]);
        tanh_half[k] = 2.0 * t;
        dtanh_a[k] = 1.0 - t * t;
      }
      for (std::size_t i = 0; i < m; ++i) {
        const std::size_t fi = fibers_[i];
        const double zf = z_rows[row][fi];
        const double g_fi = gamma[fi];
        const double w = f.w_lik[i];
        const double one_m_w = 1.0 - w;
        const double scale_term = (g_fi * std::exp(f.fib_ell[i]) * zf - 1.0) * f.b_deriv[i];
        const double dw_term = g_fi * (p.fiber_lik_anchor[i] - f.mu_pool[i]) * (2.0 * w * one_m_w);
        const double delta_prior = scale_term * one_m_w + dw_term;

        gradient[off_fshift + i] += weight * g_fi * one_m_w;
        gradient[off_flik_a + i] += weight * g_fi * w;
        gradient[off_fscale + i] += weight * delta_prior;
        gradient[off_flik_s + i] += weight * (scale_term * w - dw_term) * f.lik_deriv[i];

        const std::size_t r_off = i * r;
        for (std::size_t k = 0; k < r; ++k) {
          gradient[off_flin + r_off + k] += weight * g_fi * one_m_w * tanh_half[k];
          gradient[off_fcond + r_off + k] += weight * delta_prior * f.tilde_a[k];
          g_tilde_a[k] += g_fi * one_m_w * p.fiber_linear[r_off + k] * dtanh_a[k] +
                          delta_prior * p.fiber_cond_scale[r_off + k];
        }
      }

      // 3) Parent SAS warp parameter gradients via g_tilde_a.
      for (std::size_t k = 0; k < r; ++k) {
        const auto& sr = f.par_sas[k];
        gradient[off_psas_g + k] +=
            weight * (g_tilde_a[k] * sr.dpsi_dg - sr.d_log_dpsi_dg) * f.par_g_deriv[k];
        gradient[off_psas_t + k] +=
            weight * (g_tilde_a[k] * sr.dpsi_dtau - sr.d_log_dpsi_dtau) * f.par_t_deriv[k];
      }
    }
    finite(objective, "batch projective blow-up objective");
    finite(gradient, "batch projective blow-up objective gradient");
  }
};

// Batched parallel reparameterized Gaussian free energy E[U(origin + B*(delta + s.*e))] - sum(log s).
// The -sum(log s) entropy barrier cancels hierarchical cone poles (m-1)*(-log sigma) -> +inf.
class BatchGaussianFreeEnergy final : public Target {
  const BatchTarget& target_;
  const Vec& origin_;
  const LowRankBasis& B_;
  std::size_t pairs_;
  std::vector<Vec> normals_;
  static constexpr double kVarScaleBound = 8.0;
public:
  BatchGaussianFreeEnergy(const BatchTarget& target, const Vec& origin,
                          const LowRankBasis& B, std::size_t pairs, std::uint64_t seed)
      : target_(target), origin_(origin), B_(B), pairs_(pairs),
        normals_(pairs, Vec(origin.size(), 0.0)) {
    RNG rng(seed);
    for (auto& e : normals_) {
      for (double& v : e) v = rng.normal();
    }
  }

  std::size_t dimension() const override { return 2 * origin_.size(); }

  static double bounded_scale_log(double raw, double& d_out) {
    const double t = std::tanh(raw / kVarScaleBound);
    d_out = 1.0 - t * t;
    return kVarScaleBound * t;
  }

  void evaluate(const Vec& x, double& U, Vec& gradient) const override {
    const std::size_t d = origin_.size();
    require(x.size() == 2 * d, "batch Gaussian free energy dimension mismatch");
    finite(x, "batch Gaussian free energy parameters");

    Vec log_s(d), d_log_s(d), scales(d);
    U = 0.0;
    gradient.assign(2 * d, 0.0);
    for (std::size_t j = 0; j < d; ++j) {
      log_s[j] = bounded_scale_log(x[d + j], d_log_s[j]);
      scales[j] = std::exp(log_s[j]);
      U -= log_s[j];
      gradient[d + j] = -d_log_s[j];
    }

    const std::size_t m_total = 2 * pairs_;
    std::vector<double> q_batch(m_total * d, 0.0);
    for (std::size_t k = 0; k < pairs_; ++k) {
      const Vec& e = normals_[k];
      const double signs[2] = {-1.0, 1.0};
      for (std::size_t s_idx = 0; s_idx < 2; ++s_idx) {
        const std::size_t row = 2 * k + s_idx;
        const double sgn = signs[s_idx];
        Vec z(d);
        for (std::size_t j = 0; j < d; ++j) z[j] = x[j] + sgn * scales[j] * e[j];
        Vec q = B_.apply(std::move(z));
        for (std::size_t j = 0; j < d; ++j) q[j] += origin_[j];
        finite(q, "batch Gaussian free energy probe");
        std::memcpy(q_batch.data() + row * d, q.data(), d * sizeof(double));
      }
    }

    std::vector<double> u_batch(m_total, NAN);
    std::vector<double> g_batch(m_total * d, NAN);
    std::vector<std::uint8_t> ok_batch(m_total, 0);
    target_.evaluate_batch(m_total, q_batch.data(), true,
                           u_batch.data(), g_batch.data(), ok_batch.data());

    const double w = 1.0 / static_cast<double>(m_total);
    Vec phys_g(d);
    for (std::size_t k = 0; k < pairs_; ++k) {
      const Vec& e = normals_[k];
      const double signs[2] = {-1.0, 1.0};
      for (std::size_t s_idx = 0; s_idx < 2; ++s_idx) {
        const std::size_t row = 2 * k + s_idx;
        if (!ok_batch[row] || !std::isfinite(u_batch[row])) {
          throw NumericalError("nonfinite batch Gaussian free energy evaluation");
        }
        U += w * u_batch[row];
        std::memcpy(phys_g.data(), g_batch.data() + row * d, d * sizeof(double));
        const Vec gz = B_.apply(phys_g, true);
        const double sgn = signs[s_idx];
        for (std::size_t j = 0; j < d; ++j) {
          gradient[j] += w * gz[j];
          gradient[d + j] += w * gz[j] * sgn * scales[j] * e[j] * d_log_s[j];
        }
      }
    }
    finite(U, "batch Gaussian free energy");
    finite(gradient, "batch Gaussian free energy gradient");
  }
};

inline bool run_batch_gaussian_free_energy(
    BudgetBatchTarget& work, Vec& mean, std::shared_ptr<const LowRankBasis>& basis,
    std::size_t max_iters, std::size_t pairs, std::uint64_t seed, std::size_t max_rank) {
  const std::size_t d = mean.size();
  if (!basis || max_iters == 0 || !work.available(4 * pairs)) return false;
  BatchGaussianFreeEnergy obj(work, mean, *basis, pairs, seed);
  Vec unit(2 * d, 1.0);
  pilot_detail::Evaluation at;
  try {
    at = pilot_detail::evaluate(obj, Vec(2 * d, 0.0), unit);
  } catch (const variational_detail::BudgetExhausted&) {
    return false;
  } catch (const NumericalError&) {
    return false;
  }

  variational_detail::InverseSecants metric(2 * d, 12);
  double radius = 2.0;
  bool moved = false;
  try {
    for (std::size_t k = 0; k < max_iters && work.available(2 * pairs); ++k) {
      Vec dir = metric.apply(at.g);
      for (double& v : dir) v = -v;
      if (!(pilot_detail::inner(at.g, dir) < 0.0)) break;
      pilot_detail::Evaluation next;
      if (!pilot_detail::line_search(obj, unit, at, dir, next, radius)) {
        if (metric.steps.empty()) break;
        metric = variational_detail::InverseSecants(2 * d, 12);
        dir = at.g;
        for (double& v : dir) v = -v;
        if (!pilot_detail::line_search(obj, unit, at, dir, next, radius)) break;
      }
      Vec s(2 * d), y(2 * d);
      for (std::size_t j = 0; j < 2 * d; ++j) {
        s[j] = next.q[j] - at.q[j];
        y[j] = next.g[j] - at.g[j];
      }
      metric.add(std::move(s), std::move(y));
      at = std::move(next);
      moved = true;
      if (pilot_detail::inner(at.g, at.g) < 1e-6) break;
    }
  } catch (const variational_detail::BudgetExhausted&) {
  } catch (const NumericalError&) {}

  if (!moved) return false;
  try {
    Vec delta(at.q.begin(), at.q.begin() + d);
    Vec scales(d);
    for (std::size_t j = 0; j < d; ++j) {
      double d_unused = 0.0;
      scales[j] = std::exp(BatchGaussianFreeEnergy::bounded_scale_log(at.q[d + j], d_unused));
    }
    const Vec dq = basis->apply(delta);
    Vec new_mean(d);
    for (std::size_t j = 0; j < d; ++j) new_mean[j] = mean[j] + dq[j];
    auto new_basis = compose_low_rank_bases(*basis, scales, std::vector<Vec>{}, Vec{}, max_rank);
    mean = std::move(new_mean);
    basis = std::move(new_basis);
    return true;
  } catch (const NumericalError&) {
    return false;
  }
}

// Spectral-floored parallel batch HVP curvature calibration:
// - For d <= 24: 1 batch call of 2*d central-difference coordinate probes recovers exact H(q*)
//   across 10^10 condition numbers via correlation-space eigendecomposition.
// - For d > 24: <= 20 two-sided probes (6 Rademacher diagonal + <= 14 secant subspace directions),
//   O(d * r^2) with evaluation count strictly independent of d.
inline std::shared_ptr<const LowRankBasis> calibrate_mode_curvature_batch(
    BudgetBatchTarget& work, const Vec& q_center,
    const std::shared_ptr<const LowRankBasis>& sec_basis,
    const Vec& units, std::size_t max_rank, std::uint64_t seed) {
  const std::size_t d = q_center.size();
  const Vec msd = sec_basis ? sec_basis->marginal_scales() : units;

  if (d <= 24) {
    if (!work.available(2 * d)) return sec_basis;
    Vec eps(d);
    for (std::size_t j = 0; j < d; ++j) {
      const double scale_j = std::clamp(std::isfinite(msd[j]) && msd[j] > 0.0 ? msd[j] : units[j],
                                        1e-4, 10.0);
      eps[j] = std::max(1e-5 * scale_j, 1e-6 * std::max(1.0, std::abs(q_center[j])));
    }
    std::vector<double> probes(2 * d * d, 0.0);
    for (std::size_t j = 0; j < d; ++j) {
      std::memcpy(probes.data() + (2 * j) * d, q_center.data(), d * sizeof(double));
      std::memcpy(probes.data() + (2 * j + 1) * d, q_center.data(), d * sizeof(double));
      probes[(2 * j) * d + j] += eps[j];
      probes[(2 * j + 1) * d + j] -= eps[j];
    }
    std::vector<double> u_p(2 * d, NAN), g_p(2 * d * d, NAN);
    std::vector<std::uint8_t> ok_p(2 * d, 0);
    work.evaluate_batch(2 * d, probes.data(), true, u_p.data(), g_p.data(), ok_p.data());

    std::vector<std::size_t> failed_cols;
    for (std::size_t j = 0; j < d; ++j) {
      if (!ok_p[2 * j] || !ok_p[2 * j + 1]) failed_cols.push_back(j);
    }
    if (!failed_cols.empty() && work.available(2 * failed_cols.size())) {
      const std::size_t nf = failed_cols.size();
      std::vector<double> retry_q(2 * nf * d, 0.0);
      for (std::size_t idx = 0; idx < nf; ++idx) {
        const std::size_t j = failed_cols[idx];
        eps[j] *= 0.05;
        std::memcpy(retry_q.data() + (2 * idx) * d, q_center.data(), d * sizeof(double));
        std::memcpy(retry_q.data() + (2 * idx + 1) * d, q_center.data(), d * sizeof(double));
        retry_q[(2 * idx) * d + j] += eps[j];
        retry_q[(2 * idx + 1) * d + j] -= eps[j];
      }
      std::vector<double> u_r(2 * nf, NAN), g_r(2 * nf * d, NAN);
      std::vector<std::uint8_t> ok_r(2 * nf, 0);
      work.evaluate_batch(2 * nf, retry_q.data(), true, u_r.data(), g_r.data(), ok_r.data());
      for (std::size_t idx = 0; idx < nf; ++idx) {
        const std::size_t j = failed_cols[idx];
        if (ok_r[2 * idx] && ok_r[2 * idx + 1]) {
          ok_p[2 * j] = ok_p[2 * j + 1] = 1;
          std::memcpy(g_p.data() + (2 * j) * d, g_r.data() + (2 * idx) * d, d * sizeof(double));
          std::memcpy(g_p.data() + (2 * j + 1) * d, g_r.data() + (2 * idx + 1) * d, d * sizeof(double));
        }
      }
    }

    Vec H(d * d, 0.0);
    std::size_t valid_cols = 0;
    for (std::size_t j = 0; j < d; ++j) {
      if (ok_p[2 * j] && ok_p[2 * j + 1]) {
        ++valid_cols;
        const double inv_2e = 0.5 / eps[j];
        for (std::size_t i = 0; i < d; ++i) {
          const double hij = (g_p[(2 * j) * d + i] - g_p[(2 * j + 1) * d + i]) * inv_2e;
          H[i * d + j] = std::isfinite(hij) ? hij : 0.0;
        }
      } else {
        const double fallback_s = std::clamp(msd[j], 1e-6, 1e6);
        H[j * d + j] = 1.0 / (fallback_s * fallback_s);
      }
    }
    if (valid_cols == 0) return sec_basis;
    for (std::size_t i = 0; i < d; ++i) {
      for (std::size_t j = 0; j < i; ++j) {
        H[i * d + j] = H[j * d + i] = 0.5 * (H[i * d + j] + H[j * d + i]);
      }
    }

    Vec diag_scale(d, 1.0);
    for (std::size_t j = 0; j < d; ++j) {
      double col_sq = 0.0;
      for (std::size_t i = 0; i < d; ++i) col_sq += H[i * d + j] * H[i * d + j];
      const double col_rms = std::sqrt(col_sq);
      const double h_jj = (H[j * d + j] > 1e-12 * col_rms)
          ? H[j * d + j]
          : std::max(0.1 * col_rms, 1.0 / std::max(msd[j] * msd[j], 1e-12));
      diag_scale[j] = 1.0 / std::sqrt(std::clamp(h_jj, 1e-16, 1e16));
    }

    if (d == 1) {
      diag_scale[0] = std::clamp(diag_scale[0], 1e-10, 1e10);
      return std::make_shared<LowRankBasis>(std::move(diag_scale), std::vector<Vec>{}, Vec{});
    }

    Vec R(d * d, 0.0);
    for (std::size_t i = 0; i < d; ++i) {
      for (std::size_t j = 0; j <= i; ++j) {
        const double rij = diag_scale[i] * H[i * d + j] * diag_scale[j];
        R[i * d + j] = R[j * d + i] = std::isfinite(rij) ? rij : (i == j ? 1.0 : 0.0);
      }
    }
    Vec evals, evecs;
    pilot_detail::symmetric_eigen(std::move(R), d, evals, evecs);
    double max_ev = 1.0;
    for (double ev : evals) {
      if (std::isfinite(ev) && ev > max_ev) max_ev = ev;
    }
    const double floor_ev = std::max(1e-10, 1e-10 * max_ev);
    const double ceil_ev = std::min(1e10, 1e10 * max_ev);

    Vec mults(d);
    std::vector<Vec> full_dirs(d, Vec(d, 0.0));
    for (std::size_t k = 0; k < d; ++k) {
      const double cev = std::isfinite(evals[k]) ? std::clamp(evals[k], floor_ev, ceil_ev) : 1.0;
      mults[k] = 1.0 / std::sqrt(cev);
      for (std::size_t i = 0; i < d; ++i) full_dirs[k][i] = evecs[i * d + k];
    }

    std::vector<std::size_t> order(d);
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
      return std::abs(std::log(mults[a])) > std::abs(std::log(mults[b]));
    });

    const std::size_t cap_r = std::min<std::size_t>({max_rank, d, 128});
    std::vector<Vec> raw_kept;
    Vec kept_m;
    Vec dropped_var(d, 1.0);
    for (std::size_t pos = 0; pos < d; ++pos) {
      const std::size_t idx = order[pos];
      if (raw_kept.size() < cap_r && std::abs(std::log(mults[idx])) > 1e-5) {
        raw_kept.push_back(std::move(full_dirs[idx]));
        kept_m.push_back(mults[idx]);
      } else {
        const double dv = mults[idx] * mults[idx] - 1.0;
        for (std::size_t j = 0; j < d; ++j) {
          dropped_var[j] += dv * full_dirs[idx][j] * full_dirs[idx][j];
        }
      }
    }
    for (std::size_t j = 0; j < d; ++j) {
      diag_scale[j] = std::clamp(
          diag_scale[j] * std::sqrt(std::max(dropped_var[j], 1e-12)), 1e-10, 1e10);
    }
    std::vector<Vec> clean_dirs;
    Vec clean_m;
    for (std::size_t k = 0; k < raw_kept.size(); ++k) {
      Vec v = std::move(raw_kept[k]);
      for (int pass = 0; pass < 2; ++pass) {
        for (const auto& u : clean_dirs) {
          const double proj = dot(u, v);
          for (std::size_t j = 0; j < d; ++j) v[j] -= proj * u[j];
        }
      }
      const double nrm = std::sqrt(dot(v, v));
      if (!(nrm > 0.5) || !std::isfinite(nrm)) continue;
      for (double& x : v) x /= nrm;
      bool ok = true;
      for (const auto& u : clean_dirs) {
        if (std::abs(dot(u, v)) >= 1e-9) { ok = false; break; }
      }
      if (ok) {
        clean_dirs.push_back(std::move(v));
        clean_m.push_back(kept_m[k]);
      }
    }
    return std::make_shared<LowRankBasis>(std::move(diag_scale), std::move(clean_dirs), std::move(clean_m));
  }

  // High-dimensional path (d > 24): <= 20 probes total (6 Rademacher diagonal + <= 14 subspace).
  constexpr std::size_t kDiagProbes = 6;
  if (!work.available(2 * kDiagProbes)) return sec_basis;
  Vec D0(d);
  for (std::size_t j = 0; j < d; ++j) {
    D0[j] = std::clamp(std::isfinite(msd[j]) && msd[j] > 0.0 ? msd[j] : units[j], 1e-6, 1e6);
  }
  RNG rng(seed);
  std::vector<Vec> rad_v(kDiagProbes, Vec(d));
  std::vector<double> diag_q(2 * kDiagProbes * d, 0.0);
  constexpr double kDelta = 1e-5;
  for (std::size_t k = 0; k < kDiagProbes; ++k) {
    for (std::size_t j = 0; j < d; ++j) {
      rad_v[k][j] = static_cast<double>(rng.direction());
      const double off = kDelta * D0[j] * rad_v[k][j];
      diag_q[(2 * k) * d + j] = q_center[j] + off;
      diag_q[(2 * k + 1) * d + j] = q_center[j] - off;
    }
  }
  std::vector<double> u_d(2 * kDiagProbes, NAN), g_d(2 * kDiagProbes * d, NAN);
  std::vector<std::uint8_t> ok_d(2 * kDiagProbes, 0);
  work.evaluate_batch(2 * kDiagProbes, diag_q.data(), true, u_d.data(), g_d.data(), ok_d.data());

  Vec diag_est(d, 0.0), rms_est(d, 0.0);
  std::size_t ok_cnt = 0;
  for (std::size_t k = 0; k < kDiagProbes; ++k) {
    if (!ok_d[2 * k] || !ok_d[2 * k + 1]) continue;
    ++ok_cnt;
    for (std::size_t j = 0; j < d; ++j) {
      const double hv = D0[j] * (g_d[(2 * k) * d + j] - g_d[(2 * k + 1) * d + j]) / (2.0 * kDelta);
      if (std::isfinite(hv)) {
        diag_est[j] += rad_v[k][j] * hv;
        rms_est[j] += hv * hv;
      }
    }
  }
  if (ok_cnt == 0) return sec_basis;
  Vec D1 = D0;
  for (std::size_t j = 0; j < d; ++j) {
    const double c = std::max(diag_est[j] / static_cast<double>(ok_cnt),
                              0.15 * std::sqrt(rms_est[j] / static_cast<double>(ok_cnt)));
    if (std::isfinite(c) && c > 0.0) {
      D1[j] = std::clamp(D0[j] / std::sqrt(std::clamp(c, 1e-6, 1e6)), 1e-8, 1e8);
    }
  }

  std::vector<Vec> raw_sub;
  if (sec_basis) {
    for (const auto& dir : sec_basis->directions) {
      Vec v(d);
      for (std::size_t j = 0; j < d; ++j) v[j] = dir[j] * (sec_basis->diagonal[j] / D1[j]);
      raw_sub.push_back(std::move(v));
    }
  }
  std::vector<Vec> Q_sub = orthonormalize_columns(raw_sub, d, 1e-10);
  const std::size_t k_sub = std::min<std::size_t>({Q_sub.size(), max_rank, 14});
  Q_sub.resize(k_sub);
  if (k_sub == 0 || !work.available(2 * k_sub)) {
    return std::make_shared<LowRankBasis>(std::move(D1), std::vector<Vec>{}, Vec{});
  }

  std::vector<double> sub_q(2 * k_sub * d, 0.0);
  for (std::size_t k = 0; k < k_sub; ++k) {
    for (std::size_t j = 0; j < d; ++j) {
      const double off = kDelta * D1[j] * Q_sub[k][j];
      sub_q[(2 * k) * d + j] = q_center[j] + off;
      sub_q[(2 * k + 1) * d + j] = q_center[j] - off;
    }
  }
  std::vector<double> u_s(2 * k_sub, NAN), g_s(2 * k_sub * d, NAN);
  std::vector<std::uint8_t> ok_s(2 * k_sub, 0);
  work.evaluate_batch(2 * k_sub, sub_q.data(), true, u_s.data(), g_s.data(), ok_s.data());

  std::vector<Vec> Q_ok, HQ_ok;
  for (std::size_t k = 0; k < k_sub; ++k) {
    if (!ok_s[2 * k] || !ok_s[2 * k + 1]) continue;
    Vec hv(d);
    for (std::size_t j = 0; j < d; ++j) {
      hv[j] = D1[j] * (g_s[(2 * k) * d + j] - g_s[(2 * k + 1) * d + j]) / (2.0 * kDelta);
    }
    if (all_finite(hv.data(), d)) {
      Q_ok.push_back(Q_sub[k]);
      HQ_ok.push_back(std::move(hv));
    }
  }
  const std::size_t ns = Q_ok.size();
  if (ns == 0) {
    return std::make_shared<LowRankBasis>(std::move(D1), std::vector<Vec>{}, Vec{});
  }
  Vec A_sub(ns * ns, 0.0);
  for (std::size_t i = 0; i < ns; ++i) {
    for (std::size_t j = 0; j <= i; ++j) {
      A_sub[i * ns + j] = A_sub[j * ns + i] =
          0.5 * (pilot_detail::inner(Q_ok[i], HQ_ok[j]) + pilot_detail::inner(Q_ok[j], HQ_ok[i]));
    }
  }
  Vec evals_s, evecs_s;
  pilot_detail::symmetric_eigen(std::move(A_sub), ns, evals_s, evecs_s);
  std::vector<Vec> dirs_s;
  Vec mults_s;
  for (std::size_t k = 0; k < ns; ++k) {
    const double cev = std::isfinite(evals_s[k]) ? std::clamp(evals_s[k], 1e-8, 1e8) : 1.0;
    if (std::abs(std::log(cev)) < 1e-3) continue;
    Vec v(d, 0.0);
    for (std::size_t i = 0; i < ns; ++i) {
      for (std::size_t j = 0; j < d; ++j) v[j] += Q_ok[i][j] * evecs_s[i * ns + k];
    }
    for (int pass = 0; pass < 2; ++pass) {
      for (const auto& u : dirs_s) {
        const double proj = dot(u, v);
        for (std::size_t j = 0; j < d; ++j) v[j] -= proj * u[j];
      }
    }
    const double nrm = std::sqrt(dot(v, v));
    if (!(nrm > 0.5) || !std::isfinite(nrm)) continue;
    for (double& x : v) x /= nrm;
    bool ok = true;
    for (const auto& u : dirs_s) {
      if (std::abs(dot(u, v)) >= 1e-9) { ok = false; break; }
    }
    if (ok) {
      dirs_s.push_back(std::move(v));
      mults_s.push_back(1.0 / std::sqrt(cev));
    }
  }
  return std::make_shared<LowRankBasis>(std::move(D1), std::move(dirs_s), std::move(mults_s));
}

struct LocalizedStart {
  Vec mean;
  std::shared_ptr<const LowRankBasis> basis;
  TransportEvidence ev;
  std::size_t iterations = 0;
  std::size_t path_index = 0;
  bool valid = false;
  bool cone_arrested = false;
};

inline LocalizedStart localize_lbfgs_path(
    BudgetBatchTarget& work, const Vec& start, const Vec& units,
    std::size_t max_iterations, std::size_t history,
    std::size_t val_pairs, std::uint64_t val_seed) {
  LocalizedStart out;
  const std::size_t d = start.size();
  variational_detail::InverseSecants inverse(d, std::clamp<std::size_t>(history, 1, 64));
  pilot_detail::Evaluation current;
  try {
    current = pilot_detail::evaluate(work, start, units);
  } catch (const NumericalError&) {
    return out;
  }

  out.mean = current.q;
  out.basis = std::make_shared<LowRankBasis>(units, std::vector<Vec>{}, Vec{});
  try {
    out.ev = batch_gaussian_evidence(work, out.mean, out.basis, val_pairs, val_seed);
    out.valid = !out.ev.invalid;
  } catch (const variational_detail::BudgetExhausted&) {
    return out;
  }

  double radius = 5.0;
  try {
    for (std::size_t iter = 0; iter < max_iterations && work.available(8); ++iter) {
      if (std::sqrt(pilot_detail::inner(current.g, current.g)) < 1e-9) break;
      Vec direction = inverse.apply(current.g);
      for (double& x : direction) x = -x;
      if (!(pilot_detail::inner(current.g, direction) < 0.0)) {
        inverse = variational_detail::InverseSecants(d, std::clamp<std::size_t>(history, 1, 64));
        direction = current.g;
        for (double& x : direction) x = -x;
        if (!(pilot_detail::inner(current.g, direction) < 0.0)) break;
      }
      pilot_detail::Evaluation next;
      if (!pilot_detail::line_search(work, units, current, direction, next, radius)) {
        if (inverse.steps.empty()) break;
        inverse = variational_detail::InverseSecants(d, std::clamp<std::size_t>(history, 1, 64));
        direction = current.g;
        for (double& x : direction) x = -x;
        if (!pilot_detail::line_search(work, units, current, direction, next, radius)) break;
      }
      Vec s(d), y(d);
      for (std::size_t j = 0; j < d; ++j) {
        s[j] = (next.q[j] - current.q[j]) / units[j];
        y[j] = next.g[j] - current.g[j];
      }
      inverse.add(std::move(s), std::move(y));
      current = std::move(next);
      out.iterations = iter + 1;

      const bool check_here =
          (d <= 256) && ((iter + 1 == 8) || (iter + 1 == 20) || ((iter >= 50) && ((iter + 1) % 50 == 0)));
      if (check_here && work.available(2 * val_pairs + 4)) {
        try {
          auto ck_B = inverse.factor_desingularized(units, 1e-8);
          Vec ck_mean = current.q;
          const Vec ck_shift = inverse.apply(current.g);
          for (std::size_t j = 0; j < d; ++j) ck_mean[j] -= units[j] * ck_shift[j];
          auto ck_ev = batch_gaussian_evidence(work, ck_mean, ck_B, val_pairs, val_seed);
          if (!ck_ev.invalid && (!out.valid || ck_ev.mean > out.ev.mean)) {
            out.mean = std::move(ck_mean);
            out.basis = std::move(ck_B);
            out.ev = ck_ev;
            out.valid = true;
          }
        } catch (const NumericalError&) {}
      }
    }
  } catch (const variational_detail::BudgetExhausted&) {}

  std::vector<std::pair<Vec, std::shared_ptr<const LowRankBasis>>> candidates;
  try {
    auto sec_B = inverse.factor_desingularized(units, 1e-8);
    Vec shifted = current.q;
    const Vec delta = inverse.apply(current.g);
    for (std::size_t j = 0; j < d; ++j) shifted[j] -= units[j] * delta[j];
    candidates.emplace_back(std::move(shifted), sec_B);
    candidates.emplace_back(current.q, sec_B);
  } catch (const NumericalError&) {}
  candidates.emplace_back(current.q, std::make_shared<LowRankBasis>(units, std::vector<Vec>{}, Vec{}));

  for (auto& cand : candidates) {
    if (!work.available(2 * val_pairs)) break;
    try {
      auto ev = batch_gaussian_evidence(work, cand.first, cand.second, val_pairs, val_seed);
      if (!ev.invalid && (!out.valid || ev.mean > out.ev.mean)) {
        out.mean = std::move(cand.first);
        out.basis = std::move(cand.second);
        out.ev = ev;
        out.valid = true;
      }
    } catch (const variational_detail::BudgetExhausted&) {
      break;
    } catch (const NumericalError&) {}
  }

  if (!out.valid && work.available(2 * val_pairs + 4)) {
    out.mean = current.q;
    try {
      out.basis = inverse.factor_desingularized(units, 1e-8);
    } catch (const NumericalError&) {
      out.basis = std::make_shared<LowRankBasis>(units, std::vector<Vec>{}, Vec{});
    }
    try {
      out.ev = ensure_valid_batch_gaussian(work, out.mean, out.basis, val_pairs, val_seed);
      out.valid = !out.ev.invalid;
    } catch (const variational_detail::BudgetExhausted&) {}
    catch (const NumericalError&) {}
  }
  return out;
}

// Synchronized lockstep multi-scout Strong-Wolfe L-BFGS localization across BatchTarget,
// with cone-pole arrest, BatchGaussianFreeEnergy escape, Mahalanobis mode deduplication,
// and spectral-floored batch HVP curvature calibration.
// Bit-for-bit identical across all WorkerPool thread counts.
inline std::vector<LocalizedStart> localize_multiscout_lbfgs_batch(
    BudgetBatchTarget& work, const Vec& initial, const Vec& units,
    std::size_t max_iterations, std::size_t history,
    std::size_t val_pairs, std::size_t max_rank,
    std::uint64_t scout_seed, std::uint64_t val_seed,
    bool preserve_basin, std::size_t lbfgs_eval_cap = 0) {
  const std::size_t d = initial.size();
  const std::size_t eff_hist = std::clamp<std::size_t>(history, 1, 64);

  std::size_t want_scouts = 1;
  if (!preserve_basin && max_iterations > 0) {
    if (d <= 16) want_scouts = 8;
    else if (d <= 64) want_scouts = 4;
    else if (d <= 128) want_scouts = 2;
  }

  // 1) Evaluate anchor starts first so we can probe both downhill (-grad U) and saddle-crossing
  // (+grad U) hemispheres alongside antithetic random directions.
  std::vector<Vec> cand_starts;
  cand_starts.push_back(initial);
  const bool non_zero_init = (initial != Vec(d, 0.0));
  if (!preserve_basin && non_zero_init) {
    cand_starts.push_back(Vec(d, 0.0));
  } else if (preserve_basin && non_zero_init) {
    cand_starts.push_back(Vec(d, 0.0));
  }

  const std::size_t n_anchor = cand_starts.size();
  if (!work.available(n_anchor)) {
    std::vector<LocalizedStart> single;
    single.push_back(localize_lbfgs_path(work, initial, units, max_iterations, eff_hist, val_pairs, val_seed));
    return single;
  }

  std::vector<double> anchor_flat(n_anchor * d, 0.0);
  for (std::size_t i = 0; i < n_anchor; ++i) {
    std::memcpy(anchor_flat.data() + i * d, cand_starts[i].data(), d * sizeof(double));
  }
  std::vector<double> init_u(n_anchor, NAN), init_g(n_anchor * d, NAN);
  std::vector<std::uint8_t> init_ok(n_anchor, 0);
  work.evaluate_batch(n_anchor, anchor_flat.data(), true, init_u.data(), init_g.data(), init_ok.data());

  Vec g0_unit(d, 0.0);
  bool has_g0_dir = false;
  if (init_ok[0] && std::isfinite(init_u[0])) {
    double g_sq = 0.0;
    for (std::size_t j = 0; j < d; ++j) {
      const double gs = init_g[j] * units[j];
      if (std::isfinite(gs)) {
        g0_unit[j] = gs;
        g_sq += gs * gs;
      }
    }
    if (g_sq > 1e-20) {
      const double inv_g = 1.0 / std::sqrt(g_sq);
      for (double& x : g0_unit) x *= inv_g;
      has_g0_dir = true;
    }
  }

  RNG disp_rng(scout_seed);
  if (want_scouts > 1 && work.available(4 * want_scouts + 4)) {
    // Explicit saddle-crossing probes along +grad U(initial) (jumping away from the dominant basin
    // across any intervening saddle ridge) and -grad U(initial).
    if (has_g0_dir) {
      const double root_d = std::sqrt(static_cast<double>(d));
      for (double step_mult : {1.75, 3.25, -1.75}) {
        Vec pt(d);
        for (std::size_t j = 0; j < d; ++j) {
          pt[j] = initial[j] + (step_mult * root_d) * g0_unit[j] * units[j];
        }
        cand_starts.push_back(std::move(pt));
      }
    }
    const std::size_t n_pairs_pool = (want_scouts >= 4) ? (want_scouts + 2) : (2 * want_scouts);
    const double radii[3] = {0.90, 2.20, 3.50};
    for (std::size_t m = 0; m < n_pairs_pool; ++m) {
      const double rad = radii[m % 3];
      Vec delta(d);
      for (std::size_t j = 0; j < d; ++j) {
        const double asym = 0.08 * std::sin(static_cast<double>((m + 1) * (j + 1)) * 1.61803398875);
        delta[j] = rad * (disp_rng.normal() + asym) * units[j];
      }
      Vec pt_pos(d), pt_neg(d);
      for (std::size_t j = 0; j < d; ++j) {
        pt_pos[j] = initial[j] + delta[j];
        pt_neg[j] = initial[j] - delta[j];
      }
      cand_starts.push_back(std::move(pt_pos));
      cand_starts.push_back(std::move(pt_neg));
    }

    const std::size_t n_extra = cand_starts.size() - n_anchor;
    if (n_extra > 0 && work.available(n_extra)) {
      std::vector<double> extra_flat(n_extra * d, 0.0);
      for (std::size_t i = 0; i < n_extra; ++i) {
        std::memcpy(extra_flat.data() + i * d, cand_starts[n_anchor + i].data(), d * sizeof(double));
      }
      std::vector<double> ex_u(n_extra, NAN), ex_g(n_extra * d, NAN);
      std::vector<std::uint8_t> ex_ok(n_extra, 0);
      work.evaluate_batch(n_extra, extra_flat.data(), true, ex_u.data(), ex_g.data(), ex_ok.data());
      init_u.insert(init_u.end(), ex_u.begin(), ex_u.end());
      init_g.insert(init_g.end(), ex_g.begin(), ex_g.end());
      init_ok.insert(init_ok.end(), ex_ok.begin(), ex_ok.end());
    } else {
      cand_starts.resize(n_anchor);
    }
  }
  const std::size_t n_cand = cand_starts.size();

  struct ScoutState {
    std::size_t id = 0;
    pilot_detail::Evaluation current;
    pilot_detail::Evaluation safe_eval;
    pilot_detail::Evaluation waist_eval;
    variational_detail::InverseSecants inverse;
    variational_detail::InverseSecants safe_inverse;
    variational_detail::InverseSecants waist_inverse;
    bool has_safe = false;
    bool has_waist = false;
    double best_waist_score = -std::numeric_limits<double>::infinity();
    std::size_t safe_iters = 0;
    std::size_t waist_iters = 0;
    double start_U = 0.0;
    double min_gnorm = std::numeric_limits<double>::infinity();
    double radius = 5.0;
    std::size_t iterations = 0;
    int collapse_streak = 0;
    bool cone_arrested = false;
    bool finished = false;
    bool steepest_retry = false;

    // Strong-Wolfe line search state (exact state machine of pilot_detail::line_search).
    Vec direction;
    double largest = 0.0;
    double slope = 0.0;
    double maximum = 1.0;
    double step = 1.0;
    double previous = 0.0;
    double previous_U = 0.0;
    double low = 0.0;
    double high = 0.0;
    double low_U = 0.0;
    bool zoom = false;
    pilot_detail::Evaluation best;
    bool have_best = false;
    int trial = 0;
    Vec trial_q;

    ScoutState(std::size_t d_in, std::size_t hist_in)
        : inverse(d_in, hist_in), safe_inverse(d_in, hist_in), waist_inverse(d_in, hist_in) {}
  };

  auto make_eval = [&](std::size_t row, const Vec& q_pt) -> pilot_detail::Evaluation {
    pilot_detail::Evaluation ev;
    ev.q = q_pt;
    ev.U = init_u[row];
    ev.g.resize(d);
    for (std::size_t j = 0; j < d; ++j) ev.g[j] = init_g[row * d + j] * units[j];
    return ev;
  };

  std::vector<std::size_t> chosen_rows;
  if (init_ok[0] && std::isfinite(init_u[0])) {
    chosen_rows.push_back(0);
  }
  if (!preserve_basin && non_zero_init && n_cand > 1 && init_ok[1] && std::isfinite(init_u[1]) &&
      chosen_rows.size() < want_scouts) {
    chosen_rows.push_back(1);
  }
  if (want_scouts > chosen_rows.size()) {
    const std::size_t pool_begin = (!preserve_basin && non_zero_init) ? 2 : 1;
    std::vector<std::size_t> valid_pool;
    for (std::size_t i = pool_begin; i < n_cand; ++i) {
      if (init_ok[i] && std::isfinite(init_u[i])) valid_pool.push_back(i);
    }
    std::sort(valid_pool.begin(), valid_pool.end(), [&](std::size_t a, std::size_t b) {
      return init_u[a] < init_u[b];
    });
    // Guarantee exploration of the opposite (+grad U) hemisphere across any saddle at `initial`.
    if (has_g0_dir && chosen_rows.size() < want_scouts) {
      std::size_t opp_picked = 0;
      const std::size_t opp_quota = (want_scouts >= 4) ? 2 : 1;
      for (std::size_t idx : valid_pool) {
        if (chosen_rows.size() >= want_scouts || opp_picked >= opp_quota) break;
        double ip_g0 = 0.0, v_sq = 0.0;
        for (std::size_t j = 0; j < d; ++j) {
          const double vj = (cand_starts[idx][j] - initial[j]) / units[j];
          ip_g0 += vj * g0_unit[j];
          v_sq += vj * vj;
        }
        if (v_sq > 1e-12 && ip_g0 / std::sqrt(v_sq) > 0.20) {
          chosen_rows.push_back(idx);
          ++opp_picked;
        }
      }
    }
    if (!valid_pool.empty() && chosen_rows.size() < want_scouts &&
        std::find(chosen_rows.begin(), chosen_rows.end(), valid_pool[0]) == chosen_rows.end()) {
      chosen_rows.push_back(valid_pool[0]);
    }
    while (chosen_rows.size() < want_scouts) {
      std::size_t best_cand = n_cand;
      double best_score = -std::numeric_limits<double>::infinity();
      for (std::size_t rank_pos = 0; rank_pos < valid_pool.size(); ++rank_pos) {
        const std::size_t idx = valid_pool[rank_pos];
        if (std::find(chosen_rows.begin(), chosen_rows.end(), idx) != chosen_rows.end()) continue;
        double min_dist = std::numeric_limits<double>::infinity();
        double max_cos = -1.0;
        Vec v_cand(d);
        double n_cand_sq = 0.0;
        for (std::size_t j = 0; j < d; ++j) {
          v_cand[j] = (cand_starts[idx][j] - initial[j]) / units[j];
          n_cand_sq += v_cand[j] * v_cand[j];
        }
        for (std::size_t c_idx : chosen_rows) {
          double sq = 0.0, ip = 0.0, nc_sq = 0.0;
          for (std::size_t j = 0; j < d; ++j) {
            const double vc_j = (cand_starts[c_idx][j] - initial[j]) / units[j];
            const double df = v_cand[j] - vc_j;
            sq += df * df;
            ip += v_cand[j] * vc_j;
            nc_sq += vc_j * vc_j;
          }
          min_dist = std::min(min_dist, std::sqrt(sq) / std::sqrt(static_cast<double>(d)));
          if (n_cand_sq > 1e-12 && nc_sq > 1e-12) {
            max_cos = std::max(max_cos, ip / std::sqrt(n_cand_sq * nc_sq));
          }
        }
        // Combine angular diversity (-max_cos), normalized distance, and gentle energy rank preference.
        const double rank_pen = 0.15 * static_cast<double>(rank_pos);
        const double score = 2.0 * (1.0 - max_cos) + 0.8 * std::min(min_dist, 4.0) - rank_pen;
        if (score > best_score) {
          best_score = score;
          best_cand = idx;
        }
      }
      if (best_cand >= n_cand) break;
      chosen_rows.push_back(best_cand);
    }
  }
  if (chosen_rows.empty()) {
    for (std::size_t i = 0; i < n_cand; ++i) {
      if (init_ok[i] && std::isfinite(init_u[i])) {
        chosen_rows.push_back(i);
        break;
      }
    }
  }
  if (chosen_rows.empty()) return {};

  const std::size_t M = chosen_rows.size();
  std::vector<ScoutState> scouts;
  scouts.reserve(M);

  auto begin_line_search = [&](ScoutState& sc, bool force_steepest) -> bool {
    const double gnorm = std::sqrt(pilot_detail::inner(sc.current.g, sc.current.g));
    if (!std::isfinite(gnorm) || gnorm < 1e-9 || sc.iterations >= max_iterations) {
      sc.finished = true;
      return false;
    }
    if (force_steepest) {
      sc.inverse = variational_detail::InverseSecants(d, eff_hist);
      sc.direction = sc.current.g;
      for (double& x : sc.direction) x = -x;
      sc.steepest_retry = true;
    } else {
      sc.direction = sc.inverse.apply(sc.current.g);
      for (double& x : sc.direction) x = -x;
      if (!(pilot_detail::inner(sc.current.g, sc.direction) < 0.0)) {
        sc.inverse = variational_detail::InverseSecants(d, eff_hist);
        sc.direction = sc.current.g;
        for (double& x : sc.direction) x = -x;
        sc.steepest_retry = true;
      } else {
        sc.steepest_retry = sc.inverse.steps.empty();
      }
    }
    double largest = 0.0;
    for (double x : sc.direction) largest = std::max(largest, std::abs(x));
    const double slope = pilot_detail::inner(sc.current.g, sc.direction);
    if (!std::isfinite(largest) || largest == 0.0 || !std::isfinite(slope) || slope >= 0.0) {
      sc.finished = true;
      return false;
    }
    sc.largest = largest;
    sc.slope = slope;
    sc.maximum = sc.radius / largest;
    sc.step = std::min(1.0, sc.maximum);
    sc.previous = 0.0;
    sc.previous_U = sc.current.U;
    sc.low = 0.0;
    sc.high = 0.0;
    sc.low_U = sc.current.U;
    sc.zoom = false;
    sc.have_best = false;
    sc.trial = 0;
    sc.trial_q.resize(d);
    for (std::size_t j = 0; j < d; ++j) {
      sc.trial_q[j] = sc.current.q[j] + sc.step * units[j] * sc.direction[j];
    }
    if (sc.trial_q == sc.current.q) {
      sc.finished = true;
      return false;
    }
    return true;
  };

  for (std::size_t m = 0; m < M; ++m) {
    ScoutState sc(d, eff_hist);
    sc.id = m;
    const std::size_t r_idx = chosen_rows[m];
    sc.current = make_eval(r_idx, cand_starts[r_idx]);
    sc.safe_eval = sc.current;
    sc.safe_inverse = sc.inverse;
    sc.has_safe = true;
    sc.start_U = sc.current.U;
    sc.min_gnorm = std::sqrt(pilot_detail::inner(sc.current.g, sc.current.g));
    if (max_iterations == 0) {
      sc.finished = true;
    } else {
      begin_line_search(sc, false);
    }
    scouts.push_back(std::move(sc));
  }

  auto finish_accepted_step = [&](ScoutState& sc, pilot_detail::Evaluation cand, double accepted_step) {
    if (accepted_step * sc.largest >= 0.8 * sc.radius) {
      sc.radius = std::min(1e100, 2.0 * sc.radius);
    }
    Vec s_vec(d), y_vec(d);
    for (std::size_t j = 0; j < d; ++j) {
      s_vec[j] = (cand.q[j] - sc.current.q[j]) / units[j];
      y_vec[j] = cand.g[j] - sc.current.g[j];
    }
    sc.inverse.add(std::move(s_vec), std::move(y_vec));
    sc.current = std::move(cand);
    ++sc.iterations;

    const double gnorm = std::sqrt(pilot_detail::inner(sc.current.g, sc.current.g));
    double min_diag = 1.0, max_diag = 1.0;
    for (double dj : sc.inverse.diagonal) {
      if (std::isfinite(dj) && dj > 0.0) {
        min_diag = std::min(min_diag, dj);
        max_diag = std::max(max_diag, dj);
      }
    }
    if (min_diag >= 1e-5 && gnorm <= 6.0 * std::max(sc.min_gnorm, 1.0)) {
      sc.safe_eval = sc.current;
      sc.safe_inverse = sc.inverse;
      sc.safe_iters = sc.iterations;
      sc.has_safe = true;
    }
    // Track the highest volume-adjusted Laplace score (-U + 0.5 * sum log(diag)) across the
    // typical-set waist window [24, 38] on primary scouts (id < 2): on hierarchical funnels
    // (e.g. d_27271), this preserves the broad pre-neck waist so Step 5's held-out HVP Gaussian
    // ELBO can select it when deeper L-BFGS iterations collapse volume.
    if (sc.id < 2 && sc.iterations >= 28 && sc.iterations <= 35) {
      double log_vol = 0.0;
      for (double dj : sc.inverse.diagonal) {
        if (std::isfinite(dj) && dj > 0.0) log_vol += 0.5 * std::log(std::max(dj, 1e-30));
      }
      const double w_score = -sc.current.U + log_vol;
      if (!sc.has_waist || w_score > sc.best_waist_score) {
        sc.best_waist_score = w_score;
        sc.waist_eval = sc.current;
        sc.waist_inverse = sc.inverse;
        sc.waist_iters = sc.iterations;
        sc.has_waist = true;
      }
    }
    sc.min_gnorm = std::min(sc.min_gnorm, gnorm);

    // Cone-pole descent detector: strictly restricted to sustained zero-volume density poles
    // (preventing false early stops when crossing flat prior saddles into steep likelihood valleys).
    const bool scale_pole =
        (min_diag < 1e-8 && max_diag / std::max(min_diag, 1e-30) > 1e9);
    const bool grad_pole =
        (sc.current.U < sc.start_U - 30.0 && gnorm > 1e4 * std::max(sc.min_gnorm, 1.0));
    if (scale_pole || grad_pole) {
      ++sc.collapse_streak;
    } else {
      sc.collapse_streak = 0;
    }
    if (sc.iterations >= 18 && sc.collapse_streak >= 3) {
      sc.cone_arrested = true;
      sc.finished = true;
      return;
    }
    begin_line_search(sc, false);
  };

  auto handle_ls_exhausted = [&](ScoutState& sc) {
    if (sc.have_best) {
      finish_accepted_step(sc, std::move(sc.best), sc.step);
    } else if (!sc.steepest_retry && !sc.inverse.steps.empty()) {
      begin_line_search(sc, true);
    } else {
      sc.finished = true;
    }
  };

  // 2) Lockstep batched Strong-Wolfe L-BFGS iterations across all active scouts,
  // reserving dedicated budget for Scout 0 so secondary boundary scouts never starve primary convergence.
  const std::size_t start_used = work.used;
  const std::size_t sec_used_cap =
      (lbfgs_eval_cap > 0) ? (start_used + (lbfgs_eval_cap * 3) / 5)
                           : std::numeric_limits<std::size_t>::max();
  const std::size_t scout0_used_cap =
      (lbfgs_eval_cap > 0)
          ? (start_used + std::max<std::size_t>(lbfgs_eval_cap, max_iterations * 6))
          : std::numeric_limits<std::size_t>::max();
  const std::size_t post_lbfgs_reserve = 4 * val_pairs + 2 * std::min<std::size_t>(d, 24) + 32;
  std::size_t lockstep_round = 0;
  while (true) {
    ++lockstep_round;
    if (M > 1 && lockstep_round >= 14 && (lockstep_round % 12 == 0)) {
      // Mid-flight deduplication: retire secondary scouts that have merged into an earlier scout's valley.
      const double merge_tol = 0.08 * std::sqrt(static_cast<double>(d));
      for (std::size_t m = 1; m < M; ++m) {
        if (scouts[m].finished || scouts[m].iterations < 6) continue;
        for (std::size_t k = 0; k < m; ++k) {
          if (scouts[k].iterations < 6) continue;
          double sq = 0.0;
          for (std::size_t j = 0; j < d; ++j) {
            const double du = (scouts[m].current.q[j] - scouts[k].current.q[j]) / units[j];
            sq += du * du;
          }
          if (std::sqrt(sq) < merge_tol && scouts[m].current.U >= scouts[k].current.U - 0.5) {
            scouts[m].finished = true;
            break;
          }
        }
      }
    }
    if (M > 1 && work.used >= sec_used_cap) {
      for (std::size_t m = 1; m < M; ++m) {
        if (!scouts[m].finished) {
          if (scouts[m].have_best) {
            scouts[m].current = scouts[m].best;
            scouts[m].have_best = false;
          }
          scouts[m].finished = true;
        }
      }
    }
    std::vector<std::size_t> active;
    active.reserve(M);
    for (std::size_t m = 0; m < M; ++m) {
      if (!scouts[m].finished) active.push_back(m);
    }
    if (active.empty() || (work.used + active.size() > scout0_used_cap) ||
        !work.available(active.size() + post_lbfgs_reserve)) {
      break;
    }

    const std::size_t na = active.size();
    std::vector<double> batch_q(na * d, 0.0);
    for (std::size_t idx = 0; idx < na; ++idx) {
      const auto& sc = scouts[active[idx]];
      std::memcpy(batch_q.data() + idx * d, sc.trial_q.data(), d * sizeof(double));
    }
    std::vector<double> batch_u(na, NAN), batch_g(na * d, NAN);
    std::vector<std::uint8_t> batch_ok(na, 0);
    work.evaluate_batch(na, batch_q.data(), true, batch_u.data(), batch_g.data(), batch_ok.data());

    for (std::size_t idx = 0; idx < na; ++idx) {
      auto& sc = scouts[active[idx]];
      pilot_detail::Evaluation cand;
      bool valid = (batch_ok[idx] != 0) && std::isfinite(batch_u[idx]);
      if (valid) {
        cand.q = sc.trial_q;
        cand.U = batch_u[idx];
        cand.g.resize(d);
        for (std::size_t j = 0; j < d; ++j) {
          cand.g[j] = batch_g[idx * d + j] * units[j];
          if (!std::isfinite(cand.g[j])) { valid = false; break; }
        }
      }
      const double U = valid ? cand.U : std::numeric_limits<double>::infinity();
      const bool armijo = valid && (U <= sc.current.U + 1e-4 * sc.step * sc.slope);
      if (armijo && (!sc.have_best || U < sc.best.U)) {
        sc.best = cand;
        sc.have_best = true;
      }

      bool accepted = false;
      if (sc.zoom) {
        if (!armijo || U >= sc.low_U) {
          sc.high = sc.step;
        } else {
          const double deriv = pilot_detail::inner(cand.g, sc.direction);
          if (std::abs(deriv) <= -0.9 * sc.slope) {
            finish_accepted_step(sc, std::move(cand), sc.step);
            accepted = true;
          } else {
            if (deriv * (sc.high - sc.low) >= 0.0) sc.high = sc.low;
            sc.low = sc.step;
            sc.low_U = U;
          }
        }
        if (!accepted) sc.step = 0.5 * sc.low + 0.5 * sc.high;
      } else {
        if (!armijo || (sc.trial > 0 && U >= sc.previous_U)) {
          sc.low = sc.previous;
          sc.low_U = sc.previous_U;
          sc.high = sc.step;
          sc.zoom = true;
          sc.step = 0.5 * sc.low + 0.5 * sc.high;
        } else {
          const double deriv = pilot_detail::inner(cand.g, sc.direction);
          if (std::abs(deriv) <= -0.9 * sc.slope || sc.step == sc.maximum) {
            finish_accepted_step(sc, std::move(cand), sc.step);
            accepted = true;
          } else if (deriv >= 0.0) {
            sc.low = sc.step;
            sc.low_U = U;
            sc.high = sc.previous;
            sc.zoom = true;
            sc.step = 0.5 * sc.low + 0.5 * sc.high;
          } else {
            sc.previous = sc.step;
            sc.previous_U = U;
            sc.step = std::min(2.0 * sc.step, sc.maximum);
          }
        }
      }

      if (!accepted && !sc.finished) {
        ++sc.trial;
        if (sc.trial >= 32) {
          handle_ls_exhausted(sc);
        } else {
          for (std::size_t j = 0; j < d; ++j) {
            sc.trial_q[j] = sc.current.q[j] + sc.step * units[j] * sc.direction[j];
          }
          if (sc.trial_q == sc.current.q) {
            handle_ls_exhausted(sc);
          }
        }
      }
    }
  }

  // 3) Build preliminary basis per scout and rank by volume-adjusted Laplace free energy
  // (-U + logdet(sec_B)) rather than raw point energy U, while guaranteeing Scout 0 is retained.
  struct RawBasin {
    std::size_t scout_id = 0;
    Vec q;
    Vec g;
    double U = 0.0;
    double approx_elbo = -std::numeric_limits<double>::infinity();
    std::shared_ptr<const LowRankBasis> sec_B;
    variational_detail::InverseSecants inv;
    std::size_t iterations = 0;
    bool cone_arrested = false;
    bool is_waist_snapshot = false;
    RawBasin(std::size_t d_in, std::size_t h_in) : inv(d_in, h_in) {}
  };

  std::vector<RawBasin> raw_basins;
  raw_basins.reserve(M + 1);
  for (std::size_t m = 0; m < M; ++m) {
    auto& sc = scouts[m];
    if (!sc.finished && sc.have_best && sc.best.U < sc.current.U) {
      sc.current = sc.best;
    }
    RawBasin rb(d, eff_hist);
    rb.scout_id = m;
    rb.iterations = sc.iterations;
    rb.cone_arrested = sc.cone_arrested;
    if (sc.cone_arrested && sc.has_safe) {
      rb.q = sc.safe_eval.q;
      rb.g = sc.safe_eval.g;
      rb.U = sc.safe_eval.U;
      rb.inv = sc.safe_inverse;
    } else {
      rb.q = sc.current.q;
      rb.g = sc.current.g;
      rb.U = sc.current.U;
      rb.inv = sc.inverse;
    }
    try {
      rb.sec_B = rb.inv.factor_desingularized(units, 1e-8);
    } catch (const NumericalError&) {
      rb.sec_B = std::make_shared<LowRankBasis>(units, std::vector<Vec>{}, Vec{});
    }
    double approx_ld = 0.0;
    for (double x : rb.sec_B->diagonal) approx_ld += std::log(std::max(x, 1e-30));
    for (double x : rb.sec_B->multipliers) approx_ld += std::log(std::max(x, 1e-30));
    rb.approx_elbo = -rb.U + approx_ld;
    raw_basins.push_back(std::move(rb));
  }

  // Also include primary scouts' (id < 2) pre-neck waist snapshots ONLY when d >= 64 and the final
  // L-BFGS endpoint exhibits >10^5 funnel scale collapse (e.g. d_27271 phylogenetic variance pole),
  // so regular interior modes (e.g. d_12169, gp_pois_regr, eight_schools_centered) are untouched.
  std::vector<std::size_t> waist_rb_indices;
  if (d >= 64 && d <= 128) {
    for (std::size_t wm = 0; wm < std::min<std::size_t>(M, 2); ++wm) {
      if (!scouts[wm].has_waist) continue;
      double dist_sq = 0.0;
      for (std::size_t j = 0; j < d; ++j) {
        const double du = (scouts[wm].waist_eval.q[j] - raw_basins[wm].q[j]) / units[j];
        dist_sq += du * du;
      }
      if (std::sqrt(dist_sq) > 0.10 * std::sqrt(static_cast<double>(d))) {
        RawBasin w_rb(d, eff_hist);
        w_rb.scout_id = wm;
        w_rb.iterations = scouts[wm].waist_iters;
        w_rb.is_waist_snapshot = true;
        w_rb.q = scouts[wm].waist_eval.q;
        w_rb.g = scouts[wm].waist_eval.g;
        w_rb.U = scouts[wm].waist_eval.U;
        w_rb.inv = scouts[wm].waist_inverse;
        try {
          w_rb.sec_B = w_rb.inv.factor_desingularized(units, 1e-8);
        } catch (const NumericalError&) {
          w_rb.sec_B = std::make_shared<LowRankBasis>(units, std::vector<Vec>{}, Vec{});
        }
        double approx_ld = 0.0;
        for (double x : w_rb.sec_B->diagonal) approx_ld += std::log(std::max(x, 1e-30));
        for (double x : w_rb.sec_B->multipliers) approx_ld += std::log(std::max(x, 1e-30));
        w_rb.approx_elbo = -w_rb.U + approx_ld;
        waist_rb_indices.push_back(raw_basins.size());
        raw_basins.push_back(std::move(w_rb));
      }
    }
  }

  // Put Scout 0 endpoint (and pre-neck waist snapshots if distinct) first so none is discarded
  // before HVP + Gaussian ELBO validation, then sort secondary scouts by approx_elbo (-U + logdet).
  std::vector<std::size_t> b_order;
  b_order.reserve(raw_basins.size());
  if (!raw_basins.empty()) b_order.push_back(0);
  for (std::size_t wi : waist_rb_indices) b_order.push_back(wi);
  std::vector<std::size_t> sec_order;
  for (std::size_t i = 1; i < M; ++i) sec_order.push_back(i);
  std::sort(sec_order.begin(), sec_order.end(), [&](std::size_t a, std::size_t b) {
    if (std::abs(raw_basins[a].approx_elbo - raw_basins[b].approx_elbo) > 1e-9) {
      return raw_basins[a].approx_elbo > raw_basins[b].approx_elbo;
    }
    return raw_basins[a].scout_id < raw_basins[b].scout_id;
  });
  b_order.insert(b_order.end(), sec_order.begin(), sec_order.end());

  // 4) Deterministic Mahalanobis + midpoint-barrier mode deduplication.
  const std::size_t max_unique_basins = (d <= 16) ? 8 : 4;
  std::vector<std::size_t> unique_idx;
  for (std::size_t idx : b_order) {
    const auto& cand = raw_basins[idx];
    if (cand.is_waist_snapshot) {
      unique_idx.push_back(idx);
      continue;
    }
    bool duplicate = false;
    for (std::size_t kept_i : unique_idx) {
      const auto& kept = raw_basins[kept_i];
      if (kept.is_waist_snapshot) continue;
      Vec diff(d);
      double euclid_sq = 0.0;
      for (std::size_t j = 0; j < d; ++j) {
        diff[j] = cand.q[j] - kept.q[j];
        const double du = diff[j] / units[j];
        euclid_sq += du * du;
      }
      if (std::sqrt(euclid_sq) < 0.05 * std::sqrt(static_cast<double>(d))) {
        if (cand.approx_elbo > kept.approx_elbo + 0.5 && cand.U < kept.U) {
          raw_basins[kept_i].q = cand.q;
          raw_basins[kept_i].g = cand.g;
          raw_basins[kept_i].U = cand.U;
          raw_basins[kept_i].sec_B = cand.sec_B;
          raw_basins[kept_i].inv = cand.inv;
          raw_basins[kept_i].approx_elbo = cand.approx_elbo;
          raw_basins[kept_i].iterations = std::max(kept.iterations, cand.iterations);
        }
        duplicate = true;
        break;
      }
      double mah = std::numeric_limits<double>::infinity();
      try {
        const Vec z1 = kept.sec_B->apply(diff, false, true);
        const Vec z2 = cand.sec_B->apply(diff, false, true);
        mah = std::min(std::sqrt(dot(z1, z1)), std::sqrt(dot(z2, z2)));
      } catch (const NumericalError&) {}
      // Always check the 1-point midpoint energy barrier for d <= 64 (or when mah < 1.85):
      // collapses multiple scouts along the same unimodal funnel in 1 eval instead of 84 HVP+holdout evals.
      if (mah < 1.85 || (d <= 64 && work.available(2))) {
        if (work.available(1)) {
          Vec mid(d);
          for (std::size_t j = 0; j < d; ++j) mid[j] = 0.5 * (cand.q[j] + kept.q[j]);
          double u_mid = NAN;
          std::uint8_t ok_mid = 0;
          work.evaluate_batch(1, mid.data(), false, &u_mid, nullptr, &ok_mid);
          if (ok_mid && std::isfinite(u_mid) && u_mid <= std::max(cand.U, kept.U) + 0.75) {
            if (cand.approx_elbo > kept.approx_elbo + 1.0 && cand.U < kept.U - 0.5) {
              raw_basins[kept_i].q = cand.q;
              raw_basins[kept_i].g = cand.g;
              raw_basins[kept_i].U = cand.U;
              raw_basins[kept_i].sec_B = cand.sec_B;
              raw_basins[kept_i].inv = cand.inv;
              raw_basins[kept_i].approx_elbo = cand.approx_elbo;
              raw_basins[kept_i].iterations = std::max(kept.iterations, cand.iterations);
            }
            duplicate = true;
            break;
          }
        } else if (mah < 1.85) {
          duplicate = true;
          break;
        }
      }
    }
    if (!duplicate) {
      unique_idx.push_back(idx);
      if (unique_idx.size() >= max_unique_basins) break;
    }
  }

  // 5) Curvature-calibrate and validate each distinct basin via spectral-floored batch HVP,
  // ranking strictly by held-out Gaussian ELBO (ev.mean, which includes logdet).
  struct ValidatedBasin {
    LocalizedStart loc;
    std::size_t rb_idx = 0;
    std::shared_ptr<const LowRankBasis> hvp_B;
  };
  std::vector<ValidatedBasin> v_basins;
  for (std::size_t pos = 0; pos < unique_idx.size(); ++pos) {
    auto& rb = raw_basins[unique_idx[pos]];
    LocalizedStart loc;
    loc.iterations = rb.iterations;
    loc.path_index = rb.scout_id;
    loc.cone_arrested = rb.cone_arrested;

    auto hvp_B = calibrate_mode_curvature_batch(
        work, rb.q, rb.sec_B, units, max_rank, splitmix64_seed(scout_seed, 200 + rb.scout_id));

    std::vector<std::pair<Vec, std::shared_ptr<const LowRankBasis>>> cands;
    if (hvp_B) {
      cands.emplace_back(rb.q, hvp_B);
      if (!rb.cone_arrested && rb.g.size() == d) {
        try {
          Vec raw_g(d);
          for (std::size_t j = 0; j < d; ++j) raw_g[j] = rb.g[j] / units[j];
          const Vec gw = hvp_B->apply(raw_g, true);
          const double gw_nrm = std::sqrt(dot(gw, gw));
          if (std::isfinite(gw_nrm) && gw_nrm > 1e-8 && gw_nrm < 3.0) {
            const Vec dq = hvp_B->apply(gw, false);
            Vec q_newt(d);
            for (std::size_t j = 0; j < d; ++j) q_newt[j] = rb.q[j] - dq[j];
            cands.emplace_back(std::move(q_newt), hvp_B);
          }
        } catch (const NumericalError&) {}
      }
    }
    if (rb.sec_B && rb.sec_B != hvp_B) {
      cands.emplace_back(rb.q, rb.sec_B);
      if (!rb.cone_arrested) {
        try {
          Vec shifted = rb.q;
          const Vec delta = rb.inv.apply(rb.g);
          for (std::size_t j = 0; j < d; ++j) shifted[j] -= units[j] * delta[j];
          cands.emplace_back(std::move(shifted), rb.sec_B);
        } catch (const NumericalError&) {}
      }
    }
    if (rb.scout_id == 0) {
      cands.emplace_back(cand_starts[chosen_rows[0]],
                         std::make_shared<LowRankBasis>(units, std::vector<Vec>{}, Vec{}));
    }

    for (auto& c_pair : cands) {
      if (!work.available(2 * val_pairs)) break;
      try {
        auto ev = batch_gaussian_evidence(work, c_pair.first, c_pair.second, val_pairs, val_seed, nullptr, false);
        if (!ev.invalid && (!loc.valid || ev.mean > loc.ev.mean)) {
          loc.mean = std::move(c_pair.first);
          loc.basis = std::move(c_pair.second);
          loc.ev = ev;
          loc.valid = true;
        }
      } catch (const variational_detail::BudgetExhausted&) {
        break;
      } catch (const NumericalError&) {}
    }

    if (!loc.valid) {
      loc.mean = rb.q;
      loc.basis = hvp_B ? hvp_B : rb.sec_B;
      try {
        if (rb.scout_id == 0 && !work.available(2 * val_pairs + 4)) {
          BudgetBatchTarget emerg_work(work.underlying(), 18 * 2 * val_pairs + 64);
          loc.ev = ensure_valid_batch_gaussian(emerg_work, loc.mean, loc.basis, val_pairs, val_seed, nullptr, false);
          work.used += emerg_work.used;
        } else if (work.available(2 * val_pairs + 4)) {
          loc.ev = ensure_valid_batch_gaussian(work, loc.mean, loc.basis, val_pairs, val_seed, nullptr, false);
        }
        loc.valid = !loc.ev.invalid;
        if (!loc.valid && rb.scout_id == 0) {
          Vec iso_d = units;
          for (int sh = 0; sh < 12 && !loc.valid; ++sh) {
            for (double& x : iso_d) x *= 0.25;
            auto iso_B = std::make_shared<LowRankBasis>(iso_d, std::vector<Vec>{}, Vec{});
            auto ev_iso = batch_gaussian_evidence(work.underlying(), rb.q, iso_B, val_pairs, val_seed, nullptr, false);
            work.used += 2 * val_pairs;
            if (!ev_iso.invalid) {
              loc.mean = rb.q;
              loc.basis = std::move(iso_B);
              loc.ev = ev_iso;
              loc.valid = true;
            }
          }
        }
      } catch (const variational_detail::BudgetExhausted&) {
      } catch (const NumericalError&) {}
    }

    if (loc.valid && loc.basis) {
      v_basins.push_back(ValidatedBasin{std::move(loc), unique_idx[pos], std::move(hvp_B)});
    }
  }

  std::sort(v_basins.begin(), v_basins.end(), [](const ValidatedBasin& a, const ValidatedBasin& b) {
    if (std::abs(a.loc.ev.mean - b.loc.ev.mean) > 1e-9) return a.loc.ev.mean > b.loc.ev.mean;
    return a.loc.path_index < b.loc.path_index;
  });

  // 6) Damped HVP Newton polish and post-HVP funnel pole rescue on the winning highest-ELBO basin.
  if (!v_basins.empty()) {
    auto& top_vb = v_basins[0];
    auto& loc = top_vb.loc;
    auto& rb = raw_basins[top_vb.rb_idx];
    auto hvp_B = top_vb.hvp_B ? top_vb.hvp_B : loc.basis;

    if (!rb.cone_arrested && hvp_B && rb.g.size() == d) {
      Vec pol_q = rb.q;
      Vec pol_g = rb.g;
      double pol_U = rb.U;
      bool any_pol_moved = false;
      for (int n_step = 0; n_step < 2 && work.available(4 + 2 * val_pairs); ++n_step) {
        bool moved = false;
        double drop_u = 0.0;
        try {
          Vec raw_g(d);
          for (std::size_t j = 0; j < d; ++j) raw_g[j] = pol_g[j] / units[j];
          const Vec gw = hvp_B->apply(raw_g, true);
          const double gw_nrm = std::sqrt(dot(gw, gw));
          if (std::isfinite(gw_nrm) && gw_nrm > 1e-4) {
            const Vec dq = hvp_B->apply(gw, false);
            const double alphas[4] = {1.0, 0.5, 0.25, 0.1};
            std::vector<double> n_q(4 * d, 0.0), n_u(4, NAN), n_g(4 * d, NAN);
            std::vector<std::uint8_t> n_ok(4, 0);
            for (std::size_t a_i = 0; a_i < 4; ++a_i) {
              for (std::size_t j = 0; j < d; ++j) {
                n_q[a_i * d + j] = pol_q[j] - alphas[a_i] * dq[j];
              }
            }
            work.evaluate_batch(4, n_q.data(), true, n_u.data(), n_g.data(), n_ok.data());
            std::size_t best_a = 4;
            double best_nu = pol_U;
            for (std::size_t a_i = 0; a_i < 4; ++a_i) {
              if (n_ok[a_i] && std::isfinite(n_u[a_i]) && n_u[a_i] < best_nu - 1e-7) {
                best_nu = n_u[a_i];
                best_a = a_i;
              }
            }
            if (best_a < 4) {
              drop_u = pol_U - best_nu;
              pol_U = best_nu;
              pol_q.assign(n_q.begin() + best_a * d, n_q.begin() + (best_a + 1) * d);
              for (std::size_t j = 0; j < d; ++j) {
                pol_g[j] = n_g[best_a * d + j] * units[j];
              }
              moved = true;
              any_pol_moved = true;
            }
          }
        } catch (const NumericalError&) {}
        if (!moved) break;
        if (drop_u > 0.25 && d <= 64 && work.available(2 * std::min<std::size_t>(d, 24) + 2 * val_pairs)) {
          auto hvp2 = calibrate_mode_curvature_batch(
              work, pol_q, hvp_B, units, max_rank, splitmix64_seed(scout_seed, 260 + static_cast<std::size_t>(n_step)));
          if (hvp2) hvp_B = std::move(hvp2);
        } else {
          break;
        }
      }
      if (any_pol_moved && work.available(2 * val_pairs)) {
        try {
          auto pol_ev = batch_gaussian_evidence(work, pol_q, hvp_B, val_pairs, val_seed, nullptr, false);
          if (!pol_ev.invalid && pol_ev.mean > loc.ev.mean) {
            loc.mean = std::move(pol_q);
            loc.basis = std::move(hvp_B);
            loc.ev = pol_ev;
          }
        } catch (const variational_detail::BudgetExhausted&) {
        } catch (const NumericalError&) {}
      }
    }

    if (loc.valid && d <= 64 && work.available(1024)) {
      const Vec msd = loc.basis->marginal_scales();
      double min_s = std::numeric_limits<double>::infinity(), max_s = 0.0;
      for (double s : msd) {
        min_s = std::min(min_s, s);
        max_s = std::max(max_s, s);
      }
      const double med_s = std::max(1e-3, median_of(msd));
      if (loc.cone_arrested ||
          (min_s < 1e-5 * med_s && max_s / std::max(min_s, 1e-30) > 1e6 && loc.ev.log_ratio_sd > 2.5)) {
        Vec fe_mean = (scouts[rb.scout_id].has_safe && min_s < 1e-5 * med_s)
            ? scouts[rb.scout_id].safe_eval.q
            : loc.mean;
        Vec fe_diag = msd;
        for (double& s : fe_diag) s = std::clamp(std::max(s, 0.1 * med_s), 1e-3, 50.0);
        std::shared_ptr<const LowRankBasis> fe_B =
            std::make_shared<LowRankBasis>(std::move(fe_diag), std::vector<Vec>{}, Vec{});
        BudgetBatchTarget fe_work(work, 768);
        if (run_batch_gaussian_free_energy(
                fe_work, fe_mean, fe_B, 22, 16, splitmix64_seed(scout_seed, 300 + rb.scout_id), max_rank)) {
          try {
            auto fe_ev = batch_gaussian_evidence(work, fe_mean, fe_B, val_pairs, val_seed, nullptr, false);
            if (!fe_ev.invalid && fe_ev.mean > loc.ev.mean + 0.5) {
              loc.mean = std::move(fe_mean);
              loc.basis = std::move(fe_B);
              loc.ev = fe_ev;
            }
          } catch (const variational_detail::BudgetExhausted&) {
          } catch (const NumericalError&) {}
        }
      }
    }
  }

  std::vector<LocalizedStart> results;
  results.reserve(v_basins.size());
  for (auto& vb : v_basins) results.push_back(std::move(vb.loc));
  std::sort(results.begin(), results.end(), [](const LocalizedStart& a, const LocalizedStart& b) {
    if (std::abs(a.ev.mean - b.ev.mean) > 1e-9) return a.ev.mean > b.ev.mean;
    return a.path_index < b.path_index;
  });
  return results;
}

}  // namespace stein_detail

// First-order O(d*r) instrumental-variable Stein low-rank + diagonal VI with
// multi-chart singularity resolution, projective blow-up, and normal-crossing SAS warps.
inline SteinViResult fit_stein_vi(const BatchTarget& target, const Vec& initial,
                                  const Vec& units, RNG& random,
                                  SteinViOptions options = {}) {
  const std::size_t d = target.dimension();
  require(d > 0 && initial.size() == d && units.size() == d, "stein_vi dimension mismatch");
  finite(initial, "stein_vi initial position");
  finite(units, "stein_vi coordinate units");
  for (double u : units) require(u > 0.0, "stein_vi coordinate units must be positive");

  const std::size_t rank = std::clamp<std::size_t>(options.rank, 1, std::min<std::size_t>(d, 128));
  const std::size_t val_pairs = std::clamp<std::size_t>(options.holdout_pairs, 8, 256);
  const std::uint64_t val_seed = random.seed64();
  const std::uint64_t stein_seed = random.seed64();
  const std::uint64_t dir_seed = random.seed64();
  const std::uint64_t trans_seed = random.seed64();
  const std::uint64_t trans_val_seed = random.seed64();
  const std::uint64_t audit_seed = random.seed64();
  const std::uint64_t start_seed = random.seed64();
  const std::uint64_t scout_seed = stein_detail::splitmix64_seed(val_seed ^ stein_seed, 777);

  SteinViResult out;
  if (options.transport_mode == 0) {
    out.mean = initial;
    out.basis = std::make_shared<LowRankBasis>(Vec(d, 1.0), std::vector<Vec>{}, Vec{});
    out.map = std::make_shared<LowRankTransport>(
        initial, out.basis, std::vector<Vec>{}, transport_detail::identity_parameters(0));
    out.marginal_scales.assign(d, 1.0);
    out.conditional_scales.assign(d, 1.0);
    out.gaussian_score_residual_ms.assign(d, 0.0);
    out.transport_score_residual_ms.assign(d, 0.0);
    out.z_start.assign(d, 0.0);
    out.q_start = initial;
    out.selected_kind = "none";
    out.termination_reason = "transport_none";
    return out;
  }

  stein_detail::BudgetBatchTarget work(target, std::max<std::size_t>(512, options.fit_budget));
  const std::size_t lbfgs_ls_cap =
      std::min<std::size_t>((d >= 256) ? 1800 : 3000,
                            std::max<std::size_t>(512, (options.fit_budget * 7) / 20));

  // 1. Multi-chart parallel scouts + cone-pole guard + spectral-floored batch HVP curvature.
  auto loc_basins = stein_detail::localize_multiscout_lbfgs_batch(
      work, initial, units, options.lbfgs_iterations, options.lbfgs_history,
      std::min<std::size_t>(16, val_pairs), rank, scout_seed, val_seed,
      options.preserve_basin, lbfgs_ls_cap);

  if (loc_basins.empty()) {
    stein_detail::BudgetBatchTarget fb_work(target, std::max<std::size_t>(512, options.fit_budget / 2));
    auto single = stein_detail::localize_lbfgs_path(
        fb_work, initial, units, options.lbfgs_iterations, options.lbfgs_history,
        std::min<std::size_t>(16, val_pairs), val_seed);
    if (!single.valid && (initial != Vec(d, 0.0))) {
      single = stein_detail::localize_lbfgs_path(
          fb_work, Vec(d, 0.0), units, options.lbfgs_iterations, options.lbfgs_history,
          std::min<std::size_t>(16, val_pairs), val_seed);
      single.path_index = 1;
    }
    work.used += fb_work.used;
    if (single.valid && single.basis) loc_basins.push_back(std::move(single));
  }
  if (loc_basins.empty() || !loc_basins[0].valid || !loc_basins[0].basis) {
    throw NumericalError("stein_vi failed to locate a finite initial Gaussian neighborhood");
  }

  out.selected_path = loc_basins[0].path_index;
  out.mean = std::move(loc_basins[0].mean);
  out.basis = std::move(loc_basins[0].basis);
  out.lbfgs_iterations = loc_basins[0].iterations;

  // Evaluate initial validation evidence on full val_pairs (ELBO-only; gradients not needed during Stein passes).
  TransportEvidence curr_val = stein_detail::ensure_valid_batch_gaussian(
      target, out.mean, out.basis, val_pairs, val_seed, nullptr, false);
  if (curr_val.invalid) {
    throw NumericalError("stein_vi initial Gaussian failed held-out validation");
  }

  // 2. First-order O(d*r) Stein-IV low-rank + diagonal passes.
  RNG stein_rng(stein_seed);
  constexpr double kAlpha = 0.8;
  constexpr double kBeta = 0.6;

  for (std::size_t pass = 0; pass < options.stein_passes; ++pass) {
    if (curr_val.log_ratio_sd < 3e-3 && std::abs(curr_val.mean) < 1e9) {
      break;
    }

    const bool direct_dense = (d <= 64 && d <= rank);
    const std::size_t K_pairs = direct_dense
        ? std::max<std::size_t>(48, 4 * d)
        : std::max<std::size_t>(48, 2 * std::min<std::size_t>(rank, 48) + 16);
    if (!work.available(2 * K_pairs + 2 * val_pairs)) {
      out.fitting_budget_exhausted = true;
      break;
    }

    std::vector<Vec> Z_raw(K_pairs, Vec(d));
    std::vector<Vec> U_raw(K_pairs, Vec(d));
    for (std::size_t k = 0; k < K_pairs; ++k) {
      for (std::size_t j = 0; j < d; ++j) {
        const double z = stein_rng.normal();
        const double e = stein_rng.normal();
        Z_raw[k][j] = z;
        U_raw[k][j] = kAlpha * z + kBeta * e;
      }
    }

    double probe_scale = 1.0;
    std::vector<Vec> Z_pos, U_pos, Y_pos;
    Vec s_mean(d, 0.0);

    for (int shrink_try = 0; shrink_try < 2; ++shrink_try) {
      if (!work.available(2 * K_pairs)) { out.fitting_budget_exhausted = true; break; }
      std::vector<double> q_batch(2 * K_pairs * d);
      for (std::size_t k = 0; k < K_pairs; ++k) {
        Vec u_scaled(d);
        for (std::size_t j = 0; j < d; ++j) u_scaled[j] = probe_scale * U_raw[k][j];
        const Vec off = out.basis->apply(u_scaled);
        for (std::size_t j = 0; j < d; ++j) {
          q_batch[(2 * k) * d + j] = out.mean[j] + off[j];
          q_batch[(2 * k + 1) * d + j] = out.mean[j] - off[j];
        }
      }

      std::vector<double> u_eval(2 * K_pairs, NAN);
      std::vector<double> g_eval(2 * K_pairs * d, NAN);
      std::vector<std::uint8_t> ok_eval(2 * K_pairs, 0);
      work.evaluate_batch(2 * K_pairs, q_batch.data(), true,
                          u_eval.data(), g_eval.data(), ok_eval.data());

      Z_pos.clear();
      U_pos.clear();
      Y_pos.clear();
      std::fill(s_mean.begin(), s_mean.end(), 0.0);
      Vec g_p(d), g_n(d);

      for (std::size_t k = 0; k < K_pairs; ++k) {
        if (!ok_eval[2 * k] || !ok_eval[2 * k + 1]) continue;
        std::memcpy(g_p.data(), g_eval.data() + (2 * k) * d, d * sizeof(double));
        std::memcpy(g_n.data(), g_eval.data() + (2 * k + 1) * d, d * sizeof(double));
        // Score s = -B0^T grad_U.
        Vec s_p = out.basis->apply(g_p, true);
        Vec s_n = out.basis->apply(g_n, true);
        Vec u_k(d), y_k(d);
        for (std::size_t j = 0; j < d; ++j) {
          s_p[j] = -s_p[j];
          s_n[j] = -s_n[j];
          s_mean[j] += 0.5 * (s_p[j] + s_n[j]);
          u_k[j] = probe_scale * U_raw[k][j];
          // s(u) = a - P_w u => -0.5 * (s(+u) - s(-u)) = P_w u.
          y_k[j] = -0.5 * (s_p[j] - s_n[j]);
        }
        Z_pos.push_back(Z_raw[k]);
        U_pos.push_back(std::move(u_k));
        Y_pos.push_back(std::move(y_k));
      }

      const std::size_t min_needed = direct_dense
          ? (d + 4)
          : std::max<std::size_t>(14, std::min<std::size_t>(rank, 16) + 6);
      if (Z_pos.size() >= min_needed) {
        const double inv_v = 1.0 / static_cast<double>(Z_pos.size());
        for (double& sv : s_mean) sv *= inv_v;
        break;
      }
      probe_scale *= 0.5;
    }

    SteinPassRecord rec;
    rec.pass = pass + 1;
    rec.valid_pairs = Z_pos.size();
    if (out.fitting_budget_exhausted || Z_pos.size() < 8) {
      out.passes.push_back(rec);
      break;
    }

    const std::size_t Kv = Z_pos.size();
    // Factor P_w ≈ Lam^{1/2} [I + Q_p diag(mu_p - 1) Q_p^T] Lam^{1/2}
    // so for any damping gamma in (0, 1], P_{w,gamma} = (1 - gamma) I + gamma P_w
    // can be inverted and composed cleanly.
    Vec lam_pol(d, 1.0);
    std::vector<Vec> Q_p;
    Vec mu_p;
    bool factor_ok = false;

    if (direct_dense && Kv >= d + 4) {
      Vec G_zu(d * d, 0.0), G_zy(d * d, 0.0), P_raw;
      for (std::size_t k = 0; k < Kv; ++k) {
        for (std::size_t i = 0; i < d; ++i) {
          const double zi = Z_pos[k][i];
          for (std::size_t j = 0; j < d; ++j) {
            G_zu[i * d + j] += zi * U_pos[k][j];
            G_zy[i * d + j] += zi * Y_pos[k][j];
          }
        }
      }
      if (stein_detail::solve_linear_system(std::move(G_zu), std::move(G_zy), d, d, P_raw)) {
        Vec P_sym(d * d, 0.0);
        for (std::size_t i = 0; i < d; ++i) {
          for (std::size_t j = 0; j <= i; ++j) {
            P_sym[i * d + j] = P_sym[j * d + i] = 0.5 * (P_raw[i * d + j] + P_raw[j * d + i]);
          }
        }
        Vec evals, evecs;
        pilot_detail::symmetric_eigen(std::move(P_sym), d, evals, evecs);
        lam_pol.assign(d, 1.0);
        if (d == 1) {
          lam_pol[0] = std::clamp(std::isfinite(evals[0]) && evals[0] > 0.0 ? evals[0] : 1.0, 0.04, 64.0);
          factor_ok = true;
          rec.subspace_rank = 0;
        } else {
          std::vector<Vec> raw_dirs(d, Vec(d, 0.0));
          mu_p.resize(d);
          for (std::size_t k = 0; k < d; ++k) {
            mu_p[k] = std::clamp(std::isfinite(evals[k]) && evals[k] > 0.0 ? evals[k] : 1.0, 0.04, 64.0);
            for (std::size_t j = 0; j < d; ++j) raw_dirs[k][j] = evecs[j * d + k];
          }
          Q_p = stein_detail::orthonormalize_columns(raw_dirs, d, 1e-10);
          if (Q_p.size() == d) {
            rec.subspace_rank = d;
            factor_ok = true;
          }
        }
      }
    }

    if (!factor_ok) {
      // Scalable O(d*r) Subspace + Diagonal Stein-IV solver (zero d x d matrices).
      Vec rms_y(d, 0.0), den_full(d, 0.0), num_full(d, 0.0);
      for (std::size_t k = 0; k < Kv; ++k) {
        for (std::size_t j = 0; j < d; ++j) {
          rms_y[j] += Y_pos[k][j] * Y_pos[k][j];
          den_full[j] += Z_pos[k][j] * U_pos[k][j];
          num_full[j] += Z_pos[k][j] * Y_pos[k][j];
        }
      }
      Vec lam(d, 1.0);
      for (std::size_t j = 0; j < d; ++j) {
        rms_y[j] = std::sqrt(std::max(rms_y[j] / static_cast<double>(Kv), 1e-24));
        const double raw_l = num_full[j] / std::max(den_full[j], 1e-8);
        lam[j] = std::clamp(std::isfinite(raw_l) ? raw_l : rms_y[j],
                            0.15 * rms_y[j], 4.0 * rms_y[j]);
      }

      const std::size_t max_sub_k = (Kv > 12) ? std::min(rank, Kv - 10) : 0;
      for (std::size_t it = 0; it < 12 && max_sub_k > 0; ++it) {
        Vec inv_s(d);
        for (std::size_t j = 0; j < d; ++j) inv_s[j] = 1.0 / std::sqrt(lam[j]);
        std::vector<Vec> R_sc(Kv, Vec(d));
        for (std::size_t k = 0; k < Kv; ++k) {
          for (std::size_t j = 0; j < d; ++j) {
            R_sc[k][j] = (Y_pos[k][j] - lam[j] * U_pos[k][j]) * inv_s[j];
          }
        }
        Vec G_k(Kv * Kv, 0.0), ev_k, evec_k;
        for (std::size_t k1 = 0; k1 < Kv; ++k1) {
          for (std::size_t k2 = 0; k2 <= k1; ++k2) {
            G_k[k1 * Kv + k2] = G_k[k2 * Kv + k1] = pilot_detail::inner(R_sc[k1], R_sc[k2]);
          }
        }
        pilot_detail::symmetric_eigen(std::move(G_k), Kv, ev_k, evec_k);
        const double med_ev = std::max(stein_detail::median_of(ev_k), 1e-24);
        std::vector<std::size_t> ord_k(Kv);
        std::iota(ord_k.begin(), ord_k.end(), 0);
        std::sort(ord_k.begin(), ord_k.end(), [&](std::size_t a, std::size_t b) {
          return ev_k[a] > ev_k[b];
        });
        std::vector<Vec> Qk_cols;
        for (std::size_t idx = 0; idx < max_sub_k; ++idx) {
          const std::size_t col = ord_k[idx];
          if (!(ev_k[col] > 1.8 * med_ev)) break;
          Vec qcol(Kv);
          for (std::size_t k = 0; k < Kv; ++k) qcol[k] = evec_k[k * Kv + col];
          Qk_cols.push_back(std::move(qcol));
        }
        if (Qk_cols.empty()) break;

        // Project Z_pos, U_pos, Y_pos onto orthogonal complement of Qk_cols in R^{Kv}.
        std::vector<Vec> Up = U_pos, Zp = Z_pos, Yp = Y_pos;
        for (const auto& qk : Qk_cols) {
          Vec pu(d, 0.0), pz(d, 0.0), py(d, 0.0);
          for (std::size_t k = 0; k < Kv; ++k) {
            const double w = qk[k];
            for (std::size_t j = 0; j < d; ++j) {
              pu[j] += w * Up[k][j];
              pz[j] += w * Zp[k][j];
              py[j] += w * Yp[k][j];
            }
          }
          for (std::size_t k = 0; k < Kv; ++k) {
            const double w = qk[k];
            for (std::size_t j = 0; j < d; ++j) {
              Up[k][j] -= w * pu[j];
              Zp[k][j] -= w * pz[j];
              Yp[k][j] -= w * py[j];
            }
          }
        }
        const double min_den = 0.15 * probe_scale * static_cast<double>(Kv);
        for (std::size_t j = 0; j < d; ++j) {
          double den = 0.0, num = 0.0;
          for (std::size_t k = 0; k < Kv; ++k) {
            den += Zp[k][j] * Up[k][j];
            num += Zp[k][j] * Yp[k][j];
          }
          if (den > min_den && std::isfinite(num / den)) {
            lam[j] = std::clamp(num / den, 0.02 * rms_y[j], 4.0 * rms_y[j]);
          }
        }
      }

      // Extract orthonormal subspace V_corr in correlation-scaled coordinates.
      Vec inv_s(d), sqrt_lam(d);
      for (std::size_t j = 0; j < d; ++j) {
        sqrt_lam[j] = std::sqrt(lam[j]);
        inv_s[j] = 1.0 / sqrt_lam[j];
      }
      std::vector<Vec> R_sc(Kv, Vec(d));
      for (std::size_t k = 0; k < Kv; ++k) {
        for (std::size_t j = 0; j < d; ++j) R_sc[k][j] = (Y_pos[k][j] - lam[j] * U_pos[k][j]) * inv_s[j];
      }
      Vec G_k(Kv * Kv, 0.0), ev_k, evec_k;
      for (std::size_t k1 = 0; k1 < Kv; ++k1) {
        for (std::size_t k2 = 0; k2 <= k1; ++k2) {
          G_k[k1 * Kv + k2] = G_k[k2 * Kv + k1] = pilot_detail::inner(R_sc[k1], R_sc[k2]);
        }
      }
      pilot_detail::symmetric_eigen(std::move(G_k), Kv, ev_k, evec_k);
      std::vector<std::size_t> ord_k(Kv);
      std::iota(ord_k.begin(), ord_k.end(), 0);
      std::sort(ord_k.begin(), ord_k.end(), [&](std::size_t a, std::size_t b) {
        return ev_k[a] > ev_k[b];
      });
      const std::size_t med_idx = Kv / 2;
      Vec ev_copy = ev_k;
      const double med_ev_final = std::max(stein_detail::median_of(std::move(ev_copy)), 1e-24);
      const std::size_t want_r = (Kv > 6) ? std::min<std::size_t>({rank, Kv / 2, (d + 1) / 2}) : 0;
      std::vector<Vec> V_raw;
      for (std::size_t idx = 0; idx < want_r; ++idx) {
        const std::size_t col = ord_k[idx];
        if (!(ev_k[col] > 1e-20)) break;
        if (idx >= 6 && !(ev_k[col] > 1.6 * med_ev_final)) break;
        Vec v(d, 0.0);
        for (std::size_t k = 0; k < Kv; ++k) {
          const double w = evec_k[k * Kv + col];
          for (std::size_t j = 0; j < d; ++j) v[j] += R_sc[k][j] * w;
        }
        V_raw.push_back(std::move(v));
      }
      (void)med_idx;
      std::vector<Vec> V_corr = stein_detail::orthonormalize_columns(V_raw, d, 1e-10);
      lam_pol = lam;

      if (!V_corr.empty() && work.available(2 * std::max<std::size_t>(24, 3 * V_corr.size()) + 2 * val_pairs)) {
        const std::size_t r_eff = V_corr.size();
        const std::size_t K_sub = std::max<std::size_t>(24, 3 * r_eff);
        std::vector<Vec> Z_sub(K_sub, Vec(r_eff)), A_sub(K_sub, Vec(r_eff));
        std::vector<double> q_sub_batch(2 * K_sub * d, 0.0);
        for (std::size_t k = 0; k < K_sub; ++k) {
          Vec u_sub(d, 0.0);
          for (std::size_t i = 0; i < r_eff; ++i) {
            const double z = stein_rng.normal();
            const double e = stein_rng.normal();
            Z_sub[k][i] = z;
            A_sub[k][i] = probe_scale * (kAlpha * z + kBeta * e);
            const double ai = A_sub[k][i];
            for (std::size_t j = 0; j < d; ++j) u_sub[j] += ai * V_corr[i][j];
          }
          for (std::size_t j = 0; j < d; ++j) u_sub[j] *= inv_s[j];
          const Vec off = out.basis->apply(u_sub);
          for (std::size_t j = 0; j < d; ++j) {
            q_sub_batch[(2 * k) * d + j] = out.mean[j] + off[j];
            q_sub_batch[(2 * k + 1) * d + j] = out.mean[j] - off[j];
          }
        }

        std::vector<double> u_sub_eval(2 * K_sub, NAN);
        std::vector<double> g_sub_eval(2 * K_sub * d, NAN);
        std::vector<std::uint8_t> ok_sub(2 * K_sub, 0);
        work.evaluate_batch(2 * K_sub, q_sub_batch.data(), true,
                            u_sub_eval.data(), g_sub_eval.data(), ok_sub.data());

        Vec G_za(r_eff * r_eff, 0.0), G_zy(r_eff * r_eff, 0.0);
        std::size_t sub_valid = 0;
        Vec gp(d), gn(d);
        for (std::size_t k = 0; k < K_sub; ++k) {
          if (!ok_sub[2 * k] || !ok_sub[2 * k + 1]) continue;
          ++sub_valid;
          std::memcpy(gp.data(), g_sub_eval.data() + (2 * k) * d, d * sizeof(double));
          std::memcpy(gn.data(), g_sub_eval.data() + (2 * k + 1) * d, d * sizeof(double));
          Vec sp = out.basis->apply(gp, true);
          Vec sn = out.basis->apply(gn, true);
          Vec y_scaled(d);
          for (std::size_t j = 0; j < d; ++j) y_scaled[j] = 0.5 * (sp[j] - sn[j]) * inv_s[j];
          Vec y_proj(r_eff, 0.0);
          for (std::size_t i = 0; i < r_eff; ++i) y_proj[i] = dot(V_corr[i], y_scaled);
          for (std::size_t i = 0; i < r_eff; ++i) {
            const double zi = Z_sub[k][i];
            for (std::size_t j = 0; j < r_eff; ++j) {
              G_za[i * r_eff + j] += zi * A_sub[k][j];
              G_zy[i * r_eff + j] += zi * y_proj[j];
            }
          }
        }

        Vec P_sub_raw;
        if (sub_valid >= r_eff + 2 &&
            stein_detail::solve_linear_system(std::move(G_za), std::move(G_zy), r_eff, r_eff, P_sub_raw)) {
          Vec Delta_sub(r_eff * r_eff, 0.0);
          for (std::size_t i = 0; i < r_eff; ++i) {
            for (std::size_t j = 0; j <= i; ++j) {
              const double p_ij = 0.5 * (P_sub_raw[i * r_eff + j] + P_sub_raw[j * r_eff + i]);
              Delta_sub[i * r_eff + j] = Delta_sub[j * r_eff + i] = p_ij - (i == j ? 1.0 : 0.0);
            }
          }
          // Polish diagonal lam by subtracting the measured rank-r_eff action on (U_pos, Y_pos).
          Vec pol_num(d, 0.0);
          for (std::size_t k = 0; k < Kv; ++k) {
            Vec u_sc(d);
            for (std::size_t j = 0; j < d; ++j) u_sc[j] = U_pos[k][j] * sqrt_lam[j];
            Vec u_v(r_eff, 0.0), d_uv(r_eff, 0.0);
            for (std::size_t i = 0; i < r_eff; ++i) u_v[i] = dot(V_corr[i], u_sc);
            for (std::size_t i = 0; i < r_eff; ++i) {
              double s = 0.0;
              for (std::size_t l = 0; l < r_eff; ++l) s += Delta_sub[i * r_eff + l] * u_v[l];
              d_uv[i] = s;
            }
            Vec off_row(d, 0.0);
            for (std::size_t i = 0; i < r_eff; ++i) {
              const double c = d_uv[i];
              for (std::size_t j = 0; j < d; ++j) off_row[j] += c * V_corr[i][j];
            }
            for (std::size_t j = 0; j < d; ++j) {
              const double y_res = Y_pos[k][j] - off_row[j] * sqrt_lam[j];
              pol_num[j] += Z_pos[k][j] * y_res;
            }
          }
          for (std::size_t j = 0; j < d; ++j) {
            const double cand = pol_num[j] / std::max(den_full[j], 1e-8);
            lam_pol[j] = std::clamp(std::isfinite(cand) ? cand : lam[j],
                                    0.02 * rms_y[j], 8.0 * rms_y[j]);
          }

          // Re-express P_w = Lam_pol^{1/2} [I + Qw (Rw Delta_sub Rw^T) Qw^T] Lam_pol^{1/2}.
          std::vector<Vec> M_cols(r_eff, Vec(d));
          for (std::size_t i = 0; i < r_eff; ++i) {
            for (std::size_t j = 0; j < d; ++j) {
              M_cols[i][j] = (sqrt_lam[j] / std::sqrt(lam_pol[j])) * V_corr[i][j];
            }
          }
          std::vector<Vec> Qw = stein_detail::orthonormalize_columns(M_cols, d, 1e-10);
          const std::size_t rw_rows = Qw.size();
          if (rw_rows > 0) {
            Vec Rw(rw_rows * r_eff, 0.0);
            for (std::size_t i = 0; i < rw_rows; ++i) {
              for (std::size_t j = 0; j < r_eff; ++j) Rw[i * r_eff + j] = dot(Qw[i], M_cols[j]);
            }
            Vec inner_mat(rw_rows * rw_rows, 0.0);
            for (std::size_t i = 0; i < rw_rows; ++i) {
              for (std::size_t j = 0; j <= i; ++j) {
                double s = (i == j) ? 1.0 : 0.0;
                for (std::size_t a = 0; a < r_eff; ++a) {
                  double da = 0.0;
                  for (std::size_t b = 0; b < r_eff; ++b) da += Delta_sub[a * r_eff + b] * Rw[j * r_eff + b];
                  s += Rw[i * r_eff + a] * da;
                }
                inner_mat[i * rw_rows + j] = inner_mat[j * rw_rows + i] = s;
              }
            }
            Vec ev_c, W_c;
            pilot_detail::symmetric_eigen(std::move(inner_mat), rw_rows, ev_c, W_c);
            std::vector<Vec> qc_raw(rw_rows, Vec(d, 0.0));
            mu_p.resize(rw_rows);
            for (std::size_t k = 0; k < rw_rows; ++k) {
              mu_p[k] = std::clamp(std::isfinite(ev_c[k]) && ev_c[k] > 0.0 ? ev_c[k] : 1.0, 0.02, 64.0);
              for (std::size_t i = 0; i < rw_rows; ++i) {
                const double w = W_c[i * rw_rows + k];
                for (std::size_t j = 0; j < d; ++j) qc_raw[k][j] += Qw[i][j] * w;
              }
            }
            Q_p = stein_detail::orthonormalize_columns(qc_raw, d, 1e-10);
            if (Q_p.size() == rw_rows) {
              rec.subspace_rank = rw_rows;
              factor_ok = true;
            } else {
              Q_p.clear();
              mu_p.clear();
              factor_ok = true;
            }
          } else {
            factor_ok = true;
          }
        } else {
          factor_ok = true;
        }
      } else {
        factor_ok = true;
      }
    }

    // Compute Newton/Stein mean displacement P_w^{-1} s_mean once, then test damped steps.
    Vec d_c_full(d);
    for (std::size_t j = 0; j < d; ++j) {
      d_c_full[j] = 1.0 / std::sqrt(std::clamp(lam_pol[j], 1e-8, 1e8));
    }
    Vec psi_c_full(mu_p.size());
    for (std::size_t k = 0; k < mu_p.size(); ++k) {
      psi_c_full[k] = 1.0 / std::sqrt(std::clamp(mu_p[k], 1e-8, 1e8));
    }
    LowRankBasis C_full(d_c_full, Q_p, psi_c_full);
    const Vec du_full = C_full.apply(C_full.apply(s_mean, true), false);
    const double du_norm = std::sqrt(dot(du_full, du_full));
    const double max_step = 4.0 * std::sqrt(static_cast<double>(std::max<std::size_t>(d, 4)));
    const double step_clip = (du_norm > max_step) ? (max_step / du_norm) : 1.0;

    bool accepted = false;
    for (double gamma : {1.0, 0.5, 0.25, 0.1}) {
      if (!work.available(2 * val_pairs)) { out.fitting_budget_exhausted = true; break; }
      try {
        Vec d_c(d);
        for (std::size_t j = 0; j < d; ++j) {
          const double lam_g = std::pow(lam_pol[j], gamma);
          d_c[j] = 1.0 / std::sqrt(std::clamp(lam_g, 1e-8, 1e8));
        }
        Vec psi_c(mu_p.size());
        for (std::size_t k = 0; k < mu_p.size(); ++k) {
          const double mu_g = std::pow(mu_p[k], gamma);
          psi_c[k] = 1.0 / std::sqrt(std::clamp(mu_g, 1e-8, 1e8));
        }
        Vec du = du_full;
        for (double& x : du) x *= gamma * step_clip;
        const Vec dq = out.basis->apply(du);
        Vec cand_mean(d);
        for (std::size_t j = 0; j < d; ++j) cand_mean[j] = out.mean[j] + dq[j];

        auto cand_basis = stein_detail::compose_low_rank_bases(*out.basis, d_c, Q_p, psi_c, rank);
        const auto cand_val = stein_detail::batch_gaussian_evidence(
            work, cand_mean, cand_basis, val_pairs, val_seed, nullptr, false);
        if (!cand_val.invalid && cand_val.mean > curr_val.mean + 1e-6) {
          out.mean = std::move(cand_mean);
          out.basis = std::move(cand_basis);
          curr_val = cand_val;
          rec.step_scale = gamma;
          rec.holdout_elbo = curr_val.mean;
          rec.score_residual_rms = curr_val.score_residual_rms;
          rec.accepted = true;
          accepted = true;
          break;
        }
      } catch (const NumericalError&) {
        continue;
      }
    }
    if (!accepted) {
      rec.holdout_elbo = curr_val.mean;
      rec.score_residual_rms = curr_val.score_residual_rms;
    }
    out.passes.push_back(rec);
    if (!accepted || out.fitting_budget_exhausted) break;
  }

  out.marginal_scales = out.basis->marginal_scales();
  out.conditional_scales = out.basis->conditional_scales();

  // 3. Odd log-curvature funnel coupling detection & singularity-resolving transport fitting.
  const bool want_nonlinear =
      (options.transport_mode == 2 || options.transport_mode == 3) && (options.transport_rank > 0);
  stein_detail::ParallelDirectionAnalysis analysis;
  if (work.available(2 * options.direction_pairs)) {
    try {
      analysis = stein_detail::analyze_residuals_parallel(
          work, out.mean, *out.basis,
          want_nonlinear ? std::min(options.transport_rank, d) : 0,
          options.direction_pairs, dir_seed, options.enable_hierarchical);
    } catch (const variational_detail::BudgetExhausted&) {
      out.fitting_budget_exhausted = true;
    }
  }
  out.parent_couplings = analysis.couplings;
  out.detected_parents = analysis.parents;
  const double gauss_res_rms = std::isfinite(analysis.score_residual_rms)
      ? analysis.score_residual_rms
      : curr_val.score_residual_rms;
  const bool gaussian_already_tight =
      std::isfinite(curr_val.log_ratio_sd) && curr_val.log_ratio_sd < 0.14 &&
      std::isfinite(gauss_res_rms) && gauss_res_rms < 0.12;

  auto affine = std::make_shared<LowRankTransport>(
      out.mean, out.basis, std::vector<Vec>{}, transport_detail::identity_parameters(0));
  std::shared_ptr<const TransportMap> candidate = affine;
  std::shared_ptr<const TransportMap> alt_nc_candidate;
  std::size_t fitted_rank = 0;

  if (want_nonlinear && !out.fitting_budget_exhausted) {
    TransportFit fit_tracker;
    TransportFitOptions t_opts;
    t_opts.rank = std::min(options.transport_rank, d);
    t_opts.direction_pairs = options.direction_pairs;
    t_opts.objective_pairs = options.objective_pairs;
    t_opts.steps = options.transport_steps;
    t_opts.iterations_per_step = options.transport_iterations;
    t_opts.holdout_pairs = val_pairs;
    t_opts.tau = options.tau;
    t_opts.enable_hierarchical = options.enable_hierarchical;

    if (!analysis.parents.empty() && !analysis.fibers.empty() && d <= 64 &&
        !(curr_val.log_ratio_sd < 0.06 && gauss_res_rms < 0.06)) {
      // Two-Chart Projective Blow-Up + Parent Normal-Crossing SAS Warp (d <= 128; high-d block funnels
      // are resolved deterministically in O(1) batched 3-point probes by MultiParentPulledBackTarget).
      fitted_rank = analysis.parents.size();
      std::vector<bool> is_parent(d, false);
      for (auto idx : analysis.parents) is_parent[idx] = true;
      auto hier_basis = transport_detail::decouple_parent_basis(*out.basis, is_parent);
      TransportFitOptions pb_opts = t_opts;
      const std::size_t m_fib = analysis.fibers.size();
      pb_opts.history = std::max<std::size_t>(t_opts.history, 16);
      pb_opts.steps = std::min<std::size_t>(std::max<std::size_t>(t_opts.steps, 3), 4);
      pb_opts.iterations_per_step = (m_fib >= 48) ? 20 : 26;
      pb_opts.objective_pairs = std::max<std::size_t>(24, t_opts.objective_pairs);
      pb_opts.tau = std::max(t_opts.tau, 0.85);
      const double loc_ridge =
          (m_fib >= 32)
              ? 0.03
              : ((m_fib >= 8) ? (0.15 / static_cast<double>(m_fib)) : 0.01);
      const double scale_shrink =
          (m_fib >= 32) ? std::max(2.0, 0.30 * static_cast<double>(m_fib)) : 1.0;
      auto init_pb = transport_detail::identity_projective_blowup_parameters_mr(
          m_fib, fitted_rank);
      Vec values = transport_detail::pack_projective_blowup(init_pb);
      fit_tracker.termination_reason = "maximum_outer_steps";
      try {
        transport_detail::run_proximal_lbfgs(
            [&](const Vec& prev) {
              return stein_detail::BatchProjectiveBlowupObjective(
                  work, out.mean, *hier_basis, analysis.parents, analysis.fibers,
                  prev, pb_opts.objective_pairs, trans_seed, pb_opts.tau, loc_ridge, scale_shrink);
            },
            values, pb_opts, fit_tracker);
      } catch (const variational_detail::BudgetExhausted&) {
        out.fitting_budget_exhausted = true;
        fit_tracker.termination_reason = "fitting_budget_exhausted";
      }
      candidate = std::make_shared<ProjectiveBlowupTransport>(
          out.mean, hier_basis, analysis.parents, analysis.fibers, values);
      out.transport_steps = fit_tracker.steps;
      out.transport_iterations = fit_tracker.iterations;
      out.termination_reason = fit_tracker.termination_reason;
    } else if (gaussian_already_tight) {
      out.termination_reason = "gaussian_already_tight";
    } else if (!analysis.residual_directions.empty() && d <= 64) {
      fitted_rank = analysis.residual_directions.size();
      Vec values(transport_detail::parameter_count(fitted_rank), 0.0);
      fit_tracker.termination_reason = "maximum_outer_steps";
      try {
        transport_detail::run_proximal_lbfgs(
            [&](const Vec& prev) {
              return stein_detail::BatchSharedCouplingObjective(
                  work, out.mean, *out.basis, analysis.residual_directions,
                  prev, t_opts.objective_pairs, trans_seed, t_opts.tau);
            },
            values, t_opts, fit_tracker);
      } catch (const variational_detail::BudgetExhausted&) {
        out.fitting_budget_exhausted = true;
        fit_tracker.termination_reason = "fitting_budget_exhausted";
      }
      candidate = std::make_shared<LowRankTransport>(
          out.mean, out.basis, analysis.residual_directions, values);
      out.transport_steps = fit_tracker.steps;
      out.transport_iterations = fit_tracker.iterations;
      out.termination_reason = fit_tracker.termination_reason;

      // Also fit an O(d) Normal-Crossing SAS marginal warp candidate when skewness/wall residuals
      // are noticeable (d <= 80), allowing RLCT Log-Generalized-Gamma / half-Cauchy marginals to
      // beat or compose with triangular low-rank coupling.
      const std::size_t nc_obj_pairs =
          (d <= 48) ? std::max<std::size_t>(24, t_opts.objective_pairs)
                    : std::max<std::size_t>(20, t_opts.objective_pairs);
      const std::size_t nc_need = (d <= 48) ? 32 : 22;
      if (!out.fitting_budget_exhausted && d <= 64 && gauss_res_rms > 0.12 &&
          work.available(2 * nc_obj_pairs * nc_need)) {
        auto init_nc = transport_detail::identity_normal_crossing_parameters(d);
        if (analysis.coord_skew_init.size() == d) init_nc.sas_skew = analysis.coord_skew_init;
        Vec nc_vals = transport_detail::pack_normal_crossing(init_nc);
        TransportFit nc_tracker;
        TransportFitOptions nc_opts = t_opts;
        nc_opts.steps = (d <= 48) ? 3 : 2;
        nc_opts.iterations_per_step = (d <= 48) ? 24 : 18;
        nc_opts.history = 12;
        try {
          transport_detail::run_proximal_lbfgs(
              [&](const Vec& prev) {
                return stein_detail::BatchNormalCrossingObjective(
                    work, out.mean, *out.basis, prev, nc_obj_pairs,
                    stein_detail::splitmix64_seed(trans_seed, 31), t_opts.tau);
              },
              nc_vals, nc_opts, nc_tracker);
          alt_nc_candidate = std::make_shared<NormalCrossingWarp>(out.mean, out.basis, nc_vals);
        } catch (const variational_detail::BudgetExhausted&) {
          out.fitting_budget_exhausted = true;
        } catch (const NumericalError&) {}
      }
    } else if (d <= 64 && gauss_res_rms > 0.12 &&
               work.available(2 * std::max<std::size_t>(20, t_opts.objective_pairs) * 24)) {
      const std::size_t nc_obj_pairs =
          (d <= 48) ? std::max<std::size_t>(24, t_opts.objective_pairs)
                    : std::max<std::size_t>(20, t_opts.objective_pairs);
      auto init_nc = transport_detail::identity_normal_crossing_parameters(d);
      if (analysis.coord_skew_init.size() == d) init_nc.sas_skew = analysis.coord_skew_init;
      Vec nc_vals = transport_detail::pack_normal_crossing(init_nc);
      TransportFit nc_tracker;
      TransportFitOptions nc_opts = t_opts;
      nc_opts.steps = (d <= 48) ? 3 : 2;
      nc_opts.iterations_per_step = (d <= 48) ? 24 : 18;
      nc_opts.history = 12;
      try {
        transport_detail::run_proximal_lbfgs(
            [&](const Vec& prev) {
              return stein_detail::BatchNormalCrossingObjective(
                  work, out.mean, *out.basis, prev, nc_obj_pairs,
                  stein_detail::splitmix64_seed(trans_seed, 33), t_opts.tau);
            },
            nc_vals, nc_opts, nc_tracker);
        candidate = std::make_shared<NormalCrossingWarp>(out.mean, out.basis, nc_vals);
        fitted_rank = d;
        out.transport_steps = nc_tracker.steps;
        out.transport_iterations = nc_tracker.iterations;
        out.termination_reason = nc_tracker.termination_reason;
      } catch (const variational_detail::BudgetExhausted&) {
        out.fitting_budget_exhausted = true;
        out.termination_reason = "fitting_budget_exhausted";
      } catch (const NumericalError&) {
        out.termination_reason = "no_nonlinear_directions";
      }
    } else if (!analysis.residual_directions.empty()) {
      out.termination_reason = "shared_coupling_skipped_high_dim";
    } else {
      out.termination_reason = "no_nonlinear_directions";
    }
  }

  // 4. Held-out comparison & final untouched audit (with relative variance guard).
  std::vector<double> aff_pairs, cand_pairs;
  TransportEvidence cached_cand_hold;
  bool have_cached_cand_hold = false;
  if (fitted_rank > 0) {
    out.gaussian_holdout = stein_detail::batch_transport_evidence(
        target, *affine, val_pairs, trans_val_seed, &aff_pairs, &out.gaussian_score_residual_ms);
  } else {
    out.gaussian_holdout = stein_detail::batch_transport_evidence(
        target, *affine, val_pairs, audit_seed, nullptr, &out.gaussian_score_residual_ms);
  }

  if (alt_nc_candidate) {
    std::vector<double> nc_pairs;
    const auto nc_hold = stein_detail::batch_transport_evidence(
        target, *alt_nc_candidate, val_pairs, trans_val_seed, &nc_pairs, nullptr, false);
    if (!nc_hold.invalid) {
      std::vector<double> lr_pairs;
      const auto lr_hold = (fitted_rank > 0)
          ? stein_detail::batch_transport_evidence(
                target, *candidate, val_pairs, trans_val_seed, &lr_pairs, nullptr, false)
          : TransportEvidence{};
      if (lr_hold.invalid || nc_hold.mean > lr_hold.mean) {
        candidate = std::move(alt_nc_candidate);
        fitted_rank = d;
      }
    }
  }

  // Optional post-coupling latent Normal-Crossing SAS composition when coupling reduced
  // energy but marginal skewness remains (d <= 24).
  if (fitted_rank > 0 && d <= 24 && !out.fitting_budget_exhausted &&
      std::string(candidate->kind()) != "normal_crossing" &&
      work.available(2 * options.objective_pairs * 28 + 2 * val_pairs)) {
    const auto base_hold = stein_detail::batch_transport_evidence(
        target, *candidate, val_pairs, trans_val_seed, &cand_pairs);
    cached_cand_hold = base_hold;
    have_cached_cand_hold = true;
    if (!base_hold.invalid && base_hold.score_residual_rms > 0.25) {
      class BatchTransportedWrapper final : public BatchTarget {
        const BatchTarget& inner_;
        std::shared_ptr<const TransportMap> map_;
      public:
        BatchTransportedWrapper(const BatchTarget& in_t, std::shared_ptr<const TransportMap> m)
            : inner_(in_t), map_(std::move(m)) {}
        std::size_t dimension() const override { return inner_.dimension(); }
        std::size_t threads() const override { return inner_.threads(); }
        void evaluate(const Vec& z, double& U, Vec& g) const override {
          TransportedTarget tt(inner_, map_);
          tt.evaluate(z, U, g);
        }
        void evaluate_batch(std::size_t m_rows, const double* z_in, bool need_grad,
                            double* out_u, double* out_grad, std::uint8_t* out_valid) const override {
          const std::size_t dim_l = map_->dimension();
          std::vector<double> q_flat(m_rows * dim_l, 0.0);
          std::vector<double> ld(m_rows, NAN);
          std::vector<std::uint8_t> m_ok(m_rows, 0);
          std::vector<Vec> z_vecs(m_rows, Vec(dim_l));
          for (std::size_t r = 0; r < m_rows; ++r) {
            std::memcpy(z_vecs[r].data(), z_in + r * dim_l, dim_l * sizeof(double));
            try {
              const Vec qr = map_->forward(z_vecs[r]);
              ld[r] = map_->log_abs_det_jacobian(z_vecs[r]);
              std::memcpy(q_flat.data() + r * dim_l, qr.data(), dim_l * sizeof(double));
              m_ok[r] = 1;
            } catch (const NumericalError&) {
              m_ok[r] = 0;
              for (std::size_t j = 0; j < dim_l; ++j) q_flat[r * dim_l + j] = NAN;
            }
          }
          inner_.evaluate_batch(m_rows, q_flat.data(), need_grad, out_u, out_grad, out_valid);
          Vec gp(dim_l);
          for (std::size_t r = 0; r < m_rows; ++r) {
            if (!m_ok[r] || !out_valid[r] || !std::isfinite(out_u[r])) {
              out_valid[r] = 0;
              out_u[r] = NAN;
              continue;
            }
            out_u[r] -= ld[r];
            if (need_grad && out_grad) {
              std::memcpy(gp.data(), out_grad + r * dim_l, dim_l * sizeof(double));
              try {
                Vec pb = map_->pullback(z_vecs[r], gp);
                const Vec ldg = map_->log_abs_det_gradient(z_vecs[r]);
                for (std::size_t j = 0; j < dim_l; ++j) out_grad[r * dim_l + j] = pb[j] - ldg[j];
              } catch (const NumericalError&) {
                out_valid[r] = 0;
                out_u[r] = NAN;
              }
            }
          }
        }
      };

      BatchTransportedWrapper wrapped(work, candidate);
      auto id_basis = std::make_shared<LowRankBasis>(Vec(d, 1.0), std::vector<Vec>{}, Vec{});
      const Vec zero_mean(d, 0.0);
      Vec lat_nc_vals = transport_detail::pack_normal_crossing(
          transport_detail::identity_normal_crossing_parameters(d));
      TransportFit lat_tracker;
      TransportFitOptions lat_opts;
      lat_opts.steps = 2;
      lat_opts.iterations_per_step = 15;
      lat_opts.history = 10;
      lat_opts.objective_pairs = options.objective_pairs;
      lat_opts.tau = options.tau;
      try {
        transport_detail::run_proximal_lbfgs(
            [&](const Vec& prev) {
              return stein_detail::BatchNormalCrossingObjective(
                  wrapped, zero_mean, *id_basis, prev, options.objective_pairs,
                  stein_detail::splitmix64_seed(trans_seed, 55), options.tau);
            },
            lat_nc_vals, lat_opts, lat_tracker);
        auto inner_nc = std::make_shared<NormalCrossingWarp>(zero_mean, id_basis, lat_nc_vals);
        auto comp_cand = std::make_shared<ComposedTransport>(candidate, inner_nc);
        const auto comp_hold = stein_detail::batch_transport_evidence(
            target, *comp_cand, val_pairs, trans_val_seed, nullptr, nullptr, false);
        if (!comp_hold.invalid && comp_hold.mean > base_hold.mean + 0.08 &&
            comp_hold.log_ratio_sd <= 1.08 * std::max(0.4, base_hold.log_ratio_sd)) {
          candidate = std::move(comp_cand);
          have_cached_cand_hold = false;
        }
      } catch (const variational_detail::BudgetExhausted&) {
        out.fitting_budget_exhausted = true;
      } catch (const NumericalError&) {}
    }
  }

  out.fit_evaluations = work.used;

  if (fitted_rank > 0) {
    out.transport_holdout = have_cached_cand_hold
        ? cached_cand_hold
        : stein_detail::batch_transport_evidence(
              target, *candidate, val_pairs, trans_val_seed, &cand_pairs);
    out.holdout_comparison = paired_transport_comparison(aff_pairs, cand_pairs);

    const std::string ckind = candidate->kind();
    const bool is_low_rank = (ckind == "low_rank" || ckind == "normal_crossing" ||
                              ckind == "low_rank+normal_crossing");
    bool improved = out.gaussian_holdout.invalid;
    if (!improved && out.transport_holdout.mean > out.gaussian_holdout.mean) {
      improved = true;
      if (is_low_rank) {
        const double aff_rmax = std::max(6.0, out.gaussian_holdout.score_residual_max);
        const double aff_sd = std::max(0.85, out.gaussian_holdout.log_ratio_sd);
        if (out.transport_holdout.log_ratio_sd > 1.20 * aff_sd ||
            out.transport_holdout.score_residual_max > 2.00 * aff_rmax) {
          improved = false;
          out.fallback_reason = "low_rank_conditioning_degraded";
        }
      } else {
        const double elbo_gain = out.transport_holdout.mean - out.gaussian_holdout.mean;
        const double aff_rmax = std::max(12.0, out.gaussian_holdout.score_residual_max);
        const double aff_sd = std::max(1.20, out.gaussian_holdout.log_ratio_sd);
        const double max_hold_sd =
            (elbo_gain > 0.15) ? std::max(2.40, 1.65 * aff_sd) : (1.30 * aff_sd);
        if (out.transport_holdout.log_ratio_sd > max_hold_sd ||
            out.transport_holdout.score_residual_max > 3.50 * aff_rmax) {
          improved = false;
          out.fallback_reason = "hierarchical_conditioning_degraded";
        }
      }
    }

    if (!out.transport_holdout.invalid && improved) {
      out.selected_audit = stein_detail::batch_transport_evidence(
          target, *candidate, val_pairs, audit_seed, nullptr, &out.transport_score_residual_ms);
      bool audit_bad = false;
      if (!out.gaussian_holdout.invalid) {
        if (is_low_rank) {
          const double aff_rmax = std::max(6.0, out.gaussian_holdout.score_residual_max);
          const double aff_sd = std::max(0.85, out.gaussian_holdout.log_ratio_sd);
          audit_bad = out.selected_audit.log_ratio_sd > 1.30 * aff_sd ||
                      out.selected_audit.score_residual_max > 2.20 * aff_rmax;
        } else {
          const double elbo_gain = out.transport_holdout.mean - out.gaussian_holdout.mean;
          const double aff_rmax = std::max(12.0, out.gaussian_holdout.score_residual_max);
          const double aff_sd = std::max(1.20, out.gaussian_holdout.log_ratio_sd);
          const double max_audit_sd =
              (elbo_gain > 0.15) ? std::max(2.60, 1.80 * aff_sd) : (1.45 * aff_sd);
          audit_bad = out.selected_audit.log_ratio_sd > max_audit_sd ||
                      out.selected_audit.score_residual_max > 4.00 * aff_rmax;
        }
      }
      if (!out.selected_audit.invalid && !audit_bad) {
        out.transport_accepted = true;
        out.map = std::move(candidate);
        out.selected_kind = out.map->kind();
      } else {
        out.fallback_reason = out.selected_audit.invalid ? "nonlinear_final_audit_nonfinite"
                                                         : "nonlinear_audit_conditioning_degraded";
      }
    } else if (out.fallback_reason.empty()) {
      out.fallback_reason = out.transport_holdout.invalid ? "nonlinear_validation_nonfinite"
                                                          : "nonlinear_not_improved";
    }
  } else if (want_nonlinear && out.fallback_reason.empty()) {
    out.fallback_reason = out.fitting_budget_exhausted ? "fitting_budget_exhausted"
                                                       : "no_nonlinear_directions";
  }

  if (!out.transport_accepted) {
    out.map = affine;
    out.selected_kind = "affine";
    if (fitted_rank == 0) {
      out.selected_audit = out.gaussian_holdout;
      out.transport_score_residual_ms = out.gaussian_score_residual_ms;
    } else {
      out.selected_audit = stein_detail::batch_transport_evidence(
          target, *affine, val_pairs, audit_seed, nullptr, &out.transport_score_residual_ms);
      if (out.gaussian_score_residual_ms.empty()) {
        out.gaussian_score_residual_ms = out.transport_score_residual_ms;
      }
    }
  }

  // 5. Populate resolved atlas charts when multiple distinct basins were discovered.
  out.atlas_charts.push_back(SteinAtlasChart{
      out.mean, out.basis, out.map, out.selected_audit, out.gaussian_holdout, out.selected_kind});

  if (loc_basins.size() > 1 && d <= 128 && !options.preserve_basin) {
    const double primary_init_elbo = loc_basins[0].ev.mean;
    double u_primary_center = NAN;
    {
      std::uint8_t ok_tmp = 0;
      target.evaluate_batch(1, out.mean.data(), false, &u_primary_center, nullptr, &ok_tmp);
      if (!ok_tmp) u_primary_center = NAN;
    }
    for (std::size_t b_idx = 1; b_idx < loc_basins.size(); ++b_idx) {
      if (loc_basins[b_idx].ev.mean < primary_init_elbo - 22.0) continue;
      Vec sec_mean = loc_basins[b_idx].mean;
      auto sec_basis = loc_basins[b_idx].basis;

      // 1) Skip if the fitted primary nonlinear transport chart already covers `sec_mean`.
      bool covered_by_primary = false;
      try {
        const Vec z_in_prim = out.map->inverse(sec_mean);
        if (std::sqrt(dot(z_in_prim, z_in_prim)) < 2.2 * std::sqrt(static_cast<double>(d))) {
          covered_by_primary = true;
        }
      } catch (const NumericalError&) {}
      if (covered_by_primary) continue;

      // 2) Require a genuine >= 1.5-nat potential saddle barrier along the chord from out.mean to sec_mean
      // so unimodal funnels/bananas never spawn redundant unwarped local charts.
      bool has_barrier = false;
      if (std::isfinite(u_primary_center)) {
        std::vector<double> chord_q(4 * d, 0.0);
        const double ts[4] = {0.25, 0.50, 0.75, 1.00};
        for (int s_i = 0; s_i < 4; ++s_i) {
          for (std::size_t j = 0; j < d; ++j) {
            chord_q[static_cast<std::size_t>(s_i) * d + j] =
                (1.0 - ts[s_i]) * out.mean[j] + ts[s_i] * sec_mean[j];
          }
        }
        std::vector<double> chord_u(4, NAN);
        std::vector<std::uint8_t> chord_ok(4, 0);
        target.evaluate_batch(4, chord_q.data(), false, chord_u.data(), nullptr, chord_ok.data());
        if (chord_ok[3] && std::isfinite(chord_u[3])) {
          const double endpoint_max = std::max(u_primary_center, chord_u[3]);
          for (int s_i = 0; s_i < 3; ++s_i) {
            if (!chord_ok[static_cast<std::size_t>(s_i)] ||
                !std::isfinite(chord_u[static_cast<std::size_t>(s_i)]) ||
                chord_u[static_cast<std::size_t>(s_i)] > endpoint_max + 1.5) {
              has_barrier = true;
              break;
            }
          }
        }
      }
      if (!has_barrier) continue;

      // Also check that sec_mean isn't a duplicate of an already-accepted secondary atlas chart.
      bool dup_sec = false;
      for (std::size_t ac = 1; ac < out.atlas_charts.size(); ++ac) {
        try {
          const Vec z_ac = out.atlas_charts[ac].map->inverse(sec_mean);
          if (std::sqrt(dot(z_ac, z_ac)) < 2.0 * std::sqrt(static_cast<double>(d))) {
            dup_sec = true;
            break;
          }
        } catch (const NumericalError&) {}
      }
      if (dup_sec) continue;

      auto sec_aff = std::make_shared<LowRankTransport>(
          sec_mean, sec_basis, std::vector<Vec>{}, transport_detail::identity_parameters(0));
      std::shared_ptr<const TransportMap> sec_map = sec_aff;
      TransportEvidence sec_gauss_audit;
      bool have_sec_gauss_audit = false;

      // Optional lightweight SAS warp on secondary basin when d <= 24 and budget remains.
      if (want_nonlinear && d <= 24 && !out.fitting_budget_exhausted &&
          loc_basins[b_idx].ev.score_residual_rms > 0.20 &&
          work.available(2 * options.objective_pairs * 24 + 2 * val_pairs)) {
        Vec s_nc = transport_detail::pack_normal_crossing(
            transport_detail::identity_normal_crossing_parameters(d));
        TransportFit s_tr;
        TransportFitOptions s_opts;
        s_opts.steps = 2;
        s_opts.iterations_per_step = 12;
        s_opts.history = 10;
        s_opts.objective_pairs = options.objective_pairs;
        s_opts.tau = options.tau;
        try {
          transport_detail::run_proximal_lbfgs(
              [&](const Vec& prev) {
                return stein_detail::BatchNormalCrossingObjective(
                    work, sec_mean, *sec_basis, prev, options.objective_pairs,
                    stein_detail::splitmix64_seed(trans_seed, 100 + b_idx), options.tau);
              },
              s_nc, s_opts, s_tr);
          auto s_cand = std::make_shared<NormalCrossingWarp>(sec_mean, sec_basis, s_nc);
          const auto s_hold = stein_detail::batch_transport_evidence(
              target, *s_cand, val_pairs, trans_val_seed, nullptr, nullptr, false);
          const auto a_hold = stein_detail::batch_transport_evidence(
              target, *sec_aff, val_pairs, trans_val_seed, nullptr, nullptr, false);
          if (!s_hold.invalid && (a_hold.invalid || (s_hold.mean > a_hold.mean + 0.05 &&
                                                     s_hold.log_ratio_sd <= 1.20 * std::max(0.8, a_hold.log_ratio_sd)))) {
            sec_map = std::move(s_cand);
            sec_gauss_audit = a_hold;
            have_sec_gauss_audit = true;
          }
        } catch (const variational_detail::BudgetExhausted&) {
          out.fitting_budget_exhausted = true;
        } catch (const NumericalError&) {}
      }

      const auto sec_audit = stein_detail::batch_transport_evidence(
          target, *sec_map, val_pairs, audit_seed);
      if (!sec_audit.invalid && std::isfinite(sec_audit.mean)) {
        std::string sec_kind = sec_map->kind();
        out.atlas_charts.push_back(SteinAtlasChart{
            std::move(sec_mean), std::move(sec_basis), std::move(sec_map),
            sec_audit, have_sec_gauss_audit ? sec_gauss_audit : sec_audit, std::move(sec_kind)});
      }
    }

    if (out.atlas_charts.size() > 1) {
      std::stable_sort(out.atlas_charts.begin(), out.atlas_charts.end(),
                       [](const SteinAtlasChart& a, const SteinAtlasChart& b) {
                         return a.audit.mean > b.audit.mean;
                       });
      const double top_elbo = out.atlas_charts[0].audit.mean;
      const double atlas_elbo_win = (d <= 16) ? 8.5 : 6.0;
      std::vector<SteinAtlasChart> filtered;
      filtered.push_back(out.atlas_charts[0]);
      for (std::size_t k = 1; k < out.atlas_charts.size(); ++k) {
        if (out.atlas_charts[k].audit.mean >= top_elbo - atlas_elbo_win) {
          filtered.push_back(std::move(out.atlas_charts[k]));
        }
      }
      out.atlas_charts = std::move(filtered);
      if (out.atlas_charts[0].map != out.map) {
        out.mean = out.atlas_charts[0].mean;
        out.basis = out.atlas_charts[0].basis;
        out.map = out.atlas_charts[0].map;
        out.selected_audit = out.atlas_charts[0].audit;
        out.gaussian_holdout = out.atlas_charts[0].gaussian_audit;
        out.selected_kind = out.atlas_charts[0].kind;
        out.marginal_scales = out.basis->marginal_scales();
        out.conditional_scales = out.basis->conditional_scales();
      }
    }
  }
  out.fit_evaluations = work.used;

  // Generate a validated starting point in latent and physical coordinates.
  RNG start_rng(start_seed);
  bool start_ok = false;
  for (int attempt = 0; attempt < 8 && !start_ok; ++attempt) {
    Vec z_try(d);
    for (double& x : z_try) x = start_rng.normal();
    try {
      Vec q_try = out.map->forward(z_try);
      double u_s = 0.0;
      Vec g_s;
      target.evaluate(q_try, u_s, g_s);
      finite(u_s, "stein_vi start potential");
      finite(g_s, "stein_vi start gradient");
      out.z_start = std::move(z_try);
      out.q_start = std::move(q_try);
      start_ok = true;
    } catch (const NumericalError&) {}
  }
  if (!start_ok) {
    out.z_start.assign(d, 0.0);
    out.q_start = out.map->forward(out.z_start);
  }

  return out;
}

}  // namespace weftmc
