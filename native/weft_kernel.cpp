#include "weftmc/adaptation.hpp"
#include "weftmc/gist_split.hpp"
#include "weftmc/stein_vi.hpp"
#include "weftmc/transport.hpp"
#include "weftmc/woodbury_chart.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <iomanip>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

typedef int (*bs_density_fn)(const void*, bool, bool, const double*, double*, char**);
typedef int (*bs_score_fn)(const void*, bool, bool, const double*, double*, double*, char**);
typedef void (*bs_free_fn)(char*);

class CallbackFatalError final : public std::exception {
  std::string message_;
public:
  explicit CallbackFatalError(std::string msg) : message_(std::move(msg)) {}
  const char* what() const noexcept override { return message_.c_str(); }
};

void write_err(char* err, std::size_t err_len, const char* msg) {
  if (err && err_len > 0) {
    std::snprintf(err, err_len, "%s", msg ? msg : "unknown native error");
  }
}

std::string json_escape(const std::string& s) {
  std::ostringstream out;
  out << '"';
  for (unsigned char c : s) {
    switch (c) {
      case '"': out << "\\\""; break;
      case '\\': out << "\\\\"; break;
      case '\b': out << "\\b"; break;
      case '\f': out << "\\f"; break;
      case '\n': out << "\\n"; break;
      case '\r': out << "\\r"; break;
      case '\t': out << "\\t"; break;
      default:
        if (c < 0x20) {
          char buf[8];
          std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(c));
          out << buf;
        } else {
          out << static_cast<char>(c);
        }
    }
  }
  out << '"';
  return out.str();
}

void write_json_num(std::ostringstream& out, double v) {
  if (std::isfinite(v)) {
    out << std::setprecision(17) << v;
  } else {
    out << "null";
  }
}

void write_evidence_json(std::ostringstream& out, const weftmc::TransportEvidence& ev) {
  out << "{\"mean\":";
  write_json_num(out, ev.mean);
  out << ",\"mcse\":";
  write_json_num(out, ev.mcse);
  out << ",\"log_ratio_sd\":";
  write_json_num(out, ev.log_ratio_sd);
  out << ",\"log_jacobian_min\":";
  write_json_num(out, ev.log_jacobian_min);
  out << ",\"log_jacobian_max\":";
  write_json_num(out, ev.log_jacobian_max);
  out << ",\"score_residual_rms\":";
  write_json_num(out, ev.score_residual_rms);
  out << ",\"score_residual_max\":";
  write_json_num(out, ev.score_residual_max);
  out << ",\"invalid\":" << ev.invalid << ",\"pairs\":" << ev.pairs << "}";
}

} // namespace

extern "C" {

typedef int (*weft_eval_cb)(void* ctx, int n, int d, const double* x, int need_grad,
                            double* lp, double* grad, char* err, std::size_t err_len);

struct WeftPrepareConfig {
  std::uint64_t seed;
  int transport_mode;       // 0 = none, 1 = affine, 2 = auto
  int preserve_basin;       // 1 = preserve chain's initial basin
  int pilot_iterations;     // default 300
  int pilot_refinements;    // default 400
  int pilot_paths;          // default 2
  int pilot_rank;           // default 24
  int pilot_probes;         // default 8
  int pilot_fit_budget;     // default 8000
  int transport_rank;       // default 8
  int direction_pairs;      // default 16
  int objective_pairs;      // default 16
  int transport_steps;      // default 4
  int iterations_per_step;  // default 30
  int holdout_pairs;        // default 32
  int transport_fit_budget; // default 8000
  double tau;               // default 0.5
  int enable_hierarchical;  // default 1
};

struct WeftNutsConfig {
  std::uint64_t seed;
  int warmup;               // default 500
  int draws;                // default 1000
  int max_depth;            // default 8
  int min_size;             // default 8
  double step_size;         // default 0.2
  double gamma;             // default 0.5
  double step_jitter;       // default 0.2
  double target_fidelity;   // default 0.9
  int start_policy;         // 0 = original, 1 = draw
  int step_guard;           // default 1
  int root_cache;           // default 1
  int lean_brackets;        // default 1
  int recovery_windows;     // default 2
  int refusal_flag;         // default 1
};

struct WeftEvalCounts {
  std::uint64_t grad_calls;
  std::uint64_t lp_calls;
  std::uint64_t invalid_calls;
};

struct WeftSteinViConfig {
  std::uint64_t seed;
  int rank;                  // default min(max(d, 24), 64)
  int lbfgs_iterations;      // default 250
  int lbfgs_history;         // default 12
  int stein_passes;          // default 4
  int holdout_pairs;         // default 32
  int direction_pairs;       // default 24
  int fit_budget;            // default 16000
  int preserve_basin;        // 0 = allow origin scout, 1 = preserve basin
  int transport_mode;        // 0 = none, 1 = affine, 2 = auto
  int transport_rank;        // default 8
  int transport_steps;       // default 4
  int transport_iterations;  // default 30
  int objective_pairs;       // default 16
  double tau;                // default 0.5
  int enable_hierarchical;   // default 1
};

struct WeftGistConfig {
  std::uint64_t seed;
  int warmup;                // default 400
  int draws;                 // default 1000
  int max_level;             // default 8
  int sweeps_per_draw;       // default 1
  double macro_interval;     // default 1.15
  double interval_jitter;    // default 0.25
  double energy_scale;       // default 0.25
  double stop_tolerance;     // default 0.35
  double work_penalty;       // default 0.35
  double uniform_mixture;    // default 0.04
  double momentum_refresh;   // default 1.0
  int selector_mode;         // 0 = gibbs_sequential, 1 = gibbs_full
  int start_policy;          // 0 = original, 1 = draw
};

struct WeftWarmupRefitConfig {
  std::uint64_t seed;
  int burst_steps;           // default 100
  int start_policy;          // 0 = original, 1 = draw
  int allow_woodbury;        // default 1
};

struct WeftViRefineConfig {
  std::uint64_t seed;
  int chains;                // default 8
  int warmup;                // default 150 (d <= 32) or 120 (d > 32)
  int draws_per_chain;       // default ceil(draws / chains)
  int max_depth;             // default 8 (d < 8) or 10 (d >= 8)
  double target_fidelity;    // default 0.95
  int recovery_windows;      // default 1
};

} // extern "C"

namespace {

class BridgeStanCAbiTarget final : public weftmc::Target {
  const void* model_;
  bs_density_fn density_;
  bs_score_fn score_;
  bs_free_fn release_;
  std::size_t dim_;
  bool sensitivity_density_;
public:
  mutable WeftEvalCounts counts{0, 0, 0};

  BridgeStanCAbiTarget(const void* model, void* density, void* score, void* release,
                       int dim, bool sensitivity_density)
      : model_(model),
        density_(reinterpret_cast<bs_density_fn>(density)),
        score_(reinterpret_cast<bs_score_fn>(score)),
        release_(reinterpret_cast<bs_free_fn>(release)),
        dim_(static_cast<std::size_t>(dim)),
        sensitivity_density_(sensitivity_density) {
    weftmc::require(model_ != nullptr && density_ != nullptr && score_ != nullptr && dim > 0,
                   "invalid BridgeStan target pointers or dimension");
  }

  std::size_t dimension() const override { return dim_; }

  void evaluate(const weftmc::Vec& q, double& potential, weftmc::Vec& gradient) const override {
    weftmc::require(q.size() == dim_, "BridgeStan input dimension mismatch");
    weftmc::finite(q, "BridgeStan input");
    ++counts.grad_calls;
    double lp = NAN;
    weftmc::Vec score_buf(dim_, NAN);
    char* err = nullptr;
    int rc = score_(model_, false, true, q.data(), &lp, score_buf.data(), &err);
    bool ok = (rc == 0) && std::isfinite(lp);
    if (ok) {
      for (std::size_t j = 0; j < dim_; ++j) {
        if (!std::isfinite(score_buf[j])) { ok = false; break; }
      }
    }
    if (!ok) {
      ++counts.invalid_calls;
      std::string msg = err ? err : "nonfinite BridgeStan log density or gradient";
      if (err && release_) release_(err);
      throw weftmc::NumericalError(msg);
    }
    if (err && release_) release_(err);
    potential = -lp;
    gradient.resize(dim_);
    for (std::size_t j = 0; j < dim_; ++j) gradient[j] = -score_buf[j];
  }

  bool evaluate_logp_row(const double* q, double& lp) const {
    for (std::size_t j = 0; j < dim_; ++j) {
      if (!std::isfinite(q[j])) {
        ++counts.invalid_calls;
        lp = NAN;
        return false;
      }
    }
    char* err = nullptr;
    int rc = 0;
    bool ok = true;
    if (sensitivity_density_) {
      ++counts.grad_calls;
      weftmc::Vec score_buf(dim_, NAN);
      rc = score_(model_, false, true, q, &lp, score_buf.data(), &err);
      ok = (rc == 0) && std::isfinite(lp);
      if (ok) {
        for (std::size_t j = 0; j < dim_; ++j) {
          if (!std::isfinite(score_buf[j])) { ok = false; break; }
        }
      }
    } else {
      ++counts.lp_calls;
      rc = density_(model_, false, true, q, &lp, &err);
      ok = (rc == 0) && std::isfinite(lp);
    }
    if (err && release_) release_(err);
    if (!ok) {
      ++counts.invalid_calls;
      lp = NAN;
      return false;
    }
    return true;
  }
};

class CallbackCAbiTarget final : public weftmc::Target {
  weft_eval_cb cb_;
  void* ctx_;
  std::size_t dim_;
public:
  mutable WeftEvalCounts counts{0, 0, 0};

  CallbackCAbiTarget(weft_eval_cb cb, void* ctx, int dim)
      : cb_(cb), ctx_(ctx), dim_(static_cast<std::size_t>(dim)) {
    weftmc::require(cb_ != nullptr && dim > 0, "invalid callback target");
  }

  std::size_t dimension() const override { return dim_; }

  void evaluate(const weftmc::Vec& q, double& potential, weftmc::Vec& gradient) const override {
    weftmc::require(q.size() == dim_, "callback input dimension mismatch");
    weftmc::finite(q, "callback input");
    ++counts.grad_calls;
    double lp = NAN;
    weftmc::Vec score_buf(dim_, NAN);
    char err_buf[2048] = {0};
    const int rc = cb_(ctx_, 1, static_cast<int>(dim_), q.data(), 1,
                       &lp, score_buf.data(), err_buf, sizeof(err_buf));
    if (rc > 0) {
      throw CallbackFatalError(err_buf[0] ? err_buf : "fatal error in Python target callback");
    }
    bool ok = (rc == 0) && std::isfinite(lp);
    if (ok) {
      for (std::size_t j = 0; j < dim_; ++j) {
        if (!std::isfinite(score_buf[j])) { ok = false; break; }
      }
    }
    if (!ok) {
      ++counts.invalid_calls;
      throw weftmc::NumericalError(err_buf[0] ? err_buf : "nonfinite callback log density or score");
    }
    potential = -lp;
    gradient.resize(dim_);
    for (std::size_t j = 0; j < dim_; ++j) gradient[j] = -score_buf[j];
  }

  void evaluate_logp_batch(int n, const double* q, double* out_lp) const {
    if (n <= 0) return;
    counts.lp_calls += static_cast<std::uint64_t>(n);
    char err_buf[2048] = {0};
    const int rc = cb_(ctx_, n, static_cast<int>(dim_), q, 0,
                       out_lp, nullptr, err_buf, sizeof(err_buf));
    if (rc > 0) {
      throw CallbackFatalError(err_buf[0] ? err_buf : "fatal error in Python target batch callback");
    }
    if (rc < 0) {
      for (int i = 0; i < n; ++i) out_lp[i] = NAN;
      counts.invalid_calls += static_cast<std::uint64_t>(n);
      return;
    }
    for (int i = 0; i < n; ++i) {
      if (!std::isfinite(out_lp[i])) {
        out_lp[i] = NAN;
        ++counts.invalid_calls;
      }
    }
  }
};

class BridgeStanBatchTarget final : public weftmc::BatchTarget {
  std::vector<const void*> models_;
  bs_density_fn density_;
  bs_score_fn score_;
  bs_free_fn release_;
  std::size_t dim_;
  bool sensitivity_density_;
  mutable weftmc::WorkerPool pool_;
public:
  mutable WeftEvalCounts counts{0, 0, 0};

  BridgeStanBatchTarget(int n_threads, const void* const* models,
                        void* density, void* score, void* release,
                        int dim, bool sensitivity_density)
      : models_(models, models + std::max(1, n_threads)),
        density_(reinterpret_cast<bs_density_fn>(density)),
        score_(reinterpret_cast<bs_score_fn>(score)),
        release_(reinterpret_cast<bs_free_fn>(release)),
        dim_(static_cast<std::size_t>(dim)),
        sensitivity_density_(sensitivity_density),
        pool_(static_cast<std::size_t>(std::max(1, n_threads))) {
    weftmc::require(!models_.empty() && density_ != nullptr && score_ != nullptr && dim > 0,
                   "invalid BridgeStanBatchTarget configuration");
    for (const void* m : models_) {
      weftmc::require(m != nullptr, "null BridgeStan worker model pointer");
    }
  }

  std::size_t dimension() const override { return dim_; }
  std::size_t threads() const override { return models_.size(); }

  void evaluate(const weftmc::Vec& q, double& potential, weftmc::Vec& gradient) const override {
    weftmc::require(q.size() == dim_, "BridgeStanBatchTarget input dimension mismatch");
    weftmc::finite(q, "BridgeStanBatchTarget input");
    ++counts.grad_calls;
    double lp = NAN;
    weftmc::Vec score_buf(dim_, NAN);
    char* err = nullptr;
    const int rc = score_(models_[0], false, true, q.data(), &lp, score_buf.data(), &err);
    bool ok = (rc == 0) && std::isfinite(lp);
    if (ok) {
      for (std::size_t j = 0; j < dim_; ++j) {
        if (!std::isfinite(score_buf[j])) { ok = false; break; }
      }
    }
    if (!ok) {
      ++counts.invalid_calls;
      std::string msg = err ? err : "nonfinite BridgeStan log density or gradient";
      if (err && release_) release_(err);
      throw weftmc::NumericalError(msg);
    }
    if (err && release_) release_(err);
    potential = -lp;
    gradient.resize(dim_);
    for (std::size_t j = 0; j < dim_; ++j) gradient[j] = -score_buf[j];
  }

  void evaluate_batch(std::size_t m, const double* q, bool need_grad,
                      double* out_u, double* out_grad,
                      std::uint8_t* out_valid) const override {
    if (m == 0) return;
    const bool use_score = need_grad || sensitivity_density_;
    std::vector<WeftEvalCounts> worker_counts(models_.size(), WeftEvalCounts{0, 0, 0});

    pool_.parallel_rows(m, [&](std::size_t tid, std::size_t begin, std::size_t end) {
      const void* mod = models_[tid];
      auto& wc = worker_counts[tid];
      std::vector<double> score_buf(use_score ? dim_ : 0, NAN);
      for (std::size_t row = begin; row < end; ++row) {
        const double* q_row = q + row * dim_;
        bool finite_in = true;
        for (std::size_t j = 0; j < dim_; ++j) {
          if (!std::isfinite(q_row[j])) { finite_in = false; break; }
        }
        if (!finite_in) {
          ++wc.invalid_calls;
          out_u[row] = NAN;
          if (need_grad && out_grad) {
            for (std::size_t j = 0; j < dim_; ++j) out_grad[row * dim_ + j] = NAN;
          }
          out_valid[row] = 0;
          continue;
        }
        char* err = nullptr;
        double lp = NAN;
        int rc = 0;
        bool ok = false;
        if (use_score) {
          ++wc.grad_calls;
          rc = score_(mod, false, true, q_row, &lp, score_buf.data(), &err);
          ok = (rc == 0) && std::isfinite(lp);
          if (ok) {
            for (std::size_t j = 0; j < dim_; ++j) {
              if (!std::isfinite(score_buf[j])) { ok = false; break; }
            }
          }
        } else {
          ++wc.lp_calls;
          rc = density_(mod, false, true, q_row, &lp, &err);
          ok = (rc == 0) && std::isfinite(lp);
        }
        if (err && release_) release_(err);
        if (!ok) {
          ++wc.invalid_calls;
          out_u[row] = NAN;
          if (need_grad && out_grad) {
            for (std::size_t j = 0; j < dim_; ++j) out_grad[row * dim_ + j] = NAN;
          }
          out_valid[row] = 0;
        } else {
          out_u[row] = -lp;
          if (need_grad && out_grad) {
            for (std::size_t j = 0; j < dim_; ++j) out_grad[row * dim_ + j] = -score_buf[j];
          }
          out_valid[row] = 1;
        }
      }
    });

    for (const auto& wc : worker_counts) {
      counts.grad_calls += wc.grad_calls;
      counts.lp_calls += wc.lp_calls;
      counts.invalid_calls += wc.invalid_calls;
    }
  }
};

class CallbackBatchTarget final : public weftmc::BatchTarget {
  weft_eval_cb cb_;
  void* ctx_;
  std::size_t dim_;
  std::size_t n_threads_;
public:
  mutable WeftEvalCounts counts{0, 0, 0};

  CallbackBatchTarget(weft_eval_cb cb, void* ctx, int dim, int n_threads)
      : cb_(cb), ctx_(ctx), dim_(static_cast<std::size_t>(dim)),
        n_threads_(static_cast<std::size_t>(std::max(1, n_threads))) {
    weftmc::require(cb_ != nullptr && dim > 0, "invalid CallbackBatchTarget");
  }

  std::size_t dimension() const override { return dim_; }
  std::size_t threads() const override { return n_threads_; }

  void evaluate(const weftmc::Vec& q, double& potential, weftmc::Vec& gradient) const override {
    weftmc::require(q.size() == dim_, "callback input dimension mismatch");
    weftmc::finite(q, "callback input");
    ++counts.grad_calls;
    double lp = NAN;
    weftmc::Vec score_buf(dim_, NAN);
    char err_buf[2048] = {0};
    const int rc = cb_(ctx_, 1, static_cast<int>(dim_), q.data(), 1,
                       &lp, score_buf.data(), err_buf, sizeof(err_buf));
    if (rc > 0) {
      throw CallbackFatalError(err_buf[0] ? err_buf : "fatal error in Python target callback");
    }
    bool ok = (rc == 0) && std::isfinite(lp);
    if (ok) {
      for (std::size_t j = 0; j < dim_; ++j) {
        if (!std::isfinite(score_buf[j])) { ok = false; break; }
      }
    }
    if (!ok) {
      ++counts.invalid_calls;
      throw weftmc::NumericalError(err_buf[0] ? err_buf : "nonfinite callback log density or score");
    }
    potential = -lp;
    gradient.resize(dim_);
    for (std::size_t j = 0; j < dim_; ++j) gradient[j] = -score_buf[j];
  }

  void evaluate_batch(std::size_t m, const double* q, bool need_grad,
                      double* out_u, double* out_grad,
                      std::uint8_t* out_valid) const override {
    if (m == 0) return;
    // Filter out nonfinite input rows before invoking Python so vectorized NumPy stays clean.
    std::vector<std::size_t> finite_rows;
    finite_rows.reserve(m);
    for (std::size_t row = 0; row < m; ++row) {
      const double* qr = q + row * dim_;
      bool ok_in = true;
      for (std::size_t j = 0; j < dim_; ++j) {
        if (!std::isfinite(qr[j])) { ok_in = false; break; }
      }
      if (ok_in) {
        finite_rows.push_back(row);
      } else {
        ++counts.invalid_calls;
        out_u[row] = NAN;
        if (need_grad && out_grad) {
          for (std::size_t j = 0; j < dim_; ++j) out_grad[row * dim_ + j] = NAN;
        }
        out_valid[row] = 0;
      }
    }
    if (finite_rows.empty()) return;

    const std::size_t mf = finite_rows.size();
    const double* q_call = q;
    std::vector<double> q_packed;
    if (mf < m) {
      q_packed.resize(mf * dim_);
      for (std::size_t k = 0; k < mf; ++k) {
        std::memcpy(q_packed.data() + k * dim_, q + finite_rows[k] * dim_, dim_ * sizeof(double));
      }
      q_call = q_packed.data();
    }

    std::vector<double> lp_buf(mf, NAN);
    std::vector<double> score_buf(need_grad ? mf * dim_ : 0, NAN);
    char err_buf[2048] = {0};
    if (need_grad) counts.grad_calls += mf;
    else counts.lp_calls += mf;

    const int rc = cb_(ctx_, static_cast<int>(mf), static_cast<int>(dim_), q_call,
                       need_grad ? 1 : 0, lp_buf.data(),
                       need_grad ? score_buf.data() : nullptr, err_buf, sizeof(err_buf));
    if (rc > 0) {
      throw CallbackFatalError(err_buf[0] ? err_buf : "fatal error in Python batch callback");
    }

    if (rc < 0) {
      // One or more rows raised FloatingPointError; retry row-by-row to salvage valid rows.
      for (std::size_t k = 0; k < mf; ++k) {
        const std::size_t row = finite_rows[k];
        double lp1 = NAN;
        std::vector<double> sc1(need_grad ? dim_ : 0, NAN);
        char err1[512] = {0};
        if (need_grad) ++counts.grad_calls;
        else ++counts.lp_calls;
        const int rc1 = cb_(ctx_, 1, static_cast<int>(dim_), q_call + k * dim_,
                            need_grad ? 1 : 0, &lp1, need_grad ? sc1.data() : nullptr,
                            err1, sizeof(err1));
        if (rc1 > 0) {
          throw CallbackFatalError(err1[0] ? err1 : "fatal error in Python row callback");
        }
        bool ok1 = (rc1 == 0) && std::isfinite(lp1);
        if (ok1 && need_grad) {
          for (std::size_t j = 0; j < dim_; ++j) {
            if (!std::isfinite(sc1[j])) { ok1 = false; break; }
          }
        }
        if (!ok1) {
          ++counts.invalid_calls;
          out_u[row] = NAN;
          if (need_grad && out_grad) {
            for (std::size_t j = 0; j < dim_; ++j) out_grad[row * dim_ + j] = NAN;
          }
          out_valid[row] = 0;
        } else {
          out_u[row] = -lp1;
          if (need_grad && out_grad) {
            for (std::size_t j = 0; j < dim_; ++j) out_grad[row * dim_ + j] = -sc1[j];
          }
          out_valid[row] = 1;
        }
      }
      return;
    }

    for (std::size_t k = 0; k < mf; ++k) {
      const std::size_t row = finite_rows[k];
      bool ok = std::isfinite(lp_buf[k]);
      if (ok && need_grad) {
        for (std::size_t j = 0; j < dim_; ++j) {
          if (!std::isfinite(score_buf[k * dim_ + j])) { ok = false; break; }
        }
      }
      if (!ok) {
        ++counts.invalid_calls;
        out_u[row] = NAN;
        if (need_grad && out_grad) {
          for (std::size_t j = 0; j < dim_; ++j) out_grad[row * dim_ + j] = NAN;
        }
        out_valid[row] = 0;
      } else {
        out_u[row] = -lp_buf[k];
        if (need_grad && out_grad) {
          for (std::size_t j = 0; j < dim_; ++j) out_grad[row * dim_ + j] = -score_buf[k * dim_ + j];
        }
        out_valid[row] = 1;
      }
    }
  }
};

struct WeftPlan {
  std::size_t dimension = 0;
  int transport_mode = 2;
  bool diagonal_fallback = false;
  std::shared_ptr<const weftmc::TransportMap> map;
  std::shared_ptr<const weftmc::LowRankBasis> gaussian_basis;
  weftmc::Vec gaussian_mean;
  weftmc::Vec marginal_scales;
  weftmc::Vec conditional_scales;
  weftmc::Vec gaussian_score_res_ms;
  weftmc::Vec transport_score_res_ms;
  std::vector<std::size_t> detected_parents;
  weftmc::Vec user_initial;
  weftmc::Vec z_start;
  weftmc::Vec q_start;
  WeftEvalCounts counts{0, 0, 0};
  std::string diagnostics_json;
};

std::unique_ptr<WeftPlan> fit_stein_vi_plan_impl(const weftmc::BatchTarget& target,
                                                 WeftEvalCounts& target_counts,
                                                 int dim,
                                                 const double* initial,
                                                 const double* units_in,
                                                 const WeftSteinViConfig& cfg) {
  weftmc::require(dim > 0 && initial != nullptr, "invalid stein_vi arguments");
  const std::size_t d = static_cast<std::size_t>(dim);
  weftmc::Vec init_vec(initial, initial + d);
  weftmc::finite(init_vec, "stein_vi initial position");
  weftmc::Vec units_vec = units_in ? weftmc::Vec(units_in, units_in + d) : weftmc::Vec(d, 1.0);
  weftmc::finite(units_vec, "stein_vi coordinate units");
  for (double u : units_vec) weftmc::require(u > 0.0, "stein_vi coordinate units must be positive");

  weftmc::SteinViOptions opts;
  const std::size_t default_rank = std::min<std::size_t>(std::max<std::size_t>(d, 24), 64);
  opts.rank = cfg.rank > 0 ? std::min<std::size_t>(static_cast<std::size_t>(cfg.rank), std::min<std::size_t>(d, 128))
                           : std::min<std::size_t>(default_rank, d);
  opts.lbfgs_iterations = static_cast<std::size_t>(std::max(0, cfg.lbfgs_iterations));
  opts.lbfgs_history = static_cast<std::size_t>(std::clamp(cfg.lbfgs_history, 1, 64));
  opts.stein_passes = static_cast<std::size_t>(std::max(0, cfg.stein_passes));
  opts.holdout_pairs = static_cast<std::size_t>(std::max(8, cfg.holdout_pairs));
  opts.direction_pairs = static_cast<std::size_t>(std::max(8, cfg.direction_pairs));
  opts.fit_budget = static_cast<std::size_t>(std::max(512, cfg.fit_budget));
  opts.preserve_basin = cfg.preserve_basin != 0;
  opts.transport_mode = (cfg.transport_mode == 3) ? 2 : cfg.transport_mode;
  opts.transport_rank = (opts.transport_mode == 2)
      ? std::min<std::size_t>(static_cast<std::size_t>(std::max(0, cfg.transport_rank)), d)
      : 0;
  opts.transport_steps = static_cast<std::size_t>(std::max(0, cfg.transport_steps));
  opts.transport_iterations = static_cast<std::size_t>(std::max(1, cfg.transport_iterations));
  opts.objective_pairs = static_cast<std::size_t>(std::max(4, cfg.objective_pairs));
  opts.tau = cfg.tau > 0.0 ? cfg.tau : 0.5;
  opts.enable_hierarchical = (opts.transport_mode == 2) && (cfg.enable_hierarchical != 0);

  weftmc::RNG rng(cfg.seed ^ 0x517cc1b727220a95ULL);
  auto sv = weftmc::fit_stein_vi(target, init_vec, units_vec, rng, opts);

  if (cfg.transport_mode == 3 && d >= 2 && sv.basis) {
    // Fit explicit WoodburyConditionalTransport, lifting HierarchicalTransport if already fitted.
    const auto* hier_ptr =
        sv.map ? dynamic_cast<const weftmc::HierarchicalTransport*>(sv.map.get()) : nullptr;
    const std::size_t n_pairs = 24;
    const std::size_t m_tot = 2 * n_pairs;
    std::vector<double> q_batch(m_tot * d, 0.0);
    std::vector<weftmc::Vec> u_probes(m_tot, weftmc::Vec(d, 0.0));
    for (std::size_t k = 0; k < n_pairs; ++k) {
      weftmc::Vec base(d);
      for (std::size_t j = 0; j < d; ++j) base[j] = rng.normal();
      for (int s_idx = 0; s_idx < 2; ++s_idx) {
        const double sign = s_idx == 0 ? 1.0 : -1.0;
        const std::size_t row = 2 * k + static_cast<std::size_t>(s_idx);
        weftmc::Vec z_draw(d);
        for (std::size_t j = 0; j < d; ++j) z_draw[j] = sign * base[j];
        if (hier_ptr) {
          u_probes[row] = hier_ptr->affine_coordinates(z_draw);
          const weftmc::Vec qp = hier_ptr->forward(z_draw);
          std::memcpy(q_batch.data() + row * d, qp.data(), d * sizeof(double));
        } else {
          u_probes[row] = z_draw;
          const weftmc::Vec qp = sv.basis->apply(u_probes[row]);
          for (std::size_t j = 0; j < d; ++j) q_batch[row * d + j] = sv.mean[j] + qp[j];
        }
      }
    }
    std::vector<double> u_pot(m_tot, NAN), g_phys(m_tot * d, NAN);
    std::vector<std::uint8_t> valid(m_tot, 0);
    target.evaluate_batch(m_tot, q_batch.data(), true, u_pot.data(), g_phys.data(), valid.data());
    std::vector<weftmc::Vec> u_ok, gamma_ok;
    for (std::size_t row = 0; row < m_tot; ++row) {
      if (!valid[row]) continue;
      weftmc::Vec gp(g_phys.begin() + row * d, g_phys.begin() + (row + 1) * d);
      u_ok.push_back(u_probes[row]);
      gamma_ok.push_back(sv.basis->apply(gp, true, false));
    }
    std::shared_ptr<const weftmc::WoodburyConditionalTransport> wb_map;
    if (hier_ptr) {
      wb_map = weftmc::woodbury_detail::lift_hierarchical_to_woodbury(*hier_ptr, u_ok, gamma_ok);
    } else {
      auto wb_parents = weftmc::woodbury_detail::detect_trajectory_parents(
          u_ok, gamma_ok, sv.detected_parents);
      if (wb_parents.empty()) wb_parents.push_back(0);
      wb_map = weftmc::woodbury_detail::fit_woodbury_on_whitened_samples(
          sv.mean, sv.basis, wb_parents, u_ok, gamma_ok);
      sv.detected_parents = wb_parents;
    }
    if (wb_map) {
      sv.map = wb_map;
      sv.selected_kind = "woodbury";
      sv.transport_accepted = true;
      sv.q_start = sv.map->forward(sv.z_start);
    }
  }

  auto plan = std::make_unique<WeftPlan>();
  plan->dimension = d;
  plan->transport_mode = cfg.transport_mode;
  plan->diagonal_fallback = sv.diagonal_fallback;
  plan->map = sv.map;
  plan->gaussian_basis = sv.basis;
  plan->gaussian_mean = sv.mean;
  plan->marginal_scales = std::move(sv.marginal_scales);
  plan->conditional_scales = std::move(sv.conditional_scales);
  plan->gaussian_score_res_ms = std::move(sv.gaussian_score_residual_ms);
  plan->transport_score_res_ms = std::move(sv.transport_score_residual_ms);
  plan->detected_parents = sv.detected_parents;
  plan->user_initial = init_vec;
  plan->z_start = std::move(sv.z_start);
  plan->q_start = std::move(sv.q_start);
  plan->counts = target_counts;

  std::ostringstream js;
  js << "{"
     << "\"fitter\":\"stein_iv\""
     << ",\"threads\":" << target.threads()
     << ",\"transport_mode\":"
     << (cfg.transport_mode == 0
             ? "\"none\""
             : (cfg.transport_mode == 1
                    ? "\"affine\""
                    : (cfg.transport_mode == 3 ? "\"woodbury\"" : "\"auto\"")))
     << ",\"selected_kind\":" << json_escape(sv.selected_kind)
     << ",\"accepted\":" << (sv.transport_accepted ? "true" : "false")
     << ",\"basis_rank\":" << (plan->gaussian_basis ? plan->gaussian_basis->directions.size() : 0)
     << ",\"lbfgs_iterations\":" << sv.lbfgs_iterations
     << ",\"selected_path\":" << sv.selected_path
     << ",\"transport_steps\":" << sv.transport_steps
     << ",\"transport_iterations\":" << sv.transport_iterations
     << ",\"fit_evaluations\":" << sv.fit_evaluations
     << ",\"fitting_budget_exhausted\":" << (sv.fitting_budget_exhausted ? "true" : "false")
     << ",\"termination_reason\":" << json_escape(sv.termination_reason)
     << ",\"fallback_reason\":" << json_escape(sv.fallback_reason)
     << ",\"grad_calls\":" << plan->counts.grad_calls
     << ",\"lp_calls\":" << plan->counts.lp_calls
     << ",\"invalid_calls\":" << plan->counts.invalid_calls
     << ",\"detected_parents\":[";
  for (std::size_t k = 0; k < sv.detected_parents.size(); ++k) {
    if (k) js << ",";
    js << sv.detected_parents[k];
  }
  js << "],\"parent_couplings\":[";
  for (std::size_t k = 0; k < sv.parent_couplings.size(); ++k) {
    if (k) js << ",";
    const auto& pc = sv.parent_couplings[k];
    js << "{\"parent_index\":" << pc.parent_index
       << ",\"num_children\":" << pc.children.size()
       << ",\"mean_r2\":";
    write_json_num(js, pc.mean_r2);
    js << ",\"max_r2\":";
    write_json_num(js, pc.max_r2);
    js << ",\"log_scale_slope\":";
    write_json_num(js, pc.log_scale_slope);
    js << ",\"children\":[";
    for (std::size_t i = 0; i < pc.children.size(); ++i) {
      if (i) js << ",";
      js << pc.children[i];
    }
    js << "],\"child_r2\":[";
    for (std::size_t i = 0; i < pc.child_r2.size(); ++i) {
      if (i) js << ",";
      write_json_num(js, pc.child_r2[i]);
    }
    js << "]}";
  }
  js << "],\"stein_passes\":[";
  for (std::size_t k = 0; k < sv.passes.size(); ++k) {
    if (k) js << ",";
    const auto& pr = sv.passes[k];
    js << "{\"pass\":" << pr.pass
       << ",\"valid_pairs\":" << pr.valid_pairs
       << ",\"subspace_rank\":" << pr.subspace_rank
       << ",\"step_scale\":";
    write_json_num(js, pr.step_scale);
    js << ",\"holdout_elbo\":";
    write_json_num(js, pr.holdout_elbo);
    js << ",\"score_residual_rms\":";
    write_json_num(js, pr.score_residual_rms);
    js << ",\"accepted\":" << (pr.accepted ? "true" : "false") << "}";
  }
  js << "],\"gaussian_holdout\":";
  write_evidence_json(js, sv.gaussian_holdout);
  js << ",\"transport_holdout\":";
  write_evidence_json(js, sv.transport_holdout);
  js << ",\"selected_audit\":";
  write_evidence_json(js, sv.selected_audit);
  js << ",\"paired_holdout_improvement\":";
  write_json_num(js, sv.holdout_comparison.mean);
  js << ",\"paired_holdout_mcse\":";
  write_json_num(js, sv.holdout_comparison.mcse);
  js << "}";
  plan->diagnostics_json = js.str();
  return plan;
}

std::unique_ptr<WeftPlan> prepare_plan_impl(const weftmc::Target& target,
                                            WeftEvalCounts& target_counts,
                                            int dim,
                                            const double* initial,
                                            const double* units_in,
                                            const WeftPrepareConfig& cfg) {
  weftmc::require(dim > 0 && initial != nullptr, "invalid prepare arguments");
  const std::size_t d = static_cast<std::size_t>(dim);
  weftmc::Vec init_vec(initial, initial + d);
  weftmc::finite(init_vec, "initial chain position");
  weftmc::Vec units_vec = units_in ? weftmc::Vec(units_in, units_in + d) : weftmc::Vec(d, 1.0);
  weftmc::finite(units_vec, "initial coordinate scales");
  for (double u : units_vec) weftmc::require(u > 0, "initial coordinate scales must be positive");

  auto plan = std::make_unique<WeftPlan>();
  plan->dimension = d;
  plan->transport_mode = cfg.transport_mode;
  plan->user_initial = init_vec;

  if (cfg.transport_mode == 0) {
    auto basis = std::make_shared<weftmc::LowRankBasis>(
        weftmc::Vec(d, 1.0), std::vector<weftmc::Vec>{}, weftmc::Vec{});
    plan->map = std::make_shared<weftmc::LowRankTransport>(
        init_vec, basis, std::vector<weftmc::Vec>{}, weftmc::transport_detail::identity_parameters(0));
    plan->z_start.assign(d, 0.0);
    plan->q_start = init_vec;
    plan->counts = target_counts;
    plan->diagnostics_json =
        "{\"transport_mode\":\"none\",\"selected_kind\":\"none\",\"accepted\":false,"
        "\"rank\":0,\"detected_parents\":[],\"grad_calls\":0,\"lp_calls\":0,\"invalid_calls\":0}";
    return plan;
  }

  weftmc::require(cfg.transport_mode == 1 || cfg.transport_mode == 2 || cfg.transport_mode == 3,
                 "transport_mode must be 0 (none), 1 (affine), 2 (auto), or 3 (woodbury)");

  weftmc::TransportFitOptions fit_opts;
  fit_opts.rank = (cfg.transport_mode == 1)
                      ? 0
                      : std::min<std::size_t>(static_cast<std::size_t>(std::max(0, cfg.transport_rank)), d);
  fit_opts.direction_pairs = static_cast<std::size_t>(std::max(1, cfg.direction_pairs));
  fit_opts.objective_pairs = static_cast<std::size_t>(std::max(1, cfg.objective_pairs));
  fit_opts.steps = static_cast<std::size_t>(std::max(0, cfg.transport_steps));
  fit_opts.iterations_per_step = static_cast<std::size_t>(std::max(1, cfg.iterations_per_step));
  fit_opts.holdout_pairs = static_cast<std::size_t>(std::max(1, cfg.holdout_pairs));
  fit_opts.fit_budget = static_cast<std::size_t>(std::max(1, cfg.transport_fit_budget));
  fit_opts.tau = cfg.tau;
  fit_opts.enable_hierarchical = (cfg.transport_mode >= 2) && (cfg.enable_hierarchical != 0);

  const std::size_t pilot_history = std::clamp<std::size_t>(d < 8 ? 8 : d, 8, 48);
  weftmc::RNG rng(cfg.seed ^ 0xd1b54a32d192ed03ULL);
  const auto pilot = weftmc::transport_pilot(
      target, init_vec, units_vec, rng, fit_opts,
      static_cast<std::size_t>(std::max(1, cfg.pilot_iterations)),
      pilot_history, 8,
      static_cast<std::size_t>(std::max(0, cfg.pilot_refinements)),
      static_cast<std::size_t>(std::max(1, cfg.pilot_paths)),
      static_cast<std::size_t>(std::max(100, cfg.pilot_fit_budget)),
      static_cast<std::size_t>(std::max(0, cfg.pilot_rank)),
      static_cast<std::size_t>(std::max(1, cfg.pilot_probes)),
      cfg.preserve_basin != 0);

  plan->map = pilot.nonlinear.map;
  plan->diagonal_fallback = pilot.nonlinear.diagonal_fallback;
  plan->detected_parents = pilot.nonlinear.detected_parents;
  plan->z_start = pilot.nonlinear.z_start;
  plan->q_start = pilot.nonlinear.q_start;
  std::string selected_kind = pilot.nonlinear.selected_kind;

  if (cfg.transport_mode == 3 && d >= 2 && plan->map) {
    const auto* hier_ptr =
        dynamic_cast<const weftmc::HierarchicalTransport*>(plan->map.get());
    const auto basis_ptr = std::make_shared<weftmc::LowRankBasis>(plan->map->basis());
    const weftmc::Vec mean_vec = plan->map->mean();
    std::vector<weftmc::Vec> u_ok, gamma_ok;
    for (std::size_t k = 0; k < 24; ++k) {
      weftmc::Vec base(d);
      for (std::size_t j = 0; j < d; ++j) base[j] = rng.normal();
      for (double sign : {1.0, -1.0}) {
        weftmc::Vec z_draw = base;
        for (double& x : z_draw) x *= sign;
        weftmc::Vec u = hier_ptr ? hier_ptr->affine_coordinates(z_draw) : z_draw;
        weftmc::Vec qp = hier_ptr ? hier_ptr->forward(z_draw) : basis_ptr->apply(u);
        if (!hier_ptr) {
          for (std::size_t j = 0; j < d; ++j) qp[j] += mean_vec[j];
        }
        try {
          double up = 0.0;
          weftmc::Vec gp;
          target.evaluate(qp, up, gp);
          u_ok.push_back(std::move(u));
          gamma_ok.push_back(basis_ptr->apply(gp, true, false));
        } catch (const weftmc::NumericalError&) {
        }
      }
    }
    std::shared_ptr<const weftmc::WoodburyConditionalTransport> wb_map;
    if (hier_ptr) {
      wb_map = weftmc::woodbury_detail::lift_hierarchical_to_woodbury(*hier_ptr, u_ok, gamma_ok);
    } else {
      auto wb_parents = weftmc::woodbury_detail::detect_trajectory_parents(
          u_ok, gamma_ok, plan->detected_parents);
      if (wb_parents.empty()) wb_parents.push_back(0);
      wb_map = weftmc::woodbury_detail::fit_woodbury_on_whitened_samples(
          mean_vec, basis_ptr, wb_parents, u_ok, gamma_ok);
      plan->detected_parents = wb_parents;
    }
    if (wb_map) {
      plan->map = wb_map;
      plan->diagonal_fallback = false;
      plan->q_start = plan->map->forward(plan->z_start);
      selected_kind = "woodbury";
    }
  }

  plan->counts = target_counts;

  const auto& vp = pilot.affine;
  const auto& nl = pilot.nonlinear;
  std::ostringstream js;
  js << "{"
     << "\"transport_mode\":"
     << (cfg.transport_mode == 1 ? "\"affine\"" : (cfg.transport_mode == 3 ? "\"woodbury\"" : "\"auto\""))
     << ",\"selected_kind\":" << json_escape(selected_kind)
     << ",\"accepted\":" << (nl.accepted ? "true" : "false")
     << ",\"diagonal_fallback\":" << (nl.diagonal_fallback ? "true" : "false")
     << ",\"rank\":" << nl.rank
     << ",\"basis_rank\":" << (plan->map ? plan->map->basis().directions.size() : 0)
     << ",\"detected_parents\":[";
  for (std::size_t k = 0; k < plan->detected_parents.size(); ++k) {
    if (k) js << ",";
    js << plan->detected_parents[k];
  }
  js << "]"
     << ",\"termination_reason\":" << json_escape(nl.termination_reason)
     << ",\"fallback_reason\":" << json_escape(nl.fallback_reason)
     << ",\"fitting_budget_exhausted\":" << (nl.fitting_budget_exhausted ? "true" : "false")
     << ",\"steps\":" << nl.steps
     << ",\"iterations\":" << nl.iterations
     << ",\"affine_fit_evaluations\":" << vp.fit_evaluations
     << ",\"nonlinear_fit_evaluations\":" << nl.fit_evaluations
     << ",\"grad_calls\":" << plan->counts.grad_calls
     << ",\"lp_calls\":" << plan->counts.lp_calls
     << ",\"invalid_calls\":" << plan->counts.invalid_calls
     << ",\"variational\":{"
     << "\"selected_path\":" << vp.selected_path
     << ",\"paths\":" << vp.paths
     << ",\"failed_paths\":" << vp.failed_paths
     << ",\"iterations\":" << vp.iterations
     << ",\"refinement_iterations\":" << vp.refinement_iterations
     << ",\"candidates\":" << vp.candidates
     << ",\"invalid_candidates\":" << vp.invalid_candidates
     << ",\"training_elbo\":";
  write_json_num(js, vp.training.mean);
  js << ",\"training_mcse\":";
  write_json_num(js, vp.training.mcse);
  js << ",\"holdout_elbo\":";
  write_json_num(js, vp.holdout.mean);
  js << ",\"holdout_mcse\":";
  write_json_num(js, vp.holdout.mcse);
  js << "}"
     << ",\"affine_holdout\":";
  write_evidence_json(js, nl.affine_holdout);
  js << ",\"transport_holdout\":";
  write_evidence_json(js, nl.transport_holdout);
  js << ",\"selected_audit\":";
  write_evidence_json(js, nl.selected_audit);
  js << ",\"paired_holdout_improvement\":";
  write_json_num(js, nl.holdout_comparison.mean);
  js << ",\"paired_holdout_mcse\":";
  write_json_num(js, nl.holdout_comparison.mcse);
  js << ",\"work\":{";
  for (std::size_t j = 0; j < weftmc::preparation_phase_count; ++j) {
    if (j) js << ",";
    const auto& w = pilot.work.phases[j];
    js << json_escape(weftmc::preparation_phase_names[j]) << ":{\"attempts\":" << w.attempts
       << ",\"succeeded\":" << w.succeeded << ",\"failed\":" << w.failed << "}";
  }
  js << "}}";
  plan->diagnostics_json = js.str();
  return plan;
}

double compute_bfmi(const std::vector<double>& energies) {
  if (energies.size() < 2) return NAN;
  const std::size_t n = energies.size();
  long double mean = 0;
  for (double e : energies) mean += e;
  mean /= static_cast<long double>(n);
  long double var_sum = 0, diff_sum = 0;
  for (std::size_t i = 0; i < n; ++i) {
    const long double d = static_cast<long double>(energies[i]) - mean;
    var_sum += d * d;
    if (i > 0) {
      const long double step = static_cast<long double>(energies[i]) - energies[i - 1];
      diff_sum += step * step;
    }
  }
  if (!(var_sum > 0)) return NAN;
  const long double num = diff_sum / static_cast<long double>(n - 1);
  const long double den = var_sum / static_cast<long double>(n);
  return static_cast<double>(num / den);
}

void sample_nuts_impl(const weftmc::Target& physical_target,
                       WeftEvalCounts& target_counts,
                       const WeftPlan* plan,
                       const double* user_initial,
                       const WeftNutsConfig& cfg,
                       double* out_draws,
                       double* out_lp,
                       WeftEvalCounts* out_counts,
                       std::string& out_json) {
  weftmc::require(plan != nullptr && out_draws != nullptr && out_lp != nullptr,
                 "invalid NUTS sampling pointers");
  weftmc::require(cfg.draws > 0 && cfg.warmup >= 0, "draws must be > 0 and warmup >= 0");
  const std::size_t d = plan->dimension;
  const weftmc::Vec init_physical =
      user_initial ? weftmc::Vec(user_initial, user_initial + d) : plan->user_initial;
  weftmc::finite(init_physical, "NUTS initial physical position");

  const bool use_transport = (plan->transport_mode != 0) && bool(plan->map);
  std::unique_ptr<weftmc::TransportedTarget> transported;
  const weftmc::Target* sampling_target = &physical_target;
  if (use_transport) {
    transported = std::make_unique<weftmc::TransportedTarget>(physical_target, plan->map);
    sampling_target = transported.get();
  }

  weftmc::Vec q;
  bool start_fallback = false;
  if (use_transport) {
    if (cfg.start_policy == 1) {
      q = plan->z_start;
    } else {
      try {
        q = plan->map->inverse(init_physical);
        const double max_radius = 4.0 * std::sqrt(static_cast<double>(std::max<std::size_t>(d, 4)));
        if ( std::sqrt(weftmc::dot(q, q)) > max_radius ) {
          q = plan->z_start;
          start_fallback = true;
        } else {
          double u_check = 0, u_zstart = 0;
          weftmc::Vec g_check, g_zstart;
          sampling_target->evaluate(q, u_check, g_check);
          weftmc::finite(u_check, "initial transported potential");
          weftmc::finite(g_check, "initial transported gradient");
          sampling_target->evaluate(plan->z_start, u_zstart, g_zstart);
          if (std::isfinite(u_zstart) &&
              u_check > u_zstart + 25.0 + 2.0 * static_cast<double>(d)) {
            q = plan->z_start;
            start_fallback = true;
          }
        }
      } catch (const weftmc::NumericalError&) {
        q = plan->z_start;
        start_fallback = true;
      }
    }
  } else {
    q = (cfg.start_policy == 1) ? plan->q_start : init_physical;
  }

  weftmc::Options o;
  o.method = weftmc::Method::endpoint;
  o.max_depth = static_cast<std::size_t>(std::max(1, cfg.max_depth));
  o.min_size = static_cast<std::size_t>(std::max(2, cfg.min_size));
  o.step_size = cfg.step_size > 0 ? cfg.step_size : 0.2;
  if (d <= 4096) {
    o.selection = weftmc::Selection::progressive;
    o.tree_storage = weftmc::TreeStorage::explicit_tree;
    o.rates = weftmc::diagonal_rates({cfg.gamma >= 0 ? cfg.gamma : 0.0}, false);
  } else {
    o.selection = weftmc::Selection::categorical;
    o.tree_storage = weftmc::TreeStorage::streaming;
    o.rates = weftmc::diagonal_rates({cfg.gamma > 0 ? cfg.gamma : 0.5}, false);
  }
  o.step_jitter = std::clamp(cfg.step_jitter, 0.0, 0.99);
  o.allow_memory_depth_reduction = true;
  o.B.assign(d, 1.0);
  o.basis.reset();

  weftmc::AdaptationOptions adaptation;
  adaptation.target = (cfg.target_fidelity > 0 && cfg.target_fidelity < 1) ? cfg.target_fidelity : 0.9;
  adaptation.min_step = 1e-12;
  adaptation.probe_steps = 48;
  const std::size_t warmup_target = static_cast<std::size_t>(cfg.warmup);
  if (warmup_target >= 20) {
    const bool transient_diagonal_frame = !use_transport || plan->diagonal_fallback;
    adaptation.method = weftmc::Adaptation::diagonal;
    adaptation.local_pilot = !use_transport;
    adaptation.variational_initialization = false;
    adaptation.pilot_frame = !use_transport;
    adaptation.allow_transient_metric = transient_diagonal_frame;
    adaptation.step_guard = (cfg.step_guard != 0) && use_transport && !transient_diagonal_frame;
    adaptation.root_cache = cfg.root_cache != 0;
    adaptation.lean_brackets = (cfg.lean_brackets != 0) && !transient_diagonal_frame;
    adaptation.recovery_windows = static_cast<std::size_t>(std::max(0, cfg.recovery_windows));
    adaptation.refusal_flag = cfg.refusal_flag != 0;
  } else if (warmup_target > 0) {
    adaptation.method = weftmc::Adaptation::step_size;
    adaptation.local_pilot = false;
    adaptation.step_guard = cfg.step_guard != 0;
    adaptation.root_cache = cfg.root_cache != 0;
    adaptation.lean_brackets = cfg.lean_brackets != 0;
    adaptation.recovery_windows = 0;
    adaptation.refusal_flag = false;
  } else {
    adaptation.method = weftmc::Adaptation::none;
    adaptation.local_pilot = false;
    adaptation.step_guard = false;
    adaptation.recovery_windows = 0;
    adaptation.refusal_flag = false;
  }

  weftmc::Features features = weftmc::mean_square_features(d, 128);
  if (use_transport) {
    features = weftmc::transport_affine_features(std::move(features), plan->map);
  }

  weftmc::RNG rng(cfg.seed);
  auto make_warmup_sampler = [&](const weftmc::AdaptationOptions& adapt_cfg) {
    return std::make_unique<weftmc::WarmupSampler>(
        *sampling_target, o, features, adapt_cfg, warmup_target,
        cfg.seed ^ 0x9e3779b97f4a7c15ULL,
        cfg.seed ^ 0x6a09e667f3bcc909ULL);
  };
  auto sampler = make_warmup_sampler(adaptation);

  const std::size_t draws_target = static_cast<std::size_t>(cfg.draws);
  std::size_t retained = 0;
  std::uint64_t warmup_grad_evals = 0, retained_grad_evals = 0, probe_grad_evals = 0;
  std::uint64_t warmup_failures = 0, retained_failures = 0, cap_hits = 0;
  double sum_depth = 0, sum_states = 0, sum_fidelity = 0, max_energy_bits = 0, sum_energy_kl_bits = 0;
  std::vector<double> hamiltonians;
  hamiltonians.reserve(draws_target);

  for (std::uint64_t iter = 0; retained < draws_target; ++iter) {
    const bool is_warmup = (iter < warmup_target) || !sampler->frozen();
    weftmc::AdaptiveResult adapted;
    if (iter == 0 && adaptation.local_pilot) {
      try {
        adapted = sampler->draw(q, rng);
      } catch (const weftmc::NumericalError&) {
        adaptation.local_pilot = false;
        adaptation.pilot_frame = false;
        sampler = make_warmup_sampler(adaptation);
        adapted = sampler->draw(q, rng);
      }
    } else {
      adapted = sampler->draw(q, rng);
    }
    const weftmc::Result& r = adapted.transition;
    q = r.selected.q;
    const auto& dg = r.diagnostics;
    probe_grad_evals += adapted.probe_gradients;
    if (is_warmup) {
      warmup_grad_evals += dg.gradient_evaluations + adapted.probe_gradients;
      warmup_failures += dg.numerical_failures;
      continue;
    }
    retained_grad_evals += dg.gradient_evaluations;
    retained_failures += dg.numerical_failures;
    if (dg.hit_max_depth) ++cap_hits;
    sum_depth += static_cast<double>(dg.depth);
    sum_states += static_cast<double>(dg.built_states);
    sum_fidelity += weftmc::fidelity_observation(dg);
    max_energy_bits = std::max(max_energy_bits, dg.energy_bits);
    sum_energy_kl_bits += dg.energy_kl_bits;
    hamiltonians.push_back(r.selected.U + 0.5 * weftmc::dot(r.selected.p, r.selected.p));

    const weftmc::Vec physical_q = use_transport ? plan->map->forward(q) : q;
    const double physical_u =
        use_transport ? (r.selected.U + plan->map->log_abs_det_jacobian(q)) : r.selected.U;
    std::memcpy(out_draws + retained * d, physical_q.data(), d * sizeof(double));
    out_lp[retained] = -physical_u;
    ++retained;
  }

  if (out_counts) *out_counts = target_counts;
  const double bfmi = compute_bfmi(hamiltonians);
  const double denom = static_cast<double>(draws_target);

  std::ostringstream js;
  js << "{"
     << "\"kernel\":\"nuts\""
     << ",\"transport_used\":" << (use_transport ? "true" : "false")
     << ",\"transport_kind\":" << json_escape(use_transport ? plan->map->kind() : "none")
     << ",\"start_fallback\":" << (start_fallback ? "true" : "false")
     << ",\"final_step_size\":";
  write_json_num(js, sampler->options().step_size);
  js << ",\"step_guard\":";
  write_json_num(js, sampler->step_guard());
  js << ",\"effective_warmup\":" << sampler->schedule().total
     << ",\"recovery_attempts\":" << sampler->recovery_attempts()
     << ",\"warmup_rejections\":" << sampler->rejections()
     << ",\"flagged\":" << (sampler->flagged() ? "true" : "false")
     << ",\"flag_detail\":" << json_escape(sampler->flag_detail())
     << ",\"warmup_grad_evals\":" << warmup_grad_evals
     << ",\"retained_grad_evals\":" << retained_grad_evals
     << ",\"probe_grad_evals\":" << probe_grad_evals
     << ",\"total_grad_calls\":" << target_counts.grad_calls
     << ",\"total_lp_calls\":" << target_counts.lp_calls
     << ",\"invalid_calls\":" << target_counts.invalid_calls
     << ",\"warmup_numerical_failures\":" << warmup_failures
     << ",\"retained_numerical_failures\":" << retained_failures
     << ",\"depth_cap_hits\":" << cap_hits
     << ",\"depth_cap_fraction\":";
  write_json_num(js, static_cast<double>(cap_hits) / denom);
  js << ",\"mean_tree_depth\":";
  write_json_num(js, sum_depth / denom);
  js << ",\"mean_built_states\":";
  write_json_num(js, sum_states / denom);
  js << ",\"mean_energy_fidelity\":";
  write_json_num(js, sum_fidelity / denom);
  js << ",\"max_energy_bits\":";
  write_json_num(js, max_energy_bits);
  js << ",\"mean_energy_kl_bits\":";
  write_json_num(js, sum_energy_kl_bits / denom);
  js << ",\"bfmi\":";
  write_json_num(js, bfmi);
  js << "}";
  out_json = js.str();
}

// Lightweight physical-target tap that caches valid (q, grad) pairs evaluated during the
// current macro transition so accepted Markov states can be harvested with zero extra calls.
class RecordingPhysicalTarget final : public weftmc::Target {
  const weftmc::Target& inner_;
public:
  struct Entry {
    weftmc::Vec q;
    weftmc::Vec grad;
  };
  mutable std::vector<Entry> step_evals;

  explicit RecordingPhysicalTarget(const weftmc::Target& inner) : inner_(inner) {}

  std::size_t dimension() const override { return inner_.dimension(); }
  std::uint64_t cache_revision() const override { return inner_.cache_revision(); }

  void clear_step() const { step_evals.clear(); }

  void evaluate(const weftmc::Vec& q, double& U, weftmc::Vec& grad) const override {
    inner_.evaluate(q, U, grad);
    step_evals.push_back(Entry{q, grad});
  }

  bool find_exact(const weftmc::Vec& q_target, weftmc::Vec& out_grad) const {
    for (auto it = step_evals.rbegin(); it != step_evals.rend(); ++it) {
      if (it->q == q_target) {
        out_grad = it->grad;
        return true;
      }
    }
    return false;
  }
};

weftmc::Vec resolve_initial_latent(const weftmc::Target& sampling_target,
                                  const WeftPlan* plan,
                                  const weftmc::Vec& init_physical,
                                  bool use_transport,
                                  int start_policy,
                                  bool& start_fallback) {
  const std::size_t d = plan->dimension;
  start_fallback = false;
  if (!use_transport) {
    return (start_policy == 1) ? plan->q_start : init_physical;
  }
  if (start_policy == 1) {
    return plan->z_start;
  }
  try {
    weftmc::Vec z = plan->map->inverse(init_physical);
    const double max_radius = 4.0 * std::sqrt(static_cast<double>(std::max<std::size_t>(d, 4)));
    if (std::sqrt(weftmc::dot(z, z)) > max_radius) {
      start_fallback = true;
      return plan->z_start;
    }
    double u_check = 0.0, u_zstart = 0.0;
    weftmc::Vec g_check, g_zstart;
    sampling_target.evaluate(z, u_check, g_check);
    weftmc::finite(u_check, "initial transported potential");
    weftmc::finite(g_check, "initial transported gradient");
    sampling_target.evaluate(plan->z_start, u_zstart, g_zstart);
    if (std::isfinite(u_zstart) &&
        u_check > u_zstart + 25.0 + 2.0 * static_cast<double>(d)) {
      start_fallback = true;
      return plan->z_start;
    }
    return z;
  } catch (const weftmc::NumericalError&) {
    start_fallback = true;
    return plan->z_start;
  }
}

std::unique_ptr<WeftPlan> warmup_refit_impl(const weftmc::Target& physical_target,
                                            WeftEvalCounts& target_counts,
                                            const WeftPlan* base_plan,
                                            const double* user_initial,
                                            const WeftWarmupRefitConfig& cfg,
                                            double* out_terminal_q,
                                            WeftEvalCounts* out_counts,
                                            std::string& out_json) {
  weftmc::require(base_plan != nullptr && base_plan->map,
                 "null plan or map in warmup_refit_impl");
  const std::size_t d = base_plan->dimension;
  const std::size_t burst_steps = static_cast<std::size_t>(std::clamp(cfg.burst_steps, 20, 500));
  const weftmc::Vec init_physical =
      user_initial ? weftmc::Vec(user_initial, user_initial + d) : base_plan->user_initial;
  weftmc::finite(init_physical, "warmup_refit initial physical position");

  RecordingPhysicalTarget rec_target(physical_target);
  weftmc::TransportedTarget transported(rec_target, base_plan->map);

  bool start_fallback = false;
  weftmc::Vec z0 = resolve_initial_latent(
      transported, base_plan, init_physical, true, cfg.start_policy, start_fallback);
  rec_target.clear_step();

  weftmc::GistOptions gist_opts;
  gist_opts.macro_interval = 1.05;
  gist_opts.interval_jitter = 0.25;
  gist_opts.max_level = 8;
  gist_opts.energy_scale = 0.25;
  gist_opts.stop_tolerance = 0.35;
  gist_opts.work_penalty = 0.35;
  gist_opts.uniform_mixture = 0.04;
  gist_opts.selector = weftmc::GistSelectorMode::gibbs_sequential;

  weftmc::GistSplitKernel kernel(transported, gist_opts);
  weftmc::RNG rng(cfg.seed ^ 0x2545f4914f6cdd1dULL);

  weftmc::Vec p0(d);
  for (double& v : p0) v = rng.normal();
  std::size_t init_calls = 0;
  weftmc::GistPhasePoint current;
  try {
    current = kernel.integrator().root(z0, p0, init_calls);
  } catch (const weftmc::NumericalError&) {
    rec_target.clear_step();
    z0 = base_plan->z_start;
    current = kernel.integrator().root(z0, p0, init_calls);
  }

  weftmc::Vec cur_q = base_plan->map->forward(current.z);
  weftmc::Vec cur_g;
  if (!rec_target.find_exact(cur_q, cur_g) && !rec_target.step_evals.empty()) {
    cur_q = rec_target.step_evals.back().q;
    cur_g = rec_target.step_evals.back().grad;
  }

  std::vector<double> q_traj;
  std::vector<double> g_traj;
  q_traj.reserve(burst_steps * d);
  g_traj.reserve(burst_steps * d);

  std::size_t accepted = 0;
  double sum_level = 0.0;
  double log_tau = std::log(gist_opts.macro_interval);

  for (std::size_t iter = 0; iter < burst_steps; ++iter) {
    rec_target.clear_step();
    for (double& v : current.p) v = rng.normal();
    auto tr = kernel.transition(current, rng, iter == 0 ? init_calls : 0);
    current = tr.selected;
    sum_level += static_cast<double>(tr.selected_level);
    if (tr.accepted) {
      ++accepted;
      const weftmc::Vec cand_q = base_plan->map->forward(current.z);
      weftmc::Vec cand_g;
      if (rec_target.find_exact(cand_q, cand_g)) {
        cur_q = cand_q;
        cur_g = std::move(cand_g);
      }
    }
    if (cur_q.size() == d && cur_g.size() == d) {
      q_traj.insert(q_traj.end(), cur_q.begin(), cur_q.end());
      g_traj.insert(g_traj.end(), cur_g.begin(), cur_g.end());
    }

    // Gentle Robbins-Monro step-size tuning during the warmup burst.
    const double accept_obs = tr.valid_proposal ? std::exp(std::min(0.0, tr.log_acceptance)) : 0.0;
    const double eta = 1.0 / (static_cast<double>(iter) + 12.0);
    log_tau = std::clamp(log_tau + eta * (accept_obs - 0.80), std::log(0.10), std::log(1.42));
    kernel.set_macro_interval(std::exp(log_tau));
  }

  const std::size_t collected = q_traj.size() / d;
  auto refit = weftmc::refit_from_pi_trajectory(
      base_plan->map, base_plan->detected_parents,
      q_traj.data(), g_traj.data(), collected, d, cfg.allow_woodbury != 0);

  auto out_plan = std::make_unique<WeftPlan>();
  out_plan->dimension = d;
  out_plan->transport_mode = base_plan->transport_mode;
  out_plan->diagonal_fallback = false;
  out_plan->map = refit.map;
  out_plan->gaussian_basis = refit.basis;
  out_plan->gaussian_mean = refit.mean;
  out_plan->marginal_scales = refit.basis ? refit.basis->marginal_scales() : weftmc::Vec{};
  out_plan->conditional_scales = refit.basis ? refit.basis->conditional_scales() : weftmc::Vec{};
  out_plan->detected_parents = refit.detected_parents;
  out_plan->q_start = !refit.q_last.empty() ? refit.q_last : cur_q;
  out_plan->z_start = !refit.z_last.empty() ? refit.z_last : weftmc::Vec(d, 0.0);
  out_plan->user_initial = out_plan->q_start;
  out_plan->counts = target_counts;

  if (out_terminal_q && out_plan->q_start.size() == d) {
    std::memcpy(out_terminal_q, out_plan->q_start.data(), d * sizeof(double));
  }
  if (out_counts) *out_counts = target_counts;

  std::ostringstream js;
  js << "{"
     << "\"burst_steps\":" << burst_steps
     << ",\"collected_states\":" << collected
     << ",\"used_states\":" << refit.used_states
     << ",\"updated\":" << (refit.updated ? "true" : "false")
     << ",\"selected_kind\":" << json_escape(refit.selected_kind)
     << ",\"subspace_rank\":" << refit.subspace_rank
     << ",\"woodbury_rank\":" << refit.woodbury_rank
     << ",\"burst_accept_rate\":";
  write_json_num(js, static_cast<double>(accepted) / static_cast<double>(burst_steps));
  js << ",\"burst_mean_level\":";
  write_json_num(js, sum_level / static_cast<double>(burst_steps));
  js << ",\"initial_score_residual_rms\":";
  write_json_num(js, refit.initial_score_residual_rms);
  js << ",\"affine_score_residual_rms\":";
  write_json_num(js, refit.affine_score_residual_rms);
  js << ",\"woodbury_score_residual_rms\":";
  write_json_num(js, refit.woodbury_score_residual_rms);
  js << ",\"selected_score_residual_rms\":";
  write_json_num(js, refit.selected_score_residual_rms);
  js << ",\"detected_parents\":[";
  for (std::size_t k = 0; k < refit.detected_parents.size(); ++k) {
    if (k) js << ",";
    js << refit.detected_parents[k];
  }
  js << "],\"grad_calls\":" << target_counts.grad_calls
     << ",\"lp_calls\":" << target_counts.lp_calls
     << ",\"invalid_calls\":" << target_counts.invalid_calls
     << "}";
  out_json = js.str();
  out_plan->diagnostics_json = out_json;
  return out_plan;
}

void sample_gist_impl(const weftmc::Target& physical_target,
                      WeftEvalCounts& target_counts,
                      const WeftPlan* plan,
                      const double* user_initial,
                      const WeftGistConfig& cfg,
                      double* out_draws,
                      double* out_lp,
                      WeftEvalCounts* out_counts,
                      std::string& out_json) {
  weftmc::require(plan != nullptr && out_draws != nullptr && out_lp != nullptr,
                 "invalid GIST sampling pointers");
  weftmc::require(cfg.draws > 0 && cfg.warmup >= 0, "GIST draws must be > 0 and warmup >= 0");
  const std::size_t d = plan->dimension;
  const weftmc::Vec init_physical =
      user_initial ? weftmc::Vec(user_initial, user_initial + d) : plan->user_initial;
  weftmc::finite(init_physical, "GIST initial physical position");

  const bool use_transport = (plan->transport_mode != 0) && bool(plan->map);
  std::unique_ptr<weftmc::TransportedTarget> transported;
  const weftmc::Target* sampling_target = &physical_target;
  if (use_transport) {
    transported = std::make_unique<weftmc::TransportedTarget>(physical_target, plan->map);
    sampling_target = transported.get();
  }

  bool start_fallback = false;
  weftmc::Vec z0 = resolve_initial_latent(
      *sampling_target, plan, init_physical, use_transport, cfg.start_policy, start_fallback);

  weftmc::GistOptions opts;
  opts.macro_interval = cfg.macro_interval > 0.0 ? std::clamp(cfg.macro_interval, 0.05, 1.50) : 1.15;
  opts.interval_jitter = std::clamp(cfg.interval_jitter, 0.0, 0.90);
  opts.max_level = static_cast<std::size_t>(std::clamp(cfg.max_level > 0 ? cfg.max_level : 8, 1, 12));
  opts.energy_scale = cfg.energy_scale > 0.0 ? cfg.energy_scale : 0.25;
  opts.stop_tolerance = cfg.stop_tolerance > 0.0 ? cfg.stop_tolerance : 0.35;
  opts.work_penalty = cfg.work_penalty >= 0.0 ? cfg.work_penalty : 0.35;
  opts.uniform_mixture = (cfg.uniform_mixture > 0.0 && cfg.uniform_mixture < 1.0)
      ? cfg.uniform_mixture
      : 0.04;
  opts.sweeps_per_draw = static_cast<std::size_t>(std::clamp(cfg.sweeps_per_draw > 0 ? cfg.sweeps_per_draw : 1, 1, 16));
  opts.momentum_refresh = (cfg.momentum_refresh > 0.0 && cfg.momentum_refresh <= 1.0)
      ? cfg.momentum_refresh
      : 1.0;
  opts.selector = (cfg.selector_mode == 1)
      ? weftmc::GistSelectorMode::gibbs_full
      : weftmc::GistSelectorMode::gibbs_sequential;

  weftmc::GistSplitKernel kernel(*sampling_target, opts);
  weftmc::RNG rng(cfg.seed);

  weftmc::Vec p0(d);
  for (double& v : p0) v = rng.normal();
  std::size_t root_calls = 0;
  weftmc::GistPhasePoint current;
  try {
    current = kernel.integrator().root(z0, p0, root_calls);
  } catch (const weftmc::NumericalError&) {
    start_fallback = true;
    z0 = use_transport ? plan->z_start : plan->q_start;
    current = kernel.integrator().root(z0, p0, root_calls);
  }

  const std::size_t warmup_target = static_cast<std::size_t>(cfg.warmup);
  const std::size_t draws_target = static_cast<std::size_t>(cfg.draws);
  const std::size_t total_iters = warmup_target + draws_target;

  double log_tau = std::log(opts.macro_interval);
  double avg_log_tau = log_tau;
  const double mu_tau = log_tau + std::log(1.3);

  std::uint64_t warmup_grad_evals = root_calls;
  std::uint64_t retained_grad_evals = 0;
  std::size_t retained_accepted = 0;
  std::size_t retained_sweeps = 0;
  std::size_t max_level_used = 0;
  double sum_level = 0.0;
  double max_abs_energy_err = 0.0;
  std::vector<double> hamiltonians;
  hamiltonians.reserve(draws_target);

  const double rho_persist = (opts.momentum_refresh < 1.0)
      ? std::sqrt(std::max(0.0, 1.0 - opts.momentum_refresh * opts.momentum_refresh))
      : 0.0;
  const double sigma_innov = opts.momentum_refresh;

  for (std::size_t iter = 0; iter < total_iters; ++iter) {
    const bool is_warmup = iter < warmup_target;
    if (iter == warmup_target && warmup_target >= 10) {
      kernel.set_macro_interval(std::exp(avg_log_tau));
    }

    for (std::size_t sw = 0; sw < opts.sweeps_per_draw; ++sw) {
      if (rho_persist == 0.0) {
        for (double& v : current.p) v = rng.normal();
      } else {
        for (double& v : current.p) v = rho_persist * v + sigma_innov * rng.normal();
      }

      auto tr = kernel.transition(current, rng, 0);
      current = tr.selected;
      if (rho_persist > 0.0) {
        // Exact Horowitz unconditional momentum flip after involutive MH proposal.
        for (double& v : current.p) v = -v;
      }

      if (is_warmup) {
        warmup_grad_evals += tr.gradient_evaluations;
        const double acc_prob = tr.valid_proposal ? std::exp(std::min(0.0, tr.log_acceptance)) : 0.0;
        const double step_idx = static_cast<double>(iter * opts.sweeps_per_draw + sw + 1);
        const double eta = 1.0 / (step_idx + 15.0);
        log_tau = std::clamp(log_tau + eta * (acc_prob - 0.80), std::log(0.08), std::log(1.45));
        const double w_avg = std::pow(step_idx, -0.75);
        avg_log_tau = (1.0 - w_avg) * avg_log_tau + w_avg * std::min(mu_tau, log_tau);
        kernel.set_macro_interval(std::exp(log_tau));
      } else {
        retained_grad_evals += tr.gradient_evaluations;
        if (tr.accepted) ++retained_accepted;
        ++retained_sweeps;
        sum_level += static_cast<double>(tr.selected_level);
        max_level_used = std::max(max_level_used, tr.selected_level);
        if (std::isfinite(tr.energy_error)) {
          max_abs_energy_err = std::max(max_abs_energy_err, std::abs(tr.energy_error));
        }
      }
    }

    if (!is_warmup) {
      const std::size_t r_idx = iter - warmup_target;
      hamiltonians.push_back(current.energy());
      const weftmc::Vec physical_q = use_transport ? plan->map->forward(current.z) : current.z;
      const double physical_u =
          use_transport ? (current.U + plan->map->log_abs_det_jacobian(current.z)) : current.U;
      std::memcpy(out_draws + r_idx * d, physical_q.data(), d * sizeof(double));
      out_lp[r_idx] = -physical_u;
    }
  }

  if (out_counts) *out_counts = target_counts;
  const double bfmi = compute_bfmi(hamiltonians);
  const double sw_denom = static_cast<double>(std::max<std::size_t>(1, retained_sweeps));

  std::ostringstream js;
  js << "{"
     << "\"kernel\":\"gist\""
     << ",\"transport_used\":" << (use_transport ? "true" : "false")
     << ",\"transport_kind\":" << json_escape(use_transport ? plan->map->kind() : "none")
     << ",\"start_fallback\":" << (start_fallback ? "true" : "false")
     << ",\"flagged\":false"
     << ",\"depth_cap_fraction\":0.0"
     << ",\"final_macro_interval\":";
  write_json_num(js, kernel.options().macro_interval);
  js << ",\"accept_rate\":";
  write_json_num(js, static_cast<double>(retained_accepted) / sw_denom);
  js << ",\"mean_level\":";
  write_json_num(js, sum_level / sw_denom);
  js << ",\"max_level_used\":" << max_level_used
     << ",\"sweeps_per_draw\":" << opts.sweeps_per_draw
     << ",\"warmup_grad_evals\":" << warmup_grad_evals
     << ",\"retained_grad_evals\":" << retained_grad_evals
     << ",\"total_grad_calls\":" << target_counts.grad_calls
     << ",\"total_lp_calls\":" << target_counts.lp_calls
     << ",\"invalid_calls\":" << target_counts.invalid_calls
     << ",\"max_abs_energy_error\":";
  write_json_num(js, max_abs_energy_err);
  js << ",\"bfmi\":";
  write_json_num(js, bfmi);
  js << "}";
  out_json = js.str();
}

void copy_json_out(const std::string& src, char* out, std::size_t cap) {
  if (!out || cap == 0) return;
  if (src.size() + 1 > cap) {
    throw std::runtime_error("diagnostics JSON buffer too small");
  }
  std::memcpy(out, src.data(), src.size() + 1);
}

std::shared_ptr<weftmc::LowRankBasis> unpack_basis(int d, int r_basis,
                                                  const double* diag,
                                                  const double* dirs,
                                                  const double* mults) {
  const std::size_t dim = static_cast<std::size_t>(d);
  const std::size_t rb = static_cast<std::size_t>(r_basis);
  weftmc::Vec diag_vec(diag, diag + dim);
  std::vector<weftmc::Vec> dir_vecs(rb);
  for (std::size_t k = 0; k < rb; ++k) {
    dir_vecs[k].assign(dirs + k * dim, dirs + (k + 1) * dim);
  }
  weftmc::Vec mult_vec = rb ? weftmc::Vec(mults, mults + rb) : weftmc::Vec{};
  return std::make_shared<weftmc::LowRankBasis>(std::move(diag_vec), std::move(dir_vecs), std::move(mult_vec));
}

} // namespace

extern "C" {

int weft_prepare_stan(const void* model, void* density, void* score, void* release,
                      int dim, int sensitivity_density,
                      const double* initial, const double* units,
                      const WeftPrepareConfig* cfg,
                      void** out_plan, WeftEvalCounts* out_counts,
                      char* diag_json, std::size_t diag_cap,
                      char* err, std::size_t err_len) {
  try {
    weftmc::require(cfg != nullptr && out_plan != nullptr, "null prepare output pointer");
    BridgeStanCAbiTarget target(model, density, score, release, dim, sensitivity_density != 0);
    auto plan = prepare_plan_impl(target, target.counts, dim, initial, units, *cfg);
    if (out_counts) *out_counts = plan->counts;
    copy_json_out(plan->diagnostics_json, diag_json, diag_cap);
    *out_plan = plan.release();
    return 0;
  } catch (const std::exception& e) {
    write_err(err, err_len, e.what());
    return 1;
  } catch (...) {
    write_err(err, err_len, "unhandled C++ exception in weft_prepare_stan");
    return 1;
  }
}

int weft_prepare_callback(weft_eval_cb cb, void* ctx, int dim,
                          const double* initial, const double* units,
                          const WeftPrepareConfig* cfg,
                          void** out_plan, WeftEvalCounts* out_counts,
                          char* diag_json, std::size_t diag_cap,
                          char* err, std::size_t err_len) {
  try {
    weftmc::require(cfg != nullptr && out_plan != nullptr, "null prepare output pointer");
    CallbackCAbiTarget target(cb, ctx, dim);
    auto plan = prepare_plan_impl(target, target.counts, dim, initial, units, *cfg);
    if (out_counts) *out_counts = plan->counts;
    copy_json_out(plan->diagnostics_json, diag_json, diag_cap);
    *out_plan = plan.release();
    return 0;
  } catch (const CallbackFatalError& e) {
    write_err(err, err_len, e.what());
    return 2;
  } catch (const std::exception& e) {
    write_err(err, err_len, e.what());
    return 1;
  } catch (...) {
    write_err(err, err_len, "unhandled C++ exception in weft_prepare_callback");
    return 1;
  }
}

void weft_free_plan(void* raw_plan) {
  delete static_cast<WeftPlan*>(raw_plan);
}

int weft_fit_stein_vi_stan(int n_threads, const void* const* models,
                           void* density, void* score, void* release,
                           int dim, int sensitivity_density,
                           const double* initial, const double* units,
                           const WeftSteinViConfig* cfg,
                           void** out_plan, WeftEvalCounts* out_counts,
                           char* diag_json, std::size_t diag_cap,
                           char* err, std::size_t err_len) {
  try {
    weftmc::require(cfg != nullptr && out_plan != nullptr, "null stein_vi output pointer");
    BridgeStanBatchTarget target(n_threads, models, density, score, release,
                                 dim, sensitivity_density != 0);
    auto plan = fit_stein_vi_plan_impl(target, target.counts, dim, initial, units, *cfg);
    if (out_counts) *out_counts = plan->counts;
    copy_json_out(plan->diagnostics_json, diag_json, diag_cap);
    *out_plan = plan.release();
    return 0;
  } catch (const std::exception& e) {
    write_err(err, err_len, e.what());
    return 1;
  } catch (...) {
    write_err(err, err_len, "unhandled C++ exception in weft_fit_stein_vi_stan");
    return 1;
  }
}

int weft_fit_stein_vi_callback(weft_eval_cb cb, void* ctx, int dim, int n_threads,
                               const double* initial, const double* units,
                               const WeftSteinViConfig* cfg,
                               void** out_plan, WeftEvalCounts* out_counts,
                               char* diag_json, std::size_t diag_cap,
                               char* err, std::size_t err_len) {
  try {
    weftmc::require(cfg != nullptr && out_plan != nullptr, "null stein_vi output pointer");
    CallbackBatchTarget target(cb, ctx, dim, n_threads);
    auto plan = fit_stein_vi_plan_impl(target, target.counts, dim, initial, units, *cfg);
    if (out_counts) *out_counts = plan->counts;
    copy_json_out(plan->diagnostics_json, diag_json, diag_cap);
    *out_plan = plan.release();
    return 0;
  } catch (const CallbackFatalError& e) {
    write_err(err, err_len, e.what());
    return 2;
  } catch (const std::exception& e) {
    write_err(err, err_len, e.what());
    return 1;
  } catch (...) {
    write_err(err, err_len, "unhandled C++ exception in weft_fit_stein_vi_callback");
    return 1;
  }
}

int weft_plan_get_stein_summary(const void* raw_plan, int dim, int max_rank,
                                int* out_actual_rank,
                                double* out_mean, double* out_diag,
                                double* out_dirs, double* out_mults,
                                double* out_marg_sd, double* out_cond_sd,
                                double* out_gauss_res_ms, double* out_trans_res_ms,
                                char* err, std::size_t err_len) {
  try {
    const auto* plan = static_cast<const WeftPlan*>(raw_plan);
    weftmc::require(plan != nullptr && plan->map && static_cast<std::size_t>(dim) == plan->dimension,
                   "invalid plan or dimension in weft_plan_get_stein_summary");
    const std::size_t d = plan->dimension;
    const weftmc::LowRankBasis& basis =
        plan->gaussian_basis ? *plan->gaussian_basis : plan->map->basis();
    const weftmc::Vec& mean_vec =
        !plan->gaussian_mean.empty() ? plan->gaussian_mean : plan->map->mean();
    const std::size_t r = basis.directions.size();
    weftmc::require(max_rank >= static_cast<int>(r),
                   "max_rank buffer smaller than basis rank in weft_plan_get_stein_summary");

    if (out_actual_rank) *out_actual_rank = static_cast<int>(r);
    if (out_mean) std::memcpy(out_mean, mean_vec.data(), d * sizeof(double));
    if (out_diag) std::memcpy(out_diag, basis.diagonal.data(), d * sizeof(double));
    if (out_dirs && r > 0) {
      for (std::size_t k = 0; k < r; ++k) {
        std::memcpy(out_dirs + k * d, basis.directions[k].data(), d * sizeof(double));
      }
    }
    if (out_mults && r > 0) {
      std::memcpy(out_mults, basis.multipliers.data(), r * sizeof(double));
    }
    if (out_marg_sd) {
      const weftmc::Vec msd = !plan->marginal_scales.empty()
          ? plan->marginal_scales
          : basis.marginal_scales();
      std::memcpy(out_marg_sd, msd.data(), d * sizeof(double));
    }
    if (out_cond_sd) {
      const weftmc::Vec csd = !plan->conditional_scales.empty()
          ? plan->conditional_scales
          : basis.conditional_scales();
      std::memcpy(out_cond_sd, csd.data(), d * sizeof(double));
    }
    if (out_gauss_res_ms) {
      if (plan->gaussian_score_res_ms.size() == d) {
        std::memcpy(out_gauss_res_ms, plan->gaussian_score_res_ms.data(), d * sizeof(double));
      } else {
        for (std::size_t j = 0; j < d; ++j) out_gauss_res_ms[j] = 0.0;
      }
    }
    if (out_trans_res_ms) {
      if (plan->transport_score_res_ms.size() == d) {
        std::memcpy(out_trans_res_ms, plan->transport_score_res_ms.data(), d * sizeof(double));
      } else {
        for (std::size_t j = 0; j < d; ++j) out_trans_res_ms[j] = 0.0;
      }
    }
    return 0;
  } catch (const std::exception& e) {
    write_err(err, err_len, e.what());
    return 1;
  }
}

int weft_eval_latent_stan_mt(const void* raw_plan,
                             int n_threads, const void* const* models,
                             void* density, void* score, void* release,
                             int sensitivity_density, int n, int dim,
                             const double* z, double* out_q, double* out_lp,
                             WeftEvalCounts* out_counts,
                             char* err, std::size_t err_len) {
  try {
    const auto* plan = static_cast<const WeftPlan*>(raw_plan);
    weftmc::require(plan != nullptr && plan->map && n >= 0 && n_threads >= 1 &&
                       models != nullptr && static_cast<std::size_t>(dim) == plan->dimension,
                   "invalid arguments to weft_eval_latent_stan_mt");
    if (n == 0) {
      if (out_counts) *out_counts = WeftEvalCounts{0, 0, 0};
      return 0;
    }
    const std::size_t d = plan->dimension;
    const std::size_t nt = static_cast<std::size_t>(n_threads);
    const auto density_fn = reinterpret_cast<bs_density_fn>(density);
    const auto score_fn = reinterpret_cast<bs_score_fn>(score);
    const auto release_fn = reinterpret_cast<bs_free_fn>(release);
    const bool use_score = sensitivity_density != 0;

    for (std::size_t t = 0; t < nt; ++t) {
      weftmc::require(models[t] != nullptr, "null worker model pointer in weft_eval_latent_stan_mt");
    }

    weftmc::WorkerPool pool(nt);
    std::vector<WeftEvalCounts> worker_counts(nt, WeftEvalCounts{0, 0, 0});

    pool.parallel_rows(static_cast<std::size_t>(n),
                       [&](std::size_t tid, std::size_t begin, std::size_t end) {
      const void* mod = models[tid];
      auto& wc = worker_counts[tid];
      weftmc::Vec zi(d);
      std::vector<double> score_buf(use_score ? d : 0, NAN);

      for (std::size_t i = begin; i < end; ++i) {
        std::memcpy(zi.data(), z + i * d, d * sizeof(double));
        double* q_row = out_q + i * d;
        try {
          weftmc::Vec qi = plan->map->forward(zi);
          const double logdet = plan->map->log_abs_det_jacobian(zi);
          std::memcpy(q_row, qi.data(), d * sizeof(double));
          bool finite_q = true;
          for (std::size_t j = 0; j < d; ++j) {
            if (!std::isfinite(q_row[j])) { finite_q = false; break; }
          }
          if (!finite_q) {
            ++wc.invalid_calls;
            out_lp[i] = NAN;
            continue;
          }
          char* bs_err = nullptr;
          double phys_lp = NAN;
          int rc = 0;
          bool ok = false;
          if (use_score) {
            ++wc.grad_calls;
            rc = score_fn(mod, false, true, q_row, &phys_lp, score_buf.data(), &bs_err);
            ok = (rc == 0) && std::isfinite(phys_lp);
            if (ok) {
              for (std::size_t j = 0; j < d; ++j) {
                if (!std::isfinite(score_buf[j])) { ok = false; break; }
              }
            }
          } else {
            ++wc.lp_calls;
            rc = density_fn(mod, false, true, q_row, &phys_lp, &bs_err);
            ok = (rc == 0) && std::isfinite(phys_lp);
          }
          if (bs_err && release_fn) release_fn(bs_err);
          if (!ok) {
            ++wc.invalid_calls;
            out_lp[i] = NAN;
          } else {
            const double total = phys_lp + logdet;
            out_lp[i] = std::isfinite(total) ? total : NAN;
          }
        } catch (const weftmc::NumericalError&) {
          for (std::size_t j = 0; j < d; ++j) q_row[j] = NAN;
          out_lp[i] = NAN;
          ++wc.invalid_calls;
        }
      }
    });

    WeftEvalCounts total_counts{0, 0, 0};
    for (const auto& wc : worker_counts) {
      total_counts.grad_calls += wc.grad_calls;
      total_counts.lp_calls += wc.lp_calls;
      total_counts.invalid_calls += wc.invalid_calls;
    }
    if (out_counts) *out_counts = total_counts;
    return 0;
  } catch (const std::exception& e) {
    write_err(err, err_len, e.what());
    return 1;
  }
}

int weft_plan_get_starts(const void* raw_plan, int dim,
                         double* out_z_start, double* out_q_start,
                         char* err, std::size_t err_len) {
  try {
    const auto* plan = static_cast<const WeftPlan*>(raw_plan);
    weftmc::require(plan != nullptr && static_cast<std::size_t>(dim) == plan->dimension,
                   "invalid plan or dimension in weft_plan_get_starts");
    if (out_z_start) std::memcpy(out_z_start, plan->z_start.data(), plan->dimension * sizeof(double));
    if (out_q_start) std::memcpy(out_q_start, plan->q_start.data(), plan->dimension * sizeof(double));
    return 0;
  } catch (const std::exception& e) {
    write_err(err, err_len, e.what());
    return 1;
  }
}

int weft_plan_forward(const void* raw_plan, int n, int dim,
                      const double* z, double* out_q,
                      char* err, std::size_t err_len) {
  try {
    const auto* plan = static_cast<const WeftPlan*>(raw_plan);
    weftmc::require(plan != nullptr && plan->map && n >= 0 &&
                       static_cast<std::size_t>(dim) == plan->dimension,
                   "invalid arguments to weft_plan_forward");
    const std::size_t d = plan->dimension;
    weftmc::Vec zi(d);
    for (int i = 0; i < n; ++i) {
      std::memcpy(zi.data(), z + static_cast<std::size_t>(i) * d, d * sizeof(double));
      weftmc::Vec qi = plan->map->forward(zi);
      std::memcpy(out_q + static_cast<std::size_t>(i) * d, qi.data(), d * sizeof(double));
    }
    return 0;
  } catch (const std::exception& e) {
    write_err(err, err_len, e.what());
    return 1;
  }
}

int weft_plan_inverse(const void* raw_plan, int n, int dim,
                      const double* q, double* out_z,
                      char* err, std::size_t err_len) {
  try {
    const auto* plan = static_cast<const WeftPlan*>(raw_plan);
    weftmc::require(plan != nullptr && plan->map && n >= 0 &&
                       static_cast<std::size_t>(dim) == plan->dimension,
                   "invalid arguments to weft_plan_inverse");
    const std::size_t d = plan->dimension;
    weftmc::Vec qi(d);
    for (int i = 0; i < n; ++i) {
      std::memcpy(qi.data(), q + static_cast<std::size_t>(i) * d, d * sizeof(double));
      weftmc::Vec zi = plan->map->inverse(qi);
      std::memcpy(out_z + static_cast<std::size_t>(i) * d, zi.data(), d * sizeof(double));
    }
    return 0;
  } catch (const std::exception& e) {
    write_err(err, err_len, e.what());
    return 1;
  }
}

int weft_evaluate_latent_stan(const void* raw_plan,
                              const void* model, void* density, void* score, void* release,
                              int sensitivity_density, int n, int dim,
                              const double* z, double* out_q, double* out_lp,
                              WeftEvalCounts* out_counts,
                              char* err, std::size_t err_len) {
  try {
    const auto* plan = static_cast<const WeftPlan*>(raw_plan);
    weftmc::require(plan != nullptr && plan->map && n >= 0 &&
                       static_cast<std::size_t>(dim) == plan->dimension,
                   "invalid arguments to weft_evaluate_latent_stan");
    BridgeStanCAbiTarget target(model, density, score, release, dim, sensitivity_density != 0);
    const std::size_t d = plan->dimension;
    weftmc::Vec zi(d);
    for (int i = 0; i < n; ++i) {
      std::memcpy(zi.data(), z + static_cast<std::size_t>(i) * d, d * sizeof(double));
      double* q_row = out_q + static_cast<std::size_t>(i) * d;
      try {
        weftmc::Vec qi = plan->map->forward(zi);
        const double logdet = plan->map->log_abs_det_jacobian(zi);
        std::memcpy(q_row, qi.data(), d * sizeof(double));
        double phys_lp = NAN;
        if (target.evaluate_logp_row(q_row, phys_lp)) {
          const double total = phys_lp + logdet;
          out_lp[i] = std::isfinite(total) ? total : NAN;
        } else {
          out_lp[i] = NAN;
        }
      } catch (const weftmc::NumericalError&) {
        for (std::size_t j = 0; j < d; ++j) q_row[j] = NAN;
        out_lp[i] = NAN;
        ++target.counts.invalid_calls;
      }
    }
    if (out_counts) *out_counts = target.counts;
    return 0;
  } catch (const std::exception& e) {
    write_err(err, err_len, e.what());
    return 1;
  }
}

int weft_evaluate_latent_callback(const void* raw_plan,
                                  weft_eval_cb cb, void* ctx, int n, int dim,
                                  const double* z, double* out_q, double* out_lp,
                                  WeftEvalCounts* out_counts,
                                  char* err, std::size_t err_len) {
  try {
    const auto* plan = static_cast<const WeftPlan*>(raw_plan);
    weftmc::require(plan != nullptr && plan->map && n >= 0 &&
                       static_cast<std::size_t>(dim) == plan->dimension,
                   "invalid arguments to weft_evaluate_latent_callback");
    CallbackCAbiTarget target(cb, ctx, dim);
    const std::size_t d = plan->dimension;
    std::vector<double> logdets(static_cast<std::size_t>(n), NAN);
    std::vector<int> valid_indices;
    valid_indices.reserve(static_cast<std::size_t>(n));
    weftmc::Vec zi(d);
    for (int i = 0; i < n; ++i) {
      std::memcpy(zi.data(), z + static_cast<std::size_t>(i) * d, d * sizeof(double));
      double* q_row = out_q + static_cast<std::size_t>(i) * d;
      try {
        weftmc::Vec qi = plan->map->forward(zi);
        logdets[static_cast<std::size_t>(i)] = plan->map->log_abs_det_jacobian(zi);
        std::memcpy(q_row, qi.data(), d * sizeof(double));
        valid_indices.push_back(i);
      } catch (const weftmc::NumericalError&) {
        for (std::size_t j = 0; j < d; ++j) q_row[j] = NAN;
        out_lp[i] = NAN;
        ++target.counts.invalid_calls;
      }
    }
    if (static_cast<int>(valid_indices.size()) == n) {
      target.evaluate_logp_batch(n, out_q, out_lp);
      for (int i = 0; i < n; ++i) {
        if (std::isfinite(out_lp[i])) {
          const double total = out_lp[i] + logdets[static_cast<std::size_t>(i)];
          out_lp[i] = std::isfinite(total) ? total : NAN;
        } else {
          out_lp[i] = NAN;
        }
      }
    } else if (!valid_indices.empty()) {
      const int vn = static_cast<int>(valid_indices.size());
      std::vector<double> packed_q(static_cast<std::size_t>(vn) * d);
      std::vector<double> packed_lp(static_cast<std::size_t>(vn), NAN);
      for (int k = 0; k < vn; ++k) {
        const int idx = valid_indices[static_cast<std::size_t>(k)];
        std::memcpy(packed_q.data() + static_cast<std::size_t>(k) * d,
                    out_q + static_cast<std::size_t>(idx) * d, d * sizeof(double));
      }
      target.evaluate_logp_batch(vn, packed_q.data(), packed_lp.data());
      for (int k = 0; k < vn; ++k) {
        const int idx = valid_indices[static_cast<std::size_t>(k)];
        if (std::isfinite(packed_lp[static_cast<std::size_t>(k)])) {
          const double total =
              packed_lp[static_cast<std::size_t>(k)] + logdets[static_cast<std::size_t>(idx)];
          out_lp[idx] = std::isfinite(total) ? total : NAN;
        } else {
          out_lp[idx] = NAN;
        }
      }
    }
    if (out_counts) *out_counts = target.counts;
    return 0;
  } catch (const CallbackFatalError& e) {
    write_err(err, err_len, e.what());
    return 2;
  } catch (const std::exception& e) {
    write_err(err, err_len, e.what());
    return 1;
  }
}

int weft_sample_nuts_stan(const void* raw_plan,
                           const void* model, void* density, void* score, void* release,
                           int sensitivity_density,
                           const double* user_initial,
                           const WeftNutsConfig* cfg,
                           double* out_draws, double* out_lp,
                           WeftEvalCounts* out_counts,
                           char* diag_json, std::size_t diag_cap,
                           char* err, std::size_t err_len) {
  try {
    const auto* plan = static_cast<const WeftPlan*>(raw_plan);
    weftmc::require(plan != nullptr && cfg != nullptr, "null plan or config in weft_sample_nuts_stan");
    BridgeStanCAbiTarget target(model, density, score, release,
                                static_cast<int>(plan->dimension), sensitivity_density != 0);
    std::string json_str;
    sample_nuts_impl(target, target.counts, plan, user_initial, *cfg,
                      out_draws, out_lp, out_counts, json_str);
    copy_json_out(json_str, diag_json, diag_cap);
    return 0;
  } catch (const std::exception& e) {
    write_err(err, err_len, e.what());
    return 1;
  } catch (...) {
    write_err(err, err_len, "unhandled C++ exception in weft_sample_nuts_stan");
    return 1;
  }
}

int weft_sample_nuts_callback(const void* raw_plan,
                               weft_eval_cb cb, void* ctx,
                               const double* user_initial,
                               const WeftNutsConfig* cfg,
                               double* out_draws, double* out_lp,
                               WeftEvalCounts* out_counts,
                               char* diag_json, std::size_t diag_cap,
                               char* err, std::size_t err_len) {
  try {
    const auto* plan = static_cast<const WeftPlan*>(raw_plan);
    weftmc::require(plan != nullptr && cfg != nullptr,
                   "null plan or config in weft_sample_nuts_callback");
    CallbackCAbiTarget target(cb, ctx, static_cast<int>(plan->dimension));
    std::string json_str;
    sample_nuts_impl(target, target.counts, plan, user_initial, *cfg,
                      out_draws, out_lp, out_counts, json_str);
    copy_json_out(json_str, diag_json, diag_cap);
    return 0;
  } catch (const CallbackFatalError& e) {
    write_err(err, err_len, e.what());
    return 2;
  } catch (const std::exception& e) {
    write_err(err, err_len, e.what());
    return 1;
  } catch (...) {
    write_err(err, err_len, "unhandled C++ exception in weft_sample_nuts_callback");
    return 1;
  }
}

/* Direct transport inspection and test hooks for exact Jacobian / gradient verification. */

int weft_create_low_rank_plan(int dim, int r_basis,
                              const double* mean, const double* basis_diag,
                              const double* basis_dirs, const double* basis_mults,
                              int r_trans, const double* trans_dirs,
                              int n_params, const double* packed_params,
                              void** out_plan, char* err, std::size_t err_len) {
  try {
    weftmc::require(dim > 0 && r_basis >= 0 && r_trans >= 0 && out_plan != nullptr,
                   "invalid low-rank plan dimensions");
    const std::size_t d = static_cast<std::size_t>(dim);
    const std::size_t rt = static_cast<std::size_t>(r_trans);
    auto basis = unpack_basis(dim, r_basis, basis_diag, basis_dirs, basis_mults);
    weftmc::Vec mean_vec(mean, mean + d);
    std::vector<weftmc::Vec> dirs(rt);
    for (std::size_t k = 0; k < rt; ++k) {
      dirs[k].assign(trans_dirs + k * d, trans_dirs + (k + 1) * d);
    }
    weftmc::Vec params_vec(packed_params, packed_params + n_params);
    auto plan = std::make_unique<WeftPlan>();
    plan->dimension = d;
    plan->transport_mode = 2;
    plan->map = std::make_shared<weftmc::LowRankTransport>(
        std::move(mean_vec), std::move(basis), std::move(dirs), params_vec);
    plan->z_start.assign(d, 0.0);
    plan->q_start = plan->map->forward(plan->z_start);
    plan->user_initial = plan->q_start;
    *out_plan = plan.release();
    return 0;
  } catch (const std::exception& e) {
    write_err(err, err_len, e.what());
    return 1;
  }
}

int weft_create_hierarchical_plan(int dim, int r_basis,
                                  const double* mean, const double* basis_diag,
                                  const double* basis_dirs, const double* basis_mults,
                                  int r_parents, const int* parents,
                                  int m_fibers, const int* fibers,
                                  int n_params, const double* packed_params,
                                  void** out_plan, char* err, std::size_t err_len) {
  try {
    weftmc::require(dim > 1 && r_basis >= 0 && r_parents > 0 && m_fibers > 0 && out_plan != nullptr,
                   "invalid hierarchical plan dimensions");
    const std::size_t d = static_cast<std::size_t>(dim);
    auto basis = unpack_basis(dim, r_basis, basis_diag, basis_dirs, basis_mults);
    weftmc::Vec mean_vec(mean, mean + d);
    std::vector<std::size_t> par_idx(static_cast<std::size_t>(r_parents));
    for (int k = 0; k < r_parents; ++k) par_idx[static_cast<std::size_t>(k)] = static_cast<std::size_t>(parents[k]);
    std::vector<std::size_t> fib_idx(static_cast<std::size_t>(m_fibers));
    for (int i = 0; i < m_fibers; ++i) fib_idx[static_cast<std::size_t>(i)] = static_cast<std::size_t>(fibers[i]);
    weftmc::Vec params_vec(packed_params, packed_params + n_params);
    auto plan = std::make_unique<WeftPlan>();
    plan->dimension = d;
    plan->transport_mode = 2;
    plan->map = std::make_shared<weftmc::HierarchicalTransport>(
        std::move(mean_vec), std::move(basis), std::move(par_idx), std::move(fib_idx), params_vec);
    plan->z_start.assign(d, 0.0);
    plan->q_start = plan->map->forward(plan->z_start);
    plan->user_initial = plan->q_start;
    *out_plan = plan.release();
    return 0;
  } catch (const std::exception& e) {
    write_err(err, err_len, e.what());
    return 1;
  }
}

int weft_plan_jacobian_ops(const void* raw_plan, int dim,
                           const double* z, const double* phys_grad,
                           double* out_logdet, double* out_pullback, double* out_logdet_grad,
                           char* err, std::size_t err_len) {
  try {
    const auto* plan = static_cast<const WeftPlan*>(raw_plan);
    weftmc::require(plan != nullptr && plan->map && static_cast<std::size_t>(dim) == plan->dimension,
                   "invalid plan or dimension in weft_plan_jacobian_ops");
    const std::size_t d = plan->dimension;
    const weftmc::Vec z_vec(z, z + d);
    const weftmc::Vec g_vec(phys_grad, phys_grad + d);
    if (out_logdet) *out_logdet = plan->map->log_abs_det_jacobian(z_vec);
    if (out_pullback) {
      const weftmc::Vec pb = plan->map->pullback(z_vec, g_vec);
      std::memcpy(out_pullback, pb.data(), d * sizeof(double));
    }
    if (out_logdet_grad) {
      const weftmc::Vec ldg = plan->map->log_abs_det_gradient(z_vec);
      std::memcpy(out_logdet_grad, ldg.data(), d * sizeof(double));
    }
    return 0;
  } catch (const std::exception& e) {
    write_err(err, err_len, e.what());
    return 1;
  }
}

int weft_eval_low_rank_objective_callback(weft_eval_cb cb, void* ctx,
                                          int dim, int r_basis,
                                          const double* mean, const double* basis_diag,
                                          const double* basis_dirs, const double* basis_mults,
                                          int r_trans, const double* trans_dirs,
                                          int n_params, const double* previous_params,
                                          const double* eval_params,
                                          int pairs, std::uint64_t seed, double tau,
                                          double* out_obj, double* out_grad,
                                          char* err, std::size_t err_len) {
  try {
    CallbackCAbiTarget target(cb, ctx, dim);
    const std::size_t d = static_cast<std::size_t>(dim);
    const std::size_t rt = static_cast<std::size_t>(r_trans);
    auto basis = unpack_basis(dim, r_basis, basis_diag, basis_dirs, basis_mults);
    weftmc::Vec mean_vec(mean, mean + d);
    std::vector<weftmc::Vec> dirs(rt);
    for (std::size_t k = 0; k < rt; ++k) {
      dirs[k].assign(trans_dirs + k * d, trans_dirs + (k + 1) * d);
    }
    weftmc::Vec prev_vec(previous_params, previous_params + n_params);
    weftmc::Vec val_vec(eval_params, eval_params + n_params);
    weftmc::SharedCouplingTransportObjective obj(
        target, mean_vec, *basis, dirs, std::move(prev_vec),
        static_cast<std::size_t>(pairs), seed, tau);
    double val = NAN;
    weftmc::Vec grad;
    obj.evaluate(val_vec, val, grad);
    if (out_obj) *out_obj = val;
    if (out_grad) std::memcpy(out_grad, grad.data(), grad.size() * sizeof(double));
    return 0;
  } catch (const std::exception& e) {
    write_err(err, err_len, e.what());
    return 1;
  }
}

int weft_eval_hierarchical_objective_callback(weft_eval_cb cb, void* ctx,
                                              int dim, int r_basis,
                                              const double* mean, const double* basis_diag,
                                              const double* basis_dirs, const double* basis_mults,
                                              int r_parents, const int* parents,
                                              int m_fibers, const int* fibers,
                                              int n_params, const double* previous_params,
                                              const double* eval_params,
                                              int pairs, std::uint64_t seed,
                                              double tau, double location_ridge,
                                              double* out_obj, double* out_grad,
                                              char* err, std::size_t err_len) {
  try {
    CallbackCAbiTarget target(cb, ctx, dim);
    const std::size_t d = static_cast<std::size_t>(dim);
    auto basis = unpack_basis(dim, r_basis, basis_diag, basis_dirs, basis_mults);
    weftmc::Vec mean_vec(mean, mean + d);
    std::vector<std::size_t> par_idx(static_cast<std::size_t>(r_parents));
    for (int k = 0; k < r_parents; ++k) par_idx[static_cast<std::size_t>(k)] = static_cast<std::size_t>(parents[k]);
    std::vector<std::size_t> fib_idx(static_cast<std::size_t>(m_fibers));
    for (int i = 0; i < m_fibers; ++i) fib_idx[static_cast<std::size_t>(i)] = static_cast<std::size_t>(fibers[i]);
    weftmc::Vec prev_vec(previous_params, previous_params + n_params);
    weftmc::Vec val_vec(eval_params, eval_params + n_params);
    weftmc::HierarchicalTransportObjective obj(
        target, mean_vec, *basis, par_idx, fib_idx, std::move(prev_vec),
        static_cast<std::size_t>(pairs), seed, tau, location_ridge);
    double val = NAN;
    weftmc::Vec grad;
    obj.evaluate(val_vec, val, grad);
    if (out_obj) *out_obj = val;
    if (out_grad) std::memcpy(out_grad, grad.data(), grad.size() * sizeof(double));
    return 0;
  } catch (const std::exception& e) {
    write_err(err, err_len, e.what());
    return 1;
  }
}

int weft_warmup_refit_stan(const void* raw_plan,
                           const void* model, void* density, void* score, void* release,
                           int sensitivity_density,
                           const double* user_initial,
                           const WeftWarmupRefitConfig* cfg,
                           void** out_plan, double* out_terminal_q,
                           WeftEvalCounts* out_counts,
                           char* diag_json, std::size_t diag_cap,
                           char* err, std::size_t err_len) {
  try {
    const auto* plan = static_cast<const WeftPlan*>(raw_plan);
    weftmc::require(plan != nullptr && cfg != nullptr && out_plan != nullptr,
                   "null arguments in weft_warmup_refit_stan");
    BridgeStanCAbiTarget target(model, density, score, release,
                                static_cast<int>(plan->dimension), sensitivity_density != 0);
    std::string json_str;
    auto new_plan = warmup_refit_impl(target, target.counts, plan, user_initial, *cfg,
                                      out_terminal_q, out_counts, json_str);
    copy_json_out(json_str, diag_json, diag_cap);
    *out_plan = new_plan.release();
    return 0;
  } catch (const std::exception& e) {
    write_err(err, err_len, e.what());
    return 1;
  } catch (...) {
    write_err(err, err_len, "unhandled C++ exception in weft_warmup_refit_stan");
    return 1;
  }
}

int weft_warmup_refit_callback(const void* raw_plan,
                               weft_eval_cb cb, void* ctx,
                               const double* user_initial,
                               const WeftWarmupRefitConfig* cfg,
                               void** out_plan, double* out_terminal_q,
                               WeftEvalCounts* out_counts,
                               char* diag_json, std::size_t diag_cap,
                               char* err, std::size_t err_len) {
  try {
    const auto* plan = static_cast<const WeftPlan*>(raw_plan);
    weftmc::require(plan != nullptr && cfg != nullptr && out_plan != nullptr,
                   "null arguments in weft_warmup_refit_callback");
    CallbackCAbiTarget target(cb, ctx, static_cast<int>(plan->dimension));
    std::string json_str;
    auto new_plan = warmup_refit_impl(target, target.counts, plan, user_initial, *cfg,
                                      out_terminal_q, out_counts, json_str);
    copy_json_out(json_str, diag_json, diag_cap);
    *out_plan = new_plan.release();
    return 0;
  } catch (const CallbackFatalError& e) {
    write_err(err, err_len, e.what());
    return 2;
  } catch (const std::exception& e) {
    write_err(err, err_len, e.what());
    return 1;
  } catch (...) {
    write_err(err, err_len, "unhandled C++ exception in weft_warmup_refit_callback");
    return 1;
  }
}

int weft_refit_trajectory_plan(const void* raw_plan,
                               int n_states, int dim,
                               const double* q_traj, const double* g_traj,
                               int allow_woodbury,
                               void** out_plan,
                               char* diag_json, std::size_t diag_cap,
                               char* err, std::size_t err_len) {
  try {
    const auto* plan = static_cast<const WeftPlan*>(raw_plan);
    weftmc::require(plan != nullptr && plan->map && out_plan != nullptr &&
                       n_states > 0 && static_cast<std::size_t>(dim) == plan->dimension,
                   "invalid arguments in weft_refit_trajectory_plan");
    const std::size_t d = plan->dimension;
    auto refit = weftmc::refit_from_pi_trajectory(
        plan->map, plan->detected_parents, q_traj, g_traj,
        static_cast<std::size_t>(n_states), d, allow_woodbury != 0);
    auto new_plan = std::make_unique<WeftPlan>();
    new_plan->dimension = d;
    new_plan->transport_mode = plan->transport_mode;
    new_plan->map = refit.map;
    new_plan->gaussian_basis = refit.basis;
    new_plan->gaussian_mean = refit.mean;
    new_plan->marginal_scales = refit.basis ? refit.basis->marginal_scales() : weftmc::Vec{};
    new_plan->conditional_scales = refit.basis ? refit.basis->conditional_scales() : weftmc::Vec{};
    new_plan->detected_parents = refit.detected_parents;
    new_plan->z_start = !refit.z_last.empty() ? refit.z_last : weftmc::Vec(d, 0.0);
    new_plan->q_start = !refit.q_last.empty() ? refit.q_last : new_plan->map->forward(new_plan->z_start);
    new_plan->user_initial = new_plan->q_start;

    std::ostringstream js;
    js << "{\"used_states\":" << refit.used_states
       << ",\"updated\":" << (refit.updated ? "true" : "false")
       << ",\"selected_kind\":" << json_escape(refit.selected_kind)
       << ",\"subspace_rank\":" << refit.subspace_rank
       << ",\"woodbury_rank\":" << refit.woodbury_rank
       << ",\"initial_score_residual_rms\":";
    write_json_num(js, refit.initial_score_residual_rms);
    js << ",\"selected_score_residual_rms\":";
    write_json_num(js, refit.selected_score_residual_rms);
    js << "}";
    new_plan->diagnostics_json = js.str();
    copy_json_out(new_plan->diagnostics_json, diag_json, diag_cap);
    *out_plan = new_plan.release();
    return 0;
  } catch (const std::exception& e) {
    write_err(err, err_len, e.what());
    return 1;
  }
}

int weft_sample_gist_stan(const void* raw_plan,
                          const void* model, void* density, void* score, void* release,
                          int sensitivity_density,
                          const double* user_initial,
                          const WeftGistConfig* cfg,
                          double* out_draws, double* out_lp,
                          WeftEvalCounts* out_counts,
                          char* diag_json, std::size_t diag_cap,
                          char* err, std::size_t err_len) {
  try {
    const auto* plan = static_cast<const WeftPlan*>(raw_plan);
    weftmc::require(plan != nullptr && cfg != nullptr, "null plan or config in weft_sample_gist_stan");
    BridgeStanCAbiTarget target(model, density, score, release,
                                static_cast<int>(plan->dimension), sensitivity_density != 0);
    std::string json_str;
    sample_gist_impl(target, target.counts, plan, user_initial, *cfg,
                     out_draws, out_lp, out_counts, json_str);
    copy_json_out(json_str, diag_json, diag_cap);
    return 0;
  } catch (const std::exception& e) {
    write_err(err, err_len, e.what());
    return 1;
  } catch (...) {
    write_err(err, err_len, "unhandled C++ exception in weft_sample_gist_stan");
    return 1;
  }
}

int weft_sample_gist_callback(const void* raw_plan,
                              weft_eval_cb cb, void* ctx,
                              const double* user_initial,
                              const WeftGistConfig* cfg,
                              double* out_draws, double* out_lp,
                              WeftEvalCounts* out_counts,
                              char* diag_json, std::size_t diag_cap,
                              char* err, std::size_t err_len) {
  try {
    const auto* plan = static_cast<const WeftPlan*>(raw_plan);
    weftmc::require(plan != nullptr && cfg != nullptr,
                   "null plan or config in weft_sample_gist_callback");
    CallbackCAbiTarget target(cb, ctx, static_cast<int>(plan->dimension));
    std::string json_str;
    sample_gist_impl(target, target.counts, plan, user_initial, *cfg,
                     out_draws, out_lp, out_counts, json_str);
    copy_json_out(json_str, diag_json, diag_cap);
    return 0;
  } catch (const CallbackFatalError& e) {
    write_err(err, err_len, e.what());
    return 2;
  } catch (const std::exception& e) {
    write_err(err, err_len, e.what());
    return 1;
  } catch (...) {
    write_err(err, err_len, "unhandled C++ exception in weft_sample_gist_callback");
    return 1;
  }
}

int weft_create_woodbury_plan(int dim, int r_basis,
                              const double* mean, const double* basis_diag,
                              const double* basis_dirs, const double* basis_mults,
                              int p_parents, const int* parents,
                              int q_fibers, const int* fibers,
                              const double* lambda0,
                              int r_woodbury, const double* U_row_major,
                              const double* linear_rhs,
                              int n_params, const double* packed_params,
                              void** out_plan, char* err, std::size_t err_len) {
  try {
    weftmc::require(dim > 1 && r_basis >= 0 && p_parents > 0 && q_fibers > 0 &&
                       r_woodbury >= 0 && out_plan != nullptr,
                   "invalid Woodbury plan dimensions");
    const std::size_t d = static_cast<std::size_t>(dim);
    const std::size_t p = static_cast<std::size_t>(p_parents);
    const std::size_t q = static_cast<std::size_t>(q_fibers);
    const std::size_t r_wb = static_cast<std::size_t>(r_woodbury);

    auto basis = unpack_basis(dim, r_basis, basis_diag, basis_dirs, basis_mults);
    weftmc::Vec mean_vec(mean, mean + d);
    std::vector<std::size_t> par_idx(p), fib_idx(q);
    for (std::size_t j = 0; j < p; ++j) par_idx[j] = static_cast<std::size_t>(parents[j]);
    for (std::size_t i = 0; i < q; ++i) fib_idx[i] = static_cast<std::size_t>(fibers[i]);

    weftmc::Vec lam0_vec(lambda0, lambda0 + q);
    weftmc::Vec U_vec = (r_wb > 0 && U_row_major)
        ? weftmc::Vec(U_row_major, U_row_major + q * r_wb)
        : weftmc::Vec{};
    weftmc::Vec rhs_vec = linear_rhs ? weftmc::Vec(linear_rhs, linear_rhs + q) : weftmc::Vec(q, 0.0);
    weftmc::Vec params_vec(packed_params, packed_params + n_params);

    auto plan = std::make_unique<WeftPlan>();
    plan->dimension = d;
    plan->transport_mode = 3;
    plan->detected_parents = par_idx;
    plan->map = std::make_shared<weftmc::WoodburyConditionalTransport>(
        std::move(mean_vec), std::move(basis), std::move(par_idx), std::move(fib_idx),
        std::move(lam0_vec), r_wb, std::move(U_vec), std::move(rhs_vec), params_vec);
    plan->z_start.assign(d, 0.0);
    plan->q_start = plan->map->forward(plan->z_start);
    plan->user_initial = plan->q_start;
    *out_plan = plan.release();
    return 0;
  } catch (const std::exception& e) {
    write_err(err, err_len, e.what());
    return 1;
  }
}

int weft_woodbury_capacitance_cholesky(const void* raw_plan,
                                       int p_parents, const double* h,
                                       int r_woodbury, double* out_L,
                                       char* err, std::size_t err_len) {
  try {
    const auto* plan = static_cast<const WeftPlan*>(raw_plan);
    weftmc::require(plan != nullptr && plan->map && out_L != nullptr,
                   "null plan or output buffer in weft_woodbury_capacitance_cholesky");
    const auto* wb = dynamic_cast<const weftmc::WoodburyConditionalTransport*>(plan->map.get());
    weftmc::require(wb != nullptr, "plan map is not a WoodburyConditionalTransport");
    weftmc::require(static_cast<std::size_t>(p_parents) == wb->parent_count() &&
                       static_cast<std::size_t>(r_woodbury) == wb->rank(),
                   "parent or Woodbury rank mismatch in weft_woodbury_capacitance_cholesky");
    const weftmc::Vec h_vec(h, h + p_parents);
    const weftmc::Vec L = wb->capacitance_cholesky(h_vec);
    if (!L.empty()) {
      std::memcpy(out_L, L.data(), L.size() * sizeof(double));
    }
    return 0;
  } catch (const std::exception& e) {
    write_err(err, err_len, e.what());
    return 1;
  }
}

int weft_gist_involution_check_callback(weft_eval_cb cb, void* ctx, int dim,
                                        const double* z_in, const double* p_in,
                                        int level, double tau,
                                        double* out_z, double* out_p,
                                        double* out_energy_error,
                                        double* out_energy_span,
                                        int* out_grad_calls,
                                        int* out_valid,
                                        char* err, std::size_t err_len) {
  try {
    CallbackCAbiTarget target(cb, ctx, dim);
    const std::size_t d = static_cast<std::size_t>(dim);
    weftmc::GistSplitIntegrator integrator(target);
    weftmc::Vec z0(z_in, z_in + d), p0(p_in, p_in + d);
    std::size_t calls = 0;
    const auto root = integrator.root(std::move(z0), std::move(p0), calls);
    const auto rec = integrator.involution(root, static_cast<std::size_t>(level), tau);
    calls += rec.gradient_evaluations;
    if (out_valid) *out_valid = rec.valid ? 1 : 0;
    if (out_grad_calls) *out_grad_calls = static_cast<int>(calls);
    if (rec.valid) {
      if (out_z) std::memcpy(out_z, rec.endpoint.z.data(), d * sizeof(double));
      if (out_p) std::memcpy(out_p, rec.endpoint.p.data(), d * sizeof(double));
      if (out_energy_error) *out_energy_error = rec.energy_error;
      if (out_energy_span) *out_energy_span = rec.energy_span;
    }
    return 0;
  } catch (const CallbackFatalError& e) {
    write_err(err, err_len, e.what());
    return 2;
  } catch (const std::exception& e) {
    write_err(err, err_len, e.what());
    return 1;
  }
}

int weft_refine_vi_stan(const void* raw_plan,
                        int n_threads, const void* const* models,
                        void* density, void* score, void* release,
                        int sensitivity_density,
                        const double* initial_states,
                        const WeftViRefineConfig* cfg,
                        double* out_draws_3d,
                        double* out_interleaved,
                        double* out_lp_2d,
                        WeftEvalCounts* out_counts,
                        char* diag_json, std::size_t diag_cap,
                        char* err, std::size_t err_len) {
  try {
    const auto* plan = static_cast<const WeftPlan*>(raw_plan);
    weftmc::require(plan != nullptr && plan->map && cfg != nullptr &&
                       models != nullptr && initial_states != nullptr &&
                       out_draws_3d != nullptr && out_interleaved != nullptr &&
                       out_lp_2d != nullptr && cfg->chains >= 1 &&
                       cfg->draws_per_chain >= 1 && cfg->warmup >= 0,
                   "invalid arguments in weft_refine_vi_stan");
    const std::size_t d = plan->dimension;
    WeftPlan affine_holder;
    const WeftPlan* exec_plan = plan;
    if (plan->gaussian_basis && plan->gaussian_mean.size() == d &&
        std::string(plan->map->kind()) != "affine") {
      affine_holder = *plan;
      affine_holder.map = std::make_shared<weftmc::LowRankTransport>(
          plan->gaussian_mean, plan->gaussian_basis,
          std::vector<weftmc::Vec>{}, weftmc::transport_detail::identity_parameters(0));
      affine_holder.z_start.assign(d, 0.0);
      affine_holder.q_start = plan->gaussian_mean;
      affine_holder.user_initial = plan->gaussian_mean;
      exec_plan = &affine_holder;
    }
    const std::size_t n_c = static_cast<std::size_t>(cfg->chains);
    const std::size_t n_s = static_cast<std::size_t>(cfg->draws_per_chain);
    const std::size_t nt = std::min<std::size_t>(
        static_cast<std::size_t>(std::max(1, n_threads)), n_c);
    for (std::size_t t = 0; t < nt; ++t) {
      weftmc::require(models[t] != nullptr, "null worker model pointer in weft_refine_vi_stan");
    }

    std::vector<WeftEvalCounts> chain_counts(n_c, WeftEvalCounts{0, 0, 0});
    std::vector<std::string> chain_jsons(n_c);
    const int eff_depth = cfg->max_depth > 0 ? cfg->max_depth : (d < 8 ? 8 : 10);
    const double eff_fid =
        (cfg->target_fidelity > 0.0 && cfg->target_fidelity < 1.0) ? cfg->target_fidelity : 0.95;
    const int eff_rec = std::max(0, cfg->recovery_windows);

    weftmc::WorkerPool pool(nt);
    pool.parallel_rows(n_c, [&](std::size_t tid, std::size_t begin, std::size_t end) {
      const void* mod = models[tid];
      for (std::size_t c = begin; c < end; ++c) {
        BridgeStanCAbiTarget target(mod, density, score, release,
                                    static_cast<int>(d), sensitivity_density != 0);
        WeftNutsConfig ncfg{};
        ncfg.seed = weftmc::stein_detail::splitmix64_seed(cfg->seed, c);
        ncfg.warmup = cfg->warmup;
        ncfg.draws = cfg->draws_per_chain;
        ncfg.max_depth = eff_depth;
        ncfg.min_size = 8;
        ncfg.step_size = 0.2;
        ncfg.gamma = 0.0;
        ncfg.step_jitter = 0.2;
        ncfg.target_fidelity = eff_fid;
        ncfg.start_policy = 0;
        ncfg.step_guard = 1;
        ncfg.root_cache = 1;
        ncfg.lean_brackets = 1;
        ncfg.recovery_windows = eff_rec;
        ncfg.refusal_flag = 1;

        sample_nuts_impl(target, target.counts, exec_plan,
                         initial_states + c * d, ncfg,
                         out_draws_3d + c * n_s * d,
                         out_lp_2d + c * n_s,
                         &chain_counts[c], chain_jsons[c]);
      }
    });

    for (std::size_t s = 0; s < n_s; ++s) {
      for (std::size_t c = 0; c < n_c; ++c) {
        std::memcpy(out_interleaved + (s * n_c + c) * d,
                    out_draws_3d + (c * n_s + s) * d,
                    d * sizeof(double));
      }
    }

    WeftEvalCounts total{0, 0, 0};
    for (std::size_t c = 0; c < n_c; ++c) {
      total.grad_calls += chain_counts[c].grad_calls;
      total.lp_calls += chain_counts[c].lp_calls;
      total.invalid_calls += chain_counts[c].invalid_calls;
    }
    if (out_counts) *out_counts = total;

    std::ostringstream js;
    js << "{\"enabled\":true,\"method\":\"stein_nuts\""
       << ",\"chains\":" << n_c
       << ",\"warmup_steps\":" << cfg->warmup
       << ",\"draws_per_chain\":" << n_s
       << ",\"gradient_calls\":" << total.grad_calls
       << ",\"lp_calls\":" << total.lp_calls
       << ",\"invalid_evaluations\":" << total.invalid_calls
       << ",\"nuts_chains\":[";
    for (std::size_t c = 0; c < n_c; ++c) {
      if (c > 0) js << ",";
      js << chain_jsons[c];
    }
    js << "]}";
    copy_json_out(js.str(), diag_json, diag_cap);
    return 0;
  } catch (const std::exception& e) {
    write_err(err, err_len, e.what());
    return 1;
  } catch (...) {
    write_err(err, err_len, "unhandled C++ exception in weft_refine_vi_stan");
    return 1;
  }
}

int weft_refine_vi_callback(const void* raw_plan,
                            weft_eval_cb cb, void* ctx,
                            const double* initial_states,
                            const WeftViRefineConfig* cfg,
                            double* out_draws_3d,
                            double* out_interleaved,
                            double* out_lp_2d,
                            WeftEvalCounts* out_counts,
                            char* diag_json, std::size_t diag_cap,
                            char* err, std::size_t err_len) {
  try {
    const auto* plan = static_cast<const WeftPlan*>(raw_plan);
    weftmc::require(plan != nullptr && plan->map && cfg != nullptr &&
                       cb != nullptr && initial_states != nullptr &&
                       out_draws_3d != nullptr && out_interleaved != nullptr &&
                       out_lp_2d != nullptr && cfg->chains >= 1 &&
                       cfg->draws_per_chain >= 1 && cfg->warmup >= 0,
                   "invalid arguments in weft_refine_vi_callback");
    const std::size_t d = plan->dimension;
    WeftPlan affine_holder;
    const WeftPlan* exec_plan = plan;
    if (plan->gaussian_basis && plan->gaussian_mean.size() == d &&
        std::string(plan->map->kind()) != "affine") {
      affine_holder = *plan;
      affine_holder.map = std::make_shared<weftmc::LowRankTransport>(
          plan->gaussian_mean, plan->gaussian_basis,
          std::vector<weftmc::Vec>{}, weftmc::transport_detail::identity_parameters(0));
      affine_holder.z_start.assign(d, 0.0);
      affine_holder.q_start = plan->gaussian_mean;
      affine_holder.user_initial = plan->gaussian_mean;
      exec_plan = &affine_holder;
    }
    const std::size_t n_c = static_cast<std::size_t>(cfg->chains);
    const std::size_t n_s = static_cast<std::size_t>(cfg->draws_per_chain);
    const int eff_depth = cfg->max_depth > 0 ? cfg->max_depth : (d < 8 ? 8 : 10);
    const double eff_fid =
        (cfg->target_fidelity > 0.0 && cfg->target_fidelity < 1.0) ? cfg->target_fidelity : 0.95;
    const int eff_rec = std::max(0, cfg->recovery_windows);

    WeftEvalCounts total{0, 0, 0};
    std::vector<std::string> chain_jsons(n_c);
    for (std::size_t c = 0; c < n_c; ++c) {
      CallbackCAbiTarget target(cb, ctx, static_cast<int>(d));
      WeftNutsConfig ncfg{};
      ncfg.seed = weftmc::stein_detail::splitmix64_seed(cfg->seed, c);
      ncfg.warmup = cfg->warmup;
      ncfg.draws = cfg->draws_per_chain;
      ncfg.max_depth = eff_depth;
      ncfg.min_size = 8;
      ncfg.step_size = 0.2;
      ncfg.gamma = 0.0;
      ncfg.step_jitter = 0.2;
      ncfg.target_fidelity = eff_fid;
      ncfg.start_policy = 0;
      ncfg.step_guard = 1;
      ncfg.root_cache = 1;
      ncfg.lean_brackets = 1;
      ncfg.recovery_windows = eff_rec;
      ncfg.refusal_flag = 1;

      WeftEvalCounts cc{0, 0, 0};
      sample_nuts_impl(target, target.counts, exec_plan,
                       initial_states + c * d, ncfg,
                       out_draws_3d + c * n_s * d,
                       out_lp_2d + c * n_s,
                       &cc, chain_jsons[c]);
      total.grad_calls += cc.grad_calls;
      total.lp_calls += cc.lp_calls;
      total.invalid_calls += cc.invalid_calls;
    }

    for (std::size_t s = 0; s < n_s; ++s) {
      for (std::size_t c = 0; c < n_c; ++c) {
        std::memcpy(out_interleaved + (s * n_c + c) * d,
                    out_draws_3d + (c * n_s + s) * d,
                    d * sizeof(double));
      }
    }

    if (out_counts) *out_counts = total;

    std::ostringstream js;
    js << "{\"enabled\":true,\"method\":\"stein_nuts\""
       << ",\"chains\":" << n_c
       << ",\"warmup_steps\":" << cfg->warmup
       << ",\"draws_per_chain\":" << n_s
       << ",\"gradient_calls\":" << total.grad_calls
       << ",\"lp_calls\":" << total.lp_calls
       << ",\"invalid_evaluations\":" << total.invalid_calls
       << ",\"nuts_chains\":[";
    for (std::size_t c = 0; c < n_c; ++c) {
      if (c > 0) js << ",";
      js << chain_jsons[c];
    }
    js << "]}";
    copy_json_out(js.str(), diag_json, diag_cap);
    return 0;
  } catch (const CallbackFatalError& e) {
    write_err(err, err_len, e.what());
    return 2;
  } catch (const std::exception& e) {
    write_err(err, err_len, e.what());
    return 1;
  } catch (...) {
    write_err(err, err_len, "unhandled C++ exception in weft_refine_vi_callback");
    return 1;
  }
}

} // extern "C"
