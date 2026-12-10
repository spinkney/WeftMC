#include "weftmc/adaptation.hpp"
#include "weftmc/blowup_map.hpp"
#include "weftmc/ebl.hpp"
#include "weftmc/gist_split.hpp"
#include "weftmc/stein_vi.hpp"
#include "weftmc/transport.hpp"
#include "weftmc/woodbury_chart.hpp"

#include <algorithm>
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

// What a latent evaluation reports when it has no finite log density. A target that returns -inf
// or +inf without an error states that its density there is zero or unbounded, and the
// multiple-try kernel treats the two differently, so that value is passed on, provided the
// transport's log determinant is finite. Every other failure (an error from the target, a NaN, a
// non-finite transported point) is NaN. The Python wrappers fold the infinities back into NaN for
// every caller that does not ask for them.
inline double latent_failure_value(bool evaluated, double log_density, double log_determinant) {
  return (evaluated && std::isinf(log_density) && std::isfinite(log_determinant)) ? log_density : NAN;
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
  int diagonal_frame;        // 1 = run in the marginal-scale diagonal chart with transient metric adaptation
};

struct WeftEnsembleNutsConfig {
  std::uint64_t seed;
  int chains;                // e.g. 64 or 80
  int warmup;                // default 20 transitions/chain
  int draws_per_chain;       // e.g. 50 for 80x50 = 4000
  int max_depth;             // default 8 (d < 8) or 10 (d >= 8)
  int min_size;              // default 8
  double step_size;          // default 0.25
  double gamma;              // default 0.0 (d <= 4096) or 0.5
  double step_jitter;        // default 0.2
  double target_fidelity;    // default 0.90
  int start_policy;          // 0 = original, 1 = draw
  int step_guard;            // default 1 (single shared Lanczos guard)
};

struct WeftBlowupSpec {
  int n_children;
  const int* children;
  const double* w0;
  const double* a0;
  int n_hm;
  const int* hm_cols;
  const double* hm_q0;
  int n_terms;
  const int* term_parents;
  const int* term_offsets;
  const int* term_child_pos;
  const double* term_alpha;
  const double* term_c_prior;
  const double* term_mu0;
  const int* term_has_hm;
  const double* term_hm_M;
};

struct WeftEblSpec {
  int dim;
  int g_dim;
  const int* globals;
  int n_blocks;
  const int* block_offsets;
  const int* block_indices;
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

  // Returns true with a finite lp. On false, lp is -inf or +inf when the model returned that value
  // without an error (a point of zero or unbounded density), and NaN when the evaluation failed.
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
      if (!(rc == 0 && std::isinf(lp))) lp = NAN;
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

  // Non-finite results count as invalid. They are written as NaN unless keep_infinite is set, in
  // which case a -inf or +inf that the target returned is left as it is.
  void evaluate_logp_batch(int n, const double* q, double* out_lp, bool keep_infinite = false) const {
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
        if (!(keep_infinite && std::isinf(out_lp[i]))) out_lp[i] = NAN;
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
  std::vector<std::shared_ptr<const weftmc::TransportMap>> atlas_maps;
  std::vector<double> atlas_elbos;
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

inline double latent_mixture_logpdf_vec(const weftmc::Vec& z) {
  constexpr double kLog2Pi = 1.83787706640934548356;
  constexpr double kMixNormalW = 0.93;
  constexpr double kMixTW = 0.07;
  constexpr double kDf = 6.0;
  constexpr double kScale = 1.25;
  const double d = static_cast<double>(z.size());
  const double r2 = weftmc::dot(z, z);
  const double log_norm = -0.5 * (d * kLog2Pi + r2);
  const double c_t = std::lgamma(0.5 * (kDf + d)) - std::lgamma(0.5 * kDf) -
                     0.5 * d * std::log(kDf * 3.14159265358979323846) -
                     d * std::log(kScale);
  const double log_t = c_t - 0.5 * (kDf + d) * std::log1p(r2 / (kDf * kScale * kScale));
  const double a = std::log(kMixNormalW) + log_norm;
  const double b = std::log(kMixTW) + log_t;
  const double m = std::max(a, b);
  return m + std::log(std::exp(a - m) + std::exp(b - m));
}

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

  const bool force_wb = (cfg.transport_mode == 3);
  const bool try_auto_wb = (cfg.transport_mode == 2) && (d >= 4) && (d <= 128) && bool(sv.basis) &&
                           !sv.detected_parents.empty() &&
                           (!std::isfinite(sv.selected_audit.score_residual_rms) ||
                            sv.selected_audit.score_residual_rms > 0.15) &&
                           (sv.fit_evaluations + 160 <= opts.fit_budget);
  if ((force_wb || try_auto_wb) && d >= 2 && sv.basis) {
    // Fit explicit WoodburyConditionalTransport, lifting HierarchicalTransport if already fitted,
    // or competing head-to-head against ProjectiveBlowupTransport / affine on paired holdout probes.
    const auto* hier_ptr =
        (force_wb && sv.map) ? dynamic_cast<const weftmc::HierarchicalTransport*>(sv.map.get()) : nullptr;
    const std::size_t n_pairs = 32;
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
    sv.fit_evaluations += m_tot;
    std::vector<weftmc::Vec> u_ok, gamma_ok;
    for (std::size_t row = 0; row < m_tot; ++row) {
      if (!valid[row]) continue;
      weftmc::Vec gp(g_phys.begin() + row * d, g_phys.begin() + (row + 1) * d);
      u_ok.push_back(u_probes[row]);
      gamma_ok.push_back(sv.basis->apply(gp, true, false));
    }
    std::shared_ptr<const weftmc::WoodburyConditionalTransport> wb_map;
    if (hier_ptr && force_wb) {
      wb_map = weftmc::woodbury_detail::lift_hierarchical_to_woodbury(*hier_ptr, u_ok, gamma_ok);
    } else {
      auto wb_parents = weftmc::woodbury_detail::detect_trajectory_parents(
          u_ok, gamma_ok, sv.detected_parents);
      if (wb_parents.empty() && !sv.detected_parents.empty()) wb_parents = sv.detected_parents;
      if (wb_parents.empty() && force_wb) wb_parents.push_back(0);
      if (!wb_parents.empty()) {
        wb_map = weftmc::woodbury_detail::fit_woodbury_on_whitened_samples(
            sv.mean, sv.basis, wb_parents, u_ok, gamma_ok);
        if (force_wb) sv.detected_parents = wb_parents;
      }
    }
    if (wb_map) {
      bool accept_wb = force_wb;
      if (!force_wb && sv.map) {
        const std::uint64_t wb_seed = weftmc::stein_detail::splitmix64_seed(cfg.seed, 0x5742ULL);
        const std::size_t hold_p = std::clamp<std::size_t>(opts.holdout_pairs, 16, 32);
        weftmc::stein_detail::BudgetBatchTarget wb_work(target, 4 * hold_p + 16);
        const auto cur_ev = weftmc::stein_detail::batch_transport_evidence(
            wb_work, *sv.map, hold_p, wb_seed, nullptr, nullptr, false);
        const auto wb_ev = weftmc::stein_detail::batch_transport_evidence(
            wb_work, *wb_map, hold_p, wb_seed, nullptr, nullptr, false);
        sv.fit_evaluations += wb_work.used;
        const double max_sd = std::max(2.40, 1.55 * std::max(1.0, cur_ev.log_ratio_sd));
        if (wb_ev.invalid == 0 && std::isfinite(wb_ev.mean) &&
            (cur_ev.invalid != 0 ||
             (std::isfinite(cur_ev.mean) && wb_ev.mean > cur_ev.mean + 0.10 &&
              (!std::isfinite(cur_ev.log_ratio_sd) || wb_ev.log_ratio_sd <= max_sd)))) {
          accept_wb = true;
          sv.selected_audit = wb_ev;
        }
      }
      if (accept_wb) {
        sv.map = wb_map;
        sv.selected_kind = "woodbury";
        sv.transport_accepted = true;
        sv.q_start = sv.map->forward(sv.z_start);
        if (!sv.atlas_charts.empty()) {
          sv.atlas_charts[0].map = wb_map;
          sv.atlas_charts[0].audit = sv.selected_audit;
          sv.atlas_charts[0].kind = "woodbury";
        }
      }
    }
  }

  auto plan = std::make_unique<WeftPlan>();
  plan->dimension = d;
  plan->transport_mode = cfg.transport_mode;
  plan->diagonal_fallback = sv.diagonal_fallback;
  plan->map = sv.map;
  if (!sv.atlas_charts.empty()) {
    plan->atlas_maps.push_back(plan->map);
    plan->atlas_elbos.push_back(sv.atlas_charts[0].audit.mean);
    for (std::size_t c = 1; c < sv.atlas_charts.size(); ++c) {
      if (sv.atlas_charts[c].map) {
        plan->atlas_maps.push_back(sv.atlas_charts[c].map);
        plan->atlas_elbos.push_back(sv.atlas_charts[c].audit.mean);
      }
    }
  } else if (plan->map) {
    plan->atlas_maps.push_back(plan->map);
    plan->atlas_elbos.push_back(sv.selected_audit.mean);
  }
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
  js << ",\"atlas_size\":" << plan->atlas_maps.size()
     << ",\"atlas_elbos\":[";
  for (std::size_t c = 0; c < plan->atlas_elbos.size(); ++c) {
    if (c) js << ",";
    write_json_num(js, plan->atlas_elbos[c]);
  }
  js << "]}";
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

// Chart that the VI refinement chains run in. The Stein chart freezes its low-rank directions.
// When the caller reports that the chart is far from the posterior (the held-out log-ratio rule
// that fit_transport uses for its own diagonal fallback), those directions pinch trajectories
// away from the variational mean, so they are dropped: the chains run in the marginal-scale
// diagonal chart and sample_nuts_impl adapts a transient diagonal metric there.
const WeftPlan* refinement_plan(const WeftPlan* plan, const WeftViRefineConfig* cfg,
                                WeftPlan& holder) {
  const std::size_t d = plan->dimension;
  const bool has_gaussian = plan->gaussian_basis && plan->gaussian_mean.size() == d;
  if (cfg->diagonal_frame != 0 && has_gaussian) {
    weftmc::Vec scales = plan->marginal_scales.size() == d
        ? plan->marginal_scales
        : plan->gaussian_basis->marginal_scales();
    bool usable = scales.size() == d;
    for (double s : scales) usable = usable && std::isfinite(s) && s > 0.0;
    if (usable) {
      holder = *plan;
      auto diagonal_basis = std::make_shared<weftmc::LowRankBasis>(
          std::move(scales), std::vector<weftmc::Vec>{}, weftmc::Vec{});
      holder.map = std::make_shared<weftmc::LowRankTransport>(
          plan->gaussian_mean, diagonal_basis,
          std::vector<weftmc::Vec>{}, weftmc::transport_detail::identity_parameters(0));
      holder.diagonal_fallback = true;
      holder.z_start.assign(d, 0.0);
      holder.q_start = plan->gaussian_mean;
      holder.user_initial = plan->gaussian_mean;
      return &holder;
    }
  }
  if (has_gaussian && std::string(plan->map->kind()) != "affine") {
    holder = *plan;
    holder.map = std::make_shared<weftmc::LowRankTransport>(
        plan->gaussian_mean, plan->gaussian_basis,
        std::vector<weftmc::Vec>{}, weftmc::transport_detail::identity_parameters(0));
    holder.z_start.assign(d, 0.0);
    holder.q_start = plan->gaussian_mean;
    holder.user_initial = plan->gaussian_mean;
    return &holder;
  }
  return plan;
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
            out_lp[i] = latent_failure_value(rc == 0, phys_lp, logdet);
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
          out_lp[i] = latent_failure_value(true, phys_lp, logdet);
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
      target.evaluate_logp_batch(n, out_q, out_lp, true);
      for (int i = 0; i < n; ++i) {
        if (std::isfinite(out_lp[i])) {
          const double total = out_lp[i] + logdets[static_cast<std::size_t>(i)];
          out_lp[i] = std::isfinite(total) ? total : NAN;
        } else {
          out_lp[i] = latent_failure_value(true, out_lp[i], logdets[static_cast<std::size_t>(i)]);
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
      target.evaluate_logp_batch(vn, packed_q.data(), packed_lp.data(), true);
      for (int k = 0; k < vn; ++k) {
        const int idx = valid_indices[static_cast<std::size_t>(k)];
        if (std::isfinite(packed_lp[static_cast<std::size_t>(k)])) {
          const double total =
              packed_lp[static_cast<std::size_t>(k)] + logdets[static_cast<std::size_t>(idx)];
          out_lp[idx] = std::isfinite(total) ? total : NAN;
        } else {
          out_lp[idx] = latent_failure_value(true, packed_lp[static_cast<std::size_t>(k)],
                                             logdets[static_cast<std::size_t>(idx)]);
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
    const WeftPlan* exec_plan = refinement_plan(plan, cfg, affine_holder);
    const bool diagonal_frame = exec_plan->diagonal_fallback;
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
       << ",\"diagonal_frame\":" << (diagonal_frame ? "true" : "false")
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
    const WeftPlan* exec_plan = refinement_plan(plan, cfg, affine_holder);
    const bool diagonal_frame = exec_plan->diagonal_fallback;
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
       << ",\"diagonal_frame\":" << (diagonal_frame ? "true" : "false")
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

int weft_clone_plan(const void* raw_plan, void** out_plan, char* err, std::size_t err_len) {
  try {
    const auto* plan = static_cast<const WeftPlan*>(raw_plan);
    weftmc::require(plan != nullptr && out_plan != nullptr, "null pointer in weft_clone_plan");
    auto copy = std::make_unique<WeftPlan>(*plan);
    *out_plan = copy.release();
    return 0;
  } catch (const std::exception& e) {
    write_err(err, err_len, e.what());
    return 1;
  }
}

int weft_plan_atlas_size(const void* raw_plan) {
  const auto* plan = static_cast<const WeftPlan*>(raw_plan);
  if (!plan || !plan->map) return 0;
  return static_cast<int>(plan->atlas_maps.empty() ? 1 : plan->atlas_maps.size());
}

int weft_plan_atlas_elbos(const void* raw_plan, int n_charts, double* out_elbos,
                          char* err, std::size_t err_len) {
  try {
    const auto* plan = static_cast<const WeftPlan*>(raw_plan);
    weftmc::require(plan != nullptr && plan->map && out_elbos != nullptr,
                   "invalid arguments in weft_plan_atlas_elbos");
    const std::size_t nc = plan->atlas_maps.empty() ? 1 : plan->atlas_maps.size();
    weftmc::require(static_cast<std::size_t>(n_charts) == nc,
                   "n_charts mismatch in weft_plan_atlas_elbos");
    for (std::size_t c = 0; c < nc; ++c) {
      out_elbos[c] = (c < plan->atlas_elbos.size()) ? plan->atlas_elbos[c] : 0.0;
    }
    return 0;
  } catch (const std::exception& e) {
    write_err(err, err_len, e.what());
    return 1;
  }
}

int weft_plan_atlas_forward(const void* raw_plan, int n, int dim,
                            const double* z, const int* chart_ids,
                            double* out_q, char* err, std::size_t err_len) {
  try {
    const auto* plan = static_cast<const WeftPlan*>(raw_plan);
    weftmc::require(plan != nullptr && plan->map && n >= 0 &&
                       static_cast<std::size_t>(dim) == plan->dimension &&
                       (n == 0 || (z != nullptr && chart_ids != nullptr && out_q != nullptr)),
                   "invalid arguments to weft_plan_atlas_forward");
    const std::size_t d = plan->dimension;
    std::vector<const weftmc::TransportMap*> charts;
    if (plan->atlas_maps.empty()) {
      charts.push_back(plan->map.get());
    } else {
      for (const auto& mp : plan->atlas_maps) charts.push_back(mp.get());
    }
    const int nc = static_cast<int>(charts.size());
    weftmc::Vec zi(d);
    for (int i = 0; i < n; ++i) {
      const int cid = chart_ids[i];
      weftmc::require(cid >= 0 && cid < nc && charts[static_cast<std::size_t>(cid)] != nullptr,
                     "chart_id out of range in weft_plan_atlas_forward");
      std::memcpy(zi.data(), z + static_cast<std::size_t>(i) * d, d * sizeof(double));
      const weftmc::Vec qi = charts[static_cast<std::size_t>(cid)]->forward(zi);
      std::memcpy(out_q + static_cast<std::size_t>(i) * d, qi.data(), d * sizeof(double));
    }
    return 0;
  } catch (const std::exception& e) {
    write_err(err, err_len, e.what());
    return 1;
  }
}

int weft_eval_atlas_stan_mt(const void* raw_plan,
                            int n_threads, const void* const* models,
                            void* density, void* score, void* release,
                            int sensitivity_density, int n, int dim, int n_charts,
                            const double* z, const int* chart_ids,
                            double* out_q, double* out_phys_lp, double* out_chart_log_q,
                            WeftEvalCounts* out_counts,
                            char* err, std::size_t err_len) {
  try {
    const auto* plan = static_cast<const WeftPlan*>(raw_plan);
    weftmc::require(plan != nullptr && plan->map && n >= 0 && n_threads >= 1 &&
                       models != nullptr && static_cast<std::size_t>(dim) == plan->dimension,
                   "invalid arguments to weft_eval_atlas_stan_mt");
    std::vector<const weftmc::TransportMap*> charts;
    if (plan->atlas_maps.empty()) {
      charts.push_back(plan->map.get());
    } else {
      for (const auto& mp : plan->atlas_maps) charts.push_back(mp.get());
    }
    weftmc::require(n_charts == static_cast<int>(charts.size()),
                   "n_charts mismatch in weft_eval_atlas_stan_mt");
    if (n == 0) {
      if (out_counts) *out_counts = WeftEvalCounts{0, 0, 0};
      return 0;
    }
    const std::size_t d = plan->dimension;
    const std::size_t nc = charts.size();
    const std::size_t nt = static_cast<std::size_t>(n_threads);
    const auto density_fn = reinterpret_cast<bs_density_fn>(density);
    const auto score_fn = reinterpret_cast<bs_score_fn>(score);
    const auto release_fn = reinterpret_cast<bs_free_fn>(release);
    const bool use_score = sensitivity_density != 0;

    for (std::size_t t = 0; t < nt; ++t) {
      weftmc::require(models[t] != nullptr, "null worker model pointer in weft_eval_atlas_stan_mt");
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
        double* logq_row = out_chart_log_q + i * nc;
        for (std::size_t c = 0; c < nc; ++c) logq_row[c] = -INFINITY;
        const int cid = chart_ids[i];
        if (cid < 0 || static_cast<std::size_t>(cid) >= nc || !charts[static_cast<std::size_t>(cid)]) {
          for (std::size_t j = 0; j < d; ++j) q_row[j] = NAN;
          out_phys_lp[i] = NAN;
          ++wc.invalid_calls;
          continue;
        }
        const std::size_t alpha = static_cast<std::size_t>(cid);
        try {
          weftmc::Vec qi = charts[alpha]->forward(zi);
          const double logdet_alpha = charts[alpha]->log_abs_det_jacobian(zi);
          std::memcpy(q_row, qi.data(), d * sizeof(double));
          bool finite_q = std::isfinite(logdet_alpha);
          for (std::size_t j = 0; j < d && finite_q; ++j) {
            if (!std::isfinite(q_row[j])) finite_q = false;
          }
          if (!finite_q) {
            ++wc.invalid_calls;
            out_phys_lp[i] = NAN;
            continue;
          }
          logq_row[alpha] = latent_mixture_logpdf_vec(zi) - logdet_alpha;
          for (std::size_t beta = 0; beta < nc; ++beta) {
            if (beta == alpha || !charts[beta]) continue;
            try {
              const weftmc::Vec z_beta = charts[beta]->inverse(qi);
              const double ld_beta = charts[beta]->log_abs_det_jacobian(z_beta);
              const double lq_b = latent_mixture_logpdf_vec(z_beta) - ld_beta;
              if (std::isfinite(lq_b)) logq_row[beta] = lq_b;
            } catch (const weftmc::NumericalError&) {
              logq_row[beta] = -INFINITY;
            }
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
            out_phys_lp[i] = NAN;
          } else {
            out_phys_lp[i] = phys_lp;
          }
        } catch (const weftmc::NumericalError&) {
          for (std::size_t j = 0; j < d; ++j) q_row[j] = NAN;
          out_phys_lp[i] = NAN;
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

int weft_eval_atlas_callback(const void* raw_plan,
                             weft_eval_cb cb, void* ctx, int n_threads,
                             int n, int dim, int n_charts,
                             const double* z, const int* chart_ids,
                             double* out_q, double* out_phys_lp, double* out_chart_log_q,
                             WeftEvalCounts* out_counts,
                             char* err, std::size_t err_len) {
  try {
    const auto* plan = static_cast<const WeftPlan*>(raw_plan);
    weftmc::require(plan != nullptr && plan->map && n >= 0 &&
                       static_cast<std::size_t>(dim) == plan->dimension,
                   "invalid arguments to weft_eval_atlas_callback");
    std::vector<const weftmc::TransportMap*> charts;
    if (plan->atlas_maps.empty()) {
      charts.push_back(plan->map.get());
    } else {
      for (const auto& mp : plan->atlas_maps) charts.push_back(mp.get());
    }
    weftmc::require(n_charts == static_cast<int>(charts.size()),
                   "n_charts mismatch in weft_eval_atlas_callback");
    if (n == 0) {
      if (out_counts) *out_counts = WeftEvalCounts{0, 0, 0};
      return 0;
    }
    const std::size_t d = plan->dimension;
    const std::size_t nc = charts.size();
    const std::size_t nt = static_cast<std::size_t>(std::max(1, n_threads));
    CallbackCAbiTarget target(cb, ctx, dim);

    std::vector<std::uint8_t> row_ok(static_cast<std::size_t>(n), 0);
    std::vector<std::size_t> row_inv(nt, 0);
    weftmc::WorkerPool pool(nt);
    pool.parallel_rows(static_cast<std::size_t>(n),
                       [&](std::size_t tid, std::size_t begin, std::size_t end) {
      weftmc::Vec zi(d);
      for (std::size_t i = begin; i < end; ++i) {
        std::memcpy(zi.data(), z + i * d, d * sizeof(double));
        double* q_row = out_q + i * d;
        double* logq_row = out_chart_log_q + i * nc;
        for (std::size_t c = 0; c < nc; ++c) logq_row[c] = -INFINITY;
        const int cid = chart_ids[i];
        if (cid < 0 || static_cast<std::size_t>(cid) >= nc || !charts[static_cast<std::size_t>(cid)]) {
          for (std::size_t j = 0; j < d; ++j) q_row[j] = NAN;
          out_phys_lp[i] = NAN;
          ++row_inv[tid];
          continue;
        }
        const std::size_t alpha = static_cast<std::size_t>(cid);
        try {
          weftmc::Vec qi = charts[alpha]->forward(zi);
          const double ld_alpha = charts[alpha]->log_abs_det_jacobian(zi);
          std::memcpy(q_row, qi.data(), d * sizeof(double));
          bool finite_q = std::isfinite(ld_alpha);
          for (std::size_t j = 0; j < d && finite_q; ++j) {
            if (!std::isfinite(q_row[j])) finite_q = false;
          }
          if (!finite_q) {
            out_phys_lp[i] = NAN;
            ++row_inv[tid];
            continue;
          }
          logq_row[alpha] = latent_mixture_logpdf_vec(zi) - ld_alpha;
          for (std::size_t beta = 0; beta < nc; ++beta) {
            if (beta == alpha || !charts[beta]) continue;
            try {
              const weftmc::Vec z_beta = charts[beta]->inverse(qi);
              const double ld_beta = charts[beta]->log_abs_det_jacobian(z_beta);
              const double lq_b = latent_mixture_logpdf_vec(z_beta) - ld_beta;
              if (std::isfinite(lq_b)) logq_row[beta] = lq_b;
            } catch (const weftmc::NumericalError&) {
              logq_row[beta] = -INFINITY;
            }
          }
          row_ok[i] = 1;
        } catch (const weftmc::NumericalError&) {
          for (std::size_t j = 0; j < d; ++j) q_row[j] = NAN;
          out_phys_lp[i] = NAN;
          ++row_inv[tid];
        }
      }
    });
    for (std::size_t inv_c : row_inv) target.counts.invalid_calls += inv_c;

    std::vector<int> valid_indices;
    valid_indices.reserve(static_cast<std::size_t>(n));
    for (int i = 0; i < n; ++i) {
      if (row_ok[static_cast<std::size_t>(i)]) valid_indices.push_back(i);
    }
    if (static_cast<int>(valid_indices.size()) == n) {
      target.evaluate_logp_batch(n, out_q, out_phys_lp);
      for (int i = 0; i < n; ++i) {
        if (!std::isfinite(out_phys_lp[i])) out_phys_lp[i] = NAN;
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
        out_phys_lp[idx] = std::isfinite(packed_lp[static_cast<std::size_t>(k)])
            ? packed_lp[static_cast<std::size_t>(k)]
            : NAN;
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

int weft_create_projective_blowup_plan(int dim, int r_basis,
                                       const double* mean, const double* basis_diag,
                                       const double* basis_dirs, const double* basis_mults,
                                       int r_parents, const int* parents,
                                       int m_fibers, const int* fibers,
                                       int n_params, const double* packed_params,
                                       void** out_plan, char* err, std::size_t err_len) {
  try {
    weftmc::require(dim > 1 && r_basis >= 0 && r_parents > 0 && m_fibers > 0 && out_plan != nullptr,
                   "invalid projective blow-up plan dimensions");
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
    plan->map = std::make_shared<weftmc::ProjectiveBlowupTransport>(
        std::move(mean_vec), std::move(basis), std::move(par_idx), std::move(fib_idx), params_vec);
    plan->atlas_maps.push_back(plan->map);
    plan->atlas_elbos.push_back(0.0);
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

int weft_create_normal_crossing_plan(int dim, int r_basis,
                                     const double* mean, const double* basis_diag,
                                     const double* basis_dirs, const double* basis_mults,
                                     int n_params, const double* packed_params,
                                     void** out_plan, char* err, std::size_t err_len) {
  try {
    weftmc::require(dim > 0 && r_basis >= 0 && out_plan != nullptr,
                   "invalid normal crossing plan dimensions");
    const std::size_t d = static_cast<std::size_t>(dim);
    auto basis = unpack_basis(dim, r_basis, basis_diag, basis_dirs, basis_mults);
    weftmc::Vec mean_vec(mean, mean + d);
    weftmc::Vec params_vec(packed_params, packed_params + n_params);
    auto plan = std::make_unique<WeftPlan>();
    plan->dimension = d;
    plan->transport_mode = 2;
    plan->map = std::make_shared<weftmc::NormalCrossingWarp>(
        std::move(mean_vec), std::move(basis), params_vec);
    plan->atlas_maps.push_back(plan->map);
    plan->atlas_elbos.push_back(0.0);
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

int weft_create_composed_plan(const void* outer_raw_plan,
                              int dim, int n_nc_params, const double* nc_packed_params,
                              void** out_plan, char* err, std::size_t err_len) {
  try {
    const auto* outer_plan = static_cast<const WeftPlan*>(outer_raw_plan);
    weftmc::require(outer_plan != nullptr && outer_plan->map && out_plan != nullptr &&
                       static_cast<std::size_t>(dim) == outer_plan->dimension,
                   "invalid composed plan arguments");
    const std::size_t d = outer_plan->dimension;
    auto id_basis = std::make_shared<weftmc::LowRankBasis>(
        weftmc::Vec(d, 1.0), std::vector<weftmc::Vec>{}, weftmc::Vec{});
    weftmc::Vec params_vec(nc_packed_params, nc_packed_params + n_nc_params);
    auto inner_nc = std::make_shared<weftmc::NormalCrossingWarp>(
        weftmc::Vec(d, 0.0), std::move(id_basis), params_vec);
    auto plan = std::make_unique<WeftPlan>();
    plan->dimension = d;
    plan->transport_mode = 2;
    plan->map = std::make_shared<weftmc::ComposedTransport>(outer_plan->map, std::move(inner_nc));
    plan->atlas_maps.push_back(plan->map);
    plan->atlas_elbos.push_back(0.0);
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

} // extern "C"

namespace {

bool finite_nonneg_moments(const weftmc::DiagonalMoments& m, std::size_t d) {
  if (m.mean.size() != d || m.variance.size() != d) return false;
  for (std::size_t j = 0; j < d; ++j) {
    if (!std::isfinite(m.mean[j]) || !std::isfinite(m.variance[j]) || !(m.variance[j] >= 0.0)) {
      return false;
    }
  }
  return true;
}

template <typename TargetGetter>
void run_ensemble_nuts_core(const WeftPlan* plan,
                            std::size_t n_threads,
                            TargetGetter&& get_phys_target,
                            const double* initial_states,
                            const WeftEnsembleNutsConfig& cfg,
                            double* out_draws_3d,
                            double* out_lp_2d,
                            WeftEvalCounts* out_counts,
                            std::string& out_json) {
  weftmc::require(plan != nullptr && initial_states != nullptr &&
                      out_draws_3d != nullptr && out_lp_2d != nullptr &&
                      cfg.chains >= 1 && cfg.draws_per_chain >= 1 && cfg.warmup >= 0,
                  "invalid arguments in run_ensemble_nuts_core");
  const std::size_t d = plan->dimension;
  const std::size_t n_c = static_cast<std::size_t>(cfg.chains);
  const std::size_t n_s = static_cast<std::size_t>(cfg.draws_per_chain);
  const std::size_t w_total = static_cast<std::size_t>(cfg.warmup);
  const std::size_t nt = std::min<std::size_t>(std::max<std::size_t>(1, n_threads), n_c);

  const bool use_transport = (plan->transport_mode != 0) && bool(plan->map);
  WeftPlan affine_holder;
  const WeftPlan* exec_plan = plan;
  if (use_transport && plan->gaussian_basis && plan->gaussian_mean.size() == d) {
    const std::string kind = plan->map->kind();
    if (kind != "affine" && kind != "hierarchical" && kind != "projective_blowup") {
      affine_holder = *plan;
      affine_holder.map = std::make_shared<weftmc::LowRankTransport>(
          plan->gaussian_mean, plan->gaussian_basis,
          std::vector<weftmc::Vec>{}, weftmc::transport_detail::identity_parameters(0));
      affine_holder.z_start.assign(d, 0.0);
      affine_holder.q_start = plan->gaussian_mean;
      affine_holder.user_initial = plan->gaussian_mean;
      exec_plan = &affine_holder;
    }
  }

  std::vector<std::unique_ptr<weftmc::Target>> phys_targets(nt);
  std::vector<WeftEvalCounts*> phys_counts(nt, nullptr);
  std::vector<std::unique_ptr<weftmc::TransportedTarget>> trans_targets(nt);
  std::vector<const weftmc::Target*> samp_targets(nt, nullptr);
  for (std::size_t t = 0; t < nt; ++t) {
    auto pr = get_phys_target(t);
    phys_targets[t] = std::move(pr.first);
    phys_counts[t] = pr.second;
    if (use_transport) {
      trans_targets[t] = std::make_unique<weftmc::TransportedTarget>(*phys_targets[t], exec_plan->map);
      samp_targets[t] = trans_targets[t].get();
    } else {
      samp_targets[t] = phys_targets[t].get();
    }
  }

  auto sum_grad_evals = [&]() -> std::uint64_t {
    std::uint64_t g = 0;
    for (std::size_t t = 0; t < nt; ++t) {
      if (phys_counts[t]) g += phys_counts[t]->grad_calls;
    }
    return g;
  };

  weftmc::WorkerPool pool(nt);

  std::vector<weftmc::Vec> chain_q(n_c, weftmc::Vec(d, 0.0));
  std::vector<weftmc::State> chain_root(n_c);
  std::vector<bool> has_root(n_c, false);
  std::vector<bool> start_fallback(n_c, false);
  std::vector<weftmc::RNG> chain_rng;
  std::vector<weftmc::RNG> jitter_rng;
  chain_rng.reserve(n_c);
  jitter_rng.reserve(n_c);
  for (std::size_t c = 0; c < n_c; ++c) {
    chain_rng.emplace_back(weftmc::stein_detail::splitmix64_seed(cfg.seed, c));
    jitter_rng.emplace_back(
        weftmc::stein_detail::splitmix64_seed(cfg.seed ^ 0x6a09e667f3bcc909ULL, c));
  }

  double u_zstart = NAN;
  if (use_transport) {
    weftmc::Vec g_zstart;
    try {
      samp_targets[0]->evaluate(exec_plan->z_start, u_zstart, g_zstart);
      if (!std::isfinite(u_zstart)) u_zstart = NAN;
    } catch (...) {
      u_zstart = NAN;
    }
  }

  // Stage 0a: Map all C starting points into the sampling frame and cache root (U, grad).
  const double max_radius = 6.0 * std::sqrt(static_cast<double>(std::max<std::size_t>(d, 4)));
  pool.parallel_dynamic(n_c, [&](std::size_t tid, std::size_t c) {
    const weftmc::Target* st = samp_targets[tid];
    weftmc::Vec init_phys(initial_states + c * d, initial_states + (c + 1) * d);
    weftmc::Vec q;
    if (use_transport) {
      if (cfg.start_policy == 1) {
        q = exec_plan->z_start;
      } else {
        try {
          q = exec_plan->map->inverse(init_phys);
          if (std::sqrt(weftmc::dot(q, q)) > max_radius) {
            q = exec_plan->z_start;
            start_fallback[c] = true;
          }
        } catch (const weftmc::NumericalError&) {
          q = exec_plan->z_start;
          start_fallback[c] = true;
        }
      }
    } else {
      q = (cfg.start_policy == 1) ? exec_plan->q_start : init_phys;
    }

    double u = NAN;
    weftmc::Vec g;
    bool ok = false;
    try {
      st->evaluate(q, u, g);
      ok = std::isfinite(u) && g.size() == d;
      if (ok) {
        for (double v : g) {
          if (!std::isfinite(v)) { ok = false; break; }
        }
      }
      if (ok && use_transport && std::isfinite(u_zstart) &&
          u > u_zstart + 35.0 + 2.5 * static_cast<double>(d)) {
        ok = false;
      }
    } catch (...) {
      ok = false;
    }
    if (!ok && use_transport) {
      q = exec_plan->z_start;
      start_fallback[c] = true;
      st->evaluate(q, u, g);
      weftmc::finite(u, "ensemble fallback potential");
      weftmc::finite(g, "ensemble fallback gradient");
    } else if (!ok) {
      weftmc::finite(u, "ensemble initial potential");
      weftmc::finite(g, "ensemble initial gradient");
    }
    chain_q[c] = q;
    chain_root[c].q = q;
    chain_root[c].U = u;
    chain_root[c].grad = std::move(g);
    has_root[c] = true;
  });

  // Initial diagonal scales: 1.0 in pre-whitened Stein-IV frame; pooled position/score scales when raw.
  weftmc::Vec reference_B(d, 1.0);
  weftmc::Vec scales(d, 1.0);
  if ((!use_transport || exec_plan->diagonal_fallback) && n_c >= 4) {
    for (std::size_t j = 0; j < d; ++j) {
      long double mq = 0.0L, vq = 0.0L, g2 = 0.0L;
      for (std::size_t c = 0; c < n_c; ++c) mq += chain_q[c][j];
      mq /= static_cast<long double>(n_c);
      for (std::size_t c = 0; c < n_c; ++c) {
        const long double dq = static_cast<long double>(chain_q[c][j]) - mq;
        vq += dq * dq;
        const long double gj = static_cast<long double>(chain_root[c].grad[j]);
        g2 += gj * gj;
      }
      vq /= static_cast<long double>(n_c);
      g2 /= static_cast<long double>(n_c);
      if (vq > 1e-12L && g2 > 1e-12L) {
        const double sj = static_cast<double>(std::pow(vq / g2, 0.25L));
        if (std::isfinite(sj) && sj > 0.0) {
          scales[j] = std::clamp(sj, 1e-3, 1e3);
          reference_B[j] = scales[j];
        }
      }
    }
  }

  const int eff_depth = cfg.max_depth > 0 ? cfg.max_depth : (d < 8 ? 8 : 10);
  const std::size_t min_sz = static_cast<std::size_t>(std::max(2, cfg.min_size > 0 ? cfg.min_size : 8));
  const double target_fid =
      (cfg.target_fidelity > 0.0 && cfg.target_fidelity < 1.0) ? cfg.target_fidelity : 0.90;
  const double min_step = 1e-12;
  const double max_step_cfg = 100.0;

  weftmc::Options base_opts;
  base_opts.method = weftmc::Method::endpoint;
  base_opts.max_depth = static_cast<std::size_t>(eff_depth);
  base_opts.min_size = min_sz;
  base_opts.step_size = cfg.step_size > 0.0 ? cfg.step_size : 0.25;
  if (d <= 4096) {
    base_opts.selection = weftmc::Selection::progressive;
    base_opts.tree_storage = weftmc::TreeStorage::explicit_tree;
    base_opts.rates = weftmc::diagonal_rates({cfg.gamma >= 0.0 ? cfg.gamma : 0.0}, false);
  } else {
    base_opts.selection = weftmc::Selection::categorical;
    base_opts.tree_storage = weftmc::TreeStorage::streaming;
    base_opts.rates = weftmc::diagonal_rates({cfg.gamma > 0.0 ? cfg.gamma : 0.5}, false);
  }
  base_opts.step_jitter = std::clamp(cfg.step_jitter, 0.0, 0.99);
  base_opts.allow_memory_depth_reduction = true;
  base_opts.B = scales;

  weftmc::Features features = weftmc::mean_square_features(d, 128);
  if (use_transport) {
    features = weftmc::transport_affine_features(std::move(features), exec_plan->map);
  }

  // Stage 0b: Single shared Lanczos step guard (computed ONCE across the entire ensemble).
  const std::uint64_t grads_before_probe = sum_grad_evals();
  double guard_bound = std::numeric_limits<double>::infinity();
  auto compute_shared_guard = [&](const weftmc::Vec& center) {
    if (cfg.step_guard == 0) return;
    try {
      weftmc::Preconditioner B_prec(d, scales, base_opts.basis);
      const auto spec = weftmc::whitened_lambda_max(*samp_targets[0], center, B_prec, 16);
      if (spec.valid && spec.lambda_max > 0.0) {
        const double omega = std::sqrt(spec.lambda_max);
        guard_bound = std::max(min_step, weftmc::step_guard_bound(omega, 0.9, min_sz));
      }
    } catch (...) {
    }
  };

  weftmc::Vec init_center(d, 0.0);
  if (!use_transport) {
    for (std::size_t c = 0; c < n_c; ++c) {
      for (std::size_t j = 0; j < d; ++j) init_center[j] += chain_q[c][j] / static_cast<double>(n_c);
    }
  }
  if (w_total > 0) {
    compute_shared_guard(init_center);
  }
  double max_step_eff = std::min(max_step_cfg, guard_bound);
  double h_curr = std::clamp(
      std::isfinite(guard_bound) ? guard_bound : base_opts.step_size,
      min_step, max_step_eff);

  weftmc::AdaptationOptions adapt_cfg;
  adapt_cfg.method = weftmc::Adaptation::diagonal_fisher;
  adapt_cfg.target = target_fid;
  adapt_cfg.min_step = min_step;
  adapt_cfg.max_step = max_step_cfg;
  adapt_cfg.t0 = 5.0;
  adapt_cfg.dual_gamma = 0.05;
  adapt_cfg.kappa = 0.75;
  adapt_cfg.regularization = (!use_transport || exec_plan->diagonal_fallback) ? 2.0 : 5.0;
  adapt_cfg.metric_blend = 0.85;
  adapt_cfg.allow_transient_metric = true;

  // Stage 0c: Fast parallel ensemble step-size bracket across M_probe chains (max_depth = 4).
  if (w_total > 0) {
    const std::size_t m_probe = std::min<std::size_t>(n_c, std::max<std::size_t>(8, nt));
    double high_fidelity_h = 0.0;
    int direction = 0;
    for (int attempt = 0; attempt < 10; ++attempt) {
      std::vector<double> scores(m_probe, 0.0);
      std::vector<int> failed_p(m_probe, 0);
      weftmc::Options p_opts = base_opts;
      p_opts.B = scales;
      p_opts.step_size = h_curr;
      p_opts.step_jitter = 0.0;
      p_opts.max_depth = std::min<std::size_t>(base_opts.max_depth, 4);

      pool.parallel_dynamic(m_probe, [&](std::size_t tid, std::size_t m_idx) {
        const std::size_t c = (m_idx * n_c) / m_probe;
        weftmc::Sampler probe(*samp_targets[tid], p_opts, features);
        if (has_root[c]) probe.seed_cache(chain_root[c]);
        weftmc::RNG prng(weftmc::stein_detail::splitmix64_seed(
            cfg.seed ^ 0x517cc1b727220a95ULL, m_idx));
        try {
          auto r = probe.draw(chain_q[c], prng, false);
          scores[m_idx] = weftmc::fidelity_observation(r.diagnostics);
          if (r.diagnostics.numerical_failures > 0 && scores[m_idx] < target_fid) {
            failed_p[m_idx] = 1;
          }
        } catch (...) {
          scores[m_idx] = 0.0;
          failed_p[m_idx] = 1;
        }
      });

      std::vector<double> sorted_s = scores;
      std::sort(sorted_s.begin(), sorted_s.end());
      const std::size_t trim_lo = m_probe >= 10 ? (m_probe / 10) : 0;
      double sum_s = 0.0;
      for (std::size_t k = trim_lo; k < m_probe; ++k) sum_s += sorted_s[k];
      const double mean_s = sum_s / static_cast<double>(m_probe - trim_lo);
      std::size_t n_fail = 0;
      for (int fp : failed_p) n_fail += static_cast<std::size_t>(fp);
      const bool good = (n_fail <= trim_lo) && (mean_s >= target_fid);
      if (good) high_fidelity_h = h_curr;
      if (direction == 0) {
        direction = good ? 1 : -1;
      } else if ((direction > 0 && !good) || (direction < 0 && good)) {
        break;
      }
      const double next_h = std::clamp(h_curr * (direction > 0 ? 2.0 : 0.5), min_step, max_step_eff);
      if (next_h == h_curr) break;
      h_curr = next_h;
    }
    if (high_fidelity_h > 0.0) {
      h_curr = high_fidelity_h;
    } else {
      h_curr = std::clamp(h_curr, min_step, max_step_eff);
    }
  }

  const std::uint64_t probe_grad_total = sum_grad_evals() - grads_before_probe;

  weftmc::FidelityDualAveraging dual(adapt_cfg);
  if (w_total > 0) {
    dual.reset(h_curr, max_step_eff);
  }

  std::vector<std::uint64_t> warmup_grads(n_c, 0);
  std::vector<std::uint64_t> warmup_fails(n_c, 0);
  std::vector<std::uint64_t> warmup_rejs(n_c, 0);
  std::size_t pooled_metric_updates = 0;
  std::size_t pooled_trees_used = 0;

  // Stage 1-3: Synchronized cross-chain pooled ensemble warmup (w_total transitions/chain).
  if (w_total > 0) {
    const bool do_metric = (w_total >= 6);
    const std::size_t w1 = do_metric ? std::max<std::size_t>(2, w_total / 5) : w_total;
    const std::size_t w2 = do_metric ? std::max<std::size_t>(2, (3 * w_total) / 5) : 0;
    const std::size_t w3 = do_metric ? (w_total - w1 - w2) : 0;

    std::vector<weftmc::GroupedDiagonalMoments> chain_q_mom(n_c);
    std::vector<weftmc::GroupedDiagonalMoments> chain_g_mom(n_c);
    std::vector<double> step_fidelities(n_c, 0.0);

    auto run_ensemble_warmup_step = [&](bool collect_moments, std::size_t depth_cap) {
      weftmc::Options w_opts = base_opts;
      w_opts.B = scales;
      w_opts.step_size = h_curr;
      w_opts.step_jitter = 0.0;
      w_opts.max_depth = std::min<std::size_t>(base_opts.max_depth, depth_cap);

      pool.parallel_dynamic(n_c, [&](std::size_t tid, std::size_t c) {
        weftmc::Sampler w_samp(*samp_targets[tid], w_opts, features);
        if (has_root[c]) w_samp.seed_cache(chain_root[c]);
        try {
          auto r = w_samp.draw(chain_q[c], chain_rng[c], collect_moments);
          chain_q[c] = r.selected.q;
          chain_root[c] = r.selected;
          has_root[c] = true;
          warmup_grads[c] += r.diagnostics.gradient_evaluations;
          warmup_fails[c] += r.diagnostics.numerical_failures;
          step_fidelities[c] = weftmc::fidelity_observation(r.diagnostics);
          if (collect_moments &&
              finite_nonneg_moments(r.moments.position, d) &&
              finite_nonneg_moments(r.moments.gradient, d)) {
            chain_q_mom[c].add(r.moments.position);
            chain_g_mom[c].add(r.moments.gradient);
          }
        } catch (const std::runtime_error&) {
          ++warmup_rejs[c];
          step_fidelities[c] = 0.0;
        }
      });

      double f_bar = 0.0;
      if (n_c >= 20) {
        std::vector<double> sf = step_fidelities;
        std::sort(sf.begin(), sf.end());
        const std::size_t trim = n_c / 20;
        double s = 0.0;
        for (std::size_t k = trim; k < n_c; ++k) s += sf[k];
        f_bar = s / static_cast<double>(n_c - trim);
      } else {
        double s = 0.0;
        for (std::size_t c = 0; c < n_c; ++c) s += step_fidelities[c];
        f_bar = s / static_cast<double>(n_c);
      }
      f_bar = std::clamp(std::isfinite(f_bar) ? f_bar : 0.0, 0.0, 1.0);
      h_curr = dual.update(f_bar);
    };

    const std::size_t depth_p1 = std::min<std::size_t>(base_opts.max_depth, 7);
    const std::size_t depth_p23 = std::min<std::size_t>(base_opts.max_depth, 8);

    for (std::size_t s = 0; s < w1; ++s) {
      run_ensemble_warmup_step(false, depth_p1);
    }

    // Rescue catastrophically trapped warmup outlier chains (U_c > median(U) + max(25, 2*d))
    // at the end of Phase 1 burn-in (strictly inside discarded warmup, before metric collection
    // and frozen-kernel sampling; multimodal basins with comparable U are untouched).
    if (n_c >= 8 && w2 + w3 >= 4) {
      std::vector<double> u_vals;
      std::vector<std::size_t> good_pool;
      u_vals.reserve(n_c);
      for (std::size_t c = 0; c < n_c; ++c) {
        if (has_root[c] && std::isfinite(chain_root[c].U)) {
          u_vals.push_back(chain_root[c].U);
        }
      }
      if (u_vals.size() >= 4) {
        std::sort(u_vals.begin(), u_vals.end());
        const double u_med = u_vals[u_vals.size() / 2];
        const double u_iqr = std::max(
            1.0, u_vals[(3 * u_vals.size()) / 4] - u_vals[u_vals.size() / 4]);
        const double u_cap = u_med + std::max(25.0, std::max(2.0 * static_cast<double>(d), 6.0 * u_iqr));
        for (std::size_t c = 0; c < n_c; ++c) {
          if (has_root[c] && std::isfinite(chain_root[c].U) && chain_root[c].U <= u_med + 2.0 * u_iqr) {
            good_pool.push_back(c);
          }
        }
        if (!good_pool.empty()) {
          for (std::size_t c = 0; c < n_c; ++c) {
            if (!has_root[c] || !std::isfinite(chain_root[c].U) || chain_root[c].U > u_cap) {
              const std::size_t donor = good_pool[c % good_pool.size()];
              chain_q[c] = chain_q[donor];
              chain_root[c] = chain_root[donor];
              has_root[c] = true;
            }
          }
        }
      }
    }

    if (do_metric && w2 > 0) {
      for (std::size_t s = 0; s < w2; ++s) {
        run_ensemble_warmup_step(true, depth_p23);
      }

      std::vector<std::size_t> valid_chains;
      std::vector<double> grad_scores;
      valid_chains.reserve(n_c);
      grad_scores.reserve(n_c);
      for (std::size_t c = 0; c < n_c; ++c) {
        if (chain_q_mom[c].count() == 0 || chain_g_mom[c].count() != chain_q_mom[c].count()) {
          continue;
        }
        const weftmc::Vec gv = chain_g_mom[c].variance();
        double gs = 0.0;
        bool ok = true;
        for (std::size_t j = 0; j < d; ++j) {
          if (!std::isfinite(gv[j]) || gv[j] < 0.0) { ok = false; break; }
          gs += std::log1p(gv[j]);
        }
        if (ok) {
          valid_chains.push_back(c);
          grad_scores.push_back(gs / static_cast<double>(d));
        }
      }

      std::vector<bool> keep_chain(n_c, false);
      if (valid_chains.size() >= 8) {
        std::vector<double> sorted_gs = grad_scores;
        std::sort(sorted_gs.begin(), sorted_gs.end());
        const double med = sorted_gs[sorted_gs.size() / 2];
        std::vector<double> abs_dev(sorted_gs.size());
        for (std::size_t i = 0; i < sorted_gs.size(); ++i) {
          abs_dev[i] = std::abs(sorted_gs[i] - med);
        }
        std::sort(abs_dev.begin(), abs_dev.end());
        const double mad = std::max(1e-6, 1.4826 * abs_dev[abs_dev.size() / 2]);
        const double cutoff = med + 6.0 * mad;
        const std::size_t max_trim = std::max<std::size_t>(1, valid_chains.size() / 20);
        std::vector<std::pair<double, std::size_t>> cand;
        cand.reserve(valid_chains.size());
        for (std::size_t i = 0; i < valid_chains.size(); ++i) {
          cand.emplace_back(grad_scores[i], valid_chains[i]);
        }
        std::sort(cand.begin(), cand.end());
        std::size_t trimmed = 0;
        for (std::size_t idx = cand.size(); idx-- > 0;) {
          if (trimmed < max_trim && cand[idx].first > cutoff) {
            ++trimmed;
          } else {
            keep_chain[cand[idx].second] = true;
          }
        }
      } else {
        for (std::size_t c : valid_chains) keep_chain[c] = true;
      }

      weftmc::GroupedDiagonalMoments pooled_q, pooled_g;
      for (std::size_t c = 0; c < n_c; ++c) {
        if (!keep_chain[c]) continue;
        const std::size_t cnt_c = chain_q_mom[c].count();
        pooled_q.add({chain_q_mom[c].mean(), chain_q_mom[c].variance()});
        pooled_g.add({chain_g_mom[c].mean(), chain_g_mom[c].variance()});
        pooled_trees_used += cnt_c;
      }

      if (pooled_q.count() >= 2 && pooled_g.count() == pooled_q.count()) {
        try {
          weftmc::Vec next_scales = weftmc::adapted_diagonal(
              pooled_q, pooled_g, reference_B, scales, adapt_cfg);
          double expansion = 1.0;
          for (std::size_t j = 0; j < d; ++j) {
            expansion = std::max(expansion, next_scales[j] / scales[j]);
          }
          scales = std::move(next_scales);
          ++pooled_metric_updates;
          compute_shared_guard(pooled_q.mean());
          max_step_eff = std::min(max_step_cfg, guard_bound);
          const double h_rescaled = std::clamp(
              dual.smoothed() / std::clamp(expansion, 0.5, 4.0),
              min_step, max_step_eff);
          h_curr = h_rescaled;
          dual.reset(h_curr, max_step_eff);
        } catch (...) {
        }
      }

      for (std::size_t s = 0; s < w3; ++s) {
        run_ensemble_warmup_step(false, depth_p23);
      }
    }

    h_curr = std::clamp(dual.smoothed(), min_step, max_step_eff);
  }

  // Stage 4: Dynamic work-stealing retained sampling (zero barriers across chains).
  weftmc::Options prod_opts = base_opts;
  prod_opts.B = scales;
  prod_opts.step_size = h_curr;
  prod_opts.allow_memory_depth_reduction = false;

  std::vector<std::string> chain_jsons(n_c);
  std::vector<std::vector<double>> all_hamiltonians(n_c, std::vector<double>(n_s, NAN));
  const std::uint64_t probe_share = probe_grad_total / n_c;

  pool.parallel_dynamic(n_c, [&](std::size_t tid, std::size_t c) {
    weftmc::Sampler prod_samp(*samp_targets[tid], prod_opts, features);
    if (has_root[c]) prod_samp.seed_cache(chain_root[c]);

    std::uint64_t ret_grads = 0, ret_fails = 0, cap_hits = 0;
    double sum_depth = 0.0, sum_states = 0.0, sum_fid = 0.0;
    double max_ebits = 0.0, sum_ekl = 0.0;

    for (std::size_t s = 0; s < n_s; ++s) {
      if (prod_opts.step_jitter > 0.0) {
        const double hj = prod_opts.step_size * (1.0 - prod_opts.step_jitter * jitter_rng[c].uniform());
        prod_samp.set_step_size(hj);
      }
      auto r = prod_samp.draw(chain_q[c], chain_rng[c], false);
      chain_q[c] = r.selected.q;
      const auto& dg = r.diagnostics;
      ret_grads += dg.gradient_evaluations;
      ret_fails += dg.numerical_failures;
      if (dg.hit_max_depth) ++cap_hits;
      sum_depth += static_cast<double>(dg.depth);
      sum_states += static_cast<double>(dg.built_states);
      sum_fid += weftmc::fidelity_observation(dg);
      max_ebits = std::max(max_ebits, dg.energy_bits);
      sum_ekl += dg.energy_kl_bits;
      all_hamiltonians[c][s] = r.selected.U + 0.5 * weftmc::dot(r.selected.p, r.selected.p);

      const weftmc::Vec phys_q = use_transport ? exec_plan->map->forward(chain_q[c]) : chain_q[c];
      const double phys_u =
          use_transport ? (r.selected.U + exec_plan->map->log_abs_det_jacobian(chain_q[c]))
                        : r.selected.U;
      std::memcpy(out_draws_3d + (c * n_s + s) * d, phys_q.data(), d * sizeof(double));
      out_lp_2d[c * n_s + s] = -phys_u;
    }

    const double bfmi_c = compute_bfmi(all_hamiltonians[c]);
    const double denom = static_cast<double>(n_s);
    const std::uint64_t probe_c = probe_share + (c == 0 ? (probe_grad_total % n_c) : 0);

    std::ostringstream cjs;
    cjs << "{"
        << "\"kernel\":\"ensemble_nuts\""
        << ",\"transport_used\":" << (use_transport ? "true" : "false")
        << ",\"transport_kind\":" << json_escape(use_transport ? exec_plan->map->kind() : "none")
        << ",\"start_fallback\":" << (start_fallback[c] ? "true" : "false")
        << ",\"final_step_size\":";
    write_json_num(cjs, h_curr);
    cjs << ",\"step_guard\":";
    write_json_num(cjs, guard_bound);
    cjs << ",\"effective_warmup\":" << w_total
        << ",\"recovery_attempts\":0"
        << ",\"warmup_rejections\":" << warmup_rejs[c]
        << ",\"flagged\":false"
        << ",\"flag_detail\":\"\""
        << ",\"warmup_grad_evals\":" << (warmup_grads[c] + probe_c)
        << ",\"retained_grad_evals\":" << ret_grads
        << ",\"probe_grad_evals\":" << probe_c
        << ",\"total_grad_calls\":" << (warmup_grads[c] + probe_c + ret_grads)
        << ",\"total_lp_calls\":0"
        << ",\"invalid_calls\":0"
        << ",\"warmup_numerical_failures\":" << warmup_fails[c]
        << ",\"retained_numerical_failures\":" << ret_fails
        << ",\"depth_cap_hits\":" << cap_hits
        << ",\"depth_cap_fraction\":";
    write_json_num(cjs, static_cast<double>(cap_hits) / denom);
    cjs << ",\"mean_tree_depth\":";
    write_json_num(cjs, sum_depth / denom);
    cjs << ",\"mean_built_states\":";
    write_json_num(cjs, sum_states / denom);
    cjs << ",\"mean_energy_fidelity\":";
    write_json_num(cjs, sum_fid / denom);
    cjs << ",\"max_energy_bits\":";
    write_json_num(cjs, max_ebits);
    cjs << ",\"mean_energy_kl_bits\":";
    write_json_num(cjs, sum_ekl / denom);
    cjs << ",\"bfmi\":";
    write_json_num(cjs, bfmi_c);
    cjs << "}";
    chain_jsons[c] = cjs.str();
  });

  double ensemble_bfmi = NAN;
  if (n_s >= 2) {
    long double h_sum = 0.0L;
    std::size_t h_cnt = 0;
    for (std::size_t c = 0; c < n_c; ++c) {
      for (std::size_t s = 0; s < n_s; ++s) {
        if (std::isfinite(all_hamiltonians[c][s])) {
          h_sum += static_cast<long double>(all_hamiltonians[c][s]);
          ++h_cnt;
        }
      }
    }
    if (h_cnt >= 4) {
      const long double h_mean = h_sum / static_cast<long double>(h_cnt);
      long double h_var = 0.0L, dh_sq = 0.0L;
      std::size_t dh_cnt = 0;
      for (std::size_t c = 0; c < n_c; ++c) {
        for (std::size_t s = 0; s < n_s; ++s) {
          const double hs = all_hamiltonians[c][s];
          if (std::isfinite(hs)) {
            const long double d0 = static_cast<long double>(hs) - h_mean;
            h_var += d0 * d0;
          }
          if (s > 0 && std::isfinite(hs) && std::isfinite(all_hamiltonians[c][s - 1])) {
            const long double d1 =
                static_cast<long double>(hs) - static_cast<long double>(all_hamiltonians[c][s - 1]);
            dh_sq += d1 * d1;
            ++dh_cnt;
          }
        }
      }
      if (h_var > 0.0L && dh_cnt > 0) {
        ensemble_bfmi = static_cast<double>(
            (dh_sq / static_cast<long double>(dh_cnt)) /
            (h_var / static_cast<long double>(h_cnt)));
      }
    }
  }

  WeftEvalCounts total{0, 0, 0};
  for (std::size_t t = 0; t < nt; ++t) {
    if (phys_counts[t]) {
      total.grad_calls += phys_counts[t]->grad_calls;
      total.lp_calls += phys_counts[t]->lp_calls;
      total.invalid_calls += phys_counts[t]->invalid_calls;
    }
  }
  if (out_counts) *out_counts = total;

  std::ostringstream js;
  js << "{\"ensemble_warmup\":true"
     << ",\"chains\":" << n_c
     << ",\"warmup_steps\":" << w_total
     << ",\"draws_per_chain\":" << n_s
     << ",\"threads\":" << nt
     << ",\"pooled_metric_updates\":" << pooled_metric_updates
     << ",\"pooled_warmup_trees\":" << pooled_trees_used
     << ",\"final_step_size\":";
  write_json_num(js, h_curr);
  js << ",\"step_guard\":";
  write_json_num(js, guard_bound);
  js << ",\"ensemble_bfmi\":";
  write_json_num(js, ensemble_bfmi);
  js << ",\"gradient_calls\":" << total.grad_calls
     << ",\"lp_calls\":" << total.lp_calls
     << ",\"invalid_evaluations\":" << total.invalid_calls
     << ",\"nuts_chains\":[";
  for (std::size_t c = 0; c < n_c; ++c) {
    if (c > 0) js << ",";
    js << chain_jsons[c];
  }
  js << "]}";
  out_json = js.str();
}

} // namespace

extern "C" {

int weft_sample_ensemble_nuts_stan(const void* raw_plan,
                                   int n_threads, const void* const* models,
                                   void* density, void* score, void* release,
                                   int sensitivity_density,
                                   const double* initial_states,
                                   const WeftEnsembleNutsConfig* cfg,
                                   double* out_draws_3d,
                                   double* out_lp_2d,
                                   WeftEvalCounts* out_counts,
                                   char* diag_json, std::size_t diag_cap,
                                   char* err, std::size_t err_len) {
  try {
    const auto* plan = static_cast<const WeftPlan*>(raw_plan);
    weftmc::require(plan != nullptr && models != nullptr && cfg != nullptr,
                    "null arguments in weft_sample_ensemble_nuts_stan");
    const std::size_t d = plan->dimension;
    const std::size_t nt = std::min<std::size_t>(
        static_cast<std::size_t>(std::max(1, n_threads)),
        static_cast<std::size_t>(std::max(1, cfg->chains)));
    for (std::size_t t = 0; t < nt; ++t) {
      weftmc::require(models[t] != nullptr, "null worker model in weft_sample_ensemble_nuts_stan");
    }
    auto getter = [&](std::size_t t) -> std::pair<std::unique_ptr<weftmc::Target>, WeftEvalCounts*> {
      auto ptr = std::make_unique<BridgeStanCAbiTarget>(
          models[t], density, score, release, static_cast<int>(d), sensitivity_density != 0);
      WeftEvalCounts* cnt_ptr = &ptr->counts;
      return {std::move(ptr), cnt_ptr};
    };
    std::string json_str;
    run_ensemble_nuts_core(plan, nt, getter, initial_states, *cfg,
                           out_draws_3d, out_lp_2d, out_counts, json_str);
    copy_json_out(json_str, diag_json, diag_cap);
    return 0;
  } catch (const std::exception& e) {
    write_err(err, err_len, e.what());
    return 1;
  } catch (...) {
    write_err(err, err_len, "unhandled C++ exception in weft_sample_ensemble_nuts_stan");
    return 1;
  }
}

int weft_sample_ensemble_nuts_callback(const void* raw_plan,
                                       weft_eval_cb cb, void* ctx,
                                       const double* initial_states,
                                       const WeftEnsembleNutsConfig* cfg,
                                       double* out_draws_3d,
                                       double* out_lp_2d,
                                       WeftEvalCounts* out_counts,
                                       char* diag_json, std::size_t diag_cap,
                                       char* err, std::size_t err_len) {
  try {
    const auto* plan = static_cast<const WeftPlan*>(raw_plan);
    weftmc::require(plan != nullptr && cfg != nullptr,
                    "null arguments in weft_sample_ensemble_nuts_callback");
    const std::size_t d = plan->dimension;
    auto getter = [&](std::size_t) -> std::pair<std::unique_ptr<weftmc::Target>, WeftEvalCounts*> {
      auto ptr = std::make_unique<CallbackCAbiTarget>(cb, ctx, static_cast<int>(d));
      WeftEvalCounts* cnt_ptr = &ptr->counts;
      return {std::move(ptr), cnt_ptr};
    };
    std::string json_str;
    run_ensemble_nuts_core(plan, 1, getter, initial_states, *cfg,
                           out_draws_3d, out_lp_2d, out_counts, json_str);
    copy_json_out(json_str, diag_json, diag_cap);
    return 0;
  } catch (const CallbackFatalError& e) {
    write_err(err, err_len, e.what());
    return 2;
  } catch (const std::exception& e) {
    write_err(err, err_len, e.what());
    return 1;
  } catch (...) {
    write_err(err, err_len, "unhandled C++ exception in weft_sample_ensemble_nuts_callback");
    return 1;
  }
}

} // extern "C"

namespace {

weftmc::MultiParentBlowupMap unpack_blowup_map(int dim, const WeftBlowupSpec& sp) {
  weftmc::require(dim > 0 && sp.n_children >= 0 && sp.n_hm >= 0 && sp.n_terms >= 0,
                  "invalid WeftBlowupSpec dimensions");
  const std::size_t n_ch = static_cast<std::size_t>(sp.n_children);
  const std::size_t n_hm = static_cast<std::size_t>(sp.n_hm);
  const std::size_t n_terms = static_cast<std::size_t>(sp.n_terms);

  std::vector<std::size_t> children(n_ch);
  std::vector<double> w0(n_ch), a0(n_ch);
  if (n_ch > 0) {
    weftmc::require(sp.children != nullptr && sp.w0 != nullptr && sp.a0 != nullptr,
                    "null children/w0/a0 in WeftBlowupSpec");
    for (std::size_t i = 0; i < n_ch; ++i) {
      weftmc::require(sp.children[i] >= 0 && sp.children[i] < dim, "child index out of range");
      children[i] = static_cast<std::size_t>(sp.children[i]);
      w0[i] = sp.w0[i];
      a0[i] = sp.a0[i];
    }
  }

  std::vector<std::size_t> hm_cols(n_hm);
  std::vector<double> hm_q0(n_hm);
  if (n_hm > 0) {
    weftmc::require(sp.hm_cols != nullptr && sp.hm_q0 != nullptr,
                    "null hm_cols/hm_q0 in WeftBlowupSpec");
    for (std::size_t h = 0; h < n_hm; ++h) {
      weftmc::require(sp.hm_cols[h] >= 0 && sp.hm_cols[h] < dim, "hm_col index out of range");
      hm_cols[h] = static_cast<std::size_t>(sp.hm_cols[h]);
      hm_q0[h] = sp.hm_q0[h];
    }
  }

  std::vector<weftmc::MultiParentBlowupMap::ParentTerm> terms;
  terms.reserve(n_terms);
  if (n_terms > 0) {
    weftmc::require(sp.term_parents != nullptr && sp.term_offsets != nullptr,
                    "null term_parents/term_offsets in WeftBlowupSpec");
    for (std::size_t ti = 0; ti < n_terms; ++ti) {
      const int off0 = sp.term_offsets[ti];
      const int off1 = sp.term_offsets[ti + 1];
      weftmc::require(off0 >= 0 && off1 >= off0, "invalid term CSR offsets in WeftBlowupSpec");
      const std::size_t mt = static_cast<std::size_t>(off1 - off0);
      weftmc::require(sp.term_parents[ti] >= 0 && sp.term_parents[ti] < dim,
                      "parent index out of range in WeftBlowupSpec");
      weftmc::MultiParentBlowupMap::ParentTerm term;
      term.parent = static_cast<std::size_t>(sp.term_parents[ti]);
      if (mt > 0) {
        weftmc::require(sp.term_child_pos != nullptr && sp.term_alpha != nullptr &&
                            sp.term_c_prior != nullptr && sp.term_mu0 != nullptr,
                        "null term arrays in WeftBlowupSpec");
        term.child_positions.resize(mt);
        term.alpha.resize(mt);
        term.c_prior.resize(mt);
        term.mu0.resize(mt);
        for (std::size_t k = 0; k < mt; ++k) {
          const std::size_t src = static_cast<std::size_t>(off0) + k;
          weftmc::require(sp.term_child_pos[src] >= 0 && sp.term_child_pos[src] < sp.n_children,
                          "child_pos out of range in WeftBlowupSpec");
          term.child_positions[k] = static_cast<std::size_t>(sp.term_child_pos[src]);
          term.alpha[k] = sp.term_alpha[src];
          term.c_prior[k] = sp.term_c_prior[src];
          term.mu0[k] = sp.term_mu0[src];
        }
        if (n_hm > 0 && sp.term_has_hm != nullptr && sp.term_has_hm[ti] != 0 &&
            sp.term_hm_M != nullptr) {
          term.hm_M.assign(sp.term_hm_M + static_cast<std::size_t>(off0) * n_hm,
                           sp.term_hm_M + static_cast<std::size_t>(off1) * n_hm);
        }
      }
      terms.push_back(std::move(term));
    }
  }

  return weftmc::MultiParentBlowupMap(static_cast<std::size_t>(dim),
                                      std::move(children), std::move(w0), std::move(a0),
                                      std::move(hm_cols), std::move(hm_q0), std::move(terms));
}

} // namespace

extern "C" {

int weft_eval_blowup_map(int dim, const WeftBlowupSpec* spec,
                         int n, const double* xi, const double* g_u_q,
                         double* out_q, double* out_log_jac, double* out_g_u_xi,
                         char* err, std::size_t err_len) {
  try {
    weftmc::require(dim > 0 && spec != nullptr && n >= 0 && xi != nullptr,
                    "invalid arguments to weft_eval_blowup_map");
    const auto map = unpack_blowup_map(dim, *spec);
    const std::size_t d = static_cast<std::size_t>(dim);
    std::vector<double> prec_buf, num_buf;
    for (int i = 0; i < n; ++i) {
      const double* xi_row = xi + static_cast<std::size_t>(i) * d;
      if (out_q) {
        const double lj = map.forward_row(xi_row, out_q + static_cast<std::size_t>(i) * d,
                                          prec_buf, num_buf);
        if (out_log_jac) out_log_jac[i] = lj;
      }
      if (g_u_q && out_g_u_xi) {
        double lj = 0.0;
        map.forward_and_pullback_potential(xi_row, g_u_q + static_cast<std::size_t>(i) * d,
                                           out_g_u_xi + static_cast<std::size_t>(i) * d, lj);
        if (out_log_jac && !out_q) out_log_jac[i] = lj;
      }
    }
    return 0;
  } catch (const std::exception& e) {
    write_err(err, err_len, e.what());
    return 1;
  }
}

int weft_fit_stein_vi_stan_blowup(int n_threads, const void* const* models,
                                  void* density, void* score, void* release,
                                  int dim, int sensitivity_density,
                                  const WeftBlowupSpec* spec,
                                  const double* initial, const double* units,
                                  const WeftSteinViConfig* cfg,
                                  void** out_plan, WeftEvalCounts* out_counts,
                                  char* diag_json, std::size_t diag_cap,
                                  char* err, std::size_t err_len) {
  try {
    weftmc::require(spec != nullptr && cfg != nullptr && out_plan != nullptr,
                    "null arguments in weft_fit_stein_vi_stan_blowup");
    BridgeStanBatchTarget base_target(n_threads, models, density, score, release,
                                      dim, sensitivity_density != 0);
    const auto blowup = unpack_blowup_map(dim, *spec);
    weftmc::BlowupBatchTarget pb_target(base_target, blowup);
    auto plan = fit_stein_vi_plan_impl(pb_target, base_target.counts, dim, initial, units, *cfg);
    if (out_counts) *out_counts = plan->counts;
    copy_json_out(plan->diagnostics_json, diag_json, diag_cap);
    *out_plan = plan.release();
    return 0;
  } catch (const std::exception& e) {
    write_err(err, err_len, e.what());
    return 1;
  } catch (...) {
    write_err(err, err_len, "unhandled C++ exception in weft_fit_stein_vi_stan_blowup");
    return 1;
  }
}

int weft_eval_latent_stan_blowup_mt(const void* raw_plan,
                                    int n_threads, const void* const* models,
                                    void* density, void* score, void* release,
                                    int sensitivity_density,
                                    const WeftBlowupSpec* spec,
                                    int n, int dim,
                                    const double* z, double* out_xi, double* out_lp,
                                    WeftEvalCounts* out_counts,
                                    char* err, std::size_t err_len) {
  try {
    const auto* plan = static_cast<const WeftPlan*>(raw_plan);
    weftmc::require(plan != nullptr && plan->map && spec != nullptr && n >= 0 && n_threads >= 1 &&
                        models != nullptr && static_cast<std::size_t>(dim) == plan->dimension,
                    "invalid arguments to weft_eval_latent_stan_blowup_mt");
    if (n == 0) {
      if (out_counts) *out_counts = WeftEvalCounts{0, 0, 0};
      return 0;
    }
    const auto blowup = unpack_blowup_map(dim, *spec);
    const std::size_t d = plan->dimension;
    const std::size_t nt = static_cast<std::size_t>(n_threads);
    const auto density_fn = reinterpret_cast<bs_density_fn>(density);
    const auto score_fn = reinterpret_cast<bs_score_fn>(score);
    const auto release_fn = reinterpret_cast<bs_free_fn>(release);
    const bool use_score = sensitivity_density != 0;

    for (std::size_t t = 0; t < nt; ++t) {
      weftmc::require(models[t] != nullptr, "null worker model pointer in weft_eval_latent_stan_blowup_mt");
    }

    weftmc::WorkerPool pool(nt);
    std::vector<WeftEvalCounts> worker_counts(nt, WeftEvalCounts{0, 0, 0});

    pool.parallel_rows(static_cast<std::size_t>(n),
                       [&](std::size_t tid, std::size_t begin, std::size_t end) {
      const void* mod = models[tid];
      auto& wc = worker_counts[tid];
      weftmc::Vec zi(d);
      std::vector<double> q_buf(d, NAN);
      std::vector<double> prec_buf, num_buf;
      std::vector<double> score_buf(use_score ? d : 0, NAN);

      for (std::size_t i = begin; i < end; ++i) {
        std::memcpy(zi.data(), z + i * d, d * sizeof(double));
        double* xi_row = out_xi + i * d;
        try {
          weftmc::Vec xi_v = plan->map->forward(zi);
          const double logdet_plan = plan->map->log_abs_det_jacobian(zi);
          std::memcpy(xi_row, xi_v.data(), d * sizeof(double));
          bool finite_xi = std::isfinite(logdet_plan);
          for (std::size_t j = 0; j < d && finite_xi; ++j) {
            if (!std::isfinite(xi_row[j])) finite_xi = false;
          }
          if (!finite_xi) {
            ++wc.invalid_calls;
            out_lp[i] = NAN;
            continue;
          }
          const double logdet_bu = blowup.forward_row(xi_row, q_buf.data(), prec_buf, num_buf);
          bool finite_q = std::isfinite(logdet_bu);
          for (std::size_t j = 0; j < d && finite_q; ++j) {
            if (!std::isfinite(q_buf[j])) finite_q = false;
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
            rc = score_fn(mod, false, true, q_buf.data(), &phys_lp, score_buf.data(), &bs_err);
            ok = (rc == 0) && std::isfinite(phys_lp);
            if (ok) {
              for (std::size_t j = 0; j < d; ++j) {
                if (!std::isfinite(score_buf[j])) { ok = false; break; }
              }
            }
          } else {
            ++wc.lp_calls;
            rc = density_fn(mod, false, true, q_buf.data(), &phys_lp, &bs_err);
            ok = (rc == 0) && std::isfinite(phys_lp);
          }
          if (bs_err && release_fn) release_fn(bs_err);
          if (!ok) {
            ++wc.invalid_calls;
            out_lp[i] = latent_failure_value(rc == 0, phys_lp, logdet_plan + logdet_bu);
          } else {
            const double total = phys_lp + logdet_bu + logdet_plan;
            out_lp[i] = std::isfinite(total) ? total : NAN;
          }
        } catch (const weftmc::NumericalError&) {
          for (std::size_t j = 0; j < d; ++j) xi_row[j] = NAN;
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

int weft_eval_atlas_stan_blowup_mt(const void* raw_plan,
                                   int n_threads, const void* const* models,
                                   void* density, void* score, void* release,
                                   int sensitivity_density,
                                   const WeftBlowupSpec* spec,
                                   int n, int dim, int n_charts,
                                   const double* z, const int* chart_ids,
                                   double* out_xi, double* out_phys_lp, double* out_chart_log_q,
                                   WeftEvalCounts* out_counts,
                                   char* err, std::size_t err_len) {
  try {
    const auto* plan = static_cast<const WeftPlan*>(raw_plan);
    weftmc::require(plan != nullptr && plan->map && spec != nullptr && n >= 0 && n_threads >= 1 &&
                        models != nullptr && static_cast<std::size_t>(dim) == plan->dimension,
                    "invalid arguments to weft_eval_atlas_stan_blowup_mt");
    std::vector<const weftmc::TransportMap*> charts;
    if (plan->atlas_maps.empty()) {
      charts.push_back(plan->map.get());
    } else {
      for (const auto& mp : plan->atlas_maps) charts.push_back(mp.get());
    }
    weftmc::require(n_charts == static_cast<int>(charts.size()),
                    "n_charts mismatch in weft_eval_atlas_stan_blowup_mt");
    if (n == 0) {
      if (out_counts) *out_counts = WeftEvalCounts{0, 0, 0};
      return 0;
    }
    const auto blowup = unpack_blowup_map(dim, *spec);
    const std::size_t d = plan->dimension;
    const std::size_t nc = charts.size();
    const std::size_t nt = static_cast<std::size_t>(n_threads);
    const auto density_fn = reinterpret_cast<bs_density_fn>(density);
    const auto score_fn = reinterpret_cast<bs_score_fn>(score);
    const auto release_fn = reinterpret_cast<bs_free_fn>(release);
    const bool use_score = sensitivity_density != 0;

    for (std::size_t t = 0; t < nt; ++t) {
      weftmc::require(models[t] != nullptr, "null worker model pointer in weft_eval_atlas_stan_blowup_mt");
    }

    weftmc::WorkerPool pool(nt);
    std::vector<WeftEvalCounts> worker_counts(nt, WeftEvalCounts{0, 0, 0});

    pool.parallel_rows(static_cast<std::size_t>(n),
                       [&](std::size_t tid, std::size_t begin, std::size_t end) {
      const void* mod = models[tid];
      auto& wc = worker_counts[tid];
      weftmc::Vec zi(d);
      std::vector<double> q_buf(d, NAN);
      std::vector<double> prec_buf, num_buf;
      std::vector<double> score_buf(use_score ? d : 0, NAN);

      for (std::size_t i = begin; i < end; ++i) {
        std::memcpy(zi.data(), z + i * d, d * sizeof(double));
        double* xi_row = out_xi + i * d;
        double* logq_row = out_chart_log_q + i * nc;
        for (std::size_t c = 0; c < nc; ++c) logq_row[c] = -INFINITY;
        const int cid = chart_ids[i];
        if (cid < 0 || static_cast<std::size_t>(cid) >= nc || !charts[static_cast<std::size_t>(cid)]) {
          for (std::size_t j = 0; j < d; ++j) xi_row[j] = NAN;
          out_phys_lp[i] = NAN;
          ++wc.invalid_calls;
          continue;
        }
        const std::size_t alpha = static_cast<std::size_t>(cid);
        try {
          weftmc::Vec xi_v = charts[alpha]->forward(zi);
          const double logdet_alpha = charts[alpha]->log_abs_det_jacobian(zi);
          std::memcpy(xi_row, xi_v.data(), d * sizeof(double));
          bool finite_xi = std::isfinite(logdet_alpha);
          for (std::size_t j = 0; j < d && finite_xi; ++j) {
            if (!std::isfinite(xi_row[j])) finite_xi = false;
          }
          if (!finite_xi) {
            ++wc.invalid_calls;
            out_phys_lp[i] = NAN;
            continue;
          }
          logq_row[alpha] = latent_mixture_logpdf_vec(zi) - logdet_alpha;
          for (std::size_t beta = 0; beta < nc; ++beta) {
            if (beta == alpha || !charts[beta]) continue;
            try {
              const weftmc::Vec z_beta = charts[beta]->inverse(xi_v);
              const double ld_beta = charts[beta]->log_abs_det_jacobian(z_beta);
              const double lq_b = latent_mixture_logpdf_vec(z_beta) - ld_beta;
              if (std::isfinite(lq_b)) logq_row[beta] = lq_b;
            } catch (const weftmc::NumericalError&) {
              logq_row[beta] = -INFINITY;
            }
          }

          const double logdet_bu = blowup.forward_row(xi_row, q_buf.data(), prec_buf, num_buf);
          bool finite_q = std::isfinite(logdet_bu);
          for (std::size_t j = 0; j < d && finite_q; ++j) {
            if (!std::isfinite(q_buf[j])) finite_q = false;
          }
          if (!finite_q) {
            ++wc.invalid_calls;
            out_phys_lp[i] = NAN;
            continue;
          }

          char* bs_err = nullptr;
          double phys_lp = NAN;
          int rc = 0;
          bool ok = false;
          if (use_score) {
            ++wc.grad_calls;
            rc = score_fn(mod, false, true, q_buf.data(), &phys_lp, score_buf.data(), &bs_err);
            ok = (rc == 0) && std::isfinite(phys_lp);
            if (ok) {
              for (std::size_t j = 0; j < d; ++j) {
                if (!std::isfinite(score_buf[j])) { ok = false; break; }
              }
            }
          } else {
            ++wc.lp_calls;
            rc = density_fn(mod, false, true, q_buf.data(), &phys_lp, &bs_err);
            ok = (rc == 0) && std::isfinite(phys_lp);
          }
          if (bs_err && release_fn) release_fn(bs_err);
          if (!ok) {
            ++wc.invalid_calls;
            out_phys_lp[i] = NAN;
          } else {
            const double total = phys_lp + logdet_bu;
            out_phys_lp[i] = std::isfinite(total) ? total : NAN;
          }
        } catch (const weftmc::NumericalError&) {
          for (std::size_t j = 0; j < d; ++j) xi_row[j] = NAN;
          out_phys_lp[i] = NAN;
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

} // extern "C"

namespace {

weftmc::ebl::BlockSpec unpack_ebl_spec(const WeftEblSpec& sp) {
  weftmc::require(sp.dim > 0 && sp.g_dim >= 0 && sp.n_blocks > 0 &&
                      sp.block_offsets != nullptr && sp.block_indices != nullptr,
                  "invalid WeftEblSpec");
  weftmc::ebl::BlockSpec out;
  out.dim = static_cast<std::size_t>(sp.dim);
  out.globals.resize(static_cast<std::size_t>(sp.g_dim));
  if (sp.g_dim > 0) {
    weftmc::require(sp.globals != nullptr, "null globals in WeftEblSpec");
    for (int i = 0; i < sp.g_dim; ++i) {
      weftmc::require(sp.globals[i] >= 0 && sp.globals[i] < sp.dim, "global index out of range");
      out.globals[static_cast<std::size_t>(i)] = static_cast<std::size_t>(sp.globals[i]);
    }
  }
  const std::size_t K = static_cast<std::size_t>(sp.n_blocks);
  out.blocks.resize(K);
  out.L_offsets.resize(K + 1, 0);
  out.b_max = 0;
  out.d_local = 0;
  for (std::size_t k = 0; k < K; ++k) {
    const int o0 = sp.block_offsets[k];
    const int o1 = sp.block_offsets[k + 1];
    weftmc::require(o0 >= 0 && o1 > o0, "invalid block_offsets in WeftEblSpec");
    const std::size_t m = static_cast<std::size_t>(o1 - o0);
    out.blocks[k].resize(m);
    for (std::size_t r = 0; r < m; ++r) {
      const int idx = sp.block_indices[static_cast<std::size_t>(o0) + r];
      weftmc::require(idx >= 0 && idx < sp.dim, "block index out of range in WeftEblSpec");
      out.blocks[k][r] = static_cast<std::size_t>(idx);
    }
    if (m > out.b_max) out.b_max = m;
    out.d_local += m;
    out.L_offsets[k + 1] = out.L_offsets[k] + m * m;
  }
  out.total_L_elems = out.L_offsets[K];
  return out;
}

} // namespace

extern "C" {

int weft_ebl_eval_marginal_batch_stan(int n_threads, const void* const* models,
                                      void* density, void* score, void* release,
                                      int sensitivity_density,
                                      const WeftEblSpec* raw_spec,
                                      int n_g, const double* xg_batch,
                                      const double* q_init, int per_row_init,
                                      int max_newton, double tol, double fd_eps,
                                      int* out_valid, int* out_floored,
                                      double* out_marg, double* out_lp, double* out_logdet,
                                      double* out_q_mode, double* out_L_blocks,
                                      WeftEvalCounts* out_counts,
                                      char* err, std::size_t err_len) {
  try {
    (void)density;
    (void)sensitivity_density;
    weftmc::require(n_threads >= 1 && models != nullptr && score != nullptr &&
                        raw_spec != nullptr && n_g >= 0 && q_init != nullptr,
                    "invalid arguments to weft_ebl_eval_marginal_batch_stan");
    if (n_g == 0) {
      if (out_counts) *out_counts = WeftEvalCounts{0, 0, 0};
      return 0;
    }
    const auto spec = unpack_ebl_spec(*raw_spec);
    const std::size_t d = spec.dim;
    const std::size_t g_dim = spec.globals.size();
    const std::size_t nt = std::min<std::size_t>(
        static_cast<std::size_t>(n_threads), static_cast<std::size_t>(n_g));
    const auto score_fn = reinterpret_cast<bs_score_fn>(score);
    const auto release_fn = reinterpret_cast<bs_free_fn>(release);
    for (std::size_t t = 0; t < nt; ++t) {
      weftmc::require(models[t] != nullptr, "null worker model in weft_ebl_eval_marginal_batch_stan");
    }

    weftmc::WorkerPool pool(nt);
    std::vector<WeftEvalCounts> worker_counts(nt, WeftEvalCounts{0, 0, 0});

    pool.parallel_rows(static_cast<std::size_t>(n_g),
                       [&](std::size_t tid, std::size_t begin, std::size_t end) {
      const void* mod = models[tid];
      auto& wc = worker_counts[tid];
      auto eval_score = [&](const double* q_in, double& lp_out, double* g_out) -> bool {
        ++wc.grad_calls;
        char* bs_err = nullptr;
        const int rc = score_fn(mod, false, true, q_in, &lp_out, g_out, &bs_err);
        if (bs_err && release_fn) release_fn(bs_err);
        bool ok = (rc == 0) && std::isfinite(lp_out);
        if (ok) {
          for (std::size_t j = 0; j < d; ++j) {
            if (!std::isfinite(g_out[j])) { ok = false; break; }
          }
        }
        if (!ok) ++wc.invalid_calls;
        return ok;
      };

      for (std::size_t m = begin; m < end; ++m) {
        const double* xg_m = (g_dim > 0 && xg_batch) ? (xg_batch + m * g_dim) : nullptr;
        const double* qi_m = (per_row_init != 0) ? (q_init + m * d) : q_init;
        auto sol = weftmc::ebl::solve_conditional_blocks_one(
            spec, xg_m, qi_m, max_newton, tol, fd_eps, eval_score);
        if (out_valid) out_valid[m] = sol.valid ? 1 : 0;
        if (out_floored) out_floored[m] = sol.was_floored ? 1 : 0;
        if (out_marg) out_marg[m] = sol.valid ? sol.marg_val : NAN;
        if (out_lp) out_lp[m] = sol.valid ? sol.lp : NAN;
        if (out_logdet) out_logdet[m] = sol.valid ? sol.logdet_L : NAN;
        if (out_q_mode) {
          if (sol.valid) {
            std::memcpy(out_q_mode + m * d, sol.q_mode.data(), d * sizeof(double));
          } else {
            for (std::size_t j = 0; j < d; ++j) out_q_mode[m * d + j] = NAN;
          }
        }
        if (out_L_blocks) {
          if (sol.valid) {
            std::memcpy(out_L_blocks + m * spec.total_L_elems,
                        sol.L_blocks.data(), spec.total_L_elems * sizeof(double));
          } else {
            for (std::size_t j = 0; j < spec.total_L_elems; ++j) {
              out_L_blocks[m * spec.total_L_elems + j] = NAN;
            }
          }
        }
      }
    });

    WeftEvalCounts total{0, 0, 0};
    for (const auto& wc : worker_counts) {
      total.grad_calls += wc.grad_calls;
      total.lp_calls += wc.lp_calls;
      total.invalid_calls += wc.invalid_calls;
    }
    if (out_counts) *out_counts = total;
    return 0;
  } catch (const std::exception& e) {
    write_err(err, err_len, e.what());
    return 1;
  }
}

int weft_ebl_eval_cond_draws_stan(int n_threads, const void* const* models,
                                  void* density, void* score, void* release,
                                  int sensitivity_density,
                                  const WeftEblSpec* raw_spec,
                                  int n_g, int n_per_g,
                                  const double* q_modes, const double* L_blocks,
                                  const double* z_local, int need_grad,
                                  double* out_q, double* out_lp, double* out_grad,
                                  WeftEvalCounts* out_counts,
                                  char* err, std::size_t err_len) {
  try {
    weftmc::require(n_threads >= 1 && models != nullptr && density != nullptr &&
                        score != nullptr && raw_spec != nullptr && n_g >= 0 && n_per_g >= 0 &&
                        q_modes != nullptr && L_blocks != nullptr && z_local != nullptr &&
                        out_q != nullptr && out_lp != nullptr,
                    "invalid arguments to weft_ebl_eval_cond_draws_stan");
    const std::size_t total_rows = static_cast<std::size_t>(n_g) * static_cast<std::size_t>(n_per_g);
    if (total_rows == 0) {
      if (out_counts) *out_counts = WeftEvalCounts{0, 0, 0};
      return 0;
    }
    const auto spec = unpack_ebl_spec(*raw_spec);
    const std::size_t d = spec.dim;
    const std::size_t K = spec.blocks.size();
    const std::size_t R = static_cast<std::size_t>(n_per_g);
    const std::size_t nt = std::min<std::size_t>(static_cast<std::size_t>(n_threads), total_rows);
    const auto density_fn = reinterpret_cast<bs_density_fn>(density);
    const auto score_fn = reinterpret_cast<bs_score_fn>(score);
    const auto release_fn = reinterpret_cast<bs_free_fn>(release);
    const bool use_score = (need_grad != 0) || (sensitivity_density != 0);

    for (std::size_t t = 0; t < nt; ++t) {
      weftmc::require(models[t] != nullptr, "null worker model in weft_ebl_eval_cond_draws_stan");
    }

    weftmc::WorkerPool pool(nt);
    std::vector<WeftEvalCounts> worker_counts(nt, WeftEvalCounts{0, 0, 0});

    pool.parallel_rows(total_rows, [&](std::size_t tid, std::size_t begin, std::size_t end) {
      const void* mod = models[tid];
      auto& wc = worker_counts[tid];
      std::vector<double> dx_b(spec.b_max, 0.0);
      std::vector<double> score_buf(use_score ? d : 0, NAN);

      for (std::size_t row = begin; row < end; ++row) {
        const std::size_t m = row / R;
        const double* qm = q_modes + m * d;
        const double* Lm_base = L_blocks + m * spec.total_L_elems;
        const double* z_row = z_local + row * spec.d_local;
        double* q_dst = out_q + row * d;
        std::memcpy(q_dst, qm, d * sizeof(double));

        std::size_t z_off = 0;
        for (std::size_t k = 0; k < K; ++k) {
          const auto& blk = spec.blocks[k];
          const std::size_t mb = blk.size();
          const double* Lk = Lm_base + spec.L_offsets[k];
          weftmc::ebl::solve_upper_transpose(mb, Lk, z_row + z_off, dx_b.data());
          for (std::size_t r = 0; r < mb; ++r) q_dst[blk[r]] += dx_b[r];
          z_off += mb;
        }

        bool fin_q = true;
        for (std::size_t j = 0; j < d; ++j) {
          if (!std::isfinite(q_dst[j])) { fin_q = false; break; }
        }
        if (!fin_q) {
          ++wc.invalid_calls;
          out_lp[row] = NAN;
          if (need_grad && out_grad) {
            for (std::size_t j = 0; j < d; ++j) out_grad[row * d + j] = NAN;
          }
          continue;
        }

        char* bs_err = nullptr;
        double lp = NAN;
        int rc = 0;
        bool ok = false;
        if (use_score) {
          ++wc.grad_calls;
          rc = score_fn(mod, false, true, q_dst, &lp, score_buf.data(), &bs_err);
          ok = (rc == 0) && std::isfinite(lp);
          if (ok) {
            for (std::size_t j = 0; j < d; ++j) {
              if (!std::isfinite(score_buf[j])) { ok = false; break; }
            }
          }
        } else {
          ++wc.lp_calls;
          rc = density_fn(mod, false, true, q_dst, &lp, &bs_err);
          ok = (rc == 0) && std::isfinite(lp);
        }
        if (bs_err && release_fn) release_fn(bs_err);
        if (!ok) {
          ++wc.invalid_calls;
          out_lp[row] = NAN;
          if (need_grad && out_grad) {
            for (std::size_t j = 0; j < d; ++j) out_grad[row * d + j] = NAN;
          }
        } else {
          out_lp[row] = lp;
          if (need_grad && out_grad) {
            std::memcpy(out_grad + row * d, score_buf.data(), d * sizeof(double));
          }
        }
      }
    });

    WeftEvalCounts total{0, 0, 0};
    for (const auto& wc : worker_counts) {
      total.grad_calls += wc.grad_calls;
      total.lp_calls += wc.lp_calls;
      total.invalid_calls += wc.invalid_calls;
    }
    if (out_counts) *out_counts = total;
    return 0;
  } catch (const std::exception& e) {
    write_err(err, err_len, e.what());
    return 1;
  }
}

} // extern "C"
