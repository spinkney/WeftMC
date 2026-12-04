#pragma once
// Bou-Rabee GIST (arXiv:2404.15253, arXiv:2506.18746) locally-adaptive dyadic HMC kernel
// paired with Calico's Gaussian-reference harmonic split integrator:
//   U_tilde(z) = 0.5 * ||z||^2 + R(z),  residual force = grad U_tilde(z) - z.
#include "core.hpp"
#include "transport.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace weftmc {

enum class GistSelectorMode {
  gibbs_sequential = 0, // Sequential stopping-gate Gibbs law: O(2^k) evaluations up to chosen level k.
  gibbs_full = 1        // Full Boltzmann softmax enumeration over k in {0, ..., max_level}.
};

struct GistPhasePoint {
  Vec z, p, grad;
  double U = 0.0;
  double energy() const { return U + 0.5 * dot(p, p); }
};

struct GistTrialRecord {
  std::size_t level = 0;
  std::size_t microsteps = 0;
  std::size_t completed_microsteps = 0;
  std::size_t gradient_evaluations = 0;
  bool valid = false;
  double energy_span = std::numeric_limits<double>::infinity();
  double energy_error = std::numeric_limits<double>::quiet_NaN();
  GistPhasePoint endpoint;
  std::string failure;
};

struct GistOptions {
  double macro_interval = 1.15;          // Macro phase tau in (0, pi / 2)
  double interval_jitter = 0.25;         // State-independent uniform relative jitter in [0, 0.9]
  std::size_t max_level = 8;             // Dyadic microsteps 2^k for k in {0, ..., max_level}
  double energy_scale = 0.25;            // GIST Gibbs scale s_E > 0
  double stop_tolerance = 0.35;          // Sequential GIST target span threshold delta_tol
  double work_penalty = 0.35;            // Cost penalty alpha * k (sequential or full softmax)
  double uniform_mixture = 0.04;         // Positive support floor epsilon in (0, 1)
  std::size_t sweeps_per_draw = 1;       // Fixed number of macro transitions per sample
  double momentum_refresh = 1.0;         // 1.0 = full Gaussian refresh, (0,1) = partial OU refresh
  GistSelectorMode selector = GistSelectorMode::gibbs_sequential;
};

// Symmetric volume-preserving Gaussian-reference harmonic split integrator:
//   1. Half residual kick:  p_{1/2} = p - (h / 2) * (grad U(z) - z)
//   2. Harmonic rotation:   z'      =  cos(h) * z + sin(h) * p_{1/2}
//                           p'_{1/2}=  cos(h) * p_{1/2} - sin(h) * z
//   3. Half residual kick:  p'      = p'_{1/2} - (h / 2) * (grad U(z') - z')
// At k = 0 on standard Gaussians (grad U(z) == z), residual kicks vanish identically
// and exact energy error is 0 for every tau in (0, pi / 2).
class GistSplitIntegrator {
  const Target& target_;
  std::size_t d_;

  void eval_state(GistPhasePoint& s, std::size_t& calls) const {
    ++calls;
    target_.evaluate(s.z, s.U, s.grad);
    require(s.grad.size() == d_, "GIST target gradient dimension mismatch");
    finite(s.U, "GIST potential");
    finite(s.grad, "GIST gradient");
  }

  void microstep(GistPhasePoint& s, double h, std::size_t& calls) const {
    const double half_h = 0.5 * h;
    const double c = std::cos(h);
    const double sn = std::sin(h);
    for (std::size_t j = 0; j < d_; ++j) {
      const double zj = s.z[j];
      const double p_half = s.p[j] - half_h * (s.grad[j] - zj);
      s.z[j] = c * zj + sn * p_half;
      s.p[j] = c * p_half - sn * zj;
    }
    finite(s.z, "GIST microstep position");
    eval_state(s, calls);
    for (std::size_t j = 0; j < d_; ++j) {
      s.p[j] -= half_h * (s.grad[j] - s.z[j]);
    }
    finite(s.p, "GIST microstep momentum");
    finite(s.energy(), "GIST microstep energy");
  }

public:
  explicit GistSplitIntegrator(const Target& target)
      : target_(target), d_(target.dimension()) {
    require(d_ > 0, "GIST target dimension must be positive");
  }

  std::size_t dimension() const { return d_; }

  GistPhasePoint root(Vec z, Vec p, std::size_t& calls) const {
    require(z.size() == d_ && p.size() == d_, "GIST root dimension mismatch");
    finite(z, "GIST root position");
    finite(p, "GIST root momentum");
    GistPhasePoint s{std::move(z), std::move(p), Vec{}, 0.0};
    eval_state(s, calls);
    finite(s.energy(), "GIST root energy");
    return s;
  }

  GistTrialRecord integrate(const GistPhasePoint& start, std::size_t level, double tau) const {
    require(level <= 14, "GIST level exceeds bounded work limit");
    require(std::isfinite(tau) && tau > 0.0 && tau <= 1.57079632679489661923,
            "GIST macro interval tau must lie in (0, pi / 2]");
    require(start.z.size() == d_ && start.p.size() == d_ && start.grad.size() == d_,
            "GIST state dimension mismatch");
    finite(start.z, "GIST start z");
    finite(start.p, "GIST start p");
    finite(start.grad, "GIST start grad");

    GistTrialRecord rec;
    rec.level = level;
    rec.microsteps = std::size_t(1) << level;
    rec.endpoint = start;

    const double h = tau / static_cast<double>(rec.microsteps);
    const double e0 = start.energy();
    double lo = e0, hi = e0;
    try {
      for (std::size_t step = 0; step < rec.microsteps; ++step) {
        microstep(rec.endpoint, h, rec.gradient_evaluations);
        ++rec.completed_microsteps;
        const double e = rec.endpoint.energy();
        lo = std::min(lo, e);
        hi = std::max(hi, e);
      }
      rec.energy_span = hi - lo;
      rec.energy_error = rec.endpoint.energy() - e0;
      rec.valid = std::isfinite(rec.energy_span) && std::isfinite(rec.energy_error);
    } catch (const NumericalError& err) {
      rec.failure = err.what();
      rec.valid = false;
    }
    return rec;
  }

  // Exact deterministic involution F_k(z, p) = R(Phi_{tau / 2^k}^{(2^k)}(z, p)) with R(z, p) = (z, -p).
  GistTrialRecord involution(const GistPhasePoint& start, std::size_t level, double tau) const {
    auto rec = integrate(start, level, tau);
    if (rec.valid) {
      for (double& pj : rec.endpoint.p) pj = -pj;
    }
    return rec;
  }
};

struct GistTransition {
  GistPhasePoint root, selected, proposal;
  std::size_t selected_level = 0;
  std::size_t gradient_evaluations = 0;
  double tau = 0.0;
  double forward_probability = 0.0;
  double reverse_probability = 0.0;
  double log_acceptance = -std::numeric_limits<double>::infinity();
  double energy_error = 0.0;
  bool accepted = false;
  bool valid_proposal = false;
};

class GistSplitKernel {
  GistSplitIntegrator integrator_;
  GistOptions options_;

  double stop_gate_prob(const GistTrialRecord& trial, std::size_t level) const {
    if (!trial.valid || !std::isfinite(trial.energy_span)) return 0.0;
    const double logit = std::clamp(
        (trial.energy_span - options_.stop_tolerance) / options_.energy_scale +
            options_.work_penalty * static_cast<double>(level),
        -60.0, 60.0);
    const double sig = 1.0 / (1.0 + std::exp(logit));
    return (1.0 - options_.uniform_mixture) * sig + 0.5 * options_.uniform_mixture;
  }

  GistTransition step_sequential(const GistPhasePoint& root,
                                 double tau,
                                 RNG& rng,
                                 std::size_t init_calls) const {
    GistTransition tr;
    tr.root = root;
    tr.selected = root;
    tr.tau = tau;
    tr.gradient_evaluations = init_calls;

    double survival = 1.0;
    GistTrialRecord chosen_trial;
    bool chosen = false;

    for (std::size_t k = 0; k <= options_.max_level; ++k) {
      auto trial = integrator_.integrate(root, k, tau);
      tr.gradient_evaluations += trial.gradient_evaluations;

      if (k < options_.max_level) {
        const double q_stop = stop_gate_prob(trial, k);
        if (q_stop > 0.0) {
          const double u_stop = rng.uniform();
          if (u_stop < q_stop) {
            tr.selected_level = k;
            tr.forward_probability = survival * q_stop;
            chosen_trial = std::move(trial);
            chosen = true;
            break;
          }
        }
        survival *= (1.0 - q_stop);
        if (!(survival > 0.0)) break;
      } else {
        if (trial.valid) {
          tr.selected_level = k;
          tr.forward_probability = survival;
          chosen_trial = std::move(trial);
          chosen = true;
        }
      }
    }

    if (!chosen || !(tr.forward_probability > 0.0)) {
      return tr;
    }

    tr.valid_proposal = true;
    tr.proposal = std::move(chosen_trial.endpoint);
    for (double& pj : tr.proposal.p) pj = -pj;
    tr.energy_error = tr.proposal.energy() - tr.root.energy();

    // Evaluate exact reverse probability p_k(proposal; tau) using ONLY levels 0 .. k!
    double rev_survival = 1.0;
    double rev_prob = 0.0;
    for (std::size_t j = 0; j <= tr.selected_level; ++j) {
      auto rev_trial = integrator_.integrate(tr.proposal, j, tau);
      tr.gradient_evaluations += rev_trial.gradient_evaluations;
      if (j < tr.selected_level) {
        const double q_rev = stop_gate_prob(rev_trial, j);
        rev_survival *= (1.0 - q_rev);
        if (!(rev_survival > 0.0)) break;
      } else {
        if (tr.selected_level < options_.max_level) {
          rev_prob = rev_survival * stop_gate_prob(rev_trial, j);
        } else {
          rev_prob = rev_trial.valid ? rev_survival : 0.0;
        }
      }
    }

    tr.reverse_probability = rev_prob;
    if (!(rev_prob > 0.0) || !std::isfinite(rev_prob)) {
      return tr;
    }

    tr.log_acceptance = std::min(
        0.0,
        (tr.root.energy() - tr.proposal.energy()) +
            std::log(tr.reverse_probability) - std::log(tr.forward_probability));
    if (std::log(rng.uniform()) < tr.log_acceptance) {
      tr.accepted = true;
      tr.selected = tr.proposal;
    }
    return tr;
  }

  Vec full_gibbs_probabilities(const GistPhasePoint& state,
                               double tau,
                               std::vector<GistTrialRecord>& trials,
                               std::size_t& calls) const {
    const std::size_t n_levels = options_.max_level + 1;
    trials.clear();
    trials.reserve(n_levels);
    Vec log_scores(n_levels, -std::numeric_limits<double>::infinity());
    double max_score = -std::numeric_limits<double>::infinity();
    std::size_t n_valid = 0;

    for (std::size_t k = 0; k < n_levels; ++k) {
      auto trial = integrator_.integrate(state, k, tau);
      calls += trial.gradient_evaluations;
      if (trial.valid) {
        const double s = -std::min(
            700.0,
            trial.energy_span / options_.energy_scale +
                options_.work_penalty * static_cast<double>(k));
        log_scores[k] = s;
        max_score = std::max(max_score, s);
        ++n_valid;
      }
      trials.push_back(std::move(trial));
    }

    Vec probs(n_levels, 0.0);
    if (n_valid == 0) return probs;
    double sum_exp = 0.0;
    for (double s : log_scores) {
      if (std::isfinite(s)) sum_exp += std::exp(s - max_score);
    }
    for (std::size_t k = 0; k < n_levels; ++k) {
      if (std::isfinite(log_scores[k])) {
        probs[k] = (1.0 - options_.uniform_mixture) * std::exp(log_scores[k] - max_score) / sum_exp +
                   options_.uniform_mixture / static_cast<double>(n_valid);
      }
    }
    return probs;
  }

  GistTransition step_full_gibbs(const GistPhasePoint& root,
                                 double tau,
                                 RNG& rng,
                                 std::size_t init_calls) const {
    GistTransition tr;
    tr.root = root;
    tr.selected = root;
    tr.tau = tau;
    tr.gradient_evaluations = init_calls;

    std::vector<GistTrialRecord> fwd_trials;
    const Vec fwd_probs =
        full_gibbs_probabilities(root, tau, fwd_trials, tr.gradient_evaluations);
    double total_p = 0.0;
    for (double p : fwd_probs) total_p += p;
    if (!(total_p > 0.0)) return tr;

    const double u_sel = rng.uniform();
    double cum = 0.0;
    std::size_t chosen_k = 0;
    for (std::size_t k = 0; k < fwd_probs.size(); ++k) {
      if (fwd_probs[k] <= 0.0) continue;
      chosen_k = k;
      cum += fwd_probs[k];
      if (u_sel < cum) break;
    }

    tr.selected_level = chosen_k;
    tr.forward_probability = fwd_probs[chosen_k];
    tr.valid_proposal = true;
    tr.proposal = fwd_trials[chosen_k].endpoint;
    for (double& pj : tr.proposal.p) pj = -pj;
    tr.energy_error = tr.proposal.energy() - tr.root.energy();

    std::vector<GistTrialRecord> rev_trials;
    const Vec rev_probs =
        full_gibbs_probabilities(tr.proposal, tau, rev_trials, tr.gradient_evaluations);
    tr.reverse_probability = rev_probs[chosen_k];
    if (!(tr.reverse_probability > 0.0)) return tr;

    tr.log_acceptance = std::min(
        0.0,
        (tr.root.energy() - tr.proposal.energy()) +
            std::log(tr.reverse_probability) - std::log(tr.forward_probability));
    if (std::log(rng.uniform()) < tr.log_acceptance) {
      tr.accepted = true;
      tr.selected = tr.proposal;
    }
    return tr;
  }

public:
  GistSplitKernel(const Target& target, GistOptions options = {})
      : integrator_(target), options_(options) {
    validate_options();
  }

  void validate_options() const {
    require(std::isfinite(options_.macro_interval) && options_.macro_interval > 1e-4 &&
                options_.macro_interval <= 1.55,
            "GIST macro_interval must lie in (1e-4, 1.55]");
    require(std::isfinite(options_.interval_jitter) && options_.interval_jitter >= 0.0 &&
                options_.interval_jitter <= 0.9,
            "GIST interval_jitter must lie in [0, 0.9]");
    require(options_.max_level <= 14, "GIST max_level must be <= 14");
    require(std::isfinite(options_.energy_scale) && options_.energy_scale > 0.0,
            "GIST energy_scale must be positive");
    require(std::isfinite(options_.stop_tolerance) && options_.stop_tolerance > 0.0,
            "GIST stop_tolerance must be positive");
    require(std::isfinite(options_.work_penalty) && options_.work_penalty >= 0.0,
            "GIST work_penalty must be nonnegative");
    require(std::isfinite(options_.uniform_mixture) && options_.uniform_mixture > 0.0 &&
                options_.uniform_mixture < 1.0,
            "GIST uniform_mixture must lie in (0, 1)");
    require(options_.sweeps_per_draw >= 1 && options_.sweeps_per_draw <= 32,
            "GIST sweeps_per_draw must lie in [1, 32]");
    require(std::isfinite(options_.momentum_refresh) && options_.momentum_refresh > 0.0 &&
                options_.momentum_refresh <= 1.0,
            "GIST momentum_refresh must lie in (0, 1]");
  }

  const GistSplitIntegrator& integrator() const { return integrator_; }
  const GistOptions& options() const { return options_; }
  void set_macro_interval(double tau) {
    options_.macro_interval = std::clamp(tau, 0.05, 1.50);
  }

  // Draw a state-independent macro phase tau in (0, pi / 2).
  double sample_tau(RNG& rng) const {
    if (options_.interval_jitter <= 0.0) return options_.macro_interval;
    const double lo = std::max(0.02, options_.macro_interval * (1.0 - options_.interval_jitter));
    const double hi = std::min(1.54, options_.macro_interval * (1.0 + options_.interval_jitter));
    if (hi <= lo) return lo;
    return lo + (hi - lo) * rng.uniform();
  }

  GistTransition transition(GistPhasePoint current, RNG& rng, std::size_t init_calls = 0) const {
    const double tau = sample_tau(rng);
    if (options_.selector == GistSelectorMode::gibbs_full) {
      return step_full_gibbs(current, tau, rng, init_calls);
    }
    return step_sequential(current, tau, rng, init_calls);
  }
};

} // namespace weftmc
