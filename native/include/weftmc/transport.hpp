#pragma once
#include "variational_pilot.hpp"
#include <numeric>

namespace weftmc {

constexpr double kLogScaleBound = 12.0;
constexpr double kReducedLogScaleBound = 3.5;
constexpr double kShearCap = 25.0;

namespace transport_detail {

inline void bounded_reduced_scale(double raw, double& ell, double& deriv) {
  const double t = std::tanh(raw / kReducedLogScaleBound);
  ell = kReducedLogScaleBound * t;
  deriv = 1.0 - t * t;
}

inline void bounded_quad(double a, double& val, double& deriv) {
  const double u = (a * a - 1.0) / kShearCap;
  const double t = std::tanh(u);
  val = kShearCap * t;
  deriv = 2.0 * a * (1.0 - t * t);
}

inline double normal_upper_quantile(double u) {
  // Exact inverse standard normal CDF for u in (0.5, 1.0) via A&S 26.2.23 + 2 erfc Newton steps.
  const double q = std::clamp(1.0 - u, 1e-12, 0.5 - 1e-15);
  const double t = std::sqrt(-2.0 * std::log(q));
  double x = t - (2.515517 + 0.802853 * t + 0.010328 * t * t) /
                     (1.0 + 1.432788 * t + 0.189269 * t * t + 0.001308 * t * t * t);
  constexpr double kInvSqrt2 = 0.70710678118654752440;
  constexpr double kInvSqrt2Pi = 0.39894228040143267794;
  for (int it = 0; it < 2; ++it) {
    const double err = 0.5 * std::erfc(x * kInvSqrt2) - q;
    x += err / (kInvSqrt2Pi * std::exp(-0.5 * x * x));
  }
  return x;
}

inline void bounded_log_scale(double raw, double& ell, double& deriv) {
  const double t = std::tanh(raw / kLogScaleBound);
  ell = kLogScaleBound * t;
  deriv = 1.0 - t * t;
}

inline std::size_t lower_size(std::size_t rank) { return rank * (rank - 1) / 2; }

inline std::size_t lower_index(std::size_t i, std::size_t j) {
  require(j < i, "transport lower-triangle index must satisfy j < i");
  return i * (i - 1) / 2 + j;
}

inline double sum(const Vec& values) {
  long double out = 0;
  for (double value : values) out += value;
  return static_cast<double>(out);
}

inline Vec project(const std::vector<Vec>& directions, const Vec& value) {
  Vec out(directions.size());
  for (std::size_t k = 0; k < directions.size(); ++k) out[k] = dot(directions[k], value);
  return out;
}

inline void add_projection(Vec& value, const std::vector<Vec>& directions, const Vec& coefficients) {
  require(directions.size() == coefficients.size(), "transport projection dimension mismatch");
  for (std::size_t k = 0; k < directions.size(); ++k)
    for (std::size_t j = 0; j < value.size(); ++j)
      value[j] += directions[k][j] * coefficients[k];
}

} // namespace transport_detail

// Polymorphic frozen coordinate bijection q = T(z) with O(d*r) operations.
class TransportMap {
public:
  virtual ~TransportMap() = default;
  virtual std::size_t dimension() const = 0;
  virtual std::size_t rank() const = 0;
  virtual const char* kind() const = 0;
  virtual const Vec& mean() const = 0;
  virtual const LowRankBasis& basis() const = 0;
  virtual double affine_log_abs_det_jacobian() const = 0;
  virtual Vec affine_coordinates(const Vec& z) const = 0;
  virtual Vec forward(const Vec& z) const = 0;
  virtual Vec inverse(const Vec& q) const = 0;
  virtual double log_abs_det_jacobian(const Vec& z) const = 0;
  virtual Vec pullback(const Vec& z, const Vec& physical_gradient) const = 0;
  virtual Vec log_abs_det_gradient(const Vec& z) const = 0;
};

struct TransportParameters {
  Vec shift, log_scale, shear, conditional_log_scale;
};

namespace transport_detail {

inline std::size_t parameter_count(std::size_t rank) {
  return 2 * rank + 2 * lower_size(rank);
}

inline TransportParameters unpack(const Vec& values, std::size_t rank) {
  require(values.size() == parameter_count(rank), "transport parameter dimension mismatch");
  const auto lower = lower_size(rank);
  TransportParameters out;
  out.shift.assign(values.begin(), values.begin() + rank);
  out.log_scale.assign(values.begin() + rank, values.begin() + 2 * rank);
  out.shear.assign(values.begin() + 2 * rank, values.begin() + 2 * rank + lower);
  out.conditional_log_scale.assign(values.begin() + 2 * rank + lower, values.end());
  return out;
}

inline Vec pack(const TransportParameters& parameters) {
  const auto rank = parameters.shift.size(), lower = lower_size(rank);
  require(parameters.log_scale.size() == rank && parameters.shear.size() == lower &&
          parameters.conditional_log_scale.size() == lower, "invalid transport parameter shape");
  Vec out;
  out.reserve(parameter_count(rank));
  out.insert(out.end(), parameters.shift.begin(), parameters.shift.end());
  out.insert(out.end(), parameters.log_scale.begin(), parameters.log_scale.end());
  out.insert(out.end(), parameters.shear.begin(), parameters.shear.end());
  out.insert(out.end(), parameters.conditional_log_scale.begin(), parameters.conditional_log_scale.end());
  finite(out, "transport parameters");
  return out;
}

inline TransportParameters identity_parameters(std::size_t rank) {
  return {Vec(rank, 0), Vec(rank, 0), Vec(lower_size(rank), 0), Vec(lower_size(rank), 0)};
}

inline void reduced_forward(const Vec& a, const TransportParameters& parameters,
                            Vec& image, Vec& log_diagonal, Vec& scale_deriv) {
  const auto rank = a.size();
  require(parameters.shift.size() == rank, "transport reduced dimension mismatch");
  image.resize(rank);
  log_diagonal.resize(rank);
  scale_deriv.resize(rank);
  for (std::size_t i = 0; i < rank; ++i) {
    double raw = parameters.log_scale[i], translation = parameters.shift[i];
    for (std::size_t j = 0; j < i; ++j) {
      const auto index = lower_index(i, j);
      double qv = 0, qd = 0;
      bounded_quad(a[j], qv, qd);
      raw += parameters.conditional_log_scale[index] * a[j];
      translation += parameters.shear[index] * qv;
    }
    bounded_reduced_scale(raw, log_diagonal[i], scale_deriv[i]);
    const double scale = std::exp(log_diagonal[i]);
    finite(scale, "transport conditional scale");
    image[i] = translation + scale * a[i];
  }
  finite(image, "transport reduced image");
  finite(log_diagonal, "transport log Jacobian");
}

} // namespace transport_detail

// Subspace triangular transport T(z) = mean + B0 [z + Q {f(Q^T z) - Q^T z}].
class LowRankTransport final : public TransportMap {
  Vec mean_;
  std::shared_ptr<const LowRankBasis> basis_;
  std::vector<Vec> directions_;
  TransportParameters parameters_;
  double basis_log_determinant_ = 0;

  void validate() {
    require(bool(basis_) && !mean_.empty() && basis_->diagonal.size() == mean_.size(),
            "invalid transport affine reference");
    const auto r = directions_.size();
    require(r <= 64 && parameters_.shift.size() == r && parameters_.log_scale.size() == r &&
            parameters_.shear.size() == transport_detail::lower_size(r) &&
            parameters_.conditional_log_scale.size() == transport_detail::lower_size(r),
            "invalid transport shape");
    finite(mean_, "transport mean");
    finite(transport_detail::pack(parameters_), "transport parameters");
    for (std::size_t i = 0; i < r; ++i) {
      require(directions_[i].size() == mean_.size(), "transport direction dimension mismatch");
      finite(directions_[i], "transport direction");
      for (std::size_t j = 0; j <= i; ++j)
        require(std::abs(dot(directions_[i], directions_[j]) - (i == j ? 1. : 0.)) < 1e-8,
                "transport directions are not orthonormal");
    }
    for (double value : basis_->diagonal) basis_log_determinant_ += std::log(value);
    for (double value : basis_->multipliers) basis_log_determinant_ += std::log(value);
    finite(basis_log_determinant_, "transport affine log determinant");
  }

public:
  LowRankTransport(Vec mean, std::shared_ptr<const LowRankBasis> basis,
                   std::vector<Vec> directions, TransportParameters parameters)
      : mean_(std::move(mean)), basis_(std::move(basis)), directions_(std::move(directions)),
        parameters_(std::move(parameters)) { validate(); }

  LowRankTransport(Vec mean, std::shared_ptr<const LowRankBasis> basis,
                   std::vector<Vec> directions, const Vec& parameters)
      : mean_(std::move(mean)), basis_(std::move(basis)), directions_(std::move(directions)),
        parameters_(transport_detail::unpack(parameters, directions_.size())) { validate(); }

  std::size_t dimension() const override { return mean_.size(); }
  std::size_t rank() const override { return directions_.size(); }
  const char* kind() const override { return directions_.empty() ? "affine" : "low_rank"; }
  const Vec& mean() const override { return mean_; }
  const LowRankBasis& basis() const override { return *basis_; }
  const std::shared_ptr<const LowRankBasis>& basis_pointer() const { return basis_; }
  const std::vector<Vec>& directions() const { return directions_; }
  const TransportParameters& parameters() const { return parameters_; }
  double affine_log_abs_det_jacobian() const override { return basis_log_determinant_; }

  Vec affine_coordinates(const Vec& z) const override {
    require(z.size() == dimension(), "transport affine-coordinate dimension mismatch");
    finite(z, "transport input");
    if (directions_.empty()) return z;
    const Vec a = transport_detail::project(directions_, z);
    Vec image, log_diagonal, scale_deriv;
    transport_detail::reduced_forward(a, parameters_, image, log_diagonal, scale_deriv);
    Vec inner = z, correction = image;
    for (std::size_t i = 0; i < rank(); ++i) correction[i] -= a[i];
    transport_detail::add_projection(inner, directions_, correction);
    finite(inner, "transport affine coordinates");
    return inner;
  }

  Vec forward(const Vec& z) const override {
    Vec inner = affine_coordinates(z);
    Vec q = basis_->apply(std::move(inner));
    for (std::size_t j = 0; j < q.size(); ++j) q[j] += mean_[j];
    finite(q, "transport output");
    return q;
  }

  Vec inverse(const Vec& q) const override {
    require(q.size() == dimension(), "transport inverse dimension mismatch");
    finite(q, "transport inverse input");
    Vec inner = q;
    for (std::size_t j = 0; j < inner.size(); ++j) inner[j] -= mean_[j];
    inner = basis_->apply(std::move(inner), false, true);
    if (directions_.empty()) {
      finite(inner, "transport inverse");
      return inner;
    }
    const Vec image = transport_detail::project(directions_, inner);
    Vec a(rank());
    for (std::size_t i = 0; i < rank(); ++i) {
      double raw = parameters_.log_scale[i], translation = parameters_.shift[i];
      for (std::size_t j = 0; j < i; ++j) {
        const auto index = transport_detail::lower_index(i, j);
        double qv = 0, qd = 0;
        transport_detail::bounded_quad(a[j], qv, qd);
        raw += parameters_.conditional_log_scale[index] * a[j];
        translation += parameters_.shear[index] * qv;
      }
      double ell = 0, deriv = 0;
      transport_detail::bounded_reduced_scale(raw, ell, deriv);
      const double scale = std::exp(ell);
      finite(scale, "transport inverse conditional scale");
      a[i] = (image[i] - translation) / scale;
      finite(a[i], "transport inverse coordinate");
    }
    Vec correction = a;
    for (std::size_t i = 0; i < rank(); ++i) correction[i] -= image[i];
    transport_detail::add_projection(inner, directions_, correction);
    finite(inner, "transport inverse");
    return inner;
  }

  double log_abs_det_jacobian(const Vec& z) const override {
    require(z.size() == dimension(), "transport log determinant dimension mismatch");
    if (directions_.empty()) return basis_log_determinant_;
    const Vec a = transport_detail::project(directions_, z);
    Vec image, log_diagonal, scale_deriv;
    transport_detail::reduced_forward(a, parameters_, image, log_diagonal, scale_deriv);
    const double out = basis_log_determinant_ + transport_detail::sum(log_diagonal);
    finite(out, "transport log determinant");
    return out;
  }

  Vec pullback(const Vec& z, const Vec& physical_gradient) const override {
    require(z.size() == dimension() && physical_gradient.size() == dimension(),
            "transport pullback dimension mismatch");
    Vec gradient = basis_->apply(physical_gradient, true);
    if (directions_.empty()) {
      finite(gradient, "transport pullback");
      return gradient;
    }
    const Vec a = transport_detail::project(directions_, z);
    Vec image, log_diagonal, scale_deriv;
    transport_detail::reduced_forward(a, parameters_, image, log_diagonal, scale_deriv);
    const Vec reduced = transport_detail::project(directions_, gradient);
    Vec pulled(rank(), 0);
    for (std::size_t j = 0; j < rank(); ++j) {
      pulled[j] = std::exp(log_diagonal[j]) * reduced[j];
      double qv = 0, qd = 0;
      transport_detail::bounded_quad(a[j], qv, qd);
      for (std::size_t i = j + 1; i < rank(); ++i) {
        const auto index = transport_detail::lower_index(i, j);
        const double derivative = std::exp(log_diagonal[i]) * a[i] * scale_deriv[i] *
            parameters_.conditional_log_scale[index] + parameters_.shear[index] * qd;
        pulled[j] += derivative * reduced[i];
      }
    }
    for (std::size_t j = 0; j < rank(); ++j) pulled[j] -= reduced[j];
    transport_detail::add_projection(gradient, directions_, pulled);
    finite(gradient, "transport pullback");
    return gradient;
  }

  Vec log_abs_det_gradient(const Vec& z) const override {
    require(z.size() == dimension(), "transport log determinant gradient dimension mismatch");
    Vec out(dimension(), 0);
    if (directions_.empty()) return out;
    const Vec a = transport_detail::project(directions_, z);
    Vec image, log_diagonal, scale_deriv;
    transport_detail::reduced_forward(a, parameters_, image, log_diagonal, scale_deriv);
    Vec reduced(rank(), 0);
    for (std::size_t j = 0; j < rank(); ++j) {
      for (std::size_t i = j + 1; i < rank(); ++i) {
        const auto index = transport_detail::lower_index(i, j);
        reduced[j] += scale_deriv[i] * parameters_.conditional_log_scale[index];
      }
    }
    transport_detail::add_projection(out, directions_, reduced);
    finite(out, "transport log determinant gradient");
    return out;
  }
};

// O(d*r) hierarchical transport: r parent coordinates form a lower-triangular
// shear/scale base and modulate location and bounded log-scales across all
// remaining d - r fiber coordinates.
struct HierarchicalParameters {
  Vec parent_shift;       // [r]
  Vec parent_log_scale;   // [r]
  Vec parent_linear;      // [r*(r-1)/2]
  Vec parent_shear;       // [r*(r-1)/2]
  Vec parent_cond_scale;  // [r*(r-1)/2]
  Vec fiber_shift;        // [m]
  Vec fiber_log_scale;    // [m]
  Vec fiber_linear;       // [m * r], row-major (i * r + k)
  Vec fiber_cond_scale;   // [m * r], row-major (i * r + k)
};

namespace transport_detail {

inline std::size_t hierarchical_parameter_count_mr(std::size_t m, std::size_t r) {
  require(r > 0 && m > 0, "hierarchical transport requires r > 0 and m > 0");
  const std::size_t low = lower_size(r);
  return 2 * r + 3 * low + 2 * m + 2 * m * r;
}

inline std::size_t hierarchical_parameter_count(std::size_t d, std::size_t r) {
  require(r > 0 && r < d, "hierarchical transport requires 0 < r < d");
  return hierarchical_parameter_count_mr(d - r, r);
}

inline HierarchicalParameters unpack_hierarchical_mr(const Vec& values, std::size_t m, std::size_t r) {
  require(values.size() == hierarchical_parameter_count_mr(m, r),
          "hierarchical parameter dimension mismatch");
  const std::size_t low = lower_size(r);
  HierarchicalParameters out;
  std::size_t pos = 0;
  auto slice = [&](std::size_t len) {
    Vec v(values.begin() + pos, values.begin() + pos + len);
    pos += len;
    return v;
  };
  out.parent_shift = slice(r);
  out.parent_log_scale = slice(r);
  out.parent_linear = slice(low);
  out.parent_shear = slice(low);
  out.parent_cond_scale = slice(low);
  out.fiber_shift = slice(m);
  out.fiber_log_scale = slice(m);
  out.fiber_linear = slice(m * r);
  out.fiber_cond_scale = slice(m * r);
  return out;
}

inline Vec pack_hierarchical(const HierarchicalParameters& p) {
  Vec out;
  for (const Vec* part : {&p.parent_shift, &p.parent_log_scale, &p.parent_linear, &p.parent_shear,
                          &p.parent_cond_scale, &p.fiber_shift, &p.fiber_log_scale,
                          &p.fiber_linear, &p.fiber_cond_scale}) {
    out.insert(out.end(), part->begin(), part->end());
  }
  finite(out, "hierarchical transport parameters");
  return out;
}

inline void hierarchical_inner(const Vec& z, const std::vector<std::size_t>& parents,
                               const std::vector<std::size_t>& fibers,
                               const HierarchicalParameters& p,
                               Vec& u, Vec& par_ell, Vec& par_deriv,
                               Vec& fib_ell, Vec& fib_deriv) {
  const std::size_t r = parents.size(), m = fibers.size();
  u = z;
  par_ell.resize(r);
  par_deriv.resize(r);
  fib_ell.resize(m);
  fib_deriv.resize(m);
  for (std::size_t k = 0; k < r; ++k) {
    const double ak = z[parents[k]];
    double raw = p.parent_log_scale[k], loc = p.parent_shift[k];
    for (std::size_t j = 0; j < k; ++j) {
      const double aj = z[parents[j]];
      const auto idx = lower_index(k, j);
      raw += p.parent_cond_scale[idx] * aj;
      loc += p.parent_linear[idx] * aj + p.parent_shear[idx] * (aj * aj - 1.0);
    }
    bounded_log_scale(raw, par_ell[k], par_deriv[k]);
    u[parents[k]] = loc + std::exp(par_ell[k]) * ak;
  }
  for (std::size_t i = 0; i < m; ++i) {
    double raw = p.fiber_log_scale[i], loc = p.fiber_shift[i];
    const std::size_t row = i * r;
    for (std::size_t k = 0; k < r; ++k) {
      const double ak = z[parents[k]];
      raw += p.fiber_cond_scale[row + k] * ak;
      loc += p.fiber_linear[row + k] * (2.0 * std::tanh(0.5 * ak));
    }
    bounded_log_scale(raw, fib_ell[i], fib_deriv[i]);
    u[fibers[i]] = loc + std::exp(fib_ell[i]) * z[fibers[i]];
  }
  finite(u, "hierarchical affine coordinates");
}

} // namespace transport_detail

class HierarchicalTransport final : public TransportMap {
  Vec mean_;
  std::shared_ptr<const LowRankBasis> basis_;
  std::vector<std::size_t> parents_, fibers_;
  HierarchicalParameters parameters_;
  double basis_log_determinant_ = 0;

  void validate() {
    const std::size_t d = mean_.size(), r = parents_.size(), m = fibers_.size();
    require(bool(basis_) && d > 1 && basis_->diagonal.size() == d, "invalid hierarchical affine base");
    require(r > 0 && r <= 16 && m > 0 && r + m <= d,
            "invalid hierarchical index partition");
    std::vector<bool> seen(d, false);
    for (auto idx : parents_) { require(idx < d && !seen[idx], "duplicate/out-of-range parent"); seen[idx] = true; }
    for (auto idx : fibers_) { require(idx < d && !seen[idx], "duplicate/out-of-range fiber"); seen[idx] = true; }
    const std::size_t low = transport_detail::lower_size(r);
    require(parameters_.parent_shift.size() == r && parameters_.parent_log_scale.size() == r &&
            parameters_.parent_linear.size() == low && parameters_.parent_shear.size() == low &&
            parameters_.parent_cond_scale.size() == low && parameters_.fiber_shift.size() == m &&
            parameters_.fiber_log_scale.size() == m && parameters_.fiber_linear.size() == m * r &&
            parameters_.fiber_cond_scale.size() == m * r, "invalid hierarchical parameter sizes");
    finite(mean_, "hierarchical mean");
    finite(transport_detail::pack_hierarchical(parameters_), "hierarchical parameters");
    for (double value : basis_->diagonal) basis_log_determinant_ += std::log(value);
    for (double value : basis_->multipliers) basis_log_determinant_ += std::log(value);
    finite(basis_log_determinant_, "hierarchical affine log determinant");
  }

public:
  HierarchicalTransport(Vec mean, std::shared_ptr<const LowRankBasis> basis,
                        std::vector<std::size_t> parents, std::vector<std::size_t> fibers,
                        HierarchicalParameters parameters)
      : mean_(std::move(mean)), basis_(std::move(basis)), parents_(std::move(parents)),
        fibers_(std::move(fibers)), parameters_(std::move(parameters)) { validate(); }

  HierarchicalTransport(Vec mean, std::shared_ptr<const LowRankBasis> basis,
                        std::vector<std::size_t> parents, std::vector<std::size_t> fibers,
                        const Vec& packed)
      : mean_(std::move(mean)), basis_(std::move(basis)), parents_(std::move(parents)),
        fibers_(std::move(fibers)),
        parameters_(transport_detail::unpack_hierarchical_mr(packed, fibers_.size(), parents_.size())) {
    validate();
  }

  std::size_t dimension() const override { return mean_.size(); }
  std::size_t rank() const override { return parents_.size(); }
  const char* kind() const override { return "hierarchical"; }
  const Vec& mean() const override { return mean_; }
  const LowRankBasis& basis() const override { return *basis_; }
  const std::shared_ptr<const LowRankBasis>& basis_pointer() const { return basis_; }
  const std::vector<std::size_t>& parents() const { return parents_; }
  const std::vector<std::size_t>& fibers() const { return fibers_; }
  const HierarchicalParameters& parameters() const { return parameters_; }
  double affine_log_abs_det_jacobian() const override { return basis_log_determinant_; }

  Vec affine_coordinates(const Vec& z) const override {
    require(z.size() == dimension(), "hierarchical input dimension mismatch");
    finite(z, "hierarchical input");
    Vec u, par_ell, par_deriv, fib_ell, fib_deriv;
    transport_detail::hierarchical_inner(z, parents_, fibers_, parameters_,
                                         u, par_ell, par_deriv, fib_ell, fib_deriv);
    return u;
  }

  Vec forward(const Vec& z) const override {
    Vec u = affine_coordinates(z);
    Vec q = basis_->apply(std::move(u));
    for (std::size_t j = 0; j < q.size(); ++j) q[j] += mean_[j];
    finite(q, "hierarchical output");
    return q;
  }

  Vec inverse(const Vec& q) const override {
    require(q.size() == dimension(), "hierarchical inverse dimension mismatch");
    finite(q, "hierarchical inverse input");
    Vec u = q;
    for (std::size_t j = 0; j < u.size(); ++j) u[j] -= mean_[j];
    u = basis_->apply(std::move(u), false, true);
    const std::size_t r = parents_.size(), m = fibers_.size();
    Vec z = u;
    for (std::size_t k = 0; k < r; ++k) {
      double raw = parameters_.parent_log_scale[k], loc = parameters_.parent_shift[k];
      for (std::size_t j = 0; j < k; ++j) {
        const double aj = z[parents_[j]];
        const auto idx = transport_detail::lower_index(k, j);
        raw += parameters_.parent_cond_scale[idx] * aj;
        loc += parameters_.parent_linear[idx] * aj + parameters_.parent_shear[idx] * (aj * aj - 1.0);
      }
      double ell = 0, deriv = 0;
      transport_detail::bounded_log_scale(raw, ell, deriv);
      z[parents_[k]] = (u[parents_[k]] - loc) / std::exp(ell);
      finite(z[parents_[k]], "hierarchical inverse parent");
    }
    for (std::size_t i = 0; i < m; ++i) {
      double raw = parameters_.fiber_log_scale[i], loc = parameters_.fiber_shift[i];
      const std::size_t row = i * r;
      for (std::size_t k = 0; k < r; ++k) {
        const double ak = z[parents_[k]];
        raw += parameters_.fiber_cond_scale[row + k] * ak;
        loc += parameters_.fiber_linear[row + k] * (2.0 * std::tanh(0.5 * ak));
      }
      double ell = 0, deriv = 0;
      transport_detail::bounded_log_scale(raw, ell, deriv);
      z[fibers_[i]] = (u[fibers_[i]] - loc) / std::exp(ell);
      finite(z[fibers_[i]], "hierarchical inverse fiber");
    }
    finite(z, "hierarchical inverse");
    return z;
  }

  double log_abs_det_jacobian(const Vec& z) const override {
    require(z.size() == dimension(), "hierarchical logdet dimension mismatch");
    Vec u, par_ell, par_deriv, fib_ell, fib_deriv;
    transport_detail::hierarchical_inner(z, parents_, fibers_, parameters_,
                                         u, par_ell, par_deriv, fib_ell, fib_deriv);
    const double out = basis_log_determinant_ + transport_detail::sum(par_ell) +
                       transport_detail::sum(fib_ell);
    finite(out, "hierarchical log determinant");
    return out;
  }

  Vec pullback(const Vec& z, const Vec& physical_gradient) const override {
    require(z.size() == dimension() && physical_gradient.size() == dimension(),
            "hierarchical pullback dimension mismatch");
    Vec u, par_ell, par_deriv, fib_ell, fib_deriv;
    transport_detail::hierarchical_inner(z, parents_, fibers_, parameters_,
                                         u, par_ell, par_deriv, fib_ell, fib_deriv);
    const Vec gamma = basis_->apply(physical_gradient, true);
    const std::size_t r = parents_.size(), m = fibers_.size();
    Vec out = gamma;
    for (std::size_t i = 0; i < m; ++i) {
      const std::size_t f = fibers_[i];
      out[f] = std::exp(fib_ell[i]) * gamma[f];
    }
    for (std::size_t j = 0; j < r; ++j) {
      const std::size_t pj = parents_[j];
      const double aj = z[pj];
      double sum_val = std::exp(par_ell[j]) * gamma[pj];
      for (std::size_t k = j + 1; k < r; ++k) {
        const std::size_t pk = parents_[k];
        const auto idx = transport_detail::lower_index(k, j);
        const double d_uk_d_aj = parameters_.parent_linear[idx] +
                                 2.0 * parameters_.parent_shear[idx] * aj +
                                 std::exp(par_ell[k]) * z[pk] * par_deriv[k] *
                                     parameters_.parent_cond_scale[idx];
        sum_val += gamma[pk] * d_uk_d_aj;
      }
      const double t_aj = std::tanh(0.5 * aj);
      const double dt_aj = 1.0 - t_aj * t_aj;
      for (std::size_t i = 0; i < m; ++i) {
        const std::size_t fi = fibers_[i];
        const std::size_t col = i * r + j;
        const double d_ufi_d_aj = parameters_.fiber_linear[col] * dt_aj +
                                  std::exp(fib_ell[i]) * z[fi] * fib_deriv[i] *
                                      parameters_.fiber_cond_scale[col];
        sum_val += gamma[fi] * d_ufi_d_aj;
      }
      out[pj] = sum_val;
    }
    finite(out, "hierarchical pullback");
    return out;
  }

  Vec log_abs_det_gradient(const Vec& z) const override {
    require(z.size() == dimension(), "hierarchical logdet gradient dimension mismatch");
    Vec u, par_ell, par_deriv, fib_ell, fib_deriv;
    transport_detail::hierarchical_inner(z, parents_, fibers_, parameters_,
                                         u, par_ell, par_deriv, fib_ell, fib_deriv);
    const std::size_t r = parents_.size(), m = fibers_.size();
    Vec out(dimension(), 0);
    for (std::size_t j = 0; j < r; ++j) {
      double g = 0;
      for (std::size_t k = j + 1; k < r; ++k) {
        g += par_deriv[k] * parameters_.parent_cond_scale[transport_detail::lower_index(k, j)];
      }
      for (std::size_t i = 0; i < m; ++i) {
        g += fib_deriv[i] * parameters_.fiber_cond_scale[i * r + j];
      }
      out[parents_[j]] = g;
    }
    finite(out, "hierarchical log determinant gradient");
    return out;
  }
};

constexpr double kSasSkewBound = 0.75;
constexpr double kSasTailBound = 0.45;
constexpr double kLikScaleBound = 8.0;

struct NormalCrossingParameters {
  Vec shift;      // [d]
  Vec log_scale;  // [d]
  Vec sas_skew;   // [d]
  Vec sas_tail;   // [d]
};

struct ProjectiveBlowupParameters {
  Vec parent_shift;       // [r]
  Vec parent_log_scale;   // [r]
  Vec parent_linear;      // [r*(r-1)/2]
  Vec parent_shear;       // [r*(r-1)/2]
  Vec parent_cond_scale;  // [r*(r-1)/2]
  Vec parent_sas_skew;    // [r]
  Vec parent_sas_tail;    // [r]
  Vec fiber_shift;        // [m]
  Vec fiber_log_scale;    // [m]
  Vec fiber_linear;       // [m * r], row-major (i * r + k)
  Vec fiber_cond_scale;   // [m * r], row-major (i * r + k)
  Vec fiber_lik_log_scale;// [m]
  Vec fiber_lik_anchor;   // [m]
};

namespace transport_detail {

inline void bounded_sas_skew(double raw, double& g, double& deriv) {
  const double t = std::tanh(raw / kSasSkewBound);
  g = kSasSkewBound * t;
  deriv = 1.0 - t * t;
}

inline void bounded_sas_tail(double raw, double& tau, double& deriv) {
  const double t = std::tanh(raw / kSasTailBound);
  tau = kSasTailBound * t;
  deriv = 1.0 - t * t;
}

inline void bounded_lik_scale(double raw, double& ell_lik, double& deriv) {
  const double t = std::tanh(raw / kLikScaleBound);
  ell_lik = kLikScaleBound * t;
  deriv = 1.0 - t * t;
}

inline double log_cosh_safe(double x) {
  const double ax = std::abs(x);
  if (ax < 20.0) return std::log(std::cosh(ax));
  return ax + std::log1p(std::exp(-2.0 * ax)) - std::log(2.0);
}

struct Sas1D {
  double psi = 0.0;
  double dpsi_dz = 1.0;
  double log_dpsi_dz = 0.0;
  double d_log_dpsi_dz = 0.0;
  double dpsi_dg = 0.0;
  double dpsi_dtau = 0.0;
  double d_log_dpsi_dg = 0.0;
  double d_log_dpsi_dtau = 0.0;
};

inline Sas1D sas_eval_1d(double z, double g_tilde, double tau_tilde) {
  // Split-tail asymmetric-exponent Sinh-Arcsinh diffeomorphism:
  //   delta_+ = exp(tau + g), delta_- = exp(tau - g),
  //   c0 = exp(tau) * cosh(g), c1 = exp(tau) * sinh(g),
  //   theta(alpha) = c0 * alpha + c1 * (sqrt(1 + alpha^2) - 1),
  //   psi(z) = sinh(theta(asinh(z))) / c0.
  // Satisfies psi(0) = 0, psi'(0) = 1, psi(z) ~ +z^{delta_+} as z -> +inf,
  // and psi(z) ~ -|z|^{delta_-} as z -> -inf, with closed-form quadratic inverse.
  Sas1D out;
  const double exp_tau = std::exp(tau_tilde);
  const double cosh_g = std::cosh(g_tilde);
  const double sinh_g = std::sinh(g_tilde);
  const double tanh_g = std::tanh(g_tilde);
  const double c0 = exp_tau * cosh_g;
  const double c1 = exp_tau * sinh_g;

  const double alpha = std::asinh(z);
  const double r_z = std::hypot(1.0, z);
  const double s_alpha = std::hypot(1.0, alpha);
  const double s_alpha_m1 = (alpha * alpha) / (1.0 + s_alpha);
  const double u_alpha = std::asinh(alpha);

  const double theta = c0 * alpha + c1 * s_alpha_m1;
  // c0 + c1 * (alpha / s_alpha) == exp(tau) * cosh(asinh(alpha) + g) / s_alpha > 0 (cancellation-free).
  const double cosh_ug = std::cosh(u_alpha + g_tilde);
  const double tanh_ug = std::tanh(u_alpha + g_tilde);
  const double theta_alpha = exp_tau * cosh_ug / s_alpha;
  const double theta_aa = c1 / (s_alpha * s_alpha * s_alpha);
  const double theta_g = c1 * alpha + c0 * s_alpha_m1;

  out.psi = std::sinh(theta) / c0;
  out.log_dpsi_dz = log_cosh_safe(theta) + std::log(theta_alpha) - std::log(c0) - std::log(r_z);
  out.dpsi_dz = std::exp(out.log_dpsi_dz);

  const double tanh_th = std::tanh(theta);
  const double cosh_th = std::cosh(theta);
  out.d_log_dpsi_dz = (tanh_th * theta_alpha + theta_aa / theta_alpha) / r_z - z / (r_z * r_z);
  out.dpsi_dg = (cosh_th * theta_g) / c0 - out.psi * tanh_g;
  out.dpsi_dtau = (cosh_th * theta) / c0 - out.psi;
  out.d_log_dpsi_dg = tanh_th * theta_g + tanh_ug - tanh_g;
  out.d_log_dpsi_dtau = tanh_th * theta;
  return out;
}

inline double sas_inv_1d(double w, double g_tilde, double tau_tilde) {
  const double exp_tau = std::exp(tau_tilde);
  const double c0 = exp_tau * std::cosh(g_tilde);
  const double c1 = exp_tau * std::sinh(g_tilde);
  const double D = exp_tau * exp_tau;
  const double theta = std::asinh(c0 * w);
  const double y = theta + c1;
  const double disc_root = std::hypot(y, exp_tau);
  double alpha = 0.0;
  if (c1 * y > 0.0) {
    alpha = (theta * (theta + 2.0 * c1)) / (c0 * y + c1 * disc_root);
  } else {
    alpha = (c0 * y - c1 * disc_root) / D;
  }
  double z = std::sinh(alpha);
  const Sas1D s = sas_eval_1d(z, g_tilde, tau_tilde);
  if (s.dpsi_dz > 1e-30 && std::isfinite(s.psi)) {
    z -= (s.psi - w) / s.dpsi_dz;
  }
  return z;
}

inline std::size_t normal_crossing_parameter_count(std::size_t d) {
  require(d > 0, "normal-crossing warp requires d > 0");
  return 4 * d;
}

inline NormalCrossingParameters identity_normal_crossing_parameters(std::size_t d) {
  return {Vec(d, 0.0), Vec(d, 0.0), Vec(d, 0.0), Vec(d, 0.0)};
}

inline NormalCrossingParameters unpack_normal_crossing(const Vec& values, std::size_t d) {
  require(values.size() == normal_crossing_parameter_count(d),
          "normal-crossing parameter dimension mismatch");
  NormalCrossingParameters out;
  out.shift.assign(values.begin(), values.begin() + d);
  out.log_scale.assign(values.begin() + d, values.begin() + 2 * d);
  out.sas_skew.assign(values.begin() + 2 * d, values.begin() + 3 * d);
  out.sas_tail.assign(values.begin() + 3 * d, values.end());
  return out;
}

inline Vec pack_normal_crossing(const NormalCrossingParameters& p) {
  const std::size_t d = p.shift.size();
  require(p.log_scale.size() == d && p.sas_skew.size() == d && p.sas_tail.size() == d,
          "invalid normal-crossing parameter shapes");
  Vec out;
  out.reserve(4 * d);
  for (const Vec* part : {&p.shift, &p.log_scale, &p.sas_skew, &p.sas_tail}) {
    out.insert(out.end(), part->begin(), part->end());
  }
  finite(out, "normal-crossing parameters");
  return out;
}

inline std::size_t projective_blowup_parameter_count_mr(std::size_t m, std::size_t r) {
  require(r > 0 && m > 0, "projective blow-up transport requires r > 0 and m > 0");
  const std::size_t low = lower_size(r);
  return 4 * r + 3 * low + 4 * m + 2 * m * r;
}

inline ProjectiveBlowupParameters identity_projective_blowup_parameters_mr(std::size_t m, std::size_t r) {
  require(r > 0 && m > 0, "projective blow-up transport requires r > 0 and m > 0");
  const std::size_t low = lower_size(r);
  const double raw_lik0 = 6.0;
  double ell_lik0 = 0.0, dlik0 = 0.0;
  bounded_lik_scale(raw_lik0, ell_lik0, dlik0);
  const double ell0 = -0.5 * std::log1p(-std::exp(-2.0 * ell_lik0));
  return {
      Vec(r, 0.0), Vec(r, 0.0), Vec(low, 0.0), Vec(low, 0.0), Vec(low, 0.0),
      Vec(r, 0.0), Vec(r, 0.0),
      Vec(m, 0.0), Vec(m, ell0), Vec(m * r, 0.0), Vec(m * r, 0.0),
      Vec(m, raw_lik0), Vec(m, 0.0),
  };
}

inline ProjectiveBlowupParameters unpack_projective_blowup_mr(
    const Vec& values, std::size_t m, std::size_t r) {
  require(values.size() == projective_blowup_parameter_count_mr(m, r),
          "projective blow-up parameter dimension mismatch");
  const std::size_t low = lower_size(r);
  ProjectiveBlowupParameters out;
  std::size_t pos = 0;
  auto slice = [&](std::size_t len) {
    Vec v(values.begin() + pos, values.begin() + pos + len);
    pos += len;
    return v;
  };
  out.parent_shift = slice(r);
  out.parent_log_scale = slice(r);
  out.parent_linear = slice(low);
  out.parent_shear = slice(low);
  out.parent_cond_scale = slice(low);
  out.parent_sas_skew = slice(r);
  out.parent_sas_tail = slice(r);
  out.fiber_shift = slice(m);
  out.fiber_log_scale = slice(m);
  out.fiber_linear = slice(m * r);
  out.fiber_cond_scale = slice(m * r);
  out.fiber_lik_log_scale = slice(m);
  out.fiber_lik_anchor = slice(m);
  return out;
}

inline Vec pack_projective_blowup(const ProjectiveBlowupParameters& p) {
  Vec out;
  for (const Vec* part : {
           &p.parent_shift, &p.parent_log_scale, &p.parent_linear, &p.parent_shear,
           &p.parent_cond_scale, &p.parent_sas_skew, &p.parent_sas_tail,
           &p.fiber_shift, &p.fiber_log_scale, &p.fiber_linear, &p.fiber_cond_scale,
           &p.fiber_lik_log_scale, &p.fiber_lik_anchor}) {
    out.insert(out.end(), part->begin(), part->end());
  }
  finite(out, "projective blow-up parameters");
  return out;
}

struct ProjectiveBlowupFrame {
  Vec u;
  std::vector<Sas1D> par_sas;
  Vec par_g_deriv, par_t_deriv;
  Vec tilde_a;
  Vec par_ell, par_deriv;
  Vec mu_pool, ell_lik, lik_deriv, w_lik;
  Vec fib_ell, b_deriv;
};

inline ProjectiveBlowupFrame projective_blowup_inner(
    const Vec& z, const std::vector<std::size_t>& parents,
    const std::vector<std::size_t>& fibers,
    const ProjectiveBlowupParameters& p) {
  const std::size_t r = parents.size(), m = fibers.size();
  ProjectiveBlowupFrame f;
  f.u = z;
  f.par_sas.resize(r);
  f.par_g_deriv.resize(r);
  f.par_t_deriv.resize(r);
  f.tilde_a.resize(r);
  f.par_ell.resize(r);
  f.par_deriv.resize(r);
  f.mu_pool.resize(m);
  f.ell_lik.resize(m);
  f.lik_deriv.resize(m);
  f.w_lik.resize(m);
  f.fib_ell.resize(m);
  f.b_deriv.resize(m);

  for (std::size_t k = 0; k < r; ++k) {
    double gk = 0.0, tk = 0.0;
    bounded_sas_skew(p.parent_sas_skew[k], gk, f.par_g_deriv[k]);
    bounded_sas_tail(p.parent_sas_tail[k], tk, f.par_t_deriv[k]);
    f.par_sas[k] = sas_eval_1d(z[parents[k]], gk, tk);
    f.tilde_a[k] = f.par_sas[k].psi;
  }

  for (std::size_t k = 0; k < r; ++k) {
    const double ak = f.tilde_a[k];
    double raw = p.parent_log_scale[k], loc = p.parent_shift[k];
    for (std::size_t j = 0; j < k; ++j) {
      const double aj = f.tilde_a[j];
      const auto idx = lower_index(k, j);
      raw += p.parent_cond_scale[idx] * aj;
      loc += p.parent_linear[idx] * aj + p.parent_shear[idx] * (aj * aj - 1.0);
    }
    bounded_log_scale(raw, f.par_ell[k], f.par_deriv[k]);
    f.u[parents[k]] = loc + std::exp(f.par_ell[k]) * ak;
  }

  Vec tanh_half(r);
  for (std::size_t k = 0; k < r; ++k) tanh_half[k] = 2.0 * std::tanh(0.5 * f.tilde_a[k]);

  for (std::size_t i = 0; i < m; ++i) {
    double ell_prior = p.fiber_log_scale[i];
    double loc_pool = p.fiber_shift[i];
    const std::size_t row = i * r;
    for (std::size_t k = 0; k < r; ++k) {
      ell_prior += p.fiber_cond_scale[row + k] * f.tilde_a[k];
      loc_pool += p.fiber_linear[row + k] * tanh_half[k];
    }
    f.mu_pool[i] = loc_pool;
    bounded_lik_scale(p.fiber_lik_log_scale[i], f.ell_lik[i], f.lik_deriv[i]);
    const double two_delta = 2.0 * (ell_prior - f.ell_lik[i]);
    const double w = (two_delta >= 0.0)
        ? (1.0 / (1.0 + std::exp(-two_delta)))
        : (std::exp(two_delta) / (1.0 + std::exp(two_delta)));
    const double sp_neg = (two_delta >= 0.0)
        ? std::log1p(std::exp(-two_delta))
        : (-two_delta + std::log1p(std::exp(two_delta)));
    f.w_lik[i] = w;
    const double raw_cond = f.ell_lik[i] - 0.5 * sp_neg;
    bounded_log_scale(raw_cond, f.fib_ell[i], f.b_deriv[i]);
    const double mu_cond = (1.0 - w) * loc_pool + w * p.fiber_lik_anchor[i];
    f.u[fibers[i]] = mu_cond + std::exp(f.fib_ell[i]) * z[fibers[i]];
  }
  finite(f.u, "projective blow-up affine coordinates");
  return f;
}

}  // namespace transport_detail

// O(d) Normal-Crossing Sinh-Arcsinh (SAS) marginal diffeomorphism capturing
// asymmetric RLCT Log-Generalized-Gamma tails after coordinate whitening.
class NormalCrossingWarp final : public TransportMap {
  Vec mean_;
  std::shared_ptr<const LowRankBasis> basis_;
  NormalCrossingParameters parameters_;
  double basis_log_determinant_ = 0.0;

  void validate() {
    const std::size_t d = mean_.size();
    require(bool(basis_) && d > 0 && basis_->diagonal.size() == d,
            "invalid normal-crossing affine base");
    require(parameters_.shift.size() == d && parameters_.log_scale.size() == d &&
                parameters_.sas_skew.size() == d && parameters_.sas_tail.size() == d,
            "invalid normal-crossing parameter sizes");
    finite(mean_, "normal-crossing mean");
    finite(transport_detail::pack_normal_crossing(parameters_), "normal-crossing parameters");
    basis_log_determinant_ = 0.0;
    for (double val : basis_->diagonal) basis_log_determinant_ += std::log(val);
    for (double val : basis_->multipliers) basis_log_determinant_ += std::log(val);
    finite(basis_log_determinant_, "normal-crossing affine log determinant");
  }

public:
  NormalCrossingWarp(Vec mean, std::shared_ptr<const LowRankBasis> basis,
                     NormalCrossingParameters parameters)
      : mean_(std::move(mean)), basis_(std::move(basis)),
        parameters_(std::move(parameters)) {
    validate();
  }

  NormalCrossingWarp(Vec mean, std::shared_ptr<const LowRankBasis> basis,
                     const Vec& packed)
      : mean_(std::move(mean)), basis_(std::move(basis)),
        parameters_(transport_detail::unpack_normal_crossing(packed, mean_.size())) {
    validate();
  }

  std::size_t dimension() const override { return mean_.size(); }
  std::size_t rank() const override { return mean_.size(); }
  const char* kind() const override { return "normal_crossing"; }
  const Vec& mean() const override { return mean_; }
  const LowRankBasis& basis() const override { return *basis_; }
  const std::shared_ptr<const LowRankBasis>& basis_pointer() const { return basis_; }
  const NormalCrossingParameters& parameters() const { return parameters_; }
  double affine_log_abs_det_jacobian() const override { return basis_log_determinant_; }

  Vec affine_coordinates(const Vec& z) const override {
    const std::size_t d = dimension();
    require(z.size() == d, "normal-crossing input dimension mismatch");
    finite(z, "normal-crossing input");
    Vec u(d);
    for (std::size_t j = 0; j < d; ++j) {
      double ell = 0.0, de = 0.0, g = 0.0, dg = 0.0, t = 0.0, dt = 0.0;
      transport_detail::bounded_reduced_scale(parameters_.log_scale[j], ell, de);
      transport_detail::bounded_sas_skew(parameters_.sas_skew[j], g, dg);
      transport_detail::bounded_sas_tail(parameters_.sas_tail[j], t, dt);
      const auto s = transport_detail::sas_eval_1d(z[j], g, t);
      u[j] = parameters_.shift[j] + std::exp(ell) * s.psi;
    }
    finite(u, "normal-crossing affine coordinates");
    return u;
  }

  Vec forward(const Vec& z) const override {
    Vec u = affine_coordinates(z);
    Vec q = basis_->apply(std::move(u));
    for (std::size_t j = 0; j < q.size(); ++j) q[j] += mean_[j];
    finite(q, "normal-crossing output");
    return q;
  }

  Vec inverse(const Vec& q) const override {
    const std::size_t d = dimension();
    require(q.size() == d, "normal-crossing inverse dimension mismatch");
    finite(q, "normal-crossing inverse input");
    Vec u = q;
    for (std::size_t j = 0; j < d; ++j) u[j] -= mean_[j];
    u = basis_->apply(std::move(u), false, true);
    Vec z(d);
    for (std::size_t j = 0; j < d; ++j) {
      double ell = 0.0, de = 0.0, g = 0.0, dg = 0.0, t = 0.0, dt = 0.0;
      transport_detail::bounded_reduced_scale(parameters_.log_scale[j], ell, de);
      transport_detail::bounded_sas_skew(parameters_.sas_skew[j], g, dg);
      transport_detail::bounded_sas_tail(parameters_.sas_tail[j], t, dt);
      const double w = (u[j] - parameters_.shift[j]) * std::exp(-ell);
      z[j] = transport_detail::sas_inv_1d(w, g, t);
    }
    finite(z, "normal-crossing inverse");
    return z;
  }

  double log_abs_det_jacobian(const Vec& z) const override {
    const std::size_t d = dimension();
    require(z.size() == d, "normal-crossing logdet dimension mismatch");
    finite(z, "normal-crossing logdet input");
    long double acc = basis_log_determinant_;
    for (std::size_t j = 0; j < d; ++j) {
      double ell = 0.0, de = 0.0, g = 0.0, dg = 0.0, t = 0.0, dt = 0.0;
      transport_detail::bounded_reduced_scale(parameters_.log_scale[j], ell, de);
      transport_detail::bounded_sas_skew(parameters_.sas_skew[j], g, dg);
      transport_detail::bounded_sas_tail(parameters_.sas_tail[j], t, dt);
      const auto s = transport_detail::sas_eval_1d(z[j], g, t);
      acc += ell + s.log_dpsi_dz;
    }
    const double out = static_cast<double>(acc);
    finite(out, "normal-crossing log determinant");
    return out;
  }

  Vec pullback(const Vec& z, const Vec& physical_gradient) const override {
    const std::size_t d = dimension();
    require(z.size() == d && physical_gradient.size() == d,
            "normal-crossing pullback dimension mismatch");
    finite(z, "normal-crossing pullback z");
    finite(physical_gradient, "normal-crossing pullback gradient");
    Vec gamma = basis_->apply(physical_gradient, true);
    for (std::size_t j = 0; j < d; ++j) {
      double ell = 0.0, de = 0.0, g = 0.0, dg = 0.0, t = 0.0, dt = 0.0;
      transport_detail::bounded_reduced_scale(parameters_.log_scale[j], ell, de);
      transport_detail::bounded_sas_skew(parameters_.sas_skew[j], g, dg);
      transport_detail::bounded_sas_tail(parameters_.sas_tail[j], t, dt);
      const auto s = transport_detail::sas_eval_1d(z[j], g, t);
      gamma[j] *= std::exp(ell) * s.dpsi_dz;
    }
    finite(gamma, "normal-crossing pullback");
    return gamma;
  }

  Vec log_abs_det_gradient(const Vec& z) const override {
    const std::size_t d = dimension();
    require(z.size() == d, "normal-crossing logdet gradient dimension mismatch");
    finite(z, "normal-crossing logdet gradient input");
    Vec out(d);
    for (std::size_t j = 0; j < d; ++j) {
      double g = 0.0, dg = 0.0, t = 0.0, dt = 0.0;
      transport_detail::bounded_sas_skew(parameters_.sas_skew[j], g, dg);
      transport_detail::bounded_sas_tail(parameters_.sas_tail[j], t, dt);
      out[j] = transport_detail::sas_eval_1d(z[j], g, t).d_log_dpsi_dz;
    }
    finite(out, "normal-crossing log determinant gradient");
    return out;
  }
};

// Two-chart projective blow-up hierarchical transport resolving both the tau -> 0
// cone vertex pole and the tau -> inf likelihood-saturated fiber regime, with
// Normal-Crossing SAS warps on parent coordinates.
class ProjectiveBlowupTransport final : public TransportMap {
  Vec mean_;
  std::shared_ptr<const LowRankBasis> basis_;
  std::vector<std::size_t> parents_, fibers_;
  ProjectiveBlowupParameters parameters_;
  double basis_log_determinant_ = 0.0;

  void validate() {
    const std::size_t d = mean_.size(), r = parents_.size(), m = fibers_.size();
    require(bool(basis_) && d > 1 && basis_->diagonal.size() == d,
            "invalid projective blow-up affine base");
    require(r > 0 && r <= 16 && m > 0 && r + m <= d,
            "invalid projective blow-up index partition");
    std::vector<bool> seen(d, false);
    for (auto idx : parents_) {
      require(idx < d && !seen[idx], "duplicate/out-of-range projective parent");
      seen[idx] = true;
    }
    for (auto idx : fibers_) {
      require(idx < d && !seen[idx], "duplicate/out-of-range projective fiber");
      seen[idx] = true;
    }
    const std::size_t low = transport_detail::lower_size(r);
    require(parameters_.parent_shift.size() == r &&
                parameters_.parent_log_scale.size() == r &&
                parameters_.parent_linear.size() == low &&
                parameters_.parent_shear.size() == low &&
                parameters_.parent_cond_scale.size() == low &&
                parameters_.parent_sas_skew.size() == r &&
                parameters_.parent_sas_tail.size() == r &&
                parameters_.fiber_shift.size() == m &&
                parameters_.fiber_log_scale.size() == m &&
                parameters_.fiber_linear.size() == m * r &&
                parameters_.fiber_cond_scale.size() == m * r &&
                parameters_.fiber_lik_log_scale.size() == m &&
                parameters_.fiber_lik_anchor.size() == m,
            "invalid projective blow-up parameter sizes");
    finite(mean_, "projective blow-up mean");
    finite(transport_detail::pack_projective_blowup(parameters_),
           "projective blow-up parameters");
    basis_log_determinant_ = 0.0;
    for (double val : basis_->diagonal) basis_log_determinant_ += std::log(val);
    for (double val : basis_->multipliers) basis_log_determinant_ += std::log(val);
    finite(basis_log_determinant_, "projective blow-up affine log determinant");
  }

public:
  ProjectiveBlowupTransport(Vec mean, std::shared_ptr<const LowRankBasis> basis,
                            std::vector<std::size_t> parents, std::vector<std::size_t> fibers,
                            ProjectiveBlowupParameters parameters)
      : mean_(std::move(mean)), basis_(std::move(basis)),
        parents_(std::move(parents)), fibers_(std::move(fibers)),
        parameters_(std::move(parameters)) {
    validate();
  }

  ProjectiveBlowupTransport(Vec mean, std::shared_ptr<const LowRankBasis> basis,
                            std::vector<std::size_t> parents, std::vector<std::size_t> fibers,
                            const Vec& packed)
      : mean_(std::move(mean)), basis_(std::move(basis)),
        parents_(std::move(parents)), fibers_(std::move(fibers)),
        parameters_(transport_detail::unpack_projective_blowup_mr(
            packed, fibers_.size(), parents_.size())) {
    validate();
  }

  std::size_t dimension() const override { return mean_.size(); }
  std::size_t rank() const override { return parents_.size(); }
  const char* kind() const override { return "projective_blowup"; }
  const Vec& mean() const override { return mean_; }
  const LowRankBasis& basis() const override { return *basis_; }
  const std::shared_ptr<const LowRankBasis>& basis_pointer() const { return basis_; }
  const std::vector<std::size_t>& parents() const { return parents_; }
  const std::vector<std::size_t>& fibers() const { return fibers_; }
  const ProjectiveBlowupParameters& parameters() const { return parameters_; }
  double affine_log_abs_det_jacobian() const override { return basis_log_determinant_; }

  Vec affine_coordinates(const Vec& z) const override {
    require(z.size() == dimension(), "projective blow-up input dimension mismatch");
    finite(z, "projective blow-up input");
    return transport_detail::projective_blowup_inner(z, parents_, fibers_, parameters_).u;
  }

  Vec forward(const Vec& z) const override {
    Vec u = affine_coordinates(z);
    Vec q = basis_->apply(std::move(u));
    for (std::size_t j = 0; j < q.size(); ++j) q[j] += mean_[j];
    finite(q, "projective blow-up output");
    return q;
  }

  Vec inverse(const Vec& q) const override {
    require(q.size() == dimension(), "projective blow-up inverse dimension mismatch");
    finite(q, "projective blow-up inverse input");
    Vec u = q;
    for (std::size_t j = 0; j < u.size(); ++j) u[j] -= mean_[j];
    u = basis_->apply(std::move(u), false, true);

    const std::size_t r = parents_.size(), m = fibers_.size();
    Vec z = u;
    Vec tilde_a(r, 0.0);
    for (std::size_t k = 0; k < r; ++k) {
      double raw = parameters_.parent_log_scale[k];
      double loc = parameters_.parent_shift[k];
      for (std::size_t j = 0; j < k; ++j) {
        const double aj = tilde_a[j];
        const auto idx = transport_detail::lower_index(k, j);
        raw += parameters_.parent_cond_scale[idx] * aj;
        loc += parameters_.parent_linear[idx] * aj +
               parameters_.parent_shear[idx] * (aj * aj - 1.0);
      }
      double ell = 0.0, deriv = 0.0;
      transport_detail::bounded_log_scale(raw, ell, deriv);
      tilde_a[k] = (u[parents_[k]] - loc) / std::exp(ell);
      double gk = 0.0, dgk = 0.0, tk = 0.0, dtk = 0.0;
      transport_detail::bounded_sas_skew(parameters_.parent_sas_skew[k], gk, dgk);
      transport_detail::bounded_sas_tail(parameters_.parent_sas_tail[k], tk, dtk);
      z[parents_[k]] = transport_detail::sas_inv_1d(tilde_a[k], gk, tk);
      finite(z[parents_[k]], "projective blow-up inverse parent");
    }

    Vec tanh_half(r);
    for (std::size_t k = 0; k < r; ++k) tanh_half[k] = 2.0 * std::tanh(0.5 * tilde_a[k]);

    for (std::size_t i = 0; i < m; ++i) {
      double ell_prior = parameters_.fiber_log_scale[i];
      double loc_pool = parameters_.fiber_shift[i];
      const std::size_t row = i * r;
      for (std::size_t k = 0; k < r; ++k) {
        ell_prior += parameters_.fiber_cond_scale[row + k] * tilde_a[k];
        loc_pool += parameters_.fiber_linear[row + k] * tanh_half[k];
      }
      double ell_lik = 0.0, lik_deriv = 0.0;
      transport_detail::bounded_lik_scale(parameters_.fiber_lik_log_scale[i], ell_lik, lik_deriv);
      const double two_delta = 2.0 * (ell_prior - ell_lik);
      const double w = (two_delta >= 0.0)
          ? (1.0 / (1.0 + std::exp(-two_delta)))
          : (std::exp(two_delta) / (1.0 + std::exp(two_delta)));
      const double sp_neg = (two_delta >= 0.0)
          ? std::log1p(std::exp(-two_delta))
          : (-two_delta + std::log1p(std::exp(two_delta)));
      double fib_ell = 0.0, b_deriv = 0.0;
      transport_detail::bounded_log_scale(ell_lik - 0.5 * sp_neg, fib_ell, b_deriv);
      const double mu_cond = (1.0 - w) * loc_pool + w * parameters_.fiber_lik_anchor[i];
      z[fibers_[i]] = (u[fibers_[i]] - mu_cond) / std::exp(fib_ell);
      finite(z[fibers_[i]], "projective blow-up inverse fiber");
    }
    finite(z, "projective blow-up inverse");
    return z;
  }

  double log_abs_det_jacobian(const Vec& z) const override {
    require(z.size() == dimension(), "projective blow-up logdet dimension mismatch");
    finite(z, "projective blow-up logdet input");
    const auto f = transport_detail::projective_blowup_inner(z, parents_, fibers_, parameters_);
    double sas_sum = 0.0;
    for (const auto& s : f.par_sas) sas_sum += s.log_dpsi_dz;
    const double out = basis_log_determinant_ + sas_sum +
                       transport_detail::sum(f.par_ell) + transport_detail::sum(f.fib_ell);
    finite(out, "projective blow-up log determinant");
    return out;
  }

  Vec pullback(const Vec& z, const Vec& physical_gradient) const override {
    require(z.size() == dimension() && physical_gradient.size() == dimension(),
            "projective blow-up pullback dimension mismatch");
    finite(z, "projective blow-up pullback z");
    finite(physical_gradient, "projective blow-up pullback gradient");
    const auto f = transport_detail::projective_blowup_inner(z, parents_, fibers_, parameters_);
    const Vec gamma = basis_->apply(physical_gradient, true);
    const std::size_t r = parents_.size(), m = fibers_.size();
    Vec out = gamma;

    for (std::size_t i = 0; i < m; ++i) {
      const std::size_t fi = fibers_[i];
      out[fi] = std::exp(f.fib_ell[i]) * gamma[fi];
    }

    for (std::size_t j = 0; j < r; ++j) {
      const std::size_t pj = parents_[j];
      const double aj = f.tilde_a[j];
      double sum_val = std::exp(f.par_ell[j]) * gamma[pj];
      for (std::size_t k = j + 1; k < r; ++k) {
        const std::size_t pk = parents_[k];
        const auto idx = transport_detail::lower_index(k, j);
        const double d_uk_d_aj =
            parameters_.parent_linear[idx] +
            2.0 * parameters_.parent_shear[idx] * aj +
            std::exp(f.par_ell[k]) * f.tilde_a[k] * f.par_deriv[k] *
                parameters_.parent_cond_scale[idx];
        sum_val += gamma[pk] * d_uk_d_aj;
      }
      const double t_aj = std::tanh(0.5 * aj);
      const double dt_aj = 1.0 - t_aj * t_aj;
      for (std::size_t i = 0; i < m; ++i) {
        const std::size_t fi = fibers_[i];
        const std::size_t col = i * r + j;
        const double w = f.w_lik[i];
        const double one_m_w = 1.0 - w;
        const double cij = parameters_.fiber_cond_scale[col];
        const double d_ufi_d_aj =
            one_m_w * parameters_.fiber_linear[col] * dt_aj +
            (parameters_.fiber_lik_anchor[i] - f.mu_pool[i]) * (2.0 * w * one_m_w * cij) +
            std::exp(f.fib_ell[i]) * z[fi] * f.b_deriv[i] * one_m_w * cij;
        sum_val += gamma[fi] * d_ufi_d_aj;
      }
      out[pj] = f.par_sas[j].dpsi_dz * sum_val;
    }
    finite(out, "projective blow-up pullback");
    return out;
  }

  Vec log_abs_det_gradient(const Vec& z) const override {
    require(z.size() == dimension(), "projective blow-up logdet gradient dimension mismatch");
    finite(z, "projective blow-up logdet gradient input");
    const auto f = transport_detail::projective_blowup_inner(z, parents_, fibers_, parameters_);
    const std::size_t r = parents_.size(), m = fibers_.size();
    Vec out(dimension(), 0.0);
    for (std::size_t j = 0; j < r; ++j) {
      double g_aj = 0.0;
      for (std::size_t k = j + 1; k < r; ++k) {
        g_aj += f.par_deriv[k] * parameters_.parent_cond_scale[transport_detail::lower_index(k, j)];
      }
      for (std::size_t i = 0; i < m; ++i) {
        g_aj += f.b_deriv[i] * (1.0 - f.w_lik[i]) * parameters_.fiber_cond_scale[i * r + j];
      }
      out[parents_[j]] = f.par_sas[j].dpsi_dz * g_aj + f.par_sas[j].d_log_dpsi_dz;
    }
    finite(out, "projective blow-up log determinant gradient");
    return out;
  }
};

// Exact composition T(z) = outer(inner(z)) of any two O(d*r) TransportMaps.
class ComposedTransport final : public TransportMap {
  std::shared_ptr<const TransportMap> outer_;
  std::shared_ptr<const TransportMap> inner_;
  std::string kind_;

public:
  ComposedTransport(std::shared_ptr<const TransportMap> outer,
                    std::shared_ptr<const TransportMap> inner)
      : outer_(std::move(outer)), inner_(std::move(inner)) {
    require(bool(outer_) && bool(inner_) && outer_->dimension() == inner_->dimension(),
            "invalid composed transport dimensions");
    kind_ = std::string(outer_->kind()) + "+" + std::string(inner_->kind());
  }

  std::size_t dimension() const override { return outer_->dimension(); }
  std::size_t rank() const override { return std::max(outer_->rank(), inner_->rank()); }
  const char* kind() const override { return kind_.c_str(); }
  const Vec& mean() const override { return outer_->mean(); }
  const LowRankBasis& basis() const override { return outer_->basis(); }
  double affine_log_abs_det_jacobian() const override { return outer_->affine_log_abs_det_jacobian(); }

  Vec affine_coordinates(const Vec& z) const override {
    return outer_->affine_coordinates(inner_->forward(z));
  }

  Vec forward(const Vec& z) const override {
    return outer_->forward(inner_->forward(z));
  }

  Vec inverse(const Vec& q) const override {
    return inner_->inverse(outer_->inverse(q));
  }

  double log_abs_det_jacobian(const Vec& z) const override {
    const Vec w = inner_->forward(z);
    const double out = outer_->log_abs_det_jacobian(w) + inner_->log_abs_det_jacobian(z);
    finite(out, "composed transport log determinant");
    return out;
  }

  Vec pullback(const Vec& z, const Vec& physical_gradient) const override {
    const Vec w = inner_->forward(z);
    const Vec g_w = outer_->pullback(w, physical_gradient);
    return inner_->pullback(z, g_w);
  }

  Vec log_abs_det_gradient(const Vec& z) const override {
    const Vec w = inner_->forward(z);
    const Vec g_outer_w = outer_->log_abs_det_gradient(w);
    Vec out = inner_->pullback(z, g_outer_w);
    const Vec g_inner_z = inner_->log_abs_det_gradient(z);
    for (std::size_t j = 0; j < out.size(); ++j) out[j] += g_inner_z[j];
    finite(out, "composed transport log determinant gradient");
    return out;
  }
};

// Exact target in frozen transport coordinates.
class TransportedTarget final : public Target {
  const Target& target_;
  std::shared_ptr<const TransportMap> map_;
public:
  TransportedTarget(const Target& target, std::shared_ptr<const TransportMap> map)
      : target_(target), map_(std::move(map)) {
    require(bool(map_) && map_->dimension() == target_.dimension(),
            "transported target dimension mismatch");
  }
  std::size_t dimension() const override { return target_.dimension(); }
  std::uint64_t cache_revision() const override { return target_.cache_revision(); }
  const TransportMap& map() const { return *map_; }
  void evaluate(const Vec& z, double& potential, Vec& gradient) const override {
    Vec q = map_->forward(z), physical_gradient;
    target_.evaluate(q, potential, physical_gradient);
    require(physical_gradient.size() == dimension(), "physical target gradient dimension mismatch");
    potential -= map_->log_abs_det_jacobian(z);
    gradient = map_->pullback(z, physical_gradient);
    const Vec determinant_gradient = map_->log_abs_det_gradient(z);
    for (std::size_t j = 0; j < gradient.size(); ++j) gradient[j] -= determinant_gradient[j];
    finite(potential, "transported potential");
    finite(gradient, "transported gradient");
  }
};

inline Features transport_affine_features(Features affine, std::shared_ptr<const TransportMap> map) {
  require(bool(map), "transport affine feature map missing");
  const auto coordinates = std::move(affine.map);
  affine.map = [coordinates, map](const Vec& z) { return coordinates(map->affine_coordinates(z)); };
  return affine;
}

struct TransportEvidence {
  double mean = -std::numeric_limits<double>::infinity();
  double mcse = std::numeric_limits<double>::infinity();
  double log_ratio_sd = std::numeric_limits<double>::infinity();
  double log_jacobian_min = std::numeric_limits<double>::infinity();
  double log_jacobian_max = -std::numeric_limits<double>::infinity();
  double score_residual_rms = std::numeric_limits<double>::infinity();
  double score_residual_max = 0;
  std::size_t invalid = 0, pairs = 0;
};

struct TransportComparison {
  double mean = std::numeric_limits<double>::quiet_NaN();
  double mcse = std::numeric_limits<double>::infinity();
  std::size_t pairs = 0, invalid = 0;
};

inline TransportEvidence transport_evidence(const Target& target, const TransportMap& map,
                                            std::size_t pairs, std::uint64_t seed,
                                            std::vector<double>* pair_values = nullptr) {
  require(target.dimension() == map.dimension() && pairs > 0, "invalid transport evidence request");
  if (pair_values) { pair_values->clear(); pair_values->reserve(pairs); }
  RNG random(seed);
  TransportEvidence out;
  double average = 0, m2 = 0, raw_mean = 0, raw_m2 = 0, residual_sum = 0;
  std::size_t raw_count = 0, residual_count = 0;
  for (std::size_t k = 0; k < pairs; ++k) {
    Vec base(map.dimension());
    for (double& value : base) value = random.normal();
    double pair_value = 0;
    bool pair_valid = true;
    for (double sign : {-1., 1.}) try {
      Vec z = base;
      for (double& value : z) value *= sign;
      const Vec q = map.forward(z);
      double potential = 0;
      Vec gradient;
      target.evaluate(q, potential, gradient);
      finite(potential, "transport evidence potential");
      finite(gradient, "transport evidence gradient");
      const double log_jacobian = map.log_abs_det_jacobian(z);
      const double ratio = 0.5 * dot(z, z) + log_jacobian - potential;
      pair_value += 0.5 * ratio;
      const double delta = ratio - raw_mean;
      raw_mean += delta / (++raw_count);
      raw_m2 += delta * (ratio - raw_mean);
      out.log_jacobian_min = std::min(out.log_jacobian_min, log_jacobian);
      out.log_jacobian_max = std::max(out.log_jacobian_max, log_jacobian);
      Vec residual = map.pullback(z, gradient), determinant = map.log_abs_det_gradient(z);
      double squared = 0;
      for (std::size_t j = 0; j < residual.size(); ++j) {
        residual[j] -= determinant[j] + z[j];
        squared += residual[j] * residual[j];
        out.score_residual_max = std::max(out.score_residual_max, std::abs(residual[j]));
      }
      residual_sum += squared;
      ++residual_count;
    } catch (const NumericalError&) {
      ++out.invalid;
      pair_valid = false;
    }
    if (pair_values)
      pair_values->push_back(pair_valid ? pair_value : std::numeric_limits<double>::quiet_NaN());
    const double delta = pair_value - average;
    average += delta / (k + 1);
    m2 += delta * (pair_value - average);
  }
  out.pairs = pairs;
  if (!out.invalid) {
    out.mean = average;
    if (pairs > 1) out.mcse = std::sqrt(std::max(0., m2) / (pairs * (pairs - 1)));
  }
  if (!out.invalid && raw_count > 1) out.log_ratio_sd = std::sqrt(std::max(0., raw_m2) / (raw_count - 1));
  if (!out.invalid && residual_count)
    out.score_residual_rms = std::sqrt(residual_sum / (residual_count * map.dimension()));
  return out;
}

inline TransportComparison paired_transport_comparison(const std::vector<double>& affine,
                                                       const std::vector<double>& candidate) {
  require(affine.size() == candidate.size() && !affine.empty(), "invalid paired transport comparison");
  TransportComparison out;
  double mean = 0, m2 = 0;
  for (std::size_t k = 0; k < affine.size(); ++k) {
    if (!std::isfinite(affine[k]) || !std::isfinite(candidate[k])) { ++out.invalid; continue; }
    const double value = candidate[k] - affine[k], delta = value - mean;
    mean += delta / (++out.pairs);
    m2 += delta * (value - mean);
  }
  if (out.pairs) {
    out.mean = mean;
    if (out.pairs > 1) out.mcse = std::sqrt(std::max(0., m2) / (out.pairs * (out.pairs - 1)));
  }
  return out;
}

class SharedCouplingTransportObjective final : public Target {
  const Target& target_;
  const Vec& mean_;
  const LowRankBasis& basis_;
  const std::vector<Vec>& directions_;
  Vec previous_;
  std::size_t pairs_;
  std::uint64_t seed_;
  double inverse_tau_;
public:
  SharedCouplingTransportObjective(const Target& target, const Vec& mean, const LowRankBasis& basis,
      const std::vector<Vec>& directions, Vec previous, std::size_t pairs, std::uint64_t seed, double tau)
      : target_(target), mean_(mean), basis_(basis), directions_(directions),
        previous_(std::move(previous)), pairs_(pairs), seed_(seed),
        inverse_tau_(std::isinf(tau) ? 0. : 1. / tau) {
    require(pairs_ > 0 && tau > 0 && std::isfinite(inverse_tau_) && inverse_tau_ >= 0,
            "invalid shared-coupling transport objective");
    require(previous_.size() == transport_detail::parameter_count(directions_.size()),
            "previous transport shape mismatch");
  }
  std::size_t dimension() const override { return previous_.size(); }
  void evaluate(const Vec& values, double& objective, Vec& gradient) const override {
    const auto rank = directions_.size(), lower = transport_detail::lower_size(rank);
    require(values.size() == dimension(), "transport objective parameter dimension mismatch");
    finite(values, "transport objective parameters");
    const auto parameters = transport_detail::unpack(values, rank);
    const auto previous = transport_detail::unpack(previous_, rank);
    objective = 0;
    gradient.assign(values.size(), 0);
    RNG random(seed_);
    const double weight = 1. / (2 * pairs_);
    for (std::size_t pair = 0; pair < pairs_; ++pair) {
      Vec base(mean_.size());
      for (double& value : base) value = random.normal();
      for (double sign : {-1., 1.}) {
        Vec z = base;
        for (double& value : z) value *= sign;
        const Vec a = transport_detail::project(directions_, z);
        Vec image, log_diagonal, scale_deriv, old_image, old_log_diagonal, old_deriv;
        transport_detail::reduced_forward(a, parameters, image, log_diagonal, scale_deriv);
        transport_detail::reduced_forward(a, previous, old_image, old_log_diagonal, old_deriv);
        Vec inner = z, correction = image;
        for (std::size_t i = 0; i < rank; ++i) correction[i] -= a[i];
        transport_detail::add_projection(inner, directions_, correction);
        Vec q = basis_.apply(std::move(inner));
        for (std::size_t j = 0; j < q.size(); ++j) q[j] += mean_[j];
        double potential = 0;
        Vec physical_gradient;
        target_.evaluate(q, potential, physical_gradient);
        require(physical_gradient.size() == mean_.size(), "transport objective target gradient mismatch");
        finite(potential, "transport objective potential");
        finite(physical_gradient, "transport objective score");
        const Vec inner_gradient = basis_.apply(physical_gradient, true);
        Vec coefficient = transport_detail::project(directions_, inner_gradient);
        double movement = 0;
        for (std::size_t i = 0; i < rank; ++i) {
          const double delta = image[i] - old_image[i];
          movement += delta * delta;
          coefficient[i] += inverse_tau_ * delta;
        }
        objective += weight * (potential - transport_detail::sum(log_diagonal) + 0.5 * inverse_tau_ * movement);
        for (std::size_t i = 0; i < rank; ++i) {
          const double scale = std::exp(log_diagonal[i]);
          const double scale_term = (coefficient[i] * scale * a[i] - 1.0) * scale_deriv[i];
          gradient[i] += weight * coefficient[i];
          gradient[rank + i] += weight * scale_term;
          for (std::size_t j = 0; j < i; ++j) {
            const auto index = transport_detail::lower_index(i, j);
            double qv = 0, qd = 0;
            transport_detail::bounded_quad(a[j], qv, qd);
            gradient[2 * rank + index] += weight * coefficient[i] * qv;
            gradient[2 * rank + lower + index] += weight * scale_term * a[j];
          }
        }
      }
    }
    finite(objective, "transport objective");
    finite(gradient, "transport objective gradient");
  }
};

class HierarchicalTransportObjective final : public Target {
  const Target& target_;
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
  HierarchicalTransportObjective(const Target& target, const Vec& mean, const LowRankBasis& basis,
      const std::vector<std::size_t>& parents, const std::vector<std::size_t>& fibers,
      Vec previous, std::size_t pairs, std::uint64_t seed, double tau,
      double location_ridge = 0.0, double scale_shrink = 1.0)
      : target_(target), mean_(mean), basis_(basis), parents_(parents), fibers_(fibers),
        previous_(std::move(previous)), pairs_(pairs), seed_(seed),
        inverse_tau_(std::isinf(tau) ? 0. : 1. / tau),
        location_ridge_(location_ridge), scale_shrink_(scale_shrink) {
    require(pairs_ > 0 && tau > 0 && location_ridge_ >= 0 && scale_shrink_ >= 0,
            "invalid hierarchical transport objective");
    require(previous_.size() == transport_detail::hierarchical_parameter_count_mr(fibers_.size(), parents_.size()),
            "previous hierarchical transport shape mismatch");
  }
  std::size_t dimension() const override { return previous_.size(); }
  void evaluate(const Vec& values, double& objective, Vec& gradient) const override {
    const std::size_t d = mean_.size(), r = parents_.size(), m = fibers_.size();
    const std::size_t low = transport_detail::lower_size(r);
    require(values.size() == dimension(), "hierarchical objective dimension mismatch");
    finite(values, "hierarchical objective parameters");
    const auto p = transport_detail::unpack_hierarchical_mr(values, m, r);

    objective = 0;
    gradient.assign(values.size(), 0);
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

    const double dev_scale = (m > 1) ? scale_shrink_ * (1.0 + 0.15 * static_cast<double>(m)) : 0.0;
    if (location_ridge_ > 0 || dev_scale > 0) {
      double mean_fscale = 0;
      for (std::size_t i = 0; i < m; ++i) {
        mean_fscale += p.fiber_log_scale[i] * m_inv;
      }
      Vec mean_fcond(r, 0);
      for (std::size_t i = 0; i < m; ++i) {
        for (std::size_t k = 0; k < r; ++k) {
          mean_fcond[k] += p.fiber_cond_scale[i * r + k] * m_inv;
        }
      }
      if (location_ridge_ > 0) {
        double loc_sq = 0;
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
      if (dev_scale > 0) {
        double dev_sq = 0;
        for (std::size_t i = 0; i < m; ++i) {
          const double ds_scale = p.fiber_log_scale[i] - mean_fscale;
          dev_sq += ds_scale * ds_scale;
          gradient[off_fscale + i] += dev_scale * ds_scale;
          const std::size_t row = i * r;
          for (std::size_t k = 0; k < r; ++k) {
            const double dc = p.fiber_cond_scale[row + k] - mean_fcond[k];
            dev_sq += dc * dc;
            gradient[off_fcond + row + k] += dev_scale * dc;
          }
        }
        objective += 0.5 * dev_scale * dev_sq;
      }
    }

    RNG random(seed_);
    const double weight = 1. / (2 * pairs_);
    const std::size_t num_blocks = (pairs_ + 1) / 2;
    Vec parent0_strata(num_blocks, 0);
    double strata_m2 = 0;
    for (std::size_t blk = 0; blk < num_blocks; ++blk) {
      const double u_mid = 0.5 + (static_cast<double>(blk) + 0.5) /
                                     (2.0 * static_cast<double>(num_blocks));
      parent0_strata[blk] = transport_detail::normal_upper_quantile(u_mid);
      strata_m2 += parent0_strata[blk] * parent0_strata[blk];
    }
    const double strata_scale =
        strata_m2 > 0 ? std::sqrt(static_cast<double>(num_blocks) / strata_m2) : 1.0;
    for (double& qv : parent0_strata) qv *= strata_scale;

    Vec saved_parent(r, 0), saved_base(d, 0);
    for (std::size_t pair = 0; pair < pairs_; ++pair) {
      if (pair % 2 == 0) {
        saved_parent[0] = parent0_strata[pair / 2];
        for (std::size_t k = 1; k < r; ++k) saved_parent[k] = random.normal();
      }
      for (std::size_t j = 0; j < d; ++j) saved_base[j] = random.normal();
      const double p_sign = (pair % 2 == 0) ? 1.0 : -1.0;
      for (double f_sign : {-1., 1.}) {
        Vec z(d, 0);
        for (std::size_t j = 0; j < d; ++j) z[j] = f_sign * saved_base[j];
        for (std::size_t k = 0; k < r; ++k) z[parents_[k]] = p_sign * saved_parent[k];
        Vec u, par_ell, par_deriv, fib_ell, fib_deriv;
        transport_detail::hierarchical_inner(z, parents_, fibers_, p,
                                             u, par_ell, par_deriv, fib_ell, fib_deriv);
        Vec q = basis_.apply(u);
        for (std::size_t j = 0; j < d; ++j) q[j] += mean_[j];
        double potential = 0;
        Vec physical_gradient;
        target_.evaluate(q, potential, physical_gradient);
        require(physical_gradient.size() == d, "hierarchical objective target gradient mismatch");
        finite(potential, "hierarchical objective potential");
        finite(physical_gradient, "hierarchical objective score");
        const Vec gamma = basis_.apply(physical_gradient, true);
        const double logdet = transport_detail::sum(par_ell) + transport_detail::sum(fib_ell);
        objective += weight * (potential - logdet);

        for (std::size_t k = 0; k < r; ++k) {
          const std::size_t pk = parents_[k];
          const double ak = z[pk];
          const double g_pk = gamma[pk];
          const double scale_term = (g_pk * std::exp(par_ell[k]) * ak - 1.0) * par_deriv[k];
          gradient[off_pshift + k] += weight * g_pk;
          gradient[off_pscale + k] += weight * scale_term;
          for (std::size_t j = 0; j < k; ++j) {
            const double aj = z[parents_[j]];
            const auto idx = transport_detail::lower_index(k, j);
            gradient[off_plin + idx] += weight * g_pk * aj;
            gradient[off_pshear + idx] += weight * g_pk * (aj * aj - 1.0);
            gradient[off_pcond + idx] += weight * scale_term * aj;
          }
        }
        for (std::size_t i = 0; i < m; ++i) {
          const std::size_t fi = fibers_[i];
          const double zf = z[fi];
          const double g_fi = gamma[fi];
          const double scale_term = (g_fi * std::exp(fib_ell[i]) * zf - 1.0) * fib_deriv[i];
          gradient[off_fshift + i] += weight * g_fi;
          gradient[off_fscale + i] += weight * scale_term;
          const std::size_t row = i * r;
          for (std::size_t k = 0; k < r; ++k) {
            const double ak = z[parents_[k]];
            gradient[off_flin + row + k] += weight * g_fi * (2.0 * std::tanh(0.5 * ak));
            gradient[off_fcond + row + k] += weight * scale_term * ak;
          }
        }
      }
    }
    finite(objective, "hierarchical transport objective");
    finite(gradient, "hierarchical transport objective gradient");
  }
};

struct TransportFitOptions {
  std::size_t rank = 8, direction_pairs = 16, objective_pairs = 16;
  std::size_t steps = 4, iterations_per_step = 30, history = 8, fit_budget = 8000, holdout_pairs = 32;
  std::size_t validation_budget = 0, start_attempts = 8;
  double tau = 0.5;
  bool accept_only_improved = true;
  bool enable_hierarchical = true;
  void validate(std::size_t dimension) const {
    require(dimension > 0 && rank <= 128, "transport rank exceeds implementation limit");
    require(direction_pairs > 0 && direction_pairs <= 64 && objective_pairs > 0 && objective_pairs <= 64,
            "transport Monte Carlo pairs must be in [1,64]");
    require(steps <= 32 && iterations_per_step <= 1000 && history > 0 && history <= 64,
            "invalid transport optimization budget");
    require(fit_budget > 0 && holdout_pairs > 0 && holdout_pairs <= 1024, "invalid transport budget");
    require(validation_budget == 0 || validation_budget <= 1048576, "invalid validation reserve");
    require(tau > 0, "transport tau must be positive");
  }
};

struct TransportFit {
  std::shared_ptr<const TransportMap> map;
  Vec z_start, q_start;
  std::vector<std::size_t> detected_parents;
  TransportEvidence affine_training, transport_training, affine_holdout, transport_holdout,
                    fallback_holdout, selected_audit;
  TransportComparison training_comparison, holdout_comparison;
  std::size_t rank = 0, steps = 0, iterations = 0, fit_evaluations = 0;
  bool accepted = false, fitting_budget_exhausted = false, diagonal_fallback = false;
  std::string selected_kind = "affine";
  std::string termination_reason = "not_started", fallback_reason;
  std::uint64_t direction_seed = 0, training_seed = 0, validation_seed = 0, audit_seed = 0, start_seed = 0;
};

namespace transport_detail {

struct DirectionAnalysis {
  std::vector<std::size_t> parents;
  std::vector<std::size_t> fibers;
  std::vector<Vec> residual_directions;
};

// Evaluate antithetic pairs once to obtain BOTH global scale-parent coordinates
// (via antithetic odd log-curvature correlation) and leading score-residual
// directions Q in O(d * pairs) operations.
inline DirectionAnalysis analyze_residuals(const Target& target, const Vec& mean,
    const LowRankBasis& basis, std::size_t requested_rank, std::size_t pairs,
    std::uint64_t seed, bool detect_parents) {
  DirectionAnalysis result;
  const auto d = mean.size();
  if (!requested_rank) return result;
  RNG random(seed);
  std::vector<Vec> bases;
  std::vector<Vec> odd_curv;
  std::vector<Vec> residuals;
  bases.reserve(pairs);
  odd_curv.reserve(pairs);
  residuals.reserve(2 * pairs);

  for (std::size_t p = 0; p < pairs; ++p) {
    Vec base(d);
    for (double& v : base) v = random.normal();
    Vec log_pos(d, 0), log_neg(d, 0), res_pos, res_neg;
    bool valid_pair = true;
    for (double sign : {1., -1.}) {
      try {
        Vec z = base;
        for (double& v : z) v *= sign;
        Vec q = basis.apply(z);
        for (std::size_t j = 0; j < d; ++j) q[j] += mean[j];
        double potential = 0;
        Vec gradient;
        target.evaluate(q, potential, gradient);
        finite(potential, "transport direction potential");
        finite(gradient, "transport direction score");
        Vec gz = basis.apply(std::move(gradient), true);
        for (std::size_t j = 0; j < d; ++j) {
          const double lj = std::log(std::hypot(z[j] * gz[j], 0.05));
          if (sign > 0) log_pos[j] = lj;
          else log_neg[j] = lj;
          gz[j] -= z[j];
        }
        if (sign > 0) res_pos = std::move(gz);
        else res_neg = std::move(gz);
      } catch (const NumericalError&) {
        valid_pair = false;
        break;
      }
    }
    if (!valid_pair) continue;
    Vec oc(d);
    for (std::size_t j = 0; j < d; ++j) oc[j] = 0.5 * (log_pos[j] - log_neg[j]);
    bases.push_back(std::move(base));
    odd_curv.push_back(std::move(oc));
    residuals.push_back(std::move(res_pos));
    residuals.push_back(std::move(res_neg));
  }
  if (residuals.empty()) return result;
  const std::size_t valid_pairs = bases.size();

  // 1. Forward-stepwise antithetic odd log-curvature parent detection: selects
  // scale parents one at a time and projects out each selected parent's latent
  // innovation so collinear fibers cannot be mistaken for duplicate parents.
  if (detect_parents && d >= 2 && valid_pairs >= 8) {
    const std::size_t max_parents = std::min<std::size_t>({requested_rank, 8, d - 1});
    std::vector<bool> chosen(d, false);
    std::vector<Vec> work_bases = bases;
    std::vector<Vec> work_curv = odd_curv;
    Vec initial_c_norm(d, 0);
    for (std::size_t p = 0; p < valid_pairs; ++p) {
      for (std::size_t j = 0; j < d; ++j) initial_c_norm[j] += odd_curv[p][j] * odd_curv[p][j];
    }
    for (std::size_t j = 0; j < d; ++j) initial_c_norm[j] = std::sqrt(initial_c_norm[j]);

    for (std::size_t step = 0; step < max_parents; ++step) {
      Vec z_norm(d, 0), c_norm(d, 0);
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
        if (!chosen[j] && c_norm[j] > 0.02 * std::sqrt(double(valid_pairs)) &&
            c_norm[j] > 0.50 * initial_c_norm[j]) {
          active_fibers.push_back(j);
        }
      }
      if (active_fibers.size() < 2) break;

      // Extract the leading shared odd-curvature mode across active fibers via a
      // valid_pairs x valid_pairs Gram eigendecomposition (selection-bias free).
      Vec c_gram(valid_pairs * valid_pairs, 0), c_evals, c_evecs;
      for (std::size_t p1 = 0; p1 < valid_pairs; ++p1) {
        for (std::size_t p2 = 0; p2 <= p1; ++p2) {
          double g_sum = 0;
          for (auto j : active_fibers) {
            g_sum += (work_curv[p1][j] / c_norm[j]) * (work_curv[p2][j] / c_norm[j]);
          }
          c_gram[p1 * valid_pairs + p2] = c_gram[p2 * valid_pairs + p1] = g_sum;
        }
      }
      pilot_detail::symmetric_eigen(std::move(c_gram), valid_pairs, c_evals, c_evecs);
      std::vector<std::size_t> eig_order(valid_pairs);
      for (std::size_t k = 0; k < valid_pairs; ++k) eig_order[k] = k;
      std::sort(eig_order.begin(), eig_order.end(), [&](std::size_t a, std::size_t b) {
        return c_evals[a] > c_evals[b];
      });
      const double top_eval = c_evals[eig_order[0]];
      if (!(top_eval > 1.5)) break;

      // Retain up to 4 shared curvature modes so multiple scale-parent blocks of
      // comparable size do not split each parent's projection across mixed modes.
      std::vector<Vec> sig_modes;
      for (std::size_t m = 0; m < std::min<std::size_t>(4, valid_pairs); ++m) {
        const std::size_t col = eig_order[m];
        const double thresh = (m == 0) ? 1.5 : std::max(1.8, 0.15 * top_eval);
        if (!(c_evals[col] > thresh)) break;
        Vec u(valid_pairs, 0);
        double nrm = 0;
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

      std::size_t best_s = d;
      double best_explained = 0;
      for (std::size_t s = 0; s < d; ++s) {
        if (chosen[s] || !(z_norm[s] > 0.25 * std::sqrt(double(valid_pairs)))) continue;
        double sub_r2 = 0;
        for (const auto& mode_u : sig_modes) {
          double m_dot = 0;
          for (std::size_t p = 0; p < valid_pairs; ++p)
            m_dot += (work_bases[p][s] / z_norm[s]) * mode_u[p];
          sub_r2 += m_dot * m_dot;
        }
        if (sub_r2 <= min_subspace_r2) continue;
        std::size_t children = 0;
        double explained = 0;
        for (auto j : active_fibers) {
          if (j == s) continue;
          double dot_val = 0;
          for (std::size_t p = 0; p < valid_pairs; ++p)
            dot_val += (work_bases[p][s] / z_norm[s]) * (work_curv[p][j] / c_norm[j]);
          const double r2 = dot_val * dot_val;
          explained += r2;
          if (r2 > 0.22) ++children;
        }
        if (children >= 2 && explained > best_explained) {
          best_s = s;
          best_explained = explained;
        }
      }
      if (best_s == d) break;

      result.parents.push_back(best_s);
      chosen[best_s] = true;
      Vec unit_p(valid_pairs);
      for (std::size_t p = 0; p < valid_pairs; ++p) unit_p[p] = work_bases[p][best_s] / z_norm[best_s];
      for (std::size_t j = 0; j < d; ++j) {
        double proj_b = 0, proj_c = 0;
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
      Vec final_c_norm(d, 0);
      for (std::size_t p = 0; p < valid_pairs; ++p) {
        for (std::size_t j = 0; j < d; ++j) final_c_norm[j] += work_curv[p][j] * work_curv[p][j];
      }
      for (std::size_t j = 0; j < d; ++j) {
        if (chosen[j]) continue;
        const double fc = std::sqrt(final_c_norm[j]);
        if (initial_c_norm[j] > 0.02 * std::sqrt(double(valid_pairs)) &&
            fc < 0.96 * initial_c_norm[j]) {
          result.fibers.push_back(j);
        }
      }
      if (result.fibers.size() < 2) {
        result.parents.clear();
        result.fibers.clear();
      }
    }
  }

  // 2. Leading orthonormal eigenvectors of score residuals (O(d * pairs^2)).
  const auto n = residuals.size();
  Vec gram(n * n), values, vectors;
  for (std::size_t i = 0; i < n; ++i)
    for (std::size_t j = 0; j <= i; ++j)
      gram[i * n + j] = gram[j * n + i] = pilot_detail::inner(residuals[i], residuals[j]) / n;
  pilot_detail::symmetric_eigen(std::move(gram), n, values, vectors);
  std::vector<std::size_t> order(n);
  std::iota(order.begin(), order.end(), 0);
  std::sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) { return values[a] > values[b]; });
  const double maximum = values[order.front()];
  if (maximum > 1e-16 * std::max<std::size_t>(1, d) && std::isfinite(maximum)) {
    for (std::size_t index : order) {
      if (result.residual_directions.size() >= requested_rank ||
          !(values[index] > 1e-12 * maximum) || !std::isfinite(values[index]))
        break;
      Vec direction(d, 0);
      for (std::size_t i = 0; i < n; ++i)
        for (std::size_t j = 0; j < d; ++j)
          direction[j] += residuals[i][j] * vectors[i * n + index];
      const double before = std::sqrt(pilot_detail::inner(direction, direction));
      for (int pass = 0; pass < 2; ++pass)
        for (const auto& existing : result.residual_directions) {
          const double coeff = dot(existing, direction);
          for (std::size_t j = 0; j < d; ++j) direction[j] -= coeff * existing[j];
        }
      const double norm = std::sqrt(pilot_detail::inner(direction, direction));
      if (!(norm > 1e-10 * before) || !std::isfinite(norm)) continue;
      for (double& v : direction) v /= norm;
      result.residual_directions.push_back(std::move(direction));
    }
  }
  return result;
}

template <typename MakeObjective>
inline void run_proximal_lbfgs(MakeObjective&& make_objective, Vec& values,
                               const TransportFitOptions& options, TransportFit& out) {
  for (std::size_t step = 0; step < options.steps; ++step) {
    const Vec previous = values;
    auto objective = make_objective(previous);
    Vec units(values.size(), 1);
    pilot_detail::Evaluation at;
    try {
      at = pilot_detail::evaluate(objective, values, units);
    } catch (const NumericalError&) {
      out.termination_reason = "initial_objective_nonfinite";
      break;
    }
    const double init_unpenalized_u = at.U;
    values = at.q;
    bool advanced = false;
    std::size_t tiny_streak = 0;
    variational_detail::InverseSecants inverse(values.size(), options.history);
    double radius = 1.0;
    for (std::size_t iteration = 0; iteration < options.iterations_per_step; ++iteration) {
      Vec direction = inverse.apply(at.g);
      for (double& v : direction) v = -v;
      if (!(pilot_detail::inner(at.g, direction) < 0)) {
        out.termination_reason = "non_descent_direction";
        break;
      }
      pilot_detail::Evaluation next;
      if (!pilot_detail::line_search(objective, units, at, direction, next, radius)) {
        out.termination_reason = "line_search_failed";
        break;
      }
      const double u_drop = at.U - next.U;
      Vec s(values.size()), y(values.size());
      for (std::size_t j = 0; j < values.size(); ++j) {
        s[j] = next.q[j] - at.q[j];
        y[j] = next.g[j] - at.g[j];
      }
      inverse.add(std::move(s), std::move(y));
      at = std::move(next);
      values = at.q;
      advanced = true;
      ++out.iterations;
      if (pilot_detail::inner(at.g, at.g) < 1e-6) {
        out.termination_reason = "gradient_tolerance";
        break;
      }
      if (iteration >= 3 && u_drop < 2.5e-4) {
        ++tiny_streak;
        if (tiny_streak >= 2) {
          out.termination_reason = "objective_stagnated";
          break;
        }
      } else {
        tiny_streak = 0;
      }
    }
    ++out.steps;
    if (!advanced && out.termination_reason != "gradient_tolerance") break;
    double step_disp_sq = 0.0;
    for (std::size_t j = 0; j < values.size(); ++j) {
      const double dv = values[j] - previous[j];
      step_disp_sq += dv * dv;
    }
    const double end_unpenalized_u = at.U - 0.5 * options.tau * step_disp_sq;
    if ((init_unpenalized_u - end_unpenalized_u) < 2.5e-3) {
      break;
    }
  }
}

inline std::shared_ptr<const LowRankBasis> decouple_parent_basis(
    const LowRankBasis& basis, const std::vector<bool>& is_parent) {
  const std::size_t d = basis.diagonal.size();
  const Vec marginal = basis.marginal_scales();
  Vec diag = basis.diagonal;
  for (std::size_t j = 0; j < d; ++j) {
    if (is_parent[j]) diag[j] = marginal[j];
  }
  std::vector<Vec> dirs;
  Vec mults;
  for (std::size_t k = 0; k < basis.directions.size(); ++k) {
    Vec v = basis.directions[k];
    for (std::size_t j = 0; j < d; ++j) {
      if (is_parent[j]) v[j] = 0.0;
    }
    for (int pass = 0; pass < 2; ++pass) {
      for (const auto& existing : dirs) {
        const double c = dot(existing, v);
        for (std::size_t j = 0; j < d; ++j) v[j] -= c * existing[j];
      }
    }
    const double norm = std::sqrt(pilot_detail::inner(v, v));
    if (norm > 0.25 && std::isfinite(norm)) {
      for (double& x : v) x /= norm;
      dirs.push_back(std::move(v));
      mults.push_back(basis.multipliers[k]);
    }
  }
  return std::make_shared<LowRankBasis>(std::move(diag), std::move(dirs), std::move(mults));
}

} // namespace transport_detail

inline TransportFit fit_transport(const Target& target, const Vec& mean,
    std::shared_ptr<const LowRankBasis> basis, RNG& random, TransportFitOptions options = {}) {
  options.validate(target.dimension());
  const std::size_t d = target.dimension();
  require(mean.size() == d && bool(basis), "transport reference dimension mismatch");
  variational_detail::BudgetTarget work(target, options.fit_budget);

  TransportFit out;
  out.direction_seed = random.seed64();
  out.training_seed = random.seed64();
  out.validation_seed = random.seed64();
  out.audit_seed = random.seed64();
  out.start_seed = random.seed64();

  transport_detail::DirectionAnalysis analysis;
  if (options.rank > 0) {
    try {
      PreparationPhaseScope selection(target, PreparationPhase::direction_selection);
      analysis = transport_detail::analyze_residuals(
          work, mean, *basis, std::min(options.rank, d), options.direction_pairs,
          out.direction_seed, options.enable_hierarchical);
    } catch (const variational_detail::BudgetExhausted&) {
      out.fitting_budget_exhausted = true;
      out.termination_reason = "direction_selection_budget_exhausted";
    }
  }

  auto affine = std::make_shared<LowRankTransport>(
      mean, basis, std::vector<Vec>{}, transport_detail::identity_parameters(0));
  std::shared_ptr<const TransportMap> candidate = affine;

  if (!out.fitting_budget_exhausted && !analysis.parents.empty() && !analysis.fibers.empty()) {
    out.detected_parents = analysis.parents;
    out.rank = analysis.parents.size();
    std::vector<bool> is_parent(d, false);
    for (auto idx : analysis.parents) is_parent[idx] = true;
    const std::vector<std::size_t>& fibers = analysis.fibers;
    auto hier_basis = transport_detail::decouple_parent_basis(*basis, is_parent);
    TransportFitOptions hier_opts = options;
    hier_opts.history = std::max<std::size_t>(options.history, 16);
    hier_opts.steps = std::max<std::size_t>(options.steps, 5);
    hier_opts.iterations_per_step = std::max<std::size_t>(options.iterations_per_step, 45);
    Vec values(transport_detail::hierarchical_parameter_count_mr(fibers.size(), out.rank), 0);
    out.termination_reason = "maximum_outer_steps";
    {
      PreparationPhaseScope fitting(target, PreparationPhase::nonlinear_fitting);
      try {
        transport_detail::run_proximal_lbfgs(
            [&](const Vec& prev) {
              return HierarchicalTransportObjective(work, mean, *hier_basis, analysis.parents, fibers,
                                                    prev, options.objective_pairs, out.training_seed,
                                                    options.tau);
            },
            values, hier_opts, out);
      } catch (const variational_detail::BudgetExhausted&) {
        out.fitting_budget_exhausted = true;
        out.termination_reason = "fitting_budget_exhausted";
      }
    }
    candidate = std::make_shared<HierarchicalTransport>(mean, hier_basis, analysis.parents, fibers, values);
  } else if (!out.fitting_budget_exhausted && !analysis.residual_directions.empty()) {
    out.rank = analysis.residual_directions.size();
    Vec values(transport_detail::parameter_count(out.rank), 0);
    out.termination_reason = "maximum_outer_steps";
    {
      PreparationPhaseScope fitting(target, PreparationPhase::nonlinear_fitting);
      try {
        transport_detail::run_proximal_lbfgs(
            [&](const Vec& prev) {
              return SharedCouplingTransportObjective(work, mean, *basis, analysis.residual_directions,
                                                      prev, options.objective_pairs, out.training_seed,
                                                      options.tau);
            },
            values, options, out);
      } catch (const variational_detail::BudgetExhausted&) {
        out.fitting_budget_exhausted = true;
        out.termination_reason = "fitting_budget_exhausted";
      }
    }
    candidate = std::make_shared<LowRankTransport>(mean, basis, analysis.residual_directions, values);
  } else if (!out.fitting_budget_exhausted) {
    out.termination_reason = "no_nonlinear_directions";
  }

  out.fit_evaluations = work.used;
  std::vector<double> affine_pairs, candidate_pairs;
  if (out.rank > 0) {
    PreparationPhaseScope fitting(target, PreparationPhase::nonlinear_fitting);
    out.affine_training = transport_evidence(target, *affine, options.objective_pairs,
                                             out.training_seed, &affine_pairs);
    out.transport_training = transport_evidence(target, *candidate, options.objective_pairs,
                                                out.training_seed, &candidate_pairs);
    out.training_comparison = paired_transport_comparison(affine_pairs, candidate_pairs);
  }
  affine_pairs.clear();
  candidate_pairs.clear();

  std::unique_ptr<variational_detail::BudgetTarget> validation_work;
  const Target* validation_target = &target;
  if (options.validation_budget) {
    validation_work = std::make_unique<variational_detail::BudgetTarget>(target, options.validation_budget);
    validation_target = validation_work.get();
  }
  bool affine_shrunk = false;
  {
    PreparationPhaseScope validation(target, PreparationPhase::validation);
    out.affine_holdout = transport_evidence(*validation_target, *affine, options.holdout_pairs,
                                            out.validation_seed, &affine_pairs);
    if (out.affine_holdout.invalid && d <= 128) {
      Vec msd = basis->marginal_scales();
      for (std::size_t j = 0; j < d; ++j) {
        for (int step = 0; step < 8; ++step) {
          bool ok = true;
          for (double sgn : {-3.5, 3.5}) {
            Vec probe = mean;
            probe[j] += sgn * msd[j];
            try {
              double u_p;
              Vec g_p;
              validation_target->evaluate(probe, u_p, g_p);
              finite(u_p, "affine holdout coordinate potential");
              finite(g_p, "affine holdout coordinate gradient");
            } catch (const variational_detail::BudgetExhausted&) {
              ok = true;
              break;
            } catch (const NumericalError&) {
              ok = false;
              break;
            }
          }
          if (ok) break;
          msd[j] *= 0.5;
          affine_shrunk = true;
        }
      }
      if (affine_shrunk) {
        basis = std::make_shared<LowRankBasis>(std::move(msd), std::vector<Vec>{}, Vec{});
        affine = std::make_shared<LowRankTransport>(
            mean, basis, std::vector<Vec>{}, transport_detail::identity_parameters(0));
        out.affine_holdout = transport_evidence(*validation_target, *affine, options.holdout_pairs,
                                                out.validation_seed, &affine_pairs);
      }
    }
    for (int shrink_step = 0; shrink_step < 6 && out.affine_holdout.invalid; ++shrink_step) {
      affine_shrunk = true;
      Vec shrunk_D = basis->diagonal;
      for (double& x : shrunk_D) x *= 0.5;
      basis = std::make_shared<LowRankBasis>(std::move(shrunk_D), basis->directions, basis->multipliers);
      affine = std::make_shared<LowRankTransport>(
          mean, basis, std::vector<Vec>{}, transport_detail::identity_parameters(0));
      out.affine_holdout = transport_evidence(*validation_target, *affine, options.holdout_pairs,
                                              out.validation_seed, &affine_pairs);
    }
    if (out.rank > 0) {
      out.transport_holdout = transport_evidence(*validation_target, *candidate, options.holdout_pairs,
                                                 out.validation_seed, &candidate_pairs);
      out.holdout_comparison = paired_transport_comparison(affine_pairs, candidate_pairs);
    }
  }

  const bool is_low_rank = candidate && std::string(candidate->kind()) == "low_rank";
  const double diag_sd_thresh = std::max(1.45, 0.071 * std::sqrt(static_cast<double>(d)));
  const bool affine_needs_diag_fallback =
      d >= 12 && (out.affine_holdout.invalid || out.affine_holdout.log_ratio_sd > diag_sd_thresh || affine_shrunk);
  bool improved = out.affine_holdout.invalid;
  const double min_gain = std::isfinite(out.holdout_comparison.mcse)
                              ? std::max(0.05, 1.5 * out.holdout_comparison.mcse)
                              : 0.05;
  if (!improved && out.transport_holdout.mean > out.affine_holdout.mean + min_gain) {
    improved = true;
    if (is_low_rank) {
      const double aff_rmax = std::max(6.0, out.affine_holdout.score_residual_max);
      const double aff_sd = std::max(1.2, out.affine_holdout.log_ratio_sd);
      if (out.transport_holdout.log_ratio_sd > 1.50 * aff_sd ||
          out.transport_holdout.score_residual_max > 2.00 * aff_rmax ||
          (d >= 8 && out.transport_holdout.log_ratio_sd > 1.50)) {
        improved = false;
        out.fallback_reason = "low_rank_conditioning_degraded";
      }
    } else {
      const double aff_rmax = std::max(12.0, out.affine_holdout.score_residual_max);
      const double aff_sd = std::max(1.5, out.affine_holdout.log_ratio_sd);
      // Accepting a hierarchical transport freezes its off-diagonal fiber basis and disables
      // transient metric adaptation, bypassing diagonal_fallback below. When the affine chart is
      // already in the diagonal_fallback regime, only accept the hierarchical map if it resolves
      // held-out conditioning below diag_sd_thresh.
      if (out.transport_holdout.log_ratio_sd > 1.35 * aff_sd ||
          out.transport_holdout.score_residual_max > 3.50 * aff_rmax ||
          (affine_needs_diag_fallback && out.transport_holdout.log_ratio_sd > diag_sd_thresh)) {
        improved = false;
        out.fallback_reason = "hierarchical_conditioning_degraded";
      }
    }
  }
  out.accepted = out.rank > 0 && !out.transport_holdout.invalid &&
                 (!options.accept_only_improved || improved);
  if (out.accepted) {
    out.map = std::move(candidate);
    out.selected_kind = out.map->kind();
    {
      PreparationPhaseScope audit(target, PreparationPhase::validation);
      out.selected_audit = transport_evidence(*validation_target, *out.map, options.holdout_pairs,
                                              out.audit_seed);
    }
    bool audit_bad_cond = false;
    if (!out.affine_holdout.invalid) {
      if (is_low_rank) {
        const double aff_rmax = std::max(6.0, out.affine_holdout.score_residual_max);
        const double aff_sd = std::max(1.2, out.affine_holdout.log_ratio_sd);
        audit_bad_cond = out.selected_audit.log_ratio_sd > 1.60 * aff_sd ||
                         out.selected_audit.score_residual_max > 2.20 * aff_rmax ||
                         (d >= 8 && out.selected_audit.log_ratio_sd > 1.60);
      } else {
        const double aff_rmax = std::max(12.0, out.affine_holdout.score_residual_max);
        const double aff_sd = std::max(1.5, out.affine_holdout.log_ratio_sd);
        audit_bad_cond = out.selected_audit.log_ratio_sd > 1.50 * aff_sd ||
                         out.selected_audit.score_residual_max > 4.00 * aff_rmax ||
                         (d >= 12 && out.selected_audit.log_ratio_sd > diag_sd_thresh);
      }
    } else if (!is_low_rank && d >= 12 && out.selected_audit.log_ratio_sd > diag_sd_thresh) {
      audit_bad_cond = true;
    }
    if (out.selected_audit.invalid || (options.accept_only_improved && audit_bad_cond)) {
      out.accepted = false;
      out.fallback_reason = out.selected_audit.invalid ? "nonlinear_final_audit_nonfinite"
                                                       : "nonlinear_audit_conditioning_degraded";
      out.map = affine;
      out.selected_kind = "affine";
    }
  }
  if (!out.accepted) {
    if (out.affine_holdout.invalid)
      throw NumericalError("transport preparation found no validated nonlinear or affine map");
    if (out.fallback_reason.empty()) {
      out.fallback_reason = out.rank ?
          (out.transport_holdout.invalid ? "nonlinear_validation_nonfinite" : "nonlinear_not_improved") :
          (out.fitting_budget_exhausted ? "direction_selection_budget_exhausted" : "no_nonlinear_directions");
    }
    // On strongly non-Gaussian or boundary-shrunk targets (log_ratio_sd > max(1.45, 0.071*sqrt(d))
    // or affine_shrunk, d >= 12) where hierarchical scale transport was not accepted, drop frozen
    // off-diagonal slice correlations and mark the frame for transient diagonal adaptation.
    if (d >= 12 && (out.affine_holdout.log_ratio_sd > diag_sd_thresh || affine_shrunk)) {
      if (basis->directions.empty()) {
        out.map = affine;
        out.selected_kind = "affine";
        out.selected_audit = out.affine_holdout;
        out.diagonal_fallback = true;
      } else {
        auto diag_basis = std::make_shared<LowRankBasis>(basis->marginal_scales(), std::vector<Vec>{}, Vec{});
        auto diag_affine = std::make_shared<LowRankTransport>(
            mean, diag_basis, std::vector<Vec>{}, transport_detail::identity_parameters(0));
        PreparationPhaseScope fallback(target, PreparationPhase::fallback_validation);
        auto diag_ev = transport_evidence(*validation_target, *diag_affine, options.holdout_pairs, out.audit_seed);
        for (int shrink_step = 0; shrink_step < 6 && diag_ev.invalid; ++shrink_step) {
          Vec shrunk_D = diag_basis->diagonal;
          for (double& x : shrunk_D) x *= 0.5;
          diag_basis = std::make_shared<LowRankBasis>(std::move(shrunk_D), std::vector<Vec>{}, Vec{});
          diag_affine = std::make_shared<LowRankTransport>(
              mean, diag_basis, std::vector<Vec>{}, transport_detail::identity_parameters(0));
          diag_ev = transport_evidence(*validation_target, *diag_affine, options.holdout_pairs, out.audit_seed);
        }
        if (!diag_ev.invalid) {
          out.map = diag_affine;
          out.selected_kind = "affine";
          out.fallback_holdout = diag_ev;
          out.selected_audit = diag_ev;
          out.diagonal_fallback = true;
        }
      }
    }
    if (!out.map) {
      out.map = affine;
      out.selected_kind = "affine";
      {
        PreparationPhaseScope fallback(target, PreparationPhase::fallback_validation);
        out.fallback_holdout = transport_evidence(*validation_target, *out.map, options.holdout_pairs,
                                                  out.audit_seed);
      }
      if (out.fallback_holdout.invalid)
        throw NumericalError("transport affine fallback failed independent validation");
      out.selected_audit = out.fallback_holdout;
    }
  }

  RNG start_random(out.start_seed);
  bool valid_start = false;
  PreparationPhaseScope generation(target, PreparationPhase::start_generation);
  for (std::size_t attempt = 0; attempt < options.start_attempts && !valid_start; ++attempt) {
    out.z_start.resize(d);
    for (double& v : out.z_start) v = start_random.normal();
    try {
      out.q_start = out.map->forward(out.z_start);
      double potential = 0;
      Vec gradient;
      target.evaluate(out.q_start, potential, gradient);
      finite(potential, "transport starting potential");
      finite(gradient, "transport starting gradient");
      require(gradient.size() == d, "transport starting gradient dimension mismatch");
      valid_start = true;
    } catch (const NumericalError&) {}
  }
  if (!valid_start)
    throw NumericalError("transport could not generate a finite starting point");
  return out;
}

struct TransportPilot {
  VariationalPilot affine;
  TransportFit nonlinear;
  PreparationLedger work;
};

inline TransportPilot transport_pilot(const Target& target, const Vec& initial, const Vec& units,
    RNG& random, TransportFitOptions transport_options = {}, std::size_t pilot_iterations = 300,
    std::size_t pilot_history = 8, std::size_t pilot_pairs = 8, std::size_t pilot_refinements = 400,
    std::size_t pilot_paths = 2, std::size_t pilot_fit_budget = 8000, std::size_t pilot_rank = 24,
    std::size_t pilot_probes = 8, bool preserve_basin = true) {
  PreparationLedgerTarget measured(target);
  TransportPilot out;
  out.affine = variational_pilot(measured, initial, units, random, pilot_iterations, pilot_history,
                                 pilot_pairs, pilot_refinements, pilot_paths, pilot_fit_budget,
                                 pilot_rank, pilot_probes, false, preserve_basin);
  out.nonlinear = fit_transport(measured, out.affine.mean, out.affine.basis, random, transport_options);
  out.work = measured.ledger;
  return out;
}

} // namespace weftmc
