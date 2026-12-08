// Collatz total stopping times as first-passage times, centered hierarchy.
//
// Shortcut map T(n) = n/2 (n even), (3n+1)/2 (n odd); t(n) = min{k : T^k(n) = 1}.
// If parities behave like fair coin flips, log T^k(n) is a random walk with drift -mu and
// variance v per step, so t(n) is the first time a walk started at a = log n reaches 0:
//   p(t | a, mu, v) = a / sqrt(2 pi v t^3) * exp(-(a - mu t)^2 / (2 v t))
// (inverse Gaussian with mean a/mu and shape a^2/v). The heuristic predicts mu = log(4/3)/2 and
// v = (log 3)^2/4 at every scale, so both hierarchical scales sit near zero and the centered
// hierarchy below is a funnel whose block likelihood precisions span 1e3 to 4e4.
data {
  int<lower=1> N;
  int<lower=1> B;                              // bit-length blocks
  array[N] int<lower=1, upper=B> block;
  vector<lower=0>[N] a;                        // log n
  vector<lower=0>[N] t;                        // total stopping time
}
parameters {
  real log_mu_bar;
  real log_v_bar;
  real<lower=0> tau_mu;
  real<lower=0> tau_v;
  vector[B] log_mu;
  vector[B] log_v;
}
model {
  log_mu_bar ~ normal(-2, 1);
  log_v_bar ~ normal(-1, 1);
  tau_mu ~ normal(0, 0.5);
  tau_v ~ normal(0, 0.5);
  log_mu ~ normal(log_mu_bar, tau_mu);
  log_v ~ normal(log_v_bar, tau_v);
  {
    vector[N] mu_i = exp(log_mu[block]);
    vector[N] lv_i = log_v[block];
    // inverse Gaussian log density up to terms free of parameters
    target += -0.5 * sum(lv_i) - 0.5 * sum(square(a - mu_i .* t) ./ t .* exp(-lv_i));
  }
}
