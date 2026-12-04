data {
  int<lower=2> D;
  int<lower=1, upper=D> parent_idx;
}
parameters {
  vector[D] theta;
}
model {
  real y = theta[parent_idx];
  y ~ normal(0, 3);
  for (j in 1:D) {
    if (j != parent_idx) {
      theta[j] ~ normal(0, exp(0.5 * y));
    }
  }
}
