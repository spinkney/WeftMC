functions {
  vector SIR(real t, vector y, array[] real theta) {
    real S     = y[1];
    real I     = y[2];
    real R     = y[3];

    real beta  = theta[1];
    real gamma = theta[2];

    vector[3] dydt;

    dydt[1] = -beta * S * I;
    dydt[2] =  beta * S * I - gamma * I;
    dydt[3] =  gamma * I;

    return dydt;
  }
}

data {
  int<lower=1> n_obs;   // number of observation times
  int<lower=1> n_pop;   // total population size
  array[n_obs] int y;   // observed infected counts
  real t0;              // initial time (e.g. 0)
  array[n_obs] real ts; // times at which y was observed
}

transformed data {
  // Exponential-growth anchor (t_ref, i_ref) prior to peak depletion:
  int k_peak = 1;
  for (i in 2:n_obs) {
    if (y[i] > y[k_peak]) k_peak = i;
  }
  real w_sum = 0.0;
  real wt_sum = 0.0;
  real wy_sum = 0.0;
  for (i in 1:k_peak) {
    real w = y[i] + 0.5;
    w_sum += w;
    wt_sum += w * ts[i];
    wy_sum += w * y[i];
  }
  real t_ref = wt_sum / w_sum;
  real dt_ref = t_ref - t0;
  real i_ref = fmin(0.5, fmax(1.0 / n_pop, (wy_sum / w_sum) / n_pop));
  real logit_i_ref = logit(i_ref);
}

parameters {
  real u_r;     // softplus net growth rate: r = log1p_exp(u_r) = beta - gamma > 0
  real u_gamma; // softplus recovery rate:   gamma = log1p_exp(u_gamma) > 0
  real z_I_ref; // log-odds offset of infected fraction anchored at t_ref
}

transformed parameters {
  real r     = log1p_exp(u_r);
  real gamma = log1p_exp(u_gamma);
  real beta  = gamma + r;
  array[2] real theta = {beta, gamma};

  real u_I0 = logit_i_ref + z_I_ref - r * dt_ref;
  real I0   = inv_logit(u_I0);
  real S0   = 1.0 - I0;

  vector[3] y_init = [S0, I0, 0.0]';
  array[n_obs] vector[3] y_hat = ode_rk45(SIR, y_init, t0, ts, theta);
  array[n_obs] real lambda;

  for (i in 1:n_obs)
    lambda[i] = y_hat[i, 2] * n_pop;
}

model {
  theta ~ lognormal(0, 1);
  // Exact Jacobian for (u_r, u_gamma, z_I_ref) -> (beta, gamma, S0):
  target += log_inv_logit(u_r) + log_inv_logit(u_gamma);
  target += beta_lpdf(S0 | 1, 1) + log_inv_logit(u_I0) + log1m_inv_logit(u_I0);
  y ~ poisson(lambda);
}

generated quantities {
  real R_0 = beta / gamma;
}
