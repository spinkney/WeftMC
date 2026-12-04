parameters { real q; vector[7] x; }
model { q ~ normal(0, 3); x ~ normal(0, exp(0.5*q)); }
