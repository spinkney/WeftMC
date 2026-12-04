parameters { simplex[5] p; }
model { p ~ dirichlet([2, 3, 4, 5, 6]'); }
