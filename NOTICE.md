# Sources and licenses

WeftMC is distributed under the BSD 3-Clause License in [LICENSE](LICENSE).

The PSIS Pareto $\hat k$ tail estimator in [src/weftmc/psis.py](src/weftmc/psis.py) implements the empirical Bayes Generalized Pareto Distribution estimator of Zhang and Stephens (2009, *Technometrics* 51(3):316–325) with the prior shrinkage and quantile smoothing of Vehtari, Simpson, Gelman, Yao, and Gabry (2024, *Journal of Machine Learning Research* 25(72):1–58).

The benchmark Stan programs, data, reference posterior draws, and Lotka–Volterra test fixture come from PosteriorDB revision `5545a1dd07ae297c36edecbcd82aa49097b4c385`, licensed under BSD-3-Clause in [licenses/PosteriorDB-BSD3.txt](licenses/PosteriorDB-BSD3.txt). [PosteriorDB revision](https://github.com/stan-dev/posteriordb/tree/5545a1dd07ae297c36edecbcd82aa49097b4c385)
