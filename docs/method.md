# The WeftMC sampler

WeftMC runs per-chain variational inference and triangular coordinate transport before drawing unweighted Markov chain samples. Each chain fits its own variational chart from its supplied starting state without sharing optimization paths, covariance factors, or proposal centers across chains. A Pareto-smoothed importance sampling (PSIS) tail check then chooses between per-chain multiple-try independence Metropolis and streaming NUTS in the transported coordinates.

## Target interface and random streams

Let $q \in \mathbb R^d$ denote unconstrained model parameters with unnormalized log posterior density $\ell(q)$ and score $\nabla_q \ell(q)$. For compiled Stan models accessed through BridgeStan, $\ell(q)$ includes the log absolute Jacobian determinant of Stan's parameter constraints, and WeftMC checks at the chain starts whether value-only and autodiff evaluations match so ODE and algebraic solver targets stay on a consistent floating-point path. Custom Python targets implement `evaluate(points, *, score=False, strict=True)` and must return identical additive constants whether `score` is `False` or `True`. [Bridge and callback interface](../src/weftmc/bridge.py) · [Sampler](../src/weftmc/sampler.py)

From the root integer `seed`, `numpy.random.SeedSequence(seed).spawn(chains)` assigns an independent child stream to each chain. Every chain derives separate 64-bit seeds for variational preparation, PSIS gating, and Markov transitions from its own child stream. Because chains never pool states or fit a shared multi-mode mixture, separated starts on a disconnected multimodal target remain in their respective basins when local transitions cannot cross the barrier, allowing rank-normalized $\widehat R$ across chains to detect non-mixing.

## Per-chain variational pilot

In C++17 (`weftmc::variational_pilot`), WeftMC minimizes the potential $U(q) = -\ell(q)$ and refines a Gaussian approximation $\mathcal N(m, B_0 B_0^\top)$ in unconstrained coordinates. [Variational pilot](../native/include/weftmc/variational_pilot.hpp)

1. **Pathfinder-style inverse-secant scouts.** Starting at the chain's supplied state $q_0$, two scouts (`k = 0` refining scales directly around $q_0$ and `k = 1` running L-BFGS on $U(q)$ with history $\min(\max(d, 8), 48)$ across up to 60% of the per-path evaluation budget before scale refinement) generate candidate Gaussian approximations along the optimization trajectory using a limited-memory inverse-BFGS factor (`InverseSecants`). If an inverse-secant step fails to descend or stalls during line search, the optimizer resets its secant history and retries along the steepest-descent direction. Setting `preserve_basin = true` keeps both primary scouts anchored to $q_0$ rather than restarting at the origin; an origin scout runs only if every basin-preserving scout fails. When unconstrained coordinates hit implicit domain boundaries (`NaN` or `inf` log density), coordinate-wise boundary probing shrinks only the offending coordinate scales rather than discarding the path or shrinking interior coordinates uniformly. Early exit on near-zero log-ratio variance additionally checks $\lvert \mathrm{ELBO} \rvert < 10^9$ and whitened gradient norm $< 10^{-3}$ so floating-point precision loss at large initial potentials ($U \gtrsim 10^{16}$) cannot mimic an exact Gaussian fit.
2. **Low-rank plus diagonal covariance factor.** At the selected candidate mean, centered finite-difference Hessian-vector products (`matrix_free_basis`, $O(d \cdot r)$ operations with $r = \min(\max(d, 24), 72)$ and dense Cholesky up to $d \le 96$) form an invertible operator

$$
B_0 = D\bigl(I_d + Q\,\mathrm{diag}(\beta - 1) Q^\top\bigr),
$$

   where $D$ is positive diagonal and $Q \in \mathbb R^{d \times r}$ has orthonormal columns. Applying $B_0$, $B_0^\top$, $B_0^{-1}$, and $B_0^{-T}$ takes $O(d \cdot r)$ time without allocating a $d \times d$ matrix.
3. **Reparameterized Gaussian reverse-KL refinement.** Starting from the checkpoint with highest Monte Carlo ELBO on antithetic normal pairs, L-BFGS optimizes the reparameterized Gaussian reverse-KL objective (`GaussianObjective`) over the $2d$ location shifts and diagonal log-scales (`residual_factor`), followed by a held-out ELBO comparison against the pre-refinement checkpoint.

## Triangular coordinate transport

When `transport="auto"` (the default), `weftmc::fit_transport` fits a nonlinear triangular bijection $q = T(z) = m + B_0 u(z)$ on top of the affine variational reference $m + B_0 z$. [Transport maps and objectives](../native/include/weftmc/transport.hpp)

To keep extreme hierarchical necks representable while bounding numerical overflow, conditional log-scales pass through a linear-core saturating map

$$
\ell(\mathrm{raw}) = B \tanh(\mathrm{raw} / B), \qquad B = 12,
$$

which is linear near zero ($\ell'(0) = 1$) and spans $\pm 12$ natural log units ($e^{\pm 12} \approx [6.1 \times 10^{-6}, 1.6 \times 10^5]$).

### Antithetic odd log-curvature parent detection

Before choosing the nonlinear family, `analyze_residuals` evaluates 24 antithetic standard normal pairs $\pm e^{(p)}$ through $q^\pm = m + B_0(\pm e^{(p)})$ and pulls the potential gradients back to $g_z^\pm = B_0^\top \nabla U(q^\pm)$. For each coordinate $j$ and pair $p$, it forms the smoothed odd log-curvature difference

$$
d_{p,j} = \frac{1}{2}\Bigl(\log\sqrt{(e^{(p)}_{j} g_{z,j}^+)^2 + 0.05^2} - \log\sqrt{((-e^{(p)}_{j}) g_{z,j}^-)^2 + 0.05^2}\Bigr).
$$

For a hierarchical normal conditional $x_j \mid y \sim \mathcal N(0, e^{\alpha y})$, the coordinatewise product in whitened coordinates satisfies $\lvert e_j g_{z,j} \rvert \propto e_j^2 e^{-\alpha B_{0,yy} e_y}$, while the $0.05$ quadrature offset prevents logarithmic singularities when $g_{z,j}^\pm$ crosses zero. Subtracting the negative pair from the positive pair cancels $\log(e_j^2)$ and leaves $-\alpha B_{0,yy} e_y$. Forward-stepwise Gram-Schmidt residualization extracts up to four significant eigenvectors of the $24 \times 24$ active-fiber odd-curvature Gram matrix (`symmetric_eigen`) so multiple scale-parent blocks of comparable size do not split each parent's projection across mixed modes. Candidate coordinates $s$ must exceed a dimension-adjusted subspace $R^2$ threshold ($\min\lbrace 0.88, R^2_0 + 0.04\log(\max(d, 64)/64)\rbrace$ with $R^2_0 = 0.55$ for one active mode and $0.65$ for multiple modes) across at least two children, taking 48 gradient evaluations at any dimension $d$ with $O(d)$ memory and compute.

### Hierarchical and subspace transport families

- **Hierarchical transport (`HierarchicalTransport`).** When `analyze_residuals` detects $r \ge 1$ scale parents ($r \le 8$) and $m \ge 2$ modulated fiber children, it partitions the $d$ coordinates into scale parents $P$, modulated fibers $F$, and unmodulated bystanders $B = \lbrace 1, \dots, d \rbrace \setminus (P \cup F)$, and decouples $P$ from $F \cup B$ in the affine low-rank factor $B_0$ (`decouple_parent_basis`). Parents form a lower-triangular shear/scale block, bystanders pass through unchanged ($u_b = z_b$, retaining their $B_0$ covariance with $F$), and fibers follow a bounded posterior-shrinkage location curve and conditional log-scale:

$$
u_{p_k} = a_k(z_{p_{<k}}) + e^{\ell_k(z_{p_{<k}})} z_{p_k}, \qquad u_{f_i} = b_i + \sum_{k=1}^r 2 c_{i,k}\tanh\Bigl(\tfrac{1}{2} z_{p_k}\Bigr) + e^{\eta_i(z_p)} z_{f_i}.
$$

  Forward evaluation, exact analytical inversion, $\log\lvert \det J_T(z) \rvert$, Jacobian transpose pullback, and $\nabla_z \log\lvert \det J_T(z) \rvert$ all run in $O(d \cdot r)$ operations. `HierarchicalTransportObjective` evaluates 4-point parent/fiber antithetic blocks with variance-normalized midpoint normal quantiles on the primary parent (cancelling conditional fiber location variance to zero at every parent stratum), combined with parameter-space proximal damping across outer L-BFGS steps and dimension-scaled empirical-Bayes shrinkage on per-fiber scale deviations $(\ell_{0,i} - \bar\ell_0, \gamma_{i,k} - \bar\gamma_k)$.
- **Low-rank subspace transport (`LowRankTransport`).** When no global scale parent is detected, the leading $r \le 8$ orthonormal eigenvectors $Q_{\mathrm{res}}$ of the empirical score-residual Gram matrix define a lower-triangular quadratic-shear and conditional-scale map inside $\mathrm{span}(Q_{\mathrm{res}})$ (with conditional log-scales bounded by $\pm 3.5$ and quadratic shears bounded by $\pm 25$), leaving the orthogonal complement unchanged:

$$
u(z) = z + Q_{\mathrm{res}}\bigl(f(Q_{\mathrm{res}}^\top z) - Q_{\mathrm{res}}^\top z\bigr).
$$
- **Held-out validation, conditioning gate, and diagonal fallback.** The fitted nonlinear map is compared against the affine map ($u(z) = z$) on independent antithetic holdout pairs. WeftMC retains the nonlinear map only when every holdout evaluation is finite, paired held-out reverse-KL gain exceeds $\max(0.05, 1.5\,\text{MCSE})$, and neither held-out log-ratio standard deviation nor maximum whitened score residual degrades beyond family-specific conditioning bounds; an independent audit batch checks these conditions again before selection. When nonlinear transport is declined on a target with $d \ge 12$ and affine held-out log-ratio standard deviation above $\max(1.45, 0.071\sqrt{d})$ (or after boundary backoff), WeftMC replaces frozen off-diagonal low-rank directions with `B_0.marginal_scales()` (`diagonal_fallback = true`) so position-dependent hierarchical slopes do not pinch trajectories away from the pilot point.

## PSIS Pareto $\hat k$ proposal gate and Markov kernels

With a chain's frozen transport $T_c$ in place, the transformed log posterior on $\mathbb R^d$ is

$$
\ell_{T_c}(z) = \ell(T_c(z)) + \log\lvert \det J_{T_c}(z) \rvert.
$$

To guard against thin Gaussian tails when using $T_c$ as a global proposal, WeftMC pairs $T_c$ with the heavy-tailed latent mixture

$$
g(z) = 0.93\,\mathcal N(z \mid 0, I_d) + 0.07\,t_{\nu=6}(z \mid 0, 1.25^2 I_d).
$$

When `kernel="auto"`, each chain draws $M = 1{,}024$ independent points $z^{(s)} \sim g$, evaluates $\log w^{(s)} = \ell_{T_c}(z^{(s)}) - \log g(z^{(s)})$, and fits a Generalized Pareto Distribution to the largest $M_{\mathrm{tail}} = \min(\lfloor M/5 \rfloor, \lceil 3\sqrt{M} \rceil) = 96$ importance ratios using the empirical Bayes grid estimator of [Zhang and Stephens (2009)](https://doi.org/10.1198/TECH.2009.08017) and the weakly informative prior shrinkage of [Vehtari et al. (2024)](https://jmlr.org/papers/v25/19-556.html). [PSIS implementation](../src/weftmc/psis.py)

WeftMC selects per-chain multiple-try Metropolis (`variational_mtm`) only when every chain satisfies

$$
\hat k_c < 0.5 \qquad\text{and}\qquad \frac{\widehat{\mathrm{ESS}}_{\mathrm{PSIS}, c}}{M} \ge 0.50,
$$

with zero `NaN` or $+\infty$ evaluations among the $M$ draws. Otherwise, every chain runs `nuts`.

### Per-chain multiple-try independence Metropolis (`variational_mtm`)

When the PSIS gate certifies finite-variance importance weights across all chains, chain $c$ runs independent multiple-try Metropolis ([Liu, Liang and Wong, 2000](https://doi.org/10.1080/01621459.2000.10473908)) in latent coordinates using its own map $T_c$, with $K = 1$ candidate per step when $\min_{c} \widehat{\mathrm{ESS}}/M \ge 0.80$ and $K = 4$ otherwise. On each step, $K$ candidates $z_1, \dots, z_K \sim g$ receive log weights $r_k = \ell_{T_c}(z_k) - \log g(z_k)$, one candidate $z_{k^{\ast}}$ is chosen via Gumbel-max categorical sampling proportional to $\exp(r_k)$, and the move from current latent state $z$ (with log weight $r_0$) to $z_{k^{\ast}}$ is accepted with probability

$$
\alpha = \min\Bigl(1,\; \frac{\exp(r_{k^{\ast}}) + \sum_{k \ne k^{\ast}} \exp(r_k)}{\exp(r_0) + \sum_{k \ne k^{\ast}} \exp(r_k)}\Bigr).
$$

Accepted and rejected transitions are mapped back to unconstrained coordinates $q = T_c(z)$ with unit weights. Default warmup discards 128 transitions.

The gate sees $M = 1{,}024$ draws from $g$ and a production run draws tens of thousands, 7% of them from the Student-t component of $g$, so a proposal that passed the gate can still land where the target is zero or cannot be evaluated: an overflow many scales out in a tail, or an exception from the model. Such a candidate gets $r_k = -\infty$. It is never chosen and drops out of both sums in $\alpha$, so the chain remains exact for the target on the set where the target can be evaluated, which is how Stan treats a rejected proposal. The run records these as `rejected_proposals` out of `proposals`, `SampleResult.health()` returns the count, and a `WeftDiagnosticWarning` is raised when they exceed 0.1% of all proposals, more than the gate is sized to exclude. A log density of $+\infty$ stops the run, since an unbounded density cannot be given zero weight. To tell the cases apart, the native latent evaluators return $-\infty$ or $+\infty$ when the target returns that value without an error and `NaN` for a failed evaluation (an exception, a `NaN`, a non-finite transported point). The PSIS gate and the variational fit read all three as `NaN`, as before, so the gate still routes to `nuts` on any of them.

### Progressive and streaming NUTS (`nuts`)

When any chain has $`\hat k_{c} \ge 0.5`$, $`\widehat{\mathrm{ESS}}_{\mathrm{PSIS}, c}/M < 0.50`$, or domain failures under $`g`$, WeftMC hands each chain's `TransportedTarget` ($`U_{T_c}(z) = -\ell(T_c(z)) - \log\lvert \det J_{T_c}(z) \rvert`$) directly to its C++17 trajectory NUTS engine (`WarmupSampler` with `Method::endpoint`, `max_depth = 8` for $`d < 8`$ and `10` for $`d \ge 8`$, `min_size = 8`, and retained `step_jitter = 0.2`). For $`d \le 4{,}096`$, `nuts` runs zero-damping ballistic velocity Verlet (`gamma = 0.0`) on explicit dyadic trees with Stan-style biased progressive index selection (`Selection::progressive`); for $`d > 4{,}096`$, it switches to `TreeStorage::streaming` with `Selection::categorical` and BAOAB damping `gamma = 0.5` so live frontier memory stays $`O(d \log M)`$. [Native kernel wrapper](../native/weft_kernel.cpp) · [Trajectory core](../native/include/weftmc/core.hpp) · [Warmup adaptation](../native/include/weftmc/adaptation.hpp)

Because $T_c$ already incorporates the chain's variational location, covariance factor, and transport, `WarmupSampler` runs with `local_pilot = false` (and starts from $z_{\text{start}}$ whenever the user start lies outside $4\sqrt{\max(d, 4)}$ latent units or exceeds $U_{T_c}(z_{\text{start}})$ by more than $25 + 2d$ nats). During warmup (default 500 transitions), `WarmupSampler` estimates a Krylov step-size guard on correlated charts, adapts step size toward 0.90 survival-weighted energy fidelity via dual averaging, adapts a residual diagonal metric in $z$ space across windowed checkpoints (allowing early transient metric updates on `diagonal_fallback` charts), and checks window drift before freezing the kernel with up to two recovery windows. Retained latent states map back through $T_c(z)$ to physical unconstrained draws.

## Structural diagnostics and Reparameterization Advisor

Calling `fit_vi` or `diagnose` constructs a `PosteriorInsights` report from the fitted low-rank plus diagonal factor $B_0$, marginal and conditional scales $(\sigma_{\text{marg}, j}, \sigma_{\text{cond}, j})$, coordinatewise Gaussian and post-transport score residuals, and proposal draws. [Reparameterization Advisor walkthrough](advisor.md) · [Insights implementation](../src/weftmc/insights.py)

1. **Sum-to-zero and covariate-centering ridges (`s2z_ridges`).** Using $O(d \cdot r)$ matrix-vector products with $B_0$ and $B_0^{-1}$, WeftMC evaluates marginal and conditional correlations between high-inflation scalar anchors ($\rho_j = \sigma_{\mathrm{marg}, j} / \sigma_{\mathrm{cond}, j} > 4$) and multi-parameter block sums $B_0^\top \mathbf 1_g$, as well as elementwise correlations between equal-length intercept and slope blocks induced by uncentered covariates.
2. **Hierarchical partial-centering weights (`centering_weights`).** For Gaussian random-effect blocks with prior scale $\sigma_{\mathrm{prior}, i}$ (excluding bounded or log-constrained rate/scale blocks), WeftMC estimates

$$
\lambda_g = \mathrm{clip}\Bigl(1 - \mathrm{med}_{i \in g}\frac{\sigma_{\mathrm{cond}, i}^2}{\sigma_{\mathrm{prior}, i}^2},\; 0,\; 1\Bigr),
$$

   recommending non-centered ($\lambda_g < 0.20$), partially centered ($0.20 \le \lambda_g \le 0.80$), or centered / `sum_to_zero_vector` ($\lambda_g > 0.80$) parameterizations. Unless `prior_scales` is passed, $\sigma_{\mathrm{prior}, i}$ is read from the block's sampling statement in the Stan program: a numeric literal as written, a scalar scale parameter $\tau$ as $\mathrm{E}_q[\tau^{-2}]^{-1/2}$ under its variational marginal, `std_normal()` as 1. Without a Stan source it is assumed to be 1. The median over $i$ is the right summary only when the effects carry similar information; a block in which one weight would leave some effect's conditional scale off by a factor of two at the upper end of $\tau$ is marked `heterogeneous` and rewritten with one weight per effect. See [advisor.md](advisor.md) for the rule and the fields each entry reports.
3. **Funnel scale-parent couplings (`funnel_couplings`).** Reports any scale parent $p$ and modulated fiber blocks detected by the 48-evaluation antithetic odd log-curvature test, together with mean/maximum $R^2$ and log-scale slope sign.
4. **Nonlinear link and boundary lever-arm couplings (`nonlinear_couplings`).** On compiled BridgeStan models, `probe_stan_constraints` evaluates `param_constrain` at $`z \in \{\mathbf 0, +\mathbf 1, -\mathbf 1, +2\mathbf 1\}`$ with `include_tp=False, include_gq=False` (avoiding `transformed parameters` and ODE solvers) to classify each 1-to-1 coordinate algebraically as `identity`, `affine`, `exp_lower` ($`a + e^z`$), `exp_upper` ($`b - e^z`$), or `logit_bounded` ($`a + (b - a)\mathrm{logit}^{-1}(z)`$):
   - **Positive difference-rate ridges (`difference_rate_softplus`).** When two `<lower=0>` rate coordinates $`(\theta_1, \theta_2) = (e^{z_1}, e^{z_2})`$ (excluding scale and initial-state blocks) show large unconstrained score residuals ($`\max_{k} \mathrm{res}_k \ge 25`$) with $`\hat k \ge 0.5`$ or post-transport residual $`\ge 1`$, and either positive conditional partial correlation ($`p_{12 \mid \mathrm{rest}} \ge 0.15`$ along $`\theta_1 - \theta_2 = r`$) or strong coupling to a boundary-pinned compartment fraction, WeftMC recommends parameterizing `log1p_exp` softplus links $`r = \theta_1 - \theta_2 = \log(1 + e^{u_r})`$ and $`\theta_2 = \log(1 + e^{u_\gamma})`$ with $`\theta_1 = \theta_2 + r`$ (`target += log_inv_logit(u_r) + log_inv_logit(u_gamma)`). For $`u_r > 0`$, $`\log(1 + e^{u_r})`$ grows linearly rather than exponentially, removing the double exponential $`\exp(t e^{z_r})`$ in exponential-growth forward models.
   - **Boundary-pinned logit states and rising-phase lever arms (`boundary_lever_arm`, `boundary_logit_offset`).** When a `logit_bounded` coordinate $S_0$ sits far from its midpoint origin ($\lvert m_j \rvert \ge 3.5$ and $\lvert m_j \rvert / \sigma_{\mathrm{marg}, j} \ge 6$), default initialization at $z_j = 0$ starts at the midpoint $(a + b)/2$ while logistic saturation flattens gradients near the active bound. If the small-fraction log-odds $u_{I_0} = -\mathrm{sign}(m_j) q_j$ also correlates negatively with an active growth rate $r$ ($\mathrm{Corr}(u_{I_0}, r) \le -0.50$), WeftMC estimates the observation lever arm

$$
\widehat{\Delta t}_{\mathrm{ref}} = -\frac{\mathrm{Cov}(u_{I_0}, r)}{\mathrm{Var}(r)} > 0
$$

     and recommends anchoring the log-odds at a count-weighted rising-phase reference time $t_{\mathrm{ref}}$ in `transformed data` and pulling back to $t_0$ via $u_{I_0} = \mathrm{logit}(i_{\mathrm{ref}}) + z_{I,\mathrm{ref}} - r(t_{\mathrm{ref}} - t_0)$ with exact logistic Jacobian `target += log_inv_logit(u_I0) + log1m_inv_logit(u_I0)`.
