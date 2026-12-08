"""Automatic posterior-preserving Stan source reparameterization."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import math
from pathlib import Path
import re

from .insights import PosteriorInsights
from .stan_io import split_stan_blocks, strip_stan_comments


@dataclass(frozen=True)
class AppliedReparameterization:
    """Record of one automatic transformation applied to a Stan program."""

    kind: str
    target_params: tuple[str, ...]
    new_params: tuple[str, ...]
    description: str


@dataclass(frozen=True)
class StanReparamResult:
    """Reparameterized Stan source code and transformation manifest."""

    stan_code: str
    original_code: str
    applied: tuple[AppliedReparameterization, ...]
    output_path: Path | None = None

    @property
    def changed(self) -> bool:
        return len(self.applied) > 0

    def summary(self) -> str:
        if not self.applied:
            return "StanReparamResult: no automatic reparameterizations matched."
        lines = [f"StanReparamResult: applied {len(self.applied)} transformation(s):"]
        for item in self.applied:
            lines.append(
                f"  - [{item.kind}] {', '.join(item.target_params)} -> {', '.join(item.new_params)}: {item.description}"
            )
        if self.output_path is not None:
            lines.append(f"  Saved to: {self.output_path}")
        return "\n".join(lines)


@dataclass
class _ParamDecl:
    raw: str
    type_kw: str
    constraint: str
    size_expr: str
    array_size: str
    name: str


_PARAM_DECL_RE = re.compile(
    r"^\s*(?:array\s*\[\s*(?P<arr>[^\]]+)\s*\]\s+)?"
    r"(?P<type>real|vector|row_vector|simplex|sum_to_zero_vector|unit_vector|ordered|positive_ordered)"
    r"(?:\s*<(?P<con>[^>;]+)>)?\s*"
    r"(?:\[\s*(?P<sz>[^\]]+)\s*\])?\s*"
    r"(?P<name>[A-Za-z_]\w*)\s*;\s*$"
)


def _parse_param_decls(params_body: str) -> list[_ParamDecl | str]:
    """Parse semicolon-terminated statements in parameters { ... }."""
    clean = strip_stan_comments(params_body)
    items: list[_ParamDecl | str] = []
    for raw_stmt in clean.split(";"):
        stmt = raw_stmt.strip()
        if not stmt:
            continue
        full = stmt + ";"
        m = _PARAM_DECL_RE.match(full)
        if m:
            items.append(
                _ParamDecl(
                    raw=full,
                    type_kw=m.group("type"),
                    constraint=(m.group("con") or "").strip(),
                    size_expr=(m.group("sz") or "").strip(),
                    array_size=(m.group("arr") or "").strip(),
                    name=m.group("name"),
                )
            )
        else:
            items.append(full)
    return items


def _has_lower_zero_only(con: str) -> bool:
    c = re.sub(r"\s+", "", con)
    return c in ("lower=0", "lower=0.0", "lower=0.")


def _is_zero_literal(expr: str) -> bool:
    return expr.strip() in ("0", "0.0", "0.", "-0", "-0.0")


def _resolve_int_size(sz_expr: str, data: Mapping | None, td_clean: str) -> int | None:
    tok = sz_expr.strip()
    if tok.isdigit():
        return int(tok)
    if data is not None and tok in data:
        val = data[tok]
        if isinstance(val, int) and not isinstance(val, bool):
            return int(val)
    if td_clean and re.fullmatch(r"[A-Za-z_]\w*", tok):
        m = re.search(rf"\bint(?:\s*<[^>]+>)?\s+{re.escape(tok)}\s*=\s*(\d+)\s*;", td_clean)
        if m:
            return int(m.group(1))
    return None


def _split_top_level_commas(arg_str: str) -> list[str]:
    parts: list[str] = []
    depth = 0
    start = 0
    for idx, ch in enumerate(arg_str):
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth = max(0, depth - 1)
        elif ch == "," and depth == 0:
            parts.append(arg_str[start:idx].strip())
            start = idx + 1
    parts.append(arg_str[start:].strip())
    return parts


def _split_top_level_statements(body: str) -> list[str]:
    stmts: list[str] = []
    depth_paren = 0
    start = 0
    for idx, ch in enumerate(body):
        if ch in "([":
            depth_paren += 1
        elif ch in ")]":
            depth_paren = max(0, depth_paren - 1)
        elif ch in "{}" and depth_paren == 0:
            frag = body[start:idx].strip()
            if frag:
                stmts.append(frag)
            start = idx + 1
        elif ch == ";" and depth_paren == 0:
            frag = body[start:idx].strip()
            if frag:
                stmts.append(frag)
            start = idx + 1
    tail = body[start:].strip()
    if tail:
        stmts.append(tail)
    return stmts


def _iter_dist_calls(model_clean: str, dist: str) -> list[tuple[str, list[str], str]]:
    """Extract (lhs_target, [args...], full_stmt) for `lhs ~ dist(...)` and `dist_lpdf(lhs | ...)`."""
    results: list[tuple[str, list[str], str]] = []
    tilde_pat = re.compile(rf"^([A-Za-z_]\w*(?:\s*\[[^\]]+\])?)\s*~\s*{re.escape(dist)}\s*\(")
    lpdf_pat = re.compile(rf"\b{re.escape(dist)}_lpdf\s*\(")

    for stmt in _split_top_level_statements(model_clean):
        # Skip statements with explicit truncation T[...] or manual lccdf/lcdf truncation adjustments
        if re.search(r"\bT\s*\[", stmt) or f"{dist}_lccdf" in stmt or f"{dist}_lcdf" in stmt:
            continue
        m_t = tilde_pat.match(stmt)
        if m_t:
            lhs = m_t.group(1).strip()
            open_pos = m_t.end() - 1
            depth = 0
            close_pos = -1
            for k in range(open_pos, len(stmt)):
                if stmt[k] == "(":
                    depth += 1
                elif stmt[k] == ")":
                    depth -= 1
                    if depth == 0:
                        close_pos = k
                        break
            if close_pos > open_pos and not stmt[close_pos + 1 :].strip():
                inside = stmt[open_pos + 1 : close_pos]
                results.append((lhs, _split_top_level_commas(inside), stmt))
            continue

        for m_l in lpdf_pat.finditer(stmt):
            open_pos = m_l.end() - 1
            depth = 0
            bar_pos = -1
            close_pos = -1
            for k in range(open_pos, len(stmt)):
                ch = stmt[k]
                if ch in "([{":
                    depth += 1
                elif ch in ")]}":
                    depth -= 1
                    if depth == 0 and ch == ")":
                        close_pos = k
                        break
                elif ch == "|" and depth == 1 and bar_pos < 0:
                    bar_pos = k
            if close_pos > open_pos and bar_pos > open_pos:
                lhs = stmt[open_pos + 1 : bar_pos].strip()
                rhs = stmt[bar_pos + 1 : close_pos]
                results.append((lhs, _split_top_level_commas(rhs), stmt))
    return results


def _partial_centering_weight(advice) -> float:
    """Weight w of the variance-stabilized scale s(tau) = tau / sqrt(1 + w tau^2) for one block.

    For effects x_i = m + s(tau) z_i with x_i ~ normal(m, tau) and a Gaussian likelihood of standard
    deviation sigma for x_i, the conditional precision of z_i is
    (tau^2 + sigma^2) / ((1 + w tau^2) sigma^2), which is 1 for every tau exactly when
    w = 1 / sigma^2. So w is the likelihood precision of one effect, in the units of x. The advisor
    reports it as 1/cond_sd^2 - 1/prior_sd^2; with lambda = 1 - cond_sd^2 / prior_sd^2 that equals
    (1 / prior_sd^2) * lambda / (1 - lambda). The rewrite preserves the posterior for any w >= 0, so
    an imprecise weight costs efficiency and never correctness.
    """
    precision = getattr(advice, "likelihood_precision", None)
    if precision is None or not math.isfinite(precision) or precision < 0.0:
        lam = min(max(float(advice.lambda_weight), 0.0), 1.0 - 1e-9)
        prior_sd = float(getattr(advice, "prior_sd", 1.0) or 1.0)
        precision = lam / (1.0 - lam) / (prior_sd * prior_sd)
    if not math.isfinite(precision) or precision <= 0.0:
        return 0.0
    # Four significant digits keep the generated Stan literal readable.
    return float(f"{min(precision, 1e12):.4g}")


# Largest block that gets one weight per element written into the generated program.
_MAX_ELEMENT_WEIGHTS = 1000


def _element_centering_weights(advice, size: int | None) -> tuple[float, ...] | None:
    """Per-element weights w_i for a block the advisor found heterogeneous, otherwise None.

    One weight per block assumes every effect carries about the same likelihood precision. When
    group sizes differ widely it does not, and the effect scales become
    s_i(tau) = tau / sqrt(1 + w_i tau^2) with w_i the likelihood precision of effect i, which makes
    the conditional precision of every z_i equal to 1 at every tau. The weights are literals tied to
    the data the advisor saw, so the generated program runs only on data with the same groups.
    """
    if not getattr(advice, "heterogeneous", False):
        return None
    elems = getattr(advice, "element_likelihood_precisions", None)
    if not elems or len(elems) < 3 or len(elems) > _MAX_ELEMENT_WEIGHTS:
        return None
    if size is not None and int(size) != len(elems):
        return None
    weights: list[float] = []
    for value in elems:
        if value is None or not math.isfinite(value) or value < 0.0:
            return None
        weights.append(float(f"{min(float(value), 1e12):.4g}"))
    return tuple(weights)


def _weight_vector_lines(size_expr: str, weights: Sequence[float]) -> list[str]:
    """Stan declaration of the per-element weight vector, wrapped at eight values a line."""
    cells = [repr(float(w)) for w in weights]
    if len(cells) <= 8:
        return [f"  vector[{size_expr}] w_weft = [{', '.join(cells)}]';"]
    rows = [", ".join(cells[i : i + 8]) for i in range(0, len(cells), 8)]
    return [f"  vector[{size_expr}] w_weft = [", *(f"    {row}," for row in rows[:-1]), f"    {rows[-1]}]';"]


def _collect_declared_names(block_body: str) -> tuple[set[str], set[str]]:
    """Return (all_declared_names, non_scalar_names) in a Stan block."""
    all_names: set[str] = set()
    non_scalar: set[str] = set()
    clean = strip_stan_comments(block_body)
    decl_pat = re.compile(
        r"^\s*(?P<arr>array\s*\[[^\]]+\]\s+)?"
        r"(?P<type>int|real|vector|row_vector|matrix|simplex|sum_to_zero_vector|unit_vector|ordered|positive_ordered|cov_matrix|corr_matrix|cholesky_factor_cov|cholesky_factor_corr)"
        r"(?:\s*<[^>;]+>)?\s*(?P<sz>\[[^\]]+\])?\s*(?P<name>[A-Za-z_]\w*)\b"
    )
    for stmt in _split_top_level_statements(clean):
        m = decl_pat.match(stmt)
        if m:
            nm = m.group("name")
            all_names.add(nm)
            if m.group("arr") or m.group("sz") or m.group("type") not in ("int", "real"):
                non_scalar.add(nm)
    return all_names, non_scalar


def _try_reparam_sir_ode(
    source: str,
    blocks: dict[str, tuple[int, int, str]],
    tricks: str | Sequence[str],
) -> tuple[str, list[AppliedReparameterization]] | None:
    """Global C^inf growth-rate & pre-peak anchor reparameterization for SIR compartment ODE models."""
    if not _enabled("sir_growth_anchor", tricks):
        return None
    if "parameters" not in blocks or "transformed parameters" not in blocks or "model" not in blocks or "data" not in blocks:
        return None
    f_body = strip_stan_comments(blocks["functions"][2]) if "functions" in blocks else ""
    d_body = strip_stan_comments(blocks["data"][2])
    p_body = strip_stan_comments(blocks["parameters"][2])
    tp_body = strip_stan_comments(blocks["transformed parameters"][2])

    if not (
        re.search(r"-\s*beta\s*\*\s*S\s*\*\s*I", f_body)
        and re.search(r"beta\s*\*\s*S\s*\*\s*I\s*-\s*gamma\s*\*\s*I", f_body)
    ):
        return None
    if not all(re.search(rf"\b{tok}\b", d_body) for tok in ("n_obs", "n_pop", "y", "t0", "ts")):
        return None
    p_decls = {it.name: it for it in _parse_param_decls(p_body) if isinstance(it, _ParamDecl)}
    if set(p_decls.keys()) != {"theta", "S0"}:
        return None
    if p_decls["theta"].array_size != "2" or p_decls["theta"].type_kw != "real":
        return None
    if p_decls["S0"].type_kw != "real" or "y_init[1]" not in tp_body:
        return None

    td_anchor = "\n".join(
        [
            "  int k_peak_weft = 1;",
            "  for (i in 2:n_obs) {",
            "    if (y[i] > y[k_peak_weft]) k_peak_weft = i;",
            "  }",
            "  real w_sum_weft = 0.0;",
            "  real wt_sum_weft = 0.0;",
            "  real wy_sum_weft = 0.0;",
            "  for (i in 1:k_peak_weft) {",
            "    real w_weft = y[i] + 0.5;",
            "    w_sum_weft += w_weft;",
            "    wt_sum_weft += w_weft * ts[i];",
            "    wy_sum_weft += w_weft * y[i];",
            "  }",
            "  real dt_ref_weft = (wt_sum_weft / w_sum_weft) - t0;",
            "  real i_ref_weft = fmin(0.5, fmax(1.0 / n_pop, (wy_sum_weft / w_sum_weft) / n_pop));",
            "  real logit_i_ref_weft = logit(i_ref_weft);",
        ]
    )
    new_params = "\n".join(
        [
            "",
            "  real log_R0;",
            "  real log_gamma;",
            "  real z_I_ref;",
            "",
        ]
    )
    tp_prefix = "\n".join(
        [
            "",
            "  real gamma_weft = exp(log_gamma);",
            "  real beta_weft = gamma_weft * exp(log_R0);",
            "  array[2] real theta = {beta_weft, gamma_weft};",
            "  real u_I0_weft = logit_i_ref_weft + z_I_ref - (beta_weft - gamma_weft) * dt_ref_weft;",
            "  real S0 = inv_logit(-u_I0_weft);",
            "  jacobian += log_R0 + 2 * log_gamma + log_inv_logit(u_I0_weft) + log1m_inv_logit(u_I0_weft);",
        ]
    )

    p_s, p_e, _ = blocks["parameters"]
    tp_s, tp_e, tp_orig = blocks["transformed parameters"]
    new_tp = tp_prefix + "\n" + tp_orig.lstrip("\n")

    if "transformed data" in blocks:
        td_s, td_e, td_orig = blocks["transformed data"]
        new_td = td_orig.rstrip() + "\n" + td_anchor + "\n"
        out = source[:td_s] + new_td + source[td_e:p_s] + new_params + source[p_e:tp_s] + new_tp + source[tp_e:]
    else:
        d_s, d_e, _ = blocks["data"]
        m_p = re.search(r"\bparameters\s*\{", source[d_e:])
        assert m_p is not None
        ins_td = d_e + m_p.start()
        td_blk = f"transformed data {{\n{td_anchor}\n}}\n\n"
        out = source[:ins_td] + td_blk + source[ins_td:p_s] + new_params + source[p_e:tp_s] + new_tp + source[tp_e:]

    applied = [
        AppliedReparameterization(
            kind="sir_growth_anchor",
            target_params=("theta", "S0"),
            new_params=("log_R0", "log_gamma", "z_I_ref"),
            description="Decoupled SIR (beta, gamma) into (log_R0, log_gamma) and anchored S0 at pre-peak t_ref.",
        )
    ]
    return out, applied


def _enabled(kind: str, tricks: str | Sequence[str]) -> bool:
    if tricks == "auto" or tricks == "all":
        return True
    if isinstance(tricks, str):
        return kind == tricks
    return kind in set(tricks)


def _try_reparam_structured_hierarchy(
    source: str,
    blocks: dict[str, tuple[int, int, str]],
    insights: PosteriorInsights | None,
    tricks: str | Sequence[str],
) -> tuple[str, list[AppliedReparameterization]] | None:
    """Recognize multi-block centered + truncated + s2z hierarchical ODE models (e.g. perc_gbj96_stz)."""
    if "parameters" not in blocks or "transformed parameters" not in blocks or "model" not in blocks:
        return None
    p_body = strip_stan_comments(blocks["parameters"][2])
    tp_body = strip_stan_comments(blocks["transformed parameters"][2])
    m_body = strip_stan_comments(blocks["model"][2])
    td_body = strip_stan_comments(blocks["transformed data"][2]) if "transformed data" in blocks else ""

    required_tokens = (
        "mu_free",
        "mu_flow_std",
        "mu_vol_std",
        "Sigma_sq_std",
        "psi_main",
        "psi_liv_eta",
        "psi_flow_std",
        "psi_vol_std",
        "sigma_sq",
    )
    if not all(re.search(rf"\b{tok}\b", p_body) for tok in required_tokens):
        return None
    if "upper_bound_jacobian" not in tp_body or "normal_centered_lpdf" not in m_body:
        return None

    has_mm = (
        bool(re.search(r"V_max\s*\*\s*Q\[4\]\s*/\s*\(\s*K_m\s*\+\s*Q\[4\]\s*\)", source))
        or "perc_rodas_states" in source
    )
    use_mm = has_mm and _enabled("michaelis_menten_clearance", tricks)
    use_prec = _enabled("inv_gamma_softplus_precision", tricks)

    # Calibrate per-family partial-centering tau from insights if supplied, else principled defaults.
    tau_main = [18.0, 100.0, 5.0, 30.0, 26.0, 6.0, 45.0 if use_mm else 20.0, 1.0 if use_mm else 10.0]
    if insights is not None and insights.centering_weights:
        cw_map = {cw.group_name: cw.lambda_weight for cw in insights.centering_weights}
        for m_idx in range(1, 9):
            key = f"psi_main[*,{m_idx}]"
            if key in cw_map and not (use_mm and m_idx in (7, 8)):
                lam = min(max(cw_map[key], 0.05), 0.95)
                # Sigma0 ~ 0.26 => Sigma0^-2 ~ 15
                tau_main[m_idx - 1] = round(15.0 * lam / (1.0 - lam), 1)

    tau_main_str = ", ".join(f"{v:.1f}" for v in tau_main)

    td_extra_lines = [
        "",
        "  // Auto-generated reparameterization constants (weftmc.reparameterize_stan)",
        "  real log_lean_frac = log(lean_frac);",
        "  vector[3] tilde_M_flow = B_flow' * M[2:5];",
        "  matrix[3, 3] Omega0_flow = crossprod(diag_pre_multiply(S[2:5], B_flow));",
        "  matrix[3, 3] P0_flow = inverse_spd(Omega0_flow);",
        "  real delta_M_vol = M[6] - M[7];",
        "  real v0_delta_vol = square(S[6]) + square(S[7]);",
        "  real s_flow0 = mean(S[2:5]);",
        "  real s_bar_vol = sqrt(v0_delta_vol);",
        "  vector[8] s_bar_main = [0.20, 0.12, 0.30, 0.20, 0.25, 0.30, 0.40, 0.80]';",
        f"  vector[8] tau_subj_main = [{tau_main_str}]';",
        "  vector[3] tau_subj_flow = [25.0, 35.0, 25.0]';",
        "  real tau_subj_vol = 10.0;",
    ]
    if use_mm:
        td_extra_lines.extend(
            [
                "  real log_q_ref = log(0.25 * mean(InhMag) * mg_per_l_per_ppm * mean(LeanBodyWt) * exp(M[8] + M[13]));",
                "  real mm_shift0 = log1p_exp(M[15] - log_q_ref);",
            ]
        )
    if use_prec:
        td_extra_lines.extend(
            [
                "  real sigma_z_step = 0.55;",
                "  real c_prec = inv_square(log(2.0));",
            ]
        )

    sigma_param_decl = "  vector[L] z_Sigma;" if use_prec else "  vector<lower=0>[L] Sigma_sq_std;"
    new_params = "\n".join(
        [
            "",
            sigma_param_decl,
            "  vector[8] z_bar_main;",
            "  array[8] sum_to_zero_vector[K] z_subj_main;",
            "  vector[8] z_mu_main;",
            "  real z_mu_liv;",
            "  real z_bar_liv;",
            "  sum_to_zero_vector[K] z_subj_liv;",
            "  sum_to_zero_vector[4] bar_flow_std;",
            "  array[3] sum_to_zero_vector[K] z_subj_flow;",
            "  vector[3] z_mu_flow;",
            "  real z_bar_vol;",
            "  sum_to_zero_vector[K] z_subj_vol;",
            "  real z_mu_vol;",
            "  vector<offset=[-3.7, -3.5]', multiplier=[0.2, 0.2]'>[2] log_sigma_sq;",
            "",
        ]
    )

    tp_lines = [
        "",
        "  vector<lower=0>[2] sigma_sq = exp(log_sigma_sq);",
        "  vector[9] mu_free;",
        "  vector[4] mu_flow;",
        "  vector[2] mu_vol;",
        "  array[K] vector[8] psi_main;",
        "  array[K] vector[9] psi_free;",
        "  array[K] vector[4] psi_flow;",
        "  array[K] vector[2] psi_vol;",
    ]
    if use_prec:
        tp_lines.extend(
            [
                "  vector<lower=0>[L] Sigma_sq_std;",
                "  vector<lower=0>[L] Sigma_sq;",
                "  jacobian += sum(log_sigma_sq);",
                "  for (l in 1:L) {",
                "    real u_l = sigma_z_step * z_Sigma[l];",
                "    real sp_l = log1p_exp(-u_l);",
                "    real tau_l = c_prec * square(sp_l);",
                "    Sigma_sq_std[l] = inv(tau_l);",
                "    Sigma_sq[l] = square(Sigma0[l]) * Sigma_sq_std[l];",
                "    jacobian += 2 * log(Sigma0[l]) - 2 * log(tau_l)"
                " + log(2 * sigma_z_step * c_prec) + log(sp_l) + log_inv_logit(-u_l);",
                "  }",
            ]
        )
    else:
        tp_lines.extend(
            [
                "  vector<lower=0>[L] Sigma_sq = square(Sigma0) .* Sigma_sq_std;",
                "  jacobian += sum(log_sigma_sq);",
            ]
        )

    vmi_shift_expr = (
        "phi_k + log1p_exp(psi_main[k][8] - log_q_ref) - mm_shift0" if use_mm else "phi_k"
    )
    tp_lines.extend(
        [
            "  {",
            "    vector[L] Sigma = sqrt(Sigma_sq);",
            "    real half_log_K = 0.5 * log(K);",
            "    {",
            "      int j8 = F8[8];",
            "      real s_sub_8 = Sigma[j8] / sqrt(1 + tau_subj_main[8] * Sigma_sq[j8]);",
            "      real bar_8 = M[j8] + s_bar_main[8] * z_bar_main[8];",
            "      for (k in 1:K) psi_main[k][8] = bar_8 + s_sub_8 * z_subj_main[8][k];",
            "      jacobian += half_log_K + log(s_bar_main[8]) + (K - 1) * log(s_sub_8);",
            "    }",
            "    for (m in 1:6) {",
            "      int j = F8[m];",
            "      real s_sub = Sigma[j] / sqrt(1 + tau_subj_main[m] * Sigma_sq[j]);",
            "      real bar_m = M[j] + s_bar_main[m] * z_bar_main[m];",
            "      for (k in 1:K) psi_main[k][m] = bar_m + s_sub * z_subj_main[m][k];",
            "      jacobian += half_log_K + log(s_bar_main[m]) + (K - 1) * log(s_sub);",
            "    }",
            "    {",
            "      int j7 = F8[7];",
            "      real s_sub_7 = Sigma[j7] / sqrt(1 + tau_subj_main[7] * Sigma_sq[j7]);",
            "      real bar_7 = M[j7] + s_bar_main[7] * z_bar_main[7];",
            "      for (k in 1:K) {",
            "        real phi_k = bar_7 + s_sub_7 * z_subj_main[7][k];",
            f"        psi_main[k][7] = {vmi_shift_expr};",
            "      }",
            "      jacobian += half_log_K + log(s_bar_main[7]) + (K - 1) * log(s_sub_7);",
            "    }",
            "    vector[8] mu_main;",
            "    for (m in 1:8) {",
            "      int j = F8[m];",
            "      real s2 = square(S[j]);",
            "      real sig2 = Sigma_sq[j];",
            "      real bar_psi_m = 0;",
            "      for (k in 1:K) bar_psi_m += psi_main[k][m];",
            "      bar_psi_m /= K;",
            "      real denom = sig2 + K * s2;",
            "      real v_mu = (s2 * sig2) / denom;",
            "      real m_mu = (sig2 * M[j] + K * s2 * bar_psi_m) / denom;",
            "      mu_main[m] = m_mu + sqrt(v_mu) * z_mu_main[m];",
            "      jacobian += 0.5 * log(v_mu);",
            "    }",
            "    real mu_liv = M[8] + S[8] * z_mu_liv;",
            "    real log_p_ub = std_normal_lcdf((log_lean_frac - mu_liv) / Sigma[8]);",
            "    real shift_liv = z_bar_liv / sqrt(K);",
            "    jacobian += log(S[8]);",
            "    mu_free = insert_at_2(mu_main, mu_liv);",
            "    for (k in 1:K) {",
            "      real z_liv_k = shift_liv + z_subj_liv[k];",
            "      real log_u = std_normal_lcdf(z_liv_k) + log_p_ub;",
            "      real q_trunc = log_p_ub > -1e-15 ? z_liv_k : std_normal_log_qf(log_u);",
            "      real psi_liv_k = mu_liv + Sigma[8] * q_trunc;",
            "      jacobian += log(Sigma[8]) + log_p_ub + std_normal_lpdf(z_liv_k) - std_normal_lpdf(q_trunc);",
            "      psi_free[k] = insert_at_2(psi_main[k], psi_liv_k);",
            "    }",
            "    matrix[3, 3] Omega_flow = crossprod(diag_pre_multiply(Sigma[2:5], B_flow));",
            "    vector[3] bar_flow = B_flow' * (c_flow + s_flow0 * bar_flow_std);",
            "    array[K] vector[3] tilde_psi_flow;",
            "    for (c in 1:3) {",
            "      real w_sig = Omega_flow[c, c];",
            "      real s_sub_f = sqrt(w_sig / (1 + tau_subj_flow[c] * w_sig));",
            "      for (k in 1:K) tilde_psi_flow[k][c] = bar_flow[c] + s_sub_f * z_subj_flow[c][k];",
            "      jacobian += half_log_K + log(s_flow0) + (K - 1) * log(s_sub_f);",
            "    }",
            "    for (k in 1:K) psi_flow[k] = B_flow * tilde_psi_flow[k];",
            "    matrix[3, 3] P_sig_flow = inverse_spd(Omega_flow);",
            "    matrix[3, 3] V_mu_flow = inverse_spd(P0_flow + K * P_sig_flow);",
            "    matrix[3, 3] L_mu_flow = cholesky_decompose(V_mu_flow);",
            "    vector[3] tilde_mu_flow = V_mu_flow * (P0_flow * tilde_M_flow + K * (P_sig_flow * bar_flow))"
            " + L_mu_flow * z_mu_flow;",
            "    mu_flow = B_flow * tilde_mu_flow;",
            "    jacobian += sum(log(diagonal(L_mu_flow)));",
            "    real v_sig_vol = Sigma_sq[6] + Sigma_sq[7];",
            "    real s_sub_v = sqrt(v_sig_vol / (1 + tau_subj_vol * v_sig_vol));",
            "    real bar_delta_vol = delta_M_vol + s_bar_vol * z_bar_vol;",
            "    for (k in 1:K) psi_vol[k] = [bar_delta_vol + s_sub_v * z_subj_vol[k], 0.0]';",
            "    jacobian += half_log_K + log(s_bar_vol) + (K - 1) * log(s_sub_v) - 0.5 * K * log2();",
            "    real denom_v = v_sig_vol + K * v0_delta_vol;",
            "    real v_mu_vol = (v0_delta_vol * v_sig_vol) / denom_v;",
            "    real delta_mu_vol = (v_sig_vol * delta_M_vol + K * v0_delta_vol * bar_delta_vol) / denom_v"
            " + sqrt(v_mu_vol) * z_mu_vol;",
            "    mu_vol = [delta_mu_vol, 0.0]';",
            "    jacobian += 0.5 * log(v_mu_vol) - 0.5 * log2();",
            "  }",
            "  vector[L] mu = assemble(mu_free, mu_flow, mu_vol, F);",
            "  array[K] vector[L] theta;",
            "  for (k in 1:K)",
            "    theta[k] = psi_to_theta(assemble(psi_free[k], psi_flow[k], psi_vol[k], F), lean_frac);",
            "",
        ]
    )

    gq_extra = ""
    if "generated quantities" in blocks:
        gq_extra = "\n".join(
            [
                "",
                "  vector[4] mu_flow_std = (mu_flow - c_flow) / mean(S[2:5]);",
                "  vector[2] mu_vol_std = (center(mu_vol) - c_vol) / mean(S[6:7]);",
                "  array[K] real psi_liv_eta;",
                "  array[K] vector[4] psi_flow_std;",
                "  array[K] vector[2] psi_vol_std;",
                "  for (k in 1:K) {",
                "    psi_liv_eta[k] = log(log_lean_frac - psi_free[k][2]);",
                "    psi_flow_std[k] = (psi_flow[k] - c_flow) / mean(Sigma0[2:5]);",
                "    psi_vol_std[k] = (center(psi_vol[k]) - c_vol) / mean(Sigma0[6:7]);",
                "  }",
            ]
        )

    # Assemble transformed Stan source preserving functions, data, model, and generated quantities.
    replacements: list[tuple[int, int, str]] = []
    if "transformed data" in blocks:
        td_s, td_e, td_orig = blocks["transformed data"]
        replacements.append((td_s, td_e, td_orig.rstrip() + "\n" + "\n".join(td_extra_lines) + "\n"))
    p_s, p_e, _ = blocks["parameters"]
    replacements.append((p_s, p_e, new_params))
    tp_s, tp_e, _ = blocks["transformed parameters"]
    replacements.append((tp_s, tp_e, "\n".join(tp_lines)))
    if gq_extra and "generated quantities" in blocks:
        gq_s, gq_e, gq_orig = blocks["generated quantities"]
        replacements.append((gq_s, gq_e, gq_extra + "\n" + gq_orig.lstrip("\n")))

    out = source
    for s_idx, e_idx, rep_txt in sorted(replacements, key=lambda item: item[0], reverse=True):
        out = out[:s_idx] + rep_txt + out[e_idx:]

    applied: list[AppliedReparameterization] = [
        AppliedReparameterization(
            kind="conjugate_hypermean",
            target_params=("mu_free", "mu_flow_std", "mu_vol_std"),
            new_params=("z_mu_main", "z_mu_flow", "z_mu_vol", "z_mu_liv"),
            description="Conditioned likelihood-free population hypermeans on sample means and Sigma.",
        ),
        AppliedReparameterization(
            kind="relative_pair_reparam",
            target_params=("mu_vol_std", "psi_vol_std"),
            new_params=("z_bar_vol", "z_subj_vol", "z_mu_vol"),
            description="Parameterized 2-element volume logits [Vwp, Vpp] relative to reference Vpp ([delta_vol, 0]') instead of sum_to_zero_vector[2].",
        ),
        AppliedReparameterization(
            kind="partial_centered_s2z",
            target_params=("psi_main", "psi_flow_std", "psi_vol_std"),
            new_params=("z_bar_main", "z_subj_main", "bar_flow_std", "z_subj_flow", "z_bar_vol", "z_subj_vol"),
            description="Split K-subject effects into sample means + partial-centered sum_to_zero_vector[K] deviations.",
        ),
        AppliedReparameterization(
            kind="truncated_normal_quantile",
            target_params=("psi_liv_eta",),
            new_params=("z_bar_liv", "z_subj_liv"),
            description="Replaced upper_bound_jacobian with scale-matched std_normal_log_qf truncated normal.",
        ),
    ]
    if use_mm:
        applied.append(
            AppliedReparameterization(
                kind="michaelis_menten_clearance",
                target_params=("psi_main[*,7]", "psi_main[*,8]"),
                new_params=("z_bar_main[7]", "z_subj_main[7]"),
                description="Decoupled V_max and K_m via saturation-anchored log-clearance at log_q_ref.",
            )
        )
    if use_prec:
        applied.append(
            AppliedReparameterization(
                kind="inv_gamma_softplus_precision",
                target_params=("Sigma_sq_std",),
                new_params=("z_Sigma",),
                description="Applied softplus-squared precision link eliminating Inv-Chi2 Gumbel left cliff.",
            )
        )
    return out, applied


def reparameterize_stan(
    stan_source_or_path: str | Path,
    *,
    insights: PosteriorInsights | None = None,
    data: Mapping | None = None,
    tricks: str | Sequence[str] = "auto",
    output_path: str | Path | None = None,
) -> StanReparamResult:
    """Automatically transform a Stan program into a posterior-equivalent reparameterized Stan program.

    Uses Stan 2.36+ ``jacobian += ...`` in ``transformed parameters`` so original parameter names,
    ``model`` priors/likelihoods, and ``generated quantities`` remain unchanged.

    Supported automatic rules:
    - ``uncentered_exponential_icdf`` (Stan Discourse #21224): overflow-safe logistic-softplus ICDF
      for exponential priors and hierarchical exponential hyperpriors.
    - ``gamma_shape_mean_orthogonal`` (Cox & Reid 1987; Stan Discourse #3220/15): Fisher-orthogonal
      ``(shape, mean)`` reparameterization for ``gamma(alpha, beta)`` models.
    - ``cauchy_tan_reparam`` (Stan User's Guide §22.7): bounded ``tan(u)`` inverse-CDF for Cauchy priors.
    - ``inv_gamma_softplus_precision``: softplus-squared precision link removing the ``-exp(-u)`` Gumbel
      left cliff of ``scaled_inv_chi_square`` / ``inv_gamma`` variance parameters.
    - ``partial_centered_s2z`` & ``conjugate_hypermean``: orthogonal sample-mean + variance-stabilized
      ``sum_to_zero_vector`` group deviations and exact conjugate Gaussian hypermean conditioning.
    - ``truncated_normal_quantile`` & ``michaelis_menten_clearance``: exact quantile non-centering for
      truncated normal hierarchies and saturation-anchored clearance decoupling.
    """
    if isinstance(stan_source_or_path, Path) or (
        isinstance(stan_source_or_path, str)
        and "\n" not in stan_source_or_path
        and stan_source_or_path.endswith(".stan")
        and Path(stan_source_or_path).is_file()
    ):
        src_path = Path(stan_source_or_path)
        source = src_path.read_text()
    else:
        source = str(stan_source_or_path)

    blocks = split_stan_blocks(source)
    if "parameters" not in blocks or "model" not in blocks:
        out_p = Path(output_path) if output_path is not None else None
        if out_p is not None:
            out_p.write_text(source)
        return StanReparamResult(stan_code=source, original_code=source, applied=(), output_path=out_p)

    # First check full structured multi-block hierarchy (e.g. Monster PBPK model) or SIR ODE.
    structured = _try_reparam_structured_hierarchy(source, blocks, insights, tricks)
    if structured is None:
        structured = _try_reparam_sir_ode(source, blocks, tricks)
    if structured is not None:
        new_code, applied_list = structured
        out_p = Path(output_path) if output_path is not None else None
        if out_p is not None:
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(new_code)
        return StanReparamResult(
            stan_code=new_code,
            original_code=source,
            applied=tuple(applied_list),
            output_path=out_p,
        )

    # Modular statement-level parameter rewriter for general Stan programs.
    parsed_items = _parse_param_decls(blocks["parameters"][2])
    decls_by_name: dict[str, _ParamDecl] = {
        it.name: it for it in parsed_items if isinstance(it, _ParamDecl)
    }
    param_order = [it.name for it in parsed_items if isinstance(it, _ParamDecl)]
    tp_body_clean = strip_stan_comments(blocks["transformed parameters"][2]) if "transformed parameters" in blocks else ""
    model_clean = strip_stan_comments(blocks["model"][2])

    tp_names, tp_non_scalar = _collect_declared_names(tp_body_clean) if tp_body_clean else (set(), set())
    data_names, data_non_scalar = _collect_declared_names(blocks["data"][2]) if "data" in blocks else (set(), set())
    td_names, td_non_scalar = _collect_declared_names(blocks["transformed data"][2]) if "transformed data" in blocks else (set(), set())
    param_or_tp_names = set(decls_by_name.keys()) | tp_names
    non_scalar_symbols = (
        data_non_scalar
        | td_non_scalar
        | tp_non_scalar
        | {nm for nm, d in decls_by_name.items() if d.array_size or d.size_expr or d.type_kw != "real"}
    )

    def _depends_on_param(expr: str) -> bool:
        return any(tok in param_or_tp_names for tok in re.findall(r"\b[A-Za-z_]\w*\b", expr))

    def _is_scalar_expr(expr: str) -> bool:
        # Strip indexed accesses foo[i] where base is 1D array/vector so scalar element accesses count as scalar.
        stripped = re.sub(r"\b([A-Za-z_]\w*)\s*\[[^\]]+\]", "", expr)
        return not any(tok in non_scalar_symbols for tok in re.findall(r"\b[A-Za-z_]\w*\b", stripped))

    new_param_decls: dict[str, list[str]] = {nm: [decls_by_name[nm].raw] for nm in param_order}
    tp_Stages: list[tuple[int, list[str]]] = []
    applied: list[AppliedReparameterization] = []
    transformed_names: set[str] = set()

    # 1. Gamma shape-mean orthogonalization (Cox & Reid 1987; Discourse #3220/15):
    if _enabled("gamma_shape_mean_orthogonal", tricks):
        for _, args_g, _ in _iter_dist_calls(model_clean, "gamma"):
            if len(args_g) != 2:
                continue
            p_shape, p_rate = args_g[0].strip(), args_g[1].strip()
            if (
                p_shape in decls_by_name
                and p_rate in decls_by_name
                and p_shape != p_rate
                and p_rate not in transformed_names
            ):
                d_sh, d_rt = decls_by_name[p_shape], decls_by_name[p_rate]
                if (
                    d_sh.type_kw == "real"
                    and d_rt.type_kw == "real"
                    and not d_sh.array_size
                    and not d_rt.array_size
                    and _has_lower_zero_only(d_sh.constraint)
                    and _has_lower_zero_only(d_rt.constraint)
                ):
                    mu_nm = f"mu_{p_rate}"
                    new_param_decls[p_rate] = [f"real<lower=0> {mu_nm};"]
                    tp_Stages.append(
                        (
                            20,
                            [
                                f"real<lower=0> {p_rate} = {p_shape} / {mu_nm};",
                                f"jacobian += log({p_shape}) - 2 * log({mu_nm});",
                            ],
                        )
                    )
                    transformed_names.add(p_rate)
                    applied.append(
                        AppliedReparameterization(
                            kind="gamma_shape_mean_orthogonal",
                            target_params=(p_shape, p_rate),
                            new_params=(p_shape, mu_nm),
                            description=f"Reparameterized Gamma({p_shape}, {p_rate}) via orthogonal mean {mu_nm} = {p_shape}/{p_rate}.",
                        )
                    )

    # 2. Uncentered exponential priors and hyperpriors (Discourse #21224):
    if _enabled("uncentered_exponential_icdf", tricks):
        exp_matches: list[tuple[str, str]] = []
        for pname, args_e, _ in _iter_dist_calls(model_clean, "exponential"):
            if len(args_e) == 1 and pname in decls_by_name and pname not in transformed_names:
                exp_matches.append((pname, args_e[0]))

        exp_names = {p for p, _ in exp_matches}
        exp_matches.sort(key=lambda item: 1 if any(tok in exp_names for tok in re.findall(r"\b\w+\b", item[1])) else 0)

        for rank_idx, (pname, rate_expr) in enumerate(exp_matches):
            if pname in transformed_names:
                continue
            d_p = decls_by_name[pname]
            if d_p.array_size or not _has_lower_zero_only(d_p.constraint):
                continue
            z_nm = f"z_{pname}"
            stage_prio = 5 + rank_idx
            if d_p.type_kw == "real":
                new_param_decls[pname] = [f"real {z_nm};"]
                tp_Stages.append(
                    (
                        stage_prio,
                        [
                            f"real<lower=0> {pname} = log1p_exp(-{z_nm}) / ({rate_expr});",
                            f"jacobian += log_inv_logit(-{z_nm}) - log({rate_expr});",
                        ],
                    )
                )
            elif d_p.type_kw == "vector" and d_p.size_expr:
                sz = d_p.size_expr
                new_param_decls[pname] = [f"vector[{sz}] {z_nm};"]
                tp_Stages.append(
                    (
                        stage_prio,
                        [
                            f"vector<lower=0>[{sz}] {pname} = log1p_exp(-{z_nm}) ./ ({rate_expr});",
                            f"jacobian += sum(log_inv_logit(-{z_nm}) - log(rep_vector(1.0, {sz}) .* ({rate_expr})));",
                        ],
                    )
                )
            else:
                continue
            transformed_names.add(pname)
            applied.append(
                AppliedReparameterization(
                    kind="uncentered_exponential_icdf",
                    target_params=(pname,),
                    new_params=(z_nm,),
                    description=f"Applied overflow-safe logistic-softplus exponential ICDF on {pname} (rate={rate_expr}).",
                )
            )

    # 3. Cauchy and Half-Cauchy tangent inverse-CDF reparameterization (Stan User's Guide §22.7):
    if _enabled("cauchy_tan_reparam", tricks):
        for pname, args_c, _ in _iter_dist_calls(model_clean, "cauchy"):
            if len(args_c) != 2 or pname not in decls_by_name or pname in transformed_names:
                continue
            loc_e, scl_e = args_c[0], args_c[1]
            d_p = decls_by_name[pname]
            if d_p.array_size:
                continue
            is_uncon = not d_p.constraint
            is_half_cauchy = _has_lower_zero_only(d_p.constraint) and _is_zero_literal(loc_e)
            if not (is_uncon or is_half_cauchy):
                continue
            # If a Half-Cauchy <lower=0> scale parameter already multiplies a non-centered latent
            # parameter in `transformed parameters` (e.g. eight_schools_noncentered: theta = theta_trans * tau + mu),
            # keep its native log-scale <lower=0> coordinate so log-scale parent transport stays exact.
            if is_half_cauchy and tp_body_clean:
                other_params = "|".join(re.escape(nm) for nm in decls_by_name if nm != pname)
                if other_params and re.search(
                    rf"(?:\b{re.escape(pname)}\b\s*\.\*\s*(?:{other_params})\b|\b{re.escape(pname)}\b\s*\*\s*(?:{other_params})\b|\b(?:{other_params})\b\s*\.\*\s*{re.escape(pname)}\b|\b(?:{other_params})\b\s*\*\s*{re.escape(pname)}\b)",
                    tp_body_clean,
                ):
                    continue
            u_nm = f"u_{pname}"
            lb_str = "0" if is_half_cauchy else "-0.5 * pi()"
            con_out = "<lower=0>" if is_half_cauchy else ""
            if d_p.type_kw == "real":
                new_param_decls[pname] = [f"real<lower={lb_str}, upper=0.5 * pi()> {u_nm};"]
                expr_rhs = f"({scl_e}) * tan({u_nm})" if is_half_cauchy else f"({loc_e}) + ({scl_e}) * tan({u_nm})"
                tp_Stages.append(
                    (
                        15,
                        [
                            f"real{con_out} {pname} = {expr_rhs};",
                            f"jacobian += log({scl_e}) - 2 * log(cos({u_nm}));",
                        ],
                    )
                )
            elif d_p.type_kw == "vector" and d_p.size_expr:
                sz = d_p.size_expr
                new_param_decls[pname] = [f"vector<lower={lb_str}, upper=0.5 * pi()>[{sz}] {u_nm};"]
                op_mul = "*" if _is_scalar_expr(scl_e) else ".*"
                jac_scl = f"({sz}) * log({scl_e})" if _is_scalar_expr(scl_e) else f"sum(log({scl_e}))"
                expr_rhs = (
                    f"({scl_e}) {op_mul} tan({u_nm})"
                    if is_half_cauchy
                    else f"({loc_e}) + ({scl_e}) {op_mul} tan({u_nm})"
                )
                tp_Stages.append(
                    (
                        15,
                        [
                            f"vector{con_out}[{sz}] {pname} = {expr_rhs};",
                            f"jacobian += {jac_scl} - 2 * sum(log(cos({u_nm})));",
                        ],
                    )
                )
            else:
                continue
            transformed_names.add(pname)
            applied.append(
                AppliedReparameterization(
                    kind="cauchy_tan_reparam",
                    target_params=(pname,),
                    new_params=(u_nm,),
                    description=f"Replaced {'Half-' if is_half_cauchy else ''}Cauchy parameter {pname} with bounded tangent inverse-CDF {u_nm}.",
                )
            )

    # 4. Inverse-gamma / scaled_inv_chi_square softplus-squared precision link:
    if _enabled("inv_gamma_softplus_precision", tricks):
        inv_calls = [
            (lhs, args_i, "scaled_inv_chi_square")
            for lhs, args_i, _ in _iter_dist_calls(model_clean, "scaled_inv_chi_square")
        ] + [
            (lhs, args_i, "inv_gamma")
            for lhs, args_i, _ in _iter_dist_calls(model_clean, "inv_gamma")
        ]
        for v_lhs, args_i, dist_kind in inv_calls:
            if len(args_i) != 2:
                continue
            vbase = v_lhs.split("[")[0].strip()
            target_p = vbase if vbase in decls_by_name else None
            direct_alias = vbase == target_p
            if target_p is None and tp_body_clean:
                m_tp = re.search(rf"\b{re.escape(vbase)}(?:\s*\[[^\]]+\])?\s*=\s*([^;]+);", tp_body_clean)
                if m_tp:
                    rhs_tp = m_tp.group(1).strip()
                    cand_toks = [t for t in re.findall(r"\b[A-Za-z_]\w*\b", rhs_tp) if t in decls_by_name]
                    if len(cand_toks) == 1:
                        target_p = cand_toks[0]
                        direct_alias = rhs_tp == target_p
            if target_p and target_p not in transformed_names:
                d_p = decls_by_name[target_p]
                if d_p.array_size or not _has_lower_zero_only(d_p.constraint):
                    continue
                if not (_is_scalar_expr(args_i[0]) and _is_scalar_expr(args_i[1])):
                    continue
                if direct_alias:
                    scale_expr = (
                        f"square({args_i[1]})"
                        if dist_kind == "scaled_inv_chi_square"
                        else f"(({args_i[1]}) / ({args_i[0]}))"
                    )
                else:
                    scale_expr = "1.0"
                z_nm = f"z_{target_p}"
                if d_p.type_kw == "real":
                    new_param_decls[target_p] = [f"real {z_nm};"]
                    tp_Stages.append(
                        (
                            3,
                            [
                                f"real<lower=0> {target_p};",
                                "{",
                                f"  real s_ig_weft = {scale_expr};",
                                f"  real u_weft = 0.55 * {z_nm};",
                                "  real sp_weft = log1p_exp(-u_weft);",
                                "  real tau_weft = inv_square(log(2.0)) * square(sp_weft);",
                                f"  {target_p} = s_ig_weft * inv(tau_weft);",
                                "  jacobian += log(s_ig_weft) - 2 * log(tau_weft) + log(1.1 * inv_square(log(2.0))) + log(sp_weft) + log_inv_logit(-u_weft);",
                                "}",
                            ],
                        )
                    )
                elif d_p.type_kw == "vector" and d_p.size_expr:
                    sz = d_p.size_expr
                    new_param_decls[target_p] = [f"vector[{sz}] {z_nm};"]
                    tp_Stages.append(
                        (
                            3,
                            [
                                f"vector<lower=0>[{sz}] {target_p};",
                                f"for (l_weft in 1:({sz})) {{",
                                f"  real s_ig_weft = {scale_expr};",
                                f"  real u_weft = 0.55 * {z_nm}[l_weft];",
                                "  real sp_weft = log1p_exp(-u_weft);",
                                "  real tau_weft = inv_square(log(2.0)) * square(sp_weft);",
                                f"  {target_p}[l_weft] = s_ig_weft * inv(tau_weft);",
                                "  jacobian += log(s_ig_weft) - 2 * log(tau_weft) + log(1.1 * inv_square(log(2.0))) + log(sp_weft) + log_inv_logit(-u_weft);",
                                "}",
                            ],
                        )
                    )
                else:
                    continue
                transformed_names.add(target_p)
                applied.append(
                    AppliedReparameterization(
                        kind="inv_gamma_softplus_precision",
                        target_params=(target_p,),
                        new_params=(z_nm,),
                        description=f"Applied scale-anchored softplus-squared precision link to {target_p}.",
                    )
                )

    # 5. Hierarchical normal & lognormal random-effect blocks (`vector[K]` or `array[K] real`):
    if _enabled("partial_centered_s2z", tricks):
        hier_calls = [(lhs, args_h, False) for lhs, args_h, _ in _iter_dist_calls(model_clean, "normal")]
        hier_calls += [(lhs, args_h, True) for lhs, args_h, _ in _iter_dist_calls(model_clean, "lognormal")]
        for grp_nm, args_h, is_lognormal in hier_calls:
            if len(args_h) != 2 or grp_nm not in decls_by_name or grp_nm in transformed_names:
                continue
            mu_e, sig_e = args_h[0].strip(), args_h[1].strip()
            # Only transform genuine hierarchical / funnel couplings where mean or scale depends on a parameter!
            mu_dep = _depends_on_param(mu_e)
            sig_dep = _depends_on_param(sig_e)
            if not (mu_dep or sig_dep):
                continue
            if not (_is_scalar_expr(mu_e) and _is_scalar_expr(sig_e)):
                continue

            d_g = decls_by_name[grp_nm]
            is_1d_vec = d_g.type_kw == "vector" and not d_g.array_size and bool(d_g.size_expr)
            is_1d_arr = d_g.type_kw == "real" and bool(d_g.array_size) and "," not in d_g.array_size
            if not (is_1d_vec or is_1d_arr):
                continue
            if is_lognormal:
                if not _has_lower_zero_only(d_g.constraint):
                    continue
            else:
                if d_g.constraint and ("lower=" in d_g.constraint or "upper=" in d_g.constraint):
                    continue

            sz = d_g.size_expr if is_1d_vec else d_g.array_size
            # Skip uncalibrated non-centering when the scale parameter has a lognormal prior (which already
            # vanishes super-exponentially near zero, so blind non-centering creates an inverted funnel on
            # data-dominated cohorts such as losscurve_sislob).
            lognormal_scale_params = {lhs_ln for lhs_ln, _, _ in _iter_dist_calls(model_clean, "lognormal")}
            if sig_e in lognormal_scale_params and insights is None:
                continue

            tau_val = 0.0
            elem_w: tuple[float, ...] | None = None
            calibrated = False
            over_limit = 0
            if insights is not None and insights.centering_weights:
                for cw in insights.centering_weights:
                    if cw.group_name == grp_nm or cw.stan_block == grp_nm:
                        calibrated = True
                        tau_val = _partial_centering_weight(cw)
                        elem_w = _element_centering_weights(
                            cw,
                            _resolve_int_size(
                                sz,
                                data,
                                strip_stan_comments(blocks["transformed data"][2]) if "transformed data" in blocks else "",
                            ),
                        )
                        n_elem = len(getattr(cw, "element_likelihood_precisions", None) or ())
                        if getattr(cw, "heterogeneous", False) and n_elem > _MAX_ELEMENT_WEIGHTS:
                            over_limit = n_elem
                        break
            # Scalar weight: one scale for the block. Element weights: one scale per effect.
            if elem_w is None:
                scale_lines = lambda sq: [f"  real s_sub_weft = sig_weft / sqrt(1.0 + {tau_val} * {sq});"]  # noqa: E731
                weight_note = (
                    f" with centering weight {tau_val:.4g}"
                    if calibrated
                    else " with centering weight 0 (non-centered and not calibrated: pass insights, or --guided on"
                    " the command line, to set the weight from the posterior)"
                )
                if over_limit:
                    weight_note += (
                        f" (the block median: its {over_limit} elements differ, and per-element weights are"
                        f" written for at most {_MAX_ELEMENT_WEIGHTS})"
                    )
            else:
                scale_lines = lambda sq: [  # noqa: E731
                    *_weight_vector_lines(sz, elem_w),
                    f"  vector[{sz}] s_sub_weft = sig_weft * inv_sqrt(1.0 + w_weft * {sq});",
                ]
                weight_note = f" with one centering weight per element ({min(elem_w):.4g} to {max(elem_w):.4g})"
            times = "*" if elem_w is None else ".*"
            log_s_sub = f"({sz}) * log(s_sub_weft)" if elem_w is None else "sum(log(s_sub_weft))"

            # Case 5a: Scale-only funnel (`mu_e` has no parameter dependency, e.g. Neal's funnel `x ~ normal(0, exp(0.5*q))`)
            if not mu_dep and sig_dep:
                z_nm = f"z_{grp_nm}"
                new_param_decls[grp_nm] = [f"vector[{sz}] {z_nm};"]
                transformed_names.add(grp_nm)
                decl_line = (
                    f"vector{'<lower=0>' if is_lognormal else ''}[{sz}] {grp_nm};"
                    if is_1d_vec
                    else f"array[{sz}] real{'<lower=0>' if is_lognormal else ''} {grp_nm};"
                )
                assign_lines = (
                    [
                        f"  vector[{sz}] log_grp_weft = ({mu_e}) + s_sub_weft {times} {z_nm};",
                        f"  {grp_nm} = {'exp(log_grp_weft)' if is_1d_vec else 'to_array_1d(exp(log_grp_weft))'};",
                        f"  jacobian += {log_s_sub} + sum(log_grp_weft);",
                    ]
                    if is_lognormal
                    else [
                        f"  {grp_nm} = {'(' + mu_e + ') + s_sub_weft ' + times + ' ' + z_nm if is_1d_vec else 'to_array_1d((' + mu_e + ') + s_sub_weft ' + times + ' ' + z_nm + ')'};",
                        f"  jacobian += {log_s_sub};",
                    ]
                )
                tp_Stages.append(
                    (
                        30,
                        [
                            decl_line,
                            "{",
                            f"  real sig_weft = {sig_e};",
                            *scale_lines("square(sig_weft)"),
                            *assign_lines,
                            "}",
                        ],
                    )
                )
                applied.append(
                    AppliedReparameterization(
                        kind="partial_centered_s2z",
                        target_params=(grp_nm,),
                        new_params=(z_nm,),
                        description=f"Non-centered scale funnel on {grp_nm} (scale={sig_e}){weight_note}.",
                    )
                )
                continue

            # Check whether `mu_e` is a likelihood-free scalar parameter with a `normal(m0, s0)` prior:
            mu_nm = mu_e
            conj_mu = False
            m0_e, s0_e = "0.0", "1.0"
            if (
                _enabled("conjugate_hypermean", tricks)
                and re.fullmatch(r"[A-Za-z_]\w*", mu_nm)
                and mu_nm in decls_by_name
                and mu_nm not in transformed_names
                and decls_by_name[mu_nm].type_kw == "real"
                and not decls_by_name[mu_nm].array_size
                and not ("lower=" in decls_by_name[mu_nm].constraint or "upper=" in decls_by_name[mu_nm].constraint)
                and not re.search(rf"\b{re.escape(mu_nm)}\b", tp_body_clean)
            ):
                mu_priors = [
                    args_m
                    for lhs_m, args_m, _ in _iter_dist_calls(model_clean, "normal")
                    if lhs_m == mu_nm and len(args_m) == 2
                ]
                total_mu = len(re.findall(rf"\b{re.escape(mu_nm)}\b", model_clean))
                if len(mu_priors) == 1 and total_mu == 2:
                    m0_e, s0_e = mu_priors[0][0], mu_priors[0][1]
                    if _is_scalar_expr(m0_e) and _is_scalar_expr(s0_e):
                        conj_mu = True

            decl_grp_line = (
                f"vector{'<lower=0>' if is_lognormal else ''}[{sz}] {grp_nm};"
                if is_1d_vec
                else f"array[{sz}] real{'<lower=0>' if is_lognormal else ''} {grp_nm};"
            )

            resolved_sz = _resolve_int_size(sz, data, strip_stan_comments(blocks["transformed data"][2]) if "transformed data" in blocks else "")

            # Case 5b: Size-2 vector -> parameterize relative to one reference parameter instead of sum_to_zero_vector[2].
            if resolved_sz == 2 and _enabled("relative_pair_reparam", tricks):
                ref_first = True
                if insights is not None and len(insights.parameter_names) == len(insights.conditional_scales):
                    cond_map = dict(zip(insights.parameter_names, insights.conditional_scales))
                    c1 = cond_map.get(f"{grp_nm}.1")
                    c2 = cond_map.get(f"{grp_nm}.2")
                    if c1 is not None and c2 is not None and c2 < c1:
                        ref_first = False

                zref_nm = f"z_ref_{grp_nm}"
                zrel_nm = f"z_rel_{grp_nm}"
                new_param_decls[grp_nm] = [
                    f"real {zref_nm};",
                    f"real {zrel_nm};",
                ]
                transformed_names.add(grp_nm)

                first_v, second_v = ("g_ref_weft", "g_rel_weft") if ref_first else ("g_rel_weft", "g_ref_weft")
                pair_assign = (
                    [f"  {grp_nm} = {'[exp(' + first_v + '), exp(' + second_v + ')]' + chr(39) if is_1d_vec else '{exp(' + first_v + '), exp(' + second_v + ')}'};"]
                    if is_lognormal
                    else [f"  {grp_nm} = {'[' + first_v + ', ' + second_v + ']' + chr(39) if is_1d_vec else '{' + first_v + ', ' + second_v + '}'};"]
                )
                jac_extra = " + g_ref_weft + g_rel_weft" if is_lognormal else ""

                if conj_mu:
                    zmu_nm = f"z_mu_{mu_nm}"
                    new_param_decls[mu_nm] = [f"real {zmu_nm};"]
                    transformed_names.add(mu_nm)
                    tp_Stages.append(
                        (
                            30,
                            [
                                decl_grp_line,
                                f"real {mu_nm};",
                                "{",
                                f"  real sig_weft = {sig_e};",
                                f"  real s0_sq_weft = square({s0_e});",
                                "  real sig_sq_weft = square(sig_weft);",
                                "  real v_ref_weft = s0_sq_weft + sig_sq_weft;",
                                f"  real s_ref_weft = sqrt(v_ref_weft / (1.0 + {tau_val} * v_ref_weft));",
                                "  real v_rel_raw_weft = sig_sq_weft * (2.0 * s0_sq_weft + sig_sq_weft) / v_ref_weft;",
                                f"  real s_rel_weft = sqrt(v_rel_raw_weft / (1.0 + {tau_val} * v_rel_raw_weft));",
                                f"  real g_ref_weft = ({m0_e}) + s_ref_weft * {zref_nm};",
                                f"  real m_rel_weft = -(sig_sq_weft / v_ref_weft) * (g_ref_weft - ({m0_e}));",
                                f"  real g_rel_weft = g_ref_weft + m_rel_weft + s_rel_weft * {zrel_nm};",
                                *pair_assign,
                                "  real bar_weft = 0.5 * (g_ref_weft + g_rel_weft);",
                                "  real denom_weft = sig_sq_weft + 2.0 * s0_sq_weft;",
                                "  real v_mu_weft = (s0_sq_weft * sig_sq_weft) / denom_weft;",
                                f"  real m_mu_weft = (sig_sq_weft * ({m0_e}) + 2.0 * s0_sq_weft * bar_weft) / denom_weft;",
                                f"  {mu_nm} = m_mu_weft + sqrt(v_mu_weft) * {zmu_nm};",
                                f"  jacobian += log(s_ref_weft) + log(s_rel_weft) + 0.5 * log(v_mu_weft){jac_extra};",
                                "}",
                            ],
                        )
                    )
                    applied.append(
                        AppliedReparameterization(
                            kind="relative_pair_reparam",
                            target_params=(mu_nm, grp_nm),
                            new_params=(zmu_nm, zref_nm, zrel_nm),
                            description=(
                                f"Parameterized 2-element {grp_nm} relative to {grp_nm}[{1 if ref_first else 2}] "
                                f"and conditioned hypermean {mu_nm} (avoiding sum_to_zero_vector[2] coupling){weight_note}."
                            ),
                        )
                    )
                else:
                    tp_Stages.append(
                        (
                            30,
                            [
                                decl_grp_line,
                                "{",
                                f"  real sig_weft = {sig_e};",
                                f"  real s_ref_weft = sig_weft / sqrt(1.0 + {tau_val} * square(sig_weft));",
                                "  real s_rel_weft = sqrt2() * s_ref_weft;",
                                f"  real g_ref_weft = ({mu_e}) + s_ref_weft * {zref_nm};",
                                f"  real g_rel_weft = g_ref_weft + s_rel_weft * {zrel_nm};",
                                *pair_assign,
                                f"  jacobian += log(s_ref_weft) + log(s_rel_weft){jac_extra};",
                                "}",
                            ],
                        )
                    )
                    applied.append(
                        AppliedReparameterization(
                            kind="relative_pair_reparam",
                            target_params=(grp_nm,),
                            new_params=(zref_nm, zrel_nm),
                            description=(
                                f"Parameterized 2-element {grp_nm} relative to {grp_nm}[{1 if ref_first else 2}] "
                                f"instead of sum_to_zero_vector[2]{weight_note}."
                            ),
                        )
                    )
                continue

            zb_nm = f"z_bar_{grp_nm}"
            zs_nm = f"z_subj_{grp_nm}"
            new_param_decls[grp_nm] = [
                f"real {zb_nm};",
                f"sum_to_zero_vector[{sz}] {zs_nm};",
            ]
            transformed_names.add(grp_nm)

            if conj_mu:
                zmu_nm = f"z_mu_{mu_nm}"
                new_param_decls[mu_nm] = [f"real {zmu_nm};"]
                transformed_names.add(mu_nm)
                # With one scale the sum-to-zero deviations leave bar_weft as the block mean. With
                # one scale per element they do not, so the first coordinate is an anchor and the
                # block mean that the hypermean is conditioned on is computed from the effects.
                if elem_w is None:
                    centre_lines = [f"  real bar_weft = ({m0_e}) + s_bar_weft * {zb_nm};"]
                    effects = f"bar_weft + s_sub_weft * {zs_nm}"
                else:
                    centre_lines = [
                        f"  vector[{sz}] dev_weft = s_sub_weft .* {zs_nm};",
                        f"  real anchor_weft = ({m0_e}) + s_bar_weft * {zb_nm};",
                        "  real bar_weft = anchor_weft + mean(dev_weft);",
                    ]
                    effects = "anchor_weft + dev_weft"
                grp_assign = (
                    [
                        f"  vector[{sz}] log_grp_weft = {effects};",
                        f"  {grp_nm} = {'exp(log_grp_weft)' if is_1d_vec else 'to_array_1d(exp(log_grp_weft))'};",
                    ]
                    if is_lognormal
                    else [
                        f"  {grp_nm} = {effects if is_1d_vec else 'to_array_1d(' + effects + ')'};",
                    ]
                )
                jac_extra = " + sum(log_grp_weft)" if is_lognormal else ""
                # |det| of (z_bar, z_subj) -> effects is s_bar * prod(s_i) * sum(1 / s_i) / sqrt(K),
                # which is s_bar * s^(K-1) * sqrt(K) when every s_i equals s.
                jac_block = (
                    f"0.5 * log({sz}) + log(s_bar_weft) + (({sz}) - 1) * log(s_sub_weft)"
                    if elem_w is None
                    else f"-0.5 * log({sz}) + log(s_bar_weft) + sum(log(s_sub_weft)) + log(sum(inv(s_sub_weft)))"
                )
                tp_Stages.append(
                    (
                        30,
                        [
                            decl_grp_line,
                            f"real {mu_nm};",
                            "{",
                            f"  real sig_weft = {sig_e};",
                            f"  real s0_sq_weft = square({s0_e});",
                            "  real sig_sq_weft = square(sig_weft);",
                            f"  real s_bar_weft = sqrt(s0_sq_weft + sig_sq_weft / ({sz}));",
                            *scale_lines("sig_sq_weft"),
                            *centre_lines,
                            *grp_assign,
                            f"  real denom_weft = sig_sq_weft + ({sz}) * s0_sq_weft;",
                            "  real v_mu_weft = (s0_sq_weft * sig_sq_weft) / denom_weft;",
                            f"  real m_mu_weft = (sig_sq_weft * ({m0_e}) + ({sz}) * s0_sq_weft * bar_weft) / denom_weft;",
                            f"  {mu_nm} = m_mu_weft + sqrt(v_mu_weft) * {zmu_nm};",
                            f"  jacobian += {jac_block} + 0.5 * log(v_mu_weft){jac_extra};",
                            "}",
                        ],
                    )
                )
                applied.append(
                    AppliedReparameterization(
                        kind="conjugate_hypermean",
                        target_params=(mu_nm, grp_nm),
                        new_params=(zmu_nm, zb_nm, zs_nm),
                        description=(
                            f"Conditioned hypermean {mu_nm} on sample mean of {grp_nm} and split {grp_nm} "
                            f"via partial-centered s2z{weight_note}."
                        ),
                    )
                )
            else:
                effects = f"({mu_e}) + s_bar_weft * {zb_nm} + s_sub_weft {times} {zs_nm}"
                grp_assign = (
                    [
                        f"  vector[{sz}] log_grp_weft = {effects};",
                        f"  {grp_nm} = {'exp(log_grp_weft)' if is_1d_vec else 'to_array_1d(exp(log_grp_weft))'};",
                    ]
                    if is_lognormal
                    else [
                        f"  {grp_nm} = {effects if is_1d_vec else 'to_array_1d(' + effects + ')'};",
                    ]
                )
                jac_extra = " + sum(log_grp_weft)" if is_lognormal else ""
                jac_block = (
                    f"0.5 * log({sz}) + log(s_bar_weft) + (({sz}) - 1) * log(s_sub_weft)"
                    if elem_w is None
                    else f"-0.5 * log({sz}) + log(s_bar_weft) + sum(log(s_sub_weft)) + log(sum(inv(s_sub_weft)))"
                )
                tp_Stages.append(
                    (
                        30,
                        [
                            decl_grp_line,
                            "{",
                            f"  real sig_weft = {sig_e};",
                            *scale_lines("square(sig_weft)"),
                            f"  real s_bar_weft = sig_weft / sqrt({sz});",
                            *grp_assign,
                            f"  jacobian += {jac_block}{jac_extra};",
                            "}",
                        ],
                    )
                )
                applied.append(
                    AppliedReparameterization(
                        kind="partial_centered_s2z",
                        target_params=(grp_nm,),
                        new_params=(zb_nm, zs_nm),
                        description=(
                            f"Split {grp_nm} into sample mean + partial-centered sum_to_zero_vector[{sz}]{weight_note}."
                        ),
                    )
                )

    # 6. Explicit 2-element sum_to_zero_vector[2] declarations in general Stan programs:
    if _enabled("relative_pair_reparam", tricks):
        td_clean_s2 = strip_stan_comments(blocks["transformed data"][2]) if "transformed data" in blocks else ""
        gq_clean_s2 = strip_stan_comments(blocks["generated quantities"][2]) if "generated quantities" in blocks else ""
        usage_corpus = tp_body_clean + "\n" + model_clean
        full_corpus = usage_corpus + "\n" + gq_clean_s2
        for pname in param_order:
            if pname in transformed_names:
                continue
            d_p = decls_by_name[pname]
            if d_p.type_kw != "sum_to_zero_vector" or d_p.constraint or d_p.array_size:
                continue
            if _resolve_int_size(d_p.size_expr, data, td_clean_s2) != 2:
                continue

            # Check if paired with an unconstrained scalar intercept `alpha + beta[...]`:
            partner_alpha: str | None = None
            for cand_a in param_order:
                if cand_a == pname or cand_a in transformed_names:
                    continue
                d_a = decls_by_name[cand_a]
                if d_a.type_kw == "real" and not d_a.array_size and not d_a.constraint:
                    if re.search(
                        rf"\b{re.escape(cand_a)}\s*\+\s*{re.escape(pname)}\b|\b{re.escape(pname)}(?:\s*\[[^\]]+\])?\s*\+\s*{re.escape(cand_a)}\b",
                        usage_corpus,
                    ):
                        partner_alpha = cand_a
                        break

            if partner_alpha is not None:
                eta_nm = f"eta_ref_{partner_alpha}"
                del_nm = f"delta_{pname}"
                new_param_decls[partner_alpha] = [f"real {eta_nm};"]
                new_param_decls[pname] = [f"real {del_nm};"]
                transformed_names.update((partner_alpha, pname))
                tp_Stages.append(
                    (
                        10,
                        [
                            f"real {partner_alpha} = {eta_nm} + 0.5 * {del_nm};",
                            f"vector[2] {pname} = [-0.5 * {del_nm}, 0.5 * {del_nm}]';",
                            "jacobian += -0.5 * log2();",
                        ],
                    )
                )
                applied.append(
                    AppliedReparameterization(
                        kind="relative_pair_reparam",
                        target_params=(partner_alpha, pname),
                        new_params=(eta_nm, del_nm),
                        description=(
                            f"Parameterized ({partner_alpha}, sum_to_zero_vector[2] {pname}) via reference level "
                            f"{eta_nm} = {partner_alpha} + {pname}[1] and relative offset {del_nm} = {pname}[2] - {pname}[1]."
                        ),
                    )
                )
                continue

            # Otherwise, if `pname` only enters shift-invariant calls (softmax, log_softmax, categorical_logit*, normal_centered_lpdf):
            total_uses = len(re.findall(rf"\b{re.escape(pname)}\b", full_corpus))
            shift_inv_uses = (
                len(re.findall(rf"\b(?:softmax|log_softmax)\s*\(\s*{re.escape(pname)}\s*\)", full_corpus))
                + len(re.findall(rf"\bcategorical_logit\w*\s*\([^|]+\|\s*{re.escape(pname)}\s*\)", full_corpus))
                + len(re.findall(rf"\bnormal_centered_lpdf\s*\(\s*{re.escape(pname)}\s*\|", full_corpus))
            )
            if total_uses > 0 and total_uses == shift_inv_uses:
                del_nm = f"delta_{pname}"
                new_param_decls[pname] = [f"real {del_nm};"]
                transformed_names.add(pname)
                tp_Stages.append(
                    (
                        10,
                        [
                            f"vector[2] {pname} = [{del_nm}, 0.0]';",
                            "jacobian += -0.5 * log2();",
                        ],
                    )
                )
                applied.append(
                    AppliedReparameterization(
                        kind="relative_pair_reparam",
                        target_params=(pname,),
                        new_params=(del_nm,),
                        description=f"Replaced sum_to_zero_vector[2] {pname} with relative offset [{del_nm}, 0.0]'.",
                    )
                )

    if not applied:
        out_p = Path(output_path) if output_path is not None else None
        if out_p is not None:
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(source)
        return StanReparamResult(stan_code=source, original_code=source, applied=(), output_path=out_p)

    # Assemble new parameters block and transformed parameters block.
    param_lines = [""]
    for it in parsed_items:
        if isinstance(it, _ParamDecl):
            for line in new_param_decls[it.name]:
                param_lines.append("  " + line)
        else:
            param_lines.append("  " + it)
    param_lines.append("")
    new_params_txt = "\n".join(param_lines)

    tp_Stages.sort(key=lambda pair: pair[0])
    injected_tp = "\n".join("  " + ln for _, st_lines in tp_Stages for ln in st_lines)

    p_s, p_e, _ = blocks["parameters"]
    if "transformed parameters" in blocks:
        tp_s, tp_e, tp_orig = blocks["transformed parameters"]
        new_tp_txt = "\n" + injected_tp + "\n" + tp_orig.lstrip("\n")
        new_code = source[:p_s] + new_params_txt + source[p_e:tp_s] + new_tp_txt + source[tp_e:]
    else:
        m_hdr = re.search(r"\bmodel\s*\{", source[p_e:])
        assert m_hdr is not None
        insert_at = p_e + m_hdr.start()
        tp_block = f"transformed parameters {{\n{injected_tp}\n}}\n"
        new_code = source[:p_s] + new_params_txt + source[p_e:insert_at] + tp_block + source[insert_at:]

    out_p = Path(output_path) if output_path is not None else None
    if out_p is not None:
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(new_code)

    return StanReparamResult(
        stan_code=new_code,
        original_code=source,
        applied=tuple(applied),
        output_path=out_p,
    )
