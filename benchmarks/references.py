"""Regenerate the five supplementary references independently of the timed samplers."""
import argparse
import io
import json
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
from arviz_stats.base import array_stats as stats
from scipy.integrate import quad
from scipy.optimize import brentq
from scipy.special import betaln, expit, gammaln, log_expit, logsumexp

from weftmc import StanTarget
from weftmc.bridge import load_batch
from .protocol import bracket, save
from .run import HERE, compile_case, sha


def read(path):
    return json.loads(Path(path).read_text())


def lock(path, value):
    if path.exists():
        if read(path) != value:
            raise ValueError(f"Reference record changed: {path}")
    else:
        save(path, value)


CAPTURE, SURVEY, TOPIC, GROWTH, BONES = (
    "M0_data-M0_model", "Survey_data-Survey_model", "three_docs1200-ldaK2",
    "loss_curves-losscurve_sislob", "bones_data-bones_model")
EXACT_SEED = {CAPTURE: 912601, SURVEY: 912607, TOPIC: 912613, BONES: 912623}
N = 6000


def log_choose(n, k):
    return gammaln(n + 1) - gammaln(k + 1) - gammaln(n - k + 1)


def beta_mixture(case, data, rng):
    if case == CAPTURE:
        y = np.asarray(data["y"])
        m, t = y.shape
        observed = np.count_nonzero(y.sum(axis=1))
        hidden = np.arange(m - observed + 1)
        present = observed + hidden
        a, b = present + 1, m - present + 1
        hits = y.sum()
        c, d = np.ones_like(present) * (hits + 1), t * present - hits + 1
        lw = log_choose(m - observed, hidden) + betaln(a, b) + betaln(c, d)
        shapes = {"omega": (a, b), "p": (c, d)}
    else:
        k = np.asarray(data["k"])
        n = np.arange(k.max(), data["nmax"] + 1)
        a, b = np.ones_like(n) * (k.sum() + 1), len(k) * n - k.sum() + 1
        lw = log_choose(n[:, None], k).sum(axis=1) + betaln(a, b)
        shapes = {"theta": (a, b)}
    w = np.exp(lw - logsumexp(lw))
    index = rng.choice(len(w), size=(8, N), p=w)
    draws, truth = {}, {}
    for name, (a, b) in shapes.items():
        draws[name] = rng.beta(a[index], b[index])
        truth[name] = (w @ (a / (a + b)), w @ (a * (a + 1) / ((a + b) * (a + b + 1))))
    return draws, truth, {"mixture_components": len(w)}


def graded_scores(data, rng):
    draws, truth, details = {}, {}, {}
    for child, grades in enumerate(data["grade"], 1):
        slope, intercept = [], []
        for grade, ncat, delta, cuts in zip(grades, data["ncat"], data["delta"], data["gamma"], strict=True):
            if grade < 0:
                continue
            if grade > 1:
                slope.append(delta)
                intercept.append(-delta * cuts[grade - 2])
            if grade < ncat:
                slope.append(-delta)
                intercept.append(delta * cuts[grade - 1])
        s, b = np.asarray(slope), np.asarray(intercept)

        def lp(x):
            x = np.asarray(x)
            return -0.5 * (x / 36) ** 2 + log_expit(x[..., None] * s + b).sum(axis=-1)

        def grad(x):
            return -x / 36 ** 2 + s @ expit(-(s * x + b))

        mode = brentq(grad, -1000., 1000.)
        probs = expit(mode * s + b)
        scale = 1 / np.sqrt(1 / 36 ** 2 + (s * s) @ (probs * (1 - probs)))
        lo, hi = mode - 2 * scale, mode + 2 * scale
        top = lp(mode) + 1e-11
        left, right = grad(lo), -grad(hi)
        mass = np.array([np.exp(lp(lo) + 1e-11 - top) / left, hi - lo,
                         np.exp(lp(hi) + 1e-11 - top) / right])
        accepted, proposed = [], 0
        size = 0
        while size < 8 * N:
            k = max(1000, 8 * N - size)
            part = rng.choice(3, k, p=mass / mass.sum())
            x = rng.uniform(lo, hi, k)
            upper = np.full(k, top)
            for flag, edge, rate, sign in [(0, lo, left, -1), (2, hi, right, 1)]:
                pick = part == flag
                x[pick] = edge + sign * rng.exponential(1 / rate, pick.sum())
                upper[pick] = lp(edge) - rate * abs(x[pick] - edge) + 1e-11
            log_accept = lp(x) - upper
            if np.max(log_accept) > 1e-9:
                raise ArithmeticError("Invalid log-concave envelope")
            keep = x[np.log(rng.random(k)) < log_accept]
            accepted.append(keep)
            size += len(keep)
            proposed += k
        # Center and scale the integration variable so narrow peaks are resolved.
        def integral(power):
            return quad(lambda z: float((mode + scale * z) ** power * np.exp(lp(mode + scale * z) - top)),
                        -np.inf, np.inf, epsabs=1e-10, epsrel=1e-10)[0]

        name = f"theta[{child}]"
        norm = integral(0)
        draws[name] = np.concatenate(accepted)[:8 * N].reshape(8, N)
        truth[name] = (integral(1) / norm, integral(2) / norm)
        details[name] = {"mode": mode, "proposal_acceptance": size / proposed}
    return draws, truth, details


def conditional_index(cdf, prefix, rng):
    u = rng.random(len(prefix))
    result = np.empty(len(prefix), dtype=int)
    for i in range(0, len(prefix), 1000):
        j = slice(i, i + 1000)
        result[j] = (cdf[prefix[j]] < u[j, None]).sum(axis=1)
    return result


def topic_reference(data, rng, model):
    counts = np.zeros((data["M"], data["V"]), dtype=int)
    np.add.at(counts, (np.array(data["doc"]) - 1, np.array(data["w"]) - 1), 1)
    if counts.shape != (3, 3) or np.count_nonzero(counts) != 4:
        raise ValueError("The exact topic reference requires the registered four-cell dataset")
    A, B, C, D = (int(v) for v in (counts[0, 0], counts[0, 1], counts[1, 1], counts[2, 2]))
    total = A + B + C + D
    if total != counts.sum() or min(A, B, C, D) == 0:
        raise ValueError("Wrong allocation layout")
    # Cancel binomial multiplicities against the single-cell document and word integrals.
    a, b, c = np.ogrid[:A + 1, :B + 1, :C + 1]
    t, d = np.ogrid[:A + B + C + 1, :D + 1]
    ld = gammaln(d + 1) + gammaln(D - d + 1) - gammaln(t + d + 3) - gammaln(total - t - d + 3)
    ld_sum = logsumexp(ld, axis=1)
    pd = np.exp(ld - ld_sum[:, None])
    t3 = a + b + c
    lc = gammaln(b + c + 1) + gammaln(B + C - b - c + 1) + ld_sum[t3]
    lc_sum = logsumexp(lc, axis=2)
    pc = np.exp(lc - lc_sum[..., None])
    a2, b2 = np.ogrid[:A + 1, :B + 1]
    lab = log_choose(B, b2) + gammaln(a2 + b2 + 1) + gammaln(A + B - a2 - b2 + 1)
    p_ab = np.exp(lab + lc_sum - logsumexp(lab + lc_sum))
    np.testing.assert_allclose(p_ab, p_ab[::-1, ::-1], rtol=1e-9, atol=1e-15)
    p_abc = p_ab[..., None] * pc
    flat_ab = rng.choice(p_ab.size, size=8 * N, p=p_ab.ravel())
    aa, bb = np.unravel_index(flat_ab, p_ab.shape)
    cdf_c = np.cumsum(pc.reshape(-1, C + 1), axis=1)
    cdf_d = np.cumsum(pd, axis=1)
    cdf_c[:, -1], cdf_d[:, -1] = 1., 1.
    cc = conditional_index(cdf_c, flat_ab, rng)
    dd = conditional_index(cdf_d, aa + bb + cc, rng)
    draws, truth = {}, {}
    doc_counts = np.column_stack([aa + bb, cc, dd])
    doc_totals = (A + B, C, D)
    for m, n in enumerate(doc_totals):
        v = rng.beta(1 + doc_counts[:, m], 1 + n - doc_counts[:, m])
        if m == 0:
            raw_second = np.sum(p_ab * (1 + a2 + b2) * (2 + a2 + b2))
        elif m == 1:
            raw_second = np.sum(p_abc * (1 + c) * (2 + c))
        else:
            raw_second = np.sum(p_abc * (pd @ ((1 + d.ravel()) * (2 + d.ravel())))[t3])
        for k, x in enumerate((v, 1 - v), 1):
            name = f"theta[{m + 1},{k}]"
            draws[name] = x.reshape(8, N)
            truth[name] = (0.5, raw_second / ((n + 2) * (n + 3)))
    word_counts = np.column_stack([aa, bb + cc, dd])
    word_totals = np.array([A, B + C, D])
    for k, ns in enumerate((word_counts, word_totals - word_counts), 1):
        g = rng.gamma(1 + ns)
        phi = g / g.sum(axis=1, keepdims=True)
        for v in range(3):
            name = f"phi[{k},{v + 1}]"
            draws[name] = phi[:, v].reshape(8, N)
            if k == 2:
                truth[name] = truth[f"phi[1,{v + 1}]"]
                continue
            moments = []
            for power in (1, 2):
                denom = (t + d + 3) if power == 1 else (t + d + 3) * (t + d + 4)
                if v < 2:
                    ns = a if v == 0 else b + c
                    num = ns + 1 if power == 1 else (ns + 1) * (ns + 2)
                    moments.append(np.sum(p_abc * num * np.sum(pd / denom, axis=1)[t3]))
                else:
                    num = d + 1 if power == 1 else (d + 1) * (d + 2)
                    moments.append(np.sum(p_abc * np.sum(pd * num / denom, axis=1)[t3]))
            truth[name] = moments

    # Compare two independently expressed allocation masses, including allocations far from a mode.
    xs = np.array([rng.integers(n + 1, size=512) for n in (A, B, C, D)])
    i, j, k, h = xs
    words = np.array([i, j + k, h])
    summed = xs.sum(axis=0)
    direct = sum(log_choose(n, z) for n, z in zip((A, B, C, D), xs, strict=True))
    for n, z in zip(doc_totals, (i + j, k, h), strict=True):
        direct += betaln(z + 1, n - z + 1)
    for w in (words, word_totals[:, None] - words):
        direct += gammaln(w + 1).sum(axis=0) - gammaln(w.sum(axis=0) + 3)
    diff = direct - (lab[i, j] + gammaln(j + k + 1) + gammaln(B + C - j - k + 1) + ld[summed - h, h])
    if np.ptp(diff) > 1e-8:
        raise ValueError("Factored allocation mass differs from the Dirichlet integrals")
    target = StanTarget(model["library"], model["data"], batch=load_batch())
    residuals = []
    for start in sorted(Path(model["inputs"]).glob("init-*.json")):
        init = read(start)
        native = target.model.param_unconstrain_json(start.read_text())
        stan_lp = target.model.log_density(native, propto=True, jacobian=False)
        residuals.append(stan_lp - np.sum(counts * np.log(np.array(init["theta"]) @ np.array(init["phi"]))))
    if np.ptp(residuals) > 1e-8:
        raise ValueError("Aggregated and token-level log likelihoods differ")
    return draws, truth, dict(nonzero_counts=[A, B, C, D], allocation_log_ratio_error=np.ptp(diff),
                              count_vs_stan_log_ratio_error=np.ptp(residuals))


def reference_hmc(folder, model, attempt):
    n, warmup, delta, depth = (6000, 2000, .99, 14) if attempt == 1 else (10000, 4000, .999, 16)
    seed = 940279 if attempt == 1 else 950281
    work = folder / f"attempt-{attempt}"
    work.mkdir(exist_ok=True)
    target = StanTarget(model["library"], model["data"], batch=load_batch())
    names = target.model.param_names()
    diagnostics = ["divergent__", "treedepth__", "energy__"]

    def one(chain):
        path = work / f"chain-{chain}.csv"
        command = [model["executable"], f"id={chain}", "sample", f"num_samples={n}", f"num_warmup={warmup}",
                   "adapt", f"delta={delta}", "algorithm=hmc", "engine=nuts", f"max_depth={depth}",
                   "metric=diag_e", "data", f"file={model['data']}",
                   f"init={Path(model['inputs']) / f'init-{chain + 8}.json'}", "random", f"seed={seed}",
                   "output", f"file={path}", "sig_figs=17", "refresh=0"]
        lock(work / f"command-{chain}.json", command)
        if not (work / f"complete-{chain}.json").exists():
            with (work / f"chain-{chain}.log").open("w") as log:
                subprocess.run(command, check=True, stdout=log, stderr=subprocess.STDOUT)
            lock(work / f"complete-{chain}.json", {"sha256": sha(path)})
        elif sha(path) != read(work / f"complete-{chain}.json")["sha256"]:
            raise ValueError(f"Reference chain changed: {path}")
        with path.open() as stream:
            header = next(s for s in stream if s.strip() and not s.startswith("#")).strip().split(",")
            used = [header.index(k) for k in (*names, *diagnostics)]
            a = np.loadtxt(stream, delimiter=",", comments="#", usecols=used, ndmin=2)
        if a.shape != (n, len(used)) or not np.isfinite(a).all():
            raise ValueError(f"Incomplete reference chain: {path}")
        div, tree, energy = a[:, -3:].T
        flags = dict(divergences=int(div.sum()), max_depth_fraction=float(np.mean(tree >= depth)),
                     bfmi=float(np.mean(np.diff(energy) ** 2) / np.var(energy)))
        return a[:, :-3], flags

    with ThreadPoolExecutor(max_workers=4) as pool:
        chains = list(pool.map(one, range(1, 9)))
    values = np.stack([v for v, _ in chains])
    return ({bracket(k): values[..., i] for i, k in enumerate(names)}, {},
            dict(seed=seed, draws=n, warmup=warmup, target_accept=delta, depth=depth,
                 chains=[flags for _, flags in chains]))


def qualify(draws, truth, details):
    rows = {}
    passed = all(f["divergences"] == 0 and f["max_depth_fraction"] <= .01 and f["bfmi"] >= .3
                 for f in details.get("chains", []))
    for name, x in draws.items():
        rows[name] = []
        for power in (1, 2):
            v = np.ascontiguousarray(x ** power)
            bulk = float(stats.ess(v, method="bulk"))
            tail = float(stats.ess(v, method="tail", prob=(.05, .95)))
            rhat = float(stats.rhat(v, method="rank"))
            se = float(stats.mcse(v, method="mean"))
            half_se = np.hypot(*(stats.mcse(y, method="mean") for y in (v[:4], v[4:])))
            split_z = float(abs(v[:4].mean() - v[4:].mean()) / half_se)
            ok = rhat <= 1.01 and min(bulk, tail) >= 1000 and split_z <= 5
            row = dict(moment=power, mcse=se, mean=float(v.mean()), rhat=rhat, bulk=bulk, tail=tail,
                       split_z=split_z)
            if truth:
                exact = float(truth[name][power - 1])
                exact_z = float(abs(v.mean() - exact) / se)
                row.update(exact=exact, exact_z=exact_z)
                ok = ok and exact_z <= 5
            row["passed"] = bool(ok)
            passed = passed and ok
            rows[name].append(row)
    return dict(qualified=bool(passed), details=details, moments=rows)


def build(out, cmdstan, cases):
    out.mkdir(parents=True, exist_ok=False)
    models = read(HERE / "panel.json")["models"]
    for case in cases:
        inputs = HERE / "cases" / case
        m = compile_case(case, models[case], out, cmdstan)
        m["data"] = str(inputs / "data.json")
        starts = out / "starts" / case
        starts.mkdir(parents=True)
        for i, entry in enumerate(read(inputs / "starts.json"), 1):
            save(starts / f"init-{i}.json", entry)
        m["inputs"] = str(starts)
        folder = out / "references" / case
        folder.mkdir(parents=True, exist_ok=True)
        data = read(m["data"])
        if case == GROWTH:
            for attempt in (1, 2):
                draws, truth, details = reference_hmc(folder, m, attempt)
                result = qualify(draws, truth, details)
                save(folder / f"qualification-attempt-{attempt}.json", result)
                if result["qualified"]:
                    break
        else:
            rng = np.random.default_rng(EXACT_SEED[case])
            if case in (SURVEY, CAPTURE):
                draws, truth, details = beta_mixture(case, data, rng)
            elif case == BONES:
                draws, truth, details = graded_scores(data, rng)
            else:
                draws, truth, details = topic_reference(data, rng, m)
            details.update(seed=EXACT_SEED[case], draws=N)
            result = qualify(draws, truth, details)
        target = StanTarget(m["library"], m["data"], batch=load_batch())
        if set(draws) != {bracket(k) for k in target.model.param_names()}:
            raise ValueError(f"Reference parameter names differ for {case}")
        archive = folder / "draws.json.zip"
        with ZipFile(archive, "w", compression=ZIP_DEFLATED, compresslevel=4) as z:
            with z.open("draws.json", "w") as binary, io.TextIOWrapper(binary, encoding="utf-8") as stream:
                json.dump([{key: x[i].tolist() for key, x in draws.items()} for i in range(8)],
                          stream, separators=(",", ":"), allow_nan=False)
        result["draws_sha256"] = sha(archive)
        result["panel_sha256"] = sha(HERE / "panel.json")
        save(folder / "qualification.json", result)
        print(case, "reference qualified" if result["qualified"] else "reference failed", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="New output directory")
    parser.add_argument("--cmdstan", type=Path, default=Path(os.getenv("CMDSTAN", Path.home() / ".cmdstan/cmdstan-2.40.0")))
    parser.add_argument("--case", action="append", choices=(CAPTURE, SURVEY, TOPIC, GROWTH, BONES))
    args = parser.parse_args()
    build(args.out.resolve(), args.cmdstan.resolve(), args.case or (GROWTH, CAPTURE, SURVEY, TOPIC, BONES))
