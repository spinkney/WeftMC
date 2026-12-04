"""Recreate reference moments for the posteriors in the Walnutpie release table."""
import argparse
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from arviz_stats.base import array_stats as stats
from scipy.special import logsumexp, roots_legendre

from .run import HERE, sha


def published(path, physical):
    with ZipFile(path) as archive:
        member, = [s for s in archive.namelist() if s.endswith(".json") and not s.startswith("__MACOSX/")]
        chains = json.loads(archive.read(member))
    keys = list(physical) if set(physical).issubset(chains[0]) else list(chains[0])
    moments = {}
    for key in keys:
        values = np.array([c[key] for c in chains], dtype=float)
        moments[key] = [dict(mean=float(v.mean()), mcse=float(stats.mcse(v, method="mean")))
                        for v in (values, values * values)]
    return dict(draws_sha256=sha(path), moments=moments)


def dog_counts(data):
    y = np.array(data["y"], dtype=int)
    previous_hits = np.cumsum(y, axis=1) - y
    previous_misses = np.arange(y.shape[1]) - previous_hits
    x, group = np.unique(np.column_stack([previous_misses.ravel(), previous_hits.ravel()]),
                         axis=0, return_inverse=True)
    total = np.bincount(group)
    hits = np.bincount(group, weights=y.ravel())
    return x, total - hits, hits


def dog_loglik(points, counts):
    x, misses, hits = counts
    eta = np.asarray(points) @ x.T
    return -np.logaddexp(0, eta) @ misses - np.logaddexp(0, -eta) @ hits


def dog_moments(data, order):
    # Use the entire uniform prior rectangle. The sign flip puts both integration axes on [0, 100].
    knots = np.array([0., .125, .25, .5, 1., 2., 4., 8., 16., 32., 64., 100.])
    v, w = roots_legendre(order)
    half = np.diff(knots) / 2
    nodes = ((knots[:-1] + half)[:, None] + half[:, None] * v).ravel()
    weights = (half[:, None] * w).ravel()
    a, b = np.meshgrid(-nodes, nodes, indexing="ij")
    pairs = np.column_stack([a.ravel(), b.ravel()])
    counts = dog_counts(data)
    lp = np.concatenate([dog_loglik(pairs[i:i + 512], counts) for i in range(0, len(pairs), 512)])
    lw = lp + np.log((weights[:, None] * weights).ravel())
    prob = np.exp(lw - logsumexp(lw))
    return np.array([prob @ pairs, prob @ (pairs * pairs)]).T


def dogs_reference(data):
    orders = (16, 32, 48)
    estimates = [dog_moments(data, n) for n in orders]
    for coarse, fine in zip(estimates, estimates[1:]):
        np.testing.assert_allclose(coarse, fine, rtol=1e-9, atol=1e-10)
    return dict(method="Composite Gauss-Legendre quadrature over both uniform priors",
                orders=list(orders), estimates=[a.tolist() for a in estimates],
                moments={f"beta[{i}]": [dict(mean=float(v), mcse=0.) for v in row]
                         for i, row in enumerate(estimates[-1], 1)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("database", type=Path, help="PosteriorDB posterior_database at the registered revision")
    args = parser.parse_args()
    catalogue = json.loads((HERE / "walnutpie.json").read_text())
    for case, m in catalogue["models"].items():
        folder = HERE / "cases" / case
        if m["published"]:
            source = args.database / "reference_posteriors/draws/draws" / (m["reference_name"] + ".json.zip")
            result = published(source, m["parameter_names"])
        else:
            result = dogs_reference(json.loads((folder / "data.json").read_text()))
        saved = json.loads((folder / "reference.json").read_text())
        if saved != result:
            raise ValueError(f"{case}: reference inputs differ")
        print(case, "verified")


if __name__ == "__main__":
    main()
