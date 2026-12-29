"""Exploratory paired check with a learned ranking. Requires Python and NumPy."""
import math
from zipfile import ZipFile
import numpy as np
from replay import (ARCHIVE, ROOT, F, M, PLAN, batch, bootstrap, collect,
                    summarize, verify_inputs, write)

TRAIN = range(24)
TESTS = {"test": range(24, 48), "fonts": range(48, 52),
         "shift": range(52, 55), "both": [55]}
NAMES = ["intercept", "log_err", "height", *F, "second", "absent", "disagree", "broken"]
METHODS = ["confidence", "dual", "balance", "adaptive", "trained", "trained_update"]


def features(obs, key):
    page, field = key
    selected = page in obs.selected
    alt = obs.b.get(key)
    return [1.0, math.log(1.0 - obs.conf[key] + 1e-6), obs.height[key],
            *[field == x for x in F], selected, selected and alt is None,
            alt is not None and alt != obs.a[key], field in M and obs.initial[page]]


def fit(source):
    x, y = [], []
    for n in TRAIN:
        obs, gold, _ = batch(n, source)
        for key in sorted(obs.a):
            if obs.a[key] is not None:
                x.append(features(obs, key))
                y.append(int(obs.a[key] != gold[key]))
    X = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    mu = X[:, 1:3].mean(axis=0)
    sd = X[:, 1:3].std(axis=0)
    X[:, 1:3] = (X[:, 1:3] - mu) / sd
    reg = np.eye(X.shape[1])
    reg[0, 0] = 0.0
    beta = np.zeros(X.shape[1])
    beta[0] = math.log(y.mean() / (1.0 - y.mean()))

    def loss(b):
        z = X @ b
        return float(np.sum(np.logaddexp(0.0, z) - y * z) + 0.5 * (b @ reg @ b))

    # Newton step with backtracking. The intercept is not penalized.
    for _ in range(80):
        z = X @ beta
        prob = np.exp(-np.logaddexp(0, -z))
        grad = X.T @ (prob-y) + reg @ beta
        hessian = (X.T * (prob * (1-prob))) @ X + reg
        step = np.linalg.solve(hessian, grad)
        if grad @ step < 1e-12:
            break
        scale, cost = 1.0, loss(beta)
        while loss(beta - scale*step) > cost - 1e-4 * scale * (grad @ step):
            scale *= 0.5
            if scale < 1e-10:
                raise RuntimeError("line search did not converge")
        beta -= scale*step
    else:
        raise RuntimeError("fit did not converge")
    print("Nonempty fields, errors:", len(y), int(y.sum()), "max gradient:", np.max(np.abs(grad)))
    write(ROOT / "weights.csv",
          [dict(feature=name, beta=f"{beta[j]:.10g}",
                mean=f"{mu[j-1]:.10g}" if 1 <= j <= 2 else 0,
                sd=f"{sd[j-1]:.10g}" if 1 <= j <= 2 else 1)
           for j, name in enumerate(NAMES)])
    return beta, mu, sd


def scores(obs, model):
    # No test labels and no test-batch normalization. The last feature alone can change.
    beta, mu, sd = model
    keys = sorted(obs.a)
    X = np.asarray([features(obs, k) for k in keys], dtype=np.float64)
    X[:, 1:3] = (X[:, 1:3] - mu) / sd
    z = X[:, :-1] @ beta[:-1]
    return {(k, v): float(t + v * beta[-1]) for k, t in zip(keys, z)
            for v in (False, True)}


def main():
    verify_inputs()
    assert set(TRAIN).isdisjoint(n for ns in TESTS.values() for n in ns)
    rows = []
    with ZipFile(ARCHIVE) as src:
        model = fit(src)
        for ns in TESTS.values():
            for n in ns:
                obs, gold, _ = batch(n, src)
                sample, _ = collect(obs, gold, n, METHODS, scores(obs, model))
                rows.extend(sample)
    write(ROOT / "learned_by_batch.csv", rows)
    result = [dict(group=name, mode=m, budget=b, **summarize(rows, ns, m, b))
              for name, ns in TESTS.items() for m in METHODS for b in PLAN["checks"]]
    write(ROOT / "learned.csv", result)
    for name in TESTS:
        print(name, [(r["mode"], r["bad"], r["totals"]) for r in result
                     if r["group"] == name and r["budget"] == PLAN["primary"]])
    for first, last in [("balance", "adaptive"), ("trained", "trained_update"),
                        ("trained", "adaptive"), ("trained_update", "adaptive")]:
        def values(m):
            return [r["bad"] for r in rows if r["mode"] == m and
                    r["budget"] == PLAN["primary"] and r["batch"] < "b48"]
        d = [a-b for a,b in zip(values(first), values(last), strict=True)]
        print(first, "minus", last, "mean and 95% interval:", bootstrap(d))


if __name__ == "__main__":
    main()

