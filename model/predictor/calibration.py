"""Shared calibration steps for the calibrated predictors (numbers_as_text_calibrated, attention_steering, llm_calibrated).
Everything here is fitted on open people's labels at a fake cutoff and then applied to test answers. Plain numpy, no torch.
- fit: two-parameter logistic fit P = sigmoid(a * logit(raw) + b) (Platt); with prior and strength, a ridge pull toward prior.
- fit_by_group / choose_strength: one Platt fit per group (category), pulled toward the pooled fit; the pull is chosen by
  cross-validation over people.
- isotonic: a monotone step function from raw probability to rate (pool adjacent violators).
- own_rate: the person's own past rate per category (share of earlier period_days windows with a purchase; days is an int)."""
import numpy as np
import pandas as pd

STRENGTHS = [1.0, 10.0, 100.0, 1000.0, 10000.0]  # candidate pulls toward the pooled fit
FOLDS = 5


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def fit(z, y, steps=30, prior=None, strength=0.0) -> np.ndarray:
    """Logistic regression of y on z (slope and intercept) by Newton's method; returns [a, b]. With a prior, the loss gets
    strength/2 * |w - prior|^2 (strength 0: the plain fit)."""
    X, w = np.stack([z, np.ones_like(z)], 1), np.array([1.0, 0.0])
    prior = w.copy() if prior is None else np.asarray(prior, float)
    for _ in range(steps):
        p = sigmoid(X @ w)
        hessian = (X * (p * (1 - p))[:, None]).T @ X + (strength + 1e-9) * np.eye(2)
        w -= np.linalg.solve(hessian, X.T @ (p - y) + strength * (w - prior))
    return w


def fit_by_group(z, y, group, strength) -> tuple:
    """(pooled [a, b], {group: [a, b]}): each group's fit is pulled toward the pooled one with the given strength."""
    pooled = fit(z, y)
    return pooled, {g: fit(z[group == g], y[group == g], prior=pooled, strength=strength) for g in np.unique(group)}


def apply_by_group(z, group, pooled, fits) -> np.ndarray:
    a = np.array([fits.get(g, pooled)[0] for g in group])
    b = np.array([fits.get(g, pooled)[1] for g in group])
    return sigmoid(a * z + b)


def choose_strength(z, y, group, person) -> float:
    """The strength with the lowest held-out Brier, FOLDS-fold over people (all rows of a person in one fold)."""
    people = np.unique(person)
    fold = dict(zip(people, np.random.default_rng(0).permutation(len(people)) % FOLDS))
    f = np.array([fold[p] for p in person])
    brier = []
    for s in STRENGTHS:
        err = 0.0
        for k in range(FOLDS):
            pooled, fits = fit_by_group(z[f != k], y[f != k], group[f != k], s)
            err += ((apply_by_group(z[f == k], group[f == k], pooled, fits) - y[f == k]) ** 2).sum()
        brier.append(err / len(y))
    return STRENGTHS[int(np.argmin(brier))]


def isotonic(x, y) -> tuple:
    """Pool adjacent violators: returns (knots, values) of the non-decreasing fit; apply with np.interp(new, knots, values)."""
    order = np.argsort(x, kind="stable")
    xs, ys = x[order], y[order].astype(float)
    blocks = []  # [sum of y, count, max x]
    for xi, yi in zip(xs, ys):
        blocks.append([yi, 1, xi])
        while len(blocks) > 1 and blocks[-2][0] / blocks[-2][1] >= blocks[-1][0] / blocks[-1][1]:
            s, n, top = blocks.pop()
            blocks[-1] = [blocks[-1][0] + s, blocks[-1][1] + n, top]
    return np.array([b[2] for b in blocks]), np.array([b[0] / b[1] for b in blocks])


def own_rate(history, people, categories, cutoff, days) -> pd.Series:
    """Per person x category: the share of the period_days windows counted back from the cutoff, since the person's first
    purchase, that hold at least one purchase in the category (0 for someone with no history)."""
    h = history[(history["date"] < cutoff) & history["person"].isin(people)]
    window = (cutoff - h["date"]).dt.days // days
    n = (window.groupby(h["person"]).max() + 1).reindex(people).fillna(1)
    hit = window.groupby([h["person"], h["category"]]).nunique()
    grid = pd.MultiIndex.from_product([people, categories], names=["person", "category"])
    rate = hit.reindex(grid).fillna(0) / n.reindex(grid.get_level_values("person")).to_numpy()
    return rate.rename("own_rate")
