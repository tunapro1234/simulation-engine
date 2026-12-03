"""Simple logistic predictor: a small-data bar for M2. One logistic regression per category on two numbers per person
(log(1 + purchases in the last 365 days), days since the last purchase in that category, capped at 365, in years),
lightly regularised, so a few labelled people cannot overfit it the way 200 LightGBM trees can.
Training as in lightgbm: features at a fake cutoff period_days back, labels = bought in the next period_days days, labels
from data["labelled"] open people only (model/predictor/labelled.py); then the same features at the real cutoff.
Input: data (the load() dict; never target), write_persona (unused). Output: person, category, probability."""
import numpy as np
import pandas as pd

from model.predictor.labelled import labelled
from model.predictor.lightgbm.predict import bought_in, features

CAP_DAYS = 365  # recency cap: "not in the last year" and "never" look the same
L2 = 1.0        # penalty on every weight; the intercept is pulled towards the pooled rate of all categories, slopes towards 0
ITERATIONS = 25


def inputs(f) -> np.ndarray:
    recency = np.minimum(f["days_since_last_purchase"], CAP_DAYS) / 365
    return np.column_stack([np.ones(len(f)), np.log1p(f["last_365_days"]), recency])


def objective(X, y, w, prior):
    z = X @ w
    return (y * z - np.logaddexp(0, z)).sum() - L2 / 2 * ((w - prior) ** 2).sum()


def fit(X, y, prior):
    """Penalised logistic regression by Newton steps: maximises the log-likelihood minus L2/2 * |w - prior|^2.
    Each step is halved until the objective does not drop: a full Newton step can overshoot and diverge (3 Dec:
    NUTRITIONAL_SUPPLEMENT at n = 50 and 100, draw 3, ended at probability 1 for everyone)."""
    w = prior.copy()
    for _ in range(ITERATIONS):
        p = 1 / (1 + np.exp(-X @ w))
        gradient = X.T @ (y - p) - L2 * (w - prior)
        hessian = X.T @ (X * (p * (1 - p))[:, None]) + L2 * np.eye(len(w))
        step, before = np.linalg.solve(hessian, gradient), objective(X, y, w, prior)
        while objective(X, y, w + step, prior) < before and np.abs(step).max() > 1e-10:
            step /= 2
        w += step
    return w


def predict(data, write_persona=None) -> pd.DataFrame:
    people, history, categories = list(data["people"]["person"]), data["history"], list(data["categories"])
    cutoff, days = data["cutoff"], pd.Timedelta(days=data["period_days"])
    p = data["people"]
    open_people = p[p["split"] == "open"] if "split" in p else p
    reference = list(open_people["person"])
    train = list(labelled(open_people, data.get("labelled"))["person"])

    X = features(history, train, categories, cutoff - days, days, reference)
    y = bought_in(history, train, categories, cutoff - days, cutoff).reindex(X.index).to_numpy()
    rate = np.clip(y.mean(), 1e-3, 1 - 1e-3)
    prior = np.array([np.log(rate / (1 - rate)), 0.0, 0.0])
    X_now = features(history, people, categories, cutoff, days, reference)
    result = X_now.index.to_frame(index=False)
    result["probability"] = 0.0
    for c in categories:
        train_rows = X.index.get_level_values("category") == c
        w = fit(inputs(X[train_rows]), y[train_rows], prior)
        now_rows = (result["category"] == c).to_numpy()
        result.loc[now_rows, "probability"] = 1 / (1 + np.exp(-inputs(X_now[now_rows]) @ w))
    return result
