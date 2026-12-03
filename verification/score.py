"""Scoring: compares a prediction table with the purchases that really happened.
Input: prediction (person, category, probability), target (person, category, bought 0/1), optional baseline (the constant predictor's table),
optional weights (Series: weight per person, e.g. population weights; the three measures become weighted means, the charts stay unweighted).
Choosing people (e.g. test people only) is the caller's job: prediction and target must hold the same people.
Output: a dict. Three measures (brier, accuracy, share_error = category share error), each with a 95% interval;
if baseline is given, its measures under "constant" and the difference to it (prediction - constant, same people); and the data the site draws.
The interval comes from resampling people (one person's cells are not independent)."""
import numpy as np
import pandas as pd

RESAMPLES = 1000  # number of resamples
METRICS = ["brier", "accuracy", "share_error"]


def _matrix(table, column):
    """Turns the long table into a person × category matrix; pandas fails on duplicate cells."""
    return table.pivot(index="person", columns="category", values=column).sort_index().sort_index(axis=1)


def _measure(P, Y, w=None):
    """brier: squared probability error (lower is better). accuracy: hit rate at a 0.5 threshold (higher is better).
    share_error: mean absolute gap between expected and real buyer share per category (lower is better).
    w: optional weight per person (row); every measure becomes a weighted mean over people."""
    w = np.ones(len(Y)) if w is None else w
    mean = lambda X: (w @ X) / w.sum()  # weighted mean over people, per category
    return np.array([mean((P - Y) ** 2).mean(), mean(((P >= 0.5) == (Y == 1)).astype(float)).mean(),
                     np.abs(mean(P) - mean(Y)).mean()])


def _interval(value, samples):
    low, high = np.percentile(samples, [2.5, 97.5], axis=0)
    return {name: {"value": float(v), "low": float(lo), "high": float(hi)}
            for name, v, lo, hi in zip(METRICS, value, low, high)}


def _weights(weights, people):
    """A weight per person (Series indexed by person) as an array in the matrix's row order; None stays None.
    Matched on str(person), so int-id and str-id tables line up (see str_person)."""
    return None if weights is None else weights.set_axis(weights.index.map(str)).reindex(people.map(str)).to_numpy(float)


def str_person(table):
    """table with person as str: every pairing joins on str(person), so REES46 nodes saved with int ids (0740-0742) pair
    with later str-id nodes (omega-talp, 3 Dec). Amazon ids are already str: unchanged. None stays None."""
    return None if table is None else table.assign(person=table["person"].astype(str))


def values(prediction, target, weights=None) -> dict:
    """The three measures alone, no interval (used for each repeat)."""
    Y = _matrix(target, "bought")
    return dict(zip(METRICS, map(float, _measure(_matrix(prediction, "probability").to_numpy(float), Y.to_numpy(float),
                                                 _weights(weights, Y.index)))))


def score(prediction, target, baseline=None, weights=None) -> dict:
    Y = _matrix(target, "bought")
    w = _weights(weights, Y.index)
    assert w is None or not np.isnan(w).any(), "a scored person has no weight"
    tables = [_matrix(t, "probability") for t in ([prediction] if baseline is None else [prediction, baseline])]
    for P in tables:
        assert P.index.equals(Y.index) and P.columns.equals(Y.columns), "prediction grid differs from the target grid"
        assert P.notna().all().all() and Y.notna().all().all(), "missing cells"
        assert ((P >= 0) & (P <= 1)).all().all(), "probability outside 0-1"
    categories, Y = list(Y.columns), Y.to_numpy(float)
    P, *B = [t.to_numpy(float) for t in tables]

    r = np.random.default_rng(0)
    draws = [r.integers(0, len(Y), len(Y)) for _ in range(RESAMPLES)]
    result = {"n_people": len(Y), "n_categories": len(categories), "purchase_rate": float(Y.mean()),
              "weighted": w is not None, **_interval(_measure(P, Y, w), [_measure(P[i], Y[i], w if w is None else w[i]) for i in draws])}
    if B:
        W = [None if w is None else w[i] for i in draws]
        result["constant"] = _interval(_measure(B[0], Y, w), [_measure(B[0][i], Y[i], x) for i, x in zip(draws, W)])

    # Chart data. Calibration: predictions in 10 equal bins; for a good model, predicted ≈ actual.
    bins = np.minimum((P * 10).astype(int), 9)
    # Who to target: real purchase rate in the model's top 10% cells (ties broken at random).
    top = np.lexsort((r.random(P.size), -P.ravel()))[:P.size // 10]
    result["charts"] = {
        "top_tenth": {"model": float(Y.ravel()[top].mean()), "base": float(Y.mean())},
        "category": [{"category": str(c), "predicted": float(p), "actual": float(y)}
                     for c, p, y in zip(categories, P.mean(0), Y.mean(0))],
        "calibration": [{"predicted": float(P[bins == b].mean()), "actual": float(Y[bins == b].mean()),
                         "n": int((bins == b).sum())} for b in range(10) if (bins == b).any()]}
    return result
