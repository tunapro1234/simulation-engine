"""weekly_error (plan 1201, omega-main 2 Dec): how close a forecast of weekly order totals comes to the real ones.
An order is a (person, day) pair (model/world/season.orders). Blocks are 7 days from the cutoff, period_days // 7 of them.
weekly_error = mean over the blocks of |forecast - real| / real, for the orders of the scored people (any category).
The forecast of each side is season.weekly(data, people, its constraints): the child with its own, the parent with the parent's.
Both sides use the same people and the same cutoff, so the comparison is paired; the people set is the run's test people.
Interval: resample people (as score.py). season.weekly is (each person's orders per block before the cutoff) x (a per-block
multiplier from the whole history), so one person's share of the forecast is their past rate x that multiplier; this is checked
on half of the people before it is used."""
import numpy as np
import pandas as pd

from model.world.season import BLOCK, orders, weekly
from verification.score import RESAMPLES


def _blocks(data):
    return data["period_days"] // BLOCK


def real(target_orders, people, cutoff, n) -> np.ndarray:
    """person x block matrix of real orders after the cutoff."""
    o = orders(target_orders[target_orders["person"].isin(set(people))])
    block = (o["date"] - cutoff).dt.days // BLOCK
    o = o[(block >= 0) & (block < n)].assign(block=block)
    table = o.groupby(["person", "block"]).size().unstack(fill_value=0)
    return table.reindex(index=people, columns=range(n), fill_value=0).to_numpy(float)


def forecast(data, people, constraints) -> np.ndarray:
    """person x block matrix whose column sums are season.weekly(data, people, constraints)."""
    n, cutoff = _blocks(data), data["cutoff"]
    o = orders(data["history"][data["history"]["person"].isin(set(people))])
    o = o[(o["date"] >= cutoff - pd.Timedelta(days=n * BLOCK)) & (o["date"] < cutoff)]
    rate = o.groupby("person").size().reindex(people, fill_value=0).to_numpy(float) / n  # orders per block before
    total = weekly(data, people, constraints).to_numpy(float)
    multiplier = total / rate.sum()
    half = list(people[::2])
    check = weekly(data, half, constraints).to_numpy(float)
    assert np.allclose(check, rate[::2].sum() * multiplier, rtol=1e-9), "season.weekly is not (past rate x multiplier)"
    return np.outer(rate, multiplier)


def error(F, R) -> float:
    f, r = F.sum(0), R.sum(0)
    assert (r > 0).all(), "a block with no real orders"
    return float(np.mean(np.abs(f - r) / r))


def score(data, target_orders, people, constraints, parent_constraints=None) -> dict:
    """weekly_error of the child (and of the parent, and child - parent, if parent_constraints is given), each with a 95%
    interval from resampling people, plus the block totals for the site."""
    people = sorted(people)
    n = _blocks(data)
    R = real(target_orders, people, data["cutoff"], n)
    C = forecast(data, people, constraints)
    P = None if parent_constraints is None else forecast(data, people, parent_constraints)
    result = {"n_people": len(people), **paired(error, C, R, P),
              "blocks": {"start": [str((data["cutoff"] + pd.Timedelta(days=BLOCK * b)).date()) for b in range(n)],
                         "real": R.sum(0).tolist(), "forecast": C.sum(0).tolist()}}
    if P is not None:
        result["blocks"]["parent"] = P.sum(0).tolist()
    return result


def paired(error, C, R, P=None, key="weekly_error") -> dict:
    """error of the child (person x something matrices C and R), of the parent P and child - parent, each with a 95% interval
    from resampling people (rows); the same draws for both sides, so the difference is paired."""
    r = np.random.default_rng(0)
    draws = [r.integers(0, len(R), len(R)) for _ in range(RESAMPLES)]
    interval = lambda value, samples: {"value": value, "low": float(np.percentile(samples, 2.5)),
                                       "high": float(np.percentile(samples, 97.5))}
    child = [error(C[i], R[i]) for i in draws]
    result = {key: interval(error(C, R), child)}
    if P is not None:
        parent = [error(P[i], R[i]) for i in draws]
        difference = np.array(child) - np.array(parent)
        result["parent"] = interval(error(P, R), parent)
        result["vs_parent"] = {**interval(error(C, R) - error(P, R), difference), "se": float(difference.std(ddof=1))}
    return result
