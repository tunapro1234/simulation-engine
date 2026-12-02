"""pd_mix_error (plan 1202, omega-main 2 Dec): how close a forecast of the category mix of the Prime Day block comes to the real one.
An order here is a (person, day, category) pair among the 20 categories. The Prime Day block is the 7-day block from the cutoff
that holds Prime Day (model/world/season.py). pd_mix_error = mean over the 20 categories of |forecast share - real share|, a
share being the category's orders / all orders of the scored people in that block (the shares sum to 1 over the 20).
The forecast of each side is season.category_block(data, people, its constraints). Paired on the same people as weekly_error
(verification/weekly.py), and like it decomposed per person: category_block is (each person's orders per block in a category
before the cutoff) x (a factor per category), checked on half of the people before it is used."""
import numpy as np
import pandas as pd

from model.world import season
from model.world.season import BLOCK, prime_days
from verification.weekly import paired


def orders(rows, categories) -> pd.DataFrame:
    return rows.loc[rows["category"].isin(categories), ["person", "date", "category"]].drop_duplicates()


def table(o, people, categories) -> np.ndarray:
    """person x category matrix of order counts."""
    t = o.groupby(["person", "category"]).size().unstack(fill_value=0)
    return t.reindex(index=people, columns=categories, fill_value=0).to_numpy(float)


def block(data) -> pd.Timestamp:
    """First day of the forecast block that holds Prime Day."""
    cutoff, n = data["cutoff"], data["period_days"] // BLOCK
    days = prime_days(data, cutoff, cutoff + pd.Timedelta(days=n * BLOCK))
    assert len(days) == 1, f"pd_mix_error needs one Prime Day in the forecast period, found {len(days)}"
    return cutoff + pd.Timedelta(days=(days[0] - cutoff).days // BLOCK * BLOCK)


def real(data, target_orders, people) -> np.ndarray:
    assert "category" in target_orders, "pd_mix_error needs the category of each target order (loader)"
    start = block(data)
    o = orders(target_orders[target_orders["person"].isin(set(people))], data["categories"])
    return table(o[(o["date"] >= start) & (o["date"] < start + pd.Timedelta(days=BLOCK))], people, data["categories"])


def forecast(data, people, constraints) -> np.ndarray:
    """person x category matrix whose column sums are season.category_block(data, people, constraints)."""
    cutoff, n, categories = data["cutoff"], data["period_days"] // BLOCK, data["categories"]
    o = orders(data["history"][data["history"]["person"].isin(set(people))], categories)
    rate = table(o[(o["date"] >= cutoff - pd.Timedelta(days=n * BLOCK)) & (o["date"] < cutoff)], people, categories) / n
    factor = season.category_block(data, people, constraints).reindex(categories).to_numpy(float) / rate.sum(0)
    half = list(people[::2])
    check = season.category_block(data, half, constraints).reindex(categories).to_numpy(float)
    assert np.allclose(check, rate[::2].sum(0) * factor, rtol=1e-9), "category_block is not (past rate x factor per category)"
    return rate * factor


def error(F, R) -> float:
    f, r = F.sum(0), R.sum(0)
    return float(np.mean(np.abs(f / f.sum() - r / r.sum())))


def score(data, target_orders, people, constraints, parent_constraints=None) -> dict:
    """pd_mix_error of the child (and of the parent, and child - parent), each with a 95% interval from resampling people, plus
    the real and forecast shares per category for the site."""
    people = sorted(people)
    R = real(data, target_orders, people)
    C = forecast(data, people, constraints)
    P = None if parent_constraints is None else forecast(data, people, parent_constraints)
    share = lambda M: (M.sum(0) / M.sum()).tolist()
    result = {"n_people": len(people), "block": str(block(data).date()), "orders": int(R.sum()),
              **paired(error, C, R, P, key="pd_mix_error"),
              "shares": {"category": list(data["categories"]), "real": share(R), "forecast": share(C)}}
    if P is not None:
        result["shares"]["parent"] = share(P)
    return result
