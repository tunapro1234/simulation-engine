"""pd_mix_error (plan 1202, omega-main 2 Dec): how close a forecast of the category mix of the Prime Day block comes to the real one.
An order here is a (person, day, category) pair among the 20 categories. The Prime Day block is the 7-day block from the cutoff
that holds Prime Day (model/world/season.py). pd_mix_error = mean over the 20 categories of |forecast share - real share|, a
share being the category's orders / all orders of the scored people in that block (the shares sum to 1 over the 20).
The forecast of each side is the Prime Day column of season.weekly_by_category(data, people, its constraints). Paired on the same
people as weekly_error (verification/weekly.py), and like it decomposed per person: (each person's orders per block in a category
before the cutoff) x (a factor per category), checked on half of the people before it is used.
Also scored without GIFT_CARD (shares over the other 19; same draws): titles move between GIFT_CARD and ABIS_GIFT_CARD and gift
cards have their own Prime Day promotions (plan 1202)."""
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


def block(data) -> int:
    """Index of the forecast block (7 days from the cutoff) that holds Prime Day."""
    cutoff, n = data["cutoff"], data["period_days"] // BLOCK
    days = prime_days(data, cutoff, cutoff + pd.Timedelta(days=n * BLOCK))
    assert len(days) == 1, f"pd_mix_error needs one Prime Day in the forecast period, found {len(days)}"
    return (days[0] - cutoff).days // BLOCK


def real(data, target_orders, people) -> np.ndarray:
    assert "category" in target_orders, "pd_mix_error needs the category of each target order (loader)"
    start = data["cutoff"] + pd.Timedelta(days=block(data) * BLOCK)
    o = orders(target_orders[target_orders["person"].isin(set(people))], data["categories"])
    return table(o[(o["date"] >= start) & (o["date"] < start + pd.Timedelta(days=BLOCK))], people, data["categories"])


def forecast(data, people, constraints) -> np.ndarray:
    """person x category matrix whose column sums are the Prime Day block of season.weekly_by_category."""
    cutoff, n, categories = data["cutoff"], data["period_days"] // BLOCK, data["categories"]
    o = orders(data["history"][data["history"]["person"].isin(set(people))], categories)
    rate = table(o[(o["date"] >= cutoff - pd.Timedelta(days=n * BLOCK)) & (o["date"] < cutoff)], people, categories) / n
    expected = lambda who: season.weekly_by_category(data, who, constraints)[block(data)].reindex(categories).to_numpy(float)
    total, e = rate.sum(0), expected(people)
    assert (e[total == 0] == 0).all(), "a forecast for a category the scored people never bought before the cutoff"
    factor = np.divide(e, total, out=np.zeros_like(e), where=total > 0)  # no past orders: forecast 0, as weekly_by_category
    check = expected(list(people[::2]))
    assert np.allclose(check, rate[::2].sum(0) * factor, rtol=1e-9), "weekly_by_category is not (past rate x factor per category)"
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
    keep = [i for i, c in enumerate(data["categories"]) if c != "GIFT_CARD"]
    result = {"n_people": len(people), "block": str((data["cutoff"] + pd.Timedelta(days=block(data) * BLOCK)).date()),
              "orders": int(R.sum()), **paired(error, C, R, P, key="pd_mix_error"),
              "without_gift_card": paired(error, C[:, keep], R[:, keep], None if P is None else P[:, keep], key="pd_mix_error"),
              "shares": {"category": list(data["categories"]), "real": share(R), "forecast": share(C)}}
    if P is not None:
        result["shares"]["parent"] = share(P)
    return result
