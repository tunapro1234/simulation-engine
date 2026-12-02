"""World model, time side: the season factor, Prime Day lift and the weekly order forecast. Everything comes from the history
before the cutoff (data["history"]) and the dated events (data["events"]); no target, no assumption.
An order is a (person, day) pair: the data has no order id, and this also drops exact duplicate rows.
season_factor: mean over earlier years of (count in the period_days after the cutoff's calendar date) / (count in the period_days
before it), among people already buying before that window. count = "buyers" (people per category, summed over the categories;
scales probabilities in world.apply) or "orders" (scales the weekly forecast).
prime_day_lift: orders in the 7-day block holding each earlier Prime Day / mean of the 4 blocks on either side, averaged.
weekly: expected orders of `people` per 7-day block from the cutoff = their mean orders per block in the period before the cutoff
x the orders season factor (constraint "season"), and with constraint "events" = "prime_day" the block holding a Prime Day x the lift
(the event adds orders; moving them in time was worse on the 2019-07-01 fake cutoff)."""
import numpy as np
import pandas as pd

BLOCK = 7  # days per block of the weekly forecast


def orders(history) -> pd.DataFrame:
    return history[["person", "date"]].drop_duplicates()


def season_factor(data, count="buyers") -> float:
    h, cutoff, days = data["history"], data["cutoff"], pd.Timedelta(days=data["period_days"])
    if count == "buyers":
        h, unit = h[h["category"].isin(data["categories"])], ["category", "person"]
    else:
        h, unit = orders(h), ["person", "date"]
    ratios = []
    for year in range(h["date"].min().year, cutoff.year):
        c = cutoff.replace(year=year)
        if c - days < h["date"].min() or c + days > cutoff:  # both windows must lie inside the history
            continue
        earlier = data["history"].loc[data["history"]["date"] < c - days, "person"].unique()
        seen = h[h["person"].isin(earlier)]
        n = lambda lo, hi: len(seen.loc[(seen["date"] >= lo) & (seen["date"] < hi), unit].drop_duplicates())
        ratios.append(n(c, c + days) / n(c - days, c))
    return float(np.mean(ratios)) if ratios else 1.0


def prime_days(data, start, end) -> list:
    e = data["events"]
    dates = pd.to_datetime(e.loc[e["event"].str.startswith("Amazon Prime Day"), "date"])
    return [d for d in dates if start <= d < end]


def prime_day_lift(data) -> float:
    o, lifts = orders(data["history"]), []
    for day in prime_days(data, data["history"]["date"].min() + pd.Timedelta(days=4 * BLOCK), data["cutoff"] - pd.Timedelta(days=5 * BLOCK)):
        k = (o["date"] - (day - pd.Timedelta(days=4 * BLOCK))).dt.days // BLOCK
        b = k[(k >= 0) & (k < 9)].value_counts().reindex(range(9), fill_value=0)
        lifts.append(b[4] / b.drop(4).mean())
    return float(np.mean(lifts)) if lifts else 1.0


def weekly(data, people, constraints) -> pd.Series:
    """Expected orders of `people` per 7-day block after the cutoff (index 0..n-1, n = period_days // 7)."""
    cutoff, n = data["cutoff"], data["period_days"] // BLOCK
    o = orders(data["history"][data["history"]["person"].isin(set(people))])
    before = ((o["date"] >= cutoff - pd.Timedelta(days=n * BLOCK)) & (o["date"] < cutoff)).sum() / n
    forecast = pd.Series(before * (season_factor(data, "orders") if constraints.get("season") else 1.0), index=range(n))
    if constraints.get("events") == "prime_day":
        lift = prime_day_lift(data)
        for day in prime_days(data, cutoff, cutoff + pd.Timedelta(days=n * BLOCK)):
            # lift blocks start 4 weeks before Prime Day, forecast blocks at the cutoff: a 2-day Prime Day split over two forecast
            # blocks lifts only the first (not the case in 2019 or 2022)
            forecast[(day - cutoff).days // BLOCK] *= lift
    return forecast
