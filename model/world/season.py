"""World model, time side: the season factor, Prime Day lift and the weekly order forecast. Everything comes from the history
before the cutoff (data["history"]) and the dated events (data["events"]); no target, no assumption.
An order is a (person, day) pair: the data has no order id, and this also drops exact duplicate rows. Per category it is a
(person, day, category) pair among data["categories"].
season_factor: mean over earlier years of (count in the period_days after the cutoff's calendar date) / (count in the period_days
before it), among people already buying before that window. count = "buyers" (people per category, summed over the categories;
scales probabilities in world.apply) or "orders" (scales the weekly forecast).
prime_day_lift: orders in the 7-day block holding each earlier Prime Day / mean of the 4 blocks on either side, averaged;
one number, or per category.
weekly: expected orders of `people` per 7-day block from the cutoff = their mean orders per block in the period before the cutoff
x the orders season factor (constraint "season"), and with constraint "events" = "prime_day" the block holding a Prime Day x the lift
(the event adds orders; moving them in time was worse on the 2019-07-01 fake cutoff).
weekly_by_category: the same per category; "prime_day_by_category" lifts each category's Prime Day block halfway between its own
earlier lift and the pooled one (chosen on the 2019-07-01 fake cutoff; plan 1202)."""
import numpy as np
import pandas as pd

BLOCK = 7  # days per block of the weekly forecast


def orders(history, by_category=False) -> pd.DataFrame:
    return history[["person", "date", "category"] if by_category else ["person", "date"]].drop_duplicates()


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


def prime_day_lift(data, by=None):
    """by=None: one number on (person, day) orders. On (person, day, category) orders: by="pooled" one number for all categories,
    by="category" a Series per category."""
    h, cats = data["history"], data["categories"]
    o = orders(h) if by is None else orders(h[h["category"].isin(cats)], by_category=True)
    group, lifts = (o["category"] if by == "category" else pd.Series("all", index=o.index)), []
    for day in prime_days(data, h["date"].min() + pd.Timedelta(days=4 * BLOCK), data["cutoff"] - pd.Timedelta(days=5 * BLOCK)):
        k = (o["date"] - (day - pd.Timedelta(days=4 * BLOCK))).dt.days // BLOCK
        inside = (k >= 0) & (k < 9)
        b = k[inside].groupby(group[inside]).value_counts().unstack(fill_value=0).reindex(columns=range(9), fill_value=0)
        lifts.append(b[4] / b.drop(columns=4).mean(axis=1))
    lift = pd.concat(lifts, axis=1).mean(axis=1) if lifts else pd.Series(1.0, index=list(cats) + ["all"])
    return lift.reindex(cats).fillna(1.0) if by == "category" else float(lift["all"])


def weekly(data, people, constraints) -> pd.Series:
    """Expected orders of `people` per 7-day block after the cutoff (index 0..n-1, n = period_days // 7)."""
    cutoff, n = data["cutoff"], data["period_days"] // BLOCK
    o = orders(data["history"][data["history"]["person"].isin(set(people))])
    before = ((o["date"] >= cutoff - pd.Timedelta(days=n * BLOCK)) & (o["date"] < cutoff)).sum() / n
    forecast = pd.Series(before * (season_factor(data, "orders") if constraints.get("season") else 1.0), index=range(n))
    if constraints.get("events") in ("prime_day", "prime_day_by_category"):  # the total is the same for both
        lift = prime_day_lift(data)
        for day in prime_days(data, cutoff, cutoff + pd.Timedelta(days=n * BLOCK)):
            # lift blocks start 4 weeks before Prime Day, forecast blocks at the cutoff: a 2-day Prime Day split over two forecast
            # blocks lifts only the first (not the case in 2019 or 2022)
            forecast[(day - cutoff).days // BLOCK] *= lift
    return forecast


def weekly_by_category(data, people, constraints) -> pd.DataFrame:
    """Expected (person, day, category) orders of `people`: rows data["categories"], columns 7-day blocks after the cutoff.
    events "prime_day": every category's Prime Day block x the pooled lift (the mix stays the mix before the cutoff);
    "prime_day_by_category": x halfway between the category's own lift and the pooled one."""
    cutoff, n, cats, h = data["cutoff"], data["period_days"] // BLOCK, list(data["categories"]), data["history"]
    o = orders(h[h["person"].isin(set(people)) & h["category"].isin(cats)], by_category=True)
    o = o[(o["date"] >= cutoff - pd.Timedelta(days=n * BLOCK)) & (o["date"] < cutoff)]
    before = o.groupby("category").size().reindex(cats, fill_value=0) / n
    forecast = pd.DataFrame({b: before * (season_factor(data, "orders") if constraints.get("season") else 1.0) for b in range(n)})
    event = constraints.get("events")
    if event in ("prime_day", "prime_day_by_category"):
        pooled = prime_day_lift(data, "pooled")
        lift = pooled if event == "prime_day" else (prime_day_lift(data, "category") + pooled) / 2
        for day in prime_days(data, cutoff, cutoff + pd.Timedelta(days=n * BLOCK)):
            forecast[(day - cutoff).days // BLOCK] *= lift
    return forecast
