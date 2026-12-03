"""Store behaviour persona: the store_counts persona (purchases) plus what the person did before buying (REES46): sessions,
views, cart adds, time on an item (seconds from a view to the next event in the same session), items viewed but
never bought, and the last view, overall and per asked category. One change against store_counts: these lines are added.
Input: person (row with "person"), history (purchases before the cutoff), data (categories, cutoff, behaviour = every event).
data["behaviour"] is cut here at data["cutoff"]: the calibrated predictor's fake-cutoff copy of data cuts history, not behaviour.
Output: English text."""
import pandas as pd

from model.persona.store_counts.persona import write as counts

MAX_GAP = 1800  # seconds; a longer pause before the next event is taken as leaving, not as time on the item
_groups = {}    # behaviour rows by person, computed once per behaviour table


def rows_of(data, person) -> pd.DataFrame:
    b = data["behaviour"]
    if id(b) not in _groups:
        _groups.clear()
        _groups[id(b)] = dict(tuple(b.groupby("person")))
    r = _groups[id(b)].get(person, b.iloc[:0])
    return r[r["time"] < data["cutoff"]]


def seconds_on_items(r) -> pd.Series:
    r = r.sort_values(["session", "time"])
    gap = (r.groupby("session", observed=True)["time"].shift(-1) - r["time"]).dt.total_seconds()
    return gap[(r["event"] == "view") & (gap <= MAX_GAP)]


def summary(r, cutoff, label) -> str:
    e = r["event"].value_counts()
    views = r[r["event"] == "view"]
    bought = set(r.loc[r["event"] == "purchase", "item"])
    seen = (f", last view {views['time'].max():%Y-%m-%d %H:%M} "
            f"({(cutoff - views['time'].max()).total_seconds() / 86400:.1f} days before {cutoff:%Y-%m-%d})") if len(views) else ""
    stay = seconds_on_items(r)
    return (f"{label}{e.get('view', 0)} views of {views['item'].nunique()} items in {r['session'].nunique()} sessions, "
            f"{e.get('cart', 0)} cart adds, "
            f"{len(set(views['item']) - bought)} items viewed but not bought"
            + (f", median {stay.median():.0f} s on an item" if len(stay) else "") + seen)


def write(person, history, data=None) -> str:
    cutoff, categories = data["cutoff"], list(data["categories"])
    r = rows_of(data, person["person"])
    if len(r) == 0:
        return counts(person, history, data) + "\nBrowsing before the cutoff: no views, carts or sessions on record."
    by_category = dict(tuple(r.groupby("category", observed=True)))
    lines = [summary(r, cutoff, "Browsing in this store before the cutoff: "), f"Browsing per category before {cutoff:%Y-%m-%d}:"]
    for c in categories:
        lines.append(f"- {c}: " + (summary(by_category[c], cutoff, "") if c in by_category else "never viewed"))
    return counts(person, history, data) + "\n" + "\n".join(lines)
