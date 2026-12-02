"""History summary with base rates (B4): the history_summary persona plus, for each asked category, the share of customers
who bought in it during the period_days before the cutoff (an anchor for the level, instead of calibrating afterwards).
The share is measured on the history only (people who bought anything before that window), never on the target.
Input: person (unused), history (that person's purchases before the cutoff), data (history, categories, cutoff, period_days).
Output: English text."""
import pandas as pd
from model.persona.history_summary.persona import write as summary

SEEN = {}  # (cutoff, history rows) -> the rate lines, so they are computed once per run, not once per person


def rates(data) -> str:
    key = (data["cutoff"], len(data["history"]))
    if key not in SEEN:
        history, cutoff = data["history"], data["cutoff"]
        start = cutoff - pd.Timedelta(days=data["period_days"])
        people = history.loc[history["date"] < start, "person"].unique()
        w = history[(history["date"] >= start) & (history["date"] < cutoff) & history["person"].isin(people)]
        share = w.groupby("category")["person"].nunique().reindex(list(data["categories"]), fill_value=0) / len(people)
        SEEN[key] = "\n".join(f"- {c}: {s:.0%}" for c, s in share.items())
    return SEEN[key]


def write(person, history, data=None) -> str:
    return (summary(person, history, data) + f"\nShare of Amazon customers who bought in each category in the "
            f"{data['period_days']} days before {data['cutoff']:%Y-%m-%d}:\n" + rates(data))
