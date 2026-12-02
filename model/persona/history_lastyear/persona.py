"""History last-year persona (B3): the history_counts persona plus what the person bought in the same period_days window
one year before the forecast window (season and yearly habits; LightGBM has this as same_period_last_year).
Input: person (unused), history (that person's purchases before the cutoff), data (categories, cutoff, period_days).
Output: English text."""
import pandas as pd
from model.persona.history_counts.persona import write as counts


def write(person, history, data=None) -> str:
    start = data["cutoff"] - pd.Timedelta(days=365)
    end = start + pd.Timedelta(days=data["period_days"])
    h = history[(history["date"] >= start) & (history["date"] < end) & history["category"].isin(data["categories"])]
    n = h.groupby("category")["date"].nunique().sort_values(ascending=False)
    bought = ", ".join(f"{c} ({k} day{'s' if k != 1 else ''})" for c, k in n.items()) or "nothing in these categories"
    return counts(person, history, data) + f"\nSame {data['period_days']} days one year earlier ({start:%Y-%m-%d} to {end:%Y-%m-%d}): {bought}"
