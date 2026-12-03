"""Compact table: the numbers LightGBM gets, as one CSV row per category (all history, last year, last 84 days, same
84 days a year ago, days since last), no prose."""
import pandas as pd

from search.seedlib import DAYS, by_category, prompt

FORMAT = "probs-json"


def write(history, categories, cutoff, context=None):
    d, y = pd.Timedelta(days=DAYS), pd.Timedelta(days=365)
    rows = ["category,all_history,last_365_days,last_84_days,same_84_days_last_year,days_since_last"]
    for c, h in by_category(history, categories).items():
        t = h["date"]
        rows.append(f"{c},{len(h)},{(t >= cutoff - y).sum()},{(t >= cutoff - d).sum()},"
                    f"{((t >= cutoff - y) & (t < cutoff - y + d)).sum()},{(cutoff - t.max()).days if len(h) else 'never'}")
    total = f"Total purchases: {len(history)} since {history['date'].min():%Y-%m-%d}" if len(history) else "No purchases on record."
    return prompt("\n".join([total, "Purchase counts per category:"] + rows), categories, cutoff)
