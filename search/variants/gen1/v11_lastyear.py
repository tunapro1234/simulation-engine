"""Season: counts plus, per category, purchases in the same 84 days one and two years earlier."""
import pandas as pd

from search.seedlib import DAYS, by_category, counts_line, overall, prompt

FORMAT = "probs-json"


def write(history, categories, cutoff, context=None):
    rows = []
    for c, h in by_category(history, categories).items():
        same = []
        for years in (1, 2):
            start = cutoff - pd.Timedelta(days=365 * years)
            same.append(((h["date"] >= start) & (h["date"] < start + pd.Timedelta(days=DAYS))).sum())
        rows.append(counts_line(c, h, cutoff) + f"; same {DAYS} days 1 year earlier: {same[0]}, 2 years earlier: {same[1]}")
    return prompt("\n".join(overall(history) + [f"Purchases per category before {cutoff:%Y-%m-%d}:"] + rows), categories, cutoff)
