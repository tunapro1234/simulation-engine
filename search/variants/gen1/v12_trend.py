"""Trend: per category, purchases in the last 84 days against the person's average per 84 days over the year before."""
import pandas as pd

from search.seedlib import DAYS, by_category, overall, prompt

FORMAT = "probs-json"


def write(history, categories, cutoff, context=None):
    d, rows = pd.Timedelta(days=DAYS), []
    for c, h in by_category(history, categories).items():
        last = (h["date"] >= cutoff - d).sum()
        before = ((h["date"] >= cutoff - d - pd.Timedelta(days=365)) & (h["date"] < cutoff - d)).sum() * DAYS / 365
        rows.append(f"- {c}: last {DAYS} days {last}; average per {DAYS} days in the year before {before:.1f}; all history {len(h)}")
    return prompt("\n".join(overall(history) + ["Recent buying against the usual rate, per category:"] + rows), categories, cutoff)
