"""Recency (v01) plus the recent-against-usual rate of v12 in one line per category; parents v01 and v12."""
import pandas as pd
from search.seedlib import DAYS, by_category, overall, prompt

FORMAT = "probs-json"


def write(history, categories, cutoff, context=None):
    d, rows = pd.Timedelta(days=DAYS), []
    for c, h in by_category(history, categories).items():
        if len(h) == 0:
            rows.append(f"- {c}: never bought")
            continue
        last = (h["date"] >= cutoff - d).sum()
        before = ((h["date"] >= cutoff - d - pd.Timedelta(days=365)) & (h["date"] < cutoff - d)).sum() * DAYS / 365
        rows.append(f"- {c}: last bought {(cutoff - h['date'].max()).days} days ago; {last} in the last {DAYS} days, "
                    f"{before:.1f} per {DAYS} days in the year before; {len(h)} in all history")
    return prompt("\n".join(overall(history) + ["Recency and recent rate per category:"] + rows), categories, cutoff)
