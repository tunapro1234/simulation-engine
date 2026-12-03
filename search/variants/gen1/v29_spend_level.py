"""Spend level: counts plus yearly spend and orders for each of the last 3 years (budget and trend)."""
import pandas as pd

from search.seedlib import by_category, counts_line, overall, prompt

FORMAT = "probs-json"


def write(history, categories, cutoff, context=None):
    extra = []
    for k in (1, 2, 3):
        w = history[(history["date"] >= cutoff - pd.Timedelta(days=365 * k)) & (history["date"] < cutoff - pd.Timedelta(days=365 * (k - 1)))]
        extra.append(f"- year {k} before the cutoff: ${(w['price'] * w['quantity']).sum():,.0f} on {w['date'].nunique()} buying days")
    rows = [counts_line(c, h, cutoff) for c, h in by_category(history, categories).items()]
    return prompt("\n".join(overall(history) + ["Spend by year:"] + extra + [f"Purchases per category before {cutoff:%Y-%m-%d}:"] + rows),
                  categories, cutoff)
