"""Price: counts plus, per category, the median item price and the spend in the last year."""
import pandas as pd

from search.seedlib import by_category, counts_line, overall, prompt

FORMAT = "probs-json"


def write(history, categories, cutoff, context=None):
    rows = []
    for c, h in by_category(history, categories).items():
        line = counts_line(c, h, cutoff)
        if len(h):
            year = h[h["date"] >= cutoff - pd.Timedelta(days=365)]
            line += f"; median item ${h['price'].median():.2f}, last-year spend ${(year['price'] * year['quantity']).sum():.0f}"
        rows.append(line)
    return prompt("\n".join(overall(history) + [f"Purchases per category before {cutoff:%Y-%m-%d}:"] + rows), categories, cutoff)
