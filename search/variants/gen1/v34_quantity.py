"""Bulk: counts plus, per category, the number of items (quantity) as well as purchases, and the largest single quantity."""
from search.seedlib import by_category, counts_line, overall, prompt

FORMAT = "probs-json"


def write(history, categories, cutoff, context=None):
    rows = []
    for c, h in by_category(history, categories).items():
        line = counts_line(c, h, cutoff)
        if len(h) and h["quantity"].max() > 1:
            line += f"; {h['quantity'].sum():.0f} items in all, up to {h['quantity'].max():.0f} at once"
        rows.append(line)
    return prompt("\n".join(overall(history) + [f"Purchases per category before {cutoff:%Y-%m-%d}:"] + rows), categories, cutoff)
