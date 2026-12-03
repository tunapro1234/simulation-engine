"""Combination: counts with the due date (v03), the category repeat rate (v14), and the single item's title for cells
bought once (v05)."""
from search.seedlib import DAYS, by_category, category_rates, counts_line, overall, prompt, short
from search.variants.gen1.v03_due import due

FORMAT = "probs-json"


def prepare(history_all, categories, cutoff):
    return category_rates(history_all, categories, cutoff)


def write(history, categories, cutoff, context=None):
    rows = []
    for c, h in by_category(history, categories).items():
        line = counts_line(c, h, cutoff) + due(h, cutoff)
        if len(h) == 1:
            line += f"; the one item: {short(h['title'].iloc[0])} (${h['price'].iloc[0]:.2f})"
        if context:
            line += f"; shoppers re-buy it in the next {DAYS} days: {context[c]['repeat']:.0%}"
        rows.append(line)
    return prompt("\n".join(overall(history) + [f"Purchases per category before {cutoff:%Y-%m-%d}:"] + rows), categories, cutoff)
