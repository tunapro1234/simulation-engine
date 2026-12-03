"""Counts, and for a category bought only once: what the single item was (title, price)."""
from search.seedlib import by_category, counts_line, overall, prompt, short

FORMAT = "probs-json"


def write(history, categories, cutoff, context=None):
    rows = []
    for c, h in by_category(history, categories).items():
        line = counts_line(c, h, cutoff)
        if len(h) == 1:
            line += f"; the one item: {short(h['title'].iloc[0])} (${h['price'].iloc[0]:.2f})"
        rows.append(line)
    return prompt("\n".join(overall(history) + [f"Purchases per category before {cutoff:%Y-%m-%d}:"] + rows), categories, cutoff)
