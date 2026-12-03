"""Titles: the counts lines plus the titles of the last 3 items bought in each category."""
from search.seedlib import by_category, counts_line, overall, prompt, short

FORMAT = "probs-json"


def write(history, categories, cutoff, context=None):
    rows = []
    for c, h in by_category(history, categories).items():
        rows.append(counts_line(c, h, cutoff))
        for r in h.tail(3).iloc[::-1].itertuples():
            rows.append(f"    {r.date:%Y-%m-%d} ${r.price:.2f} {short(r.title)}")
    return prompt("\n".join(overall(history) + [f"Purchases per category before {cutoff:%Y-%m-%d}:"] + rows), categories, cutoff)
