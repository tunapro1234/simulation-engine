"""Basket size: counts plus items per buying day, and for each asked category what is usually bought on the same day."""
from search.seedlib import by_category, counts_line, overall, prompt

FORMAT = "probs-json"


def write(history, categories, cutoff, context=None):
    extra = []
    if len(history):
        per_day = history.groupby("date")["quantity"].sum()
        extra = [f"Basket: {per_day.mean():.1f} items per buying day on average, {per_day.max():.0f} at most"]
    rows = []
    for c, h in by_category(history, categories).items():
        line = counts_line(c, h, cutoff)
        if len(h):
            same = history[history["date"].isin(h["date"]) & (history["category"] != c)]["category"].value_counts().head(3)
            if len(same):
                line += "; same day usually: " + ", ".join(same.index)
        rows.append(line)
    return prompt("\n".join(overall(history) + extra + [f"Purchases per category before {cutoff:%Y-%m-%d}:"] + rows),
                  categories, cutoff)
