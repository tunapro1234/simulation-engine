"""Once-bought cells, person side: counts plus this person's own record of buying again in a category within 84 days
of a single purchase, over all their categories (not only the asked ones)."""
import pandas as pd

from search.seedlib import DAYS, by_category, counts_line, overall, prompt

FORMAT = "probs-json"


def record(history, cutoff):
    """Single-purchase days (a category's day with no other buy of it in the DAYS before) older than DAYS: share followed
    by another buy of the same category within DAYS."""
    d, hits, total = pd.Timedelta(days=DAYS), 0, 0
    for _, h in history.groupby("category"):
        days = h["date"].drop_duplicates().sort_values().tolist()
        for i, day in enumerate(days):
            if day >= cutoff - d or (i and day - days[i - 1] < d):
                continue
            total += 1
            hits += i + 1 < len(days) and days[i + 1] - day <= d
    return hits, total


def write(history, categories, cutoff, context=None):
    hits, total = record(history, cutoff)
    extra = [f"After buying something in a category, this customer bought in the same category again within {DAYS} days "
             f"{hits} of {total} times." if total else "No earlier buying record to judge repeats."]
    rows = [counts_line(c, h, cutoff) for c, h in by_category(history, categories).items()]
    return prompt("\n".join(overall(history) + extra + [f"Purchases per category before {cutoff:%Y-%m-%d}:"] + rows),
                  categories, cutoff)
