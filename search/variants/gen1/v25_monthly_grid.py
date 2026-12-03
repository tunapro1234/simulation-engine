"""Monthly grid: per category, purchases in each of the last 12 months as a row of numbers (oldest first), so the
model sees rhythm and recency at a glance."""
import pandas as pd

from search.seedlib import by_category, overall, prompt

FORMAT = "probs-json"


def write(history, categories, cutoff, context=None):
    rows = []
    for c, h in by_category(history, categories).items():
        months = ((cutoff - h["date"]).dt.days // 30)
        grid = [int((months == m).sum()) for m in range(11, -1, -1)]
        rows.append(f"- {c}: {' '.join(map(str, grid))} (before: {(months >= 12).sum()})")
    head = f"Purchases per category in each 30-day block of the last 12 months, oldest first, ending {cutoff:%Y-%m-%d}:"
    return prompt("\n".join(overall(history) + [head] + rows), categories, cutoff)
