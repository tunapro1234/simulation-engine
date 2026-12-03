"""Recency only: per category, days since the last purchase (or never); no counts."""
from search.seedlib import by_category, overall, prompt

FORMAT = "probs-json"


def write(history, categories, cutoff, context=None):
    rows = []
    for c, h in by_category(history, categories).items():
        rows.append(f"- {c}: " + ("never bought" if len(h) == 0 else f"last bought {(cutoff - h['date'].max()).days} days ago"))
    return prompt("\n".join(overall(history) + ["Days since the last purchase per category:"] + rows), categories, cutoff)
