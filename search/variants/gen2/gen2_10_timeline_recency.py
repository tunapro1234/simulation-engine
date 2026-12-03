"""Recency lines (v01) plus the last 30 purchases with titles (v24), the two best on VALID first purchases; parents v01 and v24."""
import pandas as pd
from search.seedlib import by_category, overall, prompt, short

FORMAT = "probs-json"
N = 30


def write(history, categories, cutoff, context=None):
    rows = []
    for c, h in by_category(history, categories).items():
        rows.append(f"- {c}: " + ("never bought" if len(h) == 0 else f"last bought {(cutoff - h['date'].max()).days} days ago"))
    h = history.sort_values("date").tail(N)
    tl = [f"{r.date:%Y-%m-%d} {r.category} {short(r.title, 60)}" for r in h.itertuples()]
    lines = overall(history) + ["Days since the last purchase per category:"] + rows
    if tl:
        lines += [f"The last {len(tl)} purchases, oldest first:"] + tl
    return prompt("\n".join(lines), categories, cutoff)
