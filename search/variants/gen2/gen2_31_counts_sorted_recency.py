"""Counts lines (v00) ordered by the last purchase, most recent first, never-bought last, so attention follows recency; parent v00."""
import pandas as pd
from model.predictor.llm.predict import write_prompt
from search.seedlib import DAYS, by_category, counts_line, overall

FORMAT = "probs-json"


def write(history, categories, cutoff, context=None):
    groups = by_category(history, categories)
    bought = sorted([c for c in categories if len(groups[c])], key=lambda c: groups[c]["date"].max(), reverse=True)
    order = bought + [c for c in categories if len(groups[c]) == 0]
    rows = [counts_line(c, groups[c], cutoff) for c in order]
    lines = overall(history) + [f"Purchases per category before {cutoff:%Y-%m-%d}, most recently bought first:"] + rows
    return write_prompt("\n".join(lines), categories, cutoff, DAYS)
