"""Counts lines (v00) with the date of the first purchase in each category added, showing how long the habit has lasted; parent v00."""
import pandas as pd
from model.predictor.llm.predict import write_prompt
from search.seedlib import DAYS, by_category, counts_line, overall

FORMAT = "probs-json"


def write(history, categories, cutoff, context=None):
    rows = []
    for c, h in by_category(history, categories).items():
        row = counts_line(c, h, cutoff)
        if len(h):
            row += f", first bought {h['date'].min():%Y-%m-%d} ({(cutoff - h['date'].min()).days} days before)"
        rows.append(row)
    lines = overall(history) + [f"Purchases per category before {cutoff:%Y-%m-%d}:"] + rows
    return write_prompt("\n".join(lines), categories, cutoff, DAYS)
