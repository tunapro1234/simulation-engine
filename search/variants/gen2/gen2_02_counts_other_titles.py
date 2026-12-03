"""Counts (v00) plus titles of the last 30 purchases outside the 20 asked categories, showing wider interests; parent v00."""
import pandas as pd
from model.persona.history_counts.persona import write as counts
from model.predictor.llm.predict import write_prompt
from search.seedlib import DAYS, short

FORMAT = "probs-json"
N = 30


def other_titles(history, categories) -> list:
    h = history[~history["category"].isin(categories)].sort_values("date").tail(N)
    rows = [f"{r.date:%Y-%m-%d} {r.category} {short(r.title, 60)}" for r in h.itertuples()]
    return [f"The last {len(rows)} purchases in other product categories, oldest first:"] + rows if rows else []


def write(history, categories, cutoff, context=None):
    persona = counts(None, history, {"cutoff": cutoff, "categories": categories})
    return write_prompt("\n".join([persona] + other_titles(history, categories)), categories, cutoff, DAYS)
