"""Counts lines (v00) plus the raw timeline of the last 40 purchases (v24): repeat signal and current interests; parents v00 and v24."""
import pandas as pd
from model.persona.history_counts.persona import write as counts
from model.predictor.llm.predict import write_prompt
from search.seedlib import DAYS, short

FORMAT = "probs-json"
N = 40


def timeline(history) -> list:
    h = history.sort_values("date").tail(N)
    rows = [f"{r.date:%Y-%m-%d} {r.category}" + (f" ${r.price:.2f}" if pd.notna(r.price) else "") + f" {short(r.title, 60)}"
            for r in h.itertuples()]
    return [f"The last {len(rows)} purchases, oldest first:"] + rows if rows else []


def write(history, categories, cutoff, context=None):
    persona = counts(None, history, {"cutoff": cutoff, "categories": categories})
    return write_prompt("\n".join([persona] + timeline(history)), categories, cutoff, DAYS)
