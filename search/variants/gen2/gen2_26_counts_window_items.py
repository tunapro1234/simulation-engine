"""Counts (v00) plus every item bought in the last 84 days (up to 40, with titles): what the person is into right now; parent v00."""
import pandas as pd
from model.persona.history_counts.persona import write as counts
from model.predictor.llm.predict import write_prompt
from search.seedlib import DAYS, short

FORMAT = "probs-json"
N = 40


def window_items(history, cutoff) -> list:
    h = history[history["date"] >= cutoff - pd.Timedelta(days=DAYS)].sort_values("date").tail(N)
    if len(h) == 0:
        return [f"No purchases in the last {DAYS} days."]
    rows = [f"{r.date:%Y-%m-%d} {r.category} {short(r.title, 60)}" for r in h.itertuples()]
    return [f"Items bought in the last {DAYS} days (up to {N}), oldest first:"] + rows


def write(history, categories, cutoff, context=None):
    persona = counts(None, history, {"cutoff": cutoff, "categories": categories})
    return write_prompt("\n".join([persona] + window_items(history, cutoff)), categories, cutoff, DAYS)
