"""Counts (v00) plus shopping breadth: distinct categories in the last 84 days and year, and the other categories bought lately; parent v00."""
import pandas as pd
from model.persona.history_counts.persona import write as counts
from model.predictor.llm.predict import write_prompt
from search.seedlib import DAYS

FORMAT = "probs-json"


def breadth(history, categories, cutoff) -> list:
    if len(history) == 0:
        return []
    lines = []
    for days in (DAYS, 365):
        h = history[history["date"] >= cutoff - pd.Timedelta(days=days)]
        asked = h.loc[h["category"].isin(categories), "category"].nunique()
        lines.append(f"Distinct product categories bought in the last {days} days: {h['category'].nunique()} "
                     f"({asked} of the {len(categories)} asked below)")
    h = history[(history["date"] >= cutoff - pd.Timedelta(days=DAYS)) & ~history["category"].isin(categories)]
    if len(h):
        top = h["category"].value_counts().head(12)
        lines.append(f"Other categories bought in the last {DAYS} days (items): " + ", ".join(f"{c} ({k})" for c, k in top.items()))
    return lines


def write(history, categories, cutoff, context=None):
    persona = counts(None, history, {"cutoff": cutoff, "categories": categories})
    return write_prompt("\n".join([persona] + breadth(history, categories, cutoff)), categories, cutoff, DAYS)
