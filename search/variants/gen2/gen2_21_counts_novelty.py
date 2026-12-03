"""Counts (v00) plus the person's novelty rate: how many categories of any kind they started in each recent 84-day period; parent v00."""
import pandas as pd
from model.persona.history_counts.persona import write as counts
from model.predictor.llm.predict import write_prompt
from search.seedlib import DAYS

FORMAT = "probs-json"


def novelty(history, cutoff) -> list:
    if len(history) == 0:
        return []
    d = pd.Timedelta(days=DAYS)
    first = history.groupby("category")["date"].min()
    per = [int(((first >= cutoff - (i + 1) * d) & (first < cutoff - i * d)).sum()) for i in range(4)][::-1]
    lines = [f"Categories of any kind bought for the first time in each of the last four {DAYS}-day periods, oldest first: "
             + ", ".join(map(str, per)) + f" (distinct categories ever: {len(first)})"]
    new = first[first >= cutoff - d].sort_values().tail(15)
    if len(new):
        lines.append(f"Categories first bought in the last {DAYS} days: " + ", ".join(f"{c} ({t:%Y-%m-%d})" for c, t in new.items()))
    return lines


def write(history, categories, cutoff, context=None):
    persona = counts(None, history, {"cutoff": cutoff, "categories": categories})
    return write_prompt("\n".join([persona] + novelty(history, cutoff)), categories, cutoff, DAYS)
