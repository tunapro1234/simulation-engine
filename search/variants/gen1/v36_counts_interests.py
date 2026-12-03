"""Counts (v00) plus the person's interests across ALL categories, not only the 20 asked: the most bought ones and the
ones they started buying in the last 180 days. Idea: on open people the summary persona ranks first purchases better than
counts; cross-category interests may say where a first purchase comes next. Parent v00."""
import pandas as pd
from model.persona.history_counts.persona import write as counts
from model.predictor.llm.predict import write_prompt
from search.seedlib import DAYS

FORMAT = "probs-json"
TOP, NEW_DAYS = 15, 180


def interests(history, cutoff) -> list:
    if len(history) == 0:
        return []
    seen = history.groupby("category")["date"].agg(["size", "min"])
    top = seen["size"].sort_values(ascending=False).head(TOP)
    new = seen[seen["min"] >= cutoff - pd.Timedelta(days=NEW_DAYS)].sort_values("min", ascending=False)
    out = ["Interests (all categories):", "- most bought: " + ", ".join(f"{c} ({k})" for c, k in top.items())]
    if len(new):
        out.append(f"- first bought in the last {NEW_DAYS} days: " + ", ".join(f"{c} ({d:%Y-%m-%d})" for c, d in new["min"].items()))
    return out


def write(history, categories, cutoff, context=None):
    persona = counts(None, history, {"cutoff": cutoff, "categories": categories})
    return write_prompt("\n".join([persona] + interests(history, cutoff)), categories, cutoff, DAYS)
