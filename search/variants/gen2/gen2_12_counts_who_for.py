"""Counts (v00) plus who the items seem to be for (women, men, girls, boys, kids, baby) from titles in the last two years; parent v00."""
import pandas as pd
from model.persona.history_counts.persona import write as counts
from model.predictor.llm.predict import write_prompt
from search.seedlib import DAYS

FORMAT = "probs-json"
LABELS = {"women": r"\bwomen'?s?\b|\bladies\b", "men": r"\bmen'?s?\b", "girls": r"\bgirls?'?s?\b",
          "boys": r"\bboys?'?s?\b", "kids": r"\bkids?'?s?\b|\bchildren'?s?\b|\byouth\b",
          "baby or toddler": r"\bbaby\b|\btoddlers?\b|\binfants?\b|\bnewborn"}


def who_for(history, cutoff) -> list:
    h = history[history["date"] >= cutoff - pd.Timedelta(days=730)]
    if len(h) == 0:
        return []
    title = h["title"].fillna("").str.lower()
    out = []
    for label, pattern in LABELS.items():
        hit = h[title.str.contains(pattern, regex=True)]
        if len(hit):
            out.append(f"{label} {len(hit)} (last {hit['date'].max():%Y-%m-%d})")
    return ["Who the items seem to be for, from titles in the last two years: " + "; ".join(out)] if out else []


def write(history, categories, cutoff, context=None):
    persona = counts(None, history, {"cutoff": cutoff, "categories": categories})
    return write_prompt("\n".join([persona] + who_for(history, cutoff)), categories, cutoff, DAYS)
