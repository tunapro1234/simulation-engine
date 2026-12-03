"""Variant 0 = the current best: the history_counts persona and llm/predict.py's question, unchanged."""
from model.persona.history_counts.persona import write as counts
from model.predictor.llm.predict import write_prompt
from search.seedlib import DAYS

FORMAT = "probs-json"


def write(history, categories, cutoff, context=None):
    return write_prompt(counts(None, history, {"cutoff": cutoff, "categories": categories}), categories, cutoff, DAYS)
