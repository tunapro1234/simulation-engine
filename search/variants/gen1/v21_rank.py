"""Format: counts persona, asked for a ranking of the categories instead of probabilities (ranking is what is scored)."""
from model.persona.history_counts.persona import write as counts
from search.seedlib import prompt

FORMAT = "rank"


def write(history, categories, cutoff, context=None):
    return prompt(counts(None, history, {"cutoff": cutoff, "categories": categories}), categories, cutoff, "rank")
