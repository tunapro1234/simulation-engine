"""Format: counts persona, asked for the days until the next purchase in each category."""
from model.persona.history_counts.persona import write as counts
from search.seedlib import prompt

FORMAT = "days-until"


def write(history, categories, cutoff, context=None):
    return prompt(counts(None, history, {"cutoff": cutoff, "categories": categories}), categories, cutoff, "days-until")
