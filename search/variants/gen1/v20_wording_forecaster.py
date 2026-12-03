"""Question wording: counts persona, asked as a forecaster rather than as the customer ("you are a forecaster scoring
probabilities; you are scored by Brier score")."""
from model.persona.history_counts.persona import write as counts
from search.seedlib import prompt

FORMAT = "probs-json"
SYSTEM = "You are a careful forecaster. Answer only with the JSON requested, no other text."
WORDING = ("You will be scored by Brier score on these forecasts. For each product category below, give the probability "
           "(0 to 1) that this customer buys at least one item in it on Amazon.com during the {days} days starting {start}.")


def write(history, categories, cutoff, context=None):
    return prompt(counts(None, history, {"cutoff": cutoff, "categories": categories}), categories, cutoff, wording=WORDING)
