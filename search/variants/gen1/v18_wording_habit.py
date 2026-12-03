"""Question wording: same counts persona, but the question frames buying as habit and asks to weigh how recently and
how regularly each category was bought."""
from model.persona.history_counts.persona import write as counts
from search.seedlib import prompt

FORMAT = "probs-json"
WORDING = ("People mostly repeat their habits: categories bought regularly and recently tend to be bought again, one-off "
           "purchases mostly are not. For each product category below, give the probability (0 to 1) that this customer "
           "buys at least one item in it on Amazon.com during the {days} days starting {start}.")


def write(history, categories, cutoff, context=None):
    return prompt(counts(None, history, {"cutoff": cutoff, "categories": categories}), categories, cutoff, wording=WORDING)
