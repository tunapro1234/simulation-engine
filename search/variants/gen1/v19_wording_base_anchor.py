"""Question wording: counts persona; the question gives the overall base rate (about 1 in 9 person-category pairs is
bought in such a window) so the answers start from a realistic level."""
from model.persona.history_counts.persona import write as counts
from search.seedlib import prompt

FORMAT = "probs-json"
WORDING = ("Across all shoppers, about 1 in 9 of these category questions ends with a purchase in such a window. "
           "For each product category below, give the probability (0 to 1) that this customer buys at least one item in "
           "it on Amazon.com during the {days} days starting {start}.")


def write(history, categories, cutoff, context=None):
    return prompt(counts(None, history, {"cutoff": cutoff, "categories": categories}), categories, cutoff, wording=WORDING)
