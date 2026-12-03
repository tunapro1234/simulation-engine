"""Base rates: counts plus, per category, the share of open shoppers who bought it in the last 84 days."""
from search.seedlib import DAYS, by_category, category_rates, counts_line, overall, prompt

FORMAT = "probs-json"


def prepare(history_all, categories, cutoff):
    return category_rates(history_all, categories, cutoff)


def write(history, categories, cutoff, context=None):
    rows = [counts_line(c, h, cutoff) + (f"; {context[c]['base']:.0%} of all shoppers bought it in the last {DAYS} days"
                                         if context else "") for c, h in by_category(history, categories).items()]
    return prompt("\n".join(overall(history) + [f"Purchases per category before {cutoff:%Y-%m-%d}:"] + rows), categories, cutoff)
