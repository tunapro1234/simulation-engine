"""Category repeat rates: counts plus, per category, how often a shopper who bought it in one 84-day period bought it
again in the next (open people, history before the cutoff): consumable vs durable, measured."""
from search.seedlib import DAYS, by_category, category_rates, counts_line, overall, prompt

FORMAT = "probs-json"


def prepare(history_all, categories, cutoff):
    return category_rates(history_all, categories, cutoff)


def write(history, categories, cutoff, context=None):
    rows = [counts_line(c, h, cutoff) + (f"; shoppers who bought it in one {DAYS}-day period bought it again in the next: "
                                         f"{context[c]['repeat']:.0%}" if context else "")
            for c, h in by_category(history, categories).items()]
    return prompt("\n".join(overall(history) + [f"Purchases per category before {cutoff:%Y-%m-%d}:"] + rows), categories, cutoff)
