"""Combination: counts with both open-people aggregates per category (share who bought it in the last 84 days, share
who re-bought it after buying it), and the base-rate wording (v19)."""
from model.persona.history_counts.persona import category_line
from search.seedlib import DAYS, by_category, category_rates, overall, prompt
from search.variants.gen1.v19_wording_base_anchor import WORDING

FORMAT = "probs-json"


def prepare(history_all, categories, cutoff):
    return category_rates(history_all, categories, cutoff)


def write(history, categories, cutoff, context=None):
    rows = [category_line(c, h, cutoff) + (f"; all shoppers: {context[c]['base']:.0%} bought it in the last {DAYS} days, "
                                           f"{context[c]['repeat']:.0%} of its buyers re-bought it" if context else "")
            for c, h in by_category(history, categories).items()]
    return prompt("\n".join(overall(history) + [f"Purchases per category before {cutoff:%Y-%m-%d}:"] + rows), categories,
                  cutoff, wording=WORDING)
