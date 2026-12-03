"""Weekday pattern: counts plus the share of buying days per weekday and weekend."""
from search.seedlib import buying_days, by_category, counts_line, overall, prompt

FORMAT = "probs-json"


def write(history, categories, cutoff, context=None):
    days = buying_days(history)
    extra = []
    if len(days):
        share = days.dt.day_name().value_counts(normalize=True)
        extra = ["Buying days by weekday: " + ", ".join(f"{d[:3]} {share.get(d, 0):.0%}" for d in
                 ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"])]
    rows = [counts_line(c, h, cutoff) for c, h in by_category(history, categories).items()]
    return prompt("\n".join(overall(history) + extra + [f"Purchases per category before {cutoff:%Y-%m-%d}:"] + rows),
                  categories, cutoff)
