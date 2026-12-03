"""Due date: per category, when the next purchase is due at the person's typical gap, said against the 84-day window."""
from search.seedlib import DAYS, buying_days, by_category, counts_line, overall, prompt

FORMAT = "probs-json"


def due(h, cutoff):
    days = buying_days(h)
    if len(days) < 2:
        return ""
    gap = days.diff().dt.days.median()
    left = gap - (cutoff - days.iloc[-1]).days
    if left < 0:
        return f"; overdue by {-left:.0f} days at the typical gap"
    return f"; next due in {left:.0f} days at the typical gap ({'inside' if left <= DAYS else 'after'} the {DAYS}-day window)"


def write(history, categories, cutoff, context=None):
    rows = [counts_line(c, h, cutoff) + due(h, cutoff) for c, h in by_category(history, categories).items()]
    return prompt("\n".join(overall(history) + [f"Purchases per category before {cutoff:%Y-%m-%d}:"] + rows), categories, cutoff)
