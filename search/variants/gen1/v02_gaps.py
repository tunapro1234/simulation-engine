"""Typical gaps: per category, the gaps between buying days (median, shortest, longest) and the days since the last one."""
from search.seedlib import buying_days, by_category, overall, prompt

FORMAT = "probs-json"


def write(history, categories, cutoff, context=None):
    rows = []
    for c, h in by_category(history, categories).items():
        days = buying_days(h)
        if len(days) == 0:
            rows.append(f"- {c}: never"); continue
        since = (cutoff - days.iloc[-1]).days
        if len(days) == 1:
            rows.append(f"- {c}: bought on one day only, {since} days ago"); continue
        g = days.diff().dt.days.dropna()
        rows.append(f"- {c}: {len(days)} buying days; gaps median {g.median():.0f}, shortest {g.min():.0f}, longest "
                    f"{g.max():.0f} days; last {since} days ago")
    return prompt("\n".join(overall(history) + ["Gaps between buying days per category:"] + rows), categories, cutoff)
