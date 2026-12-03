"""Raw timeline: the last 40 purchases in date order (date, category, price, title), no counts."""
from search.seedlib import overall, prompt, short

FORMAT = "probs-json"
N = 40


def write(history, categories, cutoff, context=None):
    h = history.sort_values("date").tail(N)
    rows = [f"{r.date:%Y-%m-%d} {r.category} ${r.price:.2f} {short(r.title, 60)}" for r in h.itertuples()]
    return prompt("\n".join(overall(history)[:3] + [f"The last {len(rows)} purchases, oldest first:"] + rows), categories, cutoff)
