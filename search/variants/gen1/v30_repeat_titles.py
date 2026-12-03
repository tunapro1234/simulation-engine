"""Replenishment: counts plus, per category, the items bought more than once (same title), with how often and when last,
so the model can see what is used up and re-ordered."""
from search.seedlib import by_category, counts_line, overall, prompt, short

FORMAT = "probs-json"


def write(history, categories, cutoff, context=None):
    rows = []
    for c, h in by_category(history, categories).items():
        rows.append(counts_line(c, h, cutoff))
        rep = h.groupby("title")["date"].agg(["size", "max", "min"]).query("size > 1").sort_values("max", ascending=False).head(2)
        for t, r in rep.iterrows():
            every = (r["max"] - r["min"]).days / (r["size"] - 1)
            rows.append(f"    re-ordered {r['size']} times, about every {every:.0f} days, last {r['max']:%Y-%m-%d}: {short(t)}")
    return prompt("\n".join(overall(history) + [f"Purchases per category before {cutoff:%Y-%m-%d}:"] + rows), categories, cutoff)
