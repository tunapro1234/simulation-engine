"""Focus on cells bought exactly once: for such a category, the single item (title, price), days since, how often open
shoppers re-buy that category after a single purchase (consumable vs durable, measured), and whether this person tends
to re-buy categories they bought only once before (own track record)."""
import pandas as pd
from search.seedlib import DAYS, by_category, category_rates, counts_line, overall, prompt, short

FORMAT = "probs-json"


def prepare(history_all, categories, cutoff):
    return category_rates(history_all, categories, cutoff)


def own_repeat(history):
    """Among this person's categories (any) whose first purchase was over 180 days ago, the share bought again later."""
    first = history.groupby("category")["date"].agg(["min", "size"])
    old = first[first["min"] < history["date"].max() - pd.Timedelta(days=180)]
    return (old["size"] > 1).mean() if len(old) else None


def write(history, categories, cutoff, context=None):
    rows, rep = [], own_repeat(history) if len(history) else None
    for c, h in by_category(history, categories).items():
        line = counts_line(c, h, cutoff)
        if len(h) == 1:
            r = h.iloc[0]
            line += f"\n    single purchase: {short(r['title'])} (${r['price']:.2f}), {(cutoff - r['date']).days} days ago"
            if context:
                line += f"; shoppers who bought this category once re-bought it in the next {DAYS}-day period: {context[c]['repeat_single']:.0%}"
        rows.append(line)
    extra = [f"Of the categories this customer first bought over 6 months ago, {rep:.0%} were bought again later."] if rep is not None else []
    return prompt("\n".join(overall(history) + extra + [f"Purchases per category before {cutoff:%Y-%m-%d}:"] + rows),
                  categories, cutoff)
