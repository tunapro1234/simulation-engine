"""Store counts persona: the history_counts persona for a store that is not Amazon (REES46). The same overall lines (purchases,
spend, latest purchases) without "Amazon" or the dollar sign (the store's currency is not documented), then the same line per
asked category. Purchases only: views and carts are in the store_behaviour persona.
Input: person (unused), history (that person's purchases before the cutoff), data (reads categories and cutoff only).
Output: English text."""
from model.persona.history_counts.persona import category_line
from model.persona.history_summary.persona import lines


def name(category) -> str:  # REES46 keeps categories without a code as "id:<number>": meaningless in a prompt
    return "a category without a name" if str(category).startswith("id:") else str(category)


def overall(history) -> list:
    if len(history) == 0:
        return ["Purchase history in this online store: no purchases on record."]
    s = lines(history.assign(category=history["category"].map(name)))
    return ["Purchase history in this online store (prices in the store's currency):", s["purchases"],
            s["spend"].replace("$", ""), s["recent"].replace("$", "")]


def write(person, history, data=None) -> str:
    cutoff, categories = data["cutoff"], list(data["categories"])
    by_category = dict(tuple(history.groupby("category")))
    rows = [category_line(c, by_category.get(c, history.iloc[:0]), cutoff) for c in categories]
    return "\n".join(overall(history) + [f"Purchases per category before {cutoff:%Y-%m-%d}:"] + rows)
