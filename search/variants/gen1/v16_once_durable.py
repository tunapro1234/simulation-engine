"""Once-bought cells, asked directly: counts, then a short question for the model to judge whether each single item is a
consumable (re-bought) or durable (bought once) before it gives probabilities."""
from search.seedlib import by_category, counts_line, overall, prompt, short

FORMAT = "probs-json"


def write(history, categories, cutoff, context=None):
    rows, singles = [], []
    for c, h in by_category(history, categories).items():
        rows.append(counts_line(c, h, cutoff))
        if len(h) == 1:
            singles.append(f"- {c}: {short(h['title'].iloc[0])}")
    note = ["Categories bought exactly once, with the item (judge whether it is used up and re-bought, or bought once and "
            "kept):"] + singles if singles else []
    return prompt("\n".join(overall(history) + [f"Purchases per category before {cutoff:%Y-%m-%d}:"] + rows + note),
                  categories, cutoff)
