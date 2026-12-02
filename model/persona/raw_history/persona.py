"""Raw history persona (B9): the person's purchases in each asked category as a plain dated list, no prose and no summary
numbers. Kinzinger et al. 2026 (arXiv 2606.04592): a raw history of a person's past answers beat a narrative persona
summary in every model cell (survey panel answers, not purchases; this persona tries the same idea on purchases). At most MAX_DATES dates per category, newest first.
Input: person (unused), history (that person's purchases before the cutoff), data (reads categories and cutoff only).
Output: English text."""

MAX_DATES = 15  # newest buying days listed per category; older ones are counted


def write(person, history, data=None) -> str:
    cutoff, categories = data["cutoff"], list(data["categories"])
    by_category = dict(tuple(history.groupby("category")))
    rows = [f"Amazon purchase days before {cutoff:%Y-%m-%d}, per category, newest first:"]
    for c in categories:
        h = by_category.get(c)
        if h is None:
            rows.append(f"{c}: none")
            continue
        days = h["date"].drop_duplicates().sort_values(ascending=False)
        listed = ", ".join(f"{d:%Y-%m-%d}" for d in days.head(MAX_DATES))
        rows.append(f"{c}: {listed}" + (f" (+{len(days) - MAX_DATES} earlier days)" if len(days) > MAX_DATES else ""))
    return "\n".join(rows)
