"""History counts persona: the history summary's overall lines, then one line per asked category with what LightGBM sees
(how many purchases, on how many days, the last one and how long before the forecast start, the typical gap between
buying days). A category never bought is written as "never", so the model sees the zeros too.
Input: person (unused), history (that person's purchases before the cutoff), data (reads categories and cutoff only).
Output: English text."""
from model.persona.history_summary.persona import lines


def n(count, word) -> str:
    return f"{count} {word}" + ("s" if count != 1 else "")


def category_line(category, h, cutoff) -> str:
    if len(h) == 0:
        return f"- {category}: never"
    days = h["date"].drop_duplicates().sort_values()
    last = days.iloc[-1]
    gap = (f"typically every {days.diff().dt.days.median():.0f} days" if len(days) > 1 else "bought on one day only")
    return (f"- {category}: {n(len(h), 'purchase')} on {n(len(days), 'day')}, last {last:%Y-%m-%d} "
            f"({(cutoff - last).days} days before {cutoff:%Y-%m-%d}), {gap}")


def write(person, history, data=None) -> str:
    cutoff, categories = data["cutoff"], list(data["categories"])
    if len(history) == 0:
        overall = ["Amazon purchase history: no purchases on record."]
    else:
        summary = lines(history)
        overall = [summary["header"], summary["purchases"], summary["spend"], summary["recent"]]
    by_category = dict(tuple(history.groupby("category")))
    rows = [category_line(c, by_category.get(c, history.iloc[:0]), cutoff) for c in categories]
    return "\n".join(overall + [f"Purchases per category before {cutoff:%Y-%m-%d}:"] + rows)
