"""Shared pieces for search variants (gen 1 seeds by omega-data; the proposer sees this file too).
A variant file search/variants/gen<g>/<id>.py has FORMAT ("probs-json" | "rank" | "days-until") and
write(history, categories, cutoff, context=None) -> the full prompt for one person; optionally prepare(history_all,
categories, cutoff) -> context, computed once over all open people's history. `history` holds one person's rows (person,
date, category, title, price, quantity), all before `cutoff` (the fake cutoff); nothing after it is ever given."""
import pandas as pd

DAYS = 84  # the forecast window, in days from the cutoff


def by_category(history, categories) -> dict:
    """category -> that person's rows in it, sorted by date (empty frame if never bought)."""
    groups = dict(tuple(history.sort_values("date").groupby("category")))
    return {c: groups.get(c, history.iloc[:0]) for c in categories}


def buying_days(h) -> pd.Series:
    return h["date"].drop_duplicates().sort_values()


def n(count, word) -> str:
    return f"{count} {word}" + ("s" if count != 1 else "")


def short(title, length=70) -> str:
    title = str(title)
    return title if len(title) <= length else title[:length - 3] + "..."


ANSWER = {
    "probs-json": 'Reply with one JSON object mapping each category name exactly as written to a probability between 0 and 1, '
                  'e.g. {"NAME": 0.3}.',
    "rank": "Reply with one JSON list of all the category names exactly as written, ordered from the most likely to be "
            'bought to the least likely, e.g. ["NAME_A", "NAME_B"].',
    "days-until": "For each category, estimate in how many days from the start date this customer will next buy an item "
                  "in it. Reply with one JSON object mapping each category name exactly as written to a number of days, "
                  'or null if not within a year, e.g. {"NAME": 30}.',
}


def question(categories, cutoff, fmt, wording=None) -> str:
    listing = "\n".join(f"- {c}" for c in categories)
    ask = wording or ("For each product category below, give the probability (0 to 1) that this customer buys at least "
                      "one item in it on Amazon.com during the {days} days starting {start}.")
    if fmt == "rank":
        ask = "Rank the product categories below by how likely this customer is to buy at least one item in each on " \
              "Amazon.com during the {days} days starting {start}."
    if fmt == "days-until":
        ask = "Starting {start}, when will this customer next buy an item in each product category below on Amazon.com?"
    return f"{ask.format(days=DAYS, start=f'{cutoff:%B %d, %Y}')}\nCategories:\n{listing}\n\n{ANSWER[fmt]}"


def prompt(persona, categories, cutoff, fmt="probs-json", wording=None) -> str:
    who = persona.strip() or "Nothing else is known about this customer."
    return f"About this customer:\n{who}\n\n{question(categories, cutoff, fmt, wording)}"


def overall(history) -> list:
    """The general lines of the history summary (as the counts persona writes them)."""
    from model.persona.history_summary.persona import lines
    if len(history) == 0:
        return ["Amazon purchase history: no purchases on record."]
    s = lines(history)
    return [s["header"], s["purchases"], s["spend"], s["recent"]]


def counts_line(category, h, cutoff) -> str:
    """The counts persona's line for one category (history_counts.category_line)."""
    from model.persona.history_counts.persona import category_line
    return category_line(category, h, cutoff)


def window_buyers(history_all, start, end) -> pd.DataFrame:
    w = history_all[(history_all["date"] >= start) & (history_all["date"] < end)]
    return w[["person", "category"]].drop_duplicates()


def category_rates(history_all, categories, cutoff) -> dict:
    """Open-people aggregates from history before the cutoff only: per category, the share of active people who bought in
    the last DAYS days (base), and among those who bought in the DAYS days before that, the share who bought again (repeat);
    plus the repeat share for people whose only purchase in that earlier window was a single item (repeat_single)."""
    d = pd.Timedelta(days=DAYS)
    recent, earlier = window_buyers(history_all, cutoff - d, cutoff), window_buyers(history_all, cutoff - 2 * d, cutoff - d)
    active = history_all.loc[history_all["date"] >= cutoff - 2 * d, "person"].nunique()
    e = history_all[(history_all["date"] >= cutoff - 2 * d) & (history_all["date"] < cutoff - d)]
    singles = e.groupby(["person", "category"]).size().loc[lambda s: s == 1].reset_index()[["person", "category"]]
    again = set(zip(recent["person"], recent["category"]))
    out = {}
    for c in categories:
        ep = earlier[earlier["category"] == c]
        sp = singles[singles["category"] == c]
        out[c] = {"base": (recent["category"] == c).sum() / max(active, 1),
                  "repeat": sum((p, c) in again for p in ep["person"]) / max(len(ep), 1),
                  "repeat_single": sum((p, c) in again for p in sp["person"]) / max(len(sp), 1)}
    return out
