"""Neighbours persona (B6): the history_summary persona plus K similar OPEN people and what they bought next.
Similar = cosine of per-category purchase counts over the year before a matching point. For the open people that point is
one period before the cutoff, so "what they bought next" (the period up to the cutoff) is history, never the target; the
person is matched on the year before the cutoff. The person is never their own neighbour.
Input: person (row with person id), history (that person's purchases before the cutoff), data (people, history, categories,
cutoff, period_days). Output: English text."""
import numpy as np
import pandas as pd
from model.persona.history_summary.persona import write as summary

K = 5
YEAR = pd.Timedelta(days=365)
SEEN = {}  # (cutoff, history rows, pool size) -> (pool ids, pool vectors, what each bought next)


def counts(history, people, categories, end) -> np.ndarray:
    h = history[(history["date"] >= end - YEAR) & (history["date"] < end)]
    table = h.groupby(["person", "category"]).size().unstack(fill_value=0)
    return np.log1p(table.reindex(index=people, columns=categories, fill_value=0).to_numpy(float))


def pool(data) -> tuple:
    p = data["people"]
    ids = list(p.loc[p["split"] == "open", "person"] if "split" in p else p["person"])
    key = (data["cutoff"], len(data["history"]), len(ids))
    if key not in SEEN:
        cats, h = list(data["categories"]), data["history"]
        match = data["cutoff"] - pd.Timedelta(days=data["period_days"])
        nxt = h[(h["date"] >= match) & h["category"].isin(cats)].groupby("person")["category"].unique()
        SEEN[key] = (ids, counts(h[h["date"] < match], ids, cats, match), nxt)
    return SEEN[key]


def nearest(v, person_id, data) -> list:
    """What each of the K open people most similar to vector v bought next (sorted category lists); [] if v is all zero."""
    if not v.any():
        return []
    ids, vectors, nxt = pool(data)
    norm = np.linalg.norm(vectors, axis=1) * np.linalg.norm(v)
    sim = np.where(norm > 0, vectors @ v / np.where(norm > 0, norm, 1), -1)
    sim[[i for i, x in enumerate(ids) if x == person_id]] = -1
    return [sorted(nxt.get(ids[i], [])) for i in np.argsort(-sim)[:K]]


def lines(person, history, data) -> str:
    """The neighbour block (with a leading newline), or "" for someone with no purchase in the year before the cutoff."""
    found = nearest(counts(history, [person["person"]], list(data["categories"]), data["cutoff"])[0], person["person"], data)
    if not found:
        return ""
    rows = [f"Customers with a similar purchase mix in the year before a given day, and which of the asked categories they bought "
            f"in the next {data['period_days']} days:"]
    rows += [f"- similar customer {n}: " + (", ".join(b) if b else "none of these categories") for n, b in enumerate(found, 1)]
    return "\n" + "\n".join(rows)


def write(person, history, data=None) -> str:
    return summary(person, history, data) + lines(person, history, data)
