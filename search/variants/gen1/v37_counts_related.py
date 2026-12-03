"""Counts (v00) plus, for each asked category this person never bought, the related categories they did buy. Related =
categories whose buyers most over-buy the asked one among open shoppers before the cutoff (lift, shrunk for small ones). Idea: a first purchase
in a new category follows from neighbouring interests. Parent v00."""
import numpy as np
from model.persona.history_counts.persona import write as counts
from model.predictor.llm.predict import write_prompt
from search.seedlib import DAYS

FORMAT = "probs-json"
MIN_BUYERS, PRIOR, PER_CATEGORY = 30, 50, 6  # buyers of a category; pseudo-buyers at the base rate (shrinks small ones)


def prepare(history_all, categories, cutoff):
    """category -> its most related other categories (by lift), from who bought what among open people before the cutoff."""
    x = history_all[["person", "category"]].drop_duplicates().assign(one=1).pivot_table(
        index="person", columns="category", values="one", fill_value=0)
    x = x.loc[:, x.sum() >= MIN_BUYERS]
    m, rate = x.to_numpy(float), x.mean().to_numpy()
    out = {}
    for c in categories:
        if c not in x.columns:
            out[c] = []
            continue
        j = list(x.columns).index(c)
        both = m.T @ m[:, j]  # shared buyers; lift shrunk towards 1 for categories with few buyers
        lift = (both + PRIOR * rate[j]) / (m.sum(0) + PRIOR) / max(rate[j], 1e-9)
        order = [i for i in np.argsort(-lift) if x.columns[i] != c and x.columns[i] not in categories]
        out[c] = [x.columns[i] for i in order[:PER_CATEGORY] if lift[i] > 1.2]
    return out


def write(history, categories, cutoff, context=None):
    lines = [counts(None, history, {"cutoff": cutoff, "categories": categories})]
    bought = history["category"].value_counts()
    hints = []
    for c in categories:
        if c in bought.index or not context:
            continue
        near = [f"{d} ({bought[d]})" for d in context.get(c, []) if d in bought.index]
        if near:
            hints.append(f"- {c}: never bought, but bought related categories: " + ", ".join(near))
    if hints:
        lines += ["Related purchases for categories never bought (related = bought together by other shoppers):"] + hints
    return write_prompt("\n".join(lines), categories, cutoff, DAYS)
