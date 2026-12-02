"""kNN control without an LLM (omega-main, for 1543): the same K similar OPEN people as the neighbours persona, and the share
of them who bought each category in the next period, shrunk toward the category's share among all open people:
P = (bought + m x share) / (K + m). People with no purchase in the year before the cutoff (no neighbours) get the share.
m (grid M) is fitted on OPEN people at a fake cutoff one period earlier (neighbours and shares from the history before it,
labels = bought in the following period); m = 0 is the plain neighbour share.
Input: data (people, history, categories, cutoff, period_days; target is never read), write_persona (unused).
Output: test people only (everyone if there is no split), columns person, category, probability; attrs knn {m, open_brier}."""
import numpy as np
import pandas as pd
from model.persona.neighbours import persona as nb
from model.predictor.lightgbm.predict import bought_in

M = [0.0, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0]


def table(data, people) -> tuple:
    """(neighbour counts per person x category, the open-pool share per category), at data's cutoff."""
    cats = list(data["categories"])
    ids, _, nxt = nb.pool(data)
    share = pd.Series([sum(c in nxt.get(i, []) for i in ids) / len(ids) for c in cats], index=cats)
    vectors = nb.counts(data["history"], people, cats, data["cutoff"])
    rows = {}
    for person, v in zip(people, vectors):
        found = nb.nearest(v, person, data)
        rows[person] = [sum(c in b for b in found) if found else np.nan for c in cats]
    k = pd.DataFrame.from_dict(rows, orient="index", columns=cats).stack()
    k.index.names = ["person", "category"]
    return k, share


def probability(k, share, m) -> np.ndarray:
    s = share.reindex(k.index.get_level_values("category")).to_numpy()
    p = (k.to_numpy() + m * s) / (nb.K + m)
    return np.where(np.isnan(p), s, p)


def predict(data, write_persona=None) -> pd.DataFrame:
    people, cutoff = data["people"], data["cutoff"]
    fake = cutoff - pd.Timedelta(days=data["period_days"])
    has_split = "split" in people
    open_people = people[people["split"] == "open"] if has_split else people
    fake_data = {**data, "people": open_people, "history": data["history"][data["history"]["date"] < fake], "cutoff": fake}
    k, share = table(fake_data, list(open_people["person"]))
    y = bought_in(data["history"], list(open_people["person"]), list(data["categories"]), fake, cutoff).reindex(k.index).to_numpy()
    brier = [float(((probability(k, share, m) - y) ** 2).mean()) for m in M]
    m = M[int(np.argmin(brier))]
    print(f"knn: m = {m} (open Brier {min(brier):.5f}; m = 0: {brier[0]:.5f}; fitted on {len(open_people)} open people)")

    test = list((people[people["split"] == "test"] if has_split else people)["person"])
    k, share = table(data, test)
    out = k.index.to_frame(index=False).assign(probability=probability(k, share, m))
    out.attrs["knn"] = {"m": m, "open_brier": dict(zip(map(str, M), brier)), "fake_cutoff": f"{fake:%Y-%m-%d}"}
    return out
