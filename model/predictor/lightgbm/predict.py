"""LightGBM predictor: from a person's past purchases, predicts the probability of at least one purchase in each category in the period_days days after the cutoff.
The training label comes from the history itself: it moves the cutoff period_days days back, learns "bought in the next period_days days?", then predicts at the real cutoff.
Input: data (the load() dict; reads only people, history, categories, cutoff, period_days; never target), write_persona (unused).
Output: person × category grid, columns: person, category, probability.
If people has a `split` column, the model is trained on `open` people only; the prediction goes to everyone (test included).
data["labelled"] (setup "labelled", M2): train on n open people only (model/predictor/labelled.py); None = all."""
import lightgbm as lgb
import pandas as pd
from model.predictor.labelled import labelled

YEAR = pd.Timedelta(days=365)
# seed + deterministic + force_row_wise: bit-identical runs (row/col-wise is otherwise chosen by timing)
PARAMS = {"objective": "binary", "learning_rate": 0.05, "num_leaves": 15, "seed": 0, "deterministic": True,
          "force_row_wise": True, "verbose": -1}
ROUNDS = 200  # number of trees


def features(history, people, categories, cutoff, days, reference) -> pd.DataFrame:
    """A few numbers per person × category from the purchases before the cutoff. category_buyer_share is measured on the
    `reference` people (the open people), so a person's features never depend on who else is in the sample."""
    h = history[(history["date"] < cutoff) & history["person"].isin(people) & history["category"].isin(categories)]

    def count(start, end):  # purchases per person × category in [start, end)
        w = h[(h["date"] >= start) & (h["date"] < end)]
        return w.groupby(["person", "category"]).size()

    grid = pd.MultiIndex.from_product([people, categories], names=["person", "category"])
    f = pd.DataFrame(index=grid)
    f["last_period"] = count(cutoff - days, cutoff)
    f["last_365_days"] = count(cutoff - YEAR, cutoff)
    f["all_history"] = h.groupby(["person", "category"]).size()
    f["same_period_last_year"] = count(cutoff - YEAR, cutoff - YEAR + days)  # season: the target window one year earlier
    f = f.fillna(0)
    last_purchase = h.groupby(["person", "category"])["date"].max()
    f["days_since_last_purchase"] = (cutoff - last_purchase).dt.days.reindex(grid).fillna(9999)
    f["person_last_period_total"] = f.groupby(level="person")["last_period"].transform("sum")
    w = history[(history["date"] >= cutoff - days) & (history["date"] < cutoff) & history["person"].isin(reference)]
    f["category_buyer_share"] = f.index.get_level_values("category").map(w.groupby("category")["person"].nunique() / len(reference))
    f["category_buyer_share"] = f["category_buyer_share"].fillna(0)
    return f


def bought_in(history, people, categories, start, end) -> pd.Series:
    """Whether there is at least one purchase per person × category in [start, end) (0/1)."""
    w = history[(history["date"] >= start) & (history["date"] < end)]
    buyers = pd.MultiIndex.from_frame(w[["person", "category"]].drop_duplicates())
    grid = pd.MultiIndex.from_product([people, categories], names=["person", "category"])
    return pd.Series(grid.isin(buyers).astype(int), index=grid)


def predict(data, write_persona=None) -> pd.DataFrame:
    people, history, categories = list(data["people"]["person"]), data["history"], list(data["categories"])
    cutoff, days = data["cutoff"], pd.Timedelta(days=data["period_days"])
    fake_cutoff = cutoff - days

    # 1) Training: features from the history up to the fake cutoff, labels from the next period_days days.
    p = data["people"]
    open_people = p[p["split"] == "open"] if "split" in p else p
    reference = list(open_people["person"])  # history-only features (category_buyer_share) use every open person
    train = list(labelled(open_people, data.get("labelled"))["person"])  # setup "labelled": whose labels it learns from
    X = features(history, train, categories, fake_cutoff, days, reference)
    y = bought_in(history, train, categories, fake_cutoff, cutoff)
    model = lgb.train(PARAMS, lgb.Dataset(X.to_numpy(), y.to_numpy()), num_boost_round=ROUNDS)

    # 2) Prediction: the same features, this time with all history up to the real cutoff.
    X_now = features(history, people, categories, cutoff, days, reference)
    result = X_now.index.to_frame(index=False)
    result["probability"] = model.predict(X_now.to_numpy())
    return result
