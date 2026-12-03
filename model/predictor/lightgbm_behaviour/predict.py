"""LightGBM with browsing: the lightgbm predictor's purchase features plus views and cart adds per person x category
(REES46 data["behaviour"]). One change against model/predictor/lightgbm: these columns are added; parameters, training
(fake cutoff, labels = purchases in the next period_days days, open people only) and prediction are the same.
Asks whether browsing carries signal for a trained model, apart from how an LLM reads it (experiment 0744).
Input: data (people, history, behaviour, categories, cutoff, period_days; never target), write_persona (unused).
Output: person x category grid, columns: person, category, probability."""
import lightgbm as lgb
import pandas as pd
from model.predictor.labelled import labelled
from model.predictor.lightgbm.predict import PARAMS, ROUNDS, bought_in, features


def browsing(behaviour, people, categories, cutoff, days) -> pd.DataFrame:
    """Views and cart adds per person x category before the cutoff: in the last period_days days, in all history, distinct
    items viewed, days since the last view, and the person's views over all categories in the last period."""
    b = behaviour[(behaviour["date"] < cutoff) & behaviour["person"].isin(people) & behaviour["category"].isin(categories)]
    recent = b[b["date"] >= cutoff - days]
    grid = pd.MultiIndex.from_product([people, categories], names=["person", "category"])
    f = pd.DataFrame(index=grid)
    for event in ["view", "cart"]:
        f[f"{event}s_last_period"] = recent[recent["event"] == event].groupby(["person", "category"]).size()
        f[f"{event}s_all_history"] = b[b["event"] == event].groupby(["person", "category"]).size()
    views = b[b["event"] == "view"]
    f["items_viewed"] = views.groupby(["person", "category"])["item"].nunique()
    f = f.fillna(0)
    f["days_since_last_view"] = (cutoff - views.groupby(["person", "category"])["date"].max()).dt.days.reindex(grid).fillna(9999)
    f["person_views_last_period"] = f.groupby(level="person")["views_last_period"].transform("sum")
    return f


def table(data, people, cutoff, days, reference) -> pd.DataFrame:
    categories = list(data["categories"])
    return features(data["history"], people, categories, cutoff, days, reference).join(
        browsing(data["behaviour"], people, categories, cutoff, days))


def predict(data, write_persona=None) -> pd.DataFrame:
    people, history, categories = list(data["people"]["person"]), data["history"], list(data["categories"])
    cutoff, days = data["cutoff"], pd.Timedelta(days=data["period_days"])
    fake_cutoff = cutoff - days

    p = data["people"]
    open_people = p[p["split"] == "open"] if "split" in p else p
    reference = list(open_people["person"])
    train = list(labelled(open_people, data.get("labelled"))["person"])
    X = table(data, train, fake_cutoff, days, reference)  # features and browsing up to the fake cutoff only
    y = bought_in(history, train, categories, fake_cutoff, cutoff)
    model = lgb.train(PARAMS, lgb.Dataset(X.to_numpy(), y.to_numpy()), num_boost_round=ROUNDS)

    X_now = table(data, people, cutoff, days, reference)
    result = X_now.index.to_frame(index=False)
    result["probability"] = model.predict(X_now.to_numpy())
    return result
