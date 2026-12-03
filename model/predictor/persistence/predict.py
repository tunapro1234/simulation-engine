"""Persistence predictor: a counts baseline with no model. Per category, the chance of buying in the next period_days days is
read off a table: how often open people who bought in that category in the last period_days days bought again, and how often
those who did not bought at all. Both rates are measured at the fake cutoff (period_days back), the same way LightGBM learns.
Input: data (the load() dict; reads people, history, categories, cutoff, period_days; never target), write_persona (unused).
Output: person x category grid, columns: person, category, probability.
data["labelled"] (setup "labelled"): the rates come from n open people only (model/predictor/labelled.py); None = all."""
import pandas as pd

from model.predictor.labelled import labelled
from model.predictor.lightgbm.predict import bought_in

PRIOR = 5  # each rate is pulled towards the category's overall rate as if from 5 extra people (a rare state stays sane)


def predict(data, write_persona=None) -> pd.DataFrame:
    people, history, categories = list(data["people"]["person"]), data["history"], list(data["categories"])
    cutoff, days = data["cutoff"], pd.Timedelta(days=data["period_days"])
    p = data["people"]
    open_people = p[p["split"] == "open"] if "split" in p else p
    train = list(labelled(open_people, data.get("labelled"))["person"])

    # Rates: state = bought in [fake - days, fake), outcome = bought in [fake, cutoff); fake = cutoff - days.
    state = bought_in(history, train, categories, cutoff - 2 * days, cutoff - days)
    outcome = bought_in(history, train, categories, cutoff - days, cutoff)
    t = pd.DataFrame({"state": state, "outcome": outcome}).reset_index()
    overall = t.groupby("category")["outcome"].mean()
    rates = t.groupby(["category", "state"])["outcome"].agg(["sum", "count"]).reset_index()
    rates["rate"] = (rates["sum"] + PRIOR * rates["category"].map(overall)) / (rates["count"] + PRIOR)

    # Prediction: each person's state in the last period_days days before the real cutoff.
    now = bought_in(history, people, categories, cutoff - days, cutoff).rename("state").reset_index()
    now = now.merge(rates[["category", "state", "rate"]], on=["category", "state"], how="left")
    now["probability"] = now["rate"].fillna(now["category"].map(overall)).fillna(overall.mean())
    return now[["person", "category", "probability"]]
