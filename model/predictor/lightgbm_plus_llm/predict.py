"""Stacking: the lightgbm predictor's features plus one more, the LLM's answer for that person x category (the llm predictor
with the setup persona). Does the LLM add anything LightGBM does not already know?
Training, OPEN people only: features and the LLM's answers as of a fake cutoff one period earlier (only purchases before it),
labels = bought in the following period. Prediction: the same features and the LLM's answers at the real cutoff, test people.
The LLM answers at the fake cutoff are the same cached calls llm_calibrated's platt-allopen fit uses.
Input: data (people, history, categories, cutoff, period_days; target is never read), write_persona.
Output: test people only (everyone if there is no split), columns person, category, probability; attrs cost,
fallback_people, calls and fit_calls (person -> cache file of the test and training answers), feature_importance."""
import lightgbm as lgb
import pandas as pd
from model.predictor.lightgbm.predict import PARAMS, ROUNDS, bought_in, features
from model.predictor.llm.predict import predict as ask


def table(data, people, write_persona, reference) -> tuple:
    """The lightgbm features of `people` at data's cutoff, plus the column llm (its answers); also returns the raw answers."""
    days = pd.Timedelta(days=data["period_days"])
    answers = ask({**data, "people": people}, write_persona)
    X = features(data["history"], list(people["person"]), list(data["categories"]), data["cutoff"], days, reference)
    X["llm"] = answers.set_index(["person", "category"])["probability"].reindex(X.index)
    return X, answers


def predict(data, write_persona) -> pd.DataFrame:
    people, categories, cutoff = data["people"], list(data["categories"]), data["cutoff"]
    fake = cutoff - pd.Timedelta(days=data["period_days"])
    has_split = "split" in people
    open_people = (people[people["split"] == "open"] if has_split else people).drop(columns="split", errors="ignore")
    test_people = (people[people["split"] == "test"] if has_split else people).drop(columns="split", errors="ignore")
    reference = list(open_people["person"])

    # 1) Training on open people as of the fake cutoff (history before it only).
    fake_data = {**data, "history": data["history"][data["history"]["date"] < fake], "cutoff": fake}
    X, asked = table(fake_data, open_people, write_persona, reference)
    y = bought_in(data["history"], reference, categories, fake, cutoff)
    model = lgb.train(PARAMS, lgb.Dataset(X.to_numpy(), y.reindex(X.index).to_numpy()), num_boost_round=ROUNDS)

    # 2) Prediction for test people at the real cutoff.
    X_now, test = table(data, test_people, write_persona, reference)
    out = X_now.index.to_frame(index=False)
    out["probability"] = model.predict(X_now.to_numpy())
    out.attrs["cost"] = {k: v + asked.attrs["cost"][k] if k != "model" else v for k, v in test.attrs["cost"].items()}
    out.attrs["fallback_people"] = test.attrs["fallback_people"] + asked.attrs["fallback_people"]
    out.attrs["calls"], out.attrs["fit_calls"] = test.attrs["calls"], asked.attrs["calls"]
    out.attrs["feature_importance"] = dict(zip(X.columns, model.feature_importance("gain").round(1).tolist()))
    print("lightgbm_plus_llm: gain per feature", out.attrs["feature_importance"])
    return out
