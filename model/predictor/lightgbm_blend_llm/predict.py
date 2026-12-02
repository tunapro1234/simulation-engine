"""Blend: logit P = w x logit(LightGBM) + (1 - w) x logit(calibrated LLM), with w fitted on OPEN people (Halawi et al. 2024,
arXiv:2402.18563: a blend of a model forecast and a strong baseline beat both).
Fit, open people at a fake cutoff one period earlier (only purchases before it), labels = bought in the following period:
- LightGBM: out-of-fold predictions (FOLDS folds over people; each fold's model trained at an even earlier cutoff, as the
  lightgbm predictor does), so w does not see in-sample trees;
- LLM: the llm predictor's answers at the fake cutoff (setup persona), Platt-calibrated on all open people;
- w: the grid value with the lowest open Brier.
Prediction, test people at the real cutoff: the lightgbm predictor trained on all open people, the LLM's test answers
through the same Platt fit, blended with w.
Input: data (people, history, categories, cutoff, period_days; target is never read), write_persona.
Output: test people only (everyone if there is no split), columns person, category, probability; attrs cost,
fallback_people, calls, fit_calls and calibration {a, b, w}."""
import numpy as np
import pandas as pd
from model.predictor import calibration as cal
from model.predictor.lightgbm.predict import bought_in, predict as lightgbm
from model.predictor.llm.predict import predict as ask

FOLDS = 5
WEIGHTS = np.round(np.arange(0, 1.0001, 0.05), 2)


def out_of_fold(fake_data, people) -> pd.Series:
    """LightGBM predictions for open people at the fake cutoff, each from a model that never saw that person."""
    fold = np.random.default_rng(0).permutation(len(people)) % FOLDS
    parts = []
    for k in range(FOLDS):
        p = people.assign(split=np.where(fold == k, "test", "open"))
        pred = lightgbm({**fake_data, "people": p})
        parts.append(pred[pred["person"].isin(p.loc[fold == k, "person"])])
    return pd.concat(parts).set_index(["person", "category"])["probability"]


def predict(data, write_persona) -> pd.DataFrame:
    people, categories, cutoff = data["people"], list(data["categories"]), data["cutoff"]
    fake = cutoff - pd.Timedelta(days=data["period_days"])
    has_split = "split" in people
    open_people = (people[people["split"] == "open"] if has_split else people).drop(columns="split", errors="ignore")
    fake_data = {**data, "history": data["history"][data["history"]["date"] < fake], "cutoff": fake}

    y = bought_in(data["history"], list(open_people["person"]), categories, fake, cutoff)
    asked = ask({**fake_data, "people": open_people}, write_persona)
    z_llm = cal.logit(asked.set_index(["person", "category"])["probability"].reindex(y.index).to_numpy())
    a, b = cal.fit(z_llm, y.to_numpy(float))
    z_llm = a * z_llm + b
    z_gbm = cal.logit(out_of_fold(fake_data, open_people.reset_index(drop=True)).reindex(y.index).to_numpy())
    brier = [((cal.sigmoid(w * z_gbm + (1 - w) * z_llm) - y.to_numpy()) ** 2).mean() for w in WEIGHTS]
    w = float(WEIGHTS[int(np.argmin(brier))])
    print(f"lightgbm_blend_llm: a = {a:.3f}, b = {b:.3f}, w = {w} (open Brier {min(brier):.5f}, fitted on {len(open_people)} open people)")

    test = ask(data, write_persona)
    gbm = lightgbm(data).set_index(["person", "category"])["probability"]
    t = cal.logit(gbm.reindex(pd.MultiIndex.from_frame(test[["person", "category"]])).to_numpy())
    out = test.assign(probability=cal.sigmoid(w * t + (1 - w) * (a * cal.logit(test["probability"].to_numpy()) + b)))
    out.attrs["cost"] = {k: v + asked.attrs["cost"][k] if k != "model" else v for k, v in test.attrs["cost"].items()}
    out.attrs["fallback_people"] = test.attrs["fallback_people"] + asked.attrs["fallback_people"]
    out.attrs["calls"], out.attrs["fit_calls"] = test.attrs["calls"], asked.attrs["calls"]
    out.attrs["calibration"] = {"a": float(a), "b": float(b), "w": w, "n_fit": len(open_people), "fake_cutoff": f"{fake:%Y-%m-%d}"}
    return out
