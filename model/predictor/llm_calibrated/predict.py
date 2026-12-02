"""LLM predictor with a calibration step: the llm predictor's answers are passed through sigmoid(a * logit(p) + b).
a and b are fitted (logistic regression) on OPEN people at a fake cutoff one period earlier: the LLM is asked about
N_FIT open people as of cutoff - period_days, with only the purchases before that date, and the fit compares its answers
with what they really bought in the following period. Same fit as numbers_as_text_calibrated (copied: that file needs torch).
Input: data (people, history, categories, cutoff, period_days; target is never read), write_persona.
Output: test people only (everyone if there is no split), columns person, category, probability; attrs cost,
fallback_people, calls (cache files of the test answers and the fit answers) and calibration {a, b, n_fit, fake_cutoff}."""
import numpy as np
import pandas as pd
from model.predictor.lightgbm.predict import bought_in
from model.predictor.llm.predict import predict as ask

N_FIT = 500  # open people the fit is made on (fixed draw, seed 0)


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def fit(z, y, steps=30) -> np.ndarray:
    """Logistic regression of y on z (slope and intercept) by Newton's method; returns [a, b]."""
    X, w = np.stack([z, np.ones_like(z)], 1), np.array([1.0, 0.0])
    for _ in range(steps):
        p = 1 / (1 + np.exp(-X @ w))
        w -= np.linalg.solve((X * (p * (1 - p))[:, None]).T @ X + 1e-9 * np.eye(2), X.T @ (p - y))
    return w


def predict(data, write_persona) -> pd.DataFrame:
    people, categories, cutoff = data["people"], list(data["categories"]), data["cutoff"]
    fake = cutoff - pd.Timedelta(days=data["period_days"])
    open_people = people[people["split"] == "open"] if "split" in people else people
    fit_people = open_people.sample(min(N_FIT, len(open_people)), random_state=0).drop(columns="split", errors="ignore")
    fake_data = {**data, "people": fit_people, "history": data["history"][data["history"]["date"] < fake], "cutoff": fake}

    asked = ask(fake_data, write_persona)  # answers as of the fake cutoff
    train = asked.set_index(["person", "category"])["probability"]
    y = bought_in(data["history"], list(fit_people["person"]), categories, fake, cutoff)
    a, b = fit(logit(train.reindex(y.index).to_numpy()), y.to_numpy(float))
    print(f"llm_calibrated: a = {a:.3f}, b = {b:.3f} (fitted on {len(fit_people)} open people)")

    test = ask(data, write_persona)
    out = test.assign(probability=1 / (1 + np.exp(-(a * logit(test["probability"].to_numpy()) + b))))
    out.attrs["cost"] = {k: v + asked.attrs["cost"][k] if k != "model" else v for k, v in test.attrs["cost"].items()}
    out.attrs["fallback_people"] = test.attrs["fallback_people"] + asked.attrs["fallback_people"]
    out.attrs["calls"] = test.attrs["calls"] + [{**c, "step": "calibration fit"} for c in asked.attrs["calls"]]
    out.attrs["calibration"] = {"a": float(a), "b": float(b), "n_fit": len(fit_people), "fake_cutoff": f"{fake:%Y-%m-%d}"}
    return out
