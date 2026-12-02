"""Calibrated numbers-as-text: the same frozen base model and prompt as numbers_as_text, plus a two-parameter logistic fit
P = sigmoid(a * z + b) of its raw yes/no logit z. a and b are fitted on open people's labels at a fake cutoff
(cutoff - period_days, label = bought in the next period_days days), the same labels soft_token trains on; ranking is unchanged.
Input: data (people, history, categories, cutoff, period_days; target is never read), write_persona (unused).
Output: grid for test people only (everyone if there is no split), columns person, category, probability; attrs["cost"]."""
import time
import numpy as np
import pandas as pd
import torch
from model.predictor.lightgbm.predict import bought_in
from model.predictor.numbers_as_text.predict import MODEL, load_model, machine_cost, prompt_ids, yes_probability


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


def predict(data, write_persona=None) -> pd.DataFrame:
    p, categories, cutoff = data["people"], list(data["categories"]), data["cutoff"]
    split = "split" in p
    train = list(p.loc[p["split"] == "open", "person"]) if split else list(p["person"])
    people = list(p.loc[p["split"] == "test", "person"]) if split else list(p["person"])
    fake = cutoff - pd.Timedelta(days=data["period_days"])
    name, start = data.get("model") or MODEL, time.time()
    model, tok, yesno = load_model(name)
    z_train = logit(yes_probability(model, yesno, prompt_ids(tok, data, train, fake)))
    a, b = fit(z_train, bought_in(data["history"], train, categories, fake, cutoff).to_numpy(float))
    z = logit(yes_probability(model, yesno, prompt_ids(tok, data, people, cutoff)))
    del model
    torch.cuda.empty_cache()
    print(f"numbers_as_text_calibrated: a = {a:.3f}, b = {b:.3f}")
    grid = pd.MultiIndex.from_product([people, categories], names=["person", "category"])
    predictions = grid.to_frame(index=False).assign(probability=1 / (1 + np.exp(-(a * z + b))))
    predictions.attrs["cost"] = machine_cost(name, start)
    return predictions
