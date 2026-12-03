"""Calibrated ensemble of several API models (C3): each model's raw answers (cached only, 0 USD), averaged in logit space
per person x category, then one calibration fitted on open people at the fake cutoff, exactly as llm_calibrated does.
data["model"] (setup "model") = the models joined by "+", e.g. "claude-haiku-5-5+claude-sonnet-5-5+claude-opus-5-5".
data["calibrator"]: as llm_calibrated (default platt-500). Answers come from model/predictor/llm with the same persona,
prompt, repeat 0 and effort as the single-model nodes, so they are those nodes' cached answers. A prompt that is not cached
stops the run (no API client is made): this node must not buy answers.
Input: data (people, history, categories, cutoff, period_days; target is never read), write_persona.
Output: test people only, columns person, category, probability; attrs cost, fallback_people, calls, fit_calls, calibration."""
import contextlib
import numpy as np
import pandas as pd
import model.predictor.llm.predict as api
from model.predictor import calibration as cal
from model.predictor.labelled import labelled
from model.predictor.llm_calibrated.predict import N_FIT, calibrator


def prompt_writer(model):  # run.py's Prompts tab: every member asks the same prompt
    return api.write_prompt


@contextlib.contextmanager
def cached_only():
    def refuse():
        raise RuntimeError("llm_ensemble_calibrated: an answer is not cached; this node uses cached answers only (0 USD)")
    real, api.client = api.client, refuse
    try:
        yield
    finally:
        api.client = real


def ensemble(data, write_persona, models, step) -> pd.DataFrame:
    """Each model's answers, mean of their logits, back to a probability; costs summed, calls of every model kept."""
    with cached_only():
        tables = [api.predict({**data, "model": m}, write_persona) for m in models]
    keys = tables[0][["person", "category"]].to_numpy()
    assert all((t[["person", "category"]].to_numpy() == keys).all() for t in tables), "models answered different grids"
    z = np.mean([cal.logit(t["probability"].to_numpy()) for t in tables], axis=0)
    out = tables[0][["person", "category"]].assign(probability=cal.sigmoid(z))
    out.attrs["cost"] = {"model": "+".join(models), **{k: sum(t.attrs["cost"][k] for t in tables)
                                                      for k in ["cached_calls", "calls", "input_tokens", "output_tokens", "usd"]}}
    out.attrs["fallback_people"] = sum(t.attrs["fallback_people"] for t in tables)
    # site/download.py's list shape (person, file, step): every member's cache file per person (the site's raw-answer
    # view then shows the members' plain mean, not the logit mean)
    out.attrs["calls"] = [{"person": p, "file": f, "step": step} for t in tables for p, f in (t.attrs.get("calls") or {}).items()]
    return out


def predict(data, write_persona) -> pd.DataFrame:
    kind, models = data.get("calibrator") or "platt-500", data["model"].split("+")
    people, cutoff = data["people"], data["cutoff"]
    fake = cutoff - pd.Timedelta(days=data["period_days"])
    open_people = people[people["split"] == "open"] if "split" in people else people
    if data.get("labelled"):
        fit_people = labelled(open_people, data["labelled"])
    else:
        fit_people = open_people.sample(min(N_FIT, len(open_people)), random_state=0) if kind.endswith("-500") else open_people
    fit_people = fit_people.drop(columns="split", errors="ignore")
    fake_data = {**data, "people": fit_people, "history": data["history"][data["history"]["date"] < fake], "cutoff": fake}

    asked = ensemble(fake_data, write_persona, models, "calibration fit")  # answers as of the fake cutoff
    apply, info = calibrator(kind, asked.set_index(["person", "category"])["probability"], data, list(fit_people["person"]), fake)
    test = ensemble(data, write_persona, models, "predict")
    out = test.assign(probability=np.clip(apply(test), 0, 1))
    out.attrs["cost"] = {k: v if isinstance(v, str) else v + asked.attrs["cost"][k] for k, v in test.attrs["cost"].items()}
    out.attrs["fallback_people"] = test.attrs["fallback_people"] + asked.attrs["fallback_people"]
    out.attrs["calls"], out.attrs["fit_calls"] = test.attrs["calls"], asked.attrs["calls"]
    out.attrs["calibration"] = {**info, "calibrator": kind, "n_fit": len(fit_people), "fake_cutoff": f"{fake:%Y-%m-%d}",
                                "members": models, "mean": "logit"}
    return out
