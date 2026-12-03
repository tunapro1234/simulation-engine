"""LLM predictor with a calibration step fitted on OPEN people: the LLM is asked about open people as of a fake cutoff one
period earlier (only the purchases before that date), and the calibrator learns how its answers map to what they really
bought in the following period. Then the test answers (real cutoff) go through the same map. Steps: model/predictor/calibration.py.
data["calibrator"] (setup "calibrator"; default "platt-500", the method of 1021/1030):
  platt-500          sigmoid(a * logit(p) + b), fitted on N_FIT open people (fixed draw, seed 0)
  platt-percategory  one (a, b) per category, pulled toward the pooled fit (pull chosen by 5-fold CV over all open people)
  percategory-own-rate  (1 - alpha) * platt-percategory + alpha * the person's own past rate in the category; alpha
                     (grid 0..1) minimises the open people's Brier
  percategory-own-rate-500  the same, fitted on the platt-500 draw of N_FIT open people (C1: fewer paid fit answers)
  isotonic           a monotone step function of p (pool adjacent violators) fitted on the fit people (back for 0746)
  isotonic-persistence-level  isotonic, then one logit shift to the persistence predictor's mean at the same cutoff (0747)
The answers come from the API (model/predictor/llm) or, when data["model"] is a local base model, from
model/predictor/local_yesno (P(yes) on the GPU, 0 USD), so a node can change only the model.
data["labelled"] (setup "labelled", M2): fit the calibrator on n open people (model/predictor/labelled.py) instead.
data["llm_repeats"] (setup "llm_repeats", default 1): ask each prompt that many times (cache repeats 0..n-1) and use the mean
answer, for the fit and the test, so one calibrator is fitted on the means (unlike setup "repeats", which reruns the whole
predictor, calibrator included, and averages the calibrated tables).
Input: data (people, history, categories, cutoff, period_days; target is never read), write_persona.
Output: test people only (everyone if there is no split), columns person, category, probability; attrs cost,
fallback_people, calls and fit_calls (person -> cache file of the test and fit answers) and calibration (the fitted numbers)."""
import numpy as np
import pandas as pd
from model.predictor import calibration as cal
from model.predictor.lightgbm.predict import bought_in
from model.predictor.labelled import labelled
from model.predictor.persistence.predict import predict as persistence

N_FIT = 500  # open people the platt-500 fit is made on
CALIBRATORS = ["platt-500", "platt-percategory", "percategory-own-rate", "percategory-own-rate-500", "isotonic",
               "isotonic-persistence-level"]  # platt-allopen (1530) removed after group A; git keeps it
ALPHAS = np.round(np.arange(0, 1.0001, 0.05), 2)
LOCAL = {"Qwen/Qwen3-1.7B-Base", "Qwen/Qwen3-8B-Base"}  # local base models, read by model/predictor/local_yesno on the GPU (8B: AWS L4)


def reader(name):
    """The answer source: local_yesno for a local base model, else the API predictor (imported only then)."""
    if name in LOCAL:
        import model.predictor.local_yesno.predict as local  # torch: only in .venv-gpu
        return local
    import model.predictor.llm.predict as api  # anthropic: only in .venv
    return api


def prompt_writer(model):
    """The write_prompt of the answer source for this model (run.py uses it for the site's Prompts tab)."""
    return reader(model).write_prompt


def mean_answers(ask, data, write_persona) -> pd.DataFrame:
    """ask() once per llm_repeats (repeat 0..n-1) and the mean probability; costs and fallbacks summed, calls of repeat 0."""
    if not data.get("llm_repeats"):
        return ask(data, write_persona)  # the plain path (setup "repeats" sets data["repeat"])
    tables = [ask({**data, "repeat": r}, write_persona) for r in range(data["llm_repeats"])]
    keys = tables[0][["person", "category"]].to_numpy()
    assert all((t[["person", "category"]].to_numpy() == keys).all() for t in tables), "llm_repeats: tables differ in row order"
    out =tables[0].assign(probability=np.mean([t["probability"].to_numpy() for t in tables], axis=0))
    out.attrs = dict(tables[0].attrs)
    out.attrs["cost"] = {k: v if isinstance(v, str) else sum(t.attrs["cost"][k] for t in tables) for k, v in tables[0].attrs["cost"].items()}
    out.attrs["fallback_people"] = sum(t.attrs["fallback_people"] for t in tables)
    return out


def calibrator(kind, train, data, fit_people, fake) -> tuple:
    """Fits on the open answers `train` (index person, category) and returns (function of test answers -> probability, info)."""
    categories, days = list(data["categories"]), data["period_days"]
    y = bought_in(data["history"], fit_people, categories, fake, data["cutoff"])
    p, yv = train.reindex(y.index).to_numpy(), y.to_numpy(float)
    z, cat = cal.logit(p), y.index.get_level_values("category").to_numpy()
    a, b = cal.fit(z, yv)
    info = {"a": float(a), "b": float(b)}
    if kind == "platt-500":
        return (lambda t: cal.sigmoid(a * cal.logit(t["probability"].to_numpy()) + b)), info
    if kind in ("platt-percategory", "percategory-own-rate", "percategory-own-rate-500"):
        strength = cal.choose_strength(z, yv, cat, y.index.get_level_values("person").to_numpy())
        pooled, fits = cal.fit_by_group(z, yv, cat, strength)
        info.update(strength=strength, by_category={str(c): [float(v) for v in w] for c, w in fits.items()})
        by_category = lambda t: cal.apply_by_group(cal.logit(t["probability"].to_numpy()), t["category"].to_numpy(), pooled, fits)
        if kind == "platt-percategory":
            return by_category, info
        rate = cal.own_rate(data["history"], fit_people, categories, fake, days).reindex(y.index).to_numpy()
        base = cal.apply_by_group(z, cat, pooled, fits)
        alpha = float(ALPHAS[np.argmin([(((1 - w) * base + w * rate - yv) ** 2).mean() for w in ALPHAS])])
        info.update(alpha=alpha)

        def mix(t):
            r = cal.own_rate(data["history"], list(t["person"].unique()), categories, data["cutoff"], days)
            return (1 - alpha) * by_category(t) + alpha * r.reindex(pd.MultiIndex.from_frame(t[["person", "category"]])).to_numpy()
        return mix, info
    if kind in ("isotonic", "isotonic-persistence-level"):
        knots, values = cal.isotonic(p, yv)
        info.update(knots=len(knots))
        shape = lambda t: np.interp(t["probability"].to_numpy(), knots, values)
        return (shape if kind == "isotonic" else persistence_level(shape, data, info)), info
    raise ValueError(f"llm_calibrated: unknown calibrator {kind!r}, choose one of {CALIBRATORS}")


def persistence_level(shape, data, info):
    """isotonic-persistence-level (0747): the isotonic shape moved by one logit shift, so that its mean on the asked cells
    equals the persistence predictor's mean on the same cells at the same cutoff. The level then follows the people's recent
    purchases, which move with the shift between windows, instead of the fake window's buy rate (REES46: 0.0100 vs 0.0065)."""
    def apply(t):
        cells = pd.MultiIndex.from_frame(t[["person", "category"]])
        target = persistence(data).set_index(["person", "category"])["probability"].reindex(cells).mean()
        z, lo, hi = cal.logit(np.clip(shape(t), 1e-4, 1 - 1e-4)), -10.0, 10.0
        for _ in range(60):  # bisection on c: the mean of sigmoid(z + c) grows with c
            c = (lo + hi) / 2
            lo, hi = (c, hi) if cal.sigmoid(z + c).mean() < target else (lo, c)
        info.update(level_target=float(target), level_shift=float(c))
        return cal.sigmoid(z + c)
    return apply

def predict(data, write_persona) -> pd.DataFrame:
    kind = data.get("calibrator") or "platt-500"
    ask = reader(data.get("model")).predict
    people, cutoff = data["people"], data["cutoff"]
    fake = cutoff - pd.Timedelta(days=data["period_days"])
    open_people = people[people["split"] == "open"] if "split" in people else people
    if data.get("labelled"):  # setup "labelled" (M2): fit on n open people (model/predictor/labelled.py)
        fit_people = labelled(open_people, data["labelled"])
    else:
        fit_people = open_people.sample(min(N_FIT, len(open_people)), random_state=0) if kind.endswith("-500") else open_people
    fit_people = fit_people.drop(columns="split", errors="ignore")
    fake_data = {**data, "people": fit_people, "history": data["history"][data["history"]["date"] < fake], "cutoff": fake}

    asked = mean_answers(ask, fake_data, write_persona)  # answers as of the fake cutoff
    train = asked.set_index(["person", "category"])["probability"]
    apply, info = calibrator(kind, train, data, list(fit_people["person"]), fake)
    print(f"llm_calibrated {kind}: {', '.join(f'{k} = {v}' for k, v in info.items() if k != 'by_category')} "
          f"(fitted on {len(fit_people)} open people)")

    test = mean_answers(ask, data, write_persona)
    out = test.assign(probability=np.clip(apply(test), 0, 1))
    out.attrs["cost"] = {k: v if isinstance(v, str) else v + asked.attrs["cost"][k] for k, v in test.attrs["cost"].items()}
    out.attrs["fallback_people"] = test.attrs["fallback_people"] + asked.attrs["fallback_people"]
    out.attrs["calls"], out.attrs["fit_calls"] = test.attrs["calls"], asked.attrs["calls"]
    out.attrs["calibration"] = {**info, "calibrator": kind, "n_fit": len(fit_people), "fake_cutoff": f"{fake:%Y-%m-%d}"}
    return out
