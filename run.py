"""Runs one experiment from its plan: experiments/<name>/plan.json in; result.json (and prompts.json for LLMs) out in git,
predictions.parquet (and calls.json.gz, fit_calls.json.gz for LLMs) out in DETAILS/<name>/ on the HDD.
The plan's setup names the data, sample, persona, predictor, model, world constraints and repeats. The prediction is the mean over
repeats, scored on test people only, compared with the parent on the same people; the hypothesis gets its verdict by rule.
Usage: .venv/bin/python run.py experiments/<name>  (commit plan.json first; a finished experiment is never re-run; no trial runs here).
Afterwards write ABSTRACT.md by hand. On failure the traceback goes to error.txt and nothing else is written.
result.json cost: "usd" is API-EQUIVALENT (every answer at the price it first cost, cached ones included); "usd_new" (API models,
since 3 Dec) is what this run newly spent, from the ledger's "experiment" lines. An experiment id's HHMM is never reused."""
import datetime, gzip, importlib, json, pathlib, subprocess, sys, time, traceback
import pandas as pd
from verification.compare import paired, verdict
from verification.score import METRICS, score, values
from verification import pd_mix, weekly

ROOT = pathlib.Path(__file__).parent
EXPERIMENTS = ROOT / "experiments"
DETAILS = pathlib.Path("/mnt/depo1/omega/sim/experiments")  # bulky per-experiment files, not in git (CONTRACT, Disk)
LEDGER = pathlib.Path("/mnt/depo1/omega/sim/api-cost.jsonl")  # every paid API call, one JSON per line (with "experiment" since 9dea936)


def detail(name, file):
    """A bulky file of an experiment: DETAILS/<name>/<file>; files of runs before 2 Dec 11:30 may still be in the git folder."""
    path, old = DETAILS / name / file, EXPERIMENTS / name / file
    return old if old.exists() and not path.exists() else path


def git(*args):
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True).stdout.rstrip()


def uncommitted():
    """Files this run imported that differ from the commit: if any, the commit does not fully describe the code that ran.
    Called right after all imports, because Python runs the code as it was when imported; edits made later do not count."""
    imported = set()
    for module in list(sys.modules.values()):
        path = pathlib.Path(getattr(module, "__file__", None) or "/").resolve()
        if path.is_relative_to(ROOT.resolve()):
            imported.add(str(path.relative_to(ROOT.resolve())))
    changed_files = [line[3:] for line in git("status", "--porcelain", "-uno").splitlines()]
    return sorted(f for f in changed_files if f in imported)


def changed(setup, parent_setup):
    """Changed variables = every setup key whose value differs from the parent's, as [parent value, this value]."""
    return {k: [parent_setup.get(k), setup.get(k)] for k in sorted(setup.keys() | parent_setup.keys()) if setup.get(k) != parent_setup.get(k)}


def sample(people, name):
    """'test-all' keeps everyone. 'test-N' keeps all open people (for tuning) plus the first N test people sorted by ID.
    This is the only place a sample is chosen; the same N gives the same people in every experiment."""
    if name == "test-all":
        return people
    test = sorted(people.loc[people["split"] == "test", "person"])[:int(name.removeprefix("test-"))]
    return people[(people["split"] == "open") | people["person"].isin(test)].reset_index(drop=True)


def example_person(data, target, table, person):
    """The site's 'one person as an example': last purchases (no item titles: they stay off the site, omega-main 2 Dec),
    the question, the probability per category and what really happened."""
    h = data["history"][data["history"]["person"] == person].tail(5)
    t = table[table["person"] == person].merge(target, on=["person", "category"])
    out = {"last_purchases": [{"date": f"{s.date:%Y-%m-%d}", "category": s.category, "price": float(s.price)} for s in h.itertuples()],
            "question": f"Will they buy at least one item from this category in the {data['period_days']} days after {data['cutoff']:%d %b %Y}?",
            "categories": [{"category": s.category, "probability": float(s.probability), "bought": int(s.bought)}
                           for s in t.sort_values("probability", ascending=False).itertuples()]}
    if not data.get("publish_rows", True):  # rows may not be republished (rees46): no per-person data in the public repo (CONTRACT)
        return "not published: per-person rows of this dataset stay off the site (CONTRACT)"
    return out


def prompt_writer(predict, predictor, model=None):
    """The function that writes the LLM prompt, or None if the predictor does not ask an LLM. A predictor module may
    have its own write_prompt, or prompt_writer(model) when the prompt depends on the setup model (llm_calibrated:
    API or local base model); every other predictor named llm* asks through model/predictor/llm, so it sends that one."""
    module = sys.modules[predict.__module__]
    own = module.prompt_writer(model) if hasattr(module, "prompt_writer") else getattr(module, "write_prompt", None)
    if own:
        return own
    if predictor.startswith("llm"):
        return importlib.import_module("model.predictor.llm.predict").write_prompt
    return None


def prompts(data, table, people, write_persona, write_prompt):
    """A few examples for the site's Prompts tab (LLM predictors only): the prompt sent and the experiment's final
    probabilities for that person (for calibrated predictors: after calibration, not the LLM's raw answer). If the persona
    module has public(text), the prompt goes through it (history_titles masks item titles); the requests sent are unchanged."""
    p, h = data["people"].set_index("person"), data["history"]
    public = getattr(sys.modules[write_persona.__module__], "public", lambda text: text)  # a persona may mask what the site must not show
    return [{"prompt": public(write_prompt(write_persona(p.loc[[x]].reset_index().iloc[0], h[h["person"] == x], data),
                                    list(data["categories"]), data["cutoff"], data["period_days"],
                                    **({"store": data["store"]} if "store" in data else {}))),
             "answer": table[table["person"] == x].set_index("category")["probability"].round(3).to_dict()} for x in people]


def person_weights(data, test, name):
    """setup.weights: None = every test person counts the same; "population" = raking weights that make the scored test
    people look like US adults (data/weights, on the survey columns). Returns a Series indexed by person, or None."""
    if name is None:
        return None
    assert name == "population", f"unknown weights: {name}"
    weights = importlib.import_module("data.weights.weights").weights
    people = data["people"].set_index("person")
    return weights(people.loc[test])


def predict_all(data, s, test, parent_setup):
    """Calls the predictor once per repeat (data['repeat'] = 0..n-1; data['model'] = setup model, None = predictor default).
    Stops at once if the predictor reports a model other than the plan's. Returns the tables cut to test people and sorted,
    the summed cost plus wall-clock seconds, the number of fallback people per repeat, the uncommitted files at import time,
    and per repeat the predictor's attrs "calls" and "fit_calls" (person -> cache file with the full API request and response;
    fit_calls: the answers a calibration step was fitted on) and "calibration"."""
    write_persona = importlib.import_module(f"model.persona.{s['persona']}.persona").write
    predict = importlib.import_module(f"model.predictor.{s['predictor']}.predict").predict
    apply = importlib.import_module("model.world.world").apply
    importlib.import_module("model.predictor.constant.predict")  # used later as the baseline; imported now so the check below sees it
    if s.get("weights") or parent_setup.get("weights"):
        importlib.import_module("data.weights.weights")  # used later for scoring; imported now so the check below sees it
    loaded_uncommitted = uncommitted()
    tables, cost, fallback, start = [], {}, [], time.time()
    extra = {"calls": [], "fit_calls": [], "calibration": []}
    for r in range(s.get("repeats", 1)):
        data["repeat"] = r
        data["model"] = s.get("model")
        data["calibrator"] = s.get("calibrator")  # llm_calibrated: which calibration (None = its default)
        data["batch"], data["usd_limit"] = s.get("batch"), s.get("usd_limit")  # llm: Message Batches path (None = on) and its USD stop
        data["live_reason"] = s.get("live_reason")  # llm: why batch is false (required then)
        data["llm_repeats"] = s.get("llm_repeats")  # llm_calibrated: mean of that many answers per prompt, one calibrator
        data["effort"] = s.get("effort")  # llm: the API's output_config effort (None = low, as before)
        data["labelled"] = s.get("labelled")  # lightgbm, llm_calibrated: learn labels from n open people only (M2)
        raw = predict(data, write_persona)
        reported = raw.attrs.get("cost", {}).get("model")
        if reported is not None and reported != s.get("model"):
            raise ValueError(f"predictor used model {reported}, the plan says {s.get('model')}")
        for key, value in raw.attrs.get("cost", {}).items():
            if isinstance(value, str):
                cost[key] = value
            else:
                cost[key] = cost.get(key, 0) + value
        fallback.append(raw.attrs.get("fallback_people", 0))
        for key in extra:
            extra[key].append(raw.attrs.get(key))
        table = apply(raw, s.get("constraints") or {}, data)
        table = table[table["person"].isin(test)].sort_values(["person", "category"]).reset_index(drop=True)
        if tables:
            assert table[["person", "category"]].equals(tables[0][["person", "category"]]), "repeats predicted different grids"
        tables.append(table)
    cost["seconds"] = round(time.time() - start, 1)
    return tables, cost, fallback, write_persona, predict, loaded_uncommitted, extra


def new_spend(name, since) -> float:
    """USD of this run's new API calls: the ledger lines with "experiment" = name written since `since` (cached answers cost 0)."""
    rows = [json.loads(line) for line in LEDGER.read_text().splitlines() if line.strip()] if LEDGER.exists() else []
    return round(sum(r["usd"] for r in rows if r.get("experiment") == name and r["date"] >= since), 6)


def plain(x):
    """x with numpy scalars as Python ones and dict keys as JSON allows (REES46 person IDs are numpy int64); str keys unchanged."""
    if isinstance(x, dict):
        return {(k.item() if hasattr(k, "item") else k): plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [plain(v) for v in x]
    return x.item() if hasattr(x, "item") and not hasattr(x, "__len__") else x


def run(folder):
    folder = pathlib.Path(folder)
    plan = json.loads((folder / "plan.json").read_text())
    s = plan["setup"]
    assert not (folder / "result.json").exists(), "already run: an experiment is a permanent record"
    assert s.get("batch") is not False or s.get("live_reason"), "setup batch: false (full-price live API calls) needs a live_reason"
    (folder / "error.txt").unlink(missing_ok=True)
    assert git("log", "-1", "--format=%h", "--", str(folder.resolve() / "plan.json")), "commit plan.json before running"
    same_time = [p.name for p in EXPERIMENTS.iterdir() if p.is_dir() and p.name[11:15] == folder.name[11:15] and p.name != folder.name]
    assert not same_time, f"experiment id HHMM {folder.name[11:15]} is already used by {same_time}: pick another"
    started = datetime.datetime.now().isoformat(timespec="seconds")  # cost.usd_new: ledger lines of this run from here on
    data = importlib.import_module(f"data.{s['data']}.load").load(s.get("cutoff"))
    target = data.pop("target")  # honesty rule: prediction code never gets the target
    target_orders = data.pop("target_orders", None)  # the real orders after the cutoff (weekly_error), same rule
    data["people"] = sample(data["people"], s.get("sample", "test-all"))
    test = sorted(data["people"].loc[data["people"]["split"] == "test", "person"])
    target = target[target["person"].isin(test)]
    parent_setup = {}
    if plan["parent"]:
        parent = EXPERIMENTS / plan["parent"]
        parent_setup = json.loads((parent / "plan.json").read_text())["setup"]
    tables, cost, fallback, write_persona, predict, loaded_uncommitted, extra = predict_all(data, s, test, parent_setup)
    # The experiment's prediction is the MEAN of the repeats' probabilities (an average of runs scores better than one run;
    # repeat_mean below is the plain mean of the single-run scores, for comparison).
    mean = tables[0].assign(probability=sum(t["probability"] for t in tables) / len(tables))
    constant = importlib.import_module("model.predictor.constant.predict").predict(data)
    constant = constant[constant["person"].isin(test)]

    w = person_weights(data, test, s.get("weights"))
    result = score(mean, target, constant, weights=w)
    result["scored"] = f"mean of {len(tables)} repeat(s)' probabilities" + (f", {s['weights']} weights" if w is not None else "")
    result["repeats"] = [values(t, target, w) for t in tables]
    result["repeat_mean"] = {m: float(pd.Series([r[m] for r in result["repeats"]]).mean()) for m in METRICS}
    result["repeat_spread"] = {m: float(pd.Series([r[m] for r in result["repeats"]]).std(ddof=1)) if len(tables) > 1 else 0.0 for m in METRICS}
    result["fallback_people"] = fallback
    result["vs_constant"] = paired(mean, constant, target, w, w)
    result["vs_parent"], result["changed"], result["verdict"] = None, {}, None
    if plan["parent"]:
        parent_w = person_weights(data, test, parent_setup.get("weights"))  # each side scored the way its own plan says
        result["vs_parent"] = paired(mean, pd.read_parquet(detail(plan["parent"], "predictions.parquet")), target, w, parent_w)
        result["changed"] = changed(s, parent_setup)
    TOTALS = {"weekly_error": ("weekly", weekly), "pd_mix_error": ("pd_mix", pd_mix)}  # metrics on order totals, not per person
    if plan["hypothesis"]["metric"] in TOTALS:  # verification/weekly.py, pd_mix.py: the parent on the same people
        metric, (key, module) = plan["hypothesis"]["metric"], TOTALS[plan["hypothesis"]["metric"]]
        assert target_orders is not None, f"{metric} needs the loader's target_orders"
        result[key] = module.score(data, target_orders, test, s.get("constraints") or {},
                                   (parent_setup.get("constraints") or {}) if plan["parent"] else None)
        result[metric] = result[key][metric]
        if plan["parent"]:
            result["vs_parent"][metric] = result[key]["vs_parent"]
    if plan["parent"]:
        result["verdict"] = verdict(plan["hypothesis"], result["vs_parent"])
    result["cost"] = cost
    if str(cost.get("model", "")).startswith("claude-"):  # usd is API-equivalent (cached answers at their first price); usd_new = new spend
        result["cost"]["usd_new"] = new_spend(folder.name, started)
    result["commit"] = git("rev-parse", "--short", "HEAD")
    result["uncommitted"] = loaded_uncommitted
    result["date"] = datetime.datetime.now().isoformat(timespec="seconds")
    result["example_person"] = example_person(data, target, mean, test[0])
    if any(extra["calibration"]):
        result["calibration"] = extra["calibration"]  # one {a, b, n_fit, fake_cutoff} per repeat
    details = DETAILS / folder.name
    details.mkdir(parents=True, exist_ok=True)
    mean.attrs = {}  # attrs (calls, calibration, ...) are already in extra; parquet JSON-encodes attrs and numpy int keys break it
    mean.to_parquet(details / "predictions.parquet")
    write_prompt = prompt_writer(predict, s["predictor"], s.get("model"))
    if write_prompt:
        examples = prompts(data, mean, test[:3], write_persona, write_prompt)
        where = folder if data.get("publish_rows", True) else details  # rows that may not be republished stay on depo1
        (where / "prompts.json").write_text(json.dumps(plain(examples), ensure_ascii=False, indent=1))
    for name in ["calls", "fit_calls"]:  # index for the site's download: per repeat, person -> cache file (gitignored, like the cache)
        if any(extra[name]):
            (details / f"{name}.json.gz").write_bytes(gzip.compress(json.dumps(plain(extra[name])).encode()))
    (folder / "result.json").write_text(json.dumps(plain(result), ensure_ascii=False, indent=1))
    return result


if __name__ == "__main__":
    try:
        result = run(sys.argv[1])
    except Exception:
        (pathlib.Path(sys.argv[1]) / "error.txt").write_text(traceback.format_exc())
        raise
    for m in METRICS:
        print(f"{m:12} {result[m]['value']:.4f} [{result[m]['low']:.4f}, {result[m]['high']:.4f}]  constant {result['constant'][m]['value']:.4f}",
              f" vs parent {result['vs_parent'][m]['value']:+.4f}" if result["vs_parent"] else "")
    print("verdict:", result["verdict"], "| changed:", result["changed"], "| cost:", result["cost"])
