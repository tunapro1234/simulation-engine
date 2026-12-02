"""One-off (2 Dec): calls.json.gz (and calibration.json for calibrated predictors) for API LLM experiments that ran before
run.py recorded them, and requests.json.gz: the request of every cache record made before 2 Dec 11:00 (those kept only
the answer), rebuilt and checked against the record's cache key (sha256 of model, system prompt, prompt and repeat).
Runs each experiment's predictor again from the answer cache with no key (so an uncached prompt fails instead of
paying), and keeps the index only if the rebuilt predictions equal the saved predictions.parquet.
Not a re-run: result.json and predictions.parquet are not touched. Usage: .venv/bin/python verification/backfill_calls.py"""
import gzip, importlib, json, os, pathlib, sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.environ["OMEGA_ANTHROPIC_KEY_FILE"] = "/nonexistent"  # cache only: never a paid call
import pandas as pd
import run


def call_entries(calls):
    """attrs["calls"] as (person, file, step): a list of {person, file, step} (from 2 Dec 11:20) or a person -> file dict."""
    if isinstance(calls, dict):
        return [(person, file, "predict") for person, file in calls.items()]
    return [(c["person"], c["file"], c["step"]) for c in calls or []]


def backfill(folder):
    plan, result = json.loads((folder / "plan.json").read_text()), json.loads((folder / "result.json").read_text())
    s = plan["setup"]
    data = importlib.import_module(f"data.{s['data']}.load").load(s.get("cutoff"))
    data.pop("target"), data.pop("target_orders", None)  # honesty rule: the predictor never sees either
    data["people"] = run.sample(data["people"], s.get("sample", "test-all"))
    test = sorted(data["people"].loc[data["people"]["split"] == "test", "person"])
    write_persona = importlib.import_module(f"model.persona.{s['persona']}.persona").write
    predict = importlib.import_module(f"model.predictor.{s['predictor']}.predict").predict
    apply = importlib.import_module("model.world.world").apply
    llm = importlib.import_module("model.predictor.llm.predict")
    rows, groups = data["people"].set_index("person", drop=False), dict(tuple(data["history"].groupby("person")))
    tables, calls, fit_calls, calibration, requests = [], [], [], [], {}
    for r in range(s.get("repeats", 1)):
        data["repeat"], data["model"], data["calibrator"] = r, s.get("model"), s.get("calibrator")
        raw = predict(data, write_persona)
        calls.append(raw.attrs.get("calls"))
        fit_calls.append(raw.attrs.get("fit_calls"))
        calibration.append(raw.attrs.get("calibration"))
        model = s.get("model") or llm.MODEL
        for person, file, step in call_entries(raw.attrs["calls"]):
            if step != "predict" or file in requests or "tries" in json.loads((ROOT / file).read_text()):
                continue
            persona = write_persona(rows.loc[person], groups.get(person, data["history"].iloc[:0]), data)
            prompt = llm.write_prompt(persona, list(data["categories"]), data["cutoff"], data["period_days"])
            assert llm.cache_file(prompt, model, r).name == pathlib.Path(file).name, f"rebuilt prompt differs: {person}"
            requests[file] = {"model": model, "max_tokens": llm.MAX_TOKENS, "system": llm.SYSTEM,
                              "output_config": {"effort": "low"}, "messages": [{"role": "user", "content": prompt}]}
        table = apply(raw, s.get("constraints") or {})
        tables.append(table[table["person"].isin(test)].sort_values(["person", "category"]).reset_index(drop=True))
    mean = tables[0].assign(probability=sum(t["probability"] for t in tables) / len(tables))
    saved = pd.read_parquet(run.detail(folder.name, "predictions.parquet"))
    gap = (mean["probability"] - saved["probability"]).abs().max()
    assert mean[["person", "category"]].equals(saved[["person", "category"]]) and gap < 1e-9, f"differs by {gap}"
    details = run.DETAILS / folder.name
    details.mkdir(parents=True, exist_ok=True)
    (details / "calls.json.gz").write_bytes(gzip.compress(json.dumps(calls).encode()))
    (details / "requests.json.gz").write_bytes(gzip.compress(json.dumps(requests).encode()))
    if any(fit_calls):  # the answers a calibration step was fitted on (requests not rebuilt: fake cutoff, open people)
        (details / "fit_calls.json.gz").write_bytes(gzip.compress(json.dumps(fit_calls).encode()))
    if any(calibration) and "calibration" not in result:
        note = "rebuilt on 2 Dec from the answer cache (no API calls); the rebuilt predictions equal predictions.parquet"
        (folder / "calibration.json").write_text(json.dumps({"per_repeat": calibration, "note": note}, indent=1))
    print(folder.name, "ok:", sum(len(call_entries(c)) for c in calls), "person-calls")


if __name__ == "__main__":
    for folder in sorted((ROOT / "experiments").iterdir()):
        plan = json.loads((folder / "plan.json").read_text())
        missing = not run.detail(folder.name, "requests.json.gz").exists()
        missing |= plan["setup"]["predictor"] == "llm_calibrated" and not run.detail(folder.name, "fit_calls.json.gz").exists()
        done = (folder / "result.json").exists() and missing
        if done and plan["setup"]["predictor"].startswith("llm") and plan["setup"].get("access") == "api":
            try:
                backfill(folder)
            except Exception as error:  # e.g. a claude -p era run whose answers are not in the API cache
                print(folder.name, "skipped:", repr(error)[:200])
