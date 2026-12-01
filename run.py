"""One end-to-end run: data -> persona -> prediction -> world constraints -> score. Every run writes a new experiment folder.
Input: a short name and method names (folder names). Output: experiments/YYYY-MM-DD-HHMM-<name>/ with experiment.json, result.json,
and prompts.json for LLM predictors. Scores only test people; the predictor predicts for everyone but never sees the target.
Example: .venv/bin/python run.py constant --data open-ecommerce --changed "..." ; after the run, write ABSTRACT.md by hand.
Not for trial runs: every call is a permanent experiment record. On failure the folder stays and the error is in experiment.json."""
import argparse, datetime, importlib, json, pathlib, subprocess, traceback

ROOT = pathlib.Path(__file__).parent
EXPERIMENTS = ROOT / "experiments"


def example_person(data, target, table, person):
    """The site's 'one person as an example': last purchases, the question, the probability per category and what really happened."""
    h = data["history"][data["history"]["person"] == person].tail(5)
    t = table[table["person"] == person].merge(target, on=["person", "category"])
    return {"last_purchases": [{"date": f"{s.date:%Y-%m-%d}", "category": s.category, "price": float(s.price),
                                "title": str(s.title)[:48]} for s in h.itertuples()],
            "question": f"Will they buy at least one item from this category in the {data['period_days']} days after {data['cutoff']:%d %b %Y}?",
            "categories": [{"category": s.category, "probability": float(s.probability), "bought": int(s.bought)}
                           for s in t.sort_values("probability", ascending=False).itertuples()]}


def prompts(data, table, people, write_persona, write_prompt):
    """A few examples for the site's Prompt tab (LLM predictors only): the prompt sent and the probabilities returned for that person."""
    p, h = data["people"].set_index("person"), data["history"]
    return [{"prompt": write_prompt(write_persona(p.loc[[x]].reset_index().iloc[0], h[h["person"] == x]),
                                    list(data["categories"]), data["cutoff"], data["period_days"]),
             "answer": table[table["person"] == x].set_index("category")["probability"].round(3).to_dict()} for x in people]


def sample(people, n):
    """Narrows the people: all open people stay (for tuning), plus the first n test people sorted by ID.
    This is the only place the sample is chosen; the same n gives the same people in every experiment."""
    test = sorted(people.loc[people["split"] == "test", "person"])[:n]
    return people[(people["split"] == "open") | people["person"].isin(test)].reset_index(drop=True)


def run(name, data_name, persona="empty", predictor="constant", constraints=None, changed="", n_test=None):
    constraints = constraints or {}
    now = datetime.datetime.now()
    folder = EXPERIMENTS / f"{now:%Y-%m-%d-%H%M}-{name}"
    folder.mkdir(parents=True)
    experiment = {"name": folder.name, "date": now.isoformat(timespec="seconds"), "data": data_name, "persona": persona,
                  "predictor": predictor, "constraints": constraints, "changed": changed, "n_test": n_test,
                  "commit": subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT,
                                           capture_output=True, text=True).stdout.strip()}
    try:
        data = importlib.import_module(f"data.{data_name}.load").load()
        target = data.pop("target")  # honesty rule: prediction code never gets the target
        if n_test:
            data["people"] = sample(data["people"], n_test)
        p = data["people"]
        test = list(p.loc[p["split"] == "test", "person"]) if "split" in p else list(p["person"])
        write_persona = importlib.import_module(f"model.persona.{persona}.persona").write
        apply = importlib.import_module("model.world.world").apply
        modules = {t: importlib.import_module(f"model.predictor.{t}.predict") for t in {predictor, "constant"}}
        table = {t: apply(m.predict(data, write_persona), constraints) for t, m in modules.items()}  # the constant runs alongside every experiment
        table = {t: x[x["person"].isin(test)] for t, x in table.items()}
        target = target[target["person"].isin(test)]
        result = importlib.import_module("verification.score").score(table[predictor], target, table["constant"])
        result["scored_people"] = (f"test-{n_test}" if n_test else "test") if "split" in p else "all"
        result["example_person"] = example_person(data, target, table[predictor], test[0])
        (folder / "result.json").write_text(json.dumps(result, ensure_ascii=False, indent=1))
        if hasattr(modules[predictor], "write_prompt"):
            examples = prompts(data, table[predictor], test[:3], write_persona, modules[predictor].write_prompt)
            (folder / "prompts.json").write_text(json.dumps(examples, ensure_ascii=False, indent=1))
    except Exception:
        experiment["error"] = traceback.format_exc()
        raise
    finally:
        (folder / "experiment.json").write_text(json.dumps(experiment, ensure_ascii=False, indent=1))
    return folder, result


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("name")
    a.add_argument("--data", required=True)
    a.add_argument("--persona", default="empty")
    a.add_argument("--predictor", default="constant")
    a.add_argument("--constraints", default="{}", help='JSON, e.g. {"stock": {"ABIS_BOOK": 100}}')
    a.add_argument("--n-test", type=int, help="only the first N test people (sorted by ID); open people always stay")
    a.add_argument("--changed", default="", help="one sentence: what changed since the previous experiment")
    s = a.parse_args()
    folder, result = run(s.name, s.data, s.persona, s.predictor, json.loads(s.constraints), s.changed, s.n_test)
    print(folder)
    for metric in ["brier", "accuracy", "share_error"]:
        print(metric, {k: round(v, 4) for k, v in result[metric].items()}, "| constant:", round(result["constant"][metric]["value"], 4))
