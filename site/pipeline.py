"""Pipeline tab (Tuna, 2 Dec): how an experiment gets from the data to its prediction, step by step, mostly pictures.
Steps: the people and their history, the persona text, the prompt, the model, the answers against the real rate, and
the calibration step when there is one. Steps that do not apply to a predictor (e.g. the prompt for LightGBM) are left
out. The numbers come from the data, predictions.parquet and the API call records; they are computed once and kept as
pipeline/<name>.json, carried over to the next build while the experiment's inputs do not change."""
import gzip
import importlib
import json

import numpy as np
import pandas as pd

from download import call_entries, dataset, key
from parts import bars, chart, escape, histogram, kpi, number, run_cost
from run import detail, sample

VERSION = "1"  # change when the numbers' shape changes: all are computed again
PERSON_BINS = [0, 1, 10, 50, 100, 250, 500, 1000, float("inf")]
PERSON_LABELS = ["none", "1-9", "10-49", "50-99", "100-249", "250-499", "500-999", "1000 or more"]
LENGTH_BINS = [0, 1, 200, 500, 1000, 2000, float("inf")]
LENGTH_LABELS = ["empty", "1-199", "200-499", "500-999", "1000-1999", "2000 or more"]
PERSONAS_MEASURED = 300  # persona texts written for the length picture (the first test people by ID)
PROBABILITY_TICKS = [(0, "0"), (0.25, "0.25"), (0.5, "0.5"), (0.75, "0.75"), (1, "1")]


def shares(values, edges):
    counts = np.histogram(values, bins=edges)[0]
    return (counts / max(len(values), 1)).tolist()


def answers_before(root, folder, test):
    """Raw LLM answers (before a calibration step) per person and category, mean over repeats, from the call records."""
    index = detail(folder.name, "calls.json.gz")
    if not index.exists():
        return None
    rows = []
    for repeat, calls in enumerate(json.loads(gzip.decompress(index.read_bytes()))):
        for person, file, step in call_entries(calls):
            if step != "predict":  # the calibration fit's answers are for open people at the fake cutoff
                continue
            answer = json.loads((root / file).read_text())["answer"] or {}
            rows += [(repeat, person, category, p) for category, p in answer.items()]
    table = pd.DataFrame(rows, columns=["repeat", "person", "category", "probability"])
    table = test_people(table, test)
    return table.groupby(["person", "category"], as_index=False)["probability"].mean()


def first_request(root, folder):
    """The settings of the first API call (model, system prompt, max tokens, effort), without the prompt."""
    index = detail(folder.name, "calls.json.gz")
    if not index.exists():
        return None
    files = [file for _, file, _ in call_entries(json.loads(gzip.decompress(index.read_bytes()))[0])]
    request = None
    for file in files:  # every call of a run has the same settings; old cache records keep only the answer
        record = json.loads((root / file).read_text())
        if record.get("tries"):
            request = record["tries"][0]["request"]
            break
    rebuilt = detail(folder.name, "requests.json.gz")  # verification/backfill_calls.py, for runs made of old records only
    if request is None and rebuilt.exists():
        request = json.loads(gzip.decompress(rebuilt.read_bytes())).get(files[0])
    return {k: v for k, v in (request or {}).items() if k != "messages"}


def test_people(table, test):
    """The rows of the test people, with the dataset's own person ids. Calls and predictions are keyed by str(person)
    since 92f3fce; the dataset's ids may be numbers (rees46)."""
    ids = {str(x): x for x in test}
    table = table[table["person"].astype(str).isin(ids)].copy()
    table["person"] = table["person"].astype(str).map(ids)
    return table


def brier(table, target):
    both = table.merge(target, on=["person", "category"])
    return float(((both["probability"] - both["bought"]) ** 2).mean())


def numbers(root, d):
    """Everything the tab draws, as plain numbers and texts."""
    setup, folder = d["setup"], root / "experiments" / d["name"]
    data = dataset(setup)
    people = sample(data["people"], setup.get("sample", "test-all"))
    test = sorted(people.loc[people["split"] == "test", "person"])
    history = data["history"][data["history"]["person"].isin(test)]
    per_person = history.groupby("person").size().reindex(test, fill_value=0)
    target = data["target"][data["target"]["person"].isin(test)]
    categories = list(data["categories"])
    counts = history["category"].value_counts()
    out = {
        "people": len(test),
        "purchases_median": float(per_person.median()),
        "purchases_per_person": shares(per_person, PERSON_BINS),
        "category_share": {c: float(counts.get(c, 0) / max(len(history), 1)) for c in categories},
        "real_rate": float(target["bought"].mean()),
        "real_by_category": target.groupby("category")["bought"].mean().to_dict(),
        "period_days": data["period_days"],
        "cutoff": f"{data['cutoff']:%d %b %Y}",
        "persona": None,
    }
    rows_ok = data.get("publish_rows", True)  # False: only derived numbers on the site (CONTRACT, raw rows off the repo and site)
    if setup["persona"] != "empty" and rows_ok:
        module = importlib.import_module(f"model.persona.{setup['persona']}.persona")
        write, public = module.write, getattr(module, "public", lambda text: text)  # public: what the site may show (run.py prompts)
        rows = people.set_index("person", drop=False)
        groups = dict(tuple(data["history"][data["history"]["person"].isin(test[:PERSONAS_MEASURED])].groupby("person")))
        seen = {k: v for k, v in data.items() if k not in ("target", "target_orders")} | {"people": people}  # as run.py passes it
        texts = [write(rows.loc[p], groups.get(p, data["history"].iloc[:0]), seen) for p in test[:PERSONAS_MEASURED]]
        out["persona"] = {"example": public(texts[0]), "lengths": shares([len(t) for t in texts], LENGTH_BINS)}
    predictions = test_people(pd.read_parquet(detail(d["name"], "predictions.parquet")), test)
    out["answers"] = shares(predictions["probability"], np.linspace(0, 1, 21))
    out["mean_predicted"] = float(predictions["probability"].mean())
    out["brier"] = brier(predictions, target)
    out["request"] = first_request(root, folder) if rows_ok else None
    result = d["result"]
    calibration = result.get("calibration")
    if not calibration and (folder / "calibration.json").exists():
        calibration = json.loads((folder / "calibration.json").read_text())["per_repeat"]
    out["calibration"] = calibration[0] if calibration else None
    before = answers_before(root, folder, test) if calibration else None
    if before is not None:
        out["before"] = {"answers": shares(before["probability"], np.linspace(0, 1, 21)),
                         "mean": float(before["probability"].mean()), "brier": brier(before, target)}
    return out


def cached(root, out, live, d):
    """The numbers from the live site's pipeline/<name>.json if the experiment did not change, else computed again."""
    stamp = VERSION + key(root / "experiments" / d["name"])
    path = f"pipeline/{d['name']}.json"
    if (live / path).exists():
        kept = json.loads((live / path).read_text())
        if kept.get("key") == stamp:
            (out / path).parent.mkdir(exist_ok=True)
            (out / path).write_text(json.dumps(kept))
            return kept
    found = {"key": stamp, **numbers(root, d)}
    (out / path).parent.mkdir(exist_ok=True)
    (out / path).write_text(json.dumps(found))
    return found


def people_step(n):
    purchases = bars(list(zip(PERSON_LABELS, n["purchases_per_person"], [None] * 8,
                              [f"{100 * x:.0f}%" for x in n["purchases_per_person"]])))
    categories = bars([(c, n["real_by_category"].get(c, 0), None, number(n["real_by_category"].get(c, 0), 2))
                       for c in sorted(n["category_share"], key=lambda c: -n["real_by_category"].get(c, 0))],
                      reference=n["real_rate"])
    order = sorted(n["category_share"], key=lambda c: -n["category_share"][c])
    past = bars([(c, n["category_share"][c], None, f'{100 * n["category_share"][c]:.1f}%') for c in order])
    inside = sum(n["category_share"].values())
    numbers_row = (kpi("People scored", f'{n["people"]:,}', "test people")
                   + kpi("Purchases per person", f'{n["purchases_median"]:.0f}', "median, before the cutoff")
                   + kpi("Real rate", number(n["real_rate"]), f'bought in a category, {n["period_days"]} days'))
    return (
        f'<section class="panel"><h2>The people and their history</h2><div class="kpis">{numbers_row}</div>'
        f"<h3>Purchases per person before {escape(n['cutoff'])}</h3>{purchases}"
        f"<h3>Share of their past purchases by category</h3>{past}"
        f'<p class="note">The {len(order)} asked categories hold {100 * inside:.0f}% of all past purchases.</p>'
        f"<h3>Real rate per category (what is predicted)</h3>{categories}"
        '<p class="note">Share of the scored people who bought at least one item in the category after the cutoff; '
        "the dashed line is the rate over all categories.</p></section>"
    )


def persona_step(n, setup):
    if not n["persona"]:
        return chart("Persona", "", f'No persona ({escape(setup["persona"])}): the model is told nothing about the '
                     "person.")
    lengths = bars(list(zip(LENGTH_LABELS, n["persona"]["lengths"], [None] * 6,
                            [f"{100 * x:.0f}%" for x in n["persona"]["lengths"]])))
    return (
        f'<section class="panel"><h2>Persona: {escape(setup["persona"])}</h2>'
        f'<h3>One real example (first test person)</h3><pre class="prompt">{escape(n["persona"]["example"])}</pre>'
        f"<h3>Length in characters</h3>{lengths}"
        f'<p class="note">Persona texts of the first {PERSONAS_MEASURED} test people, written with today\'s code.</p>'
        "</section>"
    )


def model_step(d, n, methods):
    setup, cost = d["setup"], run_cost(d["result"])
    idea = methods.get(setup.get("predictor"))
    pairs = [("Predictor", f'{setup.get("predictor")}: {idea}' if idea else setup.get("predictor") or "none"),
             ("Model", setup.get("model") or "none"), ("Compute", cost["compute"]), ("Time", cost["time"]),
             ("Cost", cost["money"])]
    request = n.get("request") or {}
    if request:
        pairs += [("System prompt", request.get("system", "")), ("Max tokens", request.get("max_tokens", "")),
                  ("Effort", (request.get("output_config") or {}).get("effort", "default"))]
    listing = "".join(f"<dt>{escape(a)}</dt><dd>{escape(str(b))}</dd>" for a, b in pairs)
    return f'<section class="panel"><h2>Model</h2><dl class="pairs">{listing}</dl></section>'


def answers_step(n):
    picture = histogram(n["answers"], PROBABILITY_TICKS, n["real_rate"], f'real rate {number(n["real_rate"], 2)}')
    return chart("Answers", picture,
                 f'Final probabilities over all people and categories; mean {number(n["mean_predicted"])} against the '
                 f'real rate {number(n["real_rate"])}. Brier {number(n["brier"], 4)}.')


def calibration_step(n):
    fit = n["calibration"]
    numbers_row = (kpi("a (slope)", number(fit["a"]), "on logit(p)") + kpi("b (shift)", number(fit["b"]), "")
                   + kpi("Fitted on", f'{fit["n_fit"]:,}', f'open people, cutoff {fit["fake_cutoff"]}'))
    before = n.get("before")
    if not before:
        return (f'<section class="panel"><h2>Calibration</h2><div class="kpis">{numbers_row}</div>'
                '<p class="note">The model\'s raw probability p is replaced by sigmoid(a · logit(p) + b).</p></section>')
    numbers_row += (kpi("Mean before → after", f'{number(before["mean"])} → {number(n["mean_predicted"])}',
                        f'real {number(n["real_rate"])}')
                    + kpi("Brier before → after", f'{number(before["brier"], 4)} → {number(n["brier"], 4)}', "lower is better"))
    picture = histogram(n["answers"], PROBABILITY_TICKS, n["real_rate"], f'real rate {number(n["real_rate"], 2)}',
                        before=before["answers"])
    return (
        f'<section class="panel"><h2>Calibration</h2><div class="kpis">{numbers_row}</div>{picture}'
        '<p class="note">Grey outlines: the LLM\'s answers; blue: after sigmoid(a · logit(p) + b), fitted on open people '
        "at a cutoff one period earlier.</p></section>"
    )


def page(d, n, methods):
    """The tab body. methods: predictor name -> its one-line idea (model/methods.json)."""
    steps = [people_step(n), persona_step(n, d["setup"])]
    if d["prompts"]:
        masks = hasattr(importlib.import_module(f"model.persona.{d['setup']['persona']}.persona"), "public")
        note = '<p class="note">Item titles are masked here: some example people bought health items.</p>' if masks else ""
        steps.append(f'<section class="panel"><h2>Prompt</h2><pre class="prompt">{escape(d["prompts"][0]["prompt"])}'
                     f"</pre>{note}</section>")
    steps += [model_step(d, n, methods), answers_step(n)]
    if n["calibration"]:
        steps.append(calibration_step(n))
    return f'<div class="steps">{"".join(steps)}</div>'
