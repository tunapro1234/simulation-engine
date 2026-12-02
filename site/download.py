"""Download button (Tuna, 2 Dec): everything about one experiment as files other people can analyse.
download/<name>.json: plan, result, abstract, commit, the code files it used (path + text at its commit), every
prediction with the real outcome, the calibration numbers. download/<name>-calls.jsonl.gz (LLM runs over the API): one
line per API call with the people and repeats it answered and the cache record (full request and response for calls
made after 2 Dec 11:00; before that the record kept only the parsed answer and cost, and the request is rebuilt by
verification/backfill_calls.py and checked against the cache key). experiments.json lists all experiments with links.
A download whose inputs did not change is carried over from the live site, not written again (key in experiments.json)."""
import gzip
import hashlib
import importlib
import json

import pandas as pd

from browser import carry, git, used_files

VERSION = "2"  # change when the download's shape changes: every download is then written again
SITE = "https://talp.tunapro.xyz/"
INPUTS = ["plan.json", "result.json", "ABSTRACT.md", "error.txt", "calls.json.gz", "fit_calls.json.gz", "requests.json.gz",
          "calibration.json"]
datasets = {}  # (data, cutoff) -> the loaded data (people, history, categories, target...), once per build


def key(folder):
    """Changes whenever anything the download is made from changes."""
    digest = hashlib.sha256(VERSION.encode())
    for name in INPUTS:
        if (folder / name).exists():
            digest.update(name.encode() + (folder / name).read_bytes())
    predictions = folder / "predictions.parquet"
    if predictions.exists():
        digest.update(f"{predictions.stat().st_size} {predictions.stat().st_mtime_ns}".encode())
    return digest.hexdigest()[:16]


def dataset(setup):
    """The experiment's data as its loader gives it (target included), loaded once per data and cutoff."""
    data_key = (setup["data"], setup.get("cutoff"))
    if data_key not in datasets:
        load = importlib.import_module(f"data.{setup['data']}.load").load
        datasets[data_key] = load(setup.get("cutoff"))
    return datasets[data_key]


def outcomes(setup):
    """The real outcome per person and category (the data's target)."""
    return dataset(setup)["target"]


def predictions(folder, setup):
    """Every scored prediction with what really happened, as columns and rows."""
    table = pd.read_parquet(folder / "predictions.parquet")
    table = table.merge(outcomes(setup), on=["person", "category"], how="left")
    rows = []
    for x in table.itertuples():
        bought = None if pd.isna(x.bought) else int(x.bought)
        rows.append([str(x.person), x.category, round(float(x.probability), 6), bought])
    return {"columns": ["person", "category", "probability", "bought"], "rows": rows}


def call_entries(calls):
    """One repeat's attrs["calls"] as (person, file, step) rows. Two shapes: a list of {person, file, step} (step
    'predict' or 'calibration fit'; runs from 2 Dec 11:20), or a person -> file dict (earlier runs and the backfill)."""
    if isinstance(calls, dict):
        return [(person, file, "predict") for person, file in calls.items()]
    return [(c["person"], c["file"], c["step"]) for c in calls or []]


def calls_file(root, folder, target):
    """Writes the API calls as gzipped JSON lines, one per cache file; returns the number of calls, or 0."""
    index = folder / "calls.json.gz"
    if not index.exists():
        return 0
    rebuilt = {}
    if (folder / "requests.json.gz").exists():
        rebuilt = json.loads(gzip.decompress((folder / "requests.json.gz").read_bytes()))
    users = {}  # cache file -> the (repeat, person, step) it answered
    for name, step_name in [("calls.json.gz", "predict"), ("fit_calls.json.gz", "calibration fit")]:
        if not (folder / name).exists():
            continue
        for repeat, calls in enumerate(json.loads(gzip.decompress((folder / name).read_bytes()))):
            for person, file, step in call_entries(calls):
                step = step_name if isinstance(calls, dict) else step
                users.setdefault(file, []).append({"repeat": repeat, "person": person, "step": step})
    with gzip.open(target, "wt") as out:
        for file, used_for in users.items():
            record = json.loads((root / file).read_text())
            if "tries" not in record:
                record["request_rebuilt"] = rebuilt.get(file)
                record["note"] = ("made before 2 Dec 11:00: the raw response was not kept, only the parsed answer and "
                                  "its cost; the request is rebuilt (its prompt matches the cache key)")
            out.write(json.dumps({"file": file, "answered": used_for, **record}) + "\n")
    return len(users)


def experiment(root, d, path):
    """The download's main JSON."""
    folder = root / "experiments" / d["name"]
    result = d["result"]
    commit = (result or {}).get("commit")
    code = []
    if commit:
        for file in used_files(root, commit, d["setup"]):
            code.append({"path": file, "text": git(root, "show", f"{commit}:{file}").decode("utf-8", "replace")})
    calibration = None  # {"per_repeat": [{a, b, n_fit, fake_cutoff}, ...]}, for predictors with a calibration step
    if (result or {}).get("calibration"):
        calibration = {"per_repeat": result["calibration"]}
    elif (folder / "calibration.json").exists():  # rebuilt for runs before 2 Dec 11:00 (verification/backfill_calls.py)
        calibration = json.loads((folder / "calibration.json").read_text())
    content = {
        "name": d["name"],
        "page": f"{SITE}{d['name']}.html",
        "commit": commit,
        "plan": d["plan"],
        "result": result,
        "abstract": d["abstract"],
        "error": d["error"] or None,
        "calibration": calibration,
        "code": code,
        "predictions": predictions(folder, d["setup"]) if result else None,
    }
    path.write_text(json.dumps(content, ensure_ascii=False))


def build(root, out, live, experiments):
    """Writes (or carries over) every download and experiments.json; sets d["download"] for the page header."""
    (out / "download").mkdir()
    old = {}
    if (live / "experiments.json").exists():
        old = {x["name"]: x for x in json.loads((live / "experiments.json").read_text())}
    listing = []
    for d in experiments:
        folder = root / "experiments" / d["name"]
        main, calls = f"download/{d['name']}.json", f"download/{d['name']}-calls.jsonl.gz"
        entry = {"name": d["name"], "key": key(folder), "page": f"{SITE}{d['name']}.html",
                 "verdict": d["verdict"], "parent": d["plan"]["parent"], "download": SITE + main, "calls": None}
        previous = old.get(d["name"], {})
        if previous.get("key") == entry["key"] and carry(live / main, out / main):
            if previous.get("calls"):
                carry(live / calls, out / calls)
                entry["calls"] = SITE + calls
        else:
            experiment(root, d, out / main)
            if calls_file(root, folder, out / calls):
                entry["calls"] = SITE + calls
        d["download"] = {"json": main, "calls": calls if entry["calls"] else None}
        listing.append(entry)
    (out / "experiments.json").write_text(json.dumps(listing, indent=1))
