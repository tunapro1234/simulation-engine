"""Download button (Tuna, 2 Dec): everything about one experiment as files other people can analyse.
The files live on the HDD next to the experiment's other bulky files, DETAILS/<name>/ (run.py); nginx serves that
folder as /download/ (alias set by server-main, 2 Dec), so the URL is download/<name>/<file> and a publish never copies them.
<name>.json: plan, result, abstract, commit, the code files it used (path + text at its commit), every
prediction with the real outcome, the calibration numbers. <name>-calls.jsonl.gz (LLM runs over the API): one
line per API call with the people and repeats it answered and the cache record (full request and response for calls
made after 2 Dec 11:00; before that the record kept only the parsed answer and cost, and the request is rebuilt by
verification/backfill_calls.py and checked against the cache key). experiments.json lists all experiments with links.
A download is written once and again only when its inputs change (download-key.txt beside it)."""
import gzip
import hashlib
import importlib
import json
import shutil

import pandas as pd

from browser import carry, git, used_files
from run import DETAILS, detail

VERSION = "3"  # change when the download's shape changes: every download is then written again
SITE = "https://talp.tunapro.xyz/"
INPUTS = ["plan.json", "result.json", "ABSTRACT.md", "error.txt", "calibration.json"]  # in git
DETAIL_INPUTS = ["calls.json.gz", "fit_calls.json.gz", "requests.json.gz"]  # on the HDD (run.detail)
# True: nginx serves DETAILS as /download/. False (a fallback): the files are copied into the build (hard links to
# the live site's copies when unchanged).
SERVE_FROM_HDD = True
datasets = {}  # (data, cutoff) -> the loaded data (people, history, categories, target...), once per build


def key(folder):
    """Changes whenever anything the download is made from changes. folder: the experiment's git folder."""
    digest = hashlib.sha256(VERSION.encode())
    paths = [folder / name for name in INPUTS] + [detail(folder.name, name) for name in DETAIL_INPUTS]
    for path in paths:
        if path.exists():
            digest.update(path.name.encode() + path.read_bytes())
    predictions = detail(folder.name, "predictions.parquet")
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


def predictions(name, setup):
    """Every scored prediction with what really happened, as columns and rows."""
    table = pd.read_parquet(detail(name, "predictions.parquet"))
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


def untitled(person):
    """The example person without item titles: the site shows none (omega-main, 2 Dec); old result.json keep them."""
    if not person or "last_purchases" not in person:  # none at all when the dataset's rows may not be republished
        return person
    return {**person, "last_purchases": [{k: v for k, v in p.items() if k != "title"} for p in person["last_purchases"]]}


def masked(x, public):
    """Every text inside a cache record through the persona's public() (history_titles masks item titles)."""
    if isinstance(x, str):
        return public(x)
    if isinstance(x, list):
        return [masked(v, public) for v in x]
    return {k: masked(v, public) for k, v in x.items()} if isinstance(x, dict) else x


def calls_file(root, name, target, setup):
    """Writes the API calls as gzipped JSON lines, one per cache file; returns the number of calls, or 0.
    If the persona module has public(text), every text goes through it, as in prompts.json (run.py prompts)."""
    public = getattr(importlib.import_module(f"model.persona.{setup['persona']}.persona"), "public", None)
    if not detail(name, "calls.json.gz").exists() or not dataset(setup).get("publish_rows", True):
        return 0  # no calls, or the prompts carry rows the licence does not let us republish (CONTRACT, rees46)
    rebuilt = {}
    if detail(name, "requests.json.gz").exists():
        rebuilt = json.loads(gzip.decompress(detail(name, "requests.json.gz").read_bytes()))
    users = {}  # cache file -> the (repeat, person, step) it answered
    for index, step_name in [("calls.json.gz", "predict"), ("fit_calls.json.gz", "calibration fit")]:
        if not detail(name, index).exists():
            continue
        for repeat, calls in enumerate(json.loads(gzip.decompress(detail(name, index).read_bytes()))):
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
            if public:
                record = masked(record, public)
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
        "result": result and {**result, "example_person": untitled(result.get("example_person"))},
        "abstract": d["abstract"],
        "error": d["error"] or None,
        "calibration": calibration,
        "code": code,
        "predictions": None,
    }
    if result and dataset(d["setup"]).get("publish_rows", True):  # rees46: per-user rows stay off the site (CONTRACT)
        content["predictions"] = predictions(d["name"], d["setup"])
    path.write_text(json.dumps(content, ensure_ascii=False))


def same(copy, original):
    """True if copy exists and is an unchanged copy of original (copy2 keeps the modification time)."""
    if not copy.exists():
        return False
    return copy.stat().st_size == original.stat().st_size and copy.stat().st_mtime_ns == original.stat().st_mtime_ns


def build(root, out, live, experiments):
    """Writes the downloads that are missing or out of date on the HDD, serves them (SERVE_FROM_HDD), writes
    experiments.json and sets d["download"] for the page header. A file is written under a temporary name and renamed,
    so the web server never serves half of one."""
    listing = []
    for d in experiments:
        name = d["name"]
        here, stamp = DETAILS / name, key(root / "experiments" / name)
        main, calls = here / f"{name}.json", here / f"{name}-calls.jsonl.gz"
        written = here / "download-key.txt"
        if not (written.exists() and written.read_text() == stamp and main.exists()):
            here.mkdir(parents=True, exist_ok=True)
            experiment(root, d, here / f"{name}.json.part")
            (here / f"{name}.json.part").rename(main)
            if calls_file(root, name, here / f"{name}-calls.part", d["setup"]):
                (here / f"{name}-calls.part").rename(calls)
            written.write_text(stamp)
        links = {"json": f"download/{name}/{main.name}", "calls": None}
        if calls.exists():
            links["calls"] = f"download/{name}/{calls.name}"
        if not SERVE_FROM_HDD:
            for path in [main, calls] if calls.exists() else [main]:
                served = f"download/{name}/{path.name}"
                if not (same(live / served, path) and carry(live / served, out / served)):
                    (out / served).parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(path, out / served)
        d["download"] = links
        listing.append({"name": name, "key": stamp, "page": f"{SITE}{name}.html", "verdict": d["verdict"],
                        "parent": d["plan"]["parent"], "download": SITE + links["json"],
                        "calls": SITE + links["calls"] if links["calls"] else None})
    (out / "experiments.json").write_text(json.dumps(listing, indent=1))
