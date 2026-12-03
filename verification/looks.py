"""LOOKS: how many scored runs have used each test set (dataset x cutoff), so a reader can discount the best of many looks.

A look = one experiment folder with a result.json whose setup.sample is a test sample (test-all, test-500, test-100: all draw
from the same fixed test people of that dataset). Search trials on open people (VALID) and gap.py comparisons of saved
predictions are not looks. A planned fresh test set (PLANNED) is listed with 0 looks until a run uses it.
Output: verification/LOOKS.json, also printed.
Usage: .venv/bin/python -m verification.looks
"""
import collections
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "verification" / "LOOKS.json"

# Fresh test sets planned before a plane's first paid run (CONTRACT, Planes): each has its own line from the start, 0 looks
# until a scored run uses it. People counts: md5 of the ID, byte 0 odd = test (as data/open-ecommerce/load.py).
PLANNED = {
    "open-ecommerce x 2022-09-23": "Sales, the next paid node: a later cutoff on the same hashed split; window 23 Sep - 16 Dec 2022 "
                                   "(Prime Early Access Sale, Black Friday); 2,725 fully observed people, 1,321 test",
    "kuairand-pure x 2022-05-01": "retention (and the sharing count): 8 days, 1-8 May 2022, scored = random exposures; fake cutoff 23 Apr; "
                                  "13,635 test people, 13,316 with random rows in the window (385,961 rows, 132 shares; 373,970 rows from 13,310 "
                                  "people have a length); loader 432df3c",
    "kuairec x 2020-08-22": "insight: 15 days, 22 Aug - 5 Sep 2020, scored = small-matrix views; fake cutoff 7 Aug; 712 test people "
                            "(211,750 rows); omega-data's proposal",
}


def looks(experiments=ROOT / "experiments"):
    sets = collections.defaultdict(lambda: {"looks": 0, "by_sample": collections.Counter(), "by_day": collections.Counter(),
                                            "with_llm": 0, "first": None, "last": None})
    for plan in sorted(experiments.glob("2*/plan.json")):
        folder = plan.parent
        setup = json.loads(plan.read_text())["setup"]
        if not (folder / "result.json").exists() or not str(setup.get("sample", "")).startswith("test"):
            continue
        s = sets[f'{setup["data"]} x {setup["cutoff"]}']
        s["looks"] += 1
        s["by_sample"][setup["sample"]] += 1
        s["by_day"][folder.name[:10]] += 1
        s["with_llm"] += bool(setup.get("model"))
        s["first"] = s["first"] or folder.name[:15]
        s["last"] = folder.name[:15]
    for name, note in PLANNED.items():
        sets[name]["planned"] = note
    return {k: {**v, "by_sample": dict(v["by_sample"]), "by_day": dict(v["by_day"])} for k, v in sorted(sets.items())}


if __name__ == "__main__":
    table = looks()
    OUT.write_text(json.dumps(table, indent=1) + "\n")
    for name, s in table.items():
        print(f'{name}: {s["looks"]} looks ({s["with_llm"]} with an LLM), {s["by_sample"]}, {s["first"]} .. {s["last"]}')
