"""Where does the LLM win or lose against LightGBM? (M1, omega-talp, 3 Dec.) gap.py on fixed subsets of test people and cells.
Diagnostic only: it picks nothing, it tells us where to aim. The subsets are built from data["people"], data["history"]
and data["categories"] only (everything before the cutoff); the target is never read here. Written and committed before
any subset result was looked at.

Definitions (counts in distinct order days, so several items on one day are one purchase):
- purchases of a person = distinct days with any purchase in the history (all categories, before the cutoff);
- the quartile cut points q25 and q75 of that count are taken on OPEN people only, then applied to everyone;
(a) short   = people with purchases <= q25 (bottom quartile);
(d) heavy   = people with purchases >= q75 (top quartile);
- purchases of a cell (person, asked category) = distinct days with a purchase in that category in the history;
(b) never   = cells with 0 such days;
(c) once    = cells with exactly 1 such day.
(a) and (d) keep all 20 categories of those people; (b) and (c) keep those cells of every person. AUC per category is taken
within the kept cells of each category (categories without both outcomes in the subset are skipped), and the top-10% cut
is the top tenth of the kept cells. Isotonic (CORP split) is refit on the kept cells, both sides alike.
Command line: .venv/bin/python -m verification.subsets experiments/<A> experiments/<B>   (prints one line per subset;
writes DETAILS/<A>/subsets-vs-<B's 4 digits>.json)"""
import importlib, json, pathlib, sys
import pandas as pd
from run import DETAILS, detail
from verification.gap import gap

NAMES = ["all", "(a) short history", "(b) cells never bought", "(c) cells bought once", "(d) heavy buyers"]


def subsets(people, history, categories):
    """{name: (only_people or None, cells table or None)} from history before the cutoff only."""
    days = history.groupby("person")["date"].nunique().reindex(people["person"], fill_value=0)
    open_days = days[people.set_index("person")["split"] == "open"]
    q25, q75 = open_days.quantile(0.25), open_days.quantile(0.75)
    grid = pd.MultiIndex.from_product([people["person"], categories], names=["person", "category"])
    cell_days = history[history["category"].isin(categories)].groupby(["person", "category"])["date"].nunique()
    cell_days = cell_days.reindex(grid, fill_value=0).rename("days").reset_index()
    cells = lambda keep: cell_days.assign(keep=keep)[["person", "category", "keep"]]
    return {"all": (None, None),
            "(a) short history": (set(days.index[days <= q25]), None),
            "(b) cells never bought": (None, cells(cell_days["days"] == 0)),
            "(c) cells bought once": (None, cells(cell_days["days"] == 1)),
            "(d) heavy buyers": (set(days.index[days >= q75]), None)}, {"q25": float(q25), "q75": float(q75)}


if __name__ == "__main__":
    folders = [pathlib.Path(f) for f in sys.argv[1:3]]
    setups = [json.loads((f / "plan.json").read_text())["setup"] for f in folders]
    assert all((s["data"], s.get("cutoff")) == (setups[0]["data"], setups[0].get("cutoff")) for s in setups), "different data or cutoff"
    data = importlib.import_module(f"data.{setups[0]['data']}.load").load(setups[0].get("cutoff"))
    target = data.pop("target")
    data.pop("target_orders", None)
    sets, cuts = subsets(data["people"], data["history"], data["categories"])
    a, b = (pd.read_parquet(detail(f.name, "predictions.parquet")) for f in folders)
    print(f"A = {folders[0].name}\nB = {folders[1].name}\ncut points on open people (order days): {cuts}")
    out = {"against": folders[1].name, "cuts": cuts}
    for name in NAMES:
        only, cells = sets[name]
        g = out[name] = gap(a, b, target, only, cells)
        s = lambda k: f'{g[k]["diff"]:+.4f} [{g[k]["low"]:+.4f}, {g[k]["high"]:+.4f}]'
        print(f'{name:24} {g["n_people"]:5} people {g["n_cells"]:6} cells  brier {g["brier"]["a"]:.4f} vs {g["brier"]["b"]:.4f}: '
              f'{s("brier")}  DSC {s("DSC (discrimination)")}  AUC per category {s("AUC mean per category")}', flush=True)
    path = DETAILS / folders[0].name / f"subsets-vs-{folders[1].name[11:15]}.json"
    path.write_text(json.dumps(out, indent=1))
    print("saved", path)
