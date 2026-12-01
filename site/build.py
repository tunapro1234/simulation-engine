"""Site generator: writes the static pages of talp.tunapro.xyz from the experiment folders and the JSON lists in the repo.
Input: experiments/*/plan.json (+ result.json, prompts.json, ABSTRACT.md, error.txt), model/methods.json, data/datasets.json,
model/world/graph.json. Output: site/cikti/: index.html (home with the experiment tree), one page per experiment tab, methods, data,
world, search.json. Run: .venv/bin/python site/build.py   (previews: site/build.py <experiments folder> <output folder>)."""
import json, pathlib, shutil, sys

ROOT = pathlib.Path(__file__).parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "site")]
import graphs, pages
from parts import badge, e, show, experiment_list, shell, tabs
from run import changed

OUT = pathlib.Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "site" / "cikti"  # default: the web server root (fixed path)


def load(folder):
    """Every folder with a plan.json, newest first. Changed variables and verdict come from result.json, or from the plans if not run."""
    experiments, read = [], lambda f: json.loads(f.read_text()) if f.exists() else None
    for f in sorted(folder.glob("*/plan.json"), reverse=True):
        plan, result = read(f), read(f.parent / "result.json")
        text = lambda name: (f.parent / name).read_text() if (f.parent / name).exists() else ""
        experiments.append({"name": f.parent.name, "plan": plan, "setup": plan["setup"], "result": result, "prompts": read(f.parent / "prompts.json"),
                            "abstract": text("ABSTRACT.md"), "error": text("error.txt"), "verdict": (result or {}).get("verdict")})
    by_name = {d["name"]: d for d in experiments}
    for d in experiments:
        parent = by_name.get(d["plan"]["parent"])
        d["changed"] = d["result"]["changed"] if d["result"] else changed(d["setup"], parent["setup"]) if parent else {}
    return experiments, by_name


def main_number(d):
    return f'Brier {d["result"]["brier"]["value"]:.3f}' if d["result"] else "not run yet"


def home(experiments):
    rows = "".join(f'<li><span class="t"><a href="{d["name"]}.html">{e(d["name"][16:])}</a>'
                   f'<small>{e(", ".join(f"{k}: {show(a)} → {show(b)}" for k, (a, b) in d["changed"].items()) or d["plan"].get("question", ""))}</small></span>'
                   f'<span class="s">{main_number(d)}</span>{badge(("root" if not d["plan"]["parent"] else d["verdict"]) if d["result"] else "not run")}</li>' for d in experiments[:6])
    methods, datasets = (json.loads((ROOT / p).read_text()) for p in ["model/methods.json", "data/datasets.json"])
    world = json.loads((ROOT / "model/world/graph.json").read_text())["nodes"]
    done = sum(x["status"] == "implemented" for x in world)
    legend = "".join(f'<span><span class="dot {c}"></span> {w}</span>' for c, w in
                     [("accent", "root"), ("good", "held"), ("bad", "failed"), ("warn", "inconclusive"), ("", "not run yet")])
    return (f'<section class="head"><h1>Experiment tree</h1><p class="sub">Each box is an experiment. The blue line above a box is what it changed against its parent; the colour is its verdict.</p></section>'
            f'<section class="panel hero">{graphs.tree(experiments, main_number)}<p class="note legend">{legend}</p><p class="note swipe">Swipe the tree sideways to see all of it.</p></section>'
            f'<section class="panel"><h2>Latest experiments</h2><ul class="rows">{rows}</ul></section>'
            f'<section class="cards"><a href="methods.html"><b>{len(methods)} methods</b><small>{sum(x["kind"] == "persona" for x in methods)} persona, '
            f'{sum(x["kind"] == "predictor" for x in methods)} predictor</small></a><a href="data.html"><b>{len(datasets)} datasets</b>'
            f'<small>{sum(x.get("on_disk") is True for x in datasets)} on disk</small></a><a href="world.html"><b>World model</b>'
            f'<small>{done} of {len(world)} parts implemented</small></a></section>')


def used(experiments, key):
    def f(x):
        names = [d for d in experiments if any(str(d["setup"].get(k)) == str(x.get("code") or x.get("folder") or x["name"]).split("/")[-1] for k in key)]
        return ", ".join(f'<a href="{d["name"]}.html">{e(d["name"][16:])}</a>' for d in names) or "no experiment yet"
    return f


if __name__ == "__main__":
    experiments, by_name = load(pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "experiments")
    if OUT.exists():
        shutil.rmtree(OUT)  # no stale pages
    OUT.mkdir()
    for f in ["style.css", "search.js", "vim.js"]:
        shutil.copy(ROOT / "site" / f, OUT)
    shutil.copytree(ROOT / "site/fonts", OUT / "fonts")
    write = lambda name, title, active, body, side="": (OUT / name).write_text(shell(title, active, body, side))
    for d in experiments:
        side = experiment_list(experiments, d)
        bodies = [("", pages.abstract(d))] + ([("-results", pages.results(d, by_name))] if d["result"] else []) \
            + [("-code", pages.code(d))] + ([("-prompts", pages.prompts(d))] if d["prompts"] else [])
        for suffix, body in bodies:
            write(f'{d["name"]}{suffix}.html', d["name"][16:], "experiments.html", pages.header(d) + tabs(d, suffix) + body, side)
    write("index.html", "Experiment tree", "index.html", home(experiments))
    if experiments:
        shutil.copy(OUT / f'{experiments[0]["name"]}.html', OUT / "experiments.html")
    methods, datasets = (json.loads((ROOT / p).read_text()) for p in ["model/methods.json", "data/datasets.json"])
    write("methods.html", "Methods", "methods.html", '<section class="head"><h1>Methods</h1><p class="sub">Ways to write a persona and ways to make the prediction.</p></section>'
          + "".join(f'<section class="panel"><h2>{k.title()}</h2>{pages.flat_list([x for x in methods if x["kind"] == k], used(experiments, [k]))}</section>'
                    for k in dict.fromkeys(x["kind"] for x in methods)))
    write("data.html", "Data", "data.html", '<section class="head"><h1>Data</h1><p class="sub">Datasets from the most cited human-simulation papers.</p></section>'
          + f'<section class="panel">{pages.flat_list(datasets, used(experiments, ["data"]))}</section>')
    graph = json.loads((ROOT / "model/world/graph.json").read_text())
    about = graph.get("about", "").removeprefix("World model: ")  # the page title already says it
    legend = "".join(f'<span><span class="dot {c}"></span> {w}</span>' for c, w in [("good", "from data"), ("warn", "assumption"), ("accent", "model")])
    write("world.html", "World model", "world.html", f'<section class="head"><h1>World model</h1><p class="sub">{e(about[:1].upper() + about[1:])}</p></section>'
          f'<section class="panel">{graphs.world(graph)}<p class="note legend">{legend}<span><span class="dash"></span> planned</span></p><p class="note swipe">Swipe the graph sideways to see all of it.</p>'
          f'<details><summary>What each box means</summary><div class="body"><ul class="rows">'
          + "".join(f'<li><span class="t"><b>{e(x["label"])}</b><small>{e(x.get("note", ""))} · {x["status"]}, {x["source"]}</small></span></li>' for x in graph["nodes"])
          + "</ul></div></details></section>")
    (OUT / "search.json").write_text(json.dumps([{
        "href": f'{d["name"]}.html', "title": d["name"][16:], "sub": f'{d["name"][:10]} · {d["verdict"] or ("root" if not d["plan"]["parent"] else "not run")}',
        "text": " ".join(map(str, [d["name"], *d["setup"].values(), d["changed"], (d["plan"].get("hypothesis") or {}).get("text", ""),
                                   d["verdict"], d["plan"].get("question", ""), d["abstract"]])).lower()} for d in experiments]))
    print(len(experiments), "experiments,", len(list(OUT.glob("*.html"))), "pages written:", OUT)
