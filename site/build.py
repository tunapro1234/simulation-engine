"""Site generator: writes the static pages of talp.tunapro.xyz from the experiment folders and the JSON lists in the
repo.
Input: experiments/*/plan.json (+ result.json, prompts.json, ABSTRACT.md, error.txt, calls.json.gz), model/methods.json,
data/datasets.json, model/world/graph.json.
Output: site/cikti/: index.html (home with the experiment tree), one page per experiment tab, methods, data, world,
search.json, experiments.json and download/ (site/download.py), code/ (site/browser.py).
The site is built in site/cikti-new and swapped in with one rename, so the web server never sees it half built;
files that did not change (code pieces, downloads) are hard links to the live site's copies, not written again.
Publish (as root): sh site/publish.sh
Build only: .venv/bin/python site/build.py   (previews: site/build.py <experiments folder> <output folder>)."""
import ctypes
import datetime
import fcntl
import json
import pathlib
import shutil
import sys

ROOT = pathlib.Path(__file__).parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "site")]
import browser
import download
import graphs
import listing
import pages
import pipeline
import search_page
from md import convert
from parts import LOCAL_GPU, badge, escape, experiment_list, kpi, shell, show, tabs
from run import DETAILS, changed

LEDGER = pathlib.Path("/mnt/depo1/omega/sim/api-cost.jsonl")  # every paid API call of omega, one JSON per line
MONTHLY_BUDGET = 500  # USD for omega's Anthropic API key (Tuna, 2 Dec)
LIVE = ROOT / "site" / "cikti"  # default: the web server root (fixed path)
if len(sys.argv) > 2:
    LIVE = pathlib.Path(sys.argv[2])
OUT = LIVE.with_name(LIVE.name + "-new")  # the build goes here first
PLAN = ROOT / "experiments" / "PLAN.md"  # the current plan (omega-talp), one page linked from Home when it exists
TREES = {  # CONTRACT, Trees: tree -> (its Home page, name, its question and how it is scored)
    "persona": ("index.html", "Persona injection", "How to put a person into a model. Scored per person on what they "
                "really bought (Brier, top-10%); LightGBM is the bar to beat."),
    "world": ("tree-world.html", "World model", "What happens around the people's decisions: budget, prices, stock, "
              "couriers, returns, events. Scored on totals the data really has: weekly orders, category shares, real "
              "price changes, events such as Prime Day."),
}


def read_json(path):
    """The parsed file, or None if it does not exist."""
    if not path.exists():
        return None
    return json.loads(path.read_text())


def read_text(path):
    """The file's text, or empty text if it does not exist."""
    if not path.exists():
        return ""
    return path.read_text()


def ask_box(name):
    """ask/box.html for one experiment page: the service answers from that experiment, its parent chain and the rules."""
    box = read_text(ROOT / "ask/box.html")
    return (box.replace('data-experiment=""', f'data-experiment="{escape(name)}"')
            .replace("<h2>Ask about the experiments</h2>", "<h2>Ask about this experiment</h2>")
            .replace("from this repo only (plans, results, code)",
                     "from this experiment only (plan, result, abstract, prompts, its parents, the rules)")
            .replace("How do we do X? Is this really better than LightGBM?",
                     "Why did it hold or fail? Is it better than LightGBM?"))


def load(folder):
    """Every folder with a plan.json, newest first.
    Changed variables and verdict come from result.json, or from the plans if not run."""
    experiments = []
    for plan_file in sorted(folder.glob("*/plan.json"), reverse=True):
        experiment_folder = plan_file.parent
        plan = read_json(plan_file)
        result = read_json(experiment_folder / "result.json")
        experiments.append({
            "name": experiment_folder.name,
            "plan": plan,
            "setup": plan["setup"],
            "result": result,
            "prompts": read_json(experiment_folder / "prompts.json"),
            "abstract": read_text(experiment_folder / "ABSTRACT.md"),
            "error": read_text(experiment_folder / "error.txt"),
            "verdict": (result or {}).get("verdict"),
            "gap": read_json(DETAILS / experiment_folder.name / "gap.json"),  # verification/gap.py --save
        })
    by_name = {d["name"]: d for d in experiments}
    for d in experiments:
        parent = by_name.get(d["plan"]["parent"])
        if d["result"]:
            d["changed"] = d["result"]["changed"]
        elif parent:
            d["changed"] = changed(d["setup"], parent["setup"])
        else:
            d["changed"] = {}
    return experiments, by_name


def main_number(d):
    """The short number in a tree box and on the home rows."""
    if not d["result"]:
        return "not run yet"
    metric = graphs.main_metric(d)
    name = {"brier": "Brier", "share_error": "share error", "weekly_error": "weekly error", "pd_mix_error": "Prime Day mix error"}[metric]
    return f'{name} {d["result"][metric]["value"]:.3f}'


def state(d):
    """root, the verdict, or 'not run'."""
    if not d["result"]:
        return "not run"
    if not d["plan"]["parent"]:
        return "root"
    return d["verdict"]


def api_this_month():
    """(USD, calls) on omega's API key this month, from the ledger (one JSON line per paid call; backfilled lines
    carry a calls count). result.json costs are not summed: they count cached answers again."""
    month = datetime.date.today().isoformat()[:7]
    spent, calls = 0.0, 0
    if LEDGER.exists():
        for line in LEDGER.read_text().splitlines():
            if line.strip():
                entry = json.loads(line)
                if str(entry.get("date", ""))[:7] == month:
                    spent += entry.get("usd") or 0
                    calls += entry.get("calls", 1)
    return spent, calls


def compute_strip(experiments):
    """Home: four numbers on money and compute. API from the ledger; AWS and local GPU from the experiments."""
    api_usd, api_calls = api_this_month()
    aws_usd, gpu_seconds = 0.0, 0.0
    for d in experiments:
        cost = (d["result"] or {}).get("cost", {})
        if cost.get("gpu") == LOCAL_GPU:
            gpu_seconds += cost.get("gpu_seconds", 0)
        elif cost.get("gpu"):
            aws_usd += cost.get("usd") or 0
    numbers = (
        kpi("API spend this month", f"{api_usd:.2f} USD", f"of {MONTHLY_BUDGET} USD budget")
        + kpi("API calls this month", f"{api_calls:,}", "paid calls, from the cost log")
        + kpi("Local GPU time", f"{gpu_seconds / 3600:.1f} h", "RTX 3060 on this server, 0 USD")
        + kpi("AWS spend", f"{aws_usd:.2f} USD", "GPU experiments on AWS")
    )
    return f'<section class="kpis">{numbers}</section>'


def legend(entries):
    """A row of coloured dots with words. entries: (css colour class, word)."""
    return "".join(f'<span><span class="dot {colour}"></span> {word}</span>' for colour, word in entries)


def latest_rows(experiments):
    """Home page: the six newest experiments, each with what it changed (or its question), number and badge."""
    rows = ""
    for d in experiments[:6]:
        change = ", ".join(f"{key}: {show(old)} → {show(new)}" for key, (old, new) in d["changed"].items())
        number = f'<span class="s">{main_number(d)}</span>' if d["result"] else ""  # not run: the badge says it (Tuna)
        rows += (
            f'<li class="b"><span class="t"><a href="{d["name"]}.html">{escape(d["name"][16:])}</a>'
            f'<small>{escape(change or d["plan"].get("question", ""))}</small></span>'
            f'{number}{badge(state(d))}</li>'
        )
    return rows


def tree_of(d, by_name):
    """The plan's "tree", else its parent's (CONTRACT, Trees); None for a root, which is in every tree."""
    if not d["plan"]["parent"]:
        return None
    while d:
        if d["plan"].get("tree"):
            return d["plan"]["tree"]
        d = by_name.get(d["plan"]["parent"])
    return "persona"  # every experiment before the rule (2 Dec)


def tree_members(experiments, tree):
    """The experiments of one tree, plus parents from another tree marked other_tree (drawn grey)."""
    by_name = {d["name"]: d for d in experiments}
    inside = [d for d in experiments if tree_of(d, by_name) in (tree, None)]
    names = {d["name"] for d in inside}
    others = {d["plan"]["parent"] for d in inside} - names - {None}
    return inside + [{**by_name[name], "other_tree": True} for name in sorted(others) if name in by_name]


def home(experiments, tree):
    """Home page of one tree: the tree switch and the tree, the latest experiments, cards to Methods, Data, World."""
    methods = json.loads((ROOT / "model/methods.json").read_text())
    datasets = json.loads((ROOT / "data/datasets.json").read_text())
    world_nodes = json.loads((ROOT / "model/world/graph.json").read_text())["nodes"]
    implemented = sum(x["status"] == "implemented" for x in world_nodes)
    personas = sum(x["kind"] == "persona" for x in methods)
    predictors = sum(x["kind"] == "predictor" for x in methods)
    on_disk = sum(x.get("on_disk") is True for x in datasets)
    members = tree_members(experiments, tree)
    entries = [("accent", "root"), ("good", "held"), ("bad", "failed"), ("warn", "inconclusive"), ("", "not run yet")]
    if any(d.get("other_tree") for d in members):
        entries.append(("", "from another tree (grey box)"))
    tree_legend = legend(entries)
    others = "".join(f'<a href="{page}">{name} →</a>' for key, (page, name, _) in TREES.items() if key != tree)
    switch = f"<h2>{TREES[tree][1]}</h2>{others}"  # this tree as the title, the other one small on the right (Tuna)
    if any(d["plan"]["parent"] for d in members):
        picture = (f'<div class="canvas">{graphs.tree(members, main_number)}</div>'  # tree.js: pan and zoom
                   f'<p class="note legend">{tree_legend}</p>'
                   '<p class="note swipe">Swipe the tree sideways to see all of it.</p>'
                   '<p class="note hint">Drag to move, wheel or pinch to zoom, fit to see it all.</p>'
                   '<script src="tree.js"></script>')
    else:
        picture = ('<p class="empty">No experiments in this tree yet. The parts of the world model are on the '
                   '<a href="world.html">World page</a>.</p>')
    head = (
        '<section class="head"><h1>Experiment tree</h1>'
        '<p class="sub">Each box is an experiment. The blue line above a box is what it changed against its parent; '
        "the colour is its verdict; the arrow is how Brier moved against the parent (red: worse, green: better)."
        "</p>"
        + ('<p class="note"><a href="plan.html">The plan: what we test next →</a></p>' if PLAN.exists() else "")
        + '<p class="note"><a href="search.html">The search: trials on open people →</a></p>'
        + "</section>"
    )
    hero = (
        f'<section class="panel hero"><nav class="trees">{switch}</nav><p class="note">{TREES[tree][2]}</p>'
        f"{picture}</section>"
        + read_text(ROOT / "ask/box.html")  # the ask box (ask/, omega-talp), pasted as it is
        + compute_strip(experiments)
    )
    latest = (
        '<section class="panel"><h2>Latest experiments</h2>'
        f'<ul class="rows">{latest_rows(experiments)}</ul></section>'
    )
    cards = (
        '<section class="cards">'
        f'<a href="methods.html"><b>{len(methods)} methods</b>'
        f'<small>{personas} persona, {predictors} predictor</small></a>'
        f'<a href="data.html"><b>{len(datasets)} datasets</b><small>{on_disk} on disk</small></a>'
        '<a href="world.html"><b>World model</b>'
        f'<small>{implemented} of {len(world_nodes)} parts implemented</small></a>'
        "</section>"
    )
    return head + hero + latest + cards


def used(experiments, keys):
    """For the Methods and Data lists: a function item -> links to the experiments whose setup uses that item."""
    def where_used(item):
        code_name = str(item.get("code") or item.get("folder") or item["name"]).split("/")[-1]
        links = []
        for d in experiments:
            if any(str(d["setup"].get(key)) == code_name for key in keys):
                links.append(f'<a href="{d["name"]}.html">{escape(d["name"][16:])}</a>')
        return ", ".join(links) or "no experiment yet"
    return where_used


def methods_page(experiments):
    methods = json.loads((ROOT / "model/methods.json").read_text())
    page = ('<section class="head"><h1>Methods</h1>'
            '<p class="sub">Ways to write a persona and ways to make the prediction.</p></section>')
    for kind in dict.fromkeys(x["kind"] for x in methods):  # kinds in file order
        of_kind = [x for x in methods if x["kind"] == kind]
        listing = pages.flat_list(of_kind, used(experiments, [kind]))
        page += f'<section class="panel"><h2>{kind.title()}</h2>{listing}</section>'
    return page


def data_page(experiments):
    datasets = json.loads((ROOT / "data/datasets.json").read_text())
    listing = pages.flat_list(datasets, used(experiments, ["data"]))
    return (
        '<section class="head"><h1>Data</h1>'
        '<p class="sub">Datasets from the most cited human-simulation papers.</p></section>'
        f'<section class="panel">{listing}</section>'
    )


def plan_page():
    """PLAN.md as it is; its first '# ' line becomes the page title."""
    title, _, rest = read_text(PLAN).partition("\n")
    if not title.startswith("# "):
        title, rest = "# Plan", read_text(PLAN)
    return (f'<section class="head"><h1>{escape(title[2:])}</h1></section>'
            f'<section class="panel md plan">{convert(rest)}</section>')


def world_page():
    graph = json.loads((ROOT / "model/world/graph.json").read_text())
    about = graph.get("about", "").removeprefix("World model: ")  # the page title already says it
    about = about[:1].upper() + about[1:]
    source_legend = legend([("good", "from data"), ("warn", "assumption"), ("accent", "model")])
    boxes = ""
    for x in graph["nodes"]:
        boxes += (f'<li><span class="t"><b>{escape(x["label"])}</b>'
                  f'<small>{escape(x.get("note", ""))} · {x["status"]}, {x["source"]}</small></span></li>')
    return (
        f'<section class="head"><h1>World model</h1><p class="sub">{escape(about)}</p></section>'
        f'<section class="panel">{graphs.world(graph)}'
        f'<p class="note legend">{source_legend}<span><span class="dash"></span> planned</span></p>'
        '<p class="note swipe">Swipe the graph sideways to see all of it.</p>'
        '<details><summary>What each box means</summary>'
        f'<div class="body"><ul class="rows">{boxes}</ul></div></details>'
        "</section>"
    )


def words(d):
    """All the words of an experiment that the search box and the Experiments page filter look through."""
    return " ".join(str(w) for w in [d["name"], *d["setup"].values(), d["changed"], (d["plan"].get("hypothesis") or {}).get("text", ""),
                                     d["verdict"], d["plan"].get("question", ""), d["abstract"]] if w)


def search_index(experiments):
    """search.json: one entry per experiment with all its words in lower case (read by search.js)."""
    entries = []
    for d in experiments:
        entries.append({
            "href": f'{d["name"]}.html',
            "title": d["name"][16:],
            "sub": f'{d["name"][:10]} · {d["verdict"] or ("root" if not d["plan"]["parent"] else "not run")}',
            "text": words(d).lower(),
        })
    return json.dumps(entries)


def write(name, title, active, body, side=""):
    (OUT / name).write_text(shell(title, active, body, side))


def swap(new, live):
    """Puts the new build where the live site is in one step (Linux renameat2 with RENAME_EXCHANGE), then deletes the
    old site. The web server sees either the old or the new site, never a half-built or missing one."""
    if not live.exists():
        new.rename(live)
        return
    libc = ctypes.CDLL(None, use_errno=True)
    at_current_folder, exchange = -100, 2
    if libc.renameat2(at_current_folder, bytes(new), at_current_folder, bytes(live), exchange) != 0:
        raise OSError(ctypes.get_errno(), f"could not swap {new} and {live}")
    shutil.rmtree(new)  # now holds the old site


def main():
    folder = ROOT / "experiments"
    if len(sys.argv) > 1:
        folder = pathlib.Path(sys.argv[1])
    lock = open(__file__)  # one build at a time: two builds would share site/cikti-new (agents publish independently)
    fcntl.flock(lock, fcntl.LOCK_EX)
    experiments, by_name = load(folder)
    if OUT.exists():
        shutil.rmtree(OUT)  # left over from a build that failed
    OUT.mkdir()
    download.build(ROOT, OUT, LIVE, experiments)
    for f in ["style.css", "search.js", "code.js", "tree.js", "list.js"]:
        shutil.copy(ROOT / "site" / f, OUT)
    shutil.copytree(ROOT / "site/fonts", OUT / "fonts")
    (OUT / "code.css").write_text(browser.style())
    head = browser.git(ROOT, "rev-parse", "--short", "HEAD").decode().strip()  # not-run experiments: the newest code
    methods = json.loads((ROOT / "model/methods.json").read_text())
    ideas = {x["name"]: x["idea"] for x in methods if x["kind"] == "predictor"}

    for d in experiments:
        side = experiment_list(experiments, d)
        bodies = [("", pages.abstract(d))]
        if d["result"]:
            bodies.append(("-results", pages.results(d, by_name)))
            bodies.append(("-pipeline", pipeline.page(d, pipeline.cached(ROOT, OUT, LIVE, d), ideas)))
        commit = (d["result"] or {}).get("commit", head)
        bodies.append(("-code", browser.page(ROOT, OUT, LIVE, d, commit, head)))
        box = ask_box(d["name"])
        for suffix, body in bodies:
            page = pages.header(d) + tabs(d, suffix) + body + box
            write(f'{d["name"]}{suffix}.html', d["name"][16:], "experiments.html", page, side)

    for tree, (page, name, _) in TREES.items():
        write(page, f"Experiment tree: {name}", "index.html", home(experiments, tree))
    write("experiments.html", "Experiments", "experiments.html", listing.page(experiments, tree_of, words))  # the menu's list
    write("methods.html", "Methods", "methods.html", methods_page(experiments))
    write("data.html", "Data", "data.html", data_page(experiments))
    write("world.html", "World model", "world.html", world_page())
    if PLAN.exists():
        write("plan.html", "Plan", "index.html", plan_page())
    write("search.html", "Search", "index.html", search_page.body(search_page.read()))  # also refreshed alone on new trials
    (OUT / "search.json").write_text(search_index(experiments))
    pages_written = len(list(OUT.glob("*.html")))
    swap(OUT, LIVE)
    print(len(experiments), "experiments,", pages_written, "pages written:", LIVE)


if __name__ == "__main__":
    main()
