"""Site generator: writes the static pages of sim.tunapro.xyz from the experiment folders and the JSON lists in the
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
import planes
import planned
import progress
import research
import search_page
from parts import GUARDS, ID_DAYS, badge, change_line, dated_ids, escape, experiment_list, kpi, shell, sig3, tabs
from run import DETAILS, changed

LIVE = ROOT / "site" / "cikti"  # default: the web server root (fixed path)
if len(sys.argv) > 2:
    LIVE = pathlib.Path(sys.argv[2])
OUT = LIVE.with_name(LIVE.name + "-new")  # the build goes here first
PLAN = ROOT / "experiments" / "PLAN.md"  # the current plan (omega-talp), one page linked from Home when it exists
TREES_FILE = ROOT / "site" / "trees.json"  # the trees: name, status, goal, data, ground_truth, metric, bar, budget_share


def load_trees():
    """{key: tree} in file order, each with its Home page: the first tree is index.html, the others tree-<key>.html.
    A new tree needs only a new entry in trees.json (plans name it in their "tree" field). status: "active" (default)
    or "later" (greyed in the selector, no progress row). budget_share is private: never shown.
    Planes (CONTRACT, 3 Dec): "proposed" planes get a page like the others; "closed" ones get none (planes.html lists them)."""
    trees = json.loads(TREES_FILE.read_text())
    out, pages_made = {}, 0
    for t in trees:
        page = None
        if t.get("status") != "closed":
            page = "index.html" if pages_made == 0 else f"tree-{t['key']}.html"
            pages_made += 1
        out[t["key"]] = {**t, "page": page}
    return out


TREES = load_trees()
BAR_NAMES = {"lightgbm": "LightGBM", "constant": "the constant"}  # a bar's predictor as the progress row names it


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
            every = d["result"]["changed"]
        elif parent:
            every = changed(d["setup"], parent["setup"])
        else:
            every = {}
        d["changed"] = {k: v for k, v in every.items() if k not in GUARDS}  # money guards stay out of the open
        d["guard_only"] = bool(every) and not d["changed"]  # only a guard changed: no change label at all
    for d in experiments:
        ID_DAYS.setdefault(d["name"][11:15], set()).add(d["name"][:10])
    return experiments, by_name


def main_number(d):
    """The short number in a tree box and on the home rows."""
    if not d["result"]:
        return "not run yet"
    metric = graphs.main_metric(d)
    name = {"brier": "Brier", "share_error": "share error", "weekly_error": "weekly error", "pd_mix_error": "Prime Day mix error"}[metric]
    return f'{name} {sig3(d["result"][metric]["value"])}'


def state(d):
    """root, the verdict, or 'not run'."""
    if not d["result"]:
        return "not run"
    if not d["plan"]["parent"]:
        return "root"
    return d["verdict"]


def legend(entries):
    """A row of coloured dots with words. entries: (css colour class, word)."""
    return "".join(f'<span><span class="dot {colour}"></span> {word}</span>' for colour, word in entries)


def latest_rows(experiments):
    """Home page: the six newest experiments of the tree shown (its members, newest first), each with what it changed (or its question), number and badge."""
    rows = ""
    for d in experiments[:6]:
        change = change_line(d["changed"])
        number = f'<span class="s">{main_number(d)}</span>' if d["result"] else ""  # not run: the badge says it (Tuna)
        rows += (
            f'<li class="b"><span class="t"><a href="{d["name"]}.html">{escape(d["name"][16:])}</a>'
            f'<small>{escape(change or dated_ids(d["plan"].get("question", ""), d["name"]))}</small></span>'
            f'{number}{badge(state(d))}</li>'
        )
    return rows


def own_latest(members):
    """The tree's own experiments for its Latest list: no parent from another tree, and no root without a child in this
    tree (roots stay drawn on the canvas, CONTRACT; omega-talp 3 Dec)."""
    own = [d for d in members if not d.get("other_tree")]
    parents = {d["plan"]["parent"] for d in own}
    return [d for d in own if d["plan"]["parent"] or d["name"] in parents or d["plan"].get("tree")]  # a plane's own root stays


def tree_of(d, by_name):
    """The plan's "tree", else its parent's (CONTRACT, Trees). A root: its own "tree" if it names one (a plane's own
    root), else None: in every tree whose data it fits (fits())."""
    if not d["plan"]["parent"]:
        return d["plan"].get("tree")
    while d:
        if d["plan"].get("tree"):
            return d["plan"]["tree"]
        d = by_name.get(d["plan"]["parent"])
    return "persona"  # every experiment before the rule (2 Dec)


def fits(root, tree):
    """A root without a tree is in every tree on Open E-Commerce (as before planes) and in a plane on its own data."""
    data = TREES[tree].get("data") or "open-ecommerce"
    data = data if isinstance(data, list) else [data]
    return "open-ecommerce" in data or root["setup"].get("data", "open-ecommerce") in data


def plane_name(d, by_name):
    """The plane's shown name (Sales, Retention, ...) for the Experiments filter; None for a root in every tree."""
    key = tree_of(d, by_name)
    return TREES[key]["name"] if key in TREES else key


def tree_members(experiments, tree):
    """The experiments of one tree, plus parents from another tree marked other_tree (drawn grey)."""
    by_name = {d["name"]: d for d in experiments}
    inside = [d for d in experiments if tree_of(d, by_name) == tree or (tree_of(d, by_name) is None and fits(d, tree))]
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
    plane_methods = sum(x["kind"] == "method" for x in methods)
    guards = sum(x["kind"] == "guard" for x in methods)
    on_disk = sum(x.get("on_disk") is True for x in datasets)
    members = tree_members(experiments, tree)
    entries = [("accent", "root"), ("good", "held"), ("bad", "failed"), ("warn", "inconclusive"), ("", "not run yet")]
    if any(d.get("other_tree") for d in members):
        entries.append(("", "from another tree (grey box)"))
    tree_legend = legend(entries)
    this = TREES[tree]
    quiet = {"later", "proposed"}
    switch = "".join(f'<a href="{t["page"]}" class="{"on" if key == tree else ""} {t.get("status", "active")}"'
                     f'{" aria-current=page" if key == tree else ""}>{escape(t["name"])}'
                     f'{" <small>" + t["status"] + "</small>" if t.get("status") in quiet else ""}</a>'
                     for key, t in TREES.items() if t["page"])  # the plane selector: plain links, this one marked
    switch = f'<nav class="trees" aria-label="Planes">{switch}<a href="planes.html" class="all">All planes</a></nav>'
    bar = next((d for d in experiments if d["name"] == this.get("bar")), None)
    bar_label = BAR_NAMES.get(bar["setup"]["predictor"], bar["setup"]["predictor"]) if bar else "the bar"
    if any(d["plan"]["parent"] or d["plan"].get("tree") == tree for d in members):
        picture = (f'<div class="canvas">{graphs.tree(members, main_number)}</div>'  # tree.js: pan and zoom
                   f'<p class="note legend">{tree_legend}</p>'
                   '<p class="note swipe">Swipe the tree sideways to see all of it.</p>'
                   '<p class="note hint">Drag to move, wheel or pinch to zoom, fit to see it all. A stacked box is a sweep: click it for the list.</p>'
                   '<script src="tree.js"></script>')
    else:
        picture = ('<p class="empty">No plans in this plane yet.</p>' if tree != "world" else
                   '<p class="empty">No experiments in this tree yet. The parts of the world model are on the '
                   '<a href="world.html">World page</a>.</p>')
    head = (
        '<section class="head"><h1>Experiment tree</h1>'
        '<p class="sub">Each box is an experiment. The blue line above a box is what it changed against its parent; '
        "the colour is its verdict; the arrow is how the plane's metric moved against the parent (red: worse, green: better). "
        "A dashed box is planned, not run yet."
        "</p></section>"
    )
    about = planes.strip(this) or f'<p class="note goal">{escape(this["goal"])}</p>'
    hero = (
        f'<section class="panel hero">{switch}<h2 class="tree-title">{escape(this["name"])}</h2>'
        f'{about}'
        f"{picture}</section>"
        + read_text(ROOT / "ask/box.html").replace('placeholder="Is it better than LightGBM?"',  # the ask box (ask/)
                                                   f'placeholder="{escape(this.get("ask_hint") or "Is it better than LightGBM?")}"')
        + (progress.row(members, this.get("bar"), bar_label) if this.get("status", "active") == "active" else "")
    )
    rows = latest_rows(own_latest(members))
    latest = f'<section class="panel"><h2>Latest experiments</h2><ul class="rows">{rows}</ul></section>' if rows else ""
    cards = (
        '<section class="cards">'
        f'<a href="methods.html"><b>{len(methods)} methods</b>'
        f'<small>{personas} persona, {predictors} predictor{f", {plane_methods} across planes" if plane_methods else ""}{f", {guards} guards" if guards else ""}</small></a>'
        f'<a href="data.html"><b>{len(datasets)} datasets</b><small>{on_disk} on disk</small></a>'
        '<a href="world.html"><b>World model</b>'
        f'<small>{implemented} of {len(world_nodes)} parts implemented</small></a>'
        "</section>"
    )
    return head + hero + latest + cards


USED_SHOWN = 8  # "Used in" links per method or dataset


def used_on_planes(experiments):
    """For plane methods and guards (no setup key names them): the runs in "tried" plus the plans whose "method" names them."""
    names = {d["name"] for d in experiments}

    def where_used(item):
        tried = []
        for value in (item.get("tried") or {}).values() if isinstance(item.get("tried"), dict) else []:
            for x in value if isinstance(value, list) else [value]:
                tried.append(x.get("experiment") if isinstance(x, dict) else x)
        named = [d["name"] for d in experiments if d["plan"].get("method") == item["name"]]
        found = sorted({x for x in tried + named if x in names}, reverse=True)  # newest first, as used()
        links = [f'<a href="{x}.html">{escape(x[16:])}</a>' for x in found]
        if len(links) > USED_SHOWN:
            return ", ".join(links[:USED_SHOWN]) + f', <a href="planes.html">and {len(links) - USED_SHOWN} more</a>'
        return ", ".join(links) or "no experiment yet"
    return where_used


def used(experiments, keys):
    """For the Methods and Data lists: a function item -> links to the experiments whose setup uses that item."""
    def where_used(item):
        code_name = str(item.get("code") or item.get("folder") or item["name"]).split("/")[-1]
        links = []
        for d in experiments:
            if any(str(d["setup"].get(key)) == code_name for key in keys):
                links.append(f'<a href="{d["name"]}.html">{escape(d["name"][16:])}</a>')
        if len(links) > USED_SHOWN:  # the newest few; the rest on the Experiments page (a wall of links on a phone)
            return ", ".join(links[:USED_SHOWN]) + f', <a href="experiments.html">and {len(links) - USED_SHOWN} more</a>'
        return ", ".join(links) or "no experiment yet"
    return where_used


def methods_page(experiments):
    methods = json.loads((ROOT / "model/methods.json").read_text())
    page = ('<section class="head"><h1>Methods</h1>'
            '<p class="sub">Ways to write a persona and ways to make the prediction.</p></section>')
    for kind in dict.fromkeys(x["kind"] for x in methods if x["kind"] != "reasons"):  # kinds in file order; the
        # "reasons" entry is the not-possible reason texts for planes.html, not a method
        of_kind = [x for x in methods if x["kind"] == kind]
        listing = pages.flat_list(of_kind, used_on_planes(experiments) if kind in ("method", "guard")
                                  else used(experiments, [kind]))
        title = {"method": 'Across planes <a class="note" href="planes.html">methods x planes</a>',
                 "guard": "Guards before a plane's first paid run"}.get(kind, kind.title())
        page += f'<section class="panel"><h2>{title}</h2>{listing}</section>'
    return page


def data_page(experiments):
    datasets = json.loads((ROOT / "data/datasets.json").read_text())
    listing = pages.flat_list(datasets, used(experiments, ["data"]))
    return (
        '<section class="head"><h1>Data</h1>'
        '<p class="sub">Datasets from the most cited human-simulation papers.</p></section>'
        f'<section class="panel">{listing}</section>'
        + research.candidates()  # site/candidates.json: not on disk yet
    )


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
    for f in ["style.css", "search.js", "code.js", "tree.js", "list.js", "research.js"]:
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
        hint = (TREES.get(tree_of(d, by_name) or "persona") or {}).get("ask_hint")
        if hint:  # a plane without LightGBM: its own example question
            box = box.replace('placeholder="Is it better than LightGBM?"', f'placeholder="{escape(hint)}"')
        for suffix, body in bodies:
            page = pages.header(d) + tabs(d, suffix) + body + box
            write(f'{d["name"]}{suffix}.html', d["name"][16:], "experiments.html", page, side)

    for tree, this in TREES.items():
        if not this["page"]:  # a closed plane: one line on planes.html, no tree
            continue
        write(this["page"], f"Experiment tree: {this['name']}", "index.html", home(experiments, tree))
    write("experiments.html", "Experiments", "experiments.html", listing.page(experiments, plane_name, words))  # the menu's list
    write("methods.html", "Methods", "methods.html", methods_page(experiments))
    write("planes.html", "Planes", "index.html", planes.page(TREES, lambda key: tree_members(experiments, key), methods,
                                                              experiments, by_name, tree_of))
    write("data.html", "Data", "data.html", data_page(experiments))
    write("research.html", "Research", "research.html", research.page())
    write("world.html", "World model", "world.html", world_page())
    planned_rows = planned.entries(experiments, by_name, lambda d: tree_of(d, by_name))  # plan.json without result.json (site/planned.py)
    write("plan.html", "Planned", "experiments.html", planned.page(planned_rows, read_text(PLAN) if PLAN.exists() else "",
                                                             {k: t["name"] for k, t in TREES.items() if t["page"]}))
    (OUT / "planned.json").write_text(planned.json_text(planned_rows))
    write("search.html", "Search", "experiments.html", search_page.body(search_page.read()))  # also refreshed alone on new trials
    (OUT / "search.json").write_text(search_index(experiments))
    pages_written = len(list(OUT.glob("*.html")))
    swap(OUT, LIVE)
    print(len(experiments), "experiments,", pages_written, "pages written:", LIVE)


if __name__ == "__main__":
    main()
