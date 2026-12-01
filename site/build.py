"""Site generator: writes the static pages of talp.tunapro.xyz from the experiments/ folders and the docs in the repo.
Input: experiments/*/experiment.json, result.json, prompts.json (if any) and ABSTRACT.md; code and .md files under model/ and data/.
Output: site/cikti/: per experiment <name>.html (Summary), -results, -code, -prompt (LLM only); methods, data, world,
notes; index.html = summary of the newest experiment. Run: .venv/bin/python site/build.py"""
import importlib, json, pathlib, shutil, subprocess, sys

ROOT = pathlib.Path(__file__).parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "site")]
from md import convert
from parts import bars, calibration, chart, code_block, e, experiment_list, kpi, n, shell, tabs

OUT = ROOT / "site" / "cikti"  # fixed path: the web server root
SURVEY_PERSONAS = {"demographic", "argyle", "anthology", "homo_silicus"}  # persona methods that use the survey answers
PARTS = [("data", "Data"), ("persona", "Persona"), ("predictor", "Predictor"), ("constraints", "World"), ("score", "Score")]


def git_show(commit, path):
    r = subprocess.run(["git", "show", f"{commit}:{path}"], cwd=ROOT, capture_output=True, text=True)
    return r.stdout if r.returncode == 0 else ""


def docstring(text):
    return " ".join(text.split('"""')[1].split()) if text.count('"""') >= 2 else ""


def summary(d, prev):
    s, changed = d["result"], {p for p, _ in PARTS[:4] if prev and d[p] != prev[p]}
    scored = lambda x: (x["result"] or {}).get("scored_people")
    changed |= {"score"} if prev and scored(d) != scored(prev) else set()
    notes = ([f"This experiment uses survey answers. The survey was filled in late 2022, after the cutoff (1 Jul 2022); answers such as income, household size and order frequency also cover the predicted period."]
             if d["persona"] in SURVEY_PERSONAS else []) + (["Scored on all people (experiment from before the open/test split)."]
                                                            if s and not str(s.get("scored_people")).startswith("test") else [])
    flow = "".join(f'<li class="{"on" if p in changed else ""}"><b>{label}</b><small>{e(str(len(d[p])) + " constraints" if p == "constraints" else d.get(p) or ({"test": "test people", "all": "all people"}.get((s or {}).get("scored_people"), f'{d.get("n_test")} test people')))}</small></li>'
                   for p, label in PARTS)
    g = f'<section class="panel md">{convert(d["abstract"])}</section>' if d["abstract"] else '<p class="note"><span class="dot warn"></span> Summary pending.</p>'
    g += "".join(f'<p class="note"><span class="dot warn"></span> {x}</p>' for x in notes) + f'<section class="panel"><ol class="flow">{flow}</ol><p class="note">Blue = the part that changed in this experiment (compared with the previous one; none in the first).</p></section>'
    if not s:
        return g + f'<section class="panel"><h2>The run failed</h2><pre>{e(d.get("error", "no result.json"))}</pre></section>'
    f = s["diff_vs_constant"]["brier"]
    top = s["charts"].get("top_tenth")
    return g + '<section class="kpis">' + kpi("Brier (lower is better)", n(s["brier"]["value"]), "this is the constant" if d["predictor"] == "constant" else f'constant {n(s["constant"]["brier"]["value"])} · difference 95% {n(f["low"])} to {n(f["high"])}',
                                              "up" if f["high"] < 0 else "down" if f["low"] > 0 else "") \
        + kpi("Accuracy", n(s["accuracy"]["value"]), f'95%: {n(s["accuracy"]["low"])} to {n(s["accuracy"]["high"])}') \
        + kpi("Category share error", n(s["share_error"]["value"]), f'constant {n(s["constant"]["share_error"]["value"])}') \
        + (kpi("Bought in top 10%", f'{100 * top["model"]:.0f}%', f'everyone {100 * top["base"]:.0f}%') if top else
           kpi("People × categories", f'{s["n_people"]} × {s["n_categories"]}')) + "</section>"


def results(d, experiments):
    s, g, parts = d["result"], d["result"]["charts"], []
    if o := s.get("example_person"):
        purchases = "".join(f'<li><span class="t">{e(a["category"])}<small>{e(a["title"])}</small></span><span class="s">{a["date"]} · ${a["price"]:.2f}</span></li>' for a in o["last_purchases"])
        bar = bars([(c["category"], c["probability"], None, n(c["probability"], 2) + (' <span class="up">bought</span>' if c["bought"] else " did not")) for c in o["categories"]], scale=1)
        parts.append(chart("One person as an example", f'<h3>Their last purchases</h3><ul class="rows">{purchases}</ul><h3>Question: {e(o["question"])}</h3>{bar}',
                           "The bar is the probability the model gave this test person; on the right, what really happened. A good model puts the 'bought' rows on top."))
    if top := g.get("top_tenth"):
        parts.append(chart("Who should I target", bars([("Model's top 10%", top["model"], None, f'{100 * top["model"]:.0f}%'),
                                                       ("Everyone", top["base"], None, f'{100 * top["base"]:.0f}%')]),
                           "Real purchase rate in the 10% of person × category cells the model ranks highest, next to the rate across everyone. The bigger the gap, the more useful the targeting."))
    similar = [x for x in reversed(experiments) if x["result"] and x["data"] == d["data"] and x["result"].get("scored_people") == s.get("scored_people")]
    parts.append(chart("Across experiments", bars([(x["name"][16:], x["result"]["brier"]["value"], None, n(x["result"]["brier"]["value"])) for x in similar],
                                                  ref=s["constant"]["brier"]["value"]),
                       "Brier on the same data and the same people (shorter bar is better). The dashed line is the constant prediction: an experiment left of the line beats it."))
    parts.append(chart("Buyer share per category", bars([(c["category"], c["predicted"], c["actual"], f'{n(c["predicted"], 2)} / {n(c["actual"], 2)}') for c in g["category"]]),
                       "Blue is the buyer share the model expects, grey the real share. Equal bars mean the model is right at population level."))
    parts.append(chart("Calibration", calibration(g["calibration"]),
                       "Predictions are split into 10 bins; each dot is a bin's mean prediction and real rate. Dots on the diagonal mean honest probabilities."))
    return "".join(parts)


def code(d):
    paths = [f"data/{d['data']}/load.py", f"model/persona/{d['persona']}/persona.py", f"model/predictor/{d['predictor']}/predict.py",
             "model/world/world.py", "verification/score.py", "run.py"]
    return '<p class="note">Files as they were at the experiment\'s commit (' + d["commit"] + ').</p>' + \
        "".join(code_block(p, m) for p in paths if (m := git_show(d["commit"], p)))


def prompt(d):
    return "".join(f'<section class="panel"><h2>Example {i}</h2><pre class="prompt">{e(x["prompt"])}</pre>'
                   + bars([(c, v, None, n(v, 2)) for c, v in x["answer"].items()], scale=1) + "</section>" for i, x in enumerate(d["prompts"], 1))


def methods():
    g = docs(["model/persona/METHODS.md"])
    for group, file in [("persona", "persona.py"), ("predictor", "predict.py")]:
        g += f"<h2>{ {'persona': 'Persona', 'predictor': 'Predictor'}[group]} methods</h2>"
        for path in sorted((ROOT / "model" / group).glob(f"*/{file}")):
            text = git_show("HEAD", str(path.relative_to(ROOT)))
            if text:
                g += f'<section class="panel"><h3>{path.parent.name}</h3><p>{e(docstring(text))}</p>{code_block(str(path.relative_to(ROOT)), text)}</section>'
    return g


def world():
    m = importlib.import_module("model.world.world")
    row = lambda name, c: (f'<li><span class="dot {"good" if "ASSUMPTION" not in c["parameter"] else "warn" if "DATA" in c["parameter"] else ""}"></span>'
                           f'<span class="t"><b>{e(name)}</b> {e(c["what"])}<small>Parameter: {e(c["parameter"])}<br>Simplification: {e(c["simplification"])}'
                           f'<br>Testable with the data: {e(c["testable"])}</small></span></li>')
    return (f'<p class="note">{e(docstring(git_show("HEAD", "model/world/world.py")))}</p><p class="note"><span class="dot good"></span> from data · '
            f'<span class="dot warn"></span> partly assumed · <span class="dot"></span> assumed</p><ul class="rows">'
            + "".join(row(a, c) for a, c in m.CONSTRAINTS.items()) + "</ul>" + code_block("model/world/world.py", git_show("HEAD", "model/world/world.py")))


def docs(paths):
    return "".join(f'<section class="panel md"><p class="note"><code>{p}</code></p>{convert((ROOT / p).read_text())}</section>' for p in paths if (ROOT / p).exists())


if __name__ == "__main__":
    experiments = []
    for f in sorted(ROOT.glob("experiments/*/experiment.json"), reverse=True):
        d, read = json.loads(f.read_text()), lambda name: json.loads((f.parent / name).read_text()) if (f.parent / name).exists() else None
        d.update(result=read("result.json"), prompts=read("prompts.json"),
                 abstract=(f.parent / "ABSTRACT.md").read_text() if (f.parent / "ABSTRACT.md").exists() else "")
        experiments.append(d)
    if OUT.exists():
        shutil.rmtree(OUT)  # no stale pages
    OUT.mkdir()
    shutil.copy(ROOT / "site/style.css", OUT)
    shutil.copytree(ROOT / "site/fonts", OUT / "fonts")
    write = lambda name, title, active, body, side="": (OUT / name).write_text(shell(title, active, body, side))
    for i, d in enumerate(experiments):
        head = f'<section class="head"><h1>{e(d["name"])}</h1><p class="sub">{e(d["changed"])}</p><p class="lede">{d["date"][:16].replace("T", " ")} · commit {d["commit"]}</p></section>'
        side, prev = experiment_list(experiments, d), (experiments[i + 1] if i + 1 < len(experiments) else None)
        pages = [("", summary(d, prev))] + ([("-results", results(d, experiments))] if d["result"] else []) + [("-code", code(d))] + ([("-prompt", prompt(d))] if d["prompts"] else [])
        for suffix, body in pages:
            write(f'{d["name"]}{suffix}.html', d["name"], "index.html", head + tabs(d, suffix) + body, side)
    empty = '<section class="head"><h1>No experiments yet</h1><p class="sub">The first end-to-end run will show up here.</p></section>'
    shutil.copy(OUT / f'{experiments[0]["name"]}.html', OUT / "index.html") if experiments else write("index.html", "Experiments", "index.html", empty)
    write("methods.html", "Methods", "methods.html", '<section class="head"><h1>Methods</h1></section>' + methods())
    write("data.html", "Data", "data.html", '<section class="head"><h1>Data</h1></section>' + docs(["data/README.md"] + [str(p.relative_to(ROOT)) for p in sorted(ROOT.glob("data/*/README.md"))]))
    write("world.html", "World model", "world.html", '<section class="head"><h1>World model</h1></section>' + world())
    write("notes.html", "Difficulties", "notes.html", '<section class="head"><h1>Difficulties</h1></section>' + docs([f"{k}/NOTES.md" for k in ["data", "model", "verification"]]))
    print(len(experiments), "experiments,", len(list(OUT.glob("*.html"))), "pages written:", OUT)
