"""Page bodies: the experiment header and its four tabs (Abstract, Results, Code, Prompts), and the flat Methods and Data lists.
Input: one experiment dict (name, plan, setup, result, verdict, changed, prompts, abstract) or the JSON lists from the repo.
Output: HTML text. Charts follow CONTRACT.md "Site": a picture first, one "how to read" sentence under it."""
import subprocess
from md import convert
from parts import show, badge, bars, calibration, chart, code_block, dots, e, intervals, kpi, n

ROOT = __import__("pathlib").Path(__file__).parent.parent
BETTER = {"brier": "lower", "accuracy": "higher", "share_error": "lower"}


def git_show(commit, path):
    r = subprocess.run(["git", "show", f"{commit}:{path}"], cwd=ROOT, capture_output=True, text=True)
    return r.stdout if r.returncode == 0 else ""


def diff(pair, metric):
    """A paired block as (this - reference, low, high)."""
    return tuple(pair[metric][k] for k in ("value", "low", "high"))


def facts(d):
    r, s = d["result"] or {}, d["setup"]
    cost = r.get("cost", {})
    money = f'${cost["usd"]:.2f}' if cost.get("usd") else "no API cost"
    items = [("Model", s.get("model") or cost.get("model") or s["predictor"]), ("Cost", f'{money} · {cost.get("seconds", "?")} s'),
             ("People", (f'{r["n_people"]:,} test' + (f', {s["weights"]} weights' if r.get("weighted") else "")) if r else s["sample"]), ("Repeats", s.get("repeats", 1)),
             ("Time", r.get("date", "not run yet")[:16].replace("T", " ")), ("Commit", r.get("commit", "-"))]
    return '<dl class="facts">' + "".join(f"<div><dt>{a}</dt><dd>{e(str(b))}</dd></div>" for a, b in items) + "</dl>"


def header(d):
    p = d["plan"]
    parent = f'<a href="{p["parent"]}.html">{e(p["parent"])}</a>' if p["parent"] else "none: this is the root of the tree"
    changed = "".join(f'<li><b>{e(k)}</b> {e(show(a))} <span>→</span> {e(show(b))}</li>' for k, (a, b) in d["changed"].items())
    h = p.get("hypothesis")
    hypothesis = f'<p class="hyp">{badge(d["verdict"] if d["result"] else "not run yet")} {e(h["text"])}</p>' if h else ""
    return (f'<section class="head"><h1>{e(d["name"][16:])}</h1><p class="sub">{e(p.get("question", ""))}</p>'
            f'<p class="lede">Parent: {parent}</p>{f"<ul class=changed>{changed}</ul>" if changed else ""}{hypothesis}{facts(d)}</section>')


def abstract(d):
    g = f'<section class="panel md">{convert(d["abstract"])}</section>' if d["abstract"] else '<p class="note"><span class="dot warn"></span> Abstract pending.</p>'
    g += f'<section class="panel"><h2>Why we asked</h2><p>{e(d["plan"].get("reasoning", ""))}</p></section>'
    r = d["result"]
    if not r:
        return g + (f'<section class="panel"><h2>The run failed</h2><pre>{e(d["error"])}</pre></section>' if d["error"] else "")
    top, reps = r["charts"]["top_tenth"], r["repeats"]
    if len(reps) > 1:
        runs = [x["brier"] for x in reps]
        mean_run = sum(runs) / len(runs)
        sd = (sum((v - mean_run) ** 2 for v in runs) / (len(runs) - 1)) ** .5
        single = f'average of {len(reps)} repeats · single runs {n(mean_run)} (sd {n(sd, 4)})'
    else:
        single = f'one run · 95%: {n(r["brier"]["low"])} to {n(r["brier"]["high"])}'
    return g + '<section class="kpis">' + kpi("Brier (lower is better)", n(r["brier"]["value"]), single) \
        + kpi("Accuracy", n(r["accuracy"]["value"]), f'constant {n(r["constant"]["accuracy"]["value"])}') \
        + kpi("Category share error", n(r["share_error"]["value"]), f'constant {n(r["constant"]["share_error"]["value"])}') \
        + kpi("Bought in top 10%", f'{100 * top["model"]:.0f}%', f'everyone {100 * top["base"]:.0f}%') + "</section>"


def results(d, by_name):
    r, g, parts = d["result"], d["result"]["charts"], []
    o = r["example_person"]
    purchases = "".join(f'<li><span class="t">{e(a["category"])}<small>{e(a["title"])}</small></span><span class="s">{a["date"]} · ${a["price"]:.2f}</span></li>' for a in o["last_purchases"])
    bar = bars([(c["category"], c["probability"], None, n(c["probability"], 2) + (' <span class="up">bought</span>' if c["bought"] else " did not")) for c in o["categories"]], scale=1)
    parts.append(chart("One person as an example", f'<h3>Their last purchases</h3><ul class="rows">{purchases}</ul><h3>{e(o["question"])}</h3>{bar}',
                       "The bar is the probability this test person got; on the right, what really happened. A good model puts the 'bought' rows on top."))
    top = g["top_tenth"]
    parts.append(chart("Who should I target", bars([("Top 10% by the model", top["model"], None, f'{100 * top["model"]:.0f}%'), ("Everyone", top["base"], None, f'{100 * top["base"]:.0f}%')]),
                       "Real purchase rate in the 10% of person × category cells ranked highest, next to the rate across everyone. A bigger gap means more useful targeting."))
    h = d["plan"].get("hypothesis")
    m = h["metric"] if h else "brier"
    rows = [("vs parent", *diff(r["vs_parent"], m))] if r["vs_parent"] else []
    parent = by_name.get(d["plan"]["parent"])
    values = [("Constant", r["constant"][m]["value"])] + ([("Parent", parent["result"][m]["value"])] if parent and parent["result"] else []) + [("This", r[m]["value"])]
    goal = (h["min_change"] if h["direction"] == "higher" else -h["min_change"]) if h else None
    parts.append(chart(f"Against the parent and the constant ({m.replace('_', ' ')})",
                       bars([(a, v, None, n(v, 4)) for a, v in values]) + "<h3>This minus the reference, same people, 95% interval</h3>"
                       + intervals(rows + [("vs constant", *diff(r["vs_constant"], m))], goal),
                       f"The solid line is no change; {m.replace('_', ' ')} is better to the {'left' if BETTER[m] == 'lower' else 'right'}. "
                       "The dashed line is the change the hypothesis predicted: it holds when the dot reaches that line and the whole interval is on that side of zero."))
    parts.append(chart("Buyer share per category", bars([(c["category"], c["predicted"], c["actual"], f'{n(c["predicted"], 2)} / {n(c["actual"], 2)}') for c in g["category"]]),
                       "Blue is the buyer share the model expects, grey the real share. Equal bars mean the model is right at population level."))
    parts.append(chart("Calibration", calibration(g["calibration"]),
                       "Predictions in 10 bins; each dot is a bin's mean prediction against its real rate. Dots on the diagonal mean honest probabilities."))
    reps = r["repeats"]
    parts.append(chart("Repeats", "".join(dots([x[k] for x in reps], k.replace("_", " "), r[k]["low"], r[k]["high"]) for k in BETTER) if len(reps) > 1 else
                       f'<p>One run only (repeats = 1).</p>',
                       f"Each dot is one run; the line is the 95% sampling interval. Dots close together mean run-to-run noise is small next to it. The experiment's score is for the mean of the {len(reps)} runs' probabilities, which usually scores better than a single run."))
    return "".join(parts)


def code(d):
    s, commit = d["setup"], (d["result"] or {}).get("commit", "HEAD")
    paths = [f"data/{s['data']}/load.py", f"model/persona/{s['persona']}/persona.py", f"model/predictor/{s['predictor']}/predict.py",
             "model/world/world.py", "verification/score.py", "verification/compare.py", "run.py"]
    static = "".join(code_block(p, t) for p in paths if (t := git_show(commit, p)))
    return (f'<iframe class="vim" src="/vim/?arg={e(d["name"])}" title="Code at commit {commit}" loading="lazy"></iframe>'
            f'<section class="panel"><p class="note">Read-only vim on the code at commit {commit}. If it does not load, the same files are below.</p>{static}</section>')


def prompts(d):
    return "".join(f'<section class="panel"><h2>Example {i}</h2><pre class="prompt">{e(x["prompt"])}</pre>'
                   + bars([(c, v, None, n(v, 2)) for c, v in x["answer"].items()], scale=1) + "</section>" for i, x in enumerate(d["prompts"], 1))


def disk(x):
    """Datasets only: whether the data is on our disk (True, False or a short 'partly: ...' text)."""
    if "on_disk" not in x:
        return ""
    v = x["on_disk"]
    cls, text = ("good", "on disk") if v is True else ("", "not on disk") if v is False else ("warn", str(v))
    return f'<small class="disk"><span class="dot {cls}"></span> {e(text)}</small>'


def flat_list(items, used):
    """Methods and Data pages: one row per item, no paragraphs. used(item) -> HTML for 'where it is used'."""
    def paper(x):
        p = x.get("paper")
        title, url = (p.get("title"), p.get("url")) if isinstance(p, dict) else (p, x.get("link"))
        return f'<a href="{e(url)}">{e(title or url)}</a>' if url else (e(title) if title else "no paper")
    return '<ul class="items">' + "".join(
        f'<li><div class="name"><b>{e(x["name"])}</b><small>{e(x.get("kind") or x.get("size", ""))}</small>{disk(x)}</div>'
        f'<div class="what"><p>{e(x.get("idea") or x.get("description", ""))}</p><p class="note">{paper(x)}</p>'
        f'<div class="pm"><ul class="plus">{"".join(f"<li>{e(a)}</li>" for a in x.get("advantages", []))}</ul>'
        f'<ul class="minus">{"".join(f"<li>{e(a)}</li>" for a in x.get("disadvantages", []))}</ul></div>'
        f'<p class="note">Used in: {used(x)}</p></div></li>' for x in items) + "</ul>"
