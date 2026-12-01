"""Page bodies: the experiment header and its four tabs (Abstract, Results, Code, Prompts), and the flat Methods and
Data lists.
Input: one experiment dict (name, plan, setup, result, verdict, changed, prompts, abstract) or the JSON lists from
the repo.
Output: HTML text. Charts follow CONTRACT.md "Site": a picture first, one "how to read" sentence under it."""
import pathlib
import subprocess

from md import convert
from parts import badge, bars, calibration, chart, code_block, dots, escape, intervals, kpi, number, show

ROOT = pathlib.Path(__file__).parent.parent
BETTER = {"brier": "lower", "accuracy": "higher", "share_error": "lower"}  # metric -> which direction is better


def git_show(commit, path):
    """A file as it was at a commit; empty text if it did not exist there."""
    finished = subprocess.run(["git", "show", f"{commit}:{path}"], cwd=ROOT, capture_output=True, text=True)
    if finished.returncode != 0:
        return ""
    return finished.stdout


def difference(pair, metric):
    """A paired block as (this - reference, low, high)."""
    block = pair[metric]
    return block["value"], block["low"], block["high"]


def cost_text(result):
    """'$0.35 · 816.7 s', 'no API cost · 3.4 s', or '-' when the experiment has not run."""
    if not result:
        return "-"
    cost = result.get("cost", {})
    usd = cost.get("usd")
    if not usd:
        money = "no API cost"
    elif usd < 0.01:
        money = "under $0.01"
    else:
        money = f"${usd:.2f}"
    return f'{money} · {cost["seconds"]} s'


def people_text(result, setup):
    """How many test people were scored, and with which weights; the plan's sample if not run yet."""
    if not result:
        return setup["sample"]
    text = f'{result["n_people"]:,} test'
    if result.get("weighted"):
        text += f', {setup["weights"]} weights'
    return text


def facts(d):
    """The small fact row under the header: model, cost, people, repeats, time, commit."""
    result = d["result"] or {}
    setup = d["setup"]
    cost = result.get("cost", {})
    items = [
        ("Model", setup.get("model") or cost.get("model") or setup["predictor"]),
        ("Cost", cost_text(d["result"])),
        ("People", people_text(d["result"], setup)),
        ("Repeats", setup.get("repeats", 1)),
        ("Time", result.get("date", "not run yet")[:16].replace("T", " ")),
        ("Commit", result.get("commit", "-")),
    ]
    rows = "".join(f"<div><dt>{title}</dt><dd>{escape(str(value))}</dd></div>" for title, value in items)
    return f'<dl class="facts">{rows}</dl>'


def header(d):
    """Experiment title, question, parent link, changed variables (from -> to), hypothesis with its verdict, facts."""
    plan = d["plan"]
    if plan["parent"]:
        parent = f'<a href="{plan["parent"]}.html">{escape(plan["parent"])}</a>'
    else:
        parent = "none: this is the root of the tree"
    changed = ""
    for key, (old, new) in d["changed"].items():
        changed += f"<li><b>{escape(key)}</b> {escape(show(old))} <span>→</span> {escape(show(new))}</li>"
    changed_list = f"<ul class=changed>{changed}</ul>" if changed else ""
    hypothesis = ""
    if plan.get("hypothesis"):
        state = d["verdict"] if d["result"] else "not run yet"
        hypothesis = f'<p class="hyp">{badge(state)} {escape(plan["hypothesis"]["text"])}</p>'
    return (
        f'<section class="head"><h1>{escape(d["name"][16:])}</h1>'
        f'<p class="sub">{escape(plan.get("question", ""))}</p>'
        f'<p class="lede">Parent: {parent}</p>{changed_list}{hypothesis}{facts(d)}</section>'
    )


def brier_note(result):
    """Under the Brier number: with repeats, the mean and sd of the single runs; with one run, the 95% interval."""
    repeats = result["repeats"]
    if len(repeats) > 1:
        runs = [x["brier"] for x in repeats]
        mean_run = sum(runs) / len(runs)
        sd = (sum((v - mean_run) ** 2 for v in runs) / (len(runs) - 1)) ** 0.5
        return f"average of {len(repeats)} repeats · single runs {number(mean_run)} (sd {number(sd, 4)})"
    return f'one run · 95%: {number(result["brier"]["low"])} to {number(result["brier"]["high"])}'


def abstract(d):
    """Abstract tab: ABSTRACT.md, the reasoning, then the four key numbers (or the error if the run failed)."""
    if d["abstract"]:
        page = f'<section class="panel md">{convert(d["abstract"])}</section>'
    else:
        page = '<p class="note"><span class="dot warn"></span> Abstract pending.</p>'
    page += f'<section class="panel"><h2>Why we asked</h2><p>{escape(d["plan"].get("reasoning", ""))}</p></section>'
    result = d["result"]
    if not result:
        if d["error"]:
            page += f'<section class="panel"><h2>The run failed</h2><pre>{escape(d["error"])}</pre></section>'
        return page
    constant = result["constant"]
    top = result["charts"]["top_tenth"]
    numbers = (
        kpi("Brier (lower is better)", number(result["brier"]["value"]), brier_note(result))
        + kpi("Accuracy", number(result["accuracy"]["value"]), f'constant {number(constant["accuracy"]["value"])}')
        + kpi("Category share error", number(result["share_error"]["value"]),
              f'constant {number(constant["share_error"]["value"])}')
        + kpi("Bought in top 10%", f'{100 * top["model"]:.0f}%', f'everyone {100 * top["base"]:.0f}%')
    )
    return page + f'<section class="kpis">{numbers}</section>'


def example_chart(person):
    """One test person: their last purchases, and the probability per category next to what happened."""
    purchases = ""
    for p in person["last_purchases"]:
        purchases += (
            f'<li><span class="t">{escape(p["category"])}<small>{escape(p["title"])}</small></span>'
            f'<span class="s">{p["date"]} · ${p["price"]:.2f}</span></li>'
        )
    rows = []
    for c in person["categories"]:
        outcome = ' <span class="up">bought</span>' if c["bought"] else " did not"
        rows.append((c["category"], c["probability"], None, number(c["probability"], 2) + outcome))
    inner = (
        f'<h3>Their last purchases</h3><ul class="rows">{purchases}</ul>'
        f'<h3>{escape(person["question"])}</h3>{bars(rows, scale=1)}'
    )
    return chart("One person as an example", inner,
                 "The bar is the probability this test person got; on the right, what really happened. "
                 "A good model puts the 'bought' rows on top.")


def targeting_chart(top):
    """Real purchase rate in the model's top 10% cells next to the rate across everyone."""
    rows = [
        ("Top 10% by the model", top["model"], None, f'{100 * top["model"]:.0f}%'),
        ("Everyone", top["base"], None, f'{100 * top["base"]:.0f}%'),
    ]
    return chart("Who should I target", bars(rows),
                 "Real purchase rate in the 10% of person × category cells ranked highest, next to the rate across "
                 "everyone. A bigger gap means more useful targeting.")


def reference_chart(d, by_name):
    """The hypothesis metric for the constant, the parent and this experiment, then the paired differences."""
    result = d["result"]
    hypothesis = d["plan"].get("hypothesis")
    metric = hypothesis["metric"] if hypothesis else "brier"
    metric_name = metric.replace("_", " ")

    values = [("Constant", result["constant"][metric]["value"])]
    parent = by_name.get(d["plan"]["parent"])
    if parent and parent["result"]:
        values.append(("Parent", parent["result"][metric]["value"]))
    values.append(("This", result[metric]["value"]))
    value_bars = bars([(label, value, None, number(value, 4)) for label, value in values])

    rows = []
    if result["vs_parent"]:
        rows.append(("vs parent", *difference(result["vs_parent"], metric)))
    rows.append(("vs constant", *difference(result["vs_constant"], metric)))
    goal = None
    if hypothesis:
        goal = hypothesis["min_change"] if hypothesis["direction"] == "higher" else -hypothesis["min_change"]

    inner = value_bars + "<h3>This minus the reference, same people, 95% interval</h3>" + intervals(rows, goal)
    better_side = "left" if BETTER[metric] == "lower" else "right"
    return chart(f"Against the parent and the constant ({metric_name})", inner,
                 f"The solid line is no change; {metric_name} is better to the {better_side}. "
                 "The dashed line is the change the hypothesis predicted: it holds when the dot reaches that line "
                 "and the whole interval is on that side of zero.")


def category_chart(categories):
    """Buyer share per category: the model's (blue) next to the real one (grey)."""
    rows = []
    for c in categories:
        right = f'{number(c["predicted"], 2)} / {number(c["actual"], 2)}'
        rows.append((c["category"], c["predicted"], c["actual"], right))
    return chart("Buyer share per category", bars(rows),
                 "Blue is the buyer share the model expects, grey the real share. "
                 "Equal bars mean the model is right at population level.")


def repeats_chart(result):
    """One row per metric, one dot per repeat on the 95% sampling interval."""
    repeats = result["repeats"]
    rows = ""
    for metric in BETTER:
        label = metric.replace("_", " ")
        rows += dots([x[metric] for x in repeats], label, result[metric]["low"], result[metric]["high"])
    return chart("Repeats", rows,
                 "Each dot is one run; the line is the 95% sampling interval. Dots close together mean run-to-run "
                 f"noise is small next to it. The experiment's score is for the mean of the {len(repeats)} runs' "
                 "probabilities, which usually scores better than a single run.")


def results(d, by_name):
    """Results tab: example person, targeting, against parent and constant, categories, calibration, repeats."""
    result = d["result"]
    charts = result["charts"]
    parts = [
        example_chart(result["example_person"]),
        targeting_chart(charts["top_tenth"]),
        reference_chart(d, by_name),
        category_chart(charts["category"]),
        chart("Calibration", calibration(charts["calibration"]),
              "Predictions in 10 bins; each dot is a bin's mean prediction against its real rate. "
              "Dots on the diagonal mean honest probabilities."),
    ]
    if len(result["repeats"]) > 1:  # one run has nothing to show here
        parts.append(repeats_chart(result))
    return "".join(parts)


def code(d):
    """Code tab: read-only vim in an iframe (shown by vim.js only when /vim/ answers), then the same files as text."""
    setup = d["setup"]
    commit = (d["result"] or {}).get("commit", "HEAD")
    paths = [
        f"data/{setup['data']}/load.py",
        f"model/persona/{setup['persona']}/persona.py",
        f"model/predictor/{setup['predictor']}/predict.py",
        "model/world/world.py",
        "verification/score.py",
        "verification/compare.py",
        "run.py",
    ]
    files = ""
    for path in paths:
        text = git_show(commit, path)
        if text:
            files += code_block(path, text)
    frame = (f'<iframe class="vim" data-src="/vim/?arg={escape(d["name"])}" title="Code at commit {commit}" '
             "hidden></iframe>")
    note = f'<p class="note">The code at commit {commit}, one file per row.</p>'
    listing = f'<section class="panel">{note}{files}</section>'
    return frame + listing + '<script src="vim.js"></script>'


def prompts(d):
    """Prompts tab: a few example prompts with the answer the model gave per category."""
    sections = ""
    for i, example in enumerate(d["prompts"], 1):
        answer = bars([(category, p, None, number(p, 2)) for category, p in example["answer"].items()], scale=1)
        sections += (
            f'<section class="panel"><h2>Example {i}</h2><pre class="prompt">{escape(example["prompt"])}</pre>'
            f"{answer}</section>"
        )
    return sections


def disk(item):
    """Datasets only: whether the data is on our disk (True, False or a short 'partly: ...' text)."""
    if "on_disk" not in item:
        return ""
    value = item["on_disk"]
    if value is True:
        colour, text = "good", "on disk"
    elif value is False:
        colour, text = "", "not on disk"
    else:
        colour, text = "warn", str(value)
    return f'<small class="disk"><span class="dot {colour}"></span> {escape(text)}</small>'


def paper_link(item):
    """The paper as a link; 'paper' may be an object {title, url}, a plain string, or missing."""
    paper = item.get("paper")
    if isinstance(paper, dict):
        title, url = paper.get("title"), paper.get("url")
    else:
        title, url = paper, item.get("link")
    if url:
        return f'<a href="{escape(url)}">{escape(title or url)}</a>'
    if title:
        return escape(title)
    return "no paper"


def flat_list(items, used):
    """Methods and Data pages: one row per item, no paragraphs. used(item) -> HTML for 'where it is used'."""
    rows = ""
    for item in items:
        plus = "".join(f"<li>{escape(a)}</li>" for a in item.get("advantages", []))
        minus = "".join(f"<li>{escape(a)}</li>" for a in item.get("disadvantages", []))
        kind = item.get("kind") or item.get("size", "")
        idea = item.get("idea") or item.get("description", "")
        rows += (
            f'<li><div class="name"><b>{escape(item["name"])}</b><small>{escape(kind)}</small>{disk(item)}</div>'
            f'<div class="what"><p>{escape(idea)}</p><p class="note">{paper_link(item)}</p>'
            f'<div class="pm"><ul class="plus">{plus}</ul><ul class="minus">{minus}</ul></div>'
            f'<p class="note">Used in: {used(item)}</p></div></li>'
        )
    return f'<ul class="items">{rows}</ul>'
