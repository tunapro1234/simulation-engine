"""Page bodies: the experiment header and its tabs (Abstract, Results, Prompts; the Code tab is browser.py), and the
flat Methods and Data lists.
Input: one experiment dict (name, plan, setup, result, verdict, changed, prompts, abstract) or the JSON lists from
the repo.
Output: HTML text. Charts follow CONTRACT.md "Site": a picture first, one "how to read" sentence under it."""
from md import convert
from parts import badge, bars, calibration, chart, dots, escape, intervals, kpi, lines, number, run_cost, change_text, dated_ids, short_id

TOTALS = {"weekly_error": "weekly", "pd_mix_error": "pd_mix"}  # metrics on order totals: the parent's is scored in this run
BETTER = {"brier": "lower", "accuracy": "higher", "share_error": "lower", "weekly_error": "lower", "pd_mix_error": "lower"}  # metric -> which direction is better


def difference(pair, metric):
    """A paired block as (this - reference, low, high)."""
    block = pair[metric]
    return block["value"], block["low"], block["high"]


def people_text(result, setup):
    """How many test people were scored, and with which weights; the plan's sample if not run yet."""
    if not result:
        return setup["sample"]
    text = f'{result["n_people"]:,} test'
    if result.get("weighted"):
        text += f', {setup["weights"]} weights'
    return text


def facts(d):
    """The small fact row under the header. Only facts that exist: a plan that has not run shows model, people, repeats."""
    result = d["result"] or {}
    setup = d["setup"]
    items = [("Model", setup.get("model") or result.get("cost", {}).get("model") or setup.get("predictor") or setup.get("persona")),
             ("People", people_text(d["result"], setup)), ("Repeats", setup.get("repeats", 1))]
    if result:
        spent = run_cost(result)
        items[1:1] = [("Compute", spent["compute"]), ("Duration", spent["time"]), ("Cost", spent["money"])]
        items += [("Run on", result.get("date", "")[:16].replace("T", " ")), ("Commit", result.get("commit"))]
    rows = "".join(f"<div><dt>{title}</dt><dd>{escape(str(value))}</dd></div>" for title, value in items
                   if value not in (None, "", "-"))
    return f'<dl class="facts">{rows}</dl>'


def header(d):
    """One calm block: title, question, parent, changed variables (from -> to), status with the hypothesis, the facts
    that exist, and small download links (Tuna, 3 Dec)."""
    plan = d["plan"]
    if plan["parent"]:
        parent = f'<a href="{plan["parent"]}.html">{escape(plan["parent"])}</a>'
    else:
        parent = "none: this is the root of the tree"
    changed = ""
    for key, (old, new) in d["changed"].items():
        text = change_text(key, old, new)[len(key):].lstrip(": ")
        changed += f"<li><b>{escape(key)}</b> {escape(text).replace(' → ', ' <span>→</span> ')}</li>"
    changed_list = f"<ul class=changed>{changed}</ul>" if changed else ""
    state = (d["verdict"] or ("root" if not plan["parent"] else None)) if d["result"] else "not run yet"
    hypothesis = escape(dated_ids((plan.get("hypothesis") or {}).get("text", ""), d["name"]))
    status = f'<p class="hyp">{badge(state)} {hypothesis}</p>'
    links = d.get("download") or {}
    download = ""
    if links:
        download = f'<p class="download"><a href="{links["json"]}" download>Download (JSON)</a>'
        if links["calls"]:
            download += f'<a href="{links["calls"]}" download>API calls (JSON lines, gzip)</a>'
        download += '<a href="experiments.json">All experiments</a></p>'
    return (
        f'<section class="head"><h1>{escape(d["name"][16:])}</h1>'
        f'<p class="sub">{escape(dated_ids(plan.get("question", ""), d["name"]))}</p>'
        f'<p class="lede">Parent: {parent}</p>{changed_list}{status}{facts(d)}{download}</section>'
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
        page = f'<section class="panel md">{convert(dated_ids(d["abstract"], d["name"]))}</section>'
    else:
        page = '<p class="note"><span class="dot warn"></span> Abstract pending.</p>'
    page += f'<section class="panel"><h2>Why we asked</h2><p>{escape(dated_ids(d["plan"].get("reasoning", ""), d["name"]))}</p></section>'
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
    for p in person.get("last_purchases", []):  # absent when the dataset's rows may not be republished (rees46)
        purchases += (
            f'<li><span class="t">{escape(p["category"])}</span>'  # no item titles on the site (omega-main, 2 Dec)
            f'<span class="s">{p["date"]} · ${p["price"]:.2f}</span></li>'
        )
    rows = []
    for c in person["categories"]:
        outcome = ' <span class="up">bought</span>' if c["bought"] else " did not"
        rows.append((c["category"], c["probability"], None, number(c["probability"], 2) + outcome))
    inner = (
        (f'<h3>Their last purchases</h3><ul class="rows">{purchases}</ul>' if purchases else "")
        + f'<h3>{escape(person["question"])}</h3>{bars(rows, scale=1)}'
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

    values = []  # order-total metrics have no constant, and the parent's is scored in this run (TOTALS)
    if metric in result["constant"]:
        values.append(("Constant", result["constant"][metric]["value"]))
    parent = by_name.get(d["plan"]["parent"])
    if metric in TOTALS and (result.get(TOTALS[metric]) or {}).get("parent"):
        values.append(("Parent", result[TOTALS[metric]]["parent"]["value"]))
    elif parent and parent["result"] and metric in parent["result"]:
        values.append(("Parent", parent["result"][metric]["value"]))
    values.append(("This", result[metric]["value"]))
    value_bars = bars([(label, value, None, number(value, 4)) for label, value in values])

    rows = []
    if result["vs_parent"]:
        rows.append(("vs parent", *difference(result["vs_parent"], metric)))
    if metric in result["vs_constant"]:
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
    for metric in [m for m in BETTER if m in repeats[0]]:  # weekly_error is not scored per repeat
        label = metric.replace("_", " ")
        rows += dots([x[metric] for x in repeats], label, result[metric]["low"], result[metric]["high"])
    return chart("Repeats", rows,
                 "Each dot is one run; the line is the 95% sampling interval. Dots close together mean run-to-run "
                 f"noise is small next to it. The experiment's score is for the mean of the {len(repeats)} runs' "
                 "probabilities, which usually scores better than a single run.")


def gap_chart(g):
    """Calibration or ranking (verification/gap.py, against the parent): where the Brier change comes from."""
    row = lambda label, key: (label, g[key]["diff"], g[key]["low"], g[key]["high"])
    brier = intervals([row("Calibration error (MCB)", "MCB (calibration)"), row("Ranking (DSC)", "DSC (discrimination)")])
    auc = intervals([row("AUC per category", "AUC mean per category"), row("AUC pooled", "AUC pooled")])
    return chart(f'Calibration or ranking? (against {short_id(g["against"])})',
                 f"<h3>Parts of Brier, this minus the parent</h3>{brier}<h3>AUC, this minus the parent</h3>{auc}",
                 "Brier = calibration error - ranking + base-rate spread. Calibration error lower and ranking (DSC) and "
                 "AUC higher are better. A calibrator can only fix the first; the second is how well the model sorts "
                 "people. Same people, 95% interval from resampling people (verification/gap.py).")


def results(d, by_name):
    """Results tab: example person, targeting, against parent and constant, categories, calibration, repeats."""
    result = d["result"]
    charts = result["charts"]
    from download import dataset  # lazy: download imports more than pages needs
    rows_ok = dataset(d["setup"]).get("publish_rows", True)  # rees46: no per-person predictions on the public site (CONTRACT)
    parts = [
        *([example_chart(result["example_person"])] if rows_ok and result.get("example_person") else []),
        targeting_chart(charts["top_tenth"]),
        reference_chart(d, by_name),
        *([gap_chart(d["gap"])] if d.get("gap") else []),
        category_chart(charts["category"]),
        chart("Calibration", calibration(charts["calibration"]),
              "Predictions in 10 bins; each dot is a bin's mean prediction against its real rate. "
              "Dots on the diagonal mean honest probabilities."),
    ]
    if len(result["repeats"]) > 1:  # one run has nothing to show here
        parts.append(repeats_chart(result))
    if result.get("weekly"):
        parts.insert(0, weekly_chart(result["weekly"]))
    if result.get("pd_mix"):
        parts.insert(0, mix_chart(result["pd_mix"]))
    return "".join(parts)


def weekly_chart(w):
    """Weekly order totals of the scored people: real, this experiment's forecast, the parent's (verification/weekly.py)."""
    b = w["blocks"]
    series = [("real", "real orders", b["real"]), ("model", "this forecast", b["forecast"])]
    if b.get("parent"):
        series.append(("parent", "parent's forecast", b["parent"]))
    labels = [f"{s[8:10]}.{s[5:7]}" for s in b["start"]]
    text = f'weekly_error {number(w["weekly_error"]["value"], 3)}'
    if w.get("parent"):
        text += (f', parent {number(w["parent"]["value"], 3)}, difference {number(w["vs_parent"]["value"], 3)} '
                 f'[{number(w["vs_parent"]["low"], 3)}, {number(w["vs_parent"]["high"], 3)}]')
    return chart("Weekly orders", lines(series, labels),
                 f"Orders (person and day) of the {w['n_people']:,} scored people per 7-day block from the cutoff, "
                 f"labelled by the block's first day. {text}: mean absolute % gap to the real totals. "
                 "The intervals come from resampling people; an absolute % error grows under resampling, "
                 "so they lean high (a resampled error is rarely below the real one).")


def mix_chart(m):
    """Category shares of the Prime Day block's orders: this forecast (blue) next to the real ones (grey), largest real first."""
    s = m["shares"]
    rows = []
    for i in sorted(range(len(s["category"])), key=lambda i: -s["real"][i]):
        right = f'{number(s["forecast"][i], 3)} / {number(s["real"][i], 3)}'
        if s.get("parent"):
            right += f' (parent {number(s["parent"][i], 3)})'
        rows.append((s["category"][i], s["forecast"][i], s["real"][i], right))
    text = f'pd_mix_error {number(m["pd_mix_error"]["value"], 4)}'
    if m.get("parent"):
        text += (f', parent {number(m["parent"]["value"], 4)}, difference {number(m["vs_parent"]["value"], 4)} '
                 f'[{number(m["vs_parent"]["low"], 4)}, {number(m["vs_parent"]["high"], 4)}]')
    g = m.get("without_gift_card")
    if g and g.get("vs_parent"):
        text += (f'; without GIFT_CARD {number(g["pd_mix_error"]["value"], 4)}, parent {number(g["parent"]["value"], 4)}, '
                 f'difference {number(g["vs_parent"]["value"], 4)} [{number(g["vs_parent"]["low"], 4)}, {number(g["vs_parent"]["high"], 4)}]')
    return chart("Prime Day week: category mix", bars(rows),
                 f"Share of each category in the {m['orders']:,} orders (person, day, category) of the {m['n_people']:,} scored "
                 f"people in the block from {m['block']}: blue this forecast, grey real. {text}: mean absolute gap over the "
                 "categories. The intervals come from resampling people, so they lean high.")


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


def licence(item):
    """Data cards: the licence line as the data owner states it (omega-data), when there is one."""
    return f'<p class="note">Licence: {escape(item["licence"])}</p>' if item.get("licence") else ""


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
            f'<div class="what"><p>{escape(idea)}</p><p class="note">{paper_link(item)}</p>{licence(item)}'
            f'<div class="pm"><ul class="plus">{plus}</ul><ul class="minus">{minus}</ul></div>'
            f'<p class="note">Used in: {used(item)}</p></div></li>'
        )
    return f'<ul class="items">{rows}</ul>'
