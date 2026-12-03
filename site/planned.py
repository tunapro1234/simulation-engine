"""plan.html and planned.json (Tuna via omega-talp, 3 Dec): the experiments that have a plan.json and no result.json yet.
plan.html: the Experiments section's "Planned" view, evergreen (no dates in headings): one row per planned experiment
(question, parent, what changed, hypothesis, estimated cost, who can run it), a short "Run one yourself", then the
Findings section of experiments/PLAN.md. planned.json: the same rows as data for `replicant list` (pyreplicant), only
open-ecommerce for now (rees46's licence keeps it to research use on this site).
In: build.load()'s experiments. Out: entries(), page(), json_text().
"""
import json
import re

from md import convert
from parts import change_line, escape, views

OPEN_DATA = {"open-ecommerce"}  # datasets planned.json may list
BUDGET = re.compile(r"\bbudget\b|\bcap\b|spend since|this month|monthly", re.I)  # lines on totals and budgets are private (Tuna, 3 Dec)
DATE = re.compile(r"\s*\([^()]*\b\d{1,2} (?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[^()]*\)")


def cost(d):
    """Estimated USD: the plan's own cost_usd when it has one (new plans, 3 Dec); else 0 without an LLM, else the first
    'about X USD' (or 'X USD') in the plan's reasoning, or None."""
    if isinstance(d["plan"].get("cost_usd"), (int, float)):
        return float(d["plan"]["cost_usd"])
    if not needs_llm(d["setup"]):
        return 0.0
    text = d["plan"].get("reasoning", "")
    found = re.search(r"about (\d+(?:\.\d+)?) USD", text) or re.search(r"(\d+(?:\.\d+)?) USD", text)
    return float(found.group(1)) if found else None


def needs_llm(setup):
    predictor = setup.get("predictor") or ""  # a guard or pilot plan may have none (omega-verification, 3 Dec)
    return "llm" in predictor or predictor.startswith("lora") or setup.get("access") == "api"


def needs(d, by_name):
    """What someone needs to run it: "gpu" (open weights), "api key" (an LLM through an API) or "free"; plus "needs
    parent runs" when the parent has no result yet."""
    setup = d["setup"]
    if "/" in str(setup.get("model") or "") or (setup.get("predictor") or "").startswith("lora"):
        out = ["gpu"]
    elif needs_llm(setup):
        out = ["api key"]
    else:
        out = ["free"]
    parent = by_name.get(d["plan"]["parent"])
    if parent and not parent["result"]:
        out.append("needs parent runs")
    return out


def entries(experiments, by_name, plane_of=lambda d: None):
    """One dict per planned experiment, oldest first. plane_of(d): its plane key (build.tree_of), shown as a group."""
    out = []
    for d in sorted(experiments, key=lambda d: d["name"]):
        if d["result"]:
            continue
        out.append({
            "name": d["name"],
            "question": d["plan"].get("question", ""),
            "parent": d["plan"]["parent"],
            "changed": {k: [old, new] for k, (old, new) in d["changed"].items()},
            "hypothesis": (d["plan"].get("hypothesis") or {}).get("text", ""),
            "cost_usd": cost(d),
            "needs": needs(d, by_name),
            "data": d["setup"].get("data"),
            "plane": plane_of(d) or "persona",
        })
    return out


def json_text(rows):
    """planned.json: open datasets only; the "data" field stays out."""
    keep = ["name", "question", "parent", "changed", "hypothesis", "cost_usd", "needs"]
    return json.dumps([{k: r[k] for k in keep} for r in rows if r["data"] in OPEN_DATA], ensure_ascii=False, indent=1)


def findings(plan_text):
    """The Findings section of PLAN.md (its body, dates taken out of its subheadings, lines on budgets left out), or ''."""
    found = re.search(r"^## Findings.*?\n(.*?)(?=^## |\Z)", plan_text, re.S | re.M)
    if not found:
        return ""
    return "\n".join(DATE.sub("", line) if line.startswith("#") else line for line in found.group(1).splitlines()
                     if not BUDGET.search(line))


def rules(plan_text):
    """The "Rules for every run" section of PLAN.md (Tuna, 3 Dec 15:30), lines on budgets left out, or ''."""
    found = re.search(r"^## Rules for every run.*?\n(.*?)(?=^## |\Z)", plan_text, re.S | re.M)
    return "\n".join(line for line in found.group(1).splitlines() if not BUDGET.search(line)) if found else ""


def price(usd, needs):
    if usd is None:
        return "cost not estimated"
    if usd == 0:
        return "no cost" if "free" in needs else "0 USD (cached answers)"
    return f"about {usd:g} USD"


def page(rows, plan_text, plane_names=None):
    head = (f'<section class="head">{views("plan.html")}<h1>Planned</h1>'
            '<p class="sub">Experiments with a plan and no result yet. Each changes one thing against its parent; the '
            "hypothesis was written before any test score.</p></section>")
    plane_names = plane_names or {}
    order = list(plane_names)
    rows = sorted(rows, key=lambda r: order.index(r["plane"]) if r["plane"] in order else len(order))  # stable: oldest first
    items, plane = "", None
    for r in rows:
        if len(plane_names) > 1 and r["plane"] != plane:
            plane = r["plane"]
            items += f'<li class="group"><h3>{escape(plane_names.get(plane, plane))}</h3></li>'
        change = change_line(r["changed"])
        parent = (f'after <a href="{r["parent"]}.html">{escape(r["parent"][16:])}</a>' if r["parent"] else "a root")
        chips = "".join(f'<span class="need">{escape(n)}</span>' for n in r["needs"])
        items += (f'<li><div class="line"><a class="name" href="{r["name"]}.html">{escape(r["name"][16:])}</a>'
                  f'<span class="needs">{chips}<span class="cost">{price(r["cost_usd"], r["needs"])}</span></span></div>'
                  f'<p class="q">{escape(r["question"])}</p>'
                  f'<p class="meta">{parent}{" · " + escape(change) if change else ""}</p>'
                  f'<p class="meta">Hypothesis: {escape(r["hypothesis"])}</p></li>')
    listing = f'<ul class="planned">{items}</ul>' if items else '<p class="empty">Nothing planned right now.</p>'
    run = ('<section class="panel"><h2>Run one yourself</h2><p class="note run">"free" runs on a laptop (no LLM); '
           '"api key" needs your own LLM key; "gpu" needs open weights on a GPU. The open-data rows are also in '
           '<a href="planned.json">planned.json</a> (pyreplicant\'s <code>replicant list</code> reads it). '
           'Ran one, or have a better idea? Send it with "Add a note / suggest" at the top.</p></section>')
    found = findings(plan_text)
    found = f'<section class="panel md plan"><h2>Findings</h2>{convert(found)}</section>' if found.strip() else ""
    rule = rules(plan_text)
    rule = f'<section class="panel md plan"><h2>Rules for every run</h2>{convert(rule)}</section>' if rule.strip() else ""
    return head + rule + f'<section class="panel">{listing}</section>' + run + found
