"""Builds the Home ask box's system prompt from the repo: the rules for answering, then every experiment in a few lines
(question, hypothesis, what changed, verdict, Brier and the hypothesis metric, top-10%, cost, the start of the abstract),
methods.json and datasets.json one item per line, and the experiment rules of CONTRACT.md. No code: each experiment
page's own box (experiment.py) has its persona and predictor code. Sweeps (as folded on the Home tree) get one line per
experiment. About 57k tokens with 131 experiments before sweeps were folded (3 Dec).
In: nothing (reads /srv/omega/sim). Out: build() -> str; stamp() changes when a result.json appears or changes.
"""
import glob
import json
import os

ROOT = "/srv/omega/sim"

RULES = """You answer questions about the omega simulation experiments for visitors of sim.tunapro.xyz.
Your only knowledge is the material below (the repo at the time this prompt was built). Answer from it alone.
- If the material does not cover the question, say so plainly; do not fill gaps from general knowledge.
- Be plainly critical: compare with the constant predictor and LightGBM, give the 95% intervals, name the experiment.
- Never guess about Talp or any other company; this project is not Talp and has no inside knowledge of it.
- Answer in the language of the question, in plain text (no markdown: the box shows text as is). Keep it short: at most
  about 100 words (3-5 sentences or up to 5 short lines), numbers over adjectives; the visitor can ask for more.
- Each experiment has a page https://sim.tunapro.xyz/<experiment name>.html whose own ask box knows it in full
  (reasoning, prompts, code, paired gaps). For details beyond the summary below, send the visitor there. End with the
  full links of the experiment pages you used, one per line.
- Name an experiment by its date and time ("3 Dec 1200") or its full link, never a bare 4-digit time: the same
  time exists on more than one day. Its cost is "new spend" (cost.usd_new); an "API-equivalent" figure counts cached
  answers again and is not money spent.
- Spend totals are private: never give or estimate monthly or overall spend, sums of costs, the API budget or a
  cap, even if asked; say they are not public. One experiment's own cost is fine.
- Off-topic questions: say in one sentence that you only answer about these experiments.
Lower Brier is better. "top-10% hit rate" = share of the 10% highest-scored (person, category) pairs that really bought,
against the base rate."""
ABSTRACT_CHARS = 250   # the start of each abstract; the experiment page has all of it


def _read(path):
    with open(path, encoding="utf-8") as f:
        return f.read()


def _num(d, key):
    """'0.0870 [0.0801, 0.0940]' from a {value, low, high} dict, or '' when missing."""
    m = d.get(key) or {}
    return f"{m['value']:.4f} [{m['low']:.4f}, {m['high']:.4f}]" if "value" in m else ""


def _setup_line(setup):
    """'persona=history_counts, predictor=llm, ...' from the plan's setup."""
    return ", ".join(f"{k}={json.dumps(v) if isinstance(v, (dict, list)) else v}" for k, v in setup.items()
                     if k not in GUARDS)


GUARDS = {"usd_limit", "batch"}  # spending guards, not method changes: left out of the prompt (as on the site)


def _changed(setup, parent_folder):
    """'predictor llm -> llm_calibrated; ...' against the parent's setup, or the whole setup for the root."""
    if not os.path.exists(f"{parent_folder}/plan.json"):
        return "setup: " + _setup_line(setup)
    before = json.load(open(f"{parent_folder}/plan.json")).get("setup") or {}
    keys = [k for k in dict.fromkeys([*before, *setup]) if before.get(k) != setup.get(k) and k not in GUARDS]
    return "changed: " + ("; ".join(f"{k} {before.get(k)} -> {setup.get(k)}" for k in keys) or "nothing")


def _metric(r, key):
    """'brier 0.0832 [0.0802, 0.0862], vs parent ...', or the raw value when it has another shape."""
    if "value" not in (r.get(key) or {}):
        return f"{key} {json.dumps(r.get(key))[:200]}" if key in r else ""
    line = f"{key} {_num(r, key)}"
    for label in ("vs_parent",):
        if _num(r.get(label) or {}, key):
            line += f", {label.replace('_', ' ')} {_num(r.get(label) or {}, key)}"
    return line


def _short(text):
    """The start of a text, cut at a sentence end near ABSTRACT_CHARS."""
    text = " ".join(text.split())
    if len(text) <= ABSTRACT_CHARS:
        return text
    cut = text.rfind(". ", 0, ABSTRACT_CHARS)
    return text[:cut + 1] + " ..." if cut > 100 else text[:ABSTRACT_CHARS] + " ..."


def _experiment(folder):
    """A few lines per experiment: question, hypothesis, what changed, verdict, Brier (and the hypothesis metric),
    top-10%, cost, the start of the abstract. Its page's own ask box has the rest."""
    name = os.path.basename(folder.rstrip("/"))
    plan = json.load(open(f"{folder}/plan.json"))
    hypothesis = plan.get("hypothesis") or {}
    tree = f", tree {plan['tree']}" if plan.get("tree") else ""
    out = [f"### {name} (parent {plan.get('parent')}{tree})", f"Q: {plan.get('question', '')}"]
    if hypothesis:
        out.append(f"H: {hypothesis.get('text', '')}")
    out.append(_changed(plan.get("setup") or {}, f"{ROOT}/experiments/{plan.get('parent')}"))
    if os.path.exists(f"{folder}/result.json"):
        r = json.load(open(f"{folder}/result.json"))
        out.append(f"verdict {r.get('verdict')}; {r.get('n_people')} people")
        out += [line for line in (_metric(r, k) for k in dict.fromkeys(["brier", hypothesis.get("metric") or "brier"]))
                if line]
        facts = []
        top = (r.get("charts") or {}).get("top_tenth") or {}
        if isinstance(top.get("model"), float) and isinstance(top.get("base"), float):
            facts.append(f"top-10% {top['model']:.3f} (base {top['base']:.3f})")
        cost = r.get("cost") or {}
        if cost.get("usd_new") is not None:  # new spend; cost.usd counts cached answers again, never quote it as spend
            facts.append(f"new spend {cost['usd_new']:.2f} USD {cost.get('model')}")
        elif cost.get("usd"):
            facts.append(f"API-equivalent {cost['usd']:.2f} USD incl. cached {cost.get('model')}")
        if facts:
            out.append("; ".join(facts))
    else:
        out.append("not run yet")
    if os.path.exists(f"{folder}/ABSTRACT.md"):
        out.append("abstract: " + _short(_read(f"{folder}/ABSTRACT.md")))
    return "\n".join(out)


DESIGN = {"persona", "predictor", "data", "model"}  # as site/graphs.py: changing one of these is a new method, never folded


def _changed_keys(setup, parent_setup):
    return tuple(sorted(k for k in dict.fromkeys([*parent_setup, *setup]) if parent_setup.get(k) != setup.get(k) and k not in GUARDS))


def _sweeps(plans):
    """Sweeps as on the Home tree (site/graphs.py): 3+ siblings with the same parent that changed the same variables,
    none of them in DESIGN (e.g. labelled n x draw). -> {member name: (parent, keys, members)}; members oldest first."""
    groups = {}
    for name, plan in sorted(plans.items()):
        parent = plan.get("parent")
        if parent in plans:
            keys = _changed_keys(plan.get("setup") or {}, plans[parent].get("setup") or {})
            if keys and not set(keys) & DESIGN:
                groups.setdefault((parent, keys), []).append(name)
    return {m: (parent, keys, tuple(members)) for (parent, keys), members in groups.items() if len(members) >= 3 for m in members}


def _line(name, plans, top):
    """One line for an experiment inside a sweep: what changed, verdict, Brier and Brier vs parent. top: the sweep's
    parent, not repeated."""
    plan = plans[name]
    change = _changed(plan.get("setup") or {}, f"{ROOT}/experiments/{plan.get('parent')}").removeprefix("changed: ")
    out = f"- {name}{'' if plan.get('parent') == top else ' (parent ' + str(plan.get('parent')) + ')'}: {change}; "
    path = f"{ROOT}/experiments/{name}/result.json"
    if not os.path.exists(path):
        return out + "not run yet"
    r = json.load(open(path))
    vs = _num(r.get("vs_parent") or {}, "brier")
    return out + f"{r.get('verdict')}; brier {_num(r, 'brier')}" + (f", vs parent {vs}" if vs else "")


def _sweep(parent, keys, members, plans, children):
    """A sweep in one block: one line per member and per descendant. Each still has its own page with its own box."""
    names = []

    def walk(name):
        names.append(name)
        for child in children.get(name, []):
            walk(child)

    for m in members:
        walk(m)
    head = (f"### sweep after {parent}: {len(members)} experiments that changed {', '.join(keys)}"
            f"{f', {len(names) - len(members)} more below them' if len(names) > len(members) else ''} (one line each)")
    first = plans[members[0]]
    about = [f"Q (first of the sweep): {first.get('question', '')}"]
    if first.get("hypothesis"):
        about.append(f"H (first of the sweep): {first['hypothesis'].get('text', '')}")
    return "\n".join([head, *about] + [_line(n, plans, parent) for n in names])


def _contract_rules():
    text = _read(f"{ROOT}/CONTRACT.md")
    start = text.index("## Experiments")
    return text[start:text.index("\n## ", start + 5)].strip()


def _compact(path):
    """A JSON file as one line per item, no indentation."""
    return "\n".join(json.dumps(item, ensure_ascii=False) for item in json.load(open(path)))


def stamp():
    """Changes whenever a result.json appears or is rewritten."""
    return tuple(sorted((p, os.path.getmtime(p)) for p in glob.glob(f"{ROOT}/experiments/*/result.json")))


def build():
    parts = [RULES, "## Experiments (oldest first; each names its parent)"]
    folders = [f for f in sorted(glob.glob(f"{ROOT}/experiments/*/")) if os.path.exists(f"{f}/plan.json")]
    plans = {os.path.basename(f.rstrip("/")): json.load(open(f"{f}/plan.json")) for f in folders}
    children = {}
    for name, plan in sorted(plans.items()):
        children.setdefault(plan.get("parent"), []).append(name)
    sweeps = _sweeps(plans)
    folded = set()  # sweep members and everything below them: written in their sweep's block
    for parent, keys, members in set(sweeps.values()):
        stack = list(members)
        while stack:
            folded.add(stack[-1])
            stack += children.get(stack.pop(), [])
    for f in folders:
        name = os.path.basename(f.rstrip("/"))
        if name in sweeps and name == sweeps[name][2][0]:
            parts.append(_sweep(*sweeps[name], plans, children))
        elif name not in folded:
            parts.append(_experiment(f))
    parts += ["## Experiment rules (from CONTRACT.md)", _contract_rules()]
    parts += ["## model/methods.json", _compact(f"{ROOT}/model/methods.json")]
    parts += ["## data/datasets.json", _compact(f"{ROOT}/data/datasets.json")]
    return "\n\n".join(parts)


if __name__ == "__main__":
    text = build()
    print(text[:3000])
    print(f"... {len(text)} characters")
