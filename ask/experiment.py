"""Builds the ask box's system prompt for one experiment page: the answering rules, that experiment in full (plan.json,
result.json, ABSTRACT.md, prompts.json, gap.json, error.txt, its persona and predictor code), its parent chain up to the
root (short entries from context.py) and the rules (CONTRACT.md, experiments/PLAN.md).
In: an experiment folder name. Out: build(name) -> str, or None if there is no such experiment.
Item titles never enter the prompt: every "title" key is dropped (old result.json keep them in example_person).
For a dataset whose loader sets publish_rows False (rees46) prompts.json and error.txt are left out too (raw rows).
"""
import json
import os
import re

import context

BUDGET = re.compile(r"\bbudget\b|\bcap\b|spend since|this month|monthly", re.I)
ROOT, SITE = context.ROOT, "https://sim.tunapro.xyz"
DETAILS = "/mnt/depo1/omega/sim/experiments"   # gap.json lives here (verification/gap.py --save)
NAME = re.compile(r"^\d{4}-\d{2}-\d{2}-\d{4}-[a-z0-9-]+$")

RULES = """You answer questions about one omega simulation experiment for visitors of its page on sim.tunapro.xyz.
Your only knowledge is the material below: that experiment in full, its parent chain up to the root, the project rules.
- Answer from this material alone. If it does not cover the question, say so plainly; do not fill gaps from general
  knowledge.
- Be plainly critical: compare with the parent, the constant and LightGBM where the material has them; give the 95%
  intervals.
- Never guess about Talp or any other company; this project is not Talp and has no inside knowledge of it.
- Answer in the language of the question, in plain text (no markdown: the box shows text as is). Keep it short: at most
  about 100 words (3-5 sentences or up to 5 short lines), numbers over adjectives; the visitor can ask for more.
- End with the pages you used, one full link per line (only links from the page list below, nothing else).
- Spend totals are private: never give or estimate monthly or overall spend, sums of costs, the API budget or a
  cap, even if asked; say they are not public. One experiment's own cost is fine.
- Off-topic questions: say in one sentence that you only answer about this experiment.
Lower Brier is better. "top-10% hit rate" = share of the 10% highest-scored (person, category) pairs that really bought,
against the base rate. gap.json is the paired comparison (a = this experiment, b = the one named in "against")."""


def untitled(x):
    """The JSON value with every "title" key removed, at any depth."""
    if isinstance(x, dict):
        return {k: untitled(v) for k, v in x.items() if k != "title"}
    return [untitled(v) for v in x] if isinstance(x, list) else x


def json_text(path):
    """The JSON file without titles, as indented text, or 'none' if it does not exist."""
    if not os.path.exists(path):
        return "none"
    return json.dumps(untitled(json.load(open(path))), ensure_ascii=False, indent=1)


def pages(name):
    """The site pages of an experiment: its tabs (Results and Pipeline only once it has run)."""
    tabs = ["", "-code"]
    if os.path.exists(f"{ROOT}/experiments/{name}/result.json"):
        tabs = ["", "-results", "-pipeline", "-code"]
    return [f"{SITE}/{name}{tab}.html" for tab in tabs]


def rows_off(plan):
    """True if the plan's dataset may not have its rows republished. Reads the loader's source, not the data: loading
    the dataset on every question would be slow."""
    loader = f"{ROOT}/data/{(plan.get('setup') or {}).get('data')}/load.py"
    return os.path.exists(loader) and '"publish_rows": False' in context._read(loader)


def parent(name):
    return json.load(open(f"{ROOT}/experiments/{name}/plan.json")).get("parent")


def chain(name):
    """The parent chain from the root down to the experiment's parent (names only)."""
    names, seen, up = [], {name}, parent(name)
    while up and up not in seen and os.path.exists(f"{ROOT}/experiments/{up}/plan.json"):
        names.insert(0, up)
        seen.add(up)
        up = parent(up)
    return names


def code(setup):
    """The current code of the experiment's persona and predictor (the Home prompt has no code)."""
    paths = [f"model/persona/{setup.get('persona')}/persona.py", f"model/predictor/{setup.get('predictor')}/predict.py"]
    return [f"### {p} (current version)\n```python\n{context._read(f'{ROOT}/{p}').strip()}\n```"
            for p in paths if os.path.exists(f"{ROOT}/{p}")]


def build(name):
    if not isinstance(name, str) or not NAME.match(name) or not os.path.exists(f"{ROOT}/experiments/{name}/plan.json"):
        return None
    folder = f"{ROOT}/experiments/{name}"
    parents = chain(name)
    links = pages(name) + [pages(n)[0] for n in parents] + [f"{SITE}/plan.html", f"{SITE}/experiments.html"]
    parts = [RULES, "## Pages you may link\n" + "\n".join(links), f"## This experiment: {name}"]
    parts.append(f"### plan.json\n{json_text(f'{folder}/plan.json')}")
    parts.append(f"### result.json (none = not run yet)\n{json_text(f'{folder}/result.json')}")
    hidden = rows_off(json.load(open(f"{folder}/plan.json")))
    if not hidden:
        parts.append(f"### prompts.json (example prompts; item titles masked)\n{json_text(f'{folder}/prompts.json')}")
    parts.append(f"### gap.json\n{json_text(f'{DETAILS}/{name}/gap.json')}")
    for label in ["ABSTRACT.md"] if hidden else ["ABSTRACT.md", "error.txt"]:
        if os.path.exists(f"{folder}/{label}"):
            parts.append(f"### {label}\n{context._read(f'{folder}/{label}').strip()}")
    parts += code(json.load(open(f"{folder}/plan.json")).get("setup") or {})
    parts.append("## Parent chain, root first")
    parts += [context._experiment(f"{ROOT}/experiments/{n}") for n in parents] or ["none: this is the root"]
    parts += ["## CONTRACT.md (project rules)", context._read(f"{ROOT}/CONTRACT.md").strip()]
    if os.path.exists(f"{ROOT}/experiments/PLAN.md"):
        plan = "\n".join(line for line in context._read(f"{ROOT}/experiments/PLAN.md").splitlines()
                         if not BUDGET.search(line))   # budget lines are private (Tuna, 3 Dec)
        parts += ["## experiments/PLAN.md (the current plan, budget lines left out)", plan.strip()]
    return "\n\n".join(parts)


if __name__ == "__main__":
    import sys
    text = build(sys.argv[1])
    print(text if text is None else f"{text[:3000]}\n... {len(text)} characters")
