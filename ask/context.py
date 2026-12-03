"""Builds the Home ask box's system prompt from the repo: the rules for answering, then every experiment in a few lines
(question, hypothesis, what changed, verdict, Brier and the hypothesis metric, top-10%, cost, the start of the abstract),
methods.json and datasets.json one item per line, and the experiment rules of CONTRACT.md. No code: each experiment
page's own box (experiment.py) has its persona and predictor code. About 55k tokens with 127 experiments (3 Dec).
In: nothing (reads /srv/omega/sim). Out: build() -> str; stamp() changes when a result.json appears or changes.
"""
import glob
import json
import os

ROOT = "/srv/omega/sim"

RULES = """You answer questions about the omega simulation experiments for visitors of talp.tunapro.xyz.
Your only knowledge is the material below (the repo at the time this prompt was built). Answer from it alone.
- If the material does not cover the question, say so plainly; do not fill gaps from general knowledge.
- Be plainly critical: compare with the constant predictor and LightGBM, give the 95% intervals, name the experiment.
- Never guess about Talp or any other company; this project is not Talp and has no inside knowledge of it.
- Answer in the language of the question, in plain text (no markdown: the box shows text as is). Keep it short: at most
  about 100 words (3-5 sentences or up to 5 short lines), numbers over adjectives; the visitor can ask for more.
- Each experiment has a page https://talp.tunapro.xyz/<experiment name>.html whose own ask box knows it in full
  (reasoning, prompts, code, paired gaps). For details beyond the summary below, send the visitor there. End with the
  full links of the experiment pages you used, one per line.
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
    return ", ".join(f"{k}={json.dumps(v) if isinstance(v, (dict, list)) else v}" for k, v in setup.items())


def _changed(setup, parent_folder):
    """'predictor llm -> llm_calibrated; ...' against the parent's setup, or the whole setup for the root."""
    if not os.path.exists(f"{parent_folder}/plan.json"):
        return "setup: " + _setup_line(setup)
    before = json.load(open(f"{parent_folder}/plan.json")).get("setup") or {}
    keys = [k for k in dict.fromkeys([*before, *setup]) if before.get(k) != setup.get(k)]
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
        if cost.get("usd"):
            facts.append(f"cost {cost['usd']:.2f} USD {cost.get('model')}")
        if facts:
            out.append("; ".join(facts))
    else:
        out.append("not run yet")
    if os.path.exists(f"{folder}/ABSTRACT.md"):
        out.append("abstract: " + _short(_read(f"{folder}/ABSTRACT.md")))
    return "\n".join(out)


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
    parts += [_experiment(f) for f in sorted(glob.glob(f"{ROOT}/experiments/*/")) if os.path.exists(f"{f}/plan.json")]
    parts += ["## Experiment rules (from CONTRACT.md)", _contract_rules()]
    parts += ["## model/methods.json", _compact(f"{ROOT}/model/methods.json")]
    parts += ["## data/datasets.json", _compact(f"{ROOT}/data/datasets.json")]
    return "\n\n".join(parts)


if __name__ == "__main__":
    text = build()
    print(text[:3000])
    print(f"... {len(text)} characters")
