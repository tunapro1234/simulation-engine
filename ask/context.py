"""Builds the ask box's system prompt from the repo: the rules for answering, then every experiment in a few
lines (question, hypothesis, setup, verdict, Brier and the hypothesis metric, abstract), methods.json, datasets.json, the
experiment rules of CONTRACT.md and the code of run.py, personas, predictors and verification score.py and gap.py.
In: nothing (reads /srv/omega/sim). Out: build() -> str; stamp() changes when a result.json appears or changes.
"""
import glob
import json
import os

ROOT = "/srv/omega/sim"

RULES = """You answer questions about the omega simulation experiments for visitors of talp.tunapro.xyz.
Your only knowledge is the material below (the repo at the time this prompt was built). Answer from it alone.
- If the material does not cover the question, say so plainly; do not fill gaps from general knowledge.
- Be plainly critical: compare with the constant predictor and LightGBM, give the 95% intervals, name the experiment folder.
- Never guess about Talp or any other company; this project is not Talp and has no inside knowledge of it.
- Answer in the language of the question, in plain text (no markdown: the box shows text as is). Short: a few sentences or a short list, numbers over adjectives.
- Off-topic questions: say in one sentence that you only answer about these experiments.
Lower Brier is better. "top-10% hit rate" = share of the 10% highest-scored (person, category) pairs that really bought, against the base rate."""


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


def _metric(r, key):
    """One metric with the constant and the paired differences, or the raw value when it has another shape."""
    if "value" not in (r.get(key) or {}):
        return f"{key}: {json.dumps(r.get(key))[:300]}" if key in r else ""
    return (f"{key}: {_num(r, key)}; constant {_num(r.get('constant') or {}, key)}; "
            f"vs constant {_num(r.get('vs_constant') or {}, key)}; vs parent {_num(r.get('vs_parent') or {}, key)}")


def _experiment(folder):
    """A short entry: the plan in a few lines, main numbers, abstract. No reasoning: the experiment page's box has it."""
    name = os.path.basename(folder.rstrip("/"))
    plan = json.load(open(f"{folder}/plan.json"))
    hypothesis = plan.get("hypothesis") or {}
    out = [f"### Experiment {name} (parent {plan.get('parent')}, tree {plan.get('tree', 'from parent')})",
           f"question: {plan.get('question', '')}", f"hypothesis: {hypothesis.get('text', 'none (root)')}",
           f"setup: {_setup_line(plan.get('setup') or {})}"]
    if os.path.exists(f"{folder}/result.json"):
        r = json.load(open(f"{folder}/result.json"))
        out.append(f"verdict: {r.get('verdict')}; people: {r.get('n_people')}, categories: {r.get('n_categories')}")
        keys = dict.fromkeys(["brier", hypothesis.get("metric") or "brier"])
        out += [line for line in (_metric(r, key) for key in keys) if line]
        top = (r.get("charts") or {}).get("top_tenth") or {}
        if isinstance(top.get("model"), float) and isinstance(top.get("base"), float):
            out.append(f"top-10% hit rate: {top['model']:.3f} (base rate {top['base']:.3f})")
        cost = r.get("cost") or {}
        if cost:
            out.append(f"cost: {cost.get('usd') or 0:.2f} USD, model {cost.get('model')}, calls {cost.get('calls')}")
    else:
        out.append("result: not run yet")
    if os.path.exists(f"{folder}/ABSTRACT.md"):
        out += ["abstract: " + _read(f"{folder}/ABSTRACT.md").strip()]
    return "\n".join(out)


def _contract_rules():
    text = _read(f"{ROOT}/CONTRACT.md")
    start = text.index("## Experiments")
    return text[start:text.index("\n## ", start + 5)].strip()


def _code_files():
    paths = ["run.py"] + sorted(glob.glob("model/persona/*/*.py", root_dir=ROOT)) \
        + sorted(glob.glob("model/predictor/*/predict.py", root_dir=ROOT)) \
        + ["verification/score.py", "verification/gap.py"]
    return [(p, _read(f"{ROOT}/{p}")) for p in paths]


def stamp():
    """Changes whenever a result.json appears or is rewritten."""
    return tuple(sorted((p, os.path.getmtime(p)) for p in glob.glob(f"{ROOT}/experiments/*/result.json")))


def build():
    parts = [RULES, "## Experiments (oldest first; each names its parent)"]
    parts += [_experiment(f) for f in sorted(glob.glob(f"{ROOT}/experiments/*/")) if os.path.exists(f"{f}/plan.json")]
    parts += ["## Experiment rules (from CONTRACT.md)", _contract_rules()]
    parts += ["## model/methods.json", _read(f"{ROOT}/model/methods.json").strip()]
    parts += ["## data/datasets.json", _read(f"{ROOT}/data/datasets.json").strip()]
    parts += ["## Code"] + [f"### {p}\n```python\n{src.strip()}\n```" for p, src in _code_files()]
    return "\n\n".join(parts)


if __name__ == "__main__":
    text = build()
    print(text[:3000])
    print(f"... {len(text)} characters")
