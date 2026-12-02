"""Builds the ask box's system prompt from the repo: the rules for answering, then every experiment (plan, main numbers,
verdict, abstract), methods.json, datasets.json, the experiment rules of CONTRACT.md and the code of personas, predictors,
run.py and verification. In: nothing (reads /srv/omega/sim). Out: build() -> str; stamp() changes when a result.json appears or changes.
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


def _experiment(folder):
    name = os.path.basename(folder.rstrip("/"))
    out = [f"### Experiment {name}", "plan.json:", _read(f"{folder}/plan.json").strip()]
    if os.path.exists(f"{folder}/result.json"):
        r = json.load(open(f"{folder}/result.json"))
        top = (r.get("charts") or {}).get("top_tenth") or {}
        lines = [f"verdict: {r.get('verdict')}", f"people: {r.get('n_people')}, categories: {r.get('n_categories')}"]
        for key in ("brier", "accuracy", "share_error"):
            lines.append(f"{key}: {_num(r, key)}; constant {_num(r.get('constant') or {}, key)}; "
                         f"vs constant {_num(r.get('vs_constant') or {}, key)}; vs parent {_num(r.get('vs_parent') or {}, key)}")
        if top:
            lines.append(f"top-10% hit rate: {top.get('model')} (base rate {top.get('base')})")
        cost = r.get("cost") or {}
        if cost:
            lines.append(f"cost: {cost.get('usd')} USD, model {cost.get('model')}, calls {cost.get('calls')}")
        lines.append(f"repeats spread (brier): {(r.get('repeat_spread') or {}).get('brier')}; commit {r.get('commit')}")
        out += ["result (main numbers):"] + lines
    else:
        out.append("result: not run yet")
    if os.path.exists(f"{folder}/ABSTRACT.md"):
        out += ["ABSTRACT.md:", _read(f"{folder}/ABSTRACT.md").strip()]
    return "\n".join(out)


def _contract_rules():
    text = _read(f"{ROOT}/CONTRACT.md")
    start = text.index("## Experiments")
    return text[start:text.index("\n## ", start + 5)].strip()


def _code_files():
    paths = ["run.py"] + sorted(glob.glob("model/persona/*/*.py", root_dir=ROOT)) \
        + sorted(glob.glob("model/predictor/*/*.py", root_dir=ROOT)) + sorted(glob.glob("verification/*.py", root_dir=ROOT))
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
