"""M3 (omega-talp, 3 Dec, the company question): how few labelled people the calibrated LLM needs to match LightGBM trained on
all labelled open people, on Amazon (Haiku and Opus) and on REES46. Nodes: plans with setup "labelled" outside M2 (folders
2026-12-03-14*). For each node with a result: its gap vs its parent (DETAILS/<node>/gap.json, as gap.py --save) and every
pre-registered check in its plan (keys hypothesis_<name> with "against"), saved as DETAILS/<node>/gap-vs-<4 digits>.json.
Verdict of a check, by its plan: "margin" m: held if the Brier interval's upper end <= m; "direction" lower: held if the
upper end < 0; text "interval contains 0": held if it does; otherwise only reported. Diagnostic beyond those checks.
Command line: .venv/bin/python -m verification.m3 [--wait]   (prints one row per check; --wait: until every node is scored)"""
import importlib, json, sys, time
from run import DETAILS, EXPERIMENTS
from verification.labelled import scored

KEYS = [("brier", "Brier"), ("DSC (discrimination)", "DSC"), ("AUC mean per category", "AUC per category")]
targets = {}


def target(setup):
    key = (setup["data"], setup.get("cutoff"))
    if key not in targets:
        targets[key] = importlib.import_module(f"data.{setup['data']}.load").load(setup.get("cutoff"))["target"]
    return targets[key]


def nodes():
    out = []
    for f in sorted(EXPERIMENTS.glob("2026-12-03-14*")):
        if (f / "plan.json").exists():
            plan = json.loads((f / "plan.json").read_text())
            if plan["setup"].get("labelled"):
                out.append((f.name, plan))
    return out


def verdict(h, g):
    b = g["brier"]
    if "margin" in h:
        return "held" if b["high"] <= h["margin"] else "failed"
    if h.get("direction") == "lower":
        return "held" if b["high"] < 0 else "failed"
    if "interval contains 0" in h.get("text", ""):
        return "held" if b["low"] <= 0 <= b["high"] else "failed"
    return "reported"


def cell(x):
    return f"{x['diff']:+.4f} [{x['low']:+.4f}, {x['high']:+.4f}]"


def run(wait=False):
    while True:
        rows, pending = [], 0
        for name, plan in nodes():
            if not (EXPERIMENTS / name / "result.json").exists():
                pending += 1
                continue
            t = target(plan["setup"])
            if plan["parent"] and not (DETAILS / name / "gap.json").exists():
                g = scored(name, plan["parent"], t)
                (DETAILS / name / "gap.json").write_text(json.dumps({"against": plan["parent"], **g}, indent=1))
            lab = plan["setup"]["labelled"]
            for key, h in plan.items():
                if key.startswith("hypothesis_") and h.get("against"):
                    g = scored(name, h["against"], t)
                    if g is None:
                        pending += 1
                        continue
                    rows.append((name[11:15], plan["setup"]["data"], plan["setup"].get("model") or plan["setup"]["predictor"],
                                 lab["n"], lab["draw"], key[len("hypothesis_"):], h["against"][11:15], g, verdict(h, g)))
        if not wait or not pending:
            break
        time.sleep(60)
    print(f"{'node':5} {'data':15} {'model':18} {'n':>5} {'draw':>4}  {'check':22} {'vs':5}  "
          + "  ".join(f"{label:27}" for _, label in KEYS) + "  verdict")
    for node, data, model, n, draw, check, vs, g, v in rows:
        print(f"{node:5} {data:15} {str(model)[:18]:18} {n:>5} {draw:>4}  {check:22} {vs:5}  "
              + "  ".join(f"{cell(g[k]):27}" for k, _ in KEYS) + f"  {v}")
    print(f"{pending} checks waiting for results")


if __name__ == "__main__":
    run("--wait" in sys.argv)
