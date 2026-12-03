"""Search loop (CONTRACT "Search loop"; owner omega-model, run on omega-model's box: only it reads the API key).
    PYTHONPATH=/srv/omega/sim .venv/bin/python -m search.loop [--start G] [--budget 200] [--guard 15]
Per generation g: search/propose.py g (Opus 5.5, skipped for gen 1 and when gen<g>/ already has files) -> search/run_gen.py g
on SEARCH -> the TOP generation-g variants by SEARCH key (AUC per category + DSC, propose.key) re-run on VALID -> repeat.
Stops after STALL generations in a row whose best VALID key does not beat the best VALID key before them, when search spend
in the ledger (lines "search ...", since SINCE) reaches the budget, or when a step fails. The per-generation guard is
run_gen's --usd-limit (SEARCH and VALID together). A variant that beats v00 on VALID (95% interval above 0 for AUC per
category or DSC, Brier diff not above 0) is only logged. Test people are used at most once per loop run (omega-talp's
review): no new generation starts after UNTIL; at the stop the single best VALID variant is logged, and omega-model writes
ONE plan.json for it by hand and runs it once. Progress only in LOG (no prompts, no titles)."""
import argparse, datetime, json, pathlib, subprocess, sys
from search import propose

ROOT = pathlib.Path(__file__).resolve().parent.parent
VARIANTS = ROOT / "search" / "variants"
LEDGER = pathlib.Path("/mnt/depo1/omega/sim/api-cost.jsonl")
LOG = pathlib.Path("/mnt/depo1/omega/sim/search/logs/loop.log")
SINCE, TOP, STALL = "2026-12-03T05:30", 5, 3
UNTIL = "2026-12-03T12:30"  # no generation starts after this


def say(*words):
    line = f"{datetime.datetime.now():%H:%M:%S} " + " ".join(str(w) for w in words)
    print(line, flush=True)
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with LOG.open("a") as f:
        f.write(line + "\n")


def spent() -> float:
    lines = [json.loads(l) for l in LEDGER.read_text().splitlines() if l.strip()]
    return sum(l["usd"] for l in lines if l["date"] >= SINCE and str(l.get("what", "")).startswith("search"))


def step(*args) -> bool:
    say("run:", " ".join(args))
    r = subprocess.run([sys.executable, "-m", *args], cwd=ROOT)
    if r.returncode:
        say("failed:", " ".join(args), "exit", r.returncode)
    return r.returncode == 0


def of_gen(g) -> list:
    return [t for t in propose.trials() if str(t.get("path", "")).startswith(f"search/variants/gen{g}/")]


def valid_key(t) -> float:
    a, d = propose.diff(t, "valid", propose.MAIN[0]), propose.diff(t, "valid", propose.MAIN[1])
    return a["diff"] + d["diff"] if "diff" in a and "diff" in d else float("-inf")


def candidate(t) -> bool:
    a, d, b = (propose.diff(t, "valid", m) for m in (propose.MAIN[0], propose.MAIN[1], "brier"))
    return ("low" in a and a["low"] > 0 or "low" in d and d["low"] > 0) and "diff" in b and b["diff"] <= 0


def best_valid(gens) -> float:
    return max([valid_key(t) for g in gens for t in of_gen(g)] or [float("-inf")])


def best_of_run(gens):
    ts = [t for g in gens for t in of_gen(g) if t["variant"] != "v00_counts"]
    t = max(ts, key=valid_key, default=None)
    say(f"best VALID variant: {t['variant']} (key {valid_key(t):+.5f}, candidate {candidate(t)})" if t else "no VALID scores")


def main(start, budget, guard):
    try:
        run(start, budget, guard)
    finally:
        best_of_run(range(1, 1000))


def run(start, budget, guard):
    say(f"loop start at gen {start}; budget {budget} USD, guard {guard} USD per gen; search spend so far {spent():.2f} USD")
    stall, told = 0, set()
    for g in range(start, 1000):
        if datetime.datetime.now().isoformat() >= UNTIL:
            return say(f"stop: {UNTIL} reached")
        if spent() >= budget:
            return say(f"stop: search spend {spent():.2f} USD reached the budget {budget}")
        if g > 1 and not list((VARIANTS / f"gen{g}").glob("*.py")) and not step("search.propose", str(g)):
            return say("stop: the proposer failed")
        if not step("search.run_gen", str(g), "--set", "SEARCH", "--usd-limit", str(guard)):
            return say("stop: run_gen SEARCH failed")
        top = sorted([t for t in of_gen(g) if t["variant"] != "v00_counts"], key=propose.key, reverse=True)[:TOP]
        ids = [t["variant"] for t in top if propose.key(t) > float("-inf")]
        if not ids or not step("search.run_gen", str(g), "--set", "VALID", "--usd-limit", str(guard), "--ids", *ids):
            return say("stop: no variant scored on SEARCH" if not ids else "stop: run_gen VALID failed")
        before, now = best_valid(range(1, g)), best_valid([g])
        stall = 0 if now > before else stall + 1
        say(f"gen {g}: best VALID key {now:+.5f} (before {before:+.5f}); {stall} gen(s) without VALID gain; "
            f"search spend {spent():.2f} USD")
        for t in of_gen(g):
            if candidate(t) and t["variant"] not in told:
                told.add(t["variant"])
                say(f"VALID winner {t['variant']} (gen {g}): beats v00 on VALID (logged only; test once at the stop)")
        if stall >= STALL:
            return say(f"stop: {STALL} generations without VALID gain")


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    a.add_argument("--start", type=int, default=1)
    a.add_argument("--budget", type=float, default=200.0)
    a.add_argument("--guard", type=float, default=15.0)
    x = a.parse_args()
    main(x.start, x.budget, x.guard)
