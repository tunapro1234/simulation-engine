"""Search proposer (CONTRACT "Search loop", 3 Dec; owner omega-data). One Opus 5.5 call per generation reads the trial log
and writes N new variant files search/variants/gen<g>/<id>.py; each goes through search/check.py and failures move to
gen<g>/rejected/ with the checker's output. The full request and response (or error) go to LOG, one ledger line to LEDGER.
    .venv/bin/python -m search.propose 2              # needs the key (OMEGA_ANTHROPIC_KEY_FILE), about 1-2 USD
    .venv/bin/python -m search.propose 2 --dry        # writes the request to LOG/gen2-request.json, no call
    .venv/bin/python -m search.propose 2 --from LOG/gen2.json   # re-parses a saved response, no call
No fallback model: CONTRACT allows only Opus 5.5 or newer for this work."""
import datetime, importlib, json, pathlib, re, shutil, subprocess, sys
from model.predictor.llm.predict import LEDGER, PRICE, client

ROOT = pathlib.Path(__file__).resolve().parent.parent
TRIALS = ROOT / "search" / "trials.jsonl"
VARIANTS = ROOT / "search" / "variants"
LOG = pathlib.Path("/mnt/depo1/omega/sim/search/propose")  # every proposer call in full
MODEL, EFFORT, MAX_TOKENS = "claude-opus-5-5", "high", 128000
N, TOP, ROWS = 40, 5, 40  # files asked for; variants whose code is shown; trial rows shown
MAIN = ["AUC mean per category", "DSC (discrimination)", "brier", "top-10% hit rate"]
SYSTEM = "You write small, correct Python files for a prompt search. Follow the output format exactly; no other text."
TASK = (ROOT / "search" / "propose_prompt.txt").read_text()  # the user message; {fields} filled by request()


def trials() -> list:
    return [json.loads(l) for l in TRIALS.read_text().splitlines() if l.strip()] if TRIALS.exists() else []


def key(t):  # main ranking: the AUC difference (CONTRACT: the search maximises ranking)
    return t.get("score", {}).get("main", {}).get(MAIN[0], {}).get("diff", float("-inf"))


def cell(m, name):
    d = m.get(name, {})
    return f"{d['diff']:+.4f} [{d['low']:+.4f}, {d['high']:+.4f}]" if "diff" in d else "-"


def table(ts) -> str:
    head = ["variant", "format"] + MAIN + ["once AUC", "once DSC", "once cells", "USD"]
    lines = [" | ".join(head), " | ".join("---" for _ in head)]
    for t in ts:
        s = t.get("score", {})
        o = s.get("once", {})
        lines.append(" | ".join([str(t.get("variant")), str(t.get("format", "-"))] + [cell(s.get("main", {}), m) for m in MAIN]
                                + [cell(o.get("main", {}), MAIN[0]), cell(o.get("main", {}), MAIN[1]), str(o.get("n_cells", "-")),
                                   f"{t.get('cost', {}).get('usd', 0):.2f}"]))
    return "\n".join(lines)


def code_of(t) -> str:
    path = ROOT / t["path"] if t.get("path") else None
    return path.read_text() if path and path.exists() else t.get("code", "(code not in the log)")


def categories() -> list:  # the 20 names only; nothing else of the data is read here
    return list(importlib.import_module("data.open-ecommerce.load").load()["categories"])


def request(g) -> dict:
    ts = sorted(trials(), key=key, reverse=True)
    text = TASK.format(schema="person, date (Timestamp, day), category, title (str), price (USD, may be NaN), quantity (int)",
                       days=84, categories=", ".join(categories()),
                       seedlib=(ROOT / "search" / "seedlib.py").read_text(),
                       counts=(ROOT / "model" / "persona" / "history_counts" / "persona.py").read_text(),
                       shown=min(ROWS, len(ts)), total=len(ts), table=table(ts[:ROWS]),
                       ids=", ".join(str(t.get("variant")) for t in ts), top=TOP, n=N, g=g,
                       code="\n".join(f"{t.get('variant')}:\n```python\n{code_of(t)}\n```" for t in ts[:TOP]))
    return {"model": MODEL, "max_tokens": MAX_TOKENS, "system": SYSTEM, "output_config": {"effort": EFFORT},
            "messages": [{"role": "user", "content": text}]}


def ledger(r, g) -> float:
    u, (usd_in, usd_out, usd_read) = r["usage"], PRICE[MODEL]
    read, write = u.get("cache_read_input_tokens") or 0, u.get("cache_creation_input_tokens") or 0
    usd = (u["input_tokens"] * usd_in + read * usd_read + write * 1.25 * usd_in + u["output_tokens"] * usd_out) / 1e6
    line = {"date": datetime.datetime.now().isoformat(timespec="seconds"), "model": MODEL, "output_tokens": u["output_tokens"],
            "input_tokens": u["input_tokens"] + read + write, "usd": round(usd, 6), "who": "omega-data", "what": f"search propose gen{g}"}
    with LEDGER.open("a") as f:
        f.write(json.dumps(line) + "\n")
    return usd


def ask(g) -> dict:
    """The one paid call. Streams (128K max_tokens), keeps request and response (or the error) in LOG/gen<g>.json."""
    req = request(g)
    LOG.mkdir(parents=True, exist_ok=True)
    log = LOG / f"gen{g}.json"
    try:
        with client().messages.stream(**req) as s:
            r = s.get_final_message().to_dict(mode="json")
    except Exception as e:
        log.write_text(json.dumps({"request": req, "error": repr(e)}))
        raise
    log.write_text(json.dumps({"request": req, "response": r}))
    print(f"gen{g}: {r['stop_reason']}, {r['usage']['output_tokens']} output tokens, {ledger(r, g):.2f} USD, log {log}")
    return r


def files(r) -> dict:
    if r["stop_reason"] != "end_turn":
        raise ValueError(f"no usable answer: {r['stop_reason']}")
    text = "".join(b["text"] for b in r["content"] if b["type"] == "text")
    found = re.findall(r"^=== FILE ([a-z0-9_]+)\.py ===\n(.*?)^=== END ===", text, re.M | re.S)
    return {i: c.strip("\n") + "\n" for i, c in found}


def write(g, r) -> list:
    """Writes the files to gen<g>/, runs search/check.py on each, moves failures to gen<g>/rejected/. Returns the kept ids."""
    if not (ROOT / "search" / "check.py").exists():
        raise SystemExit("search/check.py is missing: nothing written (the response stays in LOG; rerun with --from)")
    out, kept = VARIANTS / f"gen{g}", []
    (out / "rejected").mkdir(parents=True, exist_ok=True)
    for i, code in files(r).items():
        path = out / f"{i}.py"
        path.write_text(code)
        c = subprocess.run([sys.executable, "-m", "search.check", str(path)], cwd=ROOT, capture_output=True, text=True, timeout=600)
        if c.returncode == 0:
            kept.append(i)
        else:
            shutil.move(path, out / "rejected" / path.name)
            (out / "rejected" / f"{i}.check.txt").write_text(c.stdout + c.stderr)
    print(f"gen{g}: {len(kept)} kept, {len(list((out / 'rejected').glob('*.py')))} rejected, in {out}")
    return kept


if __name__ == "__main__":
    g, rest = int(sys.argv[1]), sys.argv[2:]
    if "--dry" in rest:
        LOG.mkdir(parents=True, exist_ok=True)
        (LOG / f"gen{g}-request.json").write_text(json.dumps(request(g), indent=1))
        print(f"request written to {LOG / f'gen{g}-request.json'}")
    else:
        write(g, json.loads(pathlib.Path(rest[1]).read_text())["response"] if "--from" in rest else ask(g))
