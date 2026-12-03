"""Search runner (CONTRACT "Search loop"; owner omega-verification since 3 Dec 06:40, from omega-model's first draft run.py /
ask.py / render.py). One generation of variants on one set of open people:
    .venv/bin/python -m search.run_gen G [--set SEARCH|VALID] [--ids v01_recency v02_gaps ...] [--usd-limit 15] [--dry]
- Sets: search.score.sets(), two fixed, disjoint halves of the open people. Test people are never read.
- Each variant search/variants/gen<G>/<id>.py is checked by search/check.py first (AST rules + smoke run), then rendered in a
  subprocess with no API key and a timeout (`python -m search.run_gen --render ...`). The subprocess gets only open people's
  history cut at the fake cutoff (cutoff - period_days); prepare() runs once on all of it, write() once per person of the set.
- Asking: Haiku 5.5, effort low, through the Message Batches API (half price), cached by the hash of (model, system, prompt,
  effort) in WORK/cache. A probs-json prompt with the llm predictor's system prompt is first looked up in that predictor's
  cache (v00 = the counts persona = 1536's fit answers, 0 USD). Every batch is recorded in WORK/batches as soon as it is
  created; any run first collects recorded batches by id (paid already: never resubmitted). Spend: every paid answer is one
  LEDGER line ("search trial (batch)"). usd_limit is per generation: the estimate must fit in it minus what this generation's
  trial lines already spent; the first chunk is small, and the rest is re-estimated from its real mean cost.
- Answer -> P(bought in the window), fixed per FORMAT and monotone, here only (to_probability).
- Score: search/score.py against v00 (counts) on the same people; one line per variant appended to search/trials.jsonl.
  A variant that already has a line for (G, set) is skipped (restart-safe); its answers stay cached anyway.
- Prints and WORK/logs/gen<G>-<set>.log carry progress only: never the key, never prompts or item titles."""
import argparse, concurrent.futures as cf, datetime, hashlib, importlib, json, math, os, pathlib, pickle, subprocess, sys, time

ROOT = pathlib.Path(__file__).resolve().parent.parent
TRIALS, VARIANTS = ROOT / "search" / "trials.jsonl", ROOT / "search" / "variants"
WORK = pathlib.Path("/mnt/depo1/omega/sim/search")  # inputs, prompts (item titles: private), cache, batches, logs
CACHE, PENDING, LOGS = WORK / "cache", WORK / "batches", WORK / "logs"
COUNTS = VARIANTS / "gen1" / "v00_counts.py"
SEEDLIB = ROOT / "search" / "seedlib.py"
MODEL, EFFORT = "claude-haiku-5-5", "low"
USD_LIMIT, RENDER_TIMEOUT, MAX_FAILED = 15.0, 900, 0.05
PROBE, CHUNK = 100, 5000  # first chunk (price probe), then chunks of this size
EST_OUT, CHARS_PER_TOKEN, BATCH_RATE = 400, 3.5, 0.5
RESAMPLES = {"search": 200, "valid": 1000}
FORMATS = ("probs-json", "rank", "days-until")
NULL_DAYS = 730  # days-until: null = not within two years
LOG = None


def say(*parts):
    text = " ".join(str(p) for p in parts)
    print(text, flush=True)
    if LOG:
        with LOG.open("a") as f:
            f.write(f"{datetime.datetime.now():%H:%M:%S} {text}\n")


# ---------------------------------------------------------------- answer -> probability (fixed per FORMAT, monotone)

def to_probability(fmt, answer, categories) -> dict:
    """answer: ("probs", {category: p}) from the llm predictor's cache, or ("text", the model's answer text).
    probs-json: the probabilities as given, clipped to [0, 1]; every category must be there.
    rank: a JSON list of category names, most likely first; named category i of the n categories gets 1 - (i + 0.5) / n
          (duplicates and unknown names dropped); every unnamed category gets the same value, the mean of the slots left.
    days-until: a JSON object category -> days until the next purchase (number or null); p = 1 - exp(-DAYS / max(d, 1)),
          null or missing = NULL_DAYS. Larger d, smaller p.
    Raises ValueError (or KeyError / TypeError) when the answer cannot be read: the person counts as failed."""
    kind, a = answer
    if kind == "probs":
        return {c: min(1.0, max(0.0, float(a[c]))) for c in categories}
    if fmt == "probs-json":
        d = json.loads(a[a.index("{"): a.rindex("}") + 1])
        return {c: min(1.0, max(0.0, float(d[c]))) for c in categories}
    n = len(categories)
    if fmt == "rank":
        names = json.loads(a[a.index("["): a.rindex("]") + 1])
        if not isinstance(names, list):
            raise ValueError("rank answer is not a list")
        named = list(dict.fromkeys(x for x in names if isinstance(x, str) and x in categories))
        out = {c: 1 - (i + 0.5) / n for i, c in enumerate(named)}
        rest = [1 - (i + 0.5) / n for i in range(len(named), n)]
        tied = sum(rest) / len(rest) if rest else 0.0
        return {c: out.get(c, tied) for c in categories}
    if fmt == "days-until":
        d = json.loads(a[a.index("{"): a.rindex("}") + 1])
        if not isinstance(d, dict):
            raise ValueError("days-until answer is not an object")
        days = {c: NULL_DAYS if d.get(c) is None else float(d[c]) for c in categories}
        if not all(math.isfinite(v) for v in days.values()):
            raise ValueError("days-until answer is not finite")
        return {c: 1 - math.exp(-84 / max(v, 1.0)) for c, v in days.items()}
    raise ValueError(f"unknown FORMAT {fmt}")


# ---------------------------------------------------------------- render (subprocess, no key)

def render(path, inputs) -> dict:
    name = ".".join(pathlib.Path(path).resolve().relative_to(ROOT).with_suffix("").parts)
    m = importlib.import_module(name)
    history, categories, cutoff = inputs["history"], list(inputs["categories"]), inputs["cutoff"]
    assert history["date"].max() < cutoff, "history after the fake cutoff"
    context = m.prepare(history.copy(), categories, cutoff) if hasattr(m, "prepare") else None
    rows = dict(tuple(history.groupby("person")))
    prompts = {}
    for p in inputs["people"]:
        prompts[p] = m.write(rows.get(p, history.iloc[:0]).reset_index(drop=True), categories, cutoff, context)
        if not isinstance(prompts[p], str):
            raise TypeError("write() must return a string")
    if m.FORMAT not in FORMATS:
        raise ValueError(f"FORMAT {m.FORMAT!r}")
    return {"format": m.FORMAT, "system": getattr(m, "SYSTEM", None), "prompts": prompts}


def render_in_subprocess(path, pkl, g, set_name, people) -> dict:
    out = WORK / "prompts" / f"gen{g}" / f"{path.stem}-{set_name}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists() and out.stat().st_mtime > max(path.stat().st_mtime, pkl.stat().st_mtime - 1, SEEDLIB.stat().st_mtime):
        old = json.loads(out.read_text())  # rendered already from the same code and the same inputs (restart)
        if set(old.get("prompts", {})) == set(map(str, people)):
            return old
    env = {"PYTHONPATH": str(ROOT), "PATH": "/usr/bin:/bin", "OMEGA_ANTHROPIC_KEY_FILE": "/nonexistent/no-key",
           "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
    try:
        r = subprocess.run([sys.executable, "-m", "search.run_gen", "--render", str(path), str(pkl), str(out)], cwd=ROOT,
                           env=env, capture_output=True, text=True, timeout=RENDER_TIMEOUT)
    except subprocess.TimeoutExpired:
        return {"error": f"render timeout ({RENDER_TIMEOUT} s)"}
    if r.returncode != 0:
        return {"error": "render failed: " + " ".join((r.stderr or r.stdout).strip().splitlines()[-1:])[:300]}
    return json.loads(out.read_text())


# ---------------------------------------------------------------- asking (Batches API, cache, ledger)

def llm():
    return importlib.import_module("model.predictor.llm.predict")


def sha(system, prompt):
    return hashlib.sha256(f"{MODEL}#{system}#{prompt}#effort{EFFORT}".encode()).hexdigest()


def cached(system, prompt):
    """("text", answer text) or ("probs", dict) or None."""
    f = CACHE / f"{sha(system, prompt)}.json"
    if f.exists():
        return "text", json.loads(f.read_text())["text"]
    L = llm()
    if system == L.SYSTEM:
        g = L.cache_file(prompt, MODEL, 0)
        if g.exists():
            return "probs", json.loads(g.read_text())["answer"]
    return None


def usd_of(system, prompt) -> float:
    f = CACHE / f"{sha(system, prompt)}.json"
    return json.loads(f.read_text()).get("cost", {}).get("usd", 0.0) if f.exists() else 0.0


def estimate(items, per_call=None) -> float:
    if per_call is not None:
        return per_call * len(items)
    usd_in, usd_out, _ = llm().PRICE[MODEL]
    tokens = sum(len(s) + len(p) for s, p in items) / CHARS_PER_TOKEN
    return BATCH_RATE * (tokens * usd_in + len(items) * EST_OUT * usd_out) / 1e6


def request(system, prompt):
    return {"model": MODEL, "max_tokens": llm().MAX_TOKENS, "system": system, "output_config": {"effort": EFFORT},
            "messages": [{"role": "user", "content": prompt}]}


def collect(api, job) -> tuple:
    """Waits for a recorded batch, writes each answer to the cache (failures to .broken.json). Returns (USD, answers)."""
    L, record = llm(), json.loads((PENDING / f"{job}.json").read_text())
    while api.messages.batches.retrieve(job).processing_status != "ended":
        time.sleep(30)
    usd, n = 0.0, 0
    for item in api.messages.batches.results(job):
        system, prompt = record[item.custom_id]
        cost = {"calls": 0, "input_tokens": 0, "output_tokens": 0, "usd": 0.0}
        line = {"request": request(system, prompt), "batch": job}
        if item.result.type == "succeeded":
            r = item.result.message
            usd += L.charge(r, MODEL, cost, BATCH_RATE, "search trial (batch)", "search")
            line.update(response=r.to_dict(mode="json"), cost=cost)
            try:
                line["text"] = L.text_of(r)
            except ValueError as e:
                line["error"] = repr(e)
        else:
            line["error"] = item.result.type
        (CACHE / (item.custom_id + (".json" if "text" in line else ".broken.json"))).write_text(json.dumps(line))
        n += 1
    (PENDING / f"{job}.json").unlink()
    say(f"batch {job}: collected {n} answers, {usd:.4f} USD")
    return usd, n


def submit(api, part) -> str:
    job = api.messages.batches.create(requests=[{"custom_id": k, "params": request(*v)} for k, v in part.items()]).id
    (PENDING / f"{job}.json").write_text(json.dumps(part))
    say(f"batch {job}: {len(part)} requests submitted")
    return job


def ask(items, room) -> float:
    """items: (system, prompt) pairs. Collects recorded batches, then asks the uncached ones within `room` USD.
    The API client (the key) is opened only if there is something to collect or ask. Returns the USD paid here."""
    CACHE.mkdir(parents=True, exist_ok=True)
    PENDING.mkdir(parents=True, exist_ok=True)
    pending = sorted(PENDING.glob("*.json"))
    todo = {}
    for s, p in items:
        if cached(s, p) is None:
            todo[sha(s, p)] = (s, p)
    est = estimate(list(todo.values()))
    say(f"{len(items)} prompts, {len(todo)} to ask, about {est:.2f} USD (room {room:.2f} USD); {len(pending)} recorded batches")
    if not todo and not pending:
        return 0.0
    api = llm().client()
    usd = sum(collect(api, f.stem)[0] for f in pending)
    todo = {k: v for k, v in todo.items() if cached(*v) is None}
    if not todo:
        return usd
    if estimate(list(todo.values())) > room - usd:
        raise SystemExit(f"estimate {estimate(list(todo.values())):.2f} USD is over the room left: nothing submitted")
    keys = list(todo)
    probe = {k: todo[k] for k in keys[:PROBE]}
    paid, n = collect(api, submit(api, probe))
    usd += paid
    rest = keys[PROBE:]
    if rest:
        per_call = paid / max(n, 1)
        need = estimate([todo[k] for k in rest], per_call)
        say(f"probe: {per_call:.5f} USD per answer; the other {len(rest)} need about {need:.2f} USD")
        if need > room - usd:
            raise SystemExit(f"{need:.2f} USD needed is over the room left ({room - usd:.2f}): rest not submitted")
        jobs = [submit(api, {k: todo[k] for k in rest[i:i + CHUNK]}) for i in range(0, len(rest), CHUNK)]
        usd += sum(collect(api, j)[0] for j in jobs)
    return usd


# ---------------------------------------------------------------- the run

def table(rendered, categories):
    """Answers -> (person, category, probability) table, failed people count, USD the answers cost."""
    import pandas as pd
    system = rendered["system"] or llm().SYSTEM
    rows, failed, usd = {}, 0, 0.0
    for p, prompt in rendered["prompts"].items():
        usd += usd_of(system, prompt)
        try:
            answer = cached(system, prompt)
            if answer is None:
                raise ValueError("no answer")
            rows[p] = to_probability(rendered["format"], answer, categories)
        except (ValueError, KeyError, TypeError, IndexError):
            failed += 1
    t = pd.DataFrame.from_dict(rows, orient="index").reindex(index=list(rendered["prompts"]), columns=categories)
    t = t.fillna(t.mean()).fillna(0.5)  # a failed person gets the variant's mean answer per category
    t = t.rename_axis("person").reset_index().melt("person", var_name="category", value_name="probability")
    return t, failed, usd


def done_lines(g, set_name):
    out = {}
    if TRIALS.exists():
        for line in TRIALS.read_text().splitlines():
            try:
                t = json.loads(line)
            except json.JSONDecodeError:
                continue
            if t.get("gen") == g and t.get("set") == set_name:
                out[t.get("variant")] = t
    return out


def main(g, set_name, ids, usd_limit, dry):
    global LOG
    import pandas as pd
    from search import check
    from search.score import score, sets
    LOGS.mkdir(parents=True, exist_ok=True)
    LOG = LOGS / f"gen{g}-{set_name}.log"
    data = importlib.import_module("data.open-ecommerce.load").load()
    data.pop("target", None), data.pop("target_orders", None)  # trials never see the scored window
    categories = list(data["categories"])
    fake = data["cutoff"] - pd.Timedelta(days=int(data["period_days"]))
    S = sets(data["people"])
    people = S[set_name]
    say(f"gen{g} {set_name}: {len(people)} people (SEARCH {len(S['search'])}, VALID {len(S['valid'])}); fake cutoff {fake:%Y-%m-%d}")
    open_ids = set(S["search"]) | set(S["valid"])
    h = data["history"]
    pkl = WORK / f"inputs-{set_name}.pkl"
    WORK.mkdir(parents=True, exist_ok=True)
    blob = pickle.dumps({"history": h[(h["date"] < fake) & h["person"].isin(open_ids)].reset_index(drop=True),
                         "people": people, "categories": categories, "cutoff": fake})
    if not pkl.exists() or pkl.read_bytes() != blob:
        pkl.write_bytes(blob)
    paths = [p for p in sorted((VARIANTS / f"gen{g}").glob("*.py")) if not ids or p.stem in ids]
    done = done_lines(g, set_name)
    paths = [p for p in paths if p.stem not in done]
    say(f"{len(paths)} variants to run ({len(done)} already in trials.jsonl for gen{g} {set_name})")
    checked = {p: check.check(p) for p in paths}
    for p, bad in checked.items():
        if bad:
            say(p.stem, "check failed:", "; ".join(bad)[:300])
    good = [p for p in paths if not checked[p] and p != COUNTS]
    with cf.ThreadPoolExecutor(2) as pool:
        rendered = dict(zip([COUNTS] + good, pool.map(lambda p: render_in_subprocess(p, pkl, g, set_name, people), [COUNTS] + good)))
    if "error" in rendered[COUNTS]:
        raise SystemExit(f"v00_counts did not render: {rendered[COUNTS]['error']}")
    ok = {p: r for p, r in rendered.items() if "error" not in r}
    items = [(r["system"] or llm().SYSTEM, q) for r in ok.values() for q in r["prompts"].values()]
    spent = sum(float((t.get("cost") or {}).get("usd", 0)) for t in done.values())
    other = done_lines(g, "valid" if set_name == "search" else "search")
    spent += sum(float((t.get("cost") or {}).get("usd", 0)) for t in other.values())
    room = usd_limit - spent
    say(f"gen{g} {set_name}: {len(ok)} of {len(rendered)} rendered (with v00); estimate {estimate(items):.2f} USD; "
        f"gen{g} spent so far {spent:.2f}, room {room:.2f} USD")
    if dry:
        return
    paid = ask(items, room)
    say(f"gen{g} {set_name}: paid {paid:.4f} USD in this run")
    counts, failed_counts, _ = table(ok[COUNTS], categories)
    if failed_counts:
        raise SystemExit(f"v00_counts has {failed_counts} people without an answer: no scores")
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    for p in [COUNTS] + [q for q in paths if q != COUNTS]:
        if p == COUNTS and (g > 1 or COUNTS.stem in done or (ids and COUNTS.stem not in ids)):
            continue  # v00 gets its own line once per set, in gen 1 (a self-score: diff 0)
        line = {"date": datetime.datetime.now().isoformat(timespec="seconds"), "gen": g, "set": set_name, "variant": p.stem,
                "path": str(p.relative_to(ROOT)), "code": p.read_text(), "commit": commit, "runner": "search/run_gen.py",
                "proposer": "seed (omega-data)" if g == 1 else f"search/propose.py gen{g}"}
        r = rendered.get(p) or {"error": "check failed: " + "; ".join(checked.get(p) or [])}
        line["format"] = r.get("format")
        if "error" not in r:
            t, failed, cost = table(r, categories)
            line.update(n_people=len(r["prompts"]), failed_people=failed, cost={"usd": round(cost, 4)})
            if failed > MAX_FAILED * len(r["prompts"]):
                r = {"error": f"{failed} people without a readable answer"}
            else:
                line["score"] = score(t, counts, data, resamples=RESAMPLES[set_name])
        if "error" in r:
            line["error"] = r["error"]
        with TRIALS.open("a") as f:
            f.write(json.dumps(line) + "\n")
        say(p.stem, line.get("error") or f"AUC per category {line['score']['main']['AUC mean per category']['diff']:+.4f}  "
                                         f"DSC {line['score']['main']['DSC (discrimination)']['diff']:+.5f}")


if __name__ == "__main__":
    if sys.argv[1:2] == ["--render"]:
        path, inputs, out = sys.argv[2:5]
        pathlib.Path(out).write_text(json.dumps(render(path, pickle.loads(pathlib.Path(inputs).read_bytes()))))
        sys.exit(0)
    a = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    a.add_argument("gen", type=int)
    a.add_argument("--set", default="SEARCH", type=str.upper, choices=["SEARCH", "VALID"])
    a.add_argument("--ids", nargs="*", default=[])
    a.add_argument("--usd-limit", type=float, default=USD_LIMIT)
    a.add_argument("--dry", action="store_true", help="check, render and estimate only (no key, no spend)")
    x = a.parse_args()
    main(x.gen, x.set.lower(), x.ids, x.usd_limit, x.dry)
